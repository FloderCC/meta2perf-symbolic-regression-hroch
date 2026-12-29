"""Inspect and recover known infrastructure failures without editing frozen study code.

Default: read-only inspection using squeue and this study's logs/ledger.
--submit-oom: retry confirmed OOM failures, preserve healthy jobs/results and
rebuild this study's dependent selectors/collector where their inputs are known.
--submit-failed: also retry the confirmed shared-directory creation failure.
--submit-hroch: retry only confirmed HROCH equation-namespace failures with a
process-local compatibility fix, preserving all DEAP jobs and selectors.
--replace-hroch JOBID...: explicitly replace only selected unpatched HROCH
attempts, checking their batch scripts before cancellation and restarting search.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments.grouped_cv.study import load
from src.experiments.grouped_cv.worker import validate_completed
from src.utils.artifact_integrity import atomic_json

OOM_PATTERN = re.compile(r"oom[_ -]?kill|out of memory|out_of_memory|memoryerror", re.I)


def now():
    return datetime.now(timezone.utc).isoformat()


def queue_snapshot():
    command = ["squeue", "--noheader", "--array", "--user", os.environ.get("USER") or getpass.getuser(),
               "--format=%i|%T|%R|%j|%m"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    records = {}
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split("|", 4)]
        if len(parts) != 5:
            raise ValueError(f"Cannot parse squeue output: {line}")
        job_id, state, reason, name, memory = parts
        records[job_id] = dict(state=state, reason=reason.strip("()"), name=name, memory_gb=memory_in_gb(memory))
    return records


def memory_in_gb(value):
    match = re.fullmatch(r"([0-9.]+)([KMGT]?)", value.strip(), re.I)
    if not match:
        raise ValueError(f"Cannot parse requested Slurm memory: {value}")
    number, unit = float(match[1]), match[2].upper()
    return number * {"": 1 / 1024, "K": 1 / (1024 * 1024), "M": 1 / 1024, "G": 1, "T": 1024}[unit]


def ledger_ids(root, plan):
    """Use only IDs explicitly recorded for this exact study."""
    latest = {}
    paths = [root / "jobs.tsv", *sorted((root / "recovery").glob("jobs_*.tsv"))]
    for path in paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if row.get("action", "submit") != "submit":
                    continue
                if row["study_fingerprint"] != plan["fingerprint"]:
                    raise ValueError(f"Ledger belongs to a different study: {path}")
                if not row["job_id"].isdigit():
                    raise ValueError(f"Invalid job ID in {path}")
                old = latest.get(row["component"])
                if old is None or row["submitted_utc"] >= old[0]:
                    latest[row["component"]] = (row["submitted_utc"], row["job_id"])
    return {component: record[1] for component, record in latest.items()}


def task_job_id(task, plan, ids):
    if task["id"] in ids:
        return ids[task["id"]]
    if task["kind"] == "baseline" and "baselines_" + task["node"] in ids:
        members = [item for item in plan["tasks"] if item["kind"] == "baseline" and item["node"] == task["node"]]
        return ids["baselines_" + task["node"]] + "_" + str(members.index(task))
    return None


def task_log(root, task, job_id):
    if not job_id:
        return ""
    path = root / "logs" / f"{task['id']}-{job_id}.err"
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 65536))
        return handle.read().decode("utf-8", errors="replace")


def directory_creation_failure(root, task, text):
    """Recognize the observed pre-training mkdir failure, not arbitrary file conflicts."""
    directory = root / "tasks" / task["id"]
    if (directory / "run_config.json").exists() or "directory.mkdir(" not in text:
        return False
    expected = (str(root / "tasks"), str(directory))
    return any(line.startswith("FileExistsError: [Errno 17]")
               and any(repr(path) in line or ('"' + path + '"') in line for path in expected)
               for line in text.splitlines())


def hroch_namespace_failure(task, text):
    """Recognize the observed HROCH parser failure, not arbitrary KeyError traces."""
    return (task["kind"] == "hroch"
            and re.search(r"HROCH[/\\]hroch\.py", text) is not None
            and "self.method = locals()[self.method_name]" in text
            and re.search(r"(?m)^KeyError: ['\"]equation_[A-Za-z0-9_]+['\"]\s*$", text) is not None)


def replacement_request(root, plan, task, job_id):
    """Validate an explicit replacement request left before cancelling this attempt."""
    if task["kind"] != "hroch" or not job_id or not job_id.isdigit():
        return None
    path = root / "recovery" / "replacements" / f"{job_id}.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("study_fingerprint"), record.get("task_id"), record.get("job_id"), record.get("reason")) != (
            plan["fingerprint"], task["id"], job_id, "replace_unpatched_hroch"):
        raise ValueError(f"Replacement request belongs to a different attempt: {path}")
    return record


def ensure_directory(path, *, attempts=30, delay=2):
    """Wait for a shared directory to be visible without suppressing real file conflicts."""
    path = Path(path)
    for attempt in range(attempts):
        try:
            path.mkdir(parents=True, exist_ok=True)
        except (FileExistsError, FileNotFoundError):
            if path.exists() and not path.is_dir():
                raise NotADirectoryError(f"Expected a shared directory, found a non-directory: {path}")
        if path.is_dir():
            return
        if attempt + 1 < attempts:
            time.sleep(delay)
    raise RuntimeError(f"Shared directory did not become visible after {attempts} attempts: {path}")


def run_frozen_task(root, task_id, *, resume=False, hroch_namespace_compat=False):
    """Prepare visible output directories on the compute node, then call the original worker."""
    plan = load(root)
    task = next((task for task in plan["tasks"] if task["id"] == task_id), None)
    if task is None:
        raise ValueError("Task is outside the frozen study")
    if hroch_namespace_compat:
        if task["kind"] != "hroch" or resume:
            raise ValueError("The namespace compatibility fix applies only to fresh HROCH attempts")
        from tools.hroch_namespace_compat import install
        record = install()
        directory = root / "recovery" / "compatibility"
        ensure_directory(directory)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        atomic_json(directory / f"{task_id}_{stamp}.json", {
            **record, "study_fingerprint": plan["fingerprint"], "task_id": task_id,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "installed_utc": now(),
        })
    ensure_directory(root / "tasks")
    ensure_directory(root / "tasks" / task_id)
    from src.experiments.grouped_cv.worker import run
    run(root, task_id, resume=resume)


def classify(root, plan, task, ids, queue):
    directory = root / "tasks" / task["id"]
    job_id = task_job_id(task, plan, ids)
    if (directory / "DONE").exists():
        validate_completed(directory, plan)
        return "complete", job_id
    if job_id in queue:
        entry = queue[job_id]
        if entry["state"] == "PENDING" and entry["reason"] == "DependencyNeverSatisfied":
            return "blocked_dependency", job_id
        return "live_" + entry["state"].lower(), job_id
    text = task_log(root, task, job_id)
    if OOM_PATTERN.search(text):
        return "oom_killed", job_id
    if directory_creation_failure(root, task, text):
        return "shared_directory_error", job_id
    if hroch_namespace_failure(task, text):
        return "hroch_namespace_error", job_id
    if replacement_request(root, plan, task, job_id):
        return "hroch_replacement_requested", job_id
    return "terminated_or_untracked", job_id


def inspect_study(root, plan, ids, queue):
    states, counts = {}, defaultdict(Counter)
    for task in plan["tasks"]:
        state, job_id = classify(root, plan, task, ids, queue)
        states[task["id"]] = (state, job_id)
        counts[task["kind"]][state] += 1
    print(f"Study: {root}")
    print("kind | " + " | ".join(sorted({state for counter in counts.values() for state in counter})))
    for kind, counter in counts.items():
        print(f"{kind}: " + ", ".join(f"{key}={value}" for key, value in sorted(counter.items())))
    for task in plan["tasks"]:
        state, job_id = states[task["id"]]
        if state == "terminated_or_untracked":
            print(f"\nUNRESOLVED {task['id']} (last job {job_id}):")
            text = task_log(root, task, job_id)
            print("\n".join(text.splitlines()[-12:]) if text else "No matching stderr log is available.")
    return states


def archive_partial(root, task):
    """Preserve failed non-resumable state; never move live or completed results."""
    source = root / "tasks" / task["id"]
    if not source.exists() or not any(source.iterdir()):
        return
    if (source / "DONE").exists():
        raise ValueError("Refusing to archive completed results")
    archive_root = root / "recovery" / "archived"
    destination = archive_root / (task["id"] + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    if source.resolve().parent != (root / "tasks").resolve() or not destination.resolve().is_relative_to(archive_root.resolve()):
        raise ValueError("Archive paths escape the study")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(destination))


def retry_command(root, task, memory_gb, dependencies=(), *, resume=False, hroch_namespace_compat=False):
    # Production DEAP measurements exceed the original 84-hour allocation.
    # This is an allocation limit; the frozen 5,000-generation budget is unchanged.
    wall_time = "28-00:00:00" if task["kind"] == "deap" else "84:00:00"
    command = ["sbatch", "--parsable", "--chdir=" + str(ROOT), "--nodelist=" + task["node"],
               "--partition=cpuPartition", "--nodes=1", "--ntasks=1", "--time=" + wall_time,
               f"--cpus-per-task={task['cpus']}", f"--mem={memory_gb}G", "--hint=nomultithread",
               "--job-name=j2_recover_" + task["id"],
               f"--output={root}/logs/{task['id']}-%j.out", f"--error={root}/logs/{task['id']}-%j.err"]
    if dependencies:
        command.append("--dependency=" + dependencies[0] + ":" + ":".join(dependencies[1:]))
    worker = ["srun", "--ntasks=1", f"--cpus-per-task={task['cpus']}", "--hint=nomultithread", "--cpu-bind=threads",
              sys.executable, str(Path(__file__).resolve()), "--study-dir", str(root), "--run-task", task["id"]]
    if resume:
        worker.append("--resume-task")
    if hroch_namespace_compat:
        if task["kind"] != "hroch" or resume:
            raise ValueError("The namespace fix must not be passed to another task kind or a resume")
        worker.append("--hroch-namespace-compat")
    wrapped = "\n".join([
        "set -eu",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1",
        "export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1",
        "unset META2PERF_GROUPED_TRAINING_INPUT",
        "exec " + shlex.join(worker),
    ])
    command += ["--wrap", wrapped]
    return command


class RecoveryJournal:
    def __init__(self, root, plan):
        directory = root / "recovery"
        directory.mkdir(exist_ok=True)
        self.uncertain = directory / "submission_in_progress.json"
        if self.uncertain.exists():
            raise RuntimeError(f"A previous submission is uncertain. Inspect squeue and {self.uncertain} before retrying.")
        self.lock = directory / "LOCK"
        fd = os.open(self.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        self.plan = plan
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.path = directory / f"jobs_{stamp}.tsv"
        self.handle = self.path.open("x", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=("submitted_utc", "component", "job_id", "action", "study_fingerprint"), delimiter="\t")
        self.writer.writeheader()

    def record(self, component, job_id, action):
        self.writer.writerow(dict(submitted_utc=now(), component=component, job_id=job_id,
                                 action=action, study_fingerprint=self.plan["fingerprint"]))
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def submit(self, component, command):
        atomic_json(self.uncertain, {"component": component, "command": command, "time": now()})
        response = subprocess.run(command, capture_output=True, text=True, check=True)
        job_id = response.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise RuntimeError(f"Uncertain submission for {component}; inspect squeue and {self.uncertain}")
        self.record(component, job_id, "submit")
        self.uncertain.unlink()
        print(f"Submitted recovery {component}: {job_id}", flush=True)
        return job_id

    def cancel_pending(self, component, job_id, queue):
        # Recheck immediately; never cancel a running job, another project's job or an unrecorded ID.
        current = queue_snapshot()
        if job_id not in current:
            return
        if current[job_id]["state"] != "PENDING":
            raise RuntimeError(f"Job {job_id} is no longer pending; recovery stopped without cancelling it")
        if not current[job_id]["name"].startswith(("j2_select_deap_", "j2_recover_select_deap_", "j2_collect")):
            raise ValueError("Refusing to cancel a job outside this study's selector/collector components")
        subprocess.run(["scancel", job_id], check=True)
        self.record(component, job_id, "cancel")
        queue.pop(job_id, None)

    def close(self):
        self.handle.close()
        self.lock.unlink(missing_ok=True)


def recover(root, plan, ids, queue, states, *, memory_gb=32, parallel_deap=6, include_directory_errors=False,
            hroch_only=False, only_task_ids=None):
    """Recover confirmed failures without changing scientific settings or healthy work."""
    retry_states = ({"hroch_namespace_error", "hroch_replacement_requested"} if hroch_only else
                    {"oom_killed", "shared_directory_error"} if include_directory_errors else {"oom_killed"})
    retries = [task for task in plan["tasks"] if task["kind"] in {"deap", "hroch"}
               and states[task["id"]][0] in retry_states and (not hroch_only or task["kind"] == "hroch")
               and (only_task_ids is None or task["id"] in only_task_ids)]
    if not retries:
        print("No eligible confirmed search failures to resubmit. Healthy jobs and completed results are unchanged.")
        return
    if any(states[task["id"]][0] != "complete" for task in plan["tasks"] if task["kind"] == "baseline"):
        raise ValueError("This recovery profile expects the baseline fits to be complete; inspect their state first")
    if hroch_only:
        from tools.hroch_namespace_compat import check
        print("Checking HROCH parsing, native prediction and pickle restoration before submission...", flush=True)
        print(json.dumps(check(), indent=2), flush=True)
    # Keep a conservative 448-GiB study reservation ceiling on the two ~488-GiB nodes.
    # Existing HROCH jobs keep their original requests; OOM retries get the larger request.
    slots = {}
    for node in ("case-hpc", "tars-hpc"):
        if hroch_only:
            # Reserve at least the existing six DEAP lanes. New HROCH attempts
            # share independent lanes within the same 448-GiB study ceiling.
            deap_memory, active_deap_memory, hroch_reserved = [], 0.0, 0.0
            for task in plan["tasks"]:
                state, job_id = states[task["id"]]
                if task["node"] != node or not state.startswith("live_") or task["kind"] not in {"deap", "hroch"}:
                    continue
                entry = queue[job_id]
                requested = entry["memory_gb"]
                if task["kind"] == "hroch":
                    hroch_reserved += requested
                else:
                    deap_memory.append(requested)
                    if entry["state"] != "PENDING":
                        active_deap_memory += requested
            deap_reserved = max(active_deap_memory, max(6, parallel_deap) * max(deap_memory, default=32)) if deap_memory else 0
            slots[node] = int((448 - hroch_reserved - deap_reserved) // memory_gb)
            needed = sum(task["node"] == node for task in retries)
            if needed and slots[node] < 1:
                raise ValueError(f"No conservative memory headroom for HROCH retries on {node}; wait for active jobs")
            slots[node] = min(needed, max(0, slots[node]))
            print(f"HROCH recovery on {node}: at most {slots[node]} new jobs x {memory_gb} GiB; "
                  f"preserving DEAP reservation {deap_reserved:g} GiB and live HROCH {hroch_reserved:g} GiB")
            continue
        reserved = 0.0
        for task in plan["tasks"]:
            if task["kind"] != "hroch" or task["node"] != node:
                continue
            state, job_id = states[task["id"]]
            if state.startswith("live_"):
                reserved += queue[job_id].get("memory_gb", memory_gb)
            elif state in retry_states:
                reserved += memory_gb
        slots[node] = min(parallel_deap, int((448 - reserved) // memory_gb))
        if slots[node] < 1:
            raise ValueError(f"Insufficient conservative memory headroom for DEAP on {node}; HROCH reservations: {reserved:g} GiB")
        print(f"Recovery on {node}: at most {slots[node]} DEAP jobs x {memory_gb} GiB; HROCH reservation {reserved:g} GiB")
    # Check every resource shape before any submission or task-directory movement.
    for task in {(item["node"], item["cpus"]): item for item in retries}.values():
        command = retry_command(root, task, memory_gb, hroch_namespace_compat=hroch_only)
        subprocess.run([argument if argument != "--parsable" else "--test-only" for argument in command], check=True)
    journal = RecoveryJournal(root, plan)
    try:
        ensure_directory(root / "tasks")
        lanes, lane_indices = {}, Counter()
        for node in ("case-hpc", "tars-hpc"):
            if hroch_only:
                lanes[node] = [[] for _ in range(slots[node])]
                continue
            active = [job_id for task in plan["tasks"] if task["kind"] == "deap" and task["node"] == node
                      for state, job_id in [states[task["id"]]] if state.startswith("live_")]
            lanes[node] = [[] for _ in range(slots[node])]
            # Existing jobs are preserved; new lanes wait for all of them if any remain live.
            if active:
                lanes[node] = [list(dict.fromkeys(active)) for _ in range(slots[node])]
        for task in sorted(retries, key=lambda item: item["kind"] != "hroch"):
            if hroch_only:
                # Recheck under the submission lock before touching failed artifacts.
                latest_ids = ledger_ids(root, plan)
                if latest_ids.get(task["id"], ids.get(task["id"])) != ids.get(task["id"]):
                    raise RuntimeError("A HROCH attempt changed since inspection; rerun read-only inspection")
                if ids.get(task["id"]) in queue_snapshot() or (root / "tasks" / task["id"] / "DONE").exists():
                    raise RuntimeError("A HROCH task became live or complete; recovery stopped without moving it")
            directory = root / "tasks" / task["id"]
            resume = task["kind"] == "deap" and (directory / "run_config.json").exists()
            if not resume:
                archive_partial(root, task)
            ensure_directory(directory)
            dependencies = ()
            if task["kind"] == "deap" or hroch_only:
                node = task["node"]
                slot = lane_indices[node] % slots[node]
                lane_indices[node] += 1
                if lanes[node][slot]:
                    dependencies = ("afterany", *lanes[node][slot])
            command = retry_command(root, task, memory_gb, dependencies, resume=resume,
                                    hroch_namespace_compat=hroch_only)
            new_id = journal.submit(task["id"], command)
            ids[task["id"]] = new_id
            states[task["id"]] = ("live_pending", new_id)
            queue[new_id] = dict(state="PENDING", reason="RecoverySubmitted", name="j2_recover_" + task["id"])
            if task["kind"] == "deap" or hroch_only:
                lanes[task["node"]][slot] = [new_id]
        for task in plan["tasks"]:
            if hroch_only:
                continue
            if task["kind"] != "select_deap" or states[task["id"]][0] == "complete":
                continue
            state, old_id = states[task["id"]]
            if state.startswith("live_") and old_id in queue and queue[old_id]["state"] != "PENDING":
                continue
            dependencies = [states[component] for component in task["depends_on"]]
            if any(state != "complete" and not state.startswith("live_") for state, _ in dependencies):
                print(f"Selector deferred: unresolved search input for {task['id']}")
                continue
            if old_id in queue:
                journal.cancel_pending(task["id"], old_id, queue)
            archive_partial(root, task)
            ensure_directory(root / "tasks" / task["id"])
            pending_ids = list(dict.fromkeys(job_id for state, job_id in dependencies if state != "complete"))
            new_id = journal.submit(task["id"], retry_command(root, task, 8,
                                   ("afterok", *pending_ids) if pending_ids else ()))
            ids[task["id"]] = new_id
            states[task["id"]] = ("live_pending", new_id)
            queue[new_id] = dict(state="PENDING", reason="RecoverySubmitted", name="j2_recover_" + task["id"])
        requirements = [task for task in plan["tasks"] if task["kind"] in {"hroch", "select_deap", "baseline"}]
        unresolved = [task for task in requirements if states[task["id"]][0] != "complete"
                      and not states[task["id"]][0].startswith("live_")]
        if unresolved:
            print("Collector remains blocked until these tasks are diagnosed/recovered:")
            for task in unresolved:
                print("  " + task["id"])
        else:
            collector = ids.get("collect")
            if collector in queue and queue[collector]["state"] != "PENDING":
                print("Existing collector is already active; it was preserved.")
            else:
                if collector in queue:
                    journal.cancel_pending("collect", collector, queue)
                prerequisites = list(dict.fromkeys(states[task["id"]][1] for task in requirements
                                                  if states[task["id"]][0] != "complete"))
                command = ["sbatch", "--parsable", "--chdir=" + str(ROOT), "--nodelist=case-hpc",
                           "--job-name=j2_collect_recovery", f"--output={root}/logs/collect-recovery-%j.out",
                           f"--error={root}/logs/collect-recovery-%j.err"]
                if prerequisites:
                    command.append("--dependency=afterok:" + ":".join(prerequisites))
                command += [str(ROOT / "src/experiments/grouped_cv/slurm/collect.sbatch"),
                            str(ROOT), sys.executable, str(root)]
                ids["collect"] = journal.submit("collect", command)
        print(f"Recovery ledger: {journal.path}")
    finally:
        journal.close()


def replace_unpatched_hroch(root, plan, job_ids, *, memory_gb=32, parallel_deap=6, dry_run=False):
    """Replace explicitly selected unpatched attempts after proving their study scope.

Native HROCH search cannot resume. This operation deliberately cancels only
the selected old attempts, then restarts them with the namespace fix. A durable
request makes cancellation/submission interruptions recoverable without treating
an arbitrary terminated process as a known namespace failure.
    """
    if not job_ids or any(not value.isdigit() for value in job_ids):
        raise ValueError("Specify numeric HROCH job IDs from this study")
    ids, queue = ledger_ids(root, plan), queue_snapshot()
    targets = []
    for job_id in dict.fromkeys(job_ids):
        task = next((task for task in plan["tasks"] if task["kind"] == "hroch" and ids.get(task["id"]) == job_id), None)
        if task is None:
            path = root / "recovery" / "replacements" / f"{job_id}.json"
            if path.exists():
                previous = json.loads(path.read_text(encoding="utf-8"))
                original_task = next((item for item in plan["tasks"] if item["id"] == previous.get("task_id")), None)
                if original_task and replacement_request(root, plan, original_task, job_id):
                    print(f"Preserved newer attempt for {original_task['id']}: {ids.get(original_task['id'])}")
                    continue
            raise ValueError(f"Job {job_id} is not a current HROCH attempt in this study")
        state, _ = classify(root, plan, task, ids, queue)
        if state == "complete":
            print(f"Preserved completed task: {task['id']}")
            continue
        record = replacement_request(root, plan, task, job_id)
        if job_id in queue:
            response = subprocess.run(["scontrol", "write", "batch_script", job_id, "-"],
                                      capture_output=True, text=True, check=True)
            script = response.stdout
            if "--hroch-namespace-compat" in script:
                print(f"Preserved already patched HROCH job: {job_id} ({task['id']})")
                continue
            if not all(token in script for token in ("recover_job2.py", str(root), "--run-task " + task["id"])):
                raise ValueError(f"Job {job_id} does not match the reviewed unpatched worker command")
            record = {"study_fingerprint": plan["fingerprint"], "task_id": task["id"], "job_id": job_id,
                      "reason": "replace_unpatched_hroch", "requested_utc": now(),
                      "batch_script_sha256": hashlib.sha256(script.encode("utf-8")).hexdigest()}
        elif record is None and state != "hroch_namespace_error":
            raise ValueError(f"Job {job_id} has an unexplained termination; inspect its log before replacement")
        elif record is None:
            record = {"study_fingerprint": plan["fingerprint"], "task_id": task["id"], "job_id": job_id,
                      "reason": "replace_unpatched_hroch", "requested_utc": now(), "confirmed_namespace_failure": True}
        targets.append((task, job_id, record))
    if not targets:
        print("No selected unpatched HROCH attempts remain to replace.")
        return
    print("Selected HROCH searches will restart from the beginning; native state cannot resume:")
    for task, job_id, _ in targets:
        print(f"  {job_id}: {task['id']}")
    if dry_run:
        print("Dry run: no jobs cancelled or submitted and no files changed.")
        return
    from tools.hroch_namespace_compat import check
    print("Checking compatibility before cancelling any selected attempt...", flush=True)
    print(json.dumps(check(), indent=2), flush=True)
    # Validate Slurm acceptance before deliberately stopping an expensive search.
    for task in {(task["node"], task["cpus"]): task for task, _, _ in targets}.values():
        command = retry_command(root, task, memory_gb, hroch_namespace_compat=True)
        subprocess.run(["--test-only" if item == "--parsable" else item for item in command], check=True)
    journal = RecoveryJournal(root, plan)
    try:
        current_ids, current_queue = ledger_ids(root, plan), queue_snapshot()
        for task, job_id, _ in targets:
            if current_ids.get(task["id"]) != job_id or (root / "tasks" / task["id"] / "DONE").exists():
                raise RuntimeError("A selected attempt changed or completed; inspect again before replacement")
        for task, job_id, record in targets:
            directory = root / "recovery" / "replacements"
            ensure_directory(directory)
            atomic_json(directory / f"{job_id}.json", record)
            if job_id in current_queue:
                response = subprocess.run(["scancel", job_id], capture_output=True, text=True)
                if response.returncode and job_id in queue_snapshot():
                    raise RuntimeError(f"Cannot stop selected HROCH job {job_id}: {response.stderr}")
                journal.record(task["id"], job_id, "cancel")
                print(f"Cancellation requested for unpatched HROCH job: {job_id}", flush=True)
    finally:
        journal.close()
    # Never archive an attempt until Slurm has finished its cancellation.
    selected_ids = {job_id for _, job_id, _ in targets}
    for attempt in range(31):
        queue = queue_snapshot()
        if not selected_ids.intersection(queue):
            break
        if attempt == 30:
            raise RuntimeError("Selected jobs are still stopping. Rerun --replace-hroch with the same IDs; artifacts are preserved")
        time.sleep(2)
    plan = load(root)
    ids = ledger_ids(root, plan)
    states = inspect_study(root, plan, ids, queue)
    recover(root, plan, ids, queue, states, memory_gb=memory_gb, parallel_deap=parallel_deap,
            hroch_only=True, only_task_ids={task["id"] for task, _, _ in targets})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit-oom", action="store_true", help="Retry confirmed OOM failures and repair known dependencies")
    mode.add_argument("--submit-failed", action="store_true", help="Retry confirmed OOM and shared-directory failures")
    mode.add_argument("--submit-hroch", action="store_true", help="Retry only confirmed HROCH namespace errors with a compatibility fix")
    mode.add_argument("--check-hroch", action="store_true", help="Check the HROCH compatibility fix on tiny synthetic data; submit nothing")
    mode.add_argument("--replace-hroch", nargs="+", metavar="JOBID", help="Cancel only selected unpatched HROCH attempts and restart them with the fix")
    mode.add_argument("--run-task", help="Compute-node wrapper: ensure visible directories and run the frozen worker")
    parser.add_argument("--resume-task", action="store_true", help="Compute-node wrapper only: resume compatible DEAP state")
    parser.add_argument("--hroch-namespace-compat", action="store_true", help="Compute-node wrapper only: repair HROCH exec namespaces")
    parser.add_argument("--memory-gb", type=int, default=32)
    parser.add_argument("--max-deap-per-node", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true", help="With --replace-hroch only: inspect selected jobs without cancelling or submitting")
    args = parser.parse_args()
    if args.memory_gb < 32 or not 1 <= args.max_deap_per_node <= 6:
        parser.error("Require memory>=32 GB and 1..6 concurrent recovered DEAP jobs per node")
    root = args.study_dir.resolve()
    if args.dry_run and not args.replace_hroch:
        parser.error("--dry-run requires --replace-hroch")
    if args.run_task:
        run_frozen_task(root, args.run_task, resume=args.resume_task, hroch_namespace_compat=args.hroch_namespace_compat)
        return
    if args.resume_task:
        parser.error("--resume-task requires --run-task")
    if args.hroch_namespace_compat:
        parser.error("--hroch-namespace-compat requires --run-task")
    plan = load(root)
    if args.check_hroch:
        from tools.hroch_namespace_compat import check
        print(json.dumps(check(), indent=2))
        load(root)
        return
    if args.replace_hroch:
        replace_unpatched_hroch(root, plan, args.replace_hroch, memory_gb=args.memory_gb,
                                parallel_deap=args.max_deap_per_node, dry_run=args.dry_run)
        load(root)
        return
    ids, queue = ledger_ids(root, plan), queue_snapshot()
    states = inspect_study(root, plan, ids, queue)
    if args.submit_oom or args.submit_failed or args.submit_hroch:
        recover(root, plan, ids, queue, states, memory_gb=args.memory_gb, parallel_deap=args.max_deap_per_node,
                include_directory_errors=args.submit_failed, hroch_only=args.submit_hroch)
        load(root)  # Code, package versions, folds and scientific settings must remain unchanged.
    else:
        print("Read-only inspection. --submit-failed retries OOM/directory failures; "
              "--submit-hroch retries confirmed HROCH namespace errors with a process-local fix.")


if __name__ == "__main__":
    main()
