"""Optimize pending Job-2 reservations and resource dependencies without restarting jobs."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.monitor_job2 import duration, estimate_work, forecast, snapshot
from tools.recover_job2 import RecoveryJournal, ledger_ids, load, memory_in_gb
from src.utils.artifact_integrity import atomic_json

TARGET_GIB = {"deap": 24, "hroch": 4, "select_deap": 8, "collect": 8}
NODES = ("case-hpc", "tars-hpc")
ACTIVE = {"RUNNING", "COMPLETING", "CONFIGURING"}


def now():
    return datetime.now(timezone.utc).isoformat()


def dependencies(value):
    value = value.strip()
    if value in {"", "0", "NULL", "(null)", "N/A"}:
        return []
    result = []
    for clause in value.split(","):
        fields = re.sub(r"\((?:unfulfilled|fulfilled)\)", "", clause).split(":")
        if fields[0] not in {"afterany", "afterok"} or len(fields) < 2:
            raise ValueError(f"Unsupported dependency; preserved for manual inspection: {value}")
        if any(not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", job) for job in fields[1:]):
            raise ValueError(f"Unsupported dependency IDs: {value}")
        result.append((fields[0], fields[1:]))
    return result


def expression(success=(), resource=()):
    success, resource = set(success), set(resource) - set(success)
    return ",".join(kind + ":" + ":".join(sorted(values))
                    for kind, values in (("afterok", success), ("afterany", resource)) if values)


def live_queue():
    from tools.monitor_job2 import seconds
    result = subprocess.run(["squeue", "--noheader", "--array", "--user", os.environ.get("USER") or __import__("getpass").getuser(),
        "--format=%i|%T|%R|%M|%l|%E|%m|%j|%N"], capture_output=True, text=True, check=True, timeout=30)
    queue = {}
    for line in result.stdout.splitlines():
        job, state, reason, elapsed, limit, dep, memory, name, node = [part.strip() for part in line.split("|", 8)]
        queue[job] = dict(state=state, reason=reason.strip("()"), elapsed=seconds(elapsed), limit=seconds(limit),
            dependency_text=dep, dependencies=re.findall(r"\b[0-9]+(?:_[0-9]+)?\b", dep),
            memory_gb=memory_in_gb(memory), name=name, node=node)
    return queue


def read_state(root, *, allowed_holds=()):
    checked = load(root)
    queue = live_queue()
    plan, rows = snapshot(root, queue)
    if plan["fingerprint"] != checked["fingerprint"]:
        raise ValueError("Study changed during inspection")
    for row in rows:
        task, q = row["task"], row["q"]
        if task["kind"] == "baseline" and row["state"] != "complete":
            raise ValueError("This optimization requires the baseline fits to be complete")
        if row["state"] not in {"complete", "live_pending", "live_running", "live_completing", "live_configuring"}:
            raise ValueError(f"Resolve {task['id']} before optimization: {row['state']}")
        if q:
            expected = {"j2_collect", "j2_collect_recovery"} if task["kind"] == "collect" else {
                "j2_" + task["id"], "j2_recover_" + task["id"]}
            if q["name"] not in expected:
                raise ValueError(f"Unexpected job identity for {task['id']}: {row['job']}")
            node = task.get("node", "case-hpc")
            if q["state"] in ACTIVE and q["node"] != node:
                raise ValueError(f"Unexpected allocated node for {task['id']}")
            if q["state"] == "PENDING" and q["reason"].startswith("JobHeld") and row["job"] not in allowed_holds:
                raise ValueError(f"Preserving pre-existing hold on job {row['job']}")
    estimate_work(plan, rows)
    return plan, rows, queue


def build_plan(plan, rows, *, memory_budget=448, core_budget=63):
    """Assign reusable memory/core tokens; resource edges remain safe if timings change."""
    by_id = {row["task"]["id"]: row for row in rows}
    by_job = {row["job"]: row for row in rows if row["job"]}
    pools = {node: {"memory": [(0.0, "")] * memory_budget, "cores": [(0.0, "")] * core_budget} for node in NODES}
    finish = {name: 0.0 for name, row in by_id.items() if row["state"] == "complete"}
    pending = {}
    for name, row in by_id.items():
        task, q = row["task"], row["q"]
        node = task.get("node", "case-hpc")
        if node not in pools:
            raise ValueError(f"Unsupported node: {node}")
        if q and q["state"] in ACTIVE:
            end = 0.0 if row["state"] == "complete" else row["remaining"]
            if end is None:
                raise ValueError(f"No usable production timing for {name}")
            finish[name] = end
            for resource, count in (("memory", math.ceil(q["memory_gb"])), ("cores", task.get("cpus", 1))):
                slots = [index for index, (_, owner) in enumerate(pools[node][resource]) if not owner]
                if count <= 0 or len(slots) < count:
                    raise ValueError(f"Current allocations exceed the {resource} budget on {node}")
                for index in slots[:count]:
                    pools[node][resource][index] = (end, row["job"])
        elif row["state"] != "complete":
            if not q or q["state"] != "PENDING" or task["kind"] not in TARGET_GIB:
                raise ValueError(f"Only pending study jobs can be optimized: {name}")
            if row["remaining"] is None:
                raise ValueError(f"Waiting for production generation measurements for {name}")
            pending[name] = row

    # Validate that only resource-only edges will be replaced; successful scientific
    # prerequisites are rebuilt from the frozen task identities and latest job IDs.
    for name, row in pending.items():
        scientific = {by_id[parent]["job"] for parent in row["task"].get("depends_on", [])}
        for kind, jobs in dependencies(row["q"].get("dependency_text", "")):
            for job in jobs:
                members = [other for other in rows if other["job"] and other["job"].startswith(job + "_")]
                completed_array = bool(members) and all(other["state"] == "complete" for other in members)
                if job not in by_job and not completed_array:
                    raise ValueError(f"Preserving dependency outside the study: {name} -> {job}")
                if kind == "afterok" and job not in scientific and not completed_array:
                    raise ValueError(f"Preserving undeclared success dependency: {name} -> {job}")

    changes = []
    while pending:
        candidates = []
        for name, row in pending.items():
            task = row["task"]
            parents = task.get("depends_on", [])
            if any(parent not in finish for parent in parents):
                continue
            node, memory, cores = task.get("node", "case-hpc"), TARGET_GIB[task["kind"]], task.get("cpus", 1)
            chosen = {resource: sorted(range(len(pools[node][resource])), key=lambda index: pools[node][resource][index])[:count]
                      for resource, count in (("memory", memory), ("cores", cores))}
            if len(chosen["memory"]) != memory or len(chosen["cores"]) != cores:
                raise ValueError(f"Task {name} cannot fit the node budgets")
            tokens = [pools[node][resource][index] for resource, indexes in chosen.items() for index in indexes]
            start = max([finish[parent] for parent in parents] + [value for value, _ in tokens] + [0])
            candidates.append((start, -row["remaining"], name, chosen, tokens))
        if not candidates:
            raise ValueError("Scientific task dependencies contain a cycle or missing parent")
        start, _, name, chosen, tokens = min(candidates, key=lambda value: value[:3])
        row = pending.pop(name)
        task, job = row["task"], row["job"]
        node, memory = task.get("node", "case-hpc"), TARGET_GIB[task["kind"]]
        success = {by_id[parent]["job"] for parent in task.get("depends_on", [])
                   if by_id[parent]["state"] != "complete" or by_id[parent]["q"]}
        owners = {owner for _, owner in tokens if owner}
        base = expression(success)
        new_dependency = expression(success, owners)
        end = finish[name] = start + row["remaining"]
        for resource, indexes in chosen.items():
            for index in indexes:
                pools[node][resource][index] = (end, job)
        changes.append(dict(task_id=name, job_id=job, node=node, cores=task.get("cpus", 1),
            old_memory_mib=round(row["q"]["memory_gb"] * 1024), new_memory_mib=memory * 1024,
            old_dependency=expression(*dependency_sets(row["q"].get("dependency_text", ""))),
            base_dependency=base, new_dependency=new_dependency, modeled_start=start, modeled_finish=end))
    return changes, finish.get("collect", 0)


def dependency_sets(value):
    success, resource = set(), set()
    for kind, jobs in dependencies(value):
        (success if kind == "afterok" else resource).update(jobs)
    return success, resource


def control(*args):
    subprocess.run(["scontrol", *args], check=True, capture_output=True, text=True, timeout=30)


def updates(changes, memory_key, dependency_key, journal):
    groups = defaultdict(list)
    for change in changes:
        groups[(change[memory_key], change[dependency_key])].append(change)
    for (memory, dependency), members in groups.items():
        control("update", "JobId=" + ",".join(item["job_id"] for item in members),
                f"MinMemoryNode={memory}", "Dependency=" + dependency)
        for item in members:
            journal.record(item["task_id"], item["job_id"], "update_pending")


def release(changes, journal, *, include_started=False):
    queue = live_queue()
    held = [item for item in changes if (
        queue.get(item["job_id"], {}).get("state") == "PENDING" and queue[item["job_id"]]["reason"] == "JobHeldUser")
        or (include_started and queue.get(item["job_id"], {}).get("state") in ACTIVE)]
    # One ID per command also works with older scontrol list syntaxes.
    for item in held:
        control("release", item["job_id"])
        journal.record(item["task_id"], item["job_id"], "release")


def restore(root, receipt, journal):
    if receipt["phase"] == "holding":
        # A partial hold or a job-start race happened before any resource update.
        # A hold can set priority zero on a job that started just before the RPC.
        # Release only resets that priority; it never resizes or restarts its processes.
        release(receipt["changes"], journal, include_started=True)
        return
    queue = live_queue()
    ids = ledger_ids(root, load(root))
    pending = []
    for original in receipt["changes"]:
        job = original["job_id"]
        if queue.get(job, {}).get("state") != "PENDING":
            continue
        if ids.get(original["task_id"]) != job or queue[job]["reason"] != "JobHeldUser":
            raise RuntimeError(f"Job {job} changed or is not held; preserving it for inspection")
        item = dict(original)
        success, resource = dependency_sets(item["old_dependency"])
        resource.intersection_update(queue)
        item["old_dependency"] = expression(success, resource)
        pending.append(item)
    # Remove new resource edges first so restoring the original DAG cannot create cycles.
    updates(pending, "old_memory_mib", "base_dependency", journal)
    updates(pending, "old_memory_mib", "old_dependency", journal)
    release(pending, journal)


def verify(changes):
    queue = live_queue()
    for item in changes:
        q = queue.get(item["job_id"], {})
        if q.get("state") != "PENDING" or q.get("reason") != "JobHeldUser":
            raise RuntimeError(f"Job {item['job_id']} is no longer held and pending")
        if abs(q["memory_gb"] * 1024 - item["new_memory_mib"]) > 0.01:
            raise RuntimeError(f"Memory update was not confirmed for {item['job_id']}")
        wanted = dependency_sets(item["new_dependency"])
        actual = dependency_sets(q.get("dependency_text", ""))
        for want, have in zip(wanted, actual):
            if not have.issubset(want) or not (want & queue.keys()).issubset(have):
                raise RuntimeError(f"Dependency update was not confirmed for {item['job_id']}")


def show(changes, before, after):
    print(f"Pending jobs to optimize: {len(changes)}; running jobs keep their current allocations.")
    print("Per-node budgets: 63 physical cores and 448 GiB, including selectors and collector.")
    print(f"{'Job':<10} {'Task':<38} {'RAM GiB':>12} {'Modeled start':>18}")
    for item in changes:
        memory = f"{item['old_memory_mib'] / 1024:g}->{item['new_memory_mib'] / 1024:g}"
        print(f"{item['job_id']:<10} {item['task_id']:<38} {memory:>12} {duration(item['modeled_start']):>18}")
    print("Current modeled remaining time: " + duration(before))
    print("Optimized modeled remaining time: " + duration(after))
    print("Timing is approximate; additional cluster queueing and future rate changes are unknown.")


def reclaim_optimizer_lock(root, receipt):
    """Reclaim only this optimizer's recorded lock after its local process has exited."""
    lock = root / "recovery/LOCK"
    if not lock.exists():
        return
    owner = receipt.get("owner")
    if not owner or lock.read_text(encoding="utf-8") != json.dumps(owner, sort_keys=True):
        raise RuntimeError("Another recovery owns the study lock; preserving it")
    if owner["host"] != socket.gethostname():
        raise RuntimeError(f"Run --recover on {owner['host']} to check the interrupted optimizer process")
    if os.name != "posix":
        raise RuntimeError("Interrupted Slurm optimizer locks must be checked on the Linux login host")
    try:
        os.kill(owner["pid"], 0)
    except ProcessLookupError:
        lock.unlink()
    else:
        raise RuntimeError("The recorded optimizer process is still alive; preserving its lock")


def apply(root):
    plan = load(root)
    pointer = root / "recovery/pending_optimization_in_progress.json"
    if pointer.exists():
        raise RuntimeError("An interrupted optimization exists. Run this helper with --recover first")
    journal = RecoveryJournal(root, plan)
    receipt = None
    history = None
    try:
        plan, rows, _ = read_state(root)
        changes, after = build_plan(plan, rows)
        show(changes, forecast(rows)[0], after)
        if not changes:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        history = root / "recovery" / f"pending_optimization_{stamp}.json"
        owner = dict(pid=os.getpid(), host=socket.gethostname(), token=uuid.uuid4().hex)
        journal.lock.write_text(json.dumps(owner, sort_keys=True), encoding="utf-8")
        receipt = dict(study_fingerprint=plan["fingerprint"], created_utc=now(), phase="holding", changes=changes, owner=owner)
        atomic_json(pointer, receipt)
        atomic_json(history, receipt)
        for item in changes:
            control("uhold", item["job_id"])
            journal.record(item["task_id"], item["job_id"], "hold")
        held = {item["job_id"] for item in changes}
        _, refreshed, _ = read_state(root, allowed_holds=held)
        current = {row["task"]["id"]: row for row in refreshed}
        for item in changes:
            row = current[item["task_id"]]
            if row["job"] != item["job_id"] or row["q"].get("state") != "PENDING" or row["q"].get("reason") != "JobHeldUser":
                raise RuntimeError("A pending job changed during holding; active processes will be preserved")
        # Holding does not stop running jobs. Replan against the fresh allocation snapshot.
        replanned, _ = build_plan(plan, refreshed)
        by_job = {item["job_id"]: item for item in replanned}
        for item in changes:
            for key in ("base_dependency", "new_dependency", "modeled_start", "modeled_finish"):
                item[key] = by_job[item["job_id"]][key]
        receipt["phase"] = "updating"
        atomic_json(pointer, receipt)
        updates(changes, "new_memory_mib", "base_dependency", journal)
        updates(changes, "new_memory_mib", "new_dependency", journal)
        verify(changes)
        load(root)
        receipt["phase"] = "ready_to_release"
        atomic_json(pointer, receipt)
        release(changes, journal)
        receipt["phase"], receipt["finished_utc"] = "complete", now()
        atomic_json(history, receipt)
        pointer.unlink()
        print("PENDING_OPTIMIZATION_APPLIED: jobs released; active searches and frozen protocol preserved.")
    except BaseException:
        if receipt is not None and receipt["phase"] != "ready_to_release":
            try:
                restore(root, receipt, journal)
                receipt["phase"] = "rolled_back"
                atomic_json(history, receipt)
                pointer.unlink(missing_ok=True)
                print("Pending changes restored after interruption. Training jobs continue.")
            except BaseException:
                print(f"Pending jobs may remain held. Run --recover. Receipt: {pointer}", file=sys.stderr)
        elif receipt is not None:
            print("Updates verified; release was interrupted. Run --recover to release remaining held jobs.", file=sys.stderr)
        raise
    finally:
        journal.close()


def recover_interrupted(root):
    plan = load(root)
    pointer = root / "recovery/pending_optimization_in_progress.json"
    receipt = json.loads(pointer.read_text(encoding="utf-8"))
    if receipt["study_fingerprint"] != plan["fingerprint"]:
        raise ValueError("Optimization receipt belongs to a different study")
    reclaim_optimizer_lock(root, receipt)
    journal = RecoveryJournal(root, plan)
    try:
        if receipt["phase"] == "ready_to_release":
            release(receipt["changes"], journal)
            receipt["phase"] = "complete"
        else:
            restore(root, receipt, journal)
            receipt["phase"] = "rolled_back"
        atomic_json(root / "recovery" / ("pending_optimization_recovered_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + ".json"), receipt)
        pointer.unlink()
        print("Interrupted pending optimization reconciled. Training jobs continue.")
    finally:
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("src/outputs/grouped_cv/job2_revision"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--apply", action="store_true", help="Update only pending study jobs in place")
    mode.add_argument("--recover", action="store_true", help="Reconcile a recorded interrupted optimizer")
    args = parser.parse_args()
    root = args.study_dir.resolve()
    if args.recover:
        recover_interrupted(root)
    elif args.apply:
        apply(root)
    else:
        plan, rows, _ = read_state(root)
        changes, eta = build_plan(plan, rows)
        show(changes, forecast(rows)[0], eta)
        print("Read-only plan. Add --apply to update pending jobs without restarting running searches.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print((error.stderr or error.stdout or str(error)).strip(), file=sys.stderr)
        raise SystemExit(error.returncode)
