"""Submit all symbolic searches first, then nested baselines and dependent collection."""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.experiments.grouped_cv.settings import NODES
from src.experiments.grouped_cv.study import load, prepare
from src.paths import OUTPUTS_DIR, SRC_DIR

SLURM = Path(__file__).resolve().parent / "slurm"


def command_plan(root, plan, *, job_ids=None):
    """Build commands as argument lists; job placeholders resolve only after submission."""
    job_ids = job_ids or {}
    common = ["sbatch", "--parsable", "--chdir", str(SRC_DIR.parent), "--hint=nomultithread"]
    jobs = []
    for kind in ("hroch", "deap", "select_deap"):
        for task in plan["tasks"]:
            if task["kind"] != kind:
                continue
            command = common + [f"--job-name=j2_{task['id']}", f"--nodelist={task['node']}",
                                f"--cpus-per-task={task['cpus']}", "--mem=8G",
                                f"--output={root}/logs/{task['id']}-%j.out", f"--error={root}/logs/{task['id']}-%j.err"]
            if kind == "select_deap":
                command.append("--dependency=afterok:" + ":".join(job_ids.get(item, "{" + item + "}") for item in task["depends_on"]))
            command += [str(SLURM / "task.sbatch"), str(SRC_DIR.parent), sys.executable, str(root), task["id"]]
            jobs.append((task["id"], command))
    for node in NODES:
        count = sum(task["kind"] == "baseline" and task["node"] == node for task in plan["tasks"])
        jobs.append(("baselines_" + node, common + [f"--job-name=j2_baselines_{node}", f"--nodelist={node}",
                     "--cpus-per-task=1", "--mem=4G", f"--array=0-{count - 1}%8",
                     f"--output={root}/logs/baselines-{node}-%A_%a.out", f"--error={root}/logs/baselines-{node}-%A_%a.err",
                     str(SLURM / "baseline_array.sbatch"), str(SRC_DIR.parent), sys.executable, str(root), node]))
    dependencies = [task["id"] for task in plan["tasks"] if task["kind"] in {"hroch", "select_deap"}]
    dependencies.extend("baselines_" + node for node in NODES)
    jobs.append(("collect", common + ["--job-name=j2_collect", "--nodelist=case-hpc",
                 "--dependency=afterok:" + ":".join(job_ids.get(item, "{" + item + "}") for item in dependencies),
                 f"--output={root}/logs/collect-%j.out", f"--error={root}/logs/collect-%j.err",
                 str(SLURM / "collect.sbatch"), str(SRC_DIR.parent), sys.executable, str(root)]))
    return jobs


def submit(root, *, dry_run=False):
    root = Path(root).resolve()
    plan = load(root)
    if plan["smoke_test"]:
        raise ValueError("The production launcher refuses a smoke study")
    ledger = root / "jobs.tsv"
    if ledger.exists():
        raise FileExistsError(f"Submission ledger exists; do not duplicate jobs. Inspect {ledger}")
    (root / "logs").mkdir(exist_ok=True)
    commands = command_plan(root, plan)
    if dry_run:
        for name, command in commands:
            print(name + ": " + " ".join(command))
        print("Dry run: no jobs submitted. The study inputs and code are frozen.")
        return
    for executable in ("sbatch", "scontrol"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Missing {executable}; submit from the Slurm login server")
    # Import the native library on this server before submitting any long jobs.
    from src.experiments.grouped_cv.hroch_compat import CompatibleSymbolicRegressor
    CompatibleSymbolicRegressor(**plan["hroch_settings"])
    # Validate each request shape on both nodes before any real submission.
    for node in NODES:
        subprocess.run(["scontrol", "show", "node", node], check=True)
        for cpus, memory in ((1, "8G"), (3, "8G"), (1, "4G")):
            subprocess.run(["sbatch", "--test-only", "--nodelist=" + node, f"--cpus-per-task={cpus}",
                            "--mem=" + memory, "--hint=nomultithread", str(SLURM / "task.sbatch"),
                            str(SRC_DIR.parent), sys.executable, str(root), "preflight"], check=True)
    job_ids = {}
    with ledger.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("submitted_utc", "component", "job_id", "study_fingerprint"), delimiter="\t")
        writer.writeheader()
        for name, _ in commands:
            command = dict(command_plan(root, plan, job_ids=job_ids))[name]
            if any("{" in value for value in command):
                raise ValueError("Unresolved job dependencies")
            result = subprocess.run(command, check=True, capture_output=True, text=True)
            job_id = result.stdout.strip().split(";", 1)[0]
            if not job_id.isdigit():
                raise RuntimeError(f"Submission response is uncertain for {name}; inspect squeue and {ledger} before retrying")
            job_ids[name] = job_id
            writer.writerow(dict(submitted_utc=datetime.now(timezone.utc).isoformat(), component=name,
                                 job_id=job_id, study_fingerprint=plan["fingerprint"]))
            handle.flush()
            os.fsync(handle.fileno())
            print(f"Submitted {name}: {job_id}", flush=True)
    print(f"Ledger: {ledger}")
    print(f"Progress: python -m src.experiments.grouped_cv.report_study --study-dir {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path)
    parser.add_argument("--generations", type=int, choices=(2500, 5000), default=5000)
    parser.add_argument("--dry-run", action="store_true", help="Freeze inputs and print commands without submitting")
    args = parser.parse_args()
    root = args.study_dir or OUTPUTS_DIR / "grouped_cv" / datetime.now(timezone.utc).strftime("job2_%Y%m%dT%H%M%SZ")
    if not (root / "study.json").exists():
        prepare(root, generations=args.generations)
    else:
        plan = load(root)
        if plan["generations"] != args.generations:
            parser.error("The requested budget differs from this frozen study")
    if args.generations == 2500:
        print("Reduced budget: the supervisor's plan requires notifying him of the uniform 2,500-generation budget.")
    submit(root, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
