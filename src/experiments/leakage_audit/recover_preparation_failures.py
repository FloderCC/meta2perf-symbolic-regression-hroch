"""Recover confirmed categorical-missing preparation failures without changing frozen source.

Default inspection is read-only. --submit retries only the confirmed failed
preparations, submits replacement classifier arrays/collector, and removes only
their confirmed blocked predecessors from Slurm. Completed artifacts are retained.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.experiments.leakage_audit import evaluate_train_only as job
from src.experiments.leakage_audit import preprocessing

PATCH_ID = "train-only-categorical-missing-v1"
EXPECTED_ERROR = "TypeError: '<' not supported between instances of 'float' and 'str'"
EXPECTED_ERRORS = {EXPECTED_ERROR, "TypeError: '<' not supported between instances of 'str' and 'float'"}
SOURCE_NAME = "src/experiments/leakage_audit/preprocessing.py"
RECOVERY_DIRECTORY = "recovery/categorical_missing_v1"


def patch_info(plan):
    return dict(patch_id=PATCH_ID, helper_path=str(Path(__file__).resolve()),
        helper_sha256=job.common.file_sha256(Path(__file__)),
        frozen_preprocessing_sha256=plan["code_sha256"][SOURCE_NAME], scope="current_process_only",
        policy="Missing category observed in training is a distinct last code; unseen missing/test categories use -1. Literal labels are not merged with missing values.")


def install_patch(info):
    """Preserve all old behavior except the confirmed pandas-3 missing-category error."""
    cls = preprocessing.TrainingPreprocessor
    installed = getattr(cls, "_categorical_missing_patch_id", None)
    if installed:
        if installed != PATCH_ID:
            raise ValueError("An incompatible preprocessing patch is already installed")
        return
    original_fit, original_transform, original_record = cls.fit, cls.transform, cls.record

    def fit(self, X):
        prepared = X.copy()
        markers, categories = {}, {}
        for column in X.columns:
            if X[column].dtype.kind in "if":
                continue
            values = X[column].astype(str)
            if not values.isna().any():
                continue
            labels = sorted(values.loc[values.notna()].unique().tolist())
            marker = "__MISSING_CATEGORY__"
            while marker in labels:
                marker += "_"
            prepared[column] = values.fillna(marker)
            markers[column], categories[column] = marker, [*labels, marker]
        original_fit(self, prepared)
        for column, labels in categories.items():
            self.categories[column] = labels
        self._categorical_missing_markers = markers
        return self

    def transform(self, X):
        result, unknown = original_transform(self, X)
        for column, marker in getattr(self, "_categorical_missing_markers", {}).items():
            values = X[column].astype(str)
            missing = values.isna()
            # A real test label equal to the internal marker is still unseen.
            collision = values.eq(marker).fillna(False) & ~missing
            result.loc[missing, column] = len(self.categories[column]) - 1
            result.loc[collision, column] = -1
            unknown[column] = unknown[column] - int(missing.sum()) + int(collision.sum())
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("Patched preprocessing produced invalid features")
        return result, unknown

    def record(self):
        result = original_record(self)
        markers = getattr(self, "_categorical_missing_markers", {})
        if markers:
            result["categorical_missing_compatibility"] = {**info, "missing_markers": markers}
        return result

    cls.fit, cls.transform, cls.record = fit, transform, record
    cls._categorical_missing_patch_id = PATCH_ID


def inspect(root):
    plan = job.load(root)  # Original code/input/package fingerprints must match.
    units = {unit["id"]: unit for unit in plan["units"]}
    failed, completed = [], []
    for task in plan["tasks"]:
        directory = root / "tasks" / task["id"]
        if (directory / "DONE").exists():
            job.verify_task(root, plan, task)
            completed.append(task["id"])
            continue
        if not (directory / "FAILED").exists():
            if (directory / "task.json").exists():
                raise ValueError("A task may still be running; inspect Slurm before recovery")
            if task["kind"] != "classify":
                raise ValueError("An unstarted reference/preparation task requires separate diagnosis")
            continue
        if task["kind"] != "describe" or (directory / "LOCK").exists():
            raise ValueError("Only unlocked, confirmed preparation failures are eligible")
        log_path = directory / "run.log"
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        final_line = log.rstrip().splitlines()[-1] if log.rstrip() else ""
        if final_line not in EXPECTED_ERRORS or "self.categories[column] = sorted(" not in log:
            raise ValueError("Unrecognized preparation failure: " + task["id"])
        record = job.common.read_json(directory / "task.json")
        if record["study_fingerprint"] != plan["fingerprint"] or record["task"] != task:
            raise ValueError("Failed preparation identity differs from the original study")
        unit = units[task["unit"]]
        failed.append(dict(task=task, dataset=unit["dataset"],
            original_task_json_sha256=job.common.file_sha256(directory / "task.json"),
            original_log_sha256=job.common.file_sha256(log_path)))
    if not any(task["id"] == "freeze_predictors" for task in plan["tasks"] if task["id"] in completed):
        raise ValueError("The original frozen reference must be complete before recovery")
    if not failed:
        raise ValueError("No eligible failures; inspect an existing recovery ledger rather than submitting duplicates")
    for item in failed:
        print("CONFIRMED_PREPARATION_FAILURE:", item["task"]["id"], item["dataset"])
    print(f"RECOVERY_INSPECTION: eligible={len(failed)}; completed_preserved={len(completed)}; no submission")
    return plan, failed, completed


def queue_rows():
    result = subprocess.run(["squeue", "--noheader", "--user", os.environ.get("USER", ""),
        "--format=%i|%j|%T|%r"], check=True, capture_output=True, text=True, timeout=30)
    rows = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = line.strip().split("|", 3)
        if len(fields) != 4:
            raise ValueError("Unrecognized squeue response")
        match = re.match(r"^(\d+)", fields[0])
        if not match:
            raise ValueError("Unrecognized Slurm identifier")
        rows.append(dict(job_id=match.group(1), name=fields[1], state=fields[2], reason=fields[3]))
    return rows


def blocked_predecessors(root, plan, rows):
    result = {}
    with (root / "jobs.tsv").open(encoding="utf-8", newline="") as handle:
        original = list(csv.DictReader(handle, delimiter="\t"))
    for record in original:
        if record["study_fingerprint"] != plan["fingerprint"]:
            raise ValueError("Original submission ledger differs from this study")
        component = record["component"]
        matches = [row for row in rows if row["job_id"] == record["job_id"]]
        if component == "freeze" or component.startswith("describe_"):
            if any(row["state"] in {"RUNNING", "COMPLETING", "PENDING", "CONFIGURING"} for row in matches):
                raise ValueError("An original reference/preparation allocation is still live")
            continue
        if component not in {"classify_case-hpc", "classify_tars-hpc", "collect"}:
            raise ValueError("Unknown component in original leakage ledger")
        expected_name = "j4_collect" if component == "collect" else "j4_" + component
        if not matches:
            # May already have been cancelled or purged; no destructive action.
            continue
        if not all(row["state"] == "PENDING" and row["reason"] == "DependencyNeverSatisfied"
                   and row["name"] == expected_name for row in matches):
            raise ValueError("An original downstream job is not confirmed blocked: " + record["job_id"])
        result[component] = record["job_id"]
    return result


def commands(root, plan, manifest, recovery, ids=None):
    ids = ids or {}
    result = []
    base = ["sbatch", "--parsable", "--partition=cpuPartition", "--nodes=1", "--ntasks=1", "--cpus-per-task=1",
            "--hint=nomultithread", "--nice=1000", "--chdir="+str(ROOT)]
    for node in job.common.NODES:
        members = [item for item in manifest["failed_tasks"] if item["task"]["node"] == node]
        if not members:
            continue
        component = "repair_"+node
        argv = ["srun", "--ntasks=1", "--cpus-per-task=1", "--hint=nomultithread", "--cpu-bind=threads",
                sys.executable, str(Path(__file__).resolve()), "--study-dir", str(root), "--worker-node", node, "--worker-index"]
        env = "set -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1\n"
        result.append((component, base+["--nodelist="+node, "--mem=8G", "--time=28-00:00:00",
            f"--array=0-{len(members)-1}%{min(29 if node=='case-hpc' else 31,len(members))}",
            "--job-name=j4_repair_missing_"+node, f"--output={recovery}/logs/{component}-%A_%a.out",
            f"--error={recovery}/logs/{component}-%A_%a.err", "--wrap", env+"exec "+shlex.join(argv)+' "${SLURM_ARRAY_TASK_ID}"']))
    repairs = [key for key, _ in result]
    originals = dict(job.commands(root, plan))
    for node in job.common.NODES:
        component = "classify_"+node
        argv = [arg for arg in originals[component] if not arg.startswith(("--dependency=", "--output=", "--error=", "--job-name="))]
        where = argv.index("--wrap")
        argv[where:where] = ["--dependency=afterok:"+":".join(ids.get(key,"{"+key+"}") for key in repairs),
            "--job-name=j4_recovered_"+component, f"--output={recovery}/logs/{component}-%A_%a.out",
            f"--error={recovery}/logs/{component}-%A_%a.err"]
        result.append((component, argv))
    argv = [arg for arg in originals["collect"] if not arg.startswith(("--dependency=", "--output=", "--error=", "--job-name="))]
    where = argv.index("--wrap")
    argv[where:where] = ["--dependency=afterok:"+":".join(ids.get(key,"{"+key+"}") for key in ("classify_case-hpc","classify_tars-hpc")),
        "--job-name=j4_recovered_collect", f"--output={recovery}/logs/collect-%j.out", f"--error={recovery}/logs/collect-%j.err"]
    result.append(("collect",argv))
    return result


def load_manifest(root):
    recovery = root / RECOVERY_DIRECTORY
    manifest = job.common.read_json(recovery / "manifest.json")
    plan = job.load(root)
    if manifest["study_fingerprint"] != plan["fingerprint"] or manifest["patch"] != patch_info(plan):
        raise ValueError("Recovery helper/study identity changed")
    for task_id, digest in manifest["preserved_task_json"].items():
        task = next(item for item in plan["tasks"] if item["id"] == task_id)
        job.verify_task(root,plan,task)
        if job.common.file_sha256(root/"tasks"/task_id/"task.json") != digest:
            raise ValueError("An originally completed task changed during recovery")
    return plan, manifest, recovery


def submit(root, *, resume_submit=False):
    recovery = root / RECOVERY_DIRECTORY
    if not (recovery/"manifest.json").exists():
        plan,failed,completed = inspect(root)
        if plan["smoke_test"]:
            raise ValueError("Smoke studies cannot be submitted as production")
        blocked = blocked_predecessors(root,plan,queue_rows())
        recovery.mkdir(parents=True,exist_ok=True)
        (recovery/"logs").mkdir()
        job.common.atomic_json(recovery/"manifest.json",dict(study_fingerprint=plan["fingerprint"],patch=patch_info(plan),
            failed_tasks=failed,created_utc=job.common.now(),blocked_predecessors=blocked,
            preserved_task_json={task_id:job.common.file_sha256(root/"tasks"/task_id/"task.json") for task_id in completed}))
    plan,manifest,recovery = load_manifest(root)
    marker,ledger = recovery/"submission_in_progress.json",recovery/"jobs.tsv"
    if marker.exists():
        raise RuntimeError("Uncertain recovery submission marker; inspect Slurm before retrying")
    if ledger.exists() and not resume_submit:
        raise FileExistsError("Recovery ledger exists; do not duplicate jobs. Use --resume-submit only for a verified partial submission")
    with job.common.lock_file(recovery/"SUBMIT_LOCK"):
        # Recheck original downstream states before creating replacements.
        blocked_predecessors(root,plan,queue_rows())
        for node in job.common.NODES:
            subprocess.run(["sbatch","--test-only","--partition=cpuPartition","--nodelist="+node,
                "--cpus-per-task=1","--hint=nomultithread","--mem=8G","--time=00:01:00","--wrap","true"],
                check=True,capture_output=True,text=True,timeout=30)
        ids={}
        if ledger.exists():
            with ledger.open(encoding="utf-8",newline="") as handle:
                for row in csv.DictReader(handle,delimiter="\t"):
                    if row["study_fingerprint"]!=plan["fingerprint"] or not row["job_id"].isdigit() or row["component"] in ids:
                        raise ValueError("Recovery ledger mismatch")
                    ids[row["component"]]=row["job_id"]
        with ledger.open("a",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=["submitted_utc","component","job_id","study_fingerprint"],delimiter="\t")
            if not ids:
                writer.writeheader()
            for component,_ in commands(root,plan,manifest,recovery):
                if component in ids:
                    continue
                argv=dict(commands(root,plan,manifest,recovery,ids))[component]
                job.common.atomic_json(marker,dict(component=component,command=argv,created_utc=job.common.now()))
                response=subprocess.run(argv,check=True,capture_output=True,text=True,timeout=60)
                identifier=response.stdout.strip().split(";",1)[0]
                if not identifier.isdigit():
                    raise RuntimeError("Uncertain sbatch response; recovery marker preserved")
                writer.writerow(dict(submitted_utc=job.common.now(),component=component,job_id=identifier,study_fingerprint=plan["fingerprint"]))
                handle.flush()
                os.fsync(handle.fileno())
                ids[component]=identifier
                marker.unlink()
                print(f"Submitted leakage recovery {component}: {identifier}",flush=True)
        # Cancellation is limited to this study's still-confirmed blocked predecessors.
        current=blocked_predecessors(root,plan,queue_rows())
        retired={}
        for component,identifier in current.items():
            subprocess.run(["scancel",identifier],check=True,capture_output=True,text=True,timeout=30)
            retired[component]=identifier
            print("Retired blocked predecessor:",identifier,flush=True)
        job.common.atomic_json(recovery/"retired_predecessors.json",dict(retired=retired,checked_utc=job.common.now()))


def worker(root,node,index):
    plan,manifest,_ = load_manifest(root)
    members=[item for item in manifest["failed_tasks"] if item["task"]["node"]==node]
    if not 0<=index<len(members):
        raise ValueError("Recovery array index outside its confirmed tasks")
    task=members[index]["task"]
    install_patch(manifest["patch"])
    job.run(root,task["id"],resume=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir",type=Path,default=job.DEFAULT_ROOT)
    parser.add_argument("--submit",action="store_true")
    parser.add_argument("--resume-submit",action="store_true")
    parser.add_argument("--worker-node",choices=job.common.NODES)
    parser.add_argument("--worker-index",type=int)
    args=parser.parse_args()
    root=args.study_dir.resolve()
    if args.worker_node is not None or args.worker_index is not None:
        if args.worker_node is None or args.worker_index is None or args.submit or args.resume_submit:
            parser.error("Workers require only node/index and study directory")
        worker(root,args.worker_node,args.worker_index)
    elif args.submit or args.resume_submit:
        submit(root,resume_submit=args.resume_submit)
    elif (root/RECOVERY_DIRECTORY/"manifest.json").exists():
        _,manifest,recovery=load_manifest(root)
        print("EXISTING_RECOVERY:",recovery)
        print("Original eligible failures:",len(manifest["failed_tasks"]))
        print("Read the recovery ledger and standard study status before further action.")
    else:
        inspect(root)


if __name__=="__main__":
    main()
