"""Read-only progress and ETA monitor for the most recent Day-0 submission."""
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def csv_rows(path, delimiter=","):
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=delimiter))
    except (OSError, csv.Error):
        return []


def duration(seconds):
    seconds = max(0, math.ceil(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def slurm_states(jobs):
    result, errors = {}, []
    commands = [
        ["sacct", "-X", "-n", "-P", "-j", ",".join(jobs), "--format=JobIDRaw,State%30,Elapsed"],
        ["squeue", "-h", "-u", str(os.getuid()), "-o", "%i|%T|%M"],
    ]
    for command in commands:
        try:
            response = subprocess.run(command, capture_output=True, text=True, timeout=5)
            if response.returncode:
                errors.append(command[0])
                continue
            for line in response.stdout.splitlines():
                parts = line.strip().split("|")
                if len(parts) >= 3 and parts[0] in jobs:
                    result[parts[0]] = (parts[1].split()[0].rstrip("+"), parts[2])
        except (OSError, subprocess.TimeoutExpired):
            errors.append(command[0])
    return result, errors


def progress(root, job, state, now):
    run = root / job["node"] / job["job_id"]
    timing = run / "benchmark/generation_times.csv"
    rows = csv_rows(timing)
    total = int(job["generations"])
    completed = max((int(row["generation"]) for row in rows), default=0)
    percent = min(100, 100 * completed / total)
    if (run / "FAILED").exists():
        return percent, f"ERROR ({completed}/{total})", "--", "--", True
    if (run / "DONE").exists():
        return 100, "COMPLETED", "00:00:00", "--", True
    terminal = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
    if state in terminal:
        return percent, f"{state}: review logs", "--", "--", True
    if state == "PENDING":
        return percent, "Queued", "--", "--", False
    phase = "Preparing job"
    if (run / "inventory").exists():
        phase = "Checking 65 CSVs"
    if (run / "benchmark").exists():
        phase = "Initializing DEAP/OBLESA"
    eta, finish = "--", "--"
    if rows:
        phase = f"DEAP {completed}/{total}"
        if completed >= total:
            phase = "Finalizing outputs"
        else:
            # Exclude warmup when available, otherwise give a provisional
            # estimate after skipping the startup-heavy first generation.
            try:
                config = json.loads((run / "benchmark/run_config.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                config = {}
            warmup = int(config.get("warmup_generations", 10))
            sample = rows[warmup:] or rows[1:]
            times = [float(row["seconds"]) for row in sample[-20:]]
            times = [value for value in times if math.isfinite(value) and value > 0]
            if times and state == "RUNNING":
                age = max(0, now - timing.stat().st_mtime)
                remaining = statistics.mean(times) * (total - completed) - age
                if remaining > 0:
                    eta = "~" + duration(remaining)
                    finish = datetime.fromtimestamp(now + remaining).strftime("%d/%m %H:%M:%S")
                else:
                    eta = "recalculating"
    return percent, phase, eta, finish, False


def main():
    root = Path.cwd() / "src/day_0/results"
    ledgers = list(root.glob("jobs_*.tsv"))
    if not ledgers:
        raise SystemExit(f"No job ledger found in {root}")
    ledger = max(ledgers, key=lambda path: path.stat().st_mtime_ns)
    try:
        while True:
            jobs = csv_rows(ledger, "\t")
            jobs = [job for job in jobs if job.get("job_id") and job.get("generations")]
            selected_node = os.environ.get("DAY0_NODE") or (jobs[0]["node"] if len(jobs) == 1 else "case-hpc")
            jobs = [job for job in jobs if job["node"] == selected_node]
            if not jobs:
                raise SystemExit(f"No job found for {selected_node} in {ledger.name}")
            states, errors = slurm_states([job["job_id"] for job in jobs]) if jobs else ({}, [])
            now = time.time()
            if sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(f"DAY 0 — {datetime.now():%d/%m/%Y %H:%M:%S} — updates every 10 s")
            print(f"Ledger: {ledger.name}\n")
            print(f"{'NODE':<10} {'JOB':<10} {'SLURM':<16} {'% DEAP':>7} {'PHASE':<30} {'ELAPSED':<13} {'REMAINING':<14} ESTIMATED FINISH")
            finished = []
            for job in jobs:
                state, elapsed = states.get(job["job_id"], ("UNKNOWN", "--"))
                percent, phase, eta, finish, done = progress(root, job, state, now)
                print(f"{job['node']:<10} {job['job_id']:<10} {state:<16} {percent:6.1f}% {phase:<30} {elapsed:<13} {eta:<14} {finish}")
                finished.append(done)
            print("\n% = DEAP generations; preparation and queue time have no reliable ETA.")
            print("ETA is approximate and uses recent generation times. Ctrl+C closes only the monitor.")
            if errors:
                print("Unable to query: " + ", ".join(errors) + ". File-based progress is still shown.")
            if "--once" in sys.argv or (finished and all(finished)):
                break
            time.sleep(10)
    except KeyboardInterrupt:
        print("\nMonitor closed; jobs continue running.")


if __name__ == "__main__":
    main()
