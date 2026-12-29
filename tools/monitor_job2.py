"""Read-only Job-2 progress and dependency-aware, explicitly approximate total ETA."""
import csv
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
import getpass
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path.cwd()))
from tools.recover_job2 import classify, ledger_ids, load, task_job_id

STUDY = Path("src/outputs/grouped_cv/job2_revision")
OVERHEAD = {"deap": 900, "hroch": 3600, "select_deap": 3600, "baseline": 3600, "collect": 600}


def seconds(value):
    try:
        value = str(value)
        days, clock = value.split("-", 1) if "-" in value else ("0", value)
        parts = list(map(int, clock.split(":")))
        return int(days) * 86400 + sum(number * 60 ** i for i, number in enumerate(reversed(parts)))
    except (TypeError, ValueError):
        return 0


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def trace(path):
    recent, first, total, generation = deque(maxlen=20), None, 0.0, 0
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    gen, elapsed = int(row["generation"]), float(row["seconds"])
                    if gen < 1 or not math.isfinite(elapsed) or elapsed <= 0:
                        continue
                except (KeyError, TypeError, ValueError):
                    continue
                first = elapsed if first is None else first
                generation, total = gen, total + elapsed
                if gen > 1:
                    recent.append(elapsed)
    except OSError:
        pass
    return generation, median(recent) if recent else None, first, total


def queue_snapshot():
    result = subprocess.run(["squeue", "--noheader", "--array", "--user", os.environ.get("USER") or getpass.getuser(),
                             "--format=%i|%T|%R|%M|%l|%E"], capture_output=True, text=True, check=True, timeout=20)
    records = {}
    for line in result.stdout.splitlines():
        job, state, reason, elapsed, limit, dependencies = [part.strip() for part in line.split("|", 5)]
        records[job] = dict(state=state, reason=reason.strip("()"), elapsed=seconds(elapsed), limit=seconds(limit),
                            dependencies=re.findall(r"\b[0-9]+(?:_[0-9]+)?\b", dependencies))
    return records


def snapshot(root, queue):
    plan = load(root, verify=False)
    ids, rows = ledger_ids(root, plan), []
    tasks = plan["tasks"] + [dict(id="collect", kind="collect", depends_on=[task["id"] for task in plan["tasks"]
                                                 if task["kind"] in {"hroch", "select_deap", "baseline"}])]
    for task in tasks:
        collector = task["kind"] == "collect"
        directory = root if collector else root / "tasks" / task["id"]
        manifest = read_json(directory / ("completion.json" if collector else "run_config.json"))
        job = ids.get("collect") if collector else task_job_id(task, plan, ids)
        q = queue.get(job, {})
        complete = ((directory / "DONE").exists() and not (directory / "FAILED").exists()
                    and manifest.get("study_fingerprint") == plan["fingerprint"]
                    and (manifest.get("complete") is True if collector else manifest.get("status") == "complete"))
        if complete:
            state = "complete"
        elif collector:
            state = "live_" + q["state"].lower() if q else "collector_untracked"
        else:
            state, _ = classify(root, plan, task, ids, queue)
        if q.get("reason") == "DependencyNeverSatisfied":
            state = "blocked_dependency"
        generation, rate, first, measured = trace(directory / "convergence.csv") if task["kind"] == "deap" else (0, None, None, 0)
        try:
            actual = (datetime.fromisoformat(manifest["finished_utc"]) - datetime.fromisoformat(manifest["started_utc"])).total_seconds()
        except (KeyError, TypeError, ValueError):
            actual = None
        rows.append(dict(task=task, job=job, state=state, q=q, generation=generation, rate=rate,
                         first=first, measured=measured, actual=actual, directory=directory))
    return plan, rows


def estimate_work(plan, rows):
    # Defaults are planning assumptions until completed production tasks supply measurements.
    overhead = dict(OVERHEAD)
    for kind in overhead:
        samples = []
        for row in rows:
            if row["task"]["kind"] != kind or row["state"] != "complete" or row["actual"] is None:
                continue
            search = row["measured"] if kind == "deap" else read_json(row["directory"] / "search_summary.json").get("search_seconds", 0)
            if kind == "hroch" and not search:
                continue
            samples.append(max(0, row["actual"] - search))
        if samples:
            overhead[kind] = median(samples)
    for row in rows:
        task, q, kind = row["task"], row["q"], row["task"]["kind"]
        running = bool(q) and q["state"] != "PENDING"
        full, remaining = overhead[kind], overhead[kind]
        if kind == "deap":
            samples = [other for other in rows if other["rate"] and other["task"].get("cpus") == task.get("cpus")]
            matched = [other for other in samples if other["task"].get("configuration") == task.get("configuration")]
            samples = matched or samples
            rate = row["rate"] or (median(other["rate"] for other in samples) if samples else None)
            if rate is None:
                full = remaining = None
            else:
                startup = median(max(0, other["first"] - other["rate"]) for other in samples) if samples else 0
                full = startup + plan["generations"] * rate + overhead[kind]
                remaining = (plan["generations"] - min(row["generation"], plan["generations"])) * rate + overhead[kind]
                if not row["generation"]:
                    remaining = max(60, full - (q.get("elapsed", 0) if running else 0))
        elif kind == "hroch":
            full = plan["hroch_seconds"] + overhead[kind]
            remaining = max(60, full - (q.get("elapsed", 0) if running else 0))
        elif running:
            remaining = max(60, full - q.get("elapsed", 0))
        if row["state"] == "complete":
            full, remaining = row["actual"] or full or 1, 0
        row["full"], row["remaining"] = full, remaining
    return overhead


def forecast(rows):
    by_id = {row["task"]["id"]: row for row in rows}
    by_job = {row["job"]: row for row in rows if row["job"]}
    finish = {}
    allowed = {"complete", "live_running", "live_pending", "live_completing", "live_configuring"}
    issues = [row["task"]["id"] + ": " + row["state"] for row in rows if row["state"] not in allowed]
    def visit(name, ancestors=()):
        if name in finish:
            return finish[name]
        row = by_id[name]
        if name in ancestors or (row["state"] != "complete" and row["state"] not in {"live_running", "live_pending", "live_completing", "live_configuring"}):
            issues.append(name + ": " + row["state"])
            return None
        if row["state"] == "complete":
            finish[name] = 0
            return 0
        if row["remaining"] is None:
            issues.append(name + ": waiting for generation timing")
            return None
        dependencies = []
        if row["state"] == "live_pending":
            dependencies = list(row["task"].get("depends_on", []))
            for job in row["q"].get("dependencies", []):
                if job in by_job:
                    dependencies.append(by_job[job]["task"]["id"])
                else:
                    members = [other for other in rows if other["job"] and other["job"].startswith(job + "_")]
                    if not members or not all(other["state"] == "complete" for other in members):
                        issues.append(name + ": untracked dependency " + job)
                        return None
        parents = [visit(parent, ancestors + (name,)) for parent in set(dependencies)]
        if any(value is None for value in parents):
            return None
        finish[name] = row["remaining"] + max(parents, default=0)
        return finish[name]
    eta = visit("collect")
    return None if issues else eta, finish, sorted(set(issues))


def duration(value):
    if value is None:
        return "unavailable"
    minutes = max(0, math.ceil(value / 60))
    return f"{minutes // 1440}d {(minutes % 1440) // 60}h {minutes % 60}m"


def report(root, queue=None):
    plan, rows = snapshot(root, queue_snapshot() if queue is None else queue)
    overhead = estimate_work(plan, rows)
    eta, finish, issues = forecast(rows)
    completed = sum(row["state"] == "complete" for row in rows)
    full = sum(row["full"] or 0 for row in rows)
    known = all(row["full"] is not None and row["remaining"] is not None for row in rows)
    progress = 100 * max(0, min(1, 1 - sum(row["remaining"] for row in rows) / full)) if known and full else None
    now = datetime.now(timezone.utc)
    print("JOB 2 MONITOR | " + now.strftime("%Y-%m-%d %H:%M UTC"))
    print(f"Completed tasks: {completed}/{len(rows)} ({100 * completed / len(rows):.1f}%; task count only)")
    print("Estimated work progress: " + (f"{progress:.1f}%" if progress is not None else "waiting for generation timing"))
    print("Estimated TOTAL time remaining: " + duration(eta))
    if eta is not None:
        print("Estimated study finish: " + (now + timedelta(seconds=eta)).strftime("%Y-%m-%d %H:%M UTC"))
    print(f"\n{'Stage':<15} {'Complete':>8} {'Running':>8} {'Pending':>8} {'Problem':>8}")
    for kind in ("baseline", "deap", "hroch", "select_deap", "collect"):
        states = Counter(row["state"] for row in rows if row["task"]["kind"] == kind)
        active = sum(states[key] for key in ("live_running", "live_completing", "live_configuring"))
        bad = sum(states.values()) - states["complete"] - active - states["live_pending"]
        print(f"{kind:<15} {states['complete']:>8} {active:>8} {states['live_pending']:>8} {bad:>8}")
    generations = sum(plan["generations"] if row["state"] == "complete" else min(row["generation"], plan["generations"]) for row in rows if row["task"]["kind"] == "deap")
    budget = plan["generations"] * sum(row["task"]["kind"] == "deap" for row in rows)
    print(f"\nDEAP generations: {generations}/{budget} ({100 * generations / budget:.1f}%)")
    critical = sorted((row for row in rows if row["task"]["kind"] in {"deap", "hroch"} and row["task"]["id"] in finish), key=lambda row: finish[row["task"]["id"]], reverse=True)
    for row in critical[:3]:
        name = row["task"]["id"]
        print(f"Late search: {name:<30} | expected finish from now: {duration(finish[name])}")
    for issue in issues[:8]:
        print("CHECK: " + issue)
    print("\nETA models job dependencies; additional resource/priority queueing is unknown.")
    print("Rates use recent generations; waiting DEAP jobs borrow timing from matching configurations.")
    print("Unmeasured stage overhead assumptions: " + ", ".join(f"{key}={duration(overhead[key])}" for key in ("deap", "hroch", "select_deap", "collect")))
    print("HROCH work is elapsed search budget, not measured optimizer progress. Progress/ETA are estimates.")
    print("Read-only snapshot. Training jobs continue.")


if __name__ == "__main__":
    try:
        report(STUDY.resolve())
    except KeyboardInterrupt:
        print("\nMonitor stopped. Training jobs continue.")
