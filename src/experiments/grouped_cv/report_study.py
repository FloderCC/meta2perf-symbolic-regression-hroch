"""Report file-based Job-2 progress without Slurm accounting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import pandas as pd

from src.experiments.grouped_cv.study import load


def report(root):
    plan = load(root, verify=False)
    counts = defaultdict(Counter)
    details = []
    for task in plan["tasks"]:
        directory = root / "tasks" / task["id"]
        if (directory / "FAILED").exists():
            state = "failed"
        elif (directory / "DONE").exists():
            state = "complete"
        elif (directory / "run_config.json").exists():
            state = "started_unconfirmed"
        else:
            state = "not_started_or_queued"
        counts[task["kind"]][state] += 1
        if state in {"failed", "started_unconfirmed"}:
            progress_path = directory / "progress.json"
            progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
            phase = str(progress.get("phase", "unknown"))
            if task["kind"] == "deap" and (directory / "convergence.csv").exists():
                timing = pd.read_csv(directory / "convergence.csv")
                if len(timing):
                    generation = int(timing["generation"].iloc[-1])
                    eta = max(0, plan["generations"] - generation) * timing["seconds"].tail(20).mean() / 3600
                    phase += f" {generation}/{plan['generations']} ({100 * generation / plan['generations']:.1f}%), evolution ETA ~{eta:.2f} h"
            details.append(f"{task['id']}: {state}; {phase}")
    print(f"Study: {root}")
    print(f"DEAP budget: {plan['generations']} generations; HROCH limit: {plan['hroch_seconds'] / 3600:g} hours")
    print(pd.DataFrame(counts).T.fillna(0).astype(int).to_string())
    for line in details:
        print(line)
    print("Started tasks require squeue/log verification if their files stop changing. No sacct query is used.")
    if (root / "DONE").exists():
        print("Study collection completed. Read completion.json and metrics.csv.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--watch", action="store_true", help="Refresh every 15 seconds; Ctrl+C closes only this report")
    args = parser.parse_args()
    try:
        while True:
            report(args.study_dir)
            if not args.watch:
                break
            time.sleep(15)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
