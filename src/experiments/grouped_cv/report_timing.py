"""Read the latest one-fold timing job without requiring Slurm accounting."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.paths import OUTPUTS_DIR

TIMING_ROOT = OUTPUTS_DIR / "grouped_cv" / "timing"


def report(run_dir: Path, generations: int | None = None):
    print(f"Run: {run_dir}")
    if (run_dir / "FAILED").exists():
        raise RuntimeError("The timing job failed; inspect its Slurm log before using any partial results")
    if not (run_dir / "DONE").exists():
        progress_path = run_dir / "progress.json"
        if not progress_path.exists():
            print("No progress file yet; check squeue for queue status.")
            return
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        print(f"Phase: {progress['phase']}; completed generations: {progress['generation']}")
        if generations and "seconds_per_generation_recent" in progress:
            completed = progress["generation"]
            remaining = max(0, generations - completed) * progress["seconds_per_generation_recent"]
            print(f"Evolution progress: {100 * completed / generations:.1f}%; approximate remaining: {remaining / 60:.1f} minutes")
        return
    manifest = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise RuntimeError("DONE does not match the recorded run status")
    summary = manifest["summary"]
    if summary["smoke_test"]:
        print("SMOKE TEST ONLY: these measurements must not set the production budget.")
    print(f"Fold {summary['outer_fold']}; population {summary['population']}; configuration {summary['configuration']}")
    print(f"Workers: {summary['workers']}; population size: {summary['population_size']}; generations: {summary['generations']}")
    print(f"Inner-training rows: {summary['training_rows']}")
    print(f"Mean: {summary['mean_seconds_per_generation']:.3f} s/generation")
    print(f"Median: {summary['median_seconds_per_generation']:.3f} s/generation")
    print(f"Last-window mean: {summary['last_window_mean_seconds_per_generation']:.3f} s/generation")
    print(f"Initialization: {summary['initialization_seconds']:.1f} seconds")
    print(f"Projected 5,000 generations (mean): {summary['projected_5000_hours_mean']:.2f} hours")
    print(f"Projected 5,000 generations (last window): {summary['projected_5000_hours_last_window']:.2f} hours")
    print(f"Projected 2,500 generations (last window): {summary['projected_2500_hours_last_window']:.2f} hours")
    print(manifest["timing_limit"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--ledger", type=Path)
    args = parser.parse_args()
    if args.run_dir and args.ledger:
        parser.error("Choose --run-dir or --ledger, not both")
    if args.run_dir:
        report(args.run_dir)
        return
    ledgers = sorted(TIMING_ROOT.glob("jobs_*.tsv"))
    if args.ledger is None and not ledgers:
        parser.error("No timing ledger exists; submit a timing job first")
    ledger = args.ledger or ledgers[-1]
    with ledger.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != 1:
        parser.error("The timing ledger must describe exactly one submitted job")
    row = rows[0]
    if row["node"] not in {"case-hpc", "tars-hpc"} or not row["job_id"].isdigit():
        parser.error("Invalid node or job id in timing ledger")
    report(TIMING_ROOT / row["node"] / row["job_id"], int(row["generations"]))


if __name__ == "__main__":
    main()
