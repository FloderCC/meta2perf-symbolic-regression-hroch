"""Assemble verified Day-0 deliverables without inventing cluster results."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from src.day_0.code.prepare_day0 import DAY0, write_csv, write_json


def load_completed_run(path: Path, expected_host: str) -> tuple[dict, dict, dict]:
    if not (path / "DONE").is_file() or (path / "FAILED").exists():
        raise ValueError(f"Cluster run is not successfully complete: {path}")
    inventory = json.loads((path / "inventory/inventory.json").read_text(encoding="utf-8"))
    benchmark = json.loads((path / "benchmark/run_config.json").read_text(encoding="utf-8"))
    if inventory["location"] != "cluster" or not inventory["all_raw_datasets_available"]:
        raise ValueError(f"Raw datasets have not been verified on the server: {path}")
    if benchmark["smoke_test"] or benchmark["status"] != "complete" or not (path / "benchmark/DONE").is_file():
        raise ValueError(f"Missing real timing: {path}")
    actual_node = benchmark.get("hardware", {}).get("slurm_node_name") or benchmark["hostname"].split(".")[0]
    if actual_node != expected_host:
        raise ValueError(f"Wrong hostname for {expected_host}: {benchmark['hostname']}")
    if benchmark["gp_context"]["data_sha256"] != inventory["meta_dataset_sha256"]:
        raise ValueError(f"The audit and benchmark used different meta-datasets: {path}")
    with (path / "benchmark/timing_summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected one timing row: {path}")
    return inventory, benchmark, rows[0]


def latest_run(node: str) -> Path:
    candidates = [path for path in (DAY0 / "results" / node).glob("*") if path.is_dir()]
    if not candidates:
        raise FileNotFoundError(f"No cluster runs for {node}")
    # Never silently fall back to an old successful run when a newer one failed.
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", choices=["case-hpc", "tars-hpc"], default="case-hpc")
    parser.add_argument("--run-dir", type=Path, help="One completed job directory on the selected node")
    args = parser.parse_args()
    node = args.node
    run_dir = args.run_dir or latest_run(node)
    audit, benchmark, summary = load_completed_run(run_dir, node)
    output = DAY0 / "to_mario"
    output.mkdir(exist_ok=True)
    for filename in ("datasets.csv", "descriptor_codes.md", "descriptor_codes.csv"):
        shutil.copyfile(run_dir / "inventory" / filename, output / filename)
    write_csv(output / "deap_timing.csv", [summary])
    (output / "deap_timing.md").write_text(
        "# DEAP timing: one final configuration on one node\n\n"
        "Final configuration 02; population 2,500; original OBLESA initialization and GP operators; 400-node limit; constants [-50, 50].\n\n"
        "| Node | Workers | Generations | Mean s/generation | Median s/generation | Last-window mean s/generation |\n"
        "|---|---:|---:|---:|---:|---:|\n" +
        f"| {node} | {summary['workers']} | {summary['generations']} | {float(summary['seconds_per_generation_mean']):.3f} | {float(summary['seconds_per_generation_median']):.3f} | {float(summary['seconds_per_generation_last_window_mean']):.3f} |" +
        "\n\nThe first 10 generations are excluded from the steady-state statistics. Initialization is reported separately in the CSV.\n\n"
        "The CSV also includes estimated runtimes for 5,000 and 2,500 generations. These are projections, not full-run measurements. Runtime may grow as trees become larger; the serial variation phase also limits parallel scaling.\n\n"
        "This is a runtime benchmark on the historical positive-MCC row-wise split, not a new generalization experiment. Its expressions and caches must not be reused to initialize the grouped folds.\n",
        encoding="utf-8")
    (output / "server_data_availability.md").write_text(
        "# Raw-data availability on Slurm\n\n" +
        f"- **{node}**: {audit['available_count']}/65 original CSVs readable and counted; host `{audit['hostname']}`; checked {audit['created_utc']}; job `{audit['slurm_job_id']}`." +
        "\n\nAvailability was checked on the same single node used for the timing measurement. Raw CSVs are not included in this delivery.\n",
        encoding="utf-8")
    (output / "README.md").write_text(
        "# Day 0 — materials for supervisor review\n\n"
        "1. `datasets.csv`: 65 original datasets, proposed binary domains and verified raw row counts.\n"
        f"2. `deap_timing.md` and `deap_timing.csv`: measured final-configuration runtime on one node ({node}).\n"
        "3. `descriptor_codes.md` and `descriptor_codes.csv`: exact manual code assignments and observed counts.\n"
        "4. `server_data_availability.md`: verified original-data availability on the selected compute node.\n\n"
        "The domain assignment is proposed for review. The 15 telecom/network datasets use `telecom/network-security`; the remaining 50 use `other`. NATICUSdroid and TUNADROMD are Android-malware application datasets and are included in `other`, rather than the specifically network-oriented category.\n\n"
        "`folds.csv` has not been generated or frozen: the supervisor reviews and freezes the folds before the main grouped experiments.\n",
        encoding="utf-8")
    write_json(output / "delivery_manifest.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ready_for_supervisor", "cluster_runs": {node: str(run_dir)},
        "meta_dataset_sha256": audit["meta_dataset_sha256"], "folds_status": "not assigned or frozen; supervisor review required"})
    print(f"Ready for supervisor review: {output}")


if __name__ == "__main__":
    main()
