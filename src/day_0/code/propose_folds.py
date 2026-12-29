"""Propose five outer folds using only dataset identity, domain and raw size."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.experiment_config import dataset_list

DAY0 = Path(__file__).resolve().parents[1]
SEED = 42
DOMAINS = ("telecom/network-security", "other")


def build_proposal(records):
    expected = {item[0] for item in dataset_list}
    names = [row["dataset"] for row in records]
    if len(names) != 65 or len(set(names)) != 65 or set(names) != expected:
        raise ValueError("The inventory must contain the 65 configured datasets exactly once")
    if Counter(row["domain"] for row in records) != {DOMAINS[0]: 15, DOMAINS[1]: 50}:
        raise ValueError("Expected the proposed domain split: 15 network datasets and 50 other datasets")
    if any(int(row["n_rows"]) <= 0 for row in records):
        raise ValueError("All raw dataset sizes must be positive")
    rng = random.Random(SEED)
    assigned = []
    for domain in DOMAINS:
        ranked = sorted((row for row in records if row["domain"] == domain),
                        key=lambda row: (-int(row["n_rows"]), row["dataset"]))
        # Each consecutive block contains five similarly ranked dataset sizes.
        # Assign one member to every fold; shuffle fold labels once per block.
        for start in range(0, len(ranked), 5):
            folds = list(range(1, 6))
            rng.shuffle(folds)
            for row, fold in zip(ranked[start:start + 5], folds):
                assigned.append({"dataset": row["dataset"], "domain": row["domain"],
                                 "n_rows": int(row["n_rows"]), "fold": fold})
    assigned.sort(key=lambda row: (row["fold"], row["dataset"]))
    for fold in range(1, 6):
        members = [row for row in assigned if row["fold"] == fold]
        if len(members) != 13 or Counter(row["domain"] for row in members) != {DOMAINS[0]: 3, DOMAINS[1]: 10}:
            raise RuntimeError("Invalid fold allocation")
    return assigned


def csv_text(records):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=DAY0 / "to_mario/datasets.csv")
    parser.add_argument("--output-dir", type=Path, default=DAY0 / "to_mario")
    args = parser.parse_args()
    with args.inventory.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    proposal = build_proposal(records)
    # Check deterministic reproduction before writing any proposed assignment.
    if proposal != build_proposal(list(reversed(records))):
        raise RuntimeError("The allocation unexpectedly depends on inventory order")
    summary = []
    for fold in range(1, 6):
        members = [row for row in proposal if row["fold"] == fold]
        sizes = [row["n_rows"] for row in members]
        summary.append({"fold": fold, "datasets": len(members), "telecom_network_security": 3,
                        "other": 10, "raw_rows_min": min(sizes), "raw_rows_median": int(statistics.median(sizes)),
                        "raw_rows_max": max(sizes), "raw_rows_total": sum(sizes)})
    proposed_csv = csv_text(proposal)
    notes = ["# Proposed outer folds — supervisor review required", "",
             "**Status: PROPOSED, NOT FROZEN.**", "",
             "This proposal implements the planned five outer folds of 13 original datasets each.",
             "The domain labels are the same proposed labels supplied in datasets.csv and remain subject to review.", "",
             "## Construction", "",
             "- Fixed seed: 42; folds numbered 1 to 5.",
             "- Within each domain, sort datasets by decreasing original CSV row count; break size ties by dataset name.",
             "- Form consecutive blocks of five datasets. Randomly assign one member of each block to each fold.",
             "- This gives each fold exactly three telecom/network-security datasets and ten other datasets, with representation across size ranks.",
             "- Raw row counts precede the pipeline's one-million-row sampling cap. Equal raw-row totals are not imposed; datasets have different sizes and one is particularly large.",
             "- No MCC, classifier results, model predictions or benchmark timings are read or used in the allocation.", "",
             "## Balance summary", "",
             "| Fold | Datasets | Telecom/network-security | Other | Smallest raw dataset | Median raw rows | Largest raw dataset |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        notes.append(f"| {row['fold']} | 13 | 3 | 10 | {row['raw_rows_min']:,} | {row['raw_rows_median']:,} | {row['raw_rows_max']:,} |")
    notes += ["", "## Use after review", "",
              "All sample sizes, seeds and classifiers for a dataset must inherit its single outer-fold assignment.",
              "Use the same approved outer folds for MCC > 0 and all-runs analyses, and for all compared methods and descriptor variants.",
              "Inner validation is formed only from the training datasets of the corresponding outer fold; this file does not assign inner splits.",
              "Please review the domain classification and proposed allocation. After approval, save the agreed assignment as folds.csv, record its checksum and keep it fixed before running the new grouped experiments.",
              "Neither a frozen folds.csv nor a supervisor approval has been created by this script.", ""]
    metadata = {"status": "proposed_not_frozen", "created_utc": datetime.now(timezone.utc).isoformat(),
                "seed": SEED, "algorithm": "domain-wise descending-size blocks of five, one randomized member per fold",
                "inventory_sha256": hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
                "proposal_sha256": hashlib.sha256(proposed_csv.encode("utf-8")).hexdigest(),
                "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "python": sys.version, "target_outcomes_used": False,
                "group": "original dataset, across all sample sizes, seeds and classifiers"}
    files = {"folds_proposed.csv": proposed_csv, "folds_proposed_summary.csv": csv_text(summary),
             "folds_proposed.md": "\n".join(notes),
             "folds_proposed_manifest.json": json.dumps(metadata, indent=2) + "\n"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    existing = [name for name in files if (args.output_dir / name).exists()]
    if existing:
        raise FileExistsError(f"Preserve the previous proposal; select a fresh --output-dir: {existing}")
    for name, contents in files.items():
        (args.output_dir / name).write_text(contents, encoding="utf-8", newline="\n")
    print(f"Proposal ready for review, not frozen: {args.output_dir}")
    print(csv_text(summary))


if __name__ == "__main__":
    main()
