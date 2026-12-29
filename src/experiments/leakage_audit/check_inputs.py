"""Freeze a target-outcome-free ten-dataset selection and check its raw inputs.

This module does not train classifiers, compute new MCCs or complete Job 4.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.experiment_config import dataset_list
from src.utils.artifact_integrity import atomic_json, file_sha256

DEFAULT_SELECTION = Path(__file__).with_name("selected_datasets.json")
SELECTION_RULE = (
    "Select before new leakage results: raw size <=100000 rows and <=100 columns; all 25 historical "
    "seed/fraction combinations available. Choose five telecom/network-security and five other datasets. "
    "Within each domain, use seed-42 shuffled alphabetical names, choosing unseen class counts first, "
    "then filling from that order. Use inventory, class-count metadata and configuration keys only; no MCC "
    "or predictor scores enter selection. Hash raw CSVs after choosing names, not as a selection criterion."
)


def select_datasets(inventory, features, configurations):
    cardinalities = features.groupby("Dataset").nr_class.max().rename("classes")
    feasible = configurations[["Dataset", "Seed", "Sample Size"]].drop_duplicates().groupby("Dataset").size()
    pool = inventory.merge(cardinalities, left_on="dataset", right_index=True)
    pool = pool.loc[pool.n_rows.le(100000) & pool.n_columns.le(100) & pool.dataset.map(feasible).eq(25)].copy()
    rng, selected = np.random.default_rng(42), []
    for domain in ("telecom/network-security", "other"):
        eligible = pool.loc[pool.domain.eq(domain)].sort_values("dataset")
        if len(eligible) < 5:
            raise ValueError("Not enough prespecified eligible datasets in domain " + domain)
        ordered = eligible.iloc[rng.permutation(len(eligible))]
        chosen, seen = [], set()
        for _, row in ordered.iterrows():
            if row.classes not in seen:
                chosen.append(row)
                seen.add(row.classes)
                if len(chosen) == 5:
                    break
        for _, row in ordered.iterrows():
            if len(chosen) == 5:
                break
            if row.dataset not in {item.dataset for item in chosen}:
                chosen.append(row)
        selected.extend(chosen)
    return pd.DataFrame(selected).reset_index(drop=True)


def freeze(selection_path=DEFAULT_SELECTION, datasets_dir=ROOT / "src/datasets"):
    if selection_path.exists():
        raise FileExistsError("Existing predeclared selection is preserved")
    sources = dict(inventory=ROOT / "src/day_0/materials/raw_data_inventory.csv",
                   features=ROOT / "src/outputs/metadataset/archived/dataset_metafeatures.csv",
                   configurations=ROOT / "src/outputs/metadataset/archived/base_classifier_hyperparameters.csv")
    selected = select_datasets(*(pd.read_csv(path) for path in sources.values()))
    settings = {name: dict(excluded_columns=excluded, target=target) for name, excluded, target in dataset_list}
    records = []
    for _, row in selected.iterrows():
        path = datasets_dir / row.csv_relative_path
        records.append(dict(dataset=row.dataset, domain=row.domain, n_rows=int(row.n_rows), n_columns=int(row.n_columns),
            classes=int(row.classes), csv_relative_path=row.csv_relative_path,
            sha256=file_sha256(path), **settings[row.dataset]))
    atomic_json(selection_path, dict(rule=SELECTION_RULE, seed=42, selected_before_new_leakage_results=True,
        sources={name: dict(path=path.relative_to(ROOT).as_posix(), sha256=file_sha256(path)) for name, path in sources.items()},
        datasets=records))
    print("LEAKAGE_DATASETS_PREDECLARED:", ", ".join(item["dataset"] for item in records))


def check(selection_path=DEFAULT_SELECTION, datasets_dir=ROOT / "src/datasets", output_dir=None):
    import json
    declaration = json.loads(selection_path.read_text(encoding="utf-8"))
    names = [item["dataset"] for item in declaration["datasets"]]
    if len(names) != 10 or len(set(names)) != 10:
        raise ValueError("Expected ten distinct predeclared datasets")
    root = datasets_dir.resolve()
    results = []
    for item in declaration["datasets"]:
        path = (root / item["csv_relative_path"]).resolve()
        status = "missing"
        if not path.is_relative_to(root):
            raise ValueError("Raw dataset path leaves the selected data root")
        if path.is_file():
            status = "hash_mismatch"
            if file_sha256(path) == item["sha256"]:
                columns = pd.read_csv(path, nrows=0).columns
                status = "ready" if {item["target"], *item["excluded_columns"]}.issubset(columns) else "missing_columns"
        results.append(dict(dataset=item["dataset"], domain=item["domain"], classes=item["classes"],
            n_rows=item["n_rows"], path=str(path), status=status))
    table = pd.DataFrame(results)
    print(table[["dataset", "domain", "classes", "n_rows", "status"]].to_string(index=False))
    if output_dir is not None:
        if output_dir.exists():
            raise FileExistsError("Existing input-check record is preserved")
        output_dir.mkdir(parents=True)
        table.to_csv(output_dir / "raw_inputs.csv", index=False)
        (output_dir / "datasets.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        atomic_json(output_dir / "declaration.json", declaration)
    ready = bool(table.status.eq("ready").all())
    print("LEAKAGE_INPUTS_READY: 10/10" if ready else "LEAKAGE_INPUTS_INCOMPLETE")
    print("Input check only; no leakage experiments or new classifier fits have run.")
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--datasets-dir", type=Path, default=ROOT / "src/datasets")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--freeze-selection", action="store_true", help="Create a new declaration before experimental outcomes exist")
    args = parser.parse_args()
    if args.freeze_selection:
        freeze(args.selection, args.datasets_dir)
    elif not check(args.selection, args.datasets_dir, args.output_dir):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
