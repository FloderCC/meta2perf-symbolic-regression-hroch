"""Collect only complete Job-2 studies with exact out-of-fold row coverage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.grouped_cv.evaluation import metric_records
from src.experiments.grouped_cv.protocol import load_split
from src.experiments.grouped_cv.settings import BASELINES
from src.experiments.grouped_cv.study import load
from src.experiments.grouped_cv.worker import validate_completed
from src.utils.artifact_integrity import atomic_json, file_sha256


def verify_coverage(predictions, plan):
    expected_methods = {("HROCH", "original"), ("HROCH", "capped"), ("DEAP", "original"),
                        *[(model, "original") for model in BASELINES]}
    keys = ["population", "method", "descriptor", "row_id"]
    if predictions.duplicated(keys).any():
        raise ValueError("Duplicate out-of-fold predictions")
    if set(predictions["population"]) != {"positive", "all"}:
        raise ValueError("Both evaluation populations must be complete")
    numeric = ["y_true", "y_pred", "y_pred_raw", "clip_min", "clip_max"]
    if not np.isfinite(predictions[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite predictions, targets or clipping bounds")
    if not predictions["split"].eq("outer_test").all():
        raise ValueError("Only held-out outer-fold predictions may be collected")
    if not predictions["outer_fold"].isin(range(5)).all():
        raise ValueError("Unexpected outer-fold ids")
    for population in ("positive", "all"):
        rows = predictions.loc[predictions["population"].eq(population)]
        if set(zip(rows["method"], rows["descriptor"])) != expected_methods:
            raise ValueError("Missing or unexpected methods in an evaluation population")
        for fold in range(5):
            split = load_split(Path(plan["inputs"]["original"]["path"]), Path(plan["inputs"]["folds"]["path"]),
                               population=population, fold=fold)
            test = split.partition("outer_test").set_index("row_id")
            train = split.rows.loc[split.rows["split"].ne("outer_test")]
            lower, upper = train["MCC"].min(), train["MCC"].max()
            for method, descriptor in expected_methods:
                part = rows.loc[rows["method"].eq(method) & rows["descriptor"].eq(descriptor)
                                & rows["outer_fold"].eq(fold)].set_index("row_id")
                if set(part.index) != set(test.index):
                    raise ValueError(f"Incomplete OOF coverage: {population}, {method}, {descriptor}, fold {fold}")
                part = part.loc[test.index]
                for actual, expected in (("dataset", "Dataset"), ("size", "Sample Size"),
                                          ("seed", "Seed"), ("classifier", "Model")):
                    if not np.array_equal(part[actual].to_numpy(), test[expected].to_numpy()):
                        raise ValueError("Prediction identifiers do not match frozen held-out rows")
                if not np.allclose(part["y_true"], test["MCC"], rtol=0, atol=1e-14):
                    raise ValueError("Prediction targets do not match the held-out input")
                if not np.allclose(part["clip_min"], lower) or not np.allclose(part["clip_max"], upper):
                    raise ValueError("Clipping limits do not come from outer training")
                if not np.allclose(part["y_pred"], np.clip(part["y_pred_raw"], lower, upper)):
                    raise ValueError("Clipped predictions do not match the stored raw values")
    if predictions.groupby(["population", "method", "descriptor", "dataset"])["outer_fold"].nunique().gt(1).any():
        raise ValueError("A dataset crosses outer folds")


def collect(directory, *, allow_smoke=False):
    directory = Path(directory).resolve()
    plan = load(directory)
    if plan["smoke_test"] and not allow_smoke:
        raise ValueError("Smoke studies cannot be published as production results")
    if (directory / "DONE").exists():
        raise FileExistsError("This study has already been collected")
    frames, candidate_scores, selected_configs, convergence, expressions = [], [], [], [], []
    for task in plan["tasks"]:
        task_dir = directory / "tasks" / task["id"]
        validate_completed(task_dir, plan)
        identity = {key: task[key] for key in ("population", "fold", "descriptor")}
        identity["task_id"] = task["id"]
        if (task_dir / "oof_predictions.csv").exists():
            frame = pd.read_csv(task_dir / "oof_predictions.csv")
            frames.append(frame)
            selected = json.loads((task_dir / "selected_model.json").read_text(encoding="utf-8"))
            selected_configs.append({**identity, "kind": task["kind"], "split": "inner_selection_outer_train_refit",
                                     "selection": json.dumps(selected)})
            if "equation" in selected:
                expressions.append(f"{task['id']}\n{selected['equation']}\n")
        # DEAP selectors repeat the search scores; retain each candidate exactly once.
        if task["kind"] in {"deap", "hroch"}:
            candidate_scores.append(pd.read_csv(task_dir / "candidate_scores.csv").assign(**identity))
        if (task_dir / "convergence.csv").exists():
            convergence.append(pd.read_csv(task_dir / "convergence.csv").assign(**identity, trace="DEAP_generation"))
        if (task_dir / "final_training_scores.csv").exists():
            convergence.append(pd.read_csv(task_dir / "final_training_scores.csv").assign(**identity, trace="HROCH_final_candidate"))
    frame = pd.concat(frames, ignore_index=True)
    verify_coverage(frame, plan)
    records = []
    for _, part in frame.groupby(["population", "method", "descriptor"]):
        records.extend(metric_records(part, scope="pooled"))
        for _, fold in part.groupby("outer_fold"):
            records.extend(metric_records(fold, scope="fold"))
    frame.to_csv(directory / "oof_predictions.csv", index=False)
    pd.DataFrame(records).to_csv(directory / "metrics.csv", index=False)
    pd.concat(candidate_scores, ignore_index=True).to_csv(directory / "candidate_scores.csv", index=False)
    pd.DataFrame(selected_configs).to_csv(directory / "selected_config.csv", index=False)
    pd.concat(convergence, ignore_index=True).to_csv(directory / "convergence.csv", index=False)
    (directory / "expressions.txt").write_text("\n".join(expressions), encoding="utf-8")
    names = ("oof_predictions.csv", "metrics.csv", "candidate_scores.csv", "selected_config.csv", "convergence.csv", "expressions.txt")
    load(directory)
    atomic_json(directory / "completion.json", {
        "study_fingerprint": plan["fingerprint"], "complete": True, "smoke_test": plan["smoke_test"],
        "production_ready": not plan["smoke_test"], "oof_rows": len(frame),
        "all_65_datasets_covered": True, "outputs": {name: file_sha256(directory / name) for name in names},
    })
    (directory / "DONE").write_text("Collected with exact held-out row coverage.\n", encoding="utf-8")
    print(f"Complete grouped evaluation: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", required=True, type=Path)
    parser.add_argument("--allow-smoke", action="store_true", help="Test harness only; completion remains labelled smoke")
    args = parser.parse_args()
    collect(args.study_dir, allow_smoke=args.allow_smoke)


if __name__ == "__main__":
    main()
