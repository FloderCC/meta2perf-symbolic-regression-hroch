"""Freeze and validate the inputs, budgets and tasks for supervisor Job 2."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.experiments.grouped_cv.descriptors import apply_capped
from src.experiments.grouped_cv.protocol import DEFAULT_DATA, DEFAULT_FOLDS, make_split
from src.experiments.grouped_cv.settings import GENERATIONS, HROCH_SECONDS, hroch_settings, tasks
from src.experiments.grouped_cv.time_fold import final_configuration
from src.paths import ARCHIVED_METADATASET_DIR, SRC_DIR
from src.utils.artifact_integrity import (
    atomic_json, code_fingerprint, content_fingerprint, file_sha256, package_versions,
)
from src.utils.pipeline_integrity import read_meta_dataset


def implementation_files():
    files = [str(path.relative_to(SRC_DIR).as_posix())
             for path in (SRC_DIR / "experiments/grouped_cv").rglob("*")
             if path.suffix in {".py", ".sh", ".sbatch"}]
    return tuple(sorted(files + [
        "paths.py", "experiment_config.py", "utils/artifact_integrity.py", "utils/pipeline_integrity.py",
        "utils/slurm_resources.py", "utils/gp_initialization.py", "utils/gp_operators.py", "utils/gp_integrity.py",
        "equations/hroch.py", "experiments/baselines/benchmark.py", "experiments/baselines/benchmark_lodo.py",
        *[f"experiments/genetic_programming/train_configuration_{number:02d}.py" for number in range(1, 4)],
    ]))


def environment_versions():
    return package_versions(("numpy", "pandas", "scipy", "scikit-learn", "deap", "HROCH",
                             "pyBlindOpt", "EmptySpaceSearch", "torann", "threadpoolctl", "joblib"))


def prepare(directory: Path, *, data=DEFAULT_DATA, folds=DEFAULT_FOLDS,
            parameters=ARCHIVED_METADATASET_DIR / "base_classifier_hyperparameters.csv",
            generations=GENERATIONS, smoke=False, refit_policy="discovered_constants"):
    directory, data, folds, parameters = (Path(path).resolve() for path in (directory, data, folds, parameters))
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Choose an empty study directory: {directory}")
    if generations not in (2500, 5000) and not smoke:
        raise ValueError("Production DEAP must use a uniform 5,000 or 2,500 generations")
    if refit_policy != "discovered_constants":
        raise ValueError("Newly discovered structures require refitting their own constants")
    original = read_meta_dataset(data)
    mapping = pd.read_csv(folds)
    assignments = []
    for population in ("positive", "all"):
        for fold in range(5):
            split = make_split(original, mapping, population=population, fold=fold)
            assignments.append(split.assignment.assign(population=population, outer_fold=fold))
    capped = apply_capped(original, parameters)
    pd.testing.assert_frame_equal(original.drop(columns="Processing Units Number"),
                                  capped.drop(columns="Processing Units Number"))
    directory.mkdir(parents=True, exist_ok=True)
    inputs = directory / "inputs"
    inputs.mkdir()
    capped_path = inputs / "capped_meta_dataset.csv"
    capped.to_csv(capped_path, index=False)
    pd.concat(assignments, ignore_index=True).to_csv(directory / "split_assignments.csv", index=False)
    plan = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "smoke_test": smoke, "generations": generations, "hroch_seconds": 0.25 if smoke else HROCH_SECONDS,
        "inner_seed": 42, "selection_metric": "raw_inner_validation_MSE", "refit_policy": refit_policy,
        "refit_policy_confirmed": True,
        "refit_note": "Six and nineteen describe the historical equations. Newly discovered structures retain their own constant counts; no historical structure or constants are imported.",
        "inputs": {name: {"path": str(path), "sha256": file_sha256(path)} for name, path in
                   (("original", data), ("capped", capped_path), ("folds", folds), ("base_parameters", parameters))},
        "code_files": implementation_files(), "code_sha256": code_fingerprint(SRC_DIR, implementation_files()),
        "versions": environment_versions(), "hroch_settings": hroch_settings(smoke=smoke),
        "deap_configurations": {name: final_configuration(name) for name in ("01", "02", "03")},
        "tasks": tasks(),
        "resources": {"per_node_physical_core_budget": 63, "hroch_jobs_per_node": 10,
                      "deap_jobs_per_node": 15, "deap_workers_per_job": 3,
                      "baseline_array_concurrency_per_node": 8,
                      "note": "10 HROCH cores + 15*3 DEAP cores + up to 8 baseline cores = 63 per node. Dependent DEAP finalizers use cores freed by completed searches."},
    }
    plan["fingerprint"] = content_fingerprint(plan)
    atomic_json(directory / "study.json", plan)
    print(f"Frozen Job-2 study: {directory}")
    print("20 HROCH searches, 30 DEAP searches, 10 dependent DEAP selectors and 60 baseline fits.")
    if smoke:
        print("SMOKE TEST ONLY: outputs cannot be collected as production results.")
    return plan


def load(directory: Path, *, verify=True):
    plan = json.loads((Path(directory) / "study.json").read_text(encoding="utf-8"))
    fingerprint = plan.pop("fingerprint")
    if content_fingerprint(plan) != fingerprint:
        raise ValueError("The frozen study configuration changed")
    plan["fingerprint"] = fingerprint
    if verify:
        if code_fingerprint(SRC_DIR, tuple(plan["code_files"])) != plan["code_sha256"]:
            raise ValueError("Implementation changed after study preparation; use a fresh study")
        if environment_versions() != plan["versions"]:
            raise ValueError("Package versions changed after study preparation")
        for record in plan["inputs"].values():
            if file_sha256(Path(record["path"])) != record["sha256"]:
                raise ValueError(f"Frozen input changed: {record['path']}")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "check"))
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--parameters", type=Path, default=ARCHIVED_METADATASET_DIR / "base_classifier_hyperparameters.csv")
    parser.add_argument("--generations", type=int, default=GENERATIONS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.study_dir, data=args.data, folds=args.folds, parameters=args.parameters,
                generations=2 if args.smoke else args.generations, smoke=args.smoke)
    else:
        plan = load(args.study_dir)
        print(f"Frozen inputs, code and package versions match: {plan['fingerprint']}")


if __name__ == "__main__":
    main()
