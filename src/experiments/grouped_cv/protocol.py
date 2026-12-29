"""Fixed outer folds and dataset-level inner splits for the revision experiments."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.equations.hroch import FEATURE_NAMES
from src.experiment_config import dataset_list
from src.paths import ARCHIVED_METADATASET_DIR, OUTPUTS_DIR
from src.utils.artifact_integrity import (
    atomic_json, content_fingerprint, file_sha256, package_versions,
)
from src.utils.pipeline_integrity import read_meta_dataset

DEFAULT_DATA = ARCHIVED_METADATASET_DIR / "meta_dataset.csv"
DEFAULT_FOLDS = OUTPUTS_DIR / "folds" / "folds.csv"
GROUPED_INPUT_ENV = "META2PERF_GROUPED_TRAINING_INPUT"


@dataclass
class GroupedSplit:
    """Keep row identities and dataset membership separate from numeric inputs."""
    rows: pd.DataFrame
    assignment: pd.DataFrame
    fold: int
    population: str
    seed: int

    def partition(self, split: str) -> pd.DataFrame:
        if split not in {"inner_train", "inner_validation", "outer_test"}:
            raise ValueError(f"Unknown split: {split}")
        return self.rows.loc[self.rows["split"].eq(split)].copy()

    def summary(self) -> dict:
        return {
            "outer_fold": self.fold, "population": self.population, "inner_seed": self.seed,
            "datasets": self.assignment.groupby("split")["Dataset"].apply(list).to_dict(),
            "rows": {str(key): int(value) for key, value in self.rows["split"].value_counts().items()},
            "feature_order": list(FEATURE_NAMES),
        }


def make_split(frame: pd.DataFrame, mapping: pd.DataFrame, *, fold: int = 0,
               population: str = "all", seed: int = 42) -> GroupedSplit:
    """Choose memberships before applying the population filter; never use targets to split."""
    if population not in {"positive", "all"}:
        raise ValueError("Population must be positive or all")
    if set(mapping.columns) != {"Dataset", "fold"} or mapping.isna().any().any():
        raise ValueError("folds.csv must contain complete Dataset and fold columns only")
    expected = {item[0] for item in dataset_list}
    if mapping["Dataset"].duplicated().any() or set(mapping["Dataset"]) != expected:
        raise ValueError("folds.csv must assign each of the 65 configured datasets exactly once")
    if mapping.groupby("fold").size().to_dict() != {index: 13 for index in range(5)}:
        raise ValueError("Expected five folds numbered 0..4, each containing 13 datasets")
    if fold not in range(5):
        raise ValueError("The outer fold must be in 0..4")
    if set(frame["Dataset"]) != expected:
        raise ValueError("The meta-dataset must cover the 65 configured datasets")
    if frame.duplicated(["Dataset", "Sample Size", "Seed", "Model"]).any():
        raise ValueError("Duplicate base-task/classifier identities in the meta-dataset")
    train_names, validation_names = train_test_split(
        sorted(mapping.loc[mapping["fold"].ne(fold), "Dataset"]),
        test_size=0.2, random_state=seed,
    )
    assignment = mapping.sort_values("Dataset").reset_index(drop=True).copy()
    assignment["split"] = "outer_test"
    assignment.loc[assignment["Dataset"].isin(train_names), "split"] = "inner_train"
    assignment.loc[assignment["Dataset"].isin(validation_names), "split"] = "inner_validation"
    rows = frame.copy()
    rows.insert(0, "row_id", np.arange(len(rows)))
    rows = rows.merge(assignment, on="Dataset", how="left", validate="many_to_one", sort=False)
    if population == "positive":
        rows = rows.loc[rows["MCC"].gt(0)].copy()
    if set(rows["Dataset"]) != expected:
        raise ValueError("A configured dataset has no rows in the selected population")
    if not rows.groupby("Dataset")["split"].nunique().eq(1).all():
        raise ValueError("An original dataset crosses split boundaries")
    return GroupedSplit(rows, assignment, fold, population, seed)


def load_split(data: Path = DEFAULT_DATA, folds: Path = DEFAULT_FOLDS, **kwargs) -> GroupedSplit:
    return make_split(read_meta_dataset(Path(data)), pd.read_csv(folds), **kwargs)


def write_training_input(path: Path, split: GroupedSplit, context: dict, *, smoke: bool = False) -> dict:
    """Export only inner-training values for the GP engine and its worker imports."""
    training = split.partition("inner_train")
    if smoke:
        training = training.iloc[:40]
    X = training.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
    y = training["MCC"].to_numpy(dtype=float)
    if not len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Inner-training values must be finite and nonempty")
    with path.open("xb") as handle:
        np.savez_compressed(handle, X=X, y=y)
    metadata = {
        **context, "feature_order": list(FEATURE_NAMES), "training_rows": len(y),
        "training_row_ids": training["row_id"].tolist(),
        "data_sha256": file_sha256(path), "smoke_test": smoke,
        "versions": package_versions(("numpy", "pandas", "scikit-learn", "deap",
                                       "pyBlindOpt", "EmptySpaceSearch", "torann")),
    }
    metadata["fingerprint"] = content_fingerprint(metadata)
    atomic_json(path.with_suffix(".json"), metadata)
    return metadata


def load_engine_training(path: Path):
    """Load a verified inner-training-only input; no validation or held-out values are present."""
    import json
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    fingerprint = metadata.pop("fingerprint")
    if content_fingerprint(metadata) != fingerprint or file_sha256(path) != metadata["data_sha256"]:
        raise ValueError("Grouped GP input does not match its training context")
    metadata["fingerprint"] = fingerprint
    if metadata["feature_order"] != list(FEATURE_NAMES):
        raise ValueError("Grouped GP feature order changed")
    with np.load(path, allow_pickle=False) as archive:
        X, y = archive["X"], archive["y"]
    if X.shape != (metadata["training_rows"], len(FEATURE_NAMES)) or y.shape != (len(X),):
        raise ValueError("Invalid grouped GP input dimensions")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite grouped GP training input")
    return X, y, metadata
