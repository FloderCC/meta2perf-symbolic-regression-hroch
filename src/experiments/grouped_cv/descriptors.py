"""Target-free capped tree-size descriptors, retaining the original log transform."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.pipeline_integrity import MODEL_KEYS, read_pipeline_table

TREE_MODELS = {"DT", "ExtraTree", "RF", "ExtraTrees", "HistGradientBoosting", "AdaBoost", "Bagging"}


def capped_nodes(model: str, parameters: dict, n_train: int) -> int:
    if model not in TREE_MODELS or n_train < 1:
        raise ValueError("Capped tree sizes require a supported tree model and positive n_train")
    depth = 1 if model == "AdaBoost" else parameters.get("max_depth")
    cap = 2 * n_train
    # Avoid constructing enormous integers for unconstrained or deep trees.
    per_tree = cap if depth is None or int(depth) >= cap.bit_length() else min(2 ** int(depth) - 1, cap)
    count = parameters.get("max_iter", 100) if model == "HistGradientBoosting" else parameters.get("n_estimators", 1)
    if per_tree < 1 or int(count) < 1:
        raise ValueError("Invalid tree depth or estimator count")
    return int(count) * per_tree


def apply_capped(rows: pd.DataFrame, parameters_path: Path) -> pd.DataFrame:
    """Use each row's base-task sample size and selected base-classifier parameters."""
    tuning = read_pipeline_table(parameters_path, "base_classifier_hyperparameters.csv")
    merged = rows.merge(tuning[[*MODEL_KEYS, "Model Parameters"]], on=MODEL_KEYS,
                        how="left", validate="one_to_one", sort=False)
    if merged["Model Parameters"].isna().any():
        raise ValueError("Missing base-task parameters for the capped descriptor")
    result = rows.copy()
    for index, row in merged.iterrows():
        if row["Model"] not in TREE_MODELS:
            continue
        n_sample = int(row["nr_inst"])
        # sklearn's test_size=0.2 uses ceil(n * 0.2) held-out observations.
        n_train = n_sample - math.ceil(n_sample * 0.2)
        literal = row["Model Parameters"].strip()
        parameters = ast.literal_eval(literal if literal.startswith("{") else "{" + literal + "}")
        result.iloc[index, result.columns.get_loc("Processing Units Number")] = math.log(
            capped_nodes(row["Model"], parameters, n_train))
    if not np.isfinite(result["Processing Units Number"]).all():
        raise ValueError("Nonfinite capped processing-unit descriptor")
    return result
