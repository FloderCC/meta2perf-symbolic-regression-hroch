"""Selection and reporting helpers that keep outer-test outcomes out of fitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from src.equations.hroch import FEATURE_NAMES
from src.experiments.grouped_cv.expressions import finite_prediction


def arrays(rows):
    return rows.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float), rows["MCC"].to_numpy(dtype=float)


def candidate_scores(candidates, train, validation):
    """Score all final candidates without receiving any outer-test rows."""
    X_train, y_train = arrays(train)
    X_validation, y_validation = arrays(validation)
    records = []
    for candidate_id, predictor in candidates:
        training = finite_prediction(predictor, X_train)
        prediction = finite_prediction(predictor, X_validation) if training is not None else None
        with np.errstate(over="ignore", invalid="ignore"):
            train_mse = float(np.mean((training - y_train) ** 2)) if training is not None else np.inf
            mse = float(np.mean((prediction - y_validation) ** 2)) if prediction is not None else np.inf
        records.append(dict(candidate_id=str(candidate_id), validation_mse=mse,
                            training_mse=train_mse, valid=bool(np.isfinite(mse) and np.isfinite(train_mse)),
                            split="inner_validation"))
    return pd.DataFrame(records)


def choose_candidate(scores):
    valid = scores.loc[scores["valid"] & np.isfinite(scores["validation_mse"])].copy()
    if valid.empty:
        raise ValueError("No final candidate is finite on inner training and validation")
    # Stable candidate-id tie breaking never uses external scores or targets.
    return valid.sort_values(["validation_mse", "candidate_id"], kind="stable").iloc[0]


def predictions(rows, raw, *, lower, upper, model, population, descriptor, fold):
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (len(rows),) or not np.isfinite(raw).all():
        raise ValueError("The selected fitted model produced invalid outer-test predictions; no candidate fallback is allowed")
    result = rows[["row_id", "Dataset", "Sample Size", "Seed", "Model", "MCC"]].rename(columns={
        "Dataset": "dataset", "Sample Size": "size", "Seed": "seed", "Model": "classifier", "MCC": "y_true"})
    result = result.copy()
    result["y_pred_raw"] = raw
    result["y_pred"] = np.clip(raw, lower, upper)
    result["clip_min"], result["clip_max"] = lower, upper
    result["split"] = "outer_test"
    result["outer_fold"], result["population"] = fold, population
    result["method"], result["descriptor"] = model, descriptor
    return result


def metrics(y, prediction):
    y, prediction = np.asarray(y), np.asarray(prediction)
    denominator = np.abs(y) + np.abs(prediction)
    errors = np.divide(2 * np.abs(y - prediction), denominator,
                       out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
    return {"R2": float(r2_score(y, prediction)), "MAE": float(mean_absolute_error(y, prediction)),
            "sMAPE": float(np.mean(errors)), "rows": len(y)}


def metric_records(frame, *, scope):
    identifiers = {key: frame[key].iloc[0] for key in ("method", "descriptor", "population")}
    fold = int(frame["outer_fold"].iloc[0]) if scope == "fold" else "pooled"
    return [{**identifiers, "outer_fold": fold, "scope": scope, "prediction": column,
             "split": "outer_test",
             **metrics(frame["y_true"], frame[column])} for column in ("y_pred_raw", "y_pred")]
