"""Collect saved Job-2 results using the supervisor-approved training-mean fallback."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.equations.hroch import FEATURE_NAMES
from src.experiments.grouped_cv.collect import verify_coverage
from src.experiments.grouped_cv.evaluation import metrics, predictions
from src.experiments.grouped_cv.expressions import DeapExpression
from src.experiments.grouped_cv.protocol import load_split
from src.experiments.grouped_cv.study import load
from src.experiments.grouped_cv.worker import validate_completed
from src.utils.artifact_integrity import atomic_json, file_sha256

POLICY = "outer_training_mean_fallback_v1"
PREDICTION_FAILURE = "The selected fitted model produced invalid outer-test predictions; no candidate fallback is allowed"
DISCLOSURE = (
    "After detecting nonfinite predictions on the outer test sets, we added a prediction fallback: "
    "a nonfinite output is replaced with the mean MCC of the corresponding outer-training fold and population. "
    "The same rule applies to every DEAP case and every other evaluated method. Selected expressions, fitted "
    "constants and configurations are preserved. Primary results include all held-out rows with the fallback; "
    "secondary finite-only results exclude the failed rows and are optimistic because they condition on "
    "prediction validity. Failure rates are reported as a limitation of expression generalization. "
    "This is a post-hoc protocol amendment, not the unchanged prespecified evaluation."
)
GROUP = ["population", "method", "descriptor"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def remember(sources, path):
    path = path.resolve()
    digest = file_sha256(path)
    if str(path) in sources and sources[str(path)] != digest:
        raise ValueError(f"Source changed during evaluation: {path}")
    sources[str(path)] = digest


def training_reference(split):
    train = split.rows.loc[split.rows["split"].ne("outer_test")]
    test = split.partition("outer_test")
    if set(train["Dataset"]) & set(test["Dataset"]):
        raise ValueError("An original dataset crosses outer training and test")
    y = train["MCC"].to_numpy(dtype=float)
    if not len(y) or not np.isfinite(y).all():
        raise ValueError("Fallback requires finite, nonempty outer-training targets")
    return train, float(np.mean(y)), float(y.min()), float(y.max())


def apply_fallback(rows, raw, *, fallback, lower, upper, task, method):
    """Use only output finiteness to trigger replacement; never inspect test targets."""
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (len(rows),):
        raise ValueError("Wrong prediction shape; missing rows are not nonfinite predictions")
    if not np.isfinite([fallback, lower, upper]).all() or not lower <= fallback <= upper:
        raise ValueError("Invalid training-derived fallback or clipping bounds")
    mask = ~np.isfinite(raw)
    effective = raw.copy()
    effective[mask] = fallback
    result = predictions(rows, effective, lower=lower, upper=upper, model=method,
                         population=task["population"], descriptor=task["descriptor"], fold=task["fold"])
    result["y_pred_original_raw"] = raw
    result["fallback_used"] = mask
    result["fallback_value"] = fallback
    result["original_output_status"] = np.select(
        [np.isnan(raw), np.isposinf(raw), np.isneginf(raw)], ["nan", "positive_infinity", "negative_infinity"], default="finite")
    result["task_id"] = task["id"]
    result["evaluation_policy"] = POLICY
    return result


def saved_deap(root, plan, task, selected, sources):
    directory = root / "tasks" / task["id"]
    own_path = directory / "candidate_scores.csv"
    remember(sources, own_path)
    own = read_csv(own_path, dtype={"candidate_id": str, "configuration": str})
    chosen = own.loc[own["candidate_id"].eq(str(selected["candidate_id"]))]
    if len(chosen) != 1:
        raise ValueError(f"Saved selected candidate is missing or ambiguous: {task['id']}")
    candidate = chosen.iloc[0]
    parent_task = next((item for item in plan["tasks"] if item["id"] in task["depends_on"]
                        and item.get("configuration") == selected["configuration"]), None)
    if parent_task is None or str(candidate["configuration"]) != selected["configuration"]:
        raise ValueError("Saved selected configuration does not match its original search")
    parent_path = root / "tasks" / parent_task["id"] / "candidate_scores.csv"
    remember(sources, parent_path)
    parent = read_csv(parent_path, dtype={"candidate_id": str, "configuration": str})
    source = parent.loc[parent["candidate_id"].eq(str(selected["candidate_id"]))]
    if len(source) != 1 or source.iloc[0]["expression"] != candidate["expression"]:
        raise ValueError("Saved selected expression does not match its completed search")
    model = DeapExpression(candidate["expression"])
    fit = selected["coefficient_fit"]
    if not np.array_equal(model.coefficients, np.asarray(fit["initial_coefficients"], dtype=float)):
        raise ValueError("Saved initial coefficients do not match the expression")
    fitted = np.asarray(fit["fitted_coefficients"], dtype=float)
    if fitted.shape != model.coefficients.shape or not np.isfinite(fitted).all():
        raise ValueError("Invalid saved fitted coefficients")
    model.coefficients = fitted
    if model.equation() != selected["equation"]:
        raise ValueError("Restored equation differs from the saved fitted equation")
    remember(sources, directory / "model.pkl")  # Provenance only; never unpickle or refit.
    return model


def original_predictions(root, plan, task, split, selected, complete, sources):
    directory = root / "tasks" / task["id"]
    test = split.partition("outer_test")
    method = "DEAP" if task["kind"] == "select_deap" else "HROCH" if task["kind"] == "hroch" else task["model"]
    model = saved_deap(root, plan, task, selected, sources) if task["kind"] == "select_deap" else None
    if complete:
        path = directory / "oof_predictions.csv"
        remember(sources, path)
        stored = read_csv(path)
        if stored["row_id"].duplicated().any() or set(stored["row_id"]) != set(test["row_id"]):
            raise ValueError("Stored predictions have duplicate or missing held-out rows")
        stored = stored.set_index("row_id").loc[test["row_id"]].reset_index()
        for field, column in (("dataset", "Dataset"), ("size", "Sample Size"), ("seed", "Seed"), ("classifier", "Model")):
            if not np.array_equal(stored[field].to_numpy(), test[column].to_numpy()):
                raise ValueError("Stored prediction identities do not match frozen test rows")
        for field, value in (("method", method), ("population", task["population"]),
                             ("descriptor", task["descriptor"]), ("outer_fold", task["fold"]), ("split", "outer_test")):
            if not stored[field].eq(value).all():
                raise ValueError(f"Stored prediction metadata mismatch: {field}")
        if not np.allclose(stored["y_true"], test["MCC"], rtol=0, atol=1e-14):
            raise ValueError("Stored test targets do not match frozen data")
        raw = stored["y_pred_raw"].to_numpy(dtype=float)
        _, _, lower, upper = training_reference(split)
        if not np.allclose(stored["clip_min"], lower) or not np.allclose(stored["clip_max"], upper):
            raise ValueError("Stored clipping bounds do not match outer training")
        finite = np.isfinite(raw)
        if not np.allclose(stored.loc[finite, "y_pred"], np.clip(raw[finite], lower, upper), rtol=0, atol=1e-14):
            raise ValueError("Stored finite clipped predictions differ from the frozen clipping policy")
        if model is not None:
            reproduced = model.predict(test.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float))
            if not np.allclose(raw, reproduced, rtol=1e-13, atol=1e-15, equal_nan=True):
                raise ValueError("Saved DEAP predictions do not match the saved fitted model")
        return raw, method, "verified_saved_predictions"
    if model is None:
        raise ValueError("An incomplete non-DEAP task has no supported saved predictions; no retraining is attempted")
    raw = model.predict(test.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float))
    if np.isfinite(raw).all():
        raise ValueError("Failed selector no longer reproduces its recorded prediction failure")
    return raw, method, "replayed_saved_deap_model"


def decimal_metric_values(y, prediction):
    """Avoid overflow in squared errors/sums without altering a single prediction."""
    with localcontext() as context:
        context.prec = 80
        actual = [Decimal.from_float(float(value)) for value in y]
        predicted = [Decimal.from_float(float(value)) for value in prediction]
        n = Decimal(len(actual))
        average = sum(actual, Decimal(0)) / n
        squared_error = absolute_error = total_variance = symmetric_error = Decimal(0)
        for observed, estimate in zip(actual, predicted):
            difference = abs(observed - estimate)
            squared_error += difference * difference
            absolute_error += difference
            total_variance += (observed - average) ** 2
            denominator = abs(observed) + abs(estimate)
            symmetric_error += 2 * difference / denominator if denominator else Decimal(0)
        # Match the existing sklearn force_finite convention for constant targets.
        r2 = (Decimal(1) - squared_error / total_variance if total_variance else
              Decimal(1) if squared_error == 0 else Decimal(0)) if len(actual) >= 2 else None
        result = {"R2": r2, "MAE": absolute_error / n, "sMAPE": symmetric_error / n}
        values, scientific = {}, []
        for name, value in result.items():
            if value is None:
                values[name] = np.nan
                continue
            converted = float(value)
            if np.isfinite(converted):
                values[name] = converted
            else:
                # This is a finite mathematical metric outside binary64 range.
                # Store scientific notation as text rather than infinity or a cap.
                values[name] = format(value, ".17E")
                scientific.append(name)
        values["rows"] = len(actual)
        values["metrics_backend"] = "decimal_80_digits"
        values["metrics_outside_float64_range"] = ",".join(scientific)
        return values


def safe_metric_values(y, prediction):
    y, prediction = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    if not len(y) or y.shape != prediction.shape or y.ndim != 1:
        raise ValueError("Metrics require nonempty matching one-dimensional arrays")
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require finite targets and effective predictions")
    if len(y) >= 2:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = metrics(y, prediction)
        if np.isfinite([values["R2"], values["MAE"], values["sMAPE"]]).all():
            return {**values, "metrics_backend": "float64", "metrics_outside_float64_range": ""}, "ok"
    values = decimal_metric_values(y, prediction)
    status = "r2_undefined_single_row" if len(y) == 1 else (
        "ok_decimal_scientific_notation" if values["metrics_outside_float64_range"] else "ok_decimal")
    return values, status


def summaries(frame):
    failures, datasets, concentration, primary, secondary = [], [], [], [], []
    for keys, population_part in frame.groupby(GROUP, sort=True):
        identity = dict(zip(GROUP, keys))
        for fold, part in [("pooled", population_part), *list(population_part.groupby("outer_fold", sort=True))]:
            ident = {**identity, "outer_fold": fold, "scope": "pooled" if fold == "pooled" else "fold"}
            count, total = int(part["fallback_used"].sum()), len(part)
            failures.append({**ident, "prediction_rows": total, "fallback_rows": count, "fallback_percent": 100 * count / total,
                             "finite_original_rows": total - count, "failed_datasets": part.loc[part["fallback_used"], "dataset"].nunique(),
                             "total_datasets": part["dataset"].nunique()})
            for primary_flag, subset, target in ((True, part, primary),
                                                (False, part.loc[~part["fallback_used"]], secondary)):
                for column in ("y_pred_raw", "y_pred"):
                    if len(subset):
                        try:
                            values, status = safe_metric_values(subset["y_true"].to_numpy(), subset[column].to_numpy())
                        except (ValueError, ArithmeticError) as error:
                            raise ValueError(f"Metric calculation failed: {ident}, prediction={column}, primary={primary_flag}: {error}") from error
                    else:
                        values, status = dict(R2=np.nan, MAE=np.nan, sMAPE=np.nan, rows=0), "no_finite_original_predictions"
                    target.append({**ident, "prediction": column, **values, "metric_status": status,
                                   "evaluation_policy": POLICY, "fallback_rows_in_full_set": count,
                                   "excluded_rows": 0 if primary_flag else count,
                                   "max_abs_prediction": float(np.max(np.abs(subset[column].to_numpy()))) if len(subset) else np.nan,
                                   "optimistic_finite_only": not primary_flag, "split": "outer_test"})
        dataset_counts = population_part.groupby(["outer_fold", "dataset"], sort=True)["fallback_used"].agg(["size", "sum"]).reset_index()
        dataset_counts = dataset_counts.sort_values(["sum", "dataset"], ascending=[False, True], kind="stable")
        overall = int(dataset_counts["sum"].sum())
        cumulative = 0
        for rank, (_, row) in enumerate(dataset_counts.iterrows(), 1):
            count, size = int(row["sum"]), int(row["size"])
            cumulative += count
            datasets.append({**identity, "outer_fold": int(row["outer_fold"]), "dataset": row["dataset"], "prediction_rows": size,
                             "fallback_rows": count, "fallback_percent": 100 * count / size,
                             "share_of_method_population_fallback_percent": 100 * count / overall if overall else 0,
                             "cumulative_fallback_percent": 100 * cumulative / overall if overall else 0, "rank": rank})
        counts = dataset_counts["sum"].to_numpy(dtype=int)
        concentration.append({**identity, "fallback_rows": overall, "datasets_with_fallback": int((counts > 0).sum()),
                              "total_datasets": len(counts), "top_dataset_share_percent": 100 * counts[:1].sum() / overall if overall else 0,
                              "top3_datasets_share_percent": 100 * counts[:3].sum() / overall if overall else 0,
                              "datasets_covering_95_percent_of_fallbacks": int(np.searchsorted(np.cumsum(counts), 0.95 * overall) + 1) if overall else 0})
    numerical_audit = pd.DataFrame(primary + secondary)
    numerical_audit = numerical_audit.loc[numerical_audit["metrics_backend"].eq("decimal_80_digits")].copy()
    return {"metrics_primary_fallback.csv": pd.DataFrame(primary), "metrics_secondary_finite_only_optimistic.csv": pd.DataFrame(secondary),
            "metric_numerical_audit.csv": numerical_audit,
            "failure_rates.csv": pd.DataFrame(failures), "failure_rates_by_dataset.csv": pd.DataFrame(datasets),
            "failure_concentration.csv": pd.DataFrame(concentration)}


def markdown_table(frame, columns):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        values = [f"{row[col]:.6g}" if isinstance(row[col], (float, np.floating)) else str(row[col]) for col in columns]
        lines.append("| " + " | ".join(value.replace("|", "\\|") for value in values) + " |")
    return "\n".join(lines)


def report_text(tables):
    metric_cols = GROUP + ["prediction", "R2", "MAE", "sMAPE", "rows", "excluded_rows"]
    primary = tables["metrics_primary_fallback.csv"]
    secondary = tables["metrics_secondary_finite_only_optimistic.csv"]
    failures = tables["failure_rates.csv"]
    return ("# Job 2: approved training-mean fallback evaluation\n\n" + DISCLOSURE + "\n\n"
            + "Numerical reporting: finite predictions are retained even when extremely large. If float64 metric "
            + "arithmetic overflows, the same metric is recomputed using 80-digit Decimal arithmetic. A finite "
            + "metric outside float64 range is stored as scientific-notation text, without saturation or extra "
            + "prediction replacements. See metric_numerical_audit.csv and metrics_backend/metric_status.\n\n"
            + "## Primary results: complete held-out coverage with fallback\n\n"
            + markdown_table(primary.loc[primary["scope"].eq("pooled")], metric_cols)
            + "\n\n## Failure rates: original predictions before replacement\n\n"
            + markdown_table(failures, GROUP + ["outer_fold", "fallback_rows", "prediction_rows", "fallback_percent", "failed_datasets"])
            + "\n\n## Concentration of failures by dataset\n\n"
            + markdown_table(tables["failure_concentration.csv"], GROUP + ["datasets_with_fallback", "total_datasets", "top_dataset_share_percent", "top3_datasets_share_percent", "datasets_covering_95_percent_of_fallbacks"])
            + "\n\nDetailed counts and cumulative shares for every dataset are in failure_rates_by_dataset.csv. "
            + "The positive/all populations overlap; their prediction rows are not independent observations.\n\n"
            + "## Secondary results: finite original predictions only (optimistic)\n\n"
            + "These conditional metrics exclude failures and must not replace the primary complete-coverage results.\n\n"
            + markdown_table(secondary.loc[secondary["scope"].eq("pooled")], metric_cols) + "\n")


def existing_result(output, root, plan):
    manifest_path = output / "completion.json"
    if not manifest_path.exists():
        raise FileExistsError("Output exists without verified completion; preserve it and choose a fresh --output-dir")
    record = read_json(manifest_path)
    if record.get("complete") is not True:
        raise ValueError("Existing derived evaluation is not complete")
    if (record.get("study_fingerprint"), record.get("evaluation_policy"), record.get("source_study")) != (plan["fingerprint"], POLICY, str(root)):
        raise ValueError("Existing evaluation belongs to a different study or policy")
    if record.get("helper_sha256") != file_sha256(Path(__file__)):
        raise ValueError("Existing evaluation was made with a different helper; use a fresh --output-dir")
    for path, digest in record["source_sha256"].items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"Source changed after derived evaluation: {path}")
    for name, digest in record["outputs"].items():
        if file_sha256(output / name) != digest:
            raise ValueError(f"Derived output changed: {name}")
    print(f"ALREADY_COMPLETE_AND_VERIFIED: {output}")
    return record


def evaluate(root, output=None):
    root = Path(root).resolve()
    plan = load(root)
    if plan["smoke_test"]:
        raise ValueError("This recovery helper requires a production study")
    output = Path(output).resolve() if output is not None else root / "derived_evaluations" / POLICY
    if output == root or output in root.parents or (output.is_relative_to(root) and not output.is_relative_to(root / "derived_evaluations")):
        raise ValueError("Derived evaluation must not overwrite the source study or its task directories")
    if output.exists():
        return existing_result(output, root, plan)
    sources, frames, selections, candidates, traces = {}, [], [], [], []
    remember(sources, root / "study.json")
    helper_hash = file_sha256(Path(__file__))
    splits = {}
    for task in plan["tasks"]:
        directory = root / "tasks" / task["id"]
        remember(sources, directory / "run_config.json")
        manifest = read_json(directory / "run_config.json")
        if manifest.get("study_fingerprint") != plan["fingerprint"] or manifest.get("task") != task:
            raise ValueError(f"Saved task identity mismatch: {task['id']}")
        complete = (directory / "DONE").exists()
        if complete:
            validate_completed(directory, plan)
            remember(sources, directory / "DONE")
            for name in manifest["outputs"]:
                remember(sources, directory / name)
        else:
            if task["kind"] != "select_deap" or not (directory / "FAILED").exists():
                raise ValueError(f"Unresolved task outside supported saved-selector recovery: {task['id']}")
            remember(sources, directory / "FAILED")
            remember(sources, directory / "run.log")
            if PREDICTION_FAILURE not in (directory / "run.log").read_text(encoding="utf-8", errors="replace"):
                raise ValueError("Incomplete selector has a different failure; inspect it first")
        if task["kind"] in {"deap", "hroch"}:
            scores = read_csv(directory / "candidate_scores.csv", dtype={"candidate_id": str}).assign(
                task_id=task["id"], population=task["population"], outer_fold=task["fold"], descriptor=task["descriptor"])
            candidates.append(scores)
            if task["kind"] == "deap" and read_json(directory / "search_summary.json")["completed_generations"] != plan["generations"]:
                raise ValueError("Search generation budget is incomplete")
            for name in ("convergence.csv", "final_training_scores.csv"):
                if (directory / name).exists():
                    traces.append(read_csv(directory / name).assign(task_id=task["id"], population=task["population"], outer_fold=task["fold"], descriptor=task["descriptor"]))
        if task["kind"] == "deap":
            continue
        path = directory / "selected_model.json"
        remember(sources, path)
        selected = read_json(path)
        key = (task["population"], task["fold"], task["descriptor"])
        if key not in splits:
            splits[key] = load_split(Path(plan["inputs"][task["descriptor"]]["path"]), Path(plan["inputs"]["folds"]["path"]),
                                     fold=task["fold"], population=task["population"])
        split = splits[key]
        train, mean, lower, upper = training_reference(split)
        if selected["fit_rows"] != len(train) or selected["fit_dataset_names"] != sorted(train["Dataset"].unique().tolist()):
            raise ValueError("Saved fitted model used a different training partition")
        raw, method, source = original_predictions(root, plan, task, split, selected, complete, sources)
        frame = apply_fallback(split.partition("outer_test"), raw, fallback=mean, lower=lower, upper=upper, task=task, method=method)
        frame["prediction_source"] = source
        frames.append(frame)
        selections.append(dict(task_id=task["id"], population=task["population"], outer_fold=task["fold"], descriptor=task["descriptor"],
                               method=method, selected_model=selected, prediction_source=source, source_task_complete=complete,
                               fallback_mean=mean, outer_training_rows=len(train)))
        if task["kind"] == "select_deap" or frame["fallback_used"].any():
            print(f"{task['id']}: replacements={int(frame['fallback_used'].sum())}/{len(frame)}; training_mean={mean:.12g}", flush=True)
    frame = pd.concat(frames, ignore_index=True)
    verify_coverage(frame, plan)
    tables = summaries(frame)
    load(root)
    for path, digest in sources.items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"Saved source changed during collection: {path}")
    if helper_hash != file_sha256(Path(__file__)):
        raise ValueError("Evaluation helper changed during execution")
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "oof_predictions.csv", index=False)
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    pd.concat(candidates, ignore_index=True).to_csv(output / "candidate_scores.csv", index=False)
    if traces:
        pd.concat(traces, ignore_index=True).to_csv(output / "convergence.csv", index=False)
    atomic_json(output / "selected_models.json", {"models": selections})
    (output / "expressions.txt").write_text("\n\n".join(item["task_id"] + "\n" + item["selected_model"]["equation"] for item in selections if "equation" in item["selected_model"]), encoding="utf-8")
    (output / "report.md").write_text(report_text(tables), encoding="utf-8")
    (output / "reporting_text.md").write_text("# Manuscript disclosure\n\n" + DISCLOSURE + "\n\n# Response to reviewers\n\n"
        + "We explicitly report the nonfinite prediction counts and rates by fold, population and dataset. "
        + DISCLOSURE + "\n", encoding="utf-8")
    atomic_json(output / "protocol_amendment.json", dict(evaluation_policy=POLICY, approved_by="Mário Antunes", approval_date="2026-12-22",
        approval_source="Supervisor message supplied by the user in this conversation", post_hoc=True,
        rule="Replace a nonfinite prediction with the outer-training mean MCC of its fold and population",
        applies_to="All ten DEAP selections and every other evaluated method", operators_protected=False,
        expressions_constants_configurations_changed=False, model_selection_repeated=False, coefficient_refit_repeated=False,
        primary="All held-out rows with fallback", secondary="Finite original rows only; explicitly optimistic", disclosure=DISCLOSURE))
    outputs = {path.name: file_sha256(path) for path in output.iterdir() if path.is_file()}
    load(root)
    for path, digest in sources.items():
        if file_sha256(Path(path)) != digest:
            raise ValueError(f"Source changed while derived files were being written: {path}")
    record = dict(complete=True, study_fingerprint=plan["fingerprint"], source_study=str(root), evaluation_policy=POLICY,
                  created_utc=datetime.now(timezone.utc).isoformat(), post_hoc_protocol_amendment=True, helper_sha256=helper_hash,
                  model_count=len(selections), oof_rows=len(frame), fallback_rows=int(frame["fallback_used"].sum()),
                  source_sha256=sources, outputs=outputs, frozen_source_study_unchanged=True)
    atomic_json(output / "completion.json", record)
    print(f"FALLBACK_EVALUATION_COMPLETE: {output}")
    print("Primary results: metrics_primary_fallback.csv; secondary results: metrics_secondary_finite_only_optimistic.csv")
    print("Dataset concentration: failure_rates_by_dataset.csv and failure_concentration.csv")
    numerical = tables["metric_numerical_audit.csv"]
    if len(numerical):
        print(f"Metric arithmetic recomputed using Decimal: {len(numerical)} table rows; predictions unchanged.")
        print(numerical.loc[:, GROUP + ["outer_fold", "prediction", "optimistic_finite_only", "max_abs_prediction", "metric_status"]].to_string(index=False))
    deap = frame.loc[frame["method"].eq("DEAP")]
    print(f"DEAP replacement total: {int(deap['fallback_used'].sum())}/{len(deap)} ({100 * deap['fallback_used'].mean():.6f}%)")
    print("\nPrimary pooled metrics (raw and training-range-clipped predictions, with fallback):")
    primary = tables["metrics_primary_fallback.csv"]
    print(primary.loc[primary["scope"].eq("pooled"), GROUP + ["prediction", "R2", "MAE", "sMAPE", "rows"]].to_string(index=False))
    print("The original strict collector/task states are preserved; completion.json confirms this derived evaluation.")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("src/outputs/grouped_cv/job2_revision"))
    parser.add_argument("--output-dir", type=Path, help="Fresh destination; defaults to a versioned derived_evaluations directory")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.study_dir, args.output_dir)


if __name__ == "__main__":
    main()
