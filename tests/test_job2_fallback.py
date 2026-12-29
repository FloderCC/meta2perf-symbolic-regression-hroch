"""Approved fallback must use outer training only and preserve all saved scientific work."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.experiment_config import dataset_list
from src.experiments.grouped_cv import collect as frozen_collector
from src.experiments.grouped_cv.protocol import make_split
from src.experiments.grouped_cv.settings import tasks
from tools import evaluate_job2_fallback as recovery


@contextmanager
def saved_study(*, other_nonfinite=False, extreme_other=False):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        names = [entry[0] for entry in dataset_list]
        records = []
        for index, name in enumerate(names):
            for sample in range(2):
                row = {feature: 1.0 for feature in recovery.FEATURE_NAMES}
                row.update(Dataset=name, **{"Sample Size": 1.0 if sample else 0.5}, Seed=42, Model="classifier",
                           MCC=(0.2 + (index % 7) * 0.05) if sample else -0.1)
                row[recovery.FEATURE_NAMES[0]] = 0.0 if index == 1 else 0.5
                records.append(row)
        frame = pd.DataFrame(records)
        mapping = pd.DataFrame({"Dataset": names, "fold": [index % 5 for index in range(65)]})
        frame.to_csv(root / "input.csv", index=False)
        mapping.to_csv(root / "folds.csv", index=False)
        plan = dict(fingerprint="fallback-test", tasks=tasks(), generations=5000, smoke_test=False,
                    inputs={"original": {"path": str(root / "input.csv")}, "capped": {"path": str(root / "input.csv")},
                            "folds": {"path": str(root / "folds.csv")}})
        (root / "study.json").write_text(json.dumps(plan))
        cache = {}

        def split_for(data, folds, *, fold, population):
            key = fold, population
            if key not in cache:
                cache[key] = make_split(frame, mapping, fold=fold, population=population)
            return cache[key]

        def candidates(task):
            expression = "div(0.1, X0)" if task["fold"] == 1 else "add(X0, 0.1)"
            return pd.DataFrame([dict(candidate_id=f"{config}_000", configuration=config, expression=expression,
                                      validation_mse=0.01 + index, training_mse=0.01, valid=True, split="inner_validation")
                                 for index, config in enumerate(("01", "02", "03"))])

        for task in plan["tasks"]:
            directory = root / "tasks" / task["id"]
            directory.mkdir(parents=True)
            split = split_for(None, None, fold=task["fold"], population=task["population"])
            train, mean, lower, upper = recovery.training_reference(split)
            test = split.partition("outer_test")
            failed = task["kind"] == "select_deap" and task["fold"] == 1
            if task["kind"] == "deap":
                scores = candidates(task)
                scores = scores.loc[scores["configuration"].eq(task["configuration"])]
                scores.to_csv(directory / "candidate_scores.csv", index=False)
                (directory / "search_summary.json").write_text(json.dumps({"completed_generations": 5000}))
                (directory / "convergence.csv").write_text("generation,seconds\n5000,1.0\n")
            else:
                selected = dict(fit_dataset_names=sorted(train["Dataset"].unique().tolist()), fit_rows=len(train))
                method = "DEAP" if task["kind"] == "select_deap" else "HROCH" if task["kind"] == "hroch" else task["model"]
                if task["kind"] == "select_deap":
                    scores = candidates(task)
                    scores["selected"] = scores["candidate_id"].eq("01_000")
                    scores.to_csv(directory / "candidate_scores.csv", index=False)
                    model = recovery.DeapExpression(scores.iloc[0]["expression"])
                    initial = model.coefficients.copy()
                    model.coefficients[:] = 0.2
                    selected.update(candidate_id="01_000", configuration="01", equation=model.equation(),
                                    coefficient_fit=dict(initial_coefficients=initial.tolist(), fitted_coefficients=model.coefficients.tolist()))
                    raw = model.predict(test.loc[:, list(recovery.FEATURE_NAMES)].to_numpy(dtype=float))
                    (directory / "model.pkl").write_bytes(b"not unpickled: selected model reconstructed from source and saved coefficients")
                else:
                    raw = np.full(len(test), mean if task["kind"] == "baseline" else 0.3)
                    if extreme_other and task["id"] == "hroch_all_f3_original":
                        raw[0] = 1e200
                    selected.update(method=method, parameters={})
                    if task["kind"] == "hroch":
                        selected.update(equation="X0", candidate_id="native0")
                        pd.DataFrame([dict(candidate_id="native0", expression="X0", validation_mse=0.1)]).to_csv(directory / "candidate_scores.csv", index=False)
                        (directory / "model.pkl").write_bytes(b"native model preserved, no unpickling")
                (directory / "selected_model.json").write_text(json.dumps(selected))
                if not failed:
                    predictions = recovery.predictions(test, raw, lower=lower, upper=upper, model=method,
                        population=task["population"], descriptor=task["descriptor"], fold=task["fold"])
                    if other_nonfinite and task["id"] == "hroch_all_f2_original":
                        predictions.loc[predictions.index[0], ["y_pred_raw", "y_pred"]] = np.inf
                    predictions.to_csv(directory / "oof_predictions.csv", index=False)
            if failed:
                (directory / "FAILED").write_text("saved failure")
                (directory / "run.log").write_text("ValueError: " + recovery.PREDICTION_FAILURE)
                outputs = {}
            else:
                outputs = {path.name: recovery.file_sha256(path) for path in directory.iterdir() if path.is_file()}
                (directory / "DONE").write_text("complete")
            (directory / "run_config.json").write_text(json.dumps(dict(study_fingerprint=plan["fingerprint"], task=task,
                status="running" if failed else "complete", outputs=outputs)))
        with patch.object(recovery, "load", return_value=plan), \
             patch.object(recovery, "load_split", side_effect=split_for), \
             patch.object(frozen_collector, "load_split", side_effect=split_for), redirect_stdout(io.StringIO()) as output:
            yield root, plan, split_for, output


class FallbackTests(unittest.TestCase):
    def test_only_nonfinite_predictions_are_replaced_and_finite_values_are_exact(self):
        rows = pd.DataFrame(dict(row_id=range(5), Dataset=["D"] * 5, **{"Sample Size": [1] * 5}, Seed=[42] * 5,
                                 Model=["A"] * 5, MCC=[0.1] * 5))
        task = dict(id="selector", population="positive", descriptor="original", fold=0)
        raw = np.array([0.12345678901234567, 1e5, np.nan, np.inf, -np.inf])
        result = recovery.apply_fallback(rows, raw, fallback=0.4, lower=0, upper=1, task=task, method="DEAP")
        np.testing.assert_array_equal(result["y_pred_raw"].to_numpy()[:2], raw[:2])
        np.testing.assert_array_equal(result["y_pred_raw"].to_numpy()[2:], [0.4] * 3)
        self.assertEqual(result["fallback_used"].tolist(), [False, False, True, True, True])
        self.assertEqual(result["y_pred"].iloc[1], 1)
        with self.assertRaisesRegex(ValueError, "shape"):
            recovery.apply_fallback(rows, [np.nan], fallback=0.4, lower=0, upper=1, task=task, method="DEAP")

    def test_reference_includes_inner_validation_and_ignores_outer_test_targets(self):
        rows = pd.DataFrame(dict(Dataset=["a", "b", "test"], split=["inner_train", "inner_validation", "outer_test"], MCC=[0.2, 0.8, 999]))
        class Split:
            def __init__(self, rows):
                self.rows = rows
            def partition(self, value):
                return self.rows.loc[self.rows["split"].eq(value)]
        self.assertEqual(recovery.training_reference(Split(rows))[1:], (0.5, 0.2, 0.8))
        rows.loc[2, "MCC"] = -999
        self.assertEqual(recovery.training_reference(Split(rows))[1:], (0.5, 0.2, 0.8))

    def test_full_collection_reuses_searches_preserves_sources_and_is_idempotent(self):
        with saved_study(other_nonfinite=True, extreme_other=True) as (root, plan, split_for, output):
            before = {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            with patch("pickle.load", side_effect=AssertionError("No model unpickling")), \
                 patch("src.experiments.grouped_cv.worker.refit", side_effect=AssertionError("No coefficient refitting")):
                record = recovery.evaluate(root)
            self.assertEqual(record["model_count"], 90)
            self.assertEqual(record["fallback_rows"], 4)  # 1 positive DEAP, 2 all DEAP, 1 HROCH.
            for name, content in before.items():
                self.assertEqual((root / name).read_bytes(), content)
            destination = root / "derived_evaluations" / recovery.POLICY
            predictions = recovery.read_csv(destination / "oof_predictions.csv")
            for (population, fold), part in predictions.loc[predictions["fallback_used"]].groupby(["population", "outer_fold"]):
                mean = recovery.training_reference(split_for(None, None, fold=int(fold), population=population))[1]
                np.testing.assert_array_equal(part["y_pred_raw"], np.full(len(part), mean))
            rates = recovery.read_csv(destination / "failure_rates.csv")
            self.assertEqual(rates.loc[(rates["method"] == "DEAP") & (rates["scope"] == "pooled"), "fallback_rows"].sum(), 3)
            concentration = recovery.read_csv(destination / "failure_concentration.csv")
            deap = concentration.loc[concentration["method"].eq("DEAP")]
            self.assertTrue(deap["datasets_with_fallback"].eq(1).all())
            self.assertTrue(deap["top_dataset_share_percent"].eq(100).all())
            primary = recovery.read_csv(destination / "metrics_primary_fallback.csv")
            secondary = recovery.read_csv(destination / "metrics_secondary_finite_only_optimistic.csv")
            self.assertFalse(primary["optimistic_finite_only"].any())
            self.assertTrue(secondary["optimistic_finite_only"].all())
            numerical = recovery.read_csv(destination / "metric_numerical_audit.csv")
            self.assertTrue(numerical["method"].eq("HROCH").any())
            self.assertTrue(numerical["metrics_outside_float64_range"].eq("R2").any())
            self.assertEqual(primary.loc[primary["scope"].eq("pooled"), "rows"].sum() - secondary.loc[secondary["scope"].eq("pooled"), "rows"].sum(), 8)
            self.assertIn("post-hoc", (destination / "reporting_text.md").read_text())
            self.assertTrue((root / "tasks/select_deap_all_f1/FAILED").exists())
            self.assertFalse((root / "tasks/select_deap_all_f1/DONE").exists())
            self.assertEqual(recovery.evaluate(root), record)
            self.assertIn("ALREADY_COMPLETE_AND_VERIFIED", output.getvalue())

    def test_unknown_failure_is_not_replaced_by_a_mean_and_no_output_is_created(self):
        with saved_study() as (root, plan, _, _):
            (root / "tasks/select_deap_positive_f1/run.log").write_text("Unrelated storage failure")
            with self.assertRaisesRegex(ValueError, "different failure"):
                recovery.evaluate(root)
            self.assertFalse((root / "derived_evaluations").exists())

    def test_selected_configuration_cannot_be_changed_during_recovery(self):
        with saved_study() as (root, plan, _, _):
            path = root / "tasks/select_deap_positive_f1/selected_model.json"
            selected = recovery.read_json(path)
            selected["configuration"] = "02"
            path.write_text(json.dumps(selected))
            with self.assertRaisesRegex(ValueError, "configuration"):
                recovery.evaluate(root)
            self.assertFalse((root / "derived_evaluations").exists())

    def test_original_task_directory_cannot_be_selected_as_destination(self):
        with saved_study() as (root, plan, _, _):
            with self.assertRaisesRegex(ValueError, "overwrite"):
                recovery.evaluate(root, root / "tasks/new_output")

    def test_primary_includes_failures_secondary_excludes_them_and_empty_subset_is_explicit(self):
        rows = pd.DataFrame(dict(row_id=[0, 1], Dataset=["a", "b"], **{"Sample Size": [1, 1]}, Seed=[42, 42], Model=["A", "A"], MCC=[0.2, 0.8]))
        task = dict(id="x", population="positive", descriptor="original", fold=0)
        frame = recovery.apply_fallback(rows, [0.2, np.nan], fallback=0.5, lower=0.2, upper=0.8, task=task, method="DEAP")
        result = recovery.summaries(frame)
        main = result["metrics_primary_fallback.csv"].iloc[0]
        secondary = result["metrics_secondary_finite_only_optimistic.csv"].iloc[0]
        self.assertAlmostEqual(main["MAE"], 0.15)
        self.assertEqual(secondary["MAE"], 0)
        self.assertEqual(secondary["rows"], 1)
        frame = recovery.apply_fallback(rows, [np.nan, np.inf], fallback=0.5, lower=0.2, upper=0.8, task=task, method="DEAP")
        result = recovery.summaries(frame)
        secondary = result["metrics_secondary_finite_only_optimistic.csv"]
        self.assertTrue(secondary["metric_status"].eq("no_finite_original_predictions").all())

    def test_metric_overflow_is_recomputed_without_changing_normal_metrics(self):
        y, pred = np.array([0.2, 0.8, 0.4]), np.array([0.3, 0.7, 0.2])
        values, status = recovery.safe_metric_values(y, pred)
        self.assertEqual(status, "ok")
        for key, expected in recovery.metrics(y, pred).items():
            self.assertEqual(values[key], expected)
        y, pred = np.array([-10.0, 10.0]), np.array([1e155, -1e155])
        values, status = recovery.safe_metric_values(y, pred)
        self.assertEqual(status, "ok_decimal")
        self.assertTrue(np.isfinite(values["R2"]))
        self.assertAlmostEqual(values["R2"] / -1e308, 1, places=14)
        self.assertEqual(values["sMAPE"], 2)

    def test_r2_beyond_float64_range_is_finite_scientific_notation_matching_exact_rational(self):
        y, pred = [0.0, 1.0], [1e200, -1e200]
        values, status = recovery.safe_metric_values(y, pred)
        self.assertEqual(status, "ok_decimal_scientific_notation")
        self.assertEqual(values["metrics_outside_float64_range"], "R2")
        self.assertIsInstance(values["R2"], str)
        # Independent exact-rational oracle for these binary64 input numbers.
        actual = [Fraction(value) for value in y]
        predicted = [Fraction(value) for value in pred]
        mean = sum(actual) / len(actual)
        expected = 1 - sum((a - p) ** 2 for a, p in zip(actual, predicted)) / sum((a - mean) ** 2 for a in actual)
        with localcontext() as context:
            context.prec = 100
            oracle = Decimal(expected.numerator) / Decimal(expected.denominator)
            reported = Decimal(values["R2"])
            self.assertTrue(reported.is_finite())
            self.assertLess(abs((reported - oracle) / oracle), Decimal("1e-16"))
        self.assertAlmostEqual(values["MAE"] / 1e200, 1)
        self.assertEqual(values["sMAPE"], 2)

    def test_largest_finite_predictions_do_not_overflow_mae_or_smape(self):
        largest = np.finfo(float).max
        values, _ = recovery.safe_metric_values(np.array([0.1, 0.9] * 4), np.array([largest, -largest] * 4))
        self.assertEqual(values["MAE"], largest)
        self.assertEqual(values["sMAPE"], 2)
        self.assertTrue(Decimal(values["R2"]).is_finite())
        with self.assertRaisesRegex(ValueError, "finite"):
            recovery.safe_metric_values([0, 1], [0, np.inf])


if __name__ == "__main__":
    unittest.main()
