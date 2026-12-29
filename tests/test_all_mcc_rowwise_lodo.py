"""Job 1 must retain nonpositive runs, training isolation, bounded allocations and provenance."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import subprocess
import sys

import numpy as np
import pandas as pd

from src.experiments.all_mcc import evaluate_rowwise_lodo as job


@contextmanager
def study_case():
    with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as output:
        base = Path(temporary)
        frame = job.read_meta_dataset(job.DEFAULT_DATA).groupby("Dataset", sort=False).head(2).copy().reset_index(drop=True)
        frame["MCC"] = np.resize([-0.1, 0.3, 0.7], len(frame))
        data, parameters = base / "input.csv", base / "parameters.json"
        frame.to_csv(data, index=False)
        parameters.write_text(job.DEFAULT_PARAMETERS.read_text())
        root = base / "study"
        plan = job.prepare(root, data, parameters, smoke=True)
        yield SimpleNamespace(root=root, plan=plan, frame=job.data_rows(data), data=data, parameters=parameters, output=output)


def fake_completed_tasks(case):
    for task in case.plan["tasks"]:
        directory = case.root / "tasks" / task["id"]
        directory.mkdir(parents=True)
        train, test = job.partition(case.frame, case.plan, task)
        methods = [task["method"] + "_" + optimizer for optimizer in case.plan["optimizers"]] if task["method"] in job.FIXED else [task["method"]]
        frames = []
        for method in methods:
            parts = [(test, "outer_test" if task["mode"] == "lodo" else "test")]
            if task["mode"] == "rowwise":
                parts.insert(0, (train, "train"))
            for rows, label in parts:
                raw = np.full(len(rows), float(train["MCC"].mean()))
                if method.startswith("DEAP"):
                    raw[0] = np.nan
                frames.append(job.emit_predictions(rows, raw, train, task, method, label))
        pd.concat(frames, ignore_index=True).to_csv(directory / "predictions.csv", index=False)
        (directory / "fit.json").write_text(json.dumps({"training_rows": len(train)}))
        names = ["predictions.csv", "fit.json"]
        job.atomic_json(directory / "task.json", dict(study_fingerprint=case.plan["fingerprint"], task=task,
            status="complete", outputs={name: job.file_sha256(directory / name) for name in names}))
        (directory / "DONE").write_text("complete")


class AllMccRowwiseLodoTests(unittest.TestCase):
    def test_public_module_and_direct_worker_entry_points_and_reference_source(self):
        self.assertEqual(job.ROOT, Path(__file__).resolve().parents[1])
        self.assertEqual(job.DEFAULT_PARAMETERS.parent, Path(job.__file__).parent)
        self.assertEqual(job.file_sha256(job.DEFAULT_PARAMETERS), job.file_sha256(job.ROOT / job.HISTORICAL_PARAMETERS_SOURCE))
        for entry in (["-m", "src.experiments.all_mcc.evaluate_rowwise_lodo"], [str(Path(job.__file__).resolve())]):
            result = subprocess.run([sys.executable, *entry, "--help"], cwd=job.ROOT,
                                    capture_output=True, text=True, timeout=30, check=True)
            self.assertIn("prepare", result.stdout)
            self.assertIn("submit", result.stdout)
            self.assertIn("status", result.stdout)

    def test_prepare_preserves_all_rows_and_fixed_source_parameters(self):
        with study_case() as case:
            self.assertEqual(len(case.frame), 130)
            self.assertEqual(case.plan["nonpositive_rows"], int(case.frame.MCC.le(0).sum()))
            self.assertEqual(len(case.plan["datasets"]), 65)
            self.assertEqual(len(case.plan["tasks"]), 594)
            self.assertFalse(set(case.plan["rowwise_train_ids"]) & set(case.plan["rowwise_test_ids"]))
            self.assertEqual(set(case.plan["rowwise_train_ids"]) | set(case.plan["rowwise_test_ids"]), set(range(130)))
            self.assertEqual(case.plan["reference_parameters"], job.read_json(case.parameters))
            self.assertEqual(len(job.hroch.COEFFICIENT_NAMES), 6)
            self.assertEqual(len(job.extended.COEFFICIENT_NAMES), 19)
            self.assertIn("conditional", case.plan["lodo_limitation"])
            self.assertEqual(job.load_plan(case.root), case.plan)

    def test_lodo_excludes_all_rows_of_the_held_out_dataset(self):
        with study_case() as case:
            for task in case.plan["tasks"]:
                if task["mode"] != "lodo":
                    continue
                train, test = job.partition(case.frame, case.plan, task)
                self.assertEqual(set(test.Dataset), {task["heldout"]})
                self.assertNotIn(task["heldout"], set(train.Dataset))
                self.assertEqual(len(train) + len(test), len(case.frame))

    def test_fallback_does_not_depend_on_test_targets(self):
        with study_case() as case:
            task = next(t for t in case.plan["tasks"] if t["mode"] == "lodo")
            train, test = job.partition(case.frame, case.plan, task)
            raw = np.resize([np.nan, 0.25], len(test))
            first = job.emit_predictions(test, raw, train, task, "DEAP", "outer_test")
            changed = test.copy()
            changed["MCC"] = 999
            second = job.emit_predictions(changed, raw, train, task, "DEAP", "outer_test")
            np.testing.assert_array_equal(first.y_pred_raw, second.y_pred_raw)
            np.testing.assert_array_equal(first.fallback_used, second.fallback_used)
            self.assertEqual(first.fallback_value.iloc[0], float(train.MCC.mean()))

    def test_production_shape_and_dependency_plan_fit_both_node_budgets(self):
        with study_case() as case:
            commands = dict(job.command_plan(case.root, case.plan, {"hroch_search": "100", "independent_case-hpc": "101", "independent_tars-hpc": "102"}))
            self.assertEqual(len(commands), 6)
            for command in commands.values():
                self.assertIn(str(Path(job.__file__).resolve()), command[-1])
                self.assertNotIn("tools/run_job1.py", command[-1].replace("\\", "/"))
            self.assertIn("--time=84:00:00", commands["hroch_search"])
            for node, cap in (("case-hpc", 62), ("tars-hpc", 63)):
                independent = commands["independent_" + node]
                self.assertIn(f"--array=0-263%{cap}", independent)
                self.assertIn("--mem=4G", independent)
                self.assertIn("--cpus-per-task=1", independent)
                self.assertLessEqual(cap + (node == "case-hpc"), 63)
                self.assertLessEqual(cap * 4 + (8 if node == "case-hpc" else 0), 448)
                fresh = commands["fresh_lodo_" + node]
                expected_parent = "101" if node == "case-hpc" else "102"
                self.assertIn("--dependency=afterok:100:" + expected_parent, fresh)
                self.assertIn('"${SLURM_ARRAY_TASK_ID}"', fresh[-1])
            self.assertEqual(job.hroch_settings()["time_limit"], 72 * 3600)
            self.assertEqual(job.hroch_settings()["num_threads"], 1)

    def test_native_search_and_one_lodo_fit_use_real_library_and_verified_checkpoint(self):
        with study_case() as case:
            job.run_task(case.root, "rowwise_HROCH_search")
            directory = case.root / "tasks/rowwise_HROCH_search"
            selection = job.read_json(directory / "search_selection.json")
            rowtest = set(case.plan["rowwise_test_ids"])
            self.assertFalse(rowtest & set(selection["inner_train_row_ids"]))
            self.assertFalse(rowtest & set(selection["inner_validation_row_ids"]))
            self.assertEqual(set(selection["inner_train_row_ids"]) | set(selection["inner_validation_row_ids"]), set(case.plan["rowwise_train_ids"]))
            self.assertTrue((directory / "SEARCH_DONE.json").exists())
            checkpoint_hash = job.file_sha256(directory / "SEARCH_DONE.json")
            task = next(t for t in case.plan["tasks"] if t["method"] == "HROCH_search" and t["mode"] == "lodo")
            with patch.object(job.CompatibleSymbolicRegressor, "fit", side_effect=AssertionError("No second native search")):
                job.run_task(case.root, task["id"])
                train, _ = job.partition(case.frame, case.plan, case.plan["tasks"][0])
                job.search_once(case.root, case.plan, train)
            self.assertEqual(job.file_sha256(directory / "SEARCH_DONE.json"), checkpoint_hash)
            info = job.read_json(case.root / "tasks" / task["id"] / "fit.json")
            self.assertNotIn(task["heldout"], info["fit_dataset_names"])

    def test_fixed_coefficient_tasks_use_real_existing_optimizers(self):
        with study_case() as case:
            for method, count in (("HROCH_fixed", 6), ("DEAP_fixed", 19)):
                task = next(t for t in case.plan["tasks"] if t["mode"] == "rowwise" and t["method"] == method)
                job.run_task(case.root, task["id"])
                fit = job.read_json(case.root / "tasks" / task["id"] / "fit.json")
                self.assertEqual(set(fit["models"]), {method + "_DE", method + "_EGWO"})
                for detail in fit["models"].values():
                    self.assertEqual(len(detail["coefficients"]), count)
                    self.assertEqual(len(detail["best_mse_history"]), 2)
                before = job.file_sha256(case.root / "tasks" / task["id"] / "task.json")
                job.run_task(case.root, task["id"])
                self.assertEqual(job.file_sha256(case.root / "tasks" / task["id"] / "task.json"), before)

    def test_all_reference_tasks_fit_with_the_historical_parameter_source(self):
        with study_case() as case:
            for method in job.REFERENCES:
                task = next(t for t in case.plan["tasks"] if t["mode"] == "rowwise" and t["method"] == method)
                job.run_task(case.root, task["id"])
                job.verify_task(case.root, case.plan, task)

    def test_complete_collection_checks_every_method_and_retains_nonpositive_diagnostics(self):
        with study_case() as case:
            fake_completed_tasks(case)
            job.collect(case.root)
            destination = case.root / "results"
            self.assertTrue(job.read_json(destination / "completion.json")["complete"])
            counts = pd.read_csv(destination / "failed_runs_by_classifier.csv")
            self.assertEqual(counts.nonpositive_runs.sum(), case.frame.MCC.le(0).sum())
            metrics = pd.read_csv(destination / "metrics.csv")
            self.assertTrue(metrics["evaluation"].isin(["rowwise", "lodo"]).all())
            self.assertTrue(metrics["optimistic_finite_only"].any())
            self.assertTrue(metrics.loc[metrics.evaluation.eq("rowwise"), "split"].eq("test").all())
            self.assertTrue(metrics.loc[metrics.evaluation.eq("lodo"), "split"].eq("outer_test").all())
            diagnostics = pd.read_csv(destination / "nonpositive_diagnostics.csv")
            pooled = diagnostics[(diagnostics.outer_fold == "pooled") & (diagnostics.evaluation == "lodo")]
            self.assertTrue(pooled.nonpositive_rows.eq(case.frame.MCC.le(0).sum()).all())
            lodo = pd.read_csv(destination / "lodo_predictions.csv")
            self.assertEqual(lodo.method.nunique(), 11)
            self.assertEqual(len(lodo), 11 * len(case.frame))
            self.assertTrue(lodo.interpretation.eq("conditional_fixed_structure_LODO").all())
            report = (destination / "rowwise_report.md").read_text()
            self.assertIn("# Job 1 rowwise:", report)
            self.assertIn("fixed before Job-1 execution", report)
            self.assertNotIn("The positive/all populations overlap", report)
            job.collect(case.root)
            self.assertIn("JOB1_ALREADY_COMPLETE", case.output.getvalue())
            source = case.root / "tasks" / case.plan["tasks"][0]["id"] / "fit.json"
            source.write_text("changed after collection")
            with self.assertRaisesRegex(ValueError, "output changed"):
                job.collect(case.root)

    def test_collection_rejects_mislabeled_training_rows_and_heldout_datasets(self):
        with study_case() as case:
            fake_completed_tasks(case)
            predictions = pd.concat([pd.read_csv(case.root / "tasks" / task["id"] / "predictions.csv",
                keep_default_na=False, na_values={"y_pred_original_raw": ["", "nan", "NaN"]})
                for task in case.plan["tasks"]], ignore_index=True)
            job.verify_predictions(predictions, case.plan, case.frame)
            bad = predictions.copy()
            row = bad.index[(bad.evaluation == "rowwise") & (bad.split == "train")][0]
            bad.loc[row, "split"] = "test"
            with self.assertRaisesRegex(ValueError, "frozen partition"):
                job.verify_predictions(bad, case.plan, case.frame)
            bad = predictions.copy()
            bad.loc[bad.evaluation == "lodo", "heldout_dataset"] = "wrong dataset"
            with self.assertRaisesRegex(ValueError, "frozen partition"):
                job.verify_predictions(bad, case.plan, case.frame)

    def test_unknown_submission_response_is_durable_and_cannot_duplicate_jobs(self):
        with study_case() as case:
            # Only submission guards are exercised here; no production job is launched.
            plan = deepcopy(case.plan)
            plan["smoke_test"] = False
            calls = []
            def execute(argv, **kwargs):
                if argv[0] == "sbatch" and "--test-only" not in argv:
                    calls.append(argv)
                    return SimpleNamespace(stdout="100" if len(calls) == 1 else "uncertain response")
                return SimpleNamespace(stdout="node ready")
            with patch.object(job, "load_plan", return_value=plan), \
                 patch("tools.hroch_namespace_compat.check", return_value={"self_check": "passed"}), \
                 patch.object(job.subprocess, "run", side_effect=execute):
                with self.assertRaisesRegex(RuntimeError, "Uncertain sbatch"):
                    job.submit(case.root)
                self.assertTrue((case.root / "submission_in_progress.json").exists())
                with self.assertRaisesRegex(RuntimeError, "Uncertain submission marker"):
                    job.submit(case.root, resume_submit=True)
            self.assertEqual(len(calls), 2)
            self.assertEqual(pd.read_csv(case.root / "jobs.tsv", sep="\t").job_id.tolist(), [100])

    def test_frozen_inputs_and_task_outputs_are_checked(self):
        with study_case() as case:
            before = case.parameters.read_bytes()
            case.parameters.write_text("{}")
            with self.assertRaisesRegex(ValueError, "input changed"):
                job.load_plan(case.root)
            case.parameters.write_bytes(before)
            fake_completed_tasks(case)
            path = case.root / "tasks" / case.plan["tasks"][0]["id"] / "predictions.csv"
            path.write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "output changed"):
                job.collect(case.root)
            self.assertFalse((case.root / "results").exists())


if __name__ == "__main__":
    unittest.main()
