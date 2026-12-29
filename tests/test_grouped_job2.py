"""Supervisor Job-2 acceptance checks, including real small-budget engine runs."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.equations.hroch import FEATURE_NAMES
from src.experiments.grouped_cv.collect import collect, verify_coverage
from src.experiments.grouped_cv.descriptors import capped_nodes
from src.experiments.grouped_cv.evaluation import arrays, candidate_scores, choose_candidate, predictions
from src.experiments.grouped_cv.expressions import DeapExpression, refit
from src.experiments.grouped_cv.protocol import DEFAULT_DATA, DEFAULT_FOLDS, GROUPED_INPUT_ENV, load_split
from src.experiments.grouped_cv.settings import BASELINES, hroch_settings, tasks
from src.experiments.grouped_cv.study import load, prepare
from src.experiments.grouped_cv.submit import command_plan
from src.experiments.grouped_cv.worker import validate_completed
from src.utils.artifact_integrity import file_sha256

ROOT = Path(__file__).resolve().parents[1]


class Job2UnitTests(unittest.TestCase):
    def test_job_counts_and_simultaneous_node_allocations(self):
        planned = tasks()
        self.assertEqual(len({task["id"] for task in planned}), len(planned))
        self.assertEqual({kind: sum(task["kind"] == kind for task in planned) for kind in
                          ("hroch", "deap", "select_deap", "baseline")},
                         {"hroch": 20, "deap": 30, "select_deap": 10, "baseline": 60})
        for node in ("case-hpc", "tars-hpc"):
            search_cores = sum(task["cpus"] for task in planned if task["node"] == node
                               and task["kind"] in {"deap", "hroch"})
            self.assertEqual(search_cores + 8, 63)
        for task in planned:
            if task["kind"] == "select_deap":
                dependencies = [item for item in planned if item["id"] in task["depends_on"]]
                self.assertEqual(len(dependencies), 3)
                self.assertEqual({item["configuration"] for item in dependencies}, {"01", "02", "03"})
                self.assertTrue(all(item["fold"] == task["fold"] and item["population"] == task["population"]
                                    and item["node"] == task["node"] for item in dependencies))

    def test_paper_hroch_settings_and_one_thread_rule(self):
        settings = hroch_settings()
        self.assertEqual(settings["time_limit"], 72 * 3600)
        self.assertEqual(settings["num_threads"], 1)
        self.assertEqual(settings["population_settings"], {"size": 1000, "tournament": 500})
        self.assertEqual(settings["algo_settings"]["sample_size"], 200)
        self.assertNotIn("warm_start", settings)
        self.assertNotIn("target_clip", settings)

    def test_capped_tree_sizes_include_log_compatible_positive_values(self):
        self.assertEqual(capped_nodes("DT", {"max_depth": 3}, 100), 7)
        self.assertEqual(capped_nodes("DT", {"max_depth": 128}, 100), 200)
        self.assertEqual(capped_nodes("RF", {"max_depth": 128, "n_estimators": 50}, 100), 10000)
        self.assertEqual(capped_nodes("Bagging", {"n_estimators": 10}, 100), 2000)
        self.assertEqual(capped_nodes("AdaBoost", {"n_estimators": 50}, 100), 50)

    def test_selection_and_refit_cannot_depend_on_outer_test(self):
        split = load_split(population="all")
        altered = copy.deepcopy(split)
        mask = altered.rows["split"].eq("outer_test")
        altered.rows.loc[mask, "MCC"] = -0.999
        altered.rows.loc[mask, list(FEATURE_NAMES)] = 99999.0
        candidates = [DeapExpression("add(mul(0.1, X0), 0.1)"), DeapExpression("add(0.2, mul(0.0, X1))")]
        fits = []
        for data in (split, altered):
            scores = candidate_scores(((str(index), model.predict) for index, model in enumerate(candidates)),
                                      data.partition("inner_train"), data.partition("inner_validation"))
            selected = choose_candidate(scores)
            model = DeapExpression(candidates[int(selected["candidate_id"])].source)
            X, y = arrays(data.rows.loc[data.rows["split"].ne("outer_test")])
            fit = refit(model, X, y, kind="deap", smoke=True)
            fits.append((selected["candidate_id"], fit))
        self.assertEqual(fits[0], fits[1])

    def test_expression_refit_preserves_operators_and_handles_negative_constants(self):
        X = np.zeros((40, 19))
        X[:, 0] = np.linspace(0, 1, len(X))
        model = DeapExpression("add(mul(-2.0, X0), 1.0)")
        result = refit(model, X, 3 * X[:, 0] + 4, kind="deap")
        self.assertEqual(model.source, "add(mul(-2.0, X0), 1.0)")
        self.assertEqual(result["coefficient_count"], 2)
        np.testing.assert_allclose(model.predict(X), 3 * X[:, 0] + 4, atol=1e-6)
        with self.assertRaises(ValueError):
            DeapExpression("__import__('os')")

    def test_complete_oof_coverage_rejects_missing_rows_and_test_clipping(self):
        parts = []
        methods = [("HROCH", "original"), ("HROCH", "capped"), ("DEAP", "original"),
                   *[(name, "original") for name in BASELINES]]
        for population in ("positive", "all"):
            for fold in range(5):
                split = load_split(population=population, fold=fold)
                train = split.rows.loc[split.rows["split"].ne("outer_test"), "MCC"]
                test = split.partition("outer_test")
                for method, descriptor in methods:
                    parts.append(predictions(test, np.full(len(test), train.mean()), lower=train.min(), upper=train.max(),
                                             model=method, population=population, descriptor=descriptor, fold=fold))
        frame = pd.concat(parts, ignore_index=True)
        plan = {"inputs": {"original": {"path": str(DEFAULT_DATA)}, "folds": {"path": str(DEFAULT_FOLDS)}}}
        verify_coverage(frame, plan)
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify_coverage(frame.iloc[1:], plan)
        broken = frame.copy()
        broken.loc[0, "clip_min"] = -100.0
        with self.assertRaisesRegex(ValueError, "outer training"):
            verify_coverage(broken, plan)


class Job2RealEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (ROOT / "tmp").mkdir(exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(prefix="job2_tests_", dir=ROOT / "tmp")
        cls.root = Path(cls.temporary.name) / "study"
        cls.plan = prepare(cls.root, generations=2, smoke=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_engine_types_in_one_group_with_nested_selection(self):
        input_hashes = file_sha256(DEFAULT_DATA), file_sha256(DEFAULT_FOLDS)
        group = [task for task in self.plan["tasks"] if task["population"] == "all" and task["fold"] == 0]
        for task in group:
            with self.subTest(task=task["id"]):
                environment = dict(os.environ)
                environment.pop(GROUPED_INPUT_ENV, None)
                result = subprocess.run([sys.executable, "-m", "src.experiments.grouped_cv.worker",
                                         "--study-dir", str(self.root), "--task", task["id"]],
                                        cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180)
                self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-4000:])
                directory = self.root / "tasks" / task["id"]
                manifest = validate_completed(directory, self.plan)
                self.assertTrue(manifest["smoke_test"])
                if task["kind"] == "deap":
                    summary = json.loads((directory / "search_summary.json").read_text())
                    self.assertEqual(summary["completed_generations"], 2)
                    self.assertFalse(summary["validation_used_during_search"])
                    self.assertEqual(len(list((directory / "checkpoints").glob("*.pkl"))), 1)
                else:
                    prediction = pd.read_csv(directory / "oof_predictions.csv")
                    self.assertEqual(len(prediction), 5200)
                    self.assertEqual(prediction["dataset"].nunique(), 13)
                    self.assertTrue(prediction["outer_fold"].eq(0).all())
                    selected = json.loads((directory / "selected_model.json").read_text())
                    self.assertEqual(len(selected["fit_dataset_names"]), 52)
                    self.assertFalse(set(selected["fit_dataset_names"]) & set(prediction["dataset"]))
                if task["kind"] == "baseline" and task["model"] != "training_mean":
                    inner = pd.read_csv(directory / "inner_cv_datasets.csv")
                    self.assertEqual(inner["dataset"].nunique(), 52)
                    self.assertTrue(inner.groupby("dataset")["inner_fold"].nunique().eq(1).all())
        self.assertEqual(input_hashes, (file_sha256(DEFAULT_DATA), file_sha256(DEFAULT_FOLDS)))

    def test_submission_plan_orders_searches_and_wires_dependencies(self):
        commands = command_plan(self.root, self.plan)
        self.assertEqual(len(commands), 63)
        self.assertTrue(all(name.startswith("hroch_") for name, _ in commands[:20]))
        self.assertTrue(all(name.startswith("deap_") for name, _ in commands[20:50]))
        arrays = [(name, command) for name, command in commands if name.startswith("baselines_")]
        self.assertEqual(len(arrays), 2)
        self.assertTrue(all("--array=0-29%8" in command for _, command in arrays))
        ids = {name: str(1000 + index) for index, (name, _) in enumerate(commands)}
        resolved = command_plan(self.root, self.plan, job_ids=ids)
        self.assertFalse(any("{" in value for _, command in resolved for value in command))
        for name, command in resolved:
            if name.startswith("select_deap_"):
                dependency = next(value for value in command if value.startswith("--dependency="))
                self.assertEqual(len(dependency.split(":")), 4)

    def test_collection_rejects_smoke_and_incomplete_studies(self):
        with self.assertRaisesRegex(ValueError, "Smoke"):
            collect(self.root)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            collect(self.root, allow_smoke=True)

    def test_completed_task_outputs_cannot_be_modified(self):
        directory = self.root / "tasks" / "baseline_all_f0_training_mean"
        if not (directory / "DONE").exists():
            self.fail("The preceding real-engine test did not produce its expected baseline artifact")
        path = directory / "oof_predictions.csv"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "output changed"):
                validate_completed(directory, self.plan)
        finally:
            path.write_bytes(original)

    def test_study_and_task_tamper_detection(self):
        path = self.root / "study.json"
        original = path.read_bytes()
        modified = json.loads(original)
        modified["generations"] = 999
        path.write_text(json.dumps(modified), encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "configuration changed"):
                load(self.root)
        finally:
            path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
