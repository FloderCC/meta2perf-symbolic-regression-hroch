"""Protocol, leakage, fallback and scheduling checks for optional Pareto work."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.experiments.pareto_front import evaluate_error_complexity as run
from src.experiments.pareto_front.operon_backend import Backend, finite_mse, settings
from src.utils.artifact_integrity import atomic_json


class FakeTree:
    def __init__(self, value=0.01, nodes=3):
        self.value = value
        self.Nodes = list(range(nodes))

    def GetCoefficients(self):
        return [self.value]

    def SetCoefficients(self, values):
        self.value = float(values[0])


class FakeBackend:
    """A deterministic estimator substitute; never claims native validation."""
    seen_training = []

    def self_check(self):
        return {"passed": True, "test_double": True}

    def search(self, X, y, config):
        self.seen_training.append((X.copy(), y.copy()))
        return [FakeTree()], {1: "X1"}, {"generations": 1}

    def constant(self, value):
        return FakeTree(float(value), nodes=1)

    def evaluate(self, tree, X):
        return np.full(len(X), tree.value) if len(tree.Nodes) == 1 else X[:, 0]*tree.value

    def equation(self, tree, variables):
        return f"constant({tree.value})" if len(tree.Nodes) == 1 else f"({tree.value} * X1)"

    def refit(self, tree, X, y, **kwargs):
        return tree, {"coefficient_count": 1, "accepted": False}


def small_data():
    mapping = pd.read_csv(run.FOLDS)
    rows = []
    for i, name in enumerate(mapping.Dataset):
        for model in ("A", "B"):
            row = {feature: float(i+1) for feature in run.FEATURE_NAMES}
            row.update(Dataset=name, Model=model, Seed=5, **{"Sample Size": 1.0, "MCC": (i+1)*0.01})
            rows.append(row)
    return pd.DataFrame(rows)


def fake_plan():
    return dict(fingerprint="test-fingerprint", tasks=run.tasks(),
                smoke_task=dict(id="smoke", population="all", fold=0, seed=42, node="case-hpc"),
                complexity_budgets=list(run.CAPS), smoke_settings=settings(42, smoke=True),
                search_settings={str(seed): settings(seed) for seed in run.SEEDS})


class ParetoTests(unittest.TestCase):
    def test_selection_is_validation_only_and_has_stable_ties(self):
        scores = pd.DataFrame([
            dict(candidate_id="z", nodes=3, validation_mse=0.2, valid=True, test_error=-100),
            dict(candidate_id="a", nodes=3, validation_mse=0.2, valid=True, test_error=100),
            dict(candidate_id="b", nodes=12, validation_mse=0.1, valid=True, test_error=500),
            dict(candidate_id="bad", nodes=1, validation_mse=0, valid=False, test_error=-999),
        ])
        self.assertEqual(run.select_budgets(scores, [8, 16]), {8: "a", 16: "b"})
        scores.test_error *= -10000
        self.assertEqual(run.select_budgets(scores, [8, 16]), {8: "a", 16: "b"})
        self.assertEqual(run.validation_front(scores), {"a", "b"})

    def test_nonfinite_scores_do_not_select_a_candidate(self):
        self.assertIsNone(finite_mse(np.ones(2), [1e211, 0]))
        self.assertIsNone(finite_mse(np.ones(2), [np.inf, 0]))
        self.assertIsNone(finite_mse(np.ones(2), np.ones((2, 1))))
        with self.assertRaises(ValueError):
            run.select_budgets(pd.DataFrame([dict(candidate_id="bad", nodes=1,
                validation_mse=None, valid=False)]), [8])

    def test_search_budget_and_node_capacity_include_affine_terms(self):
        for seed in run.SEEDS:
            config = settings(seed)
            self.assertEqual(config["max_time"], 21600)
            self.assertEqual(config["n_threads"], 1)
            self.assertEqual(config["max_length"]+4, max(run.CAPS))
        tasks = run.tasks()
        self.assertEqual(len({t['id'] for t in tasks}), 30)
        self.assertEqual([sum(t['node'] == node for t in tasks) for node in run.NODES], [15, 15])

    def test_coefficient_refit_preserves_size_and_rejects_bad_optimization(self):
        backend = object.__new__(Backend)
        def evaluate(tree, X):
            backend.dtype = np.dtype('float64')
            return X[:, 0]*tree.value
        backend.evaluate = evaluate
        X = np.arange(1, 21, dtype=float).reshape(-1, 1)
        tree = FakeTree(value=0.5)
        fitted, info = backend.refit(tree, X, X[:, 0]*0.1)
        self.assertTrue(info["accepted"])
        self.assertAlmostEqual(fitted.value, 0.1, places=6)
        self.assertEqual(tree.value, 0.5)
        self.assertEqual(fitted.Nodes, tree.Nodes)
        with patch("src.experiments.pareto_front.operon_backend.least_squares", side_effect=ValueError("invalid step")):
            fitted, info = backend.refit(tree, X, X[:, 0]*0.1)
        self.assertFalse(info["accepted"])
        self.assertEqual(fitted.value, 0.5)

    def test_fallback_keeps_finite_extremes_and_uses_outer_training(self):
        split = run.make_split(small_data(), pd.read_csv(run.FOLDS), population="all", fold=0)
        test = split.partition("outer_test")
        training = split.rows.loc[split.rows.split.ne("outer_test")]
        raw = np.full(len(test), 0.5)
        raw[0], raw[1] = np.inf, 1e211
        result = run.apply_fallback(test, raw, fallback=training.MCC.mean(), lower=training.MCC.min(),
            upper=training.MCC.max(), task={"id": "test", "population": "all", "descriptor": "original", "fold": 0},
            method="PyOperon")
        self.assertEqual(result.fallback_used.sum(), 1)
        self.assertEqual(result.y_pred_raw.iloc[0], training.MCC.mean())
        self.assertEqual(result.y_pred_raw.iloc[1], 1e211)

    def test_full_workflow_and_artifact_tampering(self):
        data, plan = small_data(), fake_plan()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"tasks").mkdir()
            with patch.object(run, "load", return_value=plan), patch.object(run, "read_meta_dataset", return_value=data), \
                 patch.object(run, "Backend", FakeBackend), patch.object(run, "physical_cpu_selection", return_value=([0], {})), \
                 patch.object(run.os, "sched_setaffinity", create=True):
                run.worker(root, plan["smoke_task"])
                for task in plan["tasks"]:
                    run.worker(root, task)
                run.collect(root)
                record = json.loads((root/"results/completion.json").read_text())
                self.assertTrue(record["complete"])
                self.assertFalse(record["smoke_test"])
                run.verify_outputs(root/"results", record)
                curve = pd.read_csv(root/"results/error_complexity.csv")
                self.assertEqual(len(curve), 2*3*5*2)
                frame = pd.read_csv(root/"results/oof_predictions.csv")
                self.assertEqual(len(frame), len(data)*2*3*5)
                self.assertFalse(frame.duplicated(["population", "search_seed", "complexity_budget", "row_id"]).any())
                corrupt = root/"tasks"/plan["tasks"][0]["id"]/"candidate_scores.csv"
                corrupt.write_text(corrupt.read_text()+"\n")
                with self.assertRaisesRegex(ValueError, "Changed artifact"):
                    run.verify_task(root, plan, plan["tasks"][0])

    def test_changed_outer_targets_leave_selection_unchanged(self):
        data, plan = small_data(), fake_plan()
        task = plan["smoke_task"]
        heldout = set(pd.read_csv(run.FOLDS).query('fold == 0').Dataset)
        changed = data.copy()
        changed.loc[changed.Dataset.isin(heldout), "MCC"] = 0.99
        decisions = []
        with TemporaryDirectory() as temp:
            for index, frame in enumerate((data, changed)):
                root = Path(temp)/str(index)
                (root/"tasks").mkdir(parents=True)
                with patch.object(run, "load", return_value=plan), patch.object(run, "read_meta_dataset", return_value=frame), \
                     patch.object(run, "Backend", FakeBackend), patch.object(run, "physical_cpu_selection", return_value=([0], {})), \
                     patch.object(run.os, "sched_setaffinity", create=True):
                    run.worker(root, task)
                decisions.append(json.loads((root/"tasks/smoke/selected_before_test.json").read_text()))
        self.assertEqual(decisions[0], decisions[1])

    def test_submission_gates_arrays_and_preserves_uncertain_state(self):
        plan = fake_plan()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("logs", "scripts"):
                (root/name).mkdir()
            atomic_json(root/"study.json", {})
            results = [SimpleNamespace(stdout=str(i)) for i in range(100, 104)]
            with patch.object(run, "load", return_value=plan), patch.object(run.subprocess, "run", side_effect=results) as submit:
                run.submit(root)
                commands = [call.args[0] for call in submit.call_args_list]
                self.assertIn("--dependency=afterok:100", commands[1])
                self.assertIn("--array=0-14%15", commands[1])
                self.assertIn("--dependency=afterok:101:102", commands[3])
                self.assertFalse((root/"SUBMITTING").exists())
                with self.assertRaises(FileExistsError):
                    run.submit(root)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("logs", "scripts"):
                (root/name).mkdir()
            atomic_json(root/"study.json", {})
            with patch.object(run, "load", return_value=plan), \
                 patch.object(run.subprocess, "run", return_value=SimpleNamespace(stdout="uncertain")):
                with self.assertRaises(RuntimeError):
                    run.submit(root)
                self.assertTrue((root/"SUBMITTING").exists())


if __name__ == "__main__":
    unittest.main()
