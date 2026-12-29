"""Descriptor ablations must preserve splits, training isolation and existing studies."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.experiments.descriptor_robustness import evaluate_codes as job


@contextmanager
def case():
    with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as output:
        base = Path(temporary)
        frame = job.common.data_rows(job.ROOT / job.common.DEFAULT_DATA).groupby("Model", sort=False).head(4).drop(columns="row_id").copy()
        frame["MCC"] = np.resize([-0.1, 0.3, 0.7], len(frame))
        data = base / "meta.csv"
        frame.to_csv(data, index=False)
        root = base / "study"
        plan = job.prepare(root, data=data, smoke=True)
        yield SimpleNamespace(root=root, plan=plan, frame=job.common.data_rows(data), output=output)


def fake_completed(item):
    for task in item.plan["tasks"]:
        directory = item.root / "tasks" / task["id"]
        directory.mkdir(parents=True)
        train, test = job.split_rows(item.frame, item.plan, task)
        frames, models = [], {}
        for method in job.methods(task):
            raw = np.full(len(test), train.MCC.mean())
            raw[0] = np.nan
            frame = job.common.emit_predictions(test, raw, train, task, method, "test")
            frame["population"] = task["population"]
            frame["descriptor"] = frame["variant"] = task["variant"]["id"]
            frame["variant_family"] = task["variant"]["family"]
            frames.append(frame)
            models[method] = dict(coefficients=job.common.hroch.DEFAULT_COEFFICIENTS.tolist())
        pd.concat(frames, ignore_index=True).to_csv(directory / "predictions.csv", index=False)
        job.common.atomic_json(directory / "fit.json", dict(training_rows=len(train),
            training_ids_hash=job.common.content_fingerprint({"row_ids": train.row_id.tolist()}), models=models, variant=task["variant"]))
        job.common.atomic_json(directory / "task.json", dict(task=task, study_fingerprint=item.plan["fingerprint"], status="complete",
            outputs={name: job.common.file_sha256(directory / name) for name in ("predictions.csv", "fit.json")}))
        (directory / "DONE").write_text("complete")


class DescriptorRobustnessTests(unittest.TestCase):
    def test_production_draws_are_code_bijections_and_binary_repetitions_are_explicit(self):
        frame = job.common.data_rows(job.ROOT / job.common.DEFAULT_DATA)
        variants = job.variants(frame)
        self.assertEqual(len(variants), 97)
        permutations = [variant for variant in variants if variant["family"] == "permutation"]
        self.assertEqual(len(permutations), 90)
        for variant in permutations:
            mapping = variant["mapping"]
            self.assertEqual(set(map(int, mapping)), set(mapping.values()))
            changed = job.transformed(frame, variant, frame)
            pd.testing.assert_frame_equal(changed.drop(columns=variant["column"]), frame.drop(columns=variant["column"]))
        binary = [variant for variant in permutations if variant["column"] == "Prediction Complexity"]
        self.assertEqual(len(binary), 30)
        self.assertLessEqual(len({variant["mapping_signature"] for variant in binary}), 2)

    def test_split_term_nests_original_and_permits_both_weight_signs(self):
        frame = job.common.data_rows(job.ROOT / job.common.DEFAULT_DATA)
        X = frame[list(job.common.hroch.FEATURE_NAMES)].to_numpy()
        coefficients = np.r_[job.common.hroch.DEFAULT_COEFFICIENTS, [1.0, -1.0]]
        np.testing.assert_array_equal(job.split_term_predict(X, coefficients), job.common.hroch.predict(X))

    def test_real_smoke_fits_each_variant_family_and_reuses_completed_tasks(self):
        before = job.common.code_hashes()
        with case() as item:
            for name in ("original", "model_type_perm_01", "onehot_all_codes", "term_split", "proc_units_capped"):
                job.run(item.root, "all_" + name)
                task = next(task for task in item.plan["tasks"] if task["id"] == "all_" + name)
                job.verify_task(item.root, item.plan, task)
                directory = item.root / "tasks" / task["id"]
                frame = pd.read_csv(directory / "predictions.csv", float_precision="round_trip")
                fit = job.common.read_json(directory / "fit.json")
                job.validate_predictions(frame, item.frame, item.plan, task, fit)
                for method, model in fit["models"].items():
                    if method.startswith("HROCH"):
                        self.assertEqual(len(model["coefficients"]), 8 if name == "term_split" else 6)
                digest = job.common.file_sha256(directory / "task.json")
                job.run(item.root, task["id"])
                self.assertEqual(job.common.file_sha256(directory / "task.json"), digest)
        self.assertEqual(before, job.common.code_hashes())

    def test_onehot_encoder_never_fits_test_categories_or_test_targets(self):
        with case() as item:
            task = next(task for task in item.plan["tasks"] if task["id"] == "all_onehot_all_codes")
            directory = item.root / "tasks" / task["id"]
            directory.mkdir(parents=True)
            job.fit_task(item.root, item.plan, task)
            before = job.common.read_json(directory / "fit.json")
            changed = item.frame.copy()
            test_ids = item.plan["splits"]["all"]["test"]
            changed.loc[changed.row_id.isin(test_ids), ["Model Type", "MCC"]] = [99, 999]
            real = job.common.data_rows
            def rows(path):
                return changed.copy() if str(path) == item.plan["data"]["path"] else real(path)
            with patch.object(job.common, "data_rows", side_effect=rows):
                job.fit_task(item.root, item.plan, task)
            after = job.common.read_json(directory / "fit.json")
            self.assertEqual(before, after)
            categories = after["models"][job.REFERENCES[0]]["encoding"]["categories"]
            self.assertNotIn(99, categories[0])

    def test_collection_preserves_failures_metrics_and_source_verification(self):
        with case() as item:
            fake_completed(item)
            job.collect(item.root)
            root = item.root / "results"
            self.assertTrue(job.common.read_json(root / "completion.json")["complete"])
            for name in ("permutations.csv", "onehot.csv", "term_split.csv", "proc_units.csv"):
                table = pd.read_csv(root / name)
                self.assertTrue(len(table))
                self.assertTrue(table["split"].eq("test").all())
                self.assertFalse(table.optimistic_finite_only.any())
            metrics = pd.read_csv(root / "metrics.csv")
            self.assertTrue(metrics.optimistic_finite_only.any())
            self.assertTrue(metrics.fallback_rows_in_full_set.gt(0).all())
            counts = pd.read_csv(root / "permutation_mapping_counts.csv")
            self.assertEqual(set(counts.draws), {2})
            job.collect(item.root)
            (item.root / "tasks" / item.plan["tasks"][0]["id"] / "predictions.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "output changed"):
                job.collect(item.root)

    def test_scheduler_reserves_capacity_for_automatic_job1_lodo_refits(self):
        with case() as item:
            jobs = dict(job.commands(item.root, item.plan, {"case-hpc": "10", "tars-hpc": "11"}))
            self.assertEqual(len(jobs), 3)
            self.assertIn("--dependency=afterok:10:11", jobs["collect"])
            self.assertIn("--mem=16G", jobs["collect"])
            self.assertIn("--time=04:00:00", jobs["collect"])
            for node, cap, reserved in (("case-hpc", 30, 33), ("tars-hpc", 31, 32)):
                self.assertLessEqual(cap + reserved, 63)
                self.assertIn("--cpus-per-task=1", jobs[node])
                self.assertIn("--mem=4G", jobs[node])
                self.assertIn("--nice=1000", jobs[node])
                self.assertIn('"${SLURM_ARRAY_TASK_ID}"', jobs[node][-1])
            with self.assertRaisesRegex(ValueError, "Smoke"):
                job.submit(item.root, dry_run=True)

    def test_uncertain_submission_cannot_duplicate_jobs(self):
        with case() as item:
            plan = deepcopy(item.plan)
            plan["smoke_test"] = False
            calls = []
            def execute(argv, **kwargs):
                if "--test-only" in argv:
                    return SimpleNamespace(stdout="accepted")
                calls.append(argv)
                return SimpleNamespace(stdout="100" if len(calls) == 1 else "unknown")
            with patch.object(job, "load", return_value=plan), patch.object(job.subprocess, "run", side_effect=execute):
                with self.assertRaisesRegex(RuntimeError, "Uncertain sbatch"):
                    job.submit(item.root)
                with self.assertRaisesRegex(RuntimeError, "Uncertain submission marker"):
                    job.submit(item.root, resume_submit=True)
            self.assertEqual(len(calls), 2)

    def test_inputs_partitions_and_public_entry_points(self):
        with case() as item:
            self.assertEqual(job.load(item.root), item.plan)
            for population, split in item.plan["splits"].items():
                self.assertFalse(set(split["train"]) & set(split["test"]))
                if population == "positive":
                    self.assertTrue(item.frame.loc[item.frame.row_id.isin(split["train"] + split["test"]), "MCC"].gt(0).all())
            path = Path(item.plan["capped"]["path"])
            path.write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "input changed"):
                job.load(item.root)
        for entry in (["-m", "src.experiments.descriptor_robustness.evaluate_codes"], [str(Path(job.__file__).resolve())]):
            result = subprocess.run([sys.executable, *entry, "--help"], capture_output=True, text=True, timeout=30, check=True)
            self.assertIn("submit", result.stdout)


if __name__ == "__main__":
    unittest.main()
