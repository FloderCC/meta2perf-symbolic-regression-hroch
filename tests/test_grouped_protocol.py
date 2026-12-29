"""Check dataset isolation, population consistency and the actual grouped GP wiring."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.equations.hroch import FEATURE_NAMES
from src.experiments.grouped_cv.protocol import (
    DEFAULT_DATA, DEFAULT_FOLDS, GROUPED_INPUT_ENV, load_engine_training, make_split,
    write_training_input,
)
from src.utils.artifact_integrity import file_sha256
from src.utils.pipeline_integrity import read_meta_dataset

ROOT = Path(__file__).resolve().parents[1]


class GroupedProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = read_meta_dataset(DEFAULT_DATA)
        cls.mapping = pd.read_csv(DEFAULT_FOLDS)

    def test_all_folds_keep_whole_datasets_and_share_membership_between_populations(self):
        held_out = []
        for fold in range(5):
            split = make_split(self.frame, self.mapping, fold=fold)
            positive = make_split(self.frame, self.mapping, fold=fold, population="positive")
            pd.testing.assert_frame_equal(split.assignment, positive.assignment)
            self.assertEqual(split.assignment["split"].value_counts().to_dict(), {
                "inner_train": 41, "inner_validation": 11, "outer_test": 13,
            })
            self.assertEqual(len(split.rows), len(self.frame))
            self.assertTrue(split.rows.groupby("Dataset")["split"].nunique().eq(1).all())
            self.assertTrue(positive.rows["MCC"].gt(0).all())
            self.assertEqual(positive.rows["row_id"].tolist(),
                             self.frame.index[self.frame["MCC"].gt(0)].tolist())
            held_out.extend(split.assignment.loc[split.assignment["split"].eq("outer_test"), "Dataset"])
        self.assertEqual(len(held_out), len(set(held_out)))
        self.assertEqual(set(held_out), set(self.mapping["Dataset"]))

    def test_external_targets_and_features_cannot_change_training_input(self):
        split = make_split(self.frame, self.mapping)
        external = split.assignment.loc[split.assignment["split"].ne("inner_train"), "Dataset"]
        changed = self.frame.copy()
        mask = changed["Dataset"].isin(external)
        changed.loc[mask, "MCC"] = -0.75
        changed.loc[mask, list(FEATURE_NAMES)] = 999.0
        altered = make_split(changed, self.mapping)
        pd.testing.assert_frame_equal(split.assignment, altered.assignment)
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Path(temporary) / "first.npz", Path(temporary) / "second.npz"
            write_training_input(first, split, {"test": "isolation"})
            write_training_input(second, altered, {"test": "isolation"})
            X1, y1, context = load_engine_training(first)
            X2, y2, _ = load_engine_training(second)
            np.testing.assert_array_equal(X1, X2)
            np.testing.assert_array_equal(y1, y2)
            self.assertEqual(context["training_row_ids"], split.partition("inner_train")["row_id"].tolist())
            first.write_bytes(first.read_bytes() + b"tampered")
            with self.assertRaisesRegex(ValueError, "training context"):
                load_engine_training(first)

    def test_duplicate_or_unbalanced_fold_assignments_are_rejected(self):
        duplicate = self.mapping.copy()
        duplicate.loc[0, "Dataset"] = duplicate.loc[1, "Dataset"]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            make_split(self.frame, duplicate)
        unbalanced = self.mapping.copy()
        unbalanced.loc[0, "fold"] = (unbalanced.loc[0, "fold"] + 1) % 5
        with self.assertRaisesRegex(ValueError, "13 datasets"):
            make_split(self.frame, unbalanced)

    def test_real_engine_smoke_uses_isolated_input_and_writes_completion_last(self):
        for configuration in ("01", "02", "03"):
            with self.subTest(configuration=configuration):
                self._run_engine_smoke(configuration)

    def _run_engine_smoke(self, configuration):
        hashes = file_sha256(DEFAULT_DATA), file_sha256(DEFAULT_FOLDS)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "timing"
            environment = dict(os.environ)
            environment.pop(GROUPED_INPUT_ENV, None)
            result = subprocess.run([
                sys.executable, "-m", "src.experiments.grouped_cv.time_fold", "--smoke",
                "--configuration", configuration,
                "--workers", "2", "--generations", "2", "--warmup", "0",
                "--output-dir", str(output),
            ], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])
            self.assertTrue((output / "DONE").is_file())
            self.assertFalse((output / "FAILED").exists())
            manifest = json.loads((output / "run_config.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertTrue(manifest["summary"]["smoke_test"])
            self.assertEqual(manifest["configuration"], configuration)
            self.assertEqual(manifest["summary"]["training_rows"], 40)
            self.assertEqual(manifest["actual_configuration"]["pop_size"], 12)
            self.assertEqual(len(pd.read_csv(output / "generation_times.csv")), 2)
            self.assertEqual(len(list((output / "checkpoints").glob("checkpoint_*.pkl"))), 1)
            # Spawned workers import the same training-only input, not a row-wise split.
            X, y, _ = load_engine_training(output / "training_input.npz")
            expected = make_split(self.frame, self.mapping).partition("inner_train").iloc[:40]
            np.testing.assert_array_equal(X, expected.loc[:, list(FEATURE_NAMES)].to_numpy())
            np.testing.assert_array_equal(y, expected["MCC"].to_numpy())
        self.assertEqual(hashes, (file_sha256(DEFAULT_DATA), file_sha256(DEFAULT_FOLDS)))


if __name__ == "__main__":
    unittest.main()
