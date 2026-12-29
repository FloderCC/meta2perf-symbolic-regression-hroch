"""Regression checks for writable buffers at the Operon native boundary."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.experiments.pareto_front import recover_array_layout as recovery


class ArrayLayoutTests(unittest.TestCase):
    def test_readonly_strided_arrays_get_independent_identical_writable_copies(self):
        X = np.arange(60, dtype=np.float64).reshape(10, 6)[:, ::2]
        y = np.arange(20, dtype=np.float64)[::2]
        X.flags.writeable = False
        y.flags.writeable = False
        expected_X, expected_y = X.copy(), y.copy()
        config, original_stats = {"seed": 42}, {"generations": 3}

        def native_boundary(backend, copied_X, copied_y, received_config):
            self.assertIs(received_config, config)
            for value in (copied_X, copied_y):
                self.assertEqual(value.dtype, np.dtype("float64"))
                self.assertTrue(value.flags.writeable)
                self.assertTrue(value.flags.owndata)
            self.assertTrue(copied_X.flags.f_contiguous)
            self.assertTrue(copied_y.flags.c_contiguous)
            np.testing.assert_array_equal(copied_X, expected_X)
            np.testing.assert_array_equal(copied_y, expected_y)
            self.assertFalse(np.shares_memory(copied_X, X))
            self.assertFalse(np.shares_memory(copied_y, y))
            copied_y[0] = 100
            copied_X[0, 0] = 100
            return [], {}, original_stats

        with patch.object(recovery, "_BASE_SEARCH", side_effect=native_boundary):
            _, _, statistics = recovery.compatible_search(object(), X, y, config)
        np.testing.assert_array_equal(X, expected_X)
        np.testing.assert_array_equal(y, expected_y)
        self.assertNotIn("array_layout_compatibility", original_stats)
        self.assertFalse(statistics["array_layout_compatibility"]["before"]["y"]["writeable"])
        self.assertTrue(statistics["array_layout_compatibility"]["after"]["y"]["writeable"])

    def test_pandas_target_path_preserves_all_values(self):
        values = pd.DataFrame({"MCC": np.arange(10, dtype=float)/10})
        y = values.MCC.to_numpy(dtype=float)
        y.flags.writeable = False
        X = np.arange(30, dtype=float).reshape(10, 3)
        with patch.object(recovery, "_BASE_SEARCH", return_value=([], {}, {})) as native:
            recovery.compatible_search(object(), X, y, {})
        received_X, received_y = native.call_args.args[1:3]
        np.testing.assert_array_equal(received_X, X)
        np.testing.assert_array_equal(received_y, y)
        self.assertTrue(received_y.flags.writeable)
        self.assertFalse(y.flags.writeable)

    def test_new_study_freezes_helper_and_keeps_old_protocol_and_artifacts(self):
        run = recovery.run
        with TemporaryDirectory(dir=run.ROOT/"tmp") as temp:
            prior_root, destination = Path(temp)/"old", Path(temp)/"new"
            (prior_root/"tasks/smoke").mkdir(parents=True)
            failure = prior_root/"tasks/smoke/FAILED"
            failure.write_text("backend.search: TypeError: FitLeastSquares(): incompatible function arguments", encoding="utf-8")
            (prior_root/"study.json").write_text('{"old": true}', encoding="utf-8")
            original = {key: None for key in recovery.PROTOCOL_KEYS}
            original.update(tasks=[], fingerprint="prior-fingerprint", code_sha256={},
                            source_sha256={"original-input.csv": "original-digest"})
            prior_bytes = (prior_root/"study.json").read_bytes()
            failure_bytes = failure.read_bytes()

            def prepare(root):
                root.mkdir()
                return copy.deepcopy(original)

            with patch.object(recovery, "PRIOR_ROOT", prior_root), \
                 patch.object(recovery, "_BASE_LOAD", return_value=original), \
                 patch.object(recovery, "_BASE_PREPARE", side_effect=prepare):
                result = recovery.compatible_prepare(destination)
            for key in recovery.PROTOCOL_KEYS:
                self.assertEqual(result[key], original[key])
            self.assertEqual((prior_root/"study.json").read_bytes(), prior_bytes)
            self.assertEqual(failure.read_bytes(), failure_bytes)
            self.assertIn(recovery.SOURCE, result["code_sha256"])
            record = json.loads((destination/"study.json").read_text())
            fingerprint = record.pop("fingerprint")
            self.assertEqual(fingerprint, run.content_fingerprint(record))
            with patch.object(recovery, "_BASE_LOAD", return_value=result):
                self.assertEqual(recovery.compatible_load(destination), result)
            with patch.object(recovery, "_BASE_LOAD", return_value=original):
                with self.assertRaisesRegex(ValueError, "compatibility study"):
                    recovery.compatible_load(prior_root)
            failure.write_text("Unrelated runtime error", encoding="utf-8")
            with patch.object(recovery, "PRIOR_ROOT", prior_root), \
                 patch.object(recovery, "_BASE_LOAD", return_value=original), \
                 patch.object(recovery, "_BASE_PREPARE") as prepare:
                with self.assertRaisesRegex(ValueError, "confirmed Operon"):
                    recovery.compatible_prepare(destination)
                prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
