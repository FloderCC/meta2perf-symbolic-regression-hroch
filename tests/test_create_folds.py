"""Integration checks for dataset-feature fold creation and immutable outputs."""
import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.pipeline.create_folds import DEFAULT_INPUT, DEFAULT_OUTPUT, generate
from src.utils import meta_dataset_folds


class CreateFoldsTests(unittest.TestCase):
    def test_feature_input_matches_supervisor_algorithm_and_current_assignment(self):
        source_hash = hashlib.sha256(DEFAULT_INPUT.read_bytes()).hexdigest()
        frame = pd.read_csv(DEFAULT_INPUT)
        self.assertNotIn("MCC", frame.columns)
        self.assertNotIn("Model", frame.columns)
        expected = meta_dataset_folds.create_stratified_folds(
            meta_dataset_folds.extract_dataset_profile(frame), n_folds=5, seed=42)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "folds"
            with contextlib.redirect_stdout(io.StringIO()):
                mapping, joined = generate(DEFAULT_INPUT, output)
            pd.testing.assert_series_equal(mapping.set_index("Dataset")["fold"], expected)
            pd.testing.assert_frame_equal(mapping, pd.read_csv(DEFAULT_OUTPUT / "folds.csv"))
            self.assertEqual(mapping.groupby("fold").size().to_dict(), {i: 13 for i in range(5)})
            self.assertEqual(len(joined), len(frame))
            self.assertTrue(joined.groupby("Dataset")["fold"].nunique().eq(1).all())
            pd.testing.assert_frame_equal(joined.drop(columns="fold"), frame)
            self.assertEqual({path.name for path in output.iterdir()}, {"folds.csv"})
            pd.testing.assert_frame_equal(mapping, pd.read_csv(output / "folds.csv"))
        self.assertEqual(hashlib.sha256(DEFAULT_INPUT.read_bytes()).hexdigest(), source_hash)

    def test_missing_full_sample_profile_is_rejected(self):
        frame = pd.read_csv(DEFAULT_INPUT)
        frame = frame[~((frame["Dataset"] == "Iris") & (frame["Sample Size"] == 1.0))]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "dataset_metafeatures.csv"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "full-sample profile"):
                generate(path, Path(temporary) / "folds")

    def test_existing_assignment_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            sentinel = output / "folds.csv"
            sentinel.write_text("existing-assignment\n")
            with self.assertRaises(FileExistsError):
                generate(DEFAULT_INPUT, output)
            self.assertEqual(sentinel.read_text(), "existing-assignment\n")


if __name__ == "__main__":
    unittest.main()
