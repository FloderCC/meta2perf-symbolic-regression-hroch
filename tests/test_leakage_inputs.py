"""The leakage dataset declaration precedes new outcomes and checks exact raw inputs."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.experiments.leakage_audit import check_inputs as job


class LeakageInputTests(unittest.TestCase):
    def test_selection_reproduces_without_mcc_or_predictor_results(self):
        declaration = json.loads(job.DEFAULT_SELECTION.read_text(encoding="utf-8"))
        paths = {name: job.ROOT / item["path"] for name, item in declaration["sources"].items()}
        selected = job.select_datasets(*(pd.read_csv(paths[name]) for name in ("inventory", "features", "configurations")))
        self.assertEqual(selected.dataset.tolist(), [item["dataset"] for item in declaration["datasets"]])
        self.assertEqual(selected.domain.value_counts().to_dict(), {"telecom/network-security": 5, "other": 5})
        self.assertGreater(selected.classes.nunique(), 2)
        self.assertTrue(selected.n_rows.le(100000).all())
        self.assertTrue(selected.n_columns.le(100).all())
        self.assertTrue(declaration["selected_before_new_leakage_results"])

    def test_raw_inputs_are_verified_and_missing_inputs_are_not_silently_accepted(self):
        with redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as temporary:
            self.assertTrue(job.check())
            root = Path(temporary)
            self.assertFalse(job.check(datasets_dir=root))
            declaration = deepcopy(json.loads(job.DEFAULT_SELECTION.read_text(encoding="utf-8")))
            declaration["datasets"][0]["csv_relative_path"] = "../outside.csv"
            path = root / "bad_selection.json"
            path.write_text(json.dumps(declaration), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "leaves"):
                job.check(selection_path=path, datasets_dir=root)
            output = root / "input_record"
            self.assertTrue(job.check(output_dir=output))
            self.assertEqual(len((output / "datasets.txt").read_text().splitlines()), 10)
            with self.assertRaisesRegex(FileExistsError, "preserved"):
                job.check(output_dir=output)


if __name__ == "__main__":
    unittest.main()
