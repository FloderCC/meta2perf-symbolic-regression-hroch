"""Check real HROCH equations and a frozen-worker run with explicit exec namespaces."""
from __future__ import annotations

from contextlib import redirect_stdout
import ctypes
import importlib
import inspect
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy as np

from src.experiments.grouped_cv.protocol import GROUPED_INPUT_ENV
from src.experiments.grouped_cv.study import implementation_files, prepare
from src.experiments.grouped_cv.worker import validate_completed
from src.paths import SRC_DIR
from src.utils.artifact_integrity import code_fingerprint
from tools import hroch_namespace_compat as compat


ROOT = Path(__file__).resolve().parents[1]


class HrochNamespaceTests(unittest.TestCase):
    def test_known_equation_parsing_and_pickle_keep_exact_predictions(self):
        native = importlib.import_module("HROCH.hroch")
        library_before = Path(native.__file__).read_bytes()
        class_before = native.ParsedMathModel
        record = compat.install()
        self.assertIs(native.ParsedMathModel, class_before)
        self.assertEqual(compat.install(), record)
        constants = (ctypes.c_double * 2)(0.5, -0.25)
        raw = native.MathModel()
        raw.id, raw.score, raw.partial_score = 0, 0.1, 0.1
        raw.str_representation = b"(c0*X0+c1)"
        raw.str_code_representation = b"def equation_0_0(X, c):\n    return numpy.add(numpy.multiply(c[0], X[:, 0]), c[1])\n"
        raw.used_constants_count, raw.used_constants = 2, constants
        parsed = native.ParsedMathModel(raw)
        X = np.array([[0.0], [1.0], [2.0]])
        expected = np.array([-0.25, 0.25, 0.75])
        np.testing.assert_array_equal(parsed.method(X, parsed.coeffs), expected)
        restored = pickle.loads(pickle.dumps(parsed))
        np.testing.assert_array_equal(restored.method(X, restored.coeffs), expected)
        np.testing.assert_array_equal(restored.coeffs, parsed.coeffs)
        self.assertEqual(Path(native.__file__).read_bytes(), library_before)

    def test_explicit_namespace_works_with_fresh_locals_snapshots(self):
        native = importlib.import_module("HROCH.hroch")
        # Emulate optimized-scope locals on Python 3.13+ while testing on 3.12.
        def assigned_locals_snapshot():
            frame = inspect.currentframe().f_back
            return {key: value for key, value in frame.f_locals.items() if key in frame.f_code.co_varnames}
        source = textwrap.dedent(inspect.getsource(native.ParsedMathModel))
        scope = {**vars(native), "locals": assigned_locals_snapshot}
        namespace = {}
        exec(compile(source, "<original-hroch-namespace-test>", "exec"), scope, namespace)
        raw = native.MathModel()
        raw.str_representation = b"X0"
        raw.str_code_representation = b"def equation_0_0(X, c):\n    return X[:, 0]\n"
        raw.used_constants_count = 0
        with self.assertRaisesRegex(KeyError, "equation_0_0"):
            namespace["ParsedMathModel"](raw)
        compat.install()
        parsed = native.ParsedMathModel(raw)
        np.testing.assert_array_equal(parsed.method(np.array([[0.2], [0.8]]), parsed.coeffs), [0.2, 0.8])

    def test_native_search_and_pickle_self_check(self):
        frozen = code_fingerprint(SRC_DIR, implementation_files())
        result = compat.check()
        self.assertEqual(result["self_check"], "passed")
        self.assertGreater(result["self_check_candidates"], 0)
        self.assertEqual(code_fingerprint(SRC_DIR, implementation_files()), frozen)

    def test_frozen_hroch_worker_completes_and_records_external_patch_provenance(self):
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="hroch_namespace_smoke_", dir=ROOT / "tmp") as temporary:
            root = Path(temporary) / "study"
            with redirect_stdout(io.StringIO()):
                plan = prepare(root, generations=2, smoke=True)
            environment = dict(os.environ)
            environment.pop(GROUPED_INPUT_ENV, None)
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools/recover_job2.py"), "--study-dir", str(root),
                 "--run-task", "hroch_all_f0_original", "--hroch-namespace-compat"],
                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=90,
            )
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-4000:])
            directory = root / "tasks/hroch_all_f0_original"
            validate_completed(directory, plan)
            provenance = list((root / "recovery/compatibility").glob("*.json"))
            self.assertEqual(len(provenance), 1)
            record = json.loads(provenance[0].read_text())
            self.assertEqual(record["patch_id"], compat.PATCH_ID)
            self.assertEqual(record["study_fingerprint"], plan["fingerprint"])
            self.assertEqual(record["task_id"], "hroch_all_f0_original")
            self.assertTrue((directory / "model.pkl").exists())


if __name__ == "__main__":
    unittest.main()
