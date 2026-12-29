"""Arithmetic diagnosis must preserve original semantics and distinguish failure sources."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from tools import diagnose_job2_predictions as audit


class PredictionDiagnosisTests(unittest.TestCase):
    def test_float64_matches_original_and_saved_coefficients_remain_unchanged(self):
        model = audit.DeapExpression("add(div(mul(X0, -2.0), add(X1, 0.1)), sqrt(sq2(X0)))")
        model.coefficients[0] = -3.0
        before = model.coefficients.copy()
        X = np.random.default_rng(42).uniform(0.1, 10, size=(100, 19))
        values, _ = audit.evaluate(model, X, np.float64)
        np.testing.assert_array_equal(values, model.predict(X))
        np.testing.assert_array_equal(model.coefficients, before)

    def test_overflow_and_underflow_are_diagnosed_without_changing_the_formula(self):
        X = np.full((2, 19), 1000.0)
        for source, reason in (("div(exp(X0), exp(X0))", "overflow_or_invalid_arithmetic"),
                               ("div(exp(sub(0.0, X0)), exp(sub(0.0, X0)))", "underflow_to_zero")):
            model = audit.DeapExpression(source)
            values, events = audit.evaluate(model, X, np.float64, failing_rows=np.ones(2, dtype=bool))
            self.assertTrue(np.isnan(values).all())
            self.assertIn(reason, [event[0] for event in events])
            if np.finfo(np.longdouble).maxexp > np.finfo(np.float64).maxexp:
                extended, _ = audit.evaluate(model, X, np.longdouble)
                np.testing.assert_array_equal(extended, np.ones(2))

    def test_genuine_domain_and_zero_division_failures_are_not_hidden(self):
        X = np.zeros((2, 19))
        X[:, 0] = -1
        for source, reason in (("sqrt(X0)", "domain_at_this_precision"),
                               ("div(X1, X1)", "zero_denominator_at_this_precision")):
            for dtype in (np.float64, np.longdouble):
                values, events = audit.evaluate(audit.DeapExpression(source), X, dtype,
                                               failing_rows=np.ones(2, dtype=bool))
                self.assertFalse(np.isfinite(values).any())
                self.assertEqual(events[0][0], reason)

    def test_report_reads_saved_selection_and_changes_no_study_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "tasks/selector"
            directory.mkdir(parents=True)
            (directory / "run_config.json").write_text(json.dumps({"study_fingerprint": "scope"}))
            (directory / "selected_model.json").write_text(json.dumps(dict(candidate_id="01_001",
                coefficient_fit=dict(initial_coefficients=[1.0], fitted_coefficients=[2.0]))))
            (directory / "candidate_scores.csv").write_text('candidate_id,expression\n01_001,"add(X0, 1.0)"\n')
            plan = dict(fingerprint="scope", inputs=dict(original=dict(path="original.csv"), folds=dict(path="folds.csv")),
                        tasks=[dict(id="selector", kind="select_deap", descriptor="original", fold=1, population="positive")])
            rows = pd.DataFrame(np.ones((3, 19)), columns=audit.FEATURE_NAMES)
            rows["MCC"] = [999, 888, 777]  # Targets are deliberately irrelevant to the audit.
            before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            with patch.object(audit, "load", return_value=plan), \
                 patch.object(audit, "load_split", return_value=SimpleNamespace(partition=lambda _: rows)), \
                 redirect_stdout(io.StringIO()) as output:
                audit.report(root, summary_only=True)
            self.assertIn("READ_ONLY_AUDIT_COMPLETE", output.getvalue())
            self.assertIn("selectors audited: 1/1", output.getvalue())
            self.assertIn("DIRECT_FAILURE_OPERATORS: none", output.getvalue())
            self.assertEqual(before, {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()})

    def test_summary_includes_events_after_the_eighth_and_distinguishes_underflow(self):
        events = [("zero_denominator_at_this_precision", 100, "div", "div(X0, X1)")] * 8
        events += [("domain_at_this_precision", 1, "log", "log(X2)"),
                   ("underflow_to_zero", 3, "exp", "exp(X3)")]
        with redirect_stdout(io.StringIO()) as output:
            audit.operator_summary({"fold1": events}, 10, 10)
        text = output.getvalue()
        self.assertIn("DIRECT_FAILURE_OPERATORS: div, log", text)
        self.assertIn("UNDERFLOW_OPERATORS: exp", text)
        self.assertIn("log       direct_failure_folds=1", text)
        self.assertNotIn("INCOMPLETE AUDIT", text)

    def test_missing_models_cannot_be_presented_as_complete_inventory(self):
        with redirect_stdout(io.StringIO()) as output:
            audit.operator_summary({}, 9, 10)
        self.assertIn("INCOMPLETE AUDIT", output.getvalue())


if __name__ == "__main__":
    unittest.main()
