"""Read-only arithmetic audit of saved DEAP selectors; no candidate selection or refit."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.equations.hroch import FEATURE_NAMES
from src.experiments.grouped_cv.expressions import DeapExpression, PRIMITIVES
from src.experiments.grouped_cv.protocol import load_split
from src.experiments.grouped_cv.study import load


def evaluate(model, X, dtype, *, failing_rows=None):
    """Keep the expression tree, coefficients and operation order unchanged."""
    X = np.asarray(X, dtype=dtype)
    coefficients = np.asarray(model.coefficients, dtype=dtype)
    events = []

    def vector(value):
        return np.broadcast_to(np.asarray(value, dtype=dtype), (len(X),))

    def walk(node):
        if isinstance(node, ast.Name):
            return X[:, int(node.id[1:])] if node.id.startswith("X") else coefficients[int(node.id[1:])]
        if not isinstance(node, ast.Call):
            raise ValueError(f"Unexpected parameterized AST node: {type(node).__name__}")
        op = node.func.id
        arguments = [walk(argument) for argument in node.args]
        with np.errstate(all="ignore"):
            result = PRIMITIVES[op](*arguments)
        if failing_rows is not None:
            args = [vector(argument) for argument in arguments]
            values = vector(result)
            finite_inputs = np.logical_and.reduce([np.isfinite(arg) for arg in args])
            fresh = failing_rows & finite_inputs & ~np.isfinite(values)
            if np.any(fresh):
                if op in {"sqrt", "log"}:
                    reason = "domain_at_this_precision"
                elif op == "div" and np.any(fresh & (args[1] == 0)):
                    reason = "zero_denominator_at_this_precision"
                else:
                    reason = "overflow_or_invalid_arithmetic"
                events.append((reason, int(np.count_nonzero(fresh)), op, ast.unparse(node)))
            underflow = failing_rows & finite_inputs & (values == 0)
            if op == "exp":
                pass  # A real exponential is strictly positive.
            elif op in {"mul", "div", "sq2", "sq3"}:
                underflow &= np.logical_and.reduce([arg != 0 for arg in args])
            else:
                underflow = np.zeros(len(X), dtype=bool)
            if np.any(underflow):
                events.append(("underflow_to_zero", int(np.count_nonzero(underflow)), op, ast.unparse(node)))
        return result

    return vector(walk(model.tree.body)).copy(), events


def operator_summary(task_events, audited, expected):
    """Use every recorded event, including events omitted from verbose previews."""
    print(f"\nCOMPLETE OPERATOR SUMMARY | selectors audited: {audited}/{expected}")
    print("Scope: failing outer-test prediction rows of the saved fitted DEAP selections, float64.")
    print("Direct = finite operands produced a nonfinite result; underflow = a nonzero result rounded to zero.")
    print("Operators receiving an already nonfinite operand are not counted as new direct failures.")
    if audited != expected:
        print("INCOMPLETE AUDIT: some saved fitted models were unavailable.")
    direct, underflow = set(), set()
    for op in PRIMITIVES:
        failures, zeros, reasons = set(), set(), set()
        for task_id, events in task_events.items():
            for reason, _, event_op, _ in events:
                if event_op != op:
                    continue
                reasons.add(reason)
                (zeros if reason == "underflow_to_zero" else failures).add(task_id)
        if failures:
            direct.add(op)
        if zeros:
            underflow.add(op)
        print(f"{op:<9} direct_failure_folds={len(failures):<2} underflow_folds={len(zeros):<2} "
              f"events={','.join(sorted(reasons)) or 'none_detected'}")
        if failures or zeros:
            print("  affected: " + ", ".join(sorted(failures | zeros)))
    print("DIRECT_FAILURE_OPERATORS: " + (", ".join(sorted(direct)) or "none"))
    print("UNDERFLOW_OPERATORS: " + (", ".join(sorted(underflow)) or "none"))
    print("NO_DIRECT_FAILURE_OR_UNDERFLOW_DETECTED: " + ", ".join(sorted(set(PRIMITIVES) - direct - underflow)))


def report(root, *, summary_only=False):
    plan = load(root)
    task_events, audited = {}, 0
    expected = sum(task["kind"] == "select_deap" for task in plan["tasks"])
    print("JOB 2 SAVED-PREDICTION ARITHMETIC AUDIT")
    print(f"float64 mantissa={np.finfo(np.float64).nmant}, maxexp={np.finfo(np.float64).maxexp}")
    print(f"longdouble mantissa={np.finfo(np.longdouble).nmant}, maxexp={np.finfo(np.longdouble).maxexp}")
    print("Outer-test targets are not used; no model choice, coefficient fitting or result updates occur.")
    for task in plan["tasks"]:
        if task["kind"] != "select_deap":
            continue
        directory = root / "tasks" / task["id"]
        path = directory / "selected_model.json"
        if not path.exists():
            print(f"\n{task['id']}: saved fitted model unavailable")
            continue
        manifest = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
        if manifest["study_fingerprint"] != plan["fingerprint"]:
            raise ValueError("Saved selector belongs to another study")
        selected = json.loads(path.read_text(encoding="utf-8"))
        scores = pd.read_csv(directory / "candidate_scores.csv", dtype={"candidate_id": str})
        candidate = scores.loc[scores["candidate_id"].eq(str(selected["candidate_id"]))]
        if len(candidate) != 1:
            raise ValueError("Saved selected candidate is missing or ambiguous")
        model = DeapExpression(candidate.iloc[0]["expression"])
        fit = selected["coefficient_fit"]
        if not np.array_equal(model.coefficients, np.asarray(fit["initial_coefficients"], dtype=float)):
            raise ValueError("Saved coefficient order does not match the selected source")
        fitted = np.asarray(fit["fitted_coefficients"], dtype=float)
        if fitted.shape != model.coefficients.shape or not np.isfinite(fitted).all():
            raise ValueError("Saved fitted coefficients are invalid")
        model.coefficients = fitted
        split = load_split(Path(plan["inputs"][task["descriptor"]]["path"]), Path(plan["inputs"]["folds"]["path"]),
                           fold=task["fold"], population=task["population"])
        rows = split.partition("outer_test")
        X = rows.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("Outer-test features contain nonfinite values")
        original = model.predict(X)
        standard, _ = evaluate(model, X, np.float64)
        if not np.array_equal(original, standard, equal_nan=True):
            raise ValueError("Diagnostic evaluator does not reproduce the original float64 predictions")
        failed = ~np.isfinite(original)
        audited += 1
        if summary_only:
            if np.any(failed):
                _, events = evaluate(model, X[failed], np.float64, failing_rows=np.ones(int(failed.sum()), dtype=bool))
                task_events[task["id"]] = events
            continue
        extended, _ = evaluate(model, X, np.longdouble)
        with np.errstate(all="ignore"):
            converted = extended.astype(np.float64)
        restored = failed & np.isfinite(converted)
        print(f"\n{task['id']} | candidate={selected['candidate_id']} | test_rows={len(rows)}")
        print(f"float64_nonfinite={failed.sum()}, longdouble_nonfinite={(~np.isfinite(extended)).sum()}, "
              f"longdouble_not_float64_representable={(~np.isfinite(converted)).sum()}, restored_rows={restored.sum()}")
        common = np.isfinite(original) & np.isfinite(converted)
        if np.any(common):
            a, b = original[common].astype(np.longdouble), extended[common]
            relative = np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), np.longdouble("1e-300"))
            print(f"max_relative_change_on_common_finite_rows={float(np.max(relative)):.6g}")
        if np.any(failed):
            for label, dtype in (("float64", np.float64), ("longdouble", np.longdouble)):
                _, events = evaluate(model, X[failed], dtype, failing_rows=np.ones(int(failed.sum()), dtype=bool))
                if label == "float64":
                    task_events[task["id"]] = events
                for reason, count, op, expression in sorted(events, key=lambda event: -event[1])[:8]:
                    print(f"  {label}: {reason}; rows={count}; op={op}; subtree={expression[:180]}")
    load(root)
    operator_summary(task_events, audited, expected)
    print("\nREAD_ONLY_AUDIT_COMPLETE. Frozen study, fitted models, results and jobs are unchanged.")
    print("Extended precision is diagnostic evidence, not an automatically accepted recovery policy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=Path("src/outputs/grouped_cv/job2_revision"))
    parser.add_argument("--summary-only", action="store_true", help="Print the full float64 operator inventory without subtree previews or longdouble checks")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report(args.study_dir.resolve(), summary_only=args.summary_only)


if __name__ == "__main__":
    main()
