"""Recover the confirmed read-only-array Operon failure without changing old sources.

Run submit to create a fresh compatibility study. The original smoke, arrays,
configuration and logs remain intact. This launcher changes input storage only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.experiments.pareto_front import evaluate_error_complexity as run

MODULE = "src.experiments.pareto_front.recover_array_layout"
SOURCE = "src/experiments/pareto_front/recover_array_layout.py"
PRIOR_ROOT = run.DEFAULT_ROOT
DEFAULT_ROOT = run.ROOT / "src/outputs/pareto/operon_array_layout_v1"
POLICY = "operon_writable_float64_buffers_v1"
_BASE_SEARCH = run.Backend.search
_BASE_PREPARE = run.prepare
_BASE_LOAD = run.load
PROTOCOL_KEYS = (
    "complexity_budgets", "input_transform", "inner_seed", "descriptor", "seeds",
    "selection", "coefficient_refit", "search_settings", "smoke_settings", "smoke_task",
    "tasks", "resources", "versions", "backend", "python", "platform",
)


def array_layout(values):
    values = np.asarray(values)
    return dict(shape=list(values.shape), dtype=str(values.dtype),
                writeable=bool(values.flags.writeable),
                c_contiguous=bool(values.flags.c_contiguous),
                f_contiguous=bool(values.flags.f_contiguous))


def compatible_search(backend, X, y, config):
    """Own mutable buffers satisfy nanobind without changing numeric values."""
    before = dict(X=array_layout(X), y=array_layout(y))
    X_owned = np.array(X, dtype=np.float64, order="F", copy=True)
    y_owned = np.array(y, dtype=np.float64, order="C", copy=True)
    trees, variables, statistics = _BASE_SEARCH(backend, X_owned, y_owned, config)
    statistics = dict(statistics)
    statistics["array_layout_compatibility"] = dict(policy=POLICY, before=before,
        after=dict(X=array_layout(X_owned), y=array_layout(y_owned)))
    return trees, variables, statistics


def compatible_prepare(root):
    prior = _BASE_LOAD(PRIOR_ROOT)
    failure = PRIOR_ROOT / "tasks/smoke/FAILED"
    trace = failure.read_text(encoding="utf-8")
    if not all(token in trace for token in (
            "TypeError", "FitLeastSquares", "incompatible function arguments", "backend.search")):
        raise ValueError("Recovery requires the confirmed Operon FitLeastSquares array failure")
    if (PRIOR_ROOT/"tasks/smoke/DONE").exists():
        raise ValueError("The original smoke is complete; this recovery is not applicable")
    for task in prior["tasks"]:
        directory = PRIOR_ROOT/"tasks"/task["id"]
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("A production task already has artifacts; inspect it before recovery")
    plan = _BASE_PREPARE(root)
    for key in PROTOCOL_KEYS:
        if plan[key] != prior[key]:
            raise ValueError("Recovery cannot change the prior protocol/environment: "+key)
    for name, digest in prior["source_sha256"].items():
        if plan["source_sha256"].get(name) != digest:
            raise ValueError("Recovery cannot change the original scientific input: "+name)
    plan["code_sha256"][SOURCE] = run.file_sha256(run.ROOT/SOURCE)
    for path in (PRIOR_ROOT/"study.json", failure):
        plan["source_sha256"][path.relative_to(run.ROOT).as_posix()] = run.file_sha256(path)
    plan["array_layout_compatibility"] = dict(policy=POLICY,
        helper_sha256=plan["code_sha256"][SOURCE], prior_fingerprint=prior["fingerprint"],
        scope="Current worker process only; independent writable float64 X/y copies",
        scientific_settings="Unchanged; no protection, imputation, filtering or precision reduction")
    plan.pop("fingerprint")
    plan["fingerprint"] = run.content_fingerprint(plan)
    run.atomic_json(root/"study.json", plan)
    print("ARRAY_LAYOUT_RECOVERY_PREPARED:", root, flush=True)
    return plan


def compatible_load(root):
    plan = _BASE_LOAD(root)
    compatibility = plan.get("array_layout_compatibility", {})
    if compatibility.get("policy") != POLICY or plan["code_sha256"].get(SOURCE) != run.file_sha256(run.ROOT/SOURCE):
        raise ValueError("Use this launcher only with its recorded compatibility study")
    return plan


def configure():
    """Activate the recorded compatibility wrapper in this process only."""
    run.Backend.search = compatible_search
    run.prepare = compatible_prepare
    run.load = compatible_load
    run.MODULE = MODULE
    run.DEFAULT_ROOT = DEFAULT_ROOT


if __name__ == "__main__":
    configure()
    raise SystemExit(run.main())
