"""Repair HROCH 1.4.12 equation namespaces in the current process only.

No installed package or frozen experiment file is modified. Both construction
and pickle restoration need an explicit exec namespace on Python 3.13+.
"""
from __future__ import annotations

import hashlib
import importlib
from importlib.metadata import version
import inspect
from pathlib import Path
import pickle
import platform
import textwrap


PATCH_ID = "hroch-1.4.12-explicit-equation-namespace-v1"


def install():
    """Change only the two known exec/locals pairs, preserving the original class."""
    installed = version("HROCH")
    if installed != "1.4.12":
        raise RuntimeError(f"This compatibility fix requires HROCH 1.4.12, found {installed}")
    native = importlib.import_module("HROCH.hroch")
    original = native.ParsedMathModel
    previous = getattr(original, "_meta2perf_namespace_fix", None)
    if previous is not None:
        if previous["patch_id"] != PATCH_ID:
            raise RuntimeError("Another HROCH namespace fix is already installed")
        return dict(previous)
    source = textwrap.dedent(inspect.getsource(original))
    old = "exec(self.str_code_representation)\n        self.method = locals()[self.method_name]"
    new = ("_equation_namespace = {}\n"
           "        exec(self.str_code_representation, globals(), _equation_namespace)\n"
           "        self.method = _equation_namespace[self.method_name]")
    if source.count(old) != 2:
        raise RuntimeError("HROCH source differs from the two reviewed namespace sites; refusing to patch")
    repaired = source.replace(old, new)
    namespace = {}
    exec(compile(repaired, "<meta2perf-hroch-namespace-compat>", "exec"), vars(native), namespace)
    replacement = namespace["ParsedMathModel"]
    record = {
        "patch_id": PATCH_ID,
        "python": platform.python_version(),
        "hroch_version": installed,
        "library_source_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        "original_class_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "patched_class_sha256": hashlib.sha256(repaired.encode("utf-8")).hexdigest(),
        "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "changed_methods": ["ParsedMathModel.__init__", "ParsedMathModel.__setstate__"],
        "scope": "current_process_only",
    }
    original.__init__ = replacement.__init__
    original.__setstate__ = replacement.__setstate__
    original._meta2perf_namespace_fix = record
    return dict(record)


def check():
    """Exercise native search, equation parsing, prediction and pickle restoration."""
    import numpy as np
    from threadpoolctl import threadpool_limits

    from src.experiments.grouped_cv.expressions import native_predict
    from src.experiments.grouped_cv.hroch_compat import CompatibleSymbolicRegressor

    record = install()
    X = np.random.default_rng(42).uniform(0.1, 0.9, (32, 3))
    y = 0.2 + 0.3 * X[:, 0] - 0.1 * X[:, 1]
    solver = CompatibleSymbolicRegressor(
        num_threads=1, random_state=42, verbose=0, metric="MSE", precision="f64",
        time_limit=0.25, iter_limit=10, problem="math",
        population_settings={"size": 8, "tournament": 4},
    )
    with threadpool_limits(limits=1):
        solver.fit(X, y)
        if not getattr(solver, "is_fitted_", False):
            raise RuntimeError("HROCH compatibility self-check did not finish fitting")
        candidates = solver.get_models()
        finite = [model for model in candidates if np.isfinite(native_predict(model, X)).all()]
        if not finite:
            raise RuntimeError("HROCH compatibility self-check produced no finite model")
        model = finite[0]
        prediction = native_predict(model, X)
        np.testing.assert_allclose(
            prediction, solver.predict(X, id=model.m.id, use_parsed_model=False),
            rtol=1e-10, atol=1e-10,
        )
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(native_predict(restored, X), prediction, rtol=0, atol=0)
    return {**record, "self_check": "passed", "self_check_candidates": len(candidates),
            "self_check_scope": "tiny synthetic data only; not a production search"}
