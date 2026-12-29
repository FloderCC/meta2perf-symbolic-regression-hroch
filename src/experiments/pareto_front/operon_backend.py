"""Version-pinned Operon adapter; native imports occur only when requested."""
from __future__ import annotations

import pickle
import time

import numpy as np
from scipy.optimize import least_squares

VERSION = "0.6.2"
SYMBOLS = "add,sub,mul,div,square,exp,log,sqrt,constant,variable"


def settings(seed, *, smoke=False):
    """Freeze search settings independently of validation and test outcomes."""
    return dict(allowed_symbols=SYMBOLS, objectives=["mse", "length"],
                optimizer="lm", optimizer_iterations=3 if smoke else 10,
                population_size=64 if smoke else 1000,
                pool_size=64 if smoke else 1000,
                generations=3 if smoke else 100000,
                max_evaluations=1000 if smoke else 1000000000,
                max_time=30 if smoke else 21600,
                max_length=124, max_depth=15,
                initialization_max_length=20,
                add_model_scale_term=True, add_model_intercept_term=True,
                model_selection_criterion="mean_squared_error",
                n_threads=1, random_state=seed)


def finite_mse(y, prediction):
    values = np.asarray(prediction, dtype=float)
    if values.shape != np.shape(y) or not np.isfinite(values).all():
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        score = float(np.mean(np.square(values - y)))
    return score if np.isfinite(score) else None


class Backend:
    """Evaluate exact native trees, including their fitted linear scaling."""
    def __init__(self):
        import pyoperon as op
        from pyoperon.sklearn import SymbolicRegressor
        self.op, self.regressor = op, SymbolicRegressor

    def evaluate(self, tree, X):
        ds = self.op.Dataset(np.asfortranarray(X, dtype=float))
        with np.errstate(all="ignore"):
            result = self.op.Evaluate(self.op.DispatchTable(), tree, ds,
                                      self.op.Range(0, ds.Rows))
        values = np.asarray(result)
        self.dtype = values.dtype
        if values.shape != (len(X),):
            raise ValueError("Operon returned an unexpected prediction shape")
        return values.astype(float)

    def equation(self, tree, variables):
        return self.op.InfixFormatter.Format(tree, variables, 17)

    def constant(self, value):
        return self.op.Tree([self.op.Node.Constant(float(value))]).UpdateNodes()

    def search(self, X, y, config):
        reg = self.regressor(**config)
        start = time.monotonic()
        reg.fit(np.asfortranarray(X, dtype=float), np.asarray(y, dtype=float))
        candidates = []
        for solution in reg.pareto_front_:
            tree = solution["tree"]
            prediction = self.evaluate(tree, X)
            # Guard against native variable-index or memory-order mismatches.
            np.testing.assert_allclose(prediction, reg.evaluate_model(tree, X),
                                       rtol=2e-6, atol=2e-7, equal_nan=True)
            if finite_mse(y, prediction) is not None:
                candidates.append(tree)
        if not candidates:
            raise ValueError("The search returned no finite training candidate")
        return candidates, reg.variables_, dict(
            elapsed_seconds=time.monotonic()-start,
            generations=int(reg.stats_["generations"]),
            evaluation_count=int(reg.stats_["evaluation_count"]))

    def refit(self, tree, X, y, *, max_nfev=100):
        """Refit coefficients only; preserve the selected structure and size."""
        fitted = pickle.loads(pickle.dumps(tree))
        before_values = self.evaluate(fitted, X)
        before = finite_mse(y, before_values)
        coefficients = np.asarray(fitted.GetCoefficients(), dtype=float)
        result_info = dict(coefficient_count=len(coefficients), accepted=False,
                           initial_mse=before, final_mse=before, nfev=0)
        if not len(coefficients) or before is None:
            result_info["reason"] = "no_coefficients" if not len(coefficients) else "invalid_outer_training_start"
            return fitted, result_info
        native_dtype = self.dtype

        def residuals(c):
            fitted.SetCoefficients(np.ascontiguousarray(c, dtype=native_dtype))
            values = self.evaluate(fitted, X)
            if not np.isfinite(values).all():
                return np.full(len(y), 1e15)
            # This bounds optimizer residuals, never reported model predictions.
            return np.clip(values-y, -1e15, 1e15)

        try:
            result = least_squares(residuals, coefficients, max_nfev=max_nfev)
        except (ValueError, ArithmeticError) as error:
            fitted.SetCoefficients(np.ascontiguousarray(coefficients, dtype=native_dtype))
            result_info["reason"] = "optimizer_rejected: "+str(error)
            return fitted, result_info
        fitted.SetCoefficients(np.ascontiguousarray(result.x, dtype=native_dtype))
        after = finite_mse(y, self.evaluate(fitted, X))
        accepted = after is not None and after <= before
        if not accepted:
            fitted.SetCoefficients(np.ascontiguousarray(coefficients, dtype=native_dtype))
        result_info.update(accepted=bool(accepted), final_mse=after if accepted else before,
                           nfev=int(result.nfev), optimizer_success=bool(result.success))
        return fitted, result_info

    def self_check(self):
        """Check real NSGA-II, native prediction, coefficient and pickle APIs."""
        rng = np.random.default_rng(42)
        X = np.asfortranarray(rng.normal(size=(80, 3)))
        y = 0.4*X[:, 0]-0.2*X[:, 1]+0.1
        config = settings(42, smoke=True)
        config.update(allowed_symbols="add,sub,mul,constant,variable", max_length=20,
                      initialization_max_length=8)
        candidates, variables, stats = self.search(X, y, config)
        tree = candidates[0]
        restored = pickle.loads(pickle.dumps(tree))
        np.testing.assert_allclose(self.evaluate(tree, X), self.evaluate(restored, X),
                                   rtol=0, atol=0)
        fitted, info = self.refit(restored, X, y, max_nfev=3)
        if len(fitted.Nodes) != len(tree.Nodes):
            raise ValueError("Coefficient refitting changed the tree structure")
        if finite_mse(y, self.evaluate(fitted, X)) is None:
            raise ValueError("Synthetic coefficient restoration check failed")
        return dict(passed=True, candidates=len(candidates), native_dtype=str(self.dtype),
                    equation=self.equation(fitted, variables), refit=info, search=stats)
