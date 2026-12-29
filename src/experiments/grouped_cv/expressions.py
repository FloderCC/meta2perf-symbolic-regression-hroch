"""Coefficient-only refitting of structures discovered inside an outer-training fold."""
from __future__ import annotations

import ast
import copy
import re

import numpy as np
from scipy.optimize import least_squares

from src.experiments.grouped_cv.settings import REFIT_MAX_NFEV

PRIMITIVES = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "identity": lambda x: x, "sq2": np.square, "sq3": lambda x: x * x * x,
    "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
}


class DeapExpression:
    """Parameterize numeric GP leaves without changing any operator or variable."""
    def __init__(self, expression):
        self.source = expression
        self.coefficients = []
        owner = self
        class Parameterize(ast.NodeTransformer):
            def visit_Call(self, node):
                if not isinstance(node.func, ast.Name) or node.func.id not in PRIMITIVES or node.keywords:
                    raise ValueError("Unsupported GP primitive")
                expected = 2 if node.func.id in {"add", "sub", "mul", "div"} else 1
                if len(node.args) != expected:
                    raise ValueError("Invalid GP primitive arity")
                node.args = [self.visit(arg) for arg in node.args]
                return node

            def visit_Name(self, node):
                if not re.fullmatch(r"X(?:[0-9]|1[0-8])", node.id):
                    raise ValueError("Unsupported GP variable")
                return node

            def parameter(self, value):
                index = len(owner.coefficients)
                owner.coefficients.append(float(value))
                return ast.Name(id=f"c{index}", ctx=ast.Load())

            def visit_Constant(self, node):
                if type(node.value) not in (int, float):
                    raise ValueError("Expected a numeric GP constant")
                return self.parameter(node.value)

            def visit_UnaryOp(self, node):
                if not isinstance(node.op, (ast.USub, ast.UAdd)) or not isinstance(node.operand, ast.Constant):
                    raise ValueError("Unsupported GP unary syntax")
                return self.parameter((-1 if isinstance(node.op, ast.USub) else 1) * node.operand.value)

            def generic_visit(self, node):
                if not isinstance(node, ast.Expression):
                    raise ValueError(f"Unsupported GP syntax: {type(node).__name__}")
                return super().generic_visit(node)

        self.tree = ast.fix_missing_locations(Parameterize().visit(ast.parse(expression, mode="eval")))
        self.code = compile(self.tree, "<fold-GP-expression>", "eval")
        self.coefficients = np.asarray(self.coefficients, dtype=float)

    def predict(self, X, coefficients=None):
        c = self.coefficients if coefficients is None else coefficients
        names = {**PRIMITIVES, **{f"X{i}": X[:, i] for i in range(X.shape[1])},
                 **{f"c{i}": value for i, value in enumerate(c)}}
        with np.errstate(all="ignore"):
            prediction = np.asarray(eval(self.code, {"__builtins__": {}}, names), dtype=float)
        return np.full(len(X), prediction.item()) if prediction.ndim == 0 else prediction

    def equation(self):
        coefficients = self.coefficients
        class Substitute(ast.NodeTransformer):
            def visit_Name(self, node):
                return ast.Constant(float(coefficients[int(node.id[1:])])) if re.fullmatch(r"c\d+", node.id) else node
        return ast.unparse(Substitute().visit(copy.deepcopy(self.tree)))


def native_predict(model, X, coefficients=None):
    with np.errstate(all="ignore"):
        prediction = np.asarray(model.m.method(X, model.m.coeffs if coefficients is None else coefficients), dtype=float)
    return np.full(len(X), prediction.item()) if prediction.ndim == 0 else prediction


def finite_prediction(predict, X):
    try:
        values = predict(X)
    except (TypeError, ValueError, OverflowError, ZeroDivisionError, FloatingPointError):
        return None
    return values if values.shape == (len(X),) and np.isfinite(values).all() else None


def refit(model, X, y, *, kind, smoke=False):
    """Optimize MSE on outer-training rows only; never change the selected structure."""
    initial = model.coefficients.copy() if kind == "deap" else model.m.coeffs.copy()
    predict = model.predict if kind == "deap" else lambda data, c=None: native_predict(model, data, c)
    starting = finite_prediction(lambda data: predict(data, initial), X)
    if starting is None:
        raise ValueError("Selected expression is invalid on outer training before refitting")
    before = float(np.mean((starting - y) ** 2))
    if len(initial):
        def residuals(coefficients):
            values = finite_prediction(lambda data: predict(data, coefficients), X)
            if values is None:
                return np.full(len(y), 1e15)
            return np.clip(values - y, -1e15, 1e15)
        result = least_squares(residuals, initial,
                               bounds=(-50.0, 50.0) if kind == "deap" else (-np.inf, np.inf),
                               max_nfev=5 if smoke else REFIT_MAX_NFEV)
        fitted = finite_prediction(lambda data: predict(data, result.x), X)
        after = np.inf if fitted is None else float(np.mean((fitted - y) ** 2))
        accepted = after <= before
        selected = result.x if accepted else initial
        info = {"optimizer": "scipy.least_squares", "nfev": int(result.nfev),
                "optimizer_success": bool(result.success), "accepted": bool(accepted)}
    else:
        selected, after = initial, before
        info = {"optimizer": "none_no_constants", "nfev": 0, "optimizer_success": True, "accepted": True}
    if kind == "deap":
        model.coefficients = selected
    else:
        model.m.coeffs = selected
    return {**info, "coefficient_count": len(initial), "initial_coefficients": initial.tolist(),
            "fitted_coefficients": selected.tolist(), "training_mse_before": before,
            "training_mse_after": min(before, after)}
