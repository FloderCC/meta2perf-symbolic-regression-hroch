"""Training-only preprocessing and matched base classifiers for the leakage audit."""
from __future__ import annotations

import ast
import math
import random

import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier


class TrainingPreprocessor:
    """Match historical ordinal encoding/mean imputation, fitting on training only.

    The historical implementation has no scaler; the matched audit keeps that
    identity scaling. Unknown categorical test levels use the prespecified -1.
    Numeric columns missing throughout training use 0, without inspecting test.
    """

    def fit(self, X):
        self.columns = list(X.columns)
        self.numeric, self.categories, self.means, self.all_missing = [], {}, {}, []
        for column in self.columns:
            if X[column].dtype.kind in "if":
                self.numeric.append(column)
                values = X[column].replace([np.inf, -np.inf], np.nan)
                mean = float(values.mean())
                if not np.isfinite(mean):
                    mean = 0.0
                    self.all_missing.append(column)
                self.means[column] = mean
            else:
                self.categories[column] = sorted(X[column].astype(str).unique().tolist())
        return self

    def transform(self, X):
        if list(X.columns) != self.columns:
            raise ValueError("Training/test feature columns differ")
        result = pd.DataFrame(index=X.index)
        unknown = {}
        for column in self.columns:
            if column in self.numeric:
                result[column] = X[column].replace([np.inf, -np.inf], np.nan).fillna(self.means[column]).astype(float)
            else:
                mapping = dict(zip(self.categories[column], range(len(self.categories[column]))))
                mapped = X[column].astype(str).map(mapping)
                unknown[column] = int(mapped.isna().sum())
                result[column] = mapped.fillna(-1).astype(float)
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("Training-only preprocessing produced nonfinite features")
        return result, unknown

    def record(self):
        return dict(columns=self.columns, numeric=self.numeric, categories=self.categories, means=self.means,
                    all_missing_training_columns=self.all_missing, unseen_category_code=-1,
                    scaling="identity; the historical pipeline contains no scaling transform")


def encode_target(train, test):
    if train.dtype.kind in "if":
        a, b = train.to_numpy(), test.to_numpy()
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Missing/nonfinite target labels are not imputed")
        return a, b, dict(kind="unchanged_numeric_labels")
    encoder = LabelEncoder().fit(train.astype(str))
    return encoder.transform(train.astype(str)), encoder.transform(test.astype(str)), dict(kind="training_label_encoder", classes=encoder.classes_.tolist())


def parameters(literal):
    if literal == "unique":
        return {}
    text = literal.strip()
    result = ast.literal_eval(text if text.startswith("{") else "{" + text + "}")
    if not isinstance(result, dict):
        raise ValueError("Stored classifier parameters must be a dictionary")
    return result


def make_classifier(name, seed, literal, *, smoke=False):
    constructors = dict(LR=LogisticRegression, Ridge=RidgeClassifier, SGD=SGDClassifier,
        Perceptron=Perceptron, LinearSVC=LinearSVC, GaussianNB=GaussianNB, BernoulliNB=BernoulliNB,
        DT=DecisionTreeClassifier, ExtraTree=ExtraTreeClassifier, RF=RandomForestClassifier,
        ExtraTrees=ExtraTreesClassifier, AdaBoost=AdaBoostClassifier, HistGradientBoosting=HistGradientBoostingClassifier,
        Bagging=BaggingClassifier, MLP=MLPClassifier, DNN=MLPClassifier)
    model = constructors[name]()
    if "random_state" in model.get_params():
        model.set_params(random_state=int(seed))
    if name == "Bagging":
        model.set_params(estimator=DecisionTreeClassifier(max_depth=160))
    settings = parameters(literal)
    if smoke:
        if "n_estimators" in model.get_params():
            settings["n_estimators"] = 3
        if "max_iter" in model.get_params():
            settings["max_iter"] = 5
        if name in {"MLP", "DNN"}:
            settings.update(hidden_layer_sizes=(4,), batch_size="auto")
    model.set_params(**settings)
    if "n_jobs" in model.get_params() and name != "LR":
        model.set_params(n_jobs=1)
    return model


def fit_classifier(name, seed, literal, X, y, *, smoke=False):
    random.seed(int(seed))
    np.random.seed(int(seed))
    model = make_classifier(name, seed, literal, smoke=smoke)
    model.fit(X, y)
    return model


def measured_tree_nodes(model):
    """Use fitted public sklearn trees, or explicitly labelled native HGB nodes."""
    if hasattr(model, "tree_"):
        counts = [int(model.tree_.node_count)]
        backend = "tree_.node_count"
    elif hasattr(model, "estimators_"):
        trees = list(np.asarray(model.estimators_, dtype=object).ravel())
        if not all(hasattr(tree, "tree_") for tree in trees):
            raise ValueError("Unsupported fitted ensemble tree representation")
        counts = [int(tree.tree_.node_count) for tree in trees]
        backend = "estimators_[*].tree_.node_count"
    elif isinstance(model, HistGradientBoostingClassifier):
        counts = [len(tree.nodes) for iteration in model._predictors for tree in iteration]
        backend = "HGB native TreePredictor.nodes; version recorded, not tree_.node_count"
    else:
        return None
    if not counts or min(counts) < 1:
        raise ValueError("No valid fitted tree nodes were measured")
    return dict(measured_nodes=int(sum(counts)), fitted_tree_count=len(counts), per_tree_nodes=counts,
                measured_log_proc_units=math.log(sum(counts)), backend=backend)
