"""Run one isolated search, selection/refit, or baseline task from a frozen Job-2 study."""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import csv
import importlib
import inspect
import json
import logging
import multiprocessing as mp
import pickle
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold
from threadpoolctl import threadpool_limits

from src.experiments.baselines.benchmark_lodo import make_model
from src.experiments.grouped_cv.evaluation import (
    arrays, candidate_scores, choose_candidate, metric_records, predictions,
)
from src.experiments.grouped_cv.expressions import DeapExpression, native_predict, refit
from src.experiments.grouped_cv.protocol import GROUPED_INPUT_ENV, load_engine_training, load_split, write_training_input
from src.experiments.grouped_cv.settings import baseline_grid
from src.experiments.grouped_cv.study import load
from src.experiments.grouped_cv.time_fold import initialize_worker
from src.utils.artifact_integrity import atomic_json, file_sha256
from src.utils.slurm_resources import physical_cpu_selection


def now():
    return datetime.now(timezone.utc).isoformat()


class Convergence:
    """Append training-only generation statistics; roll back to the checkpoint on resume."""
    def __init__(self, output, *, initial=0, **kwargs):
        self.output, self.generation = output, initial
        self.last = time.perf_counter()
        self.path = output / "convergence.csv"
        if self.path.exists():
            previous = pd.read_csv(self.path)
            previous.loc[previous["generation"].le(initial)].to_csv(self.path, index=False)

    def update(self, amount=1):
        self.generation += amount
        caller = inspect.currentframe().f_back
        hof = caller.f_locals["hof"]
        current = time.perf_counter()
        row = dict(generation=self.generation, seconds=current - self.last,
                   training_huber=float(hof[0].fitness.values[0]) if hof else np.nan,
                   nodes=len(hof[0]) if hof else 0, split="inner_train")
        self.last = current
        exists = self.path.exists()
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        atomic_json(self.output / "progress.json", {"phase": "discovery", **row})

    def close(self):
        pass


def search_deap(directory, plan, task, split, cpus, *, resume):
    training = directory / "training_input.npz"
    context = {"purpose": "grouped_production_search", "study": plan["fingerprint"], "task": task["id"],
               "code_sha256": plan["code_sha256"]}
    if training.exists():
        _, _, stored = load_engine_training(training)
        if any(stored.get(key) != value for key, value in context.items()):
            raise ValueError("Training input belongs to a different study task")
    else:
        write_training_input(training, split, context, smoke=plan["smoke_test"])
    os.environ[GROUPED_INPUT_ENV] = str(training)
    name = f"src.experiments.genetic_programming.train_configuration_{task['configuration']}"
    if name in sys.modules:
        raise RuntimeError("Run each DEAP task in a fresh Python process")
    engine = importlib.import_module(name)
    engine.INDEPENDENT_RESULTS_DIR = directory / "engine"
    engine.INDEPENDENT_LOG_DIR = directory / "engine"
    engine.INDEPENDENT_CHECKPOINT_DIR = directory / "checkpoints"
    engine.INITIAL_POP_CACHE_DIR = directory / "initial_population"
    engine.SAVE_CHECKPOINT_EVERY = 100
    engine.SAVE_HOF_CSV = engine.SAVE_FINAL_POPULATION_CSV = False
    engine.CACHE_INITIAL_POPULATIONS = True
    engine.RESUME_FROM_CHECKPOINT = resume
    config = engine.make_full_config(max_iterations_override=plan["generations"])
    if plan["smoke_test"]:
        config.update(pop_size=12, tourn_size=3, ELITE_SIZE=2, hof_size=5)
    context_mp = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    counter = context_mp.Value("i", 0)
    def pool_factory():
        return context_mp.Pool(processes=task["cpus"], initializer=initialize_worker,
                               initargs=(name, cpus, counter))
    engine.multiprocessing = SimpleNamespace(Pool=pool_factory)
    engine.tqdm = lambda **kwargs: Convergence(directory, **kwargs)
    result = engine.run_single_gp_config(config, task["id"])
    if result["stop_reason"] != "max_iterations":
        raise RuntimeError("DEAP search did not complete its generation budget")
    _, hof, completed = engine.load_checkpoint(engine.checkpoint_path)
    if completed != plan["generations"]:
        raise RuntimeError("DEAP checkpoint has an unexpected generation count")
    records, predictors = [], []
    for index, individual in enumerate(hof):
        candidate_id = f"{task['configuration']}_{index:03d}"
        expression = str(individual)
        model = DeapExpression(expression)
        records.append(dict(candidate_id=candidate_id, expression=expression,
                            configuration=task["configuration"], coefficient_count=len(model.coefficients)))
        predictors.append((candidate_id, model.predict))
    scores = candidate_scores(predictors, split.partition("inner_train"), split.partition("inner_validation"))
    scores = scores.merge(pd.DataFrame(records), on="candidate_id", validate="one_to_one")
    scores.to_csv(directory / "candidate_scores.csv", index=False)
    atomic_json(directory / "search_summary.json", {
        "actual_configuration": config, "completed_generations": completed,
        "training_context_fingerprint": engine.GP_CONTEXT["fingerprint"],
        "candidate_count": len(scores), "validation_used_during_search": False,
    })


def fitted_outputs(directory, plan, task, split, model, selected, *, kind):
    outer_training = split.rows.loc[split.rows["split"].ne("outer_test")]
    X_train, y_train = arrays(outer_training)
    X_test, _ = arrays(split.partition("outer_test"))
    atomic_json(directory / "progress.json", {"phase": "coefficient_refit"})
    fit = refit(model, X_train, y_train, kind=kind, smoke=plan["smoke_test"])
    # Persist the selected structure and fit before touching outer-test predictions.
    equation = model.equation() if kind == "deap" else model.equation
    atomic_json(directory / "selected_model.json", {
        "candidate_id": str(selected["candidate_id"]), "validation_mse": float(selected["validation_mse"]),
        "configuration": str(selected.get("configuration", "paper_settings")),
        "equation": equation, "coefficient_fit": fit,
        "fit_dataset_names": sorted(outer_training["Dataset"].unique().tolist()),
        "fit_rows": len(outer_training), "refit_policy": plan["refit_policy"],
    })
    with (directory / "model.pkl").open("wb") as handle:
        # DEAP's compiled code is rebuilt from its portable expression, not pickled.
        pickle.dump(model if kind == "hroch" else {"source": model.source, "coefficients": model.coefficients}, handle)
    raw = model.predict(X_test) if kind == "deap" else native_predict(model, X_test)
    result = predictions(split.partition("outer_test"), raw, lower=float(y_train.min()), upper=float(y_train.max()),
                         model="DEAP" if kind == "deap" else "HROCH", population=task["population"],
                         descriptor=task["descriptor"], fold=task["fold"])
    result.to_csv(directory / "oof_predictions.csv", index=False)
    pd.DataFrame(metric_records(result, scope="fold")).to_csv(directory / "metrics.csv", index=False)


def search_hroch(directory, plan, task, split):
    from src.experiments.grouped_cv.hroch_compat import CompatibleSymbolicRegressor
    train, validation = split.partition("inner_train"), split.partition("inner_validation")
    X, y = arrays(train)
    solver = CompatibleSymbolicRegressor(**plan["hroch_settings"])
    started = time.perf_counter()
    solver.fit(X, y)
    if not getattr(solver, "is_fitted_", False):
        raise RuntimeError("The native HROCH solver did not finish fitting successfully")
    elapsed = time.perf_counter() - started
    candidates = solver.get_models()
    scores = candidate_scores(((str(model.m.id), lambda data, model=model: native_predict(model, data))
                               for model in candidates), train, validation)
    scores["expression"] = [str(model.equation) for model in candidates]
    scores["coefficient_count"] = [len(model.m.coeffs) for model in candidates]
    scores.to_csv(directory / "candidate_scores.csv", index=False)
    selected = choose_candidate(scores)
    model = next(model for model in candidates if str(model.m.id) == str(selected["candidate_id"]))
    # HROCH exposes final candidates and their training scores, not a per-iteration trace.
    pd.DataFrame([dict(candidate_id=str(model.m.id), native_training_score=float(model.m.score), split="inner_train")
                  for model in candidates]).to_csv(directory / "final_training_scores.csv", index=False)
    atomic_json(directory / "search_summary.json", {
        "search_seconds": elapsed, "time_limit_seconds": plan["hroch_seconds"],
        "candidate_count": len(candidates), "validation_used_during_search": False,
        "convergence_trace": "Native HROCH API exposes final candidate scores only; no iteration trace is fabricated.",
    })
    fitted_outputs(directory, plan, task, split, model, selected, kind="hroch")


def select_deap(directory, plan, task, split, root):
    parts = []
    for dependency in task["depends_on"]:
        dependency_dir = root / "tasks" / dependency
        validate_completed(dependency_dir, plan)
        parts.append(pd.read_csv(dependency_dir / "candidate_scores.csv", dtype={"candidate_id": str, "configuration": str}))
    scores = pd.concat(parts, ignore_index=True)
    selected = choose_candidate(scores)
    scores["selected"] = scores["candidate_id"].eq(selected["candidate_id"])
    scores.to_csv(directory / "candidate_scores.csv", index=False)
    fitted_outputs(directory, plan, task, split, DeapExpression(selected["expression"]), selected, kind="deap")


def baseline(directory, plan, task, split):
    training = split.rows.loc[split.rows["split"].ne("outer_test")]
    X, y = arrays(training)
    X_test, _ = arrays(split.partition("outer_test"))
    model_name = task["model"]
    if model_name == "training_mean":
        model, selected = DummyRegressor(strategy="mean"), {}
        cv_assignments = None
    else:
        model = make_model(model_name, {model_name: {}}, n_jobs=1)
        if plan["smoke_test"] and model_name == "MLPRegressor":
            model.set_params(max_iter=3)
        folds = list(GroupKFold(n_splits=4, shuffle=True, random_state=42).split(X, y, training["Dataset"]))
        cv_assignments = []
        for fold, (train_indices, validation_indices) in enumerate(folds):
            train_names = set(training.iloc[train_indices]["Dataset"])
            validation_names = set(training.iloc[validation_indices]["Dataset"])
            if train_names & validation_names:
                raise ValueError("A dataset crosses inner baseline CV boundaries")
            cv_assignments.extend(dict(inner_fold=fold, dataset=name, split="inner_validation")
                                  for name in sorted(validation_names))
        search = GridSearchCV(model, baseline_grid(model_name, smoke=plan["smoke_test"]),
                              cv=folds, scoring="neg_mean_squared_error", n_jobs=1,
                              refit=False, error_score="raise", return_train_score=False)
        search.fit(X, y)
        pd.DataFrame(search.cv_results_).assign(split="inner_grouped_cv").to_csv(directory / "inner_cv_scores.csv", index=False)
        selected = search.best_params_
        model.set_params(**selected)
    if cv_assignments is not None:
        pd.DataFrame(cv_assignments).to_csv(directory / "inner_cv_datasets.csv", index=False)
    model.fit(X, y)
    atomic_json(directory / "selected_model.json", {"method": model_name, "parameters": selected,
                "selection": "inner grouped 4-fold negative MSE" if model_name != "training_mean" else "no hyperparameters",
                "fit_dataset_names": sorted(training["Dataset"].unique().tolist()), "fit_rows": len(training)})
    result = predictions(split.partition("outer_test"), model.predict(X_test), lower=float(y.min()), upper=float(y.max()),
                         model=model_name, population=task["population"], descriptor="original", fold=task["fold"])
    result.to_csv(directory / "oof_predictions.csv", index=False)
    pd.DataFrame(metric_records(result, scope="fold")).to_csv(directory / "metrics.csv", index=False)


def validate_completed(directory, plan):
    if not (directory / "DONE").exists() or (directory / "FAILED").exists():
        raise ValueError(f"Task is incomplete or failed: {directory}")
    manifest = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    if manifest["study_fingerprint"] != plan["fingerprint"] or manifest["status"] != "complete":
        raise ValueError(f"Task belongs to a different study or is incomplete: {directory}")
    expected_task = next((task for task in plan["tasks"] if task["id"] == directory.name), None)
    if expected_task is None or manifest["task"] != expected_task:
        raise ValueError(f"Task identity does not match the frozen study: {directory}")
    for name, digest in manifest["outputs"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Task output changed after completion: {directory / name}")
    return manifest


def run(root, task_id, *, resume=False):
    root = Path(root).resolve()
    plan = load(root)
    task = next((item for item in plan["tasks"] if item["id"] == task_id), None)
    if task is None:
        raise ValueError("Task is not part of the frozen study")
    directory = root / "tasks" / task_id
    manifest_path = directory / "run_config.json"
    if (directory / "DONE").exists():
        validate_completed(directory, plan)
        print(f"Completed task already verified: {task_id}")
        return
    if directory.exists() and any(directory.iterdir()):
        if not resume or task["kind"] != "deap":
            raise FileExistsError("Existing task state is preserved; only a DEAP task supports --resume")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["study_fingerprint"] != plan["fingerprint"] or previous["task"] != task:
            raise ValueError("Cannot resume a task whose input, code or settings changed")
    cpus, hardware = physical_cpu_selection(task["cpus"], smoke=plan["smoke_test"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "FAILED").unlink(missing_ok=True)
    manifest = {"study_fingerprint": plan["fingerprint"], "task": task, "started_utc": now(),
                "status": "running", "smoke_test": plan["smoke_test"], "hardware": hardware}
    atomic_json(manifest_path, manifest)
    logging.basicConfig(level=logging.INFO, filename=directory / "run.log", force=True)
    logging.info("Starting task %s in study %s", task_id, plan["fingerprint"])
    previous_input = os.environ.pop(GROUPED_INPUT_ENV, None)
    try:
        split = load_split(Path(plan["inputs"][task["descriptor"]]["path"]),
                           Path(plan["inputs"]["folds"]["path"]), fold=task["fold"], population=task["population"])
        split.assignment.to_csv(directory / "split_assignment.csv", index=False)
        atomic_json(directory / "progress.json", {"phase": task["kind"]})
        with threadpool_limits(limits=1):
            if task["kind"] == "deap":
                search_deap(directory, plan, task, split, cpus, resume=resume)
            elif task["kind"] == "hroch":
                search_hroch(directory, plan, task, split)
            elif task["kind"] == "select_deap":
                select_deap(directory, plan, task, split, root)
            else:
                baseline(directory, plan, task, split)
        load(root)  # Reject changed inputs/code/settings before declaring completion.
        outputs = {str(path.relative_to(directory).as_posix()): file_sha256(path)
                   for path in directory.iterdir() if path.is_file() and path.name not in
                   {"run_config.json", "progress.json", "DONE", "FAILED", "run.log"}}
        atomic_json(manifest_path, {**manifest, "status": "complete", "finished_utc": now(), "outputs": outputs})
        atomic_json(directory / "progress.json", {"phase": "complete"})
        (directory / "DONE").write_text(now() + "\n", encoding="utf-8")
        print(f"Completed: {task_id}", flush=True)
    except BaseException:
        logging.exception("Task failed: %s", task_id)
        (directory / "FAILED").write_text(now() + "\n", encoding="utf-8")
        raise
    finally:
        if previous_input is None:
            os.environ.pop(GROUPED_INPUT_ENV, None)
        else:
            os.environ[GROUPED_INPUT_ENV] = previous_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--task")
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--node", choices=("case-hpc", "tars-hpc"))
    parser.add_argument("--resume", action="store_true", help="Resume compatible DEAP state in this exact frozen study")
    args = parser.parse_args()
    if args.array_index is not None:
        if args.task or not args.node:
            parser.error("Array execution requires --node and excludes --task")
        plan = load(args.study_dir)
        candidates = [task for task in plan["tasks"] if task["kind"] == "baseline" and task["node"] == args.node]
        if not 0 <= args.array_index < len(candidates):
            parser.error("Array index is outside the frozen task list")
        args.task = candidates[args.array_index]["id"]
    if not args.task:
        parser.error("Choose --task or --array-index with --node")
    run(args.study_dir, args.task, resume=args.resume)


if __name__ == "__main__":
    mp.freeze_support()
    main()
