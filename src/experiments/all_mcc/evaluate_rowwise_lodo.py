"""Evaluate all MCC runs with row-wise/conditional LODO fits and a 72-hour HROCH search.

Run from the repository root with
``python -m src.experiments.all_mcc.evaluate_rowwise_lodo --help``.
This implements Job 1 of ``plan-for-julio.md``.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import importlib
import json
import os
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
import traceback

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.equations import extended, hroch
from src.experiments.baselines.benchmark_lodo import make_model
from src.experiments.grouped_cv.evaluation import candidate_scores, choose_candidate
from src.experiments.grouped_cv.expressions import native_predict
from src.experiments.grouped_cv.hroch_compat import CompatibleSymbolicRegressor
from src.experiments.grouped_cv.settings import hroch_settings
from src.experiments.grouped_cv.study import environment_versions
from src.utils.artifact_integrity import atomic_json, content_fingerprint, file_sha256
from src.utils.meta_regression import stratified_regression_split
from src.utils.pipeline_integrity import read_meta_dataset
from src.utils.slurm_resources import physical_cpu_selection
from tools.evaluate_job2_fallback import POLICY, DISCLOSURE, safe_metric_values, summaries, report_text

NODES = ("case-hpc", "tars-hpc")
REFERENCES = ("RandomForestRegressor", "GradientBoostingRegressor", "DecisionTreeRegressor", "MLPRegressor", "LinearRegression", "training_mean")
FIXED = {"HROCH_fixed": hroch, "DEAP_fixed": extended}
BASE_METHODS = (*FIXED, *REFERENCES)
CODE_FILES = (
    "src/experiments/all_mcc/__init__.py", "src/experiments/all_mcc/evaluate_rowwise_lodo.py",
    "tools/evaluate_job2_fallback.py", "tools/hroch_namespace_compat.py",
    "src/equations/hroch.py", "src/equations/extended.py", "src/experiment_config.py", "src/paths.py",
    "src/utils/artifact_integrity.py", "src/utils/meta_regression.py", "src/utils/pipeline_integrity.py", "src/utils/slurm_resources.py",
    "src/experiments/grouped_cv/evaluation.py", "src/experiments/grouped_cv/expressions.py",
    "src/experiments/grouped_cv/settings.py", "src/experiments/grouped_cv/hroch_compat.py", "src/experiments/grouped_cv/study.py",
    "src/experiments/baselines/benchmark_lodo.py", "src/experiments/baselines/benchmark.py",
    "src/experiments/recalibration/recalibrate_hroch_equation_lodo.py",
    "src/experiments/recalibration/recalibrate_extended_equation_lodo.py",
)
DEFAULT_ROOT = Path("src/outputs/mcc_all/job1_revision")
DEFAULT_DATA = Path("src/outputs/metadataset/archived/meta_dataset.csv")
DEFAULT_PARAMETERS = Path(__file__).with_name("reference_hyperparameters.json")
HISTORICAL_PARAMETERS_SOURCE = "src/outputs/model_evaluation/final/positive/rowwise/reference_parameters_joint.json"
CONDITIONAL = (
    "Fixed-structure LODO coefficient recalibration. Historical structures and warm-start constants were "
    "obtained using the corpus; the newly discovered HROCH structure is obtained once from row-wise training "
    "that includes these dataset identities. LODO scores are conditional on these structures and are not "
    "nested validation of discovery on unseen datasets. Job 2 supplies that clean grouped evaluation."
)
JOB1_DISCLOSURE = (
    "The training-mean fallback was approved after detecting Job-2 outer-test failures and fixed before "
    "Job-1 execution. For every method, a nonfinite prediction is replaced with the mean MCC of its "
    "corresponding Job-1 training partition, excluding evaluation targets. Finite predictions, including "
    "extreme values, and the fitted expression/constants/configuration are preserved during evaluation. "
    "Primary metrics include all evaluation rows; secondary finite-only metrics are explicitly optimistic. "
    "This amendment was post-hoc for Job 2, not a decision taken after observing Job-1 test results."
)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def code_hashes():
    return {name: file_sha256(ROOT / name) for name in CODE_FILES}


def data_rows(path):
    frame = read_meta_dataset(path).copy()
    if "row_id" in frame:
        raise ValueError("Input already has row_id; original row order is required")
    frame.insert(0, "row_id", np.arange(len(frame)))
    if not np.isfinite(frame.loc[:, [*hroch.FEATURE_NAMES, "MCC"]].to_numpy(dtype=float)).all():
        raise ValueError("Job 1 requires finite inputs/targets; no rows are dropped or imputed")
    if frame.duplicated(["Dataset", "Sample Size", "Seed", "Model"]).any():
        raise ValueError("Duplicate base-classifier run identities")
    return frame


def task_plan(labels):
    independent, fresh = [], []
    for mode, heldouts in (("rowwise", [None]), ("lodo", labels)):
        for fold, heldout in enumerate(heldouts):
            for method in BASE_METHODS:
                index = len(independent)
                independent.append(dict(id=f"{mode}_{fold:02d}_{method}", mode=mode, method=method, heldout=heldout,
                                        fold=fold if mode == "lodo" else -1, node=NODES[index % 2], cpus=1, memory_gib=4))
    for fold, label in enumerate(labels):
        fresh.append(dict(id=f"lodo_{fold:02d}_HROCH_search", mode="lodo", method="HROCH_search", heldout=label,
                          fold=fold, node=NODES[fold % 2], cpus=1, memory_gib=4))
    search = dict(id="rowwise_HROCH_search", mode="rowwise", method="HROCH_search", heldout=None,
                  fold=-1, node=NODES[0], cpus=1, memory_gib=8)
    return [search, *independent, *fresh]


def prepare(root, data=DEFAULT_DATA, parameters=DEFAULT_PARAMETERS, *, smoke=False):
    root, data, parameters = Path(root).resolve(), Path(data).resolve(), Path(parameters).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Existing Job-1 study is preserved; use a fresh study directory")
    frame = data_rows(data)
    labels = sorted(frame["Dataset"].unique().tolist())
    if not smoke and (len(frame), len(labels), int(frame["MCC"].le(0).sum())) != (25836, 65, 2513):
        raise ValueError("Expected the full 25,836-row, 65-dataset corpus with 2,513 MCC <= 0 rows")
    reference = read_json(parameters)
    if set(reference) != set(REFERENCES) - {"training_mean"}:
        raise ValueError("Expected historical joint-input parameters for the five reference regressors")
    train_ids, test_ids, _, _ = stratified_regression_split(frame["row_id"].to_numpy(), frame["MCC"].to_numpy())
    # Dataset-level validation is formed inside row-wise training, never from test rows.
    rowtrain = frame.loc[frame["row_id"].isin(train_ids)]
    inner_train, inner_validation = train_test_split(sorted(rowtrain["Dataset"].unique()), test_size=0.2, random_state=42)
    plan = dict(kind="job1_all_mcc", seed=42, smoke_test=smoke, data=dict(path=str(data), sha256=file_sha256(data)),
                reference_parameters_source=dict(path=str(parameters), sha256=file_sha256(parameters)),
                reference_parameters_origin=(HISTORICAL_PARAMETERS_SOURCE
                    if parameters == DEFAULT_PARAMETERS.resolve() else "Explicit reference-parameter input"),
                reference_parameters=reference, feature_order=list(hroch.FEATURE_NAMES), rows=len(frame),
                nonpositive_rows=int(frame["MCC"].le(0).sum()), datasets=labels,
                rowwise_train_ids=list(map(int, train_ids)), rowwise_test_ids=list(map(int, test_ids)),
                inner_train_datasets=sorted(inner_train), inner_validation_datasets=sorted(inner_validation),
                hroch_settings=hroch_settings(smoke=smoke), optimizers=["DE", "EGWO"],
                coefficient_fit=dict(population=4 if smoke else 30, iterations=2 if smoke else 100,
                                     lower_factor=0.1, upper_factor=10.0, workers=1, warm_start="supplied_fixed_equation_defaults"),
                native_refit=dict(max_nfev=5 if smoke else 2000, objective="training_MSE_with_training_mean_nonfinite_fallback"),
                fallback_policy=POLICY, fallback_approval="Mário Antunes, December 22, 2026", lodo_limitation=CONDITIONAL,
                fallback_origin="Approved after Job-2 test failures; fixed before Job-1 execution",
                cpu_budget_per_node=63, memory_budget_gib_per_node=448, tasks=task_plan(labels),
                code_sha256=code_hashes(), versions=environment_versions())
    plan["fingerprint"] = content_fingerprint(plan)
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "study.json", plan)
    split = frame.loc[:, ["row_id", "Dataset", "Sample Size", "Seed", "Model", "MCC"]].copy()
    split["split"] = np.where(split["row_id"].isin(train_ids), "train", "test")
    split.to_csv(root / "rowwise_split.csv", index=False)
    (root / "logs").mkdir()
    print(f"JOB1_PREPARED: {root}; tasks={len(plan['tasks'])}; all MCC rows={len(frame)}; nonpositive={plan['nonpositive_rows']}")
    print("The same fixed-form coefficient optimizers/defaults and reference hyperparameters are reused; no new hyperparameter search.")
    return plan


def load_plan(root):
    plan = read_json(root / "study.json")
    expected = plan.pop("fingerprint")
    if content_fingerprint(plan) != expected:
        raise ValueError("Frozen Job-1 study changed")
    plan["fingerprint"] = expected
    for item in (plan["data"], plan["reference_parameters_source"]):
        if file_sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen Job-1 input changed")
    if code_hashes() != plan["code_sha256"] or environment_versions() != plan["versions"]:
        raise ValueError("Job-1 code or package versions changed; preserve this study and prepare a fresh one")
    return plan


def partition(frame, plan, task):
    if task["mode"] == "rowwise":
        indexed = frame.set_index("row_id", drop=False)
        train = indexed.loc[plan["rowwise_train_ids"]].copy().reset_index(drop=True)
        test = indexed.loc[plan["rowwise_test_ids"]].copy().reset_index(drop=True)
    else:
        heldout = frame["Dataset"].eq(task["heldout"])
        train, test = frame.loc[~heldout].copy(), frame.loc[heldout].copy()
        if set(train["Dataset"]) & set(test["Dataset"]):
            raise ValueError("A held-out dataset crosses the LODO boundary")
    if not len(train) or not len(test) or set(train["row_id"]) & set(test["row_id"]):
        raise ValueError("Invalid evaluation partition")
    return train, test


def emit_predictions(rows, raw, train, task, method, split):
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (len(rows),):
        raise ValueError("Prediction shape mismatch is not a nonfinite prediction")
    mean = float(train["MCC"].mean())
    mask = ~np.isfinite(raw)
    effective = raw.copy()
    effective[mask] = mean
    result = rows[["row_id", "Dataset", "Sample Size", "Seed", "Model", "MCC"]].rename(columns={
        "Dataset": "dataset", "Sample Size": "size", "Seed": "seed", "Model": "classifier", "MCC": "y_true"}).copy()
    result["y_pred_original_raw"], result["y_pred_raw"] = raw, effective
    result["clip_min"], result["clip_max"] = float(train["MCC"].min()), float(train["MCC"].max())
    result["y_pred"] = np.clip(effective, result["clip_min"].iloc[0], result["clip_max"].iloc[0])
    result["fallback_used"], result["fallback_value"] = mask, mean
    result["original_output_status"] = np.select([np.isnan(raw), np.isposinf(raw), np.isneginf(raw)],
        ["nan", "positive_infinity", "negative_infinity"], default="finite")
    result["split"], result["evaluation"] = split, task["mode"]
    result["outer_fold"], result["heldout_dataset"] = task["fold"], task["heldout"] or ""
    result["population"], result["method"], result["descriptor"] = "all", method, "original"
    result["task_id"], result["evaluation_policy"] = task["id"], POLICY
    result["interpretation"] = "conditional_fixed_structure_LODO" if task["mode"] == "lodo" else "rowwise_in_corpus"
    return result


def native_fit(model, X, y, plan):
    """Refit native coefficients using training rows and the approved deployment rule only."""
    initial = np.asarray(model.m.coeffs, dtype=float).copy()
    mean = float(np.mean(y))
    def effective(coefficients):
        values = native_predict(model, X, coefficients)
        if values.shape != y.shape:
            raise ValueError("Native prediction shape mismatch")
        return np.where(np.isfinite(values), values, mean)
    def residuals(coefficients):
        return np.clip(effective(coefficients) - y, -1e15, 1e15)
    def loss(coefficients):
        values = effective(coefficients)
        with np.errstate(over="ignore", invalid="ignore"):
            value = float(np.mean(np.square(values - y)))
        if np.isfinite(value):
            return value
        with localcontext() as context:
            context.prec = 80
            return sum(((Decimal.from_float(float(a)) - Decimal.from_float(float(b))) ** 2
                        for a, b in zip(values, y)), Decimal(0)) / Decimal(len(y))
    before = loss(initial)
    if len(initial):
        result = least_squares(residuals, initial, max_nfev=plan["native_refit"]["max_nfev"])
        after = loss(result.x)
        accept = after <= before and np.isfinite(result.x).all()
        final = result.x if accept else initial
        info = dict(accepted=bool(accept), nfev=int(result.nfev), optimizer_success=bool(result.success))
    else:
        final, info = initial, dict(accepted=True, nfev=0, optimizer_success=True)
    model.m.coeffs = final
    after = loss(final)
    return {**info, "initial_coefficients": initial.tolist(), "fitted_coefficients": final.tolist(),
            "coefficient_count": len(initial), "training_mse_before": str(before) if isinstance(before, Decimal) else before,
            "training_mse_after": str(after) if isinstance(after, Decimal) else after,
            "objective": plan["native_refit"]["objective"]}


def atomic_pickle(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def native_selected(root, plan):
    from tools.hroch_namespace_compat import install
    install()
    directory = root / "tasks/rowwise_HROCH_search"
    checkpoint = read_json(directory / "SEARCH_DONE.json")
    if checkpoint["study_fingerprint"] != plan["fingerprint"]:
        raise ValueError("Native search checkpoint belongs to another study")
    for name, digest in checkpoint["outputs"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError("Native search checkpoint changed")
    with (directory / "native_selected.pkl").open("rb") as handle:
        return pickle.load(handle)


def search_once(root, plan, train):
    directory = root / "tasks/rowwise_HROCH_search"
    if (directory / "SEARCH_DONE.json").exists():
        print("Reusing the verified completed native search; no 72-hour restart.", flush=True)
        return native_selected(root, plan)
    from tools.hroch_namespace_compat import install
    compatibility = install()
    inner = train.loc[train["Dataset"].isin(plan["inner_train_datasets"])]
    validation = train.loc[train["Dataset"].isin(plan["inner_validation_datasets"])]
    if set(inner["Dataset"]) & set(validation["Dataset"]) or len(inner) + len(validation) != len(train):
        raise ValueError("Invalid dataset-level inner selection within row-wise training")
    solver = CompatibleSymbolicRegressor(**plan["hroch_settings"])
    solver.fit(inner.loc[:, list(hroch.FEATURE_NAMES)].to_numpy(dtype=float), inner["MCC"].to_numpy(dtype=float))
    candidates = solver.get_models()
    scores = candidate_scores(((str(model.m.id), lambda X, model=model: native_predict(model, X)) for model in candidates), inner, validation)
    scores["expression"] = [str(model.equation) for model in candidates]
    scores["coefficient_count"] = [len(model.m.coeffs) for model in candidates]
    chosen = choose_candidate(scores)
    model = next(model for model in candidates if str(model.m.id) == str(chosen["candidate_id"]))
    scores.to_csv(directory / "candidate_scores.csv", index=False)
    atomic_pickle(directory / "native_selected.pkl", model)
    atomic_json(directory / "search_selection.json", dict(candidate_id=str(chosen["candidate_id"]),
        validation_mse=float(chosen["validation_mse"]), expression=str(model.equation), compatibility=compatibility,
        inner_train_row_ids=list(map(int, inner["row_id"])), inner_validation_row_ids=list(map(int, validation["row_id"])),
        selection="inner_dataset_validation_only", search_time_limit_seconds=plan["hroch_settings"]["time_limit"]))
    names = ("candidate_scores.csv", "native_selected.pkl", "search_selection.json")
    atomic_json(directory / "SEARCH_DONE.json", dict(study_fingerprint=plan["fingerprint"],
        outputs={name: file_sha256(directory / name) for name in names}, finished_utc=now()))
    return model


def task_outputs(root, plan, task, frame):
    train, test = partition(frame, plan, task)
    X, y = train.loc[:, list(hroch.FEATURE_NAMES)].to_numpy(dtype=float), train["MCC"].to_numpy(dtype=float)
    directory = root / "tasks" / task["id"]
    info = dict(training_rows=len(train), fit_dataset_names=sorted(train["Dataset"].unique()),
                training_row_ids_hash=content_fingerprint({"row_ids": list(map(int, train["row_id"]))}), models={})
    predictions = []
    def append(method, predict):
        partitions = [(test, "test" if task["mode"] == "rowwise" else "outer_test")]
        if task["mode"] == "rowwise":
            partitions.insert(0, (train, "train"))
        for rows, label in partitions:
            raw = predict(rows.loc[:, list(hroch.FEATURE_NAMES)].to_numpy(dtype=float))
            predictions.append(emit_predictions(rows, raw, train, task, method, label))
    if task["method"] in FIXED:
        module = importlib.import_module("src.experiments.recalibration.recalibrate_" + ("hroch_equation_lodo" if task["method"] == "HROCH_fixed" else "extended_equation_lodo"))
        settings = plan["coefficient_fit"]
        bounds = module.coefficient_bounds(settings["lower_factor"], settings["upper_factor"])
        fit = module.calibrate_fold(X, y, bounds, n_pop=settings["population"], n_iter=settings["iterations"], n_jobs=1,
                                    dataset_label=task["id"], methods=tuple(plan["optimizers"]))
        equation = FIXED[task["method"]]
        for optimizer, detail in fit["methods"].items():
            coefficients = np.asarray(detail["coefficients"], dtype=float)
            method = task["method"] + "_" + optimizer
            append(method, lambda data, coefficients=coefficients: equation.predict(data, coefficients))
            info["models"][method] = dict(coefficient_names=list(equation.COEFFICIENT_NAMES), **detail)
        info["coefficient_fit"] = fit
    elif task["method"] == "HROCH_search":
        model = search_once(root, plan, train) if task["mode"] == "rowwise" else native_selected(root, plan)
        detail = native_fit(model, X, y, plan)
        atomic_pickle(directory / "fitted_model.pkl", model)
        info["models"]["HROCH_search"] = dict(candidate_id=str(model.m.id), equation=str(model.equation), coefficient_fit=detail)
        append("HROCH_search", lambda data: native_predict(model, data))
    else:
        parameters = plan["reference_parameters"]
        if task["method"] == "training_mean":
            model = DummyRegressor(strategy="mean")
        else:
            settings = dict(parameters[task["method"]])
            if plan["smoke_test"]:
                if "n_estimators" in settings:
                    settings["n_estimators"] = 3
                if task["method"] == "MLPRegressor":
                    settings.update(hidden_layer_sizes=[4], max_iter=5)
            model = make_model(task["method"], {task["method"]: settings}, n_jobs=1)
        model.fit(X, y)
        append(task["method"], model.predict)
        info["models"][task["method"]] = dict(parameters=model.get_params(deep=False))
    pd.concat(predictions, ignore_index=True).to_csv(directory / "predictions.csv", index=False)
    # JSON model parameters may contain tuples but are otherwise simple sklearn values.
    atomic_json(directory / "fit.json", info)


def verify_task(root, plan, task):
    directory = root / "tasks" / task["id"]
    record = read_json(directory / "task.json")
    if not (directory / "DONE").exists() or (directory / "FAILED").exists() or record.get("status") != "complete":
        raise ValueError(f"Incomplete Job-1 task: {task['id']}")
    if record["study_fingerprint"] != plan["fingerprint"] or record["task"] != task:
        raise ValueError("Saved Job-1 task identity changed")
    if not {"predictions.csv", "fit.json"}.issubset(record["outputs"]):
        raise ValueError("Saved Job-1 task lacks required outputs")
    for name, digest in record["outputs"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Saved Job-1 task output changed: {task['id']}/{name}")
    return record


@contextmanager
def lock_file(path):
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def run_task(root, task_id, *, resume=False):
    plan = load_plan(root)
    task = next((item for item in plan["tasks"] if item["id"] == task_id), None)
    if task is None:
        raise ValueError(f"Unknown task in the frozen Job-1 study: {task_id}")
    directory = root / "tasks" / task_id
    if (directory / "DONE").exists():
        verify_task(root, plan, task)
        print(f"Verified completed task: {task_id}")
        return
    directory.mkdir(parents=True, exist_ok=True)
    with lock_file(directory / "LOCK"):
        if (directory / "task.json").exists():
            old = read_json(directory / "task.json")
            if old["study_fingerprint"] != plan["fingerprint"] or old["task"] != task or not resume:
                raise ValueError("Existing task state is preserved; a matching task requires explicit --resume")
        cpus, hardware = physical_cpu_selection(1, smoke=plan["smoke_test"])
        (directory / "FAILED").unlink(missing_ok=True)
        record = dict(study_fingerprint=plan["fingerprint"], task=task, status="running", started_utc=now(), hardware=hardware)
        atomic_json(directory / "task.json", record)
        try:
            frame = data_rows(Path(plan["data"]["path"]))
            with threadpool_limits(limits=1):
                task_outputs(root, plan, task, frame)
            load_plan(root)
            names = [path for path in directory.iterdir() if path.is_file() and path.name not in {"task.json", "LOCK", "FAILED", "DONE", "run.log"}]
            atomic_json(directory / "task.json", {**record, "status": "complete", "finished_utc": now(),
                "outputs": {path.name: file_sha256(path) for path in names}})
            (directory / "DONE").write_text(now() + "\n", encoding="utf-8")
            print(f"JOB1_TASK_COMPLETE: {task_id}", flush=True)
        except BaseException:
            (directory / "FAILED").write_text(now() + "\n", encoding="utf-8")
            with (directory / "run.log").open("a", encoding="utf-8") as handle:
                handle.write(traceback.format_exc())
            raise


def batches(plan):
    return {(node, group): [task for task in plan["tasks"] if task["node"] == node and
             (task["method"] != "HROCH_search" if group == "independent" else task["method"] == "HROCH_search" and task["mode"] == "lodo")]
            for node in NODES for group in ("independent", "fresh_lodo")}


def command_plan(root, plan, ids=None):
    ids = ids or {}
    base = ["sbatch", "--parsable", "--partition=cpuPartition", "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--hint=nomultithread", "--chdir=" + str(ROOT)]
    python = sys.executable
    def wrapped(arguments, array=False):
        argv = ["srun", "--ntasks=1", "--cpus-per-task=1", "--hint=nomultithread", "--cpu-bind=threads", python,
                str(Path(__file__).resolve()), "--study-dir", str(root), "run", *arguments]
        return ("set -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n"
                "export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1\n"
                "unset META2PERF_GROUPED_TRAINING_INPUT\nexec " + shlex.join(argv) + (' "${SLURM_ARRAY_TASK_ID}"' if array else ""))
    commands = [("hroch_search", base + ["--nodelist=case-hpc", "--mem=8G", "--time=84:00:00", "--job-name=j1_hroch_search",
        f"--output={root}/logs/hroch-search-%j.out", f"--error={root}/logs/hroch-search-%j.err", "--wrap", wrapped(["--task", "rowwise_HROCH_search"])])]
    batch_map = batches(plan)
    for group in ("independent", "fresh_lodo"):
        for node in NODES:
            members = batch_map[node, group]
            if not members:
                continue
            component = group + "_" + node
            concurrency = (62 if node == "case-hpc" else 63) if group == "independent" else min(63, len(members))
            command = base + ["--nodelist=" + node, "--mem=4G", "--time=28-00:00:00", f"--array=0-{len(members)-1}%{concurrency}",
                "--job-name=j1_" + component, f"--output={root}/logs/{component}-%A_%a.out", f"--error={root}/logs/{component}-%A_%a.err"]
            if group == "fresh_lodo":
                command.append("--dependency=afterok:" + ":".join(ids.get(key, "{"+key+"}") for key in ("hroch_search", "independent_" + node)))
            command += ["--wrap", wrapped(["--batch", group, "--node", node, "--index"], array=True)]
            commands.append((component, command))
    dependencies = [component for component, _ in commands]
    collect = [python, str(Path(__file__).resolve()), "--study-dir", str(root), "collect"]
    commands.append(("collect", base + ["--nodelist=case-hpc", "--mem=8G", "--time=02:00:00", "--job-name=j1_collect",
        f"--output={root}/logs/collect-%j.out", f"--error={root}/logs/collect-%j.err",
        "--dependency=afterok:" + ":".join(ids.get(key, "{"+key+"}") for key in dependencies),
        "--wrap", "set -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\nexec " + shlex.join(collect)]))
    return commands


def submit(root, *, dry_run=False, resume_submit=False):
    plan = load_plan(root)
    if plan["smoke_test"]:
        raise ValueError("Production submission refuses smoke studies")
    if dry_run:
        for component, argv in command_plan(root, plan):
            print(component + ": " + shlex.join(argv))
        print("DRY_RUN_ONLY: case-hpc <=63 physical cores/256 GiB; tars-hpc <=63 cores/252 GiB.")
        return
    marker = root / "submission_in_progress.json"
    if marker.exists():
        raise RuntimeError("Uncertain submission marker exists; inspect Slurm and reconcile it before retrying")
    ledger = root / "jobs.tsv"
    if ledger.exists() and not resume_submit:
        raise FileExistsError("Submission ledger exists; use --resume-submit only to continue a verified partial submission")
    with lock_file(root / "SUBMIT_LOCK"):
        from tools.hroch_namespace_compat import check
        atomic_json(root / "native_preflight.json", check())
        for node in NODES:
            subprocess.run(["scontrol", "show", "node", node], check=True, capture_output=True, text=True, timeout=30)
            for memory in ("4G", "8G"):
                subprocess.run(["sbatch", "--test-only", "--partition=cpuPartition", "--nodelist="+node,
                    "--cpus-per-task=1", "--hint=nomultithread", "--mem="+memory, "--time=00:01:00", "--wrap", "true"],
                    check=True, capture_output=True, text=True, timeout=30)
        ids = {}
        if ledger.exists():
            with ledger.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    if row["study_fingerprint"] != plan["fingerprint"] or not row["job_id"].isdigit():
                        raise ValueError("Submission ledger mismatch")
                    ids[row["component"]] = row["job_id"]
        with ledger.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["submitted_utc", "component", "job_id", "study_fingerprint"], delimiter="\t")
            if not ids:
                writer.writeheader()
            for component, _ in command_plan(root, plan):
                if component in ids:
                    continue
                argv = dict(command_plan(root, plan, ids))[component]
                atomic_json(marker, dict(component=component, command=argv, created_utc=now()))
                result = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=60)
                job = result.stdout.strip().split(";", 1)[0]
                if not job.isdigit():
                    raise RuntimeError("Uncertain sbatch response; submission marker preserved")
                writer.writerow(dict(submitted_utc=now(), component=component, job_id=job, study_fingerprint=plan["fingerprint"]))
                handle.flush()
                os.fsync(handle.fileno())
                ids[component] = job
                marker.unlink()
                print(f"Submitted {component}: {job}", flush=True)


def verify_predictions(frame, plan, data):
    task_map = {task["id"]: task for task in plan["tasks"]}
    expected_methods = {*(method + "_" + optimizer for method in FIXED for optimizer in plan["optimizers"]), *REFERENCES, "HROCH_search"}
    if set(frame["method"]) != expected_methods:
        raise ValueError("Missing or unexpected evaluated methods")
    if set(frame["evaluation"]) != {"rowwise", "lodo"} or not frame["task_id"].isin(task_map).all():
        raise ValueError("Unexpected evaluation or task identity")
    for mode in ("rowwise", "lodo"):
        part = frame.loc[frame["evaluation"].eq(mode)]
        for method in expected_methods:
            rows = part.loc[part["method"].eq(method)]
            expected = set(data["row_id"])
            if rows["row_id"].duplicated().any() or set(rows["row_id"]) != expected:
                raise ValueError(f"Incomplete or duplicated {mode} coverage for {method}")
            indexed = data.set_index("row_id").loc[rows["row_id"]]
            for column, original in (("dataset", "Dataset"), ("size", "Sample Size"), ("seed", "Seed"), ("classifier", "Model"), ("y_true", "MCC")):
                if not np.array_equal(rows[column].to_numpy(), indexed[original].to_numpy()):
                    raise ValueError("Prediction identifiers or targets changed")
            for _, group in rows.groupby("task_id"):
                task = task_map[group["task_id"].iloc[0]]
                allowed = {task["method"] + "_" + optimizer for optimizer in plan["optimizers"]} if task["method"] in FIXED else {task["method"]}
                if mode != task["mode"] or method not in allowed or not group["outer_fold"].eq(task["fold"]).all():
                    raise ValueError("Prediction method, protocol or fold differs from its frozen task")
                train, test = partition(data, plan, task)
                if mode == "rowwise":
                    labels = np.where(group["row_id"].isin(plan["rowwise_train_ids"]), "train", "test")
                    valid_split = np.array_equal(group["split"].to_numpy(), labels) and group["heldout_dataset"].eq("").all()
                else:
                    valid_split = (group["split"].eq("outer_test").all() and group["heldout_dataset"].eq(task["heldout"]).all()
                                   and set(group["row_id"]) == set(test["row_id"]))
                if not valid_split:
                    raise ValueError("Prediction split or held-out dataset differs from the frozen partition")
                mean = float(train["MCC"].mean())
                if not np.allclose(group["fallback_value"], mean, rtol=0, atol=1e-14):
                    raise ValueError("Fallback mean does not come from this task's training rows")
                raw, original = group["y_pred_raw"].to_numpy(), group["y_pred_original_raw"].to_numpy()
                mask = ~np.isfinite(original)
                if not np.array_equal(mask, group["fallback_used"]) or not np.array_equal(raw[~mask], original[~mask]):
                    raise ValueError("Finite predictions were changed or fallback flags are inconsistent")
                if not np.allclose(raw[mask], mean) or not np.allclose(group["clip_min"], train["MCC"].min()) or not np.allclose(group["clip_max"], train["MCC"].max()):
                    raise ValueError("Invalid fallback or training-derived clipping bounds")
                if not np.isfinite(raw).all() or not np.array_equal(group["y_pred"], np.clip(raw, group["clip_min"], group["clip_max"])):
                    raise ValueError("Invalid effective predictions")


def collect(root):
    plan = load_plan(root)
    destination = root / "results"
    if destination.exists():
        record = read_json(destination / "completion.json")
        if record["study_fingerprint"] != plan["fingerprint"] or not record["complete"]:
            raise ValueError("Existing incomplete or incompatible collection")
        for name, digest in record["outputs"].items():
            if file_sha256(destination / name) != digest:
                raise ValueError("Existing collected output changed")
        for task in plan["tasks"]:
            source = verify_task(root, plan, task)
            observed = dict(task_json=file_sha256(root / "tasks" / task["id"] / "task.json"), outputs=source["outputs"])
            if record["source_tasks"].get(task["id"]) != observed:
                raise ValueError("A source task changed after collection")
        print(f"JOB1_ALREADY_COMPLETE: {destination}")
        return
    frames, fits, sources = [], [], {}
    for task in plan["tasks"]:
        record = verify_task(root, plan, task)
        directory = root / "tasks" / task["id"]
        sources[task["id"]] = dict(task_json=file_sha256(directory / "task.json"), outputs=record["outputs"])
        frames.append(pd.read_csv(directory / "predictions.csv", float_precision="round_trip", keep_default_na=False,
                                  na_values={"y_pred_original_raw": ["", "nan", "NaN"]}))
        fits.append(dict(task=task, fit=read_json(directory / "fit.json")))
    frame = pd.concat(frames, ignore_index=True)
    data = data_rows(Path(plan["data"]["path"]))
    verify_predictions(frame, plan, data)
    tables, metrics_tables, diagnostics = {}, [], []
    for mode in ("rowwise", "lodo"):
        part = frame.loc[frame["evaluation"].eq(mode) & frame["split"].isin(["test", "outer_test"])].copy()
        detail = summaries(part)
        for name, table in detail.items():
            table["evaluation"] = mode
            if "split" in table:
                table["split"] = "test" if mode == "rowwise" else "outer_test"
            tables[mode + "_" + name] = table
            if name in {"metrics_primary_fallback.csv", "metrics_secondary_finite_only_optimistic.csv"}:
                metrics_tables.append(table)
        for keys, group in part.groupby(["method", "outer_fold"], sort=True):
            for column in ("y_pred_raw", "y_pred"):
                failed = group.loc[group["y_true"].le(0)]
                value = safe_metric_values(failed["y_true"].to_numpy(), failed[column].to_numpy())[0]["MAE"] if len(failed) else np.nan
                diagnostics.append(dict(evaluation=mode, method=keys[0], outer_fold=keys[1], prediction=column,
                    nonpositive_rows=len(failed), nonpositive_MAE=value,
                    nonpositive_share_predicted_le_0_1=float(failed[column].le(0.1).mean()) if len(failed) else np.nan,
                    fallback_rows=int(group["fallback_used"].sum())))
        for method, group in part.groupby("method", sort=True):
            for column in ("y_pred_raw", "y_pred"):
                failed = group.loc[group["y_true"].le(0)]
                diagnostics.append(dict(evaluation=mode, method=method, outer_fold="pooled", prediction=column,
                    nonpositive_rows=len(failed), nonpositive_MAE=safe_metric_values(failed["y_true"].to_numpy(), failed[column].to_numpy())[0]["MAE"] if len(failed) else np.nan,
                    nonpositive_share_predicted_le_0_1=float(failed[column].le(0.1).mean()) if len(failed) else np.nan,
                    fallback_rows=int(group["fallback_used"].sum())))
        report = report_text(detail).replace("# Job 2:", "# Job 1 " + mode + ":", 1).replace(DISCLOSURE, JOB1_DISCLOSURE)
        report = report.replace("The positive/all populations overlap; their prediction rows are not independent observations.",
                                "Job 1 uses the all-MCC population, including MCC <= 0.")
        for filename in ("failure_rates_by_dataset.csv", "metric_numerical_audit.csv"):
            report = report.replace(filename, mode + "_" + filename)
        tables[mode + "_report.md"] = report
    counts = data.assign(nonpositive=data["MCC"].le(0)).groupby("Model")["nonpositive"].agg(["size", "sum"]).reset_index()
    counts.columns = ["classifier", "runs", "nonpositive_runs"]
    counts["nonpositive_percent"] = 100 * counts["nonpositive_runs"] / counts["runs"]
    load_plan(root)
    destination.mkdir()
    for mode in ("rowwise", "lodo"):
        frame.loc[frame["evaluation"].eq(mode)].to_csv(destination / (mode + "_predictions.csv"), index=False)
    pd.concat(metrics_tables, ignore_index=True).to_csv(destination / "metrics.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(destination / "nonpositive_diagnostics.csv", index=False)
    counts.to_csv(destination / "failed_runs_by_classifier.csv", index=False)
    atomic_json(destination / "fitted_models.json", {"fits": fits})
    for name, table in tables.items():
        if name.endswith(".md"):
            (destination / name).write_text(table, encoding="utf-8")
        else:
            table.to_csv(destination / name, index=False)
    (destination / "protocol_notes.md").write_text("# Job 1 interpretation\n\n" + CONDITIONAL + "\n\n" + JOB1_DISCLOSURE
        + "\n\nThe fallback rule originated after Job-2 test failures and was fixed before Job-1 execution. "
        + "\n\nRow-wise predictions include train and test for diagnostics; primary row-wise metrics use only test. "
        + "LODO metrics use all held-out dataset predictions. DE/EGWO variants are reported separately, never selected on test scores. "
        + "The newly discovered HROCH model is searched once, not rediscovered 65 times. Its LODO result is also conditional.\n", encoding="utf-8")
    atomic_json(destination / "completion.json", dict(complete=True, smoke_test=plan["smoke_test"], study_fingerprint=plan["fingerprint"],
        finished_utc=now(), source_tasks=sources, outputs={p.name: file_sha256(p) for p in destination.iterdir() if p.is_file()}))
    print(f"JOB1_COMPLETE: {destination}; smoke_test={plan['smoke_test']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--data", type=Path, default=DEFAULT_DATA)
    prep.add_argument("--reference-parameters", type=Path, default=DEFAULT_PARAMETERS)
    prep.add_argument("--smoke", action="store_true", help="Test harness only; cannot be submitted as production")
    sub = commands.add_parser("submit")
    sub.add_argument("--dry-run", action="store_true")
    sub.add_argument("--resume-submit", action="store_true")
    run = commands.add_parser("run")
    run.add_argument("--task")
    run.add_argument("--batch", choices=("independent", "fresh_lodo"))
    run.add_argument("--node", choices=NODES)
    run.add_argument("--index", type=int)
    run.add_argument("--resume", action="store_true")
    commands.add_parser("collect")
    commands.add_parser("status")
    args = parser.parse_args()
    root = args.study_dir.resolve()
    if args.command == "prepare":
        prepare(root, args.data, args.reference_parameters, smoke=args.smoke)
    elif args.command == "submit":
        submit(root, dry_run=args.dry_run, resume_submit=args.resume_submit)
    elif args.command == "run":
        if args.task:
            if args.batch or args.index is not None or args.node:
                parser.error("Choose a task ID or array batch/index/node, not both")
            task_id = args.task
        else:
            if args.batch is None or args.node is None or args.index is None:
                parser.error("Array execution requires --batch, --node and --index")
            members = batches(load_plan(root))[args.node, args.batch]
            if not 0 <= args.index < len(members):
                parser.error("Array index is outside the frozen batch")
            task_id = members[args.index]["id"]
        run_task(root, task_id, resume=args.resume)
    elif args.command == "collect":
        collect(root)
    else:
        plan = load_plan(root)
        states = {"complete": 0, "failed": 0, "started_unconfirmed": 0, "not_started": 0}
        for task in plan["tasks"]:
            directory = root / "tasks" / task["id"]
            state = "complete" if (directory / "DONE").exists() else "failed" if (directory / "FAILED").exists() else "started_unconfirmed" if (directory / "task.json").exists() else "not_started"
            if state == "complete":
                verify_task(root, plan, task)
            states[state] += 1
        print("JOB1_STATUS", states, "total", len(plan["tasks"]))
        print("File markers alone do not prove a task is running; inspect squeue/logs if files stop changing.")


if __name__ == "__main__":
    main()
