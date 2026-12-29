"""Prepare, submit and evaluate code permutations and descriptor ablations for Job 3.

Run with ``python -m src.experiments.descriptor_robustness.evaluate_codes``.
Uses the historical row-wise split and fixed models; performs no new symbolic search.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyBlindOpt
from pyBlindOpt.de import differential_evolution
from pyBlindOpt.egwo import enhanced_grey_wolf_optimization
from pyBlindOpt.init import oblesa
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

from src.experiments.all_mcc import evaluate_rowwise_lodo as common
from src.experiments.grouped_cv.descriptors import apply_capped
from src.experiments.recalibration import recalibrate_hroch_equation_lodo as calibration

CODES = {"model_type": "Model Type", "regularization": "Regularization", "inference_complexity": "Prediction Complexity"}
REFERENCES = ("RandomForestRegressor", "GradientBoostingRegressor")
DEFAULT_ROOT = ROOT / "src/outputs/codes/descriptor_robustness_revision"
DEFAULT_TUNING = ROOT / "src/outputs/metadataset/archived/base_classifier_hyperparameters.csv"
CODE_FILES = tuple(dict.fromkeys((*common.CODE_FILES, "src/experiments/grouped_cv/descriptors.py",
    "src/experiments/descriptor_robustness/__init__.py", "src/experiments/descriptor_robustness/evaluate_codes.py")))
LIMITATION = (
    "Row-wise in-corpus descriptor sensitivity with historical fixed symbolic structure, initial constants "
    "and reference hyperparameters. This is not nested discovery evaluation or a randomization p-value. "
    "Mappings permute category codes, not observations. Thirty draws can repeat label mappings, especially "
    "for binary codes; repetitions and identity mappings remain visible. No variant is selected on test scores."
)


def hashes():
    return {name: common.file_sha256(ROOT / name) for name in CODE_FILES}


def variants(frame, repetitions=30):
    rng = np.random.default_rng(42)
    result = [dict(id="original", family="original", column=None, mapping={})]
    for label, column in CODES.items():
        values = sorted(map(int, frame[column].unique()))
        for index in range(repetitions):
            mapped = list(map(int, rng.permutation(values)))
            result.append(dict(id=f"{label}_perm_{index+1:02d}", family="permutation", column=column,
                repetition=index+1, mapping=dict(zip(map(str, values), mapped)),
                identity_mapping=values == mapped, mapping_signature=json.dumps(mapped)))
    for label, column in CODES.items():
        result.append(dict(id="onehot_" + label, family="onehot", columns=[column]))
    result += [dict(id="onehot_all_codes", family="onehot", columns=list(CODES.values())),
               dict(id="term_split", family="term_split", columns=[]),
               dict(id="proc_units_capped", family="capped", columns=[])]
    return result


def prepare(root, *, data=None, tuning=DEFAULT_TUNING, smoke=False):
    root = Path(root).resolve()
    data = Path(data or ROOT / common.DEFAULT_DATA).resolve()
    tuning = Path(tuning).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Existing descriptor study is preserved; choose a fresh directory")
    frame = common.data_rows(data)
    if not smoke and (len(frame), frame.Dataset.nunique(), int(frame.MCC.le(0).sum())) != (25836, 65, 2513):
        raise ValueError("Production requires the full original metadataset")
    capped = apply_capped(frame, tuning)
    definitions = variants(frame, repetitions=2 if smoke else 30)
    splits, tasks = {}, []
    for population in ("positive", "all"):
        rows = frame.loc[frame.MCC.gt(0)] if population == "positive" else frame
        train, test, _, _ = common.stratified_regression_split(rows.row_id.to_numpy(), rows.MCC.to_numpy())
        splits[population] = dict(train=list(map(int, train)), test=list(map(int, test)))
        for variant in definitions:
            tasks.append(dict(id=population + "_" + variant["id"], population=population, variant=variant,
                node=common.NODES[len(tasks) % 2], mode="rowwise", fold=-1, heldout=None))
    root.mkdir(parents=True, exist_ok=True)
    (root / "inputs").mkdir()
    (root / "logs").mkdir()
    capped_path = root / "inputs/capped_meta_dataset.csv"
    capped.drop(columns="row_id").to_csv(capped_path, index=False)
    plan = dict(kind="descriptor_robustness", smoke_test=smoke, seed=42, protocol=LIMITATION,
        data=dict(path=str(data), sha256=common.file_sha256(data)),
        tuning=dict(path=str(tuning), sha256=common.file_sha256(tuning)),
        capped=dict(path=str(capped_path), sha256=common.file_sha256(capped_path)),
        parameters=dict(path=str(common.DEFAULT_PARAMETERS), sha256=common.file_sha256(common.DEFAULT_PARAMETERS)),
        reference_parameters=common.read_json(common.DEFAULT_PARAMETERS), splits=splits, tasks=tasks,
        coefficient_fit=dict(population=4 if smoke else 30, iterations=2 if smoke else 100,
                             bounds_factors=[0.1, 10.0], optimizers=["DE", "EGWO"]),
        term_split=dict(form="Replace every x13-x15 by g*x13+h*x15, sharing g/h across occurrences",
                        initial_weights=[1.0, -1.0], weight_bounds=[[-10.0, 10.0], [-10.0, 10.0]]),
        proc_units_note="Target-free capped formula; measured real node counts on ten datasets remain separate work",
        fallback_policy=common.POLICY, fallback_disclosure=common.JOB1_DISCLOSURE.replace("Job-1", "Job-3"),
        code_sha256=hashes(), versions=common.environment_versions())
    pd.DataFrame([dict(population=pop, row_id=row, split=part)
        for pop, split in splits.items() for part, ids in split.items() for row in ids]).to_csv(root / "split_assignments.csv", index=False)
    common.atomic_json(root / "variants.json", dict(variants=definitions))
    plan["supporting_inputs"] = {name: common.file_sha256(root / name) for name in ("split_assignments.csv", "variants.json")}
    plan["fingerprint"] = common.content_fingerprint(plan)
    common.atomic_json(root / "study.json", plan)
    print(f"DESCRIPTOR_STUDY_PREPARED: {root}; tasks={len(tasks)}; no production fits or submissions")
    return plan


def load(root):
    plan = common.read_json(root / "study.json")
    expected = plan.pop("fingerprint")
    if common.content_fingerprint(plan) != expected:
        raise ValueError("Frozen descriptor study changed")
    plan["fingerprint"] = expected
    for name in ("data", "tuning", "capped", "parameters"):
        item = plan[name]
        if common.file_sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen descriptor input changed: " + name)
    for name, digest in plan["supporting_inputs"].items():
        if common.file_sha256(root / name) != digest:
            raise ValueError("Frozen descriptor split/mapping record changed: " + name)
    if hashes() != plan["code_sha256"] or common.environment_versions() != plan["versions"]:
        raise ValueError("Frozen descriptor code or package versions changed")
    return plan


def split_rows(frame, plan, task):
    indexed = frame.set_index("row_id", drop=False)
    split = plan["splits"][task["population"]]
    return indexed.loc[split["train"]].reset_index(drop=True), indexed.loc[split["test"]].reset_index(drop=True)


def transformed(frame, variant, capped):
    result = frame.copy()
    if variant["family"] == "permutation":
        column = variant["column"]
        mapping = {int(key): value for key, value in variant["mapping"].items()}
        result[column] = result[column].map(mapping)
        if result[column].isna().any():
            raise ValueError("A category has no frozen permutation mapping")
    elif variant["family"] == "capped":
        result["Processing Units Number"] = capped["Processing Units Number"].to_numpy()
    return result


def split_term_predict(X, coefficients):
    """The original equation is nested exactly at g=1 and h=-1."""
    X = np.asarray(X, dtype=float)
    a, b, c, d, e, f, g, h = np.asarray(coefficients, dtype=float)
    with np.errstate(all="ignore"):
        contrast = g * X[:, 13] + h * X[:, 15]
        t1 = contrast - a
        t2 = X[:, 11] + b
        t3 = X[:, 11] + X[:, 9] + X[:, 1]
        t4 = ((X[:, 14] + t1) / t1) * X[:, 15] * t2
        t5 = X[:, 10] * t4 / t3
        t6 = ((c + (X[:, 4] - d / X[:, 6]) * contrast) * (X[:, 0] / X[:, 2])) ** 2 + X[:, 4] + t2
        return ((X[:, 17] + 1) * t5 - t6 - (X[:, 5] + X[:, 6]) / e + X[:, 1]) / (t3 * f * (t4 + X[:, 9] + X[:, 1]) - t6)


def fit_split_term(X, y, settings):
    initial = np.r_[common.hroch.DEFAULT_COEFFICIENTS, [1.0, -1.0]]
    bounds = np.vstack((calibration.coefficient_bounds(*settings["bounds_factors"]), [[-10.0, 10.0], [-10.0, 10.0]]))
    def objective(coefficients):
        prediction = split_term_predict(X, coefficients)
        with np.errstate(all="ignore"):
            loss = float(np.mean((prediction - y) ** 2))
        return loss if np.isfinite(loss) and loss < calibration.BAD_LOSS else calibration.BAD_LOSS
    original_loss = objective(initial)
    if original_loss >= calibration.BAD_LOSS:
        raise ValueError("The prespecified initial split-term equation is invalid on training")
    rng = np.random.default_rng(42)
    population = np.vstack((initial, pyBlindOpt.utils.SobolSampler(rng).sample(settings["population"] - 1, bounds)))
    population = np.asarray(oblesa(objective=objective, bounds=bounds, population=population,
        n_pop=settings["population"], n_jobs=1, seed=rng, selection="best"))
    if not np.any(np.all(population == initial, axis=1)):
        population[int(np.argmax([objective(row) for row in population]))] = initial
    records = {}
    for name, optimizer in (("DE", differential_evolution), ("EGWO", enhanced_grey_wolf_optimization)):
        kwargs = dict(variant="best/1/bin", F=0.5, cr=0.7) if name == "DE" else {}
        coefficients, _, history = optimizer(objective=objective, bounds=bounds, population=population.copy(),
            n_pop=settings["population"], n_iter=settings["iterations"], n_jobs=1, seed=42, debug=True,
            verbose=False, cached=False, **kwargs)
        use_initial = objective(coefficients) > original_loss
        coefficients = initial.copy() if use_initial else np.asarray(coefficients)
        if len(history[0]) != settings["iterations"] or not np.isfinite(coefficients).all():
            raise ValueError("Incomplete coefficient optimizer result")
        records[name] = dict(coefficients=coefficients.tolist(), train_mse=objective(coefficients),
            used_warm_start=bool(use_initial), best_mse_history=np.asarray(history[0]).tolist(),
            coefficient_names=[*common.hroch.COEFFICIENT_NAMES, "g", "h"])
    return records


def methods(task):
    family = task["variant"]["family"]
    return (["HROCH_fixed_DE", "HROCH_fixed_EGWO"] if family == "term_split" else
            list(REFERENCES) if family == "onehot" else ["HROCH_fixed_DE", "HROCH_fixed_EGWO", *REFERENCES])


def fit_task(root, plan, task):
    frame = common.data_rows(Path(plan["data"]["path"]))
    capped = common.data_rows(Path(plan["capped"]["path"]))
    frame = transformed(frame, task["variant"], capped)
    train, test = split_rows(frame, plan, task)
    features = list(common.hroch.FEATURE_NAMES)
    X, y = train[features].to_numpy(dtype=float), train.MCC.to_numpy(dtype=float)
    Xt = test[features].to_numpy(dtype=float)
    details, predictions = {}, []
    def save(name, raw, detail):
        out = common.emit_predictions(test, raw, train, task, name, "test")
        out["population"], out["descriptor"] = task["population"], task["variant"]["id"]
        out["variant"], out["variant_family"] = task["variant"]["id"], task["variant"]["family"]
        predictions.append(out)
        details[name] = detail
    family = task["variant"]["family"]
    if family != "onehot":
        if family == "term_split":
            fitted = fit_split_term(X, y, plan["coefficient_fit"])
            predict = split_term_predict
        else:
            settings = plan["coefficient_fit"]
            fitted = calibration.calibrate_fold(X, y, calibration.coefficient_bounds(*settings["bounds_factors"]),
                n_pop=settings["population"], n_iter=settings["iterations"], n_jobs=1, dataset_label=task["id"])["methods"]
            predict = common.hroch.predict
        for optimizer, detail in fitted.items():
            save("HROCH_fixed_" + optimizer, predict(Xt, detail["coefficients"]), detail)
    if family != "term_split":
        encoding = {}
        if family == "onehot":
            encoder = ColumnTransformer([("codes", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                         task["variant"]["columns"])], remainder="passthrough")
            X = encoder.fit_transform(train[features])
            Xt = encoder.transform(test[features])
            encoding = dict(columns=task["variant"]["columns"],
                categories=[category.tolist() for category in encoder.named_transformers_["codes"].categories_],
                output_features=encoder.get_feature_names_out().tolist(), fitting="training rows only")
        for method in REFERENCES:
            settings = dict(plan["reference_parameters"][method])
            if plan["smoke_test"]:
                settings["n_estimators"] = 3
            model = common.make_model(method, {method: settings}, n_jobs=1)
            model.fit(X, y)
            save(method, model.predict(Xt), dict(parameters=model.get_params(deep=False), encoding=encoding))
    directory = root / "tasks" / task["id"]
    pd.concat(predictions, ignore_index=True).to_csv(directory / "predictions.csv", index=False)
    common.atomic_json(directory / "fit.json", dict(training_rows=len(train),
        training_ids_hash=common.content_fingerprint({"row_ids": train.row_id.tolist()}),
        models=details, variant=task["variant"]))


def verify_task(root, plan, task):
    directory = root / "tasks" / task["id"]
    record = common.read_json(directory / "task.json")
    if not (directory / "DONE").exists() or (directory / "FAILED").exists() or record.get("status") != "complete":
        raise ValueError("Incomplete descriptor task: " + task["id"])
    if record["study_fingerprint"] != plan["fingerprint"] or record["task"] != task or set(record["outputs"]) != {"predictions.csv", "fit.json"}:
        raise ValueError("Descriptor task identity or output manifest changed")
    for name, digest in record["outputs"].items():
        if common.file_sha256(directory / name) != digest:
            raise ValueError("Descriptor task output changed: " + task["id"])
    return record


def run(root, task_id, *, resume=False):
    plan = load(root)
    task = next((item for item in plan["tasks"] if item["id"] == task_id), None)
    if task is None:
        raise ValueError("Unknown frozen descriptor task")
    directory = root / "tasks" / task_id
    if (directory / "DONE").exists():
        verify_task(root, plan, task)
        return
    directory.mkdir(parents=True, exist_ok=True)
    with common.lock_file(directory / "LOCK"):
        if (directory / "task.json").exists():
            previous = common.read_json(directory / "task.json")
            if not resume or previous["study_fingerprint"] != plan["fingerprint"] or previous["task"] != task:
                raise ValueError("Preserved partial task requires matching state and explicit --resume")
        _, hardware = common.physical_cpu_selection(1, smoke=plan["smoke_test"])
        (directory / "FAILED").unlink(missing_ok=True)
        record = dict(study_fingerprint=plan["fingerprint"], task=task, status="running", started_utc=common.now(), hardware=hardware)
        common.atomic_json(directory / "task.json", record)
        try:
            with threadpool_limits(limits=1):
                fit_task(root, plan, task)
            load(root)
            common.atomic_json(directory / "task.json", {**record, "status": "complete", "finished_utc": common.now(),
                "outputs": {name: common.file_sha256(directory / name) for name in ("predictions.csv", "fit.json")}})
            (directory / "DONE").write_text(common.now() + "\n", encoding="utf-8")
            print("DESCRIPTOR_TASK_COMPLETE:", task_id, flush=True)
        except BaseException:
            (directory / "FAILED").write_text(common.now() + "\n", encoding="utf-8")
            with (directory / "run.log").open("a", encoding="utf-8") as handle:
                handle.write(traceback.format_exc())
            raise


def commands(root, plan, ids=None):
    ids = ids or {}
    base = ["sbatch", "--parsable", "--partition=cpuPartition", "--nodes=1", "--ntasks=1", "--cpus-per-task=1",
            "--hint=nomultithread", "--mem=4G", "--time=28-00:00:00", "--nice=1000", "--chdir=" + str(ROOT)]
    env = "set -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1\n"
    result = []
    for node in common.NODES:
        members = [task for task in plan["tasks"] if task["node"] == node]
        # Reserve capacity even if Job-1's dependent LODO arrays start while this runs.
        cap = 30 if node == "case-hpc" else 31
        argv = ["srun", "--ntasks=1", "--cpus-per-task=1", "--hint=nomultithread", "--cpu-bind=threads",
                sys.executable, str(Path(__file__).resolve()), "--study-dir", str(root), "run", "--node", node, "--index"]
        result.append((node, base + ["--nodelist=" + node, f"--array=0-{len(members)-1}%{min(cap,len(members))}",
            "--job-name=j3_codes_" + node, f"--output={root}/logs/{node}-%A_%a.out", f"--error={root}/logs/{node}-%A_%a.err",
            "--wrap", env + "exec " + shlex.join(argv) + ' "${SLURM_ARRAY_TASK_ID}"']))
    argv = ["srun", "--ntasks=1", "--cpus-per-task=1", "--hint=nomultithread", sys.executable,
            str(Path(__file__).resolve()), "--study-dir", str(root), "collect"]
    collector_base = [arg for arg in base if not arg.startswith(("--mem=", "--time="))]
    result.append(("collect", collector_base + ["--mem=16G", "--time=04:00:00", "--nodelist=case-hpc", "--job-name=j3_codes_collect",
        "--dependency=afterok:" + ":".join(ids.get(node, "{"+node+"}") for node in common.NODES),
        f"--output={root}/logs/collect-%j.out", f"--error={root}/logs/collect-%j.err", "--wrap", env + "exec " + shlex.join(argv)]))
    return result


def submit(root, *, dry_run=False, resume_submit=False):
    plan = load(root)
    if plan["smoke_test"]:
        raise ValueError("Smoke studies cannot be submitted as production")
    if dry_run:
        for component, argv in commands(root, plan):
            print(component + ": " + shlex.join(argv))
        return
    marker, ledger = root / "submission_in_progress.json", root / "jobs.tsv"
    if marker.exists():
        raise RuntimeError("Uncertain submission marker exists; reconcile with Slurm before retrying")
    if ledger.exists() and not resume_submit:
        raise FileExistsError("Existing ledger preserved; use --resume-submit for a verified partial submission")
    with common.lock_file(root / "SUBMIT_LOCK"):
        for node in common.NODES:
            for memory in (("4G", "16G") if node == "case-hpc" else ("4G",)):
                subprocess.run(["sbatch", "--test-only", "--partition=cpuPartition", "--nodelist="+node,
                    "--ntasks=1", "--cpus-per-task=1", "--hint=nomultithread", "--mem="+memory, "--time=00:01:00", "--wrap", "true"],
                    check=True, capture_output=True, text=True, timeout=30)
        ids = {}
        if ledger.exists():
            with ledger.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle, delimiter="\t"):
                    if row["study_fingerprint"] != plan["fingerprint"] or not row["job_id"].isdigit() or row["component"] in ids:
                        raise ValueError("Submission ledger mismatch")
                    ids[row["component"]] = row["job_id"]
        with ledger.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["submitted_utc", "component", "job_id", "study_fingerprint"], delimiter="\t")
            if not ids:
                writer.writeheader()
            for component, _ in commands(root, plan):
                if component in ids:
                    continue
                argv = dict(commands(root, plan, ids))[component]
                common.atomic_json(marker, dict(component=component, command=argv, created_utc=common.now()))
                result = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=60)
                job_id = result.stdout.strip().split(";", 1)[0]
                if not job_id.isdigit():
                    raise RuntimeError("Uncertain sbatch response; submission marker preserved")
                writer.writerow(dict(submitted_utc=common.now(), component=component, job_id=job_id, study_fingerprint=plan["fingerprint"]))
                handle.flush()
                os.fsync(handle.fileno())
                ids[component] = job_id
                marker.unlink()
                print(f"Submitted descriptor {component}: {job_id}", flush=True)


def validate_predictions(rows, frame, plan, task, fit):
    train, test = split_rows(frame, plan, task)
    if set(rows.method) != set(methods(task)) or len(rows) != len(test) * len(methods(task)):
        raise ValueError("Incomplete descriptor prediction methods or coverage")
    if fit["training_rows"] != len(train) or fit["training_ids_hash"] != common.content_fingerprint({"row_ids": train.row_id.tolist()}):
        raise ValueError("Fitting provenance differs from frozen training rows")
    mean, lower, upper = float(train.MCC.mean()), float(train.MCC.min()), float(train.MCC.max())
    for _, part in rows.groupby("method"):
        if part.row_id.duplicated().any() or set(part.row_id) != set(test.row_id):
            raise ValueError("Incomplete or duplicate test rows")
        source = test.set_index("row_id").loc[part.row_id]
        for column, original in (("dataset", "Dataset"), ("size", "Sample Size"), ("seed", "Seed"), ("classifier", "Model"), ("y_true", "MCC")):
            if not np.array_equal(part[column].to_numpy(), source[original].to_numpy()):
                raise ValueError("Prediction identity or target changed")
        for column, value in (("split", "test"), ("population", task["population"]), ("variant", task["variant"]["id"]),
                              ("descriptor", task["variant"]["id"]), ("task_id", task["id"]), ("outer_fold", -1)):
            if not part[column].eq(value).all():
                raise ValueError("Prediction metadata differs from frozen task")
        raw, original = part.y_pred_raw.to_numpy(), part.y_pred_original_raw.to_numpy()
        mask = ~np.isfinite(original)
        if not np.array_equal(mask, part.fallback_used) or not np.array_equal(raw[~mask], original[~mask]):
            raise ValueError("Finite predictions changed or incorrect fallback flags")
        if not np.isfinite(raw).all() or not np.allclose(raw[mask], mean) or not np.allclose(part.fallback_value, mean):
            raise ValueError("Incorrect training-mean fallback")
        if not np.allclose(part.clip_min, lower) or not np.allclose(part.clip_max, upper) or not np.array_equal(part.y_pred, np.clip(raw, lower, upper)):
            raise ValueError("Incorrect training-derived clipping")


def collect(root):
    plan = load(root)
    destination = root / "results"
    for task in plan["tasks"]:
        verify_task(root, plan, task)
    sources = {task["id"]: common.file_sha256(root / "tasks" / task["id"] / "task.json") for task in plan["tasks"]}
    if destination.exists():
        previous = common.read_json(destination / "completion.json")
        if not previous["complete"] or previous["study_fingerprint"] != plan["fingerprint"] or previous["source_tasks"] != sources:
            raise ValueError("Existing collection identity or source tasks changed")
        for name, digest in previous["outputs"].items():
            if common.file_sha256(destination / name) != digest:
                raise ValueError("Collected descriptor output changed")
        print("DESCRIPTOR_RESULTS_ALREADY_VERIFIED:", destination)
        return
    frame = common.data_rows(Path(plan["data"]["path"]))
    predictions, metrics, failures, failure_datasets, fits = [], [], [], [], []
    for task in plan["tasks"]:
        directory = root / "tasks" / task["id"]
        rows = pd.read_csv(directory / "predictions.csv", float_precision="round_trip", keep_default_na=False,
                           na_values={"y_pred_original_raw": ["", "nan", "NaN"]})
        fit = common.read_json(directory / "fit.json")
        validate_predictions(rows, frame, plan, task, fit)
        details = common.summaries(rows)
        for filename in ("metrics_primary_fallback.csv", "metrics_secondary_finite_only_optimistic.csv"):
            table = details[filename].loc[lambda t: t.scope.eq("pooled")].copy()
            table["variant"], table["family"], table["split"] = task["variant"]["id"], task["variant"]["family"], "test"
            table["column"] = task["variant"].get("column", "")
            table["repetition"] = task["variant"].get("repetition", 0)
            table["mapping_signature"] = task["variant"].get("mapping_signature", "")
            table["identity_mapping"] = task["variant"].get("identity_mapping", False)
            table["coefficients"] = table.method.map(lambda method: json.dumps(fit["models"][method].get("coefficients", [])))
            metrics.append(table)
        failures.append(details["failure_rates.csv"].assign(variant=task["variant"]["id"]))
        failure_datasets.append(details["failure_rates_by_dataset.csv"].assign(variant=task["variant"]["id"]))
        fits.append(dict(task=task, fit=fit))
        predictions.append(rows)
    table = pd.concat(metrics, ignore_index=True)
    primary = table.loc[~table.optimistic_finite_only]
    mapping_records = []
    for column in CODES.values():
        mappings = [task["variant"]["mapping_signature"] for task in plan["tasks"]
                    if task["population"] == "all" and task["variant"].get("column") == column]
        mapping_records.append(dict(column=column, draws=len(mappings), unique_mappings=len(set(mappings)),
                                    possible_mappings=math.factorial(frame[column].nunique())))
    mapping_counts = pd.DataFrame(mapping_records)
    load(root)
    for task in plan["tasks"]:
        verify_task(root, plan, task)
        if sources[task["id"]] != common.file_sha256(root / "tasks" / task["id"] / "task.json"):
            raise ValueError("A source task changed during descriptor collection")
    destination.mkdir()
    table.to_csv(destination / "metrics.csv", index=False)
    for name, families in (("permutations.csv", ["original", "permutation"]), ("onehot.csv", ["original", "onehot"]),
                           ("term_split.csv", ["original", "term_split"]), ("proc_units.csv", ["original", "capped"])):
        subset = primary.loc[primary.family.isin(families)].copy()
        if name == "term_split.csv":
            subset = subset.loc[subset.method.str.startswith("HROCH")]
        if name == "onehot.csv":
            subset = subset.loc[subset.method.isin(REFERENCES)]
        subset.to_csv(destination / name, index=False)
    pd.concat(predictions, ignore_index=True).to_csv(destination / "test_predictions.csv", index=False)
    pd.concat(failures, ignore_index=True).to_csv(destination / "failure_rates.csv", index=False)
    pd.concat(failure_datasets, ignore_index=True).to_csv(destination / "failure_rates_by_dataset.csv", index=False)
    mapping_counts.to_csv(destination / "permutation_mapping_counts.csv", index=False)
    common.atomic_json(destination / "fitted_models.json", dict(fits=fits))
    (destination / "protocol_notes.md").write_text("# Descriptor robustness\n\n" + LIMITATION + "\n\n" + plan["fallback_disclosure"]
        + "\n\n" + plan["term_split"]["form"] + ". Original g=1, h=-1 is nested in this eight-parameter variant. "
        + "Both DE/EGWO variants are reported. Measured real tree node counts and Job-4 leakage checks remain outstanding.\n", encoding="utf-8")
    common.atomic_json(destination / "completion.json", dict(complete=True, smoke_test=plan["smoke_test"],
        study_fingerprint=plan["fingerprint"], source_tasks=sources, outputs={p.name: common.file_sha256(p) for p in destination.iterdir() if p.is_file()}))
    print("DESCRIPTOR_RESULTS_COMPLETE:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path)
    prep.add_argument("--tuning", type=Path, default=DEFAULT_TUNING)
    prep.add_argument("--smoke", action="store_true")
    submitting = sub.add_parser("submit")
    submitting.add_argument("--dry-run", action="store_true")
    submitting.add_argument("--resume-submit", action="store_true")
    worker = sub.add_parser("run")
    worker.add_argument("--task")
    worker.add_argument("--node", choices=common.NODES)
    worker.add_argument("--index", type=int)
    worker.add_argument("--resume", action="store_true")
    sub.add_parser("collect")
    sub.add_parser("status")
    args = parser.parse_args()
    root = args.study_dir.resolve()
    if args.command == "prepare":
        prepare(root, data=args.data, tuning=args.tuning, smoke=args.smoke)
    elif args.command == "submit":
        submit(root, dry_run=args.dry_run, resume_submit=args.resume_submit)
    elif args.command == "run":
        if args.task:
            if args.node is not None or args.index is not None:
                parser.error("Choose a task ID or a node/index pair")
            task_id = args.task
        else:
            members = [task for task in load(root)["tasks"] if task["node"] == args.node]
            if args.index is None or not 0 <= args.index < len(members):
                parser.error("Choose a valid node/index pair")
            task_id = members[args.index]["id"]
        run(root, task_id, resume=args.resume)
    elif args.command == "collect":
        collect(root)
    else:
        plan = load(root)
        counts = dict(complete=0, failed=0, started_unconfirmed=0, not_started=0)
        for task in plan["tasks"]:
            directory = root / "tasks" / task["id"]
            state = "complete" if (directory / "DONE").exists() else "failed" if (directory / "FAILED").exists() else "started_unconfirmed" if (directory / "task.json").exists() else "not_started"
            if state == "complete":
                verify_task(root, plan, task)
            counts[state] += 1
        print("DESCRIPTOR_STUDY_STATUS", counts, "total", len(plan["tasks"]))
        print("File markers do not verify live scheduler state; inspect squeue and logs when needed.")


if __name__ == "__main__":
    main()
