"""Run the predeclared ten-dataset train-only preprocessing audit under Slurm.

Implements Job 4 and the measured-tree-node part of Job 3. Uses fixed historical
base-classifier settings; it does not retune, discover expressions or alter Jobs 1-3.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import pickle
import re
import shlex
import subprocess
import sys
from time import perf_counter
import traceback
import warnings

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.experiment_config import model_list, seed_list, dataset_percentage_list
from src.experiments.all_mcc import evaluate_rowwise_lodo as common
from src.experiments.grouped_cv.descriptors import TREE_MODELS, capped_nodes
from src.experiments.leakage_audit import check_inputs, preprocessing
from src.utils.artifact_integrity import package_versions
from src.utils.dataset_processing import get_dataset_sample, limit_dataset_size, preprocess_dataset, describe_dataset_using_pymfe
from src.utils.pipeline_integrity import DATASET_FEATURES, MODEL_FEATURES, MODEL_KEYS, read_pipeline_table

DEFAULT_ROOT = ROOT / "src/outputs/leakage/train_only_revision"
DEFAULT_TUNING = ROOT / "src/outputs/metadataset/archived/base_classifier_hyperparameters.csv"
DEFAULT_PERFORMANCE = ROOT / "src/outputs/metadataset/archived/base_classifier_performance.csv"
CODE_FILES = tuple(dict.fromkeys((*common.CODE_FILES, "src/utils/dataset_processing.py", "src/utils/base_classifiers.py",
    "src/experiments/grouped_cv/descriptors.py", "src/experiments/leakage_audit/__init__.py",
    "src/experiments/leakage_audit/check_inputs.py", "src/experiments/leakage_audit/preprocessing.py",
    "src/experiments/leakage_audit/evaluate_train_only.py")))
PROTOCOL = (
    "Predeclared ten-dataset paired audit, all 16 classifiers and five sizes/seeds, under fixed historical "
    "hyperparameters. Reproduce class-wise samples and held-out row identities. Compare archived MCC, a "
    "matched full-subsample-preprocessing replay, and training-only preprocessing. Historical scaling is "
    "identity. Hyperparameter selection itself is not redone; this is a preprocessing audit conditional on "
    "historical configurations, not a fully nested raw-data evaluation. Frozen meta-predictor comparisons "
    "are conditional in-corpus diagnostics; primary metrics use the historical positive meta-test rows."
)


def versions():
    return {**common.environment_versions(), **package_versions(("pymfe",))}


def hashes():
    return {name: common.file_sha256(ROOT / name) for name in CODE_FILES}


def unit_id(dataset_index, seed, fraction):
    return f"d{dataset_index:02d}_s{seed}_p{int(round(fraction*100)):03d}"


def prepare(root, *, datasets_dir=ROOT / "src/datasets", smoke=False):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Existing leakage study is preserved; use a fresh directory")
    if not check_inputs.check(datasets_dir=datasets_dir):
        raise ValueError("All ten predeclared raw inputs must be available and match their hashes")
    declaration = common.read_json(check_inputs.DEFAULT_SELECTION)
    data_path = ROOT / common.DEFAULT_DATA
    frame = common.data_rows(data_path)
    if (len(frame), frame.Dataset.nunique(), int(frame.MCC.le(0).sum())) != (25836, 65, 2513):
        raise ValueError("The historical meta-predictor reconstruction requires the complete original metadataset")
    tuning = read_pipeline_table(DEFAULT_TUNING)
    performance = read_pipeline_table(DEFAULT_PERFORMANCE)
    selected = frame.loc[frame.Dataset.isin([item["dataset"] for item in declaration["datasets"]])].copy()
    selected = selected.merge(tuning[[*MODEL_KEYS, "Model Parameters"]], on=MODEL_KEYS, validate="one_to_one", how="left", sort=False)
    recorded = performance[[*MODEL_KEYS, "MCC"]].rename(columns={"MCC": "performance_mcc"})
    selected = selected.merge(recorded, on=MODEL_KEYS, how="left", validate="one_to_one", sort=False)
    if selected["Model Parameters"].isna().any() or not np.allclose(selected.MCC, selected.performance_mcc, rtol=0, atol=1e-14):
        raise ValueError("Historical tuning/performance/metadataset keys or MCC disagree")
    expected = {(item["dataset"], seed, fraction, model) for item in declaration["datasets"]
                for seed in seed_list for fraction in dataset_percentage_list for model in model_list}
    actual = set(selected[["Dataset", "Seed", "Sample Size", "Model"]].itertuples(index=False, name=None))
    if actual != expected or len(selected) != 4000:
        raise ValueError("Expected every one of the 4,000 predeclared classifier configurations")
    if smoke:
        selected = selected.loc[selected.Dataset.eq(declaration["datasets"][0]["dataset"]) & selected.Seed.eq(seed_list[0])
                                & selected["Sample Size"].eq(dataset_percentage_list[0])].copy()
    tasks, units = [], []
    for dataset_index, item in enumerate(declaration["datasets"]):
        for seed in seed_list:
            for fraction in dataset_percentage_list:
                rows = selected.loc[selected.Dataset.eq(item["dataset"]) & selected.Seed.eq(seed) & selected["Sample Size"].eq(fraction)]
                if rows.empty:
                    continue
                identifier = unit_id(dataset_index, seed, fraction)
                unit = dict(id=identifier, dataset=item["dataset"], seed=seed, fraction=fraction,
                            raw_path=str((Path(datasets_dir) / item["csv_relative_path"]).resolve()), declaration=item)
                units.append(unit)
                tasks.append(dict(id="describe_"+identifier, kind="describe", unit=identifier, node=common.NODES[(len(units)-1)%2]))
                for _, row in rows.sort_values("Model").iterrows():
                    task_index = sum(task["kind"] == "classify" for task in tasks)
                    tasks.append(dict(id="classify_"+identifier+"_"+row.Model, kind="classify", unit=identifier,
                        classifier=row.Model, row_id=int(row.row_id), node=common.NODES[task_index%2]))
    positive = frame.loc[frame.MCC.gt(0)]
    train_ids, test_ids, _, _ = common.stratified_regression_split(positive.row_id.to_numpy(), positive.MCC.to_numpy())
    tasks.insert(0, dict(id="freeze_predictors", kind="freeze", node="case-hpc"))
    root.mkdir(parents=True, exist_ok=True)
    (root / "inputs").mkdir()
    (root / "logs").mkdir()
    selected_path = root / "inputs/selected_meta_rows.csv"
    selected.to_csv(selected_path, index=False)
    (root / "datasets.txt").write_text("\n".join(item["dataset"] for item in declaration["datasets"]) + "\n", encoding="utf-8")
    inputs = dict(meta=data_path, tuning=DEFAULT_TUNING, performance=DEFAULT_PERFORMANCE,
                  declaration=check_inputs.DEFAULT_SELECTION, reference_parameters=common.DEFAULT_PARAMETERS,
                  selected=selected_path, dataset_names=root / "datasets.txt")
    historical_rf = ROOT / "src/outputs/model_evaluation/final/positive/rowwise/predictions.csv"
    rf_provenance = dict(status="historical prediction file not available; fixed recipe reconstruction only")
    if historical_rf.is_file():
        reference = pd.read_csv(historical_rf, usecols=["row_id", "predictor", "feature_set", "y_pred_raw"], float_precision="round_trip")
        reference = reference.loc[reference.predictor.eq("RandomForestRegressor") & reference.feature_set.eq("joint"), ["row_id", "y_pred_raw"]]
        if reference.row_id.duplicated().any():
            raise ValueError("Ambiguous historical joint RF prediction rows")
        if len(reference):
            reference_path = root / "inputs/historical_rf_predictions.csv"
            reference.to_csv(reference_path, index=False)
            inputs["historical_rf_predictions"] = reference_path
            rf_provenance = dict(status="historical prediction copy retained", source=str(historical_rf), sha256=common.file_sha256(historical_rf))
        else:
            rf_provenance = dict(status="no joint RF rows in optional historical prediction file")
    plan = dict(kind="train_only_leakage_audit", smoke_test=smoke, protocol=PROTOCOL, seed=42,
        inputs={name: dict(path=str(path), sha256=common.file_sha256(path)) for name, path in inputs.items()},
        datasets=declaration["datasets"], units=units, tasks=tasks,
        meta_train_ids=list(map(int, train_ids)), meta_test_ids=list(map(int, test_ids)),
        rf_parameters=common.read_json(common.DEFAULT_PARAMETERS)["RandomForestRegressor"],
        rf_reconstruction_reference=rf_provenance,
        hroch_coefficients=common.hroch.DEFAULT_COEFFICIENTS.tolist(), deap_coefficients=common.extended.DEFAULT_COEFFICIENTS.tolist(),
        scaling="identity, matching historical pipeline", unknown_category=-1, all_missing_training_numeric=0.0,
        fallback_policy=common.POLICY, invalid_metadata="record as unavailable input; never fabricate a prediction or count it as arithmetic fallback",
        code_sha256=hashes(), versions=versions())
    plan["fingerprint"] = common.content_fingerprint(plan)
    common.atomic_json(root / "study.json", plan)
    print(f"LEAKAGE_STUDY_PREPARED: {root}; units={len(units)}; classifier_tasks={len(selected)}; total_tasks={len(tasks)}")
    print("Each classifier task performs matched historical-replay and train-only fits; no hyperparameter search.")
    return plan


def load(root):
    plan = common.read_json(root / "study.json")
    expected = plan.pop("fingerprint")
    if common.content_fingerprint(plan) != expected:
        raise ValueError("Frozen leakage study changed")
    plan["fingerprint"] = expected
    for name, item in plan["inputs"].items():
        if common.file_sha256(Path(item["path"])) != item["sha256"]:
            raise ValueError("Frozen leakage input changed: "+name)
    for unit in plan["units"]:
        if common.file_sha256(Path(unit["raw_path"])) != unit["declaration"]["sha256"]:
            raise ValueError("A predeclared raw dataset changed")
    if hashes() != plan["code_sha256"] or versions() != plan["versions"]:
        raise ValueError("Leakage code or package versions changed")
    return plan


def selected_rows(plan):
    return pd.read_csv(plan["inputs"]["selected"]["path"], float_precision="round_trip")


def json_ready(value):
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "get_params"):
        return dict(estimator=type(value).__name__, parameters=json_ready(value.get_params(deep=False)))
    raise TypeError("Unsupported provenance value: "+type(value).__name__)


def frozen_task(root, plan, task):
    directory = root / "tasks" / task["id"]
    frame = common.data_rows(Path(plan["inputs"]["meta"]["path"]))
    train = frame.set_index("row_id").loc[plan["meta_train_ids"]]
    settings = dict(plan["rf_parameters"])
    if plan["smoke_test"]:
        settings["n_estimators"] = 3
    model = common.make_model("RandomForestRegressor", {"RandomForestRegressor": settings}, n_jobs=1)
    model.fit(train[list(common.hroch.FEATURE_NAMES)].to_numpy(), train.MCC.to_numpy())
    common.atomic_pickle(directory / "frozen_rf.pkl", model)
    agreement = dict(status="not_checked_no_historical_prediction_copy")
    if "historical_rf_predictions" in plan["inputs"]:
        saved = pd.read_csv(plan["inputs"]["historical_rf_predictions"]["path"], float_precision="round_trip")
        X = frame.set_index("row_id").loc[saved.row_id, list(common.hroch.FEATURE_NAMES)].to_numpy()
        reproduced = model.predict(X)
        agreement = dict(status="smoke_settings_differ" if plan["smoke_test"] else "fixed_recipe_reproduction_check",
            rows=len(saved), max_absolute_difference=float(np.max(np.abs(reproduced-saved.y_pred_raw))),
            matched_at_1e_12=bool(np.allclose(reproduced,saved.y_pred_raw,rtol=0,atol=1e-12)),
            interpretation="Prediction agreement check only; no parameter selection or changes based on this check")
    common.atomic_json(directory / "frozen.json", dict(
        rf_reconstruction="One fit using fixed historical positive row-wise training rows/settings, checkpointed before new classifier outcomes",
        historical_prediction_agreement=agreement,
        rf_parameters=json_ready(model.get_params(deep=False)), training_row_ids_hash=common.content_fingerprint({"row_ids": plan["meta_train_ids"]}),
        training_rows=len(train), training_mean=float(train.MCC.mean()), lower=float(train.MCC.min()), upper=float(train.MCC.max()),
        hroch_coefficients=plan["hroch_coefficients"], deap_coefficients=plan["deap_coefficients"],
        limitation="Historical structures/constants are reused; the RF is a fixed-recipe reconstruction because no historical estimator pickle is available"))


def describe_task(root, plan, task):
    unit = next(unit for unit in plan["units"] if unit["id"] == task["unit"])
    declaration, seed = unit["declaration"], unit["seed"]
    raw = pd.read_csv(unit["raw_path"]).drop(columns=declaration["excluded_columns"])
    raw = limit_dataset_size(raw, declaration["target"], seed)
    sample = get_dataset_sample(raw, seed, unit["fraction"], declaration["target"], 0.2)
    if sample is None:
        raise ValueError("A predeclared historical sample is infeasible")
    selected = selected_rows(plan)
    rows = selected.loc[selected.Dataset.eq(unit["dataset"]) & selected.Seed.eq(seed) & selected["Sample Size"].eq(unit["fraction"])]
    if len(rows) != 16 or not rows.nr_inst.eq(len(sample)).all():
        raise ValueError("Raw sample size differs from the historical metadataset")
    historical = preprocess_dataset(sample.copy())
    positions = np.arange(len(sample))
    train_ids, test_ids = train_test_split(positions, test_size=0.2, random_state=seed, stratify=historical[declaration["target"]])
    Xraw = sample.drop(columns=declaration["target"])
    transform = preprocessing.TrainingPreprocessor().fit(Xraw.iloc[train_ids])
    Xtrain, train_unknown = transform.transform(Xraw.iloc[train_ids])
    Xtest, test_unknown = transform.transform(Xraw.iloc[test_ids])
    ytrain, ytest, target_record = preprocessing.encode_target(sample[declaration["target"]].iloc[train_ids], sample[declaration["target"]].iloc[test_ids])
    yold = historical[declaration["target"]].to_numpy()
    if not np.array_equal(ytrain, yold[train_ids]) or not np.array_equal(ytest, yold[test_ids]):
        raise ValueError("Train-fitted target encoding differs from the historical label definition")
    oldX = historical.drop(columns=declaration["target"]).to_numpy(dtype=float)
    if not np.isfinite(oldX).all():
        raise ValueError("Historical replay preprocessing produced invalid features")
    train_frame = Xtrain.reset_index(drop=True).copy()
    train_frame[declaration["target"]] = ytrain
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        np.random.seed(seed)
        full_features = describe_dataset_using_pymfe(historical.copy(), declaration["target"])
        np.random.seed(seed)
        new_features = describe_dataset_using_pymfe(train_frame, declaration["target"])
    metadata = pd.DataFrame([dict(dataset=unit["dataset"], size=unit["fraction"], seed=seed, split="base_train", feature=feature,
        archived_full=float(rows[feature].iloc[0]), recomputed_full=float(full_features[feature]), train_only=float(new_features[feature]),
        train_only_finite=bool(np.isfinite(new_features[feature])), n_sample=len(sample), n_train=len(train_ids), n_test=len(test_ids))
        for feature in DATASET_FEATURES])
    directory = root / "tasks" / task["id"]
    np.savez_compressed(directory / "arrays.npz", clean_train=Xtrain.to_numpy(), clean_test=Xtest.to_numpy(),
        replay_train=oldX[train_ids], replay_test=oldX[test_ids], y_train=ytrain, y_test=ytest,
        train_raw_rows=sample.index.to_numpy()[train_ids], test_raw_rows=sample.index.to_numpy()[test_ids])
    metadata.to_csv(directory / "metafeatures.csv", index=False)
    common.atomic_json(directory / "preprocessing.json", dict(unit=unit, training_rows=len(train_ids), test_rows=len(test_ids),
        train_raw_ids_hash=common.content_fingerprint({"row_ids": sample.index.to_numpy()[train_ids].tolist()}),
        test_raw_ids_hash=common.content_fingerprint({"row_ids": sample.index.to_numpy()[test_ids].tolist()}),
        preprocessing=transform.record(), train_unknown_categories=train_unknown, test_unknown_categories=test_unknown,
        target=target_record, undefined_training_metafeatures=metadata.loc[~metadata.train_only_finite, "feature"].tolist(),
        warnings=sorted({str(item.message) for item in captured})[:30]))


def classify_task(root, plan, task):
    parent_task = next(item for item in plan["tasks"] if item["id"] == "describe_"+task["unit"])
    verify_task(root, plan, parent_task)
    rows = selected_rows(plan)
    row = rows.loc[rows.row_id.eq(task["row_id"])].iloc[0]
    parent = root / "tasks" / parent_task["id"]
    directory = root / "tasks" / task["id"]
    records, predictions, nodes = [], {}, []
    with np.load(parent / "arrays.npz", allow_pickle=False) as arrays:
        ytrain, ytest = arrays["y_train"], arrays["y_test"]
        for arm, prefix in (("full_replay", "replay"), ("train_only", "clean")):
            started = perf_counter()
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                model = preprocessing.fit_classifier(task["classifier"], int(row.Seed), row["Model Parameters"],
                    arrays[prefix+"_train"], ytrain, smoke=plan["smoke_test"])
                predicted = model.predict(arrays[prefix+"_test"])
            if predicted.shape != ytest.shape:
                raise ValueError("Base classifier prediction shape mismatch")
            mcc = float(matthews_corrcoef(ytest, predicted))
            if not np.isfinite(mcc):
                raise ValueError("Base classifier MCC is nonfinite")
            predictions[arm] = predicted
            measured = preprocessing.measured_tree_nodes(model) if task["classifier"] in TREE_MODELS else None
            if measured is not None:
                cap = capped_nodes(task["classifier"], preprocessing.parameters(row["Model Parameters"]), len(ytrain))
                nodes.append(dict(row_id=int(row.row_id), dataset=row.Dataset, size=float(row["Sample Size"]), seed=int(row.Seed),
                    classifier=task["classifier"], split="base_test", arm=arm, n_train=len(ytrain), capped_nodes=cap,
                    capped_log_proc_units=math.log(cap), original_log_proc_units=float(row["Processing Units Number"]),
                    **{key:value for key,value in measured.items() if key != "per_tree_nodes"}))
            records.append(dict(arm=arm, MCC=mcc, seconds=perf_counter()-started,
                effective_parameters=json_ready(model.get_params(deep=False)), nodes=measured,
                warnings=sorted({str(item.message) for item in captured})[:20]))
        base_predictions = pd.DataFrame(dict(raw_row_id=arrays["test_raw_rows"], y_true=ytest,
            y_pred_full_replay=predictions["full_replay"], y_pred_train_only=predictions["train_only"]))
        base_predictions.to_csv(directory / "base_predictions.csv.gz", compression="gzip", index=False)
    old = float(row.MCC)
    replay, clean = records[0]["MCC"], records[1]["MCC"]
    summary = dict(row_id=int(row.row_id), dataset=row.Dataset, size=float(row["Sample Size"]), seed=int(row.Seed),
        classifier=task["classifier"], split="base_test", mcc_archived=old, mcc_full_replay=replay, mcc_train_only=clean,
        delta_vs_archived=clean-old, delta_vs_replay=clean-replay, replay_drift=replay-old,
        sign_changed_vs_archived=bool(np.sign(clean) != np.sign(old)),
        sign_changed_vs_replay=bool(np.sign(clean) != np.sign(replay)), positive_status_changed=bool((clean>0) != (old>0)))
    pd.DataFrame([summary]).to_csv(directory / "preprocessing_mcc.csv", index=False)
    pd.DataFrame(nodes, columns=["row_id","dataset","size","seed","classifier","split","arm","n_train","capped_nodes",
        "capped_log_proc_units","original_log_proc_units","measured_nodes","fitted_tree_count","measured_log_proc_units","backend"]).to_csv(directory / "tree_nodes.csv", index=False)
    common.atomic_json(directory / "fit.json", dict(task=task, parent_task_json_sha256=common.file_sha256(parent/"task.json"),
        historical_parameters=row["Model Parameters"], models=records))


def verify_task(root, plan, task):
    directory = root / "tasks" / task["id"]
    record = common.read_json(directory / "task.json")
    if not (directory / "DONE").exists() or (directory / "FAILED").exists() or record.get("status") != "complete":
        raise ValueError("Incomplete leakage task: "+task["id"])
    if record["task"] != task or record["study_fingerprint"] != plan["fingerprint"]:
        raise ValueError("Leakage task identity changed")
    required = {"freeze": {"frozen_rf.pkl", "frozen.json"},
        "describe": {"arrays.npz", "metafeatures.csv", "preprocessing.json"},
        "classify": {"base_predictions.csv.gz", "preprocessing_mcc.csv", "tree_nodes.csv", "fit.json"}}
    if set(record["outputs"]) != required[task["kind"]]:
        raise ValueError("Leakage task lacks required outputs")
    for name, digest in record["outputs"].items():
        if common.file_sha256(directory/name) != digest:
            raise ValueError("Leakage task output changed: "+task["id"]+"/"+name)
    return record


def run(root, task_id, *, resume=False):
    plan = load(root)
    task = next((task for task in plan["tasks"] if task["id"] == task_id), None)
    if task is None:
        raise ValueError("Unknown frozen leakage task")
    directory = root / "tasks" / task_id
    if (directory/"DONE").exists():
        verify_task(root,plan,task)
        return
    directory.mkdir(parents=True, exist_ok=True)
    with common.lock_file(directory/"LOCK"):
        if (directory/"task.json").exists():
            old=common.read_json(directory/"task.json")
            if not resume or old["task"] != task or old["study_fingerprint"] != plan["fingerprint"]:
                raise ValueError("Partial task requires matching state and explicit --resume")
        _,hardware=common.physical_cpu_selection(1,smoke=plan["smoke_test"])
        record=dict(task=task,study_fingerprint=plan["fingerprint"],status="running",started_utc=common.now(),hardware=hardware)
        common.atomic_json(directory/"task.json",record)
        (directory/"FAILED").unlink(missing_ok=True)
        try:
            with threadpool_limits(limits=1):
                {"freeze":frozen_task,"describe":describe_task,"classify":classify_task}[task["kind"]](root,plan,task)
            load(root)
            outputs={path.name:common.file_sha256(path) for path in directory.iterdir()
                if path.is_file() and path.name not in {"task.json","DONE","FAILED","LOCK","run.log"}}
            common.atomic_json(directory/"task.json",{**record,"status":"complete","finished_utc":common.now(),"outputs":outputs})
            (directory/"DONE").write_text(common.now()+"\n",encoding="utf-8")
            print("LEAKAGE_TASK_COMPLETE:",task_id,flush=True)
        except BaseException:
            (directory/"FAILED").write_text(common.now()+"\n",encoding="utf-8")
            with (directory/"run.log").open("a",encoding="utf-8") as handle:
                handle.write(traceback.format_exc())
            raise


def array_groups(plan, kind, node):
    members = [task for task in plan["tasks"] if task["kind"] == kind and task["node"] == node]
    # Sixteen serial classifier subtasks per allocation keep arrays below the
    # limits already exercised by earlier jobs, without changing fit budgets.
    width = 16 if kind == "classify" else 1
    return [members[index:index+width] for index in range(0, len(members), width)]


def commands(root,plan,ids=None,blockers=()):
    ids=ids or {}
    base=["sbatch","--parsable","--partition=cpuPartition","--nodes=1","--ntasks=1","--cpus-per-task=1",
          "--hint=nomultithread","--nice=1000","--chdir="+str(ROOT)]
    env="set -eu\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1\n"
    def wrap(arguments,array=False):
        argv=["srun","--ntasks=1","--cpus-per-task=1","--hint=nomultithread","--cpu-bind=threads",sys.executable,
              str(Path(__file__).resolve()),"--study-dir",str(root),*arguments]
        return env+"exec "+shlex.join(argv)+(' "${SLURM_ARRAY_TASK_ID}"' if array else "")
    wait=["--dependency=afterany:"+":".join(blockers)] if blockers else []
    result=[("freeze",base+["--nodelist=case-hpc","--mem=8G","--time=04:00:00","--job-name=j4_freeze_predictors",
        f"--output={root}/logs/freeze-%j.out",f"--error={root}/logs/freeze-%j.err",*wait,"--wrap",wrap(["run","--task","freeze_predictors"])])]
    for kind in ("describe","classify"):
        for node in common.NODES:
            members=array_groups(plan, kind, node)
            if not members:
                continue
            component=kind+"_"+node
            cap=29 if node=="case-hpc" else 31
            predecessors = [key for key, _ in result if key == "freeze" or key.startswith("describe_")]
            depends=wait if kind=="describe" else ["--dependency=afterok:"+":".join(ids.get(key,"{"+key+"}") for key in predecessors)]
            result.append((component,base+["--nodelist="+node,"--mem=8G","--time=28-00:00:00",
                f"--array=0-{len(members)-1}%{min(cap,len(members))}","--job-name=j4_"+component,
                f"--output={root}/logs/{component}-%A_%a.out",f"--error={root}/logs/{component}-%A_%a.err",*depends,
                "--wrap",wrap(["run","--kind",kind,"--node",node,"--index"],array=True)]))
    result.append(("collect",base+["--nodelist=case-hpc","--mem=16G","--time=04:00:00","--job-name=j4_collect",
        "--dependency=afterok:"+":".join(ids.get(key,"{"+key+"}") for key,_ in result),
        f"--output={root}/logs/collect-%j.out",f"--error={root}/logs/collect-%j.err","--wrap",wrap(["collect"])]))
    return result


def active_descriptor_jobs():
    result=subprocess.run(["squeue","--noheader","--user",os.environ.get("USER", ""),"--format=%i|%j|%T|%r"],
                          check=True,capture_output=True,text=True,timeout=30)
    blockers=set()
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields=line.strip().split("|",3)
        if len(fields)!=4:
            raise ValueError("Unexpected squeue response; cannot verify concurrent work")
        job_id,name,state,reason=fields
        if name.startswith("j3_codes_") and reason!="DependencyNeverSatisfied":
            match=re.match(r"^(\d+)",job_id)
            if match is None:
                raise ValueError("Unrecognized descriptor job identifier")
            blockers.add(match.group(1))
    return sorted(blockers)


def submit(root,*,dry_run=False,resume_submit=False):
    plan=load(root)
    if plan["smoke_test"]:
        raise ValueError("Smoke studies cannot be submitted as production")
    if dry_run:
        for component,argv in commands(root,plan):
            print(component+": "+shlex.join(argv))
        print("At submission, still-live descriptor jobs become afterany resource dependencies.")
        return
    marker,ledger=root/"submission_in_progress.json",root/"jobs.tsv"
    if marker.exists():
        raise RuntimeError("Uncertain submission marker exists; reconcile with Slurm before retrying")
    if ledger.exists() and not resume_submit:
        raise FileExistsError("Existing ledger preserved; use --resume-submit for a verified partial submission")
    with common.lock_file(root/"SUBMIT_LOCK"):
        snapshot=root/"submission_resources.json"
        if snapshot.exists():
            blockers=common.read_json(snapshot)["descriptor_job_dependencies"]
        else:
            blockers=active_descriptor_jobs()
            common.atomic_json(snapshot,dict(descriptor_job_dependencies=blockers,created_utc=common.now()))
        for node in common.NODES:
            for memory in (("8G","16G") if node=="case-hpc" else ("8G",)):
                subprocess.run(["sbatch","--test-only","--partition=cpuPartition","--nodelist="+node,
                    "--cpus-per-task=1","--hint=nomultithread","--mem="+memory,"--time=00:01:00","--wrap","true"],
                    check=True,capture_output=True,text=True,timeout=30)
        ids={}
        if ledger.exists():
            with ledger.open(encoding="utf-8",newline="") as handle:
                for row in csv.DictReader(handle,delimiter="\t"):
                    if row["study_fingerprint"]!=plan["fingerprint"] or not row["job_id"].isdigit() or row["component"] in ids:
                        raise ValueError("Submission ledger mismatch")
                    ids[row["component"]]=row["job_id"]
        with ledger.open("a",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=["submitted_utc","component","job_id","study_fingerprint"],delimiter="\t")
            if not ids:
                writer.writeheader()
            for component,_ in commands(root,plan):
                if component in ids:
                    continue
                argv=dict(commands(root,plan,ids,blockers))[component]
                common.atomic_json(marker,dict(component=component,command=argv,created_utc=common.now()))
                result=subprocess.run(argv,check=True,capture_output=True,text=True,timeout=60)
                job_id=result.stdout.strip().split(";",1)[0]
                if not job_id.isdigit():
                    raise RuntimeError("Uncertain sbatch response; submission marker preserved")
                writer.writerow(dict(submitted_utc=common.now(),component=component,job_id=job_id,study_fingerprint=plan["fingerprint"]))
                handle.flush()
                os.fsync(handle.fileno())
                ids[component]=job_id
                marker.unlink()
                print(f"Submitted leakage {component}: {job_id}",flush=True)


def mcc_comparisons(table):
    results=[]
    groups=[("pooled","all",table),*(("dataset",str(key),part) for key,part in table.groupby("dataset")),
            *(("classifier",str(key),part) for key,part in table.groupby("classifier"))]
    for scope,label,part in groups:
        for reference in ("mcc_archived","mcc_full_replay"):
            a,b=part[reference].to_numpy(),part.mcc_train_only.to_numpy()
            nonconstant=len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0
            results.append(dict(scope=scope,label=label,reference=reference,rows=len(part),
                Pearson=float(pearsonr(a,b).statistic) if nonconstant else np.nan,
                Spearman=float(spearmanr(a,b).statistic) if nonconstant else np.nan,
                mean_absolute_change=float(np.mean(np.abs(a-b))),mean_change=float(np.mean(b-a)),
                share_sign_changed=float(np.mean(np.sign(a)!=np.sign(b))),
                share_positive_status_changed=float(np.mean((a>0)!=(b>0)))))
    return pd.DataFrame(results)


def frozen_predictions(root,plan,selected,mcc,metadata,nodes):
    directory=root/"tasks/freeze_predictors"
    with (directory/"frozen_rf.pkl").open("rb") as handle:
        rf=pickle.load(handle)
    reference=common.read_json(directory/"frozen.json")
    meta=metadata.pivot(index=["dataset","seed","size"],columns="feature",values="train_only")
    new=selected.merge(meta.reset_index(),left_on=["Dataset","Seed","Sample Size"],right_on=["dataset","seed","size"],
                       validate="many_to_one",suffixes=("","_clean"),how="left",sort=False)
    features=list(common.hroch.FEATURE_NAMES)
    original=new[features].to_numpy(dtype=float)
    clean=original.copy()
    for index,name in enumerate(DATASET_FEATURES):
        clean[:,index]=new[name+"_clean"].to_numpy(dtype=float)
    real=clean.copy()
    actual=nodes.loc[nodes.arm.eq("train_only")].set_index("row_id").measured_log_proc_units
    for index,row_id in enumerate(new.row_id):
        if row_id in actual.index:
            real[index,12]=actual.loc[row_id]
    sources=dict(archived_full=original,train_only=clean,train_only_real_nodes=real)
    predicted=[]
    mcc_index=mcc.set_index("row_id")
    for source,X in sources.items():
        valid=np.isfinite(X).all(axis=1)
        for method,predict in (("HROCH",lambda X:common.hroch.predict(X,plan["hroch_coefficients"])),
                               ("DEAP",lambda X:common.extended.predict(X,plan["deap_coefficients"])),
                               ("RandomForestRegressor",rf.predict)):
            raw=np.full(len(new),np.nan)
            if valid.any():
                values=np.asarray(predict(X[valid]),dtype=float)
                if values.shape!=(int(valid.sum()),):
                    raise ValueError("Frozen predictor shape mismatch")
                raw[valid]=values
            mask=valid & ~np.isfinite(raw)
            effective=raw.copy()
            effective[mask]=reference["training_mean"]
            table=new[["row_id","Dataset","Seed","Sample Size","Model","MCC"]].rename(columns={
                "Dataset":"dataset","Seed":"seed","Sample Size":"size","Model":"classifier","MCC":"y_true_archived"}).copy()
            table["y_true"]=mcc_index.loc[table.row_id,"mcc_train_only"].to_numpy()
            table["method"],table["descriptor_source"] = method,source
            table["historical_meta_split"]=np.where(table.row_id.isin(plan["meta_test_ids"]),"test",
                np.where(table.row_id.isin(plan["meta_train_ids"]),"train","previously_excluded_nonpositive"))
            table["split"]=table.historical_meta_split
            table["input_valid"],table["fallback_used"]=valid,mask
            table["y_pred_original_raw"],table["y_pred_raw"]=raw,effective
            table["y_pred"]=np.clip(effective,reference["lower"],reference["upper"])
            table["fallback_value"],table["clip_min"],table["clip_max"]=reference["training_mean"],reference["lower"],reference["upper"]
            table["prediction_status"]=np.select([~valid,mask],["unavailable_invalid_metafeatures","fallback_nonfinite_output"],default="finite")
            predicted.append(table)
    return pd.concat(predicted,ignore_index=True)


def frozen_metrics(frame):
    records=[]
    for keys,part in frame.groupby(["method","descriptor_source","historical_meta_split"],sort=True):
        for target in ("y_true_archived","y_true"):
            for prediction in ("y_pred_raw","y_pred"):
                for optimistic in (False,True):
                    subset=part.loc[part.input_valid & ~part.fallback_used] if optimistic else part
                    unavailable=int((~subset.input_valid).sum())
                    if unavailable or not len(subset):
                        values=dict(R2=np.nan,MAE=np.nan,sMAPE=np.nan,rows=len(subset))
                        status="incomplete_invalid_metafeatures" if unavailable else "empty_finite_subset"
                    else:
                        values,status=common.safe_metric_values(subset[target].to_numpy(),subset[prediction].to_numpy())
                    records.append(dict(method=keys[0],descriptor_source=keys[1],historical_meta_split=keys[2],
                        target=target,prediction=prediction,optimistic_finite_only=optimistic,
                        primary_heldout_meta_rows=keys[2]=="test" and not optimistic,requested_rows=len(part),
                        unavailable_inputs=int((~part.input_valid).sum()),fallback_rows=int(part.fallback_used.sum()),
                        metric_status=status,**values))
    return pd.DataFrame(records)


def collect(root):
    plan=load(root)
    destination=root/"results"
    sources={}
    for task in plan["tasks"]:
        verify_task(root,plan,task)
        sources[task["id"]]=common.file_sha256(root/"tasks"/task["id"]/"task.json")
    if destination.exists():
        old=common.read_json(destination/"completion.json")
        if not old["complete"] or old["study_fingerprint"]!=plan["fingerprint"] or old["source_tasks"]!=sources:
            raise ValueError("Existing leakage collection identity changed")
        for name,digest in old["outputs"].items():
            if common.file_sha256(destination/name)!=digest:
                raise ValueError("Collected leakage output changed")
        print("LEAKAGE_ALREADY_VERIFIED:",destination)
        return
    meta,mcc,nodes=[],[],[]
    units = {unit["id"]: unit for unit in plan["units"]}
    split_cache = {}
    for task in plan["tasks"]:
        directory=root/"tasks"/task["id"]
        if task["kind"]=="describe":
            table=pd.read_csv(directory/"metafeatures.csv",float_precision="round_trip")
            if len(table)!=len(DATASET_FEATURES) or set(table.feature)!=set(DATASET_FEATURES):
                raise ValueError("Incomplete dataset metafeatures")
            unit = units[task["unit"]]
            if not table.dataset.eq(unit["dataset"]).all() or not table.seed.eq(unit["seed"]).all() or not table["size"].eq(unit["fraction"]).all():
                raise ValueError("Dataset metafeature identity differs from its frozen unit")
            with np.load(directory/"arrays.npz", allow_pickle=False) as arrays:
                if set(arrays["train_raw_rows"]) & set(arrays["test_raw_rows"]):
                    raise ValueError("A raw row crosses base training/test")
                split_cache[task["unit"]] = (arrays["test_raw_rows"].copy(), arrays["y_test"].copy())
            meta.append(table)
        elif task["kind"]=="classify":
            table=pd.read_csv(directory/"preprocessing_mcc.csv",float_precision="round_trip")
            if len(table)!=1 or table.row_id.iloc[0]!=task["row_id"] or table.classifier.iloc[0]!=task["classifier"]:
                raise ValueError("Classifier summary identity changed")
            fit=common.read_json(directory/"fit.json")
            if fit["parent_task_json_sha256"]!=sources["describe_"+task["unit"]]:
                raise ValueError("Classifier parent preprocessing provenance changed")
            base_predictions = pd.read_csv(directory/"base_predictions.csv.gz")
            raw_ids, expected_y = split_cache[task["unit"]]
            if not np.array_equal(base_predictions.raw_row_id, raw_ids) or not np.array_equal(base_predictions.y_true, expected_y):
                raise ValueError("Saved base predictions differ from their held-out raw rows/targets")
            for prediction, column in (("y_pred_full_replay", "mcc_full_replay"), ("y_pred_train_only", "mcc_train_only")):
                observed = float(matthews_corrcoef(base_predictions.y_true, base_predictions[prediction]))
                if not np.isclose(observed, table[column].iloc[0], rtol=0, atol=1e-14):
                    raise ValueError("Saved classifier MCC does not match its saved predictions")
            mcc.append(table)
            nodes.append(pd.read_csv(directory/"tree_nodes.csv",float_precision="round_trip"))
    metadata=pd.concat(meta,ignore_index=True)
    scores=pd.concat(mcc,ignore_index=True)
    tree_counts=pd.concat(nodes,ignore_index=True)
    selected=selected_rows(plan)
    if scores.row_id.duplicated().any() or set(scores.row_id)!=set(selected.row_id):
        raise ValueError("Incomplete/duplicate predeclared classifier coverage")
    if not np.isfinite(scores[["mcc_archived","mcc_full_replay","mcc_train_only"]]).all().all():
        raise ValueError("Invalid classifier MCCs")
    indexed=selected.set_index("row_id").loc[scores.row_id]
    for column,source in (("dataset","Dataset"),("seed","Seed"),("size","Sample Size"),("classifier","Model"),("mcc_archived","MCC")):
        if not np.array_equal(scores[column].to_numpy(),indexed[source].to_numpy()):
            raise ValueError("Classifier identities/archived targets differ from the frozen source")
    expected_trees=set(selected.loc[selected.Model.isin(TREE_MODELS),"row_id"])
    for arm in ("full_replay","train_only"):
        rows=tree_counts.loc[tree_counts.arm.eq(arm)]
        if rows.row_id.duplicated().any() or set(rows.row_id)!=expected_trees or not rows.measured_nodes.gt(0).all():
            raise ValueError("Incomplete measured tree-node coverage")
    predictions=frozen_predictions(root,plan,selected,scores,metadata,tree_counts)
    metric_table=frozen_metrics(predictions)
    load(root)
    for task in plan["tasks"]:
        verify_task(root,plan,task)
        if common.file_sha256(root/"tasks"/task["id"]/"task.json")!=sources[task["id"]]:
            raise ValueError("A task changed during leakage collection")
    destination.mkdir()
    metadata.to_csv(destination/"metafeatures.csv",index=False)
    scores.to_csv(destination/"preprocessing_mcc.csv",index=False)
    mcc_comparisons(scores).to_csv(destination/"preprocessing_summary.csv",index=False)
    predictions.to_csv(destination/"frozen_predictors.csv",index=False)
    metric_table.to_csv(destination/"frozen_predictor_metrics.csv",index=False)
    tree_counts.to_csv(destination/"proc_units_measured.csv",index=False)
    (destination/"datasets.txt").write_text((root/"datasets.txt").read_text(encoding="utf-8"),encoding="utf-8")
    (destination/"protocol_notes.md").write_text("# Train-only leakage audit\n\n"+PROTOCOL+
        "\n\nFrozen RF is reconstructed once from the historical fixed recipe, then checkpointed before new classifier outcomes. "
        "Selected symbolic expressions/constants remain fixed. Old and new meta-features and MCCs are retained. "
        "Undefined train-only meta-features remain explicit unavailable inputs, never fabricated arithmetic failures. "
        "Nonfinite outputs from evaluable inputs use the approved historical meta-training mean; finite extremes remain. "
        "Primary frozen-predictor metrics use historical positive meta-test rows. Other cohorts are diagnostic. "
        "Finite-only metrics are secondary and optimistic. Train-only metadata also intentionally describes fewer rows. "
        "HGB native node arrays are labelled separately from public tree_.node_count.\n",encoding="utf-8")
    common.atomic_json(destination/"completion.json",dict(complete=True,smoke_test=plan["smoke_test"],study_fingerprint=plan["fingerprint"],
        source_tasks=sources,undefined_metadata_values=int((~metadata.train_only_finite).sum()),
        outputs={p.name:common.file_sha256(p) for p in destination.iterdir() if p.is_file()}))
    print("LEAKAGE_RESULTS_COMPLETE:",destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-dir",type=Path,default=DEFAULT_ROOT)
    sub=parser.add_subparsers(dest="command",required=True)
    prep=sub.add_parser("prepare")
    prep.add_argument("--datasets-dir",type=Path,default=ROOT/"src/datasets")
    prep.add_argument("--smoke",action="store_true")
    submitting=sub.add_parser("submit")
    submitting.add_argument("--dry-run",action="store_true")
    submitting.add_argument("--resume-submit",action="store_true")
    worker=sub.add_parser("run")
    worker.add_argument("--task")
    worker.add_argument("--kind",choices=("describe","classify"))
    worker.add_argument("--node",choices=common.NODES)
    worker.add_argument("--index",type=int)
    worker.add_argument("--resume",action="store_true")
    sub.add_parser("collect")
    sub.add_parser("status")
    args=parser.parse_args()
    root=args.study_dir.resolve()
    if args.command=="prepare":
        prepare(root,datasets_dir=args.datasets_dir,smoke=args.smoke)
    elif args.command=="submit":
        submit(root,dry_run=args.dry_run,resume_submit=args.resume_submit)
    elif args.command=="run":
        if args.task:
            if args.kind is not None or args.node is not None or args.index is not None:
                parser.error("Choose a task ID or kind/node/index")
            task_id=args.task
            run(root,task_id,resume=args.resume)
        else:
            members=array_groups(load(root), args.kind, args.node)
            if args.index is None or not 0<=args.index<len(members):
                parser.error("Choose a valid kind/node/index")
            for task in members[args.index]:
                run(root,task["id"],resume=args.resume)
    elif args.command=="collect":
        collect(root)
    else:
        plan=load(root)
        counts=dict(complete=0,failed=0,started_unconfirmed=0,not_started=0)
        for task in plan["tasks"]:
            directory=root/"tasks"/task["id"]
            state="complete" if (directory/"DONE").exists() else "failed" if (directory/"FAILED").exists() else "started_unconfirmed" if (directory/"task.json").exists() else "not_started"
            if state=="complete":
                verify_task(root,plan,task)
            counts[state]+=1
        print("LEAKAGE_STUDY_STATUS",counts,"total",len(plan["tasks"]))
        print("File markers do not verify live Slurm state. Completed audits may contain explicitly undefined metadata.")


if __name__=="__main__":
    main()
