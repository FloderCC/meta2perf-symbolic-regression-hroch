"""Job-5 optional grouped, validation-selected error/complexity experiment.

Use check-inputs, submit and status from the project root. Submission stages a
real native smoke gate, two arrays and a collector; it never changes old jobs.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
PRIVATE_BACKEND = ROOT / ".pareto-dependencies"
if PRIVATE_BACKEND.is_dir():
    sys.path.insert(0, str(PRIVATE_BACKEND))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.equations.hroch import FEATURE_NAMES
from src.experiments.all_mcc import evaluate_rowwise_lodo as common
from src.experiments.grouped_cv.protocol import make_split
from src.experiments.pareto_front.operon_backend import Backend, VERSION, finite_mse, settings
from src.utils.artifact_integrity import atomic_json, content_fingerprint, file_sha256, package_versions
from src.utils.pipeline_integrity import read_meta_dataset
from src.utils.slurm_resources import physical_cpu_selection
from tools.evaluate_job2_fallback import apply_fallback, summaries

MODULE = "src.experiments.pareto_front.evaluate_error_complexity"
DEFAULT_ROOT = ROOT / "src/outputs/pareto/operon_revision"
DATA = ROOT / "src/outputs/metadataset/archived/meta_dataset.csv"
FOLDS = ROOT / "src/outputs/folds/folds.csv"
CAPS = (8, 16, 32, 64, 128)
SEEDS = (42, 43, 44)
NODES = ("case-hpc", "tars-hpc")
CODE_FILES = tuple(dict.fromkeys((*common.CODE_FILES,
    "src/experiments/pareto_front/__init__.py",
    "src/experiments/pareto_front/operon_backend.py",
    "src/experiments/pareto_front/evaluate_error_complexity.py",
    "src/experiments/grouped_cv/protocol.py", "src/experiments/grouped_cv/collect.py",
    "src/experiments/grouped_cv/worker.py", "requirements-pareto.txt")))
VERSIONS = ("numpy", "pandas", "scipy", "scikit-learn", "threadpoolctl", "matplotlib", "pyoperon")
NOTE = (
    "Additional exploratory multiobjective search after reviewing Job-2 results; "
    "the present settings and complexity budgets are frozen before new searches. "
    "The existing outer datasets are reused, not a newly collected independent test. "
    "No outer-test values enter discovery, validation selection or coefficient refitting. "
    "Both populations and all seeds/budgets are retained irrespective of performance. "
    "Training-mean replacement of nonfinite outputs was approved after Job-2 failures "
    "and fixed prospectively for this experiment. Finite extremes remain unchanged; "
    "raw and training-range-clipped metrics are separate. Complete-coverage metrics "
    "are primary; finite-only metrics are secondary and optimistic."
)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def backend_identity():
    if metadata.version("pyoperon") != VERSION:
        raise ValueError(f"This adapter requires pyoperon=={VERSION}")
    distribution = metadata.distribution("pyoperon")
    files = {str(f): file_sha256(Path(distribution.locate_file(f)))
             for f in distribution.files or ()
             if str(f).endswith((".py", ".pyd", "/METADATA")) or ".so" in str(f)}
    if not files:
        raise ValueError("Cannot fingerprint the installed Operon package")
    return dict(version=VERSION, files=files)


def tasks():
    result = []
    for population in ("positive", "all"):
        for fold in range(5):
            for seed in SEEDS:
                result.append(dict(id=f"{population}_f{fold}_s{seed}",
                                   population=population, fold=fold, seed=seed,
                                   node=NODES[len(result) % 2]))
    return result


def prepare(root):
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("Existing Pareto artifacts are preserved; use a fresh --study-dir")
    frame = read_meta_dataset(DATA)
    mapping = pd.read_csv(FOLDS)
    assignments = []
    for population in ("positive", "all"):
        for fold in range(5):
            split = make_split(frame, mapping, population=population, fold=fold)
            assignments.append(split.assignment.assign(population=population, outer_fold=fold))
    if not np.isfinite(frame[[*FEATURE_NAMES, "MCC"]].to_numpy(dtype=float)).all():
        raise ValueError("The experiment requires finite inputs and targets")
    plan = dict(created_utc=now(), protocol=NOTE, complexity_budgets=list(CAPS),
                input_transform="Original 19 inputs; no added scaling or encoding",
                inner_seed=42, descriptor="original", seeds=list(SEEDS),
                selection="Minimum finite raw inner-validation MSE under each native-node cap; ties: nodes, candidate ID",
                coefficient_refit="scipy.least_squares, outer training only, max_nfev=100, accept finite MSE improvement only",
                search_settings={str(seed): settings(seed) for seed in SEEDS},
                smoke_settings=settings(42, smoke=True),
                smoke_task=dict(id="smoke", population="all", fold=0, seed=42, node="case-hpc"),
                tasks=tasks(), resources=dict(cpus_per_task=1, memory_gib=8,
                    per_node_array_concurrency=15, search_seconds=21600, allocation_hours=8),
                source_sha256={str(p.relative_to(ROOT).as_posix()): file_sha256(p) for p in (DATA, FOLDS)},
                code_sha256={name: file_sha256(ROOT/name) for name in CODE_FILES},
                versions=package_versions(VERSIONS), backend=backend_identity(),
                python=sys.version, platform=sys.platform)
    plan["fingerprint"] = content_fingerprint(plan)
    root.mkdir(parents=True)
    for name in ("logs", "scripts", "tasks"):
        (root/name).mkdir()
    pd.concat(assignments, ignore_index=True).to_csv(root/"split_assignments.csv", index=False)
    plan["split_assignments_sha256"] = file_sha256(root/"split_assignments.csv")
    plan.pop("fingerprint")
    plan["fingerprint"] = content_fingerprint(plan)
    atomic_json(root/"study.json", plan)
    print("PARETO_PREPARED:", root, "production searches=30; smoke gate=1")
    return plan


def load(root):
    plan = read_json(root/"study.json")
    expected = plan.pop("fingerprint")
    if content_fingerprint(plan) != expected:
        raise ValueError("Frozen Pareto configuration changed")
    plan["fingerprint"] = expected
    for name, digest in {**plan["source_sha256"], **plan["code_sha256"]}.items():
        if file_sha256(ROOT/name) != digest:
            raise ValueError("Frozen Pareto source changed: "+name)
    if file_sha256(root/"split_assignments.csv") != plan["split_assignments_sha256"]:
        raise ValueError("Frozen split assignments changed")
    if package_versions(VERSIONS) != plan["versions"] or backend_identity() != plan["backend"]:
        raise ValueError("Pareto numerical environment changed")
    if sys.version != plan["python"] or sys.platform != plan["platform"]:
        raise ValueError("Pareto Python interpreter changed")
    return plan


def verify_outputs(directory, record):
    for name, digest in record["outputs"].items():
        if file_sha256(directory/name) != digest:
            raise ValueError("Changed artifact: "+str(directory/name))


def verify_task(root, plan, task):
    p = root/"tasks"/task["id"]
    record = read_json(p/"task.json")
    if not (p/"DONE").exists() or record.get("status") != "complete" or (p/"FAILED").exists():
        raise ValueError("Incomplete Pareto task: "+task["id"])
    if record["study_fingerprint"] != plan["fingerprint"] or record["task"] != task:
        raise ValueError("Pareto task identity changed")
    verify_outputs(p, record)
    return record


def select_budgets(scores, budgets):
    """This function receives no outer-test predictions or targets."""
    valid = scores.loc[scores.valid & scores.validation_mse.notna()].copy()
    result = {}
    for cap in budgets:
        eligible = valid.loc[valid.nodes.le(cap)].sort_values(
            ["validation_mse", "nodes", "candidate_id"], kind="stable")
        if eligible.empty:
            raise ValueError(f"No finite validation candidate under cap {cap}")
        result[int(cap)] = str(eligible.iloc[0].candidate_id)
    return result


def validation_front(scores):
    valid = scores.loc[scores.valid & scores.validation_mse.notna()]
    result = set()
    best = np.inf
    for _, row in valid.sort_values(["nodes", "validation_mse", "candidate_id"]).iterrows():
        if row.validation_mse < best:
            result.add(row.candidate_id)
            best = row.validation_mse
    return result


@contextmanager
def task_lock(path):
    handle = path.open("x", encoding="utf-8")
    try:
        handle.write(str(os.getpid()))
        handle.close()
        yield
    finally:
        handle.close()
        path.unlink()


def checkpoint_pickle(directory, name, value):
    temp = directory/(name+".tmp")
    with temp.open("wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(directory/name)


def worker(root, task, *, resume=False):
    plan = load(root)
    smoke = task["id"] == "smoke"
    if not smoke:
        verify_task(root, plan, plan["smoke_task"])
    directory = root/"tasks"/task["id"]
    if (directory/"DONE").exists():
        verify_task(root, plan, task)
        print("PARETO_ALREADY_COMPLETE:", task["id"])
        return
    if directory.exists() and any(directory.iterdir()) and not resume:
        raise FileExistsError("Partial task preserved; inspect it before using worker --resume")
    directory.mkdir(exist_ok=True)
    with task_lock(directory/"LOCK"), threadpool_limits(limits=1):
        attempts = directory/"attempts"
        attempts.mkdir(exist_ok=True)
        attempt = attempts/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")+".json")
        atomic_json(attempt, dict(started_utc=now(), resume=resume))
        try:
            cpus, hardware = physical_cpu_selection(1)
            os.sched_setaffinity(0, cpus)
            record = dict(task=task, study_fingerprint=plan["fingerprint"],
                          status="started", started_utc=now(), hardware=hardware, smoke_test=smoke)
            atomic_json(directory/"task.json", record)
            backend = Backend()
            if smoke:
                atomic_json(directory/"backend_self_check.json", backend.self_check())
            split = make_split(read_meta_dataset(DATA), pd.read_csv(FOLDS),
                               population=task["population"], fold=task["fold"])
            training = split.partition("inner_train")
            validation = split.partition("inner_validation")
            outer_train = split.rows.loc[split.rows.split.ne("outer_test")]
            X = training[list(FEATURE_NAMES)].to_numpy(dtype=float)
            y = training.MCC.to_numpy(dtype=float)
            Xv = validation[list(FEATURE_NAMES)].to_numpy(dtype=float)
            yv = validation.MCC.to_numpy(dtype=float)
            search_manifest = directory/"search_completion.json"
            if search_manifest.exists():
                cached = read_json(search_manifest)
                if cached["study_fingerprint"] != plan["fingerprint"]:
                    raise ValueError("Search checkpoint identity changed")
                verify_outputs(directory, cached)
                # Only checkpoints created by this trusted local workflow are loaded.
                with (directory/"search.pkl").open("rb") as stream:
                    trees, variables = pickle.load(stream)
                scores = pd.read_csv(directory/"candidate_scores.csv", dtype={"candidate_id": str})
            else:
                config = plan["smoke_settings"] if smoke else plan["search_settings"][str(task["seed"])]
                candidates, variables, stats = backend.search(X, y, config)
                candidates.append(backend.constant(y.mean()))
                trees, entries = {}, []
                for tree in candidates:
                    equation = backend.equation(tree, variables)
                    identity = hashlib.sha256(equation.encode("utf-8")).hexdigest()[:20]
                    if identity in trees:
                        continue
                    trees[identity] = tree
                    train_mse = finite_mse(y, backend.evaluate(tree, X))
                    val_mse = finite_mse(yv, backend.evaluate(tree, Xv))
                    entries.append(dict(candidate_id=identity, nodes=len(tree.Nodes),
                        coefficient_count=len(tree.GetCoefficients()), equation=equation,
                        training_mse=train_mse, validation_mse=val_mse,
                        valid=train_mse is not None and val_mse is not None,
                        split="inner_validation"))
                scores = pd.DataFrame(entries)
                front = validation_front(scores)
                scores["validation_nondominated"] = scores.candidate_id.isin(front)
                scores.to_csv(directory/"candidate_scores.csv", index=False)
                checkpoint_pickle(directory, "search.pkl", (trees, variables))
                atomic_json(search_manifest, dict(study_fingerprint=plan["fingerprint"],
                    finished_utc=now(), statistics=stats,
                    outputs={name: file_sha256(directory/name) for name in ("search.pkl", "candidate_scores.csv")}))
            selection = select_budgets(scores, plan["complexity_budgets"])
            selected = dict(study_fingerprint=plan["fingerprint"], task=task,
                candidate_scores_sha256=file_sha256(directory/"candidate_scores.csv"),
                selected_by_cap={str(k): v for k, v in selection.items()},
                decision_uses="Inner-validation raw MSE only; no outer-test values")
            decision_path = directory/"selected_before_test.json"
            if decision_path.exists() and read_json(decision_path) != selected:
                raise ValueError("Recorded pre-test selection changed")
            atomic_json(decision_path, selected)
            fits_path = directory/"fitted_completion.json"
            if fits_path.exists():
                fitted_record = read_json(fits_path)
                if fitted_record["selection_sha256"] != file_sha256(decision_path):
                    raise ValueError("Fitted checkpoint selection changed")
                verify_outputs(directory, fitted_record)
                with (directory/"fitted_models.pkl").open("rb") as stream:
                    fitted = pickle.load(stream)
                fitted_info = read_json(directory/"fitted_models.json")
            else:
                Xo = outer_train[list(FEATURE_NAMES)].to_numpy(dtype=float)
                yo = outer_train.MCC.to_numpy(dtype=float)
                fitted, fitted_info = {}, {}
                for identity in sorted(set(selection.values())):
                    tree, info = backend.refit(trees[identity], Xo, yo, max_nfev=3 if smoke else 100)
                    if len(tree.Nodes) != len(trees[identity].Nodes):
                        raise ValueError("Coefficient refitting changed selected complexity")
                    fitted[identity] = tree
                    fitted_info[identity] = dict(**info, nodes=len(tree.Nodes),
                        equation=backend.equation(tree, variables),
                        coefficients=np.asarray(tree.GetCoefficients(), dtype=float).tolist(),
                        variable_names={str(k): str(v) for k, v in variables.items()},
                        feature_order=list(FEATURE_NAMES))
                checkpoint_pickle(directory, "fitted_models.pkl", fitted)
                atomic_json(directory/"fitted_models.json", fitted_info)
                atomic_json(fits_path, dict(study_fingerprint=plan["fingerprint"],
                    selection_sha256=file_sha256(decision_path), fitted_utc=now(),
                    outputs={name: file_sha256(directory/name) for name in ("fitted_models.pkl", "fitted_models.json")}))
            # Selection and coefficient fitting have been checkpointed before test evaluation.
            test = split.partition("outer_test")
            Xt = test[list(FEATURE_NAMES)].to_numpy(dtype=float)
            yo = outer_train.MCC.to_numpy(dtype=float)
            frames = []
            for cap, identity in selection.items():
                raw = backend.evaluate(fitted[identity], Xt)
                part = apply_fallback(test, raw, fallback=float(yo.mean()), lower=float(yo.min()),
                    upper=float(yo.max()), task={**task, "descriptor": "original"},
                    method=f"PyOperon_cap{cap:03d}")
                part["search_seed"], part["complexity_budget"] = task["seed"], cap
                part["candidate_id"], part["nodes"] = identity, fitted_info[identity]["nodes"]
                part["coefficient_count"] = fitted_info[identity]["coefficient_count"]
                frames.append(part)
            pd.concat(frames, ignore_index=True).to_csv(directory/"oof_predictions.csv", index=False)
            load(root)
            record.update(status="complete", finished_utc=now(),
                outputs={f.name: file_sha256(f) for f in directory.iterdir()
                         if f.is_file() and f.name not in {"task.json", "LOCK", "DONE", "FAILED"}})
            atomic_json(directory/"task.json", record)
            (directory/"FAILED").unlink(missing_ok=True)
            (directory/"DONE").write_text(record["finished_utc"]+"\n", encoding="utf-8")
            atomic_json(attempt, dict(finished_utc=now(), status="complete", resume=resume))
            print("PARETO_TASK_COMPLETE:", task["id"], flush=True)
        except BaseException:
            (directory/"FAILED").write_text(traceback.format_exc(), encoding="utf-8")
            atomic_json(attempt, dict(finished_utc=now(), status="failed", resume=resume))
            raise


def collect(root):
    plan = load(root)
    verify_task(root, plan, plan["smoke_task"])
    sources, tables = {}, []
    for task in plan["tasks"]:
        verify_task(root, plan, task)
        p = root/"tasks"/task["id"]
        sources[task["id"]] = file_sha256(p/"task.json")
        tables.append(pd.read_csv(p/"oof_predictions.csv", float_precision="round_trip"))
    destination = root/"results"
    if destination.exists():
        completion = read_json(destination/"completion.json")
        if not completion.get("complete") or completion["source_tasks"] != sources:
            raise ValueError("Existing collection identity changed")
        verify_outputs(destination, completion)
        print("PARETO_COLLECTION_ALREADY_COMPLETE")
        return
    frame = pd.concat(tables, ignore_index=True)
    data = read_meta_dataset(DATA)
    metric_tables = {}
    for (population, seed), part in frame.groupby(["population", "search_seed"]):
        expected = set(data.index[data.MCC.gt(0)] if population == "positive" else data.index)
        for cap, subset in part.groupby("complexity_budget"):
            if subset.row_id.duplicated().any() or set(subset.row_id) != expected:
                raise ValueError("Incomplete or duplicate OOF coverage")
        if set(part.complexity_budget.unique()) != set(plan["complexity_budgets"]):
            raise ValueError("A declared complexity budget is missing")
        for name, table in summaries(part).items():
            table["search_seed"] = int(seed)
            metric_tables.setdefault(name, []).append(table)
    load(root)
    destination.mkdir()
    frame.to_csv(destination/"oof_predictions.csv", index=False)
    for name, pieces in metric_tables.items():
        pd.concat(pieces, ignore_index=True).to_csv(destination/name, index=False)
    primary = pd.read_csv(destination/"metrics_primary_fallback.csv")
    curve = primary.loc[primary.scope.eq("pooled")].copy()
    curve["complexity_budget"] = curve.method.str.extract(r"cap(\d+)", expand=False).astype(int)
    sizes = frame.groupby(["population", "search_seed", "method", "outer_fold"]).nodes.first().reset_index()
    sizes = sizes.groupby(["population", "search_seed", "method"]).nodes.agg(
        mean_selected_nodes="mean", min_selected_nodes="min", max_selected_nodes="max").reset_index()
    curve = curve.merge(sizes, on=["population", "search_seed", "method"], validate="many_to_one")
    curve.to_csv(destination/"error_complexity.csv", index=False)
    candidates = []
    models = []
    for task in plan["tasks"]:
        p = root/"tasks"/task["id"]
        table = pd.read_csv(p/"candidate_scores.csv")
        for key in ("population", "fold", "seed"):
            table[key] = task[key]
        candidates.append(table)
        models.append(dict(task=task, selection=read_json(p/"selected_before_test.json"),
                           fitted=read_json(p/"fitted_models.json")))
    pd.concat(candidates, ignore_index=True).to_csv(destination/"validation_candidates.csv", index=False)
    atomic_json(destination/"selected_models.json", dict(models=models))
    plot_curve(curve, destination)
    (destination/"protocol_notes.md").write_text(
        "# Optional error/complexity experiment\n\n"+NOTE+"\n\n"
        "Thirty six-hour, one-thread search limits; search may stop earlier at its generation/evaluation limit. "
        "Not an equal-budget algorithm benchmark against 72-hour HROCH or 5,000-generation DEAP. "
        "Native weighted-tree nodes are reported with coefficient counts; they are not identically counted "
        "to other libraries' expression ASTs. Affine scale/intercept nodes are included in caps. "
        "The engine evolves up to 124 nodes, with up to four additional affine nodes. "
        "The constant inner-training mean is an explicitly included one-node candidate. "
        "Invalid/nonfinite-MSE candidates on training or validation are ineligible; test failures never select a replacement candidate. "
        "Failed coefficient refits retain their original selected coefficients. "
        "All five predeclared cap policies and all three search seeds are retained. "
        "Test curves are descriptive; no test Pareto filtering or winning-seed selection is performed. "
        "Time-limited searches need not be bitwise reproducible even with fixed seeds.\n", encoding="utf-8")
    load(root)
    for task in plan["tasks"]:
        if file_sha256(root/"tasks"/task["id"]/"task.json") != sources[task["id"]]:
            raise ValueError("Source task changed during collection")
    atomic_json(destination/"completion.json", dict(complete=True, smoke_test=False,
        study_fingerprint=plan["fingerprint"], source_tasks=sources,
        outputs={p.name: file_sha256(p) for p in destination.iterdir() if p.is_file()}))
    print("PARETO_COLLECTION_COMPLETE:", destination)


def plot_curve(curve, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, population in zip(axes, ("positive", "all")):
        data = curve.loc[curve.population.eq(population) & curve.prediction.eq("y_pred")]
        for seed, part in data.groupby("search_seed"):
            part = part.sort_values("complexity_budget")
            ax.plot(part.complexity_budget, part.MAE, marker="o", label=f"Search seed {seed}")
        ax.set(xlabel="Predeclared node budget", title=population)
        ax.set_xscale("log", base=2)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Pooled outer-test MAE (training-range clipped)")
    fig.suptitle("Validation-selected complexity policies; all search seeds retained")
    fig.tight_layout()
    for extension in ("png", "svg"):
        fig.savefig(destination/("error_complexity."+extension), dpi=180)
    plt.close(fig)


def submit(root):
    plan = load(root) if (root/"study.json").exists() else prepare(root)
    if (root/"submission.json").exists() or (root/"SUBMITTING").exists():
        raise FileExistsError("Submission already recorded or uncertain; inspect it before resubmitting")
    (root/"SUBMITTING").write_text(now(), encoding="utf-8")
    ledger = dict(study_fingerprint=plan["fingerprint"], jobs={})

    def enqueue(name, args, node, *, dependency=None, array=None, hours=8, memory=8):
        command = [sys.executable, "-u", "-m", MODULE, *args, "--study-dir", str(root)]
        script = root/"scripts"/(name+".sh")
        script.write_text("#!/bin/bash\nset -euo pipefail\ncd "+shlex.quote(str(ROOT))+"\n"
            +"export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n"
            +"exec "+shlex.join(command)+"\n", encoding="utf-8", newline="\n")
        cmd = ["sbatch", "--parsable", "--partition=cpuPartition", "--nodes=1", "--ntasks=1",
               "--cpus-per-task=1", "--hint=nomultithread", f"--mem={memory}G", f"--time={hours}:00:00",
               "--job-name=j5_pareto_"+name, "--nodelist="+node,
               "--output="+str(root/"logs"/(name+"_%A_%a.log"))]
        if dependency:
            cmd.append("--dependency=afterok:"+":".join(dependency))
        if array:
            cmd.append("--array="+array)
        cmd.append(str(script))
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        identity = result.stdout.strip().split(";", 1)[0]
        if not identity.isdigit():
            raise RuntimeError("Uncertain sbatch response; submission marker retained: "+result.stdout)
        ledger["jobs"][name] = identity
        atomic_json(root/"submission_progress.json", ledger)
        print("Submitted Pareto", name+":", identity, flush=True)
        return identity

    smoke = enqueue("smoke", ["worker", "--task-id", "smoke"], "case-hpc", hours=1)
    arrays = []
    for node in NODES:
        arrays.append(enqueue(node, ["worker", "--node", node, "--array-index-env"], node,
                              dependency=[smoke], array="0-14%15"))
    enqueue("collect", ["collect"], "case-hpc", dependency=arrays, hours=1, memory=16)
    atomic_json(root/"submission.json", ledger)
    (root/"SUBMITTING").unlink()
    print("Production arrays wait for the real native smoke gate; existing jobs are unchanged.")


def status(root):
    plan = load(root)
    counts = dict(complete=0, failed=0, started_unconfirmed=0, not_started=0)
    for task in plan["tasks"]:
        p = root/"tasks"/task["id"]
        state = "complete" if (p/"DONE").exists() else "failed" if (p/"FAILED").exists() else (
            "started_unconfirmed" if (p/"task.json").exists() else "not_started")
        if state == "complete":
            verify_task(root, plan, task)
        counts[state] += 1
    smoke = root/"tasks/smoke"
    print("PARETO_STATUS", counts, "total=30")
    print("Smoke gate:", "complete" if (smoke/"DONE").exists() else "failed" if (smoke/"FAILED").exists() else "pending_or_started")
    print("File markers do not prove live Slurm state; inspect queue/logs when needed.")
    if (root/"results/completion.json").exists():
        complete = read_json(root/"results/completion.json")
        verify_outputs(root/"results", complete)
        print("Collector complete:", complete.get("complete"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check-inputs", "prepare", "submit", "worker", "collect", "status"))
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--task-id")
    parser.add_argument("--node", choices=NODES)
    parser.add_argument("--array-index-env", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.study_dir.resolve()
    if args.command == "check-inputs":
        for p in (DATA, FOLDS):
            if not p.is_file():
                raise FileNotFoundError(p)
            print("READY", p.relative_to(ROOT))
        make_split(read_meta_dataset(DATA), pd.read_csv(FOLDS), population="all", fold=0)
        if util.find_spec("pyoperon") is None:
            print("BACKEND_MISSING: install requirements-pareto.txt into .pareto-dependencies with --no-deps")
            return 1
        backend_identity()
        print("PARETO_INPUTS_READY: pyoperon", VERSION)
    elif args.command == "prepare":
        prepare(root)
    elif args.command == "submit":
        submit(root)
    elif args.command == "worker":
        plan = load(root)
        if args.array_index_env:
            if not args.node:
                parser.error("--array-index-env requires --node")
            group = [t for t in plan["tasks"] if t["node"] == args.node]
            task = group[int(os.environ["SLURM_ARRAY_TASK_ID"])]
        else:
            task = next((t for t in [plan["smoke_task"], *plan["tasks"]] if t["id"] == args.task_id), None)
            if task is None:
                parser.error("Unknown --task-id")
        worker(root, task, resume=args.resume)
    elif args.command == "collect":
        collect(root)
    else:
        status(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
