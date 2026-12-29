"""Day-1 timing of DEAP discovery on one fold's inner-training datasets."""
from __future__ import annotations

import os

# Set before NumPy or the symbolic engine is imported.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import ast
import importlib
import inspect
import json
import multiprocessing as mp
import socket
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from threadpoolctl import threadpool_limits

from src.experiments.grouped_cv.protocol import (
    DEFAULT_DATA, DEFAULT_FOLDS, GROUPED_INPUT_ENV, load_split, write_training_input,
)
from src.paths import SRC_DIR
from src.utils.artifact_integrity import atomic_json, code_fingerprint, file_sha256
from src.utils.slurm_resources import physical_cpu_selection

CODE_FILES = (
    "experiments/grouped_cv/protocol.py", "experiments/grouped_cv/time_fold.py",
    "utils/slurm_resources.py", "utils/gp_initialization.py", "utils/gp_operators.py",
    "experiments/genetic_programming/train_configuration_01.py",
    "experiments/genetic_programming/train_configuration_02.py",
    "experiments/genetic_programming/train_configuration_03.py",
)


def final_configuration(name: str) -> dict:
    """Read the manual configuration without importing a data-loading GP engine."""
    source = SRC_DIR / "experiments" / "genetic_programming" / f"train_configuration_{name}.py"
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "CONFIG" for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing CONFIG in {source}")


def initialize_worker(module_name, cpus, counter):
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    if cpus:
        os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    engine = importlib.import_module(module_name)
    # Keep the controller alive for the lifetime of the worker.
    engine._grouped_threadpool_controller = threadpool_limits(limits=1)


class GenerationTimer:
    """Record real generation intervals, including preceding logging/checkpoint overhead."""
    def __init__(self, output, **kwargs):
        self.output = output
        self.started = self.last = time.perf_counter()
        self.rows = []
        self.closed = False
        self.elapsed = None

    def update(self, amount=1):
        if amount != 1:
            raise ValueError("Expected one callback per generation")
        now = time.perf_counter()
        caller = inspect.currentframe().f_back
        sizes = [len(ind) for ind in caller.f_locals["population"]]
        self.rows.append({
            "generation": len(self.rows) + 1, "seconds": now - self.last,
            "population_mean_nodes": statistics.mean(sizes), "population_max_nodes": max(sizes),
        })
        self.last = now
        pd.DataFrame(self.rows).to_csv(self.output / "generation_times.csv", index=False)
        atomic_json(self.output / "progress.json", {
            "phase": "evolution", "generation": len(self.rows),
            "seconds_per_generation_recent": statistics.mean(row["seconds"] for row in self.rows[-20:]),
        })
        print(f"FOLD TIMING generation {len(self.rows)}: {self.rows[-1]['seconds']:.3f} s", flush=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        now = time.perf_counter()
        self.elapsed = now - self.started
        if self.rows:
            self.rows[-1]["seconds"] += now - self.last
            pd.DataFrame(self.rows).to_csv(self.output / "generation_times.csv", index=False)


def run(args):
    input_hashes = {"meta_dataset": file_sha256(args.data), "folds": file_sha256(args.folds)}
    split = load_split(args.data, args.folds, fold=args.fold, population=args.population, seed=42)
    configuration = final_configuration(args.configuration)
    print(json.dumps({**split.summary(), "configuration": args.configuration,
                      "population_size": configuration["pop_size"]}, indent=2), flush=True)
    if args.check_only:
        return
    if args.output_dir is None:
        raise ValueError("--output-dir is required unless --check-only is set")
    output = args.output_dir.resolve()
    # Refuse reuse, including legacy caches and unfinished runs. Each Slurm job gets a new directory.
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty timing directory: {output}")
    cpus, hardware = physical_cpu_selection(args.workers, smoke=args.smoke)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "purpose": "one-fold timing only; not a generalization experiment",
        "created_utc": datetime.now(timezone.utc).isoformat(), "hostname": socket.gethostname(),
        "status": "running", "smoke_test": args.smoke, "configuration": args.configuration,
        "original_configuration": configuration, "generations": args.generations,
        "warmup_generations": args.warmup, "hardware": hardware, "python": sys.version,
        "inputs": {"meta_dataset": str(args.data.resolve()), "folds": str(args.folds.resolve())},
        "input_hashes": input_hashes, "code_sha256": code_fingerprint(SRC_DIR, CODE_FILES),
        "split": split.summary(),
        "validation_policy": "No inner-validation or outer-test values enter the GP engine",
    }
    previous_input = os.environ.get(GROUPED_INPUT_ENV)
    try:
        split.assignment.to_csv(output / "split_assignment.csv", index=False)
        atomic_json(output / "run_config.json", manifest)
        atomic_json(output / "progress.json", {"phase": "import_and_initialization", "generation": 0})
        training_path = output / "training_input.npz"
        training_context = write_training_input(training_path, split, {
            "purpose": "grouped_fold_timing", "input_hashes": input_hashes,
            "code_sha256": manifest["code_sha256"], "split": split.summary(),
        }, smoke=args.smoke)
        os.environ[GROUPED_INPUT_ENV] = str(training_path)
        module_name = f"src.experiments.genetic_programming.train_configuration_{args.configuration}"
        if module_name in sys.modules:
            raise RuntimeError("Start a fresh Python process for each timing job")
        imported_at = time.perf_counter()
        engine = importlib.import_module(module_name)
        import_seconds = time.perf_counter() - imported_at
        config = engine.make_full_config(max_iterations_override=args.generations)
        if args.smoke:
            config.update(pop_size=12, tourn_size=3, ELITE_SIZE=2, hof_size=5)
        manifest["actual_configuration"] = config
        manifest["training_rows_used"] = training_context["training_rows"]
        manifest["training_context_fingerprint"] = training_context["fingerprint"]
        atomic_json(output / "run_config.json", manifest)
        engine.INDEPENDENT_RESULTS_DIR = output / "engine"
        engine.INDEPENDENT_CHECKPOINT_DIR = output / "checkpoints"
        engine.INDEPENDENT_LOG_DIR = output / "engine"
        engine.SEARCH_SUMMARY_PATH = output / "engine" / "summary.csv"
        engine.INITIAL_POP_CACHE_DIR = output / "initial_population"
        engine.CACHE_INITIAL_POPULATIONS = True
        engine.RESUME_FROM_CHECKPOINT = False
        engine.SAVE_CHECKPOINT_EVERY = 100
        engine.SAVE_HOF_CSV = False
        engine.SAVE_FINAL_POPULATION_CSV = False
        context = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        counter = context.Value("i", 0)
        def pool_factory():
            return context.Pool(processes=args.workers, initializer=initialize_worker,
                                initargs=(module_name, cpus, counter))
        engine.multiprocessing = SimpleNamespace(Pool=pool_factory)
        timers = []
        def timer_factory(**kwargs):
            timer = GenerationTimer(output, **kwargs)
            timers.append(timer)
            return timer
        engine.tqdm = timer_factory
        print("Search diagnostics labelled 'Test' by the legacy engine repeat INNER TRAINING values.", flush=True)
        started = time.perf_counter()
        with threadpool_limits(limits=1):
            result = engine.run_single_gp_config(config, f"fold_{args.fold}_timing")
        elapsed = time.perf_counter() - started
        timer = timers[0]
        if len(timer.rows) != args.generations or result["stop_reason"] != "max_iterations":
            raise RuntimeError("Timing did not complete all requested generations")
        if input_hashes != {"meta_dataset": file_sha256(args.data), "folds": file_sha256(args.folds)}:
            raise RuntimeError("Input files changed during the timing test")
        measured = [row["seconds"] for row in timer.rows[args.warmup:]]
        late_mean = statistics.mean(measured[-50:])
        initialization = timer.started - started
        summary = {
            "node": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID", ""),
            "outer_fold": args.fold, "population": args.population, "configuration": args.configuration,
            "population_size": config["pop_size"], "workers": args.workers,
            "training_rows": training_context["training_rows"], "generations": args.generations,
            "warmup_generations": args.warmup, "mean_seconds_per_generation": statistics.mean(measured),
            "median_seconds_per_generation": statistics.median(measured),
            "last_window_mean_seconds_per_generation": late_mean,
            "initialization_seconds": initialization, "engine_import_seconds": import_seconds,
            "total_wall_seconds": elapsed, "smoke_test": args.smoke,
            "projected_5000_hours_mean": (initialization + 5000 * statistics.mean(measured)) / 3600,
            "projected_5000_hours_last_window": (initialization + 5000 * late_mean) / 3600,
            "projected_2500_hours_last_window": (initialization + 2500 * late_mean) / 3600,
        }
        pd.DataFrame([summary]).to_csv(output / "timing_summary.csv", index=False)
        atomic_json(output / "run_config.json", {
            **manifest, "status": "complete", "summary": summary,
            "timing_limit": "Projections cover discovery only, not selection or refitting. Tree growth and serial variation can increase later runtime. This one configuration and fold cannot bound all 30 DEAP runs.",
            "reuse_policy": "Do not reuse timing expressions, populations or checkpoints in production searches.",
        })
        atomic_json(output / "progress.json", {"phase": "complete", "generation": args.generations})
        # Last write only after successful evolution, input verification and result recording.
        (output / "DONE").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException:
        (output / "FAILED").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
        raise
    finally:
        if previous_input is None:
            os.environ.pop(GROUPED_INPUT_ENV, None)
        else:
            os.environ[GROUPED_INPUT_ENV] = previous_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--population", choices=("positive", "all"), default="all")
    parser.add_argument("--configuration", choices=("01", "02", "03"), default="02")
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--workers", type=int, default=63)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-only", action="store_true", help="Validate the split without training or writing files")
    parser.add_argument("--smoke", action="store_true", help="Tiny functional test; never a reportable timing")
    args = parser.parse_args()
    if args.workers < 1 or args.generations < 1 or not 0 <= args.warmup < args.generations:
        parser.error("Require workers>=1 and 0<=warmup<generations")
    if not args.check_only and not args.smoke and args.generations < 100:
        parser.error("Use at least 100 generations for the timing test")
    run(args)


if __name__ == "__main__":
    mp.freeze_support()
    main()
