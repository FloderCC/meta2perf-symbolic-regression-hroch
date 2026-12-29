"""Time the actual final DEAP engine on one Slurm node, with bounded workers."""
from __future__ import annotations

import argparse
import importlib
import json
import math
import multiprocessing as mp
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

# Set before importing NumPy, sklearn, the GP engine or OBLESA.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["META2PERF_INPUT_SOURCE"] = "archived"

from src.day_0.code.prepare_day0 import ROOT, sha256, write_csv, write_json


def physical_cpu_selection(workers: int, *, smoke: bool = False) -> tuple[list[int], dict]:
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    groups = {}
    total_groups = set()
    for cpu_path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
        try:
            cpu = int(cpu_path.name[3:])
            topology = cpu_path / "topology"
            key = (int((topology / "physical_package_id").read_text()),
                   int((topology / "core_id").read_text()))
            total_groups.add(key)
            if cpu in allowed:
                groups.setdefault(key, []).append(cpu)
        except (OSError, ValueError):
            continue
    representatives = sorted(min(values) for values in groups.values())
    if not smoke:
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Run the real benchmark inside Slurm, not on the login node")
        if not representatives:
            raise RuntimeError("Cannot verify the physical-core topology from Linux sysfs")
        if workers > len(representatives):
            raise RuntimeError(f"Requested {workers} workers but only {len(representatives)} physical cores are allocated")
        if workers > len(total_groups) - 1:
            raise RuntimeError("At least one physical core must remain unused")
        allocated = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
        if allocated < workers:
            raise RuntimeError(f"Slurm allocated {allocated} CPUs for {workers} workers")
    selected = representatives[:workers] if representatives else allowed[:workers]
    return selected, {"os_logical_cpus": os.cpu_count(), "affinity_logical_cpu_ids": allowed,
                      "node_physical_cores": len(total_groups) or None,
                      "allocated_physical_cores": len(representatives) or None,
                      "selected_cpu_ids": selected, "worker_count": workers,
                      "one_worker_per_physical_core": bool(representatives),
                      "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
                      "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                      "slurm_node_name": os.environ.get("SLURMD_NODENAME", os.environ.get("SLURM_JOB_NODELIST")),
                      "slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST")}


def initialize_worker(module_name, x_train, y_train, cpus, counter):
    with counter.get_lock():
        index = counter.value
        counter.value += 1
    if cpus:
        os.sched_setaffinity(0, {cpus[index % len(cpus)]})
    engine = importlib.import_module(module_name)
    engine.X_TRAIN, engine.Y_TRAIN = x_train, y_train
    from threadpoolctl import threadpool_limits
    # Keep the controller alive for this worker's complete lifetime.
    engine._day0_threadpool_controller = threadpool_limits(limits=1)


class GenerationTimer:
    """Instrument the engine's progress callbacks without changing evolution."""
    def __init__(self, engine, output: Path, **kwargs):
        self.engine, self.output = engine, output
        self.started = self.last = time.perf_counter()
        self.rows = []
        self.closed = False
        self.elapsed = None

    def update(self, amount=1):
        now = time.perf_counter()
        if amount != 1:
            raise ValueError("Expected one callback per generation")
        # The callback occurs before that generation's logging/checkpoint.
        # Those costs enter the next interval; close() includes the final tail.
        # The total and mean therefore include all generation-loop overhead.
        import inspect
        caller = inspect.currentframe().f_back
        population = caller.f_locals.get("population", [])
        sizes = [len(ind) for ind in population]
        self.rows.append({"generation": len(self.rows) + 1, "seconds": now - self.last,
                          "population_mean_nodes": statistics.mean(sizes) if sizes else "",
                          "population_max_nodes": max(sizes) if sizes else ""})
        self.last = now
        write_csv(self.output / "generation_times.csv", self.rows)
        print(f"DAY0 generation {len(self.rows)}: {self.rows[-1]['seconds']:.3f} s", flush=True)

    def close(self):
        if self.closed:
            return
        self.closed = True
        end = time.perf_counter()
        self.elapsed = end - self.started
        if self.rows:
            self.rows[-1]["seconds"] += end - self.last
            write_csv(self.output / "generation_times.csv", self.rows)


def run(args) -> dict:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Choose an empty benchmark directory: {output}")
    selected_cpus, topology = physical_cpu_selection(args.workers, smoke=args.smoke)
    write_json(output / "hardware.json", topology)
    if selected_cpus:
        os.sched_setaffinity(0, set(selected_cpus))
    name = f"src.experiments.genetic_programming.train_configuration_{args.configuration}"
    imported_at = time.perf_counter()
    engine = importlib.import_module(name)
    engine_import_seconds = time.perf_counter() - imported_at
    original_config = dict(engine.CONFIG)
    config = engine.make_full_config(max_iterations_override=args.generations)
    if args.smoke:
        config.update(pop_size=12, tourn_size=3, ELITE_SIZE=2, hof_size=5)
        engine.X_TRAIN, engine.Y_TRAIN = engine.X_TRAIN[:40], engine.Y_TRAIN[:40]
        engine.X_TEST, engine.Y_TEST = engine.X_TEST[:40], engine.Y_TEST[:40]
    engine.INDEPENDENT_RESULTS_DIR = output / "engine"
    engine.INDEPENDENT_CHECKPOINT_DIR = output / "checkpoints"
    engine.INDEPENDENT_LOG_DIR = output / "engine"
    engine.SEARCH_SUMMARY_PATH = output / "engine/summary.csv"
    engine.INITIAL_POP_CACHE_DIR = output / "initial_population"
    engine.RESUME_FROM_CHECKPOINT = False
    engine.CACHE_INITIAL_POPULATIONS = True
    engine.SAVE_CHECKPOINT_EVERY = 100
    engine.SAVE_HOF_CSV = False
    engine.SAVE_FINAL_POPULATION_CSV = False
    # Bound Pool() explicitly: os.cpu_count() would include unallocated SMT CPUs.
    context = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
    counter = context.Value("i", 0)
    def pool_factory():
        return context.Pool(processes=args.workers, initializer=initialize_worker,
                            initargs=(name, engine.X_TRAIN, engine.Y_TRAIN, selected_cpus, counter))
    engine.multiprocessing = SimpleNamespace(Pool=pool_factory)
    timers = []
    def timer_factory(**kwargs):
        timer = GenerationTimer(engine, output, **kwargs)
        timers.append(timer)
        return timer
    engine.tqdm = timer_factory
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unavailable"
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "hostname": socket.gethostname(),
                "status": "running", "smoke_test": args.smoke, "configuration": args.configuration,
                "original_final_config": original_config, "benchmark_config": config,
                "generations": args.generations, "warmup_generations": args.warmup,
                "workers": args.workers, "hardware": topology, "git_revision": revision,
                "python": sys.version, "platform": platform.platform(),
                "versions": {package: version(package) for package in
                             ("numpy", "pandas", "scipy", "scikit-learn", "deap", "pyBlindOpt",
                              "EmptySpaceSearch", "torann", "tqdm", "joblib", "threadpoolctl")},
                "engine_sha256": sha256(Path(engine.__file__)),
                "benchmark_source_sha256": sha256(Path(__file__)), "gp_context": engine.GP_CONTEXT,
                "train_rows": len(engine.Y_TRAIN), "test_rows": len(engine.Y_TEST),
                "purpose": "timing only; benchmark expressions and caches must never seed the grouped evaluation"}
    write_json(output / "run_config.json", manifest)
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        result = engine.run_single_gp_config(config, f"day0_configuration_{args.configuration}")
    elapsed = time.perf_counter() - started
    timer = timers[0]
    if len(timer.rows) != args.generations or result["stop_reason"] != "max_iterations":
        raise RuntimeError("The benchmark did not complete all generations successfully")
    measured = [row["seconds"] for row in timer.rows[args.warmup:]]
    late = measured[-min(50, len(measured)):]
    initialization = timer.started - started
    mean = statistics.mean(measured)
    late_mean = statistics.mean(late)
    summary = {"hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
               "configuration": args.configuration, "population": config["pop_size"],
               "workers": args.workers, "generations": args.generations,
               "warmup_generations": args.warmup, "measured_generations": len(measured),
               "seconds_per_generation_mean": mean,
               "seconds_per_generation_median": statistics.median(measured),
               "seconds_per_generation_p95": sorted(measured)[math.ceil(0.95 * len(measured)) - 1],
               "seconds_per_generation_last_window_mean": late_mean,
               "initialization_seconds": initialization, "engine_import_seconds": engine_import_seconds,
               "total_wall_seconds": elapsed, "generation_loop_seconds": timer.elapsed,
               "projected_5000_hours_mean": (initialization + 5000 * mean) / 3600,
               "projected_5000_hours_last_window": (initialization + 5000 * late_mean) / 3600,
               "projected_2500_hours_last_window": (initialization + 2500 * late_mean) / 3600,
               "last_population_mean_nodes": timer.rows[-1]["population_mean_nodes"],
               "last_population_max_nodes": timer.rows[-1]["population_max_nodes"],
               "smoke_test": args.smoke}
    write_csv(output / "timing_summary.csv", [summary])
    write_json(output / "run_config.json", {**manifest, "status": "complete", "summary": summary,
               "timing_note": "Interval totals include evolution, previous logging/checkpoints, and final trailing overhead; initialization is separate. Projections are estimates, not measured 5000-generation times. Tree growth and the serial crossover/selection phase can change late runtime."})
    (output / "DONE").write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--configuration", choices=["01", "02", "03"], default="02")
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--workers", type=int, default=63)
    parser.add_argument("--smoke", action="store_true", help="Tiny functional test; never a reportable timing")
    args = parser.parse_args()
    if args.workers < 1 or args.generations < 1 or not 0 <= args.warmup < args.generations:
        parser.error("Require workers>=1 and 0<=warmup<generations")
    if not args.smoke and args.generations < 100:
        parser.error("The reportable timing must include at least 100 generations")
    print(json.dumps(run(args), indent=2), flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
