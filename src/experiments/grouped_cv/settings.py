"""Frozen production budgets and task identities for supervisor Job 2."""
from __future__ import annotations

from src.experiments.baselines.benchmark import PARAMETER_GRIDS

POPULATIONS = ("positive", "all")
DESCRIPTORS = ("original", "capped")
CONFIGURATIONS = ("01", "02", "03")
BASELINES = ("RandomForestRegressor", "GradientBoostingRegressor", "DecisionTreeRegressor",
             "MLPRegressor", "LinearRegression", "training_mean")
NODES = ("case-hpc", "tars-hpc")
SEED = 42
GENERATIONS = 5000
HROCH_SECONDS = 259200
REFIT_MAX_NFEV = 2000


def hroch_settings(*, smoke=False):
    # One native search thread per process, as required by the job-wide rule.
    return dict(
        num_threads=1, random_state=SEED, verbose=1, metric="MSE",
        time_limit=0.25 if smoke else HROCH_SECONDS, iter_limit=0,
        problem="math", precision="f64",
        population_settings={"size": 8 if smoke else 1000, "tournament": 4 if smoke else 500},
        init_const_settings={"const_min": -1.0, "const_max": 5.0},
        algo_settings={"neighbours_count": 30, "alpha": 0.01, "beta": 0.9,
                       "pretest_size": 2, "sample_size": 200},
    )


def tasks():
    result = []
    for population_index, population in enumerate(POPULATIONS):
        for fold in range(5):
            node = NODES[(population_index * 5 + fold) % 2]
            group = f"{population}_f{fold}"
            for descriptor in DESCRIPTORS:
                result.append(dict(id=f"hroch_{group}_{descriptor}", kind="hroch", population=population,
                                   fold=fold, descriptor=descriptor, node=node, cpus=1))
            for configuration in CONFIGURATIONS:
                result.append(dict(id=f"deap_{group}_{configuration}", kind="deap", population=population,
                                   fold=fold, descriptor="original", configuration=configuration, node=node, cpus=3))
            result.append(dict(id=f"select_deap_{group}", kind="select_deap", population=population,
                               fold=fold, descriptor="original", node=node, cpus=1,
                               depends_on=[f"deap_{group}_{configuration}" for configuration in CONFIGURATIONS]))
            for model in BASELINES:
                result.append(dict(id=f"baseline_{group}_{model}", kind="baseline", population=population,
                                   fold=fold, descriptor="original", model=model, node=node, cpus=1))
    return result


def baseline_grid(model, *, smoke=False):
    grid = PARAMETER_GRIDS[model]
    return {key: [values[0]] for key, values in grid.items()} if smoke else grid
