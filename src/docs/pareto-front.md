# Optional validation-selected error/complexity experiment

For the confirmed pandas-3 read-only-array failure in smoke 24527, use the
[compatibility recovery instructions](pareto-array-layout-recovery.md).
They preserve the original source/configuration and submit a fresh recorded run.

The exploratory Pareto item in Job 5 completed in the recovered
`operon_array_layout_v1` study (30 production searches). The original
`operon_revision` smoke failed before production. Existing results are
retained; the following is the historical operating protocol.

## SFTP and submission

Upload these paths to the same locations in the server project:

- `src/experiments/pareto_front/` (three Python files; exclude `__pycache__`).
- The later `recover_array_layout.py` is a separate recovery entry point;
  follow its linked instructions when recovering the confirmed failure.
- `requirements-pareto.txt` at the project root.
- `src/docs/pareto-front.md` and `tests/test_pareto_front.py` for documentation
  and reproducibility; these last two paths are not runtime dependencies.

The existing server checkout supplies the metadataset, fixed folds and shared
revision helpers. There is no ZIP and no raw dataset or result upload.
Paste this entire block into a fresh server console; `&&` stops on failure:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch &&
source .venv/bin/activate &&
python -m pip install --no-deps --only-binary=:all: --target .pareto-dependencies -r requirements-pareto.txt &&
python -m src.experiments.pareto_front.evaluate_error_complexity check-inputs &&
python -m src.experiments.pareto_front.evaluate_error_complexity submit
```

Installation adds only PyOperon 0.6.2 to a private, ignored target directory.
It does not upgrade numpy, pandas, HROCH or other active virtualenv packages.
Only this module adds the private directory to its import path. Installation
and input checks are lightweight login-node operations. Even the native smoke
fit runs inside Slurm. Default study: `src/outputs/pareto/operon_revision/`.
Settings, source/backend hashes, package versions and split assignments are
frozen before submission; changed settings require a fresh study.

Four Slurm submissions are made:

| Submission | Resources | Dependency |
|---|---|---|
| Native/synthetic and real-data smoke | case-hpc, 1 physical CPU, 8 GiB, maximum 1 hour | None |
| Production case-hpc array | 15 elements, concurrency 15, 1 CPU and 8 GiB each, maximum 8 hours each | Successful smoke |
| Production tars-hpc array | Same | Successful smoke |
| Collector | case-hpc, 1 CPU, 16 GiB, maximum 1 hour | Both arrays |

Each production search has a **six-hour search limit**, plus two hours of
allocation allowance for initialization, coefficient refitting, prediction and
outputs. Generation/evaluation limits may end it earlier. This is a budget,
not a measured runtime forecast. Smoke uses three generations and a 30-second
search limit, plus a tiny synthetic adapter check. Smoke results are excluded
from production collection.

The production requests total at most 15 CPUs and 120 GiB per node. Together
with the existing Job-1 arrays' 33/32 one-CPU, 4-GiB refits and native search,
these remain within the project's 63-core/448-GiB node budgets. Scheduler
priority and other allocations can still cause waiting. Existing Job-1
reservations, resource requests and dependencies are unchanged.

## Protocol fixed before new searches

- Reuse all five frozen outer dataset folds and seed-42 80/20 dataset-level
  inner splits from Job 2; evaluate both positive and all-MCC populations.
- Search seeds 42/43/44 give 5 x 2 x 3 = 30 searches. Report every seed;
  do not select a winning seed using the test.
- Use the original 19 inputs and original processing-unit descriptor, with
  no additional scaling, encoding or feature selection.
- Operon NSGA-II objectives are training MSE and native tree length.
  Population/pool size is 1,000; LM coefficient optimization uses ten
  iterations. One thread, 100,000 generations, one billion evaluations and
  six hours are upper limits; the applicable limit stops the search.
- Operators are add/subtract/multiply/ordinary division/square/exp/log/sqrt,
  with constants and variables. There is no post-test operator protection.
- Evolved length is at most 124 nodes. Operon's fitted affine scale/intercept
  adds at most four nodes, so final candidates fit the 128-node maximum.
  Affine nodes are included in reported complexity.
- Retain the final training nondominated candidates, plus an explicitly
  included one-node inner-training-mean candidate. Compute raw validation
  MSE and retain invalidity flags; training/validation predictions and their
  MSE must be finite for a candidate to be eligible.
- For each cap **8, 16, 32, 64, 128**, choose minimum raw inner-validation
  MSE within that cap. Ties use fewer nodes, then candidate ID. Record the
  selection before evaluating any test predictions.
- Refit only selected coefficients on all outer-training rows with scipy
  least squares, at most 100 evaluations. Keep structure and node count.
  Accept only finite outer-training MSE improvement; otherwise retain the
  original selected coefficients. An invalid outer-training starting value
  is recorded and also retains the original coefficients. No test-based
  expression substitution or search restart is allowed.
- Checkpoint fitted native trees and 17-digit equations before test
  evaluation. Metrics use exact native trees, not rounded display equations.
  Load pickle files only from this trusted workflow.

This additional exploratory experiment was proposed after reviewing Job-2
results. The new settings are frozen before new searches; the outer datasets
are reused and are **not a newly collected independent confirmation set**.
No per-fold test values enter discovery, selection or coefficient fitting.

## Approved output policy and interpretation

Replace only nonfinite test outputs with the corresponding outer-training
population mean, consistently across caps, seeds and folds. Preserve finite
extremes. Report raw and training-range-clipped predictions separately.
Complete-coverage fallback metrics are primary; finite-only metrics are
secondary and explicitly optimistic. Report replacement counts and rates by
fold/population, plus dataset concentration. The policy approved after Job-2
failures is fixed prospectively here; the new test does not determine it.

The test curves compare validation-selected complexity-cap policies. Keep
all declared policies, even if some test points are dominated or perform
poorly; an unsuccessful curve can be reported in supplementary material.

Native weighted-tree node counts and coefficient counts are both reported.
Libraries count weighted variables and explicit coefficient/multiplication
nodes differently, so this is not an identical expression-AST size scale to
DEAP/HROCH. The six-hour searches are not an equal-budget algorithm benchmark
against 72-hour HROCH or 5,000-generation DEAP. Report the operators, budgets
and counting convention alongside any cross-method illustration. Fixed seeds
do not make time-limited searches bitwise deterministic.

## Status, outputs and recovery

One-shot status from a newly opened console:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch &&
source .venv/bin/activate &&
python -m src.experiments.pareto_front.evaluate_error_complexity status
```

`submission.json` contains IDs and `logs/` contains task output. The smoke
checks a real multiobjective fit, native/sklearn prediction agreement, tree
pickling, coefficient restoration and a real-data pipeline. If it fails,
production arrays remain blocked: inspect its log and `tasks/smoke/FAILED`
before changing or resubmitting anything. Duplicate/uncertain submissions
are guarded by the submission ledger and marker.

After completion, download the study folder. `results/` contains:

- `error_complexity.csv` and PNG/SVG curves showing every search seed.
- `validation_candidates.csv` and `selected_models.json`.
- `oof_predictions.csv`, with fold/population/seed/budget, selected size,
  original/effective/clipped predictions, fallback flags and reference bounds.
- Primary complete-coverage and optimistic secondary finite-only metrics.
- Failure rates, per-dataset rates/concentration, numerical metric audit.
- Protocol notes and a completion manifest hashing every collected output.

Search fronts and fitted selections are checkpointed separately. Completed
tasks verify hashes and are not rerun. After inspecting a partial task, an
explicit `worker --task-id ID --resume` can resume its verified checkpoint,
inside a correctly allocated Slurm job. A hard kill may leave a LOCK; inspect
queue/process state before removing a stale lock. Attempt/failure traces and
original studies are preserved. No automatic dependency repair or cancellation
of other jobs is performed.

## Validation and backend sources

```bash
python -m unittest discover -s tests -p test_pareto_front.py -v
```

Eight local tests cover test-target isolation, validation-only ties,
all-seed/fold/budget coverage, complete workflow/collection, artifact tampering,
coefficient-only refit acceptance/rejection, finite-extreme fallback and
staged/uncertain submission. Full-workflow tests use a deterministic estimator
double; they do not validate the native Linux wheel. The Slurm smoke gate
performs the native check before any production search is released.

Adapter API checked against these pinned upstream sources:

- [PyOperon release](https://github.com/heal-research/pyoperon/releases/tag/v0.6.2).
- [Sklearn interface](https://github.com/heal-research/pyoperon/blob/v0.6.2/pyoperon/sklearn.py).
- [Native tree bindings](https://github.com/heal-research/pyoperon/blob/v0.6.2/source/tree.cpp).
- [PyPI distribution](https://pypi.org/project/pyoperon/0.6.2/).
