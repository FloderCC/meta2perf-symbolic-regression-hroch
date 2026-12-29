# Day 1: grouped evaluation and one-fold timing

This implements supervisor Job 2 and its preceding one-fold timing pilot.
All production searches and reference fits completed. The approved post-hoc
nonfinite policy was applied in a separate derived evaluation. See
[publication verification](publication-release.md) and
[the fallback policy](job2-fallback-evaluation.md).

## Fixed inputs and split

- Outer mapping: `src/outputs/folds/folds.csv`, created separately from
  `dataset_metafeatures.csv`. The timing command never regenerates it.
- Experiment input: `src/outputs/metadataset/archived/meta_dataset.csv`.
  Training requires the classifier descriptors and MCC target in that table.
- Five outer folds of 13 original datasets each. Every size, seed and classifier
  of an original dataset stays together.
- For each outer fold, sort the remaining 52 dataset names and apply
  `train_test_split(test_size=0.2, random_state=42)`: 41 inner-training datasets
  and 11 inner-validation datasets. Assign membership before filtering MCC so
  both populations use identical dataset splits.
- Preserve original row IDs. The `positive` population retains MCC > 0;
  the `all` population retains all 25,836 rows.

The protocol utility is `src/experiments/grouped_cv/protocol.py`.
For symbolic production searches, inner validation selects the expression and
configuration, and outer training then fits the selected expression's constants.
The outer test is used only for the final predictions. Baseline tuning requires
grouped four-fold CV on outer-training datasets. The production stages are
implemented by `study.py`, `worker.py`, `submit.py` and `collect.py` in
`src/experiments/grouped_cv/`. The timing pilot selects no production model.

## Production protocol

`study.json` freezes all input checksums, code, package versions, tasks and budgets
before submission. Use a fresh study directory when any of those change.

| Component | Searches/fits | Protocol |
|---|---:|---|
| HROCH | 20 searches | Five folds x two populations x original/capped descriptors; inner-training-only native search, 72-hour limit, all final candidates scored on inner validation |
| DEAP | 30 searches | Five folds x two populations x three existing final configurations; 5,000 generations, original OBLESA and operators, 400-node limit, constants [-50, 50] |
| DEAP selectors | 10 dependent tasks | Wait for all three configurations; select expression/configuration using raw inner-validation MSE, then refit constants on all 52 outer-training datasets |
| Reference regressors | 60 fits | Five folds x two populations x RF, GB, DT, MLP, linear regression and training mean; documented grids searched by grouped four-fold CV within outer training |

Every final HROCH candidate and every final DEAP Hall-of-Fame candidate has its
validation score retained, including invalid candidates. Selection uses the same
predeclared MSE criterion; ties use candidate ID. No outer-test values determine
candidate validity, selection, refitting or clipping. If a selected fitted model
fails on outer test, the task fails; it does not select a replacement using test
outcomes. The selected model is recorded before test prediction.

Coefficient refitting uses deterministic bounded least squares for DEAP
([-50, 50]) and unbounded least squares for HROCH, minimizing outer-training MSE.
The original constants of the selected inner-trained candidate are retained if
the proposed fit worsens that training objective. Optimization diagnostics and
the actual number of fitted constants are recorded.

**Confirmed constant-count policy:** the guide says six HROCH constants and nineteen
DEAP constants, which describe the historical equations. A new search can produce
a different number. The implemented policy refits every constant of the newly
discovered expression and never imports the historical equations. This is an
confirmed interpretation, rather than enforcement of the historical fixed
counts. It is recorded as `refit_policy` in the study.

The capped descriptor is `log(min(2^depth - 1, 2 * n_train))` for single trees,
and the log of the estimator count times that quantity for ensembles. The base
task uses `n_train = nr_inst - ceil(0.2 * nr_inst)`, preserving the existing
base-split convention and the natural log used by `Processing Units Number`.
AdaBoost uses its depth-one tree, HistGradientBoosting its `max_iter`, and
unconstrained Bagging trees use the `2 * n_train` cap. Other descriptors and MCC
are preserved. Only selected base-task hyperparameters and counts are needed;
no raw-data retraining or target-based fitting enters this transformation.

All final predictions are retained raw and clipped with the outer-training
target minimum/maximum. Both metrics are reported; sMAPE is a fraction in [0, 2],
with a zero contribution when both target and prediction are zero.

HROCH 1.4 uses an old scikit-learn validation API. `hroch_compat.py` restores
validation and estimator tags locally, without modifying installed packages or
the native search algorithm. HROCH uses one native thread per job, following the
guide's one-thread-per-process rule. The original paper entry point used
`os.cpu_count()` threads; this execution resource difference is explicit.

## Production resource allocation

The launcher submits all HROCH searches, all DEAP searches and their dependent
selectors, then the baseline arrays. Each of case and tars is assigned:

| Work | Maximum active cores |
|---|---:|
| 10 HROCH searches x one thread | 10 |
| 15 DEAP searches x three evaluation workers | 45 |
| Baseline array, maximum eight simultaneous single-core fits | 8 |
| Total | 63 |

Each DEAP parent shares its allocated cores with its workers. Selectors depend
on three searches on the same node and use one of the cores those searches free.
The final collector waits for all HROCH tasks, DEAP selectors and baseline arrays.
SMT siblings are excluded with `--hint=nomultithread`; Linux physical-core
topology and allocation size are checked in every task.

The 63-worker timing pilot's approximately four-hour projection does not predict
the duration of a three-worker production search. This allocation allows the 30
DEAP searches to run concurrently alongside HROCH rather than requesting 63 cores
per search and serializing the entire queue. Actual start times depend on Slurm
availability. Inspect the first production convergence logs to assess remaining
time; no generation budget is changed automatically.

## Production submission

Copy the modified/new project files to the cluster, including all files under
`src/experiments/grouped_cv/`, the three existing DEAP configuration modules,
`src/utils/slurm_resources.py`, and `requirements.txt`. Keep the existing root
environment. From the project root, a reviewable dry run freezes the study and
prints every submission command without submitting any jobs:

```bash
source .venv/bin/activate
bash src/experiments/grouped_cv/slurm/submit_job2.sh \
  --study-dir src/outputs/grouped_cv/job2_revision --dry-run
```

Submit that exact frozen study with the confirmed constant-refitting policy:

```bash
bash src/experiments/grouped_cv/slurm/submit_job2.sh \
  --study-dir src/outputs/grouped_cv/job2_revision
```

The launcher checks Slurm request shapes before submitting, records every job ID
in `jobs.tsv` immediately, and refuses to submit a second time when that ledger
exists. If submission stops halfway, inspect the ledger and queue; do not run the
whole submission again or duplicate jobs. Array elements have independent logs.

For a compatible interrupted DEAP task, resubmit `slurm/task.sbatch` with the
same node/three-core allocation and Python command ending in `--resume`, or run
the worker with that option within an equivalent Slurm allocation. Do not copy
checkpoints between studies, folds, populations or configurations. After manual
recovery, resubmit failed-dependent selectors and the collector with the new
job dependencies; old `afterok` dependencies are not repaired automatically.

Progress and approximate DEAP evolution ETA, without accounting services:

```bash
python -m src.experiments.grouped_cv.report_study \
  --study-dir src/outputs/grouped_cv/job2_revision --watch
```

The collector validates every task's completion marker and artifact hashes,
all 65 datasets, both populations, all nine method/descriptor combinations,
exact row identities and targets, unique OOF coverage, fold membership, finite
predictions, and clipping limits reconstructed from outer training. Partial
studies are rejected. Only successful collection writes the study-level `DONE`.

The guide's `results/grouped_cv/` output names map to the repository's canonical
`src/outputs/grouped_cv/<study>/`: `metrics.csv`, `oof_predictions.csv`,
`expressions.txt`, `selected_config.csv`, `convergence.csv`, plus
`candidate_scores.csv`, the frozen study, ledger and completion record.
HROCH exposes final native training scores, not an iteration trace; its rows in
`convergence.csv` are labelled `HROCH_final_candidate` and must not be interpreted
as a time series. DEAP rows are actual generation measurements.

The [publication verification guide](publication-release.md) identifies the
complete archived evidence and the independent validation commands.

## Timing choices

The default pilot uses outer fold 0, all MCC rows, final DEAP configuration 02,
population 2,500 and 100 generations, excluding the first 10 from steady-state
statistics. Fold, population and configuration are explicit operational choices
for this pilot, not additional requirements attributed to the supervisor.

Initialization, GP primitives, variation, selection and OBLESA are the existing
final engine. The adapter supplies a verified training-only input instead of the
historical row-wise split. Neither inner-validation nor outer-test values enter
the engine. Its legacy diagnostics labelled `Test` repeat the inner-training
partition; they are not validation or test performance.

The pilot runs on one node, `case-hpc` by default, with 63 physical cores and
`--hint=nomultithread`. Each evaluation worker uses one physical core and one
BLAS/OpenMP thread. The parent orchestrates evolution on the same allocated
cores. At least one physical core remains unused; AMD SMT siblings are not
counted as additional cores. `tars-hpc` is an alternative, not a second pilot job.

Checkpoint every 100 generations and on completion. Every timing job has its
own OBLESA cache and checkpoints; no historical population is reused. Timing
expressions, caches and checkpoints must not initialize production searches.

## Run on the cluster

Copy the changed and new source files to the project on the server first,
including the three `train_configuration_*.py` modules. Use the existing root
environment; do not create an environment below this experiment directory.

From the project root:

```bash
source .venv/bin/activate
python -m src.experiments.grouped_cv.time_fold --check-only
bash src/experiments/grouped_cv/slurm/submit_timing.sh
```

The launcher validates inputs and dependencies, checks Slurm acceptance, then
submits exactly one job. Its default request is 32 GB and 24 hours. To choose
tars instead, use this command instead of the case submission:

```bash
FOLD_TIMING_NODE=tars-hpc bash src/experiments/grouped_cv/slurm/submit_timing.sh
```

Optional environment settings: `FOLD_TIMING_CPUS` (1..63), `FOLD_TIMING_FOLD`
(0..4), `FOLD_TIMING_POPULATION` (`all` or `positive`),
`FOLD_TIMING_CONFIGURATION` (`01`, `02`, `03`), and
`FOLD_TIMING_GENERATIONS` (at least 100).

## Progress and results

```bash
squeue -u "$USER"
python -m src.experiments.grouped_cv.report_timing
```

The report selects the latest submission ledger. While running, it displays
file-based progress and an approximate evolution ETA; initialization has no ETA.
It does not use `sacct`. Repeat the command to refresh. `--ledger <path>` selects
an older submission, and `--run-dir <path>` reads a specific run directly.

Outputs are below `src/outputs/grouped_cv/timing/`:

| Location | Contents |
|---|---|
| `jobs_<timestamp>_<pid>.tsv` | Job ID, requested node, fold, population, configuration and budget |
| `logs/<node>-<job_id>.out` and `.err` | Slurm output and errors |
| `<node>/<job_id>/timing_summary.csv` | Measured seconds/generation, initialization and runtime projections |
| `<node>/<job_id>/generation_times.csv` | Generation intervals and population tree sizes |
| `<node>/<job_id>/split_assignment.csv` | All 65 dataset memberships |
| `<node>/<job_id>/run_config.json` | Input/code fingerprints, settings, hardware, completion status and timing limitations |
| `<node>/<job_id>/training_input.npz` and `.json` | Internal verified inner-training-only engine input and context |
| `<node>/<job_id>/initial_population/`, `checkpoints/`, `engine/run.log` | Isolated execution artifacts |
| `<node>/<job_id>/progress.json`, `DONE`, `FAILED` | Progress and completion/failure markers; `DONE` is written last on success |

Do not treat a 100-generation projection as a measured 5,000-generation runtime.
Tree growth and serial variation can increase later cost, and this one fold and
configuration cannot bound every production run. Projections cover discovery,
not candidate selection or coefficient refitting.

The supervisor's production default is 5,000 generations. If timing shows that
the deadline is infeasible, the plan requires a uniform reduction to 2,500 and
notification to the supervisor. This pilot never changes that budget
automatically. HROCH retains its separately specified 72-hour search limit.

## Local verification

```bash
python -m unittest discover -s tests -p test_grouped_protocol.py -v
```

The tests check all five folds, identical membership across populations,
invariance of training values to held-out/validation changes, tamper detection,
and the real GP path with two spawned workers and a tiny population. Smoke
measurements are labelled and must not determine a production budget.
