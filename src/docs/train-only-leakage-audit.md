# Train-only preprocessing and metafeatures (Job 4)

The first production run exposed a categorical-missing compatibility bug on
25 World Air Quality preparation units. See
[the guarded preparation recovery](leakage-preparation-recovery.md) to retain
completed artifacts and repair this frozen run while preserving its source
fingerprints and recording the executed compatibility behavior.

Status: production completed (4,251 tasks, zero undefined metadata values).
All ten predeclared raw inputs matched their recorded hashes. The original
execution commands are retained below; public evidence omits raw-record-level
intermediates. See [publication verification](publication-release.md).

## SFTP and execution

Update `src/experiments/leakage_audit/` on the existing server checkout,
preserving the predeclared `selected_datasets.json`. The added runtime files are
`evaluate_train_only.py` and `preprocessing.py`; `check_inputs.py` and the
declaration retain their previous contents. Exclude `__pycache__` when copying.
Shared source code and frozen studies for Jobs 1-3 are unchanged.

The runner reuses the archived metadataset, base-classifier hyperparameters and
performance CSVs, the all-MCC reference-parameter JSON and existing pymfe. It
does not need sklearn-genetic-opt for fitting: the historical classifier
constructors/defaults are matched directly, without invoking tuning code.
Preparation checks input coverage, hashes and package availability. No package
upgrades are part of this workflow while existing experiments run.

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python -m src.experiments.leakage_audit.evaluate_train_only prepare
python -m src.experiments.leakage_audit.evaluate_train_only submit
```

Preparation validates and records inputs but performs no classifier/model fit.
The new study is `src/outputs/leakage/train_only_revision/`. It includes the
predeclared `datasets.txt` before experimental outcomes, exact selected metadata
rows, fixed parameters and a fingerprinted protocol. Existing directories are
preserved. Put `--study-dir PATH` before a subcommand to choose a fresh study.

To inspect once:

```bash
python -m src.experiments.leakage_audit.evaluate_train_only status
squeue -u "$USER" -o "%.18i %.36j %.12T %.12M %R"
```

`submit --dry-run` previews commands without submission. File markers count
completed/failed/started tasks, not verified live Slurm states. A completed audit
can contain explicitly undefined train-only metafeatures, which remain visible
in its outputs and affect metric availability as described below.

## Parallel phases and resources

There are **4,251 task records**: one frozen-reference reconstruction, 250
dataset/size/seed preparations and 4,000 classifier configurations. Each
classifier configuration has two matched fits, for **8,000 base-classifier
fits**. The second fit supplies an environment-matched historical replay;
neither arm performs hyperparameter tuning.

These records are scheduled in **six Slurm submissions**:

| Submission | Allocations | Concurrency | Memory per allocation | Dependencies |
|---|---:|---:|---:|---|
| Freeze historical reference predictors | 1 | 1 | 8 GiB | Any still-live Job-3 descriptor submissions |
| Prepare samples/metafeatures on case-hpc | 125 | 29 | 8 GiB | Any still-live descriptor submissions |
| Prepare samples/metafeatures on tars-hpc | 125 | 31 | 8 GiB | Any still-live descriptor submissions |
| Paired classifier fits on case-hpc | 125 | 29 | 8 GiB | Reference freeze and both preparation arrays |
| Paired classifier fits on tars-hpc | 125 | 31 | 8 GiB | Reference freeze and both preparation arrays |
| Verify and collect results on case-hpc | 1 | 1 | 16 GiB | All preceding submissions succeed |

Each classifier allocation executes 16 frozen classifier task records serially.
Arrays therefore have 125 elements rather than requiring 2,000 elements; each
classifier retains its own completion marker, files and recovery identity.
There is one CPU/thread per allocation, with numerical libraries limited to one
thread. Case-hpc uses at most 29 audit slots plus its one reference-freeze slot;
tars-hpc uses at most 31. This remains compatible with Job 1's later 33/32 LODO
refits under the 63-core budget. Stage barriers prevent preparation and
classifier arrays from adding their concurrency together.

At submission, still-live `j3_codes_*` jobs are discovered through squeue and
recorded as `afterany` dependencies, preventing full descriptor/audit array
budgets from accumulating. Already completed jobs create no waiting dependency.
Job 4 does not require successful Job-3 results; these dependencies manage
resources only. A descriptor collector blocked by `DependencyNeverSatisfied`
is ignored because it cannot consume running resources. No existing job is
cancelled or modified.

Arrays have a 28-day maximum allocation; the reference and collector have
four-hour limits. These are limits, not runtime forecasts. Ledger/uncertain-
submission guards match the earlier workflows. An uncertain sbatch response
preserves its marker and blocks duplicate automatic submissions. Inspect Slurm
before reconciling it or continuing with `submit --resume-submit`.

## Matched preprocessing comparison

All ten datasets, five fractions and five seeds were frozen from metadata and
configuration keys before new leakage results. For every unit:

1. Reproduce the historical class-wise sampling and its original row indices.
   Check its size against archived `nr_inst` and retain the same 80/20 base-task
   split (seed and stratification).
2. Reproduce full-subsample ordinal encoding and mean imputation for the
   **historical replay arm**. This deliberately retains the original information
   exposure, providing a matched control under current software.
3. Fit ordinal category vocabularies and numerical imputation means using
   **training rows only** for the clean arm. Unseen test levels use -1;
   all-missing training numerical columns use zero and are flagged. Missing
   target labels are not imputed. Train-fitted target encoding must agree with
   the historical label definition on the shared split.
4. Preserve identity scaling: the inspected historical preprocessing code has
   no scaler. Adding StandardScaler here would change the pipeline in addition
   to restricting where preprocessing is fitted.
5. Refit each of the 16 classifiers in both arms using exactly the archived
   hyperparameters and seed. Report the new train-only MCC against the archived
   MCC and the matched full-preprocessing replay MCC. Historical hyperparameter
   selection is not redone, so this is not a completely nested raw-data study.

Raw held-out row IDs, labels and both prediction arrays are saved per
classifier in compressed CSVs. Collection recomputes their MCCs and checks them
against the recorded summaries. Convergence warnings are retained; iteration
budgets are not increased based on a test outcome.

Historical base-split row-ID artifacts are unavailable. These row IDs are
reconstructed from the archived sampling/split recipe and seeds, then shared
exactly by the two new arms. Matching sample counts alone does not independently
prove identical membership to an old execution. Differences from archived MCC
can therefore include reconstruction/software drift; the matched current replay
is retained to isolate preprocessing effects on the same reconstructed rows.

The 12 pymfe descriptors are recomputed on the full historical-preprocessed
sample and on the training-only-preprocessed training partition. Keep both
alongside the original archived full-sample descriptors. This identifies
replay/version differences as well as the requested full-versus-training
comparison. Training-only descriptors intentionally describe fewer rows;
their changes are not all evidence of harmful leakage by themselves.

## Frozen meta-predictors and numerical cases

Reuse the historical six-constant HROCH and nineteen-constant DEAP expressions.
Reconstruct RF **once** using the fixed historical positive-population row-wise
training IDs, seed and hyperparameters, then checkpoint it before any new
classifier outcomes. A historical fitted-estimator pickle is unavailable; this
is a fixed-recipe reconstruction. If the historical row-wise predictions CSV is
available, retain its joint RF predictions and report reproduction agreement,
without choosing parameters or changing the recipe based on that comparison.

The collector loads this RF once and evaluates each frozen predictor with:

- The archived full-sample meta-features and original algorithm descriptors.
- Train-only meta-features and original algorithm descriptors.
- Train-only meta-features with measured processing units for the fitted tree
  classifiers; other algorithm descriptors remain fixed.

Report errors against both archived and newly measured classifier MCC. Primary
meta-predictor metrics use the unchanged historical positive meta-test row IDs;
historical meta-training rows and previously excluded nonpositive rows are
separate diagnostic cohorts. A new MCC changing sign does not change cohort
membership. These are conditional in-corpus checks, not Job-2 grouped discovery
results or evidence that the historical structures were found without exposure.

For evaluable inputs, the supervisor's approved nonfinite-output fallback uses
the corresponding historical positive meta-training mean. Finite extremes stay
unchanged. Report raw and training-range-clipped metrics, fallback counts and
secondary optimistic finite-only metrics.

If a train-only metafeature is mathematically undefined, preserve it and label
the affected meta-prediction unavailable. Do not silently fill it using test
information or count it as a numerical prediction fallback. Full-cohort metrics
are explicitly unavailable when inputs are missing; finite-only conditional
results remain secondary/optimistic. Successful task execution therefore does
not automatically establish complete meta-prediction coverage.

## Measured tree nodes (remaining part of Job 3)

For DT, ExtraTree, RF, ExtraTrees, AdaBoost and Bagging, sum the fitted
`tree_.node_count` values in each arm. HistGradientBoosting uses native
`TreePredictor.nodes` arrays and is labelled separately, with the sklearn version
recorded. Retain the actual fitted tree count, actual total nodes and log units,
the existing capped heuristic and the original logged descriptor. In particular,
multiclass HGB can contain multiple trees per iteration; native measured counts
must not be confused with the heuristic's iteration count.

This measurement is saved separately from the already frozen Job-3 outputs;
do not overwrite the previous descriptor study or its completion manifest.

## Collected outputs and verification

The `results/` directory contains:

- `datasets.txt`: the ten predeclared names.
- `metafeatures.csv`: archived full, recomputed full and training-only values.
- `preprocessing_mcc.csv`: per-configuration archived/replay/train-only MCCs,
  paired differences, sign changes and positive/nonpositive status changes.
- `preprocessing_summary.csv`: Pearson, Spearman, mean absolute/signed change
  and sign-change shares, pooled and by dataset/classifier, against both controls.
- `frozen_predictors.csv`: all frozen predictions, original/new MCC, original
  meta-split, input validity, fallback flags and raw/clipped outputs.
- `frozen_predictor_metrics.csv`: cohort-specific primary and optimistic
  finite-only metrics, with unavailable-input counts/statuses.
- `proc_units_measured.csv`: measured tree counts for all ten datasets, both
  arms and all tree classifiers.
- `protocol_notes.md` and `completion.json`: interpretation and hashed provenance.

All inputs, declared raw files, selected row IDs, code and package versions are
checked throughout. Tasks have exclusive locks and write `DONE` last. Collection
requires every predeclared configuration and verifies source hashes, held-out
raw identities/targets, recomputed MCCs, parent preprocessing records and tree
coverage. Repeated collection validates saved results instead of replacing them.

Recovery requires a matching Slurm allocation and explicit `run --task ID
--resume`. Array recovery can use the same kind/node/index with `--resume`;
completed serial subtasks are verified and skipped. A killed process may leave
a lock, requiring a Slurm-state check before manual reconciliation.

## Local validation

```bash
python -m unittest discover -s tests -p test_train_only_leakage.py -v
```

The reduced end-to-end harness fits all 16 real classifiers in both arms,
calculates real pymfe descriptors, checkpoints the frozen RF and exercises
collection and source validation. Tests also cover test-independent imputation
and vocabularies, constructor parity, tree backends, array dependencies and
undefined metadata. Smoke studies are marked and cannot be submitted as
production. They do not predict production runtime or scientific results.

A separate local check reconstructed the full 100-tree historical RF and
matched all 23,323 saved positive-population predictions within 1e-12
(maximum absolute difference 6.66e-16). The server reconstruction records its
own agreement rather than assuming this local result transfers unchanged.
