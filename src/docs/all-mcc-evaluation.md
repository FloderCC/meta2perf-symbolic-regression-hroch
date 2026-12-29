# All-MCC row-wise and conditional LODO evaluation (Job 1)

Status: production completed (594 tasks). The protocol below documents the
original execution. See [publication verification](publication-release.md)
for the archived evidence. The original Job-2 study remains unchanged.

## Server execution

The public entry point is
`src/experiments/all_mcc/evaluate_rowwise_lodo.py`. It supports preparation,
Slurm submission, individual workers, collection and a one-shot status report.
The all-MCC name describes the experiment; Job 1 refers to its mapping in the
supervisor plan. This module replaces the unpublished `tools/run_job1.py`
entry point, before any verified production submission.

Upload the following paths by SFTP, preserving their relative paths between
the local repository and `~/projects/meta2perf-symbolic-regression-hroch/`:

| Local repository path | Transfer | Purpose |
|---|---|---|
| `src/experiments/all_mcc/` | Entire folder, excluding `__pycache__` | Evaluation entry point, package metadata and frozen historical reference parameters |
| `src/experiments/recalibration/recalibrate_hroch_equation_lodo.py` | File | Existing six-coefficient HROCH refits |
| `src/experiments/recalibration/recalibrate_extended_equation_lodo.py` | File | Existing nineteen-coefficient DEAP refits |
| `src/equations/extended.py` | File | Fixed nineteen-coefficient expression |

The module reuses the already deployed Job-2 code and current
`tools/evaluate_job2_fallback.py` and `tools/hroch_namespace_compat.py`, plus the
existing `src/outputs/metadataset/archived/meta_dataset.csv`. These are runtime
dependencies, retained at their original paths for reproducibility. Use the
existing environment that ran Job 2. Run from a new console after uploading:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python -m src.experiments.all_mcc.evaluate_rowwise_lodo prepare
python -m src.experiments.all_mcc.evaluate_rowwise_lodo submit
```

For a complete source/documentation mirror on the server, also upload
`tests/test_all_mcc_rowwise_lodo.py`, `src/docs/all-mcc-evaluation.md`,
`README.md`, `PLAN_STATUS.md` and `src/docs/reproducibility.md`. These document
and test the workflow; the four transfers above are the required runtime update
to the existing Job-2 server checkout. The local project retains all source and
documentation for the future paper release. No archive is needed.

Preparation reads data and freezes the protocol; it does not fit models.
Submission performs a tiny native compatibility check, checks Slurm accepts
the node/memory requests, and submits six jobs/arrays with dependencies.
Actual training and collection run under Slurm, rather than on the login node.
The jobs continue after the submitting console is closed.

The default study directory is `src/outputs/mcc_all/job1_revision/`. An existing
study is preserved. To use a different directory, put `--study-dir PATH` before
the subcommand in every command. Production submission refuses `--smoke` studies.

An optional read-only preview after preparation is:

```bash
python -m src.experiments.all_mcc.evaluate_rowwise_lodo submit --dry-run
```

To inspect progress once, without an auto-refresh loop:

```bash
python -m src.experiments.all_mcc.evaluate_rowwise_lodo status
squeue -u "$USER" -o "%.18i %.36j %.12T %.12M %R"
```

The status command counts verified file markers. `started_unconfirmed` is not
proof of a live process: compare with Slurm and task logs. No measured total ETA
is claimed before production timings exist.

## Parallel allocation

The scheduler requests one thread per process and one physical CPU per task,
with BLAS/OpenMP thread counts fixed to one. Each node has a 63-core application
budget; memory stays below the existing 448-GiB per-node budget.

| Submission | Node | Tasks | Maximum simultaneous tasks | Memory per task | Dependency |
|---|---|---:|---:|---:|---|
| New HROCH structure search and row-wise refit | case-hpc | 1 | 1 | 8 GiB | None; submitted first |
| Independent reference and fixed-form fits | case-hpc | 264 | 62 | 4 GiB | None |
| Independent reference and fixed-form fits | tars-hpc | 264 | 63 | 4 GiB | None |
| New HROCH structure: conditional LODO refits | case-hpc | 33 | 33 | 4 GiB | Search and same-node independent array succeed |
| New HROCH structure: conditional LODO refits | tars-hpc | 32 | 32 | 4 GiB | Search and same-node independent array succeed |
| Verified result collection | case-hpc | 1 | 1 | 8 GiB | All five preceding submissions succeed |

Initial maximum allocations are 63 cores/256 GiB on case-hpc and 63 cores/252
GiB on tars-hpc. Later phases wait for the corresponding earlier arrays, so
their concurrency does not accumulate. Slurm arrays schedule completed slots
onto the remaining tasks automatically.

There are **594 task executions**, organized into **six Slurm submissions**.
The new native search has the original 72-hour search budget; its 84-hour job
allocation also allows setup, candidate scoring and coefficient refitting.
The other fits have a maximum allocation of 28 days and exit as soon as they
finish. These are limits, not predicted running times. Node availability and
site scheduling still determine when Slurm starts each task.

## Data, fits and fixed choices

- Use all 25,836 existing rows, including the 2,513 rows with MCC <= 0, across
  65 datasets. No base classifier is retrained. Keep the same 19 ordered inputs.
- Reuse the histogram-stratified seed-42 80/20 row-wise split implementation:
  20,668 training rows and 5,168 test rows. Save row IDs and labels explicitly.
- Refit the supplied six-coefficient HROCH and nineteen-coefficient DEAP
  expressions. Reuse the existing recalibration implementations, including
  OBLESA initialization, DE and EGWO, population 30, 100 iterations and the
  existing sign-preserving coefficient bounds. Report both optimizer variants
  separately; do not choose between them using test scores. No new GP search,
  hyperparameter search or altered expression is introduced for these models.
- Reuse the historical joint-input parameters in
  `src/experiments/all_mcc/reference_hyperparameters.json`, copied byte-for-byte
  from `src/outputs/model_evaluation/final/positive/rowwise/reference_parameters_joint.json`,
  for RF, GB, DT, MLP and linear regression. Fit a training-mean reference too.
  Refit each reference from scratch for each row-wise/LODO training partition.
- Run one new HROCH structure search using the original settings and 72-hour
  budget. Within row-wise training, hold out 20% of dataset identities for
  candidate selection, with seed 42. Neither discovery nor selection receives
  row-wise test rows. Refit the selected structure's own coefficients on all
  row-wise training rows using training loss only.
- For native refits, use training MSE with the fixed nonfinite-mean deployment
  rule, a least-squares limit of 2,000 evaluations, and retain initial constants
  if the fit worsens the untruncated training MSE. Residuals are bounded to
  +/-1e15 inside the numerical solver only. Original effective predictions,
  reported errors and the acceptance comparison are not bounded by this guard.
- Refit every model on each of the 65 LODO training partitions. Reuse the
  single newly discovered HROCH structure; do not launch 65 additional searches.
  There are eleven reported model variants in each evaluation protocol.

## Interpretation and the approved fallback

**Fixed-structure LODO is conditional.** The historical expressions and initial
constants were obtained using the corpus. The new HROCH expression is obtained
once using row-wise training, which also includes those dataset identities.
Each LODO coefficient/reference fit excludes every row of its held-out dataset,
but this does not remove earlier exposure during expression discovery. Label
these results accordingly, as required by Job 6.1. Job 2 provides the separate
nested grouped evaluation of discovery on unseen datasets.

The supervisor's December 22 amendment is fixed **before Job-1 execution**:
replace only nonfinite predictions with the corresponding training-partition
mean MCC. Apply the same rule across methods and preserve finite extreme
predictions. Keep original raw values, replacement flags and the training mean;
report raw and training-range-clipped metrics separately. Full-coverage metrics
are primary; finite-only metrics are secondary and explicitly optimistic.
Report replacement counts/rates by fold and dataset concentration. The policy
originated after Job-2 outer-test failures; do not describe it as a new decision
taken after seeing Job-1 test results.

## Outputs and integrity

Collected outputs are under `src/outputs/mcc_all/job1_revision/results/`, using
the requested Job-1 filenames:

- `rowwise_predictions.csv`: training and test rows, with a split label.
- `lodo_predictions.csv`: held-out rows, with dataset and fold identifiers.
- `metrics.csv`: R2, MAE and fractional sMAPE, with protocol, raw/clipped
  prediction field and primary/secondary labels. Primary row-wise metrics use
  only test rows; primary LODO metrics use all held-out predictions.
- `failed_runs_by_classifier.csv`: counts and rates of original MCC <= 0 runs
  per classifier, counted once across the original corpus.
- `nonpositive_diagnostics.csv`: MAE on nonpositive rows and their fraction
  predicted <= 0.1, by method/protocol/fold and pooled, for raw and clipped
  outputs. These diagnostics concern true nonpositive MCC, not arithmetic
  prediction failures.
- Per-protocol failure-rate/concentration tables, optimistic finite-only
  metrics, numerical metric audits, fitted coefficients/model parameters,
  reports, interpretation notes and a hashed completion manifest.

Preparation fingerprints source code, data, historical parameters, package
versions, split row IDs and task settings. Tasks have exclusive lock files,
logs, artifact hashes and a `DONE` marker written last. Collection verifies every
task, row identity, target, train/test assignment, held-out dataset, fallback mean
and clipping bound before producing results. Extreme finite metrics use the
existing Decimal calculation if float64 arithmetic overflows.

Submission IDs are appended and flushed to `jobs.tsv`. An uncertain `sbatch`
response preserves `submission_in_progress.json` and blocks automatic retries,
so a network failure cannot silently duplicate searches. Inspect Slurm before
reconciling such a marker. A verified partial submission may be continued with
`submit --resume-submit`; that option is not a request to resubmit completed
components or repair failed jobs.

Task resumes require explicit `run --task TASK_ID --resume` inside a matching
Slurm allocation. A verified `SEARCH_DONE.json` checkpoint reuses the saved
native candidate and avoids repeating a completed 72-hour search. A search
interrupted before that checkpoint cannot be claimed complete. Lock files left
by a killed process require checking Slurm before manual reconciliation.

## Local validation

The unittest harness exercises real tiny native HROCH searches, saved-model
restoration, both existing coefficient optimizers and all reference regressors.
It also checks dataset isolation, target-independent fallback, frozen source
verification, complete collection, train/test metadata and uncertain-submission
handling. Reduced settings are explicitly marked smoke tests and cannot be
submitted as production. Passing smoke tests does not establish production
runtime or completed scientific results.

Run the checks from the repository root:

```bash
python -m unittest discover -s tests -p test_all_mcc_rowwise_lodo.py -v
```

The tests use isolated temporary studies and explicit reduced smoke settings;
they do not submit Slurm jobs. They also verify that generated worker commands
use this module's new path and that the bundled reference parameters match
their historical source. A production study freezes these source paths and
hashes during preparation; keep them stable throughout its execution.
