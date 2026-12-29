# Descriptor robustness: code permutations and ablations (Job 3)

Status: production completed (194 tasks). The measured-tree node comparison
is also available from the train-only leakage audit. The historical commands
below describe the original execution; see [publication verification](publication-release.md).

## SFTP and execution

Upload `src/experiments/descriptor_robustness/`, excluding `__pycache__`, to the
same relative path on the existing server checkout. The all-MCC package,
historical reference settings, coefficient-recalibration modules, capped
descriptor helper and latest fallback helper are existing dependencies from
Jobs 1 and 2. No environment update is required.

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python -m src.experiments.descriptor_robustness.evaluate_codes prepare
python -m src.experiments.descriptor_robustness.evaluate_codes submit
```

Preparation is read-only with respect to the input tables and existing studies.
It freezes a new protocol, permutations, split row IDs, parameter sources,
code/package fingerprints and a capped copy of the input. Actual fits execute
under Slurm. The default destination is
`src/outputs/codes/descriptor_robustness_revision/`.

Submission creates two arrays and an after-success collector. There are 194
task executions, 97 assigned to each node, with one CPU and 4 GiB per fit task.
The collector requests one CPU and 16 GiB for up to four hours, allowing it to
verify and combine approximately 3.7 million held-out prediction rows.
Concurrency is 30 on case-hpc and 31 on tars-hpc. These limits preserve room
for Job 1's already scheduled 33/32 LODO refits, even if they become runnable
while this experiment is still executing. The native search and its dependent
LODO refits do not overlap. The new arrays have lower scheduling priority
(`--nice=1000`) and do not change existing jobs or dependencies.

An initial maximum of 61 descriptor tasks runs concurrently; the workflow does
not reserve every currently unused CPU for 72 hours. Its concurrency remains
compatible with the later Job-1 phase. Further arrays must account for both
workflows before submission; do not stack another independent full-node budget.

To inspect once:

```bash
python -m src.experiments.descriptor_robustness.evaluate_codes status
squeue -u "$USER" -o "%.18i %.36j %.12T %.12M %R"
```

Use `submit --dry-run` after preparation to preview requests without submitting.
An existing ledger is preserved. `submit --resume-submit` continues a verified
partial submission; an uncertain sbatch response blocks automatic retries using
`submission_in_progress.json`. Inspect Slurm before reconciling such a marker.
Explicit task recovery is `run --task TASK_ID --resume` inside a matching Slurm
allocation. Completed task outputs are verified before being reused.

## Fixed scientific scope

Both populations, MCC > 0 and all MCC runs, use the historical histogram-
stratified 80/20 row-wise split with seed 42. Every variant of a population uses
exactly the same training/test row IDs. This is a fixed-structure, historical-
configuration sensitivity experiment; it does not replace the clean grouped
discovery evaluation in Job 2. No new hyperparameter or symbolic structure
search is performed, and no variant is chosen using its test results.

| Variant | Fitted models | Fixed change |
|---|---|---|
| Original | HROCH DE/EGWO, RF, GB | Matched control, same fit budgets |
| 30 model-type code draws | HROCH DE/EGWO, RF, GB | Bijection of codes 0-4, shared across training/test |
| 30 regularization code draws | HROCH DE/EGWO, RF, GB | Bijection of codes 0-4, shared across training/test |
| 30 inference-complexity draws | HROCH DE/EGWO, RF, GB | Bijection of the two existing codes |
| Four one-hot variants | RF, GB | Each of the three code columns separately, then all three jointly |
| Split contrast | HROCH DE/EGWO | The eight-parameter equation described below |
| Capped processing units | HROCH DE/EGWO, RF, GB | Existing target-free capped formula and original log transform |

The 97 variants per population comprise one original, 90 code draws, four
one-hot variants, one split-contrast variant and one capped variant. Different
families intentionally fit different applicable models. A task may contain
multiple fits; 194 tasks are not 194 single models.

Mappings change category labels, not observations. Thirty draws need not be
distinct; the inference-complexity column has only two possible mappings.
Retain repeated and identity draws and record the number of unique mappings.
Report these as code-sensitivity results rather than 30 independent labelings
or a randomization p-value.

Fixed HROCH fits reuse the historical OBLESA initialization and DE/EGWO settings
(population 30, 100 iterations, seed 42, original six-coefficient bounds).
Reference hyperparameters are reused unchanged from the all-MCC package.
OneHotEncoder fits on training rows only and ignores unseen test categories.

The prespecified split-contrast variant replaces every occurrence of
`x13 - x15` with `g*x13 + h*x15`, sharing g/h across occurrences. All original
six constants and the two new weights are fitted on training rows only.
The new weights start at g=1, h=-1, exactly nesting the original equation;
their bounds are [-10,10] for each, allowing either sign. Original coefficient
bounds and optimizer budgets remain matched to the control. This is a clearly
defined eight-parameter relaxation of the shared contrast, not a discovery
search. It does not by itself establish a causal or curvature interpretation.

The approved training-mean nonfinite fallback applies to every model. Only
nonfinite outputs trigger replacement; finite extremes are preserved. Primary
metrics use all test rows, raw and training-range-clipped; secondary finite-only
metrics are explicitly optimistic. The policy was fixed before these fits,
after originating in the Job-2 amendment. Coefficients and configurations are
not changed in response to test behavior.

## Outputs and outstanding work

`results/` contains the requested `permutations.csv`, `onehot.csv`,
`term_split.csv` and `proc_units.csv`, with method, variant, population,
prediction mode, R2, MAE, fractional sMAPE and fitted coefficient fields.
`metrics.csv` includes primary and optimistic secondary results. Additional
files retain held-out row predictions, fallback rates by variant/dataset,
mapping counts, model settings/coefficients and a completion manifest.
Collection verifies hashes, exact row/target identities, training provenance,
fallback means and clipping bounds before reporting completion.

**The real fitted tree node counts on ten datasets remain outstanding.** The
capped-formula comparison does not complete that separate Job-3 requirement.
The leakage experiments in Job 4 and ranking/noise/sensitivity in Job 5 also
remain separate. No completed-result claim is made by having these scripts.

## Job-4 preparation in parallel

`src/experiments/leakage_audit/selected_datasets.json` freezes ten datasets before
new leakage outcomes: five telecom/network-security and five other datasets,
with different class counts, at most 100,000 rows/100 columns and all 25
historical size/seed combinations. Selection uses inventory/class-count metadata
and configuration keys, not MCC or predictor scores. The declaration includes
the selection rule and raw input hashes. Preserve it for subsequent experiments.

Upload `src/experiments/leakage_audit/`, excluding `__pycache__`, and run:

```bash
python -m src.experiments.leakage_audit.check_inputs
```

This lightweight raw-file/hash/header check can run on the login node. It does
not train or calculate new MCCs. `LEAKAGE_INPUTS_READY: 10/10` verifies input
availability only; the Job-4 training/preprocessing/frozen-predictor workflow
still needs implementation. `--output-dir PATH` optionally saves the checked
input manifest and predeclared `datasets.txt` in a fresh directory.

## Local checks

```bash
python -m unittest discover -s tests -p test_descriptor_robustness.py -v
python -m unittest discover -s tests -p test_leakage_inputs.py -v
```

Real reduced fits cover every descriptor-variant family. The tests verify
code mappings, nested contrast arithmetic, held-out isolation for one-hot
encoding/targets, collection coverage, source integrity, compatible scheduling
and prevention of duplicate submissions. Smoke studies cannot be submitted as
production and provide no production runtime estimate.
