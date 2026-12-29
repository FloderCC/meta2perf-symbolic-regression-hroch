# Recovering categorical-missing preparation failures in Job 4

## Observed failure

The first production run submitted jobs 23475-23480 and reports 226 completed
task records, 25 failed preparations and 4,000 unstarted classifier tasks.
Classifier arrays and the collector are blocked by `DependencyNeverSatisfied`.

A local check of all 250 raw preprocessing units reproduces exactly 25 failures
on World Air Quality Index by City and Coordinates. Pandas 3 preserves missing
values in `astype(str)`; sorting the resulting unique Country levels mixes
strings and floating missing values, raising a TypeError. The original UNAC
smoke harness did not cover this case. Server logs must confirm the same error;
the recovery helper checks them and rejects unrelated failures.

## SFTP and execution

Upload only the new
`src/experiments/leakage_audit/recover_preparation_failures.py` to its matching
server path. Preserve the existing runner/preprocessing source fingerprints.

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python -m src.experiments.leakage_audit.recover_preparation_failures
```

The command above is read-only. To recover confirmed eligible failures:

```bash
python -m src.experiments.leakage_audit.recover_preparation_failures --submit
python -m src.experiments.leakage_audit.evaluate_train_only status
```

The helper verifies original input/code/package fingerprints, all completed
artifacts, and the precise failed task identities, sorting source line and
TypeError. The original reference/preparation allocations must no longer be
live. Any original downstream jobs still queued must match the study's ledger,
user and names, and be pending with `DependencyNeverSatisfied`.

For this run, five new submissions are expected: two arrays retrying the failed
preparations only, two replacement classifier arrays depending on those new
arrays, and a replacement collector. The completed RF and successful
preparations are retained. The original blocked classifier arrays 23478/23479
and collector 23480 are cancelled only if still confirmed blocked, after all
replacements have been recorded. No Job-1 or unrelated job is selected.

New IDs, preserved-task hashes, helper identity and retirement records are
saved in `src/outputs/leakage/train_only_revision/recovery/categorical_missing_v1/`.
Uncertain sbatch responses preserve a marker and block duplicate submissions.
`--resume-submit` continues a verified partial submission; reconcile uncertain
responses with Slurm first. Completed records are verified and reused.

## Executed implementation

The compatibility correction runs in the repair worker's process only. The
frozen source and study fingerprint remain unchanged. Repaired
`preprocessing.json` files record the patch ID, helper path/hash, original
preprocessing hash, scope and learned markers. The ordinary task manifest hashes
that record and its arrays before writing DONE last. Later classifier jobs use
these verified arrays under the original fixed model settings.

- Missing categories observed in training receive a distinct final code,
  matching historical LabelEncoder behavior on missing labels.
- Missing/other categories first seen in testing retain the unknown code -1.
- Literal `nan` strings remain distinct from missing values. Internal marker
  collisions cannot turn real unseen labels into learned missing categories.
- Numeric imputation, identity scaling, sampling, row identities, target
  encoding, meta-feature extraction and model settings remain unchanged.
- Previously working inputs preserve their transformed arrays and recorded
  preprocessing state exactly.

This is an implementation correction before new classifier outcomes; it does
not choose a model or change settings from test scores, nor change the approved
model-output fallback policy. Preserve the recovery manifest and preprocessing
records with published artifacts. The legacy source is retained to verify this
specific study. A later integrated implementation should use a new fingerprint
while retaining this source version and helper for reproducing this run.

## Validation

```bash
python -m unittest discover -s tests -p test_leakage_preparation_recovery.py -v
```

Tests reproduce the failure on all 25 actual training partitions, recover a
real World metadata task under its original frozen fingerprint, verify literal
and missing-label handling, preserve working inputs, reject unrelated errors
and running predecessors, check new dependencies and guard uncertain retries.
Passing local tests does not establish a production recovery submission.
