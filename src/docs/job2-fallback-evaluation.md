# Job-2 supervisor-approved fallback evaluation

Mário Antunes approved Option 2 on December 22, 2026: replace a nonfinite
prediction with the mean MCC of the corresponding **outer-training fold and
population**. This includes inner training and inner validation, excludes outer
test targets, and preserves every finite original raw prediction. The existing
outer-training-range clipping policy is retained and both raw and clipped
metrics are reported.

The same prediction-validity rule applies to all ten DEAP selections, both
HROCH descriptor variants and every reference method. No operators are
protected. Expressions, fitted constants and selected configurations are reused.
There is no candidate reselection, optimization, evolutionary search or model fit.

## Server execution

Copy only `tools/evaluate_job2_fallback.py` into the server's `tools/` directory.
Frozen code, input files, installed packages and the original study JSON must
remain consistent with their recorded fingerprints.

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python tools/evaluate_job2_fallback.py --study-dir src/outputs/grouped_cv/job2_revision
```

The default derived destination is:

```text
src/outputs/grouped_cv/job2_revision/derived_evaluations/outer_training_mean_fallback_v1/
```

The helper validates every completed task and source artifact. It restores
DEAP predictors from the saved candidate source and saved coefficients, checking
their identities and equation against the original completed searches. Failed
selectors are eligible only if they have saved fit artifacts and the exact
recorded nonfinite-test-prediction error. Other unexplained task failures stop
collection; missing predictions are never treated as numerical failures.

Completed methods reuse their saved predictions. Their row IDs, identities,
targets, clipping bounds and method metadata are checked against the frozen
splits. The fallback is applied uniformly to their nonfinite outputs if present.
For the currently failed DEAP selectors, original raw predictions are replayed
from the saved expressions and coefficients. Native/model pickle files are
hashed for provenance but never unpickled by this helper.

No Slurm jobs are submitted, canceled or altered. This collects a separate,
amended evaluation; it does not manufacture DONE markers for the original strict
study or release its blocked collector. The original monitor can therefore still
show those strict-protocol failures. **`FALLBACK_EVALUATION_COMPLETE` and the new
`completion.json` indicate completion of the approved derived evaluation.**

## Outputs

| File | Purpose |
|---|---|
| `oof_predictions.csv` | Complete held-out coverage for every method, with original raw output, effective raw/clipped predictions, fallback flag/value and original output status |
| `metrics_primary_fallback.csv` | Main results: every held-out row, including substituted predictions, per fold and pooled |
| `metrics_secondary_finite_only_optimistic.csv` | Secondary results: originally finite rows only; explicitly optimistic, with exclusion counts |
| `failure_rates.csv` | Counts and percentages of substitutions per method, descriptor, population, fold and pooled |
| `failure_rates_by_dataset.csv` | Dataset-level rates, shares and cumulative concentration of substitutions |
| `failure_concentration.csv` | Affected dataset counts, top-one/top-three shares and number of datasets covering 95% of substitutions |
| `metric_numerical_audit.csv` | Metric rows recomputed with Decimal, including method/fold, primary/secondary status and maximum prediction magnitude |
| `selected_models.json`, `expressions.txt` | Original selected configurations, expressions and fitted coefficients, plus the training-derived fallback references |
| `candidate_scores.csv`, `convergence.csv` | Preserved search evidence aggregated from original artifacts, when traces are available |
| `report.md` | Primary results, failure rates, dataset concentration and secondary optimistic tables |
| `reporting_text.md` | Explicit disclosure wording for the article and response to reviewers |
| `protocol_amendment.json` | Approval, amended rule, unchanged scientific choices and primary/secondary reporting roles |
| `completion.json` | Final completion marker, original study fingerprint, helper hash, source/output hashes and counts |

In prediction files, `y_pred_original_raw` retains NaN/infinity, while
`y_pred_raw` and `y_pred` contain the effective raw and clipped fallback outputs.
`evaluation_policy=outer_training_mean_fallback_v1` distinguishes the amended
results. The original method labels remain available for coverage checks.

An empty finite-only subset has unavailable metrics and an explicit status;
its errors are never fabricated as zero. A single-row subset has an undefined
R². Very large but finite predictions are retained, as approved. Float64
arithmetic can overflow while squaring/summing their errors or computing sMAPE.
When a metric calculation returns a nonfinite value, the helper recomputes the
same metrics from the same binary64 inputs with standard-library Decimal at
80-digit precision. It retains the existing sklearn constant-target convention.
No additional predictions are substituted, clipped or discarded by this step.

If the resulting mathematical metric exceeds float64 range, its CSV value is
finite scientific-notation text, rather than infinity or a saturated number.
`metrics_backend`, `metrics_outside_float64_range` and `metric_status` identify
these cases. Read metric columns as strings when importing such CSV files into
software that otherwise forces binary64 (for example `pd.read_csv(path,
dtype={"R2": str, "MAE": str, "sMAPE": str})`). Extremely negative raw R² values
are meaningful evidence of poor predictions; they must not be hidden by clipping
the metric. Raw and the originally prescribed training-range-clipped prediction
metrics remain separately reported.

Dataset concentration is reported separately for each method, descriptor and
population. Positive/all populations overlap, so their row counts should not be
interpreted as independent observations. A low overall failure rate can conceal
concentration in a small number of held-out datasets.

The report explicitly states that the rule was added after observing outer-test
failures and that failure rates are a result about expression generalization.
Neither the fallback value nor its trigger uses test targets.

## Reruns and interrupted output

A rerun verifies a completed destination and returns `ALREADY_COMPLETE_AND_VERIFIED`.
It never overwrites it. If a partial destination exists, preserve it and use a
fresh destination, for example:

```bash
python tools/evaluate_job2_fallback.py \
  --study-dir src/outputs/grouped_cv/job2_revision \
  --output-dir src/outputs/grouped_cv/job2_revision/derived_evaluations/outer_training_mean_fallback_v1_retry
```

## Local verification

```bash
python -m unittest discover -s tests -p test_job2_fallback.py -v
```

The integration test supplies all 120 frozen task identities, all 65 datasets,
both populations and 90 saved prediction models. It checks fallback recovery
for DEAP and another method, complete out-of-fold coverage, source preservation,
idempotency, dataset concentration, primary/secondary metrics and rejection of
unexplained failures or changed selected configurations.
