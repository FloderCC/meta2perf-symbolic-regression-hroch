# Ranking, baselines, noise reference and DEAP sensitivity (Job 5)

This analysis uses stored predictions; no estimator is trained, expression
chosen or coefficient refitted. Historical fixed-structure LODO, historical
row-wise and nested grouped results retain separate protocol/population labels.
The production analysis is complete. For its frozen inputs and published
outputs see [publication verification](publication-release.md).

## SFTP and execution

Upload `src/analysis/model_selection/`, excluding `__pycache__`, to the same
server location. The existing Job-2 study and approved fallback evaluation are
inputs. Historical inputs follow the supervisor plan's stored locations:

| Source | Required files |
|---|---|
| `src/outputs/model_evaluation/final/positive/lodo/hroch/` | `oof_predictions.csv`, `run_config.json` |
| `src/outputs/model_evaluation/final/positive/lodo/deap/` | `oof_predictions.csv`, `run_config.json` |
| `src/outputs/model_evaluation/final/positive/lodo/references/` | `oof_predictions.csv`, `run_config.json` |
| `src/outputs/model_evaluation/final/positive/rowwise/` | `predictions.csv`, `split.csv` |

If absent on the server, copy these existing local artifacts to the same paths.
The complete historical `lodo/` directory is approximately 44 MiB here; the
two row-wise files are approximately 42 MiB. No new base-classifier data is
generated. Check availability before submission:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python -m src.analysis.model_selection.evaluate_rankings --check-inputs
python -m src.analysis.model_selection.evaluate_rankings --submit
```

Submission freezes the analysis settings/source hashes and schedules one
`j5_ranking_sensitivity` job on case-hpc: one physical CPU, 16 GiB, maximum four
hours. It leaves existing jobs alone and is compatible with Job 1's later LODO
arrays. Default settings are seed 42, 1,000 dataset-bootstrap replicates, 1,000
noise simulations and ten permutations per DEAP feature/fold/population.
These are analysis choices, not hyperparameter tuning. The four-hour allocation
is a limit rather than a runtime estimate.

Default run directory: `src/outputs/ranking/revision/`, with logs, frozen
configuration, submission ID and `results/`. To reproduce locally, omit
`--submit`; numerical libraries remain limited to one thread. Use a fresh
`--output-dir PATH` to change replicate counts. Existing settings/results are
verified rather than silently replaced. An uncertain submission response leaves
a marker and blocks duplicate automatic submissions.

## Ranking definition and candidate coverage

One selection task is (dataset, size, seed). Compute Spearman, Kendall tau-b,
top-1 regret and top-3 hit. Predicted score ties break by classifier label only,
never by actual MCC. A top-3 hit includes any actual maximizer. Constant targets
or predictions can make correlations undefined; retain this and the number of
finite task correlations rather than replacing them with zero.

The all-MCC source has 1,615 tasks: 1,611 have all 16 classifier outcomes and
four have 15. The positive-only population has all 16 in 791 tasks; its other
tasks have fewer because MCC <= 0 rows were removed. Report both all eligible
candidates and the complete-16 subset, with explicit counts. Never pad missing
outcomes or claim every task has 16 candidates. Positive-only selection is
conditional on successful runs and does not evaluate warning about failed runs.

Historical row-wise rankings use only held-out classifier rows within a task;
they do not simulate selecting among all 16 classifiers. This distinction is
retained in `candidate_coverage.csv`. Grouped/LODO predictions cover their
population-eligible candidate sets. Raw and training-range-clipped scores are
separate because clipping can introduce ranking ties. Effective predictions
include the approved nonfinite-output fallback; finite extremes are preserved.

## Baselines and scoring

- **Oracle:** actual MCC scores, an outcome-informed ideal reference. It is not
  constrained by model deployment clipping.
- **Uniform random:** analytic expected zero rank correlation when defined,
  expected regret, and exact top-3 hit probability including tied actual best
  classifiers. Regression R2 is not defined for a random ordering.
- **Classifier mean:** pooled mean MCC for that classifier over applicable
  training rows only. Exclude the held-out dataset for LODO, the whole held-out
  fold for grouped evaluation, or row-wise test rows for the row-wise analysis.
  Its score is constant across test tasks sharing that training partition.
- **Training mean and RF:** retained stored predictions, with training-mean
  values independently checked against the corresponding training partition.
- **Similar classifier (row-wise only):** use the nearest training classifier
  on the same dataset/size/seed. Distance uses mismatches for the six categorical
  algorithm descriptors and absolute logged processing-unit distance scaled by
  the training range (bounded at one). Ties break by training classifier label;
  no same-task training peer triggers the global training-mean fallback.

Report pooled R2 and within-dataset centred R2, subtracting each dataset mean
from both targets and predictions for scoring only. No target centring is used
for fitting or deployment. Report MAE per classifier. Metrics on extreme
finite outputs use the existing Decimal backend if float64 errors overflow.

The 95% ranking intervals resample complete original datasets, not independent
classifier rows or tasks. Means are task-weighted; medians are computed exactly
on the cluster-resampled task multiset. The same seed/cluster weights are used
for comparable groups. Finite task counts accompany undefined correlations.

## Seed variability reference

Use the all-MCC 100% subsample with complete joint five-seed/16-classifier
blocks. Retain the number of incomplete datasets excluded for missing records.
Estimate within-cell noise variance and correct the between-cell mean variance
for finite seed averaging. Simulate a seed-invariant latent score plus centred
joint-seed residual vectors, preserving correlation among classifiers sharing a
base seed. Rescale residuals to the unbiased within-cell variance.

`noise_ceiling.csv` reports the variance-based reference and simulated R2,
pooled/within-dataset Spearman and quantiles. Synthetic additive scores can
leave MCC bounds; their fraction is reported rather than silently clipped.
This is an empirical reference under a stated model, **not a universal hard
ceiling**: metafeatures and tuned classifier configurations also vary across
seeds, so some observed variation can be predictable from the available inputs.

## Held-out DEAP sensitivity

Restore the ten saved fitted Job-2 equations directly from their selected-model
JSON and first verify that they reproduce the saved original raw held-out
predictions. No candidates or constants are changed. Recompute mean/clipping
bounds from the corresponding outer-training population only.

Permutation importance is the increase in complete-coverage held-out MAE after
shuffling a feature within an outer-test fold. Report raw/clipped errors and
the original/permuted fallback counts. Negative importance remains visible;
perturbations can remove numerical pathologies rather than reveal useful
predictive signal. Scores never select a model or interpretation subset.

Finite differences use training-scale steps for the twelve data descriptors
and logged processing units. For six nominal algorithm codes, a step of one
measures only the arithmetic extension, with out-of-vocabulary perturbation
counts. These are not meaningful nominal-distance or causal effects. Derivative
summaries explicitly condition on finite original/plus/minus values and report
coverage and sign fractions. This diagnostic can support shortening the DEAP
interpretation without treating numerical instability as a substantive effect.

## Outputs and verification

`results/` contains the required `per_task.csv`, `summary.csv`, `baselines.csv`,
`noise_ceiling.csv` and `per_classifier_mae.csv`, plus candidate coverage,
training audits, pooled/centred regression metrics and protocol notes.
Sensitivity tables are available under `results/sensitivity/`, with top-level
`deap_*.csv` convenience copies. A completion manifest hashes all output files.

The analysis checks historical input lineage, exact candidate identity/target
coverage, the approved grouped output hashes and every recorded grouped source
hash. Original server paths are safely mapped into the current project root
when running on a downloaded checkout. Every source/configuration is rechecked
after analysis. A smoke run uses reduced resampling and only one outer fold per
population for sensitivity; it is marked and cannot be submitted as production.

The optional Pareto search is not performed by this script and remains a
separate conditional item. These tables also do not themselves rewrite IV-B2 or
the response to reviewers; those are Job-6/7 deliverables.

## Validation

```bash
python -m unittest discover -s tests -p test_model_selection_analysis.py -v
```

Ten tests cover target-independent tie handling and similar-classifier choice,
training-only baseline partitions, exact cluster resampling, within-dataset R2,
finite extremes, noise assumptions, safe source relocation, saved-expression
derivatives and uncertain submissions. A real-source reduced run also verified
759,627 saved prediction rows, the grouped source manifest and all analysis
phases. Production results require a full run with its completion manifest.
