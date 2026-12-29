# Meta2Perf: tabular-classifier performance modeling

Research code and experimental evidence for **Exploring Tabular Classifier
Performance from Dataset and Algorithm Descriptors with Symbolic Regression**.

This repository studies whether MCC can be estimated from 12 dataset
meta-features and seven algorithm descriptors, using symbolic regression
(HROCH and DEAP) and reference meta-regressors. The derived meta-dataset has
25,836 observations from 65 datasets and 16 classifiers, of which 23,323 have
positive MCC. This revision retains both populations.

## Main results: nested dataset-grouped evaluation

The primary generalization experiment uses five outer folds of 13 datasets
each. All samples, seeds and classifiers of a dataset remain in the same
fold. Symbolic structure selection occurs on inner-training/validation
datasets, with coefficients refit on outer training only. Reference regressors
use grouped inner cross-validation. No held-out MCC is used for model selection.

Pooled outer-test metrics with the training-range clipping policy:

| Method | Positive MCC R² | Positive MCC MAE | All MCC R² | All MCC MAE |
|---|---:|---:|---:|---:|
| HROCH (original) | 0.254 | 0.198 | 0.257 | 0.222 |
| HROCH (capped) | 0.305 | 0.183 | 0.320 | 0.218 |
| DEAP | 0.274 | 0.186 | 0.365 | 0.205 |
| Random forest | 0.374 | 0.183 | 0.409 | 0.209 |
| Gradient boosting | 0.405 | 0.175 | 0.448 | 0.200 |

See the [complete grouped comparison](src/outputs/revision_assessment/20261227/grouped_regression_clipped.csv)
for all models. Gradient boosting has the strongest pooled R² and lowest
MAE in both populations among the grouped reference and symbolic methods
shown here. Symbolic regression offers explicit fitted expressions, not a
claim of superior predictive accuracy. The conditional fixed-expression LODO
results are reported separately and are not an independent structure-discovery
validation.

For the grouped evaluation, a post-hoc numerical fallback replaces nonfinite
predictions with the mean MCC of the corresponding outer-training population,
without changing the original selected structures, coefficients or configurations.
Only DEAP required replacements: 271/23,323 (1.162%) and 281/25,836 (1.088%).
Complete-coverage results are primary; finite-only metrics are explicitly
optimistic. Both raw and clipped metrics are retained, including extreme finite
DEAP predictions. See [the documented amendment](src/docs/job2-fallback-evaluation.md).

## Completed experiments

| Study | Protocol / implementation | Published results |
|---|---|---|
| 1 — all MCC, including nonpositive | [Row-wise and conditional LODO](src/docs/all-mcc-evaluation.md) | [Metrics](src/outputs/mcc_all/job1_revision/results/metrics.csv) |
| 2 — nested grouped evaluation | [Grouped protocol](src/docs/grouped-evaluation.md) | [Primary metrics](src/outputs/grouped_cv/job2_revision/derived_evaluations/outer_training_mean_fallback_v1/metrics_primary_fallback.csv) |
| 3 — descriptor robustness | [Permutations, ablations and capped descriptor](src/docs/descriptor-robustness.md) | [Metrics](src/outputs/codes/descriptor_robustness_revision/results/metrics.csv) |
| 4 — train-only preparation audit | [Ten-dataset leakage audit](src/docs/train-only-leakage-audit.md) | [Paired preprocessing summaries](src/outputs/leakage/train_only_revision/results/preprocessing_summary.csv) |
| 5 — model selection | [Ranking, noise and sensitivity](src/docs/ranking-noise-sensitivity.md) | [Ranking summaries](src/outputs/ranking/revision/results/summary.csv) |
| 5 — exploratory Pareto | [Validation-selected error/complexity](src/docs/pareto-front.md) | [Error/complexity](src/outputs/pareto/operon_array_layout_v1/results/error_complexity.csv) |

Historical row-wise and fixed-structure LODO artifacts remain available for
comparison; they are not the primary revised evidence.

## Reproduce the reported numbers

GitHub contains the source, prepared meta-dataset, fixed fold mapping, concise
results and SHA-256 evidence index. The companion full reproducibility archive
also contains the large prediction tables and frozen grouped provenance needed
to recalculate the paper's metrics and regenerate its figures and tables.
Read [the publication and verification guide](src/docs/publication-release.md)
and [output index](src/outputs/README.md).

From the repository root, using the production-compatible Python environment
(Python 3.14; the production configuration records the exact versions):

```bash
python -m venv .venv
# Linux:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tools/validate_repository.py
python tools/prepare_publication_release.py verify --scope github
```

After extracting the full reproducibility archive, run from its root:

```bash
python tools/prepare_publication_release.py verify --scope full
python tools/audit_manuscript_evidence.py --output verification/numeric_audit.json
python tools/build_revision_manuscript_assets.py --output-dir verification/manuscript_assets
```

The above does not launch model searches. The original Slurm workflows remain
available under `src/experiments/`. Full reruns, including searches and the
train-only base-classifier audit, require the original data and appropriate
compute resources; see the linked protocols. Third-party raw datasets are not
redistributed; each dataset's README gives its source. The optional native
Operon experiment uses `requirements-pareto.txt` separately.

## Citation

See [CITATION.cff](CITATION.cff). Cite the manuscript and the exact archived
release used. No new license is assigned by this revision.
