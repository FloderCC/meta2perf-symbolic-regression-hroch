# Experimental evidence

The primary results for the revised manuscript are the completed non-smoke
production studies below. The fixed, target-free [dataset mapping](folds/folds.csv)
has five folds of 13 datasets. The shared [derived meta-dataset](metadataset/archived/meta_dataset.csv)
contains 25,836 rows. All 80 collector outputs were verified against their
original completion manifests.

| Study | Results path |
|---|---|
| All-MCC row-wise/conditional LODO | `mcc_all/job1_revision/results/` |
| Nested grouped evaluation, approved nonfinite fallback | `grouped_cv/job2_revision/derived_evaluations/outer_training_mean_fallback_v1/` |
| Descriptor robustness | `codes/descriptor_robustness_revision/results/` |
| Train-only leakage audit | `leakage/train_only_revision/results/` |
| Ranking/noise/sensitivity | `ranking/revision/results/` |
| Exploratory Operon Pareto | `pareto/operon_array_layout_v1/results/` |
| Cross-study assessment | `revision_assessment/20261227/` |

The GitHub checkout holds compact collector outputs and summaries. The full
reproducibility ZIP contains **all** collector outputs, original completion
manifests, frozen configurations and recorded grouped-evaluation sources at
the same relative paths. Its [evidence index](../../release/evidence_manifest.json)
identifies each archived file and its exact SHA-256 and size.
In particular, the full ZIP is required for the large row-wise, LODO, grouped,
descriptor and Pareto prediction tables and per-task ranking data. See
[publication and verification](../docs/publication-release.md) for audit commands.

Earlier exploratory experiments and the historical positive-MCC row-wise
and conditional LODO runs remain under `model_evaluation/final/` and other
`archived/` directories. They are retained for provenance and comparisons;
they are not substitutes for the new nested grouped evaluation. The original
meta-dataset building inputs and historical SHAP outputs remain available.

Local raw-data inputs, training checkpoints, cluster logs, execution ledgers
and redundant task outputs are not automatically included in Git. Original
outputs on the researchers' machines are not deleted by these publication
rules. The full archive includes the specific frozen grouped-source files
required by the stored-prediction ranking analysis. It excludes Job-4
raw-record-level preprocessing arrays, categorical mappings and base-classifier
row predictions.
