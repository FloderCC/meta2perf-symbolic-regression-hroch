"""Summarize completed revision studies without modifying any original results.

Paired regret comparisons are additional post-result diagnostics, not a new
model-selection procedure. Every numerical table retains its source hashes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.analysis.model_selection.metrics import cluster_intervals
from src.utils.artifact_integrity import atomic_json, content_fingerprint, file_sha256

JOB1 = ROOT/"src/outputs/mcc_all/job1_revision"
RANK = ROOT/"src/outputs/ranking/revision"
PARETO = ROOT/"src/outputs/pareto/operon_array_layout_v1"
DEFAULT_OUTPUT = ROOT/"src/outputs/revision_assessment/20261227"


def assess(output):
    if output.exists():
        raise FileExistsError("Existing assessment is preserved; choose a fresh --output-dir")
    sources, counts = {}, {}

    def remember(path):
        key = path.relative_to(ROOT).as_posix()
        digest = file_sha256(path)
        if key in sources and sources[key] != digest:
            raise ValueError("An assessment source changed: "+key)
        sources[key] = digest
        return digest

    def table(path, **kwargs):
        remember(path)
        return pd.read_csv(path, **kwargs)

    for label, root in (("job1", JOB1), ("ranking", RANK), ("pareto", PARETO)):
        manifest_path = root/"results/completion.json"
        remember(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("complete") is not True or manifest.get("smoke_test") is not False:
            raise ValueError("A completed production collector is required: "+label)
        config_path = root/("run_config.json" if label == "ranking" else "study.json")
        remember(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        fingerprint = config.pop("fingerprint")
        if content_fingerprint(config) != fingerprint:
            raise ValueError("A frozen configuration fingerprint does not match: "+label)
        if manifest.get("study_fingerprint", manifest.get("run_fingerprint")) != fingerprint:
            raise ValueError("Collector/configuration identities differ: "+label)
        for name, digest in manifest["outputs"].items():
            if remember(root/"results"/name) != digest:
                raise ValueError("A collected output hash does not match: "+name)
        task_outputs = 0
        for name, item in manifest.get("source_tasks", {}).items():
            path = root/"tasks"/name
            expected = item["task_json"] if isinstance(item, dict) else item
            if remember(path/"task.json") != expected:
                raise ValueError("A source task hash does not match: "+name)
            task = json.loads((path/"task.json").read_text(encoding="utf-8"))
            if task.get("status") != "complete" or not (path/"DONE").exists() or (path/"FAILED").exists():
                raise ValueError("A source task is not complete: "+name)
            if task["study_fingerprint"] != fingerprint:
                raise ValueError("A source task belongs to another study: "+name)
            for filename, digest in task["outputs"].items():
                if remember(path/filename) != digest:
                    raise ValueError("A task output hash does not match: "+name+"/"+filename)
                if isinstance(item, dict) and item["outputs"].get(filename) != digest:
                    raise ValueError("Collector/source output identities differ")
                task_outputs += 1
        counts[label] = dict(collected_outputs=len(manifest["outputs"]),
                             source_tasks=len(manifest.get("source_tasks", {})),
                             task_outputs=task_outputs)

    tables = {}
    j1 = table(JOB1/"results/metrics.csv")
    tables["job1_primary_clipped.csv"] = j1.loc[j1.scope.eq("pooled") &
        j1.prediction.eq("y_pred") & ~j1.optimistic_finite_only].copy()
    diag = table(JOB1/"results/nonpositive_diagnostics.csv")
    tables["job1_nonpositive_clipped.csv"] = diag.loc[diag.outer_fold.eq("pooled") & diag.prediction.eq("y_pred")].copy()
    rank = table(RANK/"results/summary.csv")
    tables["grouped_ranking_clipped.csv"] = rank.loc[rank.protocol.eq("grouped_5fold") & rank.prediction.eq("clipped")].copy()
    regression = table(RANK/"results/regression_metrics.csv", dtype={"R2": str, "within_dataset_R2": str})
    tables["grouped_regression_clipped.csv"] = regression.loc[
        regression.protocol.eq("grouped_5fold") & regression.prediction.eq("clipped")].copy()

    tasks = table(RANK/"results/per_task.csv")
    tasks = tasks.loc[tasks.protocol.eq("grouped_5fold") & tasks.prediction.eq("clipped")]
    comparisons = []
    for population, part in tasks.groupby("population"):
        baseline = part.loc[part.method.eq("classifier_mean")]
        for method in ("DEAP", "HROCH_original", "HROCH_capped", "RandomForestRegressor", "GradientBoostingRegressor"):
            paired = part.loc[part.method.eq(method)].merge(baseline,
                on=["dataset", "size", "seed"], suffixes=("_model", "_baseline"), validate="one_to_one")
            if len(paired) != len(baseline) or not paired.n_candidates_model.eq(paired.n_candidates_baseline).all():
                raise ValueError("A paired ranking comparison has mismatched candidate coverage")
            np.testing.assert_allclose(paired.best_actual_mcc_model, paired.best_actual_mcc_baseline, atol=1e-12, rtol=0)
            delta = paired.top1_regret_model-paired.top1_regret_baseline
            intervals = cluster_intervals(delta.to_numpy(), paired.dataset.to_numpy(), replicates=1000)
            comparisons.append(dict(population=population, method=method, reference="classifier_mean",
                definition="Model regret minus baseline regret; positive favors baseline",
                tasks=len(paired), datasets=paired.dataset.nunique(), bootstrap_replicates=1000,
                bootstrap_seed=42, analysis_scope="Additional post-result paired diagnostic; pointwise, unadjusted intervals",
                **intervals))
    tables["paired_regret_differences.csv"] = pd.DataFrame(comparisons)

    curve = table(PARETO/"results/error_complexity.csv")
    curve = curve.loc[curve.prediction.eq("y_pred")]
    tables["pareto_three_seed_summary.csv"] = curve.groupby(["population", "complexity_budget"]).agg(
        search_seeds=("search_seed", "nunique"), mean_R2=("R2", "mean"), min_R2=("R2", "min"),
        max_R2=("R2", "max"), mean_MAE=("MAE", "mean"), min_MAE=("MAE", "min"), max_MAE=("MAE", "max"),
        mean_selected_nodes=("mean_selected_nodes", "mean")).reset_index()
    importance = table(RANK/"results/deap_permutation_importance.csv")
    tables["deap_clipped_permutation_summary.csv"] = importance.loc[importance.prediction.eq("clipped")].groupby(
        ["population", "feature"]).agg(mean_MAE_increase=("MAE_increase", "mean"),
        perturbations=("MAE_increase", "size")).reset_index()

    code = ("tools/assess_revision_results.py", "src/analysis/model_selection/metrics.py",
            "src/utils/artifact_integrity.py")
    for name in code:
        remember(ROOT/name)
    for name, digest in sources.items():
        if file_sha256(ROOT/name) != digest:
            raise ValueError("A source changed during assessment: "+name)
    output.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_csv(output/name, index=False)
    atomic_json(output/"completion.json", dict(complete=True, model_training=False,
        verification_counts=counts, source_sha256=sources,
        outputs={name: file_sha256(output/name) for name in tables},
        statistical_note="Paired comparisons were added after production results; no model, seed, cap or expression is selected using them."))
    print("REVISION_ASSESSMENT_COMPLETE:", output)
    print("VERIFIED", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    assess(parser.parse_args().output_dir.resolve())
