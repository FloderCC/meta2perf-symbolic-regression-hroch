"""Verify downloaded revision artifacts without fitting or submitting any model.

This checks recorded identities and prediction coverage, not scientific validity
by itself. The accompanying supervisor-plan audit also reviews the protocol and
the manuscript. Original study files and their completion markers are untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from src.utils.artifact_integrity import content_fingerprint


def audit() -> dict:
    cache: dict[Path, str] = {}
    counts = {}

    def digest(path):
        path = Path(path).resolve()
        if path not in cache:
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            cache[path] = h.hexdigest()
        return cache[path]

    def load(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def verify(path, expected):
        if digest(path) != expected:
            raise ValueError(f"Recorded SHA-256 differs: {path}")

    def local_recorded_path(name):
        marker = "/meta2perf-symbolic-regression-hroch/"
        name = name.replace("\\", "/")
        if name.startswith("/"):
            if name.count(marker) != 1:
                raise ValueError("Unrecognized recorded absolute path")
            name = name.split(marker, 1)[1]
        p = (ROOT / name).resolve()
        p.relative_to(ROOT)
        return p

    studies = {
        "job1": "mcc_all/job1_revision",
        "job3": "codes/descriptor_robustness_revision",
        "job4": "leakage/train_only_revision",
        "ranking": "ranking/revision",
        "pareto": "pareto/operon_array_layout_v1",
    }
    for label, rel in studies.items():
        root = ROOT / "src/outputs" / rel
        completion = load(root / "results/completion.json")
        assert completion["complete"] is True and completion["smoke_test"] is False
        config = load(root / ("run_config.json" if label == "ranking" else "study.json"))
        fingerprint = config.pop("fingerprint")
        assert fingerprint == content_fingerprint(config), label
        assert completion.get("study_fingerprint", completion.get("run_fingerprint")) == fingerprint
        for name, sha in config.get("source_sha256", {}).items():
            verify(local_recorded_path(name), sha)
        for name, sha in completion["outputs"].items():
            verify(root / "results" / name, sha)
        task_outputs = 0
        for name, item in completion.get("source_tasks", {}).items():
            folder = root / "tasks" / name
            verify(folder / "task.json", item["task_json"] if isinstance(item, dict) else item)
            task = load(folder / "task.json")
            assert task["status"] == "complete" and (folder / "DONE").is_file()
            assert not (folder / "FAILED").exists()
            assert task["study_fingerprint"] == fingerprint
            for filename, sha in task["outputs"].items():
                verify(folder / filename, sha)
                if isinstance(item, dict):
                    assert item["outputs"][filename] == sha
                task_outputs += 1
        counts[label] = dict(collected_outputs=len(completion["outputs"]),
                             source_tasks=len(completion.get("source_tasks", {})),
                             task_outputs=task_outputs)
        if label == "job4":
            assert completion["undefined_metadata_values"] == 0

    j2 = ROOT / "src/outputs/grouped_cv/job2_revision"
    amended = j2 / "derived_evaluations/outer_training_mean_fallback_v1"
    manifest = load(amended / "completion.json")
    assert manifest["complete"] and manifest["post_hoc_protocol_amendment"]
    assert manifest["frozen_source_study_unchanged"]
    for name, sha in manifest["source_sha256"].items():
        verify(local_recorded_path(name), sha)
    for name, sha in manifest["outputs"].items():
        verify(amended / name, sha)
    config = load(j2 / "study.json")
    fingerprint = config.pop("fingerprint")
    assert fingerprint == content_fingerprint(config) == manifest["study_fingerprint"]

    folds = pd.read_csv(ROOT / "src/outputs/folds/folds.csv")
    assert len(folds) == 65 and folds.Dataset.nunique() == 65
    assert folds.groupby("fold").size().tolist() == [13] * 5
    fold_map = dict(zip(folds.Dataset, folds.fold))
    by_kind = Counter()
    for folder in (j2 / "tasks").iterdir():
        if not (folder / "run_config.json").exists():
            continue
        run = load(folder / "run_config.json")
        task = run["task"]
        kind = task["kind"]
        by_kind[kind] += 1
        if kind in ("deap", "hroch", "baseline"):
            assert run["status"] == "complete" and not run["smoke_test"]
            assert run["study_fingerprint"] == fingerprint
            assert (folder / "DONE").exists()
            for name, sha in run["outputs"].items():
                verify(folder / name, sha)
        if kind in ("deap", "hroch"):
            search = load(folder / "search_summary.json")
            assert search["validation_used_during_search"] is False
            if kind == "deap":
                c = search["actual_configuration"]
                assert search["completed_generations"] == c["max_iterations"] == 5000
                assert c["init_pop_method"] == "oblesa" and c["MAX_NODES"] == 400
                assert c["constants_range"] == [-50.0, 50.0]
                assert c["pop_size"] in (2000, 2500)
            else:
                assert search["time_limit_seconds"] == 72 * 3600
        if (folder / "selected_model.json").exists():
            selected = load(folder / "selected_model.json")
            expected = {d for d, f in fold_map.items() if f != task["fold"]}
            assert set(selected["fit_dataset_names"]) == expected, folder.name
        if kind == "baseline" and (folder / "inner_cv_datasets.csv").exists():
            cv = pd.read_csv(folder / "inner_cv_datasets.csv")
            assert cv.inner_fold.nunique() == 4
            outer_train = {d for d, f in fold_map.items() if f != task["fold"]}
            validations = []
            for _, membership in cv.groupby("inner_fold"):
                validation = set(membership.loc[membership.split.eq("inner_validation"), "dataset"])
                # The production table records validation membership only.
                # GroupKFold's matching training set is its outer-train complement.
                train_rows = membership.loc[membership.split.eq("inner_train"), "dataset"]
                train = set(train_rows) if len(train_rows) else outer_train - validation
                assert not train.intersection(validation) and train | validation == outer_train
                validations.extend(validation)
            assert set(validations) == outer_train and len(validations) == len(outer_train)
    assert by_kind == dict(deap=30, hroch=20, baseline=60, select_deap=10), by_kind

    meta = pd.read_csv(ROOT / "src/outputs/metadataset/archived/meta_dataset.csv")
    assert len(meta) == 25836 and (meta.MCC <= 0).sum() == 2513
    assert meta.Dataset.nunique() == 65
    meta["outer_fold"] = meta.Dataset.map(fold_map)
    data = pd.read_csv(amended / "oof_predictions.csv")
    assert len(data) == 442431 and data.task_id.nunique() == 90
    assert data.outer_fold.eq(data.dataset.map(fold_map)).all()
    assert data.split.eq("outer_test").all()
    assert not data.duplicated(["task_id", "row_id"]).any()
    assert np.isfinite(data.y_pred_raw).all() and np.isfinite(data.y_pred).all()
    totals, replacements = {}, {}
    for population, part in data.groupby("population"):
        base = meta.loc[meta.MCC > 0] if population == "positive" else meta
        assert set(part.row_id) == set(base.index)
        model_counts = part.groupby(["method", "descriptor"]).size()
        assert len(model_counts) == 9 and model_counts.eq(len(base)).all()
        for (fold, method, descriptor), p in part.groupby(["outer_fold", "method", "descriptor"]):
            train = base.loc[base.outer_fold.ne(fold)]
            assert set(p.row_id) == set(base.index[base.outer_fold.eq(fold)])
            np.testing.assert_allclose(p.y_true, meta.loc[p.row_id, "MCC"], rtol=0, atol=1e-14)
            np.testing.assert_allclose(p.fallback_value, train.MCC.mean(), rtol=0, atol=1e-14)
            np.testing.assert_allclose(p.clip_min, train.MCC.min(), rtol=0, atol=1e-14)
            np.testing.assert_allclose(p.clip_max, train.MCC.max(), rtol=0, atol=1e-14)
        finite = np.isfinite(part.y_pred_original_raw)
        assert part.fallback_used.eq(~finite).all()
        np.testing.assert_array_equal(part.loc[finite, "y_pred_raw"], part.loc[finite, "y_pred_original_raw"])
        np.testing.assert_array_equal(part.loc[~finite, "y_pred_raw"], part.loc[~finite, "fallback_value"])
        np.testing.assert_array_equal(part.y_pred, np.clip(part.y_pred_raw, part.clip_min, part.clip_max))
        assert part.loc[part.fallback_used, "method"].eq("DEAP").all()
        replacements[population] = int(part.fallback_used.sum())
        totals[population] = len(base)
    assert replacements == dict(all=281, positive=271)
    counts["job2"] = dict(collected_outputs=len(manifest["outputs"]),
                          recorded_sources=len(manifest["source_sha256"]),
                          actual_tasks=dict(by_kind), prediction_models=90,
                          prediction_rows=len(data), rows_per_method=totals,
                          nonfinite_replacements=replacements)
    del data

    code = load(ROOT / "src/outputs/codes/descriptor_robustness_revision/study.json")
    draws = Counter((t["population"], t["variant"].get("column")) for t in code["tasks"]
                    if t["variant"]["family"] == "permutation")
    assert len(draws) == 6 and set(draws.values()) == {30}
    counts["job3"]["permutation_draws_per_code_and_population"] = 30
    leak_root = ROOT / "src/outputs/leakage/train_only_revision"
    leakage = load(leak_root / "study.json")
    assert len(leakage["datasets"]) == 10 and len(leakage["units"]) == 250
    assert Counter(t["kind"] for t in leakage["tasks"]) == dict(freeze=1, describe=250, classify=4000)
    metadata = pd.read_csv(leak_root / "results/metafeatures.csv")
    assert len(metadata) == 3000 and metadata.train_only_finite.all()
    mcc = pd.read_csv(leak_root / "results/preprocessing_mcc.csv")
    assert len(mcc) == 4000 and mcc.dataset.nunique() == 10 and mcc.classifier.nunique() == 16
    counts["job4"]["paired_classifier_configurations"] = 4000
    counts["job4"]["finite_train_only_metafeatures"] = 3000
    rank_root = ROOT / "src/outputs/ranking/revision"
    rank = load(rank_root / "run_config.json")
    assert rank["bootstrap"] == rank["noise_simulations"] == 1000 and rank["permutations"] == 10
    summary = pd.read_csv(rank_root / "results/summary.csv")
    assert set(summary.protocol) == {"grouped_5fold", "historical_LODO", "historical_rowwise"}
    assert {"oracle", "random_expected", "classifier_mean", "similar_classifier", "training_mean"} <= set(summary.method)
    derivatives = pd.read_csv(rank_root / "results/deap_finite_differences.csv")
    assert len(derivatives) == 190 and derivatives.feature.nunique() == 19
    counts["ranking"]["finite_difference_feature_fold_records"] = 190
    pareto = load(ROOT / "src/outputs/pareto/operon_array_layout_v1/study.json")
    assert pareto["seeds"] == [42, 43, 44] and pareto["complexity_budgets"] == [8, 16, 32, 64, 128]
    curve = pd.read_csv(ROOT / "src/outputs/pareto/operon_array_layout_v1/results/error_complexity.csv")
    assert len(curve.loc[curve.prediction.eq("y_pred")]) == 30
    counts["pareto"]["reported_population_seed_cap_combinations"] = 30

    j1 = ROOT / "src/outputs/mcc_all/job1_revision/results"
    counts["job1"]["coverage"] = {}
    for name in ("rowwise", "lodo"):
        frame = pd.read_csv(j1 / f"{name}_predictions.csv")
        if name == "rowwise":
            frame = frame.loc[frame.split.eq("test")]
        assert frame.method.nunique() == 11
        assert not frame.duplicated(["method", "row_id"]).any()
        expected = 5168 if name == "rowwise" else 25836
        assert frame.groupby("method").size().eq(expected).all()
        assert not frame.fallback_used.any()
        n = frame.groupby("method").apply(lambda p: int(p.y_true.le(0).sum()), include_groups=False)
        assert n.eq(498 if name == "rowwise" else 2513).all()
        counts["job1"]["coverage"][name] = dict(methods=11, rows_per_method=expected,
                                                nonpositive_per_method=int(n.iloc[0]))
    counts["unique_files_hashed"] = len(cache)
    return dict(complete=True, model_training=False, slurm_submission=False,
                scope="Artifact integrity, realized budgets, grouped fit membership and prediction-policy coverage; see the separate protocol/manuscript audit.",
                verification_counts=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new verification JSON; existing reports are preserved")
    args = parser.parse_args()
    if args.output and args.output.exists():
        raise FileExistsError("Existing verification report is preserved")
    result = audit()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
