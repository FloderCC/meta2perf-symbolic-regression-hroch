import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# 12 dataset-level meta-features (strictly excluding MCC and model descriptors
# so fold creation has zero target leakage and no model bias).
DATASET_META_COLS = [
    "class_ent",
    "eq_num_attr",
    "gravity",
    "inst_to_attr",
    "nr_attr",
    "nr_bin",
    "nr_class",
    "nr_cor_attr",
    "nr_inst",
    "nr_norm",
    "nr_outliers",
    "ns_ratio",
]

# Skewed / heavy-tailed features transformed before clustering/balancing.
SKEWED_COLS = [
    "eq_num_attr",
    "gravity",
    "inst_to_attr",
    "nr_attr",
    "nr_bin",
    "nr_class",
    "nr_inst",
    "nr_norm",
    "nr_outliers",
    "ns_ratio",
]


def extract_dataset_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Extract one structural profile per unique Dataset using Sample Size == 1.0."""
    required_cols = {"Dataset", *DATASET_META_COLS}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in meta_dataset: {sorted(missing)}")

    if "Sample Size" in df.columns and (df["Sample Size"] == 1.0).any():
        base_df = df[df["Sample Size"] == 1.0].copy()
    else:
        base_df = df.copy()

    # One row per unique Dataset; structural meta-features at full sample size are
    # constant per dataset, and median is robust if minor numerical differences exist.
    profile = base_df.groupby("Dataset", as_index=True)[DATASET_META_COLS].median()
    return profile.sort_index()


def transform_meta_features(profile: pd.DataFrame) -> np.ndarray:
    """Log-transform skewed features and standardize across the 65 datasets."""
    X = profile[DATASET_META_COLS].copy()
    for col in SKEWED_COLS:
        min_val = float(X[col].min())
        if min_val < 0.0:
            X[col] = X[col] - min_val
        X[col] = np.log1p(X[col])

    scaler = StandardScaler()
    return scaler.fit_transform(X)


def create_stratified_folds(
    profile: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
    refine_swaps: bool = False,
    n_swap_iters: int = 2000,
) -> pd.Series:
    """
    Partition datasets into n_folds balanced groups using Ward clustering into
    ceil(N / n_folds) strata followed by round-robin assignment.
    Optional local-search swap refinement is disabled by default for maximal
    methodological simplicity and transparency in journal benchmarks.
    """
    if n_folds < 2 or n_folds > len(profile):
        raise ValueError("n_folds must be between 2 and the number of datasets.")

    n_datasets = len(profile)
    X_scaled = transform_meta_features(profile)

    n_strata = int(np.ceil(n_datasets / n_folds))
    clustering = AgglomerativeClustering(n_clusters=n_strata, linkage="ward")
    strata_labels = clustering.fit_predict(X_scaled)

    rng = np.random.default_rng(seed)
    shuffled_indices = rng.permutation(n_datasets)

    strata: dict[int, list[int]] = {}
    for idx in shuffled_indices:
        s = int(strata_labels[idx])
        strata.setdefault(s, []).append(int(idx))

    # Largest strata first so remainders are distributed evenly across folds.
    ordered_strata = sorted(strata.values(), key=len, reverse=True)

    target_sizes = [
        n_datasets // n_folds + (1 if f < (n_datasets % n_folds) else 0)
        for f in range(n_folds)
    ]
    folds: list[list[int]] = [[] for _ in range(n_folds)]

    # Deterministic-under-seed round-robin assignment per stratum.
    rr_cursor = 0
    for members in ordered_strata:
        for idx in members:
            # Find next fold starting from rr_cursor that still has capacity
            chosen = None
            for offset in range(n_folds):
                cand = (rr_cursor + offset) % n_folds
                if len(folds[cand]) < target_sizes[cand]:
                    chosen = cand
                    rr_cursor = (cand + 1) % n_folds
                    break
            if chosen is None:
                raise RuntimeError("Could not assign dataset within target fold capacities.")
            folds[chosen].append(idx)

    if refine_swaps and n_swap_iters > 0:
        def imbalance_cost(current_folds: list[list[int]]) -> float:
            means = np.array([X_scaled[f].mean(axis=0) for f in current_folds])
            return float(np.sum(np.var(means, axis=0)))

        best_cost = imbalance_cost(folds)
        for _ in range(n_swap_iters):
            f1, f2 = rng.choice(n_folds, size=2, replace=False)
            if not folds[f1] or not folds[f2]:
                continue
            i1 = int(rng.choice(len(folds[f1])))
            i2 = int(rng.choice(len(folds[f2])))

            folds[f1][i1], folds[f2][i2] = folds[f2][i2], folds[f1][i1]
            new_cost = imbalance_cost(folds)
            if new_cost <= best_cost:
                best_cost = new_cost
            else:
                folds[f1][i1], folds[f2][i2] = folds[f2][i2], folds[f1][i1]

    assignment = np.empty(n_datasets, dtype=int)
    for f_id, ds_indices in enumerate(folds):
        for ds_idx in ds_indices:
            assignment[ds_idx] = f_id

    return pd.Series(assignment, index=profile.index, name="fold")


def audit_folds(
    df: pd.DataFrame,
    profile: pd.DataFrame,
    fold_series: pd.Series,
    n_folds: int,
) -> None:
    """Print structural balance diagnostics (no MCC used for fold selection)."""
    print("=== Fold Audit (Dataset-level, Zero Target Leakage) ===")
    print("Datasets per fold:", fold_series.value_counts().sort_index().to_dict())

    # Verify each Dataset maps to exactly one fold
    assert fold_series.index.is_unique, "Duplicate dataset entries in profile."
    assert len(fold_series) == len(profile), "Missing dataset assignments."

    # Verify group integrity on full meta_dataset if Dataset column is present
    if "Dataset" in df.columns:
        merged = df.merge(
            fold_series.rename("fold").reset_index(),
            on="Dataset",
            how="left",
        )
        n_unique_folds_per_ds = merged.groupby("Dataset")["fold"].nunique()
        assert (n_unique_folds_per_ds == 1).all(), "Dataset split across multiple folds!"
        print("Rows per fold:", merged["fold"].value_counts().sort_index().to_dict())

    print("\nMean structural meta-features per fold:")
    key_cols = ["nr_inst", "nr_attr", "nr_class", "class_ent", "inst_to_attr", "ns_ratio"]
    print(profile.groupby(fold_series)[key_cols].mean().round(2))

    print("\nKruskal-Wallis test across folds (untransformed meta-features):")
    for col in DATASET_META_COLS:
        groups = [profile.loc[fold_series == f, col].values for f in range(n_folds)]
        h_stat, p_val = stats.kruskal(*groups)
        print(f"  {col:14s}: H={h_stat:6.3f}, p={p_val:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create leakage-free dataset-grouped folds for symbolic regression meta-modeling."
    )
    parser.add_argument("--input", type=Path, default=Path("meta_dataset.csv"), help="Input CSV path")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Output directory")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of dataset folds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument(
        "--refine-swaps",
        action="store_true",
        help="Optional local-search swap refinement on standardized meta-features",
    )
    parser.add_argument("--swap-iters", type=int, default=2000, help="Swap iterations if --refine-swaps is set")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    profile = extract_dataset_profile(df)
    fold_series = create_stratified_folds(
        profile=profile,
        n_folds=args.n_folds,
        seed=args.seed,
        refine_swaps=args.refine_swaps,
        n_swap_iters=args.swap_iters,
    )

    mapping_df = pd.DataFrame({
        "Dataset": fold_series.index,
        "fold": fold_series.values,
    })
    mapping_df.to_csv(args.out_dir / "dataset_folds.csv", index=False)

    folds_json = {
        f"fold_{f}": sorted(fold_series[fold_series == f].index.tolist())
        for f in range(args.n_folds)
    }
    with open(args.out_dir / "dataset_folds.json", "w", encoding="utf-8") as fp:
        json.dump(folds_json, fp, indent=2, ensure_ascii=False)

    df_with_folds = df.merge(mapping_df, on="Dataset", how="left")
    df_with_folds.to_csv(args.out_dir / "meta_dataset_with_folds.csv", index=False)

    audit_folds(df=df, profile=profile, fold_series=fold_series, n_folds=args.n_folds)


if __name__ == "__main__":
    main()
