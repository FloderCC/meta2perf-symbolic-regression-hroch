"""Create folds.csv with the supervisor's dataset-grouped fold algorithm."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import meta_dataset_folds as algorithm
from src.experiment_config import dataset_list
from src.paths import ARCHIVED_METADATASET_DIR, OUTPUTS_DIR

DEFAULT_INPUT = ARCHIVED_METADATASET_DIR / "dataset_metafeatures.csv"
DEFAULT_OUTPUT = OUTPUTS_DIR / "folds"


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def generate(input_path, output_dir, n_folds=5, seed=42, refine_swaps=False, swap_iters=2000):
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Existing folds are preserved. Choose a fresh --out-dir: {output_dir}")
    before = sha256(input_path)
    frame = pd.read_csv(input_path)
    expected = {item[0] for item in dataset_list}
    if set(frame["Dataset"].unique()) != expected:
        raise ValueError("The input must contain all 65 configured original datasets")
    if "Sample Size" not in frame.columns or set(frame.loc[frame["Sample Size"] == 1.0, "Dataset"]) != expected:
        raise ValueError("Every configured dataset must have a full-sample profile (Sample Size == 1.0)")
    profile = algorithm.extract_dataset_profile(frame)
    if not np.isfinite(profile.to_numpy()).all():
        raise ValueError("The dataset profiles contain missing or nonfinite values")
    folds = algorithm.create_stratified_folds(
        profile=profile, n_folds=n_folds, seed=seed,
        refine_swaps=refine_swaps, n_swap_iters=swap_iters)
    mapping = pd.DataFrame({"Dataset": folds.index, "fold": folds.values})
    if len(mapping) != 65 or mapping["Dataset"].duplicated().any():
        raise ValueError("Each original dataset must have exactly one fold")
    expected_sizes = sorted([65 // n_folds + (index < 65 % n_folds) for index in range(n_folds)])
    if sorted(mapping["fold"].value_counts().tolist()) != expected_sizes:
        raise ValueError("Unexpected outer-fold sizes")
    with_folds = frame.merge(mapping, on="Dataset", how="left", validate="many_to_one", sort=False)
    if len(with_folds) != len(frame) or with_folds["fold"].isna().any():
        raise ValueError("A dataset-metafeatures row is missing its original dataset's fold")
    algorithm.audit_folds(frame, profile, folds, n_folds)
    if sha256(input_path) != before:
        raise RuntimeError("The input changed during fold creation; no outputs written")
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(output_dir / "folds.csv", index=False, lineterminator="\n")
    print(f"\nFolds generated using the supervisor's algorithm: {output_dir / 'folds.csv'}")
    print("Status: provisional, as instructed.")
    return mapping, with_folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refine-swaps", action="store_true")
    parser.add_argument("--swap-iters", type=int, default=2000)
    args = parser.parse_args()
    generate(args.input, args.out_dir, args.n_folds, args.seed, args.refine_swaps, args.swap_iters)


if __name__ == "__main__":
    main()
