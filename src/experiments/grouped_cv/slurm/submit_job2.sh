#!/usr/bin/env bash
# Freeze and submit supervisor Job 2 on case and tars.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../../../.." && pwd)
cd "$repo_dir"
for script in task.sbatch baseline_array.sbatch collect.sbatch; do
  bash -n "$script_dir/$script"
done
python_bin="$repo_dir/.venv/bin/python"
[[ -x "$python_bin" ]] || { echo "Missing root project environment: $python_bin" >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
unset META2PERF_GROUPED_TRAINING_INPUT
exec "$python_bin" -m src.experiments.grouped_cv.submit "$@"
