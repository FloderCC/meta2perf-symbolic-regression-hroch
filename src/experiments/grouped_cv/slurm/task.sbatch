#!/usr/bin/env bash
#SBATCH --partition=cpuPartition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
#SBATCH --time=84:00:00

set -euo pipefail
repo_dir=$1
python_bin=$2
study_dir=$3
task=$4
resume_args=()
if [[ ${5:-} == --resume ]]; then
  resume_args+=(--resume)
elif [[ -n ${5:-} ]]; then
  echo "Optional fifth argument must be --resume" >&2
  exit 1
fi
cd "$repo_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
unset META2PERF_GROUPED_TRAINING_INPUT
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --hint=nomultithread --cpu-bind=threads \
  "$python_bin" -m src.experiments.grouped_cv.worker --study-dir "$study_dir" --task "$task" "${resume_args[@]}"
