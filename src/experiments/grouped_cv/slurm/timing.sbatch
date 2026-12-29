#!/usr/bin/env bash
#SBATCH --partition=cpuPartition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=63
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euo pipefail
repo_dir=$1
python_bin=$2
fold=$3
population=$4
configuration=$5
generations=$6
cd "$repo_dir"
node=${SLURMD_NODENAME:-$(hostname -s)}
case "$node" in case-hpc|tars-hpc) ;; *) echo "Unexpected node: $node" >&2; exit 1 ;; esac
run_dir="$repo_dir/src/outputs/grouped_cv/timing/$node/$SLURM_JOB_ID"
# Keep the Python runner's output directory empty until it starts.
trap 'mkdir -p "$run_dir"; date -u +%FT%TZ > "$run_dir/FAILED"' ERR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
unset META2PERF_GROUPED_TRAINING_INPUT
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --hint=nomultithread --cpu-bind=threads \
  "$python_bin" -m src.experiments.grouped_cv.time_fold \
  --fold "$fold" --population "$population" --configuration "$configuration" \
  --generations "$generations" --warmup 10 --workers "$SLURM_CPUS_PER_TASK" --output-dir "$run_dir"
