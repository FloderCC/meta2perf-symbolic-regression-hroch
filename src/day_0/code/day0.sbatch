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
generations=${3:-100}
cd "$repo_dir"
node=${SLURMD_NODENAME:-$(hostname -s)}
case "$node" in case-hpc|tars-hpc) ;; *) echo "Unexpected node: $node" >&2; exit 1 ;; esac
run_dir="$repo_dir/src/day_0/results/$node/$SLURM_JOB_ID"
mkdir -p "$run_dir"
trap 'touch "$run_dir/FAILED"' ERR

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export PYTHONHASHSEED=42
export PYTHONUNBUFFERED=1
export META2PERF_INPUT_SOURCE=archived

scontrol show node "$node" > "$run_dir/slurm_node.txt"
scontrol show job "$SLURM_JOB_ID" > "$run_dir/slurm_job.txt"
lscpu > "$run_dir/lscpu.txt"
lscpu -e=CPU,SOCKET,CORE,NODE,ONLINE > "$run_dir/cpu_topology.txt"
"$python_bin" --version

srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --hint=nomultithread --cpu-bind=threads \
  "$python_bin" -m src.day_0.code.prepare_day0 \
  --output-dir "$run_dir/inventory" --location cluster

srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --hint=nomultithread --cpu-bind=threads \
  "$python_bin" -m src.day_0.code.benchmark_deap \
  --output-dir "$run_dir/benchmark" --configuration 02 \
  --generations "$generations" --warmup 10 --workers "$SLURM_CPUS_PER_TASK"

# Last write only after the raw-data audit and the real benchmark both succeed.
date -u +%FT%TZ > "$run_dir/DONE"
