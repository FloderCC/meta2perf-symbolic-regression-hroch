#!/usr/bin/env bash
#SBATCH --partition=cpuPartition
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=02:00:00

set -euo pipefail
cd "$1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONUNBUFFERED=1
srun --ntasks=1 --cpus-per-task=1 --hint=nomultithread --cpu-bind=threads \
  "$2" -m src.experiments.grouped_cv.collect --study-dir "$3"
