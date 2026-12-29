#!/usr/bin/env bash
# Submit one Day-1 fold timing job on one selected node.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../../../.." && pwd)
cd "$repo_dir"
bash -n "$script_dir/timing.sbatch"
for executable in sbatch scontrol; do
  command -v "$executable" >/dev/null || { echo "Missing $executable; run on the Slurm login server." >&2; exit 1; }
done
python_bin="$repo_dir/.venv/bin/python"
[[ -x "$python_bin" ]] || { echo "Missing project environment: $python_bin" >&2; exit 1; }
node=${FOLD_TIMING_NODE:-case-hpc}
cpus=${FOLD_TIMING_CPUS:-63}
fold=${FOLD_TIMING_FOLD:-0}
population=${FOLD_TIMING_POPULATION:-all}
configuration=${FOLD_TIMING_CONFIGURATION:-02}
generations=${FOLD_TIMING_GENERATIONS:-100}
case "$node" in case-hpc|tars-hpc) ;; *) echo "Choose case-hpc or tars-hpc" >&2; exit 1 ;; esac
[[ $cpus =~ ^[1-9][0-9]*$ && $cpus -le 63 ]] || { echo "CPUs must be in 1..63" >&2; exit 1; }
[[ $fold =~ ^[0-4]$ ]] || { echo "Fold must be in 0..4" >&2; exit 1; }
case "$population" in all|positive) ;; *) echo "Population must be all or positive" >&2; exit 1 ;; esac
case "$configuration" in 01|02|03) ;; *) echo "Configuration must be 01, 02 or 03" >&2; exit 1 ;; esac
[[ $generations =~ ^[0-9]+$ && $generations -ge 100 ]] || { echo "Generations must be >=100" >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONHASHSEED=42 PYTHONUNBUFFERED=1
unset META2PERF_GROUPED_TRAINING_INPUT
"$python_bin" -c 'import numpy, pandas, scipy, sklearn, deap, pyBlindOpt, ess, torann, tqdm, joblib, threadpoolctl'
"$python_bin" -m src.experiments.grouped_cv.time_fold --check-only \
  --fold "$fold" --population "$population" --configuration "$configuration"
result_dir="$repo_dir/src/outputs/grouped_cv/timing"
mkdir -p "$result_dir/logs"
script_args=("$script_dir/timing.sbatch" "$repo_dir" "$python_bin" "$fold" "$population" "$configuration" "$generations")
scontrol show node "$node"
sbatch --test-only --nodelist="$node" --cpus-per-task="$cpus" --chdir="$repo_dir" "${script_args[@]}"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
ledger="$result_dir/jobs_${stamp}_$$.tsv"
printf 'submitted_utc\tnode\tjob_id\touter_fold\tpopulation\tconfiguration\tworkers\tgenerations\n' > "$ledger"
job_id=$(sbatch --parsable --nodelist="$node" --cpus-per-task="$cpus" --chdir="$repo_dir" \
  --job-name="fold_timing_${node}" --output="$result_dir/logs/${node}-%j.out" \
  --error="$result_dir/logs/${node}-%j.err" "${script_args[@]}")
job_id=${job_id%%;*}
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$node" "$job_id" "$fold" "$population" "$configuration" "$cpus" "$generations" >> "$ledger"
echo "Submitted one timing job: $job_id on $node"
echo "Ledger: $ledger"
echo "Results: $result_dir/$node/$job_id"
echo "Read progress/results: $python_bin -m src.experiments.grouped_cv.report_timing"
