#!/usr/bin/env bash
# Day 0: one final configuration, one job, one selected node.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$script_dir/../../.." && pwd)
cd "$repo_dir"
for executable in sbatch scontrol; do
  command -v "$executable" >/dev/null || { echo "Missing $executable; run on the Slurm login server." >&2; exit 1; }
done
if [[ -n ${DAY0_PYTHON:-} ]]; then
  python_bin=$DAY0_PYTHON
elif [[ -x "$repo_dir/.venv/bin/python" ]]; then
  python_bin="$repo_dir/.venv/bin/python"
else
  python_bin=$(command -v python3)
fi
python_bin=$("$python_bin" -c 'import sys; print(sys.executable)')
"$python_bin" -c 'import sys; assert sys.version_info >= (3,12), "Python >=3.12 required"; import pandas, numpy, scipy, sklearn, deap, pyBlindOpt, ess, torann, tqdm, joblib, threadpoolctl'
cpus=${DAY0_CPUS:-63}
generations=${DAY0_GENERATIONS:-100}
node=${DAY0_NODE:-case-hpc}
case "$node" in case-hpc|tars-hpc) ;; *) echo "DAY0_NODE must be case-hpc or tars-hpc" >&2; exit 1 ;; esac
[[ $cpus =~ ^[1-9][0-9]*$ ]] || { echo "Invalid DAY0_CPUS" >&2; exit 1; }
[[ $generations =~ ^[0-9]+$ && $generations -ge 100 ]] || { echo "DAY0_GENERATIONS must be >=100" >&2; exit 1; }
mkdir -p "$repo_dir/src/day_0/results/logs"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
ledger="$repo_dir/src/day_0/results/jobs_${stamp}_$$.tsv"
script_args=("$script_dir/day0.sbatch" "$repo_dir" "$python_bin" "$generations")

# Fail before submitting anything if the cluster currently rejects a request.
# No automatic reduction to an old partition limit: the user authorized 63 cores.
scontrol show node "$node"
sbatch --test-only --nodelist="$node" --cpus-per-task="$cpus" \
  --chdir="$repo_dir" "${script_args[@]}"
printf 'submitted_utc\tnode\tjob_id\tcpus_per_task\tgenerations\tpython\n' > "$ledger"
job_id=$(sbatch --parsable --nodelist="$node" --cpus-per-task="$cpus" \
  --job-name="day0_${node}" --chdir="$repo_dir" \
  --output="$repo_dir/src/day_0/results/logs/${node}-%j.out" \
  --error="$repo_dir/src/day_0/results/logs/${node}-%j.err" "${script_args[@]}")
job_id=${job_id%%;*}
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$node" "$job_id" "$cpus" "$generations" "$python_bin" >> "$ledger"
echo "Submitted $node: job $job_id"
echo "Ledger: $ledger"
echo "After this job finishes, run: python -m src.day_0.code.collect_day0 --node $node --run-dir src/day_0/results/$node/$job_id"
