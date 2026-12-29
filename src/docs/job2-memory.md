# Live memory when sstat reports empty RSS fields

`tools/job2_memory.py` prints one snapshot and exits. Empty `sstat` metrics do
not establish zero memory consumption; the script instead reads the Linux
memory controller directly for this user's running `j2_` jobs.

Copy only this new helper to the server's `tools/` directory, then run:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python tools/job2_memory.py
```

The helper requests one **separate diagnostic allocation per occupied node**:
one physical CPU, 512 MiB, and at most one minute. Requests exit if resources
are unavailable within five seconds. They never attach a new step to an
existing training allocation, cancel/requeue/update training jobs, or alter
study files, limits or packages. No files are transferred to the compute
nodes: Python probe code is supplied through standard input. Probe jobs use
`job2_memory_probe`, outside the study's `j2_` naming prefix.

The probe scans only processes owned by the current user, maps them to job
cgroups, and reads each job's parent counter once. This includes the parent
and worker processes without summing duplicate per-process RSS. It supports
legacy `job_<ID>` paths and newer Slurm SLUID paths, with both cgroup v1 and v2
memory controllers. For SLUID paths, process environments are inspected only
to extract the Slurm job identifier; other environment values are never output.

- **Current GiB:** `memory.current` in v2 or `memory.usage_in_bytes` in v1.
- **Peak GiB:** `memory.peak` in v2 or `memory.max_usage_in_bytes` in v1,
  when the kernel exposes a readable counter.
- **Reserved:** the job's live Slurm memory request, for comparison.

These are cgroup memory charges, including workers, page cache and kernel
memory. They are not a sum of process RSS or a PSS measurement. The peak
belongs to the current allocation, not previous failed allocations. `N/A`
means unavailable or unreadable, not zero. Diagnostic jobs finish after the
snapshot; there is no automatic refresh.

Verification:

```bash
python -m unittest discover -s tests -p test_job2_memory.py -v
```
