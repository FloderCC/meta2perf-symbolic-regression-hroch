# Optimize pending Job-2 memory reservations

Slurm 25.11 cannot reduce a running job's memory allocation in place. This
helper leaves running allocations at their existing limits and updates only
pending jobs, preserving their IDs, commands, nodes, CPU requests, time limits,
and the frozen study configuration.

The December 7 measurements showed DEAP allocation peaks of 8.44--11.71 GiB
and HROCH peaks near 0.145 GiB. Pending requests use conservative planning
targets relative to these observations; later, unmeasured stages can consume
more memory, so these observations do not guarantee future peaks.

| Stage | Pending request | Running allocation |
|---|---:|---|
| DEAP search | 24 GiB | Preserved, currently 32 GiB |
| HROCH search | 4 GiB | Preserved, currently 32 GiB |
| DEAP selection/refit | 8 GiB | Preserved |
| Collection | 8 GiB | Preserved |

Copy `tools/optimize_job2_pending.py` and `tools/monitor_job2.py` into the
server's `tools/` directory. The previously deployed `tools/recover_job2.py`
is also required. Do not copy or edit frozen experiment implementation files.

From a new login shell, print a read-only plan once:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python tools/optimize_job2_pending.py --study-dir src/outputs/grouped_cv/job2_revision
```

Apply the pending-only optimization:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python tools/optimize_job2_pending.py --study-dir src/outputs/grouped_cv/job2_revision --apply
python tools/monitor_job2.py
```

The helper reads current IDs from this study's submission ledger, validates
the frozen fingerprint and current job identities, and temporarily holds the
pending jobs. It updates their requests and replaces operational `afterany`
chains with a new resource graph. Scientific `afterok` dependencies are rebuilt
from the frozen task identities and latest attempts, including selection and
collection. Completed prerequisites require no further dependency. Unknown
external dependencies or pre-existing holds cause the helper to stop.

Reusable memory and CPU tokens bound simultaneous **study allocations** to
448 GiB and 63 physical cores per node, counting running jobs at their existing
reservations and including finalization jobs. Token-owner dependencies enforce
the bounds even if actual durations differ from the forecast. This permits
more concurrency gradually as current 32-GiB allocations finish. Other cluster
jobs, priority, and changes in execution speed can still delay scheduling.
Running searches are never canceled, suspended, requeued, or resized.

Timing uses recent production measurements, shared with the one-shot monitor.
Printed start times and total ETAs are approximate. The helper does not change
the 5,000-generation DEAP budget, 72-hour HROCH search, seeds, or data.

Changes are recorded under `recovery/`, outside frozen inputs and code. An
update failure restores the original pending requests and dependency graph
before releasing the held jobs. If interruption prevents reconciliation, use:

```bash
python tools/optimize_job2_pending.py --study-dir src/outputs/grouped_cv/job2_revision --recover
```

Recovery finishes releasing a verified optimization or restores an unfinished
update. It never restores old memory limits onto running jobs. A lock from a
still-running recovery process is preserved; an abandoned optimizer lock is
reclaimed only on its recorded login host after checking its process has exited.

Local verification uses a simulated Slurm controller and randomized task
durations/order, including update and release failures:

```bash
python -m unittest discover -s tests -p test_job2_pending_optimization.py -v
```
