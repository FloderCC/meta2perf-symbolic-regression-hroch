# Job-2 progress and approximate total ETA

`tools/monitor_job2.py` reads the frozen study, latest original/recovery ledgers,
completion manifests and DEAP convergence files. One `squeue` query per refresh
retrieves live states, elapsed allocation time and remaining job dependencies.
It does not query `sacct`, submit or cancel jobs, or modify study artifacts.
Keep it outside the frozen implementation under `tools/`.

From the project root and its existing environment:

```bash
python -u tools/monitor_job2.py
```

The monitor prints one snapshot and exits. It neither clears the terminal nor
refreshes automatically. The same source can run through `python -u -` with a
quoted shell heredoc, requiring no new file on the cluster.

## Progress definitions

- **Completed tasks** is a count, including 60 baselines, 30 DEAP searches,
  20 HROCH searches, 10 DEAP selectors and the final collector. Its percentage
  is not an estimate of elapsed or remaining wall time.
- **Estimated work progress** weights tasks by estimated task duration. DEAP
  progress comes from completed generations. HROCH progress uses elapsed native
  search budget, not an observable optimizer iteration count. This estimate can
  change as observed generation times and stage durations change.
- **DEAP generations** is the measured generation count divided by the combined
  frozen generation budget, independently of the estimated work percentage.

Completion requires a matching study fingerprint and successful completion
manifest. For interactive refreshes, the monitor avoids rehashing large model
files. The final collector retains the full artifact-integrity verification.

## ETA model and limits

The total ETA follows the remaining Slurm dependency graph, including sequential
recovery lanes, parallel searches, DEAP selection/refitting and final collection.
It is the modeled critical path, not a sum of all search ETAs or merely the
largest currently running search ETA. Unknown failures, blocked dependencies,
untracked required jobs and missing generation measurements suppress the total
ETA rather than assuming success.

Each running DEAP search uses the median of its latest 20 measured generation
times, excluding the first generation's initialization interval. Waiting DEAP
tasks borrow measurements from the same configuration and worker count when
available; otherwise they use available configurations with the same worker
count. The 63-worker timing pilot is never substituted for three-worker
production measurements. Unmeasured initialization uses observed first-generation
overhead from those compatible samples.

HROCH uses the frozen 72-hour native search budget. Until production completions
provide observed stage durations, planning assumptions are 15 minutes after each
DEAP evolution, one hour after HROCH search, one hour per DEAP selector/refit and
ten minutes for collection. These are explicit heuristic allowances, not measured
timings, confidence bounds or guarantees. Completed production stages replace
those assumptions with observed medians.

Additional resource/priority queueing is unknown and excluded. Tree growth,
initialization variation and differing folds can change future generation costs.
Dates are displayed in UTC and should be treated as approximate planning estimates.

Verification:

```bash
python -m unittest discover -s tests -p test_job2_monitor.py -v
```
