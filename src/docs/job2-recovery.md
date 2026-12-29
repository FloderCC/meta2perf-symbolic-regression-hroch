# Job-2 recovery after memory and shared-directory failures

## Existing DEAP allocation time limits

The December 7 queue snapshot shows 12 running DEAP jobs, IDs 21321-21332,
with roughly 71 hours elapsed and only 13 hours left of an 84-hour allocation.
Recent evolution estimates range from 22 to 160 additional hours. The 18
pending DEAP jobs, IDs 21333-21350, have the same insufficient allocation.
The current recovery helper requests 28 days for newly submitted DEAP retries,
while retaining 84 hours for HROCH and its 72-hour native search budget.
This changes allocation time only, not the frozen generation budget or protocol.

Editing a helper cannot change already submitted jobs. Extending running jobs
requires a privileged Slurm user. An administrator can extend the exact 30
DEAP allocations from that snapshot in place, preserving their processes,
outputs, dependencies and checkpoints:

```bash
for job in {21321..21350}; do
    scontrol update JobId="$job" TimeLimit=28-00:00:00
done
```

Twenty-eight days is a total allocation limit, not twenty-eight additional days.
These IDs are specific to the December 7 snapshot; verify them against the
study ledger and live queue before reusing this example at a later date.
The increased limit must be checked in `squeue`; an authorization or policy
error does not extend the allocation. Do not cancel or requeue healthy
processes to apply this change. If an extension is unavailable, inspect the
latest compatible DEAP checkpoint before arranging a resumed attempt.

## HROCH equation parsing on Python 3.13 and newer

The December 7 inspection found 14 terminated HROCH tasks with the same
`KeyError: 'equation_0_0'` in `ParsedMathModel.__init__`. HROCH 1.4.12 runs
generated function definitions with `exec(code)` and retrieves them through a
later `locals()` call. Python 3.13+ uses independent local-namespace snapshots,
so this lookup fails. Pickle restoration repeats the same incompatible pattern.

Copy **only** these two helper files to `tools/` on the server:

- `tools/recover_job2.py`
- `tools/hroch_namespace_compat.py`

Do not synchronize modified files under `src/experiments/grouped_cv/` or edit
the frozen study, installed packages, or current environment for this recovery.
From a new server terminal:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python tools/recover_job2.py --study-dir src/outputs/grouped_cv/job2_revision --submit-hroch
```

This mode recognizes only the exact HROCH namespace traceback. Before any
submission or artifact movement, it runs a tiny native search and checks parsed
predictions against native predictions, then checks a pickle round trip in the
server's current Python environment. An unsuccessful check stops recovery.
`--check-hroch` runs this check alone without querying or submitting Slurm jobs.

The fix changes only the two reviewed equation namespace sites in the new
process's memory, retaining the original class identity and all other code.
It supplies an explicit namespace to `exec` and retrieves the function from
that same namespace. The installed HROCH file and frozen implementation remain
unchanged. Every patched compute task records the patch identifier, helper and
library hashes, Python version, task, job and study identifiers in
`recovery/compatibility/`. This external record explicitly documents the
compatibility exception to the frozen implementation; it is not an unrecorded
change to the scientific search or validation protocol.

Only confirmed failed HROCH searches restart; native search state from an exited
process cannot be resumed. Failed artifacts are archived. Active HROCH jobs,
all DEAP jobs and their selectors, and completed baselines are preserved. New
HROCH retries use memory-limited lanes after reserving the existing six DEAP
lanes per node and live HROCH allocations within the 448-GiB study ceiling.
The pending collector is reconnected to known current task IDs. Unexplained
failures keep collection blocked rather than being silently resubmitted.

The six HROCH processes already running cannot acquire an in-memory fix from
another process. If left running and they fail with the same namespace error,
the `--submit-hroch` command can recover them. For explicit proactive replacement
without waiting for that failure, copy the updated `tools/recover_job2.py` and run:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch
source .venv/bin/activate
python tools/recover_job2.py --study-dir src/outputs/grouped_cv/job2_revision \
  --replace-hroch 21315 21316 21317 21318 21319 21320
```

These IDs are the six unpatched attempts in the December 7 snapshot. This mode
verifies each ID against the study's latest ledger and retrieves its Slurm batch
script. Already patched or completed attempts are preserved. Other projects,
DEAP jobs, and IDs outside the study's current HROCH attempts are rejected before
any cancellation. Adding `--dry-run` prints the scope without changing files or
cancelling or submitting jobs.

After compatibility and Slurm preflight checks pass, this explicit replacement
mode cancels only the selected unpatched jobs. **Their native searches restart
from the beginning; accumulated native search state cannot be resumed.** A
durable request in `recovery/replacements/` is written before cancellation.
Only after all selected processes disappear from `squeue` are their existing
artifacts archived and replacement searches submitted with the fix. Cancellation
that remains in progress for 60 seconds stops recovery without moving artifacts;
rerun the same command after Slurm finishes stopping the jobs. The replacement
request also lets `--submit-hroch` recover a cancelled attempt after an interrupted
replacement, without misclassifying an unrelated termination as a parser failure.

The pending collector is reconnected to replacement IDs. The other fourteen
HROCH attempts, all DEAP jobs and their selectors, and completed baselines remain
unchanged. Repeating the original replacement IDs preserves their newer attempts.
The 72-hour HROCH search budget and all seeds, inputs, descriptors, selection
and refitting settings are preserved.

Local verification uses Python 3.12 with a fresh-namespace regression test,
native prediction comparison, model serialization, and a real small-budget
frozen-worker run. The server preflight is required to validate its Python 3.14
environment before launching expensive replacement searches.

## Original infrastructure failures

The December 4 log for `deap_all_f0_02` confirms an OOM kill during OBLESA
initialization, before generation 1. The original production launcher requested
8 GiB; the successful one-fold pilot requested 32 GiB. The production request
was insufficient. No Python `FAILED` marker is guaranteed after SIGKILL, so the
original file-only monitor can label a dead process `started_unconfirmed`.

The six missing HROCH tasks have a different confirmed pre-training failure:
`FileExistsError` when `directory.mkdir(parents=True, exist_ok=True)` tried to
create the shared `tasks` parent. They did not reach model fitting. The recovery
helper recognizes this exact path/trace, prepares directories before submission,
and checks their visibility again on the compute node with retries. Arbitrary
file conflicts and tasks that already have a run manifest are not classified as
this pre-training directory failure.

Do not edit `study.json`, the fold mapping or implementation files while healthy
jobs are running: the frozen study verifies their hashes on completion.
`tools/recover_job2.py` sits outside that frozen implementation and uses the
existing worker, inputs, seeds, generations, CPU counts and resume checks.

## Inspection

Copy only the new helper into the project's `tools/` directory on the server.
From the project root and its existing environment:

```bash
python tools/recover_job2.py --study-dir src/outputs/grouped_cv/job2_revision
```

This command is read-only. It combines live `squeue` records, verified completion
markers, original/recovery ledgers and the matching attempt's stderr. It never
uses `sacct`. Missing HROCH jobs are diagnosed separately; unexplained failures
show their stderr and are not assumed to be queued or automatically retried.

## Recover both confirmed failure types

```bash
python tools/recover_job2.py --study-dir src/outputs/grouped_cv/job2_revision --submit-failed
```

The helper:

- Preserves healthy live jobs and verified completed tasks, including the 60 baseline fits.
- Retries only search attempts with confirmed OOM or the specific pre-training
  shared-directory failure, and no live Slurm allocation.
- Requests 32 GiB for recovered searches, retaining each task's original CPU count.
- Uses an external compute-node wrapper in the same helper to verify output
  directories before invoking the unchanged frozen worker. It sets the same
  Slurm partition, time limit, affinity and thread limits as the original jobs.
- Resumes compatible DEAP state in the same scope. Where no checkpoint exists,
  initialization restarts; it cannot recover computations killed before a checkpoint.
- Preserves failed HROCH artifacts in `recovery/archived/` before a fresh retry;
  a native HROCH search cannot resume its internal optimizer.
- Limits recovered DEAP searches to at most six simultaneous jobs per node through
  independent `afterany` chains, reducing that number when the conservative
  448-GiB study reservation ceiling requires it.
- Waits for any existing live DEAP attempts before starting replacement lanes.
- Replaces only this study's pending dependent selectors, using current successful
  or pending search IDs. Running selectors and unrelated projects are preserved.
- Replaces the pending collector only when every required task is complete or has
  a known live/recovered job. Unknown failures leave collection explicitly blocked.
- Records every new ID and scoped cancellation in `recovery/jobs_<timestamp>.tsv`.

Slurm's original failed dependencies do not repair themselves when a failed
prerequisite is resubmitted with another ID; the dependent tasks need new
dependencies. Changing allocation memory does not alter scientific settings or
invalidate the frozen input/code fingerprints.

`--submit-oom` remains available for recovering memory failures only. The six
pre-training HROCH directory failures require `--submit-failed`.

32 GiB is backed by the completed pilot, not a guarantee about every configuration.
If an attempt needs more memory, inspect its new log first. `--memory-gb` can
request more and `--max-deap-per-node` can lower concurrency. Memory-headroom
checks may refuse a request while HROCH reservations remain too large.

If submission is interrupted or its response is uncertain, the helper leaves
`recovery/submission_in_progress.json` and refuses another submission until the
operator reconciles that attempt with `squeue` and the ledger. It does not
silently duplicate a potentially accepted job.

Do not run the original all-study launcher again: it would duplicate healthy
work. Use the recovery helper's live inspection to follow new attempts; the old
file-only monitor cannot distinguish every Slurm termination.
