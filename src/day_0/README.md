# Day 0: supervisor deliverables and one Slurm timing job

Day 0 provides the 65-dataset inventory, seconds per generation for one final DEAP configuration on one node, descriptor-code assignments and server raw-data availability.

## Files

| Location | Contents |
|---|---|
| `to_mario/datasets.csv` | Dataset names, proposed domains and original CSV row counts |
| `to_mario/descriptor_codes.md` and `.csv` | Manual assignments for model type, regularization and inference complexity |
| `to_mario/deap_timing.md` and `.csv` | Measured timing of one final configuration on one node |
| Local server-availability report (not distributed) | Raw-data availability verified on that same node |
| `materials/` | Local audit and source-count provenance |
| `code/` | Day-0 inventory, benchmark, submission, monitoring and collection utilities |

Fold generation is now a separate pipeline stage: `src/pipeline/create_folds.py`, with the assignment in `src/outputs/folds/folds.csv`. See `src/docs/reproducibility.md` for the protocol. The previous size/domain-based proposal is superseded.

## One configuration, one node

The submission script launches one job on `case-hpc` by default. It uses final configuration 02: population 2,500, OBLESA initialization, constants [-50, 50] and a 400-node limit. The benchmark measures 100 actual generations; the first 10 are excluded from steady-state statistics and initialization is timed separately.

The request uses 63 physical cores, leaving one of the indicated 64 cores unused. `--hint=nomultithread` selects one hardware thread per core. Each evaluation worker is pinned to one logical CPU on a distinct physical core, with one BLAS/OpenMP thread per process. Memory is 32 GB and the time limit is 24 hours.

`tars-hpc` is an alternative, selected with `DAY0_NODE=tars-hpc` instead of case. A single invocation never submits both nodes. Day 0 does not include a comparison between nodes.

## Project environment

From the repository root on the server, using Python 3.12 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r src/day_0/code/requirements.txt
export DAY0_PYTHON="$PWD/.venv/bin/python"
```

The root `.venv` serves the whole project. All 65 raw CSVs must be available under `src/datasets/<name>/`; Git does not distribute them. The timing benchmark uses `src/outputs/metadataset/archived/meta_dataset.csv`. Fold creation separately uses `dataset_metafeatures.csv`.

## New submission, only when another execution is needed

```bash
bash src/day_0/code/submit_day0.sh
```

The script checks the allocation with `sbatch --test-only` and submits one job. IDs are recorded in `src/day_0/results/jobs_<timestamp>_<pid>.tsv`. Reuse an existing valid case result rather than launching a duplicate.

The job first audits the 65 CSVs and then measures DEAP. It records per-generation times, summary statistics, tree sizes, settings, versions, topology and affinity. Checkpoints are written every 100 generations and on completion. Estimated 5,000- and 2,500-generation runtimes are projections, not measured full runs. Benchmark expressions and caches must not initialize the grouped experiments.

## Monitoring and collection

```bash
squeue -u "$USER"
python -m src.day_0.code.monitor_day0
```

The monitor follows one node; legacy two-job ledgers select case by default. Select tars with `DAY0_NODE=tars-hpc` if needed. An unavailable `sacct` service does not prevent file-based progress or `squeue` status queries.

Results are in `src/day_0/results/<node>/<job_id>/inventory/` and `benchmark/`. Logs are in `src/day_0/results/logs/`. A job-level `DONE` marker is written last, after both the audit and benchmark succeed; `FAILED` records a job error.

For the completed case run:

```bash
.venv/bin/python -m src.day_0.code.collect_day0 \
  --node case-hpc --run-dir src/day_0/results/case-hpc/20939
```

The collector validates one completed run and writes the English deliverables in `to_mario/`, with one row in `deap_timing.csv`. It neither requires nor averages results from the other node.

## Inventory conventions and checks

The proposed binary domains contain 15 telecom/network datasets and 50 other datasets. Android-malware application datasets NATICUSdroid and TUNADROMD are included in `other`. Original CSV row counts precede the one-million-row sampling cap. Descriptor mappings are extracted from the implementation and checked against the meta-dataset.

```bash
python -m unittest src.day_0.code.test_day0 src.day_0.code.test_monitor_day0 -v
```

These checks do not submit jobs or produce reportable timing measurements. Day-0 utilities do not launch the later 72-hour searches.
