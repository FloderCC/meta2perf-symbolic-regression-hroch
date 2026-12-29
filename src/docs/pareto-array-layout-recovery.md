# Operon writable-array compatibility recovery

## Confirmed failure and reproduced input condition

Server smoke 24527 failed during real-data `SymbolicRegressor.fit`, inside
`FitLeastSquares(y_pred, y)`, with a nanobind incompatible-arguments TypeError.
The preceding synthetic self-check had passed. Arrays 24528/24529 were blocked
and production searches were not released; collector 24530 also waited.

With numpy 2.4.4 and pandas 3.0.2, the actual all-MCC fold-0 inner-training
target is a contiguous float64 vector of length 16,316 with `writeable=False`.
The same condition was reproduced for all ten fold/population training inputs.
The synthetic target, constructed in numpy, did not have that restriction.
Nanobind array bindings without a const/read-only annotation require writable
arrays; dtype alone therefore does not explain the error message.
See the [official array-binding documentation](https://nanobind.readthedocs.io/en/latest/ndarray.html#why-does-nanobind-not-accept-my-numpy-array).

## Narrow correction and lineage

New launcher: `src/experiments/pareto_front/recover_array_layout.py`.
It copies X to an owned, writable float64 Fortran-layout buffer and y to an
owned, writable float64 contiguous buffer before calling the original search.
Values, shapes, ordering, operators, coefficients, selection, seeds, budgets
and output fallback policy are unchanged. No target is altered or imputed.
The wrapper records before/after array flags in the search statistics.

The original backend/runner source files and failed study remain untouched.
The launcher verifies the original frozen study, matching failure trace and
absence of started production tasks, then creates the fresh study
`src/outputs/pareto/operon_array_layout_v1/`. It compares all scientific
settings against the prior plan, fingerprints the helper, and hashes the prior
study/failure as lineage inputs. Every worker and collector uses the same
recorded launcher. It cannot silently run against the original frozen study.

## Upload and execute

Upload just the new Python file to the same server location. The existing
three Pareto files and privately installed PyOperon do not need replacement.
The new test and this document may also be copied for reproducibility.

From a fresh server console:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch &&
source .venv/bin/activate &&
python -m src.experiments.pareto_front.recover_array_layout submit &&
scancel 24528 24529 24530
```

The final command retires only the three known blocked predecessors after
all replacement IDs have been recorded successfully. It does not touch Job-1
HROCH, its arrays/collector, the ranking analysis or unrelated jobs. If new
submission fails or its response is uncertain, the chained cancellation does
not execute. Original logs and manifests remain for review.

The new submission again stages a synthetic/real-data smoke, two 15-element
arrays and a collector. The arrays cannot run unless the new smoke succeeds.
The correction has local regression coverage, but native success still needs
confirmation from this new server smoke.

One-shot status:

```bash
cd ~/projects/meta2perf-symbolic-regression-hroch &&
source .venv/bin/activate &&
python -m src.experiments.pareto_front.recover_array_layout status
```

New logs, IDs and outputs are under `src/outputs/pareto/operon_array_layout_v1/`.
Use the fresh directory for monitoring and downloading this recovery run.

## Validation

```bash
python -m unittest discover -s tests -p 'test_pareto*.py' -v
```

Eleven tests passed: the eight existing protocol/workflow tests plus three
regressions for read-only/strided arrays, pandas targets, exact value preservation,
recorded helper provenance and rejection of incompatible recovery studies.
Real-source layout checks cover all five folds and both populations without
fitting: all ten targets reproduced the read-only condition and the copied
inputs preserved every value. Native validation remains the Slurm smoke gate.
