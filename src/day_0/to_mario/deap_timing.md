# DEAP timing: one final configuration on one node

Final configuration 02; population 2,500; original OBLESA initialization and GP operators; 400-node limit; constants [-50, 50].

| Node | Workers | Generations | Mean s/generation | Median s/generation | Last-window mean s/generation |
|---|---:|---:|---:|---:|---:|
| case-hpc | 63 | 100 | 8.779 | 6.764 | 13.061 |

The first 10 generations are excluded from the steady-state statistics. Initialization is reported separately in the CSV.

The CSV also includes estimated runtimes for 5,000 and 2,500 generations. These are projections, not full-run measurements. Runtime may grow as trees become larger; the serial variation phase also limits parallel scaling.

This is a runtime benchmark on the historical positive-MCC row-wise split, not a new generalization experiment. Its expressions and caches must not be reused to initialize the grouped folds.
