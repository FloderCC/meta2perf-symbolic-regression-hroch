# Day 0 — materials for supervisor review

1. `datasets.csv`: 65 original datasets, proposed binary domains and verified raw row counts.
2. `deap_timing.md` and `deap_timing.csv`: measured final-configuration runtime on one selected compute node.
3. `descriptor_codes.md` and `descriptor_codes.csv`: exact manual code assignments and observed counts.
4. The original server-availability report is local operational evidence, not distributed.

The domain assignment is proposed for review. The 15 telecom/network datasets use `telecom/network-security`; the remaining 50 use `other`. NATICUSdroid and TUNADROMD are Android-malware application datasets and are included in `other`, rather than the specifically network-oriented category.

The final frozen folds are in `src/outputs/folds/folds.csv`. The earlier proposal is superseded.
