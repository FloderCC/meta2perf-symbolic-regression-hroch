# Job 1 interpretation

Fixed-structure LODO coefficient recalibration. Historical structures and warm-start constants were obtained using the corpus; the newly discovered HROCH structure is obtained once from row-wise training that includes these dataset identities. LODO scores are conditional on these structures and are not nested validation of discovery on unseen datasets. Job 2 supplies that clean grouped evaluation.

The training-mean fallback was approved after detecting Job-2 outer-test failures and fixed before Job-1 execution. For every method, a nonfinite prediction is replaced with the mean MCC of its corresponding Job-1 training partition, excluding evaluation targets. Finite predictions, including extreme values, and the fitted expression/constants/configuration are preserved during evaluation. Primary metrics include all evaluation rows; secondary finite-only metrics are explicitly optimistic. This amendment was post-hoc for Job 2, not a decision taken after observing Job-1 test results.

The fallback rule originated after Job-2 test failures and was fixed before Job-1 execution. 

Row-wise predictions include train and test for diagnostics; primary row-wise metrics use only test. LODO metrics use all held-out dataset predictions. DE/EGWO variants are reported separately, never selected on test scores. The newly discovered HROCH model is searched once, not rediscovered 65 times. Its LODO result is also conditional.
