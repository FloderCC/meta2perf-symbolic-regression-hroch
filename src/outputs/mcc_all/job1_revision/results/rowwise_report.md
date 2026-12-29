# Job 1 rowwise: approved training-mean fallback evaluation

The training-mean fallback was approved after detecting Job-2 outer-test failures and fixed before Job-1 execution. For every method, a nonfinite prediction is replaced with the mean MCC of its corresponding Job-1 training partition, excluding evaluation targets. Finite predictions, including extreme values, and the fitted expression/constants/configuration are preserved during evaluation. Primary metrics include all evaluation rows; secondary finite-only metrics are explicitly optimistic. This amendment was post-hoc for Job 2, not a decision taken after observing Job-1 test results.

Numerical reporting: finite predictions are retained even when extremely large. If float64 metric arithmetic overflows, the same metric is recomputed using 80-digit Decimal arithmetic. A finite metric outside float64 range is stored as scientific-notation text, without saturation or extra prediction replacements. See rowwise_metric_numerical_audit.csv and metrics_backend/metric_status.

## Primary results: complete held-out coverage with fallback

| population | method | descriptor | prediction | R2 | MAE | sMAPE | rows | excluded_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP_fixed_DE | original | y_pred_raw | 0.673415 | 0.142284 | 0.434015 | 5168 | 0 |
| all | DEAP_fixed_DE | original | y_pred | 0.675519 | 0.139594 | 0.431412 | 5168 | 0 |
| all | DEAP_fixed_EGWO | original | y_pred_raw | 0.655446 | 0.147409 | 0.441765 | 5168 | 0 |
| all | DEAP_fixed_EGWO | original | y_pred | 0.656746 | 0.145377 | 0.439792 | 5168 | 0 |
| all | DecisionTreeRegressor | original | y_pred_raw | 0.858195 | 0.0694464 | 0.304188 | 5168 | 0 |
| all | DecisionTreeRegressor | original | y_pred | 0.858195 | 0.0694464 | 0.304188 | 5168 | 0 |
| all | GradientBoostingRegressor | original | y_pred_raw | 0.896723 | 0.0702678 | 0.347639 | 5168 | 0 |
| all | GradientBoostingRegressor | original | y_pred | 0.896996 | 0.0693592 | 0.346743 | 5168 | 0 |
| all | HROCH_fixed_DE | original | y_pred_raw | 0.580623 | 0.164233 | 0.462917 | 5168 | 0 |
| all | HROCH_fixed_DE | original | y_pred | 0.581272 | 0.16324 | 0.461953 | 5168 | 0 |
| all | HROCH_fixed_EGWO | original | y_pred_raw | 0.58066 | 0.164233 | 0.462928 | 5168 | 0 |
| all | HROCH_fixed_EGWO | original | y_pred | 0.581314 | 0.163237 | 0.46196 | 5168 | 0 |
| all | HROCH_search | original | y_pred_raw | 0.526843 | 0.184015 | 0.506763 | 5168 | 0 |
| all | HROCH_search | original | y_pred | 0.526945 | 0.183753 | 0.506505 | 5168 | 0 |
| all | LinearRegression | original | y_pred_raw | 0.000629534 | 0.290943 | 0.60883 | 5168 | 0 |
| all | LinearRegression | original | y_pred | 0.000629534 | 0.290943 | 0.60883 | 5168 | 0 |
| all | MLPRegressor | original | y_pred_raw | 0.157803 | 0.253639 | 0.574024 | 5168 | 0 |
| all | MLPRegressor | original | y_pred | 0.160857 | 0.252373 | 0.572828 | 5168 | 0 |
| all | RandomForestRegressor | original | y_pred_raw | 0.916131 | 0.0523473 | 0.319033 | 5168 | 0 |
| all | RandomForestRegressor | original | y_pred | 0.916131 | 0.0523473 | 0.319033 | 5168 | 0 |
| all | training_mean | original | y_pred_raw | -2.16365e-06 | 0.291142 | 0.609363 | 5168 | 0 |
| all | training_mean | original | y_pred | -2.16365e-06 | 0.291142 | 0.609363 | 5168 | 0 |

## Failure rates: original predictions before replacement

| population | method | descriptor | outer_fold | fallback_rows | prediction_rows | fallback_percent | failed_datasets |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP_fixed_DE | original | pooled | 0 | 5168 | 0 | 0 |
| all | DEAP_fixed_DE | original | -1 | 0 | 5168 | 0 | 0 |
| all | DEAP_fixed_EGWO | original | pooled | 0 | 5168 | 0 | 0 |
| all | DEAP_fixed_EGWO | original | -1 | 0 | 5168 | 0 | 0 |
| all | DecisionTreeRegressor | original | pooled | 0 | 5168 | 0 | 0 |
| all | DecisionTreeRegressor | original | -1 | 0 | 5168 | 0 | 0 |
| all | GradientBoostingRegressor | original | pooled | 0 | 5168 | 0 | 0 |
| all | GradientBoostingRegressor | original | -1 | 0 | 5168 | 0 | 0 |
| all | HROCH_fixed_DE | original | pooled | 0 | 5168 | 0 | 0 |
| all | HROCH_fixed_DE | original | -1 | 0 | 5168 | 0 | 0 |
| all | HROCH_fixed_EGWO | original | pooled | 0 | 5168 | 0 | 0 |
| all | HROCH_fixed_EGWO | original | -1 | 0 | 5168 | 0 | 0 |
| all | HROCH_search | original | pooled | 0 | 5168 | 0 | 0 |
| all | HROCH_search | original | -1 | 0 | 5168 | 0 | 0 |
| all | LinearRegression | original | pooled | 0 | 5168 | 0 | 0 |
| all | LinearRegression | original | -1 | 0 | 5168 | 0 | 0 |
| all | MLPRegressor | original | pooled | 0 | 5168 | 0 | 0 |
| all | MLPRegressor | original | -1 | 0 | 5168 | 0 | 0 |
| all | RandomForestRegressor | original | pooled | 0 | 5168 | 0 | 0 |
| all | RandomForestRegressor | original | -1 | 0 | 5168 | 0 | 0 |
| all | training_mean | original | pooled | 0 | 5168 | 0 | 0 |
| all | training_mean | original | -1 | 0 | 5168 | 0 | 0 |

## Concentration of failures by dataset

| population | method | descriptor | datasets_with_fallback | total_datasets | top_dataset_share_percent | top3_datasets_share_percent | datasets_covering_95_percent_of_fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP_fixed_DE | original | 0 | 65 | 0 | 0 | 0 |
| all | DEAP_fixed_EGWO | original | 0 | 65 | 0 | 0 | 0 |
| all | DecisionTreeRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | GradientBoostingRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | HROCH_fixed_DE | original | 0 | 65 | 0 | 0 | 0 |
| all | HROCH_fixed_EGWO | original | 0 | 65 | 0 | 0 | 0 |
| all | HROCH_search | original | 0 | 65 | 0 | 0 | 0 |
| all | LinearRegression | original | 0 | 65 | 0 | 0 | 0 |
| all | MLPRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | RandomForestRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | training_mean | original | 0 | 65 | 0 | 0 | 0 |

Detailed counts and cumulative shares for every dataset are in rowwise_failure_rates_by_dataset.csv. Job 1 uses the all-MCC population, including MCC <= 0.

## Secondary results: finite original predictions only (optimistic)

These conditional metrics exclude failures and must not replace the primary complete-coverage results.

| population | method | descriptor | prediction | R2 | MAE | sMAPE | rows | excluded_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP_fixed_DE | original | y_pred_raw | 0.673415 | 0.142284 | 0.434015 | 5168 | 0 |
| all | DEAP_fixed_DE | original | y_pred | 0.675519 | 0.139594 | 0.431412 | 5168 | 0 |
| all | DEAP_fixed_EGWO | original | y_pred_raw | 0.655446 | 0.147409 | 0.441765 | 5168 | 0 |
| all | DEAP_fixed_EGWO | original | y_pred | 0.656746 | 0.145377 | 0.439792 | 5168 | 0 |
| all | DecisionTreeRegressor | original | y_pred_raw | 0.858195 | 0.0694464 | 0.304188 | 5168 | 0 |
| all | DecisionTreeRegressor | original | y_pred | 0.858195 | 0.0694464 | 0.304188 | 5168 | 0 |
| all | GradientBoostingRegressor | original | y_pred_raw | 0.896723 | 0.0702678 | 0.347639 | 5168 | 0 |
| all | GradientBoostingRegressor | original | y_pred | 0.896996 | 0.0693592 | 0.346743 | 5168 | 0 |
| all | HROCH_fixed_DE | original | y_pred_raw | 0.580623 | 0.164233 | 0.462917 | 5168 | 0 |
| all | HROCH_fixed_DE | original | y_pred | 0.581272 | 0.16324 | 0.461953 | 5168 | 0 |
| all | HROCH_fixed_EGWO | original | y_pred_raw | 0.58066 | 0.164233 | 0.462928 | 5168 | 0 |
| all | HROCH_fixed_EGWO | original | y_pred | 0.581314 | 0.163237 | 0.46196 | 5168 | 0 |
| all | HROCH_search | original | y_pred_raw | 0.526843 | 0.184015 | 0.506763 | 5168 | 0 |
| all | HROCH_search | original | y_pred | 0.526945 | 0.183753 | 0.506505 | 5168 | 0 |
| all | LinearRegression | original | y_pred_raw | 0.000629534 | 0.290943 | 0.60883 | 5168 | 0 |
| all | LinearRegression | original | y_pred | 0.000629534 | 0.290943 | 0.60883 | 5168 | 0 |
| all | MLPRegressor | original | y_pred_raw | 0.157803 | 0.253639 | 0.574024 | 5168 | 0 |
| all | MLPRegressor | original | y_pred | 0.160857 | 0.252373 | 0.572828 | 5168 | 0 |
| all | RandomForestRegressor | original | y_pred_raw | 0.916131 | 0.0523473 | 0.319033 | 5168 | 0 |
| all | RandomForestRegressor | original | y_pred | 0.916131 | 0.0523473 | 0.319033 | 5168 | 0 |
| all | training_mean | original | y_pred_raw | -2.16365e-06 | 0.291142 | 0.609363 | 5168 | 0 |
| all | training_mean | original | y_pred | -2.16365e-06 | 0.291142 | 0.609363 | 5168 | 0 |
