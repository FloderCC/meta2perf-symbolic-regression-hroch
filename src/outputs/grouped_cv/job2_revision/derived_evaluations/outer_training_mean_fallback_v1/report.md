# Job 2: approved training-mean fallback evaluation

After detecting nonfinite predictions on the outer test sets, we added a prediction fallback: a nonfinite output is replaced with the mean MCC of the corresponding outer-training fold and population. The same rule applies to every DEAP case and every other evaluated method. Selected expressions, fitted constants and configurations are preserved. Primary results include all held-out rows with the fallback; secondary finite-only results exclude the failed rows and are optimistic because they condition on prediction validity. Failure rates are reported as a limitation of expression generalization. This is a post-hoc protocol amendment, not the unchanged prespecified evaluation.

Numerical reporting: finite predictions are retained even when extremely large. If float64 metric arithmetic overflows, the same metric is recomputed using 80-digit Decimal arithmetic. A finite metric outside float64 range is stored as scientific-notation text, without saturation or extra prediction replacements. See metric_numerical_audit.csv and metrics_backend/metric_status.

## Primary results: complete held-out coverage with fallback

| population | method | descriptor | prediction | R2 | MAE | sMAPE | rows | excluded_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP | original | y_pred_raw | -2.63899978734114047E+419 | 1.08981e+207 | 0.569938 | 25836 | 0 |
| all | DEAP | original | y_pred | 0.365058 | 0.204511 | 0.563565 | 25836 | 0 |
| all | DecisionTreeRegressor | original | y_pred_raw | 0.193854 | 0.237858 | 0.609996 | 25836 | 0 |
| all | DecisionTreeRegressor | original | y_pred | 0.193854 | 0.237858 | 0.609996 | 25836 | 0 |
| all | GradientBoostingRegressor | original | y_pred_raw | 0.447504 | 0.200055 | 0.524707 | 25836 | 0 |
| all | GradientBoostingRegressor | original | y_pred | 0.447916 | 0.199597 | 0.524258 | 25836 | 0 |
| all | HROCH | capped | y_pred_raw | 0.319563 | 0.218404 | 0.544014 | 25836 | 0 |
| all | HROCH | capped | y_pred | 0.319563 | 0.218404 | 0.544014 | 25836 | 0 |
| all | HROCH | original | y_pred_raw | 0.257317 | 0.22203 | 0.52482 | 25836 | 0 |
| all | HROCH | original | y_pred | 0.257317 | 0.22203 | 0.52482 | 25836 | 0 |
| all | LinearRegression | original | y_pred_raw | -2.95419e+07 | 232.279 | 0.653547 | 25836 | 0 |
| all | LinearRegression | original | y_pred | -0.765172 | 0.333781 | 0.653514 | 25836 | 0 |
| all | MLPRegressor | original | y_pred_raw | -0.130142 | 0.302273 | 0.653779 | 25836 | 0 |
| all | MLPRegressor | original | y_pred | -0.122008 | 0.299676 | 0.651458 | 25836 | 0 |
| all | RandomForestRegressor | original | y_pred_raw | 0.40875 | 0.209266 | 0.539909 | 25836 | 0 |
| all | RandomForestRegressor | original | y_pred | 0.40875 | 0.209266 | 0.539909 | 25836 | 0 |
| all | training_mean | original | y_pred_raw | -0.00834212 | 0.292577 | 0.611717 | 25836 | 0 |
| all | training_mean | original | y_pred | -0.00834212 | 0.292577 | 0.611717 | 25836 | 0 |
| positive | DEAP | original | y_pred_raw | -1.3873 | 0.247417 | 0.406102 | 23323 | 0 |
| positive | DEAP | original | y_pred | 0.273539 | 0.186125 | 0.374069 | 23323 | 0 |
| positive | DecisionTreeRegressor | original | y_pred_raw | 0.0289159 | 0.218518 | 0.411246 | 23323 | 0 |
| positive | DecisionTreeRegressor | original | y_pred | 0.0289159 | 0.218518 | 0.411246 | 23323 | 0 |
| positive | GradientBoostingRegressor | original | y_pred_raw | 0.404484 | 0.175146 | 0.346511 | 23323 | 0 |
| positive | GradientBoostingRegressor | original | y_pred | 0.404738 | 0.174843 | 0.346181 | 23323 | 0 |
| positive | HROCH | capped | y_pred_raw | 0.30541 | 0.182674 | 0.354719 | 23323 | 0 |
| positive | HROCH | capped | y_pred | 0.30541 | 0.182674 | 0.354719 | 23323 | 0 |
| positive | HROCH | original | y_pred_raw | -1.60065 | 0.22666 | 0.380307 | 23323 | 0 |
| positive | HROCH | original | y_pred | 0.25442 | 0.198357 | 0.376349 | 23323 | 0 |
| positive | LinearRegression | original | y_pred_raw | -3.82652e+07 | 211.226 | 0.49189 | 23323 | 0 |
| positive | LinearRegression | original | y_pred | -0.22597 | 0.266399 | 0.491754 | 23323 | 0 |
| positive | MLPRegressor | original | y_pred_raw | -0.106293 | 0.252688 | 0.450521 | 23323 | 0 |
| positive | MLPRegressor | original | y_pred | -0.0795919 | 0.249591 | 0.448338 | 23323 | 0 |
| positive | RandomForestRegressor | original | y_pred_raw | 0.374328 | 0.182646 | 0.356988 | 23323 | 0 |
| positive | RandomForestRegressor | original | y_pred | 0.374328 | 0.182646 | 0.356988 | 23323 | 0 |
| positive | training_mean | original | y_pred_raw | -0.0141289 | 0.251901 | 0.444876 | 23323 | 0 |
| positive | training_mean | original | y_pred | -0.0141289 | 0.251901 | 0.444876 | 23323 | 0 |

## Failure rates: original predictions before replacement

| population | method | descriptor | outer_fold | fallback_rows | prediction_rows | fallback_percent | failed_datasets |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP | original | pooled | 281 | 25836 | 1.08763 | 5 |
| all | DEAP | original | 0 | 0 | 5200 | 0 | 0 |
| all | DEAP | original | 1 | 75 | 5200 | 1.44231 | 1 |
| all | DEAP | original | 2 | 204 | 5196 | 3.9261 | 2 |
| all | DEAP | original | 3 | 0 | 5120 | 0 | 0 |
| all | DEAP | original | 4 | 2 | 5120 | 0.0390625 | 2 |
| all | DecisionTreeRegressor | original | pooled | 0 | 25836 | 0 | 0 |
| all | DecisionTreeRegressor | original | 0 | 0 | 5200 | 0 | 0 |
| all | DecisionTreeRegressor | original | 1 | 0 | 5200 | 0 | 0 |
| all | DecisionTreeRegressor | original | 2 | 0 | 5196 | 0 | 0 |
| all | DecisionTreeRegressor | original | 3 | 0 | 5120 | 0 | 0 |
| all | DecisionTreeRegressor | original | 4 | 0 | 5120 | 0 | 0 |
| all | GradientBoostingRegressor | original | pooled | 0 | 25836 | 0 | 0 |
| all | GradientBoostingRegressor | original | 0 | 0 | 5200 | 0 | 0 |
| all | GradientBoostingRegressor | original | 1 | 0 | 5200 | 0 | 0 |
| all | GradientBoostingRegressor | original | 2 | 0 | 5196 | 0 | 0 |
| all | GradientBoostingRegressor | original | 3 | 0 | 5120 | 0 | 0 |
| all | GradientBoostingRegressor | original | 4 | 0 | 5120 | 0 | 0 |
| all | HROCH | capped | pooled | 0 | 25836 | 0 | 0 |
| all | HROCH | capped | 0 | 0 | 5200 | 0 | 0 |
| all | HROCH | capped | 1 | 0 | 5200 | 0 | 0 |
| all | HROCH | capped | 2 | 0 | 5196 | 0 | 0 |
| all | HROCH | capped | 3 | 0 | 5120 | 0 | 0 |
| all | HROCH | capped | 4 | 0 | 5120 | 0 | 0 |
| all | HROCH | original | pooled | 0 | 25836 | 0 | 0 |
| all | HROCH | original | 0 | 0 | 5200 | 0 | 0 |
| all | HROCH | original | 1 | 0 | 5200 | 0 | 0 |
| all | HROCH | original | 2 | 0 | 5196 | 0 | 0 |
| all | HROCH | original | 3 | 0 | 5120 | 0 | 0 |
| all | HROCH | original | 4 | 0 | 5120 | 0 | 0 |
| all | LinearRegression | original | pooled | 0 | 25836 | 0 | 0 |
| all | LinearRegression | original | 0 | 0 | 5200 | 0 | 0 |
| all | LinearRegression | original | 1 | 0 | 5200 | 0 | 0 |
| all | LinearRegression | original | 2 | 0 | 5196 | 0 | 0 |
| all | LinearRegression | original | 3 | 0 | 5120 | 0 | 0 |
| all | LinearRegression | original | 4 | 0 | 5120 | 0 | 0 |
| all | MLPRegressor | original | pooled | 0 | 25836 | 0 | 0 |
| all | MLPRegressor | original | 0 | 0 | 5200 | 0 | 0 |
| all | MLPRegressor | original | 1 | 0 | 5200 | 0 | 0 |
| all | MLPRegressor | original | 2 | 0 | 5196 | 0 | 0 |
| all | MLPRegressor | original | 3 | 0 | 5120 | 0 | 0 |
| all | MLPRegressor | original | 4 | 0 | 5120 | 0 | 0 |
| all | RandomForestRegressor | original | pooled | 0 | 25836 | 0 | 0 |
| all | RandomForestRegressor | original | 0 | 0 | 5200 | 0 | 0 |
| all | RandomForestRegressor | original | 1 | 0 | 5200 | 0 | 0 |
| all | RandomForestRegressor | original | 2 | 0 | 5196 | 0 | 0 |
| all | RandomForestRegressor | original | 3 | 0 | 5120 | 0 | 0 |
| all | RandomForestRegressor | original | 4 | 0 | 5120 | 0 | 0 |
| all | training_mean | original | pooled | 0 | 25836 | 0 | 0 |
| all | training_mean | original | 0 | 0 | 5200 | 0 | 0 |
| all | training_mean | original | 1 | 0 | 5200 | 0 | 0 |
| all | training_mean | original | 2 | 0 | 5196 | 0 | 0 |
| all | training_mean | original | 3 | 0 | 5120 | 0 | 0 |
| all | training_mean | original | 4 | 0 | 5120 | 0 | 0 |
| positive | DEAP | original | pooled | 271 | 23323 | 1.16194 | 7 |
| positive | DEAP | original | 0 | 0 | 4712 | 0 | 0 |
| positive | DEAP | original | 1 | 27 | 4618 | 0.584669 | 1 |
| positive | DEAP | original | 2 | 134 | 4671 | 2.86876 | 2 |
| positive | DEAP | original | 3 | 0 | 4644 | 0 | 0 |
| positive | DEAP | original | 4 | 110 | 4678 | 2.35143 | 4 |
| positive | DecisionTreeRegressor | original | pooled | 0 | 23323 | 0 | 0 |
| positive | DecisionTreeRegressor | original | 0 | 0 | 4712 | 0 | 0 |
| positive | DecisionTreeRegressor | original | 1 | 0 | 4618 | 0 | 0 |
| positive | DecisionTreeRegressor | original | 2 | 0 | 4671 | 0 | 0 |
| positive | DecisionTreeRegressor | original | 3 | 0 | 4644 | 0 | 0 |
| positive | DecisionTreeRegressor | original | 4 | 0 | 4678 | 0 | 0 |
| positive | GradientBoostingRegressor | original | pooled | 0 | 23323 | 0 | 0 |
| positive | GradientBoostingRegressor | original | 0 | 0 | 4712 | 0 | 0 |
| positive | GradientBoostingRegressor | original | 1 | 0 | 4618 | 0 | 0 |
| positive | GradientBoostingRegressor | original | 2 | 0 | 4671 | 0 | 0 |
| positive | GradientBoostingRegressor | original | 3 | 0 | 4644 | 0 | 0 |
| positive | GradientBoostingRegressor | original | 4 | 0 | 4678 | 0 | 0 |
| positive | HROCH | capped | pooled | 0 | 23323 | 0 | 0 |
| positive | HROCH | capped | 0 | 0 | 4712 | 0 | 0 |
| positive | HROCH | capped | 1 | 0 | 4618 | 0 | 0 |
| positive | HROCH | capped | 2 | 0 | 4671 | 0 | 0 |
| positive | HROCH | capped | 3 | 0 | 4644 | 0 | 0 |
| positive | HROCH | capped | 4 | 0 | 4678 | 0 | 0 |
| positive | HROCH | original | pooled | 0 | 23323 | 0 | 0 |
| positive | HROCH | original | 0 | 0 | 4712 | 0 | 0 |
| positive | HROCH | original | 1 | 0 | 4618 | 0 | 0 |
| positive | HROCH | original | 2 | 0 | 4671 | 0 | 0 |
| positive | HROCH | original | 3 | 0 | 4644 | 0 | 0 |
| positive | HROCH | original | 4 | 0 | 4678 | 0 | 0 |
| positive | LinearRegression | original | pooled | 0 | 23323 | 0 | 0 |
| positive | LinearRegression | original | 0 | 0 | 4712 | 0 | 0 |
| positive | LinearRegression | original | 1 | 0 | 4618 | 0 | 0 |
| positive | LinearRegression | original | 2 | 0 | 4671 | 0 | 0 |
| positive | LinearRegression | original | 3 | 0 | 4644 | 0 | 0 |
| positive | LinearRegression | original | 4 | 0 | 4678 | 0 | 0 |
| positive | MLPRegressor | original | pooled | 0 | 23323 | 0 | 0 |
| positive | MLPRegressor | original | 0 | 0 | 4712 | 0 | 0 |
| positive | MLPRegressor | original | 1 | 0 | 4618 | 0 | 0 |
| positive | MLPRegressor | original | 2 | 0 | 4671 | 0 | 0 |
| positive | MLPRegressor | original | 3 | 0 | 4644 | 0 | 0 |
| positive | MLPRegressor | original | 4 | 0 | 4678 | 0 | 0 |
| positive | RandomForestRegressor | original | pooled | 0 | 23323 | 0 | 0 |
| positive | RandomForestRegressor | original | 0 | 0 | 4712 | 0 | 0 |
| positive | RandomForestRegressor | original | 1 | 0 | 4618 | 0 | 0 |
| positive | RandomForestRegressor | original | 2 | 0 | 4671 | 0 | 0 |
| positive | RandomForestRegressor | original | 3 | 0 | 4644 | 0 | 0 |
| positive | RandomForestRegressor | original | 4 | 0 | 4678 | 0 | 0 |
| positive | training_mean | original | pooled | 0 | 23323 | 0 | 0 |
| positive | training_mean | original | 0 | 0 | 4712 | 0 | 0 |
| positive | training_mean | original | 1 | 0 | 4618 | 0 | 0 |
| positive | training_mean | original | 2 | 0 | 4671 | 0 | 0 |
| positive | training_mean | original | 3 | 0 | 4644 | 0 | 0 |
| positive | training_mean | original | 4 | 0 | 4678 | 0 | 0 |

## Concentration of failures by dataset

| population | method | descriptor | datasets_with_fallback | total_datasets | top_dataset_share_percent | top3_datasets_share_percent | datasets_covering_95_percent_of_fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP | original | 5 | 65 | 54.4484 | 99.2883 | 3 |
| all | DecisionTreeRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | GradientBoostingRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | HROCH | capped | 0 | 65 | 0 | 0 | 0 |
| all | HROCH | original | 0 | 65 | 0 | 0 | 0 |
| all | LinearRegression | original | 0 | 65 | 0 | 0 | 0 |
| all | MLPRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | RandomForestRegressor | original | 0 | 65 | 0 | 0 | 0 |
| all | training_mean | original | 0 | 65 | 0 | 0 | 0 |
| positive | DEAP | original | 7 | 65 | 33.5793 | 77.4908 | 5 |
| positive | DecisionTreeRegressor | original | 0 | 65 | 0 | 0 | 0 |
| positive | GradientBoostingRegressor | original | 0 | 65 | 0 | 0 | 0 |
| positive | HROCH | capped | 0 | 65 | 0 | 0 | 0 |
| positive | HROCH | original | 0 | 65 | 0 | 0 | 0 |
| positive | LinearRegression | original | 0 | 65 | 0 | 0 | 0 |
| positive | MLPRegressor | original | 0 | 65 | 0 | 0 | 0 |
| positive | RandomForestRegressor | original | 0 | 65 | 0 | 0 | 0 |
| positive | training_mean | original | 0 | 65 | 0 | 0 | 0 |

Detailed counts and cumulative shares for every dataset are in failure_rates_by_dataset.csv. The positive/all populations overlap; their prediction rows are not independent observations.

## Secondary results: finite original predictions only (optimistic)

These conditional metrics exclude failures and must not replace the primary complete-coverage results.

| population | method | descriptor | prediction | R2 | MAE | sMAPE | rows | excluded_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | DEAP | original | y_pred_raw | -2.68211847268147380E+419 | 1.10179e+207 | 0.5653 | 25555 | 281 |
| all | DEAP | original | y_pred | 0.371071 | 0.202691 | 0.558857 | 25555 | 281 |
| all | DecisionTreeRegressor | original | y_pred_raw | 0.193854 | 0.237858 | 0.609996 | 25836 | 0 |
| all | DecisionTreeRegressor | original | y_pred | 0.193854 | 0.237858 | 0.609996 | 25836 | 0 |
| all | GradientBoostingRegressor | original | y_pred_raw | 0.447504 | 0.200055 | 0.524707 | 25836 | 0 |
| all | GradientBoostingRegressor | original | y_pred | 0.447916 | 0.199597 | 0.524258 | 25836 | 0 |
| all | HROCH | capped | y_pred_raw | 0.319563 | 0.218404 | 0.544014 | 25836 | 0 |
| all | HROCH | capped | y_pred | 0.319563 | 0.218404 | 0.544014 | 25836 | 0 |
| all | HROCH | original | y_pred_raw | 0.257317 | 0.22203 | 0.52482 | 25836 | 0 |
| all | HROCH | original | y_pred | 0.257317 | 0.22203 | 0.52482 | 25836 | 0 |
| all | LinearRegression | original | y_pred_raw | -2.95419e+07 | 232.279 | 0.653547 | 25836 | 0 |
| all | LinearRegression | original | y_pred | -0.765172 | 0.333781 | 0.653514 | 25836 | 0 |
| all | MLPRegressor | original | y_pred_raw | -0.130142 | 0.302273 | 0.653779 | 25836 | 0 |
| all | MLPRegressor | original | y_pred | -0.122008 | 0.299676 | 0.651458 | 25836 | 0 |
| all | RandomForestRegressor | original | y_pred_raw | 0.40875 | 0.209266 | 0.539909 | 25836 | 0 |
| all | RandomForestRegressor | original | y_pred | 0.40875 | 0.209266 | 0.539909 | 25836 | 0 |
| all | training_mean | original | y_pred_raw | -0.00834212 | 0.292577 | 0.611717 | 25836 | 0 |
| all | training_mean | original | y_pred | -0.00834212 | 0.292577 | 0.611717 | 25836 | 0 |
| positive | DEAP | original | y_pred_raw | -1.39994 | 0.247652 | 0.406986 | 23052 | 271 |
| positive | DEAP | original | y_pred | 0.275764 | 0.18564 | 0.374576 | 23052 | 271 |
| positive | DecisionTreeRegressor | original | y_pred_raw | 0.0289159 | 0.218518 | 0.411246 | 23323 | 0 |
| positive | DecisionTreeRegressor | original | y_pred | 0.0289159 | 0.218518 | 0.411246 | 23323 | 0 |
| positive | GradientBoostingRegressor | original | y_pred_raw | 0.404484 | 0.175146 | 0.346511 | 23323 | 0 |
| positive | GradientBoostingRegressor | original | y_pred | 0.404738 | 0.174843 | 0.346181 | 23323 | 0 |
| positive | HROCH | capped | y_pred_raw | 0.30541 | 0.182674 | 0.354719 | 23323 | 0 |
| positive | HROCH | capped | y_pred | 0.30541 | 0.182674 | 0.354719 | 23323 | 0 |
| positive | HROCH | original | y_pred_raw | -1.60065 | 0.22666 | 0.380307 | 23323 | 0 |
| positive | HROCH | original | y_pred | 0.25442 | 0.198357 | 0.376349 | 23323 | 0 |
| positive | LinearRegression | original | y_pred_raw | -3.82652e+07 | 211.226 | 0.49189 | 23323 | 0 |
| positive | LinearRegression | original | y_pred | -0.22597 | 0.266399 | 0.491754 | 23323 | 0 |
| positive | MLPRegressor | original | y_pred_raw | -0.106293 | 0.252688 | 0.450521 | 23323 | 0 |
| positive | MLPRegressor | original | y_pred | -0.0795919 | 0.249591 | 0.448338 | 23323 | 0 |
| positive | RandomForestRegressor | original | y_pred_raw | 0.374328 | 0.182646 | 0.356988 | 23323 | 0 |
| positive | RandomForestRegressor | original | y_pred | 0.374328 | 0.182646 | 0.356988 | 23323 | 0 |
| positive | training_mean | original | y_pred_raw | -0.0141289 | 0.251901 | 0.444876 | 23323 | 0 |
| positive | training_mean | original | y_pred | -0.0141289 | 0.251901 | 0.444876 | 23323 | 0 |
