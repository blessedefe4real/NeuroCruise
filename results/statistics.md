# Statistical analysis

## Paired comparisons (30 unseen traffic seeds, bootstrap 95 % CI)

Relative change of the per-seed metric (negative = lower).

| comparison                    | metric                    |   median_rel_change_% |   ci95_low_% |   ci95_high_% |   share_of_seeds_lower_% |
|:------------------------------|:--------------------------|----------------------:|-------------:|--------------:|-------------------------:|
| MPC-GRU vs MPC-CV             | min_ttc_s                 |                  19.7 |         14   |          22   |                      6.7 |
| MPC-GRU vs MPC-CV             | max_safe_dist_violation_m |                 -40.1 |        -42.9 |         -36.7 |                     93.3 |
| MPC-GRU vs MPC-CV             | jerk_rms                  |                  -4.6 |         -9   |          -2.3 |                     80   |
| MPC-GRU-Tuned vs MPC-CV       | min_ttc_s                 |                  21.8 |         15   |          24.9 |                      3.3 |
| MPC-GRU-Tuned vs MPC-CV       | max_safe_dist_violation_m |                 -49.5 |        -52.1 |         -46.2 |                     93.3 |
| MPC-GRU-Tuned vs MPC-CV       | jerk_rms                  |                  -7   |        -10.1 |          -3.7 |                     83.3 |
| MPC-QGRU-Robust vs MPC-GRU    | min_ttc_s                 |                   0.9 |          0.3 |           2   |                     20   |
| MPC-QGRU-Robust vs MPC-GRU    | max_safe_dist_violation_m |                  -6.3 |        -13.7 |          -0.5 |                     73.3 |
| MPC-QGRU-Robust vs MPC-GRU    | jerk_rms                  |                   1.5 |          0.7 |           2.5 |                     23.3 |
| NeuralMPC+Fallback vs MPC-GRU | min_ttc_s                 |                   0.7 |         -0.3 |           1.8 |                     36.7 |
| NeuralMPC+Fallback vs MPC-GRU | max_safe_dist_violation_m |                  -3.8 |         -8.6 |           0   |                     63.3 |
| NeuralMPC+Fallback vs MPC-GRU | jerk_rms                  |                   4.6 |          3   |           6.6 |                      6.7 |
| MPC-GRU vs MPC-CA             | min_ttc_s                 |                   1.5 |          0.9 |           2.1 |                     13.3 |
| MPC-GRU vs MPC-CA             | max_safe_dist_violation_m |                  -1.9 |         -7   |           0.4 |                     60   |
| MPC-GRU vs MPC-CA             | jerk_rms                  |                  -0.2 |         -1.1 |           0.9 |                     50   |

## Median with bootstrap 95 % CI

| controller         | metric                    |   median |   ci_low |   ci_high |
|:-------------------|:--------------------------|---------:|---------:|----------:|
| PID                | min_ttc_s                 |    3.772 |    3.569 |     4.44  |
| PID                | max_safe_dist_violation_m |    3.526 |    3.005 |     4.064 |
| PID                | jerk_rms                  |    0.385 |    0.37  |     0.412 |
| PID                | gap_rmse_m                |    1.486 |    1.374 |     1.694 |
| MPC-CV             | min_ttc_s                 |    3.223 |    2.901 |     3.443 |
| MPC-CV             | max_safe_dist_violation_m |    5.609 |    4.779 |     6.337 |
| MPC-CV             | jerk_rms                  |    0.41  |    0.377 |     0.439 |
| MPC-CV             | gap_rmse_m                |    0.733 |    0.537 |     1.081 |
| MPC-CA             | min_ttc_s                 |    3.77  |    3.433 |     4.024 |
| MPC-CA             | max_safe_dist_violation_m |    3.36  |    3.07  |     3.732 |
| MPC-CA             | jerk_rms                  |    0.372 |    0.355 |     0.404 |
| MPC-CA             | gap_rmse_m                |    0.855 |    0.729 |     1.187 |
| MPC-GRU            | min_ttc_s                 |    3.815 |    3.49  |     4.193 |
| MPC-GRU            | max_safe_dist_violation_m |    3.242 |    3.067 |     3.58  |
| MPC-GRU            | jerk_rms                  |    0.373 |    0.359 |     0.4   |
| MPC-GRU            | gap_rmse_m                |    0.845 |    0.758 |     1.201 |
| MPC-GRU-Tuned      | min_ttc_s                 |    3.844 |    3.547 |     4.205 |
| MPC-GRU-Tuned      | max_safe_dist_violation_m |    2.792 |    2.432 |     3.108 |
| MPC-GRU-Tuned      | jerk_rms                  |    0.367 |    0.357 |     0.4   |
| MPC-GRU-Tuned      | gap_rmse_m                |    0.977 |    0.896 |     1.313 |
| MPC-QGRU-Robust    | min_ttc_s                 |    3.876 |    3.534 |     4.157 |
| MPC-QGRU-Robust    | max_safe_dist_violation_m |    2.951 |    2.594 |     3.184 |
| MPC-QGRU-Robust    | jerk_rms                  |    0.38  |    0.361 |     0.41  |
| MPC-QGRU-Robust    | gap_rmse_m                |    0.955 |    0.842 |     1.328 |
| NeuralMPC+Fallback | min_ttc_s                 |    3.795 |    3.551 |     4.152 |
| NeuralMPC+Fallback | max_safe_dist_violation_m |    3.175 |    2.948 |     3.603 |
| NeuralMPC+Fallback | jerk_rms                  |    0.406 |    0.378 |     0.45  |
| NeuralMPC+Fallback | gap_rmse_m                |    0.948 |    0.859 |     1.276 |
| SAC                | min_ttc_s                 |    3.499 |    3.052 |     3.958 |
| SAC                | max_safe_dist_violation_m |    6.36  |    5.99  |     7.889 |
| SAC                | jerk_rms                  |    0.614 |    0.55  |     0.645 |
| SAC                | gap_rmse_m                |    2.52  |    1.95  |     4.101 |
| SAC+Shield         | min_ttc_s                 |    4.715 |    4.556 |     5.426 |
| SAC+Shield         | max_safe_dist_violation_m |    2.507 |    1.794 |     2.87  |
| SAC+Shield         | jerk_rms                  |    1.08  |    0.955 |     1.243 |
| SAC+Shield         | gap_rmse_m                |    7.62  |    6.373 |    13.446 |
| MPC-ORACLE         | min_ttc_s                 |    4.004 |    3.839 |     4.313 |
| MPC-ORACLE         | max_safe_dist_violation_m |    3.403 |    2.864 |     3.806 |
| MPC-ORACLE         | jerk_rms                  |    0.31  |    0.295 |     0.345 |
| MPC-ORACLE         | gap_rmse_m                |    0.931 |    0.805 |     1.312 |

## Training-seed variance

| model      |   train_seed |   forecast_rmse_mean |   min_ttc_s |   max_safe_dist_violation_m |   jerk_rms |   gap_rmse_m |   collisions |
|:-----------|-------------:|---------------------:|------------:|----------------------------:|-----------:|-------------:|-------------:|
| MPC-GRU    |            0 |                1.479 |       3.816 |                       3.241 |      0.373 |        0.845 |            0 |
| MPC-GRU    |            1 |                1.483 |       3.807 |                       3.232 |      0.373 |        0.842 |            0 |
| MPC-GRU    |            2 |                1.489 |       3.808 |                       3.197 |      0.374 |        0.844 |            0 |
| SAC        |            0 |              nan     |       3.499 |                       6.36  |      0.614 |        2.52  |            1 |
| SAC+Shield |            0 |              nan     |       4.715 |                       2.507 |      1.08  |        7.62  |            0 |
| SAC        |            1 |              nan     |       2.339 |                       7.207 |      0.541 |        4.908 |            1 |
| SAC+Shield |            1 |              nan     |       4.487 |                       3.225 |      1.103 |       11.079 |            0 |
| SAC        |            2 |              nan     |      -1.183 |                      18.448 |      0.378 |       11.7   |           22 |
| SAC+Shield |            2 |              nan     |       4.307 |                       5.79  |      1.095 |       11.693 |            0 |

| model      |   ('min_ttc_s', 'mean') |   ('min_ttc_s', 'std') |   ('max_safe_dist_violation_m', 'mean') |   ('max_safe_dist_violation_m', 'std') |   ('jerk_rms', 'mean') |   ('jerk_rms', 'std') |   ('gap_rmse_m', 'mean') |   ('gap_rmse_m', 'std') |   ('collisions', 'mean') |   ('collisions', 'std') |
|:-----------|------------------------:|-----------------------:|----------------------------------------:|---------------------------------------:|-----------------------:|----------------------:|-------------------------:|------------------------:|-------------------------:|------------------------:|
| MPC-GRU    |                   3.81  |                  0.005 |                                   3.223 |                                  0.023 |                  0.373 |                 0.001 |                    0.844 |                   0.002 |                        0 |                   0     |
| SAC        |                   1.552 |                  2.438 |                                  10.672 |                                  6.748 |                  0.511 |                 0.121 |                    6.376 |                   4.763 |                        8 |                  12.124 |
| SAC+Shield |                   4.503 |                  0.205 |                                   3.841 |                                  1.726 |                  1.093 |                 0.012 |                   10.13  |                   2.196 |                        0 |                   0     |
