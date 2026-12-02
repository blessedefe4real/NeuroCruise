# Robustness study (8 scenarios per cell: hard brake, cut-in, 6 random traffic)

Collisions = count; other columns = median.

## Actuator lag τ [s] (nominal 0.5)

**collisions**

| controller         |   0.3 |   0.5 |   0.7 |   0.9 |
|:-------------------|------:|------:|------:|------:|
| PID                |     0 |     0 |     0 |     0 |
| MPC-CV             |     0 |     0 |     0 |     1 |
| MPC-GRU            |     0 |     0 |     0 |     0 |
| MPC-QGRU-Robust    |     0 |     0 |     0 |     0 |
| NeuralMPC+Fallback |     0 |     0 |     0 |     0 |
| SAC+Shield         |     0 |     0 |     0 |     0 |

**min_ttc**

| controller         |   0.3 |   0.5 |   0.7 |   0.9 |
|:-------------------|------:|------:|------:|------:|
| PID                |  7.95 |  7.89 |  7.83 |  7.78 |
| MPC-CV             |  7.16 |  7.11 |  7.07 |  7    |
| MPC-GRU            |  7.39 |  7.33 |  7.28 |  7.24 |
| MPC-QGRU-Robust    |  7.43 |  7.35 |  7.31 |  7.27 |
| NeuralMPC+Fallback |  7.51 |  7.4  |  7.32 |  7.38 |
| SAC+Shield         | 13.24 | 13.32 | 13.37 | 13.38 |

**violation**

| controller         |   0.3 |   0.5 |   0.7 |   0.9 |
|:-------------------|------:|------:|------:|------:|
| PID                |  3.85 |  3.94 |  4.32 |  4.82 |
| MPC-CV             |  6    |  6.09 |  6.31 |  6.62 |
| MPC-GRU            |  3.92 |  4.26 |  4.7  |  5.1  |
| MPC-QGRU-Robust    |  3.85 |  3.9  |  4.31 |  4.7  |
| NeuralMPC+Fallback |  4    |  4.31 |  4.7  |  5.06 |
| SAC+Shield         |  3.04 |  3.04 |  3.04 |  3.04 |

## Radar latency [s]

**collisions**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |     0 |     0 |     0 |     0 |
| MPC-CV             |     0 |     0 |     0 |     1 |
| MPC-GRU            |     0 |     0 |     0 |     0 |
| MPC-QGRU-Robust    |     0 |     0 |     0 |     0 |
| NeuralMPC+Fallback |     0 |     0 |     0 |     0 |
| SAC+Shield         |     0 |     0 |     0 |     0 |

**min_ttc**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |  7.89 |  7.63 |  7.38 |  7.13 |
| MPC-CV             |  7.11 |  6.91 |  6.72 |  6.52 |
| MPC-GRU            |  7.33 |  7.13 |  6.94 |  6.75 |
| MPC-QGRU-Robust    |  7.39 |  7.16 |  6.97 |  6.72 |
| NeuralMPC+Fallback |  7.42 |  7.21 |  6.98 |  6.77 |
| SAC+Shield         | 13.32 | 13.23 | 13.11 | 13.1  |

**violation**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |  3.94 |  4.42 |  5.59 |  6.41 |
| MPC-CV             |  6.09 |  6.64 |  7.21 |  7.8  |
| MPC-GRU            |  4.26 |  4.88 |  5.57 |  6.07 |
| MPC-QGRU-Robust    |  3.9  |  4.51 |  5.12 |  5.86 |
| NeuralMPC+Fallback |  4.31 |  4.92 |  5.5  |  5.99 |
| SAC+Shield         |  3.04 |  3.04 |  3.04 |  3.13 |

## Radar dropout rate

**collisions**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |     0 |     0 |     0 |     0 |
| MPC-CV             |     0 |     0 |     0 |     0 |
| MPC-GRU            |     0 |     0 |     0 |     0 |
| MPC-QGRU-Robust    |     0 |     0 |     0 |     0 |
| NeuralMPC+Fallback |     0 |     0 |     0 |     0 |
| SAC+Shield         |     0 |     0 |     0 |     0 |

**min_ttc**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |  7.89 |  7.78 |  7.76 |  7.8  |
| MPC-CV             |  7.11 |  7.02 |  6.99 |  7.04 |
| MPC-GRU            |  7.33 |  7.19 |  7.2  |  7.24 |
| MPC-QGRU-Robust    |  7.38 |  7.22 |  7.3  |  7.32 |
| NeuralMPC+Fallback |  7.41 |  7.3  |  7.29 |  7.32 |
| SAC+Shield         | 13.32 | 13.31 | 13.41 | 13.31 |

**violation**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |  3.94 |  4.03 |  3.98 |  4.19 |
| MPC-CV             |  6.09 |  6.17 |  6.26 |  6.29 |
| MPC-GRU            |  4.26 |  4.33 |  4.56 |  5.05 |
| MPC-QGRU-Robust    |  3.9  |  4.12 |  4.04 |  4.78 |
| NeuralMPC+Fallback |  4.31 |  4.35 |  4.51 |  4.82 |
| SAC+Shield         |  3.04 |  3.04 |  3.04 |  3.04 |

## Actuator dead time [s]

**collisions**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |     0 |     0 |     0 |     0 |
| MPC-CV             |     0 |     0 |     0 |     0 |
| MPC-GRU            |     0 |     0 |     0 |     0 |
| MPC-QGRU-Robust    |     0 |     0 |     0 |     0 |
| NeuralMPC+Fallback |     0 |     0 |     0 |     0 |
| SAC+Shield         |     0 |     0 |     0 |     0 |

**min_ttc**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |  7.89 |  7.83 |  7.82 |  7.77 |
| MPC-CV             |  7.11 |  7.05 |  7.54 |  7.83 |
| MPC-GRU            |  7.36 |  7.26 |  7.75 |  8.02 |
| MPC-QGRU-Robust    |  7.38 |  7.3  |  7.85 |  8.17 |
| NeuralMPC+Fallback |  7.4  |  7.29 |  7.29 |  7.36 |
| SAC+Shield         | 13.32 | 13.35 | 13.2  | 13.04 |

**violation**

| controller         |   0.0 |   0.1 |   0.2 |   0.3 |
|:-------------------|------:|------:|------:|------:|
| PID                |  3.94 |  4.18 |  4.45 |  4.9  |
| MPC-CV             |  6.09 |  6.16 |  6.3  |  6.52 |
| MPC-GRU            |  4.26 |  4.47 |  4.74 |  5.05 |
| MPC-QGRU-Robust    |  3.9  |  4.08 |  4.33 |  4.64 |
| NeuralMPC+Fallback |  4.31 |  4.49 |  4.72 |  4.99 |
| SAC+Shield         |  3.04 |  3.04 |  3.04 |  3.27 |

## Road grade amplitude

**collisions**

| controller         |   0.0 |   0.03 |   0.06 |   0.08 |
|:-------------------|------:|-------:|-------:|-------:|
| PID                |     0 |      0 |      0 |      0 |
| MPC-CV             |     0 |      0 |      0 |      0 |
| MPC-GRU            |     0 |      0 |      0 |      0 |
| MPC-QGRU-Robust    |     0 |      0 |      0 |      0 |
| NeuralMPC+Fallback |     0 |      0 |      0 |      0 |
| SAC+Shield         |     0 |      0 |      0 |      0 |

**min_ttc**

| controller         |   0.0 |   0.03 |   0.06 |   0.08 |
|:-------------------|------:|-------:|-------:|-------:|
| PID                |  7.89 |   8    |   8.17 |   8.33 |
| MPC-CV             |  7.11 |   7.07 |   7.04 |   7.03 |
| MPC-GRU            |  7.33 |   7.28 |   7.26 |   7.24 |
| MPC-QGRU-Robust    |  7.38 |   7.31 |   7.31 |   7.27 |
| NeuralMPC+Fallback |  7.41 |   7.36 |   7.32 |   7.33 |
| SAC+Shield         | 13.32 |  13.61 |  14.5  |  15.62 |

**violation**

| controller         |   0.0 |   0.03 |   0.06 |   0.08 |
|:-------------------|------:|-------:|-------:|-------:|
| PID                |  3.94 |   4.07 |   4.07 |   4.42 |
| MPC-CV             |  6.09 |   6.33 |   5.94 |   5.27 |
| MPC-GRU            |  4.26 |   4.09 |   3.58 |   3.89 |
| MPC-QGRU-Robust    |  3.9  |   3.85 |   3.15 |   3.73 |
| NeuralMPC+Fallback |  4.31 |   4.09 |   3.54 |   3.98 |
| SAC+Shield         |  3.04 |   3.04 |   3.52 |   4.1  |

