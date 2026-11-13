# NeuroCruise

**Learning-augmented Model Predictive Control for Adaptive Cruise Control**

[![CI](https://github.com/blessedefe4real/NeuroCruise/actions/workflows/ci.yml/badge.svg)](https://github.com/blessedefe4real/NeuroCruise/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU-ee4c2c)
![Solver](https://img.shields.io/badge/QP-OSQP-6250d6)
![License](https://img.shields.io/badge/license-MIT-green)

NeuroCruise is an open-source ACC stack. It combines a **constrained MPC** (solved with OSQP in under 1 ms on average) with a **deep-learning model that forecasts the car ahead**. The controller plans against where the lead vehicle is *likely to be*, not just where it is now. This gives more safety margin and smoother braking than the textbook constant-velocity MPC.

It is the v2 of my MSc dissertation, *"Simulation and Analysis of Adaptive Cruise Control using Model Predictive Control"* (MSc Advanced Control Systems, University of Salford, 2025). The original MATLAB/Simulink work is kept in [`legacy/matlab`](legacy/matlab).

![Hard-brake scenario](docs/figures/scenario_hard_brake.png)

---

## Highlights

| | |
|---|---|
| **Learned lead-vehicle forecaster** | 2-layer GRU (PyTorch) that predicts the lead car's speed 6 s ahead from 3 s of noisy radar history. On unseen traffic it has **34 % lower forecast error** than the constant-velocity assumption. |
| **Safer closed loop** | MPC-GRU vs. standard MPC-CV, median over 30 unseen traffic runs: **+18 % minimum time-to-collision**, **−42 % peak safe-distance violation**, **−9 % jerk**, **−6 % peak deceleration**. |
| **Real-time** | Sparse QP with 300 variables, warm-started OSQP: **0.55 ms mean solve** (5× faster than MPC-CV, whose surprised late braking makes the QP harder). |
| **Always-feasible safety** | Hard actuator limits (−3…2 m/s², 5 m/s³ jerk) plus a soft 1 s-headway constraint with an exact-penalty slack. Inexact solves fall back to a safe action. |
| **Reproducible benchmark** | 5 controllers × 4 hand-made + 30 Monte-Carlo scenarios, a fixed seed split (train / val / test never overlap), unit tests and CI. |

## Results

### Forecasting: learning beats physics-based extrapolation

![Forecast RMSE](docs/figures/forecast_rmse.png)

| Lead-speed RMSE (m/s) | @1 s | @3 s | @6 s | mean |
|---|---|---|---|---|
| Constant velocity | 0.87 | 2.39 | 4.09 | 2.25 |
| Constant acceleration | 0.38 | 1.65 | 3.45 | 1.64 |
| **GRU (ours)** | **0.32** | **1.47** | **3.20** | **1.48** |

### Closed loop: Monte-Carlo on 30 unseen traffic seeds (median)

![Monte-Carlo summary](docs/figures/monte_carlo_summary.png)

| Controller | Collisions | Min TTC [s] ↑ | Max safe-dist. violation [m] ↓ | Jerk RMS ↓ | Max decel ↓ | Solve [ms] |
|---|---|---|---|---|---|---|
| PID (industry baseline) | 0 | 3.77 | 3.53 | 0.385 | 2.50 | – |
| MPC-CV (textbook) | 0 | 3.22 | 5.61 | 0.410 | 2.50 | 2.79 |
| MPC-CA | 0 | 3.77 | 3.36 | 0.372 | 2.41 | 0.95 |
| **MPC-GRU (ours)** | 0 | **3.82** | **3.24** | 0.373 | 2.35 | **0.55** |
| MPC-Oracle (perfect future, upper bound) | 0 | 4.00 | 3.40 | 0.310 | 2.23 | 0.34 |

These are honest numbers. The GRU recovers most of the gap between the constant-velocity MPC and the oracle. It beats every deployable baseline on safety margin, and it is on par with a well-tuned constant-acceleration model on comfort. The textbook MPC-CV has the tightest spacing error, because it follows more aggressively and buys that with a smaller safety margin. Full per-scenario tables are in [`results/summary.md`](results/summary.md).

### From dissertation (v1) to NeuroCruise (v2)

![Legacy vs NeuroCruise](docs/figures/legacy_vs_neurocruise.png)

Re-analysing the original Simulink logs showed why the v1 metrics were poor: RMSE ≈ 32.7 m/s and a "minimum distance violation" of ≈ 268 m. The MPC output weights were `[1 0]`, so the spacing output was never penalised. The input then saturated bang-bang between −3 and +2 m/s², and the ego speed oscillated down to −30 m/s. v2 fixes the root causes:

* the inter-vehicle **gap is part of the state** and spacing error is penalised explicitly;
* the speed reference is `min(v_set, predicted v_lead)`, and a soft upper bound at `v_set` is added;
* the actuator lag (τ = 0.5 s) is modelled exactly with ZOH discretisation;
* a jerk penalty and hard rate limit give comfort, and the plant cannot reverse.

## Architecture

```
            radar (gap, range-rate)            ego sensors (v, a)
                     │                                │
                     ▼                                │
       ┌──────────────────────────┐                   │
       │  Lead forecaster         │  v_lead[k..k+N]   │
       │  CV | CA | GRU | Oracle  │──────────┐        │
       └──────────────────────────┘          ▼        ▼
                                   ┌─────────────────────────────┐
                                   │  Sparse QP MPC (OSQP)        │
                                   │  N = 60 (6 s), Ts = 0.1 s    │
                                   │  min gap/speed/jerk cost     │
                                   │  s.t. dynamics, u, Δu,       │
                                   │       soft headway ≥ 1 s     │
                                   └──────────────┬──────────────┘
                                                  │ u (accel cmd)
                                                  ▼
                               ego longitudinal plant  x = [gap, v, a]
                               d' = v_lead − v,  v' = a − k_drag v,  a' = (u − a)/τ
```

```
neurocruise/
├── vehicle.py          # exact ZOH model from the dissertation's G(s)=1/((τs+1)(s+k))
├── safety.py           # eq. 3.26 safe distance, dynamic set-speed, TTC
├── scenarios.py        # highway, stop-and-go, hard brake, cut-in, stochastic traffic
├── controllers/
│   ├── mpc.py          # spacing-aware sparse MPC (OSQP)
│   └── pid.py          # PD spacing + cruise override baseline
├── predictors/
│   ├── base.py         # constant-velocity, constant-acceleration, oracle
│   └── gru.py          # PyTorch GRU forecaster
├── simulate.py         # closed-loop runner with radar noise and cut-in events
└── metrics.py          # TTC, headway, jerk, safe-distance violation, RMSE, settling
```

## Quick start

```bash
git clone https://github.com/blessedefe4real/NeuroCruise.git && cd NeuroCruise
pip install -e ".[ml,dev]"

pytest -q                                   # unit tests
python scripts/train_predictor.py           # ~4 min on CPU, writes models/lead_gru.pt
python scripts/benchmark.py                 # full benchmark + figures
python scripts/legacy_comparison.py         # v1 vs v2 plot
```

```python
from neurocruise import scenarios as S
from neurocruise.controllers import ACCMPC
from neurocruise.predictors.gru import GRUPredictor
from neurocruise.simulate import simulate
from neurocruise.metrics import compute_metrics

mpc = ACCMPC(predictor=GRUPredictor.load("models/lead_gru.pt"))
trace = simulate(mpc, S.hard_brake())
print(compute_metrics(trace))
```

## Roadmap

- [x] Python port of the dissertation model, safe-distance law and dynamic set-speed
- [x] Spacing-aware, always-feasible MPC with OSQP
- [x] GRU lead-vehicle forecaster and learning-augmented MPC
- [x] Monte-Carlo benchmark, CI
- [ ] **Deep RL agent (SAC)** in a Gymnasium environment, benchmarked against MPC
- [ ] **Neural MPC**: imitation-learned policy for embedded ECUs, with an MPC safety fallback
- [ ] **Bayesian auto-tuning** (Optuna) of MPC weights and horizons, replacing the manual CH sweep
- [ ] Uncertainty-aware forecasting (quantile / ensemble GRU) → chance-constrained MPC
- [ ] Validation on real trajectories (highD / NGSIM datasets)
- [ ] Interactive Streamlit dashboard

## Author

**Blessed Efosa Jegbefumwen**, MSc Advanced Control Systems, University of Salford.
Supervisor of the original dissertation: Dr Amir Nourian.

Licensed under MIT.
