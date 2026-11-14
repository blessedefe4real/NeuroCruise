# NeuroCruise

**Learning-augmented Model Predictive Control for Adaptive Cruise Control**

[![CI](https://github.com/blessedefe4real/NeuroCruise/actions/workflows/ci.yml/badge.svg)](https://github.com/blessedefe4real/NeuroCruise/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU%20%7C%20MLP-ee4c2c)
![RL](https://img.shields.io/badge/RL-SAC%20%2B%20safety%20shield-6250d6)
![Solver](https://img.shields.io/badge/QP-OSQP-1d4f8f)
![License](https://img.shields.io/badge/license-MIT-green)

NeuroCruise is an open-source adaptive cruise control (ACC) research stack. It combines **optimal control** with **machine learning** in five ways and benchmarks every combination on the same simulator and the same unseen traffic:

| Module | Technique | What it buys |
|---|---|---|
| **Traffic forecasting** | PyTorch GRU predicts the lead car's speed 6 s ahead | 34 % lower forecast error than the constant-velocity assumption |
| **Uncertainty-aware MPC** | Quantile GRU (10/50/90 %) → MPC safety constraint tightened against the pessimistic forecast | calibrated bands (79 % coverage for a nominal 80 %), −9 % safe-distance violation |
| **Bayesian auto-tuning** | Optuna TPE over cost weights and horizon | −50 % safe-distance violation vs. textbook MPC, 8× faster solve |
| **Neural MPC** | MLP distilled from the MPC with DAgger, plus an MPC safety fallback | same safety as the MPC at **0.03 ms/step (≈18× faster)**, so it fits embedded ECUs |
| **Deep RL** | Soft Actor-Critic in a Gymnasium env, plus an RSS-style safety shield | an honest study of why RL needs a shield: collisions without it, over-cautious with it |

It is the v2 of my MSc dissertation, *"Simulation and Analysis of Adaptive Cruise Control using Model Predictive Control"* (MSc Advanced Control Systems, University of Salford, 2025). The original MATLAB/Simulink work is kept in [`legacy/matlab`](legacy/matlab).

![Hard-brake scenario](docs/figures/scenario_hard_brake.png)

**Try it interactively:** `streamlit run app.py` opens a dashboard where you pick the scenario, set speed, time gap, radar noise and controllers, then compare the KPIs side by side.

---

## Results

All numbers come from `python scripts/benchmark.py`: **30 held-out random-traffic seeds** (never used for training or tuning) plus 4 hand-crafted scenarios, all from one simulator with radar noise, a 0.5 s actuator lag and identical actuator limits (−3…+2 m/s², 5 m/s³ jerk).

### Monte-Carlo benchmark (median over 30 unseen traffic seeds)

![Monte-Carlo summary](docs/figures/monte_carlo_summary.png)

| Controller | Collisions (all 34 runs) | Min TTC [s] ↑ | Max safe-dist. violation [m] ↓ | Jerk RMS ↓ | Spacing RMSE [m] ↓ | Compute [ms/step] |
|---|---|---|---|---|---|---|
| PID (industry baseline) | 0 | 3.77 | 3.53 | 0.385 | 1.49 | – |
| MPC-CV (textbook MPC) | 0 | 3.22 | 5.61 | 0.410 | **0.73** | 2.39 |
| MPC-CA (physics extrapolation) | 0 | 3.77 | 3.36 | 0.372 | 0.85 | 0.92 |
| **MPC-GRU** (learned forecast) | 0 | 3.82 | 3.24 | 0.373 | 0.85 | 0.51 |
| **MPC-GRU-Tuned** (+ Optuna) | 0 | 3.84 | **2.79** | **0.367** | 0.98 | 0.30 |
| **MPC-QGRU-Robust** (+ uncertainty) | 0 | 3.88 | 2.95 | 0.380 | 0.96 | 2.53 |
| **NeuralMPC + Fallback** (distilled) | 0 | 3.80 | 3.18 | 0.406 | 0.95 | **0.029** |
| SAC (deep RL, raw) | **3** | 3.50 | 6.36 | 0.614 | 2.52 | 0.28 |
| SAC + Safety Shield | 0 | **4.72** | 2.51 | 1.080 | 7.62 | 0.29 |
| MPC-Oracle (perfect future, upper bound) | 0 | 4.00 | 3.40 | 0.310 | 0.93 | 0.32 |

**Takeaways**

1. **Learning what the car ahead will do is worth more than tuning.** Swapping the constant-velocity assumption for the GRU forecast gives +18 % minimum time-to-collision and −42 % peak safe-distance violation. It also makes the QP easier, at 0.51 ms instead of 2.39 ms.
2. **Bayesian tuning stacks on top.** The tuned MPC-GRU halves the safe-distance violation of the textbook MPC (5.61 → 2.79 m) and is the smoothest deployable controller. The trade-off is slightly looser spacing (0.73 → 0.98 m RMSE).
3. **Distillation works.** The neural MPC reproduces the MPC-GRU's safety metrics within 2 % while running about 18× faster. Its fallback hands control back to the full MPC only in critical headway situations.
4. **Uncertainty helps safety at a compute cost.** Planning against the 10 % quantile reduces violations and peak braking. The tighter constraints make the QP harder to solve.
5. **RL alone is not safe.** The SAC agent learned smooth highway driving but crashed in the hard-brake and cut-in tests and in 1 of 30 random runs. The RSS-style shield removes every collision, but it intervenes 46 % of the time, which gives 9× worse spacing and 3× more jerk than MPC. Model-based control with learned components is the better architecture here.

### Forecasting and training diagnostics

![Training diagnostics](docs/figures/training_diagnostics.png)

| Lead-speed RMSE (m/s), unseen traffic | @1 s | @3 s | @6 s | mean |
|---|---|---|---|---|
| Constant velocity | 0.87 | 2.39 | 4.09 | 2.25 |
| Constant acceleration | 0.38 | 1.65 | 3.45 | 1.64 |
| **GRU** | **0.32** | **1.47** | **3.20** | **1.48** |
| Quantile GRU (median) | 0.32 | 1.48 | 3.19 | 1.48 |

The right-hand panel shows why the probabilistic model matters. One second into a hard brake, the median forecast under-predicts how far the lead will slow at 6 s, but the truth stays inside the 10–90 % band. The robust MPC plans against the lower edge of that band.

### From dissertation (v1) to NeuroCruise (v2)

![Legacy vs NeuroCruise](docs/figures/legacy_vs_neurocruise.png)

Re-analysing the original Simulink logs showed why the v1 metrics were poor: RMSE ≈ 32.7 m/s and a "minimum distance violation" of ≈ 268 m. The MPC output weights were `[1 0]`, so the spacing output was never penalised. The input then saturated bang-bang between −3 and +2 m/s², and the ego speed oscillated down to −30 m/s. v2 fixes the root causes:

* the inter-vehicle **gap is part of the state** and spacing error is penalised explicitly;
* the speed reference is `min(v_set, predicted v_lead)`, with a soft upper bound at `v_set`;
* the actuator lag (τ = 0.5 s) is modelled exactly with ZOH discretisation;
* a jerk penalty and hard rate limit give comfort, and the plant cannot reverse.

## Architecture

```
            radar (gap, range-rate)                    ego sensors (v, a)
                     │                                         │
                     ▼                                         │
   ┌────────────────────────────────────┐                      │
   │ Lead forecaster                     │ median + 10 % band   │
   │ CV | CA | GRU | Quantile GRU | Oracle├────────────┐        │
   └────────────────────────────────────┘            ▼        ▼
                                       ┌──────────────────────────────────┐
     Optuna (offline) ───weights, N───▶│ Sparse QP MPC (OSQP)             │
                                       │ min  gap/speed/effort/jerk       │
                                       │ s.t. dynamics, |u|, |Δu|,        │
                                       │      soft headway ≥ 1 s (+robust │
                                       │      tightening from the band)   │
                                       └───────┬───────────────┬──────────┘
                              DAgger labels    │               │ u
                                               ▼               │
                                ┌─────────────────────────┐    │
                                │ Neural MPC (MLP, NumPy) │────┤ (MPC fallback when headway is critical)
                                └─────────────────────────┘    │
   ┌───────────────────────────────┐   RSS safety shield       │
   │ SAC policy (stable-baselines3)│──────────────────────────▶│
   └───────────────────────────────┘                           ▼
                                   ego plant  x = [gap, v, a]
                                   d' = v_lead − v,  v' = a − k_drag v,  a' = (u − a)/τ
```

```
neurocruise/
├── vehicle.py          # exact ZOH model of the dissertation's G(s)=1/((τs+1)(s+k))
├── safety.py           # eq. 3.26 safe distance, dynamic set-speed, TTC
├── scenarios.py        # highway, stop-and-go, hard brake, cut-in, stochastic traffic
├── controllers/        # spacing-aware sparse MPC (OSQP), PID baseline
├── predictors/         # CV, CA, oracle, GRU and quantile-GRU forecasters
├── imitation.py        # neural MPC (DAgger) + NumPy inference + MPC fallback
├── rl/                 # Gymnasium env, SAC controller, RSS-style safety shield
├── simulate.py         # closed-loop runner with radar noise and cut-in events
└── metrics.py          # TTC, headway, jerk, safe-distance violation, RMSE, settling
app.py                  # Streamlit dashboard
scripts/                # train_predictor, train_rl, train_neural_mpc, tune_mpc, benchmark, figures
models/                 # trained weights (GRU, quantile GRU, neural MPC, SAC)
```

## Quick start

```bash
git clone https://github.com/blessedefe4real/NeuroCruise.git && cd NeuroCruise
pip install -e ".[ml,app,dev]"

pytest -q                                   # unit tests
streamlit run app.py                        # interactive dashboard
python scripts/benchmark.py                 # full benchmark + figures (~15 min)
```

Reproduce the trained models (all on CPU):

```bash
python scripts/train_predictor.py                                        # GRU, ~4 min
python scripts/train_predictor.py --quantiles 0.1,0.5,0.9 --out models/lead_qgru.pt
python scripts/train_neural_mpc.py                                       # DAgger, ~15 min
python scripts/tune_mpc.py --trials 30                                   # Optuna, ~6 min
python scripts/train_rl.py --steps 200000                                # SAC, ~1-2 h
python scripts/make_figures.py
```

```python
from neurocruise import scenarios as S
from neurocruise.controllers import ACCMPC
from neurocruise.predictors.gru import GRUPredictor
from neurocruise.simulate import simulate
from neurocruise.metrics import compute_metrics

mpc = ACCMPC(predictor=GRUPredictor.load("models/lead_qgru.pt"), robust=True)
print(compute_metrics(simulate(mpc, S.hard_brake())))
```

## Methodology notes

* **No data leakage.** Training seeds `0–599`, validation `5000+`, DAgger `600+`, Optuna `7000+` and test `10000–10029` are disjoint. The four named scenarios are never trained on.
* **Same plant for everyone.** Every controller sees noisy radar (σ = 0.05 m/s), the same 0.5 s actuator lag and the same rate and saturation limits.
* **RL training.** SAC trained for 130k steps; the evaluation return plateaued after about 90k steps, so that checkpoint is kept (see diagnostics figure).
* **Limitations.** Synthetic traffic only. Validation on real trajectory datasets (highD / NGSIM) is the next step, and both need registration to download.

## Roadmap

- [x] Python port of the dissertation model, safe-distance law and dynamic set-speed
- [x] Spacing-aware, always-feasible MPC with OSQP
- [x] GRU lead-vehicle forecaster and learning-augmented MPC
- [x] Quantile forecaster and uncertainty-aware (robust) MPC
- [x] Bayesian auto-tuning with Optuna
- [x] Neural MPC via DAgger with safety fallback
- [x] SAC deep-RL agent with RSS-style safety shield
- [x] Streamlit dashboard, Monte-Carlo benchmark, CI
- [ ] Validation on real trajectories (highD / NGSIM)
- [ ] Multi-vehicle platoon / string-stability study
- [ ] C code generation of the neural MPC for a microcontroller target

## Author

**Blessed Efosa Jegbefumwen**, MSc Advanced Control Systems, University of Salford.
Supervisor of the original dissertation: Dr Amir Nourian.

Licensed under MIT.
