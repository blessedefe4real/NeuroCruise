"""Bayesian optimisation (Optuna TPE) of the MPC weights and horizon.

Replaces the dissertation's manual control-horizon sweep (CH = 5/10/15) with
a data-driven search over the whole cost function, scored by one
safety-first scalar objective on *training* traffic only.

    python scripts/tune_mpc.py --trials 30
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import optuna

from neurocruise import scenarios as S
from neurocruise.config import MPCWeights
from neurocruise.controllers import ACCMPC
from neurocruise.metrics import compute_metrics
from neurocruise.predictors.gru import GRUPredictor
from neurocruise.simulate import simulate

warnings.filterwarnings("ignore")


def score(m: dict) -> float:
    """Lower is better. Safety terms dominate, then comfort, then tracking."""
    return (100.0 * m["collision"]
            + 1.0 * m["max_safe_dist_violation_m"]
            + 0.2 * m["time_headway_below_1s_pct"]
            + 4.0 * m["jerk_rms"]
            + 0.5 * m["gap_rmse_m"]
            + 0.5 * m["speed_rmse_mps"])


def evaluate(weights: MPCWeights, horizon: int, scs, predictor) -> float:
    ctrl = ACCMPC(horizon=horizon, predictor=predictor, weights=weights)
    return float(np.mean([score(compute_metrics(simulate(ctrl, sc))) for sc in scs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--n-scen", type=int, default=8)
    args = ap.parse_args()
    pred = GRUPredictor.load("models/lead_gru.pt")
    train = [S.random_traffic(7000 + i, duration=60) for i in range(args.n_scen)]

    def objective(trial):
        w = MPCWeights(q_gap=trial.suggest_float("q_gap", 0.05, 5, log=True),
                       q_speed=trial.suggest_float("q_speed", 0.1, 10, log=True),
                       r_u=trial.suggest_float("r_u", 0.01, 5, log=True),
                       r_du=trial.suggest_float("r_du", 1, 200, log=True))
        horizon = trial.suggest_categorical("horizon", [30, 40, 60])
        return evaluate(w, horizon, train, pred)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    default = MPCWeights()
    study.enqueue_trial({"q_gap": default.q_gap, "q_speed": default.q_speed, "r_u": default.r_u,
                         "r_du": default.r_du, "horizon": 60})          # trial 0 = hand-tuned baseline
    study.optimize(objective, n_trials=args.trials)
    best = dict(study.best_params)
    out = {"best_params": best, "best_train_score": study.best_value,
           "default_train_score": study.trials[0].value,
           "history": [{"trial": t.number, "score": t.value, **t.params} for t in study.trials]}
    Path("results").mkdir(exist_ok=True)
    json.dump(out, open("results/tuned_mpc.json", "w"), indent=2)
    print(json.dumps({k: out[k] for k in ("best_params", "best_train_score", "default_train_score")}, indent=2))


if __name__ == "__main__":
    main()
