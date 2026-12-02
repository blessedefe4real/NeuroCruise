"""Statistical rigour for the headline claims.

1. Bootstrap 95 % confidence intervals for every controller and metric on the
   30-seed Monte-Carlo benchmark, plus *paired* bootstrap CIs for the key
   comparisons (same traffic seed, two controllers).
2. Training-seed variance: closed-loop results of MPC-GRU with 5 independently
   trained GRUs and of SAC with 3 independently trained agents.

    python scripts/statistics.py --train-seeds      # trains GRU seeds 1-4 first (~20 min)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from neurocruise import scenarios as S
from neurocruise.controllers import ACCMPC
from neurocruise.metrics import compute_metrics
from neurocruise.predictors.gru import GRUPredictor
from neurocruise.simulate import simulate

warnings.filterwarnings("ignore")
METRICS = ["min_ttc_s", "max_safe_dist_violation_m", "jerk_rms", "gap_rmse_m"]
B = 5000
rng = np.random.default_rng(0)


def boot_median_ci(x):
    x = np.asarray(x)
    meds = np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def paired(df, a, b, metric):
    pa = df[df.controller == a].set_index("scenario")[metric]
    pb = df[df.controller == b].set_index("scenario")[metric]
    common = pa.index.intersection(pb.index)
    rel = (pa[common].values - pb[common].values) / np.maximum(np.abs(pb[common].values), 1e-9)
    boots = np.median(rel[rng.integers(0, len(rel), (B, len(rel)))], axis=1)
    return float(np.median(rel)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), \
        float(np.mean(rel < 0))


def mc_eval(ctrl, n=30):
    return pd.DataFrame([compute_metrics(simulate(ctrl, S.random_traffic(10000 + s))) for s in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-seeds", action="store_true")
    args = ap.parse_args()

    # ---- 1. bootstrap CIs on the existing benchmark ------------------------------------
    df = pd.read_csv("results/benchmark.csv")
    mc = df[df.scenario.str.startswith("random_")]
    ci_rows = []
    for c in mc.controller.unique():
        for m in METRICS:
            med, lo, hi = boot_median_ci(mc[mc.controller == c][m])
            ci_rows.append({"controller": c, "metric": m, "median": med, "ci_low": lo, "ci_high": hi})
    ci = pd.DataFrame(ci_rows)
    comps = [("MPC-GRU", "MPC-CV"), ("MPC-GRU-Tuned", "MPC-CV"), ("MPC-QGRU-Robust", "MPC-GRU"),
             ("NeuralMPC+Fallback", "MPC-GRU"), ("MPC-GRU", "MPC-CA")]
    pr = []
    for a, b in comps:
        for m in ("min_ttc_s", "max_safe_dist_violation_m", "jerk_rms"):
            med, lo, hi, frac = paired(mc, a, b, m)
            pr.append({"comparison": f"{a} vs {b}", "metric": m, "median_rel_change_%": 100 * med,
                       "ci95_low_%": 100 * lo, "ci95_high_%": 100 * hi, "share_of_seeds_lower_%": 100 * frac})
    pr = pd.DataFrame(pr)

    # ---- 2. training-seed variance -------------------------------------------------------
    seed_rows = []
    gru_paths = {0: Path("models/lead_gru.pt")}
    if args.train_seeds:
        Path("models/seeds").mkdir(parents=True, exist_ok=True)
        for s in range(1, 5):
            p = Path(f"models/seeds/lead_gru_s{s}.pt")
            if not p.exists():
                subprocess.run([sys.executable, "scripts/train_predictor.py", "--seed", str(s), "--out", str(p),
                                "--eval-out", f"results/seeds_predictor_eval_s{s}.json"], check=True)
    for p in sorted(Path("models/seeds").glob("lead_gru_s*.pt")):
        gru_paths[int(p.stem.split("_s")[-1])] = p
    for s, p in sorted(gru_paths.items()):
        m = mc_eval(ACCMPC(predictor=GRUPredictor.load(p)))
        ev = Path("results/predictor_eval.json" if s == 0 else f"results/seeds_predictor_eval_s{s}.json")
        fr = json.load(open(ev))["test_forecast_rmse"]["gru"]["rmse_mean"] if ev.exists() else np.nan
        seed_rows.append({"model": "MPC-GRU", "train_seed": s, "forecast_rmse_mean": fr,
                          **{k: float(m[k].median()) for k in METRICS}, "collisions": int(m.collision.sum())})
        print("GRU seed", s, seed_rows[-1], flush=True)
    sac = {0: Path("models/sac_acc.zip")}
    for p in sorted(Path("models").glob("sac_acc_seed*.zip")):
        sac[int(p.stem.split("seed")[-1])] = p
    from neurocruise.rl.agent import SACController
    for s, p in sorted(sac.items()):
        for shield in (False, True):
            m = mc_eval(SACController(str(p), shield=shield))
            seed_rows.append({"model": "SAC+Shield" if shield else "SAC", "train_seed": s,
                              **{k: float(m[k].median()) for k in METRICS}, "collisions": int(m.collision.sum())})
            print("SAC seed", s, seed_rows[-1], flush=True)
    seeds = pd.DataFrame(seed_rows)
    seed_summary = seeds.groupby("model")[METRICS + ["collisions"]].agg(["mean", "std"])

    ci.to_csv("results/bootstrap_ci.csv", index=False)
    pr.to_csv("results/paired_comparisons.csv", index=False)
    seeds.to_csv("results/training_seeds.csv", index=False)
    with open("results/statistics.md", "w") as fh:
        fh.write("# Statistical analysis\n\n## Paired comparisons (30 unseen traffic seeds, bootstrap 95 % CI)\n\n"
                 "Relative change of the per-seed metric (negative = lower).\n\n" + pr.round(1).to_markdown(index=False)
                 + "\n\n## Median with bootstrap 95 % CI\n\n" + ci.round(3).to_markdown(index=False)
                 + "\n\n## Training-seed variance\n\n" + seeds.round(3).to_markdown(index=False)
                 + "\n\n" + seed_summary.round(3).to_markdown() + "\n")
    print(pr.round(1).to_string()); print(seed_summary.round(3).to_string())


if __name__ == "__main__":
    main()
