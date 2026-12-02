"""Free-flow motorway validation on highD, with a human-driver baseline.

Put the highD CSV files (XX_recordingMeta.csv, XX_tracksMeta.csv, XX_tracks.csv)
in data/highd/ and run:

    python scripts/validate_highd.py --episodes 200

Recordings are split by recording id (even = fine-tuning, odd = test), so no
vehicle, time window or traffic situation is shared between the two halves.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import STYLE, style_axes  # noqa: E402
from validate_real import finetune, horizon_rmse  # noqa: E402

from neurocruise import highd  # noqa: E402
from neurocruise.config import ACCParams  # noqa: E402
from neurocruise.controllers import ACCMPC, PIDACC  # noqa: E402
from neurocruise.datasets import real_scenarios  # noqa: E402
from neurocruise.metrics import compute_metrics  # noqa: E402
from neurocruise.predictors import ConstantAcceleration, ConstantVelocity  # noqa: E402
from neurocruise.predictors.gru import GRUPredictor  # noqa: E402
from neurocruise.simulate import simulate  # noqa: E402

warnings.filterwarnings("ignore")
INK = "#0b0b0b"
HUMAN = dict(color="#0b0b0b", lw=2.0, ls="-")
METRICS = ["collision", "min_ttc_s", "min_headway_s", "max_safe_dist_violation_m", "jerk_rms", "max_decel"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(highd.DEFAULT_DIR))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--v-set", type=float, default=40.0, help="ACC set speed on the motorway [m/s]")
    args = ap.parse_args()
    torch.manual_seed(0)
    recs = highd.recording_ids(args.data)
    if not recs:
        sys.exit(f"No highD files found in {args.data}. Request access at https://www.highd-dataset.com")
    train_r, test_r = [r for r in recs if r % 2 == 0], [r for r in recs if r % 2 == 1]
    if not train_r or not test_r:
        train_r, test_r = recs[:1], recs[-1:]

    # ---- forecasting ---------------------------------------------------------------
    tr_tr = real_scenarios(highd.load_lead_traces(args.data, train_r))
    te_tr = real_scenarios(highd.load_lead_traces(args.data, test_r))
    print(f"highD: {len(recs)} recordings, {len(tr_tr)} fine-tune / {len(te_tr)} test car trajectories")
    gru = GRUPredictor.load("models/lead_gru.pt")
    preds = [ConstantVelocity(), ConstantAcceleration(), gru]
    if Path("models/lead_gru_ngsim.pt").exists():
        p = GRUPredictor.load("models/lead_gru_ngsim.pt"); p.name = "gru_ngsim"; preds.append(p)
    gru_h = finetune("models/lead_gru.pt", tr_tr, out="models/lead_gru_highd.pt", name="gru_highd")
    preds.append(gru_h)
    curves = horizon_rmse(preds, te_tr, gru.cfg, stride=5)
    fc = {n: {"rmse_1s": float(c[10]), "rmse_3s": float(c[30]), "rmse_6s": float(c[-1]), "mean": float(c.mean())}
          for n, c in curves.items()}

    # ---- closed loop vs human drivers ------------------------------------------------
    eps = highd.load_following_episodes(args.data, test_r)
    rng = np.random.default_rng(0)
    eps = [eps[i] for i in rng.permutation(len(eps))[: args.episodes]]
    acc = replace(ACCParams(), v_set=args.v_set)
    from neurocruise.imitation import NeuralMPC, NumpyMLP
    from neurocruise.rl.agent import SACController
    ctrls = [PIDACC(acc), ACCMPC(predictor=ConstantVelocity(), acc=acc), ACCMPC(predictor=gru, acc=acc),
             ACCMPC(predictor=gru_h, acc=acc, name="MPC-GRU-highD"),
             ACCMPC(predictor=GRUPredictor.load("models/lead_qgru.pt"), acc=acc, robust=True),
             NeuralMPC(NumpyMLP.load("models/neural_mpc.npz"), acc=acc, fallback=ACCMPC(predictor=gru, acc=acc)),
             SACController("models/sac_acc.zip", acc=acc, shield=True)]
    rows = []
    for ep in eps:
        m = compute_metrics(highd.human_trace(ep), acc)
        m.update(scenario=f"{ep.recording}_{ep.follower_id}", controller="Human driver",
                 mean_headway_s=float(np.mean(ep.gap / np.maximum(ep.v, 1.0))))
        rows.append(m)
        sc = highd.episode_scenario(ep)
        for c in ctrls:
            tr = simulate(c, sc, acc=acc)
            m = compute_metrics(tr, acc)
            m.update(scenario=f"{ep.recording}_{ep.follower_id}", controller=c.name,
                     mean_headway_s=float(np.mean(tr.d / np.maximum(tr.v, 1.0))))
            rows.append(m)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/highd_benchmark.csv", index=False)
    order = ["Human driver"] + [c.name for c in ctrls]
    cols = METRICS + ["mean_headway_s"]
    summ = df.groupby("controller")[cols].agg({c: ("sum" if c == "collision" else "median") for c in cols}).reindex(order)
    json.dump({"recordings": recs, "n_train_traces": len(tr_tr), "n_test_traces": len(te_tr), "n_episodes": len(eps),
               "forecast": fc, "curves": {k: c.tolist() for k, c in curves.items()}},
              open("results/highd_forecast.json", "w"), indent=2)
    with open("results/highd.md", "w") as fh:
        fh.write(f"# highD validation\n\n{len(te_tr)} test car trajectories, {len(eps)} human car-following episodes "
                 f"(recordings {test_r}). Collisions = count, others = median.\n\n"
                 + pd.DataFrame(fc).T.round(3).to_markdown() + "\n\n" + summ.round(3).to_markdown() + "\n")
    print(pd.DataFrame(fc).T.round(3).to_string()); print(summ.round(3).to_string())

    # ---- figure -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    names = {"cv": ("Constant velocity", "MPC-CV"), "ca": ("Constant acceleration", "MPC-CA"),
             "gru": ("GRU, synthetic only", "MPC-GRU"), "gru_ngsim": ("GRU, fine-tuned on NGSIM", "MPC-QGRU-Robust"),
             "gru_highd": ("GRU, fine-tuned on highD", "MPC-GRU-Tuned")}
    for k, c in curves.items():
        axes[0].plot(np.arange(len(c)) * 0.1, c, label=names[k][0], **STYLE[names[k][1]])
    axes[0].set_title("Forecast error on unseen highD drivers", fontsize=10, color=INK)
    axes[0].set_xlabel("Horizon [s]"); axes[0].set_ylabel("Lead-speed RMSE [m/s]")
    axes[0].legend(frameon=False, fontsize=8)
    for ax, metric, title in ((axes[1], "min_ttc_s", "Min time-to-collision [s] (higher is better)"),
                              (axes[2], "jerk_rms", "Jerk RMS [m/s³] (lower is better)")):
        vals = summ[metric]
        cols_ = [HUMAN["color"]] + [STYLE.get(c, STYLE["MPC-GRU-Tuned"])["color"] for c in order[1:]]
        ax.bar(range(len(order)), vals.values, color=cols_, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals.values):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10, color=INK)
    for ax in axes:
        style_axes(ax)
    fig.suptitle("highD German motorways: ACC controllers vs human drivers in the same situations", color=INK)
    fig.tight_layout(); fig.savefig("docs/figures/highd_validation.png", dpi=150)


if __name__ == "__main__":
    main()
