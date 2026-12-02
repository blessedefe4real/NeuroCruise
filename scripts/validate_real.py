"""Real-world validation on NGSIM US-101 trajectories.

1. Forecast accuracy of every lead predictor on real drivers (zero-shot sim-to-real).
2. Fine-tune the GRU on real traffic (disjoint train / test trajectories).
3. Closed-loop benchmark of the controllers behind real lead vehicles.

    python scripts/fetch_ngsim.py          # once
    python scripts/validate_real.py --n-closed-loop 50
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import STYLE, style_axes  # noqa: E402

from neurocruise.controllers import ACCMPC, PIDACC  # noqa: E402
from neurocruise.datasets import DEFAULT_PATH, load_speed_traces, real_scenarios  # noqa: E402
from neurocruise.metrics import compute_metrics  # noqa: E402
from neurocruise.predictors import ConstantAcceleration, ConstantVelocity, Oracle  # noqa: E402
from neurocruise.predictors.gru import GRUPredictor, build_dataset, make_features  # noqa: E402
from neurocruise.simulate import simulate  # noqa: E402

warnings.filterwarnings("ignore")
INK = "#0b0b0b"


def horizon_rmse(predictors, scs, cfg, stride=10):
    errs = {p.name: [] for p in predictors}
    rng = np.random.default_rng(0)
    for sc in scs:
        v = sc.v_lead
        for k in range(cfg.history_len, len(v) - cfg.horizon, stride):
            hist = v[k - cfg.history_len + 1:k + 1] + rng.normal(0, 0.05, cfg.history_len)
            for p in predictors:
                errs[p.name].append(p.predict(hist, cfg.horizon, 0.1) - v[k:k + cfg.horizon])
    return {n: np.sqrt(np.mean(np.square(e), axis=0)) for n, e in errs.items()}


def finetune(base_path, train_scs, epochs=8, lr=3e-4, out="models/lead_gru_ngsim.pt", name="gru_ngsim"):
    ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    pred = GRUPredictor.load(base_path)
    model, cfg = pred.model, pred.cfg
    X, Y = build_dataset(train_scs, cfg, stride=2, seed=3)
    f, v = make_features(X, 0.1)
    f, v, Y = torch.from_numpy(f), torch.from_numpy(v), torch.from_numpy(Y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.05)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(f))
        for i in range(0, len(f), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(model(f[idx], v[idx]), Y[idx]).backward()
            opt.step()
    model.eval()
    out = Path(out)
    torch.save({"cfg": ckpt["cfg"], "state_dict": model.state_dict()}, out)
    print(f"fine-tuned on {len(X):,} real windows -> {out}")
    p = GRUPredictor(model, cfg); p.name = name
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_PATH))
    ap.add_argument("--n-closed-loop", type=int, default=50)
    args = ap.parse_args()
    torch.manual_seed(0)

    traces = load_speed_traces(args.data)
    scs = real_scenarios(traces)
    train, test = scs[0::2], scs[1::2]          # disjoint vehicles
    print(f"{len(traces)} real trajectories: {len(train)} fine-tune / {len(test)} test, "
          f"{sum(len(t) for t in traces) / 36000:.1f} h of driving")

    # ---- 1 + 2: forecasting -------------------------------------------------
    gru = GRUPredictor.load("models/lead_gru.pt")
    qgru = GRUPredictor.load("models/lead_qgru.pt")
    gru_ft = finetune("models/lead_gru.pt", train)
    cfg = gru.cfg
    curves = horizon_rmse([ConstantVelocity(), ConstantAcceleration(), gru, gru_ft], test, cfg)
    fc = {n: {"rmse_1s": float(c[10]), "rmse_3s": float(c[30]), "rmse_6s": float(c[-1]), "mean": float(c.mean())}
          for n, c in curves.items()}

    # quantile calibration on real data (zero-shot)
    X, Y = build_dataset(test, cfg, stride=10, seed=7)
    f, v = make_features(X, 0.1)
    with torch.no_grad():
        P = qgru.model(torch.from_numpy(f), torch.from_numpy(v)).numpy()
    coverage = float(((Y >= P[..., 0]) & (Y <= P[..., -1])).mean())

    # ---- 3: closed loop -------------------------------------------------------
    from neurocruise.imitation import NeuralMPC, NumpyMLP
    from neurocruise.rl.agent import SACController
    ctrls = [PIDACC(), ACCMPC(predictor=ConstantVelocity()), ACCMPC(predictor=ConstantAcceleration()),
             ACCMPC(predictor=gru), ACCMPC(predictor=gru_ft, name="MPC-GRU-NGSIM"),
             ACCMPC(predictor=GRUPredictor.load("models/lead_qgru.pt"), robust=True),
             NeuralMPC(NumpyMLP.load("models/neural_mpc.npz"), fallback=ACCMPC(predictor=gru)),
             SACController("models/sac_acc.zip"), SACController("models/sac_acc.zip", shield=True),
             ACCMPC(predictor=Oracle())]
    rows = []
    for sc in test[: args.n_closed_loop]:
        for c in ctrls:
            m = compute_metrics(simulate(c, sc)); m.update(scenario=sc.name, controller=c.name)
            rows.append(m)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/real_world_benchmark.csv", index=False)
    cols = ["collision", "min_ttc_s", "max_safe_dist_violation_m", "gap_rmse_m", "speed_rmse_mps", "jerk_rms",
            "max_decel", "solve_ms_mean"]
    order = [c.name for c in ctrls]
    summ = df.groupby("controller")[cols].agg(
        {c: ("sum" if c == "collision" else "median") for c in cols}).reindex(order)
    json.dump({"n_traces": len(traces), "n_test": len(test), "forecast": fc, "qgru_80pct_coverage": coverage,
               "curves": {k: c.tolist() for k, c in curves.items()}},
              open("results/real_world_forecast.json", "w"), indent=2)
    with open("results/real_world.md", "w") as fh:
        fh.write(f"# Real-world validation: NGSIM US-101\n\n{len(test)} held-out real trajectories; "
                 f"closed loop on {min(args.n_closed_loop, len(test))} of them (collision = count, others = median).\n\n")
        fh.write(pd.DataFrame(fc).T.round(3).to_markdown() + f"\n\nQuantile-GRU 10-90 % coverage on real data: "
                 f"{coverage:.1%}\n\n" + summ.round(3).to_markdown() + "\n")
    print(pd.DataFrame(fc).T.round(3).to_string()); print("coverage", round(coverage, 3))
    print(summ.round(3).to_string())

    # ---- figure ---------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    ax = axes[0]
    for tr, col in zip(traces[1:6:2], ("#0b0b0b", "#52514e", "#a3a29e")):
        ax.plot(np.arange(len(tr)) * 0.1, tr, lw=1.5, color=col)
    ax.set_title("Examples of real lead-vehicle speed (NGSIM US-101)", fontsize=10, color=INK)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Speed [m/s]"); style_axes(ax)
    ax = axes[1]
    lab = {"cv": ("Constant velocity", "MPC-CV"), "ca": ("Constant acceleration", "MPC-CA"),
           "gru": ("GRU, synthetic-only (zero-shot)", "MPC-GRU"), "gru_ngsim": ("GRU, fine-tuned on NGSIM", "MPC-GRU-Tuned")}
    for k, c in curves.items():
        ax.plot(np.arange(len(c)) * 0.1, c, label=lab[k][0], **STYLE[lab[k][1]])
    ax.set_title("Forecast error on unseen real drivers", fontsize=10, color=INK)
    ax.set_xlabel("Horizon [s]"); ax.set_ylabel("Lead-speed RMSE [m/s]"); ax.legend(frameon=False, fontsize=8)
    style_axes(ax)
    ax = axes[2]
    show = [c for c in order if c not in ("SAC",)]
    vals = summ.loc[show, "max_safe_dist_violation_m"]
    colors = [STYLE.get(c, STYLE["MPC-GRU-Tuned"])["color"] for c in show]
    ax.bar(range(len(show)), vals.values, color=colors, edgecolor="white", linewidth=2)
    for i, val in enumerate(vals.values):
        ax.text(i, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(show))); ax.set_xticklabels(show, rotation=35, ha="right", fontsize=8)
    ax.set_title("Closed loop behind real drivers: max safe-distance violation [m] ↓", fontsize=10, color=INK)
    style_axes(ax)
    fig.tight_layout(); fig.savefig("docs/figures/real_world_validation.png", dpi=150)


if __name__ == "__main__":
    main()
