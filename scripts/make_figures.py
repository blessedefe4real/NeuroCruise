"""Training-diagnostics figures: RL learning curve, Optuna convergence, and
the probabilistic forecast band on the hard-brake scenario.

    python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, VIOLET, GREEN = "#2a78d6", "#eb6834", "#6250d6", "#008300"
FIG = Path("docs/figures")


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, labelsize=9)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # 1) RL learning curve
    ax = axes[0]
    rl = json.load(open("results/rl_learning_curve.json"))
    t = np.asarray(rl["timesteps"]) / 1000
    ax.plot(t, rl["mean_return"], color=VIOLET, lw=2, marker="o", ms=4)
    i = int(np.argmax(rl["mean_return"]))
    ax.annotate("kept checkpoint", (t[i], rl["mean_return"][i]), xytext=(-110, 12),
                textcoords="offset points", fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2))
    ax.set_title("SAC: evaluation return during training", fontsize=10, color=INK)
    ax.set_xlabel("Environment steps [thousands]"); ax.set_ylabel("Mean episode return")
    style(ax)

    # 2) Optuna convergence
    ax = axes[1]
    tu = json.load(open("results/tuned_mpc.json"))
    sc = np.array([h["score"] for h in tu["history"]])
    ax.scatter(np.arange(len(sc)), sc, s=16, color=INK2, alpha=0.5, label="Trial")
    ax.plot(np.minimum.accumulate(sc), color=BLUE, lw=2, label="Best so far")
    ax.axhline(tu["default_train_score"], color=ORANGE, lw=1.5, ls="--", label="Hand-tuned weights")
    ax.set_title("Bayesian MPC tuning (Optuna TPE)", fontsize=10, color=INK)
    ax.set_xlabel("Trial"); ax.set_ylabel("Safety-first cost (lower is better)")
    ax.set_ylim(sc.min() * 0.95, np.percentile(sc, 90))
    ax.legend(frameon=False, fontsize=8); style(ax)

    # 3) Probabilistic forecast at the onset of a hard brake
    ax = axes[2]
    from neurocruise import scenarios as S
    from neurocruise.predictors.gru import GRUPredictor
    q = GRUPredictor.load("models/lead_qgru.pt")
    hb = S.hard_brake()
    k = int(9.0 / hb.ts)
    hist = hb.v_lead[k - 29:k + 1]
    med = q.predict(hist, 60, hb.ts)
    q.model.eval()
    import torch
    from neurocruise.predictors.gru import V_SCALE, make_features
    f, v = make_features(hist[None], hb.ts)
    with torch.no_grad():
        P = q.model(torch.from_numpy(f), torch.from_numpy(v)).numpy()[0]
    lo = np.concatenate([[hist[-1]], hist[-1] + P[:, 0] * V_SCALE])
    hi = np.concatenate([[hist[-1]], hist[-1] + P[:, -1] * V_SCALE])
    tt = np.arange(60) * hb.ts
    th = (np.arange(30) - 29) * hb.ts
    ax.plot(th, hist, color=INK2, lw=2, label="Measured history")
    ax.fill_between(tt, np.maximum(lo, 0), hi, color=GREEN, alpha=0.18, label="10–90 % band")
    ax.plot(tt, med, color=GREEN, lw=2, label="Median forecast")
    ax.plot(tt, hb.v_lead[k:k + 60], color=INK, lw=1.5, ls=":", label="What actually happened")
    ax.plot(tt, np.full(60, hist[-1]), color=ORANGE, lw=1.5, ls="--", label="Constant-velocity guess")
    ax.axvline(0, color=GRID, lw=1)
    ax.set_title("Probabilistic lead forecast, 1 s into hard braking", fontsize=10, color=INK)
    ax.set_xlabel("Time relative to now [s]"); ax.set_ylabel("Lead speed [m/s]")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left"); style(ax)

    fig.tight_layout()
    fig.savefig(FIG / "training_diagnostics.png", dpi=150)
    print("saved", FIG / "training_diagnostics.png")


if __name__ == "__main__":
    main()
