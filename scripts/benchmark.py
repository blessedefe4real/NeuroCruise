"""Head-to-head benchmark of every controller on every scenario.

    python scripts/benchmark.py              # full run (named + 30 Monte-Carlo seeds)
    python scripts/benchmark.py --quick      # CI smoke run

Writes results/benchmark.csv, results/summary.md and figures in docs/figures/.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neurocruise import scenarios as S
from neurocruise.controllers import ACCMPC, PIDACC
from neurocruise.metrics import compute_metrics
from neurocruise.predictors import ConstantAcceleration, ConstantVelocity, Oracle
from neurocruise.simulate import simulate

warnings.filterwarnings("ignore")
FIG = Path("docs/figures"); RES = Path("results")

# fixed categorical order (entity -> colour never changes between figures)
STYLE = {
    "MPC-GRU":    dict(color="#2a78d6", lw=2.0, ls="-"),
    "MPC-CV":     dict(color="#eb6834", lw=2.0, ls="-"),
    "MPC-CA":     dict(color="#1baf7a", lw=2.0, ls="-"),
    "PID":        dict(color="#eda100", lw=2.0, ls="-"),
    "MPC-ORACLE": dict(color="#e87ba4", lw=2.0, ls="--"),
    "MPC-QGRU-Robust": dict(color="#008300", lw=2.0, ls="-"),
    "MPC-GRU-Tuned": dict(color="#184f95", lw=2.0, ls="-."),
    "SAC+Shield": dict(color="#6250d6", lw=2.0, ls="-"),
    "NeuralMPC+Fallback": dict(color="#e34948", lw=2.0, ls=(0, (4, 2))),
    "SAC": dict(color="#9085e9", lw=1.5, ls=":"),
}
# keep time-series plots readable: at most 6 lines
PLOT_SET = ["PID", "MPC-CV", "MPC-GRU", "MPC-QGRU-Robust", "SAC+Shield", "NeuralMPC+Fallback"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style_axes(ax):
    ax.set_axisbelow(True)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2); ax.xaxis.label.set_color(INK2)


def build_controllers(gru_path: Path, quick: bool = False):
    M = gru_path.parent
    ctrls = [PIDACC(), ACCMPC(predictor=ConstantVelocity()), ACCMPC(predictor=ConstantAcceleration())]
    if gru_path.exists():
        from neurocruise.predictors.gru import GRUPredictor
        gru = GRUPredictor.load(gru_path)
        ctrls.append(ACCMPC(predictor=gru))
        tuned = Path("results/tuned_mpc.json")
        if tuned.exists():
            from neurocruise.config import MPCWeights
            bp = dict(json.load(open(tuned))["best_params"])
            N = bp.pop("horizon")
            ctrls.append(ACCMPC(horizon=N, predictor=GRUPredictor.load(gru_path), weights=MPCWeights(**bp),
                                name="MPC-GRU-Tuned"))
        if (M / "lead_qgru.pt").exists():
            ctrls.append(ACCMPC(predictor=GRUPredictor.load(M / "lead_qgru.pt"), robust=True))
        if (M / "neural_mpc.npz").exists():
            from neurocruise.imitation import NeuralMPC, NumpyMLP
            ctrls.append(NeuralMPC(NumpyMLP.load(M / "neural_mpc.npz"),
                                   fallback=ACCMPC(predictor=GRUPredictor.load(gru_path))))
    if (M / "sac_acc.zip").exists():
        from neurocruise.rl.agent import SACController
        ctrls += [SACController(str(M / "sac_acc.zip")), SACController(str(M / "sac_acc.zip"), shield=True)]
    ctrls.append(ACCMPC(predictor=Oracle()))
    return ctrls


def plot_scenario(traces, title, path):
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)
    first = traces[0]
    axes[1].plot(first.t, first.v_lead, color=INK2, lw=1.5, ls=":", label="Lead vehicle")
    for tr in [t for t in traces if t.controller in PLOT_SET]:
        st = STYLE.get(tr.controller, {})
        axes[0].plot(tr.t, tr.d, label=tr.controller, **st)
        axes[1].plot(tr.t, tr.v, **st)
        axes[2].plot(tr.t, tr.a, **st)
    axes[0].set_ylabel("Gap [m]"); axes[1].set_ylabel("Speed [m/s]"); axes[2].set_ylabel("Accel [m/s²]")
    axes[2].set_xlabel("Time [s]")
    for ax in axes:
        style_axes(ax)
    axes[0].legend(ncol=6, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    axes[1].legend(fontsize=8, frameon=False, loc="upper right")
    fig.suptitle(title, color=INK, fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


def plot_mc_summary(mc: pd.DataFrame, path):
    order = [c for c in STYLE if c in mc["controller"].unique()]
    metrics = [("min_ttc_s", "Min time-to-collision [s] ↑"),
               ("max_safe_dist_violation_m", "Max safe-distance violation [m] ↓"),
               ("jerk_rms", "Jerk RMS [m/s³] ↓"),
               ("gap_rmse_m", "Spacing error RMSE [m] ↓")]
    g = mc.groupby("controller")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (m, label) in zip(axes, metrics):
        vals = g[m].median().reindex(order)
        ax.bar(range(len(order)), vals.values, color=[STYLE[c]["color"] for c in order],
               width=0.7, edgecolor="white", linewidth=2)
        for i, v in enumerate(vals.values):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
        ax.set_title(label, fontsize=10, color=INK)
        style_axes(ax)
    fig.suptitle("Monte-Carlo benchmark — median over held-out random traffic seeds", color=INK, fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_forecast(path):
    f = RES / "predictor_eval.json"
    if not f.exists():
        return
    curves = json.load(open(f))["curves"]
    names = {"gru": "MPC-GRU", "cv": "MPC-CV", "ca": "MPC-CA"}
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in ("gru", "cv", "ca"):
        c = np.asarray(curves[key]); t = np.arange(len(c)) * 0.1
        lab = {"gru": "GRU (learned)", "cv": "Constant velocity", "ca": "Constant acceleration"}[key]
        ax.plot(t, c, label=lab, **STYLE[names[key]])
        ax.annotate(lab, (t[-1], c[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color=INK2, va="center")
    ax.set_xlabel("Forecast horizon [s]"); ax.set_ylabel("Lead-speed RMSE [m/s]")
    ax.set_title("Lead-vehicle forecast error on unseen traffic", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8); style_axes(ax)
    ax.set_xlim(0, 6.9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--gru", default="models/lead_gru.pt")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True); RES.mkdir(exist_ok=True)
    ctrls = build_controllers(Path(args.gru))

    named = [S.NAMED[n]() for n in S.NAMED]
    n_seeds = 3 if args.quick else args.seeds
    mc_sc = [S.random_traffic(10000 + s) for s in range(n_seeds)]   # never used in training

    rows = []
    for sc in named + mc_sc:
        traces = []
        for c in ctrls:
            tr = simulate(c, sc)
            traces.append(tr)
            m = compute_metrics(tr); m.update(scenario=sc.name, controller=c.name)
            if hasattr(c, "fallback_steps"):
                m["override_pct"] = 100.0 * c.fallback_steps / max(len(tr.t), 1)
            elif getattr(c, "shield", None) is not None:
                m["override_pct"] = 100.0 * c.shield.interventions / max(len(tr.t), 1)
            rows.append(m)
        if sc.name in S.NAMED and not args.quick:
            plot_scenario(traces, f"Scenario: {sc.name.replace('_', ' ')}", FIG / f"scenario_{sc.name}.png")
        print(f"done {sc.name}")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "benchmark.csv", index=False)

    mc = df[df.scenario.str.startswith("random_")]
    cols = ["collision", "min_ttc_s", "max_safe_dist_violation_m", "time_headway_below_1s_pct",
            "gap_rmse_m", "speed_rmse_mps", "jerk_rms", "max_decel", "solve_ms_mean"]
    if "override_pct" in df:
        cols.append("override_pct")
    order = [c for c in STYLE if c in df.controller.unique()]
    summ = mc.groupby("controller")[cols].agg(lambda s: s.mean() if s.name == "collision" else s.median())
    summ = summ.reindex(order)
    named_tab = df[df.scenario.isin(S.NAMED)].set_index(["scenario", "controller"])[cols]
    with open(RES / "summary.md", "w") as f:
        f.write(f"## Monte-Carlo ({n_seeds} unseen random-traffic seeds, median; collision = rate)\n\n")
        f.write(summ.round(3).to_markdown() + "\n\n## Named scenarios\n\n")
        f.write(named_tab.round(3).to_markdown() + "\n")
    print(summ.round(3).to_string())
    if not args.quick:
        plot_mc_summary(mc, FIG / "monte_carlo_summary.png")
        plot_forecast(FIG / "forecast_rmse.png")


if __name__ == "__main__":
    main()
