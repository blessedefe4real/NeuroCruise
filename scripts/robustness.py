"""Robustness study: how do the controllers degrade under real-world imperfections?

One factor is varied at a time from the nominal setting:
  * actuator lag mismatch  (plant tau 0.3-0.9 s; every controller assumes 0.5 s)
  * radar latency          (0-0.3 s)
  * radar frame dropouts   (0-30 %)
  * actuator dead time     (0-0.3 s)
  * road grade             (0-8 % sinusoidal hills)

    python scripts/robustness.py --seeds 8
"""
from __future__ import annotations

import argparse
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import STYLE, style_axes  # noqa: E402

from neurocruise import scenarios as S  # noqa: E402
from neurocruise.config import VehicleParams  # noqa: E402
from neurocruise.controllers import ACCMPC, PIDACC  # noqa: E402
from neurocruise.imitation import NeuralMPC, NumpyMLP  # noqa: E402
from neurocruise.metrics import compute_metrics  # noqa: E402
from neurocruise.predictors import ConstantVelocity  # noqa: E402
from neurocruise.predictors.gru import GRUPredictor  # noqa: E402
from neurocruise.rl.agent import SACController  # noqa: E402
from neurocruise.simulate import Disturbances, simulate  # noqa: E402

warnings.filterwarnings("ignore")
INK = "#0b0b0b"

FACTORS = {
    "Actuator lag τ [s] (nominal 0.5)": ("tau", [0.3, 0.5, 0.7, 0.9]),
    "Radar latency [s]": ("sensor_delay_s", [0.0, 0.1, 0.2, 0.3]),
    "Radar dropout rate": ("dropout_prob", [0.0, 0.1, 0.2, 0.3]),
    "Actuator dead time [s]": ("actuator_delay_s", [0.0, 0.1, 0.2, 0.3]),
    "Road grade amplitude": ("grade_amplitude", [0.0, 0.03, 0.06, 0.08]),
}


def controllers():
    g = lambda: GRUPredictor.load("models/lead_gru.pt")
    return [PIDACC(), ACCMPC(predictor=ConstantVelocity()), ACCMPC(predictor=g()),
            ACCMPC(predictor=GRUPredictor.load("models/lead_qgru.pt"), robust=True),
            NeuralMPC(NumpyMLP.load("models/neural_mpc.npz"), fallback=ACCMPC(predictor=g())),
            SACController("models/sac_acc.zip", shield=True)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()
    scs = [S.hard_brake(), S.cut_in()] + [S.random_traffic(10000 + i, duration=60) for i in range(args.seeds)]
    ctrls = controllers()
    rows = []
    for label, (key, levels) in FACTORS.items():
        for lvl in levels:
            plant, dist = VehicleParams(), Disturbances()
            if key == "tau":
                plant = replace(plant, tau=lvl)
            else:
                dist = replace(dist, **{key: lvl})
            for sc in scs:
                for c in ctrls:
                    m = compute_metrics(simulate(c, sc, plant_params=plant, dist=dist))
                    rows.append({"factor": label, "level": lvl, "scenario": sc.name, "controller": c.name, **m})
            print(f"{label} = {lvl} done", flush=True)
            pd.DataFrame(rows).to_csv("results/robustness_partial.csv", index=False)   # checkpoint
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/robustness.csv", index=False)

    agg = df.groupby(["factor", "level", "controller"]).agg(
        collisions=("collision", "sum"), min_ttc=("min_ttc_s", "median"),
        violation=("max_safe_dist_violation_m", "median"), jerk=("jerk_rms", "median")).reset_index()
    order = [c.name for c in ctrls]
    with open("results/robustness.md", "w") as fh:
        fh.write(f"# Robustness study ({len(scs)} scenarios per cell: hard brake, cut-in, "
                 f"{args.seeds} random traffic)\n\nCollisions = count; other columns = median.\n\n")
        for f in FACTORS:
            sub = agg[agg.factor == f]
            fh.write(f"## {f}\n\n")
            for metric in ("collisions", "min_ttc", "violation"):
                t = sub.pivot(index="controller", columns="level", values=metric).reindex(order)
                fh.write(f"**{metric}**\n\n" + t.round(2).to_markdown() + "\n\n")
    print(agg[agg.collisions > 0].to_string())

    plot(agg, order, len(scs))


def plot(agg, order, n_scen):
    fig, axes = plt.subplots(2, len(FACTORS), figsize=(18, 6.8), sharey="row")
    for j, f in enumerate(FACTORS):
        sub = agg[agg.factor == f]
        for c in order:
            s = sub[sub.controller == c].sort_values("level")
            st = STYLE.get(c, {})
            axes[0, j].plot(s.level, s.violation, marker="o", ms=4, label=c, **st)
            axes[1, j].plot(s.level, s.collisions, marker="o", ms=4, **st)
        axes[0, j].set_title(f, fontsize=10, color=INK)
        axes[1, j].set_xlabel(f, fontsize=9)
        for ax in axes[:, j]:
            style_axes(ax)
    axes[0, 0].set_ylabel("Median max safe-distance\nviolation [m] (lower is better)")
    axes[1, 0].set_ylabel(f"Collisions (of {n_scen} runs)")
    axes[1, 0].set_yticks([0, 1, 2])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Robustness to real-world imperfections (one factor varied at a time)", color=INK, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig("docs/figures/robustness.png", dpi=150)


if __name__ == "__main__":
    main()
