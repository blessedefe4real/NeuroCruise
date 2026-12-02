"""Animated README demo: textbook MPC vs learning-augmented MPC in the hard-brake test.

    python scripts/make_gif.py      # writes docs/figures/demo.gif
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch

from neurocruise import scenarios as S
from neurocruise.controllers import ACCMPC
from neurocruise.metrics import compute_metrics
from neurocruise.predictors import ConstantVelocity
from neurocruise.predictors.gru import GRUPredictor
from neurocruise.simulate import simulate
from neurocruise.safety import time_to_collision

warnings.filterwarnings("ignore")
INK, INK2, GRID, ROAD = "#0b0b0b", "#52514e", "#e4e3df", "#f4f3f0"
LEAD = "#52514e"
RUNS = [("Textbook MPC (constant-velocity guess)", "#eb6834", lambda: ACCMPC(predictor=ConstantVelocity())),
        ("NeuroCruise MPC-GRU (learned forecast)", "#2a78d6",
         lambda: ACCMPC(predictor=GRUPredictor.load("models/lead_gru.pt")))]


def main():
    sc = S.hard_brake(duration=26.0)
    traces = [simulate(mk(), sc) for _, _, mk in RUNS]
    mets = [compute_metrics(t) for t in traces]
    t = sc.time
    x_lead = np.cumsum(sc.v_lead) * sc.ts + sc.d0
    k0, k1, step = int(6 / sc.ts), int(26 / sc.ts) - 1, 2
    frames = range(k0, k1, step)

    fig = plt.figure(figsize=(9, 4.6), dpi=80)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.5], hspace=0.55)
    lanes = [fig.add_subplot(gs[i]) for i in range(2)]
    ax_ttc = fig.add_subplot(gs[2])
    fig.suptitle("Lead car brakes hard (4 m/s²): who keeps the bigger safety margin?", fontsize=11, color=INK)

    cars, labels = [], []
    for ax, (name, col, _) in zip(lanes, RUNS):
        ax.set_xlim(-10, 80); ax.set_ylim(-1, 1); ax.axis("off")
        ax.add_patch(plt.Rectangle((-10, -0.9), 90, 1.8, color=ROAD, zorder=0))
        ego = FancyBboxPatch((0, -0.35), 4.5, 0.7, boxstyle="round,pad=0.05,rounding_size=0.25", color=col)
        lead = FancyBboxPatch((0, -0.35), 4.5, 0.7, boxstyle="round,pad=0.05,rounding_size=0.25", color=LEAD)
        ax.add_patch(ego); ax.add_patch(lead)
        ax.text(-10, 1.05, name, fontsize=9, color=INK, va="bottom")
        lab = ax.text(80, 1.05, "", fontsize=9, color=INK2, va="bottom", ha="right")
        cars.append((ego, lead)); labels.append(lab)

    ttc = [np.minimum(time_to_collision(tr.d, tr.v, tr.v_lead), 20) for tr in traces]
    lines = []
    for (name, col, _), m in zip(RUNS, mets):
        (ln,) = ax_ttc.plot([], [], color=col, lw=2, label=f"{name.split(' (')[0]}: min TTC {m['min_ttc_s']:.1f} s")
        lines.append(ln)
    ax_ttc.set_xlim(t[k0], t[k1]); ax_ttc.set_ylim(0, 20)
    ax_ttc.set_ylabel("Time-to-collision [s]", fontsize=9, color=INK2); ax_ttc.set_xlabel("Time [s]", fontsize=9, color=INK2)
    ax_ttc.grid(True, color=GRID); ax_ttc.legend(frameon=False, fontsize=8, loc="upper right")
    for s in ("top", "right"):
        ax_ttc.spines[s].set_visible(False)

    def draw(k):
        out = []
        for i, tr in enumerate(traces):
            ego, lead = cars[i]
            cam = x_lead[k] - 55                         # camera follows the lead car
            lead.set_x(x_lead[k] - cam)
            ego.set_x(x_lead[k] - tr.d[k] - 4.5 - cam)
            labels[i].set_text(f"gap {tr.d[k]:5.1f} m   speed {tr.v[k] * 3.6:5.1f} km/h")
            lines[i].set_data(t[k0:k + 1], ttc[i][k0:k + 1])
            out += [ego, lead, labels[i], lines[i]]
        return out

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save("docs/figures/demo.gif", writer=PillowWriter(fps=12))
    print("saved docs/figures/demo.gif")


if __name__ == "__main__":
    main()
