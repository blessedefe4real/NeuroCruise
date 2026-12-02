"""Platoon string-stability study.

1. Braking-pulse test for an 8-car platoon at time gaps 0.6-2.0 s:
   which controllers stop disturbances from amplifying down the line?
2. Real-world wave: 8 followers behind a real NGSIM driver.

    python scripts/string_stability.py
"""
from __future__ import annotations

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

sys.path.insert(0, str(Path(__file__).parent))
from benchmark import STYLE, style_axes  # noqa: E402

from neurocruise.config import ACCParams  # noqa: E402
from neurocruise.controllers import ACCMPC, PIDACC  # noqa: E402
from neurocruise.platoon import braking_pulse, simulate_platoon, string_stability  # noqa: E402
from neurocruise.predictors import ConstantVelocity  # noqa: E402
from neurocruise.predictors.gru import GRUPredictor  # noqa: E402

warnings.filterwarnings("ignore")
INK, INK2 = "#0b0b0b", "#52514e"
GAPS = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
N = 8


def factories(acc):
    gru = GRUPredictor.load("models/lead_gru.pt")
    qgru = GRUPredictor.load("models/lead_qgru.pt")
    return {
        "PID": lambda: PIDACC(acc),
        "MPC-CV": lambda: ACCMPC(predictor=ConstantVelocity(), acc=acc),
        "MPC-GRU": lambda: ACCMPC(predictor=gru, acc=acc),
        "MPC-QGRU-Robust": lambda: ACCMPC(predictor=qgru, acc=acc, robust=True),
    }


def main():
    if "--replot" in sys.argv and Path("results/string_stability.csv").exists():
        df = pd.read_csv("results/string_stability.csv")
        return figure(df.pivot(index="controller", columns="t_gap", values="max_gain"), braking_pulse())
    rows = []
    pulse = braking_pulse()
    for tg in GAPS:
        acc = replace(ACCParams(), t_gap=tg, t_gap_hard=min(1.0, 0.8 * tg))
        for name, mk in factories(acc).items():
            r = string_stability(simulate_platoon(mk, pulse, n=N, acc=acc))
            rows.append({"t_gap": tg, "controller": name, **{k: v for k, v in r.items() if k != "gains"},
                         "gains": json.dumps(np.round(r["gains"], 4).tolist())})
            print(f"t_gap={tg} {name}: max gain {r['max_gain']:.3f} collided={r['collided']}", flush=True)
    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/string_stability.csv", index=False)
    piv = df.pivot(index="controller", columns="t_gap", values="max_gain")
    piv_dec = df.pivot(index="controller", columns="t_gap", values="peak_decel_last")
    with open("results/string_stability.md", "w") as fh:
        fh.write(f"# String stability, {N}-car platoon, braking pulse (20 -> 14 m/s at 2 m/s^2)\n\n"
                 "Max L2 speed-deviation gain between consecutive cars (<= 1 is string stable):\n\n"
                 + piv.round(3).to_markdown() + "\n\nPeak deceleration of the last car [m/s^2] (leader: 2.0):\n\n"
                 + piv_dec.round(2).to_markdown() + "\n")
    print(piv.round(3).to_string())
    figure(piv, pulse)


def figure(piv, pulse):

    # --- real-world wave behind an NGSIM driver --------------------------------
    real = None
    try:
        from neurocruise.datasets import load_speed_traces
        traces = load_speed_traces()
        # most stop-and-go trace among physically plausible ones (NGSIM has occasional tracking glitches)
        ok = [v[:900] for v in traces if np.abs(np.diff(v[:900])).max() / 0.1 < 4.0]
        real = max(ok, key=lambda v: np.std(v))
    except FileNotFoundError:
        pass

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = axes[0]
    for name in piv.index:
        ax.plot(piv.columns, piv.loc[name], marker="o", ms=5, label=name, **STYLE.get(name, {}))
    ax.axhline(1.0, color=INK2, lw=1, ls="--")
    ax.text(GAPS[-1], 1.0, " string-stability limit", va="bottom", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("ACC time gap [s]"); ax.set_ylabel("Max speed-deviation gain car-to-car")
    ax.set_title(f"String stability of an {N}-car platoon", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8); style_axes(ax)

    acc_short = replace(ACCParams(), t_gap=1.0, t_gap_hard=0.8)
    leader = real if real is not None else pulse
    for ax, name in zip(axes[1:], ["MPC-CV", "MPC-GRU"]):
        tr = simulate_platoon(factories(acc_short)[name], leader, n=N, acc=acc_short)
        shades = plt.cm.Greys(np.linspace(0.95, 0.35, N + 1))
        for i in range(N + 1):
            ax.plot(tr.t, tr.v[i], lw=1.6 if i == 0 else 1.1, color=STYLE[name]["color"] if i == N else shades[i],
                    label="Real lead driver" if i == 0 else (f"Car {N}" if i == N else None))
        r = string_stability(tr, v_ref=float(np.mean(leader)))
        ax.set_title(f"{name}, 1.0 s gap, behind a real driver: last-car peak decel "
                     f"{r['peak_decel_last']:.2f} m/s²", fontsize=9, color=INK)
        ax.set_xlabel("Time [s]"); ax.set_ylabel("Speed [m/s]"); ax.legend(frameon=False, fontsize=8)
        style_axes(ax)
    fig.tight_layout()
    fig.savefig("docs/figures/string_stability.png", dpi=150)


if __name__ == "__main__":
    main()
