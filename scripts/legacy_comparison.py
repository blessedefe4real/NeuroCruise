"""Re-plot the original MATLAB/Simulink results next to the NeuroCruise MPC on
the same lead-vehicle profile.

    python scripts/legacy_comparison.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from neurocruise import scenarios as S
from neurocruise.controllers import ACCMPC
from neurocruise.simulate import simulate

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LEGACY, NEW, LEAD = "#eb6834", "#2a78d6", "#52514e"


def main():
    xl = Path("legacy/matlab/ACC_MPC_Sweep_Results.xlsx")
    old = pd.read_excel(xl, sheet_name="CH_5")
    new = simulate(ACCMPC(), S.dissertation())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    ax = axes[0]
    ax.plot(old.Time_sec, old.Velocity_Lead, color=LEAD, ls=":", lw=1.5, label="Lead vehicle")
    ax.plot(old.Time_sec, old.Velocity_Ego, color=LEGACY, lw=2, label="Original MATLAB MPC (CH=5)")
    ax.plot(new.t, new.v, color=NEW, lw=2, label="NeuroCruise MPC")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("Ego speed", color=INK, fontsize=11); ax.set_ylabel("m/s"); ax.set_xlabel("Time [s]")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax = axes[1]
    ax.plot(old.Time_sec, old.Distance_Rel, color=LEGACY, lw=2, label="Original gap")
    ax.plot(new.t, new.d, color=NEW, lw=2, label="NeuroCruise gap")
    ax.set_title("Inter-vehicle gap", color=INK, fontsize=11); ax.set_ylabel("m"); ax.set_xlabel("Time [s]")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    for a in axes:
        a.grid(True, color=GRID, lw=0.8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.suptitle("From dissertation (v1) to NeuroCruise (v2): same lead profile", color=INK, fontsize=12)
    fig.tight_layout()
    Path("docs/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("docs/figures/legacy_vs_neurocruise.png", dpi=150)
    print("legacy ego speed range:", old.Velocity_Ego.min().round(2), old.Velocity_Ego.max().round(2))
    print("new ego speed range:", new.v.min().round(2), new.v.max().round(2))


if __name__ == "__main__":
    main()
