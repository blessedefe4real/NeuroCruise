"""NeuroCruise interactive dashboard.

    streamlit run app.py
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from neurocruise import scenarios as S
from neurocruise.config import ACCParams
from neurocruise.controllers import ACCMPC, PIDACC
from neurocruise.metrics import compute_metrics
from neurocruise.predictors import ConstantAcceleration, ConstantVelocity, Oracle
from neurocruise.simulate import simulate

MODELS = Path(__file__).parent / "models"
COLORS = {"MPC-GRU": "#2a78d6", "MPC-CV": "#eb6834", "MPC-CA": "#1baf7a", "PID": "#eda100",
          "MPC-ORACLE": "#e87ba4", "MPC-QGRU-Robust": "#4a3aa8", "SAC+Shield": "#7d2e14",
          "NeuralMPC+Fallback": "#0f6b5a", "MPC-GRU (tuned)": "#1d4f8f"}

st.set_page_config(page_title="NeuroCruise", layout="wide")
st.title("NeuroCruise: learning-augmented ACC")
st.caption("Pick a traffic scenario and controllers, then compare safety, comfort and tracking side by side.")


@st.cache_resource
def load_models():
    out = {}
    try:
        from neurocruise.predictors.gru import GRUPredictor
        if (MODELS / "lead_gru.pt").exists():
            out["gru"] = GRUPredictor.load(MODELS / "lead_gru.pt")
        if (MODELS / "lead_qgru.pt").exists():
            out["qgru"] = GRUPredictor.load(MODELS / "lead_qgru.pt")
    except ImportError:
        pass
    if (MODELS / "neural_mpc.npz").exists():
        from neurocruise.imitation import NumpyMLP
        out["nmpc"] = NumpyMLP.load(MODELS / "neural_mpc.npz")
    out["sac"] = (MODELS / "sac_acc.zip").exists()
    return out


models = load_models()

with st.sidebar:
    st.header("Scenario")
    scen = st.selectbox("Traffic", ["hard_brake", "cut_in", "stop_and_go", "dissertation", "random traffic"])
    seed = st.number_input("Random seed", 10000, 99999, 10000) if scen == "random traffic" else None
    decel = st.slider("Lead braking [m/s²]", 1.0, 6.0, 4.0, 0.5) if scen == "hard_brake" else None
    st.header("ACC settings")
    v_set = st.slider("Set speed [m/s]", 15.0, 36.0, 30.0, 0.5)
    t_gap = st.slider("Time gap [s]", 1.0, 3.0, 2.0, 0.1)
    noise = st.slider("Radar noise σ [m/s]", 0.0, 0.5, 0.05, 0.01)
    st.header("Controllers")
    options = ["PID", "MPC-CV", "MPC-CA", "MPC-ORACLE"]
    if "gru" in models:
        options.insert(0, "MPC-GRU")
    if "qgru" in models:
        options.append("MPC-QGRU-Robust")
    if models.get("sac"):
        options.append("SAC+Shield")
    if "nmpc" in models:
        options.append("NeuralMPC+Fallback")
    chosen = st.multiselect("Compare", options, default=[o for o in ("MPC-GRU", "MPC-CV", "PID") if o in options])

acc = replace(ACCParams(), v_set=v_set, t_gap=t_gap)
if scen == "random traffic":
    sc = S.random_traffic(int(seed))
elif scen == "hard_brake":
    sc = S.hard_brake(decel=decel)
else:
    sc = S.NAMED[scen]()


def make(name):
    if name == "PID":
        return PIDACC(acc)
    if name == "MPC-CV":
        return ACCMPC(predictor=ConstantVelocity(), acc=acc)
    if name == "MPC-CA":
        return ACCMPC(predictor=ConstantAcceleration(), acc=acc)
    if name == "MPC-ORACLE":
        return ACCMPC(predictor=Oracle(), acc=acc)
    if name == "MPC-GRU":
        return ACCMPC(predictor=models["gru"], acc=acc)
    if name == "MPC-QGRU-Robust":
        return ACCMPC(predictor=models["qgru"], acc=acc, robust=True, name=name)
    if name == "SAC+Shield":
        from neurocruise.rl.agent import SACController
        return SACController(str(MODELS / "sac_acc.zip"), acc=acc, shield=True)
    if name == "NeuralMPC+Fallback":
        from neurocruise.imitation import NeuralMPC
        return NeuralMPC(models["nmpc"], acc=acc, fallback=ACCMPC(predictor=models.get("gru"), acc=acc))
    raise ValueError(name)


if not chosen:
    st.info("Select at least one controller in the sidebar.")
    st.stop()

frames, rows = [], []
with st.spinner("Simulating…"):
    for name in chosen:
        ctrl = make(name)
        tr = simulate(ctrl, sc, acc=acc, radar_noise=noise)
        m = compute_metrics(tr, acc)
        rows.append({"Controller": name, **m})
        frames.append(pd.DataFrame({"t": tr.t, "gap": tr.d, "speed": tr.v, "accel": tr.a, "Controller": name}))
df = pd.concat(frames)
lead = pd.DataFrame({"t": sc.time, "speed": sc.v_lead, "Controller": "Lead vehicle"})

kpi = pd.DataFrame(rows).set_index("Controller")
c1, c2, c3, c4 = st.columns(4)
best = kpi["min_ttc_s"].idxmax()
c1.metric("Collisions", int(kpi["collision"].sum()))
c2.metric("Best min TTC", f"{kpi['min_ttc_s'].max():.2f} s", best)
c3.metric("Smoothest (jerk RMS)", f"{kpi['jerk_rms'].min():.2f}", kpi["jerk_rms"].idxmin())
timed = kpi["solve_ms_mean"].dropna()
c4.metric("Fastest controller", f"{timed.min():.2f} ms" if len(timed) else "–", timed.idxmin() if len(timed) else None)

domain = list(chosen) + ["Lead vehicle"]
rng = [COLORS.get(c, "#888888") for c in chosen] + ["#52514e"]
color = alt.Color("Controller:N", scale=alt.Scale(domain=domain, range=rng))
# plain column names: Vega-Lite treats "[...]" in a field name as a nested lookup
for col, title, extra in (("gap", "Gap [m]", None), ("speed", "Speed [m/s]", lead), ("accel", "Accel [m/s²]", None)):
    data = pd.concat([df, extra]) if extra is not None else df
    chart = (alt.Chart(data).mark_line(strokeWidth=2)
             .encode(x=alt.X("t:Q", title="Time [s]"), y=alt.Y(f"{col}:Q", title=title), color=color,
                     tooltip=["Controller", alt.Tooltip("t:Q", title="Time [s]", format=".1f"),
                              alt.Tooltip(f"{col}:Q", title=title, format=".2f")])
             .properties(height=220).interactive())
    st.altair_chart(chart, width="stretch")

st.subheader("Key performance indicators")
show = ["collision", "min_ttc_s", "min_headway_s", "max_safe_dist_violation_m", "time_headway_below_1s_pct",
        "gap_rmse_m", "speed_rmse_mps", "jerk_rms", "max_decel", "solve_ms_mean"]
st.dataframe(kpi[show].round(3), width="stretch")
