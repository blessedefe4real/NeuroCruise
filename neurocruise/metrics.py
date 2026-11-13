"""Safety, comfort and tracking KPIs.

Includes the dissertation's metrics (RMSE, settling/response time, minimum
distance violation) plus TTC, jerk and headway statistics used in ACC
literature (ISO 15622 style)."""
from __future__ import annotations

import numpy as np

from .config import ACCParams
from .safety import desired_gap, safe_distance, time_to_collision, v_set_dynamic
from .simulate import Trace


def compute_metrics(tr: Trace, acc: ACCParams = ACCParams()) -> dict:
    ts = acc.ts
    follow = tr.d < acc.follow_range
    constrained = follow & (tr.v_lead < acc.v_set)   # gap is the active objective
    vref = np.where(follow, np.minimum(acc.v_set, tr.v_lead), acc.v_set)
    gap_err = tr.d - desired_gap(tr.v, acc)
    d_safe = safe_distance(tr.v, tr.v_lead, acc)
    viol = d_safe - tr.d
    jerk = np.diff(tr.a) / ts
    ttc = time_to_collision(tr.d, tr.v, tr.v_lead)
    thw = np.where(tr.v > 1.0, tr.d / np.maximum(tr.v, 1e-6), np.inf)

    # dissertation-style metrics vs v_set_dynamic
    v_dyn = v_set_dynamic(tr.v_lead, acc)
    rmse_vdyn = float(np.sqrt(np.mean((tr.v - v_dyn) ** 2)))
    tol = 0.02 * acc.v_set
    err = np.abs(tr.v - v_dyn)
    outside = np.where(err >= tol)[0]
    settling = float(tr.t[outside[-1]]) if len(outside) else 0.0

    return {
        "collision": bool(tr.collided),
        "min_gap_m": float(np.min(tr.d)),
        "min_ttc_s": float(np.min(ttc)),
        "min_headway_s": float(np.min(thw)),
        "max_safe_dist_violation_m": float(max(0.0, np.max(viol))),
        "time_headway_below_1s_pct": float(100.0 * np.mean(thw < 1.0)),
        "gap_rmse_m": float(np.sqrt(np.mean(gap_err[constrained] ** 2))) if constrained.any() else 0.0,
        "speed_rmse_mps": float(np.sqrt(np.mean((tr.v - vref) ** 2))),
        "rmse_vs_vset_dynamic": rmse_vdyn,
        "settling_time_s": settling,
        "jerk_rms": float(np.sqrt(np.mean(jerk ** 2))),
        "max_decel": float(-np.min(tr.a)),
        "accel_rms": float(np.sqrt(np.mean(tr.a ** 2))),
        "solve_ms_mean": float(np.mean(tr.solve_ms)) if np.isfinite(tr.solve_ms).any() else float("nan"),
        "solve_ms_max": float(np.max(tr.solve_ms)) if np.isfinite(tr.solve_ms).any() else float("nan"),
    }
