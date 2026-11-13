"""Safety laws carried over from the dissertation (Section 3.3)."""
from __future__ import annotations

import numpy as np

from .config import ACCParams


def safe_distance(v_ego, v_lead, p: ACCParams):
    """Eq. 3.26: d_safe = d_min + t_gap * v_ego + k_rel * max(0, v_ego - v_lead).

    The closing-speed term is active only when the ego car is approaching.
    (The dissertation writes v_rel = v_ego - v_lead with a max(0, -v_rel)
    term; we use the closing speed v_ego - v_lead so the buffer grows while
    approaching, which is the behaviour the text describes.)
    """
    v_ego = np.asarray(v_ego, dtype=float)
    v_lead = np.asarray(v_lead, dtype=float)
    closing = np.maximum(0.0, v_ego - v_lead)
    return p.d_min + p.t_gap * v_ego + p.k_rel * closing


def desired_gap(v_ego, p: ACCParams):
    """Constant time-headway spacing policy used as the MPC reference."""
    return p.d_min + p.t_gap * np.asarray(v_ego, dtype=float)


def v_set_dynamic(v_lead, p: ACCParams):
    """Dynamic reference speed (Section 3.3.2): min(v_set, v_lead + dv)."""
    return np.minimum(p.v_set, np.asarray(v_lead, dtype=float) + p.dv_buffer)


def time_to_collision(gap, v_ego, v_lead):
    """TTC in seconds; +inf when not closing."""
    gap = np.asarray(gap, dtype=float)
    closing = np.asarray(v_ego, dtype=float) - np.asarray(v_lead, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ttc = np.where(closing > 1e-6, gap / closing, np.inf)
    return ttc
