"""Classical PD spacing controller with cruise override - the industry
baseline ACC architecture the dissertation compares MPC against."""
from __future__ import annotations

import numpy as np

from ..config import ACCParams, VehicleParams
from ..safety import desired_gap
from .base import Controller, Observation


class PIDACC(Controller):
    name = "PID"

    def __init__(self, acc: ACCParams = ACCParams(), veh: VehicleParams = VehicleParams(),
                 k_gap: float = 0.23, k_rel: float = 0.74, k_v: float = 0.5, k_i: float = 0.02):
        self.acc, self.veh = acc, veh
        self.k_gap, self.k_rel, self.k_v, self.k_i = k_gap, k_rel, k_v, k_i
        self.reset()

    def reset(self):
        self._int = 0.0

    def act(self, obs: Observation) -> float:
        p = self.acc
        ff = self.veh.k_drag * obs.v                     # drag feed-forward
        e_v = p.v_set - obs.v
        self._int = float(np.clip(self._int + e_v * p.ts, -20, 20))
        u_cruise = self.k_v * e_v + self.k_i * self._int + ff
        u = u_cruise
        if obs.d < p.follow_range:
            u_follow = (self.k_gap * (obs.d - desired_gap(obs.v, p))
                        + self.k_rel * (obs.v_lead - obs.v) + ff)
            u = min(u_cruise, u_follow)
        du_max = p.jerk_max * p.ts
        u = float(np.clip(u, obs.u_prev - du_max, obs.u_prev + du_max))
        return float(np.clip(u, p.u_min, p.u_max))
