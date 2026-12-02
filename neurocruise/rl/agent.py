"""Wrap a trained SAC policy as a NeuroCruise controller, with an optional
rule-based safety shield (a minimal 'safe RL' layer)."""
from __future__ import annotations

import numpy as np

from ..config import ACCParams
from ..controllers.base import Controller, Observation
from .env import make_obs


class SafetyShield:
    """RSS-style safety filter (Shalev-Shwartz et al., 2017, simplified).

    Computes the constant deceleration the ego car needs so that, after the
    actuator lag, it stops no closer than d_min behind the point where the lead
    car would stop given its currently measured deceleration. The RL command is
    capped by that value, so the shield only ever makes the car brake harder.
    """

    def __init__(self, acc: ACCParams = ACCParams(), tau: float = 0.5, b_lead_min: float = 0.5):
        self.acc, self.tau, self.b_lead_min = acc, tau, b_lead_min
        self.interventions = 0

    def required_decel(self, obs: Observation) -> float:
        p, h = self.acc, obs.lead_history
        w = min(5, len(h) - 1)
        a_lead = (h[-1] - h[-1 - w]) / (w * p.ts) if w > 0 else 0.0
        b_lead = max(-a_lead, self.b_lead_min)                 # lead braking magnitude
        lead_stop = obs.v_lead ** 2 / (2 * b_lead)
        room = obs.d - p.d_min - obs.v * self.tau + lead_stop  # distance available to the ego car
        if room <= 0.5:
            return p.u_min
        return -obs.v ** 2 / (2 * room)

    def __call__(self, u: float, obs: Observation) -> float:
        if obs.v <= obs.v_lead and obs.d / max(obs.v, 1.0) > self.acc.t_gap_hard:
            return u                                            # opening gap and comfortable headway
        a_req = self.required_decel(obs)
        if a_req < -0.3 and a_req < u:
            self.interventions += 1
            return max(self.acc.u_min, a_req)
        return u


class SACController(Controller):
    def __init__(self, model_path: str, acc: ACCParams = ACCParams(), shield: bool = False):
        from stable_baselines3 import SAC
        self.model = SAC.load(model_path, device="cpu")
        self.acc = acc
        self.shield = SafetyShield(acc) if shield else None
        self.name = "SAC+Shield" if shield else "SAC"
        self.solve_times: list[float] = []

    def reset(self):
        self.solve_times = []
        if self.shield:
            self.shield.interventions = 0

    def act(self, obs: Observation) -> float:
        import time
        t0 = time.perf_counter()
        x = make_obs(obs.d, obs.v, obs.a, obs.u_prev, obs.lead_history, self.acc)
        action, _ = self.model.predict(x, deterministic=True)
        a_n = float(np.clip(action[0], -1, 1))
        p = self.acc
        u: float = p.u_max * a_n if a_n >= 0 else -p.u_min * a_n
        if self.shield:
            u = self.shield(u, obs)
        du = p.jerk_max * p.ts
        u = float(np.clip(u, obs.u_prev - du, obs.u_prev + du))
        self.solve_times.append((time.perf_counter() - t0) * 1e3)
        return float(np.clip(u, p.u_min, p.u_max))
