"""Neural MPC: distil the (GRU-augmented) MPC into a small MLP with DAgger.

The policy needs a few matrix multiplies instead of a QP solve, so it fits
low-cost automotive ECUs. A safety monitor hands control back to the full MPC
whenever the time headway gets critical while closing in.
"""
from __future__ import annotations

import time

import numpy as np

from .config import ACCParams
from .controllers.base import Controller, Observation
from .rl.env import make_obs

HIST_SUB = 3      # use every 3rd sample of the 3 s lead-speed history
N_HIST = 10


def features(obs: Observation, acc: ACCParams) -> np.ndarray:
    base = make_obs(obs.d, obs.v, obs.a, obs.u_prev, obs.lead_history, acc)
    h = np.asarray(obs.lead_history, dtype=np.float32)
    h = h[::-1][::HIST_SUB][:N_HIST][::-1]
    if len(h) < N_HIST:
        h = np.concatenate([np.full(N_HIST - len(h), h[0]), h])
    rel = (h - h[-1]) / 5.0 * base[-1]            # zeroed when no lead in range
    return np.concatenate([base, rel]).astype(np.float32)


class NumpyMLP:
    """Dependency-free inference (what would be code-generated for an ECU)."""

    def __init__(self, layers):
        self.layers = [(np.asarray(W, np.float32), np.asarray(b, np.float32)) for W, b in layers]

    def __call__(self, x):
        for i, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return np.tanh(x)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n = len([k for k in z.files if k.startswith("W")])
        return cls([(z[f"W{i}"], z[f"b{i}"]) for i in range(n)])


class NeuralMPC(Controller):
    def __init__(self, policy: NumpyMLP, acc: ACCParams = ACCParams(), fallback: Controller | None = None,
                 margin_s: float = 0.3):
        self.policy, self.acc, self.fallback, self.margin = policy, acc, fallback, margin_s
        self.name = "NeuralMPC" + ("+Fallback" if fallback else "")
        self.reset()

    def reset(self):
        self.solve_times: list[float] = []
        self.fallback_steps = 0
        if self.fallback:
            self.fallback.reset()

    def act(self, obs: Observation) -> float:
        p = self.acc
        t0 = time.perf_counter()
        a = float(self.policy(features(obs, p)[None])[0, 0])
        u = p.u_max * a if a >= 0 else -p.u_min * a
        if self.fallback is not None:
            thw = obs.d / max(obs.v, 1.0)
            if thw < p.t_gap_hard + self.margin and obs.v > obs.v_lead:
                self.fallback_steps += 1
                u = self.fallback.act(obs)
        du = p.jerk_max * p.ts
        u = float(np.clip(u, obs.u_prev - du, obs.u_prev + du))
        self.solve_times.append((time.perf_counter() - t0) * 1e3)
        return float(np.clip(u, p.u_min, p.u_max))
