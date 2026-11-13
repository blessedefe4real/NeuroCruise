"""Longitudinal ego-vehicle model in relative (car-following) coordinates.

State   x = [d, v, a]   (gap to lead [m], ego speed [m/s], ego acceleration [m/s^2])
Input   u               (commanded acceleration [m/s^2])
Disturb w = v_lead      (lead-vehicle speed [m/s])

    d_dot = v_lead - v
    v_dot = a - k_drag * v
    a_dot = (u - a) / tau

This is the dissertation's transfer function G(s) = 1 / ((tau s + 1)(s + k_drag))
augmented with the inter-vehicle gap so that spacing can be controlled directly.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from .config import VehicleParams


def continuous_matrices(p: VehicleParams):
    k, tau = p.k_drag, p.tau
    A = np.array([[0.0, -1.0, 0.0],
                  [0.0, -k, 1.0],
                  [0.0, 0.0, -1.0 / tau]])
    B = np.array([[0.0], [0.0], [1.0 / tau]])
    E = np.array([[1.0], [0.0], [0.0]])
    return A, B, E


def discretize(p: VehicleParams, ts: float):
    """Exact zero-order-hold discretisation of (A, [B E])."""
    A, B, E = continuous_matrices(p)
    n, m = A.shape[0], 2
    M = np.zeros((n + m, n + m))
    M[:n, :n] = A
    M[:n, n:n + 1] = B
    M[:n, n + 1:n + 2] = E
    Md = expm(M * ts)
    Ad = Md[:n, :n]
    Bd = Md[:n, n:n + 1]
    Ed = Md[:n, n + 1:n + 2]
    return Ad, Bd.ravel(), Ed.ravel()


class EgoVehicle:
    """Plant used by the simulator. Can differ from the controller's model
    (pass different params) to study model mismatch."""

    def __init__(self, params: VehicleParams, ts: float, x0):
        self.params = params
        self.ts = ts
        self.A, self.B, self.E = discretize(params, ts)
        self.x = np.asarray(x0, dtype=float).copy()

    def step(self, u: float, v_lead: float) -> np.ndarray:
        self.x = self.A @ self.x + self.B * u + self.E * v_lead
        if self.x[1] < 0.0:            # no reversing: wheels lock at standstill
            self.x[1] = 0.0
            self.x[2] = max(self.x[2], 0.0)
        return self.x.copy()
