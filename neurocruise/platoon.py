"""Platoon simulation and string-stability analysis.

A line of N ACC-equipped cars follows a lead vehicle. Each follower only
uses its own radar (no V2V), like a series-production ACC. A platoon is
*string stable* if disturbances do not amplify as they travel down the line:

    gamma_i = ||v_i - v_ref||_2 / ||v_{i-1} - v_ref||_2  <=  1   for all i

(Ploeg et al., 2014). We also report how peak deceleration grows along the
line, which is what drivers feel as a "phantom traffic jam".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import ACCParams, VehicleParams
from .controllers.base import Controller, Observation
from .vehicle import EgoVehicle


@dataclass
class PlatoonTrace:
    t: np.ndarray
    v: np.ndarray        # (N+1, K) speeds, row 0 = leader
    a: np.ndarray        # (N+1, K) accelerations
    d: np.ndarray        # (N, K) gaps of followers
    collided: bool


def simulate_platoon(make_controller: Callable[[], Controller], v_leader: np.ndarray, n: int = 8,
                     acc: ACCParams = ACCParams(), veh: VehicleParams = VehicleParams(),
                     radar_noise: float = 0.05, history_len: int = 30, seed: int = 0) -> PlatoonTrace:
    rng = np.random.default_rng(seed)
    K = len(v_leader)
    v0 = float(v_leader[0])
    ctrls = [make_controller() for _ in range(n)]
    for c in ctrls:
        c.reset()
    cars = [EgoVehicle(veh, acc.ts, [acc.d_min + acc.t_gap * v0, v0, 0.0]) for _ in range(n)]
    hists = [list(np.full(history_len, v0)) for _ in range(n)]
    u_prev = np.zeros(n)
    V = np.zeros((n + 1, K)); Acc = np.zeros((n + 1, K)); D = np.zeros((n, K))
    V[0] = v_leader
    Acc[0] = np.gradient(v_leader, acc.ts)
    collided = False
    for k in range(K):
        pred_v = v_leader[k]
        for i, (car, c) in enumerate(zip(cars, ctrls)):
            d, v, a = car.x
            V[i + 1, k], Acc[i + 1, k], D[i, k] = v, a, d
            if d <= 0:
                collided = True
            hists[i] = (hists[i] + [pred_v + rng.normal(0, radar_noise)])[-history_len:]
            u = c.act(Observation(k, d, v, a, np.asarray(hists[i]), float(u_prev[i])))
            car.step(u, pred_v)
            u_prev[i] = u
            pred_v = v                      # next follower sees this car's speed at time k
    return PlatoonTrace(np.arange(K) * acc.ts, V, Acc, D, collided)


def string_stability(tr: PlatoonTrace, v_ref: float | None = None) -> dict:
    v_ref = float(tr.v[0, 0]) if v_ref is None else v_ref
    dev = np.linalg.norm(tr.v - v_ref, axis=1)
    gains = dev[1:] / np.maximum(dev[:-1], 1e-9)
    peak_decel = -tr.a.min(axis=1)
    return {
        "max_gain": float(gains.max()),
        "string_stable": bool(gains.max() <= 1.0 + 1e-3),
        "gains": gains.tolist(),
        "decel_amplification": float(peak_decel[-1] / max(peak_decel[0], 1e-9)),
        "peak_decel_last": float(peak_decel[-1]),
        "min_gap": float(tr.d.min()),
        "collided": tr.collided,
    }


def braking_pulse(ts: float = 0.1, v0: float = 20.0, dv: float = 6.0, decel: float = 2.0,
                  duration: float = 70.0) -> np.ndarray:
    """Leader slows from v0 by dv at `decel`, holds 5 s, then recovers - a classic string-stability test."""
    n = int(duration / ts)
    t = np.arange(n) * ts
    v = np.full(n, v0)
    t1 = 5.0; t2 = t1 + dv / decel; t3 = t2 + 5.0; t4 = t3 + dv / 1.0
    v = np.where((t >= t1) & (t < t2), v0 - decel * (t - t1), v)
    v = np.where((t >= t2) & (t < t3), v0 - dv, v)
    v = np.where((t >= t3) & (t < t4), v0 - dv + 1.0 * (t - t3), v)
    return v
