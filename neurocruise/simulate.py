"""Closed-loop simulation of ego vehicle + controller + scenario."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ACCParams, VehicleParams
from .controllers.base import Controller, Observation
from .scenarios import Scenario
from .vehicle import EgoVehicle


@dataclass
class Trace:
    scenario: str
    controller: str
    t: np.ndarray
    d: np.ndarray
    v: np.ndarray
    a: np.ndarray
    u: np.ndarray
    v_lead: np.ndarray
    collided: bool
    solve_ms: np.ndarray

    def as_dict(self):
        return {k: getattr(self, k) for k in ("t", "d", "v", "a", "u", "v_lead")}


def simulate(controller: Controller, sc: Scenario, acc: ACCParams = ACCParams(),
             plant_params: VehicleParams = VehicleParams(), history_len: int = 30,
             radar_noise: float = 0.05, horizon_truth: int = 80, seed: int = 0) -> Trace:
    rng = np.random.default_rng(seed)
    controller.reset()
    ego = EgoVehicle(plant_params, acc.ts, [sc.d0, sc.v0_ego, 0.0])
    K = sc.steps
    D, V, A, U = (np.zeros(K) for _ in range(4))
    hist = list(np.full(history_len, sc.v_lead[0]))
    u_prev, collided = 0.0, False
    for k in range(K):
        if k in sc.cut_ins:
            ego.x[0] = sc.cut_ins[k]
        d, v, a = ego.x
        D[k], V[k], A[k] = d, v, a
        if d <= 0.0:
            collided = True
            D[k:], V[k:], A[k:], U[k:] = d, v, a, u_prev
            break
        hist.append(sc.v_lead[k] + rng.normal(0.0, radar_noise))
        hist = hist[-history_len:]
        obs = Observation(k=k, d=d, v=v, a=a, lead_history=np.asarray(hist),
                          u_prev=u_prev, future_truth=sc.v_lead[k:k + horizon_truth])
        u = controller.act(obs)
        U[k] = u
        ego.step(u, sc.v_lead[k])
        u_prev = u
    solve = np.asarray(getattr(controller, "solve_times", []) or [np.nan])
    return Trace(sc.name, controller.name, sc.time, D, V, A, U, sc.v_lead.copy(), collided, solve)
