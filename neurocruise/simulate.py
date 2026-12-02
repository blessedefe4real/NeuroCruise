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


@dataclass
class Disturbances:
    """Real-world imperfections for robustness testing (all default to 'ideal')."""
    sensor_delay_s: float = 0.0      # radar latency on gap and lead speed
    dropout_prob: float = 0.0        # probability a radar frame is lost (last value is held)
    actuator_delay_s: float = 0.0    # extra dead time between command and actuator
    grade_amplitude: float = 0.0     # road grade amplitude [-] (0.04 = 4 %), sinusoidal hills
    grade_period_s: float = 40.0


G = 9.81


def simulate(controller: Controller, sc: Scenario, acc: ACCParams = ACCParams(),
             plant_params: VehicleParams = VehicleParams(), history_len: int = 30,
             radar_noise: float = 0.05, horizon_truth: int = 80, seed: int = 0,
             dist: Disturbances | None = None) -> Trace:
    rng = np.random.default_rng(seed)
    dist = dist or Disturbances()
    controller.reset()
    ego = EgoVehicle(plant_params, acc.ts, [sc.d0, sc.v0_ego, 0.0])
    K = sc.steps
    D, V, A, U = (np.zeros(K) for _ in range(4))
    hist = list(np.full(history_len, sc.v_lead[0]))
    n_sd = int(round(dist.sensor_delay_s / acc.ts))
    n_ad = int(round(dist.actuator_delay_s / acc.ts))
    meas_buf = [(sc.d0, sc.v_lead[0])] * n_sd              # FIFO of radar frames
    act_buf = [0.0] * n_ad                                  # FIFO of commands
    last_meas = (sc.d0, sc.v_lead[0])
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
        # radar: noise -> dropout (hold) -> latency
        if dist.dropout_prob > 0 and rng.random() < dist.dropout_prob:
            frame = last_meas
        else:
            frame = (d, sc.v_lead[k] + rng.normal(0.0, radar_noise))
            last_meas = frame
        meas_buf.append(frame)
        d_meas, vl_meas = meas_buf.pop(0)
        hist.append(vl_meas)
        hist = hist[-history_len:]
        obs = Observation(k=k, d=d_meas, v=v, a=a, lead_history=np.asarray(hist),
                          u_prev=u_prev, future_truth=sc.v_lead[k:k + horizon_truth])
        u = controller.act(obs)
        U[k] = u
        act_buf.append(u)
        u_applied = act_buf.pop(0)
        ego.step(u_applied, sc.v_lead[k])
        if dist.grade_amplitude:
            theta = dist.grade_amplitude * np.sin(2 * np.pi * k * acc.ts / dist.grade_period_s)
            ego.x[1] = max(0.0, ego.x[1] - G * theta * acc.ts)
        u_prev = u
    solve = np.asarray(getattr(controller, "solve_times", []) or [np.nan])
    return Trace(sc.name, controller.name, sc.time, D, V, A, U, sc.v_lead.copy(), collided, solve)
