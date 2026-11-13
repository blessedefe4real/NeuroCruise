"""Traffic scenarios: hand-crafted test cases plus a stochastic traffic
generator used both for training the learned predictor and for Monte-Carlo
evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Scenario:
    name: str
    ts: float
    v_lead: np.ndarray                 # lead speed at every step [m/s]
    d0: float                          # initial gap [m]
    v0_ego: float                      # initial ego speed [m/s]
    cut_ins: dict = field(default_factory=dict)   # step -> new gap [m]

    @property
    def steps(self) -> int:
        return len(self.v_lead)

    @property
    def time(self) -> np.ndarray:
        return np.arange(self.steps) * self.ts


def _integrate_accel(a: np.ndarray, v0: float, ts: float, v_max: float = 38.0):
    v = np.empty_like(a)
    cur = v0
    for k, ak in enumerate(a):
        cur = float(np.clip(cur + ak * ts, 0.0, v_max))
        v[k] = cur
    return v


def dissertation(ts: float = 0.1, duration: float = 60.0) -> Scenario:
    """Smoothed oscillating lead profile matching the MATLAB study
    (lead between ~28.6 and ~35 m/s, ~32 s period, initial gap 100 m)."""
    t = np.arange(0, duration, ts)
    v_lead = 31.8 + 3.2 * np.sin(2 * np.pi * (t - 7.0) / 32.0)
    v_lead -= v_lead[0] - 30.0           # start at 30 m/s like the original
    return Scenario("dissertation", ts, v_lead, d0=100.0, v0_ego=30.0)


def stop_and_go(ts: float = 0.1, duration: float = 90.0) -> Scenario:
    """Congestion wave: repeated slow-downs to near standstill."""
    t = np.arange(0, duration, ts)
    v_lead = 9.0 + 7.0 * np.sin(2 * np.pi * t / 22.0) + 2.0 * np.sin(2 * np.pi * t / 7.3)
    v_lead = np.clip(v_lead, 0.0, None)
    return Scenario("stop_and_go", ts, v_lead, d0=30.0, v0_ego=9.0)


def hard_brake(ts: float = 0.1, duration: float = 40.0, decel: float = 4.0) -> Scenario:
    """Lead cruising at 28 m/s, then a jerk-limited brake to standstill."""
    n = int(duration / ts)
    a = np.zeros(n)
    k0 = int(8.0 / ts)
    ramp = int(0.8 / ts)
    a[k0:k0 + ramp] = -np.linspace(0, decel, ramp)
    a[k0 + ramp:] = -decel
    v_lead = _integrate_accel(a, 28.0, ts)
    return Scenario("hard_brake", ts, v_lead, d0=5.0 + 2.0 * 28.0, v0_ego=28.0)


def cut_in(ts: float = 0.1, duration: float = 40.0) -> Scenario:
    """A slower car merges 22 m ahead at t = 10 s, then decelerates gently."""
    n = int(duration / ts)
    t = np.arange(n) * ts
    v_lead = np.full(n, 30.0)
    k_cut = int(10.0 / ts)
    after = t[k_cut:] - t[k_cut]
    v_lead[k_cut:] = np.maximum(22.0, 25.0 - 0.5 * after)
    return Scenario("cut_in", ts, v_lead, d0=65.0, v0_ego=30.0, cut_ins={k_cut: 22.0})


def random_traffic(seed: int, ts: float = 0.1, duration: float = 120.0,
                   v0: float | None = None) -> Scenario:
    """Stochastic, jerk-limited manoeuvre process (cruise / accelerate /
    brake / hard-brake) that produces realistic, *partly predictable* lead
    behaviour: once a car starts braking it tends to keep braking for a while,
    which is exactly what a learned predictor can exploit and a
    constant-velocity assumption cannot."""
    rng = np.random.default_rng(seed)
    n = int(duration / ts)
    v = float(rng.uniform(12, 32) if v0 is None else v0)
    a_cur, a_tgt = 0.0, 0.0
    jerk = 1.5
    seg_left = 0
    v_lead = np.empty(n)
    for k in range(n):
        if seg_left <= 0:
            r = rng.random()
            if r < 0.35:
                a_tgt = 0.0
            elif r < 0.62:
                a_tgt = rng.uniform(0.3, 1.5)
            elif r < 0.92:
                a_tgt = -rng.uniform(0.3, 2.0)
            else:
                a_tgt = -rng.uniform(2.5, 4.0)
            jerk = rng.uniform(0.8, 3.0)
            seg_left = int(rng.uniform(2.0, 8.0) / ts)
        seg_left -= 1
        if (v >= 34.0 and a_tgt > 0) or (v <= 0.5 and a_tgt < 0):
            a_tgt = 0.0
        da = np.clip(a_tgt - a_cur, -jerk * ts, jerk * ts)
        a_cur += da
        v = float(np.clip(v + a_cur * ts, 0.0, 36.0))
        if v in (0.0, 36.0):
            a_cur = 0.0
        v_lead[k] = v
    v_ego0 = float(np.clip(v_lead[0] + rng.normal(0, 1.0), 0, 36))
    d0 = 5.0 + 2.0 * v_ego0 + rng.uniform(-5, 10)
    return Scenario(f"random_{seed}", ts, v_lead, d0=d0, v0_ego=v_ego0)


def random_oscillation(seed: int, ts: float = 0.1, duration: float = 120.0) -> Scenario:
    """Randomised traffic-wave profile (training-set augmentation)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, ts)
    base = rng.uniform(6, 28)
    v = base.copy() if isinstance(base, np.ndarray) else np.full_like(t, base)
    for _ in range(rng.integers(1, 4)):
        amp, per, ph = rng.uniform(0.5, 7), rng.uniform(5, 45), rng.uniform(0, 2 * np.pi)
        v = v + amp * np.sin(2 * np.pi * t / per + ph)
    v = np.clip(v, 0.0, 36.0)
    v0 = float(v[0])
    return Scenario(f"osc_{seed}", ts, v, d0=5.0 + 2.0 * v0, v0_ego=v0)


NAMED = {
    "dissertation": dissertation,
    "stop_and_go": stop_and_go,
    "hard_brake": hard_brake,
    "cut_in": cut_in,
}
