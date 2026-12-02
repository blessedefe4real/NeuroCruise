"""Gymnasium environment for learning an ACC policy with deep RL.

The plant, safety law, actuator limits and scenarios are *identical* to the
ones the MPC is evaluated on, so RL and MPC are compared like-for-like.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import scenarios as S
from ..config import ACCParams, VehicleParams
from ..safety import desired_gap
from ..vehicle import EgoVehicle

OBS_DIM = 10


def make_obs(d, v, a, u_prev, lead_hist, acc: ACCParams):
    """Normalised feature vector shared by the RL agent and the neural MPC."""
    v_lead = lead_hist[-1]
    a_lead = (lead_hist[-1] - lead_hist[-6]) / (5 * acc.ts) if len(lead_hist) > 5 else 0.0
    follow = float(d < acc.follow_range)
    d_c = min(d, acc.follow_range)
    gap_err = (d_c - desired_gap(v, acc)) * follow
    thw = min(d_c / max(v, 1.0), 6.0)
    return np.array([
        d_c / 100.0, v / 30.0, a / 3.0, u_prev / 3.0,
        v_lead / 30.0 * follow, (v_lead - v) / 10.0 * follow, a_lead / 3.0 * follow,
        np.clip(gap_err / 30.0, -3, 3), thw / 3.0, follow,
    ], dtype=np.float32)


class ACCEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seeds=range(0, 500), episode_s: float = 60.0, acc: ACCParams = ACCParams(),
                 veh: VehicleParams = VehicleParams(), radar_noise: float = 0.05, history_len: int = 30):
        super().__init__()
        self.acc, self.veh = acc, veh
        self.seeds = list(seeds)
        self.episode_steps = int(episode_s / acc.ts)
        self.radar_noise, self.history_len = radar_noise, history_len
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32)
        self.scenario: S.Scenario = S.dissertation()   # replaced on reset()

    # map [-1, 1] -> [u_min, u_max] (asymmetric)
    def action_to_u(self, a: float) -> float:
        p = self.acc
        return float(p.u_max * a) if a >= 0 else float(-p.u_min * a)

    def set_scenario(self, sc):
        self.scenario = sc

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "scenario" in options:
            sc = options["scenario"]
        else:
            s = int(self.np_random.choice(self.seeds))
            sc = S.random_oscillation(s, duration=self.episode_steps * self.acc.ts + 1) if s % 4 == 0 \
                else S.random_traffic(s, duration=self.episode_steps * self.acc.ts + 1)
        self.scenario = sc
        self.k = 0
        self.ego = EgoVehicle(self.veh, self.acc.ts, [sc.d0, sc.v0_ego, 0.0])
        self.hist = list(np.full(self.history_len, sc.v_lead[0]))
        self.u_prev = 0.0
        return self._obs(), {}

    def _measure(self):
        self.hist.append(self.scenario.v_lead[self.k] + self.np_random.normal(0, self.radar_noise))
        self.hist = self.hist[-self.history_len:]

    def _obs(self):
        self._measure()
        d, v, a = self.ego.x
        return make_obs(d, v, a, self.u_prev, self.hist, self.acc)

    def step(self, action):
        p = self.acc
        u = self.action_to_u(float(np.clip(action[0], -1, 1)))
        du = p.jerk_max * p.ts
        u = float(np.clip(u, self.u_prev - du, self.u_prev + du))
        v_lead = self.scenario.v_lead[self.k]
        d, v, a = self.ego.step(u, v_lead)
        self.k += 1
        if self.k in self.scenario.cut_ins:
            self.ego.x[0] = d = self.scenario.cut_ins[self.k]
        r = self.reward(d, v, a, u, self.u_prev, self.scenario.v_lead[min(self.k, len(self.scenario.v_lead) - 1)])
        self.u_prev = u
        collided = d <= 0.0
        if collided:
            r -= 200.0
        truncated = self.k >= min(self.episode_steps, self.scenario.steps - 1)
        obs = self._obs() if not truncated else make_obs(d, v, a, u, self.hist, p)
        return obs, float(r), bool(collided), bool(truncated), {"u": u}

    def reward(self, d, v, a, u, u_prev, v_lead):
        p = self.acc
        follow = d < p.follow_range
        vref = min(p.v_set, v_lead) if follow else p.v_set
        r = -0.5 * ((v - vref) / 5.0) ** 2
        if follow and v_lead < p.v_set:
            r -= 0.5 * ((d - desired_gap(v, p)) / 10.0) ** 2
        r -= 0.3 * ((u - u_prev) / (p.jerk_max * p.ts)) ** 2
        r -= 0.05 * (u / 3.0) ** 2
        thw = d / max(v, 1.0)
        if thw < p.t_gap_hard:                    # safety: shaped headway penalty
            r -= 5.0 * (p.t_gap_hard - thw) / p.t_gap_hard + 1.0
        if v > p.v_set + 0.5:
            r -= (v - p.v_set)
        return max(r, -20.0) + 1.0                 # +1 alive bonus keeps returns positive
