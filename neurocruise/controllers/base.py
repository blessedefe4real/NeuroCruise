from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Observation:
    k: int                        # step index
    d: float                      # measured gap [m]
    v: float                      # ego speed [m/s]
    a: float                      # ego acceleration [m/s^2]
    lead_history: np.ndarray      # measured lead speeds, most recent last
    u_prev: float                 # previously applied command
    future_truth: np.ndarray | None = None   # only used by oracle predictors

    @property
    def v_lead(self) -> float:
        return float(self.lead_history[-1])


class Controller:
    name = "controller"

    def reset(self):
        pass

    def act(self, obs: Observation) -> float:
        raise NotImplementedError
