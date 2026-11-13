"""Lead-vehicle speed predictors used inside the MPC.

Every predictor maps the measured lead-speed history (most recent last) to a
forecast of the next ``horizon`` lead speeds."""
from __future__ import annotations

import numpy as np


class LeadPredictor:
    name = "base"

    def reset(self):
        pass

    def predict(self, history: np.ndarray, horizon: int, ts: float,
                future_truth: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError


class ConstantVelocity(LeadPredictor):
    """Textbook ACC-MPC assumption: the lead keeps its current speed."""
    name = "cv"

    def predict(self, history, horizon, ts, future_truth=None):
        return np.full(horizon, history[-1])


class ConstantAcceleration(LeadPredictor):
    """Extrapolates the (filtered) current lead acceleration, decaying it
    over a few seconds so long horizons do not blow up."""
    name = "ca"

    def __init__(self, window: int = 5, decay_s: float = 2.0):
        self.window = window
        self.decay_s = decay_s

    def predict(self, history, horizon, ts, future_truth=None):
        w = min(self.window, len(history) - 1)
        a = (history[-1] - history[-1 - w]) / (w * ts) if w > 0 else 0.0
        t = np.arange(horizon) * ts   # index 0 = current step
        # integral of a * exp(-t / decay)
        dv = a * self.decay_s * (1.0 - np.exp(-t / self.decay_s))
        return np.maximum(history[-1] + dv, 0.0)


class Oracle(LeadPredictor):
    """Perfect knowledge of the future (V2V / upper bound, not deployable)."""
    name = "oracle"

    def predict(self, history, horizon, ts, future_truth=None):
        if future_truth is None:
            return np.full(horizon, history[-1])
        out = np.empty(horizon)
        m = min(horizon, len(future_truth))
        out[:m] = future_truth[:m]
        out[m:] = future_truth[m - 1] if m > 0 else history[-1]
        return out
