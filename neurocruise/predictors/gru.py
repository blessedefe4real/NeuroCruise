"""Learned lead-vehicle trajectory forecaster (PyTorch GRU).

Input : last ``history_len`` measured lead speeds (radar range-rate + ego speed)
Output: lead speed for the next ``horizon`` steps (index 0 = now)

The network predicts speed *changes* relative to the current speed, which
makes it speed-invariant and keeps the output well scaled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import LeadPredictor

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - torch is optional for the core sim
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

V_SCALE = 5.0      # m/s, normalisation of speed deltas
V_ABS = 30.0       # m/s, normalisation of absolute speed


@dataclass
class GRUConfig:
    history_len: int = 30     # 3 s at 10 Hz
    horizon: int = 60         # 6 s at 10 Hz (matches PH = 60 in the dissertation)
    hidden: int = 64
    layers: int = 2
    quantiles: tuple = ()      # e.g. (0.1, 0.5, 0.9) -> probabilistic forecaster

    @property
    def n_out(self) -> int:
        return max(1, len(self.quantiles))


if nn is not None:
    class LeadGRU(nn.Module):
        def __init__(self, cfg: GRUConfig):
            super().__init__()
            self.cfg = cfg
            self.gru = nn.GRU(input_size=2, hidden_size=cfg.hidden,
                              num_layers=cfg.layers, batch_first=True)
            self.head = nn.Sequential(
                nn.Linear(cfg.hidden + 1, 128), nn.GELU(),
                nn.Linear(128, (cfg.horizon - 1) * cfg.n_out),
            )

        def forward(self, seq, v_now):
            # seq: (B, H, 2)  v_now: (B, 1)
            _, h = self.gru(seq)
            z = torch.cat([h[-1], v_now], dim=-1)
            out = self.head(z)             # normalised deltas
            if self.cfg.quantiles:
                out = out.view(-1, self.cfg.horizon - 1, self.cfg.n_out)
            return out


def make_features(history: np.ndarray, ts: float):
    """history: (..., H) lead speeds -> (..., H, 2) features, (..., 1) v_now."""
    history = np.asarray(history, dtype=np.float32)
    v_now = history[..., -1:]
    rel = (history - v_now) / V_SCALE
    acc = np.diff(history, axis=-1, prepend=history[..., :1]) / ts / 3.0
    feats = np.stack([rel, acc], axis=-1).astype(np.float32)
    return feats, (v_now / V_ABS).astype(np.float32)


def build_dataset(scenarios, cfg: GRUConfig, stride: int = 5, noise_std: float = 0.05,
                  seed: int = 0):
    """Slice lead-speed traces into (history, future) training windows."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    H, N = cfg.history_len, cfg.horizon
    for sc in scenarios:
        v = sc.v_lead
        for k in range(H, len(v) - N, stride):
            hist = v[k - H + 1:k + 1] + rng.normal(0, noise_std, H)
            fut = v[k:k + N]
            X.append(hist)
            Y.append((fut[1:] - fut[0]) / V_SCALE)
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


class GRUPredictor(LeadPredictor):
    name = "gru"

    def __init__(self, model, cfg: GRUConfig, ts: float = 0.1, lower_q: float = 0.1):
        self.model = model.eval()
        self.cfg = cfg
        self.ts = ts
        self.last_lower = None
        if cfg.quantiles:
            self.name = "qgru"
            qs = list(cfg.quantiles)
            self._i_med = int(np.argmin([abs(q - 0.5) for q in qs]))
            self._i_lo = int(np.argmin([abs(q - lower_q) for q in qs]))

    @classmethod
    def load(cls, path, ts: float = 0.1):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        c = dict(ckpt["cfg"]); c["quantiles"] = tuple(c.get("quantiles", ()))
        cfg = GRUConfig(**c)
        model = LeadGRU(cfg)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model, cfg, ts)

    def predict(self, history, horizon, ts, future_truth=None):
        H = self.cfg.history_len
        hist = np.asarray(history, dtype=np.float32)
        if len(hist) < H:
            hist = np.concatenate([np.full(H - len(hist), hist[0], np.float32), hist])
        hist = hist[-H:]
        feats, v_now = make_features(hist[None], ts)
        with torch.no_grad():
            d = self.model(torch.from_numpy(feats), torch.from_numpy(v_now)).numpy()[0]
        if self.cfg.quantiles:
            lo = d[:, self._i_lo]
            d = d[:, self._i_med]
            self.last_lower = self._shape(hist[-1], np.minimum(lo, d), horizon)
        return self._shape(hist[-1], d, horizon)

    @staticmethod
    def _shape(v0, d, horizon):
        fut = np.concatenate([[v0], v0 + d * V_SCALE])
        if horizon <= len(fut):
            fut = fut[:horizon]
        else:
            fut = np.concatenate([fut, np.full(horizon - len(fut), fut[-1])])
        return np.maximum(fut, 0.0)
