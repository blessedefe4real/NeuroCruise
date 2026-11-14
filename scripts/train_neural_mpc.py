"""Distil MPC-GRU into an MLP with DAgger (Ross et al., 2011).

    python scripts/train_neural_mpc.py --iters 4 --episodes 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neurocruise import scenarios as S
from neurocruise.config import ACCParams
from neurocruise.controllers import ACCMPC, Observation
from neurocruise.imitation import NeuralMPC, NumpyMLP, features
from neurocruise.predictors.gru import GRUPredictor
from neurocruise.vehicle import EgoVehicle

ACC = ACCParams()


def u_to_a(u):
    return np.where(u >= 0, u / ACC.u_max, -u / ACC.u_min)


def rollout(expert, student, sc, rng, history_len=30):
    """Run `student` (or the expert if student is None); label every visited state with the expert."""
    expert.reset()
    ego = EgoVehicle(expert.veh, ACC.ts, [sc.d0, sc.v0_ego, 0.0])
    hist = list(np.full(history_len, sc.v_lead[0]))
    u_prev, X, Y = 0.0, [], []
    for k in range(sc.steps):
        if k in sc.cut_ins:
            ego.x[0] = sc.cut_ins[k]
        d, v, a = ego.x
        if d <= 0:
            break
        hist = (hist + [sc.v_lead[k] + rng.normal(0, 0.05)])[-history_len:]
        obs = Observation(k, d, v, a, np.asarray(hist), u_prev)
        u_exp = expert.act(obs)
        X.append(features(obs, ACC)); Y.append(u_exp)
        u = u_exp if student is None else student.act(obs)
        ego.step(u, sc.v_lead[k]); u_prev = u
    return X, Y


def to_numpy_mlp(model):
    lin = [m for m in model if isinstance(m, nn.Linear)]
    return NumpyMLP([(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in lin])


def fit(model, X, Y, epochs=30):
    Xt, Yt = torch.from_numpy(np.asarray(X)), torch.from_numpy(u_to_a(np.asarray(Y))[:, None].astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = torch.mean((torch.tanh(model(Xt[idx])) - Yt[idx]) ** 2)
            loss.backward(); opt.step()
    return loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="models/neural_mpc.npz")
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    expert = ACCMPC(predictor=GRUPredictor.load("models/lead_gru.pt"))
    dim = len(features(Observation(0, 50, 20, 0, np.full(30, 20.0), 0.0), ACC))
    model = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))
    X, Y, log = [], [], []
    seeds = iter(range(600, 600 + 10_000))
    for it in range(args.iters + 1):
        student = None if it == 0 else NeuralMPC(to_numpy_mlp(model), ACC)
        for _ in range(args.episodes):
            s = next(seeds)
            sc = S.random_oscillation(s, duration=60) if s % 4 == 0 else S.random_traffic(s, duration=60)
            x, y = rollout(expert, student, sc, rng)
            X += x; Y += y
        loss = fit(model, X, Y, epochs=25 if it < args.iters else 60)
        log.append({"iter": it, "samples": len(X), "train_mse": loss})
        print(log[-1], flush=True)
    mlp = to_numpy_mlp(model)
    np.savez(args.out, **{f"W{i}": W for i, (W, _) in enumerate(mlp.layers)},
             **{f"b{i}": b for i, (_, b) in enumerate(mlp.layers)})
    Path("results").mkdir(exist_ok=True)
    json.dump(log, open("results/neural_mpc_dagger.json", "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
