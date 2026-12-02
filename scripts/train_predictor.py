"""Train the GRU lead-vehicle forecaster on synthetic traffic.

    python scripts/train_predictor.py --out models/lead_gru.pt

Train / validation / test traces come from disjoint random seeds, and the
named benchmark scenarios are never seen during training.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from neurocruise import scenarios as S
from neurocruise.predictors import ConstantAcceleration, ConstantVelocity
from neurocruise.predictors.gru import GRUConfig, GRUPredictor, LeadGRU, V_SCALE, build_dataset, make_features


def traces(seeds, osc_every=4):
    out = []
    for s in seeds:
        out.append(S.random_oscillation(s) if s % osc_every == 0 else S.random_traffic(s))
    return out


def eval_horizon_rmse(predictors, scs, cfg, stride=10):
    """Per-horizon-step RMSE of the lead-speed forecast [m/s]."""
    res = {p.name: [] for p in predictors}
    rng = np.random.default_rng(123)
    for sc in scs:
        v = sc.v_lead
        for k in range(cfg.history_len, len(v) - cfg.horizon, stride):
            hist = v[k - cfg.history_len + 1:k + 1] + rng.normal(0, 0.05, cfg.history_len)
            fut = v[k:k + cfg.horizon]
            for p in predictors:
                res[p.name].append(p.predict(hist, cfg.horizon, 0.1) - fut)
    return {n: np.sqrt(np.mean(np.square(e), axis=0)) for n, e in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/lead_gru.pt")
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-out", default=None, help="where to write the evaluation JSON")
    ap.add_argument("--quantiles", default="", help="e.g. 0.1,0.5,0.9 for a probabilistic model")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    qs = tuple(float(q) for q in args.quantiles.split(",")) if args.quantiles else ()
    cfg = GRUConfig(quantiles=qs)

    train_sc = traces(range(0, args.n_train))
    val_sc = traces(range(5000, 5060))
    test_sc = [S.random_traffic(s) for s in range(10000, 10040)]
    Xtr, Ytr = build_dataset(train_sc, cfg, stride=4, seed=1)
    Xva, Yva = build_dataset(val_sc, cfg, stride=10, seed=2)
    ftr, vtr = make_features(Xtr, 0.1)
    fva, vva = make_features(Xva, 0.1)
    print(f"train windows: {len(Xtr):,}  val windows: {len(Xva):,}")

    tt = lambda a: torch.from_numpy(a)
    ftr, vtr, Ytr_t = tt(ftr), tt(vtr), tt(Ytr)
    fva, vva, Yva_t = tt(fva), tt(vva), tt(Yva)

    model = LeadGRU(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * (len(ftr) // args.batch + 1))
    huber = nn.SmoothL1Loss(beta=0.05)
    q_t = torch.tensor(qs, dtype=torch.float32) if qs else None

    def loss_fn(pred, y):
        if q_t is None:
            return huber(pred, y)
        e = y.unsqueeze(-1) - pred                      # pinball (quantile) loss
        return torch.mean(torch.maximum(q_t * e, (q_t - 1) * e))

    def median(pred):
        return pred[..., len(qs) // 2] if qs else pred
    best, best_state, history = 1e9, None, []
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(ftr))
        t0, tot = time.time(), 0.0
        for i in range(0, len(ftr), args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(ftr[idx], vtr[idx]), Ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            val_rmse = torch.sqrt(torch.mean((median(model(fva, vva)) - Yva_t) ** 2)).item() * V_SCALE
        history.append({"epoch": ep + 1, "train_loss": tot / len(ftr), "val_rmse_mps": val_rmse})
        print(f"epoch {ep + 1:2d}  train {tot / len(ftr):.4f}  val RMSE {val_rmse:.3f} m/s  ({time.time() - t0:.0f}s)")
        if val_rmse < best:
            best, best_state = val_rmse, {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg.__dict__, "state_dict": best_state}, out)

    gru = GRUPredictor(model, cfg)
    curves = eval_horizon_rmse([ConstantVelocity(), ConstantAcceleration(), gru], test_sc, cfg)
    extra = {}
    if qs:   # empirical coverage of the [q_lo, q_hi] band on unseen traffic
        X, Y = build_dataset(test_sc, cfg, stride=10, seed=7)
        f, v = make_features(X, 0.1)
        with torch.no_grad():
            P = model(torch.from_numpy(f), torch.from_numpy(v)).numpy()
        inside = (Y >= P[..., 0]) & (Y <= P[..., -1])
        below_lo = (Y < P[..., 0])
        extra = {"band": [qs[0], qs[-1]], "coverage": float(inside.mean()),
                 "frac_below_lower": float(below_lo.mean())}
        print("quantile band coverage", extra)
    summary = {n: {"rmse_1s": float(c[10]), "rmse_3s": float(c[30]), "rmse_6s": float(c[-1]),
                   "rmse_mean": float(c.mean())} for n, c in curves.items()}
    Path("results").mkdir(exist_ok=True)
    json.dump({"train_history": history, "test_forecast_rmse": summary, "quantile_eval": extra,
               "curves": {n: c.tolist() for n, c in curves.items()}},
              open(args.eval_out or f"results/predictor_eval{'_q' if qs else ''}.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
