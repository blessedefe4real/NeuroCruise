"""Train a Soft Actor-Critic ACC agent.

    python scripts/train_rl.py --steps 300000 --out models/sac_acc.zip
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from neurocruise.rl.env import ACCEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--out", default="models/sac_acc.zip")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="models/rl_ckpt")
    ap.add_argument("--curve", default="results/rl_learning_curve.json")
    args = ap.parse_args()

    env = Monitor(ACCEnv(seeds=range(0, 500)))
    env.reset(seed=args.seed)
    eval_env = Monitor(ACCEnv(seeds=range(5000, 5020)))
    Path(args.ckpt).mkdir(parents=True, exist_ok=True)
    cb = EvalCallback(eval_env, n_eval_episodes=10, eval_freq=10_000, deterministic=True,
                      best_model_save_path=args.ckpt, log_path=args.ckpt, verbose=0)
    model = SAC("MlpPolicy", env, seed=args.seed, learning_rate=3e-4, buffer_size=300_000,
                batch_size=256, gamma=0.99, tau=0.005, train_freq=1, learning_starts=5_000,
                policy_kwargs=dict(net_arch=[256, 256]), verbose=0, device="cpu")
    model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
    best = Path(args.ckpt) / "best_model.zip"
    model = SAC.load(best) if best.exists() else model
    model.save(args.out)
    ev = np.load(Path(args.ckpt) / "evaluations.npz")
    curve = {"timesteps": ev["timesteps"].tolist(), "mean_return": ev["results"].mean(axis=1).tolist()}
    Path("results").mkdir(exist_ok=True)
    json.dump(curve, open(args.curve, "w"), indent=1)
    print("saved", args.out, "best eval return", max(curve["mean_return"]))


if __name__ == "__main__":
    main()
