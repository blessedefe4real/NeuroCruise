from pathlib import Path

import numpy as np
import pytest

from neurocruise import scenarios as S
from neurocruise.config import ACCParams
from neurocruise.controllers import ACCMPC, Observation
from neurocruise.metrics import compute_metrics
from neurocruise.simulate import simulate

MODELS = Path(__file__).resolve().parents[1] / "models"
torch = pytest.importorskip("torch")


def test_gru_predictor_shape_and_sanity():
    from neurocruise.predictors.gru import GRUPredictor
    p = GRUPredictor.load(MODELS / "lead_gru.pt")
    out = p.predict(np.full(30, 25.0), 60, 0.1)
    assert out.shape == (60,) and out[0] == pytest.approx(25.0)
    assert np.all(np.abs(out - 25.0) < 3.0)          # steady lead -> near-steady forecast


def test_quantile_predictor_orders_bands():
    from neurocruise.predictors.gru import GRUPredictor
    p = GRUPredictor.load(MODELS / "lead_qgru.pt")
    hist = np.linspace(28, 24, 30)                   # lead braking
    med = p.predict(hist, 60, 0.1)
    assert p.last_lower is not None and np.all(p.last_lower <= med + 1e-6)


def test_robust_mpc_is_more_conservative_on_hard_brake():
    from neurocruise.predictors.gru import GRUPredictor
    sc = S.hard_brake()
    m_nom = compute_metrics(simulate(ACCMPC(predictor=GRUPredictor.load(MODELS / "lead_qgru.pt")), sc))
    m_rob = compute_metrics(simulate(ACCMPC(predictor=GRUPredictor.load(MODELS / "lead_qgru.pt"), robust=True), sc))
    assert not m_rob["collision"]
    assert m_rob["min_ttc_s"] >= m_nom["min_ttc_s"] - 1e-6


def test_rl_env_api():
    pytest.importorskip("gymnasium")
    from neurocruise.rl.env import ACCEnv
    env = ACCEnv(seeds=[1, 2], episode_s=5)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for _ in range(60):
        obs, r, term, trunc, info = env.step(np.array([0.0], dtype=np.float32))
        assert np.isfinite(r)
        if term or trunc:
            break
    assert trunc


def test_safety_shield_brakes_when_closing_fast():
    from neurocruise.rl.agent import SafetyShield
    sh = SafetyShield(ACCParams())
    obs = Observation(0, d=15.0, v=25.0, a=0.0, lead_history=np.full(30, 15.0), u_prev=0.0)
    assert sh(1.0, obs) < 0.0


@pytest.mark.skipif(not (MODELS / "neural_mpc.npz").exists(), reason="neural MPC not trained")
def test_neural_mpc_runs_fast():
    from neurocruise.imitation import NeuralMPC, NumpyMLP
    ctrl = NeuralMPC(NumpyMLP.load(MODELS / "neural_mpc.npz"), fallback=ACCMPC())
    tr = simulate(ctrl, S.cut_in())
    assert not tr.collided
