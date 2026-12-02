import numpy as np
import pytest

from neurocruise import scenarios as S
from neurocruise.config import ACCParams, VehicleParams
from neurocruise.controllers import ACCMPC, PIDACC
from neurocruise.metrics import compute_metrics
from neurocruise.predictors import ConstantAcceleration, ConstantVelocity, Oracle
from neurocruise.safety import safe_distance, time_to_collision, v_set_dynamic
from neurocruise.simulate import simulate
from neurocruise.vehicle import discretize

ACC = ACCParams()


def test_k_drag_matches_matlab():
    assert VehicleParams().k_drag == pytest.approx((2 * 0.3 * 30 + 15) / 1500)


def test_discretisation_steady_state():
    A, B, E = discretize(VehicleParams(), 0.1)
    # equal speeds, zero accel -> gap constant, speed decays only by drag
    x = np.array([50.0, 20.0, 0.0])
    x1 = A @ x + B * 0.0 + E * 20.0
    assert x1[0] == pytest.approx(50.0, abs=0.05)
    assert x1[1] < 20.0


def test_safe_distance_eq_3_26():
    assert safe_distance(20.0, 20.0, ACC) == pytest.approx(5 + 2 * 20)
    assert safe_distance(20.0, 15.0, ACC) == pytest.approx(5 + 2 * 20 + ACC.k_rel * 5)
    assert v_set_dynamic(40.0, ACC) == pytest.approx(30.0)
    assert np.isinf(time_to_collision(10.0, 10.0, 12.0))


def test_predictors_shapes():
    hist = np.linspace(20, 18, 30)
    for p in (ConstantVelocity(), ConstantAcceleration(), Oracle()):
        out = p.predict(hist, 60, 0.1, future_truth=np.full(60, 15.0))
        assert out.shape == (60,) and np.all(out >= 0)
    assert ConstantVelocity().predict(hist, 5, 0.1)[0] == pytest.approx(18.0)


@pytest.mark.parametrize("name", list(S.NAMED))
def test_mpc_is_collision_free_and_within_limits(name):
    sc = S.NAMED[name]()
    tr = simulate(ACCMPC(predictor=ConstantVelocity()), sc)
    m = compute_metrics(tr)
    assert not m["collision"]
    assert tr.u.min() >= ACC.u_min - 1e-6 and tr.u.max() <= ACC.u_max + 1e-6
    assert np.all(np.abs(np.diff(tr.u)) <= ACC.jerk_max * ACC.ts + 1e-3)
    assert tr.v.min() >= 0.0


def test_mpc_fixes_dissertation_instability():
    """The original MATLAB loop drove the ego car to -29 m/s; the rebuilt
    MPC must stay near the set speed and never exceed it significantly."""
    tr = simulate(ACCMPC(), S.dissertation())
    assert tr.v.min() > 25.0 and tr.v.max() < ACC.v_set + 0.5


def test_pid_runs():
    m = compute_metrics(simulate(PIDACC(), S.random_traffic(10000)))
    assert not m["collision"]


def test_ngsim_file_roundtrip(tmp_path):
    from neurocruise.datasets import load_speed_traces, real_scenarios, write_speed_file
    traces = [S.random_traffic(s, duration=65).v_lead for s in (1, 2)]
    path = tmp_path / "t.bin.gz"
    write_speed_file(path, traces)
    back = load_speed_traces(path, smooth=False)
    assert len(back) == 2 and np.max(np.abs(back[0] - traces[0])) < 0.006
    assert real_scenarios(back)[0].steps == len(traces[0])


def test_disturbances_ideal_is_identity_and_delay_hurts():
    from neurocruise.simulate import Disturbances
    sc = S.hard_brake()
    base = simulate(ACCMPC(), sc)
    ideal = simulate(ACCMPC(), sc, dist=Disturbances())
    assert np.allclose(base.d, ideal.d)
    delayed = compute_metrics(simulate(ACCMPC(), sc, dist=Disturbances(sensor_delay_s=0.3, actuator_delay_s=0.2)))
    assert delayed["min_ttc_s"] <= compute_metrics(base)["min_ttc_s"] + 1e-6


def test_platoon_string_stable_at_nominal_gap():
    from neurocruise.platoon import braking_pulse, simulate_platoon, string_stability
    r = string_stability(simulate_platoon(PIDACC, braking_pulse(duration=50), n=4))
    assert not r["collided"] and r["string_stable"]
