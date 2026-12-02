import numpy as np
import pytest

from fake_highd import write_recording
from neurocruise import highd
from neurocruise.metrics import compute_metrics


@pytest.fixture
def data_dir(tmp_path):
    write_recording(tmp_path, 1, n_pairs=2)
    write_recording(tmp_path, 2, n_pairs=2, seed=1)
    return tmp_path


def test_recording_discovery(data_dir):
    assert highd.recording_ids(data_dir) == [1, 2]


def test_lead_traces_are_resampled_to_10hz(data_dir):
    traces = highd.load_lead_traces(data_dir)
    assert len(traces) == 8                                  # 4 pairs x 2 cars
    assert all(150 < len(t) < 210 and np.all(t > 0) for t in traces)


def test_following_episodes_gap_in_both_driving_directions(data_dir):
    eps = highd.load_following_episodes(data_dir)
    assert len(eps) == 4
    for ep in eps:
        assert np.allclose(np.diff(ep.t), 0.1)
        assert 24.0 < np.median(ep.gap) < 36.0               # synthetic gap 30 m +- 5 m
        assert np.all(ep.v > 0) and np.all(ep.v_lead > 0)


def test_human_trace_gets_standard_metrics(data_dir):
    ep = highd.load_following_episodes(data_dir)[0]
    m = compute_metrics(highd.human_trace(ep))
    assert not m["collision"] and m["min_ttc_s"] > 0
    sc = highd.episode_scenario(ep)
    assert sc.d0 == pytest.approx(ep.gap[0]) and sc.v0_ego == pytest.approx(ep.v[0])
