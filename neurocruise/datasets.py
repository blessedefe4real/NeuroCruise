"""Real-world lead-vehicle trajectories from the NGSIM US-101 dataset.

NGSIM (FHWA, CC BY-SA) records every vehicle on a 640 m stretch of US-101 in
Los Angeles at 10 Hz - the same sample time as NeuroCruise. We use the speed
trace of real passenger cars as the *lead vehicle* and simulate our ego car
behind it.

File format of ``ngsim_us101_speeds.bin.gz`` (written by scripts/fetch_ngsim.py):
gzip( uint32 n_seg | uint32 len[n_seg] | int16 delta-encoded speed in cm/s ).
The raw data is not redistributed in this repository; fetch it yourself.
"""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from .scenarios import Scenario

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "ngsim_us101_speeds.bin.gz"


def write_speed_file(path, segments):
    lens = np.array([len(s) for s in segments], dtype="<u4")
    deltas = []
    for s in segments:
        q = np.round(np.asarray(s) * 100).astype(np.int64)
        deltas.append(np.diff(q, prepend=0).astype("<i2"))
    payload = np.uint32(len(segments)).astype("<u4").tobytes() + lens.tobytes() + np.concatenate(deltas).tobytes()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(payload)


def load_speed_traces(path=DEFAULT_PATH, smooth: bool = True, min_len: int = 600):
    """Return a list of lead-speed arrays [m/s] sampled at 10 Hz.

    NGSIM speeds are known to be noisy (they are differentiated video
    positions), so by default a 1.1 s Savitzky-Golay filter is applied,
    following common practice (e.g. Montanino & Punzo, 2015)."""
    raw = gzip.open(path, "rb").read()
    n = int(np.frombuffer(raw[:4], "<u4")[0])
    lens = np.frombuffer(raw[4:4 + 4 * n], "<u4").astype(int)
    d = np.frombuffer(raw[4 + 4 * n:], "<i2").astype(np.int64)
    out, o = [], 0
    for L in lens:
        v = np.cumsum(d[o:o + L]) / 100.0
        o += L
        if L < min_len:
            continue
        if smooth:
            v = savgol_filter(v, 11, 2)
        out.append(np.clip(v, 0.0, None))
    return out


def real_scenarios(traces, ts: float = 0.1, max_duration_s: float = 120.0):
    scs = []
    for i, v in enumerate(traces):
        v = v[: int(max_duration_s / ts)]
        v0 = float(v[0])
        scs.append(Scenario(f"ngsim_{i:03d}", ts, v.astype(float), d0=5.0 + 2.0 * v0, v0_ego=v0))
    return scs
