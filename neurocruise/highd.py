"""Loader for the highD dataset (ika, RWTH Aachen University).

highD contains drone recordings of German motorways at 25 Hz: 60 recordings,
each with three CSV files:

  XX_recordingMeta.csv   frameRate, locationId, speedLimit, ...
  XX_tracksMeta.csv      per vehicle: id, width (= length along x), class, drivingDirection, numFrames, ...
  XX_tracks.csv          per vehicle and frame: frame, id, x, y, width, xVelocity, xAcceleration, precedingId, laneId, ...

Coordinates: x is the upper-left corner of the bounding box; vehicles with
drivingDirection 1 travel towards -x, those with drivingDirection 2 towards +x.

This module extracts, resampled to NeuroCruise's 10 Hz:
  * lead-speed traces of passenger cars (for forecasting and closed-loop tests);
  * human car-following episodes (follower + constant leader), which give a
    *human-driver baseline* to compare the ACC controllers against.

highD is licensed for non-commercial research only and must not be
redistributed. Request access at https://www.highd-dataset.com and place the
CSV files in ``data/highd/``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "highd"
TS = 0.1


@dataclass
class FollowingEpisode:
    recording: int
    follower_id: int
    leader_id: int
    t: np.ndarray          # s, 10 Hz grid starting at 0
    gap: np.ndarray        # m, bumper to bumper
    v: np.ndarray          # follower speed, m/s
    a: np.ndarray          # follower acceleration, m/s^2
    v_lead: np.ndarray     # leader speed, m/s


def recording_ids(data_dir=DEFAULT_DIR):
    return sorted(int(p.name[:2]) for p in Path(data_dir).glob("*_tracks.csv"))


def _resample(t, y, t_new):
    return np.interp(t_new, t, y)


def _read(data_dir, rec):
    d = Path(data_dir)
    meta = pd.read_csv(d / f"{rec:02d}_recordingMeta.csv")
    tmeta = pd.read_csv(d / f"{rec:02d}_tracksMeta.csv")
    tracks = pd.read_csv(d / f"{rec:02d}_tracks.csv",
                         usecols=["frame", "id", "x", "width", "xVelocity", "xAcceleration", "precedingId"])
    return float(meta["frameRate"].iloc[0]), tmeta, tracks


def load_lead_traces(data_dir=DEFAULT_DIR, recordings=None, min_duration_s: float = 12.0,
                     classes=("Car",)):
    """Speed traces [m/s] of every passenger car, resampled to 10 Hz."""
    out = []
    for rec in recordings or recording_ids(data_dir):
        fr, tmeta, tracks = _read(data_dir, rec)
        keep = set(tmeta.loc[tmeta["class"].isin(classes), "id"])
        for vid, g in tracks[tracks.id.isin(keep)].groupby("id"):
            t = g.frame.to_numpy() / fr
            if t[-1] - t[0] < min_duration_s:
                continue
            t_new = np.arange(t[0], t[-1], TS)
            out.append(np.abs(_resample(t, g.xVelocity.to_numpy(), t_new)))
    return out


def load_following_episodes(data_dir=DEFAULT_DIR, recordings=None, min_duration_s: float = 12.0,
                            classes=("Car",)):
    """Contiguous episodes where a passenger car follows the same leader for at
    least ``min_duration_s`` seconds (no lane change of either car)."""
    episodes = []
    for rec in recordings or recording_ids(data_dir):
        fr, tmeta, tracks = _read(data_dir, rec)
        cls = dict(zip(tmeta.id, tmeta["class"]))
        direction = dict(zip(tmeta.id, tmeta.drivingDirection))
        by_id = {vid: g.set_index("frame") for vid, g in tracks.groupby("id")}
        for vid, g in by_id.items():
            if cls.get(vid) not in classes:
                continue
            prec = g.precedingId.to_numpy()
            frames = g.index.to_numpy()
            # split into runs of constant, non-zero leader
            change = np.flatnonzero(np.diff(prec) != 0) + 1
            for seg in np.split(np.arange(len(prec)), change):
                lid = int(prec[seg[0]])
                if lid == 0 or lid not in by_id or (frames[seg[-1]] - frames[seg[0]]) / fr < min_duration_s:
                    continue
                f = frames[seg]
                lead = by_id[lid].reindex(f)
                if lead.x.isna().any():
                    continue
                me = g.loc[f]
                if direction[vid] == 2:      # driving towards +x
                    gap = lead.x.to_numpy() - (me.x.to_numpy() + me.width.to_numpy())
                else:                        # driving towards -x
                    gap = me.x.to_numpy() - (lead.x.to_numpy() + lead.width.to_numpy())
                t = (f - f[0]) / fr
                tn = np.arange(0.0, t[-1], TS)
                episodes.append(FollowingEpisode(
                    rec, int(vid), lid, tn,
                    _resample(t, gap, tn),
                    np.abs(_resample(t, me.xVelocity.to_numpy(), tn)),
                    _resample(t, me.xAcceleration.to_numpy() * np.sign(me.xVelocity.to_numpy()), tn),
                    np.abs(_resample(t, lead.xVelocity.to_numpy(), tn))))
    return episodes


def episode_scenario(ep: FollowingEpisode):
    """Closed-loop scenario: the controller starts where the human started."""
    from .scenarios import Scenario
    return Scenario(f"highd_{ep.recording:02d}_{ep.follower_id}", TS, ep.v_lead.astype(float),
                    d0=float(ep.gap[0]), v0_ego=float(ep.v[0]))


def human_trace(ep: FollowingEpisode):
    """The human follower as a NeuroCruise Trace, so it gets the same metrics."""
    from .simulate import Trace
    return Trace(episode_scenario(ep).name, "Human driver", ep.t, ep.gap, ep.v, ep.a, ep.a, ep.v_lead,
                 bool(np.any(ep.gap <= 0)), np.array([np.nan]))
