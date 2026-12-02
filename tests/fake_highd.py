"""Write small synthetic recordings in the official highD CSV format (for tests and dry runs)."""
from pathlib import Path

import numpy as np
import pandas as pd

from neurocruise import scenarios as S

FR = 25.0
LEN = 4.5


def write_recording(out_dir, rec: int, n_pairs: int = 3, duration_s: float = 20.0, seed: int = 0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, meta = [], []
    vid = 1
    for k in range(n_pairs):
        direction = 2 if k % 2 == 0 else 1
        sgn = 1.0 if direction == 2 else -1.0
        n = int(duration_s * FR)
        frames = np.arange(n)
        v_lead = np.repeat(S.random_traffic(rec * 100 + k, duration=duration_s + 1).v_lead[: int(duration_s * 10)], 3)
        v_lead = np.interp(np.arange(n) / FR, np.arange(len(v_lead)) / 30.0, v_lead) + 20.0
        x_lead = 60.0 + np.cumsum(v_lead) / FR
        gap = 30.0 + 5 * np.sin(np.arange(n) / FR / 4) + rng.normal(0, 0.05, n)
        x_fol = x_lead - LEN - gap
        v_fol = np.gradient(x_fol, 1 / FR)
        lead_id, fol_id = vid, vid + 1
        vid += 2
        for i, (xs, vs, pid) in enumerate(((x_lead, v_lead, 0), (x_fol, v_fol, lead_id))):
            vid_i = lead_id if i == 0 else fol_id
            x = xs if direction == 2 else 1000.0 - xs - LEN   # upper-left corner, mirrored road for direction 1
            rows.append(pd.DataFrame({"frame": frames, "id": vid_i, "x": x, "y": 10.0, "width": LEN, "height": 1.8,
                                      "xVelocity": sgn * vs, "yVelocity": 0.0,
                                      "xAcceleration": sgn * np.gradient(vs, 1 / FR), "yAcceleration": 0.0,
                                      "precedingId": pid, "laneId": 2}))
            meta.append({"id": vid_i, "width": LEN, "height": 1.8, "initialFrame": 0, "finalFrame": n - 1,
                         "numFrames": n, "class": "Car", "drivingDirection": direction})
    pd.concat(rows).to_csv(out / f"{rec:02d}_tracks.csv", index=False)
    pd.DataFrame(meta).to_csv(out / f"{rec:02d}_tracksMeta.csv", index=False)
    pd.DataFrame([{"id": rec, "frameRate": FR, "locationId": 1, "speedLimit": -1}]).to_csv(
        out / f"{rec:02d}_recordingMeta.csv", index=False)
