"""Download real US-101 car trajectories from the public NGSIM API.

    python scripts/fetch_ngsim.py --vehicles 300

Uses the U.S. DOT open-data (Socrata) API, so no account is needed. Only
passenger cars with at least 60 s of continuous trajectory are kept, and
only their speed traces are stored (about 200 KB). Data: FHWA NGSIM, CC BY-SA.
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request

from neurocruise.datasets import DEFAULT_PATH, write_speed_file

API = "https://data.transportation.gov/resource/8ect-6jqj.json"
FT = 0.3048


def query(params: dict):
    url = API + "?" + urllib.parse.urlencode(params, safe="$,()'=<> ")
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicles", type=int, default=300)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    args = ap.parse_args()

    veh = query({"$select": "vehicle_id,count(*) as n", "$where": "location='us-101' AND v_class=2",
                 "$group": "vehicle_id", "$having": "count(*)>=600", "$order": "vehicle_id", "$limit": 50000})
    step = max(1, len(veh) // args.vehicles)
    ids = [v["vehicle_id"] for v in veh[::step]][: args.vehicles]
    rows = []
    for i in range(0, len(ids), 40):
        rows += query({"$select": "vehicle_id,global_time,v_vel",
                       "$where": f"location='us-101' AND vehicle_id in({','.join(ids[i:i + 40])})",
                       "$order": "vehicle_id,global_time", "$limit": 200000})
    segs, cur, last_t, last_v = [], None, None, None
    for r in rows:
        t, v = int(r["global_time"]), float(r["v_vel"]) * FT
        if r["vehicle_id"] == last_v and t == last_t:
            continue                      # duplicated rows exist in NGSIM
        if r["vehicle_id"] != last_v or t - last_t != 100:
            if cur and len(cur) >= 600:
                segs.append(cur)
            cur = []
        cur.append(v)
        last_t, last_v = t, r["vehicle_id"]
    if cur and len(cur) >= 600:
        segs.append(cur)
    write_speed_file(args.out, segs)
    print(f"saved {len(segs)} trajectories ({sum(map(len, segs)):,} samples) to {args.out}")


if __name__ == "__main__":
    main()
