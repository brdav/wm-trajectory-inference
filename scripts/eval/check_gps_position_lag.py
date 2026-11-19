#!/usr/bin/env python3
"""Which GPS channel is delayed relative to the video, and by how much? Extends check_gps_video_timing.py.

For the same clips (pose_source == "fused", no duplicates, same hash order), the speed of the estimated trajectory
(|P(t+0.5) - P(t-0.5)|, independent of the GPS positions up to the scale) is cross-correlated with two GPS speed signals:

  dop: the receiver's Doppler speed (`speed_mps`), as in check_gps_video_timing.py.
  pos: the speed from differencing consecutive GPS POSITION fixes, |dE, dN| / dt at the midpoint of the pair
       (pairs 0.3-2.5 s apart), i.e. the channel that the alignment of the trajectory to the GPS fits.

lag s = the shift maximising corr(gps(t), vo(t + s)); s < 0: the GPS reports what the video showed s seconds earlier.
If lag_pos is close to lag_dop, the delay is shared by both GPS channels (a GPS-vs-video clock offset). If lag_pos is much
smaller, the Doppler speed has its own latency or smoothing, and the position offset is the smaller number. The alignment of the
trajectory (translation, ICP to the route) can absorb part of a constant along-track offset, so the along-track error of
eval_trajectory_error.py underestimates the lag of the position channel; lag_pos does not depend on that alignment.

Output: --out/position_lag.csv (one row per clip) and a printed summary.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "osm_maps"))
sys.path.insert(0, str(REPO / "scripts" / "eval"))

from check_gps_video_timing import DECISIONS, best_shift, read_log  # noqa: E402
from make_osm_maps import ClipPath, clip_files, clip_utm_crs, load_result  # noqa: E402
from vggt_slam.gps import load_gps_fixes  # noqa: E402
from vggt_slam.paths import DATASET_ROOT, TRAJ_ROOT  # noqa: E402

_A = {}


def process(row):
    a = _A
    r = dict(clip_id=row["clip_id"])
    session_rel, _, inner, csv_path = clip_files(row["clip_id"], a["dataset_root"])
    try:
        _, _, tg, sp = read_log(csv_path)
        gps = load_gps_fixes(csv_path)
    except Exception as e:
        r["error"] = f"log: {e}"
        return r
    npz = load_result(a["traj_root"], session_rel, inner)
    if npz is None or "fused_poses" not in npz:
        r["error"] = "no_result"
        return r
    try:
        cp = ClipPath(npz, clip_utm_crs(npz, csv_path))
    except Exception as e:
        r["error"] = f"clippath: {e}"
        return r
    lo, hi = cp.t0_clip + 0.5, cp.t1_clip - 0.5
    if hi - lo < 20 or len(tg) < 8:
        r["error"] = "too_short"
        return r
    grid = np.arange(lo, hi, 0.1)
    v = np.hypot(*(cp.predicted(grid + 0.5) - cp.predicted(grid - 0.5)).T)
    # Doppler channel (as in check_gps_video_timing.py)
    near = np.abs(grid[:, None] - tg[None, :]).min(1)
    keep = near <= 2.0
    g, tgm = np.interp(grid, tg, sp)[keep], grid[keep]
    # position channel: speed from consecutive fixes
    te, E, N = np.asarray(gps["elapsed_s"]), np.asarray(gps["easting"]), np.asarray(gps["northing"])
    o = np.argsort(te)
    te, E, N = te[o], E[o], N[o]
    dt = np.diff(te)
    ok = (dt > 0.3) & (dt < 2.5)
    if ok.sum() < 8:
        r["error"] = "few_position_pairs"
        return r
    tm = 0.5 * (te[:-1] + te[1:])[ok]
    vp = (np.hypot(np.diff(E), np.diff(N)) / np.where(dt > 0, dt, np.nan))[ok]
    gp = np.interp(grid, tm, vp)
    keep_p = np.abs(grid[:, None] - tm[None, :]).min(1) <= 2.0
    gpm, tpm = gp[keep_p], grid[keep_p]
    r.update(n_dop=len(g), n_pos=len(gpm), gps_speed_std=float(g.std()) if len(g) else 0.0, vo_speed_std=float(v.std()))
    if len(g) < 150 or g.std() < 1.0 or v.std() < 1.0 or len(gpm) < 150 or gpm.std() < 1.0:
        r["error"] = "low_speed_variation"
        return r
    for name, gg, tt in (("dop", g, tgm), ("pos", gpm, tpm)):
        bs = best_shift(gg, v, tt, grid, grid[0], grid[-1] + 1)
        if bs:
            r[f"lag_{name}_s"], r[f"r_{name}"], r[f"r0_{name}"], r[f"n_{name}"] = bs
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=f"{TRAJ_ROOT}/manifest.jsonl")
    ap.add_argument("--decisions", default=DECISIONS)
    ap.add_argument("--dataset-root", default=DATASET_ROOT)
    ap.add_argument("--traj-root", default=TRAJ_ROOT)
    ap.add_argument("--n-clips", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dup = {r["chunk_dir"]: bool(r["dup_of"]) for r in csv.DictReader(open(a.decisions))}
    rows = [json.loads(l) for l in open(a.manifest)]
    rows = [r for r in rows if r.get("pose_source") == "fused" and not dup.get(str(Path(r["clip_id"]).parents[1]), False)]
    rows.sort(key=lambda r: hashlib.sha1(("timing" + r["clip_id"]).encode()).hexdigest())
    rows = rows[:a.n_clips]
    _A.update(dataset_root=a.dataset_root, traj_root=a.traj_root)
    res = []
    with mp.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, rows, chunksize=2), 1):
            res.append(r)
            if i % 500 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    keys = sorted({k for r in res for k in r}, key=lambda k: (k != "clip_id", k))
    with open(out / "position_lag.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(res)
    print("errors:", dict(collections.Counter(r.get("error") for r in res)))
    both = [r for r in res if "lag_dop_s" in r and "lag_pos_s" in r]
    for name in ("dop", "pos"):
        v = np.array([r[f"lag_{name}_s"] for r in both])
        print(f"lag_{name}: n={len(v)} median {np.median(v):.2f} p25 {np.percentile(v, 25):.2f} p75 {np.percentile(v, 75):.2f}")
    d = np.array([r["lag_dop_s"] - r["lag_pos_s"] for r in both])
    print(f"lag_dop - lag_pos: median {np.median(d):.2f} p25 {np.percentile(d, 25):.2f} p75 {np.percentile(d, 75):.2f}")
    print("wrote", out / "position_lag.csv", len(res), "clips")


if __name__ == "__main__":
    main()
