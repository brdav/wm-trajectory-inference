#!/usr/bin/env python3
"""Is the GPS-vs-video time offset native to the data or introduced by our processing? Two checks on a random clip sample
(the clips of eval_trajectory_error.py: pose_source == "fused", no duplicates).

1. Speed cross-correlation. The GPS speed (`speed_mps` of the sensor log, the receiver's own Doppler speed) is compared with the
   speed of the estimated trajectory (|P(t+0.5) - P(t-0.5)| of the fused poses; the scale is irrelevant for a lag). Neither
   depends on the route fit, ICP or the GPS positions. lag s = the shift that maximises the Pearson correlation of gps(t) with
   vo(t + s): s < 0 means the GPS reports what the video showed s seconds EARLIER (the fix lies behind the trajectory), the sign of
   gps_lag_s in eval_trajectory_error.py. Done for the whole clip and separately for its first and second half (a clock-RATE
   error, e.g. in the native fps estimate, would make the second half's lag differ from the first's; a constant delay would not).

2. Video timing. The mp4's frame count / fps / duration against the sensor log's frame_number range and its fitted native fps,
   and, for a subset, the presentation timestamps of every frame (variable frame rate?). The pipeline takes keyframe time as
   (frame_id - 1) / 10 (ffmpeg fps=10 extraction) and GPS time as (frame_number - 1) / native_fps: both assume that video frame k is
   native frame k at a constant rate.

Output: --out/timing.csv (one row per clip) and a printed summary.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import multiprocessing as mp
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "osm_maps"))

from make_osm_maps import ClipPath, clip_files, clip_utm_crs, load_result  # noqa: E402
from vggt_slam.paths import DATASET_ROOT, TRAJ_ROOT  # noqa: E402

DECISIONS = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix/anchors/traj_decisions.csv"
SHIFTS = np.round(np.arange(-5.0, 5.0001, 0.1), 2)
_A = {}


def read_log(csv_path):
    """-> (frame_number, native_fps, t_s, speed) of the log; t_s as in vggt_slam.gps.load_gps_fixes; speed only on real fixes."""
    rows = list(csv.DictReader(open(csv_path, newline="")))
    t0 = datetime.fromisoformat(rows[0]["timestamp"])
    wall = np.array([(datetime.fromisoformat(r["timestamp"]) - t0).total_seconds() for r in rows])
    fn = np.array([int(r["frame_number"]) for r in rows], float)
    if len(np.unique(wall)) < 2:
        raise ValueError("log too short")
    fps = float(np.polyfit(wall, fn, 1)[0])
    ok = [r["GPS_latitude_deg"] != "na" and r["speed_mps"] != "na" for r in rows]
    ok = np.array(ok)
    t = (fn[ok] - 1) / fps
    sp = np.array([float(r["speed_mps"]) for r, o in zip(rows, ok) if o])
    return fn, fps, t, sp


def best_shift(g, v, tg, tv_grid, lo, hi):
    """Shift maximising corr(gps(t), vo(t+s)) over grid times t in [lo, hi). -> (s, r_best, r_at_0, n) or None."""
    out = {}
    for s in SHIFTS:
        t = tg
        m = (t >= lo) & (t < hi) & (t + s >= tv_grid[0]) & (t + s <= tv_grid[-1])
        if m.sum() < 100:
            continue
        a, b = g[m], np.interp(t[m] + s, tv_grid, v)
        if a.std() < 1e-6 or b.std() < 1e-6:
            continue
        out[s] = (float(np.corrcoef(a, b)[0, 1]), int(m.sum()))
    if len(out) < 5 or 0.0 not in out:
        return None
    s = max(out, key=lambda k: out[k][0])
    return s, out[s][0], out[0.0][0], out[s][1]


def video_timing(path, with_pts):
    """Container timing from ffprobe (no decoding): stream fps / frame count / duration / start_time and, with_pts, the
    presentation timestamps of every packet (sorted: B-frames reorder them)."""
    import subprocess
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,r_frame_rate,avg_frame_rate,nb_frames,duration,start_time",
           "-of", "json", path]
    if with_pts:
        cmd[-3:-3] = ["-show_entries", "packet=pts_time"]
    j = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    st = j["streams"][0]

    def frac(x):
        n, _, d = x.partition("/")
        return float(n) / float(d or 1)
    r = dict(v_codec=st.get("codec_name"), v_r_fps=frac(st["r_frame_rate"]), v_avg_fps=frac(st["avg_frame_rate"]),
             v_nb_frames=int(st["nb_frames"]) if st.get("nb_frames", "N/A") != "N/A" else None,
             v_dur_s=float(st["duration"]) if st.get("duration", "N/A") != "N/A" else None,
             v_start_s=float(st["start_time"]) if st.get("start_time", "N/A") != "N/A" else None)
    if with_pts:
        pts = np.sort([float(x["pts_time"]) for x in j.get("packets", []) if x.get("pts_time") not in (None, "N/A")])
        if len(pts) > 2:
            d = np.diff(pts)
            r.update(v_n_packets=len(pts), v_dt_med_ms=float(np.median(d) * 1000), v_dt_max_ms=float(d.max() * 1000),
                     v_dt_min_ms=float(d.min() * 1000), v_pts0_s=float(pts[0]), v_pts_last_s=float(pts[-1]),
                     v_pts_dev_max_s=float(np.abs(pts - (pts[0] + np.arange(len(pts)) * np.median(d))).max()))
    return r


def process(args):
    row, with_pts = args
    a = _A
    r = dict(clip_id=row["clip_id"])
    session_rel, _, inner, csv_path = clip_files(row["clip_id"], a["dataset_root"])
    try:
        fn, fps, tg, sp = read_log(csv_path)
        r.update(csv_rows=len(fn), csv_fn_first=int(fn[0]), csv_fn_last=int(fn[-1]), native_fps_fit=fps,
                 csv_t_last_s=(fn[-1] - 1) / fps)
    except Exception as e:
        r["error"] = f"log: {e}"
        return r
    try:
        r.update(video_timing(row["clip_id"], with_pts))
    except Exception as e:
        r["error_video"] = str(e)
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
    p0, p1 = cp.predicted(grid - 0.5), cp.predicted(grid + 0.5)
    v = np.hypot(*(p1 - p0).T)                                   # m/s
    # GPS speed on the same grid; masked where the nearest fix is > 2 s away
    near = np.abs(grid[:, None] - tg[None, :]).min(1)
    g = np.interp(grid, tg, sp)
    keep = near <= 2.0
    gm, tgm = g[keep], grid[keep]
    r.update(gps_speed_std=float(gm.std()) if len(gm) else 0.0, vo_speed_std=float(v.std()), n_grid=int(keep.sum()))
    if len(gm) < 150 or gm.std() < 1.0 or v.std() < 1.0:
        r["error"] = "low_speed_variation"
        return r
    mid = 0.5 * (grid[0] + grid[-1])
    for name, (a_, b_) in dict(all=(grid[0], grid[-1] + 1), h1=(grid[0], mid), h2=(mid, grid[-1] + 1)).items():
        bs = best_shift(gm, v, tgm, grid, a_, b_)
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
    ap.add_argument("--pts-clips", type=int, default=3000, help="for the first N clips also read every packet's timestamp")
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
    jobs = [(r, i < a.pts_clips) for i, r in enumerate(rows)]
    res = []
    with mp.Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2), 1):
            res.append(r)
            if i % 500 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    keys = sorted({k for r in res for k in r}, key=lambda k: (k != "clip_id", k))
    with open(out / "timing.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(res)
    print("errors:", dict(collections.Counter(r.get("error") for r in res)))
    print("wrote", out / "timing.csv", len(res), "clips")


if __name__ == "__main__":
    main()
