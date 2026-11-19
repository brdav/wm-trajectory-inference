#!/usr/bin/env python3
"""Independent GPS checks of the estimated ego trajectories (the fit-to-GPS figures of eval_trajectory_error.py are in-sample).

Per clip (pose_source == "fused", duplicates dropped, a GPS csv present), two groups of columns:

1. SPEED / SCALE against the receiver's Doppler speed (`speed_mps` of the sensor log). The fusion fits positions only, so this
   is independent of the fit, and it is insensitive to the GPS-vs-video clock offset (averaged over the clip).
     speed_ratio_fused  = sum(|P(t+.5) - P(t-.5)|) over the fixes / sum(Doppler speed)         fused poses, GPS-scaled
     speed_ratio_metric = the same with `metric_poses` (the depth-based scale used for clips without GPS), when present
   over the fixes with Doppler speed > 1 m/s (needs >= 5 of them). A ratio of 1 is a perfect scale.

2. HOLD-OUT (only with --holdout, re-runs the GPS fusion, CPU, needs osmium + map_matching_2, see refuse_gps.py): the fixes of
   one half of the clip (first or second, by clip hash) are removed, the fusion is fitted on the other half only (scale, rigid
   placement and ICP against the map-matched route of the remaining fixes), and the trajectory is judged at the held-out fixes:
     ho_cross_abs_m  distance of each held-out fix to the whole fused PATH (cross-track; insensitive to the clock offset), mean
     ho_gps_err_m    distance of the predicted position at the fix time to the fix (includes the clock offset), mean
     ho_speed_ratio  as above, but only over the held-out half (scale fitted on the other half)
     ho_scale_ratio  path length of the hold-out fusion / path length of the full fusion (the scale that GPS alone does not fix)
   in_cross_abs_m is the same cross-track distance of the same fixes under the full (in-sample) fusion, for the gap.
   The clip's result.npz is never modified; the OSM network cache goes to a scratch folder that is deleted again.

  python scripts/eval/eval_gps_holdout.py --out <dir> [--limit-clips 300] [--holdout] [--workers 64]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import shapely

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "osm_maps"))

from make_osm_maps import clip_files, load_result, rel_clip  # noqa: E402
from vggt_slam.gps import load_gps_fixes  # noqa: E402
from vggt_slam.paths import DATASET_ROOT, TRAJ_ROOT  # noqa: E402

DECISIONS = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix/anchors/traj_decisions.csv"
FIELDS = ["clip_id", "country", "duration_s", "n_gps", "n_moving", "gps_speed_mean_mps", "speed_ratio_fused", "speed_ratio_metric",
          "ho_side", "ho_n_fit", "ho_n_test", "ho_status", "ho_cross_abs_m", "in_cross_abs_m", "ho_gps_err_m", "ho_speed_ratio",
          "ho_scale_ratio"]
_A = {}


def doppler_speed(csv_path):
    """(video time s, Doppler speed m/s) of the real fixes, on the clock of load_gps_fixes."""
    import csv as _csv
    from datetime import datetime
    rows = list(_csv.DictReader(open(csv_path, newline="")))
    wall = np.array([(datetime.fromisoformat(r["timestamp"]) - datetime.fromisoformat(rows[0]["timestamp"])).total_seconds() for r in rows])
    fn = np.array([int(r["frame_number"]) for r in rows], float)
    fps = np.polyfit(wall, fn, 1)[0]
    t, v = [], []
    for r in rows:
        if r["GPS_latitude_deg"] == "na":
            continue
        t.append((int(r["frame_number"]) - 1) / fps)
        v.append(float(r["speed_mps"]) if r["speed_mps"] != "na" else np.nan)
    return np.array(t), np.array(v)


def vo_speed(t_key, xyz, tq, half=0.5):
    """|P(t+half) - P(t-half)| / (2 half) at the times tq, linear interpolation of the 3D positions."""
    lo, hi = np.clip(tq - half, t_key[0], t_key[-1]), np.clip(tq + half, t_key[0], t_key[-1])
    interp = lambda t: np.column_stack([np.interp(t, t_key, xyz[:, k]) for k in range(3)])
    return np.linalg.norm(interp(hi) - interp(lo), axis=1) / np.maximum(hi - lo, 1e-6)


def speed_ratio(t_key, xyz, tg, vg, mask=None):
    ok = np.isfinite(vg) & (vg > 1.0) & (tg >= t_key[0] + 0.5) & (tg <= t_key[-1] - 0.5)
    if mask is not None:
        ok &= mask
    if ok.sum() < 5:
        return None, int(ok.sum())
    return float(vo_speed(t_key, xyz, tg[ok]).sum() / vg[ok].sum()), int(ok.sum())


def path_xy(t_key, xyz):
    return xyz[:, [0, 2]]


def holdout(npz, gps, t_key, full_fused_xyz, csv_path, rel, video_path, a):
    """-> dict of ho_* / in_* columns. Re-fuses with half of the fixes."""
    from vggt_slam.gps_fusion import align_trajectory_to_roads
    from vggt_slam.regions import region_candidates

    out = {}
    el = gps["elapsed_s"]
    side = int(hashlib.sha1(str(video_path).encode()).hexdigest(), 16) % 2          # 0: fit on the first half, 1: on the second
    cut = float(np.median(el))
    fit = (el <= cut) if side == 0 else (el > cut)
    out.update(ho_side=side, ho_n_fit=int(fit.sum()), ho_n_test=int((~fit).sum()))
    if fit.sum() < 3 or (~fit).sum() < 3:
        out["ho_status"] = "too_few_fixes"
        return out
    sub = dict(gps, **{k: gps[k][fit] for k in ("elapsed_s", "easting", "northing", "accuracy_m")})
    region, fallbacks = region_candidates(Path(rel), video_path, a["extracts"])
    tmp = tempfile.mkdtemp(prefix="holdout_", dir=a["scratch"])
    try:
        rot, trans, scale, matches, line, snapped, region_used, _ = align_trajectory_to_roads(
            np.asarray(npz["slam_poses"])[:, :3, :3], np.asarray(npz["slam_poses"])[:, :3, 3], npz["frame_ids"], float(npz["extraction_fps"]), sub, tmp,
            str(region), fallback_region_pbf_path=[str(p) for p in fallbacks or []] or None)
    except Exception as e:                                                          # fusion's expected precondition failures
        out["ho_status"] = "fusion_failed:" + str(e)[:60].replace(",", ";")
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if line is None:
        out["ho_status"] = "no_route_match"
        return out
    out["ho_status"] = "ok"
    te = ~fit
    tg, gxy = el[te], np.column_stack([gps["easting"][te], gps["northing"][te]])
    ok = (tg >= t_key[0]) & (tg <= t_key[-1])
    if ok.sum() < 3:
        out["ho_status"] = "test_fixes_outside_poses"
        return out
    for tag, xyz in (("ho", trans), ("in", full_fused_xyz)):
        line_t = shapely.LineString(path_xy(t_key, xyz))
        out[f"{tag}_cross_abs_m"] = float(shapely.distance(shapely.points(gxy[ok]), line_t).mean())
    pe = np.column_stack([np.interp(tg[ok], t_key, trans[:, 0]), np.interp(tg[ok], t_key, trans[:, 2])])
    out["ho_gps_err_m"] = float(np.hypot(*(pe - gxy[ok]).T).mean())
    tv, vv = doppler_speed(csv_path)
    out["ho_speed_ratio"], _ = speed_ratio(t_key, trans, tv, vv, mask=(tv > cut) if side == 0 else (tv <= cut))
    len_ho = np.hypot(*np.diff(trans[:, [0, 2]], axis=0).T).sum()
    len_full = np.hypot(*np.diff(full_fused_xyz[:, [0, 2]], axis=0).T).sum()
    out["ho_scale_ratio"] = float(len_ho / len_full) if len_full > 0 else None
    return out


def process_clip(row):
    a = _A
    rel = rel_clip(row["clip_id"], a["dataset_root"])
    r = dict(clip_id=row["clip_id"], country=rel.split("/")[0])
    session_rel, _, inner, csv_path = clip_files(row["clip_id"], a["dataset_root"])
    try:
        npz = load_result(a["traj_root"], session_rel, inner)
        if npz is None or ("fused_poses" not in npz and "metric_poses" not in npz):
            return r, "no_result"
        gps = load_gps_fixes(csv_path)
        tg, vg = doppler_speed(csv_path)
    except Exception:
        return r, "no_gps_or_bad_result"
    fid = np.asarray(npz["frame_ids"], float)
    t = (fid - 1.0) / float(npz["extraction_fps"])
    keep = np.concatenate([[True], np.diff(t) > 1e-6])
    t_key = t[keep]
    fused = np.asarray(npz["fused_poses"])[keep][:, :3, 3] if "fused_poses" in npz else None
    r.update(duration_s=float(t_key[-1] - t_key[0]), n_gps=len(gps["elapsed_s"]), gps_speed_mean_mps=float(np.nanmean(vg)))
    if fused is not None:
        r["speed_ratio_fused"], r["n_moving"] = speed_ratio(t_key, fused, tg, vg)
    if "metric_poses" in npz:
        r["speed_ratio_metric"], _ = speed_ratio(t_key, np.asarray(npz["metric_poses"])[keep][:, :3, 3], tg, vg)
    if a["holdout"] and fused is not None:
        try:
            r.update(holdout(npz, gps, t_key, fused, csv_path, rel_to_out(rel), Path(row["clip_id"]), a))
        except Exception:
            r["ho_status"] = "error:" + traceback.format_exc().splitlines()[-1][:80].replace(",", ";")
    return r, "ok"


def rel_to_out(rel):
    """region_candidates takes the clip's directory relative to the dataset root (Country/.../<time>/FRONT_FOLDER/<stem>)."""
    return str(Path(rel).with_suffix(""))


def q(x):
    x = np.array([v for v in x if v is not None and v == v], float)
    if not len(x):
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), p10=float(np.percentile(x, 10)), p50=float(np.percentile(x, 50)),
                p90=float(np.percentile(x, 90)), p95=float(np.percentile(x, 95)))


def summarize(rows):
    s = {"n_clips": len(rows)}
    for k in ("speed_ratio_fused", "speed_ratio_metric", "ho_speed_ratio", "ho_scale_ratio"):
        v = [r.get(k) for r in rows]
        s[k] = q(v)
        a = np.array([x for x in v if x is not None], float)
        if len(a):                                      # relative scale error |ratio - 1| and the share within 10 / 20 %
            e = np.abs(a - 1.0)
            s[k + "_abs_err"] = dict(p50=float(np.median(e)), p90=float(np.percentile(e, 90)),
                                     within_10pct=float((e < 0.1).mean()), within_20pct=float((e < 0.2).mean()))
    for k in ("ho_cross_abs_m", "in_cross_abs_m", "ho_gps_err_m"):
        s[k] = q([r.get(k) for r in rows])
    s["ho_status"] = dict(collections.Counter(r.get("ho_status") for r in rows if r.get("ho_status")))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=f"{TRAJ_ROOT}/manifest.jsonl")
    ap.add_argument("--decisions", default=DECISIONS)
    ap.add_argument("--dataset-root", default=DATASET_ROOT)
    ap.add_argument("--traj-root", default=TRAJ_ROOT)
    ap.add_argument("--extracts", default=f"{TRAJ_ROOT}/_osm_extracts")
    ap.add_argument("--scratch", default=None, help="folder for the temporary OSM network crops (default: the system temp dir)")
    ap.add_argument("--pose-source", default="fused", choices=["fused", "metric"],
                    help="metric: the clips whose scale comes from predicted depth (speed_ratio_metric only; those with a GPS csv)")
    ap.add_argument("--holdout", action="store_true", help="also re-run the fusion on half of the fixes")
    ap.add_argument("--limit-clips", type=int, help="first N clips in seeded hash order")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dup = {r["chunk_dir"]: bool(r["dup_of"]) for r in csv.DictReader(open(a.decisions))}
    rows = [json.loads(l) for l in open(a.manifest)]
    rows = [r for r in rows if r.get("pose_source") == a.pose_source and not dup.get(str(Path(r["clip_id"]).parents[1]), False)]
    rows.sort(key=lambda r: hashlib.sha1(r["clip_id"].encode()).hexdigest())
    if a.limit_clips:
        rows = rows[:a.limit_clips]
    print(f"{len(rows)} clips", flush=True)

    _A.update(dataset_root=a.dataset_root, traj_root=a.traj_root, extracts=a.extracts, holdout=a.holdout,
              scratch=a.scratch or tempfile.gettempdir())
    res, skipped = [], collections.Counter()
    with mp.Pool(a.workers) as pool, open(out / "clips.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        for i, (r, st) in enumerate(pool.imap_unordered(process_clip, rows, chunksize=2), 1):
            if st != "ok":
                skipped[st] += 1
                continue
            w.writerow(r)
            res.append(r)
            if i % 500 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    s = summarize(res)
    s["skipped"] = dict(skipped)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
