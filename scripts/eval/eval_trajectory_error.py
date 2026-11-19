#!/usr/bin/env python3
"""How accurate are the estimated (fused) trajectories? Error against the map-matched route and against the GPS fixes.

Population: every row of the sample manifest (one 5 s training sample) of every clip with `pose_source == "fused"` in
trajectories/manifest.jsonl, WITHOUT the duplicates: a clip (chunk directory) whose `dup_of` is set in traj_decisions.csv
is another recording of the same drive and is dropped (its original stays). Clips missing from the decisions file are kept
and counted.

Per sample, over exactly its window [start_s, start_s + horizon] on the video's clock (as make_osm_maps.py):

  route_*  distance of the predicted position to the matched OSM route (matched_route_wkt of the fusion), at 10 Hz:
           route_dist_{mean,rmse,max}_m = perpendicular distance to the route polyline (always defined where a route exists);
           mm_{mean,rmse,max}_m         = distance to the map-matched POINT of the same instant (`snapped` arclength, as the
                                          OSM images and the consistency gate use it); includes the along-route offset;
                                          only where the route is monotonic in time (cp.route_ok).
  gps_pathdist_mean_m: mean distance of those fixes to the predicted PATH of the whole clip (no time matching).
  gps_along_* / gps_cross_*: the same error split along / across the predicted heading (signed mean = bias, abs mean =
           size), only for fixes while moving (> 1 m/s); gps_lag_s = median along / speed, the clock offset that would explain it.
  gps_*    distance of the predicted position at each raw GPS fix inside the window to that fix: n_gps, gps_err_{mean,
           median,rmse,max}_m, gps_acc_median_m (the fixes' reported horizontal accuracy, for reference).
           NOTE: the fused trajectory was FITTED to those fixes (scale, rigid placement, ICP), so this is a consistency
           figure, not an independent one; the route is the same. Both include the GPS fixes' own noise (~3-10 m) and,
           in a few percent of clips, a GPS-vs-video clock offset of several seconds (memory/qc-validation.md).

Samples whose window is not covered by the poses (`outside_pose_range`) are counted and skipped, like in make_osm_maps.py.

Output (--out, a folder): samples.csv (one row per evaluated sample), summary.json (counts, mean / percentiles overall, per
country, per map-match-error bucket) and summary.md (the same as a readable table). No map data is needed.

  python scripts/eval/eval_trajectory_error.py --out <dir> [--limit-clips 200] [--workers 64]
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
import pyarrow.parquet as pq
import shapely

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "osm_maps"))

from make_osm_maps import ClipPath, clip_files, clip_utm_crs, load_result, rel_clip  # noqa: E402
from vggt_slam.gps import load_gps_fixes  # noqa: E402
from vggt_slam.paths import DATASET_ROOT, SAMPLE_MANIFEST, TRAJ_ROOT  # noqa: E402

DECISIONS = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix/anchors/traj_decisions.csv"
TICKS_PER_S = 10
FIELDS = ["sample_id", "clip_id", "country", "t0_s", "dur_s", "path_length_m", "mean_speed_kmh", "map_match_error_mean_m",
          "route_dist_mean_m", "route_dist_rmse_m", "route_dist_max_m", "mm_mean_m", "mm_rmse_m", "mm_max_m",
          "n_gps", "gps_err_mean_m", "gps_err_median_m", "gps_err_rmse_m", "gps_err_max_m", "gps_pathdist_mean_m", "n_gps_split", "gps_along_mean_m",
          "gps_along_abs_mean_m", "gps_cross_mean_m", "gps_cross_abs_mean_m", "gps_lag_s", "gps_acc_median_m"]
_A = {}


def _stats(prefix, d, with_median=False):
    d = np.asarray(d, float)
    out = {f"{prefix}_mean_m": d.mean(), f"{prefix}_rmse_m": float(np.sqrt((d ** 2).mean())), f"{prefix}_max_m": d.max()}
    if with_median:
        out[f"{prefix}_median_m"] = float(np.median(d))
    return out


def process_clip(args):
    """-> (rows, Counter of skip reasons) for one manifest row and its sample-manifest rows."""
    row, samples = args
    a = _A
    skipped, rows = collections.Counter(), []
    session_rel, _, inner, csv_path = clip_files(row["clip_id"], a["dataset_root"])
    npz = load_result(a["traj_root"], session_rel, inner)
    if npz is None or "fused_poses" not in npz:
        skipped["no_result"] += len(samples)
        return rows, skipped
    try:
        cp = ClipPath(npz, clip_utm_crs(npz, csv_path))
    except Exception:
        skipped["no_gps_or_bad_result"] += len(samples)
        return rows, skipped
    try:
        gps = load_gps_fixes(csv_path)
        gt, gxy, gacc = gps["elapsed_s"], np.column_stack([gps["easting"], gps["northing"]]), gps["accuracy_m"]
    except Exception:
        gt = gxy = gacc = None
    country = rel_clip(row["clip_id"], a["dataset_root"]).split("/")[0]
    mme = (row.get("gps_fusion") or {}).get("map_match_error_mean_m")
    for smp in samples:
        t0 = float(smp["start_s"])
        hz = min(a["horizon"], smp.get("chunk_s", a["horizon"]))
        if t0 < cp.t0_clip - 1e-6 or t0 + hz > cp.t1_clip + 1e-6:
            skipped["outside_pose_range"] += 1
            continue
        tau = t0 + np.linspace(0.0, hz, int(round(hz * TICKS_PER_S)) + 1)
        pred = cp.predicted(tau)
        r = dict(sample_id=smp["sample_id"], clip_id=row["clip_id"], country=country, t0_s=round(t0, 2), dur_s=round(hz, 2),
                 path_length_m=float(np.hypot(*np.diff(pred, axis=0).T).sum()), map_match_error_mean_m=mme)
        r["mean_speed_kmh"] = r["path_length_m"] / hz * 3.6 if hz > 0 else None
        if cp.route is not None and not cp.route.is_empty:
            d = shapely.distance(shapely.points(pred), cp.route)
            r.update(_stats("route_dist", d))
            if cp.route_ok:
                r.update(_stats("mm", np.hypot(*(pred - cp.map_matched(tau)).T)))
        else:
            skipped["no_route"] += 1
        if gt is not None:
            m = (gt >= t0 - 1e-6) & (gt <= t0 + hz + 1e-6) & (gt >= cp.t0_clip) & (gt <= cp.t1_clip)
            r["n_gps"] = int(m.sum())
            if m.any():
                e = np.hypot(*(np.column_stack([cp.fE(gt[m]), cp.fN(gt[m])]) - gxy[m]).T)
                r.update(_stats("gps_err", e, with_median=True))
                # split of the error vector (fix - predicted) along / across the predicted heading at the fix time (+-0.5 s);
                # along > 0: the fix is AHEAD of the prediction. Only where moving (> 1 m/s). lag = along / speed: the clock
                # offset that would explain the along-track part (> 0: GPS leads the video).
                ta, tb = np.maximum(gt[m] - 0.5, cp.t0_clip), np.minimum(gt[m] + 0.5, cp.t1_clip)
                dv = cp.predicted(tb) - cp.predicted(ta)
                dist = np.hypot(*dv.T)
                spd = dist / np.maximum(tb - ta, 1e-6)
                mv = spd > 1.0
                r["n_gps_split"] = int(mv.sum())
                if mv.any():
                    tg = dv[mv] / dist[mv, None]
                    ev = gxy[m][mv] - np.column_stack([cp.fE(gt[m][mv]), cp.fN(gt[m][mv])])
                    al = (ev * tg).sum(1)
                    cr = ev[:, 0] * -tg[:, 1] + ev[:, 1] * tg[:, 0]
                    r.update(gps_along_mean_m=float(al.mean()), gps_along_abs_mean_m=float(np.abs(al).mean()),
                             gps_cross_mean_m=float(cr.mean()), gps_cross_abs_mean_m=float(np.abs(cr).mean()),
                             gps_lag_s=float(np.median(al / spd[mv])))
                tt = np.linspace(cp.t0_clip, cp.t1_clip, max(2, int((cp.t1_clip - cp.t0_clip) * TICKS_PER_S) + 1))
                line = shapely.LineString(cp.predicted(tt))      # whole clip: insensitive to a clock offset of the fixes
                r["gps_pathdist_mean_m"] = float(shapely.distance(shapely.points(gxy[m]), line).mean())
                r["gps_acc_median_m"] = float(np.median(gacc[m]))
            else:
                skipped["no_gps_in_window"] += 1
        else:
            r["n_gps"] = 0
            skipped["no_gps_csv"] += 1
        rows.append(r)
    return rows, skipped


def summarize(rows):
    def q(x):
        x = np.array([v for v in x if v is not None and v != ""], float)
        if not len(x):
            return None
        return dict(n=int(len(x)), mean=float(x.mean()), p50=float(np.percentile(x, 50)), p75=float(np.percentile(x, 75)),
                    p90=float(np.percentile(x, 90)), p95=float(np.percentile(x, 95)), p99=float(np.percentile(x, 99)))
    keys = ["route_dist_mean_m", "route_dist_max_m", "mm_mean_m", "mm_max_m", "gps_err_mean_m", "gps_err_median_m",
            "gps_err_max_m", "gps_pathdist_mean_m", "gps_along_mean_m",
            "gps_along_abs_mean_m", "gps_cross_mean_m", "gps_cross_abs_mean_m", "gps_lag_s"]
    out = {"n_samples": len(rows), "overall": {k: q([r.get(k) for r in rows]) for k in keys}, "by_country": {}, "by_mme": {}}
    for c in sorted({r["country"] for r in rows}):
        sub = [r for r in rows if r["country"] == c]
        out["by_country"][c] = dict(n=len(sub), **{k: q([r.get(k) for r in sub]) for k in ("mm_mean_m", "gps_err_mean_m")})
    edges = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)]
    for lo, hi in edges:
        sub = [r for r in rows if r.get("map_match_error_mean_m") is not None and lo <= r["map_match_error_mean_m"] < hi]
        out["by_mme"][f"{lo}-{hi if hi < 1e9 else 'inf'} m"] = dict(
            n=len(sub), **{k: q([r.get(k) for r in sub]) for k in ("mm_mean_m", "gps_err_mean_m")})
    return out


def write_md(s, path, counts):
    L = ["# Trajectory error of the fused poses", "", f"Samples evaluated: **{s['n_samples']}**", "",
         "Counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()), "",
         "## Overall (metres, over samples)", "", "| metric | n | mean | p50 | p75 | p90 | p95 | p99 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in s["overall"].items():
        if v:
            L.append(f"| {k} | {v['n']} | " + " | ".join(f"{v[x]:.2f}" for x in ("mean", "p50", "p75", "p90", "p95", "p99")) + " |")
    for title, key in (("By country", "by_country"), ("By clip map-match error (manifest)", "by_mme")):
        L += ["", f"## {title}", "", "| group | n | mm_mean p50 | mm_mean p90 | gps_err_mean p50 | gps_err_mean p90 |", "|---|---|---|---|---|---|"]
        for g, v in s[key].items():
            f = lambda m, p: (f"{v[m][p]:.2f}" if v.get(m) else "-")
            L.append(f"| {g} | {v['n']} | {f('mm_mean_m', 'p50')} | {f('mm_mean_m', 'p90')} | {f('gps_err_mean_m', 'p50')} | "
                     f"{f('gps_err_mean_m', 'p90')} |")
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=f"{TRAJ_ROOT}/manifest.jsonl")
    ap.add_argument("--samples", default=SAMPLE_MANIFEST)
    ap.add_argument("--decisions", default=DECISIONS, help="traj_decisions.csv: chunk_dir, dup_of")
    ap.add_argument("--dataset-root", default=DATASET_ROOT)
    ap.add_argument("--traj-root", default=TRAJ_ROOT)
    ap.add_argument("--horizon", type=float, default=5.0)
    ap.add_argument("--countries", nargs="*")
    ap.add_argument("--limit-clips", type=int, help="first N clips in seeded hash order (test run)")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dup = {}
    for r in csv.DictReader(open(a.decisions)):
        dup[r["chunk_dir"]] = bool(r["dup_of"])
    rows = [json.loads(l) for l in open(a.manifest)]
    n_all = len(rows)
    rows = [r for r in rows if r.get("pose_source") == "fused"]
    counts = collections.Counter(manifest_rows=n_all, fused_clips=len(rows))
    keep = []
    for r in rows:
        chunk = str(Path(r["clip_id"]).parents[1])               # <session>/<HH-MM-SS>, as in traj_decisions.csv
        if chunk not in dup:
            counts["clips_not_in_decisions_kept"] += 1
        elif dup[chunk]:
            counts["duplicate_clips_dropped"] += 1
            continue
        keep.append(r)
    rows = keep
    if a.countries:
        pre = tuple(f"{c}/" for c in a.countries)
        rows = [r for r in rows if rel_clip(r["clip_id"], a.dataset_root).startswith(pre)]
    rows.sort(key=lambda r: hashlib.sha1(r["clip_id"].encode()).hexdigest())
    if a.limit_clips:
        rows = rows[:a.limit_clips]
    counts["clips_evaluated"] = len(rows)

    names = pq.read_schema(a.samples).names
    clip_col = "source_video_path" if "source_video_path" in names else "source_clip_path"
    t = pq.read_table(a.samples, columns=["sample_id", clip_col, "start_s"])
    by = collections.defaultdict(list)
    keepset = {rel_clip(r["clip_id"], a.dataset_root) for r in rows}
    for sid, vp, ss in zip(*(t[c].to_pylist() for c in ("sample_id", clip_col, "start_s"))):
        if vp in keepset:
            by[vp].append(dict(sample_id=sid, start_s=ss))
    jobs = [(r, by[rel_clip(r["clip_id"], a.dataset_root)]) for r in rows if by.get(rel_clip(r["clip_id"], a.dataset_root))]
    counts["clips_without_samples"] = len(rows) - len(jobs)
    counts["samples_total"] = sum(len(j[1]) for j in jobs)
    print(dict(counts), flush=True)

    _A.update(dataset_root=a.dataset_root, traj_root=a.traj_root, horizon=a.horizon)
    all_rows, skipped = [], collections.Counter()
    with mp.Pool(a.workers) as pool, open(out / "samples.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        for i, (rs, sk) in enumerate(pool.imap_unordered(process_clip, jobs, chunksize=4), 1):
            w.writerows(rs)
            all_rows += rs
            skipped.update(sk)
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)} clips, {len(all_rows)} samples", flush=True)
    counts.update({f"skipped_{k}": v for k, v in skipped.items()})
    s = summarize(all_rows)
    s["counts"] = dict(counts)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    write_md(s, out / "summary.md", counts)
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
