"""Export the finished ego trajectories in the release format.

Input: the working data of the earlier stages -- the stage-1 run log (`_pipeline/ego_runs.jsonl`), the QC table, the
depth-scale records, and the working `result.npz` of every recording inside the session zips of --traj_root.

Output under --release_root:
  recordings.jsonl       one row per recording (see docs/schema.md)
  <session>.zip          per placed or depth-scaled recording `<HH-MM-SS>.npz` with `poses` (4x4, metric), `slam_poses`
                         (up-to-scale visual odometry), `frame_ids`, `extraction_fps` and, for placed recordings, the
                         map-matched route (`route_wkt`, `snapped`) and the UTM zone (`utm_epsg`) of the poses
  release_config.json    thresholds and counts that produced the export

The status of a recording follows the processing steps of the paper:
  placed   the GPS scale and the placement on the OSM road network passed the checks (poses = GPS/OSM-fused poses)
  scaled   no usable GPS scale: poses = the visual odometry scaled by the depth-based scale (no position on the map)
  static   the vehicle barely moved
  failed   no usable trajectory (`failure_reason` says why)

Usage:  python3 -m natix_reality.ego.export [--dry_run] [--limit_sessions N]
"""
import argparse
import datetime
import io
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from natix_reality import paths

TRAJ_ROOT = paths.TRAJ_ROOT
DATASET_ROOT = paths.DATASET_ROOT.rstrip("/") + "/"  # clip_ids are DATASET_ROOT + the dataset-relative path
PIPELINE_DIR = paths.PIPELINE_DIR
METRIC_MANIFEST = f"{PIPELINE_DIR}/manifest_metric_scale.jsonl"
INTEGRATION_LOG = f"{PIPELINE_DIR}/integration_log.jsonl"
FUSED_STATUSES = {"ok", "no_route_match"}


def split_clip_id(clip_id):
    rel = clip_id[len(DATASET_ROOT):-len(".mp4")] if clip_id.startswith(DATASET_ROOT) else None
    if rel is None:
        return None, None
    parts = rel.split("/")
    return "/".join(parts[:-3]), "/".join(parts[-3:]) + "/result.npz"


def step_length(poses):
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())


def gps_scales_for_session(args):
    """{clip_id: scale | None} for one session zip."""
    session, clips, traj_root = args
    out = {}
    try:
        z = zipfile.ZipFile(Path(traj_root) / (session + ".zip"))
    except Exception:
        return {cid: None for cid, _ in clips}
    with z:
        names = set(z.namelist())
        for cid, inner in clips:
            scale = None
            try:
                if inner in names:
                    d = np.load(io.BytesIO(z.read(inner)))
                    if "fused_poses" in d.files:
                        _, first = np.unique(d["frame_ids"], return_index=True)  # drop duplicate ids
                        first = np.sort(first)
                        slam_len, fused_len = step_length(d["slam_poses"][first]), step_length(d["fused_poses"][first])
                        if slam_len > 0:
                            scale = fused_len / slam_len
            except Exception:
                scale = None
            out[cid] = scale
    return out


def latest_by_clip(path):
    latest = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                latest[r["clip_id"]] = r
    return latest


def load_qc(path):
    """{clip_id: qc dict} from clip_qc.py's CSV (clip column = path relative to the dataset root)."""
    import csv
    import math

    def val(k, v):
        if v in ("", None):
            return None
        if k in ("slam_ok", "scale_ok"):
            return v == "True"
        if k == "n_keyframes":
            return int(float(v))
        if k in ("slam_valid_until_s", "gps_extent_m", "fused_over_gps_len", "fused_max_window_mps", "slam_max_step_ratio"):
            f = float(v)
            return None if math.isnan(f) else f
        return v

    keys = ("route", "slam_ok", "slam_reason", "n_keyframes", "slam_valid_until_s", "scale_ok", "scale_reason",
            "gps_extent_m", "fused_over_gps_len", "fused_max_window_mps", "slam_max_step_ratio")
    qc = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            qc[DATASET_ROOT + row["clip"]] = {k: val(k, row.get(k)) for k in keys}
    return qc


def integration_status(log_path):
    """{clip_id: {"state": "mismatch"} | {"state": "integrated", "transferred": {...} | None}} from
    integrate_metric_scale.py's append-only log; the LATEST record per clip wins (so a clip that
    mismatched in an early run but was integrated later is not stuck as mismatch).
    "mismatch" = the rerun used for the scale did not reproduce the stored poses and the
    trajectories were too different to transfer the scale (see integrate_metric_scale.py)."""
    status = {}
    if log_path and Path(log_path).exists():
        for line in open(log_path):
            r = json.loads(line)
            cid = lambda inner: f"{DATASET_ROOT}{r['session']}/{inner[:-len('/result.npz')]}.mp4"
            for inner, why in r.get("skipped", {}).items():
                if why == "mismatch":
                    status[cid(inner)] = {"state": "mismatch"}
            for inner in r.get("updated_inner", []):
                status[cid(inner)] = {"state": "integrated", "transferred": r.get("transferred", {}).get(inner)}
    return status


SCALE_CHECK_LOW, SCALE_CHECK_HIGH = 0.8, 1.25  # clip_qc.py's fused/GPS path-length band (see adjudicate())
AGREE = (0.8, 1.25)        # depth/GPS scale ratio counted as agreement (depth scale is only ~+-10%)
CLEAR = (1 / 1.5, 1.5)     # outside this: the two estimates clearly contradict each other
CONFIDENT_MIN_FRAMES, CONFIDENT_MAX_REL_IQR = 5, 0.25  # a depth scale weaker than this cannot contradict


def scale_check(gps, m, state):
    """Cross-check of a GPS-fused scale (clip_qc route needs_scale_check) against the depth-based one.
    m = that clip's estimate_metric_scale manifest record, state = its integration status.
    verdict: confirmed (ratio in AGREE) | ambiguous | contradicted (ratio outside CLEAR) |
             unavailable (no/failed/mismatched depth scale, or fewer than CONFIDENT_MIN_FRAMES frames).
    confidence: "high" when the per-frame depth estimates are consistent (scale_rel_iqr <=
    CONFIDENT_MAX_REL_IQR): the verdict is judged on the median ratio. "low" (noisy estimates): a clip can
    only be contradicted if the WHOLE interquartile range of its per-frame scales lies outside CLEAR on one
    side; "confirmed" needs the median in AGREE; anything else is ambiguous. So noisy depth can no longer
    block a verdict, but it cannot condemn a clip on a single unlucky median either."""
    out = {"depth_scale": None, "ratio": None, "verdict": "unavailable", "confidence": None,
           "n_frames_used": None, "scale_rel_iqr": None}
    if gps is None or m is None or not m.get("ok") or (state or {}).get("state") == "mismatch":
        return out
    tr = (state or {}).get("transferred") or {}
    depth, p25, p75 = tr.get("scale", m["scale"]), tr.get("scale_p25", m["scale_p25"]), tr.get("scale_p75", m["scale_p75"])
    out.update(depth_scale=depth, ratio=depth / gps, n_frames_used=m["n_frames_used"], scale_rel_iqr=m["scale_rel_iqr"])
    if m["n_frames_used"] < CONFIDENT_MIN_FRAMES:
        return out
    r = out["ratio"]
    if m["scale_rel_iqr"] <= CONFIDENT_MAX_REL_IQR:
        out["confidence"] = "high"
        out["verdict"] = "confirmed" if AGREE[0] <= r <= AGREE[1] else "contradicted" if not (CLEAR[0] <= r <= CLEAR[1]) else "ambiguous"
    else:
        out["confidence"] = "low"
        lo, hi = p25 / gps, p75 / gps
        out["verdict"] = ("contradicted" if hi < CLEAR[0] or lo > CLEAR[1] else
                          "confirmed" if AGREE[0] <= r <= AGREE[1] else "ambiguous")
    return out


def adjudicate(chk, q):
    """A contradicted cross-check on a clip that was only flagged for its map-matching error already passed the
    length-ratio checks: the fused path is 0.8-1.25x the raw GPS track length, an estimate that does not
    depend on depth. GPS fit and GPS track length agree against the depth scale (2 vs 1): keep the GPS scale.
    Returns the adjudication tag or None."""
    ratio = q.get("fused_over_gps_len")
    if (chk["verdict"] == "contradicted" and q.get("scale_reason") == "map_match_error_high"
            and ratio is not None and SCALE_CHECK_LOW <= ratio <= SCALE_CHECK_HIGH):
        return "gps_length_supports_fused"
    return None


def pose_source(r):
    """The one field downstream should branch on: which poses of this clip's result.npz to use.
        fused   fused_poses   (clip_qc route use_fused: GPS/road-fused, metric; also route
                              needs_scale_check unless the depth scale clearly contradicts it)
        metric  metric_poses  (route needs_metric_scale and a depth-based scale exists)
        static  the vehicle barely moved (clip_qc route static: < 4 keyframes and a raw GPS extent
                < 30 m); poses are ~stationary, there is no meaningful trajectory or scale
        none    no usable poses (SLAM failed, no scale could be obtained, or a needs_scale_check
                clip whose GPS scale is clearly contradicted by the depth scale -- we cannot tell
                which of the two is wrong, so neither is trusted)
    plus a short reason (the clip_qc reason, or why no scale)."""
    q, m = r["qc"], r["metric_scale"]
    if q["route"] == "use_fused":
        return "fused", "gps_fusion"
    if q["route"] == "static":
        return "static", "stationary"
    if q["route"] == "needs_scale_check":
        v = (r.get("scale_check") or {}).get("verdict")
        if v == "contradicted":
            if (r.get("scale_check") or {}).get("adjudication") == "gps_length_supports_fused":
                return "fused", "gps_length_supports_fused"
            return "none", "scale_contradicted"
        return "fused", {"confirmed": "gps_confirmed_by_depth", "ambiguous": "gps_ambiguous_vs_depth"}.get(v, "gps_unchecked")
    if q["route"] == "needs_metric_scale":
        if m.get("source") == "metric_depth":
            return "metric", q.get("scale_reason") or "needs_metric_scale"
        return "none", m.get("reason") or m.get("status") or "no_scale"
    return "none", q.get("slam_reason") or q["route"]


def metric_depth_entry(r):
    if r.get("ok"):
        return {"source": "metric_depth", "scale": r["scale"], "scale_p25": r["scale_p25"],
                "scale_p75": r["scale_p75"], "scale_rel_iqr": r["scale_rel_iqr"],
                "n_frames_used": r["n_frames_used"], "model": "depth-anything/DA3METRIC-LARGE"}
    err = (r.get("error") or "").strip().splitlines()
    text = err[-1][:200] if err else ""
    reason = ("no_calibration" if "no_calibration" in text else
              "too_few_usable_frames" if "usable frames" in text else "estimation_failed")
    return {"source": None, "scale": None, "status": "failed", "reason": reason, "error": text}


def metric_scale_entry(qc_row, gps, metric_rec, integ_state, mismatched):
    """The `metric_scale` entry of one clip, plus its cross-check (None unless the QC route is needs_scale_check).
    qc_row: the clip's clip_qc row (or None), gps: its GPS-fused scale (or None), metric_rec: its
    estimate_metric_scale record (or None), integ_state: its integration status, mismatched: the depth rerun
    did not reproduce the stored poses."""
    route = (qc_row or {}).get("route")
    chk = None
    if route == "needs_scale_check":
        chk = scale_check(gps, metric_rec, integ_state)
        adj = adjudicate(chk, qc_row or {})
        if adj:
            chk["adjudication"] = adj
        entry = ({"source": "gps_fusion", "scale": gps} if gps is not None else {"source": None, "scale": None})
        if chk["verdict"] == "contradicted" and not adj:
            entry = {"source": None, "scale": None, "status": "scale_contradicted", "reason": "scale_contradicted",
                     "gps_fusion_scale": gps, "depth_scale": chk["depth_scale"]}
    elif mismatched:
        entry = {"source": None, "scale": None, "status": "failed", "reason": "rerun_poses_mismatch",
                 "error": "rerun_poses_mismatch: SLAM rerun for the depth-based scale did not reproduce the stored poses"}
        if gps is not None:
            entry.update(source="gps_fusion", scale=gps, status=None, error=None)
            entry = {k: v for k, v in entry.items() if v is not None or k in ("source", "scale")}
    elif metric_rec is not None:
        # a clip deliberately routed through estimate_metric_scale.py: its metric-depth scale wins; the GPS-fit
        # scale (only exists for clips that still have fused_poses, e.g. no_route_match) is kept next to it
        entry = metric_depth_entry(metric_rec)
        tr = (integ_state or {}).get("transferred")
        if tr and entry["source"] == "metric_depth":
            # the scale was computed on a SLAM rerun whose gauge differed from the stored run: use the value
            # transferred to the stored poses (what is in result.npz)
            entry.update(scale=tr["scale"], scale_p25=tr["scale_p25"], scale_p75=tr["scale_p75"],
                         scale_transferred=True, transfer_residual=tr["resid_max_over_pathlen"])
        if gps is not None:
            entry["gps_fusion_scale"] = gps
    elif gps is not None:
        entry = {"source": "gps_fusion", "scale": gps}
    else:
        # no GPS-fused scale and never sent to the depth step (e.g. SLAM failed): say so explicitly
        entry = {"source": None, "scale": None, "status": "not_attempted", "reason": route or "no_scale_available"}
    return entry, chk


def update_row(r, qc_row, qc_version, gps, metric_rec, integ_state, mismatched):
    """Set qc, metric_scale, scale_check and pose_source of one manifest row in place. Returns the row's
    metric_scale category for the summary."""
    r.pop("scale_check", None)  # recomputed for needs_scale_check rows; never keep a stale one
    entry, chk = metric_scale_entry(qc_row, gps, metric_rec, integ_state, mismatched)
    if chk is not None:
        r["scale_check"] = chk
    if qc_row is not None:
        r["qc"] = dict(qc_row, version=qc_version)
        if qc_row["route"] == "needs_metric_scale" and entry["source"] == "gps_fusion":
            entry = {"source": None, "scale": None, "status": "gps_scale_rejected_by_qc",
                     "reason": "gps_scale_rejected_by_qc", "gps_fusion_scale": entry["scale"]}
    r["metric_scale"] = entry
    if "qc" in r:
        r["pose_source"], r["pose_source_reason"] = pose_source(r)
    return entry["source"] or ("not_attempted" if entry.get("status") == "not_attempted" else
                               "failed" if entry.get("status") else "none")


def compute_gps_scales(rows, traj_root, workers, limit_sessions):
    """GPS-fused scale per clip_id (fused/slam step-length ratio), read from the session zips."""
    by_session = defaultdict(list)
    for r in rows:
        status = (r.get("gps_fusion") or {}).get("status")
        if r.get("ok") and status in FUSED_STATUSES:
            session, inner = split_clip_id(r["clip_id"])
            if session:
                by_session[session].append((r["clip_id"], inner))
    sessions = sorted(by_session)[:limit_sessions]
    print(f"{len(rows)} rows; computing GPS scale for {sum(len(by_session[s]) for s in sessions)} clips "
          f"in {len(sessions)} session zips...", flush=True)
    gps_scale = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, res in enumerate(pool.map(gps_scales_for_session,
                                         [(s, by_session[s], traj_root) for s in sessions], chunksize=8), 1):
            gps_scale.update(res)
            if i % 2000 == 0:
                print(f"  {i}/{len(sessions)} sessions", flush=True)
    return gps_scale



STATUS_OF_SOURCE = {"fused": "placed", "metric": "scaled", "static": "static", "none": "failed"}


def recording_path(clip_id):
    """Recording path relative to the dataset root."""
    return clip_id[len(DATASET_ROOT):] if clip_id.startswith(DATASET_ROOT) else clip_id


def release_row(r):
    """The release row of one recording from its internal row (stage-1 record + qc, metric_scale, scale_check,
    pose_source)."""
    source, reason = r.get("pose_source"), r.get("pose_source_reason")
    if source is None:  # no QC row: the run itself did not produce a usable result
        source, reason = "none", "processing_error"
    status = STATUS_OF_SOURCE[source]
    q, fusion, chk = r.get("qc") or {}, r.get("gps_fusion") or {}, r.get("scale_check")
    placed = status == "placed"
    scale = (r.get("metric_scale") or {}).get("scale") if status in ("placed", "scaled") else None
    mm_mean = fusion.get("map_match_error_mean_m") if placed else None
    region = fusion.get("region_used") if placed else None
    return {
        "recording": recording_path(r["clip_id"]),
        "status": status,
        "failure_reason": reason if status == "failed" else None,
        "scale": scale,
        "scale_source": {"placed": "gps", "scaled": "depth"}.get(status),
        "n_keyframes": q.get("n_keyframes"),
        "calibrated": r.get("fixed_intrinsics"),
        "osm_region": os.path.basename(region)[:-len(".osm.pbf")] if region else None,
        "map_match_error_m": ({"mean": mm_mean, "max": fusion.get("map_match_error_max_m")} if mm_mean is not None else None),
        "checks": {"gps_length_ratio": q.get("fused_over_gps_len"), "max_speed_mps": q.get("fused_max_window_mps"),
                   "depth_gps_ratio": chk["ratio"] if chk else None, "depth_check": chk["verdict"] if chk else None},
    }


def release_npz_fields(work, status, utm_epsg):
    """Arrays of the release npz from a loaded working result.npz (None if the recording has no trajectory)."""
    if status == "placed":
        poses = work["fused_poses"]
    elif status == "scaled":
        poses = work["metric_poses"]
    else:
        return None
    out = {"frame_ids": work["frame_ids"], "extraction_fps": work["extraction_fps"],
           "poses": poses, "slam_poses": work["slam_poses"]}
    if status == "placed":
        if "matched_route_wkt" in work.files:
            out["route_wkt"] = work["matched_route_wkt"]
        if "snapped" in work.files:
            out["snapped"] = work["snapped"]
        if utm_epsg is not None:
            out["utm_epsg"] = np.asarray(utm_epsg)
    return out


def utm_epsg_of(clip_id):
    """EPSG code of the UTM zone the poses of a placed recording are in (from the GPS log next to the video)."""
    from natix_reality.ego.gps_osm.gps import load_gps_fixes
    return load_gps_fixes(str(Path(clip_id).with_suffix(".csv")))["utm_crs"].to_epsg()


def export_session(args):
    """Writes the release zip of one session. -> {clip_id: error text} for recordings whose trajectory could not be exported."""
    session, items, traj_root, release_root = args  # items: [(clip_id, inner, status)]
    errors = {}
    members = {}
    try:
        zf = zipfile.ZipFile(Path(traj_root) / (session + ".zip"))
    except Exception as e:
        return {cid: f"no working zip: {e}" for cid, _, _ in items}
    with zf:
        for cid, inner, status in items:
            try:
                work = np.load(io.BytesIO(zf.read(inner)))
                fields = release_npz_fields(work, status, utm_epsg_of(cid) if status == "placed" else None)
                buf = io.BytesIO()
                np.savez_compressed(buf, **fields)
                members[inner.split("/")[0] + ".npz"] = buf.getvalue()
            except Exception as e:
                errors[cid] = f"{type(e).__name__}: {e}"
    if members:
        out = Path(release_root) / (session + ".zip")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + f".tmp-{os.getpid()}")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zo:
            for name in sorted(members):
                zo.writestr(name, members[name])
        os.replace(tmp, out)
    return errors


def write_jsonl(rows, path):
    tmp = Path(str(path) + f".tmp-{os.getpid()}")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=paths.runs_manifest(TRAJ_ROOT), help="stage-1 run log")
    ap.add_argument("--traj_root", default=TRAJ_ROOT, help="working output of the earlier stages (session zips)")
    ap.add_argument("--release_root", default=paths.RELEASE_ROOT)
    ap.add_argument("--metric_manifest", default=METRIC_MANIFEST)
    ap.add_argument("--integration_log", default=INTEGRATION_LOG,
                    help="log of integrate_depth_scale; recordings it skipped as 'mismatch' get no depth scale")
    ap.add_argument("--qc_csv", default=f"{PIPELINE_DIR}/clip_qc.csv", help="output of natix_reality.ego.quality")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit_sessions", type=int, default=None, help="testing: export only the first N sessions")
    ap.add_argument("--dry_run", action="store_true", help="print the summary; write nothing")
    args = ap.parse_args()

    rows = latest_by_clip(args.runs)
    rows = list(rows.values())
    metric = latest_by_clip(args.metric_manifest)
    qc = load_qc(args.qc_csv)
    qc_cfg = {}
    if Path(str(args.qc_csv) + ".config.json").exists():
        qc_cfg = json.load(open(str(args.qc_csv) + ".config.json"))
    integ = integration_status(args.integration_log)
    mismatched = {c for c, v in integ.items() if v["state"] == "mismatch"}
    gps_scale = compute_gps_scales(rows, args.traj_root, args.workers, args.limit_sessions)

    sources = Counter(
        update_row(r, qc.get(r["clip_id"]), qc_cfg.get("qc_version"), gps_scale.get(r["clip_id"]),
                   metric.get(r["clip_id"]), integ.get(r["clip_id"]), r["clip_id"] in mismatched)
        for r in rows)
    print("scale sources:", dict(sources))
    out_rows = [release_row(r) for r in rows]
    status_of = {r["clip_id"]: o["status"] for r, o in zip(rows, out_rows)}
    print("status counts:", dict(Counter(o["status"] for o in out_rows)))
    if args.dry_run:
        return

    by_session = defaultdict(list)
    for r in rows:
        if status_of[r["clip_id"]] in ("placed", "scaled"):
            session, inner = split_clip_id(r["clip_id"])
            if session:
                by_session[session].append((r["clip_id"], inner, status_of[r["clip_id"]]))
    sessions = sorted(by_session)[:args.limit_sessions]
    errors = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for res in pool.map(export_session, [(s, by_session[s], args.traj_root, args.release_root) for s in sessions], chunksize=4):
            errors.update(res)
    for o, r in zip(out_rows, rows):
        if r["clip_id"] in errors:
            o["status"], o["failure_reason"], o["scale"], o["scale_source"] = "failed", "export_error", None, None
            print(f"export error for {o['recording']}: {errors[r['clip_id']]}", file=sys.stderr)
    root = Path(args.release_root)
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(sorted(out_rows, key=lambda o: o["recording"]), root / "recordings.jsonl")
    cfg = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), recordings=len(out_rows),
               status_counts=dict(Counter(o["status"] for o in out_rows)), qc=qc_cfg,
               depth_scale=dict(model="depth-anything/DA3METRIC-LARGE", agree_band=AGREE, contradicted_outside=CLEAR,
                                confident_if=dict(min_frames=CONFIDENT_MIN_FRAMES, max_rel_iqr=CONFIDENT_MAX_REL_IQR)))
    with open(root / "release_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"wrote {root}/recordings.jsonl ({len(out_rows)} recordings), {len(sessions)} session zips")


if __name__ == "__main__":
    main()
