"""Export the finished ego trajectories in the release format.

Input: the working data of the earlier stages: the run log of the visual odometry (`_pipeline/ego_runs.jsonl`), the QC
table (natix_reality.ego.quality), the depth-scale records (natix_reality.ego.depth_scale, integrate_depth_scale) and
the working `result.npz` of every recording inside the session zips of --traj_root. For each recording the GPS scale
and the depth-based scale are combined into one decision (which poses to release, with which scale), as described by
the functions below.

Output under --traj_root:
  recordings.jsonl       one row per recording (see docs/schema.md)
  <session>.zip          the session zip gets, per placed or depth-scaled recording, the member `<HH-MM-SS>.npz` with
                         `poses` (4x4, metric), `slam_poses` (up-to-scale visual odometry), `frame_ids`,
                         `extraction_fps` and, for placed recordings, the map-matched route (`route_wkt`, `snapped`)
                         and the UTM zone (`utm_epsg`) of the poses; the working members stay
  release_config.json    thresholds and counts that produced the export

The status of a recording follows the processing steps of the paper:
  placed   the GPS scale and the placement on the OSM road network passed the checks (poses = GPS/OSM-fused poses)
  scaled   no usable GPS scale: poses = the visual odometry scaled by the depth-based scale (no position on the map)
  static   the vehicle barely moved
  failed   no usable trajectory (`failure_reason` says why)

Usage:  python3 -m natix_reality.ego.export [--dry_run]
"""
import argparse
import copy
import csv
import dataclasses
import io
import json
import math
import os
import re
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from natix_reality import paths
from natix_reality.config import CHECKS, DEPTH_CHECK, DEPTH_SCALE

TRAJ_ROOT = paths.TRAJ_ROOT
DATASET_ROOT = paths.DATASET_ROOT.rstrip("/") + "/"  # recording id = DATASET_ROOT + path of the video in the dataset
PIPELINE_DIR = paths.PIPELINE_DIR
METRIC_MANIFEST = f"{PIPELINE_DIR}/manifest_metric_scale.jsonl"
INTEGRATION_LOG = f"{PIPELINE_DIR}/integration_log.jsonl"
FUSED_STATUSES = {"ok", "no_route_match"}


def split_recording_id(video_path):
    """Recording id -> (session, path of the recording's result.npz inside the session zip), (None, None) if the id is
    not under the dataset root."""
    rel = video_path[len(DATASET_ROOT):-len(".mp4")] if video_path.startswith(DATASET_ROOT) else None
    if rel is None:
        return None, None
    parts = rel.split("/")
    return "/".join(parts[:-3]), "/".join(parts[-3:]) + "/result.npz"


def step_length(poses):
    """Path length of the camera positions of (N,4,4) poses."""
    return float(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum())


def gps_scales_for_session(args):
    """{recording id: GPS scale | None} for one session zip (GPS scale = fused / visual-odometry path length)."""
    session, recordings, traj_root = args
    out = {}
    try:
        z = zipfile.ZipFile(Path(traj_root) / (session + ".zip"))
    except Exception:
        return {cid: None for cid, _ in recordings}
    with z:
        names = set(z.namelist())
        for cid, inner in recordings:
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


def latest_by_recording(path):
    """{recording id: latest record} of a jsonl log whose records carry `video_path`."""
    latest = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                latest[r["video_path"]] = r
    return latest


def load_qc(path):
    """{recording id: QC dict} from the CSV of natix_reality.ego.quality (column `recording`: path relative to the
    dataset root)."""
    def val(k, v):
        if v in ("", None):
            return None
        if k in ("slam_ok", "scale_ok"):
            return v == "True"
        if k == "n_keyframes":
            return int(float(v))
        if k in ("slam_valid_until_s", "gps_extent_m", "fused_over_gps_len", "fused_max_window_mps",
                 "slam_max_step_ratio"):
            f = float(v)
            return None if math.isnan(f) else f
        return v

    keys = ("route", "slam_ok", "slam_reason", "n_keyframes", "slam_valid_until_s", "scale_ok", "scale_reason",
            "gps_extent_m", "fused_over_gps_len", "fused_max_window_mps", "slam_max_step_ratio")
    qc = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            qc[DATASET_ROOT + row["recording"]] = {k: val(k, row.get(k)) for k in keys}
    return qc


def integration_status(log_path):
    """{recording id: {"state": "mismatch"} | {"state": "integrated", "transferred": {...} | None}} from the append-only
    log of integrate_depth_scale; the latest record per recording wins. "mismatch": the rerun used for the depth scale
    did not reproduce the stored poses and the trajectories were too different to transfer the scale."""
    status = {}
    if log_path and Path(log_path).exists():
        with open(log_path) as f:
            for line in f:
                r = json.loads(line)

                def video_of(inner):
                    return f"{DATASET_ROOT}{r['session']}/{inner[:-len('/result.npz')]}.mp4"

                for inner, why in r.get("skipped", {}).items():
                    if why == "mismatch":
                        status[video_of(inner)] = {"state": "mismatch"}
                for inner in r.get("updated_members", []):
                    status[video_of(inner)] = {"state": "integrated",
                                               "transferred": r.get("transferred", {}).get(inner)}
    return status


def scale_check(gps, m, state):
    """Cross-check of a GPS scale (QC route needs_scale_check) against the depth-based one.

    m = the depth-scale record of the recording, state = its integration status. The verdict is
      confirmed     the ratio depth/GPS scale is in DEPTH_CHECK.agree
      contradicted  the ratio is outside DEPTH_CHECK.clear
      ambiguous     in between
      unavailable   no/failed/mismatched depth scale, or fewer than DEPTH_CHECK.min_frames frames.
    The confidence is "high" when the per-frame depth scales are consistent (scale_rel_iqr <= DEPTH_CHECK.max_rel_iqr):
    the verdict is judged on the median ratio. With "low" confidence (noisy estimates) a recording is only contradicted
    if the whole interquartile range of its per-frame scales lies outside DEPTH_CHECK.clear on one side, and confirmed
    if the median is in DEPTH_CHECK.agree; anything else is ambiguous."""
    out = {"depth_scale": None, "ratio": None, "verdict": "unavailable", "confidence": None,
           "n_frames_used": None, "scale_rel_iqr": None}
    if gps is None or m is None or not m.get("ok") or (state or {}).get("state") == "mismatch":
        return out
    tr = (state or {}).get("transferred") or {}
    depth = tr.get("scale", m["scale"])
    p25, p75 = tr.get("scale_p25", m["scale_p25"]), tr.get("scale_p75", m["scale_p75"])
    out.update(depth_scale=depth, ratio=depth / gps, n_frames_used=m["n_frames_used"], scale_rel_iqr=m["scale_rel_iqr"])
    if m["n_frames_used"] < DEPTH_CHECK.min_frames:
        return out
    r = out["ratio"]
    if m["scale_rel_iqr"] <= DEPTH_CHECK.max_rel_iqr:
        out["confidence"] = "high"
        out["verdict"] = ("confirmed" if DEPTH_CHECK.agree[0] <= r <= DEPTH_CHECK.agree[1] else
                          "contradicted" if not (DEPTH_CHECK.clear[0] <= r <= DEPTH_CHECK.clear[1]) else "ambiguous")
    else:
        out["confidence"] = "low"
        lo, hi = p25 / gps, p75 / gps
        out["verdict"] = ("contradicted" if hi < DEPTH_CHECK.clear[0] or lo > DEPTH_CHECK.clear[1] else
                          "confirmed" if DEPTH_CHECK.agree[0] <= r <= DEPTH_CHECK.agree[1] else "ambiguous")
    return out


def adjudicate(chk, q):
    """Tie-break for a contradicted cross-check. A recording that was only flagged for its map-matching error already
    passed the length-ratio checks: its fused path length agrees with the raw GPS track, an estimate that does not
    depend on depth. The GPS fit and the GPS track length then outweigh the depth scale: keep the GPS scale.
    Returns the adjudication tag or None."""
    ratio = q.get("fused_over_gps_len")
    if (chk["verdict"] == "contradicted" and q.get("scale_reason") == "map_match_error_high"
            and ratio is not None and CHECKS.length_ratio_min <= ratio <= CHECKS.length_ratio_max):
        return "gps_length_supports_fused"
    return None


def pose_source(r):
    """Which poses of a recording to release, and why: (source, reason).

    source:
        fused   fused_poses: QC route use_fused (GPS/road-fused, metric), or needs_scale_check unless the depth
                scale clearly contradicts it
        metric  metric_poses: route needs_metric_scale and a depth-based scale exists
        static  the vehicle barely moved (route static): no meaningful trajectory or scale
        none    no usable poses: the visual odometry failed, no scale could be obtained, or the GPS scale of a
                needs_scale_check recording is clearly contradicted by the depth scale (it is unknown which of the
                two is wrong, so neither is trusted)
    reason: the QC reason, or why there is no scale."""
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
        reasons = {"confirmed": "gps_confirmed_by_depth", "ambiguous": "gps_ambiguous_vs_depth"}
        return "fused", reasons.get(v, "gps_unchecked")
    if q["route"] == "needs_metric_scale":
        if m.get("source") == "metric_depth":
            return "metric", q.get("scale_reason") or "needs_metric_scale"
        return "none", m.get("reason") or m.get("status") or "no_scale"
    return "none", q.get("slam_reason") or q["route"]


def metric_depth_entry(r):
    """The `metric_scale` entry from a depth-scale record: the scale with its statistics, or why it failed."""
    if r.get("ok"):
        return {"source": "metric_depth", "scale": r["scale"], "scale_p25": r["scale_p25"],
                "scale_p75": r["scale_p75"], "scale_rel_iqr": r["scale_rel_iqr"],
                "n_frames_used": r["n_frames_used"], "model": DEPTH_SCALE.model}
    err = (r.get("error") or "").strip().splitlines()
    text = err[-1][:200] if err else ""
    reason = ("no_calibration" if "no_calibration" in text else
              "too_few_usable_frames" if "usable frames" in text else "estimation_failed")
    return {"source": None, "scale": None, "status": "failed", "reason": reason, "error": text}


def metric_scale_entry(qc_row, gps, metric_rec, integ_state, mismatched):
    """The `metric_scale` entry of one recording, plus its cross-check (None unless the QC route is needs_scale_check).

    qc_row: its QC row (or None), gps: its GPS scale (or None), metric_rec: its depth-scale record (or None),
    integ_state: its integration status, mismatched: the depth rerun did not reproduce the stored poses."""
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
        if gps is not None:
            entry = {"source": "gps_fusion", "scale": gps, "reason": "rerun_poses_mismatch"}
        else:
            entry = {"source": None, "scale": None, "status": "failed", "reason": "rerun_poses_mismatch",
                     "error": "rerun_poses_mismatch: the rerun for the depth-based scale did not reproduce the "
                              "stored poses"}
    elif metric_rec is not None:
        # routed to the depth step on purpose: the depth scale wins; the GPS scale (only recordings that still have
        # fused_poses, e.g. no_route_match) is kept next to it
        entry = metric_depth_entry(metric_rec)
        tr = (integ_state or {}).get("transferred")
        if tr and entry["source"] == "metric_depth":
            # the scale belongs to a rerun whose gauge differed from the stored poses: use the value transferred to
            # the stored poses (the one in result.npz)
            entry.update(scale=tr["scale"], scale_p25=tr["scale_p25"], scale_p75=tr["scale_p75"],
                         scale_transferred=True, transfer_residual=tr["resid_max_over_pathlen"])
        if gps is not None:
            entry["gps_fusion_scale"] = gps
    elif gps is not None:
        entry = {"source": "gps_fusion", "scale": gps}
    else:
        # no GPS scale and not sent to the depth step (e.g. the visual odometry failed)
        entry = {"source": None, "scale": None, "status": "not_attempted", "reason": route or "no_scale_available"}
    return entry, chk


def update_row(r, qc_row, gps, metric_rec, integ_state, mismatched):
    """Set qc, metric_scale, scale_check and pose_source of one run record in place. Returns the record's
    metric_scale category for the summary."""
    entry, chk = metric_scale_entry(qc_row, gps, metric_rec, integ_state, mismatched)
    if chk is not None:
        r["scale_check"] = chk
    if qc_row is not None:
        r["qc"] = dict(qc_row)
        if qc_row["route"] == "needs_metric_scale" and entry["source"] == "gps_fusion":
            entry = {"source": None, "scale": None, "status": "gps_scale_rejected_by_qc",
                     "reason": "gps_scale_rejected_by_qc", "gps_fusion_scale": entry["scale"]}
    r["metric_scale"] = entry
    if "qc" in r:
        r["pose_source"], r["pose_source_reason"] = pose_source(r)
    return entry["source"] or ("not_attempted" if entry.get("status") == "not_attempted" else
                               "failed" if entry.get("status") else "none")


def compute_gps_scales(rows, traj_root, workers):
    """GPS scale per recording id (fused / visual-odometry path length), read from the session zips."""
    by_session = defaultdict(list)
    for r in rows:
        status = (r.get("gps_fusion") or {}).get("status")
        if r.get("ok") and status in FUSED_STATUSES:
            session, inner = split_recording_id(r["video_path"])
            if session:
                by_session[session].append((r["video_path"], inner))
    sessions = sorted(by_session)
    print(f"{len(rows)} rows; computing GPS scale for {sum(len(by_session[s]) for s in sessions)} recordings "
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


def recording_path(video_path):
    """Path of the recording's video relative to the dataset root."""
    return video_path[len(DATASET_ROOT):] if video_path.startswith(DATASET_ROOT) else video_path


def release_row(r):
    """The release row of one recording from its internal record (run record + qc, metric_scale, scale_check,
    pose_source)."""
    source, reason = r.get("pose_source"), r.get("pose_source_reason")
    if source is None:  # no QC row: the run did not produce a usable result
        source, reason = "none", "processing_error"
    status = STATUS_OF_SOURCE[source]
    q, fusion, chk = r.get("qc") or {}, r.get("gps_fusion") or {}, r.get("scale_check")
    placed = status == "placed"
    scale = (r.get("metric_scale") or {}).get("scale") if status in ("placed", "scaled") else None
    mm_mean = fusion.get("map_match_error_mean_m") if placed else None
    region = fusion.get("region_used") if placed else None
    return {
        "recording": recording_path(r["video_path"]),
        "status": status,
        "failure_reason": reason if status == "failed" else None,
        "scale": scale,
        "scale_source": {"placed": "gps", "scaled": "depth"}.get(status),
        "n_keyframes": q.get("n_keyframes"),
        "calibrated": r.get("fixed_intrinsics"),
        "osm_region": os.path.basename(region)[:-len(".osm.pbf")] if region else None,
        "map_match_error_m": ({"mean": mm_mean, "max": fusion.get("map_match_error_max_m")}
                              if mm_mean is not None else None),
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


def utm_epsg_of(video_path):
    """EPSG code of the UTM zone the poses of a placed recording are in (from the GPS log next to the video)."""
    from natix_reality.ego.gps_osm.gps import load_gps_fixes
    return load_gps_fixes(str(Path(video_path).with_suffix(".csv")))["utm_crs"].to_epsg()


RELEASE_MEMBER = re.compile(r"\d\d-\d\d-\d\d\.npz")      # the members this step writes into a session zip


def export_session(args):
    """Add the release members to the session zip (the zip is rewritten, members of an earlier export are replaced).
    Returns {recording id: error text} for the recordings that failed."""
    session, items, traj_root = args  # items: [(recording id, result.npz path in the zip, status)]
    errors = {}
    members = {}
    zip_path = Path(traj_root) / (session + ".zip")
    try:
        zf = zipfile.ZipFile(zip_path)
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
            tmp = zip_path.with_name(zip_path.name + f".tmp-{os.getpid()}")
            try:
                with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as zo:
                    for info in zf.infolist():
                        if not RELEASE_MEMBER.fullmatch(info.filename):
                            zo.writestr(copy.copy(info), zf.read(info.filename))
                    for name in sorted(members):
                        zo.writestr(name, members[name])
                shutil.copymode(zip_path, tmp)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            os.replace(tmp, zip_path)
    return errors


def write_jsonl(rows, path):
    """Write `rows` as jsonl, atomically."""
    tmp = Path(str(path) + f".tmp-{os.getpid()}")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=paths.runs_manifest(TRAJ_ROOT), help="run log of the visual odometry")
    ap.add_argument("--traj_root", default=TRAJ_ROOT, help="working output of the earlier stages (session zips)")
    ap.add_argument("--metric_manifest", default=METRIC_MANIFEST)
    ap.add_argument("--integration_log", default=INTEGRATION_LOG,
                    help="log of integrate_depth_scale; recordings it skipped as 'mismatch' get no depth scale")
    ap.add_argument("--qc_csv", default=f"{PIPELINE_DIR}/qc.csv", help="output of natix_reality.ego.quality")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry_run", action="store_true", help="print the summary; write nothing")
    args = ap.parse_args()

    rows = list(latest_by_recording(args.runs).values())
    metric = latest_by_recording(args.metric_manifest)
    qc = load_qc(args.qc_csv)
    qc_cfg = {}
    qc_cfg_path = Path(str(args.qc_csv) + ".config.json")
    if qc_cfg_path.exists():
        with open(qc_cfg_path) as f:
            qc_cfg = json.load(f)
    integ = integration_status(args.integration_log)
    mismatched = {c for c, v in integ.items() if v["state"] == "mismatch"}
    gps_scale = compute_gps_scales(rows, args.traj_root, args.workers)

    sources = Counter(
        update_row(r, qc.get(r["video_path"]), gps_scale.get(r["video_path"]),
                   metric.get(r["video_path"]), integ.get(r["video_path"]), r["video_path"] in mismatched)
        for r in rows)
    print("scale sources:", dict(sources))
    out_rows = [release_row(r) for r in rows]
    status_of = {r["video_path"]: o["status"] for r, o in zip(rows, out_rows)}
    print("status counts:", dict(Counter(o["status"] for o in out_rows)))
    if args.dry_run:
        return

    by_session = defaultdict(list)
    for r in rows:
        if status_of[r["video_path"]] in ("placed", "scaled"):
            session, inner = split_recording_id(r["video_path"])
            if session:
                by_session[session].append((r["video_path"], inner, status_of[r["video_path"]]))
    sessions = sorted(by_session)
    errors = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(s, by_session[s], args.traj_root) for s in sessions]
        for res in pool.map(export_session, jobs, chunksize=4):
            errors.update(res)
    for o, r in zip(out_rows, rows):
        if r["video_path"] in errors:
            o["status"], o["failure_reason"], o["scale"], o["scale_source"] = "failed", "export_error", None, None
            print(f"export error for {o['recording']}: {errors[r['video_path']]}", file=sys.stderr)
    root = Path(args.traj_root)
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(sorted(out_rows, key=lambda o: o["recording"]), root / "recordings.jsonl")
    cfg = dict(recordings=len(out_rows),
               status_counts=dict(Counter(o["status"] for o in out_rows)), qc=qc_cfg,
               depth_scale=dict(model=DEPTH_SCALE.model, cross_check=dataclasses.asdict(DEPTH_CHECK)))
    with open(root / "release_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"wrote {root}/recordings.jsonl ({len(out_rows)} recordings), {len(sessions)} session zips")


if __name__ == "__main__":
    main()
