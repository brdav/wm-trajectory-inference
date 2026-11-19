#!/usr/bin/env python3
"""Write ego-centred OSM map images with the ego's next-5-seconds path, for clips with a fused trajectory.

For every clip with `pose_source == "fused"` (GPS/road-fused, QC-passed) or `"synthetic"` (the synthetic dataset) in
trajectories/manifest.jsonl and for every row of the sample manifest of that clip
(processed_datasets/natix/manifest/samples_24fps.parquet; one row = one 5 s training sample), let t0 be the row's start
frame (`start_s`, on the video's clock). The map (scripts/osm_maps/osm_bev.py)
is rendered centred on the car at t0, rotated heading-up, with the car's path over [t0, t0 + horizon] drawn on top.
The path comes from one of three sources (--path):

  predicted   : the SLAM + GPS-fused poses (`fused_poses`) interpolated over video time: the estimated driven path,
                including lateral position, but with the fusion's placement error (~1-2 m) on top. Default.
  map_matched : the trajectory snapped onto the map-matched OSM route (`snapped`, `matched_route_wkt` in result.npz):
                points ON the road centre line, smooth, no lane-level information. Built by interpolating the arclength
                along the route over video time and sampling the route geometry.
  none        : the map only (ego marker at full size).

Both path options use the same drawing (violet, one car wide, white halo, a dot every second, arrowhead), so a model
sees one visual vocabulary. The map is rotated to the fused motion direction for both and centred on the path's own
start, so the ego marker is always at the image centre.

Consistency gate (--max-snippet-error-m / --max-snippet-max-error-m): over exactly the 5 s window being drawn, the
predicted and the map-matched positions are compared at the same times. If the mean (or max) distance is above the
threshold, the fused trajectory and the map disagree there and the sample is labelled unplottable on OSM: no image is
written, and the moment is recorded in unplottable.jsonl with its errors. A clip whose route cannot be used for the
check (e.g. a reversal) counts as unplottable too.

Output: ONE ZIP PER SESSION, --out/<Country>/[<State>/]<date>/<session>.zip (the layout of the trajectories' packed
sessions: ~45k files for the whole dataset instead of ~1.3M). A zip is stored (images are not recompressed) and holds
<HH-MM-SS>_s<sample_index>.<png|webp> plus index.jsonl and unplottable.jsonl for that session; optional --save-mask
(path layer, *_path.png) and --save-map-only (view without the path, *_map.png). The image of a sample row is therefore
entry <time>_s<sample_index>.<ext> of <session>.zip (both from source_video_path, or source_clip_path in the synthetic manifest, and sample_index).
At the top of --out: index*.jsonl (one line per image: sample_id, start_frame, t0, lat/lon, heading, region, path
length, snippet errors, ...), unplottable*.jsonl and done_sessions*.txt. Re-running skips sessions listed in
done_sessions (--overwrite redoes them); for Slurm arrays use --shard i/N (every shard writes its own
*.shard<i>of<N> files).

Route text (scripts/osm_maps/osm_route_text.py; --no-text skips it): for every image also the location (country, nearest
city / town / village from extract_places.py) and what a forward camera would see along the 5 s path (the road's class /
one-way / lanes / speed limit, signs, lights, crossings and bumps facing the direction of travel, the manoeuvre). The text is kept
APART from the images, in --text-out (default: the sibling of --out with maps_ replaced by text_, e.g. maps_predicted -> text_predicted):
the same zip layout, each session zip holds text.jsonl (the structured record, one line per image, keyed by `name` = the image entry)
and index.jsonl, and the top level has index*.jsonl with the sentences made from the record (`caption`, and `caption_no_motion` without the ego's speed,
acceleration / braking and standing still). The image zips and index
carry no text. --text-only writes just the text (then --out is the text folder itself). Lane counts / limits taken from a
neighbouring road carry source "inferred".

Map data must be prepared for the area (osm_bev.py prepare ...; _regions.json from osm_bev.py regions). Samples whose
position has no prepared data are counted and skipped.

Usage:
  python scripts/osm_maps/make_osm_maps.py --osm-data <prepared root> --out <dir> --path predicted \\
      --countries Switzerland --limit-clips 50 --workers 16
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import multiprocessing as mp
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from pyproj import CRS, Transformer
from scipy.interpolate import PchipInterpolator
from shapely import wkt

REPO = Path(__file__).resolve().parents[2]  # scripts/osm_maps/ -> repo root
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "osm_maps"))  # osm_bev

import osm_bev as ob  # noqa: E402
import osm_route_text as rt  # noqa: E402
from vggt_slam.gps import load_gps_fixes  # noqa: E402
from vggt_slam.paths import DATASET_ROOT, SAMPLE_MANIFEST as SAMPLES_PARQUET, TRAJ_ROOT  # noqa: E402

TICKS_PER_S = 10  # path samples per second; one marker dot per second


# --------------------------------------------------------------------------------------
# Locating and loading a clip
# --------------------------------------------------------------------------------------
def rel_clip(clip_id: str, dataset_root: str) -> str:
    """Dataset-relative clip path: real manifests hold absolute paths under the dataset root, synthetic ones relative paths."""
    return clip_id.replace(dataset_root.rstrip("/") + "/", "", 1)


def clip_files(clip_id: str, dataset_root: str):
    """-> (session_rel, time, zip/dir-relative inner path of result.npz, gps csv path)."""
    rel = Path(rel_clip(clip_id, dataset_root)).parts  # [Country, (State,) date, session, time, FRONT_FOLDER, f.mp4]
    session_rel = "/".join(rel[:-3])
    time_dir, stem = rel[-3], Path(rel[-1]).stem
    return session_rel, time_dir, f"{time_dir}/FRONT_FOLDER/{stem}/result.npz", str(Path(clip_id).with_suffix(".csv"))


def clip_utm_crs(npz, csv_path: str):
    """UTM zone the clip's poses are in: from the GPS csv next to the video for real clips; synthetic clips have none and
    record it in gps_fusion_json."""
    if Path(csv_path).exists():
        return load_gps_fixes(csv_path)["utm_crs"]
    epsg = json.loads(str(npz["gps_fusion_json"])).get("utm_epsg") if "gps_fusion_json" in npz else None
    if not epsg:
        raise ValueError("no GPS csv and no utm_epsg in the result")
    return CRS.from_epsg(int(epsg))


def load_result(traj_root: str, session_rel: str, inner: str):
    """result.npz of a clip from a loose session directory or its packed .zip; None if neither exists."""
    loose = Path(traj_root) / session_rel / inner
    if loose.exists():
        return np.load(loose)
    z = Path(traj_root) / (session_rel + ".zip")
    if z.exists():
        with zipfile.ZipFile(z) as zf:
            try:
                return np.load(io.BytesIO(zf.read(inner)))
            except KeyError:
                return None
    return None


# --------------------------------------------------------------------------------------
# The path options
# --------------------------------------------------------------------------------------
def _bearing(a, b, min_dist):
    """Compass bearing a -> b in degrees [0, 360) (0 = north, E/N coordinates); None if they are closer than min_dist."""
    d = np.asarray(b) - np.asarray(a)
    return float(np.degrees(np.arctan2(d[0], d[1])) % 360.0) if np.hypot(*d) > min_dist else None


class ClipPath:
    """Interpolated trajectory of one fused clip, in UTM metres (E, N), as functions of video time."""

    def __init__(self, npz, utm_crs):
        fid, fps = np.asarray(npz["frame_ids"], float), float(npz["extraction_fps"])
        t = (fid - 1.0) / fps                                    # keyframes are irregular in time (0.1-1.1 s apart)
        P = npz["fused_poses"]
        keep = np.concatenate([[True], np.diff(t) > 1e-6])
        self.t, self.t0_clip, self.t1_clip = t[keep], t[keep][0], t[keep][-1]
        self.fE = PchipInterpolator(self.t, P[keep, 0, 3])
        self.fN = PchipInterpolator(self.t, P[keep, 2, 3])
        self.route = wkt.loads(str(npz["matched_route_wkt"])) if "matched_route_wkt" in npz else None
        self.route_ok = False
        if self.route is not None and "snapped" in npz and not self.route.is_empty:
            s = np.array([self.route.project(shapely.Point(x, y)) for x, y in np.asarray(npz["snapped"])[keep]])
            mono = np.maximum.accumulate(s)
            self.route_ok = float((mono - s).max()) < 5.0       # a U-turn / reversal breaks "arclength grows with time"
            self.fS = PchipInterpolator(self.t, mono)
        self.to_ll = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

    def predicted(self, tau):
        return np.column_stack([self.fE(tau), self.fN(tau)])

    def map_matched(self, tau):
        s = np.clip(self.fS(tau), 0.0, self.route.length)
        return np.array([self.route.interpolate(v).coords[0] for v in s])

    def route_heading(self, t0, half_window_m=4.0):
        s = float(np.clip(self.fS(t0), 0.0, self.route.length))
        a = self.route.interpolate(max(0.0, s - half_window_m)).coords[0]
        b = self.route.interpolate(min(self.route.length, s + half_window_m)).coords[0]
        return _bearing(a, b, 0.5)

    def map_matched_heading(self, t0):
        """Direction of travel of the map-matched path itself over t0 +- 0.5 s. (The route tangent at s(t0) is wrong at
        corners: a +-4 m window straddling a sharp vertex points between the old and the new road direction.)"""
        ta, tb = max(self.t0_clip, t0 - 0.5), min(self.t1_clip, t0 + 0.5)
        a, b = self.map_matched(np.array([ta, tb]))
        return _bearing(a, b, 1.0)

    def predicted_heading(self, t0):
        a, b = self.predicted(np.array([max(self.t0_clip, t0 - 0.5), min(self.t1_clip, t0 + 0.5)]))
        return _bearing(a, b, 1.0)


def _turn_deg(path):
    """Signed change of direction over the path (last second vs first second), degrees; + = right turn."""
    if len(path) < 2 * TICKS_PER_S + 1:
        return None
    b0, b1 = _bearing(path[0], path[TICKS_PER_S], 0.5), _bearing(path[-TICKS_PER_S - 1], path[-1], 0.5)
    return None if b0 is None or b1 is None else round(float((b1 - b0 + 180.0) % 360.0 - 180.0), 1)


# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------
_R = {}


def _init(osm_data, res, places, roundabouts):
    _R["mr"] = ob.MapRenderer(osm_data, res=res)
    _R["places"] = rt.PlaceIndex(places) if places else None
    _R["roundabouts"] = rt.load_roundabout_ids(roundabouts) if roundabouts else None


def _has_map_data(mr, lat, lon):
    """Is there any prepared map feature in the crop around (lat, lon)? Same lookup as MapRenderer.render."""
    if mr.regions is None:
        countries = mr.countries
    else:
        near = mr.regions.near(lat, lon, radius_m=mr.half * math.sqrt(2) + 25.0)
        countries = [ob.region_dir(k) for k in near if ob.region_dir(k) in mr.countries]
    rows, _ = mr._query(lat, lon, countries)
    return len(rows) > 0


def process_clip(row, samples, a, files, texts):
    """Renders every sample of one clip. -> (index records, skip Counter, unplottable records); encoded images are
    appended to `files` as (zip entry name, bytes), the route descriptions to `texts` (osm_route_text.describe_route)."""
    mr = _R["mr"]
    skipped, records, unplottable = collections.Counter(), [], []
    session_rel, time_dir, inner, csv_path = clip_files(row["clip_id"], a["dataset_root"])
    npz = load_result(a["traj_root"], session_rel, inner)
    if npz is None or "fused_poses" not in npz:
        skipped["no_result"] += 1
        return records, skipped, unplottable
    try:
        cp = ClipPath(npz, clip_utm_crs(npz, csv_path))
    except Exception:                                            # no GPS csv / no real fixes / degenerate route
        skipped["no_gps_or_bad_result"] += 1
        return records, skipped, unplottable
    option = a["path"]
    if option == "map_matched" and not cp.route_ok:
        skipped["no_usable_route"] += 1
        return records, skipped, unplottable

    n_made = 0
    for smp in samples:                                          # the clip's rows of the sample manifest
        if n_made >= a["max_per_clip"]:
            break
        t0 = float(smp["start_s"])                               # start frame of the sample, on the video's own clock
        # the poses must cover the sample's whole window: the horizon, or the chunk's own length for a tail chunk (< 5 s)
        hz = min(a["horizon"], smp.get("chunk_s", a["horizon"]))
        if t0 < cp.t0_clip - 1e-6 or t0 + hz > cp.t1_clip + 1e-6:
            skipped["outside_pose_range"] += 1                   # poses do not cover this sample's window
            continue
        tau = t0 + np.linspace(0.0, hz, int(round(hz * TICKS_PER_S)) + 1)
        err_mean = err_max = None
        lon_s, lat_s = cp.to_ll.transform(*cp.predicted(tau[:1])[0])
        if not _has_map_data(mr, lat_s, lon_s):               # before the gate: not-prepared is not a bad fit
            skipped["no_map_data"] += 1
            continue
        if option != "none" and a["gate_mean"] > 0:
            if not cp.route_ok:
                skipped["unplottable_no_route"] += 1
                unplottable.append(dict(clip_id=row["clip_id"], sample_id=smp["sample_id"], t0_s=round(t0, 2),
                                        reason="no_usable_route"))
                continue
            d = np.hypot(*(cp.predicted(tau) - cp.map_matched(tau)).T)
            err_mean, err_max = float(d.mean()), float(d.max())
            if err_mean > a["gate_mean"] or err_max > a["gate_max"]:
                skipped["unplottable_snippet_error"] += 1
                unplottable.append(dict(clip_id=row["clip_id"], sample_id=smp["sample_id"], t0_s=round(t0, 2),
                                        reason="snippet_error", err_mean_m=round(err_mean, 2),
                                        err_max_m=round(err_max, 2)))
                continue
        if option == "map_matched":
            path = cp.map_matched(tau)
            # ONE heading source for both options (the fused motion = where the camera actually points), so the two
            # maps are identical and only the path differs; the map-matched path / route tangent are fallbacks
            heading = cp.predicted_heading(t0) or cp.map_matched_heading(t0) or cp.route_heading(t0)
        else:                                                    # predicted, or none (only the start position is used)
            path = cp.predicted(tau if option == "predicted" else tau[:1])
            heading = cp.predicted_heading(t0)                   # None when (almost) standing still ...
            if heading is None and cp.route_ok:
                heading = cp.route_heading(t0)                   # ... then the road direction is the best guess
        if heading is None:
            skipped["no_heading"] += 1
            continue
        name = f"{time_dir}_s{int(smp['sample_index']):04d}"     # entry names inside the session zip
        if "video_start_frame" in smp:                           # shifted-eval chunk: sample_index repeats per chunk / eval set
            name = f"{time_dir}_f{smp['video_start_frame']:06d}_{hashlib.sha1(smp['sample_id'].encode()).hexdigest()[:8]}"
        lon0, lat0 = cp.to_ll.transform(*path[0])
        length = float(np.hypot(*np.diff(path, axis=0).T).sum())
        traj = None
        ll = np.column_stack(cp.to_ll.transform(path[:, 0], path[:, 1]))
        if option != "none" and length >= 2.0:                   # a standing car has no direction to draw
            traj = dict(lonlat=ll, ticks=[k for k in range(TICKS_PER_S, len(path), TICKS_PER_S)])
        ego_scale = 1.0 if option == "none" else 0.5
        o = mr.render(lat0, lon0, heading, None, ego=True, trajectory=traj, ego_scale=ego_scale, scene_only=a["text_only"])
        if o["meta"]["n_features"] == 0:
            skipped["no_map_data"] += 1
            continue
        if not a["text_only"]:
            img = np.ascontiguousarray(o["image"][:, :, ::-1])
            files.append((name + a["ext"], _encode(img, a)))
        if not a["text_only"] and (a["save_mask"] or a["save_map_only"]) and traj is not None:
            base = np.ascontiguousarray(
                mr.render(lat0, lon0, heading, None, ego=True, trajectory=None, ego_scale=ego_scale)["image"][:, :, ::-1])
            if a["save_map_only"]:
                files.append((name + "_map" + a["ext"], _encode(base, a)))
            if a["save_mask"]:
                files.append((name + "_path.png", cv2.imencode(".png", ((img != base).any(axis=2) * 255).astype(np.uint8),
                                                              [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()))
        route = rt.describe_route(o["scene"], ll, tau - t0, _R["places"], _R["roundabouts"]) if a["text"] and option != "none" else None
        if route is not None:
            texts.append(dict(name=name + a["ext"], sample_id=smp["sample_id"], caption=rt.caption(route), caption_no_motion=rt.caption(route, ego_motion=False), **route))
        records.append(dict(
            image=f"{session_rel}.zip::{name}{a['ext']}", clip_id=row["clip_id"], sample_id=smp["sample_id"],
            sample_index=int(smp["sample_index"]), start_frame=int(smp["start_frame"]), t0_s=round(t0, 2), path=option,
            lat=lat0, lon=lon0, heading_deg=round(heading, 2), region=o["meta"]["country"],
            drive_side=o["meta"]["drive_side"], path_length_m=round(length, 1),
            mean_speed_kmh=round(length / hz * 3.6, 1) if option != "none" else None,
            path_drawn=traj is not None, n_features=o["meta"]["n_features"],
            path_turn_deg=_turn_deg(path),
            map_match_error_mean_m=(row.get("gps_fusion") or {}).get("map_match_error_mean_m"),
            snippet_err_mean_m=None if err_mean is None else round(err_mean, 2),
            snippet_err_max_m=None if err_max is None else round(err_max, 2),
            caption=None if route is None else texts[-1]["caption"],
            caption_no_motion=None if route is None else texts[-1]["caption_no_motion"]))
        n_made += 1
    return records, skipped, unplottable


def _encode(img_bgr, a):
    """Lossless encoding of one map image (bytes). webp is ~2x smaller than png for these flat-colour maps."""
    if a["ext"] == ".webp":
        return cv2.imencode(".webp", img_bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes()     # 101 = lossless
    return cv2.imencode(".png", img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, a["png_level"]])[1].tobytes()


def process_session(job):
    """One whole session (all its fused clips) -> one zip <out>/<session>.zip (stored, no recompression) holding the images,
    index.jsonl and unplottable.jsonl. Written to a .part file and renamed, so a killed job never leaves a half zip.
    Returns (session_rel, n images, skip Counter, index records, unplottable records)."""
    a, session_rel = job["args"], job["session"]
    files, texts, records, unplottable, skipped = [], [], [], [], collections.Counter()
    text_only = a["text_only"]
    for row, samples in job["clips"]:
        r, sk, u = process_clip(row, samples, a, files, texts)
        records += r
        unplottable += u
        skipped.update(sk)
    def write_zip(root, entries):
        zp = Path(root) / (session_rel + ".zip")
        zp.parent.mkdir(parents=True, exist_ok=True)
        part = zp.with_name(zp.name + ".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as zf:
            for name, data in entries:
                zf.writestr(name, data)
        part.replace(zp)

    def jsonl(rows):
        return "".join(json.dumps(x) + "\n" for x in rows)
    if files or texts:
        no_caption = [{k: v for k, v in r.items() if k not in rt.CAPTION_KEYS} for r in records]
        if text_only:                                       # --out is the text folder
            write_zip(a["out"], [("index.jsonl", jsonl(records)), ("unplottable.jsonl", jsonl(unplottable)),
                                 ("text.jsonl", jsonl(texts))])
        else:
            if a["text"]:                                   # text first: a session is done once its images are in place
                write_zip(a["text_out"], [("index.jsonl", jsonl(records)), ("text.jsonl", jsonl(texts))])
            write_zip(a["out"], files + [("index.jsonl", jsonl(no_caption)), ("unplottable.jsonl", jsonl(unplottable))])
    return session_rel, len(records), skipped, records, unplottable


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm-data", required=True, help="prepared map root (osm_bev.py prepare; needs _regions.json)")
    ap.add_argument("--out", required=True, help="output root (one zip per session plus index/unplottable/done files)")
    ap.add_argument("--path", choices=["map_matched", "predicted", "none"], default="predicted")
    ap.add_argument("--manifest", nargs="+", default=[f"{TRAJ_ROOT}/manifest.jsonl"],
                    help="trajectory manifest(s) (pose_source per clip); the synthetic dataset has one per region")
    ap.add_argument("--samples", default=SAMPLES_PARQUET,
                    help="sample manifest: one row per 5 s training sample; the map is drawn at each row's start frame")
    ap.add_argument("--dataset-root", default=DATASET_ROOT)
    ap.add_argument("--traj-root", default=TRAJ_ROOT)
    ap.add_argument("--countries", nargs="*", help="e.g. Switzerland Japan 'United States'")
    ap.add_argument("--limit-clips", type=int, help="process only the first N clips (in seeded hash order)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the stable clip ordering used by --limit-clips")
    ap.add_argument("--max-map-match-error-m", type=float,
                    help="skip clips whose mean map-match error (manifest) is larger; ~2.0 is sensible for --path predicted")
    ap.add_argument("--max-snippet-error-m", type=float, default=6.0,
                    help="mean predicted-vs-map-matched distance over the drawn 5 s above which a moment is unplottable "
                         "(<= 0 disables the gate)")
    ap.add_argument("--max-snippet-max-error-m", type=float, default=12.0, help="same, for the maximum distance")
    ap.add_argument("--horizon", type=float, default=5.0, help="seconds of future path")
    ap.add_argument("--max-per-clip", type=int, default=100, help="maximum number of images per clip")
    ap.add_argument("--res", type=float, default=0.5, help="map resolution in m/pixel")
    ap.add_argument("--workers", type=int, default=8, help="worker processes (each loads its own MapRenderer)")
    ap.add_argument("--places", help="places parquet of extract_places.py for the city in the route text "
                                     "(default: <osm-data>/_places.parquet if it exists)")
    ap.add_argument("--roundabouts", help="roundabout way ids of extract_places.py for the route text "
                                          "(default: <osm-data>/_roundabout_ways.parquet if it exists)")
    ap.add_argument("--text-only", action="store_true", help="write only the route text (text.jsonl in every zip, caption in the "
                                                             "index), no images: for datasets whose maps already exist")
    ap.add_argument("--no-text", action="store_true", help="skip the route descriptions")
    ap.add_argument("--text-out", help="where the route text goes (default: --out with maps_ replaced by text_, else <out>_text); "
                                       "with --text-only it is --out")
    ap.add_argument("--save-mask", action="store_true", help="also write the path layer as *_path.png (binary mask)")
    ap.add_argument("--save-map-only", action="store_true", help="also write the view without the path as *_map.png")
    ap.add_argument("--format", choices=["png", "webp"], default="png", help="lossless image format inside the zips")
    ap.add_argument("--png-level", type=int, default=9, help="PNG compression level (0-9)")
    ap.add_argument("--shard", default="0/1", help="i/N: process only sessions with hash(session) %% N == i (Slurm array)")
    ap.add_argument("--overwrite", action="store_true", help="redo sessions that are already in done_sessions*.txt")
    a = ap.parse_args()
    if a.text_only and a.no_text:
        ap.error("--text-only and --no-text exclude each other")

    rows = [json.loads(l) for m in a.manifest for l in open(m)]
    rows = [r for r in rows if r.get("pose_source") in ("fused", "synthetic")]
    if a.countries:
        keep = tuple(f"{c}/" for c in a.countries)
        rows = [r for r in rows if rel_clip(r["clip_id"], a.dataset_root).startswith(keep)]
    if a.max_map_match_error_m is not None:
        rows = [r for r in rows
                if ((r.get("gps_fusion") or {}).get("map_match_error_mean_m") or 1e9) <= a.max_map_match_error_m]
    # stable sample: order clips by a hash of (seed, clip_id), not a shuffle of the manifest, so the selection does not
    # change when other jobs add/modify manifest rows (the manifest is rewritten by the QC / metric-scale steps)
    rows.sort(key=lambda r: hashlib.sha1(f"{a.seed}:{r['clip_id']}".encode()).hexdigest())
    if a.limit_clips:
        rows = rows[:a.limit_clips]
    keep = {rel_clip(r["clip_id"], a.dataset_root) for r in rows}
    clip_col = "source_video_path" if "source_video_path" in pq.read_schema(a.samples).names else "source_clip_path"
    # shifted_eval manifests (natix) cut chunks out of LONG clips made of several consecutive videos: start_s / sample_index
    # count from the chunk start and source_video_path is only the clip's first video. `segments` says which video holds which
    # chunk frames (video_start_frame = frame in that video's 24 fps resample). The chunk is placed at its first frame:
    # video = segments[0] (skipped when the first frame has no GT), t0 = video_start_frame / fps.
    names = pq.read_schema(a.samples).names
    shifted = "segments" in names
    cols = ["sample_id", clip_col, "sample_index", "start_frame", "start_s"] + (["clip_start_frame", "fps", "segments"] if shifted else [])
    if shifted and "num_frames" in names:
        cols.append("num_frames")                                # a chunk shorter than 5 s (tail chunk) gets its own, shorter horizon
    t = pq.read_table(a.samples, columns=cols)
    by = collections.defaultdict(list)
    n_no_gt_start = 0
    for i, (sid, vp, si, sf, ss) in enumerate(zip(*(t[c].to_pylist() for c in cols[:5]))):
        smp = dict(sample_id=sid, sample_index=si, start_frame=sf, start_s=ss, clip_start_frame=0)
        if shifted:
            seg = (t["segments"][i].as_py() or [None])[0]
            if seg is None or seg["chunk_frame_start"] != 0:
                n_no_gt_start += 1                               # no ground truth at the chunk's first frame
                continue
            vp = seg["video_path"]
            smp.update(clip_start_frame=int(t["clip_start_frame"][i].as_py()),
                       start_s=seg["video_start_frame"] / float(t["fps"][i].as_py()), video_start_frame=seg["video_start_frame"])
            if "num_frames" in cols:                             # N frames last (N - 1) / fps s
                smp["chunk_s"] = (int(t["num_frames"][i].as_py()) - 1) / float(t["fps"][i].as_py())
        if vp in keep:
            by[vp].append(smp)
    if n_no_gt_start:
        print(f"{n_no_gt_start} chunks skipped: no GT at the chunk's first frame", flush=True)
    n_samples = sum(len(v) for v in by.values())
    print(f"{len(rows)} fused clips selected -> {n_samples} samples in {a.samples}; path={a.path}; horizon={a.horizon}s",
          flush=True)

    def lookup(flag, name):
        return flag or (str(Path(a.osm_data) / name) if (Path(a.osm_data) / name).exists() else None)
    places, roundabouts = lookup(a.places, "_places.parquet"), lookup(a.roundabouts, "_roundabout_ways.parquet")
    print(f"route text: places {places or 'none (country only)'}; roundabouts {roundabouts or 'none (not recognised)'}", flush=True)
    out = Path(a.out)
    text_out = out if a.text_only else Path(a.text_out) if a.text_out else out.with_name(
        out.name.replace("maps_", "text_", 1) if out.name.startswith("maps_") else out.name + "_text")
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_text and not a.text_only:
        text_out.mkdir(parents=True, exist_ok=True)
    args = dict(text_out=str(text_out), path=a.path, out=a.out, dataset_root=a.dataset_root, traj_root=a.traj_root, horizon=a.horizon,
                ext=".webp" if a.format == "webp" else ".png", png_level=a.png_level,
                gate_mean=a.max_snippet_error_m, gate_max=a.max_snippet_max_error_m, max_per_clip=a.max_per_clip,
                save_mask=a.save_mask, save_map_only=a.save_map_only, text=not a.no_text or a.text_only,
                text_only=a.text_only)
    # session jobs: all selected clips of one session together (one zip per session)
    by_session = collections.defaultdict(list)
    for r in rows:
        key = rel_clip(r["clip_id"], a.dataset_root)
        smp = sorted(by.get(key, []), key=lambda x: (x.get("video_start_frame", 0), x["sample_index"]))
        if smp:
            by_session[clip_files(r["clip_id"], a.dataset_root)[0]].append((r, smp))
    si, sn = (int(v) for v in a.shard.split("/"))
    tag = "" if sn == 1 else f".shard{si}of{sn}"
    sessions = sorted(k for k in by_session if int(hashlib.sha1(k.encode()).hexdigest(), 16) % sn == si)
    done_file = Path(a.out) / f"done_sessions{tag}.txt"
    done = set(done_file.read_text().split("\n")) if done_file.exists() and not a.overwrite else set()
    jobs = [dict(session=k, clips=by_session[k], args=args) for k in sessions if k not in done]
    print(f"shard {si}/{sn}: {len(sessions)} sessions, {len(done & set(sessions))} already done, {len(jobs)} to do", flush=True)

    skipped, n_img = collections.Counter(), 0
    text_index = None if a.text_only or a.no_text else open(text_out / f"index{tag}.jsonl", "a")
    with open(out / f"index{tag}.jsonl", "a") as index, open(Path(a.out) / f"unplottable{tag}.jsonl", "a") as unplot, \
            open(done_file, "a") as donef, mp.Pool(a.workers, initializer=_init, initargs=(a.osm_data, a.res, places, roundabouts)) as pool:
        for i, (sess, n, sk, recs, unp) in enumerate(pool.imap_unordered(process_session, jobs, chunksize=1), 1):
            skipped.update(sk)
            for u in unp:
                unplot.write(json.dumps(u) + "\n")
            for rec in recs:
                if text_index is not None:
                    text_index.write(json.dumps(rec) + "\n")
                    rec = {k: v for k, v in rec.items() if k not in rt.CAPTION_KEYS}
                index.write(json.dumps(rec) + "\n")
            donef.write(sess + "\n")                         # after the zip is in place: safe to resume from this file
            for f in (index, unplot, donef, text_index):
                if f is not None:
                    f.flush()
            n_img += n
            if i % 25 == 0 or i == len(jobs):
                print(f"  sessions {i}/{len(jobs)}  images {n_img}  skipped {dict(skipped)}", flush=True)
    if text_index is not None:
        text_index.close()
    print(f"done: {n_img} images in {a.out}" + ("" if a.no_text or a.text_only else f", route text in {text_out}") + f"; skip reasons: {dict(skipped)}")


if __name__ == "__main__":
    main()
