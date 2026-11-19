"""Write the map images and road-topology descriptions of the segments of all placed recordings.

A *recording* is one source video of about one minute, a *segment* a five-second piece of it (one row of the segment
manifest), the *ego trajectory* the path of the front camera. For the start frame t0 of every segment the map image
(`natix_reality.map_images.renderer`) is rendered centred on the vehicle, rotated so that the heading points up, with
the path driven over [t0, t0 + horizon] drawn on top. The path (--path) is

  predicted   : the estimated ego trajectory (SLAM poses fused with GPS), interpolated over video time. Default.
  map_matched : the road-snapped version: the arc length along the map-matched route interpolated over video time, so
                the points lie on the road centre line.

Both are drawn the same way (violet, one car wide, white halo, a dot per second, an arrowhead). The map is rotated to
the direction of the estimated motion for both and centred on the start of the path.

Consistency gate (--max-snippet-error-m, --max-snippet-max-error-m): over the five seconds that are drawn, the estimated
and the map-matched positions are compared at the same times. If their mean (or maximum) distance exceeds the threshold
(6 / 12 m by default, see natix_reality/config.py), the segment is skipped as unplottable: no image is written and the
segment is recorded in unplottable.jsonl with its errors. A recording whose route cannot be used for the check (for
example after a reversal) is unplottable as well.

Road-topology description (natix_reality.road_topology.describe; --no-text skips it): for every image the location,
driving side and the road along the path with the controls and junctions ahead, as a structured record and as sentences
(`caption`, and `caption_no_motion` without the speed and acceleration of the ego vehicle). The text is kept apart from
the images, in --text-out (default: the sibling of --out with `maps_` replaced by `text_`). With --text-only only the
text is written (no images; --out is then the text folder).

Output: one zip per session, <out>/<Country>/[<State>/]<date>/<session>.zip, holding the images
`<HH-MM-SS>_s<segment index>.webp` (lossless) plus index.jsonl and unplottable.jsonl of that session. The text folder
has the same layout with text.jsonl and index.jsonl in every zip. At the top of the folders: index*.jsonl (one line per
image), unplottable*.jsonl and done_sessions*.txt. A session listed in done_sessions is skipped on re-runs (--overwrite
redoes them); for Slurm arrays --shard i/N makes every shard write its own *.shard<i>of<N> files.

The map data must be prepared (`python -m natix_reality.map_images.renderer prepare ...`, with the `regions` step for
_regions.json). Segments whose position has no prepared data are counted and skipped.

  python -m natix_reality.map_images.run --osm-data <prepared root> --out <dir> --path predicted \\
      --countries Switzerland --limit-clips 50 --workers 16
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import multiprocessing as mp
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import shapely
from pyproj import CRS, Transformer
from scipy.interpolate import PchipInterpolator
from shapely import wkt

from natix_reality.config import MAP_IMAGES
from natix_reality.map_images.renderer import MapRenderer
from natix_reality.paths import DATASET_ROOT, RELEASE_ROOT
from natix_reality.paths import SAMPLE_MANIFEST as SEGMENT_MANIFEST
from natix_reality.road_topology import describe
from natix_reality.road_topology.places import PlaceIndex, load_roundabout_ids

TICKS_PER_S = 10  # path points per second; one marker dot per second
IMAGE_EXT = ".webp"


# --------------------------------------------------------------------------------------
# Locating and loading a recording
# --------------------------------------------------------------------------------------
def recording_files(recording: str):
    """(session, time folder) of a recording path `<session>/<HH-MM-SS>/FRONT_FOLDER/<video>.mp4`."""
    parts = Path(recording).parts
    return "/".join(parts[:-3]), parts[-3]


def load_trajectory(release_root: str, session: str, time_dir: str):
    """The release npz of a recording (`<release_root>/<session>.zip`, member `<time folder>.npz`); None if missing."""
    z = Path(release_root) / (session + ".zip")
    if not z.exists():
        return None
    with zipfile.ZipFile(z) as zf:
        try:
            return np.load(io.BytesIO(zf.read(time_dir + ".npz")))
        except KeyError:
            return None


# --------------------------------------------------------------------------------------
# The ego trajectory of a recording
# --------------------------------------------------------------------------------------
def _bearing(a, b, min_dist):
    """Compass bearing a -> b in degrees [0, 360) (0 = north, E/N coordinates); None if closer than min_dist."""
    d = np.asarray(b) - np.asarray(a)
    return float(np.degrees(np.arctan2(d[0], d[1])) % 360.0) if np.hypot(*d) > min_dist else None


class EgoPath:
    """Ego trajectory of one recording in UTM metres (E, N), as functions of video time: the estimated one
    (`predicted`) and its road-snapped version (`map_matched`, only if `route_ok`)."""

    def __init__(self, npz, utm_crs):
        fid, fps = np.asarray(npz["frame_ids"], float), float(npz["extraction_fps"])
        t = (fid - 1.0) / fps                                    # keyframes are irregular in time (0.1-1.1 s apart)
        P = npz["poses"]
        keep = np.concatenate([[True], np.diff(t) > 1e-6])
        self.t, self.t_first, self.t_last = t[keep], t[keep][0], t[keep][-1]
        self.fE = PchipInterpolator(self.t, P[keep, 0, 3])
        self.fN = PchipInterpolator(self.t, P[keep, 2, 3])
        self.route = wkt.loads(str(npz["route_wkt"])) if "route_wkt" in npz else None
        self.route_ok = False
        if self.route is not None and "snapped" in npz and not self.route.is_empty:
            s = np.array([self.route.project(shapely.Point(x, y)) for x, y in np.asarray(npz["snapped"])[keep]])
            mono = np.maximum.accumulate(s)
            self.route_ok = float((mono - s).max()) < 5.0       # a reversal breaks "arc length grows with time"
            self.fS = PchipInterpolator(self.t, mono)
        self.to_ll = Transformer.from_crs(utm_crs, "EPSG:4326", always_xy=True)

    def predicted(self, tau):
        """Estimated positions (N, 2) at video times `tau`."""
        return np.column_stack([self.fE(tau), self.fN(tau)])

    def map_matched(self, tau):
        """Road-snapped positions (N, 2) at video times `tau`."""
        s = np.clip(self.fS(tau), 0.0, self.route.length)
        return np.array([self.route.interpolate(v).coords[0] for v in s])

    def route_heading(self, t0, half_window_m=4.0):
        """Compass bearing of the route around the position at time t0."""
        s = float(np.clip(self.fS(t0), 0.0, self.route.length))
        a = self.route.interpolate(max(0.0, s - half_window_m)).coords[0]
        b = self.route.interpolate(min(self.route.length, s + half_window_m)).coords[0]
        return _bearing(a, b, 0.5)

    def map_matched_heading(self, t0):
        """Direction of travel of the map-matched path itself over t0 +- 0.5 s (the route tangent is wrong at corners:
        a window straddling a sharp vertex points between the old and the new road direction)."""
        ta, tb = max(self.t_first, t0 - 0.5), min(self.t_last, t0 + 0.5)
        a, b = self.map_matched(np.array([ta, tb]))
        return _bearing(a, b, 1.0)

    def predicted_heading(self, t0):
        """Direction of the estimated motion over t0 +- 0.5 s; None when (almost) standing still."""
        a, b = self.predicted(np.array([max(self.t_first, t0 - 0.5), min(self.t_last, t0 + 0.5)]))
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
_STATE = {}      # per worker process: renderer, place index, roundabout ids


def _init_worker(osm_data, res, places, roundabouts):
    _STATE["renderer"] = MapRenderer(osm_data, res=res)
    _STATE["places"] = PlaceIndex(places) if places else None
    _STATE["roundabouts"] = load_roundabout_ids(roundabouts) if roundabouts else None


def _encode_webp(img_bgr) -> bytes:
    """Lossless webp encoding of one map image (about half the size of png for these flat-colour maps)."""
    return cv2.imencode(".webp", img_bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes()     # 101 = lossless


def process_recording(row, segments, opts, files, texts):
    """Render every segment of one recording. -> (index records, skip Counter, unplottable records). Encoded images are
    appended to `files` as (zip entry name, bytes), the route descriptions to `texts`."""
    renderer = _STATE["renderer"]
    skipped, records, unplottable = collections.Counter(), [], []
    session_rel, time_dir = recording_files(row["recording"])
    npz = load_trajectory(opts["release_root"], session_rel, time_dir)
    if npz is None:
        skipped["no_result"] += 1
        return records, skipped, unplottable
    try:
        ego = EgoPath(npz, CRS.from_epsg(int(npz["utm_epsg"])))
    except Exception:                                            # no UTM zone / degenerate route
        skipped["bad_result"] += 1
        return records, skipped, unplottable
    option = opts["path"]
    if option == "map_matched" and not ego.route_ok:
        skipped["no_usable_route"] += 1
        return records, skipped, unplottable

    n_made = 0
    for seg in segments:
        if n_made >= opts["max_per_recording"]:
            break
        t0 = float(seg["start_s"])                               # start frame of the segment, on the video's own clock
        hz = opts["horizon"]
        if t0 < ego.t_first - 1e-6 or t0 + hz > ego.t_last + 1e-6:
            skipped["outside_pose_range"] += 1                   # the poses do not cover the segment's window
            continue
        tau = t0 + np.linspace(0.0, hz, int(round(hz * TICKS_PER_S)) + 1)
        err_mean = err_max = None
        lon_s, lat_s = ego.to_ll.transform(*ego.predicted(tau[:1])[0])
        if not renderer.has_data(lat_s, lon_s):                  # before the gate: not-prepared is not a bad fit
            skipped["no_map_data"] += 1
            continue
        if opts["gate_mean"] > 0:
            if not ego.route_ok:
                skipped["unplottable_no_route"] += 1
                unplottable.append(dict(recording=row["recording"], sample_id=seg["sample_id"], t0_s=round(t0, 2),
                                        reason="no_usable_route"))
                continue
            d = np.hypot(*(ego.predicted(tau) - ego.map_matched(tau)).T)
            err_mean, err_max = float(d.mean()), float(d.max())
            if err_mean > opts["gate_mean"] or err_max > opts["gate_max"]:
                skipped["unplottable_snippet_error"] += 1
                unplottable.append(dict(recording=row["recording"], sample_id=seg["sample_id"], t0_s=round(t0, 2),
                                        reason="snippet_error", err_mean_m=round(err_mean, 2),
                                        err_max_m=round(err_max, 2)))
                continue
        if option == "map_matched":
            path = ego.map_matched(tau)
            # one heading source for both options (the estimated motion = where the camera actually points), so that
            # the two maps are identical and only the path differs; the map-matched path and route are fallbacks
            heading = ego.predicted_heading(t0) or ego.map_matched_heading(t0) or ego.route_heading(t0)
        else:
            path = ego.predicted(tau)
            heading = ego.predicted_heading(t0)                  # None when (almost) standing still ...
            if heading is None and ego.route_ok:
                heading = ego.route_heading(t0)                  # ... then the road direction is the best guess
        if heading is None:
            skipped["no_heading"] += 1
            continue
        name = f"{time_dir}_s{int(seg['sample_index']):04d}"     # entry names inside the session zip
        lon0, lat0 = ego.to_ll.transform(*path[0])
        length = float(np.hypot(*np.diff(path, axis=0).T).sum())
        ll = np.column_stack(ego.to_ll.transform(path[:, 0], path[:, 1]))
        trajectory = None
        if length >= 2.0:                                        # a standing car has no direction to draw
            trajectory = dict(lonlat=ll, ticks=[k for k in range(TICKS_PER_S, len(path), TICKS_PER_S)])
        o = renderer.render(lat0, lon0, heading, trajectory=trajectory, scene_only=opts["text_only"])
        if o["n_features"] == 0:
            skipped["no_map_data"] += 1
            continue
        if not opts["text_only"]:
            files.append((name + IMAGE_EXT, _encode_webp(np.ascontiguousarray(o["image"][:, :, ::-1]))))
        route = describe.describe_route(o["scene"], ll, tau - t0, _STATE["places"], _STATE["roundabouts"]) \
            if opts["text"] else None
        captions = {}
        if route is not None:
            captions = dict(caption=describe.caption(route),
                            caption_no_motion=describe.caption(route, ego_motion=False))
            texts.append(dict(name=name + IMAGE_EXT, sample_id=seg["sample_id"], **captions, **route))
        records.append(dict(
            image=f"{session_rel}.zip::{name}{IMAGE_EXT}", recording=row["recording"], sample_id=seg["sample_id"],
            sample_index=int(seg["sample_index"]), start_frame=int(seg["start_frame"]), t0_s=round(t0, 2), path=option,
            lat=lat0, lon=lon0, heading_deg=round(heading, 2), region=o["country"],
            drive_side=o["drive_side"], path_length_m=round(length, 1),
            mean_speed_kmh=round(length / hz * 3.6, 1), path_drawn=trajectory is not None,
            n_features=o["n_features"], path_turn_deg=_turn_deg(path),
            map_match_error_mean_m=(row.get("map_match_error_m") or {}).get("mean"),
            snippet_err_mean_m=None if err_mean is None else round(err_mean, 2),
            snippet_err_max_m=None if err_max is None else round(err_max, 2),
            caption=captions.get("caption"), caption_no_motion=captions.get("caption_no_motion")))
        n_made += 1
    return records, skipped, unplottable


def _write_zip(root, session_rel, entries):
    """Write `entries` ((name, data) pairs) to <root>/<session>.zip, stored; a .part file is renamed when complete, so a
    killed job never leaves a half zip."""
    zp = Path(root) / (session_rel + ".zip")
    zp.parent.mkdir(parents=True, exist_ok=True)
    part = zp.with_name(zp.name + ".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
    part.replace(zp)


def _jsonl(rows):
    return "".join(json.dumps(x) + "\n" for x in rows)


def process_session(job):
    """One whole session (all its recordings) -> one zip <out>/<session>.zip with the images, index.jsonl and
    unplottable.jsonl, and one text zip. Returns (session, n images, skip Counter, index records, unplottable
    records)."""
    opts, session_rel = job["opts"], job["session"]
    files, texts, records, unplottable, skipped = [], [], [], [], collections.Counter()
    for row, segments in job["recordings"]:
        r, sk, u = process_recording(row, segments, opts, files, texts)
        records += r
        unplottable += u
        skipped.update(sk)
    if files or texts:
        no_caption = [{k: v for k, v in r.items() if k not in describe.CAPTION_KEYS} for r in records]
        if opts["text_only"]:                               # --out is the text folder
            _write_zip(opts["out"], session_rel, [("index.jsonl", _jsonl(records)),
                                                  ("unplottable.jsonl", _jsonl(unplottable)),
                                                  ("text.jsonl", _jsonl(texts))])
        else:
            if opts["text"]:                                # text first: a session is done once its images are in place
                _write_zip(opts["text_out"], session_rel, [("index.jsonl", _jsonl(records)),
                                                           ("text.jsonl", _jsonl(texts))])
            _write_zip(opts["out"], session_rel, files + [("index.jsonl", _jsonl(no_caption)),
                                                          ("unplottable.jsonl", _jsonl(unplottable))])
    return session_rel, len(records), skipped, records, unplottable


# --------------------------------------------------------------------------------------
# Selection of the work and command line
# --------------------------------------------------------------------------------------
def _select_recordings(a):
    """Placed recordings (restricted by --countries), in a stable hash order, cut to --limit-clips."""
    rows = [json.loads(line) for line in open(a.recordings)]
    rows = [r for r in rows if r["status"] == "placed"]
    if a.countries:
        prefixes = tuple(f"{c}/" for c in a.countries)
        rows = [r for r in rows if r["recording"].startswith(prefixes)]
    # a hash order instead of a shuffle: the selection does not change when other recordings are added
    rows.sort(key=lambda r: hashlib.sha1(f"{a.seed}:{r['recording']}".encode()).hexdigest())
    return rows[:a.limit_clips] if a.limit_clips else rows


def _segments_by_recording(a, recordings):
    """{recording path: [segment dicts]} from the segment manifest, for the given recordings."""
    cols = ["sample_id", "source_video_path", "sample_index", "start_frame", "start_s"]
    t = pq.read_table(a.samples, columns=cols)
    wanted = {r["recording"] for r in recordings}
    by = collections.defaultdict(list)
    for sid, vp, si, sf, ss in zip(*(t[c].to_pylist() for c in cols)):
        rec = vp.replace(a.dataset_root.rstrip("/") + "/", "", 1)
        if rec in wanted:
            by[rec].append(dict(sample_id=sid, sample_index=si, start_frame=sf, start_s=ss))
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm-data", required=True, help="prepared map root (renderer prepare; needs _regions.json)")
    ap.add_argument("--out", required=True, help="output root (one zip per session plus index/unplottable/done files)")
    ap.add_argument("--path", choices=["map_matched", "predicted"], default="predicted")
    ap.add_argument("--recordings", default=f"{RELEASE_ROOT}/recordings.jsonl",
                    help="recordings.jsonl of the ego-trajectory export (only the placed recordings are used)")
    ap.add_argument("--samples", default=SEGMENT_MANIFEST,
                    help="segment manifest: one row per 5 s segment; the map is drawn at each row's start frame")
    ap.add_argument("--dataset-root", default=DATASET_ROOT)
    ap.add_argument("--release-root", default=RELEASE_ROOT, help="folder with the release session zips")
    ap.add_argument("--countries", nargs="*", help="e.g. Switzerland Japan 'United States'")
    ap.add_argument("--limit-clips", type=int, help="process only the first N recordings (in seeded hash order)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the stable recording order used by --limit-clips")
    ap.add_argument("--max-snippet-error-m", type=float, default=MAP_IMAGES.max_mean_deviation_m,
                    help="mean estimated-vs-map-matched distance over the drawn 5 s above which a segment is skipped "
                         "(<= 0 disables the gate)")
    ap.add_argument("--max-snippet-max-error-m", type=float, default=MAP_IMAGES.max_max_deviation_m,
                    help="same, for the maximum distance")
    ap.add_argument("--horizon", type=float, default=MAP_IMAGES.horizon_s, help="seconds of path")
    ap.add_argument("--max-per-clip", type=int, default=100, help="maximum number of images per recording")
    ap.add_argument("--res", type=float, default=MAP_IMAGES.resolution_m_per_px, help="map resolution in m/pixel")
    ap.add_argument("--workers", type=int, default=8, help="worker processes (each loads its own MapRenderer)")
    ap.add_argument("--places", help="places parquet of road_topology.places for the city in the text "
                                     "(default: <osm-data>/_places.parquet if it exists)")
    ap.add_argument("--roundabouts", help="roundabout way ids of road_topology.places for the text "
                                          "(default: <osm-data>/_roundabout_ways.parquet if it exists)")
    ap.add_argument("--text-only", action="store_true",
                    help="write only the route text (text.jsonl in every zip, captions in the index), no images")
    ap.add_argument("--no-text", action="store_true", help="skip the route descriptions")
    ap.add_argument("--text-out", help="where the route text goes (default: --out with maps_ replaced by text_, else "
                                       "<out>_text); with --text-only it is --out")
    ap.add_argument("--format", choices=["webp"], default="webp", help="lossless image format inside the zips")
    ap.add_argument("--shard", default="0/1",
                    help="i/N: process only sessions with hash(session) %% N == i (Slurm array)")
    ap.add_argument("--overwrite", action="store_true", help="redo sessions that are already in done_sessions*.txt")
    a = ap.parse_args()
    if a.text_only and a.no_text:
        ap.error("--text-only and --no-text exclude each other")

    rows = _select_recordings(a)
    by = _segments_by_recording(a, rows)
    n_segments = sum(len(v) for v in by.values())
    print(f"{len(rows)} recordings selected -> {n_segments} segments in {a.samples}; path={a.path}; "
          f"horizon={a.horizon}s", flush=True)

    def lookup(flag, name):
        return flag or (str(Path(a.osm_data) / name) if (Path(a.osm_data) / name).exists() else None)
    places, roundabouts = lookup(a.places, "_places.parquet"), lookup(a.roundabouts, "_roundabout_ways.parquet")
    print(f"route text: places {places or 'none (country only)'}; "
          f"roundabouts {roundabouts or 'none (not recognised)'}", flush=True)
    out = Path(a.out)
    text_out = out if a.text_only else Path(a.text_out) if a.text_out else out.with_name(
        out.name.replace("maps_", "text_", 1) if out.name.startswith("maps_") else out.name + "_text")
    out.mkdir(parents=True, exist_ok=True)
    if not a.no_text and not a.text_only:
        text_out.mkdir(parents=True, exist_ok=True)
    opts = dict(text_out=str(text_out), path=a.path, out=a.out, release_root=a.release_root, horizon=a.horizon,
                gate_mean=a.max_snippet_error_m, gate_max=a.max_snippet_max_error_m, max_per_recording=a.max_per_clip,
                text=not a.no_text, text_only=a.text_only)
    # one job per session: all selected recordings of a session together (one zip per session)
    by_session = collections.defaultdict(list)
    for r in rows:
        segments = sorted(by.get(r["recording"], []), key=lambda x: x["sample_index"])
        if segments:
            by_session[recording_files(r["recording"])[0]].append((r, segments))
    si, sn = (int(v) for v in a.shard.split("/"))
    tag = "" if sn == 1 else f".shard{si}of{sn}"
    sessions = sorted(k for k in by_session if int(hashlib.sha1(k.encode()).hexdigest(), 16) % sn == si)
    done_file = Path(a.out) / f"done_sessions{tag}.txt"
    done = set(done_file.read_text().split("\n")) if done_file.exists() and not a.overwrite else set()
    jobs = [dict(session=k, recordings=by_session[k], opts=opts) for k in sessions if k not in done]
    print(f"shard {si}/{sn}: {len(sessions)} sessions, {len(done & set(sessions))} already done, "
          f"{len(jobs)} to do", flush=True)

    skipped, n_img = collections.Counter(), 0
    text_index = None if a.text_only or a.no_text else open(text_out / f"index{tag}.jsonl", "a")
    pool = mp.Pool(a.workers, initializer=_init_worker, initargs=(a.osm_data, a.res, places, roundabouts))
    with open(out / f"index{tag}.jsonl", "a") as index, open(Path(a.out) / f"unplottable{tag}.jsonl", "a") as unplot, \
            open(done_file, "a") as donef, pool:
        for i, (sess, n, sk, recs, unp) in enumerate(pool.imap_unordered(process_session, jobs, chunksize=1), 1):
            skipped.update(sk)
            for u in unp:
                unplot.write(json.dumps(u) + "\n")
            for rec in recs:
                if text_index is not None:
                    text_index.write(json.dumps(rec) + "\n")
                    rec = {k: v for k, v in rec.items() if k not in describe.CAPTION_KEYS}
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
    where = "" if a.no_text or a.text_only else f", route text in {text_out}"
    print(f"done: {n_img} images in {a.out}{where}; skip reasons: {dict(skipped)}")


if __name__ == "__main__":
    main()
