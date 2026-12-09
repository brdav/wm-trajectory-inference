"""Write the map images and road-topology descriptions of the segments of all placed recordings.

A *recording* is one source video of about one minute, a *segment* a five-second piece of it (one row of the segment
manifest), the *ego trajectory* the path of the front camera. For the start frame t0 of every segment the map image
(`natix_reality.map_images.renderer`) is rendered centred on the vehicle, rotated so that the heading points up, with
the path driven over [t0, t0 + horizon] drawn on top. Every segment is drawn twice, with

  predicted   : the estimated ego trajectory (SLAM poses fused with GPS), interpolated over video time.
  map_matched : the road-snapped version: the arc length along the map-matched route interpolated over video time, so
                the points lie on the road centre line.

Both are drawn the same way (violet, one car wide, white halo, a dot per second, an arrowhead). The map is rotated to
the direction of the estimated motion for both and centred on the start of the path.

Consistency gate: over the five seconds that are drawn, the estimated and the map-matched positions are compared at the
same times. If their mean (or maximum) distance exceeds the threshold (6 / 12 m, see natix_reality/config.py), the
segment is skipped as unplottable: no image is written and the segment is recorded in unplottable.jsonl with its
errors. A recording whose route cannot be used for the check (for example after a reversal) is unplottable as well.

Road-topology description (natix_reality.road_topology.describe): for every estimated-path image the location, driving
side and the road along the path with the controls and junctions ahead, as a structured record and as sentences
(`caption`, which says nothing about the motion of the ego vehicle).

Output under --out:
  maps_predicted/, maps_map_matched/   one zip per session, <Country>/[<State>/]<date>/<session>.zip, holding the images
                                       `<HH-MM-SS>_s<segment index>.webp` (lossless) plus index.jsonl and
                                       unplottable.jsonl of that session; at the top index*.jsonl (one line per image)
                                       and unplottable*.jsonl
  text_predicted/                      the same layout with text.jsonl and index.jsonl in every zip
  done_sessions*.txt                   a session listed here is skipped on re-runs (--overwrite redoes them); for Slurm
                                       arrays --shard i/N makes every shard write its own *.shard<i>of<N> files.

The map data must be prepared (`python -m natix_reality.map_images.renderer prepare ...`, with the `regions` step for
_regions.json). Segments whose position has no prepared data are counted and skipped.

  python -m natix_reality.map_images.run --osm-data <prepared root> --out <dir> \\
      --countries Switzerland --limit-recordings 50 --workers 16
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import multiprocessing as mp
import zipfile
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np
import shapely
from pyproj import CRS, Transformer
from scipy.interpolate import PchipInterpolator
from shapely import wkt

from natix_reality.config import MAP_IMAGES
from natix_reality.map_images.renderer import MapRenderer
from natix_reality.paths import DATASET_ROOT, MAP_IMAGES_ROOT, OSM_DATA, SEGMENT_MANIFEST, TRAJ_ROOT, recordings_file
from natix_reality.road_topology import describe
from natix_reality.road_topology.places import PlaceIndex, load_roundabout_ids
from natix_reality.segments import read_segments

TICKS_PER_S = 10  # path points per second; one marker dot per second
IMAGE_EXT = ".webp"
PATHS = ("predicted", "map_matched")      # the two paths drawn; the descriptions are those of the first


# --------------------------------------------------------------------------------------
# Locating and loading a recording
# --------------------------------------------------------------------------------------
def recording_files(recording: str):
    """(session, time folder) of a recording path `<session>/<HH-MM-SS>/FRONT_FOLDER/<video>.mp4`."""
    parts = Path(recording).parts
    return "/".join(parts[:-3]), parts[-3]


def load_trajectory(traj_root: str, session: str, time_dir: str):
    """The released trajectory of a recording (`<traj_root>/<session>.zip`, member `<time folder>.npz`); None if
    missing."""
    z = Path(traj_root) / (session + ".zip")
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


def _init_worker(osm_data, res, places, roundabouts, traj_root):
    _STATE["traj_root"] = traj_root
    _STATE["renderer"] = MapRenderer(osm_data, res=res)
    _STATE["places"] = PlaceIndex(places) if places else None
    _STATE["roundabouts"] = load_roundabout_ids(roundabouts) if roundabouts else None


def _encode_webp(img_bgr) -> bytes:
    """Lossless webp encoding of one map image (about half the size of png for these flat-colour maps)."""
    return cv2.imencode(".webp", img_bgr, [cv2.IMWRITE_WEBP_QUALITY, 101])[1].tobytes()     # 101 = lossless


def _draw_one(renderer, ego, option, tau, heading):
    """Render the map image of one segment with the `option` path. -> (render result, path, trajectory, lon/lat of the
    path, (start lat, start lon, path length))."""
    path = ego.map_matched(tau) if option == "map_matched" else ego.predicted(tau)
    ll = np.column_stack(ego.to_ll.transform(path[:, 0], path[:, 1]))
    length = float(np.hypot(*np.diff(path, axis=0).T).sum())
    trajectory = None
    if length >= 2.0:                                            # a standing car has no direction to draw
        trajectory = dict(lonlat=ll, ticks=[k for k in range(TICKS_PER_S, len(path), TICKS_PER_S)])
    lon0, lat0 = ego.to_ll.transform(*path[0])
    return renderer.render(lat0, lon0, heading, trajectory=trajectory), path, trajectory, ll, (lat0, lon0, length)


def process_recording(row, segments, files, texts):
    """Render every segment of one recording, once with each path. -> ({path: index records}, skip Counter,
    unplottable records). Encoded images are appended to `files[path]` as (zip entry name, bytes), the route
    descriptions (those of the estimated path) to `texts`."""
    renderer = _STATE["renderer"]
    skipped, records, unplottable = collections.Counter(), {p: [] for p in PATHS}, []
    session_rel, time_dir = recording_files(row["recording"])
    npz = load_trajectory(_STATE["traj_root"], session_rel, time_dir)
    if npz is None:
        skipped["no_result"] += 1
        return records, skipped, unplottable
    try:
        ego = EgoPath(npz, CRS.from_epsg(int(npz["utm_epsg"])))
    except Exception:                                            # no UTM zone / degenerate route
        skipped["bad_result"] += 1
        return records, skipped, unplottable

    n_made = collections.Counter()
    for seg in segments:
        if all(n_made[p] >= MAP_IMAGES.max_per_recording for p in PATHS):
            break
        t0 = float(seg["start_s"])                               # start frame of the segment, on the video's own clock
        hz = MAP_IMAGES.horizon_s
        if t0 < ego.t_first - 1e-6 or t0 + hz > ego.t_last + 1e-6:
            skipped["outside_pose_range"] += 1                   # the poses do not cover the segment's window
            continue
        tau = t0 + np.linspace(0.0, hz, int(round(hz * TICKS_PER_S)) + 1)
        lon_s, lat_s = ego.to_ll.transform(*ego.predicted(tau[:1])[0])
        if not renderer.has_data(lat_s, lon_s):                  # before the gate: not-prepared is not a bad fit
            skipped["no_map_data"] += 1
            continue
        if not ego.route_ok:
            skipped["unplottable_no_route"] += 1
            unplottable.append(dict(recording=row["recording"], segment_id=seg["segment_id"], t0_s=round(t0, 2),
                                    reason="no_usable_route"))
            continue
        d = np.hypot(*(ego.predicted(tau) - ego.map_matched(tau)).T)
        err_mean, err_max = float(d.mean()), float(d.max())
        if err_mean > MAP_IMAGES.max_mean_deviation_m or err_max > MAP_IMAGES.max_max_deviation_m:
            skipped["unplottable_snippet_error"] += 1
            unplottable.append(dict(recording=row["recording"], segment_id=seg["segment_id"], t0_s=round(t0, 2),
                                    reason="snippet_error", err_mean_m=round(err_mean, 2),
                                    err_max_m=round(err_max, 2)))
            continue
        for option in PATHS:
            if n_made[option] >= MAP_IMAGES.max_per_recording:
                continue
            # one heading source for both paths (the estimated motion = where the camera actually points), so that
            # the two maps are identical and only the path differs; the route is the fallback
            heading = ego.predicted_heading(t0)                  # None when (almost) standing still ...
            if option == "map_matched" and heading is None:
                heading = ego.map_matched_heading(t0)
            if heading is None:
                heading = ego.route_heading(t0)                  # ... then the road direction is the best guess
            if heading is None:
                skipped["no_heading"] += 1
                continue
            name = f"{time_dir}_s{int(seg['segment_index']):04d}"     # entry names inside the session zip
            o, path, trajectory, ll, (lat0, lon0, length) = _draw_one(renderer, ego, option, tau, heading)
            if o["n_features"] == 0:
                skipped["no_map_data"] += 1
                continue
            files[option].append((name + IMAGE_EXT, _encode_webp(np.ascontiguousarray(o["image"][:, :, ::-1]))))
            text = None
            if option == "predicted":                            # the descriptions belong to the estimated path
                route = describe.describe_route(o["scene"], ll, tau - t0, _STATE["places"], _STATE["roundabouts"])
                if route is not None:
                    text = describe.caption(route)
                    texts.append(dict(name=name + IMAGE_EXT, segment_id=seg["segment_id"], caption=text, **route))
            records[option].append(dict(
                image=f"{session_rel}.zip::{name}{IMAGE_EXT}", recording=row["recording"],
                segment_id=seg["segment_id"], segment_index=int(seg["segment_index"]),
                start_frame=int(seg["start_frame"]), t0_s=round(t0, 2), path=option,
                lat=lat0, lon=lon0, heading_deg=round(heading, 2), region=o["country"],
                drive_side=o["drive_side"], path_length_m=round(length, 1),
                mean_speed_kmh=round(length / hz * 3.6, 1), path_drawn=trajectory is not None,
                n_features=o["n_features"], path_turn_deg=_turn_deg(path),
                map_match_error_mean_m=(row.get("map_match_error_m") or {}).get("mean"),
                snippet_err_mean_m=round(err_mean, 2),
                snippet_err_max_m=round(err_max, 2),
                caption=text))
            n_made[option] += 1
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
    """One whole session (all its recordings) -> one zip <out>/maps_<path>/<session>.zip per path with the images,
    index.jsonl and unplottable.jsonl, and one text zip. Returns (session, n images, skip Counter, index records of
    the maps, unplottable records)."""
    out, session_rel = job["out"], job["session"]
    files, texts = {p: [] for p in PATHS}, []
    records, unplottable, skipped = {p: [] for p in PATHS}, [], collections.Counter()
    for row, segments in job["recordings"]:
        r, sk, u = process_recording(row, segments, files, texts)
        for p in PATHS:
            records[p] += r[p]
        unplottable += u
        skipped.update(sk)
    if any(files.values()):
        # text first: a session is done once its images are in place
        _write_zip(Path(out) / f"text_{PATHS[0]}", session_rel, [("index.jsonl", _jsonl(records[PATHS[0]])),
                                                                 ("text.jsonl", _jsonl(texts))])
        for p in PATHS:
            no_caption = [{k: v for k, v in r.items() if k != "caption"} for r in records[p]]
            _write_zip(Path(out) / f"maps_{p}", session_rel, files[p] + [("index.jsonl", _jsonl(no_caption)),
                                                                         ("unplottable.jsonl", _jsonl(unplottable))])
    return session_rel, sum(len(v) for v in records.values()), skipped, records, unplottable


# --------------------------------------------------------------------------------------
# Selection of the work and command line
# --------------------------------------------------------------------------------------
def _select_recordings(a):
    """Placed recordings (restricted by --countries), in a stable hash order, cut to --limit-recordings."""
    rows = [json.loads(line) for line in open(a.recordings)]
    rows = [r for r in rows if r["status"] == "placed"]
    if a.countries:
        prefixes = tuple(f"{c}/" for c in a.countries)
        rows = [r for r in rows if r["recording"].startswith(prefixes)]
    # a hash order instead of a shuffle: the selection does not change when other recordings are added
    rows.sort(key=lambda r: hashlib.sha1(r["recording"].encode()).hexdigest())
    return rows[:a.limit_recordings] if a.limit_recordings else rows


def _segments_by_recording(a, recordings):
    """{recording path: [segment dicts]} from the segment manifest, for the given recordings."""
    wanted = {r["recording"] for r in recordings}
    by = collections.defaultdict(list)
    for seg in read_segments(a.segments):
        rec = seg["video"].replace(a.dataset_root.rstrip("/") + "/", "", 1)
        if rec in wanted:
            by[rec].append({k: v for k, v in seg.items() if k != "video"})
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm-data", default=OSM_DATA, help="prepared map root (renderer prepare; needs _regions.json)")
    ap.add_argument("--out", default=MAP_IMAGES_ROOT,
                    help="output root: maps_predicted/, maps_map_matched/ and text_predicted/ go here")
    ap.add_argument("--recordings", default=recordings_file(TRAJ_ROOT),
                    help="recordings.jsonl of the ego-trajectory export (only the placed recordings are used)")
    ap.add_argument("--segments", default=SEGMENT_MANIFEST,
                    help="segment manifest: one row per 5 s segment; the map is drawn at each row's start frame")
    ap.add_argument("--dataset-root", default=DATASET_ROOT)
    ap.add_argument("--traj-root", default=TRAJ_ROOT, help="folder with the session zips (the released members)")
    ap.add_argument("--countries", nargs="*", help="e.g. Switzerland Japan 'United States'")
    ap.add_argument("--limit-recordings", type=int, help="process only the first N recordings (in a stable hash order)")
    ap.add_argument("--workers", type=int, default=8, help="worker processes (each loads its own MapRenderer)")
    ap.add_argument("--shard", default="0/1",
                    help="i/N: process only sessions with hash(session) %% N == i (Slurm array)")
    ap.add_argument("--overwrite", action="store_true", help="redo sessions that are already in done_sessions*.txt")
    a = ap.parse_args()

    rows = _select_recordings(a)
    by = _segments_by_recording(a, rows)
    n_segments = sum(len(v) for v in by.values())
    print(f"{len(rows)} recordings selected -> {n_segments} segments in {a.segments}; "
          f"horizon={MAP_IMAGES.horizon_s}s", flush=True)

    def lookup(name):
        return str(Path(a.osm_data) / name) if (Path(a.osm_data) / name).exists() else None
    places, roundabouts = lookup("_places.parquet"), lookup("_roundabout_ways.parquet")
    print(f"route text: places {places or 'none (country only)'}; "
          f"roundabouts {roundabouts or 'none (not recognised)'}", flush=True)
    out = Path(a.out)
    folders = {p: out / f"maps_{p}" for p in PATHS}
    text_dir = out / f"text_{PATHS[0]}"
    for d in (*folders.values(), text_dir):
        d.mkdir(parents=True, exist_ok=True)
    # one job per session: all selected recordings of a session together (one zip per session and folder)
    by_session = collections.defaultdict(list)
    for r in rows:
        segments = sorted(by.get(r["recording"], []), key=lambda x: x["segment_index"])
        if segments:
            by_session[recording_files(r["recording"])[0]].append((r, segments))
    si, sn = (int(v) for v in a.shard.split("/"))
    tag = "" if sn == 1 else f".shard{si}of{sn}"
    sessions = sorted(k for k in by_session if int(hashlib.sha1(k.encode()).hexdigest(), 16) % sn == si)
    done_file = out / f"done_sessions{tag}.txt"
    done = set(done_file.read_text().split("\n")) if done_file.exists() and not a.overwrite else set()
    jobs = [dict(session=k, recordings=by_session[k], out=str(out)) for k in sessions if k not in done]
    print(f"shard {si}/{sn}: {len(sessions)} sessions, {len(done & set(sessions))} already done, "
          f"{len(jobs)} to do", flush=True)

    skipped, n_img = collections.Counter(), 0
    pool = mp.Pool(a.workers, initializer=_init_worker,
                   initargs=(a.osm_data, MAP_IMAGES.resolution_m_per_px, places, roundabouts, a.traj_root))
    with ExitStack() as stack:
        index = {p: stack.enter_context(open(folders[p] / f"index{tag}.jsonl", "a")) for p in PATHS}
        unplot = {p: stack.enter_context(open(folders[p] / f"unplottable{tag}.jsonl", "a")) for p in PATHS}
        text_index = stack.enter_context(open(text_dir / f"index{tag}.jsonl", "a"))
        donef = stack.enter_context(open(done_file, "a"))
        stack.enter_context(pool)
        for i, (sess, n, sk, recs, unp) in enumerate(pool.imap_unordered(process_session, jobs, chunksize=1), 1):
            skipped.update(sk)
            for p in PATHS:
                for u in unp:
                    unplot[p].write(json.dumps(u) + "\n")
                for rec in recs[p]:
                    if p == PATHS[0]:
                        text_index.write(json.dumps(rec) + "\n")
                    index[p].write(json.dumps({k: v for k, v in rec.items() if k != "caption"}) + "\n")
            donef.write(sess + "\n")                        # after the zips are in place: safe to resume from this file
            for f in (*index.values(), *unplot.values(), text_index, donef):
                f.flush()
            n_img += n
            if i % 25 == 0 or i == len(jobs):
                print(f"  sessions {i}/{len(jobs)}  images {n_img}  skipped {dict(skipped)}", flush=True)
    print(f"done: {n_img} images in {out} ({', '.join(f.name for f in folders.values())}, {text_dir.name}); "
          f"skip reasons: {dict(skipped)}")


if __name__ == "__main__":
    main()
