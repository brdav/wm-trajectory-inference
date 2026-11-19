#!/usr/bin/env python3
"""Hours of front-camera footage per country, with the country taken from the GPS position of each recording, not from the
collection folder it is stored in (the folder label is sometimes wrong).

For every recording (front video):
  * duration  : native front-camera file duration (ffprobe, else OpenCV frame count / fps)
  * GPS country: median position of the valid fixes of the sensor csv next to the video -> country code by an offline
                 nearest-place lookup (`reverse_geocoder`, GeoNames; pip install reverse_geocoder pycountry)
  * folder country: first path component under the dataset root (the label that is sometimes wrong)
Recordings without a valid GPS fix get gps_country = "" and are reported as `no_gps` (they count under their folder label only).

Recordings come from --recordings (a .txt with one video path per line, or a .csv/.parquet with a column `clip_id` or
`source_video_path`). Pass the deduplicated list of recordings to match the dataset census; the default is every unique
`source_video_path` of the sample manifest, which still contains the duplicates.

--dedup-csv traj_decisions.csv (processed_datasets/natix/anchors/) keeps only the rows with an empty `dup_of`, i.e. the recordings
of the dataset after the removal of duplicates (107,267).
--polygons <ne_10m_admin_0_countries.geojson> (Natural Earth) decides the country by point-in-polygon instead of the nearest-place
lookup (which e.g. puts Rome in the Holy See); a position outside every polygon within ~5 km (sea) gets no country.

Output (--out-dir):
  recordings.csv        one row per recording: path, folder_country, gps_country, lat, lon, hours, status
  hours_per_country.csv by GPS country: recordings, hours, and the hours that the folder label gave to the same country
  confusion.csv         folder_country x gps_country hours, only where they differ (where the folder label is wrong)

  python scripts/tools/hours_per_country.py --out-dir <dir> [--recordings <list>] [--workers 32] [--limit 200]

Caveat: the lookup returns the country of the nearest place of the GeoNames table, so within a few km of a border a recording can
get the neighbouring country; Puerto Rico and Liechtenstein come out as their own codes (PR, LI), as in the dataset census.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(os.environ.get("REPO_DIR", Path(__file__).resolve().parents[2]))     # a checkout with vggt_slam/paths.py
sys.path.insert(0, str(REPO))
from vggt_slam.paths import DATASET_ROOT, SAMPLE_MANIFEST  # noqa: E402


def read_recordings(path):
    if path is None:
        import pyarrow.parquet as pq
        col = pq.read_table(SAMPLE_MANIFEST, columns=["source_video_path"]).column("source_video_path").to_pylist()
        return sorted(set(col))
    p = Path(path)
    if p.suffix == ".txt":
        return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    if p.suffix == ".parquet":
        import pyarrow.parquet as pq
        t = pq.read_table(p)
        key = "clip_id" if "clip_id" in t.column_names else "source_video_path"
        return sorted(set(t.column(key).to_pylist()))
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    key = "clip_id" if "clip_id" in rows[0] else "source_video_path"
    return sorted({r[key] for r in rows})


def folder_country(video, root):
    rel = Path(video).relative_to(root).parts if str(video).startswith(root) else Path(video).parts
    return rel[0] if rel else ""


def duration_s(video):
    if shutil.which("ffprobe"):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
                             capture_output=True, text=True)
        try:
            return float(json.loads(out.stdout)["format"]["duration"])
        except (KeyError, ValueError, json.JSONDecodeError):
            pass
    import cv2
    cap = cv2.VideoCapture(str(video))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n / fps if n > 0 and fps > 0 else float("nan")


def median_position(csv_path):
    """(lat, lon) median of the valid fixes of a natix sensor log, or None."""
    try:
        with open(csv_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("GPS_latitude_deg", "na") != "na" and r.get("GPS_longitude_deg", "na") != "na"]
    except OSError:
        return None
    if not rows:
        return None
    lat = np.array([float(r["GPS_latitude_deg"]) for r in rows])
    lon = np.array([float(r["GPS_longitude_deg"]) for r in rows])
    ok = (np.abs(lat) <= 90) & (np.abs(lon) <= 180) & ~((lat == 0) & (lon == 0))
    return (float(np.median(lat[ok])), float(np.median(lon[ok]))) if ok.any() else None


def probe(video):
    d = duration_s(video)
    pos = median_position(Path(video).with_suffix(".csv"))
    return video, d, pos


RENAME = {"United States of America": "United States", "Czech Republic": "Czechia", "Republic of Serbia": "Serbia"}


def polygon_countries(points, geojson, max_off_deg=0.05):
    """Country name of each (lat, lon): the Natural Earth polygon that contains it, else the nearest one within max_off_deg
    (~5 km: GPS fixes on a pier, a ferry or the coast), else ""."""
    import shapely
    from shapely.geometry import shape
    from shapely.strtree import STRtree
    feats = json.load(open(geojson))["features"]
    geoms = [shape(f["geometry"]) for f in feats]
    names = [RENAME.get(f["properties"].get("NAME_EN") or f["properties"]["NAME"], f["properties"].get("NAME_EN") or f["properties"]["NAME"]) for f in feats]
    tree = STRtree(geoms)
    pts = shapely.points([lon for _, lon in points], [lat for lat, _ in points])
    out = [""] * len(points)
    inside = tree.query(pts, predicate="within")                  # (2, n): point index, polygon index
    for i, j in zip(*inside):
        out[i] = names[j]
    for i in [k for k, n in enumerate(out) if not n]:
        j = tree.nearest(pts[i])
        if shapely.distance(pts[i], geoms[j]) <= max_off_deg:
            out[i] = names[j]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--recordings")
    ap.add_argument("--dataset-root", default=DATASET_ROOT)
    ap.add_argument("--dedup-csv", help="traj_decisions.csv: keep the recordings with an empty dup_of")
    ap.add_argument("--polygons", help="Natural Earth admin-0 countries GeoJSON: point-in-polygon instead of the nearest-place lookup")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, help="only the first N recordings (test run)")
    a = ap.parse_args()

    videos = read_recordings(a.recordings)[: a.limit]
    videos = [v if os.path.isabs(v) else os.path.join(a.dataset_root, v) for v in videos]     # the manifest holds paths relative to the root
    if a.dedup_csv:
        with open(a.dedup_csv, newline="") as f:
            keep = {r["chunk_dir"] for r in csv.DictReader(f) if not r["dup_of"]}
        n0 = len(videos)
        videos = [v for v in videos if str(Path(v).parent.parent) in keep]        # <chunk_dir>/FRONT_FOLDER/<video>.mp4
        print(f"{n0} -> {len(videos)} recordings after removing the duplicates ({len(keep)} unique chunk_dirs in the csv)")
    print(f"{len(videos)} recordings")
    with mp.Pool(a.workers) as pool:
        probed = pool.map(probe, videos, chunksize=64)

    have = [(v, d, p) for v, d, p in probed if p is not None]
    by_video = {}
    if a.polygons:
        names = polygon_countries([p for _, _, p in have], a.polygons)
        by_video = {v: (n, p) for (v, _, p), n in zip(have, names) if n}
    else:
        import pycountry
        import reverse_geocoder as rg
        cc = rg.search([p for _, _, p in have], mode=1) if have else []     # mode 1: single process
        name = {}
        for r in cc:
            c = r["cc"]
            if c not in name:
                hit = pycountry.countries.get(alpha_2=c)
                name[c] = (hit.name if hit else c)
        by_video = {v: (name[r["cc"]], p) for (v, _, p), r in zip(have, cc)}

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, hours_gps, hours_folder, conf, n_gps = [], defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(int)
    for v, d, p in probed:
        h = d / 3600.0
        fc = folder_country(v, a.dataset_root)
        gc, pos = by_video.get(v, ("", None))
        status = "ok" if gc else "no_gps"
        if h == h:                                       # not NaN
            hours_folder[fc] += h
            if gc:
                hours_gps[gc] += h
                n_gps[gc] += 1
                conf[(fc, gc)] += h
        else:
            status = "no_duration"
        rows.append([v, fc, gc, pos[0] if pos else "", pos[1] if pos else "", f"{h:.5f}" if h == h else "", status])
    with open(out / "recordings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "folder_country", "gps_country", "lat", "lon", "hours", "status"])
        w.writerows(rows)
    with open(out / "hours_per_country.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["country", "recordings_with_gps", "hours_by_gps", "hours_by_folder_label"])
        for c in sorted(hours_gps, key=hours_gps.get, reverse=True):
            w.writerow([c, n_gps[c], f"{hours_gps[c]:.2f}", f"{hours_folder.get(c, 0.0):.2f}"])
    with open(out / "confusion.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder_country", "gps_country", "hours"])
        for (fc, gc), h in sorted(conf.items(), key=lambda kv: -kv[1]):
            if fc != gc:
                w.writerow([fc, gc, f"{h:.2f}"])
    no_gps_h = sum(float(r[5]) for r in rows if r[6] == "no_gps" and r[5])
    print(f"hours with GPS country: {sum(hours_gps.values()):.2f}; without GPS: {no_gps_h:.2f}; total by folder label: {sum(hours_folder.values()):.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
