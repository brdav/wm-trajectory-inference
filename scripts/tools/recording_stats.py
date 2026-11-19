#!/usr/bin/env python3
"""Census of the source recordings (appendix "Source videos"): number, duration, camera files and front-camera resolution, and the
vehicle model of the trip, over the recordings that remain after the removal of duplicates.

A recording is one <session>/<HH-MM-SS>/ folder. Its recordings are those of traj_decisions.csv (processed_datasets/natix/anchors/)
with an empty `dup_of`. For each one:
  * camera files : the *_FOLDER/*.mp4 present (FRONT, LEFT, RIGHT, REAR, ... ), and the cameras that mapping.txt declares
  * front video  : width, height, fps and duration from the container (OpenCV)
  * vehicle      : vehicle_make / vehicle_model of the FIXED_METADATA.json of the session (one level above the recording)

  python scripts/tools/recording_stats.py --decisions <traj_decisions.csv> --out-dir <dir> [--workers 64] [--limit 500]

Writes recordings.csv (one row per recording) and summary.json (the numbers of the paper).
"""
import argparse
import collections
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

_meta = {}


def session_meta(session):
    if session not in _meta:
        try:
            d = json.load(open(os.path.join(session, "FIXED_METADATA.json")))
            _meta[session] = (d.get("vehicle_make"), d.get("vehicle_model"), d.get("frame_width"), d.get("frame_height"))
        except (OSError, ValueError):
            _meta[session] = (None, None, None, None)
    return _meta[session]


def probe(clip_dir):
    import cv2
    cams = []
    try:
        for d in sorted(os.listdir(clip_dir)):
            if d.endswith("_FOLDER") and any(f.endswith(".mp4") for f in os.listdir(os.path.join(clip_dir, d))):
                cams.append(d[: -len("_FOLDER")])
    except OSError:
        pass
    declared = ""
    try:
        declared = ",".join(sorted(ln.split(":")[0].strip() for ln in open(os.path.join(clip_dir, "mapping.txt")) if ":" in ln))
    except OSError:
        pass
    w = h = fps = dur = float("nan")
    front = next(iter(Path(clip_dir, "FRONT_FOLDER").glob("*.mp4")), None)
    if front is not None:
        cap = cv2.VideoCapture(str(front))
        w, h, fps, n = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT), cap.get(cv2.CAP_PROP_FPS),
                        cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        dur = n / fps if fps > 0 and n > 0 else float("nan")
    make, model, mw, mh = session_meta(os.path.dirname(clip_dir))
    return dict(clip_dir=clip_dir, cameras=",".join(cams), n_cameras=len(cams), declared=declared, width=w, height=h, fps=fps,
                duration_s=dur, vehicle_make=make, vehicle_model=model, meta_w=mw, meta_h=mh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decisions", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    with open(a.decisions, newline="") as f:
        dirs = sorted({r["chunk_dir"] for r in csv.DictReader(f) if not r["dup_of"]})[: a.limit]
    print(len(dirs), "recordings")
    with mp.Pool(a.workers) as pool:
        rows = pool.map(probe, dirs, chunksize=64)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "recordings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    dur = np.array([r["duration_s"] for r in rows], float)
    dur = dur[~np.isnan(dur)]
    fps = np.array([r["fps"] for r in rows], float)
    s = dict(
        recordings=len(rows),
        duration_s=dict(n=int(dur.size), mean=float(dur.mean()), median=float(np.median(dur)), min=float(dur.min()), max=float(dur.max()),
                        total_h=float(dur.sum() / 3600)),
        fps_median=float(np.nanmedian(fps)),
        n_cameras=dict(collections.Counter(r["n_cameras"] for r in rows)),
        camera_sets=dict(collections.Counter(r["cameras"] for r in rows).most_common(15)),
        declared_sets=dict(collections.Counter(r["declared"] for r in rows).most_common(15)),
        front_resolution=dict(collections.Counter(f"{int(r['width'])}x{int(r['height'])}" for r in rows if r["width"] == r["width"]).most_common(10)),
        vehicle=dict(collections.Counter(f"{r['vehicle_make']} {r['vehicle_model']}" for r in rows).most_common(20)),
        vehicle_by_resolution=dict(collections.Counter(f"{r['vehicle_model']} {int(r['width'])}x{int(r['height'])}"
                                                       for r in rows if r["width"] == r["width"]).most_common(20)),
    )
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
