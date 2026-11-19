#!/usr/bin/env python3
"""One sheet per candidate of match_anchors.py for checking the anchors by eye, like panels (a) and (d) of the paper figure:
  top    OSM map | aerial image (768 px each, heading-up, as in the dataset)
  row 1  the four NATIX cameras (front, left, right, rear) at t0         row 3  the anchors matched at the START (Mapillary, by NATIX camera; inl = inliers of the match, deg = viewpoint difference to the camera)
         + below each the NATIX frame it was matched to
  row 2  the four cameras at t0 + 5 s (= the end of the clip)            row 4  the anchors matched at the END
Frames are cut from the source videos (`clip_id` is the front video; the other cameras sit in LEFT_/RIGHT_/REAR_FOLDER next to it).
Anchor tiles carry the capture year and the Mapillary image id.

Usage:  python3 make_video_frames.py --cands anchored.csv --out frames --rows 2 4 6 7     (rows: 0-based row numbers of the csv; default all)
"""
import argparse
import os
import zipfile

import cv2
import numpy as np
import pandas as pd

NATIX = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix"
CAMS = ["FRONT", "LEFT", "RIGHT", "REAR"]
W, H = 400, 300


def frame_at(path, t):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, im = cap.read()
    cap.release()
    return im if ok else None


def frame_no(path, n):
    """Frame n (1-based, as `best_frame_number` of the anchors) of a video."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(n) - 1, 0))
    ok, im = cap.read()
    cap.release()
    return im if ok else None


def tile(im, label, color=(0, 0, 255)):
    t = np.full((H, W, 3), 235, np.uint8) if im is None else cv2.resize(im, (W, H))
    cv2.rectangle(t, (0, 0), (W, 22), (255, 255, 255), -1)
    cv2.putText(t, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", nargs="*", type=int)
    ap.add_argument("--anchors", default=f"{NATIX}/anchors")
    ap.add_argument("--maps", default=f"{NATIX}/osm_bev/maps_predicted", help="OSM map zips; with the csv's sat_zip they give the top panel (OSM | aerial)")
    ap.add_argument("--no_maps", action="store_true", help="only the video and anchor rows")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.cands, dtype={f"{e}_{c}": str for e in "se" for c in CAMS})   # ids as text: no float rounding
    rows = a.rows if a.rows else range(len(d))
    ix = pd.read_parquet(f"{a.anchors}/thumbs/index.parquet", columns=["candidate_id", "shard", "offset", "size"])
    ix["candidate_id"] = ix.candidate_id.astype(str)
    ix = ix.set_index("candidate_id")

    def anchor(cid):
        if not isinstance(cid, str) or cid not in ix.index:
            return None
        r = ix.loc[cid]
        with open(f"{a.anchors}/thumbs/thumbs_{r.shard}.tar", "rb") as f:
            f.seek(int(r.offset))
            return cv2.imdecode(np.frombuffer(f.read(int(r["size"])), np.uint8), cv2.IMREAD_COLOR)

    for i in rows:
        r = d.iloc[i]
        vids = {c: r.clip_id.replace("FRONT_FOLDER/FRONT_", f"{c}_FOLDER/{c}_") for c in CAMS}
        sheet_rows = []
        for t, name in ((r.t0_s, "0 s"), (r.t0_s + 5.0, "5 s")):
            sheet_rows.append(np.hstack([tile(frame_at(vids[c], t), f"video {c.lower()} {name}", (200, 90, 0)) for c in CAMS]))
        for e, name in (("s", "start (0 s)"), ("e", "end (5 s)")):
            tiles, matched = [], []
            for c in CAMS:
                cid = r[f"{e}_{c}"]
                im = anchor(cid)
                yr = int(r[f"{e}_{c}_year"]) or ""
                extra = "" if im is None else f"  inl {int(r[f'{e}_{c}_inl'])}  {r[f'{e}_{c}_hd']:.0f}deg"
                tiles.append(tile(im, f"anchor {name} {c.lower()} {yr}{extra}"))
                fr = int(r[f"{e}_{c}_frame"]) if im is not None else 0
                matched.append(tile(frame_no(vids[c], fr) if fr else None, f"matched NATIX {c.lower()} frame {fr or ''}", (200, 90, 0)))
            sheet_rows.append(np.hstack(tiles))
            sheet_rows.append(np.hstack(matched))
        sheet = np.vstack(sheet_rows)
        if not a.no_maps and "sat_zip" in d.columns:                      # top panel: OSM map | aerial image, each half the sheet's width
            zname, name = r.image.split("::")
            with zipfile.ZipFile(os.path.join(a.maps, zname)) as zf:
                osm = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
            with zipfile.ZipFile(r.sat_zip) as zf:
                aer = cv2.imdecode(np.frombuffer(zf.read(r.sat_entry), np.uint8), cv2.IMREAD_COLOR)
            half = sheet.shape[1] // 2
            sheet = np.vstack([np.hstack([cv2.resize(osm, (half, half)), cv2.resize(aer, (half, half))]), sheet])
        title = f"{i:02d} {r.region} turn {r.path_turn_deg:+.0f}  {os.path.basename(r.clip_id)} t0={r.t0_s:.0f}s"
        sheet = np.vstack([np.full((30, sheet.shape[1], 3), 255, np.uint8), sheet])
        cv2.putText(sheet, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, f"frames_{i:02d}_{r.region.replace(' ', '_')}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", i, flush=True)


if __name__ == "__main__":
    main()
