#!/usr/bin/env python3
"""Adds the street-view anchors (processed_datasets/natix/anchors) to the candidates of find_figure_candidates.py.

The anchors are assigned to clips by the dataset itself: anchors.parquet is keyed by (chunk, segment), a segment is 180 frames = 5 s of the
36 fps video, so the sample starting at t0 of a 60 s chunk is segment t0 / 5 (its START anchors) and segment t0 / 5 + 1 holds the END anchors
(= the start of the next 5 s sample). Nothing is matched by distance. An anchor row = (segment, Mapillary candidate image); only rows with the
verdict flag `keep_strict` count (--verdict keep: the looser one). Per end, per NATIX camera that matched (`best_camera`: FRONT / LEFT / RIGHT / REAR), the best
image (most inliers) is kept. A candidate needs a FRONT image and a LEFT/RIGHT image at both ends (--need_side 0 for front only).
Columns written: for start (s_) and end (e_): s_FRONT / s_LEFT / s_RIGHT / s_REAR = Mapillary image id (or empty), s_<cam>_year, ..., and
n_anchor_ends_ok. With --thumbs DIR a PNG per candidate is written: OSM | aerial | start anchors | end anchors (needs the sat zip, cv2).

Usage (login node is enough; needs pandas, pyarrow, numpy; opencv for --thumbs):
  python3 match_anchors.py --cands pool.csv --out anchored.csv --thumbs sheets_anchored --top 40
"""
import argparse
import io
import math
import os
import tarfile
import zipfile

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

NATIX = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix"
COLS = ["chunk", "segment", "candidate_id", "keep_strict", "inlier_count", "best_camera", "best_heading_diff", "compass_angle",
        "dist_to_anchor_m", "is_pano", "anchor_lat", "anchor_lon", "captured_at", "megaloc_bc", "megaloc_thr", "best_frame_number"]
CAMS = ["FRONT", "LEFT", "RIGHT", "REAR"]


def chunk_of(clip_id):
    rel = clip_id.split("/datasets/natix/")[-1] if "/datasets/natix/" in clip_id else clip_id
    return "/".join(rel.split("/")[:-2])                     # drop FRONT_FOLDER/<video>.mp4


def metres(lat, lon, lat0, lon0):
    return np.hypot((lon - lon0) * 111320.0 * math.cos(math.radians(lat0)), (lat - lat0) * 111320.0)


def best_per_camera(rows):
    """rows: the anchor rows of one segment. -> {camera: row of the image with the most inliers that was matched to that NATIX camera}.
    `best_heading_diff` of the row is the angle between the Mapillary image's viewing direction and that camera's (small = similar
    viewpoint), `best_frame_number` the NATIX frame (36 fps, 1-based, in the chunk's video) it was matched to."""
    out = {}
    for cam in CAMS:
        r = rows[(rows.best_camera == cam) & ~rows.is_pano.fillna(False).astype(bool)]
        if len(r):
            out[cam] = r.sort_values(["inlier_count", "megaloc_bc"], ascending=False).iloc[0]
    return out


def thumb(index, cid, root):
    r = index.get(cid)
    if r is None:
        return None
    import cv2
    with open(f"{root}/thumbs_{r[0]}.tar", "rb") as f:
        f.seek(int(r[1]))
        return cv2.imdecode(np.frombuffer(f.read(int(r[2])), np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--anchors", default=f"{NATIX}/anchors")
    ap.add_argument("--maps", default=f"{NATIX}/osm_bev/maps_predicted")
    ap.add_argument("--out", default="anchored.csv")
    ap.add_argument("--need_side", type=int, default=1, help="LEFT/RIGHT images wanted at each end")
    ap.add_argument("--min_anchors", type=int, default=0, help="distinct anchor images (any camera) near the start AND near the end, each")
    ap.add_argument("--verdict", default="keep_strict", choices=["keep", "keep_strict"], help="which verdict flag an anchor row needs")
    ap.add_argument("--cache", help="parquet: the anchor rows of the candidates' chunks, read if it exists, else written (the scan takes ~10 min)")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--thumbs")
    a = ap.parse_args()

    c = pd.read_csv(a.cands)
    c["chunk"] = c.clip_id.map(chunk_of)
    print(f"{len(c)} candidates in {c.chunk.nunique()} chunks", flush=True)
    if a.cache and os.path.exists(a.cache):
        rows = pd.read_parquet(a.cache)
    else:
        rows = ds.dataset(f"{a.anchors}/anchors.parquet").to_table(
            columns=COLS + ["keep"], filter=ds.field("chunk").isin(list(c.chunk.unique()))).to_pandas()
        rows = rows[rows.keep | rows.keep_strict]
        if a.cache:
            rows.to_parquet(a.cache)
    rows = rows[rows[a.verdict]]
    print(f"{len(rows)} {a.verdict} anchor rows in those chunks", flush=True)
    by = {k: g for k, g in rows.groupby("chunk")}

    recs = []
    for r in c.itertuples():
        g = by.get(r.chunk)
        rec = dict(sample_id=r.sample_id)
        ok = 0
        seg0 = int(round(r.t0_s / 5.0))
        for end, seg in dict(s=seg0, e=seg0 + 1).items():
            gs = None if g is None or abs(r.t0_s / 5.0 - seg0) > 0.02 else g[g.segment == seg]      # only samples on the 5 s grid
            best = best_per_camera(gs) if gs is not None and len(gs) else {}
            rec[f"n_{end}"] = 0 if gs is None else int(gs.candidate_id.nunique())
            for cam in CAMS:
                x = best.get(cam)
                rec[f"{end}_{cam}"] = "" if x is None else str(x.candidate_id)
                rec[f"{end}_{cam}_year"] = 0 if x is None else int(x.captured_at // 31557600000 + 1970)
                rec[f"{end}_{cam}_inl"] = 0 if x is None else int(x.inlier_count)
                rec[f"{end}_{cam}_hd"] = np.nan if x is None else float(x.best_heading_diff)           # viewpoint difference (deg)
                rec[f"{end}_{cam}_frame"] = 0 if x is None else int(x.best_frame_number)             # matched NATIX frame (36 fps, 1-based)
            ok += int("FRONT" in best and sum(k in best for k in ("LEFT", "RIGHT")) >= a.need_side)
        rec["n_anchor_ends_ok"] = ok
        recs.append(rec)
    out = c.merge(pd.DataFrame(recs), on="sample_id")
    out = out[(out.n_s >= a.min_anchors) & (out.n_e >= a.min_anchors)]
    print(f"{len(out)} with >= {a.min_anchors} anchors at both ends", flush=True)
    out = out[(out.n_anchor_ends_ok == 2) & (out.s_FRONT != out.e_FRONT)].copy()          # two different front views, not one image for both ends
    inl = sum(out[f"{e}_{cam}_inl"].clip(upper=60) for e in "se" for cam in CAMS)
    yrs = pd.concat([out[f"{e}_{cam}_year"].replace(0, np.nan) for e in "se" for cam in CAMS], axis=1).mean(axis=1)  # mean capture year of the anchors
    out["anchor_score"] = inl / 60.0 + 0.2 * (yrs.fillna(2015) - 2015) / 10.0
    out["total"] = out.score + 0.5 * out.anchor_score
    out = out.drop_duplicates(["lat", "lon"]).sort_values("total", ascending=False).head(a.top)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} candidates with a front + side anchor at both ends -> {a.out}")
    show = ["region", "t0_s", "path_turn_deg", "snippet_err_mean_m", "n_s", "n_e", "total"] + [f"{e}_{cam}" for e in "se" for cam in ("FRONT", "LEFT", "RIGHT")]
    print(out[show].round(2).to_string(index=False))

    if a.thumbs:
        import cv2
        os.makedirs(a.thumbs, exist_ok=True)
        ix = pd.read_parquet(f"{a.anchors}/thumbs/index.parquet", columns=["candidate_id", "shard", "offset", "size"])
        ix["candidate_id"] = ix.candidate_id.astype(str)
        ix = ix.set_index("candidate_id")
        index = {k: v for k, v in zip(ix.index, ix[["shard", "offset", "size"]].itertuples(index=False, name=None))
                 if k in set(str(v) for e in "se" for cam in CAMS for v in out[f"{e}_{cam}"])}
        H = 256
        for i, r in enumerate(out.itertuples()):
            zname, name = r.image.split("::")
            with zipfile.ZipFile(os.path.join(a.maps, zname)) as zf:
                osm = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
            with zipfile.ZipFile(r.sat_zip) as zf:
                aer = cv2.imdecode(np.frombuffer(zf.read(r.sat_entry), np.uint8), cv2.IMREAD_COLOR)
            top = np.hstack([cv2.resize(osm, (768, 768)), cv2.resize(aer, (768, 768))])
            rows_img = []
            for e in "se":
                tiles = []
                for cam in ("FRONT", "LEFT", "RIGHT", "REAR"):
                    cid = getattr(r, f"{e}_{cam}")
                    im = thumb(index, str(cid), f"{a.anchors}/thumbs") if cid else None
                    t = np.full((H, int(H * 4 / 3), 3), 235, np.uint8) if im is None else cv2.resize(im, (int(H * 4 / 3), H))
                    cv2.putText(t, f"{'start' if e == 's' else 'end'} {cam} {getattr(r, f'{e}_{cam}_year') or ''}", (6, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    tiles.append(t)
                rows_img.append(np.hstack(tiles))
            w = max(top.shape[1], rows_img[0].shape[1])
            pad = lambda x: np.pad(x, ((0, 0), (0, w - x.shape[1]), (0, 0)), constant_values=255)
            sheet = np.vstack([pad(top)] + [pad(x) for x in rows_img])
            cv2.putText(sheet, f"{i:02d} {r.region} turn {r.path_turn_deg:+.0f} err {r.snippet_err_mean_m:.2f}/{r.snippet_err_max_m:.2f} m",
                        (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            cv2.imwrite(os.path.join(a.thumbs, f"{i:02d}_{r.region.replace(' ', '_')}.png"), sheet)
        print(f"sheets -> {a.thumbs}")


if __name__ == "__main__":
    main()
