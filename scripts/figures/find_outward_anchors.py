#!/usr/bin/env python3
"""Which anchors of a turning clip have a verified correspondence with ANY camera at ANY time of the clip and look away from the road the car turns into?

For one candidate of make_correspondence_figure.py (a row of its csv): every anchor of the clip's two 5 s segments (t0 / 5 and +1) is matched with
LoFTR against all four cameras at t0, t0 + 1, ..., t0 + 10 s (the `match` stage of make_correspondence_figure.py does the matching on the work
folder written here). `render` then lists, per anchor, its best (camera, time) pair and the viewing direction of the Mapillary image relative to
  - the road the car turns INTO: the car's heading at t0 + 5 s (`end_heading_deg` of the csv),
  - the road it comes FROM: the heading at t0 (`heading_deg`),
so "facing outwards" can be read off: 0 deg = looks along the new road in the car's direction, 90 deg = sideways (out of the road, at the houses),
180 deg = looks back along the new road. The sheet shows the anchors with a correspondence sorted by that angle.

  python find_outward_anchors.py extract --cands anchored2.csv --row 7 --cache anchor_rows3.parquet --out corr2
  python make_correspondence_figure.py match --out corr2                      (GPU container)
  python find_outward_anchors.py render  --cands anchored2.csv --row 7 --cache anchor_rows3.parquet --out corr2 --min_inl 40
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np
import pandas as pd

import make_correspondence_figure as m

TIMES = list(range(0, 11))                       # seconds after t0


def work_dir(a):
    return os.path.join(a.out, "work", f"x{a.row:02d}all")


def ang(x, y):
    return abs((x - y + 180.0) % 360.0 - 180.0)


def stage_extract(a):
    r = pd.read_csv(a.cands).iloc[a.row]
    rows = pd.read_parquet(a.cache)
    rows = rows[rows.keep_strict & ~rows.is_pano.fillna(False).astype(bool)]
    chunk, seg0 = m.chunk_of(r.clip_id), int(round(r.t0_s / 5.0))
    g = rows[(rows.chunk == chunk) & rows.segment.between(seg0, seg0 + 1)].sort_values("inlier_count", ascending=False).drop_duplicates("candidate_id")
    ix = pd.read_parquet(f"{a.anchors}/thumbs/index.parquet", columns=["candidate_id", "shard", "offset", "size"])
    ix["candidate_id"] = ix.candidate_id.astype(str)
    ix = ix.set_index("candidate_id")
    w = work_dir(a)
    os.makedirs(w, exist_ok=True)
    for c in m.CAMS:
        v = r.clip_id.replace("FRONT_FOLDER/FRONT_", f"{c}_FOLDER/{c}_")
        for k in TIMES:
            im = m.frame_at(v, r.t0_s + k)
            if im is not None:
                cv2.imwrite(os.path.join(w, f"frame_{c}_t{k:02d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta = []
    for x in g.itertuples():
        cid = str(x.candidate_id)
        if cid not in ix.index:
            continue
        t = ix.loc[cid]
        with open(f"{a.anchors}/thumbs/thumbs_{t.shard}.tar", "rb") as f:
            f.seek(int(t.offset))
            open(os.path.join(w, f"anchor_{cid}.jpg"), "wb").write(f.read(int(t["size"])))
        for c in m.CAMS:
            for k in TIMES:
                meta.append(dict(end=f"t{k:02d}", cam=c, cid=cid, year=int(x.captured_at // 31557600000 + 1970), ds_inl=int(x.inlier_count),
                                 segment=int(x.segment) - seg0, compass=float(x.compass_angle), ds_cam=x.best_camera, t=k))
    json.dump(meta, open(os.path.join(w, "meta.json"), "w"))
    print(f"{g.candidate_id.nunique()} anchors x {len(m.CAMS)} cameras x {len(TIMES)} times = {len(meta)} pairs -> {w}")


def stage_render(a):
    r = pd.read_csv(a.cands).iloc[a.row]
    w = work_dir(a)
    res = pickle.load(open(os.path.join(w, "matches.pkl"), "rb"))
    new_h, old_h = float(r.end_heading_deg), float(r.heading_deg)
    best = {}
    for p in res:
        if p["inl"] >= a.min_inl and (p["cid"] not in best or p["inl"] > best[p["cid"]]["inl"]):
            best[p["cid"]] = p
    out = sorted(best.values(), key=lambda p: -ang(p["compass"], new_h))
    for p in out:
        p["d_new"], p["d_old"] = ang(p["compass"], new_h), ang(p["compass"], old_h)
    print(f"heading before the turn {old_h:.0f} deg, after (new road) {new_h:.0f} deg; {len(out)} of {len({p['cid'] for p in res})} anchors have a correspondence "
          f"(>= {a.min_inl} inliers)")
    tab = pd.DataFrame([dict(rank=k, year=p["year"], inl=p["inl"], camera=p["cam"], t_s=p["t"], segment=p["segment"], compass=round(p["compass"]),
                             d_new=round(p["d_new"]), d_old=round(p["d_old"]), id=p["cid"]) for k, p in enumerate(out, 1)])
    print(tab.to_string(index=False))
    tab.to_csv(os.path.join(a.out, f"outward_{a.row:02d}.csv"), index=False)
    show = [p for p in out if p["d_new"] >= a.min_angle][:a.top]
    tiles = []
    for k, p in enumerate(show, 1):
        i = m.marker(p["pa"], p["pb"])
        fr = m.tile(cv2.imread(os.path.join(w, f"frame_{p['cam']}_{p['end']}.jpg")), f"{k}  {p['cam'].lower()} t0+{p['t']} s", (200, 90, 0))
        m.badge(fr, p["pb"][i], k, m.TEAL)
        an = m.tile(cv2.imread(os.path.join(w, f"anchor_{p['cid']}.jpg")),
                    f"{k}  {p['year']}  {p['inl']} inl  {p['d_new']:.0f}deg off the new road", m.TEAL)
        m.badge(an, p["pa"][i], k, m.TEAL)
        tiles.append(np.hstack([fr, an]))
    if tiles:
        cols = 2
        rows_ = [np.hstack(tiles[j:j + cols] + [np.full_like(tiles[0], 255)] * (cols - len(tiles[j:j + cols]))) for j in range(0, len(tiles), cols)]
        sheet = np.vstack([np.full((30, rows_[0].shape[1], 3), 255, np.uint8)] + rows_)
        cv2.putText(sheet, f"{a.row:02d} {r.region}: anchors with a correspondence, >= {a.min_angle:.0f} deg away from the new road direction ({new_h:.0f} deg)",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        f = os.path.join(a.out, f"outward_{a.row:02d}.jpg")
        cv2.imwrite(f, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("->", f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["extract", "render"])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--row", type=int, required=True)
    ap.add_argument("--cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", default=f"{m.NATIX}/anchors")
    ap.add_argument("--min_inl", type=int, default=40)
    ap.add_argument("--min_angle", type=float, default=60.0, help="render: show anchors looking at least this far from the new road direction")
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    {"extract": stage_extract, "render": stage_render}[a.stage](a)


if __name__ == "__main__":
    main()
