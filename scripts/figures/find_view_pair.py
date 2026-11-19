#!/usr/bin/env python3
"""Looks for extra anchor <-> camera-frame correspondences for ONE candidate of make_correspondence_figure.py in a camera view that has none
(e.g. the front camera at 5 s, where the dataset's own assignment gives only weak matches because its anchors were matched at other times).

Every anchor row of the chunk in the segments around the clip (start, end, and the one after) is tried against the wanted camera at the wanted
time and a few shifted times (the dataset matched each anchor to *some* frame of its 5 s segment, not to this one). Same 3 stages / environments
as make_correspondence_figure.py (the `match` stage of that script runs on the work folder created here):

  python find_view_pair.py extract --cands anchored2.csv --row 1 --cache anchor_rows3.parquet --out corr2 --cam FRONT --end e
  python make_correspondence_figure.py match --out corr2                       # GPU container, only folders without matches.pkl
  python find_view_pair.py render  --cands anchored2.csv --row 1 --out corr2 --cam FRONT --end e --top 8

`--end e` = the frame at t0 + 5 s, `s` = the frame at t0. `render` writes <out>/extra_<row>_<cam><end>.jpg: the best anchors (marker on the frame
and on the anchor, inliers, year, time shift of the frame, segment) and a .json.
"""
import argparse
import json
import os
import pickle

import cv2
import numpy as np
import pandas as pd

import make_correspondence_figure as m

DTS = [0.0, -0.5, 0.5, -1.0, 1.0]


def name(dt):
    return "" if dt == 0 else ("m" if dt < 0 else "p") + f"{abs(dt):g}".replace(".", "")


def work_dir(a):
    return os.path.join(a.out, "work", f"x{a.row:02d}{a.cam[0]}{a.end}")


def stage_extract(a):
    r = pd.read_csv(a.cands).iloc[a.row]
    rows = pd.read_parquet(a.cache)
    rows = rows[~rows.is_pano.fillna(False).astype(bool)]
    chunk, seg0 = m.chunk_of(r.clip_id), int(round(r.t0_s / 5.0))
    g = rows[(rows.chunk == chunk) & rows.segment.between(seg0, seg0 + 2)]
    g = g.sort_values(["keep_strict", "inlier_count"], ascending=False).drop_duplicates("candidate_id")
    ix = pd.read_parquet(f"{a.anchors}/thumbs/index.parquet", columns=["candidate_id", "shard", "offset", "size"])
    ix["candidate_id"] = ix.candidate_id.astype(str)
    ix = ix.set_index("candidate_id")
    w = work_dir(a)
    os.makedirs(w, exist_ok=True)
    video = r.clip_id.replace("FRONT_FOLDER/FRONT_", f"{a.cam}_FOLDER/{a.cam}_")
    t0 = r.t0_s + (5.0 if a.end == "e" else 0.0)
    for dt in DTS:
        im = m.frame_at(video, t0 + dt)
        if im is not None:
            cv2.imwrite(os.path.join(w, f"frame_{a.cam}_{a.end}{name(dt)}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    meta = []
    for x in g.itertuples():
        cid = str(x.candidate_id)
        if cid not in ix.index:
            continue
        t = ix.loc[cid]
        with open(f"{a.anchors}/thumbs/thumbs_{t.shard}.tar", "rb") as f:
            f.seek(int(t.offset))
            open(os.path.join(w, f"anchor_{cid}.jpg"), "wb").write(f.read(int(t["size"])))
        for dt in DTS:
            meta.append(dict(end=a.end + name(dt), cam=a.cam, cid=cid, year=int(x.captured_at // 31557600000 + 1970), ds_inl=int(x.inlier_count),
                             segment=int(x.segment) - seg0, dt=dt, ds_cam=x.best_camera, strict=bool(x.keep_strict)))
    json.dump(meta, open(os.path.join(w, "meta.json"), "w"))
    print(f"{len(g)} anchors x {len(DTS)} frame times -> {w}")


def stage_render(a):
    r = pd.read_csv(a.cands).iloc[a.row]
    w = work_dir(a)
    res = [p for p in pickle.load(open(os.path.join(w, "matches.pkl"), "rb")) if p["inl"] >= a.min_inl]
    if a.dts is not None:
        res = [p for p in res if p["dt"] in a.dts]
    if a.cid:
        res = [p for p in res if p["cid"] in a.cid]
    res = sorted(res, key=lambda p: (-(p["inl"] - 25 * abs(p["dt"]))))        # the exact time is preferred: -25 inliers per second of shift
    seen, top = set(), []
    for p in res:
        if p["cid"] not in seen:
            seen.add(p["cid"])
            top.append(p)
        if len(top) == a.top:
            break
    print(f"{len(res)} pairs >= {a.min_inl} inliers, {len(top)} distinct anchors shown")
    tiles = []
    for k, p in enumerate(top, 1):
        i = m.marker(p["pa"], p["pb"])
        fr = m.tile(cv2.imread(os.path.join(w, f"frame_{a.cam}_{p['end']}.jpg")),
                    f"{k}  {a.cam.lower()} {'5 s' if a.end == 'e' else '0 s'}{p['dt']:+.1f} s", (200, 90, 0))
        m.badge(fr, p["pb"][i], k, m.TEAL)
        an = m.tile(cv2.imread(os.path.join(w, f"anchor_{p['cid']}.jpg")),
                    f"{k}  {p['year']}  {p['inl']} inl  seg {p['segment']:+d}  (dataset: {p['ds_cam'].lower()}, {p['ds_inl']})", m.TEAL)
        m.badge(an, p["pa"][i], k, m.TEAL)
        tiles.append(np.hstack([fr, an]))
        p["_pt"] = (p["pa"][i], p["pb"][i])
    cols = 2
    rows = [np.hstack(tiles[j:j + cols] + [np.full_like(tiles[0], 255)] * (cols - len(tiles[j:j + cols]))) for j in range(0, len(tiles), cols)]
    sheet = np.vstack([np.full((30, rows[0].shape[1], 3), 255, np.uint8)] + rows)
    cv2.putText(sheet, f"{a.row:02d} {r.region}  anchors for the {a.cam.lower()} camera at {'t0 + 5 s' if a.end == 'e' else 't0'}",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    out = os.path.join(a.out, f"extra_{a.row:02d}_{a.cam}{a.end}" + ("" if not a.cid else "_cid" + a.cid[0][-6:]) + ("" if a.dts is None else "_dt" + "_".join(f"{x:g}" for x in a.dts)))
    cv2.imwrite(out + ".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    json.dump([dict(rank=k, mapillary_id=p["cid"], year=p["year"], inliers=p["inl"], frame_shift_s=p["dt"], segment_rel=p["segment"],
                    dataset_camera=p["ds_cam"], dataset_inliers=p["ds_inl"], strict=p["strict"],
                    anchor_xy=[round(float(v), 4) for v in p["_pt"][0]], frame_xy=[round(float(v), 4) for v in p["_pt"][1]])
               for k, p in enumerate(top, 1)], open(out + ".json", "w"), indent=1)
    print("->", out + ".jpg")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["extract", "render"])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--row", type=int, required=True, help="0-based row of the candidate csv")
    ap.add_argument("--cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", default=f"{m.NATIX}/anchors")
    ap.add_argument("--cam", default="FRONT", choices=m.CAMS)
    ap.add_argument("--end", default="e", choices=["s", "e"])
    ap.add_argument("--min_inl", type=int, default=30)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--cid", nargs="*", help="render: only these Mapillary image ids")
    ap.add_argument("--dts", type=float, nargs="*", help="render: only these frame shifts in seconds (0 = exactly the figure's frame)")
    a = ap.parse_args()
    {"extract": stage_extract, "render": stage_render}[a.stage](a)


if __name__ == "__main__":
    main()
