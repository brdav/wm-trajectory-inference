#!/usr/bin/env python3
"""Automatic version of the paper figure: four marked correspondences between street-view anchors and the camera frames at 0 s / 5 s.

Three stages (they need different environments on the cluster):
  extract  (login node python with video decoding: the container's OpenCV cannot read the mp4s)
           per candidate of match_anchors.py: the frames of all cameras at t0 and t0 + 5 s, the thumbnails of the anchors of the START
           segment (t0 / 5) and of the END segment (t0 / 5 + 1) (the --per_end ones with most dataset inliers, FRONT/LEFT/RIGHT/REAR as
           assigned by the dataset, `best_camera`), into <out>/work/<row>/.
  match    (GPU container with torch + kornia) every anchor against the displayed frame of its camera: kornia LoFTR (outdoor), max side 768,
           confidence >= 0.2, MAGSAC++ fundamental matrix at 1.5 px = the matcher and settings of the dataset's anchor pipeline (SIFT finds
           only a tenth of its inliers). Writes matches.pkl per candidate.
  render   (anything with cv2) picks four pairs: at least one per end, at least --min_views different cameras (more distinct cameras score
           higher, --view_bonus), different anchor images, most inliers; where two pairs share a camera, their anchor images must look in a
           different direction than the camera (>= --min_hd, `best_heading_diff` of the dataset) and than each other (compass angles); per pair one marker on a static landmark (the inlier with most inlier neighbours, above the road surface); one sheet
           per candidate: the 8 camera frames with numbered markers, OSM | aerial, the four anchors with the same numbers (teal = start /
           current, purple = end / future); + .json with the marker points. Candidates without four such pairs are dropped.
Romania and Latvia (poor aerial images) are dropped (--drop_regions).

  python make_correspondence_figure.py extract --cands anchored_seg.csv --cache anchor_rows2.parquet --out corr
  python make_correspondence_figure.py match   --out corr
  python make_correspondence_figure.py render  --cands anchored_seg.csv --cache anchor_rows2.parquet --out corr
"""
import argparse
import itertools
import json
import os
import pickle
import zipfile

import cv2
import numpy as np
import pandas as pd

NATIX = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix"
CAMS = ["FRONT", "LEFT", "RIGHT", "REAR"]
TEAL, PLUM, INK = (150, 140, 0), (160, 60, 140), (40, 40, 40)           # BGR
W, H = 400, 300                                                         # tile size
MAX_SIDE, CONF = 768, 0.2                                               # the dataset's LoFTR settings


def chunk_of(clip_id):
    rel = clip_id.split("/datasets/natix/")[-1]
    return "/".join(rel.split("/")[:-2])


def frame_at(path, t):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
    ok, im = cap.read()
    cap.release()
    return im if ok else None


def keep_ids(d, a):
    d = d[~d.region.isin(a.drop_regions)]
    return d.loc[[i for i in a.rows if i in d.index]] if getattr(a, "rows", None) else d


# ------------------------------------------------------------------------------------------------------------------ extract
def stage_extract(a):
    d = keep_ids(pd.read_csv(a.cands), a)
    print(f"{len(d)} candidates after dropping {a.drop_regions}", flush=True)
    rows = pd.read_parquet(a.cache)
    rows = rows[rows.keep_strict & ~rows.is_pano.fillna(False).astype(bool) & rows.best_camera.isin(CAMS)]
    by = {k: g for k, g in rows.groupby(["chunk", "segment"])}
    ix = pd.read_parquet(f"{a.anchors}/thumbs/index.parquet", columns=["candidate_id", "shard", "offset", "size"])
    ix["candidate_id"] = ix.candidate_id.astype(str)
    ix = ix.set_index("candidate_id")
    for i, r in d.iterrows():
        w = os.path.join(a.out, "work", f"{i:02d}")
        os.makedirs(w, exist_ok=True)
        chunk, seg0 = chunk_of(r.clip_id), int(round(r.t0_s / 5.0))
        for c in CAMS:
            v = r.clip_id.replace("FRONT_FOLDER/FRONT_", f"{c}_FOLDER/{c}_")
            for e in "se":
                im = frame_at(v, r.t0_s + 5.0 * (e == "e"))
                if im is not None:
                    cv2.imwrite(os.path.join(w, f"frame_{c}_{e}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        meta = []
        for e, seg in (("s", seg0), ("e", seg0 + 1)):
            g = by.get((chunk, seg))
            if g is None:
                continue
            g = g.sort_values(["inlier_count", "megaloc_bc"], ascending=False).drop_duplicates("candidate_id").head(a.per_end)
            for x in g.itertuples():
                cid = str(x.candidate_id)
                if cid not in ix.index:
                    continue
                t = ix.loc[cid]
                with open(f"{a.anchors}/thumbs/thumbs_{t.shard}.tar", "rb") as f:
                    f.seek(int(t.offset))
                    open(os.path.join(w, f"anchor_{cid}.jpg"), "wb").write(f.read(int(t["size"])))
                meta.append(dict(end=e, cam=x.best_camera, cid=cid, year=int(x.captured_at // 31557600000 + 1970), ds_inl=int(x.inlier_count)))
        json.dump(meta, open(os.path.join(w, "meta.json"), "w"))
        print(f"extracted {i:02d} {r.region}: {len(meta)} anchors", flush=True)


# ------------------------------------------------------------------------------------------------------------------ match
def stage_match(a):
    import kornia.feature as KF
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = KF.LoFTR(pretrained="outdoor").to(dev).eval()

    def gray(path):
        im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if im is None:
            return None, None
        h, w = im.shape
        s = min(1.0, MAX_SIDE / max(h, w))
        return cv2.resize(im, (int(w * s), int(h * s))), (int(w * s), int(h * s))

    for w in sorted(os.listdir(os.path.join(a.out, "work"))):
        wd = os.path.join(a.out, "work", w)
        if not os.path.exists(os.path.join(wd, "meta.json")) or os.path.exists(os.path.join(wd, "matches.pkl")):
            continue
        res = []
        for m in json.load(open(os.path.join(wd, "meta.json"))):
            ga, sa = gray(os.path.join(wd, f"anchor_{m['cid']}.jpg"))
            gf, sf = gray(os.path.join(wd, f"frame_{m['cam']}_{m['end']}.jpg"))
            if ga is None or gf is None:
                continue
            t = lambda g: torch.from_numpy(g).float()[None, None].to(dev) / 255.0
            with torch.no_grad():
                out = model({"image0": t(ga), "image1": t(gf)})
            p0, p1, c = (out[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence"))
            k = c >= CONF
            if k.sum() >= 8:
                p0, p1 = p0[k], p1[k]
            n, mask = 0, None
            if len(p0) >= 8:
                F, mk = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, 1.5, 0.999, 10000)
                if mk is not None:
                    mask = mk.ravel() > 0
                    n = int(mask.sum())
            m = dict(m, inl=n)
            if mask is not None and n:
                m["pa"], m["pb"] = p0[mask] / np.float32(sa), p1[mask] / np.float32(sf)         # 0..1 coordinates
            res.append(m)
        pickle.dump(res, open(os.path.join(wd, "matches.pkl"), "wb"))
        print(f"matched {w}: " + " ".join(f"{m['cam'][0]}{m['end']}:{m['inl']}/{m['ds_inl']}" for m in res), flush=True)


# ------------------------------------------------------------------------------------------------------------------ render
def marker(pa, pb, exclude=()):
    """Index of the inlier to mark: most inlier neighbours (within 6 % of the frame width) in both images, upper part preferred."""
    if len(pa) < 5:
        return 0
    sup = np.array([((np.hypot(*(pb - pb[i]).T) < 0.06).sum() + (np.hypot(*(pa - pa[i]).T) < 0.06).sum()) for i in range(len(pa))], float)
    sup *= np.where(pb[:, 1] < 0.7, 1.0, 0.4)                          # not the road surface
    for q in exclude:                                                  # keep markers on one image apart
        sup[np.hypot(*(pb - q).T) < 0.12] *= 0.1
    return int(sup.argmax())


def tile(im, label=None, col=INK):
    t = np.full((H, W, 3), 235, np.uint8) if im is None else cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    if label:
        cv2.rectangle(t, (0, 0), (W, 22), (255, 255, 255), -1)
        cv2.putText(t, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return t


def badge(t, p, n, color):
    x, y = int(p[0] * W), int(p[1] * H)
    cv2.circle(t, (x, y), 7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(t, (x, y), 7, color, 1, cv2.LINE_AA)
    bx, by = min(x + 22, W - 12), max(y - 22, 34)                      # numbered badge next to the point, joined by a line
    cv2.line(t, (x, y), (bx, by), (255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(t, (x, y), (bx, by), color, 1, cv2.LINE_AA)
    cv2.circle(t, (bx, by), 11, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(t, (bx, by), 10, color, -1, cv2.LINE_AA)
    cv2.putText(t, str(n), (bx - 5, by + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def ang(x, y):
    """Smallest angle between two compass directions (deg)."""
    return abs((x - y + 180.0) % 360.0 - 180.0)


def stage_render(a):
    d = keep_ids(pd.read_csv(a.cands), a)
    summary = []
    view = {}                                                           # (chunk, segment, anchor id) -> (angle to the camera, compass direction of the anchor image)
    if a.cache:
        rows = pd.read_parquet(a.cache, columns=["chunk", "segment", "candidate_id", "best_heading_diff", "compass_angle"])
        view = {(c, int(g), str(i)): (h, k) for c, g, i, h, k in rows.itertuples(index=False, name=None)}
    for i, r in d.iterrows():
        wd = os.path.join(a.out, "work", f"{i:02d}")
        if not os.path.exists(os.path.join(wd, "matches.pkl")):
            continue
        pairs = [p for p in pickle.load(open(os.path.join(wd, "matches.pkl"), "rb")) if p["inl"] >= a.min_inl]
        chunk, seg0 = chunk_of(r.clip_id), int(round(r.t0_s / 5.0))
        for p in pairs:                                                 # viewpoint of the anchor image: angle to the camera, compass direction
            p["hd"], p["compass"] = view.get((chunk, seg0 + (p["end"] == "e"), p["cid"]), (np.nan, np.nan))

        def distinct_viewpoints(group):
            """Several pairs on one camera: each anchor looks in a different direction than the camera (>= min_hd) and than the others."""
            if any(not p["hd"] >= a.min_hd for p in group):
                return False
            return all(ang(x["compass"], y["compass"]) >= a.min_hd for x, y in itertools.combinations(group, 2))

        best, best_s = None, -1
        pool = []                                                       # the four best pairs of each (end, camera): keeps the side views in play
        for e in "se":
            for c in CAMS:
                pool += sorted([p for p in pairs if p["end"] == e and p["cam"] == c], key=lambda p: -p["inl"])[:4]
        for combo in itertools.combinations(pool, 4):
            if len({p["cid"] for p in combo}) < 4 or len({p["end"] for p in combo}) < 2 or len({p["cam"] for p in combo}) < a.min_views:
                continue
            if any(not distinct_viewpoints([p for p in combo if p["cam"] == c]) for c in CAMS if sum(p["cam"] == c for p in combo) > 1):
                continue
            s = sum(min(p["inl"], 150) for p in combo) + a.view_bonus * len({p["cam"] for p in combo})      # more different camera views preferred
            if s > best_s:
                best, best_s = combo, s
        print(f"{i:02d} {r.region} t0={r.t0_s:.0f}: {len(pairs)} pairs >= {a.min_inl} inl -> {'score %d' % best_s if best else 'no valid 4'}", flush=True)
        if best is None:
            continue
        best = sorted(best, key=lambda p: (p["end"] != "s", CAMS.index(p["cam"])))
        used = {}
        for n, p in enumerate(best, 1):
            p["n"] = n
            ex = used.setdefault((p["end"], p["cam"]), [])
            k = marker(p["pa"], p["pb"], ex)
            p["a_pt"], p["f_pt"] = p["pa"][k], p["pb"][k]
            ex.append(p["f_pt"])
            p["img"] = cv2.imread(os.path.join(wd, f"anchor_{p['cid']}.jpg"))
        if a.extra_json and i == a.extra_row:                            # a hand-picked extra correspondence from find_view_pair.py
            x = json.load(open(a.extra_json))[a.extra_rank - 1]
            ew = os.path.join(a.out, "work", f"x{i:02d}{a.extra_cam[0]}{a.extra_end}")
            hd, comp = view.get((chunk, seg0 + int(x["segment_rel"]), x["mapillary_id"]), (np.nan, np.nan))
            best.append(dict(n=len(best) + 1, end=a.extra_end, cam=a.extra_cam, cid=x["mapillary_id"], year=x["year"], inl=x["inliers"],
                             hd=hd, compass=comp, a_pt=np.array(x["anchor_xy"]), f_pt=np.array(x["frame_xy"]),
                             img=cv2.imread(os.path.join(ew, f"anchor_{x['mapillary_id']}.jpg"))))
            if a.replace_pair:                                           # the extra pair takes the place of an automatic one; start pairs first, then by camera
                best = [p for p in best if p["n"] != a.replace_pair]
                best = sorted(best, key=lambda p: (p["end"] != "s", CAMS.index(p["cam"])))
                for n, p in enumerate(best, 1):
                    p["n"] = n

        if a.drop_pairs:                                                 # remove chosen pairs (by their number), renumber the rest
            best = [p for p in best if p["n"] not in a.drop_pairs]
            for n, p in enumerate(best, 1):
                p["n"] = n
        vid_rows = []
        for e, name in (("s", "0 s"), ("e", "5 s")):
            ts = []
            for c in CAMS:
                t = tile(cv2.imread(os.path.join(wd, f"frame_{c}_{e}.jpg")), f"{c.lower()} {name}", (200, 90, 0))
                for p in best:
                    if p["end"] == e and p["cam"] == c:
                        badge(t, p["f_pt"], p["n"], TEAL if e == "s" else PLUM)
                ts.append(t)
            vid_rows.append(np.hstack(ts))
        top_img = np.vstack(vid_rows)
        zname, name = r.image.split("::")
        with zipfile.ZipFile(os.path.join(a.maps, zname)) as zf:
            osm = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
        with zipfile.ZipFile(r.sat_zip) as zf:
            aer = cv2.imdecode(np.frombuffer(zf.read(r.sat_entry), np.uint8), cv2.IMREAD_COLOR)
        anc = []
        for p in best:
            col = TEAL if p["end"] == "s" else PLUM
            vd = "" if not p["hd"] == p["hd"] else f"  {p['hd']:.0f}deg"
            t = tile(p["img"], f"{p['n']}  {'current' if p['end'] == 's' else 'future'}  {p['cam'].lower()}  {p['year']}  ({p['inl']} inl){vd}", col)
            badge(t, p["a_pt"], p["n"], col)
            anc.append(t)
        cols = 2 if len(anc) <= 4 else 3
        anc += [np.full((H, W, 3), 255, np.uint8)] * (-len(anc) % cols)
        anc_grid = np.vstack([np.hstack(anc[j:j + cols]) for j in range(0, len(anc), cols)])
        side = anc_grid.shape[0]
        bottom = np.hstack([cv2.resize(osm, (side, side)), cv2.resize(aer, (side, side)), anc_grid])
        wid = max(top_img.shape[1], bottom.shape[1])
        pad = lambda x: np.pad(x, ((0, 0), (0, wid - x.shape[1]), (0, 0)), constant_values=255)
        sheet = np.vstack([np.full((30, wid, 3), 255, np.uint8), pad(top_img), pad(bottom)])
        title = f"{i:02d} {r.region} turn {r.path_turn_deg:+.0f}  t0={r.t0_s:.0f}s  views: {', '.join(sorted({p['cam'].lower() for p in best}))}"
        cv2.putText(sheet, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        base = f"corr_{i:02d}_{r.region.replace(' ', '_')}{a.suffix}"
        cv2.imwrite(os.path.join(a.out, base + ".jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        json.dump(dict(row=int(i), region=r.region, clip_id=r.clip_id, t0_s=float(r.t0_s), pairs=[
            dict(n=p["n"], end=p["end"], camera=p["cam"], mapillary_id=p["cid"], year=p["year"], inliers=p["inl"],
                 angle_to_camera_deg=None if p["hd"] != p["hd"] else round(float(p["hd"]), 1),
                 anchor_xy=[round(float(v), 4) for v in p["a_pt"]], frame_xy=[round(float(v), 4) for v in p["f_pt"]]) for p in best]),
                  open(os.path.join(a.out, base + ".json"), "w"), indent=1)
        summary.append(dict(row=int(i), region=r.region, t0_s=r.t0_s, turn=round(r.path_turn_deg), views="+".join(sorted({p["cam"] for p in best})),
                            min_inl=min(p["inl"] for p in best), sum_inl=best_s))
    if summary:
        sm = pd.DataFrame(summary).sort_values("sum_inl", ascending=False)
        sm.to_csv(os.path.join(a.out, "summary.csv"), index=False)
        print(sm.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["extract", "match", "render"])
    ap.add_argument("--cands")
    ap.add_argument("--cache", help="anchor_rows*.parquet written by match_anchors.py --cache (extract)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchors", default=f"{NATIX}/anchors")
    ap.add_argument("--maps", default=f"{NATIX}/osm_bev/maps_predicted")
    ap.add_argument("--drop_regions", nargs="*", default=["Romania", "Latvia"])
    ap.add_argument("--min_inl", type=int, default=40, help="LoFTR + MAGSAC inliers a pair needs (render)")
    ap.add_argument("--per_end", type=int, default=16, help="anchors tried per end: those with most dataset inliers (extract)")
    ap.add_argument("--min_views", type=int, default=3)
    ap.add_argument("--min_hd", type=float, default=20.0, help="when pairs share a camera: each anchor looks >= this many degrees away from the camera and from the other anchors (render; needs --cache)")
    ap.add_argument("--view_bonus", type=float, default=100.0, help="score per distinct camera among the four pairs (render)")
    ap.add_argument("--rows", nargs="*", type=int)
    ap.add_argument("--extra_json", help="render: the .json of find_view_pair.py render; its --extra_rank-th anchor is added as one more numbered correspondence")
    ap.add_argument("--extra_row", type=int, help="render: row of the candidate that gets the extra correspondence")
    ap.add_argument("--extra_rank", type=int, default=1)
    ap.add_argument("--replace_pair", type=int, help="render: the extra correspondence replaces this pair number (others renumbered)")
    ap.add_argument("--extra_cam", default="FRONT", choices=CAMS)
    ap.add_argument("--extra_end", default="e", choices=["s", "e"])
    ap.add_argument("--drop_pairs", type=int, nargs="*", help="render: drop these pair numbers (before renumbering) from the figure")
    ap.add_argument("--suffix", default="", help="render: appended to the output names")
    a = ap.parse_args()
    {"extract": stage_extract, "match": stage_match, "render": stage_render}[a.stage](a)


if __name__ == "__main__":
    main()
