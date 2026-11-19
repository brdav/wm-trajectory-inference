#!/usr/bin/env python3
"""Writes a paper figure like the dataset example of the paper (fig/dataset_example_zagreb_aug31) for one candidate of make_correspondence_figure.py.

Panels (the layout, colours and styles are those of the template):
  (a) the four cameras at t0 and t0 + 5 s with the numbered correspondences,
  (b) three caption excerpts (scene / action / OSM topology; the text is given with --scene / --action / --topology),
  (c) OSM with the clip's ego path drawn as in the dataset's BEV maps, next to the aerial image of the same ground (both heading-up at t0)
      carrying the noisy GPS, the fused trajectory over the clip (0-5 s) and the following 5-10 s, the position of every available anchor and of the
      four selected ones (A1-A4) with their labels,
  (d) the four selected Mapillary anchors with capture date, NATIX camera and the same numbers.
Output: <out>/<name>/ with the jpgs and the .tex pieces and <out>/<name>.tex (to be copied to the paper's fig/ folder).

Runs in the repo's container on the cluster (needs the prepared OSM data, the satellite tile cache, the trajectories):
  srun ... --environment=vggtslam_env_ext env REPO_DIR=<repo> python make_paper_figure.py --cands anchored2.csv --row 7 --final_json corr2/corr_07_Croatia_final.json ...
"""
import argparse
import json
import math
import os
import shutil
import sys

import cv2
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from pyproj import Transformer

REPO = os.environ.get("REPO_DIR") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(REPO, "scripts", "osm_maps"), os.path.join(REPO, "scripts", "satellite"), REPO]
import make_osm_maps as mm  # noqa: E402
import osm_bev as ob  # noqa: E402
from render_sat import SatRenderer  # noqa: E402
from sources import SOURCES, sources_of  # noqa: E402
from vggt_slam.gps import load_gps_fixes  # noqa: E402
from vggt_slam.paths import DATASET_ROOT, TRAJ_ROOT  # noqa: E402

NATIX = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix"
CAMS = ["front", "left", "right", "rear"]
FW, FH, FG = 2.925, 2.194, 0.08                  # video tile and gap (cm), from the template
TW, TH = 5.4, 4.35                            # map tiles (cm)
AW, AH, AG = 2.9, 2.175, 0.1                    # anchor tile (cm)
DX = 17.4 - 2 * AW - AG                        # left edge of the anchor block (the block ends at x = 17.4)
TX = TW + 0.15                                   # left edge of the aerial tile
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
BADGE = (r"\node[circle,fill=@C@,draw=white,line width=.6pt,inner sep=0pt,minimum size=8pt,text=white,font=\sffamily\bfseries\fontsize{6}{6}\selectfont] "
         r"at (@X@,@Y@) {@N@};")


def marker_tex(px, py, bx, by, color, n):
    return "\n".join([
        f"\\draw[white,line width=2.6pt] ({px:.6f},{py:.6f}) circle (1.8pt);",
        f"\\draw[{color},line width=1pt] ({px:.6f},{py:.6f}) circle (1.8pt);",
        f"\\draw[white,line width=1.5pt] ({px:.6f},{py:.6f}) -- ({bx:.6f},{by:.6f});",
        f"\\draw[{color},line width=.6pt] ({px:.6f},{py:.6f}) -- ({bx:.6f},{by:.6f});",
        BADGE.replace("@C@", color).replace("@X@", f"{bx:.6f}").replace("@Y@", f"{by:.6f}").replace("@N@", str(n))])


def poly(pts):
    return " -- ".join(f"({x:.6f},{y:.6f})" for x, y in pts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cands", required=True)
    ap.add_argument("--row", type=int, required=True)
    ap.add_argument("--final_json", help="the corr_*_final.json of make_correspondence_figure.py (the four pairs)")
    ap.add_argument("--work", help="its work folder (frames and anchor images), e.g. corr2/work")
    ap.add_argument("--maps_only", action="store_true", help="only the map assets (heading-up osm/aerial tiles, traj_paths, map_anchors, map_pins, map_anchor_labels, geometry.json); "
                    "needs --pairs_json instead of --final_json/--work")
    ap.add_argument("--pairs_json", help="with --maps_only: [{n, end: s|e, date: '26 Jun 2014', old_en: [east, north] (m from the 0 s point, optional)}], the selected anchors; "
                    "the Mapillary image is the one captured on that date (nearest to old_en when several)")
    ap.add_argument("--zoom_units", type=float, default=1.72, help="width of the square zoom window of the map figure, in tile units (cm of the 5.4 x 4.35 tile)")
    ap.add_argument("--cache", required=True, help="anchor_rows*.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--res", type=float, default=0.25, help="m per pixel of the map tiles")
    ap.add_argument("--margin_m", type=float, default=25.0)
    ap.add_argument("--min_w_m", type=float, default=200.0, help="minimum width of the map tiles in metres")
    ap.add_argument("--label_offsets", default="", help="manual label positions, cm relative to the 0 s point of the aerial tile: '1:-1.4,-0.5;2:-0.7,-0.6'")
    ap.add_argument("--anchor_pos", default="raw", choices=["raw", "computed"], help="position of the Mapillary images: raw GPS, or the SfM-refined one")
    ap.add_argument("--osm_veil", type=float, default=0.35, help="white veil over the OSM tile (0.35 in the supplementary examples); the ego marker and the path stay at full colour")
    ap.add_argument("--osm_path", action="store_true", help="also draw the dataset's violet ego path into the OSM tile (off by default: the teal/purple trajectories are overlaid in TeX, the violet one would show through underneath)")
    ap.add_argument("--osm_ego", action="store_true", help="also draw the purple ego arrow into the OSM tile (off by default, like the path)")
    ap.add_argument("--scene", default="")
    ap.add_argument("--action", default="")
    ap.add_argument("--topology", default="")
    ap.add_argument("--place", default="Zagreb, Croatia")
    ap.add_argument("--date", default="", help="e.g. '8 Sep 2025'")
    ap.add_argument("--aerial_label", default="Aerial image (DGU Croatia, 2024)")
    ap.add_argument("--osm_data", default=f"{NATIX}/osm_bev/data")
    ap.add_argument("--tiles", default=f"{NATIX}/satellite/tiles")
    a = ap.parse_args()

    r = pd.read_csv(a.cands).iloc[a.row]
    fin = {} if a.maps_only else json.load(open(a.final_json))
    pairs = [] if a.maps_only else fin["pairs"]
    chunk, seg0 = mm.rel_clip(r.clip_id, DATASET_ROOT), int(round(r.t0_s / 5.0))
    chunk = "/".join(chunk.split("/")[:-2])
    root = os.path.join(a.out, a.name)
    os.makedirs(root, exist_ok=True)
    wk = None if a.maps_only else os.path.join(a.work, f"{a.row:02d}")

    # ---------------------------------------------------------------- video frames
    for c in [] if a.maps_only else CAMS:
        for e, t in (("s", 0), ("e", 5)):
            shutil.copy(os.path.join(wk, f"frame_{c.upper()}_{e}.jpg"), os.path.join(root, f"video_{c}{t}.jpg"))

    # ---------------------------------------------------------------- anchors: images, dates, positions
    rows = pd.read_parquet(a.cache)
    rows_all = rows[(rows.chunk == chunk) & rows.segment.isin([seg0, seg0 + 1])].copy()
    rows = rows_all[rows_all.keep_strict].copy()
    ids = set(int(x) for x in rows_all.candidate_id) | set(int(p["mapillary_id"]) for p in pairs)
    meta = ds.dataset(f"{NATIX}/anchors/image_metadata/image_metadata.parquet").to_table(
        columns=["candidate_id", "lon", "lat", "computed_lon", "computed_lat", "captured_at"], filter=ds.field("candidate_id").isin(sorted(ids))).to_pandas().drop_duplicates("candidate_id")
    meta["candidate_id"] = meta.candidate_id.astype(np.int64)
    meta = meta.set_index("candidate_id")

    def pos(cid):                                        # (lon, lat) of a Mapillary image: its raw GPS, or the SfM-refined position (--anchor_pos computed)
        if a.anchor_pos == "computed" and np.isfinite(meta.at[cid, "computed_lon"]) and np.isfinite(meta.at[cid, "computed_lat"]):
            return float(meta.at[cid, "computed_lon"]), float(meta.at[cid, "computed_lat"])
        return float(meta.at[cid, "lon"]), float(meta.at[cid, "lat"])
    dots = {"s": [], "e": []}
    for end, seg in (("s", seg0), ("e", seg0 + 1)):
        for cid in rows[rows.segment == seg].candidate_id.astype(np.int64):
            if cid in meta.index:
                dots[end].append(pos(cid))

    # ---------------------------------------------------------------- trajectories
    session_rel, time_dir, inner, csv = mm.clip_files(r.clip_id, DATASET_ROOT)
    npz = mm.load_result(TRAJ_ROOT, session_rel, inner)
    cp = mm.ClipPath(npz, mm.clip_utm_crs(npz, csv))
    t0 = float(r.t0_s)
    cur = cp.predicted(np.arange(t0, t0 + 5.0 + 1e-6, 0.1))
    fut = cp.predicted(np.arange(t0 + 5.0, min(t0 + 10.0, cp.t1_clip) + 1e-6, 0.1))
    g = load_gps_fixes(csv)
    k = (g["elapsed_s"] >= t0 - 0.5) & (g["elapsed_s"] <= t0 + 10.0 + 0.5)
    gps = np.column_stack([g["easting"][k], g["northing"][k]])
    ll = lambda en: np.column_stack(cp.to_ll.transform(en[:, 0], en[:, 1]))
    cur_ll, fut_ll, gps_ll = ll(cur), ll(fut), ll(gps)
    if a.maps_only:                                      # the selected anchors by capture date (and the position in an older, north-up figure)
        pairs = json.load(open(a.pairs_json))
        ref = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={cur_ll[0][1]} +lon_0={cur_ll[0][0]} +datum=WGS84 +units=m +no_defs", always_xy=True)
        for p in pairs:
            seg = seg0 if p["end"] == "s" else seg0 + 1
            best = None
            for cid in rows_all[rows_all.segment == seg].candidate_id.astype(np.int64):
                if cid not in meta.index:
                    continue
                v_ = meta.at[cid, "captured_at"]
                d = v_ if isinstance(v_, pd.Timestamp) else pd.Timestamp(int(v_), unit="ms")
                if f"{d.day} {MONTHS[d.month - 1]} {d.year}" != p["date"]:
                    continue
                e_, n_ = ref.transform(float(meta.at[cid, "lon"]), float(meta.at[cid, "lat"]))      # the old figures place the images at their raw GPS
                err = 0.0
                if p.get("old_en"):                      # the old tile is north-up or heading-up (the BEV frame): the better of the two
                    th_ = math.radians(float(cp.predicted_heading(t0) if cp.predicted_heading(t0) is not None else r.heading_deg))
                    hu = (e_ * math.cos(th_) - n_ * math.sin(th_), e_ * math.sin(th_) + n_ * math.cos(th_))
                    err = min(math.hypot(e_ - p["old_en"][0], n_ - p["old_en"][1]), math.hypot(hu[0] - p["old_en"][0], hu[1] - p["old_en"][1]))
                if best is None or err < best[0]:
                    best = (err, cid, e_, n_)
            assert best is not None, f"no anchor captured on {p['date']} in segment {seg}"
            p["mapillary_id"] = int(best[1])
            print(f"A{p['n']}: id {best[1]} at ({best[2]:.1f}, {best[3]:.1f}) m, {best[0]:.1f} m from the old pin", flush=True)
    sel_ll = {}
    for p in pairs:
        cid = int(p["mapillary_id"])
        sel_ll[p["n"]] = pos(cid)

    # ---------------------------------------------------------------- the map frame: ego-centred and heading-up at t0, as the dataset's BEV maps
    # (make_osm_maps.py: render at the car's position at t0, heading = the fused motion direction, the 5 s path drawn with a dot per second and
    # the ego marker); the tile is a window of that frame, placed around the trajectory, the anchors and the GPS fixes.
    lon0, lat0 = cur_ll[0]
    heading = cp.predicted_heading(t0)
    heading = float(r.heading_deg) if heading is None else float(heading)
    th = math.radians(heading)
    aeqd0 = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs", always_xy=True)

    def local(lonlat):                                   # heading-up metres around the car at t0 (x right, y up), as osm_bev._local_frame
        q = np.asarray(lonlat, float).reshape(-1, 2)
        e_, n_ = aeqd0.transform(q[:, 0], q[:, 1])
        return np.column_stack([e_ * math.cos(th) - n_ * math.sin(th), e_ * math.sin(th) + n_ * math.cos(th)])

    L = local(np.vstack([cur_ll, fut_ll, gps_ll, np.array(list(sel_ll.values()))]))
    cx, cy = (L[:, 0].min() + L[:, 0].max()) / 2, (L[:, 1].min() + L[:, 1].max()) / 2
    ratio = TW / TH
    W_m = max(np.ptp(L[:, 0]) + 2 * a.margin_m, (np.ptp(L[:, 1]) + 2 * a.margin_m) * ratio, a.min_w_m)
    H_m = W_m / ratio

    def tile_xy(lonlat):
        Q = local(lonlat)
        return np.column_stack([TW * (0.5 + (Q[:, 0] - cx) / W_m), TH * (0.5 + (Q[:, 1] - cy) / H_m)])

    reach = max(abs(cx) + W_m / 2, abs(cy) + H_m / 2) * 1.02
    mr = ob.MapRenderer(a.osm_data, res=a.res, v_kmh=reach * 3.6, t_s=1.0, safety=1.0)
    px = mr.px
    traj = dict(lonlat=cur_ll, ticks=list(range(10, len(cur_ll), 10)))               # a dot per second, as in make_osm_maps.py
    osm = np.ascontiguousarray(mr.render(lat0, lon0, heading, None, ego=a.osm_ego, trajectory=traj if a.osm_path else None, ego_scale=0.5)["image"][:, :, ::-1])
    if a.osm_veil > 0:                                   # as the supplementary examples: the map is veiled in white so that the overlays read first;
        base = np.ascontiguousarray(mr.render(lat0, lon0, heading, None, ego=False, trajectory=None)["image"][:, :, ::-1])
        faded = (base.astype(np.float32) * (1 - a.osm_veil) + 255 * a.osm_veil).astype(np.uint8)
        drawn = (np.abs(osm.astype(np.int16) - base.astype(np.int16)).max(2) > 6).astype(np.uint8)       # pixels of the ego marker and the path: kept at full colour
        drawn = cv2.dilate(drawn, np.ones((3, 3), np.uint8)).astype(bool)
        osm = np.where(drawn[:, :, None], osm, faded)
    aer, missing, names = SatRenderer(a.tiles, sources_of(str(r.region)), px=px, res=a.res).render(lat0, lon0, heading)
    aer = np.ascontiguousarray(aer[:, :, ::-1])
    Wp, Hp = int(round(W_m / a.res)), int(round(H_m / a.res))
    x0, y0 = int(round(px / 2 + (cx - W_m / 2) / a.res)), int(round(px / 2 - (cy + H_m / 2) / a.res))
    for nm, im in (("osm", osm), ("aerial", aer)):
        cv2.imwrite(os.path.join(root, f"{nm}_original_orientation.jpg"), im[y0:y0 + Hp, x0:x0 + Wp], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"heading {heading:.1f} deg; map window {W_m:.0f} x {H_m:.0f} m, tile {Wp} x {Hp} px at {a.res} m/px, aerial missing {missing:.3f}, "
          f"sources {names}", flush=True)

    # ---------------------------------------------------------------- tex: trajectories on the aerial
    cur_t, fut_t, gps_t = tile_xy(cur_ll), tile_xy(fut_ll), tile_xy(gps_ll)
    tj = ["% heading-up basis of the tile (the car at t0 heads up); GPS fixes and fused poses (predicted path) of the sample, drawn above the anchor dots",
          f"\\draw[mapgps] {poly(gps_t)};"]
    tj += [f"\\fill[rgAmber] ({x:.6f},{y:.6f}) circle (.6pt);" for x, y in gps_t]
    tj += [f"\\draw[maptrajhalo] {poly(cur_t)};", f"\\draw[mapcur] {poly(cur_t)};",
           f"\\draw[maptrajhalo] {poly(fut_t)};", f"\\draw[mapfut] {poly(fut_t)};"]
    open(os.path.join(root, "traj_paths.tex"), "w").write("\n".join(tj) + "\n")

    # anchors on the map: every available anchor as a small dot (drawn BELOW the trajectory), the selected ones as pins with labels (above it)
    ma = [f"% all {len(dots['s']) + len(dots['e'])} kept associations ({len(dots['s'])} current, {len(dots['e'])} future)"]
    for end, col in (("s", "rgTeal"), ("e", "rgPlum")):
        for x, y in tile_xy(np.array(dots[end])) if dots[end] else []:
            if 0 <= x <= TW and 0 <= y <= TH:
                ma.append(f"\\fill[{col}!55,draw=white,line width=.2pt] ({x:.6f},{y:.6f}) circle (0.85pt);")
    open(os.path.join(root, "map_anchors.tex"), "w").write("\n".join(ma) + "\n")
    pin_xy = {n_: tile_xy(np.array([ll_]))[0] for n_, ll_ in sel_ll.items()}
    colour = {p["n"]: ("rgTeal" if p["end"] == "s" else "rgPlum") for p in pairs}
    open(os.path.join(root, "map_pins.tex"), "w").write(
        "\n".join(f"\\node[apin,fill={colour[n_]}] at ({x:.6f},{y:.6f}) {{}};" for n_, (x, y) in pin_xy.items()) + "\n")

    zw = zx = zy = None
    if a.maps_only:                                       # square zoom window around the drive and the selected anchors (the pins and labels must lie inside)
        pts = np.vstack([cur_t, np.array(list(pin_xy.values()))])        # the 0-5 s path and the pins; the 5-10 s path is cut at the window edge
        lo_, hi_ = pts.min(0), pts.max(0)
        zw = float(min(max(a.zoom_units, (hi_ - lo_).max() + 0.5), TH))
        zx = float(min(max((lo_[0] + hi_[0]) / 2 - zw / 2, 0), TW - zw))
        zy = float(min(max((lo_[1] + hi_[1]) / 2 - zw / 2, 0), TH - zw))
    bnd = (0.25, TW - 0.25, 0.2, TH - 0.2) if zw is None else (zx + 0.12, zx + zw - 0.12, zy + 0.12, zy + zw - 0.12)
    manual = {int(k.split(":")[0]): np.array([float(v) for v in k.split(":")[1].split(",")]) for k in a.label_offsets.split(";") if k.strip()}
    placed, lab = [], []
    for n_, (x, y) in pin_xy.items():                     # labels pushed away from the path, kept inside the tile and apart from each other
        best, best_s = None, -1e9
        if n_ in manual:
            best = np.array(cur_t[0]) + manual[n_]
            placed.append(tuple(best))
            lab += [f"\\node[alab,fill={colour[n_]}] (L{n_}) at ({best[0]:.6f},{best[1]:.6f}) {{A{n_}}};",
                    f"\\draw[{colour[n_]},line width=.4pt] (L{n_}) -- ({x:.6f},{y:.6f});"]
            continue
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            for d in ((0.5, 0.7) if zw is None else (0.2, 0.3, 0.45)):
                q = np.array([x, y]) + d * np.array([math.cos(ang), math.sin(ang)])
                if not (bnd[0] < q[0] < bnd[1] and bnd[2] < q[1] < bnd[3]):
                    continue
                s_ = min([np.hypot(*(q - np.array(o))) for o in placed + [tuple(v) for v in pin_xy.values() if not np.allclose(v, (x, y))]] + [9.0])
                s_ += 0.4 * np.hypot(*(q - np.array(cur_t[len(cur_t) // 2]))) - 0.01 * d
                if s_ > best_s:
                    best, best_s = q, s_
        placed.append(tuple(best))
        lab += [f"\\node[alab,fill={colour[n_]}] (L{n_}) at ({best[0]:.6f},{best[1]:.6f}) {{A{n_}}};",
                f"\\draw[{colour[n_]},line width=.4pt] (L{n_}) -- ({x:.6f},{y:.6f});"]
    open(os.path.join(root, "map_anchor_labels.tex"), "w").write("\n".join(lab) + "\n")

    if a.maps_only:
        geom = dict(heading_deg=heading, W_m=W_m, H_m=H_m, TW=TW, TH=TH, tile_px=[Wp, Hp], res=a.res, zoom=[zx, zy, zw],
                    start=list(map(float, cur_t[0])), end5=list(map(float, cur_t[-1])), end10=list(map(float, fut_t[-1])),
                    north=[-math.sin(th), math.cos(th)], n_current=len(dots["s"]), n_future=len(dots["e"]), sources=list(names), aerial_missing=float(missing),
                    pins={str(k): list(map(float, v)) for k, v in pin_xy.items()}, anchor_ids={str(p["n"]): p["mapillary_id"] for p in pairs})
        json.dump(geom, open(os.path.join(root, "geometry.json"), "w"), indent=1)
        print("wrote", root, json.dumps(geom), flush=True)
        return

    # ---------------------------------------------------------------- tex: matches on the video frames
    vm = []
    for p in pairs:
        i = CAMS.index(p["camera"].lower())
        fx, fy = p["frame_xy"]
        x = i * (FW + FG) + fx * FW
        y = -0.62 - (0 if p["end"] == "s" else FH + FG) - fy * FH
        bx, by = x + (0.3 if fx < 0.8 else -0.3), y + (-0.3 if fy < 0.5 else 0.3)
        if p.get("badge_frame"):                          # optional override (cm, relative to the marker), e.g. to keep a feature visible
            bx, by = x + p["badge_frame"][0], y + p["badge_frame"][1]
        vm.append(marker_tex(x, y, bx, by, "rgTeal" if p["end"] == "s" else "rgPlum", p["n"]))
    open(os.path.join(root, "video_matches.tex"), "w").write("\n".join(vm) + "\n")

    # ---------------------------------------------------------------- tex + images: the anchors (d)
    cap_by_id = {int(i): int(t) for i, t in zip(rows.candidate_id, rows.captured_at)}
    am = []
    slots = {}
    for p in pairs:                                       # front view column: x = 12.3; side views: 12.3 + AW + AG; current row on top
        col = 0 if p["camera"].lower() == "front" else 1
        row_ = 0 if p["end"] == "s" else 1
        slots[p["n"]] = (DX + col * (AW + AG), -6.04 - row_ * (AH + AG))
    for p in sorted(pairs, key=lambda q: q["n"]):
        n_ = p["n"]
        src = None
        for wd in sorted(os.listdir(a.work)):
            f = os.path.join(a.work, wd, f"anchor_{p['mapillary_id']}.jpg")
            if os.path.exists(f):
                src = f
                break
        im = cv2.imread(src)
        h_im, w_im = im.shape[:2]
        axn, ayn = p["anchor_xy"]
        ta = AW / AH                                       # fill the tile: crop the longer side (window centred on the marker, clamped), no letterbox
        if w_im / h_im > ta * 1.01:
            cw = int(round(h_im * ta)); c0 = int(min(max(axn * w_im - cw / 2, 0), w_im - cw))
            im = im[:, c0:c0 + cw]; axn = (axn * w_im - c0) / cw
        elif w_im / h_im < ta / 1.01:
            chh = int(round(w_im / ta)); r0 = int(min(max(ayn * h_im - chh / 2, 0), h_im - chh))
            im = im[r0:r0 + chh]; ayn = (ayn * h_im - r0) / chh
        cv2.imwrite(os.path.join(root, f"anchor_{n_}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        h_im, w_im = im.shape[:2]
        wc, hc = AW, AW * h_im / w_im
        if hc > AH:
            wc, hc = AH * w_im / h_im, AH
        x, y = slots[n_]
        ix, iy = x + (AW - wc) / 2, y - (AH - hc) / 2
        col = "rgTeal" if p["end"] == "s" else "rgPlum"
        ms = int(cap_by_id.get(int(p["mapillary_id"]), 0) or meta.at[int(p["mapillary_id"]), "captured_at"])
        d = pd.Timestamp(ms, unit="ms")
        mx, my = ix + axn * wc, iy - ayn * hc
        bx, by = mx + (0.3 if axn < 0.8 else -0.3), my + (0.3 if ayn > 0.25 else -0.3)
        am += [f"\\fill[rgMist] ({x:.6f},{y:.6f}) rectangle ++({AW},{-AH});",
               f"\\node[img] at ({ix:.6f},{iy:.6f}) {{\\includegraphics[width={wc:.6f}cm]{{fig/{a.name}/anchor_{n_}.jpg}}}};",
               f"\\draw[{col},line width=1pt] ({x:.6f},{y:.6f}) rectangle ++({AW},{-AH});",
               f"\\node[tag,fill={col}] at ({x + 0.06:.6f},{y - 0.06:.6f}) {{A{n_} \\textperiodcentered{{}} {p['camera'].capitalize()}}};",
               f"\\node[stamp] at ({x + 0.06:.6f},{y - AH + 0.0:.6f}) {{{d.day} {MONTHS[d.month - 1]} {d.year}}};",
               marker_tex(mx, my, bx, by, col, n_)]
    open(os.path.join(root, "anchor_matches.tex"), "w").write("\n".join(am) + "\n")

    # ---------------------------------------------------------------- the figure
    tl = []
    for pt, txt, colr, where in ((cur_t[0], "0\\,s", "rgTeal", "side"), (cur_t[-1], "5\\,s", "rgPlum", "below"), (fut_t[-1], "10\\,s", "rgPlum", "side")):
        x, y = pt
        if where == "below":
            x, y, an = x + 0.10, y - 0.08, "north west"       # the path arrives from below and leaves to the right: free space is right of it, slightly lower
        elif x < TW * 0.6:
            x, y, an = x + 0.12, y, "west"
        else:
            x, y, an = x - 0.12, y, "east"
        tl.append(f"\\node[tlab,text={colr},anchor={an}] at ({x:.6f},{y:.6f}) {{{txt}}};")
    sx, sy = cur_t[0]
    scale = 50.0 / W_m * TW
    boxl = TW - 0.065 - (scale + 0.24)
    v = np.array([-math.sin(th), math.cos(th)])                 # north in the heading-up tile
    tail, tip, lab_n = -0.15 * v, 0.17 * v, 0.30 * v             # north arrow (cm, relative), the letter beyond its tip
    cp_ = np.array([tail, tip, lab_n + [0.055, 0.055], lab_n - [0.055, 0.055]])
    lo, hi = cp_.min(0) - 0.06, cp_.max(0) + 0.06                # tight box around arrow and letter
    sh = np.array([TW - 0.095, TH - 0.107]) - hi                             # box in the top right corner of the tile
    nb, nt, nl, box0, box1 = tail + sh, tip + sh, lab_n + sh, lo + sh, hi + sh
    tex = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_figure_template.tex")).read()
    n_dots = len(dots["s"]) + len(dots["e"])
    rep = {"@NAME@": a.name, "@PLACE@": a.place, "@DATE@": a.date, "@SCENE@": a.scene, "@ACTION@": a.action, "@TOPOLOGY@": a.topology,
           "@AERIAL_LABEL@": a.aerial_label, "@START@": f"{sx:.6f},{sy:.6f}", "@TIMELABELS@": "\n      ".join(tl),
           "@SCALE@": f"{scale:.6f}", "@NB@": f"{nb[0]:.4f},{nb[1]:.4f}", "@NBOX0@": f"{box0[0]:.4f},{box0[1]:.4f}", "@NBOX1@": f"{box1[0]:.4f},{box1[1]:.4f}", "@NT@": f"{nt[0]:.4f},{nt[1]:.4f}", "@NL@": f"{nl[0]:.4f},{nl[1]:.4f}", "@BOXL@": f"{boxl:.4f}", "@LX0@": f"{boxl + 0.12:.4f}", "@LXC@": f"{boxl + 0.12 + scale / 2:.4f}", "@NDOTS@": str(n_dots), "@NCUR@": str(len(dots["s"])), "@NFUT@": str(len(dots["e"])),
           "@TW@": str(TW), "@TH@": str(TH), "@TX@": f"{TX:.4f}", "@TR@": f"{TW - 0.065:.4f}", "@DX@": f"{DX:.4f}", "@AW@": str(AW), "@AH@": str(AH), "@AG@": str(AG), "@LEGX@": f"{2 * TW + 0.15:.4f}"}
    inp = f"\\input{{fig/{a.name}/map_anchors}}"
    for suf, below in (("", True), ("_dotsfront", False)):
        t_ = tex.replace("@DOTS_BELOW@", inp if below else "").replace("@DOTS_ABOVE@", "" if below else inp).replace("@SUF@", suf)
        for k_, v_ in rep.items():
            t_ = t_.replace(k_, v_)
        open(os.path.join(a.out, a.name + suf + ".tex"), "w").write(t_)
    print("wrote", os.path.join(a.out, a.name + ".tex"), "and", root)


if __name__ == "__main__":
    main()
