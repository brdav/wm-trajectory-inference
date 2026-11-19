#!/usr/bin/env python3
"""Finds samples for a paper figure: an urban turn with an accurate ego trajectory, a readable OSM map, an aerial image and
(optionally) street-view anchors at both ends of the 5 s clip.

Candidates come from the OSM map index (<maps>/index*.jsonl, one record per 5 s sample) and are kept when
  - the ego turns:           |path_turn_deg| in --turn_min..--turn_max (path_turn_deg: last second vs first second of the path, + = right)
  - the trajectory is good:  snippet_err_mean_m / snippet_err_max_m (fused path vs map-matched route over exactly these 5 s) and the
                             clip's map_match_error_mean_m are small; the clip is QC'd `fused` (the maps only exist for those)
  - the car moves at urban speed (path_length_m in --len_min..--len_max, i.e. not standing in front of a light)
  - the scene is urban:      the route text (<text>/index*.jsonl) mentions a junction / traffic lights / a crossing (--no_text to skip),
                             and by default traffic lights specifically (--no_lights to drop that)
  - an aerial image exists   (<sat>/*/*.zip index.jsonl) with at most --max_missing of the crop uncovered
  - the sample has no seam defect (SEAM_FLAGS parquet; --no_seams to skip)
  - the next sample of the same clip exists: its start is the END of this clip (exact end position and heading, for the anchors)
Candidates are scored (smaller trajectory error, more urban features, a turn near 90 degrees and a mid-range speed score higher) and
at most --per_session per session / --per_country per country are kept, so the list is diverse.

--mapillary_token T additionally asks Mapillary (graph.mapillary.com, needs internet: run it on a login node) for the images within
--anchor_radius m of the start and of the end, split into front (camera within 35 deg of the ego heading), left and right (90 +- 45 deg),
and drops candidates without a front AND a side image at both ends (--min_anchor). Columns: start_front/left/right, end_front/...,
newest capture year at start/end. Mapillary's `compass_angle` is a bearing; the ego heading is taken as `heading_deg` of the index (bearing of travel).

--sheet DIR writes one PNG per candidate (OSM map | aerial image, with the caption and numbers) so they can be flipped through.

Usage (cluster, needs pandas, pyarrow, numpy, opencv; python3 -I is not needed, nothing here is untrusted):
  python3 scripts/figures/find_figure_candidates.py --out candidates.csv --sheet $SCRATCH/fig_cands --top 60 --countries Croatia Switzerland
  python3 scripts/figures/find_figure_candidates.py ... --mapillary_token MLY|... --top 40
"""
import argparse
import glob
import io
import json
import math
import os
import sys
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

NATIX = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix"
URBAN_WORDS = ("traffic lights", "crossing", "intersection", "junction", "roundabout")
OSM_COLS = ["image", "clip_id", "sample_id", "t0_s", "lat", "lon", "heading_deg", "region", "path_length_m", "mean_speed_kmh",
            "n_features", "path_turn_deg", "map_match_error_mean_m", "snippet_err_mean_m", "snippet_err_max_m", "path_drawn"]


def read_jsonl_glob(pattern, cols=None):
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                rows.append({c: r.get(c) for c in cols} if cols else r)
    return pd.DataFrame(rows)


def read_sat_index(sat):
    """sample_id -> (zip path, entry name, missing, sources) for every aerial image."""
    out = {}
    for zp in glob.glob(f"{sat}/**/*.zip", recursive=True):
        try:
            with zipfile.ZipFile(zp) as zf:
                if "index.jsonl" not in zf.namelist():
                    continue
                for line in zf.read("index.jsonl").decode().splitlines():
                    r = json.loads(line)
                    out[r["sample_id"]] = (zp, r["image"], r["missing"], ",".join(r["sources"]))
        except zipfile.BadZipFile:
            print("bad zip", zp, file=sys.stderr)
    return out


def bearing_diff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def mapillary_around(lat, lon, heading, token, radius):
    """Counts of Mapillary images near a point by camera direction relative to `heading`, and the newest capture year."""
    dlat = radius / 111320.0
    dlon = radius / (111320.0 * math.cos(math.radians(lat)))
    q = dict(access_token=token, fields="id,captured_at,compass_angle,computed_compass_angle,computed_geometry,is_pano",
             bbox=f"{lon - dlon},{lat - dlat},{lon + dlon},{lat + dlat}", limit=500)
    with urllib.request.urlopen("https://graph.mapillary.com/images?" + urllib.parse.urlencode(q), timeout=60) as r:
        data = json.load(r)["data"]
    n = dict(front=0, left=0, right=0, pano=0)
    newest = 0
    for im in data:
        if "computed_geometry" in im:
            x, y = im["computed_geometry"]["coordinates"]
            if math.hypot((x - lon) * 111320.0 * math.cos(math.radians(lat)), (y - lat) * 111320.0) > radius:
                continue
        if im.get("is_pano"):
            n["pano"] += 1
            continue
        ang = im.get("computed_compass_angle", im.get("compass_angle"))
        if ang is None:
            continue
        d = bearing_diff(ang, heading)
        kind = "front" if abs(d) <= 35 else "right" if 45 <= d <= 135 else "left" if -135 <= d <= -45 else "other"
        n[kind] = n.get(kind, 0) + 1
        newest = max(newest, int(im.get("captured_at", 0)) // 31557600000 + 1970)
    return n, newest


def score(df, a):
    err = df.snippet_err_mean_m.clip(lower=0.2)
    s = -2.0 * err - 0.5 * df.snippet_err_max_m.fillna(5) - 0.2 * df.map_match_error_mean_m.fillna(5)
    s += -abs(df.path_turn_deg.abs() - 90) / 30.0                              # near a right angle reads best in a figure
    s += -abs(df.path_length_m - 40) / 20.0                                    # ~ 5 s at 29 km/h: a turn at walking-to-urban speed
    s += 0.1 * df.n_features.clip(upper=400) / 40.0 + 1.5 * df.n_urban_words
    s += -1.0 * df.missing
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--maps", default=f"{NATIX}/osm_bev/maps_predicted")
    ap.add_argument("--text", default=f"{NATIX}/osm_bev/text_predicted")
    ap.add_argument("--sat", default=f"{NATIX}/satellite/images")
    ap.add_argument("--seam_flags", default=f"{NATIX}/manifest/samples_24fps_seams.parquet")
    ap.add_argument("--out", default="candidates.csv")
    ap.add_argument("--sheet", help="folder for one OSM | aerial PNG per candidate")
    ap.add_argument("--countries", nargs="*", help="keep only these regions (the index's `region`)")
    ap.add_argument("--exclude_regions", nargs="*", default=["United States", "United Kingdom", "Myanmar", "Liberia"],
                    help="drop regions starting with these (miles per hour countries: the OSM speed limits and the route text would be in mph)")
    ap.add_argument("--exclude_csv", nargs="*", default=[], help="drop the samples of these candidate csvs (examples already looked at)")
    ap.add_argument("--turn_min", type=float, default=60)
    ap.add_argument("--turn_max", type=float, default=120)
    ap.add_argument("--side", choices=["any", "left", "right"], default="any")
    ap.add_argument("--len_min", type=float, default=20)
    ap.add_argument("--len_max", type=float, default=70)
    ap.add_argument("--max_snippet_err", type=float, default=1.0, help="snippet_err_mean_m (m)")
    ap.add_argument("--max_snippet_max_err", type=float, default=2.5)
    ap.add_argument("--max_mm_err", type=float, default=3.0, help="clip's map_match_error_mean_m (m)")
    ap.add_argument("--max_missing", type=float, default=0.05)
    ap.add_argument("--min_features", type=int, default=150, help="OSM features in the crop (urban = many)")
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--no_lights", action="store_true", help="do not require traffic lights on the OSM route (default: required)")
    ap.add_argument("--no_seams", action="store_true")
    ap.add_argument("--per_session", type=int, default=1)
    ap.add_argument("--per_country", type=int, default=15)
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--mapillary_token")
    ap.add_argument("--anchor_radius", type=float, default=30)
    ap.add_argument("--min_anchor", type=int, default=1, help="front and side images wanted at each end")
    a = ap.parse_args()

    df = read_jsonl_glob(f"{a.maps}/index*.jsonl", OSM_COLS)
    print(f"{len(df)} OSM index records", flush=True)
    df = df[df.path_drawn.fillna(False).astype(bool)]
    df["session"] = df.clip_id.str.rsplit("/", n=3).str[0]
    # the END of this sample = the start of the next sample of the same clip (5 s later): exact end position and heading
    nxt = df[["clip_id", "t0_s", "lat", "lon", "heading_deg"]].copy()
    nxt["t0_s"] = (nxt.t0_s - 5.0).round(1)
    nxt = nxt.rename(columns=dict(lat="end_lat", lon="end_lon", heading_deg="end_heading_deg")).drop_duplicates(["clip_id", "t0_s"])
    df["t0_key"] = df.t0_s.round(1)
    df = df.merge(nxt, left_on=["clip_id", "t0_key"], right_on=["clip_id", "t0_s"], how="inner", suffixes=("", "_n")).drop(columns=["t0_s_n", "t0_key"])
    print(f"{len(df)} with a following sample (end point known)", flush=True)

    t = df.path_turn_deg.abs().between(a.turn_min, a.turn_max)
    if a.side != "any":
        t &= (df.path_turn_deg > 0) if a.side == "right" else (df.path_turn_deg < 0)
    keep = (t & df.path_length_m.between(a.len_min, a.len_max) & (df.snippet_err_mean_m <= a.max_snippet_err)
            & (df.snippet_err_max_m <= a.max_snippet_max_err) & (df.map_match_error_mean_m <= a.max_mm_err)
            & (df.n_features >= a.min_features))
    if a.countries:
        keep &= df.region.isin(a.countries)
    if a.exclude_regions:
        keep &= ~df.region.astype(str).str.startswith(tuple(a.exclude_regions))
    for f in a.exclude_csv:
        keep &= ~df.sample_id.isin(set(pd.read_csv(f).sample_id))
    df = df[keep].copy()
    print(f"{len(df)} turns with a good trajectory", flush=True)

    df["caption"] = ""
    df["n_urban_words"] = 0
    if not a.no_text:
        tx = read_jsonl_glob(f"{a.text}/index*.jsonl", ["sample_id", "caption"]).drop_duplicates("sample_id")
        df = df.drop(columns=["caption"]).merge(tx, on="sample_id", how="left")
        df["caption"] = df.caption.fillna("")
        df["n_urban_words"] = df.caption.str.lower().map(lambda c: sum(w in c for w in URBAN_WORDS))
        df = df[(df.n_urban_words >= 1) & ~df.caption.str.contains("mph")]
        print(f"{len(df)} with an urban route text", flush=True)
        if not a.no_lights:                                                       # the caption names a light only if OSM has one on the path
            df = df[df.caption.str.lower().str.contains("traffic lights")]
            df["n_urban_words"] += 1
            print(f"{len(df)} with traffic lights on the OSM route", flush=True)

    if not a.no_seams and os.path.exists(a.seam_flags):
        sf = pd.read_parquet(a.seam_flags, columns=["sample_id", "seam_defect"])
        bad = set(sf.sample_id[sf.seam_defect.fillna(False)])
        df = df[~df.sample_id.isin(bad)]
        print(f"{len(df)} without a seam defect", flush=True)

    sat = read_sat_index(a.sat)
    df = df[df.sample_id.isin(sat)].copy()
    df["sat_zip"], df["sat_entry"], df["missing"], df["sat_sources"] = zip(*[sat[s] for s in df.sample_id]) if len(df) else ([], [], [], [])
    df = df[df.missing <= a.max_missing]
    print(f"{len(df)} with an aerial image", flush=True)
    if df.empty:
        sys.exit("nothing left; relax the thresholds")

    df["score"] = score(df, a)
    df = df.sort_values("score", ascending=False)
    df = df.groupby("session").head(a.per_session)
    df = df.groupby("region").head(a.per_country).head(a.top * (4 if a.mapillary_token else 1))
    print(f"{len(df)} candidates after diversity limits", flush=True)

    if a.mapillary_token:
        rows = []
        for r in df.itertuples():
            try:
                s, ys = mapillary_around(r.lat, r.lon, r.heading_deg, a.mapillary_token, a.anchor_radius)
                e, ye = mapillary_around(r.end_lat, r.end_lon, r.end_heading_deg, a.mapillary_token, a.anchor_radius)
            except Exception as ex:                                              # rate limit / network: keep going
                print("mapillary failed", r.sample_id, repr(ex), file=sys.stderr)
                s = e = dict(front=-1, left=-1, right=-1, pano=-1)
                ys = ye = 0
            rows.append(dict(start_front=s["front"], start_left=s["left"], start_right=s["right"], start_year=ys,
                             end_front=e["front"], end_left=e["left"], end_right=e["right"], end_year=ye))
        df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
        ok = ((df.start_front >= a.min_anchor) & (df.start_left + df.start_right >= a.min_anchor)
              & (df.end_front >= a.min_anchor) & (df.end_left + df.end_right >= a.min_anchor))
        df = df[ok].copy()
        df["score"] += 0.3 * (df[["start_front", "end_front"]].clip(upper=5).sum(axis=1)) + 0.05 * (df.start_year.clip(lower=2015) - 2015)
        df = df.sort_values("score", ascending=False)
        print(f"{len(df)} with anchors at both ends", flush=True)

    df = df.head(a.top)
    drop = ["path_drawn", "t0_s_y"]
    df.drop(columns=[c for c in drop if c in df.columns]).to_csv(a.out, index=False)
    print(f"wrote {len(df)} candidates -> {a.out}")
    cols = ["region", "session", "t0_s", "path_turn_deg", "path_length_m", "snippet_err_mean_m", "map_match_error_mean_m", "score"]
    print(df[[c for c in cols if c in df.columns]].round(2).to_string(index=False))

    if a.sheet:
        import cv2
        os.makedirs(a.sheet, exist_ok=True)
        for i, r in enumerate(df.itertuples()):
            zname, name = r.image.split("::")
            with zipfile.ZipFile(os.path.join(a.maps, zname)) as zf:
                osm = cv2.imdecode(np.frombuffer(zf.read(name), np.uint8), cv2.IMREAD_COLOR)
            with zipfile.ZipFile(r.sat_zip) as zf:
                aer = cv2.imdecode(np.frombuffer(zf.read(r.sat_entry), np.uint8), cv2.IMREAD_COLOR)
            h = 768
            sheet = np.full((h + 70, 2 * h, 3), 255, np.uint8)
            sheet[70:70 + osm.shape[0], :osm.shape[1]] = osm[:h]
            sheet[70:70 + aer.shape[0], h:h + aer.shape[1]] = aer[:h]
            cv2.putText(sheet, f"{i:02d} {r.region} turn {r.path_turn_deg:+.0f} deg  len {r.path_length_m:.0f} m  err {r.snippet_err_mean_m:.2f}/"
                        f"{r.snippet_err_max_m:.2f} m  mm {r.map_match_error_mean_m:.1f} m", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            cv2.putText(sheet, r.sample_id[-90:], (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
            cv2.imwrite(os.path.join(a.sheet, f"{i:02d}_{r.region.replace(' ', '_')}_{r.sample_id[-24:].replace('/', '_')}.png"), sheet)
        print(f"contact sheets -> {a.sheet}")


if __name__ == "__main__":
    main()
