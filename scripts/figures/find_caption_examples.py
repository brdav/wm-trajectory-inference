#!/usr/bin/env python3
"""Candidates for the topology-caption figure: segments whose `caption_no_motion` (text_predicted/index.jsonl) shows a given feature,
with their map image (maps_predicted), as one contact sheet per category plus candidates.json to inspect and choose from.

Categories (all: the path is drawn, the sample's snippet / map-match errors are small, the caption is short, one clip appears once,
at most two candidates per country):
  roundabout      a roundabout ahead ("At about N m: a roundabout")
  roundabout_left the same in a country that drives on the left (Ireland, Japan, ...)
  lanes           the number of lanes changes along the path (the limit does not)
  change          the speed limit changes along the path ("After about N m it is on ..." with another limit)
  japan           left-hand traffic in Japan with an event or a change of road
  us_stop         United States (speeds in mph) with a stop sign
  tunnel, level_crossing, u_turn

  python scripts/figures/find_caption_examples.py --text <text_predicted/index.jsonl> --maps <maps_predicted> --out <dir> [--per-cat 8]
"""
import argparse
import collections
import json
import random
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np

LIMIT = re.compile(r"(\d+) (?:km/h|mph) limit")
LANES = re.compile(r"(\d+) lanes")
CHANGE = re.compile(r"After about \d+ m it is on")


def events(c):
    return len(re.findall(r"At about \d+ m:|At the start:", c))


def category(r):
    c = r["caption_no_motion"]
    if len(c) > 330 or "possibly" in c:
        return []
    out = []
    if "a roundabout" in c and events(c) <= 2 and not CHANGE.search(c):
        out.append("roundabout_left" if "drives on the left" in c else "roundabout")
    if CHANGE.search(c):
        lim = LIMIT.findall(c)
        if len(set(lim)) >= 2 and "likely" not in c and "probably" not in c and events(c) <= 1:
            out.append("change")
    if CHANGE.search(c):
        lanes, lim = LANES.findall(c), LIMIT.findall(c)
        if len(set(lanes)) >= 2 and len(set(lim)) <= 1 and "likely" not in c and "probably" not in c and events(c) <= 2:
            out.append("lanes")
    if r.get("region") == "Japan" and "drives on the left" in c and (events(c) >= 1 or CHANGE.search(c)):
        out.append("japan")
    if str(r.get("region", "")).startswith("United States") and "a stop sign" in c and events(c) <= 2:
        out.append("us_stop")
    if "in a tunnel" in c:
        out.append("tunnel")
    if "a level crossing" in c:
        out.append("level_crossing")
    if "U-turn" in c:
        out.append("u_turn")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", required=True)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-cat", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cats", nargs="*", help="only these categories")
    a = ap.parse_args()

    pool = collections.defaultdict(list)
    with open(a.text) as f:
        for ln in f:
            if '"caption_no_motion"' not in ln:
                continue
            r = json.loads(ln)
            if not r.get("path_drawn") or r.get("path_length_m", 0) < 20:
                continue
            if (r.get("snippet_err_mean_m") or 0) > 1.5 or (r.get("map_match_error_mean_m") or 0) > 2.0:
                continue
            for cat in category(r):
                pool[cat].append(r)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cands = {}
    for cat, rows in pool.items():
        if a.cats and cat not in a.cats:
            continue
        rng.shuffle(rows)
        seen_clip, per_country, picked = set(), collections.Counter(), []
        for r in rows:
            if r["clip_id"] in seen_clip or per_country[r["region"]] >= 2:
                continue
            seen_clip.add(r["clip_id"])
            per_country[r["region"]] += 1
            picked.append(r)
            if len(picked) == a.per_cat:
                break
        ims = []
        for i, r in enumerate(picked):
            z, n = r["image"].split("::")
            with zipfile.ZipFile(Path(a.maps) / z) as zf:
                im = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out / f"{cat}_{i}.png"), im)
            im = cv2.resize(im, (384, 384))
            cv2.putText(im, f"{cat} #{i}", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            ims.append(im)
        if ims:
            cols = 4
            while len(ims) % cols:
                ims.append(np.full_like(ims[0], 255))
            cv2.imwrite(str(out / f"sheet_{cat}.png"), np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]))
        cands[cat] = [dict(n=i, region=r["region"], image=r["image"], sample_id=r["sample_id"], lat=r["lat"], lon=r["lon"],
                           caption=r["caption_no_motion"]) for i, r in enumerate(picked)]
        print(cat, len(rows), "matching,", len(picked), "picked")
    json.dump(cands, open(out / "candidates.json", "w"), indent=1)


if __name__ == "__main__":
    main()
