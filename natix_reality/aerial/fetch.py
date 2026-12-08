"""Fetch the orthophoto tiles that the aerial images of a region need into the tile cache (see tiles.py).

The tiles are determined from the map index (one record per map image, with the lat/lon of the crop centre): every tile
touched by the axis-aligned window around any segment is fetched once, however many segments share it. For each region
the sources of sources.py are tried in priority order; a tile comes from the first source that has imagery for it, and
tiles a source serves only outside its `poly` / `bbox` are left to the next one. A source that needs a personal access
key (`key_env` in sources.py) is skipped while the environment variable is not set; the files of the "geotiffs" source
(Romania, about 20 GB) are downloaded once before its tiles are cut (see geotiffs.py).

The work is split per parent tile (one zip) and is resumable: tiles already in the cache are skipped, and a parent
that fails (a server outage) is reported and picked up by the next run. All requests share one global rate limit.

  python3 -m natix_reality.aerial.fetch --maps <map output dir> --cache <tile cache> --regions Switzerland Austria
"""
import argparse
import glob
import json
import random
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

from natix_reality import paths
from natix_reality.aerial import cog, geotiffs, native, sheets
from natix_reality.aerial.sources import SOURCES, ZOOM, is_available, sources_of, tile_url, tiles_in_source
from natix_reality.aerial.tiles import (
    PARENT_DZ,
    TileCache,
    parent_tiles,
    parent_zip,
    read_parent,
    tile_centre_lonlat,
    window_tile_ids,
    write_parent,
)

UA = "natix-reality-aerial/1.0 (research dataset tile fetcher)"
# half side of the window around a segment that its crop can touch: the heading-up 384 m square needs
# 384 * sqrt(2) / 2 = 272 m, plus a margin
HALF_M = 285.0
BLOCK_SHIFT = 4                # raster sources are painted in blocks of 2^4 x 2^4 tiles


class Limiter:
    """Global rate limit: at most `per_s` calls of wait() per second across all threads."""

    def __init__(self, per_s: float):
        self.dt, self.t, self.lock = 1.0 / per_s, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            self.t = max(self.t + self.dt, now)
            d = self.t - now
        if d > 0:
            time.sleep(d)


def is_blank(b: bytes) -> bool:
    """WMS/tile servers answer outside their coverage with a flat white/black/transparent image instead of an error."""
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
    return im is None or im.std() < 1.5


def crop_left(b: bytes | None, n: int) -> bytes | None:
    """Cut the n extra left columns requested from services that burn a text strip into the left edge."""
    if not n or b is None:
        return b
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[:, n:]
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def get_tile(sess: requests.Session, lim: Limiter, url: str, tries: int = 10) -> bytes | None:
    """Jpeg bytes of a tile, None if the source has no (non-blank) tile there.

    Retries with a backoff of up to 60 s (about 6 min in total, to ride out server outages) and raises afterwards."""
    for k in range(tries):
        lim.wait()
        try:
            r = sess.get(url, timeout=60)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image") and len(r.content) > 0:
                return None if is_blank(r.content) else r.content
            if r.status_code in (404, 204, 410) or (r.status_code == 200 and len(r.content) == 0):
                return None
            if r.status_code == 400 and b"OutOfRange" in r.content[:2000]:    # WMTS TileOutOfRange
                return None
        except requests.RequestException:
            pass
        time.sleep(min(60, 2 ** k))
    raise RuntimeError(f"giving up: {re.sub(r'authKey=[^&]+', 'authKey=***', url)}")


def read_segments(maps: str, regions: set[str], limit: int | None) -> dict:
    """{region: (lat array, lon array)} of the segments of the map index; `limit`: random subset per region."""
    by = defaultdict(lambda: ([], []))
    for f in sorted(glob.glob(f"{maps}/index*.jsonl")):
        with open(f) as fh:
            for ln in fh:
                r = json.loads(ln)
                if r["region"] in regions:
                    by[r["region"]][0].append(r["lat"])
                    by[r["region"]][1].append(r["lon"])
    out = {}
    for reg, (la, lo) in by.items():
        idx = list(range(len(la)))
        if limit and len(idx) > limit:
            idx = random.Random(0).sample(idx, limit)
        out[reg] = (np.array(la)[idx], np.array(lo)[idx])
    return out


def _fetch_parent(cache, src, item, sess, lim):
    """Fetch the tiles `item[1]` of parent `item[0]` from source `src` and merge them into the parent zip."""
    p, tl = item                                               # tiles not in the parent zip yet
    cfg = SOURCES[src]
    kind = cfg["kind"]
    if kind in ("cog", "sheets", "geotiffs"):                  # raster sources are painted in blocks
        blocks = defaultdict(list)
        for x, y in tl:
            blocks[(x >> BLOCK_SHIFT, y >> BLOCK_SHIFT)].append((x, y))
        tiles = {}
        for bl in blocks.values():
            tiles.update(cog.render_tiles(cfg, ZOOM, bl) if kind == "cog"
                         else geotiffs.render_tiles(cache, src, cfg, ZOOM, bl) if kind == "geotiffs"
                         else sheets.render_tiles(cache, src, ZOOM, bl, sess))
    else:
        def fetch(url):
            return get_tile(sess, lim, url)

        if kind == "arcgis":
            tiles = {(x, y): native.arcgis_tile(cfg, ZOOM, x, y, fetch) for x, y in tl}
        elif cfg.get("crs"):                                   # a WMS asked in its native coordinate system
            tiles = {(x, y): native.wms_tile(cfg, ZOOM, x, y, fetch) for x, y in tl}
        else:
            tiles = {(x, y): crop_left(get_tile(sess, lim, tile_url(src, ZOOM, x, y)), cfg.get("crop_left", 0))
                     for x, y in tl}
    path = parent_zip(cache, src, ZOOM, *p)
    write_parent(path, {**read_parent(path), **tiles})
    return len(tl), sum(b is None for b in tiles.values())


def _fetch_source(cache, src, sel_xy, sess, lim, workers):
    """Fetch the tiles `sel_xy` [(x, y)] of a downloadable source, parent zip by parent zip."""
    if SOURCES[src]["kind"] == "geotiffs":
        geotiffs.ensure_downloaded(cache, src, SOURCES[src], sess)
    parents = defaultdict(list)
    for x, y in sel_xy:
        parents[(x >> PARENT_DZ, y >> PARENT_DZ)].append((x, y))
    have = {p: parent_tiles(parent_zip(cache, src, ZOOM, *p)) for p in parents}       # earlier runs fetched some
    todo = {p: [t for t in tl if t not in have[p]] for p, tl in parents.items() if any(t not in have[p] for t in tl)}
    print(f"  [{src}] {len(sel_xy)} tiles in {len(parents)} parents ({len(todo)} to fetch)", flush=True)
    t0, done, miss = time.time(), 0, 0

    def safe_parent(item):
        try:
            return _fetch_parent(cache, src, item, sess, lim)
        except Exception as e:                                 # a dead server must not stop the other blocks
            print(f"    FAILED block {item[0]}: {e}", flush=True)
            return 0, 0

    with ThreadPoolExecutor(workers) as ex:
        for k, (nt, nm) in enumerate(ex.map(safe_parent, todo.items()), 1):
            done, miss = done + nt, miss + nm
            if k % 20 == 0 or k == len(todo):
                print(f"    {k}/{len(todo)} parents, {done} tiles ({miss} missing), "
                      f"{done / (time.time() - t0):.1f} tiles/s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", default=paths.map_images_dir(),
                    help="map output dir (index*.jsonl, one record per map image)")
    ap.add_argument("--cache", default=str(Path(paths.AERIAL_ROOT) / "tiles"), help="tile cache")
    ap.add_argument("--regions", nargs="+", required=True)
    ap.add_argument("--limit-segments", type=int, help="random subset of segments per region (pilot)")
    ap.add_argument("--rate", type=float, default=10.0, help="max requests per second (all workers)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true",
                    help="only count the tiles per source (and those no source serves)")
    a = ap.parse_args()

    n = 2 ** ZOOM
    sess = requests.Session()
    sess.headers["User-Agent"] = UA
    lim = Limiter(a.rate)
    for reg, (la, lo) in read_segments(a.maps, set(a.regions), a.limit_segments).items():
        ids = window_tile_ids(la, lo, ZOOM, HALF_M)
        xs, ys = ids % n, ids // n
        srcs = sources_of(reg)
        print(f"{reg}: {len(la)} segments, {len(ids)} tiles, sources {srcs or 'NONE'}", flush=True)
        remaining = np.ones(len(ids), bool)                    # tiles no source has yet
        for src in srcs:
            sel = np.flatnonzero(remaining & tiles_in_source(a.cache, src, *tile_centre_lonlat(xs, ys, ZOOM)))
            if not is_available(SOURCES[src]):
                print(f"  [{src}] skipped: set {SOURCES[src]['key_env']} (personal key of the service)", flush=True)
                continue
            if a.dry_run:
                print(f"  [{src}] {len(sel)} tiles")
                remaining[sel] = False
                continue
            sel_xy = list(zip(xs[sel].tolist(), ys[sel].tolist()))
            _fetch_source(a.cache, src, sel_xy, sess, lim, a.workers)
            tc = TileCache(a.cache, src, ZOOM)
            got = np.array([tc.get(x, y) is not None for x, y in sel_xy], bool)
            remaining[sel[got]] = False
            print(f"  [{src}] has imagery for {int(got.sum())} of {len(sel)} tiles", flush=True)
        print(f"{reg}: {'no source for' if a.dry_run else 'no imagery for'} {int(remaining.sum())} of {len(ids)} tiles "
              f"({100 * remaining.mean():.1f} %)", flush=True)


if __name__ == "__main__":
    main()
