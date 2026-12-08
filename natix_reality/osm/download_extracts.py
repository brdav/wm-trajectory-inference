#!/usr/bin/env python3
"""Download the whole-region OSM extracts (Geofabrik) the dataset spans and build their spatial indexes.

GPS fusion crops the roads around a recording from these extracts locally (natix_reality/ego/gps_osm/map_match.py).
A raw .osm.pbf has no spatial index, so a SQLite R-tree index over each region's highway ways is built after the
download; any later bounding-box lookup then takes milliseconds.

Usage:
    python -m natix_reality.osm.download_extracts --out_dir DIR [--workers 6] [--index_workers 4] \\
        [--dry_run] [--skip_index]

--dry_run: only HEAD-request every URL and report the total size.
--skip_index: download only, skip building the spatial indexes.

Output: {out_dir}/{region_key}.osm.pbf and {region_key}.osm.pbf.spatial_index.sqlite, where region_key is a key
of natix_reality/osm/geofabrik.py with "/" replaced by "_" (e.g. "United States_Ohio").
"""
import argparse
import concurrent.futures
import os
import sys
import urllib.request

from natix_reality.osm.geofabrik import BASE, all_targets
from natix_reality.paths import OSM_EXTRACTS


def _head_size(path):
    req = urllib.request.Request(f"{BASE}/{path}-latest.osm.pbf", method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return int(resp.headers.get("Content-Length", 0))


def _download(path, dest):
    tmp = dest + ".part"
    req = urllib.request.Request(f"{BASE}/{path}-latest.osm.pbf")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)


def _index_one(dest):
    """Build the spatial index of one extract. Runs in its own process: the work is CPU-bound Python."""
    from natix_reality.ego.gps_osm.map_match import _build_spatial_index, _spatial_index_path

    index_path = _spatial_index_path(dest)
    if os.path.exists(index_path):
        return "already indexed"
    _build_spatial_index(dest, index_path)
    return f"indexed ({os.path.getsize(index_path) / 1e6:.0f} MB)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=OSM_EXTRACTS, help="folder of the extracts")
    p.add_argument("--workers", type=int, default=6, help="Concurrent downloads")
    p.add_argument("--index_workers", type=int, default=4,
                   help="Concurrent spatial-index builds (processes); a large country can need several GB of RAM")
    p.add_argument("--dry_run", action="store_true", help="Only HEAD-check sizes, don't download or index")
    p.add_argument("--skip_index", action="store_true", help="Download only, skip spatial-index building")
    args = p.parse_args()

    targets = list(all_targets())
    os.makedirs(args.out_dir, exist_ok=True)

    if args.dry_run:
        total = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_head_size, path): (key, path) for key, path in targets}
            for fut in concurrent.futures.as_completed(futs):
                key, path = futs[fut]
                try:
                    size = fut.result()
                    total += size
                    print(f"{key}: {size / 1e6:.0f} MB")
                except Exception as e:
                    print(f"{key}: FAILED ({e})", file=sys.stderr)
        print(f"Total: {total / 1e9:.1f} GB across {len(targets)} regions")
        return

    def work(item):
        key, path = item
        dest = os.path.join(args.out_dir, key.replace("/", "_") + ".osm.pbf")
        if os.path.exists(dest):
            return key, dest, "already downloaded"
        try:
            _download(path, dest)
            return key, dest, f"downloaded ({os.path.getsize(dest) / 1e6:.0f} MB)"
        except Exception as e:
            return key, dest, f"FAILED: {e}"

    done = 0
    dests = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for key, dest, status in pool.map(work, targets):
            done += 1
            print(f"[{done}/{len(targets)}] {key}: {status}", flush=True)
            if not status.startswith("FAILED"):
                dests.append((key, dest))

    if args.skip_index:
        return
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.index_workers) as pool:
        futs = {pool.submit(_index_one, dest): key for key, dest in dests}
        for fut in concurrent.futures.as_completed(futs):
            key = futs[fut]
            done += 1
            try:
                status = fut.result()
            except Exception as e:
                status = f"FAILED: {e}"
            print(f"[index {done}/{len(dests)}] {key}: {status}", flush=True)


if __name__ == "__main__":
    main()
