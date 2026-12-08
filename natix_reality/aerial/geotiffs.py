"""Aerial imagery from bulk GeoTIFFs (Romania: MApN / AIGA orthophotos, 1.5 m/px).

The zips listed as `downloads` of the source in sources.py are downloaded once (resumable) and unpacked with `unzip`
into <tile cache>/_sheets/<source>/. The coordinate system the files declare may be wrong: for Romania it is the
outdated datum EPSG:4317, which puts everything about 120 m off, so the `crs` of the source replaces it. The footprints
of the files are indexed once (<dir>/_index.json) and painted with cog.paint_tiles.
"""
import json
import subprocess
import time
from pathlib import Path

import requests

from natix_reality.aerial import cog


def _size(sess, url) -> int:
    """Size of the file at `url` in bytes (0 if the server does not tell)."""
    r = sess.head(url, allow_redirects=True, timeout=120)
    return int(r.headers.get("Content-Length") or 0) if r.ok else 0


def ensure_downloaded(cache, source: str, cfg: dict, sess, tries: int = 5) -> None:
    """Download and unpack the zips of the source into its folder, unless that has been done. A download that
    breaks off is resumed (HTTP range request) at the next try or the next run."""
    directory = Path(cache) / "_sheets" / source
    if (directory / ".downloaded").exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    for url in cfg["downloads"]:
        name = url.rsplit("/", 1)[1]
        if (directory / f".done_{name}").exists():
            continue
        part = directory / f"{name}.part"
        for k in range(tries):
            start = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={start}-"} if start else {}
            try:
                if start and start >= _size(sess, url):              # complete already (the server answers a range
                    break                                            # request past the end with 500, not 416)
                with sess.get(url, stream=True, timeout=120, headers=headers) as r:
                    if r.status_code != 416:
                        r.raise_for_status()
                        with open(part, "ab" if r.status_code == 206 else "wb") as f:
                            for chunk in r.iter_content(1 << 20):
                                f.write(chunk)
                break
            except requests.RequestException:
                if k == tries - 1:
                    raise
                time.sleep(2 ** k * 5)
        # Info-ZIP unzip: the zips use Deflate64, which Python's zipfile cannot read
        subprocess.run(["unzip", "-q", "-o", str(part), "-d", str(directory)], check=True)
        part.unlink()
        (directory / f".done_{name}").touch()
    (directory / ".downloaded").touch()


def _index(directory: Path, crs: str) -> dict:
    """{relative path: (west, south, east, north) in degrees} of the GeoTIFFs of `directory`; cached."""
    cache = directory / "_index.json"
    files = sorted(str(f.relative_to(directory)) for f in directory.rglob("*") if f.suffix.lower() in (".tif", ".tiff"))
    index = json.loads(cache.read_text()) if cache.exists() else {}
    if set(files) - set(index):
        import rasterio
        from rasterio.warp import transform_bounds
        for name in files:
            if name not in index:
                with rasterio.open(directory / name) as src:
                    index[name] = transform_bounds(crs, "EPSG:4326", *src.bounds)
        cache.write_text(json.dumps(index))
    return {name: index[name] for name in files}


def render_tiles(cache, source: str, cfg: dict, z: int, tiles):
    """Tiles of a "geotiffs" source -> {(x, y): jpeg bytes or None}."""
    directory = Path(cache) / "_sheets" / source
    if not directory.is_dir() or not any(directory.rglob("*.tif")):
        raise RuntimeError(f"{source}: no GeoTIFFs in {directory} (ensure_downloaded has not run)")
    west, south, east, north = cog.window_bbox_lonlat(z, tiles)
    hits = [directory / name for name, (w, s, e, n) in _index(directory, cfg["crs"]).items()
            if w < east and e > west and s < north and n > south]
    return cog.paint_tiles(z, tiles, hits, src_crs=cfg["crs"])
