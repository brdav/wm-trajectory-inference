"""Regions: which OSM extract covers a position, and which side of the road traffic drives on.

The extracts are Geofabrik regions (countries, US states). Their boundary polygons are downloaded once to
`<root>/_regions.json` (`fetch_regions`) and queried by position (`Regions`), independent of the folder labels of the
recordings.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

LEFT_HAND_TRAFFIC = {"Ireland", "Japan", "United Kingdom"}   # every other region of the dataset drives on the right


def country_of(region: str | None) -> str | None:
    """'United States_Nevada' / 'United States/Nevada' -> 'United States'."""
    return re.split(r"[/_]", region)[0] if region else None


def drive_side(country: str | None) -> str:
    """'left' or 'right': the side of the road traffic drives on in a country or region."""
    return "left" if country_of(country) in LEFT_HAND_TRAFFIC else "right"


def _parse_poly(txt: str):
    """Geometry of a Geofabrik .poly file (outer rings minus the holes marked with '!')."""
    import shapely
    lines = [ln.strip() for ln in txt.splitlines()]
    outers, holes, i = [], [], 1
    while i < len(lines):
        head = lines[i]
        i += 1
        if not head or head == "END":
            continue
        ring = []
        while i < len(lines) and lines[i] != "END":
            if lines[i]:
                x, y = lines[i].split()[:2]
                ring.append((float(x), float(y)))
            i += 1
        i += 1
        if len(ring) >= 4:
            (holes if head.startswith("!") else outers).append(shapely.Polygon(ring))
    geom = shapely.unary_union(outers)
    return geom.difference(shapely.unary_union(holes)) if holes else geom


def fetch_regions(root: str, workers: int = 8) -> None:
    """Download the Geofabrik boundary polygon of every extract the dataset uses -> <root>/_regions.json."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    import shapely

    from natix_reality.osm import geofabrik

    targets = dict(geofabrik.all_targets())

    def get(item):
        key, path = item
        txt = urllib.request.urlopen(f"{geofabrik.BASE}/{path}.poly", timeout=120).read().decode()
        return key, shapely.simplify(_parse_poly(txt), 0.003).wkt

    with ThreadPoolExecutor(workers) as ex:
        out = dict(ex.map(get, targets.items()))
    Path(root).mkdir(parents=True, exist_ok=True)
    (Path(root) / "_regions.json").write_text(json.dumps(out))
    print(f"{len(out)} region polygons -> {Path(root) / '_regions.json'}")


class Regions:
    """Boundary polygons of the regions in `<root>/_regions.json`, with a spatial index."""

    def __init__(self, root: Path):
        import shapely
        from shapely.strtree import STRtree
        d = json.loads((Path(root) / "_regions.json").read_text())
        self.keys = list(d)
        self.geoms = [shapely.from_wkt(w) for w in d.values()]
        self.tree = STRtree(self.geoms)

    def near(self, lat: float, lon: float, radius_m: float = 0.0) -> list[str]:
        """Region keys whose extract covers the point (or comes within radius_m of it); the nearest one within
        about 5 km if the point itself is outside every polygon (coast, GPS error). The region containing the
        centre comes first."""
        import shapely
        pt = shapely.Point(lon, lat)
        hit = [int(i) for i in self.tree.query(pt, predicate="intersects")]
        if radius_m:
            ring = pt.buffer(radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 0.05)))
            hit += [int(i) for i in self.tree.query(ring, predicate="intersects") if int(i) not in hit]
        if not hit:
            idx = self.tree.query_nearest(pt, max_distance=0.05)
            hit = [int(i) for i in idx]
        return [self.keys[i] for i in hit]
