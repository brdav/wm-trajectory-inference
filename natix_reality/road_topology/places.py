"""Place lookups of the road-topology description: the nearest city, town or village of a position, and which ways are
roundabouts.

Two small tables are extracted from the OSM extracts once, independent of the map tiles of `natix_reality.map_images`:
  _places.parquet           cities, towns and villages (name, kind, position, population): the "Location" line
  _roundabout_ways.parquet  ids of the ways tagged junction=roundabout (the map tiles do not keep that tag)
Only place nodes and ways with a junction tag are read, so a country takes a few minutes and the files are a few MB.
`PlaceIndex` and `load_roundabout_ids` read them back for `natix_reality.road_topology.describe`.

  python -m natix_reality.road_topology.places --extracts <pbf dir> --out-dir <osm-data> [--regions Japan]

--extracts is a folder of <region>.osm.pbf files; --regions are file stems, the default is every extract in the folder.

The place name is the first of name:en, int_name, name:ja-Latn, name:ja_rm, name (so Japanese places carry a Latin
spelling when OSM has one). Other place kinds (hamlet, suburb, ...) are not kept: the point is "which town is this", not
a gazetteer.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from natix_reality.paths import OSM_DATA, OSM_EXTRACTS

KINDS = ("city", "town", "village")
NAME_KEYS = ("name:en", "int_name", "name:ja-Latn", "name:ja_rm", "name")


def read_pbf(pbf):
    """Places and roundabout ways of one extract -> (place rows, roundabout way ids)."""
    import osmium

    places, roundabouts = [], []
    fp = osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY)
    fp = fp.with_filter(osmium.filter.KeyFilter("place", "junction"))
    for o in fp:
        if o.is_way():
            if o.tags.get("junction") == "roundabout":
                roundabouts.append(o.id)
            continue
        kind = o.tags.get("place")
        if kind not in KINDS or not o.location.valid():
            continue
        name = next((o.tags[k] for k in NAME_KEYS if k in o.tags), None)
        if not name:
            continue
        pop = o.tags.get("population", "")
        places.append(dict(name=name, kind=kind, lat=o.location.lat, lon=o.location.lon,
                           population=int(pop) if pop.isdigit() else 0))
    return places, roundabouts


class PlaceIndex:
    """Nearest city / town / village (the _places.parquet table) for the "Location" line. A place node is the centre of
    the settlement, so each kind has a radius up to which a point counts as inside it; the place with the smallest
    distance / radius wins, and nothing is reported beyond MAX_RATIO radii."""
    RADIUS_KM = dict(city=12.0, town=4.0, village=1.5)
    MAX_RATIO = 3.0

    def __init__(self, path):
        import pyarrow.parquet as pq
        t = pq.read_table(path).to_pydict()
        self.name, self.kind = t["name"], t["kind"]
        self.xyz = self._unit_xyz(np.array(t["lat"]), np.array(t["lon"]))     # km on the sphere; a query scans all
        self.radius = np.array([self.RADIUS_KM[k] for k in self.kind])

    @staticmethod
    def _unit_xyz(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return 6371.0 * np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    def nearest(self, lat, lon):
        """-> dict(name, kind, distance_km, within) or None."""
        if not len(self.name):
            return None
        d = np.linalg.norm(self.xyz - self._unit_xyz(np.array([lat]), np.array([lon]))[0], axis=1)
        i = int(np.argmin(d / self.radius))
        ratio, dist = float(d[i] / self.radius[i]), float(d[i])
        if ratio > self.MAX_RATIO:
            return None
        return dict(name=self.name[i], kind=self.kind[i], distance_km=round(dist, 1), within=ratio <= 1.0)


def load_roundabout_ids(path) -> set[int]:
    """Way ids tagged junction=roundabout (the _roundabout_ways.parquet table) -> set of ints."""
    import pyarrow.parquet as pq
    return set(pq.read_table(path)["osm_id"].to_pylist())


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extracts", default=OSM_EXTRACTS, help="folder with <region>.osm.pbf files")
    ap.add_argument("--out-dir", default=OSM_DATA,
                    help="where _places.parquet and _roundabout_ways.parquet are written")
    ap.add_argument("--regions", nargs="*", help="file stems to read (default: all)")
    ap.add_argument("--workers", type=int, default=1, help="extracts read in parallel")
    a = ap.parse_args()

    pbfs = sorted(Path(a.extracts).glob("*.osm.pbf"))
    if a.regions:
        pbfs = [p for p in pbfs if p.name.removesuffix(".osm.pbf") in set(a.regions)]
    places, roundabouts = [], []
    with mp.Pool(a.workers) as pool:
        for p, (pl, ra) in zip(pbfs, pool.imap(read_pbf, pbfs)):
            print(f"{p.name}: {len(pl)} places, {len(ra)} roundabout ways", flush=True)
            places += pl
            roundabouts += ra
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ("name", "kind", "lat", "lon", "population")
    pq.write_table(pa.table({c: [r[c] for r in places] for c in cols}), out / "_places.parquet")
    ids = pa.array(sorted(set(roundabouts)), pa.int64())
    pq.write_table(pa.table({"osm_id": ids}), out / "_roundabout_ways.parquet")
    print(f"{len(places)} places, {len(set(roundabouts))} roundabout ways -> {out}")


if __name__ == "__main__":
    main()
