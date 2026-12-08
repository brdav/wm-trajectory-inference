"""Preparation of the map data: an OSM extract (PBF) -> tile files of classified features (see `storage.py`).

Only what the map images and the road-topology description use is kept: roads, crossing ways, railways, areas
(buildings, green, water, parking, pedestrian and road areas, traffic islands) and point features with a symbol. Every
feature is stored as WKB geometry with its parsed attributes, cut at the grid cell borders so that a reader can fetch
the features around a position by cell. `prepare` runs once per region.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from natix_reality.map_images.storage import CELL_DEG, TILE_CELLS, cell_of, region_dir, tile_of_cell
from natix_reality.map_images.style import NON_VEHICLE
from natix_reality.map_images.tags import (
    classify_area,
    classify_node,
    classify_way,
    direction_of,
    oneway_of,
    parse_width_m,
    way_lanes,
    way_layer,
    way_speed_kmh,
)

# osmium tags-filter expressions: the features the classification can keep
TAG_FILTERS = [
    "w/highway", "w/railway=rail,light_rail,tram,narrow_gauge",
    "wr/building", "wr/natural=water,wood,scrub,grassland,heath", "wr/waterway=riverbank",
    "wr/landuse=forest,grass,meadow,reservoir,basin,village_green,recreation_ground",
    "wr/leisure=park,garden,pitch,playground,golf_course,nature_reserve", "wr/amenity=parking",
    "wr/area:highway",
    "n/highway=stop,give_way,traffic_signals,crossing,bus_stop,mini_roundabout",
    "n/traffic_calming", "n/railway=level_crossing", "n/traffic_sign", "n/maxspeed",
]

# Road tags stored in the `extra` column (read by the lane-marking rule); everything else has its own column.
EXTRA_ROAD_TAGS = ("lane_markings",)

MAX_CELLS_PER_FEATURE = 2500     # a feature spanning more cells (a country-sized polygon) is skipped


class Sink:
    """Collects feature rows, split at cell borders, and writes them to `parts_dir` as parquet part files."""
    SCHEMA_COLS = ("cell", "tile", "kind", "cls", "sub", "osm_id", "layer", "tunnel", "oneway", "lanes",
                   "width", "maxspeed", "direction", "extra", "minx", "miny", "maxx", "maxy", "wkb")

    def __init__(self, parts_dir: Path, flush_rows: int = 400_000):
        self.dir, self.flush_rows, self.n_part, self.skipped = parts_dir, flush_rows, 0, 0
        self.dir.mkdir(parents=True, exist_ok=True)
        self.buf = {c: [] for c in self.SCHEMA_COLS}

    def add(self, geom, kind, cls, sub, osm_id, layer=0, tunnel=False, oneway=0, lanes=0, width=0.0,
            maxspeed=0.0, direction=0, extra=""):
        import shapely
        if geom.is_empty:
            return
        if not geom.is_valid:
            geom = shapely.make_valid(geom)
        x0, y0, x1, y1 = geom.bounds
        ix0, iy0 = cell_of(x0, y0)
        ix1, iy1 = cell_of(x1, y1)
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > MAX_CELLS_PER_FEATURE:
            self.skipped += 1
            return
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                g = geom
                if ix0 != ix1 or iy0 != iy1:
                    box = shapely.box(ix * CELL_DEG - 180, iy * CELL_DEG - 90,
                                      (ix + 1) * CELL_DEG - 180, (iy + 1) * CELL_DEG - 90)
                    g = geom.intersection(box)
                    if g.is_empty:
                        continue
                b = g.bounds
                row = (f"{ix}_{iy}", "%d_%d" % tile_of_cell(ix, iy), kind, cls, sub, osm_id, layer, tunnel, oneway,
                       lanes, width, maxspeed, direction, extra, b[0], b[1], b[2], b[3], g.wkb)
                for c, v in zip(self.SCHEMA_COLS, row):
                    self.buf[c].append(v)
        if len(self.buf["cell"]) >= self.flush_rows:
            self.flush()

    def flush(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not self.buf["cell"]:
            return
        t = pa.table({
            "cell": pa.array(self.buf["cell"], pa.string()), "tile": pa.array(self.buf["tile"], pa.string()),
            "kind": pa.array(self.buf["kind"], pa.string()),
            "cls": pa.array(self.buf["cls"], pa.string()), "sub": pa.array(self.buf["sub"], pa.string()),
            "osm_id": pa.array(self.buf["osm_id"], pa.int64()), "layer": pa.array(self.buf["layer"], pa.int8()),
            "tunnel": pa.array(self.buf["tunnel"], pa.bool_()), "oneway": pa.array(self.buf["oneway"], pa.int8()),
            "lanes": pa.array(self.buf["lanes"], pa.int8()), "width": pa.array(self.buf["width"], pa.float32()),
            "maxspeed": pa.array(self.buf["maxspeed"], pa.float32()),
            "direction": pa.array(self.buf["direction"], pa.int8()),
            "extra": pa.array(self.buf["extra"], pa.string()),
            **{k: pa.array(self.buf[k], pa.float64()) for k in ("minx", "miny", "maxx", "maxy")},
            "wkb": pa.array(self.buf["wkb"], pa.binary()),
        })
        pq.write_table(t, self.dir / f"part-{self.n_part:05d}.parquet", compression="zstd")
        self.n_part += 1
        self.buf = {c: [] for c in self.SCHEMA_COLS}


def _prefilter_pbf(pbf, work, bbox, prefilter):
    """Shrink the extract with osmium-tool (clip to `bbox`, keep only the features that are drawn). Returns the path to
    read: a file in `work`, or `pbf` itself when osmium-tool is unavailable or disabled."""
    if not (shutil.which("osmium") and prefilter):
        print("WARNING: osmium-tool not used - processing the raw file (slow / memory hungry "
              "for big countries).", file=sys.stderr)
        return pbf
    src = pbf
    if bbox:
        clipped = str(work / "clip.osm.pbf")
        subprocess.run(["osmium", "extract", "-b", ",".join(map(str, bbox)), "-s", "smart",
                        src, "-o", clipped, "--overwrite"], check=True)
        src = clipped
    filtered = str(work / "filtered.osm.pbf")
    print("osmium tags-filter ...", flush=True)
    subprocess.run(["osmium", "tags-filter", src, *TAG_FILTERS, "-o", filtered, "--overwrite"], check=True)
    return filtered


def _extract_features(src, sink, py_bbox, node_cache):
    """Classify every node, way and area of `src` and add the drawn ones to `sink`. py_bbox: clip in Python
    (only when osmium-tool could not). Returns the counts per kind."""
    import osmium
    import shapely

    def road_extra(tags):
        """JSON of the extra road tags (EXTRA_ROAD_TAGS), '' if none are present."""
        e = {k: tags[k] for k in EXTRA_ROAD_TAGS if k in tags}
        return json.dumps(e, ensure_ascii=False, separators=(",", ":")) if e else ""

    def outside(x0, y0, x1, y1):
        return py_bbox is not None and (x1 < py_bbox[0] or x0 > py_bbox[2] or y1 < py_bbox[1] or y0 > py_bbox[3])

    fac = osmium.geom.WKBFactory()
    fp = osmium.FileProcessor(src)
    fp = fp.with_locations(f"sparse_file_array,{node_cache}") if node_cache else fp.with_locations()
    fp = fp.with_areas()
    n = dict(node=0, way=0, area=0, bad=0)
    for o in fp:
        try:
            if o.is_node():
                if not o.tags:
                    continue
                tags = {t.k: t.v for t in o.tags}
                c = classify_node(tags)
                if c and not outside(o.location.lon, o.location.lat, o.location.lon, o.location.lat):
                    sink.add(shapely.Point(o.location.lon, o.location.lat), *c, o.id,
                             direction=direction_of(tags))
                    n["node"] += 1
            elif o.is_way():
                tags = {t.k: t.v for t in o.tags}
                c = classify_way(tags)
                if not c:
                    continue
                geom = shapely.from_wkb(fac.create_linestring(o))
                if outside(*geom.bounds):
                    continue
                layer, tunnel = way_layer(tags)
                kind, cls, sub = c
                speed = way_speed_kmh(tags)
                if not speed and cls == "living_street":
                    speed = 20.0
                sink.add(geom, kind, cls, sub, o.id, layer=layer, tunnel=tunnel,
                         oneway=oneway_of(tags, cls) if kind == "road" else 0, lanes=min(way_lanes(tags), 12),
                         width=parse_width_m(tags.get("width")), maxspeed=speed,
                         extra=road_extra(tags) if kind == "road" and cls not in NON_VEHICLE else "")
                n["way"] += 1
            elif o.is_area():
                tags = {t.k: t.v for t in o.tags}
                c = classify_area(tags)
                if not c:
                    continue
                geom = shapely.from_wkb(fac.create_multipolygon(o))
                if outside(*geom.bounds):
                    continue
                sink.add(geom, *c, o.orig_id())
                n["area"] += 1
        except (RuntimeError, ValueError, osmium.InvalidLocationError):
            n["bad"] += 1
    return n


def _write_tiles(parts, out, tmp):
    """Write the sink's `parts` as one parquet file per tile to `out` (`tile_<tx>_<ty>.parquet`), rows sorted by cell so
    that each cell is its own row group; `tmp` is scratch space. Returns the number of tile files."""
    import pyarrow as pa
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    dset = ds.dataset(str(parts), format="parquet")
    if tmp.exists():
        shutil.rmtree(tmp)
    part = ds.partitioning(pa.schema([("tile", pa.string())]), flavor="hive")
    ds.write_dataset(dset, str(tmp), format="parquet", partitioning=part, max_partitions=1 << 20,
                     max_open_files=256, basename_template="part-{i}.parquet")
    out.mkdir(parents=True, exist_ok=True)
    n_tiles = 0
    for d in sorted(tmp.iterdir()):
        # write_dataset leaves the partition column out and writes in thread order; the full key makes the rows (and so
        # the drawing order of the renderer) the same on every run
        key = ("cell", "kind", "cls", "sub", "osm_id", "layer", "minx", "miny", "maxx", "maxy", "wkb")
        t = pq.read_table(str(d)).sort_by([(c, "ascending") for c in key])
        writer = None
        cells = t["cell"].to_pylist()
        start = 0
        for i in range(1, len(cells) + 1):
            if i == len(cells) or cells[i] != cells[start]:
                chunk = t.slice(start, i - start)
                if writer is None:
                    writer = pq.ParquetWriter(str(out / f"{d.name.replace('tile=', 'tile_')}.parquet"), chunk.schema,
                                              compression="zstd")
                writer.write_table(chunk, row_group_size=len(chunk))     # exactly one row group per cell
                start = i
        writer.close()
        n_tiles += 1
    shutil.rmtree(tmp)
    try:
        tmp.parent.rmdir()
    except OSError:
        pass
    return n_tiles


def prepare(pbf: str, root: str, country: str, bbox=None, node_cache: str | None = None, prefilter: bool = True):
    """PBF extract -> the tile files under <root>/<region>/ (one region = one country or US state)."""
    root_p = Path(root)
    out = root_p / region_dir(country)
    parts = root_p / "_parts" / region_dir(country)
    if parts.exists():
        shutil.rmtree(parts)
    if out.exists():
        shutil.rmtree(out)
    work = Path(tempfile.mkdtemp(prefix="map_tiles_"))
    try:
        src = _prefilter_pbf(pbf, work, bbox, prefilter)
        sink = Sink(parts)
        py_bbox = bbox if (bbox and src == pbf) else None        # clip in Python if osmium-tool did not
        n = _extract_features(src, sink, py_bbox, node_cache)
        sink.flush()
        print(f"{country}: {n}, skipped oversize={sink.skipped}, parts={sink.n_part}", flush=True)
        if sink.n_part == 0:
            raise SystemExit("no features extracted")

        n_tiles = _write_tiles(parts, out, root_p / "_tiles" / region_dir(country))
        print(f"{country}: {n_tiles} tile files", flush=True)
        shutil.rmtree(parts)
        try:
            parts.parent.rmdir()          # remove the empty _parts/ (ignored while other regions still use it)
        except OSError:
            pass
        (out / "_info.json").write_text(json.dumps(
            dict(country=country, source=Path(pbf).name, cell_deg=CELL_DEG, tile_cells=TILE_CELLS, layout="tile_files",
                 counts=n)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
