"""Map images: ego-centred top-down renderings of OpenStreetMap, and the command line of the map-data preparation.

The *map image* of a segment shows the surroundings of the vehicle from above: a 384 x 384 m square crop centred on the
vehicle, rotated so that the heading points up, rendered at 0.5 m per pixel (768 x 768 px) with a fixed palette and
scale for all countries. Roads are coloured and sized by class; buildings, green areas, water, parking areas and
railways surround them. On the roads the image shows speed limits, lane dividers with per-lane arrows, one-way arrows,
and symbols for traffic signals, stop and give-way signs, crossings, traffic calming and bus stops. A missing lane
count or speed limit is inferred from a neighbouring road of the same class where one exists. The path driven in the
following five seconds is drawn on top.

Modules: `prepare` (OSM extract -> tile files), `storage` (tile layout), `regions` (which extract covers a position),
`tags` (tag classification and inference), `style` (palette, geometry), `drawing` and `legend`; this module holds
`MapRenderer`. Command line (used by slurm/map_images_prepare.sbatch):

  python -m natix_reality.map_images.renderer regions --root <data root>
  python -m natix_reality.map_images.renderer prepare --country Japan --pbf <extract.osm.pbf> --root <data root>
  python -m natix_reality.map_images.renderer legend --out legend.png

The images of whole recordings are written by `natix_reality.map_images.run`.
"""
from __future__ import annotations

import argparse
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely
from shapely.strtree import STRtree

from natix_reality.map_images.drawing import (
    SIGN_R,
    Canvas,
    draw_ego_marker,
    draw_lane_marks,
    draw_symbol,
    draw_trajectory,
    lane_marks,
    unit_vector,
)
from natix_reality.map_images.legend import draw_legend
from natix_reality.map_images.prepare import prepare
from natix_reality.map_images.regions import Regions, country_of, drive_side, fetch_regions
from natix_reality.map_images.storage import cell_of, read_cell, region_dir
from natix_reality.map_images.style import (
    AREA_PRIORITY,
    BG,
    COL,
    NON_VEHICLE,
    RES_M_PER_PX,
    ROADS,
    SUPERSAMPLE,
    SYMBOL_ORDER,
    crop_geometry,
)
from natix_reality.map_images.tags import infer_road_lanes, infer_road_speeds
from natix_reality.paths import OSM_DATA

__all__ = ["AREA_PRIORITY", "BG", "COL", "NON_VEHICLE", "ROADS", "MapRenderer", "Regions", "country_of",
           "crop_geometry", "draw_legend", "drive_side", "fetch_regions", "prepare", "region_dir"]

EGO_MARKER_SCALE = 0.5   # the chevron is half size so that it does not hide the first second of the path


class MapRenderer:
    """Renders map images from prepared map data (`prepare.py`) under `root`."""

    def __init__(self, root, res: float = RES_M_PER_PX):
        self.root = Path(root)
        self.res, self.ss = res, SUPERSAMPLE
        self.px, self.half = crop_geometry(res)
        self.countries = sorted(d.name for d in self.root.iterdir()
                                if d.is_dir() and not d.name.startswith("_"))
        self.regions = Regions(self.root) if (self.root / "_regions.json").exists() else None

    # ---- data access -------------------------------------------------------------------
    @lru_cache(maxsize=256)
    def _cell(self, country: str, cell: str):
        return read_cell(self.root, country, cell)

    def _query(self, lat, lon, countries):
        """Feature rows of `countries` that may touch the crop around (lat, lon), and the countries with data there."""
        r = self.half * math.sqrt(2) + 25.0           # a rotated square fits in this disc
        dlat = r / 111_320.0
        dlon = r / (111_320.0 * max(math.cos(math.radians(lat)), 0.05))
        x0, x1, y0, y1 = lon - dlon, lon + dlon, lat - dlat, lat + dlat
        (ix0, iy0), (ix1, iy1) = cell_of(x0, y0), cell_of(x1, y1)
        rows, found = [], []
        for ctry in countries:
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    t = self._cell(ctry, f"{ix}_{iy}")
                    if t is None:
                        continue
                    if ctry not in found:
                        found.append(ctry)
                    m = ((t["maxx"].to_numpy() >= x0) & (t["minx"].to_numpy() <= x1) &
                         (t["maxy"].to_numpy() >= y0) & (t["miny"].to_numpy() <= y1))
                    if m.any():
                        rows.extend(t.filter(m).to_pylist())
        return rows, found

    def _regions_near(self, lat, lon):
        """(region directories to read, the region of the crop centre or None)."""
        if self.regions is None:
            return self.countries, None
        near = self.regions.near(lat, lon, radius_m=self.half * math.sqrt(2) + 25.0)
        countries = [region_dir(k) for k in near if region_dir(k) in self.countries]
        centre_region = next((region_dir(k) for k in self.regions.near(lat, lon) if region_dir(k) in self.countries),
                             None)
        return countries, centre_region

    def has_data(self, lat: float, lon: float) -> bool:
        """Is there any prepared map feature in the crop around (lat, lon)?"""
        countries, _ = self._regions_near(lat, lon)
        rows, _ = self._query(lat, lon, countries)
        return len(rows) > 0

    # ---- preparing the features ----------------------------------------------------------
    @staticmethod
    def _local_frame(lat, lon, heading_rad):
        """Function mapping (lon, lat) arrays to metres in the frame centred on the vehicle and rotated so that the
        heading points up (x right, y up): azimuthal-equidistant projection, then rotation."""
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs",
                                  always_xy=True)
        cb, sb = math.cos(heading_rad), math.sin(heading_rad)

        def to_local(xy):
            e, n = tr.transform(xy[:, 0], xy[:, 1])
            return np.column_stack([e * cb - n * sb, e * sb + n * cb])
        return to_local

    @staticmethod
    def _group_rows(rows):
        """Rows by kind: (areas by class, roads, crossing ways, rails, nodes)."""
        areas = {k: [] for k in AREA_PRIORITY}
        roads, crossings_way, rails, nodes = [], [], [], []
        for r in rows:
            k = r["kind"]
            if k == "area":
                areas.setdefault(r["cls"], []).append(r)
            elif k == "road":
                roads.append(r)
            elif k == "crossing_way":
                crossings_way.append(r)
            elif k == "rail":
                rails.append(r)
            else:
                nodes.append(r)
        return areas, roads, crossings_way, rails, nodes

    @staticmethod
    def _road_width(r):
        """Drawn width in m: the tagged width, else from the lane count, else the class default (less if one-way)."""
        prio, dflt, _ = ROADS[r["cls"]]
        if r["width"] > 0:
            return float(r["width"])
        if r["lanes"] > 0 and r["cls"] not in NON_VEHICLE:
            return max(2.5, r["lanes"] * (3.25 if r["oneway"] else 3.0))
        return max(1.0, dflt * 0.62) if (r["oneway"] and r["cls"] not in NON_VEHICLE) else dflt

    def _prepare_roads(self, roads):
        """Width, polygon and drawing order of every road, lanes inferred. Returns the sorted layer levels."""
        for r in roads:
            r["w"] = self._road_width(r)
            r["poly"] = r["g"].buffer(r["w"] / 2, cap_style="round", quad_segs=3)
            r["level"] = r["layer"]
        roads.sort(key=lambda r: (r["level"], ROADS[r["cls"]][0]))
        levels = sorted({r["level"] for r in roads})
        infer_road_lanes(roads)
        return levels

    # ---- drawing -------------------------------------------------------------------------
    def _draw_base(self, cv, areas, roads, rails, levels):
        """Areas, then roads layer by layer (casings first for clean junctions, lane marks after the fill), rails."""
        for k in AREA_PRIORITY:
            for r in areas.get(k, []):
                if k == "roadarea" and r["sub"] not in ROADS:
                    continue                            # a road area without a road class has no colour
                color = COL[k] if k != "roadarea" else ROADS[r["sub"]][2]
                cv.fill_geom(r["g"], color)
        for lv in levels:
            grp = [r for r in roads if r["level"] == lv]
            for r in grp:
                if r["cls"] in NON_VEHICLE and r["w"] < 2.5:
                    continue
                cv.fill_geom(r["g"].buffer(r["w"] / 2 + 0.45, cap_style="round", quad_segs=3), COL["casing"])
            for r in grp:
                col = np.array(ROADS[r["cls"]][2], float)
                if r["tunnel"]:
                    col = 0.5 * col + 0.5 * np.array(BG)
                cv.fill_geom(r["poly"], col)
                draw_lane_marks(cv, r, col, self.half)
        for r in rails:
            cv.fill_geom(r["g"].buffer(0.8, cap_style="flat"), COL["rail"])

    def _draw_oneway_arrows(self, cv, roads):
        """Arrows along one-way roads; one per lane on multi-lane roads with lane dividers, like painted arrows."""
        for r in roads:
            if not r["oneway"] or r["cls"] in NON_VEHICLE or r["w"] < 3.0:
                continue
            for line in shapely.get_parts(r["g"]):
                if line.geom_type != "LineString" or line.length < 8:
                    continue
                for d in np.arange(10.0, line.length - 4.0, 22.0):
                    p = np.array(line.interpolate(d).coords[0])
                    if np.abs(p).max() > self.half + 5:
                        continue
                    p2 = np.array(line.interpolate(min(d + 1.0, line.length)).coords[0])
                    t = unit_vector(p2 - p) * (1 if r["oneway"] > 0 else -1)
                    n = np.array([-t[1], t[0]])
                    lw = r["w"] / r["nl"] if r["nl"] >= 2 and lane_marks(r) else 0.0
                    for off in ([(k + 0.5) * lw - r["w"] / 2 for k in range(r["nl"])] if lw else [0.0]):
                        q = p + n * off
                        hw = min(1.3, 0.36 * lw) if lw else 1.3          # arrow narrower than its lane
                        L = 2.6 if not lw else 2.2
                        cv.fill_xy([q + t * L, q - t * (L * 0.7) + n * hw, q - t * (L * 0.7) - n * hw], COL["arrow"])

    def _draw_nodes(self, cv, nodes, roads, crossings_way, side):
        """Crossing stripes and the point symbols; symbols need the tangent of the nearest vehicle road."""
        veh_parts = [(p, r) for r in roads if r["cls"] not in NON_VEHICLE
                     for p in shapely.get_parts(r["g"]) if p.geom_type == "LineString"]
        tree = STRtree([p for p, _ in veh_parts]) if veh_parts else None

        def road_at(pt, max_d=10.0):
            """(unit tangent, width) of the vehicle road nearest to `pt` within max_d, or None."""
            if tree is None:
                return None
            idx = tree.query_nearest(pt, max_distance=max_d, all_matches=False)
            if len(idx) == 0:
                return None
            line, r = veh_parts[int(idx[0])]
            d = line.project(pt)
            a = np.array(line.interpolate(max(d - 1.0, 0)).coords[0])
            c = np.array(line.interpolate(min(d + 1.0, line.length)).coords[0])
            return unit_vector(c - a), r["w"]

        for r in crossings_way:
            cv.fill_geom(r["g"].buffer(1.6, cap_style="flat"), COL[f"cross_{r['sub']}"])

        for r in sorted(nodes, key=lambda r: SYMBOL_ORDER.index(r["cls"]) if r["cls"] in SYMBOL_ORDER else 0):
            pt = r["g"]
            if abs(pt.x) > self.half + 10 or abs(pt.y) > self.half + 10:
                continue
            c = np.array([pt.x, pt.y])
            cls = r["cls"]
            ra = road_at(pt)
            t, hw = (ra[0], ra[1] / 2) if ra else (np.array([0.0, 1.0]), 2.5)
            if cls == "crossing":
                if ra is None:
                    continue
                n = np.array([-t[1], t[0]])
                L = hw + 0.6
                cv.fill_xy([c + n * L + t * 1.5, c + n * L - t * 1.5, c - n * L - t * 1.5, c - n * L + t * 1.5],
                           COL[f"cross_{r['sub']}"])
                continue
            # travel direction the control applies to, and its roadside placement
            d = r["direction"]
            u = t if d in (0, 1, 2) else -t
            if d in (1, -1) and ra is not None:
                n_right = np.array([u[1], -u[0]])
                c = c + n_right * (hw + SIGN_R) * (1 if side == "right" else -1)
            if cls not in SYMBOL_ORDER or (cls == "calming" and not r["sub"]):
                continue                         # no symbol for this class
            draw_symbol(cv, cls, c)

    def _draw_speed_labels(self, cv, roads, nodes):
        """Speed-limit numbers along the roads, sliding along a road to dodge symbols and other labels."""
        infer_road_speeds(roads)
        placed = []
        sym_pts = np.array([[n["g"].x, n["g"].y] for n in nodes
                            if n["cls"] in SYMBOL_ORDER and n["cls"] not in ("crossing", "calming")
                            and abs(n["g"].x) < self.half + 10 and abs(n["g"].y) < self.half + 10]).reshape(-1, 2)
        for r in sorted(roads, key=lambda r: -ROADS[r["cls"]][0]):
            if r["speed"] <= 0 or r["cls"] in NON_VEHICLE or r["w"] < 3.4:
                continue
            col = COL["speed_map"] if r["src"] == "map" else COL["speed_inferred"]
            for line in shapely.get_parts(r["g"]):
                if line.geom_type != "LineString" or line.length < 24:
                    continue
                dists = [line.length / 2] if line.length < 100 else list(np.arange(30.0, line.length - 20.0, 90.0))
                for d in dists:
                    for shift in (0.0, 14.0, -14.0, 28.0, -28.0):
                        dd = d + shift
                        if not 4.0 < dd < line.length - 4.0:
                            continue
                        pt = np.array(line.interpolate(dd).coords[0])
                        if np.abs(pt).max() > self.half - 6 or any(np.hypot(*(pt - q)) < 42 for q in placed):
                            continue
                        if len(sym_pts) and np.min(np.hypot(*(sym_pts - pt).T)) < 11.0:
                            continue
                        placed.append(pt)
                        cv.text(pt, str(int(round(r["speed"]))), 5.4, col, halo=True)
                        break

    # ---- rendering -----------------------------------------------------------------------
    def render(self, lat: float, lon: float, heading_deg: float, trajectory=None, scene_only: bool = False) -> dict:
        """Render the map image centred on (lat, lon) with the heading `heading_deg` (compass, clockwise from north) up.

        trajectory: dict(lonlat=(N, 2) array, ticks=[indices]) of the path to draw on top (ego marker at half size
        when given). Returns dict(image=RGB uint8 array, country, drive_side, n_features, scene). `scene` is the
        classified feature set in the local frame (roads with inferred lanes and speeds, nodes, crossing ways) that the
        image is drawn from and that the road-topology description reads. With scene_only=True nothing is drawn
        (image=None); the scene is the same and several times faster to get."""
        countries, centre_region = self._regions_near(lat, lon)
        rows, found = self._query(lat, lon, countries)
        country = centre_region or (found[0] if len(found) == 1 else None)
        side = drive_side(country)

        to_local = self._local_frame(lat, lon, math.radians(heading_deg))
        geoms = shapely.transform(shapely.from_wkb(np.array([r["wkb"] for r in rows], dtype=object)), to_local) \
            if rows else []
        for r, g in zip(rows, geoms):
            r["g"] = g
        areas, roads, crossings_way, rails, nodes = self._group_rows(rows)
        levels = self._prepare_roads(roads)

        def result(image):
            return dict(image=image, country=country, drive_side=side, n_features=len(rows),
                        scene=dict(roads=roads, nodes=nodes, crossings_way=crossings_way, to_local=to_local, side=side,
                                   region=country))

        if scene_only:
            infer_road_speeds(roads)                    # what _draw_speed_labels does to the roads before drawing
            return result(None)

        cv = Canvas(self.px, self.res, self.ss, BG)
        self._draw_base(cv, areas, roads, rails, levels)
        self._draw_oneway_arrows(cv, roads)
        self._draw_nodes(cv, nodes, roads, crossings_way, side)
        # the path is drawn above roads, lane marks, arrows and symbols (at dense junctions it would otherwise vanish
        # under traffic lights), below the speed labels and the ego marker
        if trajectory is not None:
            draw_trajectory(cv, to_local(np.asarray(trajectory["lonlat"], float)), trajectory.get("ticks", ()))
        self._draw_speed_labels(cv, roads, nodes)  # above the path so that the limit along the route stays readable
        draw_ego_marker(cv, EGO_MARKER_SCALE)
        return result(cv.result())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="PBF -> tile files of classified features")
    p.add_argument("--country", required=True, help="region key, e.g. Japan or \"United States/Nevada\"")
    p.add_argument("--pbf", required=True)
    p.add_argument("--root", default=OSM_DATA, help="folder of the prepared map data")
    p.add_argument("--bbox", help="minlon,minlat,maxlon,maxlat (needs osmium-tool)")
    p.add_argument("--node-cache", help="file for pyosmium's sparse_file_array (large countries)")
    p.add_argument("--no-prefilter", action="store_true")

    p = sub.add_parser("regions", help="download Geofabrik boundary polygons -> <root>/_regions.json")
    p.add_argument("--root", default=OSM_DATA)

    p = sub.add_parser("legend", help="render the legend of all map features (colours, symbols, markings)")
    p.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "regions":
        fetch_regions(a.root)
    elif a.cmd == "legend":
        cv2.imwrite(str(a.out), draw_legend()[:, :, ::-1])
    elif a.cmd == "prepare":
        bbox = [float(x) for x in a.bbox.split(",")] if a.bbox else None
        prepare(a.pbf, a.root, a.country, bbox, a.node_cache, not a.no_prefilter)


if __name__ == "__main__":
    main()
