"""OSM road network and map matching for `alignment.align_trajectory_to_roads`.

`build_network` crops the roads around a recording from a pre-downloaded region extract and prepares them for
map-matching-2 (https://github.com/addy90/map-matching-2); `run_map_match` matches a track to that network. The
matcher scores routes by length, azimuth, turns and direction consistency and leaves a gap instead of forcing a
long detour. It is a command-line tool without Python bindings, so it is called as the `map_matching_2` binary.
"""
import csv
import datetime
import json
import os
import shutil
import sqlite3
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from shapely import wkt as shapely_wkt
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import linemerge

MM2_BINARY = os.environ.get("MM2_BINARY", "map_matching_2")

# Query of the "manual_drivable" profile. The "car" profile applies its own access and oneway filtering, which
# can drop the road actually driven (e.g. tram or bus lanes). This query keeps the same drivable highway types
# without that filtering: weaker as a default (it also accepts inaccessible roads), useful as a fallback.
DRIVABLE_OSM_QUERY = (
    "false"
    "|true,highway=motorway|true,highway=trunk|true,highway=primary"
    "|true,highway=secondary|true,highway=tertiary|true,highway=unclassified"
    "|true,highway=residential|true,highway=service|true,highway=living_street"
    "|true,highway=motorway_link|true,highway=trunk_link|true,highway=primary_link"
    "|true,highway=secondary_link|true,highway=tertiary_link"
)

# Meters per degree of latitude (longitude is additionally scaled by cos(latitude)). Approximate on purpose:
# the crop radius carries its own margin.
_METERS_PER_DEGREE = 111_320.0


def _parse_osm_edges(osm_path, to_utm):
    """The `highway` ways of the OSM XML at osm_path as shapely LineStrings in UTM meters (via to_utm).

    Only used to tell whether the crop contains any road; matching reads the XML itself."""
    tree = ET.parse(osm_path)
    root = tree.getroot()
    nodes = {}
    for node in root.iter("node"):
        nodes[node.get("id")] = (float(node.get("lon")), float(node.get("lat")))

    edges = []
    for way in root.iter("way"):
        if not any(tag.get("k") == "highway" for tag in way.iter("tag")):
            continue
        refs = [nd.get("ref") for nd in way.iter("nd")]
        lonlat = [nodes[r] for r in refs if r in nodes]
        if len(lonlat) < 2:
            continue
        lons, lats = zip(*lonlat)
        eastings, northings = to_utm.transform(lons, lats)
        edges.append(LineString(zip(eastings, northings)))
    return edges


def _spatial_index_path(region_pbf_path):
    """Where the spatial index of a region extract is cached: next to the extract."""
    return region_pbf_path + ".spatial_index.sqlite"


def _build_spatial_index(region_pbf_path, index_path):
    """Build a SQLite R-tree index of the highway ways of region_pbf_path (bounding box, node ids and locations,
    tags), written atomically to index_path.

    A PBF file has no spatial index, so one full scan is needed; afterwards a bounding-box lookup takes
    milliseconds, whichever area is queried. Needs the `osmium` package.
    """
    import osmium

    tmp_path = index_path + ".building"
    con = sqlite3.connect(tmp_path)
    con.execute("CREATE TABLE nodes (id INTEGER PRIMARY KEY, lat REAL, lon REAL)")
    con.execute("CREATE TABLE ways (id INTEGER PRIMARY KEY, node_ids TEXT, tags TEXT)")
    con.execute("CREATE VIRTUAL TABLE rtree_idx USING rtree(id, minLat, maxLat, minLon, maxLon)")

    seen_nodes = set()
    node_rows, way_rows, rtree_rows = [], [], []
    for obj in osmium.FileProcessor(region_pbf_path).with_locations():
        if not (obj.is_way() and "highway" in obj.tags):
            continue
        locs = [(n.ref, n.location) for n in obj.nodes if n.location.valid()]
        if not locs:
            continue
        lats = [loc.lat for _, loc in locs]
        lons = [loc.lon for _, loc in locs]
        way_rows.append((obj.id, json.dumps([ref for ref, _ in locs]), json.dumps(dict(obj.tags))))
        rtree_rows.append((obj.id, min(lats), max(lats), min(lons), max(lons)))
        for ref, loc in locs:
            if ref not in seen_nodes:
                seen_nodes.add(ref)
                node_rows.append((ref, loc.lat, loc.lon))

    con.executemany("INSERT INTO nodes VALUES (?, ?, ?)", node_rows)
    con.executemany("INSERT INTO ways VALUES (?, ?, ?)", way_rows)
    con.executemany("INSERT INTO rtree_idx VALUES (?, ?, ?, ?, ?)", rtree_rows)
    con.commit()
    con.close()
    os.replace(tmp_path, index_path)


def _extract_local_bbox(region_pbf_path, south, west, north, east, osm_path):
    """Write the highway ways (and their nodes) inside the WGS84 bbox from the region extract to osm_path as OSM XML.

    Uses the region's SQLite R-tree index (see _build_spatial_index), built on first use and cached next to
    the extract. No network access.
    """
    import osmium

    index_path = _spatial_index_path(region_pbf_path)
    if not os.path.exists(index_path):
        print(f"_extract_local_bbox: building spatial index for {region_pbf_path} (one-time per region)...",
              flush=True)
        _build_spatial_index(region_pbf_path, index_path)

    con = sqlite3.connect(index_path)
    way_ids = [row[0] for row in con.execute(
        "SELECT id FROM rtree_idx WHERE maxLat >= ? AND minLat <= ? AND maxLon >= ? AND minLon <= ?",
        (south, north, west, east),
    )]

    tmp_path = osm_path[:-len(".osm")] + ".building.osm" if osm_path.endswith(".osm") else osm_path + ".building"
    if os.path.exists(tmp_path):
        # leftover of an interrupted earlier attempt; osmium.SimpleWriter refuses to open an existing path
        os.remove(tmp_path)
    written_nodes = {}
    with osmium.SimpleWriter(tmp_path) as writer:
        for way_id in way_ids:
            node_ids_json, tags_json = con.execute(
                "SELECT node_ids, tags FROM ways WHERE id = ?", (way_id,)).fetchone()
            node_ids = json.loads(node_ids_json)
            for nid in node_ids:
                if nid not in written_nodes:
                    lat, lon = con.execute(
                        "SELECT lat, lon FROM nodes WHERE id = ?", (nid,)).fetchone()
                    loc = osmium.osm.Location(lon, lat)
                    written_nodes[nid] = loc
                    writer.add_node(osmium.osm.mutable.Node(id=nid, location=loc))
            writer.add_way(osmium.osm.mutable.Way(id=way_id, nodes=node_ids, tags=json.loads(tags_json)))
    con.close()
    os.replace(tmp_path, osm_path)


def trim_osm_network_cache(network_dir):
    """Delete everything in network_dir except network.osm (the prepared graphs, tracks and match results are
    working files of the matcher). No-op if network_dir does not exist."""
    network_dir = str(network_dir)
    if not os.path.isdir(network_dir):
        return
    for name in os.listdir(network_dir):
        if name == "network.osm":
            continue
        path = os.path.join(network_dir, name)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.remove(path)
            except OSError:
                pass


def build_network(center_lat, center_lon, map_buffer_m, to_utm, network_dir, region_pbf_path, profile="car"):
    """Crop the OSM ways around a recording and prepare them for map-matching-2, caching in network_dir.

    The crop (map_buffer_m around the centre) is taken locally from region_pbf_path, a pre-downloaded region
    extract (natix_reality/osm/download_extracts.py), and cached as network.osm; the prepared graph is cached
    per profile.

    profile: "car" imports with map-matching-2's car profile (with its own access filtering);
    "manual_drivable" imports the drivable highway types of DRIVABLE_OSM_QUERY without that filtering. See
    alignment._match_gps_route for how the two are used.

    Returns (prepared_dir, edges): prepared_dir is the matcher's --input; edges are the roads of the crop as
    shapely LineStrings (UTM meters), empty if the crop has none.
    """
    os.makedirs(network_dir, exist_ok=True)
    osm_path = os.path.join(network_dir, "network.osm")
    prepared_dir = os.path.join(network_dir, "prepared" if profile == "car" else f"prepared_{profile}")
    graph_path = os.path.join(prepared_dir, "graph.bin")

    if not os.path.exists(osm_path):
        lat_buffer_deg = map_buffer_m / _METERS_PER_DEGREE
        lon_buffer_deg = map_buffer_m / (_METERS_PER_DEGREE * np.cos(np.radians(center_lat)))
        south, west = center_lat - lat_buffer_deg, center_lon - lon_buffer_deg
        north, east = center_lat + lat_buffer_deg, center_lon + lon_buffer_deg
        print(f"build_network: cropping OSM ways around ({center_lat:.5f},{center_lon:.5f}) "
              f"+/-{map_buffer_m:.0f}m locally from {region_pbf_path}...")
        _extract_local_bbox(region_pbf_path, south, west, north, east, osm_path)
    else:
        print(f"build_network: reusing cached OSM data at {osm_path}")

    if not os.path.exists(graph_path):
        print(f"build_network: preparing {profile!r}-profile network into {prepared_dir}")
        os.makedirs(prepared_dir, exist_ok=True)
        if profile == "car":
            prepare_args = ["--osm-profile", "car"]
        elif profile == "manual_drivable":
            prepare_args = ["--osm-profile", "manual", "--osm-query", DRIVABLE_OSM_QUERY]
        else:
            raise ValueError(f"unknown build_network profile {profile!r}")
        subprocess.run(
            [MM2_BINARY, "--prepare", "--file", osm_path, "--output", prepared_dir] + prepare_args,
            check=True, capture_output=True, text=True,
        )
    else:
        print(f"build_network: reusing prepared {profile!r}-profile network at {prepared_dir}")

    edges = _parse_osm_edges(osm_path, to_utm)
    return prepared_dir, edges


def _snap_points_to_line(points_en, line):
    """Each point's position on `line` (a shapely LineString): its projection with the arc-length offset clamped
    to be non-decreasing, so a point never snaps backward relative to the travel direction.

    Returns (snapped, dev): dev is the distance (m) each point moved. The matcher's own output is not used
    because it describes the simplified matched track, not every input point.
    """
    snapped = np.full((len(points_en), 2), np.nan)
    dev = np.full(len(points_en), np.nan)
    offset = 0.0
    for i, (px, py) in enumerate(points_en):
        p = Point(px, py)
        offset = max(line.project(p), offset)
        snapped_pt = line.interpolate(offset)
        snapped[i] = [snapped_pt.x, snapped_pt.y]
        dev[i] = snapped_pt.distance(p)
    return snapped, dev


def run_map_match(points_en, timestamps_s, prepared_dir, to_wgs84, to_utm, network_dir):
    """Map-match a track with map-matching-2 and snap each point onto the matched route.

    Returns (snapped, dev, matched_line): matched_line is the matched route (a shapely LineString in the UTM
    frame of points_en), snapped is each point's position on it and dev the distance (m) it moved (see
    _snap_points_to_line). All three are None if the match aborted or has no geometry.

    A match with gaps comes back as a MULTILINESTRING; it is merged into one LineString, or reduced to its
    longest part if the pieces stay disconnected.
    """
    tracks_path = os.path.join(network_dir, "tracks.csv")
    results_dir = os.path.join(network_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    lons, lats = to_wgs84.transform(points_en[:, 0], points_en[:, 1])
    epoch = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
    with open(tracks_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "latitude", "longitude", "timestamp"])
        for lat, lon, t in zip(lats, lons, timestamps_s):
            ts = (epoch + datetime.timedelta(seconds=float(t))).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            writer.writerow([1, f"{lat:.8f}", f"{lon:.8f}", ts])

    result = subprocess.run(
        [MM2_BINARY, "--match", "--input", prepared_dir, "--tracks", tracks_path,
         "--output", results_dir, "--filename", "matches.csv",
         "--x", "longitude", "--y", "latitude",
         "--columns", "id,aborted,match,track_length,match_length",
         "--time-format", "%FT%T%OzZ", "--quiet"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"run_map_match: map_matching_2 --match failed (exit {result.returncode}): "
              f"{result.stderr.strip()}")
        return None, None, None

    with open(os.path.join(results_dir, "matches.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or rows[0]["aborted"] == "yes" or not rows[0]["match"]:
        return None, None, None

    try:
        match_geom = shapely_wkt.loads(rows[0]["match"])
    except Exception:
        # "no usable match" is written as the malformed "LINESTRING()", which GEOS rejects
        return None, None, None
    if isinstance(match_geom, MultiLineString):
        merged = linemerge(match_geom)
        match_geom = max(merged.geoms, key=lambda g: g.length) if isinstance(merged, MultiLineString) else merged
    if match_geom.is_empty or match_geom.length == 0:
        return None, None, None

    mlons, mlats = zip(*match_geom.coords)
    meastings, mnorthings = to_utm.transform(mlons, mlats)
    matched_line = LineString(zip(meastings, mnorthings))

    snapped, dev = _snap_points_to_line(points_en, matched_line)
    return snapped, dev, matched_line
