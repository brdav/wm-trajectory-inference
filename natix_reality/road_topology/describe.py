"""Text description of what a forward-facing camera on the ego car would see along its next 5 s: the road it drives on
(class, one-way, lanes, speed limit), the traffic controls and crossings it passes, and the manoeuvre. Built from the
same rendered scene as the map image (`MapRenderer.render(...)["scene"]`), so the text and the image never disagree.

Two products per sample: `describe_route` -> a JSON-serialisable dict (authoritative, stored in the session zip's
text.jsonl) and `caption` -> a sentence generated from that dict only (so captions can be remade from the stored JSON).

What counts as visible (the constants below): the road the path is matched to; controls at or just past the path that face
the direction of travel (stop, give way, traffic lights, crossings, bumps, level crossings, mini roundabouts, bus stops);
nothing behind the start, nothing far to the side, nothing beyond the path end plus LOOKAHEAD_M. Values that OSM does not
carry are left out, never guessed; speed limits and lane counts that were taken from a touching road, not tagged, carry
source "inferred" (memory/osm-bev-tag-reliability.md).
"""
import math

import numpy as np
import shapely
from shapely.strtree import STRtree

from natix_reality.map_images.renderer import NON_VEHICLE, country_of

VERSION = 2               # 2: speeds in the unit of the country's signs (`speed_unit`)
KMH_PER_MPH = 1.609344
MPH_COUNTRIES = {"United Kingdom", "United States", "Puerto Rico"}   # signs read mph (OSM values are converted to km/h by osm_bev)
ROAD_MATCH_M = 8.0        # a path point is matched to roads within this distance
HYSTERESIS_M = 2.0        # keep the previous road unless another one scores better by more than this
LOOKAHEAD_M = 40.0        # events up to this far beyond the end of the path are reported (about one sight distance)
NO_LIMIT_KMH = 140.0      # osm_bev.parse_speed_kmh turns maxspeed=none (no limit, e.g. German Autobahn) into this value
SIDE_MIN_LATERAL_M = 3.0         # a control closer to the path than this sits on the road: no left / right is reported
ACROSS_ROAD = {"crossing", "level_crossing", "calming", "mini_roundabout", "intersection", "t_junction", "fork", "roundabout"}
TREND_MPS = 1.0                  # speed change over the sample (and 10 % of the mean speed) that counts as accelerating / braking
STOPPED_MPS = 1.0
MIN_MOVE_M = 2.0          # shorter paths = standing still
# largest lateral distance (m) from the path at which an event is reported
LATERAL_M = dict(stop=12.0, give_way=12.0, signals=10.0, crossing=3.0, calming=3.5, level_crossing=3.5,
                 mini_roundabout=3.5, bus_stop=12.0, intersection=6.0, side_road=6.0, t_junction=6.0, fork=6.0, roundabout=6.0)
UNKNOWN_FACING_LATERAL_M = 3.0   # stop / give way without a mapped direction: only if the node lies on the driven road
DEDUPE_M = dict(default=8.0, roundabout=40.0, intersection=15.0, t_junction=15.0, fork=15.0)   # events of one type closer than this along the path are one event
JUNCTION_CLUSTER_M = 3.0         # crossing points of road pairs closer than this belong to one junction
JUNCTION_TOUCH_M = 1.5           # a road counts as meeting a junction if it passes / ends within this of its centre
MIN_ARMS = 3                     # arms (road ends at the junction, a through road = 2) needed for a junction
ARM_LOOK_M = 8.0                 # an arm's direction is taken this far from the junction centre
AHEAD_DEG = 30.0                 # arms within this of the travel direction are "ahead" (or "behind" when opposite)


class PlaceIndex:
    """Nearest city / town / village (extract_places.py output) for the "Location" line. A place node is the centre of the
    settlement, so each kind has a radius up to which a point counts as inside it; the place with the smallest
    distance / radius wins, and nothing is reported beyond MAX_RATIO radii."""
    RADIUS_KM = dict(city=12.0, town=4.0, village=1.5)
    MAX_RATIO = 3.0

    def __init__(self, path):
        import pyarrow.parquet as pq
        t = pq.read_table(path).to_pydict()
        self.name, self.kind = t["name"], t["kind"]
        self.xyz = self._unit_xyz(np.array(t["lat"]), np.array(t["lon"]))     # km on the sphere; a query scans all (~1 ms)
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


def _location(region, lat, lon, places):
    """Country (and US state) from the map region the position falls in, the nearest settlement from `places`."""
    state = region.split("_", 1)[1] if region and "_" in region else None
    place = places.nearest(lat, lon) if places is not None else None
    return dict(country=country_of(region), state=state, place=place["name"] if place else None,
                place_kind=place["kind"] if place else None, place_distance_km=place["distance_km"] if place else None,
                within_place=place["within"] if place else None)


def load_roundabout_ids(path):
    """Way ids tagged junction=roundabout (extract_places.py output) -> set of ints."""
    import pyarrow.parquet as pq
    return set(pq.read_table(path)["osm_id"].to_pylist())


def _arm_vectors(g, centre):
    """Unit vectors from the junction centre along each arm of way geometry `g` that meets it: a road end there is one arm,
    a road passing through is two."""
    near = lambda c: np.hypot(c[0] - centre.x, c[1] - centre.y) <= JUNCTION_TOUCH_M
    out = []
    for part in shapely.get_parts(g):
        for c, ahead in ((part.coords[0], True), (part.coords[-1], False)):
            if near(c):
                q = part.interpolate(min(ARM_LOOK_M, part.length) if ahead else max(part.length - ARM_LOOK_M, 0.0))
                out.append(_unit(np.array([q.x - centre.x, q.y - centre.y])))
    if not out:
        s = g.project(centre)
        for t in (max(s - ARM_LOOK_M, 0.0), min(s + ARM_LOOK_M, g.length)):
            q = g.interpolate(t)
            out.append(_unit(np.array([q.x - centre.x, q.y - centre.y])))
    return out


def _approach_direction(vectors, ext, s, centre):
    """Direction of travel INTO a junction: opposite to the arm the path came along (the path itself may already be turning at
    the centre). Falls back to the path tangent when the path starts at the junction or no arm lies on it."""
    tangent = _tangent(ext, s)
    if s < 3.0 * JUNCTION_CLUSTER_M:
        return tangent
    pre = ext.interpolate(s - 3.0 * JUNCTION_CLUSTER_M)
    back = _unit(np.array([pre.x - centre.x, pre.y - centre.y]))
    best = max(vectors, key=lambda v: float(np.dot(v, back)))
    return -best if float(np.dot(best, back)) > 0.8 else tangent


def _classify_junction(vectors, fwd):
    """Junction type seen from the direction of travel `fwd`, from the arms' directions:
    side_road (the road goes on, one road joins on a side), intersection (the road goes on, roads leave on both sides or twice
    on one), t_junction (the road ends, roads go left and right), fork (the road splits ahead); None for a merge or a bend.
    -> (kind, side or None)."""
    ahead = behind = left = right = 0
    for v in vectors:
        th = math.degrees(math.atan2(fwd[0] * v[1] - fwd[1] * v[0], float(np.dot(fwd, v))))     # + = left of travel
        if abs(th) < AHEAD_DEG:
            ahead += 1
        elif abs(th) > 180.0 - AHEAD_DEG:
            behind += 1
        elif th > 0:
            left += 1
        else:
            right += 1
    sides = left + right
    if ahead >= 2 and sides == 0:
        return "fork", None
    if ahead and sides == 1:
        return "side_road", "left" if left else "right"
    if ahead and sides >= 2:
        return "intersection", None
    if not ahead and left and right:
        return "t_junction", None
    return None, None


def _junctions(roads, roundabout_ids):
    """Topology of the scene's vehicle roads (service roads left out: driveways and parking aisles are no intersections).
    -> (junctions [(centre Point, arm vectors)], roundabouts [(way id, ring geometry, connected ways or None)]).
    A road pair meets where their lines share a point on the same layer (OSM connects roads by shared nodes; a bridge sits on
    another layer). Arms at a junction: each road end there counts 1, a road passing through counts 2. Two roads
    ending at one point (a continuation) have 2 arms and are no intersection. Ways tagged junction=roundabout are reported
    as roundabouts, never as junctions."""
    by = {}
    for r in roads:
        if r["cls"] not in NON_VEHICLE and r["cls"] != "service":
            by.setdefault(int(r["osm_id"]), []).append(r)
    ways = {}
    for i, rs in by.items():
        g = shapely.union_all([r["g"] for r in rs])
        ways[i] = dict(g=shapely.line_merge(g) if g.geom_type == "MultiLineString" else g,
                       lv=(rs[0]["layer"], bool(rs[0]["tunnel"])))
    ids = list(ways)
    if len(ids) < 2:
        return [], []
    geoms = [ways[i]["g"] for i in ids]
    tree = STRtree(geoms)
    ring_ids = {i for i in ids if i in roundabout_ids}
    pts, touching = [], {i: set() for i in ring_ids}
    for a, b in zip(*tree.query(geoms, predicate="intersects")):
        if a >= b or ways[ids[a]]["lv"] != ways[ids[b]]["lv"]:
            continue
        ia, ib = ids[a], ids[b]
        for ring, other in ((ia, ib), (ib, ia)):
            if ring in ring_ids and other not in ring_ids:
                touching[ring].add(other)
        if ia in ring_ids or ib in ring_ids:
            continue
        hit = shapely.intersection(geoms[a], geoms[b])
        pts += [(p.x, p.y) for p in shapely.get_parts(hit) if p.geom_type == "Point"]
    clusters = []
    for p in pts:
        for c in clusters:
            if np.hypot(p[0] - c[0][0], p[1] - c[0][1]) < JUNCTION_CLUSTER_M:
                c.append(p)
                break
        else:
            clusters.append([p])
    inter = []
    for c in clusters:
        centre = shapely.Point(*np.mean(c, axis=0))
        vectors = []
        for i in ids:
            if i not in ring_ids and ways[i]["g"].distance(centre) <= JUNCTION_TOUCH_M:
                vectors += _arm_vectors(ways[i]["g"], centre)
        if len(vectors) >= MIN_ARMS:
            inter.append((centre, vectors))
    rounds = []
    for i in ring_ids:
        g = ways[i]["g"]
        closed = g.geom_type == "LineString" and g.is_ring
        rounds.append((i, g, len(touching[i]) if closed else None))
    return inter, rounds


def _unit(v):
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else np.array([0.0, 1.0])


def _tangent(line, s, half=1.0):
    a = np.array(line.interpolate(max(s - half, 0.0)).coords[0])
    b = np.array(line.interpolate(min(s + half, line.length)).coords[0])
    return _unit(b - a)


def _directions(xy):
    """Unit direction of travel at every path point (central differences); up = the heading when standing still."""
    d = np.gradient(xy, axis=0) if len(xy) > 1 else np.zeros((1, 2))
    return np.array([_unit(v) for v in d])


def _match_roads(roads, xy, dirs):
    """Per path point the (osm_id, road dict) of the road it is on, or None. Direction-aware (a crossing street at a
    junction is not the driven road) with hysteresis (a parallel street does not flip the match)."""
    parts = [(p, r) for r in roads if r["cls"] not in NON_VEHICLE
             for p in shapely.get_parts(r["g"]) if p.geom_type == "LineString"]
    if not parts:
        return [None] * len(xy)
    tree = STRtree([p for p, _ in parts])
    out, prev = [], None
    for pt_xy, d in zip(xy, dirs):
        pt = shapely.Point(*pt_xy)
        best, scores = None, {}
        for j in tree.query(pt, predicate="dwithin", distance=ROAD_MATCH_M):
            line, r = parts[int(j)]
            s = line.project(pt)
            cos = float(np.dot(_tangent(line, s), d))
            if r["oneway"] and cos * r["oneway"] < 0:
                score = line.distance(pt) + 8.0 + 6.0          # against the one-way direction: very unlikely
            else:
                score = line.distance(pt) + 8.0 * (1.0 - abs(cos))
            if r["osm_id"] not in scores or score < scores[r["osm_id"]][0]:
                scores[r["osm_id"]] = (score, r)
            if best is None or score < best[0]:
                best = (score, r)
        if best is None:
            prev = None
            out.append(None)
            continue
        if prev is not None and prev["osm_id"] in scores and scores[prev["osm_id"]][0] <= best[0] + HYSTERESIS_M:
            best = scores[prev["osm_id"]]
        prev = best[1]
        out.append(best[1])
    return out


def _road_record(r, t0, t1, mph=False):
    lanes = int(r["nl"]) or None
    speed = float(r["speed"]) if r["speed"] > 0 else None
    no_limit = speed == NO_LIMIT_KMH
    return dict(t_start_s=t0, t_end_s=t1, osm_id=int(r["osm_id"]), road_class=r["cls"], one_way=bool(r["oneway"]),
                tunnel=bool(r["tunnel"]), lanes=lanes, lanes_source=r["lsrc"] if lanes else None,
                speed_limit=None if no_limit or not speed else int(round(speed / KMH_PER_MPH if mph else speed)), no_explicit_speed_limit=no_limit,
                speed_limit_source=r["src"] if speed else None)


def _road_segments(matched, times, dists, mph=False):
    """Runs of path points on one road; each with its time span and the distance along the path from the start."""
    segs = []
    for r, t, d in zip(matched, times, dists):
        t, d = round(float(t), 2), round(float(d), 1)
        if r is None:
            continue
        if segs and segs[-1]["osm_id"] == int(r["osm_id"]) and segs[-1]["t_end_s"] >= t - 0.25:
            segs[-1]["t_end_s"], segs[-1]["dist_end_m"] = t, d
        else:
            segs.append(dict(_road_record(r, t, t, mph), dist_start_m=d, dist_end_m=d))
    return segs


def _motion(cum, times, mph=False):
    """Speed over the sample from the path: mean, over the first and the last second, and its trend. Speeds in mph or km/h."""
    t = times - times[0]
    T = float(t[-1])
    if T < 2.0:
        return dict(mean_speed=None, start_speed=None, end_speed=None, trend=None)
    v0 = float(np.interp(1.0, t, cum) - cum[0])
    v1 = float(cum[-1] - np.interp(T - 1.0, t, cum))
    mean = float(cum[-1] - cum[0]) / T
    if mean < 0.3:
        trend = "stationary"
    elif v1 < STOPPED_MPS <= v0 - 1.0:
        trend = "stopping"
    elif v0 < STOPPED_MPS <= v1 - 1.0:
        trend = "pulling_away"
    elif v1 - v0 > max(TREND_MPS, 0.1 * mean):
        trend = "accelerating"
    elif v0 - v1 > max(TREND_MPS, 0.1 * mean):
        trend = "braking"
    else:
        trend = "steady"
    k = 3.6 / KMH_PER_MPH if mph else 3.6
    return dict(mean_speed=round(mean * k, 1), start_speed=round(v0 * k, 1), end_speed=round(v1 * k, 1), trend=trend)


def _maneuver(xy, times, length):
    if length < MIN_MOVE_M:
        return dict(kind="stationary", turn_deg=None)
    dirs = _directions(xy)
    a, b = dirs[times <= times[0] + 1.0].mean(axis=0), dirs[times >= times[-1] - 1.0].mean(axis=0)
    turn = math.degrees(math.atan2(a[1] * b[0] - a[0] * b[1], float(np.dot(a, b))))   # + = right (x right, y up)
    t = abs(turn)
    kind = "straight" if t < 15 else "slight" if t < 45 else "turn" if t < 135 else "u_turn"
    return dict(kind=kind, turn_deg=round(turn, 1),
                direction=None if kind == "straight" else ("right" if turn > 0 else "left"))


def _tangents_at(tree, parts, pt, near_m=1.5, max_d=10.0):
    """Tangents of the vehicle roads through `pt` (a node at a junction belongs to several); if none is that close, of
    the nearest road within max_d."""
    if tree is None:
        return []
    idx = tree.query(pt, predicate="dwithin", distance=near_m)
    if len(idx) == 0:
        idx = tree.query_nearest(pt, max_distance=max_d, all_matches=False)
    return [_tangent(parts[int(j)][0], parts[int(j)][0].project(pt)) for j in idx]


def describe_route(scene, lonlat, times, places=None, roundabout_ids=None):
    """scene: the `scene` of MapRenderer.render (roads after inference, nodes, crossing ways, local frame).
    lonlat: (N, 2) path in lon/lat, times: (N,) seconds since the sample start, places: optional PlaceIndex,
    roundabout_ids: set of way ids tagged junction=roundabout (without it roundabouts are not recognised).
    -> JSON-serialisable dict."""
    to_local = scene["to_local"]
    xy = to_local(np.asarray(lonlat, float))
    times = np.asarray(times, float)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    length = float(cum[-1])
    moving = length >= MIN_MOVE_M
    dirs = _directions(xy) if moving else np.tile([0.0, 1.0], (len(xy), 1))
    roads = scene["roads"]

    matched = _match_roads(roads, xy, dirs)
    lon0, lat0 = (float(v) for v in np.asarray(lonlat, float)[0])
    location = _location(scene.get("region"), lat0, lon0, places)
    mph = location["country"] in MPH_COUNTRIES
    segs = _road_segments(matched, times - times[0], cum, mph)

    # path, extended straight ahead by LOOKAHEAD_M so controls just past its end are found
    ext = shapely.LineString(np.vstack([xy, xy[-1] + dirs[-1] * LOOKAHEAD_M])) if moving else None
    events = []
    if moving:
        veh = [(p, r) for r in roads if r["cls"] not in NON_VEHICLE
               for p in shapely.get_parts(r["g"]) if p.geom_type == "LineString"]
        tree = STRtree([p for p, _ in veh]) if veh else None
        half = max(abs(xy).max() + LOOKAHEAD_M, 1.0)

        def add(kind, sub, pt, direction_known, node_id, side=None, **extra):
            s = float(ext.project(pt))
            q = np.array(ext.interpolate(s).coords[0])
            tan = _tangent(ext, s)
            v = np.array([pt.x, pt.y]) - q
            lat = float(np.hypot(*v))
            if s < 1e-6 and float(np.dot(np.array([pt.x, pt.y]) - xy[0], dirs[0])) < -1.0:
                return                                                   # behind the start
            if lat > LATERAL_M[kind]:
                return
            beyond = s > length
            events.append(dict(
                type=kind, subtype=sub or None, t_s=None if beyond else round(float(np.interp(s, cum, times - times[0])), 2),
                dist_from_start_m=round(s, 1), beyond_path=beyond, ahead_of_end_m=round(s - length, 1) if beyond else None,
                side=side or (None if kind in ACROSS_ROAD or lat < SIDE_MIN_LATERAL_M
                              else "left" if tan[0] * v[1] - tan[1] * v[0] > 0 else "right"), lateral_m=round(lat, 1),
                direction_known=direction_known, osm_id=node_id, **extra))

        for n in scene["nodes"]:
            kind, pt = n["cls"], n["g"]
            if kind not in LATERAL_M or abs(pt.x) > half or abs(pt.y) > half:
                continue
            c = np.array([pt.x, pt.y])
            if kind in ("stop", "give_way", "signals"):
                tans = _tangents_at(tree, veh, pt)
                fwd = _tangent(ext, float(ext.project(pt)))
                if n["direction"] in (1, -1) and tans:
                    sign = 1.0 if n["direction"] == 1 else -1.0         # travel direction the sign applies to
                    if any(sign * float(np.dot(t, fwd)) >= 0.5 for t in tans):
                        add(kind, "", pt, True, int(n["osm_id"]))        # (else it faces another approach)
                elif kind == "signals":
                    add(kind, "", pt, False, int(n["osm_id"]))
                elif ext.distance(pt) <= UNKNOWN_FACING_LATERAL_M and any(float(np.dot(t, fwd)) ** 2 > 0.5 for t in tans):
                    add(kind, "", pt, False, int(n["osm_id"]))
            else:
                add(kind, n["sub"], pt, None, int(n["osm_id"]))
        for r in scene["crossings_way"]:
            hit = ext.intersection(r["g"].buffer(1.0))
            if not hit.is_empty:
                add("crossing", r["sub"], shapely.Point(*np.array(hit.representative_point().coords[0])), None,
                    int(r["osm_id"]))
        inter, rounds = _junctions(roads, roundabout_ids or set())
        for centre, vectors in inter:
            s_c = float(ext.project(centre))
            kind, side = _classify_junction(vectors, _approach_direction(vectors, ext, s_c, centre))
            if kind:
                add(kind, "", centre, None, None, side=side, arms=len(vectors))
        for way_id, ring, exits in rounds:
            hit = shapely.get_coordinates(ring.intersection(ext.buffer(LATERAL_M["roundabout"])))
            if len(hit):                                                  # where the path first comes within reach of the ring
                first = min(hit, key=lambda c: ext.project(shapely.Point(*c)))
                add("roundabout", "", shapely.Point(*first), None, way_id, connected_ways=exits)
        events.sort(key=lambda e: e["dist_from_start_m"])
        kept = []
        for e in events:                                                  # one crossing drawn as node + way = one event
            if not any(k["type"] == e["type"] and abs(k["dist_from_start_m"] - e["dist_from_start_m"])
                       < DEDUPE_M.get(e["type"], DEDUPE_M["default"]) and (e["type"] != "side_road" or k["side"] == e["side"])
                       for k in kept):
                kept.append(e)
        events = kept

    return dict(version=VERSION, location=location, speed_unit="mph" if mph else "km/h",
                horizon_s=round(float(times[-1] - times[0]), 2), moving=moving,
                path_length_m=round(length, 1), drive_side=scene["side"], motion=_motion(cum, times, mph),
                maneuver=_maneuver(xy, times, length),
                roads=segs, events=events)


# --------------------------------------------------------------------------------------
# Caption: a pure function of the stored JSON
# --------------------------------------------------------------------------------------
ROAD_NAMES = {
    "motorway": "motorway", "motorway_link": "motorway slip road", "trunk": "trunk road", "trunk_link": "trunk slip road",
    "primary": "primary road", "primary_link": "primary slip road", "secondary": "secondary road",
    "secondary_link": "secondary slip road", "tertiary": "tertiary road", "tertiary_link": "tertiary slip road",
    "unclassified": "minor road", "residential": "residential street", "living_street": "living street",
    "service": "service road",
}
EVENT_NAMES = {
    "stop": "a stop sign", "give_way": "a give-way sign", "signals": "traffic lights", "bus_stop": "a bus stop",
    "level_crossing": "a level crossing", "mini_roundabout": "a mini roundabout", "calming": "a speed bump",
}
CROSSING_NAMES = {"signals": "a signalised pedestrian crossing", "marked": "a marked pedestrian crossing",
                  "other": "a pedestrian crossing"}


def _road_phrase(s, unit):
    parts = [("one-way " if s["one_way"] else "") + ROAD_NAMES.get(s["road_class"], "road")]
    if s["lanes"]:
        parts.append(f"{'probably ' if s['lanes_source'] == 'neighbour' else ''}{s['lanes']} "
                     f"lane{'s' if s['lanes'] > 1 else ''}")
    if s["no_explicit_speed_limit"]:
        parts.append("no explicit speed limit" + (" (also on the adjoining road)" if s["speed_limit_source"] == "inferred" else ""))
    elif s["speed_limit"]:
        parts.append(f"{'likely ' if s['speed_limit_source'] == 'inferred' else ''}"
                     f"{s['speed_limit']} {unit} limit")
    if s["tunnel"]:
        parts.append("in a tunnel")
    return ", ".join(parts)


NO_SIDE = {"side_road"}                  # the side is in the phrase


def _approx_m(d):
    """Distance along the path as a rounded phrase: 'at the start' below 3 m, else the nearest 5 m."""
    return None if d < 3.0 else f"{max(5, int(5 * round(d / 5.0)))} m"


def _where(d, lead):
    m = _approx_m(d)
    return "at the start" if m is None else f"{lead} {m}"


def _event_phrase(e):
    if e["type"] == "intersection":
        name = f"a {e['arms']}-way intersection"
    elif e["type"] == "side_road":
        name = f"a side road joining on the {e['side']}"
    elif e["type"] == "t_junction":
        name = "a T-junction where the road ends"
    elif e["type"] == "fork":
        name = "a fork in the road"
    elif e["type"] == "roundabout":
        name = "a roundabout"        # connected_ways stays in the JSON only: entry and exit lanes are separate ways, so it is no exit count
    elif e["type"] == "crossing":
        name = CROSSING_NAMES.get(e["subtype"], "a pedestrian crossing")
    else:
        name = EVENT_NAMES[e["type"]]
        if e["type"] == "calming" and e["subtype"]:
            name = f"a speed {e['subtype']}"
    if e["direction_known"] is False:
        name = "possibly " + name
    return f"{_where(e['dist_from_start_m'], 'at about')}: {name}"


def _motion_phrase(d):
    """'It drives at about 30 km/h and is braking.' from the stored motion record."""
    m = d.get("motion")
    if not m or m.get("mean_speed") is None or m["trend"] == "stationary":
        return None
    speed = f"about {max(5, 5 * round(m['mean_speed'] / 5))} {d['speed_unit']}"
    return {"steady": f"It drives at {speed}, at a steady speed.",
            "accelerating": f"It drives at {speed} and is accelerating.",
            "braking": f"It drives at {speed} and is braking.",
            "stopping": f"It brakes to a stop (average speed {speed}).",
            "pulling_away": f"It pulls away from standstill (average speed {speed})."}[m["trend"]]


def _location_phrase(loc):
    """'Winterthur, Switzerland' / 'near Reno, Nevada, United States' / 'Japan'; None without a country."""
    if not loc or not loc.get("country"):
        return None
    tail = ", ".join(v for v in (loc.get("state"), loc["country"]) if v)
    if not loc.get("place"):
        return tail
    return f"{'' if loc['within_place'] else 'near '}{loc['place']}, {tail}"


CAPTION_KEYS = ("caption", "caption_no_motion")


def caption(d, ego_motion=True):
    """One short paragraph from a describe_route dict. ego_motion=False leaves out everything about how the ego car moves:
    its speed, accelerating / braking, and whether it stands still."""
    m, out = d["maneuver"], []
    unit = d["speed_unit"]
    loc = _location_phrase(d.get("location"))
    if loc:
        out.append(f"Location: {loc}.")
    if d.get("drive_side"):
        out.append(f"Traffic drives on the {d['drive_side']}.")
    if not d["roads"]:
        out.append("No mapped road near the path.")
    else:
        first = d["roads"][0]
        out.append(("The ego vehicle is on a " if d["moving"] or not ego_motion else "The ego vehicle is standing on a ") + _road_phrase(first, unit) + ".")
        shown = _road_phrase(first, unit)
        for s in d["roads"][1:]:
            phrase = _road_phrase(s, unit)
            if phrase == shown:
                continue                                  # another way with the same description: nothing new to say
            if s["t_end_s"] - s["t_start_s"] >= 0.5 or s is d["roads"][-1]:
                shown = phrase
                out.append(f"{_where(s['dist_start_m'], 'After about')[0].upper()}{_where(s['dist_start_m'], 'After about')[1:]} "
                           f"it is on a {_road_phrase(s, unit)}.")
    motion = _motion_phrase(d) if d["moving"] and ego_motion else None
    if motion:
        out.append(motion)
    if m["kind"] == "straight":
        out.append("It goes straight.")
    elif m["kind"] == "slight":
        out.append(f"It bears slightly {m['direction']}.")
    elif m["kind"] == "turn":
        out.append(f"It turns {m['direction']} (about {abs(m['turn_deg']):.0f} degrees).")
    elif m["kind"] == "u_turn":
        out.append(f"It makes a U-turn to the {m['direction']}.")
    for e in d["events"]:
        phrase = _event_phrase(e)
        side = f" ({e['side']})" if e["side"] and e["type"] not in NO_SIDE else ""   # only controls clearly beside the path
        out.append(f"{phrase[0].upper()}{phrase[1:]}{side}.")
    return " ".join(out)
