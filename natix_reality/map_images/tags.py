"""OSM tag parsing and classification, and the inference of missing lane counts and speed limits.

Classification decides which OSM objects are kept for the map images and the road-topology description (and what
kind of feature they are); parsing turns the free-form values (speed limits, widths, lane counts) into numbers.
A missing speed limit or lane count is taken from a neighbouring road of the same class where one exists (see
`infer_road_speeds` and `infer_road_lanes`); otherwise it stays unknown. Statutory default limits are not applied.
"""
from __future__ import annotations

import json
import re

import shapely

from natix_reality.map_images.style import NON_VEHICLE, ROADS

IMPLICIT_ONEWAY = {"motorway", "motorway_link"}
GREEN = {"natural": {"wood", "scrub", "grassland", "heath"},
         "landuse": {"forest", "grass", "meadow", "village_green", "recreation_ground"},
         "leisure": {"park", "garden", "pitch", "playground", "golf_course", "nature_reserve"}}
RAIL = {"rail", "light_rail", "tram", "narrow_gauge"}
BUMP_TYPES = {"bump", "hump", "table", "cushion"}

_END = r"(\[|[;,\s]|$)"
# traffic_sign is free text with country prefixes, so only the two classes whose national codes are listed here are
# recognised; other signs are not drawn.
SIGN_PATTERNS = [
    (r"(^|[;,\s])(stop|DE:206|US:R1-1|FR:AB4|CH:3\.01|SE:B2|PL:B-20|IT:II\.37|ES:R-?2|JP:330[-\w.]*)" + _END, "stop"),
    (r"(^|[;,\s])(give_way|DE:205|US:R1-2|FR:AB3a|CH:3\.02|SE:B1|PL:A-7|IT:II\.36|ES:R-?1)" + _END, "give_way"),
]

# country-prefixed implicit speed limits -> km/h (statutory values, only where unambiguous)
IMPLICIT_SPEED = {
    "CH:urban": 50, "CH:rural": 80, "CH:motorway": 120, "CH:trunk": 100, "CH:living_street": 20,
    "AT:urban": 50, "AT:rural": 100, "AT:motorway": 130, "DE:urban": 50, "DE:rural": 100,
    "FR:urban": 50, "FR:rural": 80, "FR:motorway": 130,
    "IT:urban": 50, "IT:rural": 90, "IT:trunk": 110, "IT:motorway": 130,
    "ES:urban": 50, "ES:rural": 90, "ES:trunk": 100, "ES:motorway": 120,
    "PL:urban": 50, "PL:rural": 90, "PL:expressway": 120, "PL:motorway": 140, "PL:living_street": 20,
    "CZ:urban": 50, "CZ:rural": 90, "CZ:motorway": 130,
    "JP:nsl": 60, "JP:expressway": 100,
}
_IMPLICIT_LC = {k.lower(): float(x) for k, x in IMPLICIT_SPEED.items()}


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------
def _parse_one_speed(v: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(mph|km/h|kmh|kph)?", v)
    if m:
        val = float(m.group(1))
        return val * 1.609344 if m.group(2) == "mph" else val
    if v == "walk":
        return 7.0
    if v == "none":
        return 140.0
    m = re.fullmatch(r"[a-z]{2}(?:-[a-z]{2,3})?:(?:zone:?)?(\d{2,3})", v)
    if m:
        return float(m.group(1))
    return _IMPLICIT_LC.get(v, 0.0)


def parse_speed_kmh(v: str | None) -> float:
    """OSM maxspeed -> km/h; 0 = unknown. Plain numbers are km/h, mph needs an explicit suffix, 'none' -> 140,
    'XX:zoneNN' -> NN, and the IMPLICIT_SPEED table ('CH:urban', ...) applies. A list ('40;50', '50|30',
    '35 mph;30 mph') gives its lowest value if every item parses."""
    if not v:
        return 0.0
    items = [i.strip() for i in re.split(r"[;|]", v.strip().lower()) if i.strip()]
    if len(items) > 1 and "," not in v:
        vals = [_parse_one_speed(i) for i in items]
        return min(vals) if all(vals) else 0.0
    return _parse_one_speed(items[0]) if items else 0.0


def way_speed_kmh(tags: dict) -> float:
    """Best speed limit of a way: explicit maxspeed, zone / type tags, then the directional variants."""
    for k in ("maxspeed", "zone:maxspeed", "maxspeed:type", "source:maxspeed"):
        sp = parse_speed_kmh(tags.get(k))
        if sp:
            return sp
    return max(parse_speed_kmh(tags.get("maxspeed:forward")), parse_speed_kmh(tags.get("maxspeed:backward")))


def parse_width_m(v: str | None) -> float:
    """OSM width -> metres (feet and inches are converted); 0 = unknown or implausible (outside 0.5-60 m)."""
    if not v:
        return 0.0
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(?:(')|m)?(?:\s*(\d+)\s*\")?", v.replace(",", "."))
    if not m:
        return 0.0
    w = float(m.group(1))
    if m.group(2):  # feet (and optional inches)
        w = w * 0.3048 + (float(m.group(3)) * 0.0254 if m.group(3) else 0.0)
    return w if 0.5 <= w <= 60 else 0.0


def parse_int(v: str | None) -> int:
    try:
        return max(0, int(float(v))) if v else 0
    except ValueError:
        return 0


def way_lanes(tags: dict) -> int:
    """Total lane count of a way: `lanes`, else lanes:forward + lanes:backward; 0 = unknown."""
    both = parse_int(tags.get("lanes:forward")) + parse_int(tags.get("lanes:backward"))
    return parse_int(tags.get("lanes")) or both


def oneway_of(tags: dict, cls: str) -> int:
    """1 = one-way along the way, -1 = against it, 0 = two-way. Roundabouts and motorways are one-way implicitly."""
    ow = tags.get("oneway")
    if ow in ("yes", "true", "1"):
        return 1
    if ow == "-1":
        return -1
    if ow == "no":
        return 0
    if tags.get("junction") == "roundabout" or cls in IMPLICIT_ONEWAY:
        return 1
    return 0


def direction_of(tags: dict) -> int:
    """Direction a node's control applies to: 0 unknown, 1 forward (along the way), -1 backward, 2 both."""
    for k in ("direction", "traffic_signals:direction", "traffic_sign:direction"):
        v = tags.get(k)
        if v == "forward":
            return 1
        if v == "backward":
            return -1
        if v in ("both", "all"):
            return 2
    if tags.get("stop") == "all":
        return 2
    return 0


def way_layer(tags: dict) -> tuple[int, bool]:
    """(vertical layer in [-1, 3], tunnel?) of a way; tunnels are layer -1, bridges at least layer 1."""
    tunnel = tags.get("tunnel") in ("yes", "culvert", "building_passage")
    try:
        layer = int(tags.get("layer", "0"))
    except ValueError:
        layer = 0
    if tunnel:
        layer = -1
    elif layer == 0 and tags.get("bridge") not in (None, "no"):
        layer = 1
    return max(-1, min(layer, 3)), tunnel


# --------------------------------------------------------------------------------------
# Classification: each returns (kind, class, subclass) or None for objects that are not kept
# --------------------------------------------------------------------------------------
def classify_sign(tags: dict) -> str | None:
    """'stop' / 'give_way' from the free-text traffic_sign (recognised national codes only), else None."""
    ts = tags.get("traffic_sign") or tags.get("traffic_sign:forward") or tags.get("traffic_sign:backward")
    if not ts:
        return None
    for pat, cat in SIGN_PATTERNS:
        if re.search(pat, ts, re.I):
            return cat
    return None


def crossing_subtype(tags: dict) -> str:
    """'signals', 'marked' or 'other' for a pedestrian crossing."""
    c = tags.get("crossing") or tags.get("bicycle_crossing") or ""
    if c == "traffic_signals":
        return "signals"
    if c in ("marked", "zebra", "uncontrolled") or tags.get("crossing:markings") not in (None, "no"):
        return "marked"
    return "other"


def classify_way(tags: dict):
    """Roads, crossing ways and railways -> ('road' | 'crossing_way' | 'rail', class, subclass) or None."""
    h = tags.get("highway")
    if h and tags.get("area") != "yes" and tags.get("indoor") is None:
        if h in ROADS:
            if tags.get("footway") == "crossing" or tags.get("cycleway") == "crossing":
                return "crossing_way", "crossing", crossing_subtype(tags)
            return "road", h, ""
    r = tags.get("railway")
    if r in RAIL and tags.get("tunnel") not in ("yes", "building_passage"):
        return "rail", r, ""
    return None


def classify_area(tags: dict):
    """Buildings, water, parking, pedestrian / road areas and green areas -> ('area', class, subclass) or None."""
    if tags.get("building") not in (None, "no"):
        return "area", "building", ""
    if tags.get("natural") == "water" or tags.get("landuse") in ("reservoir", "basin") \
            or tags.get("waterway") == "riverbank":
        return "area", "water", ""
    if tags.get("amenity") == "parking":
        return "area", "parking", ""
    ah = tags.get("area:highway")
    if ah == "traffic_island":
        return "area", "island", ""
    if ah in ("footway", "pedestrian", "cycleway") or (tags.get("area") == "yes"
                                                        and tags.get("highway") in ("pedestrian", "footway")):
        return "area", "pedestrian", ""
    if ah in ROADS or (tags.get("area") == "yes" and tags.get("highway") in ROADS):
        # area:highway=bus_stop etc. is no road class
        return "area", "roadarea", ah if ah in ROADS else tags.get("highway")
    for key, vals in GREEN.items():
        if tags.get(key) in vals:
            return "area", "green", ""
    return None


def classify_node(tags: dict):
    """Point features with a symbol -> ('node', class, subclass) or None."""
    h = tags.get("highway")
    if h == "stop":
        return "node", "stop", ""
    if h == "give_way":
        return "node", "give_way", ""
    if h == "traffic_signals":
        return "node", "signals", ""
    if h == "crossing":
        return "node", "crossing", crossing_subtype(tags)
    if h == "bus_stop":
        return "node", "bus_stop", ""
    if h == "mini_roundabout":
        return "node", "mini_roundabout", ""
    if "traffic_calming" in tags:
        # only vertical-deflection bumps get the speed-bump symbol; islands, chokers and chicanes are no bumps,
        # and 'yes' / 'no' say nothing about the type
        hit = sorted({v.strip() for v in tags["traffic_calming"].split(";")} & BUMP_TYPES)
        if hit:
            return "node", "calming", hit[0]
    if tags.get("railway") == "level_crossing":
        return "node", "level_crossing", ""
    sign = classify_sign(tags)
    if sign:
        return "node", sign, ""
    return None


# --------------------------------------------------------------------------------------
# Inference of missing speed limits and lane counts from touching roads of the same class
# --------------------------------------------------------------------------------------
def link_roads(roads: list[dict]) -> dict:
    """Endpoint adjacency: sets r['_ends'] and returns {endpoint key: [roads touching there]} (0.5 m grid)."""
    touch = {}
    for r in roads:
        out = []
        for ln in shapely.get_parts(r["g"]):
            if ln.geom_type == "LineString" and len(ln.coords) >= 2:
                out += [ln.coords[0], ln.coords[-1]]
        r["_ends"] = [(round(x * 2), round(y * 2)) for x, y in out]
        for k in r["_ends"]:
            touch.setdefault(k, []).append(r)
    return touch


def infer_road_speeds(roads: list[dict]) -> None:
    """Sets r['speed'] (km/h) and r['src'] in {'map', 'inferred', None} on every road dict.

    1. 'map'      : the limit is tagged in OSM.
    2. 'inferred' : a same-class road touching this one at an endpoint has a limit (limits of a road continue; the
                    lowest neighbour wins; repeated so a chain of untagged ways gets filled).
    Everything else stays without a number."""
    for r in roads:
        r["speed"], r["src"] = float(r["maxspeed"]), ("map" if r["maxspeed"] > 0 else None)
    touch = link_roads(roads)
    for _ in range(4):
        changed = False
        for r in roads:
            if r["src"] or r["cls"] in NON_VEHICLE or r["cls"] == "service":
                continue
            vals = [o["speed"] for k in r["_ends"] for o in touch[k] if o is not r and o["speed"] > 0
                    and o["cls"] == r["cls"]]
            if vals:
                r["speed"], r["src"], changed = min(vals), "inferred", True
        if not changed:
            break


def infer_road_lanes(roads: list[dict]) -> None:
    """Sets r['nl'] (total lanes, both directions; 0 = unknown), r['lsrc'] in {'map', 'neighbour', None} and r['_x']
    (the decoded extra road tags).

    1. 'map'       : tagged (`lanes`, or lanes:forward + lanes:backward).
    2. 'neighbour' : touching roads of the same class and the same one-way-ness that have a lane count (counts continue
                     along a road; repeated so chains get filled). The count is only taken when all such neighbours
                     report the same number.
    Everything else stays unknown (nl = 0)."""
    touch = link_roads(roads)
    for r in roads:
        r["nl"] = int(r["lanes"]) if r["lanes"] > 0 else 0
        r["lsrc"] = "map" if r["nl"] else None
        r["_x"] = json.loads(r["extra"]) if r.get("extra") else {}
    for _ in range(3):
        new = {}
        for r in roads:
            if r["nl"] or r["cls"] in NON_VEHICLE or r["cls"] == "service":
                continue
            vals = {o["nl"] for k in r["_ends"] for o in touch[k] if o is not r and o["nl"] > 0
                    and o["cls"] == r["cls"] and bool(o["oneway"]) == bool(r["oneway"])}
            if len(vals) == 1:
                new[id(r)] = (r, vals.pop())
        for r, nl in new.values():                     # applied after the pass: no order dependence within a pass
            r["nl"], r["lsrc"] = nl, "neighbour"
        if not new:
            break
