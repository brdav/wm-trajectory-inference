"""Drawing primitives of the map images: the supersampled canvas, point-feature symbols, lane markings and the path of
the ego trajectory.

All coordinates are ego metres: x to the right, y up (the heading), the vehicle at the origin.
"""
import math

import cv2
import numpy as np
import shapely
from shapely.ops import substring

from natix_reality.map_images.style import COL, NON_VEHICLE

SIGN_R = 7.0     # nominal sign radius in metres (about 14 px at 0.5 m/px): readable without cluttering

TRAJ_COL = (150, 0, 255)       # the violet of the ego chevron: no map feature uses it
TRAJ_WIDTH_M = 1.9             # about one car width

MARKED_CLASSES = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary",
                  "secondary_link", "tertiary", "tertiary_link"}
CENTRE_LINE_CLASSES = {"trunk", "primary", "secondary"}     # two-way roads of these classes normally have a centre line


class Canvas:
    """Supersampled RGB canvas in ego metres: x = right, y = up, the vehicle at the centre."""

    def __init__(self, px: int, res: float, ss: int, fill):
        self.px, self.ss = px, ss
        self.n = px * ss
        self.scale = ss / res
        self.img = np.empty((self.n, self.n, 3), np.uint8)
        self.img[:] = fill

    def _pts(self, xy):
        xy = np.asarray(xy, float)
        cr = np.column_stack([self.n / 2 + xy[:, 0] * self.scale, self.n / 2 - xy[:, 1] * self.scale])
        return np.round(cr * 16).astype(np.int32)

    def fill_xy(self, xy, color):
        """Fill the polygon through the ego-metre points `xy`."""
        cv2.fillPoly(self.img, [self._pts(xy)], tuple(int(c) for c in color), cv2.LINE_AA, 4)

    def fill_geom(self, geom, color):
        """Fill every polygon (with holes) of a shapely geometry in ego metres."""
        for g in shapely.get_parts(geom):
            if g.geom_type != "Polygon" or g.is_empty:
                continue
            rings = [np.asarray(g.exterior.coords)] + [np.asarray(r.coords) for r in g.interiors]
            cv2.fillPoly(self.img, [self._pts(r) for r in rings], tuple(int(c) for c in color), cv2.LINE_AA, 4)

    def text(self, c, txt, height_m, color, halo=False, anchor="c"):
        """Upright text, centred (anchor 'c') or left-aligned (anchor 'l') at point c; height_m = cap height."""
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 1.0
        th = max(self.ss, int(round(height_m * self.scale * 0.16)))
        (w, h), _ = cv2.getTextSize(txt, font, scale, th)
        k = height_m * self.scale / h
        (w, h), _ = cv2.getTextSize(txt, font, scale * k, th)
        x = int(round(self.n / 2 + c[0] * self.scale - (w / 2 if anchor == "c" else 0)))
        y = int(round(self.n / 2 - c[1] * self.scale + h / 2))
        if halo:
            cv2.putText(self.img, txt, (x, y), font, scale * k, (255, 255, 255), th + 3 * self.ss, cv2.LINE_AA)
        cv2.putText(self.img, txt, (x, y), font, scale * k, tuple(int(v) for v in color), th, cv2.LINE_AA)

    def result(self):
        """The image at output resolution (RGB uint8)."""
        if self.ss == 1:
            return self.img
        return cv2.resize(self.img, (self.px, self.px), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------------------
# Shapes
# --------------------------------------------------------------------------------------
def unit_vector(v):
    """`v` normalised; straight up for a (near) zero vector."""
    v = np.asarray(v, float)
    nrm = np.hypot(*v)
    return v / nrm if nrm > 1e-9 else np.array([0.0, 1.0])


def _ngon(c, r, n, rot_deg=0.0):
    a = np.radians(rot_deg + 360.0 / n * np.arange(n))
    return np.asarray(c, float) + r * np.column_stack([np.cos(a), np.sin(a)])


def _tri(c, r, down):
    """Equilateral triangle of circum-radius r, pointing down (give way) or up (warning); always upright."""
    k = -1.0 if down else 1.0
    return np.asarray(c, float) + r * np.array([[0.0, k], [0.87, -0.5 * k], [-0.87, -0.5 * k]])


def _rect(c, w, h):
    c = np.asarray(c, float)
    return c + np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])


def _rrect(c, w, h, deg):
    a = math.radians(deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return np.asarray(c, float) + _rect((0, 0), w, h) @ rot.T


def draw_trajectory(cv: Canvas, xy, ticks=()):
    """Path of the ego trajectory (ego-metre points, first = vehicle): white halo and a violet core one car wide, a
    dot at every index in `ticks` (one per second) and an arrowhead at the far end. Drawn above roads and symbols,
    below the speed labels and the ego marker."""
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        return
    line = shapely.LineString(xy)
    cv.fill_geom(line.buffer(TRAJ_WIDTH_M / 2 + 0.8, cap_style="round"), (255, 255, 255))
    cv.fill_geom(line.buffer(TRAJ_WIDTH_M / 2, cap_style="round"), TRAJ_COL)
    for k in ticks:
        cv.fill_xy(_ngon(xy[k], 2.7, 16), (255, 255, 255))
        cv.fill_xy(_ngon(xy[k], 1.9, 16), TRAJ_COL)
    t = unit_vector(xy[-1] - xy[max(0, len(xy) - 6)])
    n = np.array([-t[1], t[0]])
    for L, W, col in ((5.2, 3.6, (255, 255, 255)), (4.2, 2.7, TRAJ_COL)):
        cv.fill_xy([xy[-1] + t * L, xy[-1] - t * 1.2 + n * W, xy[-1] - t * 1.2 - n * W], col)


def draw_symbol(cv: Canvas, cls: str, c):
    """Upright pictogram of a point feature at ego-metre point c (never rotated). One visual vocabulary for all
    countries: stop = red octagon with STOP, give way = inverted red-bordered triangle, signals = three-lamp traffic
    light, bus stop = yellow disc with H, level crossing = red St Andrew's cross, mini roundabout = blue disc with
    arrows, calming = speed-bump triangle."""
    R, o, w = SIGN_R, COL["outline"], (255, 255, 255)
    if cls == "stop":
        Rs = R * 1.3      # a bit larger than the round signs so the octagon and STOP survive downsampling
        cv.fill_xy(_ngon(c, Rs * 1.08, 8, 22.5), o)
        cv.fill_xy(_ngon(c, Rs, 8, 22.5), w)
        cv.fill_xy(_ngon(c, Rs * 0.88, 8, 22.5), COL["stop"])
        cv.text(c, "STOP", Rs * 0.34, w)
    elif cls == "give_way":
        cv.fill_xy(_tri(c, R * 1.25, True), o)
        cv.fill_xy(_tri(c, R * 1.17, True), COL["sign_speed_ring"])
        cv.fill_xy(_tri(c, R * 0.68, True), w)
    elif cls == "signals":
        cv.fill_xy(_rect(c, R * 0.95, R * 2.5), o)
        for k, col in enumerate(((220, 30, 30), (250, 190, 0), (0, 170, 60))):
            cv.fill_xy(_ngon(np.asarray(c) + [0, (1 - k) * R * 0.78], R * 0.3, 14), col)
    elif cls == "bus_stop":
        cv.fill_xy(_ngon(c, R * 0.8, 20), o)
        cv.fill_xy(_ngon(c, R * 0.72, 20), COL["bus_stop"])
        cv.text(c, "H", R * 0.55, o)
    elif cls == "level_crossing":    # St Andrew's cross
        cv.fill_xy(_rect(c, R * 1.7, R * 1.7), o)
        cv.fill_xy(_rect(c, R * 1.55, R * 1.55), w)
        for ang in (45, -45):
            cv.fill_xy(_rrect(c, R * 1.7, R * 0.36, ang), COL["sign_speed_ring"])
    elif cls == "mini_roundabout":   # blue disc with three chasing arrows
        blue = (0, 90, 170)
        cv.fill_xy(_ngon(c, R * 0.9, 24), o)
        cv.fill_xy(_ngon(c, R * 0.82, 24), blue)
        for ang in (90, 210, 330):
            a_ = math.radians(ang)
            pos = np.asarray(c) + 0.5 * R * np.array([math.cos(a_), math.sin(a_)])
            t_ = np.array([-math.sin(a_), math.cos(a_)])
            n_ = np.array([math.cos(a_), math.sin(a_)])
            cv.fill_xy([pos + t_ * R * 0.42, pos - t_ * R * 0.2 + n_ * R * 0.3, pos - t_ * R * 0.2 - n_ * R * 0.3], w)
    elif cls == "calming":           # speed-bump warning: triangle with a black hump
        cv.fill_xy(_tri(c, R * 1.3, False), o)
        cv.fill_xy(_tri(c, R * 1.22, False), COL["sign_speed_ring"])
        cv.fill_xy(_tri(c, R * 0.72, False), w)
        th = np.radians(np.linspace(0, 180, 12))
        hump = np.asarray(c, float) + np.column_stack([R * 0.5 * np.cos(th), R * 0.42 * np.sin(th) - R * 0.32])
        cv.fill_xy(hump, o)


def draw_ego_marker(cv: Canvas, scale: float = 1.0, origin=(0.0, 0.0)):
    """Heading chevron at `origin`, pointing up: outline, white ring and violet core; about 26 m long at scale 1."""
    h = np.array([0.0, 1.0])
    n = np.array([-h[1], h[0]])
    o = np.asarray(origin, float)
    for L, W, col in ((13.0, 8.4, COL["outline"]), (11.6, 7.2, COL["ego_ring"]), (9.8, 5.6, COL["ego"])):
        L, W = L * scale, W * scale
        cv.fill_xy([o + h * L, o - h * L * 0.7 + n * W, o - h * L * 0.25, o - h * L * 0.7 - n * W], col)


# --------------------------------------------------------------------------------------
# Lane markings
# --------------------------------------------------------------------------------------
def lane_marks(r: dict) -> list[tuple[float, bool]]:
    """Markings to draw inside one road: [(lateral offset from the centre line in m, solid?)]. Only what such roads
    normally have: dashed lane dividers on multi-lane roads, a solid centre line on two-way roads of trunk, primary or
    secondary class (or where OSM says lane_markings=yes). Unmarked streets stay unmarked."""
    cls, nl, w = r["cls"], r.get("nl", 0), r["w"]
    if cls in NON_VEHICLE or cls in ("service", "living_street") or nl < 2 or w / nl < 2.6:
        return []
    lm = r["_x"].get("lane_markings")
    if lm == "no":
        return []
    marked = lm == "yes" or cls in MARKED_CLASSES
    lw = w / nl
    offs = [-w / 2 + k * lw for k in range(1, nl)]
    if r["oneway"]:
        return [(o, False) for o in offs] if marked else []
    out = []
    for o in offs:
        if abs(o) < 1e-6:                                        # even count, two-way: the direction separator
            if cls in CENTRE_LINE_CLASSES or lm == "yes" or (nl >= 4 and r["lsrc"] == "map"):
                out.append((0.0, True))
        elif marked and nl >= 3:
            out.append((o, False))
    return out


def draw_lane_marks(cv: Canvas, r: dict, fill, half: float):
    """Draw the lane markings of road `r` in a darker shade of its fill colour (crop half extent `half`)."""
    marks = lane_marks(r)
    if not marks:
        return
    box = shapely.box(-half - 30, -half - 30, half + 30, half + 30)
    col = tuple(int(v * 0.62) for v in fill)                     # darker than the road fill: visible on every colour
    for part in shapely.get_parts(r["g"].intersection(box)):
        if part.geom_type != "LineString" or part.length < 6:
            continue
        for off, solid in marks:
            try:
                oc = part.offset_curve(off) if off else part
            except Exception:
                continue
            for seg in shapely.get_parts(oc):
                if seg.geom_type != "LineString" or seg.length < 1:
                    continue
                if solid:
                    cv.fill_geom(seg.buffer(0.3, cap_style="flat"), col)
                else:
                    for s0 in np.arange(2.0, seg.length - 1.0, 9.0):
                        cv.fill_geom(substring(seg, s0, min(s0 + 3.0, seg.length)).buffer(0.28, cap_style="flat"), col)
