"""Legend sheet of everything the map images show.

It is drawn with the palette and the drawing functions of the map images themselves, so it cannot drift from them, and
enlarged 5x (0.1 m/px instead of 0.5 m/px).
"""
import numpy as np
import shapely

from natix_reality.map_images.drawing import Canvas, draw_ego_marker, draw_symbol, draw_trajectory
from natix_reality.map_images.style import BG, COL, ROADS


class _Legend:
    """Legend sheet: three columns of labelled swatches."""
    PX = 2560
    COLS = [-122.0, -52.0, 18.0]      # left edge (m) of the 3 columns (70 m apart)
    TOP = 122.0

    def __init__(self, res):
        self.res = res
        self.cv = Canvas(self.PX, res, 2, BG)
        self.ink = COL["outline"]
        self.cursor = [self.TOP] * 3

    @staticmethod
    def P(x, y):
        return np.array([x, y], float)

    def head(self, ci, title):
        cv, cols, cursor = self.cv, self.COLS, self.cursor
        cursor[ci] -= 2.0
        cv.text(self.P(cols[ci], cursor[ci]), title, 3.4, self.ink, anchor="l")
        cv.fill_geom(shapely.box(cols[ci], cursor[ci] - 3.4, cols[ci] + 62, cursor[ci] - 3.0), (150, 150, 150))
        cursor[ci] -= 8.0

    def row(self, ci, label, drawer, pitch=9.0, sw=12.0):
        y = self.cursor[ci]
        drawer(self.COLS[ci], y, sw)
        self.cv.text(self.P(self.COLS[ci] + sw + 3.0, y), label, 2.4, self.ink, anchor="l")
        self.cursor[ci] -= pitch

    def note(self, ci, lines, size=1.8, colour=(90, 90, 90), dy=0.0):
        for ln in lines:
            self.cv.text(self.P(self.COLS[ci], self.cursor[ci] + dy), ln, size, colour, anchor="l")
            self.cursor[ci] -= 3.6

    # drawers: functions (x, y, swatch_width) that draw one swatch
    def road_drawer(self, cls, tunnel=False):
        cv = self.cv
        w = min(ROADS[cls][1], 7.0)
        col = np.array(ROADS[cls][2], float)
        if tunnel:
            col = 0.5 * col + 0.5 * np.array(BG)

        def d(x, y, sw):
            ln = shapely.LineString([(x, y), (x + sw, y)])
            cv.fill_geom(ln.buffer(w / 2 + 0.45, cap_style="flat"), COL["casing"])
            cv.fill_geom(ln.buffer(w / 2, cap_style="flat"), col)
        return d

    def area_drawer(self, col, outline=None):
        cv = self.cv

        def d(x, y, sw):
            b = shapely.box(x, y - 2.8, x + sw, y + 2.8)
            if outline:
                cv.fill_geom(b.buffer(0.4), outline)
            cv.fill_geom(b, col)
        return d

    def stripes_drawer(self, col):
        cv = self.cv

        def d(x, y, sw):
            for k in range(4):
                cv.fill_geom(shapely.box(x + 1.0 + 3.0 * k, y - 3.0, x + 2.6 + 3.0 * k, y + 3.0), col)
        return d

    def roads(self):
        """Column 0: road classes."""
        self.head(0, "ROADS (fill colour = class)")
        for lab, cls in [("Motorway", "motorway"), ("Motorway ramp", "motorway_link"), ("Trunk road", "trunk"),
                         ("Primary road", "primary"), ("Secondary road", "secondary"), ("Tertiary road", "tertiary"),
                         ("Residential / unclassified", "residential"), ("Living street", "living_street"),
                         ("Service road", "service"), ("Pedestrian street", "pedestrian"), ("Track", "track"),
                         ("Cycleway", "cycleway"), ("Footway", "footway"), ("Path", "path"), ("Steps", "steps"),
                         ("Bridleway", "bridleway")]:
            self.row(0, lab, self.road_drawer(cls))
        self.row(0, "Tunnel (class colour, faded)", self.road_drawer("primary", tunnel=True))
        self.cursor[0] -= 1.0
        self.note(0, ("Width: tagged width, else lanes x 3 m,", "else the class default. A dark grey",
                      "outline (casing) separates roads."))

    def areas_and_markings(self):
        """Column 1: areas, rail, road markings and labels."""
        cv, P = self.cv, self.P
        self.head(1, "AREAS AND LINES")
        for lab, col, ol in [("Background / unmapped", BG, (170, 170, 170)),
                             ("Park, forest, grass", COL["green"], None),
                             ("Water", COL["water"], None), ("Parking area", COL["parking"], None),
                             ("Pedestrian area", COL["pedestrian"], None), ("Traffic island", COL["island"], None),
                             ("Building", COL["building"], None)]:
            self.row(1, lab, self.area_drawer(col, ol))

        def rail(x, y, sw):
            cv.fill_geom(shapely.LineString([(x, y), (x + sw, y)]).buffer(0.8, cap_style="flat"), COL["rail"])
        self.row(1, "Railway / tram line", rail)
        self.cursor[1] -= 2.0
        self.head(1, "ROAD MARKINGS AND LABELS")

        def oneway(x, y, sw):
            for k in range(3):
                q = P(x + 2.5 + 4.0 * k, y)
                cv.fill_xy([q + P(2.6, 0), q + P(-1.8, 1.3), q + P(-1.8, -1.3)], COL["arrow"])
        self.row(1, "One-way arrow", oneway)

        def dashed(x, y, sw):
            cv.fill_geom(shapely.box(x, y - 3.4, x + sw, y + 3.4), ROADS["secondary"][2])
            for k in range(2):
                col = tuple(int(v * 0.62) for v in ROADS["secondary"][2])
                cv.fill_geom(shapely.box(x + 1.0 + 6.0 * k, y - 0.28, x + 4.0 + 6.0 * k, y + 0.28), col)
        self.row(1, "Lane divider (dashed)", dashed)

        def centre(x, y, sw):
            cv.fill_geom(shapely.box(x, y - 3.4, x + sw, y + 3.4), ROADS["secondary"][2])
            cv.fill_geom(shapely.box(x, y - 0.3, x + sw, y + 0.3), tuple(int(v * 0.62) for v in ROADS["secondary"][2]))
        self.row(1, "Centre line, two-way road", centre)
        self.row(1, "Speed limit, km/h (on road)",
                 lambda x, y, sw: cv.text(P(x + sw / 2, y), "50", 3.4, COL["speed_map"], halo=True))
        self.row(1, "Crossing, with traffic signals", self.stripes_drawer(COL["cross_signals"]))
        self.row(1, "Crossing, marked / zebra", self.stripes_drawer(COL["cross_marked"]))
        self.row(1, "Crossing, other / unmarked", self.stripes_drawer(COL["cross_other"]))
        self.cursor[1] -= 1.0
        self.note(1, ("No number on a road = limit not", "mapped (nor copied from a touching",
                      "road of the same class)."))

    def symbols_and_ego(self):
        """Column 2: point symbols, the ego marker and path, notes."""
        cv, P, cols, cursor = self.cv, self.P, self.COLS, self.cursor
        self.head(2, "SYMBOLS (always upright)")
        cursor[2] -= 6.0
        for lab, cls in [("Stop sign", "stop"), ("Give way", "give_way"), ("Traffic signals", "signals"),
                         ("Bus stop", "bus_stop"), ("Level / tram crossing", "level_crossing"),
                         ("Mini roundabout", "mini_roundabout"), ("Speed bump, hump, table", "calming")]:
            self.row(2, lab, lambda x, y, sw, c=cls: draw_symbol(cv, c, P(x + sw / 2, y)), pitch=18.0, sw=16.0)
        cursor[2] -= 1.0
        self.head(2, "EGO VEHICLE")
        cursor[2] -= 5.0

        def chevron(x, y, sw):
            draw_ego_marker(cv, 0.5, P(x + sw / 2, y))
        self.row(2, "Ego position and heading", chevron, pitch=12.0)
        y0 = cursor[2] - 2.0
        t = np.linspace(0, 1, 51)
        path = np.column_stack([cols[2] + 3.0 + 36.0 * t, y0 - 10.0 * np.sin(t * np.pi * 0.9)])
        draw_trajectory(cv, path, ticks=(10, 20, 30, 40, 50))
        cv.text(P(cols[2], y0 - 15.0), "Ego path of the next 5 s (drawn above", 1.8, (90, 90, 90), anchor="l")
        cv.text(P(cols[2], y0 - 18.5), "roads and symbols): one dot per second,", 1.8, (90, 90, 90), anchor="l")
        cv.text(P(cols[2], y0 - 22.0), "arrow = where the car is after 5 s.", 1.8, (90, 90, 90), anchor="l")
        cursor[2] = y0 - 26.0
        self.head(2, "NOTES")
        self.note(2, ("Symbols and text here are 5x larger", "than in the images (0.5 m/px, 768 px).",
                      "Map orientation: heading up, ego at the", "image centre; right-hand traffic unless",
                      "the region is Ireland or Japan (left).", "Absence of a sign / limit / lane marking",
                      "can mean 'not mapped', not 'none'."), size=1.9, colour=(60, 60, 60), dy=2.0)

    def image(self):
        """RGB image, cropped to the content."""
        img = self.cv.result()
        low = min(self.cursor) - 6.0
        rows = int(min(self.PX, (self.TOP + 6.0 - low) / self.res))
        return img[: max(rows, 512)]


def draw_legend(res: float = 0.1):
    """Legend of everything the map images show, enlarged 5x against the 0.5 m/px of the maps (res 0.1 m/px).
    Returns an RGB uint8 image."""
    legend = _Legend(res)
    legend.roads()
    legend.areas_and_markings()
    legend.symbols_and_ego()
    return legend.image()
