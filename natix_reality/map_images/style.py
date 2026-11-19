"""Fixed geometry and palette of the map images.

The *map image* of a segment is a 384 x 384 m square centred on the vehicle and rotated so that the heading points up,
rendered at 0.5 m per pixel (768 x 768 px). The palette, the road table and the scale are the same for every country, so
images are comparable across regions.
"""
import math

from natix_reality.config import MAP_IMAGES

RES_M_PER_PX = MAP_IMAGES.resolution_m_per_px   # metres per output pixel
V_MAX_KMH = 120.0                               # the highest ego speed the crop has to cover
HORIZON_S = MAP_IMAGES.horizon_s                # how far ahead the vehicle has to be seen
SAFETY = 1.15                                   # margin for acceleration, localisation and heading error
STRIDE = 32                                     # the image side is rounded up to a multiple of this (VAE stride)
SUPERSAMPLE = 2                                 # drawn at 2x and downsampled: anti-aliasing for thin features


def crop_geometry(res: float = RES_M_PER_PX) -> tuple[int, float]:
    """(image side in px, half extent in m) of the crop: the vehicle's reach over the horizon at the highest speed, with
    a safety margin, as a square so that it also holds after rotating to heading-up."""
    reach = V_MAX_KMH / 3.6 * HORIZON_S * SAFETY
    px = int(math.ceil(2 * reach / res / STRIDE) * STRIDE)
    return px, px * res / 2.0


BG = (242, 239, 233)
COL = dict(
    green=(196, 224, 170), water=(140, 190, 235), parking=(222, 222, 236), pedestrian=(236, 214, 226),
    island=(200, 200, 190), building=(196, 189, 182), rail=(70, 70, 80), casing=(105, 105, 105),
    arrow=(60, 60, 60), ego=(150, 0, 255), ego_ring=(255, 255, 255), outline=(25, 25, 25),
    cross_signals=(0, 80, 220), cross_marked=(90, 160, 255), cross_other=(175, 205, 255),
    stop=(210, 0, 0), bus_stop=(255, 215, 0), sign_speed_ring=(215, 0, 0),
    speed_map=(20, 20, 20), speed_inferred=(20, 20, 20),   # the same black: mapped and inferred limits look alike
)

# road class: (draw priority, default two-way width [m], RGB fill)
ROADS = {
    "motorway": (90, 10.0, (214, 69, 65)), "motorway_link": (85, 5.0, (226, 100, 95)),
    "trunk": (80, 9.0, (232, 130, 60)), "trunk_link": (75, 5.0, (240, 160, 100)),
    "primary": (70, 8.0, (245, 175, 50)), "primary_link": (65, 5.0, (248, 200, 100)),
    "secondary": (60, 7.0, (247, 220, 90)), "secondary_link": (55, 4.5, (250, 232, 140)),
    "tertiary": (50, 6.5, (255, 250, 190)), "tertiary_link": (45, 4.5, (255, 252, 215)),
    "unclassified": (40, 5.5, (250, 250, 250)), "residential": (35, 5.5, (255, 255, 255)),
    "living_street": (30, 4.5, (225, 240, 255)), "service": (25, 3.5, (205, 205, 205)),
    "pedestrian": (20, 4.0, (232, 190, 215)), "track": (15, 3.0, (190, 160, 110)),
    "cycleway": (12, 2.0, (70, 110, 230)), "footway": (10, 1.6, (235, 140, 140)),
    "path": (9, 1.2, (200, 150, 110)), "steps": (8, 1.5, (210, 110, 110)),
    "bridleway": (7, 1.5, (170, 130, 90)),
}
NON_VEHICLE = {"pedestrian", "track", "cycleway", "footway", "path", "steps", "bridleway"}

# area classes in drawing order (later ones cover earlier ones)
AREA_PRIORITY = ["green", "water", "parking", "pedestrian", "island", "roadarea", "building"]
# point features with a symbol, in drawing order (later ones cover earlier ones)
SYMBOL_ORDER = ["crossing", "bus_stop", "level_crossing", "mini_roundabout", "calming", "give_way", "stop", "signals"]
