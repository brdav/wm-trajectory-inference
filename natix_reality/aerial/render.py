"""Render the aerial crop of a segment from the tile cache written by fetch.py.

The crop has exactly the pixel grid of the map image (natix_reality.map_images): a 768 px square, 0.5 m per pixel
(384 x 384 m) in the azimuthal-equidistant frame centred on the vehicle, heading up. Pixels are sampled from the cached
orthophoto tiles of the region's sources; a tile comes from the first source (in priority order) that has it.

render() returns the crop together with the fraction of pixels without imagery, which are black, and the names of the
sources that contributed pixels (for the attribution, see sources.ATTRIBUTION).
"""
import math
from functools import lru_cache

import cv2
import numpy as np
from pyproj import Transformer

from natix_reality.aerial.sources import ZOOM
from natix_reality.aerial.tiles import TILE_PX, TileCache, tile_xy
from natix_reality.config import AERIAL_IMAGES

CROP_PX = 768                  # side of the crop in pixels
GRID = 49                      # the pixel -> tile mapping is smooth: evaluated on a GRID x GRID grid, interpolated


class AerialRenderer:
    """Renders crops from the tile caches of the given sources (the region's sources in priority order)."""

    def __init__(self, cache: str, sources: list[str], res: float = AERIAL_IMAGES.resolution_m_per_px):
        self.sources = list(sources)
        self.tcs = [TileCache(cache, s, ZOOM) for s in self.sources]
        self.res = res

    @lru_cache(maxsize=384)                 # consecutive segments of a recording share most tiles
    def _tile(self, x, y):
        """(decoded BGR tile, index of the source it came from) or (None, -1)."""
        for k, tc in enumerate(self.tcs):
            b = tc.get(x, y)
            im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) if b else None
            if im is not None and im.shape[:2] == (TILE_PX, TILE_PX):
                return im, k
        return None, -1

    def render(self, lat: float, lon: float, heading_deg: float):
        """Crop centred on lat/lon, heading up -> (RGB uint8 (768, 768, 3), uncovered fraction, sources used)."""
        px, g = CROP_PX, GRID
        th = math.radians(heading_deg)
        # output pixel centres on a coarse grid, in the heading-up frame (x right, y up) [m], rotated into east/north
        # (the inverse of the local frame of the map renderer)
        u = np.linspace(0.5, px - 0.5, g)
        x, y = np.meshgrid((u - px / 2) * self.res, (px / 2 - u) * self.res)
        e, n = x * math.cos(th) + y * math.sin(th), -x * math.sin(th) + y * math.cos(th)
        aeqd = Transformer.from_crs(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs",
                                    "EPSG:4326", always_xy=True)
        lo, la = aeqd.transform(e, n)
        tx, ty = tile_xy(lo, la, ZOOM)
        x0, x1, y0, y1 = int(tx.min()), int(tx.max()), int(ty.min()), int(ty.max())
        mos = np.zeros(((y1 - y0 + 1) * TILE_PX, (x1 - x0 + 1) * TILE_PX, 3), np.uint8)
        src = np.zeros(mos.shape[:2], np.uint8)                       # 0 = no imagery, k + 1 = tile from source k
        for j in range(y0, y1 + 1):
            for i in range(x0, x1 + 1):
                im, k = self._tile(i, j)
                if im is not None:
                    sl = (slice((j - y0) * TILE_PX, (j - y0 + 1) * TILE_PX),
                          slice((i - x0) * TILE_PX, (i - x0 + 1) * TILE_PX))
                    mos[sl], src[sl] = im, k + 1
        mx = cv2.resize(((tx - x0) * TILE_PX).astype(np.float32), (px, px), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize(((ty - y0) * TILE_PX).astype(np.float32), (px, px), interpolation=cv2.INTER_LINEAR)
        out = cv2.remap(mos, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        used = cv2.remap(src, mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        missing = float((used == 0).mean())
        out[used == 0] = 0                                            # no imagery: black
        names = [self.sources[k - 1] for k in np.unique(used) if k > 0]
        return out[:, :, ::-1], missing, names          # tiles are BGR in cv2; return RGB
