"""Sources whose rasters are not on the web-mercator tile grid.

A WMS asked in its native coordinate system (`crs` of a "wms" source) and an ArcGIS tile cache with its own grid
(kind "arcgis") deliver images in, say, UTM or LKS-92. These are resampled bilinearly onto the 256 px web-mercator tile
that the cache stores: every output pixel centre is transformed to the native system and looked up in the image.
`fetch(url)` is the caller's download function; it returns jpeg/png bytes, or None if the service has no imagery there.
"""
import math

import cv2
import numpy as np

from natix_reality.aerial.sources import access_key
from natix_reality.aerial.tiles import TILE_PX, WORLD_M

MAX_REQUEST_PX = 1024


def _transformer(crs_from, crs_to):
    from pyproj import Transformer
    return Transformer.from_crs(crs_from, crs_to, always_xy=True)


def tile_bounds(z, x, y):
    """(west, south, east, north) of web-mercator tile (x, y) at zoom z, in metres."""
    side = WORLD_M / 2 ** z
    west, north = -WORLD_M / 2 + x * side, WORLD_M / 2 - y * side
    return west, north - side, west + side, north


def native_bounds(crs, z, x, y, points=9):
    """Bounding box (minx, miny, maxx, maxy) of the tile in `crs`, from `points` x `points` points of the tile."""
    west, south, east, north = tile_bounds(z, x, y)
    gx, gy = np.meshgrid(np.linspace(west, east, points), np.linspace(south, north, points))
    nx, ny = _transformer("EPSG:3857", crs).transform(gx.ravel(), gy.ravel())
    return float(np.min(nx)), float(np.min(ny)), float(np.max(nx)), float(np.max(ny))


def resample_to_tile(image, origin, pixel_size, crs, z, x, y):
    """The 256 px tile (x, y) at zoom z from `image`, a north-up raster in `crs`.

    origin: (x, y) of the top-left corner of the image; pixel_size: (width, height) of a pixel in `crs` units.
    Returns a BGR image; pixels outside the image are black."""
    west, south, east, north = tile_bounds(z, x, y)
    step = (east - west) / TILE_PX
    xs = west + (np.arange(TILE_PX) + 0.5) * step
    ys = north - (np.arange(TILE_PX) + 0.5) * step
    gx, gy = np.meshgrid(xs, ys)
    nx, ny = _transformer("EPSG:3857", crs).transform(gx, gy)
    map_x = ((nx - origin[0]) / pixel_size[0] - 0.5).astype(np.float32)
    map_y = ((origin[1] - ny) / pixel_size[1] - 0.5).astype(np.float32)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _encode(tile, empty_limit=0.5):
    """Jpeg bytes of a resampled tile, or None if more than `empty_limit` of it is empty (black)."""
    if (~tile.any(axis=2)).mean() > empty_limit:
        return None
    return cv2.imencode(".jpg", tile, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def wms_tile(cfg, z, x, y, fetch):
    """Tile of a "wms" source asked in its native `crs`: one GetMap of the tile's bounding box in that system."""
    minx, miny, maxx, maxy = native_bounds(cfg["crs"], z, x, y)
    step = min(maxx - minx, maxy - miny) / TILE_PX                 # about the resolution of the tile
    width = min(MAX_REQUEST_PX, math.ceil((maxx - minx) / step))
    height = min(MAX_REQUEST_PX, math.ceil((maxy - miny) / step))
    data = fetch(cfg["url"].format(bbox=f"{minx},{miny},{maxx},{maxy}", width=width, height=height,
                                   authkey=access_key(cfg)))
    if data is None:
        return None
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    tile = resample_to_tile(image, (minx, maxy), ((maxx - minx) / image.shape[1], (maxy - miny) / image.shape[0]),
                            cfg["crs"], z, x, y)
    return _encode(tile)


def arcgis_tile(cfg, z, x, y, fetch):
    """Tile from an ArcGIS tile cache: the cache tiles that cover it are put together and resampled."""
    px, res = cfg["tile_px"], cfg["resolution"]
    ground = px * res                                              # side of a cache tile in `crs` units
    ox, oy = cfg["origin"]
    minx, miny, maxx, maxy = native_bounds(cfg["crs"], z, x, y)
    cols = range(math.floor((minx - ox) / ground), math.floor((maxx - ox) / ground) + 1)
    rows = range(math.floor((oy - maxy) / ground), math.floor((oy - miny) / ground) + 1)
    mosaic = np.zeros((len(rows) * px, len(cols) * px, 3), np.uint8)
    found = False
    for i, row in enumerate(rows):
        for j, col in enumerate(cols):
            data = fetch(cfg["url"].format(level=cfg["level"], row=row, col=col))
            if data is not None:
                part = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                mosaic[i * px:i * px + part.shape[0], j * px:j * px + part.shape[1]] = part
                found = True
    if not found:
        return None
    tile = resample_to_tile(mosaic, (ox + cols[0] * ground, oy - rows[0] * ground), (res, res), cfg["crs"], z, x, y)
    return _encode(tile)
