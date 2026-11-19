"""On-disk layout of the prepared map data (written by `prepare.py`, read by the renderer).

The world is cut into grid cells of CELL_DEG degrees (about 5 km). Each region (a country, or a US state) is stored as
one parquet file per tile of TILE_CELLS x TILE_CELLS cells, `<root>/<region>/tile_<tx>_<ty>.parquet`, with one row group
per cell, so that a reader fetches a cell by pushing a `cell == ...` filter down to the row-group statistics.
"""
import math
import time
from pathlib import Path

CELL_DEG = 0.05          # grid cell size in degrees (about 5 km)
TILE_CELLS = 10          # a tile is TILE_CELLS x TILE_CELLS cells (0.5 degrees): one parquet file


def region_dir(key: str) -> str:
    """Region key ('Japan', 'United States/Nevada') -> directory name under the data root."""
    return key.replace("/", "_")


def cell_of(lon: float, lat: float) -> tuple[int, int]:
    """Grid cell (ix, iy) containing a position."""
    return int(math.floor((lon + 180) / CELL_DEG)), int(math.floor((lat + 90) / CELL_DEG))


def tile_of_cell(ix: int, iy: int) -> tuple[int, int]:
    """Tile (tx, ty) containing a cell."""
    return ix // TILE_CELLS, iy // TILE_CELLS


def read_cell(root: Path, region: str, cell: str, tries: int = 6):
    """Rows of one cell ('<ix>_<iy>') of a region as a pyarrow table, or None if the cell has no features.

    Tile files are large; under many parallel readers the shared file system occasionally returns a truncated file
    footer for a file that is fine, so a failed read is retried."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ix, iy = (int(v) for v in cell.split("_"))
    tile_file = Path(root) / region / ("tile_%d_%d.parquet" % tile_of_cell(ix, iy))
    if not tile_file.exists():
        return None
    for k in range(tries):
        try:
            table = pq.read_table(str(tile_file), filters=[("cell", "=", cell)])
            break
        except (pa.ArrowInvalid, OSError):
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
    return table if table.num_rows else None
