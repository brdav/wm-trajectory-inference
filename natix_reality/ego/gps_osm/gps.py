"""Loading GPS fixes from a recording's FRONT_*.csv sensor log and projecting them to a local UTM frame."""
import csv
from datetime import datetime

import numpy as np
from pyproj import CRS, Transformer


def utm_crs_for(lon, lat):
    """The WGS84 UTM CRS of the zone containing (lon, lat)."""
    zone = int((lon + 180) / 6) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def load_gps_fixes(csv_path):
    """Parse a FRONT_*.csv sensor log into its real (non-'na') GPS fixes, projected to local UTM.

    Elapsed time is measured from the video's first frame. It is derived from each row's native
    `frame_number` and the native fps, not from the log's first timestamp, because logging does not
    necessarily start at the first video frame. The native fps is the slope of a linear fit of
    `frame_number` against wall-clock time over the whole log, which is robust to a late log start and to
    logging at a lower or irregular rate than the camera.

    Returns a dict with:
        elapsed_s: (N,) seconds since the video's first frame
        easting, northing: (N,) local UTM meters
        accuracy_m: (N,) reported horizontal accuracy (10 m where missing)
        utm_crs: the pyproj CRS used
    """
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows in {csv_path}")

    if "frame_number" not in rows[0]:
        raise ValueError(f"No frame_number column in {csv_path}")

    t0 = datetime.fromisoformat(rows[0]["timestamp"])
    wall_s = np.array([(datetime.fromisoformat(r["timestamp"]) - t0).total_seconds() for r in rows])
    frame_number = np.array([int(r["frame_number"]) for r in rows], dtype=float)
    if len(np.unique(wall_s)) < 2:
        # the line fit needs >= 2 distinct timestamps; fewer would fail inside numpy with an opaque error
        raise ValueError(
            f"Only {len(rows)} sensor log row(s) ({len(np.unique(wall_s))} distinct "
            f"timestamp(s)) in {csv_path} -- need >= 2 distinct timestamps to estimate "
            "native fps."
        )
    # slope of frame_number vs. wall_s = native camera fps; the intercept (the log's start offset) is unused
    native_fps, _ = np.polyfit(wall_s, frame_number, deg=1)

    elapsed, lats, lons, accs = [], [], [], []
    for row in rows:
        if row["GPS_latitude_deg"] == "na":
            continue
        t_s = (int(row["frame_number"]) - 1) / native_fps
        elapsed.append(t_s)
        lats.append(float(row["GPS_latitude_deg"]))
        lons.append(float(row["GPS_longitude_deg"]))
        accs.append(float(row["horizontal_accuracy_m"]) if row["horizontal_accuracy_m"] != "na" else 10.0)

    if not elapsed:
        raise ValueError(f"No real GPS fixes (all 'na') in {csv_path}")

    lats, lons = np.array(lats), np.array(lons)
    utm_crs = utm_crs_for(float(lons.mean()), float(lats.mean()))
    to_utm = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    easting, northing = to_utm.transform(lons, lats)

    return dict(
        elapsed_s=np.asarray(elapsed, dtype=float),
        easting=np.asarray(easting, dtype=float),
        northing=np.asarray(northing, dtype=float),
        accuracy_m=np.asarray(accs, dtype=float),
        utm_crs=utm_crs,
    )
