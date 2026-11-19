"""Which pre-downloaded OSM region extracts to use for the GPS fusion of a recording.

Recordings are sometimes filed under the wrong country or state folder, so the region is chosen by where the GPS
fixes are (distance to the centroids in country_regions.py and us_regions.py), falling back to the region of the
folder. Used by natix_reality/ego/batch.py.
"""
import csv
import math
from pathlib import Path

from natix_reality.osm import country_regions, us_regions

# Recordings filed under the wrong country (e.g. an "Austria" recording near the Croatian or Bosnian border whose
# crop finds no roads in the Austrian extract): folder region -> ordered fallback regions to try.
FALLBACK_REGIONS = {
    "Austria": ["Croatia", "Bosnia and Herzegovina"],
}


def folder_region(rel_path):
    """The region key of the folder a recording is filed under: the country, or "United States_<State>"."""
    country = rel_path.parts[0]
    return f"{country}_{rel_path.parts[1]}" if country == "United States" else country


def region_pbf_path(rel_path, osm_extracts_dir, region_name=None):
    """Path of the region extract of a recording (rel_path: its video path relative to the dataset root).

    None if osm_extracts_dir is unset or the extract does not exist there (GPS fusion is then skipped for the
    recording). region_name overrides the region resolved from rel_path, to look up a fallback region.
    """
    if not osm_extracts_dir:
        return None
    region_name = region_name or folder_region(rel_path)
    candidate = Path(osm_extracts_dir) / f"{region_name}.osm.pbf"
    return candidate if candidate.exists() else None


def fallback_region_pbf_paths(rel_path, osm_extracts_dir):
    """The configured fallback extracts (see FALLBACK_REGIONS) of a recording that exist on disk, in order."""
    fallback_regions = FALLBACK_REGIONS.get(folder_region(rel_path), [])
    paths = (region_pbf_path(rel_path, osm_extracts_dir, region_name=r) for r in fallback_regions)
    return [p for p in paths if p is not None]


def read_latlon_centroid(csv_path):
    """Mean (lat, lon) of the real (non-'na') GPS fixes of a FRONT_*.csv, or None if missing, unreadable or empty.

    A minimal single-pass scan, as it runs for every recording when the batch is set up; load_gps_fixes does
    more than needed here.
    """
    try:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            lats, lons = [], []
            for row in reader:
                if row.get("GPS_latitude_deg", "na") == "na":
                    continue
                lats.append(float(row["GPS_latitude_deg"]))
                lons.append(float(row["GPS_longitude_deg"]))
    except (OSError, KeyError, ValueError):
        return None
    if not lats:
        return None
    return sum(lats) / len(lats), sum(lons) / len(lons)


def all_region_candidates(video_path, osm_extracts_dir):
    """Region extracts ranked by distance from the recording's GPS centroid, US states and countries together.

    One merged ranking handles recordings mislabeled across the US/country boundary too (e.g. a "United States"
    recording in Puerto Rico, which is keyed like a country). Only regions with a downloaded extract count.

    Returns (primary_path, fallback_paths); (None, []) if the GPS centroid cannot be determined.
    """
    centroid = read_latlon_centroid(video_path.with_suffix(".csv"))
    if centroid is None:
        return None, []
    lat, lon = centroid
    coslat = math.cos(math.radians(lat))

    def dist2(clat, clon):
        dlat, dlon = lat - clat, (lon - clon) * coslat
        return dlat * dlat + dlon * dlon

    entries = [(dist2(clat, clon), f"United States_{state}.osm.pbf")
               for state, (clat, clon) in us_regions.US_STATE_CENTROIDS.items()]
    entries += [(dist2(clat, clon), f"{country}.osm.pbf")
                for country, (clat, clon) in country_regions.COUNTRY_CENTROIDS.items()]
    entries.sort(key=lambda e: e[0])

    candidates = []
    for _, name in entries:
        p = Path(osm_extracts_dir) / name
        if p.exists():
            candidates.append(p)
    if not candidates:
        return None, []
    return candidates[0], candidates[1:]


def region_candidates(rel_path, video_path, osm_extracts_dir):
    """Region extracts for a recording: (primary_path_or_None, fallback_paths).

    Chosen by GPS position; without a usable GPS centroid, the folder-labeled region and its configured
    fallbacks.
    """
    if not osm_extracts_dir:
        return None, []
    primary, fallback = all_region_candidates(video_path, osm_extracts_dir)
    if primary is not None:
        return primary, fallback
    # no usable GPS centroid: use the region of the folder
    return region_pbf_path(rel_path, osm_extracts_dir), fallback_region_pbf_paths(rel_path, osm_extracts_dir)
