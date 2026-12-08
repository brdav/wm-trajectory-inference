"""The work list of slurm/aerial_fetch.sbatch: one line "<name> <region>|<region>|..." per fetch.py process.

Spaces in region names are written as ~. Only regions with at least one source are listed; the US states are split over
--us-groups processes.

  python3 -m natix_reality.aerial.list_fetch_jobs --osm-data <map data dir> [--regions Switzerland Austria]
      [--us-groups 3]
"""
import argparse
import json
from pathlib import Path

from natix_reality.aerial.sources import sources_of
from natix_reality.paths import OSM_DATA


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--osm-data", default=OSM_DATA, help="dir with _regions.json (the region list of the OSM data)")
    ap.add_argument("--regions", nargs="*", help="only these (default: all)")
    ap.add_argument("--us-groups", type=int, default=3)
    a = ap.parse_args()
    # _regions.json keys are "United States/Nevada"; the map index (and sources.py) use "United States_Nevada"
    regs = a.regions or [k.replace("/", "_") for k in json.loads((Path(a.osm_data) / "_regions.json").read_text())]
    regs = [r for r in regs if sources_of(r)]
    us = [r for r in regs if r.startswith("United States_")]
    for r in regs:
        if r not in us:
            print(r.replace(" ", "_"), r.replace(" ", "~"))
    for i in range(a.us_groups):
        if us[i::a.us_groups]:
            print(f"US{i}", "|".join(r.replace(" ", "~") for r in us[i::a.us_groups]))


if __name__ == "__main__":
    main()
