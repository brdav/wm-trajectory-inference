#!/bin/bash
#SBATCH --job-name=osm_extracts
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --output=logs/%x_%j.log
#
# OSM extracts, the first step: downloads the OpenStreetMap extract of every country or US state of the dataset from
# Geofabrik and builds a spatial index of the roads of each (natix_reality/osm/download_extracts.py). The GPS and OSM
# step of ego_odometry and map_images_prepare read them. Needs internet access. Files that exist are skipped, so after
# an interruption submit the same command again; run it again for a new country after adding it to osm/geofabrik.py.
#
#   sbatch slurm/osm_extracts.sbatch
#   sbatch --export=ALL,EXTRA_ARGS=--dry_run slurm/osm_extracts.sbatch     # only report the sizes
#
# The extracts go to $OSM_EXTRACTS (see slurm/paths.sh), where the other steps look for them.
# The index builds need a few GB of memory each; --index_workers 4 fits the memory above.
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
source "$REPO_DIR/slurm/paths.sh"
EXTRA_ARGS="${EXTRA_ARGS:-}"
mkdir -p "$OSM_EXTRACTS"
srun --environment="$EDF_ENV" python3 -u -m natix_reality.osm.download_extracts \
    --workers 6 --index_workers 4 $EXTRA_ARGS
