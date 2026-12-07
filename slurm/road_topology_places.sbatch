#!/bin/bash
#SBATCH --job-name=road_topology_places
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/logs/%x_%j.log
#
# The two lookups of the road-topology descriptions (natix_reality/road_topology/places.py): cities, towns and villages,
# and the ids of the roundabout ways, from every region extract. Written to $OSM_DATA, where the map-image step picks them up.
#
#   sbatch slurm/road_topology_places.sbatch
#   EXTRACTS=<dir> OSM_DATA=<dir> REGIONS="Japan,United Kingdom" sbatch --output=<log> slurm/road_topology_places.sbatch
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
EXTRACTS="${EXTRACTS:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/trajectories/_osm_extracts}"
OSM_DATA="${OSM_DATA:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/data}"
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"
EXTRA=()
[ -n "${REGIONS:-}" ] && { IFS=, read -ra RL <<< "$REGIONS"; EXTRA+=(--regions "${RL[@]}"); }
srun --environment="$EDF_ENV" python3 -u -m natix_reality.road_topology.places --extracts "$EXTRACTS" --out-dir "$OSM_DATA" \
     --workers "${SLURM_CPUS_PER_TASK:-8}" "${EXTRA[@]}"
