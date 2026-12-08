#!/bin/bash
#SBATCH --job-name=road_topology_places
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --output=logs/%x_%j.log
#
# The two lookups of the road-topology descriptions (natix_reality/road_topology/places.py): cities, towns and villages,
# and the ids of the roundabout ways, from every region extract. Written to $OSM_DATA, where the map-image step picks them up.
#
#   sbatch slurm/road_topology_places.sbatch
#   REGIONS="Japan,United Kingdom" sbatch slurm/road_topology_places.sbatch     # only these
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
source "$REPO_DIR/slurm/paths.sh"
EXTRA=()
[ -n "${REGIONS:-}" ] && { IFS=, read -ra RL <<< "$REGIONS"; EXTRA+=(--regions "${RL[@]}"); }
srun --environment="$EDF_ENV" python3 -u -m natix_reality.road_topology.places \
     --workers "${SLURM_CPUS_PER_TASK:-8}" "${EXTRA[@]}"
