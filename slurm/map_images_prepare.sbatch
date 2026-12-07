#!/bin/bash
#SBATCH --job-name=map_images_prepare
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/logs/%x_%j.log
#
# Map images, step 1 of 2: prepares every OSM region extract of the dataset (PBF -> tile parquet files) and writes
# the region boundaries that map a GPS position to its extract. One CPU process per region, several at a time, the
# biggest regions first. A region whose directory already has _info.json is skipped, so the job can be rerun.
#
#   sbatch slurm/map_images_prepare.sbatch                          # all regions
#   REGIONS="Switzerland,Japan,United States_Nevada" sbatch slurm/map_images_prepare.sbatch   # names = extract file stems
#   DRY_RUN=1 bash slurm/map_images_prepare.sbatch                  # print what would run
#
# A region needs up to about 19 GB of memory; PARALLEL x MEM_PER_REGION must stay below the node memory (450 GB).
# SRUN_EXTRA="--overlap" runs the script inside an existing allocation (testing).
# Output ($OSM_DATA):  <region>/tile_<tx>_<ty>.parquet, <region>/_info.json   (region "United States/Nevada" is
# stored as United States_Nevada), and _regions.json.
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
EXTRACTS="${EXTRACTS:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/trajectories/_osm_extracts}"
OSM_DATA="${OSM_DATA:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/data}"
PARALLEL="${PARALLEL:-10}"
MEM_PER_REGION="${MEM_PER_REGION:-40G}"      # required: a step without --mem reserves the whole node and steps run one at a time
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"
RUN="srun ${SRUN_EXTRA:-} --environment=$EDF_ENV"                      # a string: arrays cannot be exported to the xargs shell
[ -n "${DRY_RUN:-}" ] && RUN="echo srun ${SRUN_EXTRA:-} --environment=$EDF_ENV"
[ -z "${DRY_RUN:-}" ] && mkdir -p "$OSM_DATA"

# regions: file stems of the extracts ("United States_Nevada.osm.pbf" -> key "United States/Nevada"), biggest file first
if [ -n "${REGIONS:-}" ]; then
  LIST=$(echo "$REGIONS" | tr ',' '\n')
else
  LIST=$(ls -S "$EXTRACTS"/*.osm.pbf | xargs -n1 -d '\n' basename | sed 's/\.osm\.pbf$//')
fi

$RUN python3 -u -m natix_reality.map_images.renderer regions --root "$OSM_DATA"

prep_one() {
  local name="$1" key dir
  key="${name/United States_/United States/}"; dir="${name//\//_}"
  if [ -f "$OSM_DATA/$dir/_info.json" ]; then echo "skip $name (done)"; return 0; fi
  echo "start $name"
  local log="$OSM_DATA/_prepare_$dir.log"; [ -n "${DRY_RUN:-}" ] && log=/dev/null
  $RUN -n1 -c1 --mem="$MEM_PER_REGION" --exact python3 -u -m natix_reality.map_images.renderer prepare --country "$key" \
      --pbf "$EXTRACTS/$name.osm.pbf" --root "$OSM_DATA" > "$log" 2>&1 \
    && echo "ok $name" || echo "FAILED $name (see $OSM_DATA/_prepare_$dir.log)"
}
export -f prep_one; export RUN OSM_DATA EXTRACTS REPO_DIR DRY_RUN MEM_PER_REGION
echo "$LIST" | xargs -d '\n' -P "$PARALLEL" -I{} bash -c 'prep_one "$1"' _ {}
