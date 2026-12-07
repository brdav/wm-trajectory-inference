#!/bin/bash
#SBATCH --job-name=map_images_render
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --array=0-3
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/logs/%x_%A_%a.log
#
# Map images and road-topology descriptions, step 2 of 2: for every segment of the segment manifest whose recording
# is `placed` (see docs/schema.md), writes the map image with the path of the next five seconds and the description.
# Run slurm/map_images_prepare.sbatch first. The sessions are split over the array tasks (--shard i/N, N = the array size):
# every task writes its own zips and its own index / unplottable / done_sessions files.
#
#   sbatch slurm/map_images_render.sbatch                                   # 4 tasks; use --array=0-(N-1) and N_SHARDS=N together
#   N_SHARDS=8 sbatch --array=0-7 slurm/map_images_render.sbatch
#   COUNTRIES="Switzerland" LIMIT_RECORDINGS=200 sbatch slurm/map_images_render.sbatch     # small test first
#   NO_TEXT=1 PATH_KIND=map_matched sbatch slurm/map_images_render.sbatch   # the road-snapped path instead of the estimated one, no text
#   TEXT_ONLY=1 OUT=<dir>/text_predicted sbatch slurm/map_images_render.sbatch   # descriptions only, for existing images
#
# The descriptions are written next to the images (OUT=.../maps_predicted -> .../text_predicted, or TEXT_OUT).
# Resumable: a session listed in done_sessions.shard<i>of<N>.txt is skipped; after a timeout or a crash submit the same
# command again (same N_SHARDS). Images are lossless webp. For another dataset set DATASET_ROOT, RELEASE_ROOT,
# SEGMENT_MANIFEST, OSM_DATA and OUT.
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
PATH_KIND="${PATH_KIND:-predicted}"        # predicted | map_matched: which ego path is drawn (output goes to maps_<PATH_KIND>)
OSM_DATA="${OSM_DATA:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/data}"
OUT="${OUT:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/maps_${PATH_KIND:-predicted}}"   # folder named after the drawn path
N_SHARDS="${N_SHARDS:-4}"
FORMAT="${FORMAT:-webp}"
WORKERS="${WORKERS:-256}"
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
EXTRA=()
[ -n "${COUNTRIES:-}" ] && EXTRA+=(--countries $COUNTRIES)
[ -n "${LIMIT_RECORDINGS:-}" ] && EXTRA+=(--limit-recordings "$LIMIT_RECORDINGS")
[ -n "${TEXT_OUT:-}" ] && EXTRA+=(--text-out "$TEXT_OUT")
[ -n "${NO_TEXT:-}" ] && EXTRA+=(--no-text)           # no descriptions
[ -n "${TEXT_ONLY:-}" ] && EXTRA+=(--text-only)     # only the descriptions, no images

CMD=(python3 -u -m natix_reality.map_images.run --osm-data "$OSM_DATA" --out "$OUT" --path "$PATH_KIND"
     --format "$FORMAT" --workers "$WORKERS" --shard "$SHARD/$N_SHARDS" "${EXTRA[@]}")
if [ -n "${DRY_RUN:-}" ]; then echo srun ${SRUN_EXTRA:-} --environment="$EDF_ENV" "${CMD[@]}"; exit 0; fi
mkdir -p "$OUT"
srun ${SRUN_EXTRA:-} --environment="$EDF_ENV" "${CMD[@]}"
