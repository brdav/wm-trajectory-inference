#!/bin/bash
#SBATCH --job-name=map_images_render
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.log
#
# Map images and road-topology descriptions, step 2 of 2: for every segment of the segment manifest whose recording
# is `placed` (see docs/schema.md), writes the map image with the path of the next five seconds (twice: the estimated
# path in maps_predicted, the road-snapped one in maps_map_matched) and the description (text_predicted).
# Run slurm/map_images_prepare.sbatch first. The sessions are split over the array tasks (--shard i/N, N = the array size):
# every task writes its own zips and its own index / unplottable / done_sessions files.
#
#   sbatch slurm/map_images_render.sbatch                                   # 4 tasks; use --array=0-(N-1) and N_SHARDS=N together
#   N_SHARDS=8 sbatch --array=0-7 slurm/map_images_render.sbatch
#   COUNTRIES="Switzerland" LIMIT_RECORDINGS=200 sbatch slurm/map_images_render.sbatch     # small test first
#
# Resumable: a session listed in done_sessions.shard<i>of<N>.txt is skipped; after a timeout or a crash submit the same
# command again (same N_SHARDS). Images are lossless webp. The locations (DATASET_ROOT, TRAJ_ROOT,
# SEGMENT_MANIFEST, MAP_IMAGES_ROOT) are set in .env or the environment.
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
source "$REPO_DIR/slurm/paths.sh"
N_SHARDS="${N_SHARDS:-4}"
WORKERS="${WORKERS:-256}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
EXTRA=()
[ -n "${COUNTRIES:-}" ] && EXTRA+=(--countries $COUNTRIES)
[ -n "${LIMIT_RECORDINGS:-}" ] && EXTRA+=(--limit-recordings "$LIMIT_RECORDINGS")

CMD=(python3 -u -m natix_reality.map_images.run --out "$MAP_IMAGES_ROOT"
     --workers "$WORKERS" --shard "$SHARD/$N_SHARDS" "${EXTRA[@]}")
if [ -n "${DRY_RUN:-}" ]; then echo srun ${SRUN_EXTRA:-} --environment="$EDF_ENV" "${CMD[@]}"; exit 0; fi
srun ${SRUN_EXTRA:-} --environment="$EDF_ENV" "${CMD[@]}"
