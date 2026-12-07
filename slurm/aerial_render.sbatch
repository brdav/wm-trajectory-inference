#!/bin/bash
#SBATCH --job-name=aerial_render
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --requeue
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/satellite/logs/%x_%j.log
#
# Renders the aerial image of every segment that has a map image (natix_reality/aerial/run.py) from the tile cache of
# slurm/aerial_fetch.sbatch; run it after the download has finished. One zip per country folder and month in OUT, plus
# summary.jsonl. Resumable: finished zips are skipped, so after a timeout or a crash submit the same command again.
# For several nodes use --array=0-(N-1) together with N_SHARDS=N.
#
#   sbatch slurm/aerial_render.sbatch
#   sbatch --partition=preemptable slurm/aerial_render.sbatch   # --requeue restarts it if preempted (finished zips are skipped)
#   COUNTRIES="Switzerland" LIMIT=50 sbatch --partition=debug --time=00:30:00 slurm/aerial_render.sbatch   # small test first
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
AERIAL_ROOT="${AERIAL_ROOT:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/satellite}"
MAPS="${MAPS:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/maps_predicted}"
CACHE="${CACHE:-$AERIAL_ROOT/tiles}"
OUT="${OUT:-$AERIAL_ROOT/images}"
N_SHARDS="${N_SHARDS:-1}"
FORMAT="${FORMAT:-webp}"
QUALITY="${QUALITY:-90}"
MAX_MISSING="${MAX_MISSING:-0.2}"   # a crop with more uncovered pixels gets no image
WORKERS="${WORKERS:-60}"
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"
SHARD="${SLURM_ARRAY_TASK_ID:-0}"
EXTRA=()
[ -n "${COUNTRIES:-}" ] && { IFS=, read -ra CL <<< "$COUNTRIES"; EXTRA+=(--countries "${CL[@]}"); }   # comma-separated folders
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")
[ -n "${REDO_REGIONS:-}" ] && { IFS=, read -ra RL <<< "$REDO_REGIONS"; EXTRA+=(--redo-regions "${RL[@]}"); }   # e.g. REDO_REGIONS="Italy,Croatia"

CMD=(python3 -u -m natix_reality.aerial.run --maps "$MAPS" --cache "$CACHE" --out "$OUT" --format "$FORMAT"
     --quality "$QUALITY" --max-missing "$MAX_MISSING" --workers "$WORKERS" --shard "$SHARD/$N_SHARDS" "${EXTRA[@]}")
if [ -n "${DRY_RUN:-}" ]; then echo srun --environment="$EDF_ENV" "${CMD[@]}"; exit 0; fi
mkdir -p "$OUT"
srun --environment="$EDF_ENV" "${CMD[@]}"
