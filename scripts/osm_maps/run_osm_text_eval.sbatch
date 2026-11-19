#!/bin/bash
#SBATCH --job-name=osm_text_eval
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --array=0-2
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/logs/%x_%A_%a.log
#
# Route text (osm_route_text: caption + caption_no_motion, no images) for the shifted eval chunk sets. Array task 0 = natix,
# 1 = natix-jp-uk, 2 = natix-jp-uk-synthetic. Same clips / trajectories / OSM data as before, only the sample manifest
# differs (<dataset>/manifest/shifted_eval_manifest.parquet). Output: <dataset>/osm_bev/text_predicted_shifted_eval/.
# Resumable: submit the same command again after a timeout. Check the paths with DRY_RUN=1 bash this_script (task 0 only,
# or SLURM_ARRAY_TASK_ID=1 DRY_RUN=1 bash ...).
#
#   sbatch scripts/osm_maps/run_osm_text_eval.sbatch
#   sbatch --array=1 scripts/osm_maps/run_osm_text_eval.sbatch            # one dataset
# Paths per dataset are in the case block below; override with TRAJ_ROOT / DATASET_ROOT / OSM_DATA / TRAJ_MANIFESTS / OUT.
# LIMIT_CLIPS=20 for a small test (write it to a different OUT).
set -u
REPO_DIR="${REPO_DIR:-/users/dbrggema/wm_trajectory_inference}"
PROC=/capstor/store/cscs/swissai/ab036/processed_datasets
DATASETS=(natix natix-jp-uk natix-jp-uk-synthetic)
DS="${DATASET:-${DATASETS[${SLURM_ARRAY_TASK_ID:-0}]}}"
WORKERS="${WORKERS:-256}"
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"

SAMPLES="$PROC/$DS/manifest/shifted_eval_manifest.parquet"
case "$DS" in   # per dataset: clip-id root, trajectories, prepared map data (the synthetic set reuses the jp-uk map data)
  natix)    D_ROOT=/capstor/store/cscs/swissai/ab036/datasets/natix; T_ROOT=$PROC/natix/trajectories; O_DATA=$PROC/natix/osm_bev/data ;;
  natix-jp-uk) D_ROOT=/capstor/store/cscs/swissai/ab036/shared/datasets/natix-jp-uk/6adb62fa; T_ROOT=$PROC/natix-jp-uk/trajectories
               O_DATA=$PROC/natix-jp-uk/osm_bev/data ;;
  natix-jp-uk-synthetic) D_ROOT=/unused-relative-clip-ids; T_ROOT=/capstor/scratch/cscs/dbrggema/natix-jp-uk-synthetic/trajectories
               O_DATA=$PROC/natix-jp-uk/osm_bev/data ;;
esac
TRAJ_ROOT="${TRAJ_ROOT:-$T_ROOT}"; DATASET_ROOT="${DATASET_ROOT:-$D_ROOT}"; OSM_DATA="${OSM_DATA:-$O_DATA}"
OUT="${OUT:-$PROC/$DS/osm_bev/text_predicted_shifted_eval}"     # a new folder: nothing existing is touched
[ -z "${TRAJ_MANIFESTS:-}" ] && TRAJ_MANIFESTS="$TRAJ_ROOT/manifest.jsonl"
read -ra MANIFESTS <<< "$TRAJ_MANIFESTS"
[ -n "${LIMIT_CLIPS:-}" ] && LIMIT=(--limit-clips "$LIMIT_CLIPS") || LIMIT=()

echo "dataset=$DS samples=$SAMPLES traj=$TRAJ_ROOT root=$DATASET_ROOT osm=$OSM_DATA out=$OUT manifests=${#MANIFESTS[@]}"
for p in "$SAMPLES" "$TRAJ_ROOT" "$OSM_DATA/_regions.json"; do [ -e "$p" ] || { echo "MISSING: $p" >&2; exit 1; }; done
[ "${#MANIFESTS[@]}" -gt 0 ] || { echo "no trajectory manifest under $TRAJ_ROOT" >&2; exit 1; }

CMD=(python3 -u "$REPO_DIR/scripts/osm_maps/make_osm_maps.py" --text-only --osm-data "$OSM_DATA" --out "$OUT" --path predicted
     --samples "$SAMPLES" --dataset-root "$DATASET_ROOT" --traj-root "$TRAJ_ROOT" --manifest "${MANIFESTS[@]}"
     --workers "$WORKERS" --max-per-clip 100000 "${LIMIT[@]}")
if [ -n "${DRY_RUN:-}" ]; then echo srun --environment="$EDF_ENV" "${CMD[@]}"; exit 0; fi
mkdir -p "$OUT"
srun --environment="$EDF_ENV" "${CMD[@]}"
