#!/bin/bash
#SBATCH --job-name=traj_err
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/eval/logs/%x_%j.log
#
# Error of the fused trajectories against the map-matched route and the GPS fixes (scripts/eval/eval_trajectory_error.py),
# over all deduplicated samples of the clips with pose_source == "fused". No GPU, no map data.
#   sbatch scripts/eval/run_eval_trajectory_error.sbatch
#   LIMIT_CLIPS=300 OUT=$SCRATCH/traj_err_test sbatch --partition=debug --time=00:30:00 scripts/eval/run_eval_trajectory_error.sbatch
set -u
REPO_DIR="${REPO_DIR:-/users/dbrggema/wm_trajectory_inference}"
OUT="${OUT:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/eval/trajectory_error}"
WORKERS="${WORKERS:-128}"
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"
[ -n "${LIMIT_CLIPS:-}" ] && LIMIT=(--limit-clips "$LIMIT_CLIPS") || LIMIT=()
mkdir -p "$OUT"
srun --environment="$EDF_ENV" python3 -u "$REPO_DIR/scripts/eval/eval_trajectory_error.py" --out "$OUT" --workers "$WORKERS" "${LIMIT[@]}"
