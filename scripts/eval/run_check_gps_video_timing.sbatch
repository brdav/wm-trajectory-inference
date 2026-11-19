#!/bin/bash
#SBATCH --job-name=gps_timing
#SBATCH --account=ab036
#SBATCH --partition=debug
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/eval/logs/%x_%j.log
# GPS-vs-video timing checks (scripts/eval/check_gps_video_timing.py). N_CLIPS / PTS_CLIPS / OUT override the defaults.
set -u
REPO_DIR="${REPO_DIR:-/users/dbrggema/wm_trajectory_inference}"
OUT="${OUT:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/eval/gps_video_timing}"
mkdir -p "$OUT"
srun --environment="${EDF_ENV:-vggtslam_env_ext}" python3 -u "$REPO_DIR/scripts/eval/check_gps_video_timing.py" --out "$OUT" \
  --n-clips "${N_CLIPS:-3000}" --pts-clips "${PTS_CLIPS:-400}" --workers "${WORKERS:-250}"
