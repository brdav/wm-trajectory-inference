#!/bin/bash
#SBATCH --job-name=gps_holdout
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/eval/logs/%x_%j.log
#
# Independent GPS checks of the ego trajectories (scripts/eval/eval_gps_holdout.py): speed / scale against the Doppler speed, and
# with HOLDOUT=1 a re-fusion on half of the fixes judged at the other half. CPU only.
#   sbatch scripts/eval/run_eval_gps_holdout.sbatch
#   LIMIT_CLIPS=200 HOLDOUT=1 OUT=$SCRATCH/gps_holdout_test sbatch --partition=debug --time=00:30:00 scripts/eval/run_eval_gps_holdout.sbatch
set -u
REPO_DIR="${REPO_DIR:-/users/dbrggema/wm_trajectory_inference}"
OUT="${OUT:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/eval/gps_holdout}"
WORKERS="${WORKERS:-64}"
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"
[ -n "${LIMIT_CLIPS:-}" ] && LIMIT=(--limit-clips "$LIMIT_CLIPS") || LIMIT=()
[ -n "${HOLDOUT:-}" ] && HO=(--holdout) || HO=()
mkdir -p "$OUT"
srun --environment="$EDF_ENV" bash -c "pip install --quiet osmium 2>/dev/null; python3 -u $REPO_DIR/scripts/eval/eval_gps_holdout.py --out $OUT --workers $WORKERS --scratch \${TMPDIR:-/tmp} ${LIMIT[*]} ${HO[*]}"
