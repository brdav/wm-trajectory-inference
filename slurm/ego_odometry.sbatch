#!/bin/bash
#SBATCH --job-name=ego_odometry
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/trajectories/_pipeline/logs/%x_%j.log
#SBATCH --signal=B:SIGUSR1@300
#
# Ego trajectory, first part: visual odometry, then the scale and the placement from GPS and OSM, for every recording of
# the segment manifest; then packs the output into one zip per session. Needs the OSM extracts (osm_extracts.sbatch).
# Submit from the root of the checkout:
#
#   sbatch slurm/ego_odometry.sbatch
#
# The full dataset needs far more than the 12 h walltime. The batch driver skips every recording that is already
# processed, so the job resubmits itself until the driver exits with 0 (nothing left). A walltime kill would also
# kill this script, so SLURM sends SIGUSR1 5 minutes earlier (--signal above); the trap in common.sh resubmits.
# The driver runs in the background (`&` + `wait`) because bash handles traps only while not blocked on a
# foreground command.
#
# Stop the chain:   touch $TRAJ_ROOT/_pipeline/STOP     (a running job finishes its slice but does not resubmit)
# New data:         add the source videos to the segment manifest and submit again; new recordings of an already
#                   packed session are merged into its zip by the packing step.
# Next:             sbatch slurm/ego_finalize.sbatch
#
# TRAJ_ROOT, DATASET_ROOT and SEGMENT_MANIFEST can be overridden from the environment, e.g. to try a few recordings:
#   sbatch --export=ALL,TRAJ_ROOT=$SCRATCH/out,SEGMENT_MANIFEST=$SCRATCH/small.parquet slurm/ego_odometry.sbatch
# With 4 workers per GPU, host RAM and GPU memory of a node are the limit; do not raise it without a test run.

set -uo pipefail

REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
SELF="$REPO_DIR/slurm/ego_odometry.sbatch"
MAX_RESUBMITS=40
source "$REPO_DIR/slurm/common.sh"
DATASET_ROOT="${DATASET_ROOT:-/capstor/store/cscs/swissai/ab036/datasets/natix}"
SEGMENT_MANIFEST="${SEGMENT_MANIFEST:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/manifest/samples_24fps.parquet}"

echo "=== $(date -Iseconds) job $SLURM_JOB_ID starting on $SLURMD_NODENAME ==="

srun --environment="$EDF_ENV" python3 -u -m natix_reality.ego.batch \
    --dataset_root "$DATASET_ROOT" \
    --out_root "$TRAJ_ROOT" \
    --segment_manifest "$SEGMENT_MANIFEST" \
    --fps 10 \
    --num_gpus 4 \
    --workers_per_gpu 4 &
SRUN_PID=$!
wait "$SRUN_PID"
EXIT_CODE=$?

echo "=== $(date -Iseconds) job $SLURM_JOB_ID: ego.batch exited $EXIT_CODE ==="

if [ "$EXIT_CODE" -eq 0 ]; then
    echo "=== all recordings of the manifest are processed ==="
    # One zip per finished session keeps the inode count down; later stages read this layout. Sessions that already
    # have a zip get the new recordings merged in; sessions with a recording still missing stay loose.
    echo "=== $(date -Iseconds) packing sessions into zips"
    srun --environment="$EDF_ENV" python3 -u -m natix_reality.ego.pack_sessions \
        --dataset_root "$DATASET_ROOT" \
        --out_root "$TRAJ_ROOT" \
        --segment_manifest "$SEGMENT_MANIFEST" \
        --min_age_days 0 || { echo "packing failed; the output is intact, rerun natix_reality.ego.pack_sessions" >&2; exit 1; }
    echo "=== $(date -Iseconds) done. Next: sbatch slurm/ego_finalize.sbatch"
    exit 0
fi

resubmit_or_stop "non-zero exit $EXIT_CODE"
exit "$EXIT_CODE"
