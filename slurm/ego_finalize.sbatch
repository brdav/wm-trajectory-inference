#!/bin/bash
#SBATCH --job-name=ego_finalize
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/trajectories/_pipeline/logs/%x_%j.log
#SBATCH --signal=B:SIGUSR1@300
#
# Ego trajectory, second part, after slurm/ego_odometry.sbatch has finished: quality control, depth-based scale and the
# export of the release format. Submit from the root of the checkout:
#
#   sbatch slurm/ego_finalize.sbatch
#
#   a. natix_reality.ego.quality               quality control: routes every recording (use_fused, needs_scale_check,
#                                              needs_metric_scale, static, ego_failed) -> _pipeline/qc.csv
#   b. natix_reality.ego.depth_scale           depth-based scale for the recordings without a trusted GPS scale (GPU)
#   c. natix_reality.ego.integrate_depth_scale merges the depth-based scales into the working result.npz of the zips
#   d. natix_reality.ego.export                release format: $TRAJ_ROOT/release/recordings.jsonl + session zips
#
# Step a is skipped when its table is newer than the run log (force with RERUN_QC=1). Steps c and d run once step b has
# nothing left to process. Step b resubmits the job like ego_odometry.sbatch does and skips what it has done, so a
# resubmitted job continues where the last one stopped; it exits 0 only when nothing is left.
#
# Another output folder (e.g. a few recordings in scratch):
#   sbatch --export=ALL,TRAJ_ROOT=$SCRATCH/out,WORK_DIR=$SCRATCH/work slurm/ego_finalize.sbatch
# Durable records go to $TRAJ_ROOT/_pipeline, transient per-recording files to $WORK_DIR (can be deleted afterwards).
# Retry recordings whose depth scale failed before:  sbatch --export=ALL,EXTRA_ARGS=--retry_failed slurm/ego_finalize.sbatch
# Stop the chain:  touch $TRAJ_ROOT/_pipeline/STOP
#
# 3 workers per GPU: each holds the visual-odometry model (~16 GB) and the metric-depth model.

set -uo pipefail

REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
SELF="$REPO_DIR/slurm/ego_finalize.sbatch"
MAX_RESUBMITS=20
source "$REPO_DIR/slurm/common.sh"
WORK_DIR="${WORK_DIR:-${SCRATCH:-/tmp}/ego_depth_scale_work}"
QC_CSV="$PIPELINE_DIR/qc.csv"
EXTRA_ARGS="${EXTRA_ARGS:-}"
RUN="srun --environment=$EDF_ENV python3 -u -m"
mkdir -p "$WORK_DIR"

echo "=== $(date -Iseconds) job $SLURM_JOB_ID starting on $SLURMD_NODENAME; TRAJ_ROOT=$TRAJ_ROOT WORK_DIR=$WORK_DIR ==="

if [ -n "${RERUN_QC:-}" ] || [ ! -f "$QC_CSV" ] || [ "$PIPELINE_DIR/ego_runs.jsonl" -nt "$QC_CSV" ]; then
    echo "=== $(date -Iseconds) step 2: quality control"
    $RUN natix_reality.ego.quality --traj_root "$TRAJ_ROOT" --out "$QC_CSV" --workers 32 || { echo "quality control failed" >&2; exit 1; }
else
    echo "=== step 2 skipped: $QC_CSV is up to date"
fi

$RUN natix_reality.ego.depth_scale \
    --pipeline_dir "$PIPELINE_DIR" \
    --work_dir "$WORK_DIR" \
    --qc_csv "$QC_CSV" \
    --num_gpus 4 \
    --workers_per_gpu 3 \
    $EXTRA_ARGS &
SRUN_PID=$!
wait "$SRUN_PID"
EXIT_CODE=$?

echo "=== $(date -Iseconds) job $SLURM_JOB_ID: depth_scale exited $EXIT_CODE ==="

if [ "$EXIT_CODE" -eq 0 ]; then
    echo "=== $(date -Iseconds) step 4: integrate the depth-based scales"
    $RUN natix_reality.ego.integrate_depth_scale --work_dir "$WORK_DIR" --pipeline_dir "$PIPELINE_DIR" --traj_root "$TRAJ_ROOT" --workers 24 \
        || { echo "integration had failures; not exporting" >&2; exit 1; }
    echo "=== $(date -Iseconds) step 5: export"
    $RUN natix_reality.ego.export --traj_root "$TRAJ_ROOT" --qc_csv "$QC_CSV" \
        --metric_manifest "$PIPELINE_DIR/manifest_metric_scale.jsonl" --integration_log "$PIPELINE_DIR/integration_log.jsonl" --workers 24
    echo "=== $(date -Iseconds) all steps done"
    exit 0
fi

resubmit_or_stop "non-zero exit $EXIT_CODE"
exit "$EXIT_CODE"
