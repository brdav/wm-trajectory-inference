# Common setup of the self-resubmitting jobs (ego_trajectory.sbatch, ego_scale.sbatch).
#
# Sourced by a job script after it has set
#   REPO_DIR       checkout of this repository (sbatch runs a copy of the job script, so it cannot locate it itself)
#   SELF           path of the job script inside the checkout, used to resubmit it
#   MAX_RESUBMITS  backstop against burning allocation hours when a job crash-loops
# Every location below can be overridden from the environment.

TRAJ_ROOT="${TRAJ_ROOT:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/trajectories}"
PIPELINE_DIR="$TRAJ_ROOT/_pipeline"
EDF_ENV="${EDF_ENV:-vggtslam_env_ext}"  # container environment of the steps; includes osmium for the map matching

# Model caches. TORCH_HOME holds hub/checkpoints/dino_salad.ckpt and hub/facebookresearch_dinov2_main (loop-closure
# model of the visual odometry); HF_HOME holds the Depth Anything 3 weights, which are downloaded on first use.
export TORCH_HOME="${TORCH_HOME:-/capstor/store/cscs/swissai/ab036/checkpoints/torch_hub}"
export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/hf_home}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"  # the package is imported from the checkout

STOP_FILE="$PIPELINE_DIR/STOP"  # touch it to stop the chain of jobs
RESUBMIT_COUNT_FILE="$PIPELINE_DIR/.resubmit_count"
mkdir -p "$PIPELINE_DIR/logs"

# Read here, before the GPU workers load the shared filesystem: the trap below must not wait on a slow read.
RESUBMIT_COUNT=$(cat "$RESUBMIT_COUNT_FILE" 2>/dev/null || echo 0)

# Resubmits the job script. Called when the walltime is about to run out and when the job exits without being done;
# honors STOP_FILE and MAX_RESUBMITS in both cases.
resubmit_or_stop() {
    local reason="$1"
    if [ -f "$STOP_FILE" ]; then
        echo "=== $STOP_FILE present, not resubmitting ($reason) ==="
        return
    fi
    RESUBMIT_COUNT=$((RESUBMIT_COUNT + 1))
    if [ "$RESUBMIT_COUNT" -gt "$MAX_RESUBMITS" ]; then
        echo "=== hit MAX_RESUBMITS=$MAX_RESUBMITS (resubmission #$RESUBMIT_COUNT): stopping instead of retrying" \
             "($reason); investigate before resetting $RESUBMIT_COUNT_FILE ===" >&2
        return
    fi
    echo "=== resubmitting (#$RESUBMIT_COUNT) to continue with the remaining recordings ($reason) ==="
    sbatch --output="$PIPELINE_DIR/logs/%x_%j.log" "$SELF"
    # After sbatch, best effort: a slow write must never block the chain.
    echo "$RESUBMIT_COUNT" > "$RESUBMIT_COUNT_FILE" 2>/dev/null || true
}

# SLURM sends SIGUSR1 before the walltime kill (--signal=B:SIGUSR1@300 in the job scripts).
trap 'echo "=== $(date -Iseconds) job $SLURM_JOB_ID: walltime approaching, resubmitting ==="; resubmit_or_stop "walltime signal"; exit 0' SIGUSR1
