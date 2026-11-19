"""Where the dataset and the pipeline's output live. The one place that knows the cluster paths.

Each location can be overridden with an environment variable of the same name (the sbatch files
pass them through); scripts also take them as command-line flags.
"""
import os

DATASET_ROOT = os.environ.get("DATASET_ROOT", "/capstor/store/cscs/swissai/ab036/datasets/natix")
TRAJ_ROOT = os.environ.get("TRAJ_ROOT", "/capstor/store/cscs/swissai/ab036/processed_datasets/natix/trajectories")
SAMPLE_MANIFEST = os.environ.get(
    "SAMPLE_MANIFEST", "/capstor/store/cscs/swissai/ab036/processed_datasets/natix/manifest/samples_24fps.parquet")

# durable records of the post-processing stages (qc csv, depth-step manifest, integration log, logs, backups)
PIPELINE_DIR = os.path.join(TRAJ_ROOT, "_pipeline")

# Stage 1 appends one row per processed recording here; the stages after it read it.
RUNS_FILE = os.path.join("_pipeline", "ego_runs.jsonl")


def runs_manifest(traj_root):
    """Path of the stage-1 run log under a trajectory root."""
    return os.path.join(traj_root, RUNS_FILE)


# The released ego trajectories (recordings.jsonl + one zip per session), written by natix_reality.ego.export.
RELEASE_ROOT = os.environ.get("RELEASE_ROOT", os.path.join(TRAJ_ROOT, "release"))
