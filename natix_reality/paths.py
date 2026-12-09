"""Where the inputs, the outputs and the caches live: the one place that knows the folder layout.

Everything sits under `DATA_ROOT` (default: `data/` in the current directory):

    DATA_ROOT/
      dataset/            DATASET_ROOT       input: the videos with their GPS logs and camera metadata
      segments.parquet    SEGMENT_MANIFEST   input: one row per segment
      osm_extracts/       OSM_EXTRACTS       OpenStreetMap extracts, one per country (step 1)
      trajectories/       TRAJ_ROOT          ego step: session zips, recordings.jsonl; `_pipeline/`: records
      map_images/         MAP_IMAGES_ROOT    map-image step: osm_prepared/ (extracts converted for rendering,
                                             places), maps_predicted/, maps_map_matched/ (images), text_predicted/
      aerial/             AERIAL_ROOT        tiles/ (downloaded orthophotos) and images/ (the crops)
      models/             MODEL_CACHE        pretrained weights (`python -m natix_reality.weights`)

Each location can be set by an environment variable of the same name, in the shell or in the file `.env` at the root of
the checkout (`NAME=value` per line; see `.env.example`). The job scripts read the same file (`slurm/paths.sh`
repeats the layout above; tests/test_paths.py checks that the two agree).
"""
import os
import tempfile
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent


def load_env_file(path=None):
    """Set the `NAME=value` lines of the file (default: `.env` in the checkout, or the file `ENV_FILE` names) as
    environment variables; the environment itself takes precedence."""
    path = path or os.environ.get("ENV_FILE") or REPO_DIR / ".env"
    if not Path(path).is_file():
        return
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


load_env_file()


def _get(name, default):
    return os.environ.get(name) or str(default)


DATA_ROOT = os.path.abspath(_get("DATA_ROOT", "data"))
DATASET_ROOT = _get("DATASET_ROOT", Path(DATA_ROOT) / "dataset")
SEGMENT_MANIFEST = _get("SEGMENT_MANIFEST", Path(DATA_ROOT) / "segments.parquet")
OSM_EXTRACTS = _get("OSM_EXTRACTS", Path(DATA_ROOT) / "osm_extracts")
TRAJ_ROOT = _get("TRAJ_ROOT", Path(DATA_ROOT) / "trajectories")
MAP_IMAGES_ROOT = _get("MAP_IMAGES_ROOT", Path(DATA_ROOT) / "map_images")
OSM_DATA = os.path.join(MAP_IMAGES_ROOT, "osm_prepared")        # the map data converted for rendering
AERIAL_ROOT = _get("AERIAL_ROOT", Path(DATA_ROOT) / "aerial")
MODEL_CACHE = _get("MODEL_CACHE", Path(DATA_ROOT) / "models")

# Node-local scratch (RAM disk where there is one) for extracted video frames: hundreds of small files per recording
# would exhaust the inode budget of a shared file system.
LOCAL_SCRATCH = _get("LOCAL_SCRATCH", Path("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir())
                     / "natix_reality")

# records of the ego step: run log, quality-control csv, depth-scale manifest, integration log
PIPELINE_DIR = os.path.join(TRAJ_ROOT, "_pipeline")
# per-recording depth-scale results (metric_scale.npz) until integrate_depth_scale has merged them into the session zips
DEPTH_SCALE_DIR = os.path.join(PIPELINE_DIR, "depth_scale")
# the visual odometry appends one row per processed recording here; the later stages read it
RUNS_FILE = os.path.join("_pipeline", "ego_runs.jsonl")


def recordings_file(traj_root):
    """Path of the table of the released recordings (written by natix_reality.ego.export) under a trajectory root."""
    return os.path.join(traj_root, "recordings.jsonl")


def runs_manifest(traj_root):
    """Path of the run log under a trajectory root."""
    return os.path.join(traj_root, RUNS_FILE)


def map_images_dir(path_kind="predicted"):
    """Folder of the map images that draw the `path_kind` path (predicted | map_matched)."""
    return os.path.join(MAP_IMAGES_ROOT, f"maps_{path_kind}")
