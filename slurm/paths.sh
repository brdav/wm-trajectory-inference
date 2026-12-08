# Sourced by every job script: the settings and the folder layout of natix_reality/paths.py (tests/test_paths.py checks
# that the two agree). Reads the file `.env` of the checkout first, if there is one; a variable that is already set in
# the environment wins over `.env`, and both win over the defaults below.
#
# Needs REPO_DIR, the checkout of this repository (sbatch runs a copy of the job script, so the script cannot locate the
# checkout itself; it defaults to the directory the job was submitted from).

REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
ENV_FILE="${ENV_FILE:-$REPO_DIR/.env}"
if [ -f "$ENV_FILE" ]; then
    while IFS= read -r _line; do
        case "$_line" in \#*|"") continue ;; *=*) ;; *) continue ;; esac
        _name="${_line%%=*}"; _value="${_line#*=}"
        _value="${_value#[\"\']}"; _value="${_value%[\"\']}"
        [ -n "${!_name+x}" ] || export "$_name=$_value"        # the environment wins over .env
    done < "$ENV_FILE"
    unset _line _name _value
fi

export DATA_ROOT="${DATA_ROOT:-$PWD/data}"
export DATASET_ROOT="${DATASET_ROOT:-$DATA_ROOT/dataset}"
export SEGMENT_MANIFEST="${SEGMENT_MANIFEST:-$DATA_ROOT/segments.parquet}"
export OSM_EXTRACTS="${OSM_EXTRACTS:-$DATA_ROOT/osm_extracts}"
export TRAJ_ROOT="${TRAJ_ROOT:-$DATA_ROOT/trajectories}"
export RELEASE_ROOT="${RELEASE_ROOT:-$DATA_ROOT/release}"
export OSM_DATA="${OSM_DATA:-$DATA_ROOT/osm_prepared}"
export MAP_IMAGES_ROOT="${MAP_IMAGES_ROOT:-$DATA_ROOT/map_images}"
export AERIAL_ROOT="${AERIAL_ROOT:-$DATA_ROOT/aerial}"
export MODEL_CACHE="${MODEL_CACHE:-$DATA_ROOT/models}"
export WORK_DIR="${WORK_DIR:-$DATA_ROOT/work}"
PIPELINE_DIR="$TRAJ_ROOT/_pipeline"
LOG_DIR="${LOG_DIR:-$REPO_DIR/logs}"                # job logs: the `#SBATCH --output` of the scripts

EDF_ENV="${EDF_ENV:-natix_reality}"                  # Pyxis environment of the container (see the README)
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"   # the package is imported from the checkout
