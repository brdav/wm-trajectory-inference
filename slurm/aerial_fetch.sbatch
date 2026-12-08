#!/bin/bash
#SBATCH --job-name=aerial_fetch
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --output=/capstor/store/cscs/swissai/ab036/processed_datasets/natix/satellite/logs/%x_%j.log
#
# Downloads the orthophoto tiles that the aerial images need (natix_reality/aerial/fetch.py, sources.py, LICENSES.md) into
# the tile cache: one process per region that has a source (the US states are split over US_GROUPS processes), PAR
# processes at a time, each rate-limited to RATE requests per second. The US (NAIP COGs) and Poland (bulk sheets) are not
# request-limited. Network-bound. Resumable: tiles already in the cache are skipped, so after a timeout or a crash submit
# the same command again.
#
#   sbatch slurm/aerial_fetch.sbatch
#   REGIONS="Switzerland,Austria,United States_Nevada" LIMIT_SEGMENTS=20 sbatch --partition=debug --time=00:30:00 \
#          slurm/aerial_fetch.sbatch                # small test first (comma-separated regions, random subset of segments)
#   DRY_RUN=1 bash slurm/aerial_fetch.sbatch      # print the process list (needs numpy and shapely in the shell)
#
# Croatia needs a personal key of the DGU geoportal (free account at geoportal.dgu.hr): put DGU_AUTHKEY=<key> into a
# file `.env` in the checkout (see .env.example; the file is not tracked by git) or export it before sbatch. Without it
# the Croatian sources are skipped; the key is never written to the logs.
# Romania is a bulk download (two zips, about 20 GB), done once into $CACHE/_sheets/ro_mapn2020/ before its tiles are cut.
# rasterio (NAIP, Niedersachsen, Poland, Romania) must be importable in the container; if the image lacks it, install it
# with `pip install --target $PYLIBS rasterio` and set PYLIBS.
set -u
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"
if [ -f "$REPO_DIR/.env" ]; then set -a; . "$REPO_DIR/.env"; set +a; fi     # personal keys, see .env.example
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
AERIAL_ROOT="${AERIAL_ROOT:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/satellite}"
MAPS="${MAPS:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/maps_predicted}"   # map-image index: where the crops are
OSM_DATA="${OSM_DATA:-/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/data}"       # _regions.json: the region list
CACHE="${CACHE:-$AERIAL_ROOT/tiles}"
PAR="${PAR:-8}"                  # processes at a time
RATE="${RATE:-10}"               # requests per second, per process (tile/WMS sources)
WORKERS="${WORKERS:-16}"         # threads per process
US_WORKERS="${US_WORKERS:-24}"
US_GROUPS="${US_GROUPS:-3}"
EDF_ENV="${EDF_ENV:-natix_reality}"
[ -n "${PYLIBS:-}" ] && export PYTHONPATH="$PYLIBS${PYTHONPATH:+:$PYTHONPATH}"
EXTRA=()
[ -n "${LIMIT_SEGMENTS:-}" ] && EXTRA+=(--limit-segments "$LIMIT_SEGMENTS")

LOGS="$AERIAL_ROOT/logs/fetch_${SLURM_JOB_ID:-local}"
LIST=(python3 -m natix_reality.aerial.list_fetch_jobs --osm-data "$OSM_DATA" --us-groups "$US_GROUPS")
if [ -n "${REGIONS:-}" ]; then IFS=, read -ra RLIST <<< "$REGIONS"; LIST+=(--regions "${RLIST[@]}"); fi
if [ -n "${DRY_RUN:-}" ]; then "${LIST[@]}"; exit 0; fi    
mkdir -p "$CACHE" "$LOGS"
srun --environment="$EDF_ENV" "${LIST[@]}" > "$LOGS/jobs.txt"
cat "$LOGS/jobs.txt"
export REPO_DIR MAPS CACHE RATE WORKERS US_WORKERS LOGS
export EXTRA_ARGS="${EXTRA[*]:-}"

run_one() {   # $1 = name, $2 = regions joined by | (spaces written as ~)
    local name="$1" regs w="$WORKERS"
    IFS='|' read -ra regs <<< "${2//\~/ }"
    [[ "$name" == US* ]] && w="$US_WORKERS"
    echo "$(date -Iseconds) start $name (${#regs[@]} region(s))"
    python3 -u -m natix_reality.aerial.fetch --maps "$MAPS" --cache "$CACHE" --regions "${regs[@]}" \
        --workers "$w" --rate "$RATE" $EXTRA_ARGS > "$LOGS/$name.log" 2>&1
    local rc=$?
    local failed; failed=$(grep -c "FAILED block" "$LOGS/$name.log")
    echo "$(date -Iseconds) done $name (exit $rc, $failed failed blocks: rerun this job to redo them)"
}
export -f run_one

# PAR processes at a time; PAR is passed through the environment (srun --environment keeps the exported variables)
export PAR
srun --environment="$EDF_ENV" bash -c 'xargs -a "$LOGS/jobs.txt" -P "$PAR" -L 1 bash -c '"'"'run_one "$0" "$1"'"'"''
