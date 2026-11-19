#!/bin/bash
#SBATCH --job-name=seam_flags
#SBATCH --account=ab036
#SBATCH --partition=normal
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#
# CPU job: scripts/seams/flag_samples.py over the sample manifest's source videos (decodes ~35 frames around each seam, about
# 1.6 s of CPU per video). Resumable -- rerun with the same OUT and it picks up from $OUT.videos.jsonl. Submit from the repo root:
#
#   PYTHON=/path/to/python [OUT=/path/flags.parquet] [LIMIT=2000] sbatch scripts/seams/run_flag_samples.sbatch
#
# OUT defaults to samples_24fps_seams.parquet next to the manifest (vggt_slam.paths.SEAM_FLAGS). LIMIT (random subset of videos, for pilots) and COUNTRIES (space-separated) are optional. PYTHON needs av, cv2, numpy, pandas, pyarrow.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
"${PYTHON:-python}" scripts/seams/flag_samples.py ${OUT:+--out "$OUT"} --workers "$SLURM_CPUS_PER_TASK" \
    ${LIMIT:+--limit "$LIMIT"} ${COUNTRIES:+--countries $COUNTRIES}
