"""Flags the manifest samples that contain a chunk-seam defect (repeated or skipped frames); see detect_seams.py.

Runs detect_seams over the source videos of the sample manifest (resumable: one JSON line per finished video in <out>.videos.jsonl)
and writes a parquet keyed by sample_id with
  seam_status   keyframes | fixed | none | error | unchecked   how (or whether) the video's seams were found
  seam_defect   True for the sample whose frames contain the jump
  seam_kind     repeat | gap,  seam_size  its size in source frames,  seam_step  the step (0..119) of the jump inside the sample
A seam between source frames s-1 and s lands on the 24 fps timeline between frames K-1 and K, K = round(s * 24 / fps) (what ffmpeg's fps
filter does; checked against 16 measured jumps). In 540-frame recordings that is the last step (119) of a sample: the next sample starts
after the seam and is not flagged, even when it opens with replayed frames.
Usage: python flag_samples.py [--out flags.parquet (default: SEAM_FLAGS, next to the manifest)] [--workers 32] [--limit 2000] [--countries Austria Japan]
"""
import argparse
import json
import math
import os
import random
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from detect_seams import analyse                    # noqa: E402
from vggt_slam.paths import DATASET_ROOT, SAMPLE_MANIFEST, SEAM_FLAGS   # noqa: E402
from vggt_slam.sample_manifest import source_videos        # noqa: E402

FLAGGED = ("repeat", "gap")
STRIDE = 120                                        # manifest samples start every 120 frames of the 24 fps timeline


def run_one(job):
    rel, kw = job
    try:
        r = analyse(os.path.join(DATASET_ROOT, rel), **kw)
        return dict(video=rel, n=r["n"], fps=r["fps"], source=r["source"], seams=r["seams"])
    except Exception as e:
        return dict(video=rel, error=repr(e))


def step_24fps(seam, fps):
    """Index (on the 24 fps timeline) of the frame before the jump caused by a seam at source frame `seam`."""
    return round(seam * 24 / fps) - 1


def flags_from(results, manifest):
    """One row per manifest sample: seam_status and, for samples holding a flagged seam, the defect columns."""
    nsamp = manifest.groupby("source_video_path").size()
    status, defect = {}, {}
    for r in results:
        status[r["video"]] = "error" if "error" in r else r["source"]
        for s in r.get("seams", []):
            if s["kind"] not in FLAGGED:
                continue
            a = step_24fps(s["seam"], r["fps"])
            j, pos = divmod(a, STRIDE)
            if j < 0 or j >= nsamp[r["video"]]:     # in the dropped tail after the last full sample
                continue
            key = (r["video"], j)
            if key not in defect or s["size"] > defect[key]["seam_size"]:
                defect[key] = dict(seam_kind=s["kind"], seam_size=s["size"], seam_step=pos)
    out = manifest[["sample_id", "source_video_path", "sample_index"]].copy()
    out["seam_status"] = out.source_video_path.map(status).fillna("unchecked")
    d = pd.DataFrame([dict(source_video_path=v, sample_index=j, **x) for (v, j), x in defect.items()],
                     columns=["source_video_path", "sample_index", "seam_kind", "seam_size", "seam_step"])
    out = out.merge(d, on=["source_video_path", "sample_index"], how="left")
    out["seam_defect"] = out.seam_kind.notna()
    return out.drop(columns=["source_video_path", "sample_index"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=SAMPLE_MANIFEST)
    ap.add_argument("--out", default=SEAM_FLAGS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="random subset of this many videos (seeded), for pilots")
    ap.add_argument("--countries", nargs="*")
    ap.add_argument("--min-gap", type=int, default=8)
    ap.add_argument("--min-repeat", type=int, default=4)
    a = ap.parse_args()

    videos = source_videos(a.manifest, a.countries)
    if a.limit:
        videos = random.Random(0).sample(videos, min(a.limit, len(videos)))
    cache = a.out + ".videos.jsonl"
    done = {}
    if os.path.exists(cache):
        with open(cache) as f:
            done = {r["video"]: r for r in map(json.loads, f)}
    todo = [v for v in videos if v not in done]
    print(f"{len(videos)} videos, {len(done)} cached, {len(todo)} to do", flush=True)
    kw = dict(min_gap=a.min_gap, min_repeat=a.min_repeat)
    with Pool(a.workers) as pool, open(cache, "a") as f:
        for i, r in enumerate(pool.imap_unordered(run_one, [(v, kw) for v in todo], chunksize=4), 1):
            done[r["video"]] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)

    manifest = pd.read_parquet(a.manifest, columns=["sample_id", "source_video_path", "sample_index"])
    flags = flags_from([done[v] for v in videos], manifest)
    flags.to_parquet(a.out, index=False)
    checked = flags[flags.seam_status != "unchecked"]
    print(f"wrote {a.out}: {len(checked)} samples checked, {int(checked.seam_defect.sum())} flagged")
    print(checked.seam_status.value_counts().to_string())
    print(checked[checked.seam_defect].groupby(["seam_kind"]).size().to_string())


if __name__ == "__main__":
    main()
