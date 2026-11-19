"""Regression check for changes to the ego-trajectory code (needs a GPU run, so it is not a pytest).

Process the same recordings before and after a change into two trajectory roots, then:

    python tests/compare_results.py <old_traj_root> <new_traj_root> [--atol 1e-4]

Every working result.npz inside the session zips under <old_traj_root> is compared with the one at the same place under
<new_traj_root>: same arrays, same keyframes, the pose arrays (slam_poses, fused_poses, metric_poses) equal within
--atol, same GPS-fusion status. Exits non-zero on any difference.
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

POSE_KEYS = ("slam_poses", "fused_poses", "metric_poses")


def compare(a, b, atol):
    """Differences (list of strings) between two loaded result.npz files."""
    problems = []
    if set(a.files) != set(b.files):
        problems.append(f"arrays differ: {sorted(set(a.files) ^ set(b.files))}")
    if "frame_ids" in a.files and "frame_ids" in b.files and not np.array_equal(a["frame_ids"], b["frame_ids"]):
        return problems + ["frame_ids differ"]
    for k in POSE_KEYS:
        if k in a.files and k in b.files:
            d = np.abs(a[k] - b[k]).max() if a[k].shape == b[k].shape else np.inf
            if not d <= atol:
                problems.append(f"{k}: max abs diff {d:.3g}")
    if "gps_fusion_json" in a.files and "gps_fusion_json" in b.files:
        sa, sb = (json.loads(str(x["gps_fusion_json"])).get("status") for x in (a, b))
        if sa != sb:
            problems.append(f"gps_fusion status {sa} -> {sb}")
    return problems


def results_in(root):
    """{<session>.zip/<inner path>: bytes} of all result.npz members of the session zips under `root`."""
    out = {}
    for zip_path in sorted(Path(root).rglob("*.zip")):
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.endswith("/result.npz"):
                    out[f"{zip_path.relative_to(root)}/{name}"] = zf.read(name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old_root", type=Path)
    ap.add_argument("new_root", type=Path)
    ap.add_argument("--atol", type=float, default=1e-4)
    args = ap.parse_args()
    old, new = results_in(args.old_root), results_in(args.new_root)
    if not old:
        sys.exit(f"no result.npz under {args.old_root}")
    bad = 0
    for name, data in old.items():
        problems = (["missing in new root"] if name not in new else
                    compare(np.load(io.BytesIO(data)), np.load(io.BytesIO(new[name])), args.atol))
        bad += bool(problems)
        print(("DIFF " if problems else "ok   ") + name + ("  " + "; ".join(problems) if problems else ""))
    print(f"{len(old) - bad}/{len(old)} identical")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
