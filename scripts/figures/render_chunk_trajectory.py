#!/usr/bin/env python3
"""The fused ego trajectory of a whole 60 s chunk drawn on ONE OSM map (north up), with a time label every 5 s and one 5 s window highlighted.

Same path (`fused_poses`, the dataset's "predicted" path) and the same OSM renderer as the per-sample BEV maps (scripts/osm_maps), but with a
crop that covers the whole drive instead of the ego-centred 5 s crop.

Run in the repo's container (it needs shapely / pyproj / scipy and the prepared OSM data):
  srun -A ab036 -p debug -n1 --environment=vggtslam_env_ext python scripts/figures/render_chunk_trajectory.py \
      --clip_id <.../FRONT_FOLDER/FRONT_<date>_<time>.mp4> --highlight 5 10 --out chunk.png
"""
import argparse
import os
import sys

import cv2
import numpy as np

REPO = os.environ.get("REPO_DIR") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(REPO, "scripts", "osm_maps"), REPO]
import make_osm_maps as mm  # noqa: E402
import osm_bev as ob  # noqa: E402
from vggt_slam.paths import DATASET_ROOT, TRAJ_ROOT  # noqa: E402

OSM_DATA = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix/osm_bev/data"
TEAL = (150, 140, 0)                                                     # BGR


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clip_id", required=True, help="the FRONT video of the 60 s chunk")
    ap.add_argument("--out", required=True)
    ap.add_argument("--osm_data", default=OSM_DATA)
    ap.add_argument("--highlight", type=float, nargs=2, metavar=("T0", "T1"), help="time window (s) drawn on top in teal, e.g. the 5 s clip")
    ap.add_argument("--res", type=float, default=0.5, help="metres per pixel")
    ap.add_argument("--margin_m", type=float, default=60.0)
    ap.add_argument("--label_every", type=float, default=5.0)
    a = ap.parse_args()

    session_rel, time_dir, inner, csv = mm.clip_files(a.clip_id, DATASET_ROOT)
    npz = mm.load_result(TRAJ_ROOT, session_rel, inner)
    cp = mm.ClipPath(npz, mm.clip_utm_crs(npz, csv))
    tau = np.arange(cp.t0_clip, cp.t1_clip, 0.1)
    en = cp.predicted(tau)                                               # UTM east / north (m)
    centre = (en.min(0) + en.max(0)) / 2
    reach = float((en.max(0) - en.min(0)).max() / 2 + a.margin_m)
    lon_c, lat_c = cp.to_ll.transform(*centre)
    mr = ob.MapRenderer(a.osm_data, res=a.res, v_kmh=reach * 3.6, t_s=1.0, safety=1.0)
    ll = np.column_stack(cp.to_ll.transform(en[:, 0], en[:, 1]))
    ticks = [int(np.argmin(abs(tau - t))) for t in np.arange(np.ceil(cp.t0_clip / a.label_every) * a.label_every, cp.t1_clip, a.label_every)]
    o = mr.render(lat_c, lon_c, 0.0, None, ego=False, trajectory=dict(lonlat=ll, ticks=ticks))   # heading 0 = north up
    img = np.ascontiguousarray(o["image"][:, :, ::-1])
    px = o["meta"]["px"]
    print(f"chunk {cp.t0_clip:.1f}-{cp.t1_clip:.1f} s, extent {np.ptp(en, 0).round(0)} m, map {px}x{px} px at {a.res} m/px, "
          f"{o['meta']['n_features']} map features", flush=True)

    def pix(p):                                                          # UTM -> pixel (north up, centre of the map = centre of the path)
        return (int(round((p[0] - centre[0]) / a.res + px / 2)), int(round(px / 2 - (p[1] - centre[1]) / a.res)))

    if a.highlight:
        m = (tau >= a.highlight[0]) & (tau <= a.highlight[1])
        cv2.polylines(img, [np.array([pix(p) for p in en[m]], np.int32)], False, (255, 255, 255), int(5 / a.res * 0.5) + 2, cv2.LINE_AA)
        cv2.polylines(img, [np.array([pix(p) for p in en[m]], np.int32)], False, TEAL, int(5 / a.res * 0.5), cv2.LINE_AA)
    for k in ticks:                                                      # time labels
        x, y = pix(en[k])
        txt = f"{tau[k]:.0f} s"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x + 8, y - th - 8), (x + 8 + tw + 6, y + 2), (255, 255, 255), -1)
        cv2.putText(img, txt, (x + 11, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 0, 140), 2, cv2.LINE_AA)
    cv2.putText(img, f"{os.path.basename(a.clip_id)}  full {cp.t1_clip - cp.t0_clip:.0f} s chunk" +
                (f", teal = {a.highlight[0]:g}-{a.highlight[1]:g} s" if a.highlight else ""), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cv2.imwrite(a.out, img)
    print("->", a.out)


if __name__ == "__main__":
    main()
