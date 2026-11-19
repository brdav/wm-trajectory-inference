#!/usr/bin/env python3
"""Extract one synchronized frame per camera from NATIX recordings (input of make_camera_rig_figure.py).

usage: extract_camera_rig_frames.py --out DIR --t 20 --width 960 RECORDING_DIR [RECORDING_DIR ...]
RECORDING_DIR is a minute folder with one <CAMERA>_FOLDER per camera. Writes DIR/<n>view_<CAMERA>.jpg, n = number of cameras.
Frames are center-cropped to 4:3 (the front camera records 1280x960 or 2896x1876).
"""
import argparse
import glob
import os

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t", type=float, default=20.0, help="video time in seconds")
    ap.add_argument("--width", type=int, default=960)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for d in a.recordings:
        cams = sorted(x[:-7] for x in os.listdir(d) if x.endswith("_FOLDER"))
        for c in cams:
            mp4 = glob.glob(f"{d}/{c}_FOLDER/*.mp4")[0]
            cap = cv2.VideoCapture(mp4)
            fps = cap.get(cv2.CAP_PROP_FPS) or 36.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.t * fps))
            ok, f = cap.read()
            cap.release()
            if not ok:
                raise SystemExit(f"cannot read {mp4}")
            h, w = f.shape[:2]
            cw, ch = (h * 4 // 3, h) if w / h > 4 / 3 else (w, w * 3 // 4)
            x0, y0 = (w - cw) // 2, (h - ch) // 2
            f = cv2.resize(f[y0:y0 + ch, x0:x0 + cw], (a.width, a.width * 3 // 4), interpolation=cv2.INTER_AREA)
            cv2.imwrite(f"{a.out}/{len(cams)}view_{c}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 93])
            print(c, os.path.basename(mp4), w, h)


if __name__ == "__main__":
    main()
