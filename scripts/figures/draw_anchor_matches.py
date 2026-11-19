"""Draw the LoFTR + MAGSAC++ correspondences (the dataset's matcher, 1.5 px) between the four anchors of a paper figure and their camera frames.

Reads the asset folder of make_paper_figure.py (anchor_N.jpg, video_<cam>{0,5}.jpg) and the final json with the four pairs; writes
<out>/matches_N.jpg per pair and <out>/matches_all.jpg (the four stacked).

  srun ... python draw_anchor_matches.py --assets <paper_fig/name> --final_json corr_07_Croatia_final.json --out <dir>
"""
import argparse
import json
import os

import cv2
import kornia.feature as KF
import numpy as np
import torch

MAX_SIDE, CONF = 768, 0.2
COL = {"s": (150, 140, 0), "e": (160, 50, 120)}          # BGR teal / plum


def gray(path):
    im = cv2.imread(path)
    h, w = im.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    im = cv2.resize(im, (int(w * s), int(h * s)))
    return im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True)
    ap.add_argument("--final_json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_lines", type=int, default=80)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = KF.LoFTR(pretrained="outdoor").to(dev).eval()
    rng = np.random.default_rng(0)
    rows = []
    for p in json.load(open(a.final_json))["pairs"]:
        n, cam, end = p["n"], p["camera"].lower(), p["end"]
        ca, ga = gray(os.path.join(a.assets, f"anchor_{n}.jpg"))
        cf, gf = gray(os.path.join(a.assets, f"video_{cam}{0 if end == 's' else 5}.jpg"))
        t = lambda g: torch.from_numpy(g).float()[None, None].to(dev) / 255.0
        with torch.no_grad():
            out = model({"image0": t(ga), "image1": t(gf)})
        p0, p1, c = (out[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence"))
        k = c >= CONF
        p0, p1 = p0[k], p1[k]
        F, mk = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, 1.5, 0.999, 10000)
        m = mk.ravel() > 0
        p0, p1 = p0[m], p1[m]
        print(f"pair {n} {cam} {end}: {len(p0)} inliers (dataset: {p['inliers']})", flush=True)
        H = max(ca.shape[0], cf.shape[0])
        canvas = np.full((H, ca.shape[1] + cf.shape[1] + 10, 3), 255, np.uint8)
        canvas[:ca.shape[0], :ca.shape[1]] = ca
        canvas[:cf.shape[0], ca.shape[1] + 10:] = cf
        sel = rng.permutation(len(p0))[:a.max_lines]
        off = ca.shape[1] + 10
        for i in sel:
            col = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[int(180 * i / max(1, len(p0))), 230, 230]]]), cv2.COLOR_HSV2BGR)[0, 0])
            x0, y0, x1, y1 = p0[i, 0], p0[i, 1], p1[i, 0] + off, p1[i, 1]
            cv2.line(canvas, (int(x0), int(y0)), (int(x1), int(y1)), col, 1, cv2.LINE_AA)
            cv2.circle(canvas, (int(x0), int(y0)), 3, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (int(x1), int(y1)), 3, col, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 26), (255, 255, 255), -1)
        cv2.putText(canvas, f"A{n}: {cam.upper()} {'0' if end == 's' else '5'} s, {p['year']}, {len(p0)} inliers ({min(len(sel), len(p0))} drawn)",
                    (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[end], 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(a.out, f"matches_{n}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(canvas)
    W = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 6), (0, W - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    cv2.imwrite(os.path.join(a.out, "matches_all.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
