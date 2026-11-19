"""Inlier correspondences of one anchor / camera-frame pair near a chosen point of the camera frame, numbered on both images, to pick the marker of a
paper figure by eye. Same matcher as the dataset (LoFTR outdoor, max side 768, conf >= 0.2, MAGSAC++ F at 1.5 px).

  srun ... python marker_candidates.py --work <corr2/work/07> --cid 173851358569930 --cam FRONT --end s --target 0.76,0.40 --out <dir>

Writes <out>/cand_<cid>.jpg and <out>/cand_<cid>.json (all inliers, 0..1 coordinates: pa on the anchor, pb on the camera frame, sorted by the distance to --target).
"""
import argparse
import json
import os

import cv2
import kornia.feature as KF
import numpy as np
import torch

MAX_SIDE, CONF = 768, 0.2


def load(path):
    im = cv2.imread(path)
    h, w = im.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    im = cv2.resize(im, (int(w * s), int(h * s)))
    return im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--cid", required=True)
    ap.add_argument("--cam", required=True)
    ap.add_argument("--end", required=True, choices=["s", "e"])
    ap.add_argument("--target", required=True, help="fx,fy in the camera frame (0..1)")
    ap.add_argument("--top", type=int, default=14)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ca, ga = load(os.path.join(a.work, f"anchor_{a.cid}.jpg"))
    cf, gf = load(os.path.join(a.work, f"frame_{a.cam}_{a.end}.jpg"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = KF.LoFTR(pretrained="outdoor").to(dev).eval()
    t = lambda g: torch.from_numpy(g).float()[None, None].to(dev) / 255.0
    with torch.no_grad():
        out = model({"image0": t(ga), "image1": t(gf)})
    p0, p1, c = (out[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence"))
    k = c >= CONF
    p0, p1 = p0[k], p1[k]
    F, mk = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, 1.5, 0.999, 10000)
    m = mk.ravel() > 0
    p0, p1 = p0[m], p1[m]
    pa = p0 / np.array([ca.shape[1], ca.shape[0]])
    pb = p1 / np.array([cf.shape[1], cf.shape[0]])
    tgt = np.array([float(v) for v in a.target.split(",")])
    order = np.argsort(np.hypot(*(pb - tgt).T))
    pa, pb = pa[order], pb[order]
    json.dump(dict(cid=a.cid, pa=pa.tolist(), pb=pb.tolist()), open(os.path.join(a.out, f"cand_{a.cid}.json"), "w"))
    H = max(ca.shape[0], cf.shape[0])
    cv_ = np.full((H, ca.shape[1] + cf.shape[1] + 10, 3), 255, np.uint8)
    cv_[:ca.shape[0], :ca.shape[1]] = ca
    off = ca.shape[1] + 10
    cv_[:cf.shape[0], off:] = cf
    cv2.drawMarker(cv_, (int(tgt[0] * cf.shape[1]) + off, int(tgt[1] * cf.shape[0])), (0, 0, 255), cv2.MARKER_CROSS, 24, 1)
    for i in range(min(a.top, len(pa))):
        q0 = (int(pa[i, 0] * ca.shape[1]), int(pa[i, 1] * ca.shape[0]))
        q1 = (int(pb[i, 0] * cf.shape[1]) + off, int(pb[i, 1] * cf.shape[0]))
        for q in (q0, q1):
            cv2.circle(cv_, q, 4, (0, 255, 255), -1)
            cv2.putText(cv_, str(i), (q[0] + 5, q[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, f"cand_{a.cid}.jpg"), cv_, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(a.cid, len(pa), "inliers; nearest:", [(i, [round(float(x), 3) for x in pa[i]], [round(float(x), 3) for x in pb[i]]) for i in range(min(a.top, len(pa)))], flush=True)


if __name__ == "__main__":
    main()
