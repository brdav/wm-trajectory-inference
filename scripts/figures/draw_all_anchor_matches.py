"""Correspondences for EVERY kept anchor (keep_strict) of one 5 s sample: the start anchors (segment t0/5) against the camera frames at t0, the end
anchors (segment t0/5 + 1) against the frames at t0 + 5 s, each with the camera the dataset assigned (best_camera). Same matcher as the dataset:
LoFTR (outdoor, max side 768, conf >= 0.2) + MAGSAC++ fundamental matrix at 1.5 px.

  srun ... python draw_all_anchor_matches.py --final_json corr_07_Croatia_final.json --work <corr2/work/07> --cache anchor_rows3.parquet --out <dir>

Writes <out>/<end>_<rank>_<cam>_<candidate_id>.jpg (rank by the dataset's inlier count), summary.csv and a contact sheet per end (sheet_<end>.jpg).
"""
import argparse
import json
import os

import cv2
import kornia.feature as KF
import numpy as np
import pandas as pd
import torch

NATIX = "/capstor/store/cscs/swissai/ab036/processed_datasets/natix"
MAX_SIDE, CONF = 768, 0.2
COL = {"s": (150, 140, 0), "e": (160, 50, 120)}          # BGR teal / plum


def load(path_or_bytes):
    im = cv2.imdecode(np.frombuffer(path_or_bytes, np.uint8), cv2.IMREAD_COLOR) if isinstance(path_or_bytes, bytes) else cv2.imread(path_or_bytes)
    h, w = im.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    im = cv2.resize(im, (int(w * s), int(h * s)))
    return im, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final_json", required=True)
    ap.add_argument("--work", required=True, help="corr2/work/<row>: frame_<CAM>_<s|e>.jpg")
    ap.add_argument("--cache", required=True, help="anchor_rows*.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_lines", type=int, default=60)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fin = json.load(open(a.final_json))
    rel = fin["clip_id"].split("/datasets/natix/")[-1]
    chunk, seg0 = "/".join(rel.split("/")[:-2]), int(round(fin["t0_s"] / 5.0))
    rows = pd.read_parquet(a.cache)
    rows = rows[(rows.chunk == chunk) & rows.segment.isin([seg0, seg0 + 1]) & rows.keep_strict]
    print(f"chunk {chunk} segments {seg0}, {seg0 + 1}: {len(rows)} kept rows", flush=True)
    ix = pd.read_parquet(f"{NATIX}/anchors/thumbs/index.parquet", columns=["candidate_id", "shard", "offset", "size"])
    ix["candidate_id"] = ix.candidate_id.astype(str)
    ix = ix.set_index("candidate_id")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = KF.LoFTR(pretrained="outdoor").to(dev).eval()
    t = lambda g: torch.from_numpy(g).float()[None, None].to(dev) / 255.0
    rng = np.random.default_rng(0)
    summ, sheets = [], {"s": [], "e": []}
    for end, seg in (("s", seg0), ("e", seg0 + 1)):
        g = rows[rows.segment == seg].sort_values("inlier_count", ascending=False)
        for rank, x in enumerate(g.itertuples()):
            cid, cam = str(x.candidate_id), str(x.best_camera).upper()
            fp = os.path.join(a.work, f"frame_{cam}_{end}.jpg")
            if cid not in ix.index or not os.path.exists(fp):
                print("skip", end, cid, cam, flush=True)
                continue
            tt = ix.loc[cid]
            with open(f"{NATIX}/anchors/thumbs/thumbs_{tt.shard}.tar", "rb") as f:
                f.seek(int(tt.offset))
                raw = f.read(int(tt["size"]))
            ca, ga = load(raw)
            cf, gf = load(fp)
            with torch.no_grad():
                out = model({"image0": t(ga), "image1": t(gf)})
            p0, p1, c = (out[k].cpu().numpy() for k in ("keypoints0", "keypoints1", "confidence"))
            k = c >= CONF
            p0, p1 = p0[k], p1[k]
            n = 0
            if len(p0) >= 8:
                F, mk = cv2.findFundamentalMat(p0, p1, cv2.USAC_MAGSAC, 1.5, 0.999, 10000)
                if mk is not None:
                    m = mk.ravel() > 0
                    p0, p1, n = p0[m], p1[m], int(m.sum())
            if n == 0:
                p0 = p1 = np.zeros((0, 2))
            year = int(x.captured_at // 31557600000 + 1970)
            H = max(ca.shape[0], cf.shape[0])
            canvas = np.full((H + 28, ca.shape[1] + cf.shape[1] + 10, 3), 255, np.uint8)
            canvas[28:28 + ca.shape[0], :ca.shape[1]] = ca
            canvas[28:28 + cf.shape[0], ca.shape[1] + 10:] = cf
            off = ca.shape[1] + 10
            sel = rng.permutation(n)[:a.max_lines]
            for i in sel:
                col = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[int(180 * i / max(1, n)), 230, 230]]]), cv2.COLOR_HSV2BGR)[0, 0])
                q0, q1 = (int(p0[i, 0]), int(p0[i, 1]) + 28), (int(p1[i, 0] + off), int(p1[i, 1]) + 28)
                cv2.line(canvas, q0, q1, col, 1, cv2.LINE_AA)
                cv2.circle(canvas, q0, 3, col, -1, cv2.LINE_AA)
                cv2.circle(canvas, q1, 3, col, -1, cv2.LINE_AA)
            title = f"{'start' if end == 's' else 'end'} #{rank + 1}  {cam} {'0' if end == 's' else '5'} s  {year}  id {cid}  {n} inliers (dataset {int(x.inlier_count)}), {len(sel)} drawn"
            cv2.putText(canvas, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COL[end], 2, cv2.LINE_AA)
            name = f"{end}_{rank + 1:02d}_{cam}_{cid}.jpg"
            cv2.imwrite(os.path.join(a.out, name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
            sheets[end].append(cv2.resize(canvas, (640, int(canvas.shape[0] * 640 / canvas.shape[1]))))
            summ.append(dict(end=end, rank=rank + 1, camera=cam, candidate_id=cid, year=year, inliers=n, dataset_inliers=int(x.inlier_count), file=name))
            print(title, flush=True)
    pd.DataFrame(summ).to_csv(os.path.join(a.out, "summary.csv"), index=False)
    for end, ims in sheets.items():
        if not ims:
            continue
        W = 640
        ims = [np.pad(im, ((0, 4), (0, 0), (0, 0)), constant_values=255) for im in ims]
        cols = 2
        rws = [np.hstack(ims[i:i + cols] + [np.full_like(ims[0], 255)] * (cols - len(ims[i:i + cols]))) if False else None for i in range(0, 0)]
        hs = max(im.shape[0] for im in ims)
        ims = [np.pad(im, ((0, hs - im.shape[0]), (0, 0), (0, 0)), constant_values=255) for im in ims]
        blank = np.full_like(ims[0], 255)
        rws = [np.hstack(ims[i:i + cols] + [blank] * (cols - len(ims[i:i + cols]))) for i in range(0, len(ims), cols)]
        cv2.imwrite(os.path.join(a.out, f"sheet_{end}.jpg"), np.vstack(rws), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
