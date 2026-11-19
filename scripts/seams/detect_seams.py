"""Finds repeated and skipped frames at the chunk seams of NATIX mp4s, decoding only ~35 frames around each seam.

The recordings are stitched from 540- or 576-frame chunks; a seam is the keyframe that breaks the regular 250-frame GOP, so
seams come from the packet headers without decoding (recordings without such keyframes get a test at the multiples of 540 and 576). Per seam (all diffs are mean |gray| on a 160x90 frame, 0-255):
  repeat  the first frames after the seam match frames lag (usually 16-18) earlier far better than any other lag (sharp < 0.25)
            some seams are preceded by a burst of 3-5 very large steps (>= 10x the usual step, 2-6 frames before the seam); the first
            frames after the seam then do not match, so the replay is also looked for 6 and 10 frames later (lags 14-20, sharp < 0.4)
  gap     the step is an isolated spike, >= 2x the largest neighbouring step and >= 3.5 grey levels: frames missing
Duplicated (frozen) frames are not detected: single-frame dups vanish in the 36 -> 24 fps resample, and the calls the step rule made
(a seam step < 0.25x a neighbouring burst) were bursts followed by a static scene, mostly fine, twice a repeat.
Each event also gets a size in source frames (repeat: the lag; gap: missing frames, read off how many frames of
normal motion the step across the seam is worth, which saturates for large gaps, so it is capped at 16). Events smaller than
--min-repeat / --min-gap are reported as kind "minor" (the would-be kind is in `minor_of`) instead of being flagged.
Thresholds were set on hand-checked seams (a handful of gaps), so treat them as a starting point.
Usage: python detect_seams.py [--min-gap N] [--min-repeat N] a.mp4 b.mp4 ...   (one JSON line per file)
"""
import argparse
import json

import av
import cv2
import numpy as np

GOP, PRE, POST, NB, MAXM = 250, 22, 13, 4, 16
SHARP_MAX, GAP_ISO, GAP_STEP = 0.25, 2.0, 3.5
BURST, BURST_SHARP, LATE = 10.0, 0.4, (6, 10)     # pre-seam burst factor, sharpness of the late replay test, frames after the seam it starts at
REPLAY_POST = max(LATE) + 5 + 1                   # frames fetched after the seam (the late test needs them; the other tests use POST)


def window(c, s, pts_to_idx, idx_to_pts, keys, lo, hi):
    k0 = max(k for k in keys if k <= lo)
    c.seek(idx_to_pts[k0], stream=s, backward=True, any_frame=False)
    fr = {}
    for f in c.decode(s):
        i = pts_to_idx.get(f.pts)
        if i is None or i < k0:
            continue
        if lo <= i <= hi:
            fr[i] = cv2.resize(f.to_ndarray(format="gray"), (160, 90)).astype(np.float32)
        if i >= hi:
            break
    return fr


def gap_frames(fr, sm, step):
    """Missing frames: where the step across the seam falls on the curve 'mean diff of two frames m apart' (m = 1..MAXM)."""
    d = lambda a, b: float(np.abs(fr[a] - fr[b]).mean())
    dm = [np.median([d(i, i + m) for i in [*range(sm - PRE, sm - m), *range(sm, sm + POST - m)]]) for m in range(1, MAXM + 1)]
    dm = np.maximum.accumulate(dm)
    if step <= dm[0]:
        return 0
    if step >= dm[-1]:
        return MAXM
    m = int(np.searchsorted(dm, step))               # dm[m-1] < step <= dm[m]
    return int(round(m + (step - dm[m - 1]) / (dm[m] - dm[m - 1]))) - 1


def late_replay(fr, sm):
    """Replay after a burst: (lag, sharp) of the best lag in 14-20 over the 5 frames starting LATE frames after the seam, or None."""
    if sm + max(LATE) + 5 not in fr:        # seam too close to the end of the video
        return None
    d = lambda a, b: float(np.abs(fr[a] - fr[b]).mean())
    steps = lambda r: [d(i + 1, i) for i in r]
    base = max(np.median(steps([*range(sm - PRE, sm - 8), *range(sm + 8, sm + POST - 1)])), 0.3)
    if max(steps(range(sm - 7, sm - 1))) < BURST * base:
        return None
    best = None
    for post in LATE:
        curve = np.array([np.mean([d(sm + post + j, sm + post - lag + j) for j in range(5)]) for lag in range(2, PRE + 1)])
        k = int(np.argmin(curve[12:19])) + 12
        sharp = curve[k] / (np.median(curve) + 1e-3)
        if best is None or sharp < best[1]:
            best = (k + 2, float(sharp))
    return best if best[1] < BURST_SHARP else None


def classify(fr, sm, min_gap, min_repeat):
    d = lambda a, b: float(np.abs(fr[a] - fr[b]).mean())
    step = d(sm, sm - 1)
    nb = [d(i + 1, i) for i in [*range(sm - 1 - NB, sm - 1), *range(sm, sm + NB)]]
    nbmax = max(nb)
    lags = range(2, PRE + 1)
    curve = np.array([np.mean([d(sm + j, sm - lag + j) for j in range(5)]) for lag in lags])
    lag, sharp = int(np.argmin(curve)) + 2, curve.min() / (np.median(curve) + 1e-3)
    iso = step / (nbmax + 1e-3)
    late = late_replay(fr, sm) if sharp >= SHARP_MAX else None
    if sharp < SHARP_MAX:
        kind = "repeat"
    elif late:
        kind, lag, sharp = "repeat", *late
    elif iso >= GAP_ISO and step >= GAP_STEP:
        kind = "gap"
    else:
        kind = "clean"
    size = dict(repeat=lag, gap=None).get(kind)
    if kind == "gap":
        size = gap_frames(fr, sm, step)
    out = dict(kind=kind, size=size, step=round(step, 2), iso=round(iso, 2), sharp=round(float(sharp), 2))
    if size is not None and size < dict(repeat=min_repeat, gap=min_gap)[kind]:
        out.update(kind="minor", minor_of=kind)
    return out


CHUNKS = (540, 576)      # chunk lengths in source frames; the fallback tests their multiples when the keyframes show no seam


def analyse(path, min_gap, min_repeat, fixed=True):
    c = av.open(path)
    s = c.streams.video[0]
    fps = float(s.average_rate)
    pk = sorted((p.pts, p.is_keyframe) for p in c.demux(s) if p.pts is not None)
    pts_to_idx = {p: i for i, (p, _) in enumerate(pk)}
    idx_to_pts = {i: p for p, i in pts_to_idx.items()}
    keys = [i for i, (_, k) in enumerate(pk) if k]
    seams = [k for p, k in zip(keys, keys[1:]) if k - p != GOP]
    source = "keyframes"
    if not seams and fixed:         # some recordings (all Germany/Japan ones checked) have no extra keyframe at the seams
        seams = [m * k for m in CHUNKS for k in (1, 2, 3) if PRE < m * k and m * k + POST < len(pk)]
        source = "fixed"
    out = []
    for sm in seams:
        fr = window(c, s, pts_to_idx, idx_to_pts, keys, max(0, sm - PRE), sm + REPLAY_POST)
        out.append(dict(seam=sm, t=round(sm / fps, 2), **classify(fr, sm, min_gap, min_repeat)))
    return dict(path=path, n=len(pk), fps=round(fps, 3), source=source if seams else "none", seams=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--min-gap", type=int, default=8, help="flag gaps of at least this many missing source frames")
    ap.add_argument("--min-repeat", type=int, default=4, help="flag repeats of at least this many replayed source frames")
    ap.add_argument("--no-fixed", action="store_true", help="skip the fixed-position test for recordings without keyframe seams")
    a = ap.parse_args()
    for p in a.videos:
        try:
            print(json.dumps(analyse(p, a.min_gap, a.min_repeat, not a.no_fixed)), flush=True)
        except Exception as e:
            print(json.dumps(dict(path=p, error=repr(e))), flush=True)
