"""Undistortion with a known pinhole K and lens distortion, without writing undistorted frames to disk.

OpenCV Brown-Conrady model, distCoeffs = (k1, k2, p1, p2, k3). The remap tables depend only on the image size
and the camera calibration, so they are computed once (compute_undistort_maps), cached per session, and applied
in memory per frame (undistort_frame). The odometry pipeline thereby undistorts only the keyframes it keeps.

Used by natix_reality/ego/frames.py (computes and caches the maps) and by the odometry pipeline and
natix_reality/ego/depth_scale.py (load the maps and apply them).
"""
import os
import threading

import cv2
import numpy as np


def session_cache_dir(out_dir):
    """The session directory (Country/.../<session>) of a recording, given the recording's output directory
    (out_root / video path without suffix). All recordings of a session share one camera calibration, so the
    undistortion cache is stored once per session."""
    return out_dir.parents[2]


def compute_undistort_maps(width, height, fx, fy, cx, cy, k1=0.0, k2=0.0, k3=0.0, p1=0.0, p2=0.0, alpha=0.0):
    """Compute the undistortion remap tables for an image size and calibration.

    alpha=0 crops to the largest all-valid-pixel rectangle, so no black border reaches the odometry model.
    Returns (map1, map2, roi, new_intrinsics): roi=(x, y, w, h) is the crop, and new_intrinsics =
    {"fx", "fy", "cx", "cy", "width", "height"} already accounts for it.
    """
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, k2, p1, p2, k3], dtype=np.float64)

    new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (width, height), alpha)
    x, y, roi_w, roi_h = roi
    if roi_w <= 0 or roi_h <= 0:
        raise ValueError(
            f"getOptimalNewCameraMatrix returned an empty valid region (roi={roi}) -- "
            "distortion coefficients or alpha are likely wrong for this image size"
        )
    map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, new_K, (width, height), cv2.CV_32FC1)

    new_intrinsics = {
        "fx": float(new_K[0, 0]), "fy": float(new_K[1, 1]),
        "cx": float(new_K[0, 2] - x), "cy": float(new_K[1, 2] - y),
        "width": int(roi_w), "height": int(roi_h),
    }
    return map1, map2, (int(x), int(y), int(roi_w), int(roi_h)), new_intrinsics


def undistort_frame(img, map1, map2, roi):
    """Apply the precomputed remap and crop to one decoded frame."""
    x, y, roi_w, roi_h = roi
    undist = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
    return undist[y:y + roi_h, x:x + roi_w]


def save_undistort_maps(path, map1, map2, roi):
    """Save the maps atomically (temp file, then os.replace), so that workers racing to fill the shared
    session cache never expose a torn file. The output is deterministic, so a redundant write is harmless."""
    path = str(path)
    # unique per thread as well as per process: recordings are extracted in a thread pool
    tmp_path = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp_path, "wb") as f:
        np.savez(f, map1=map1, map2=map2, roi=np.array(roi, dtype=np.int64))
    os.replace(tmp_path, path)


def load_undistort_maps(path):
    """Load (map1, map2, roi) saved by save_undistort_maps."""
    data = np.load(path)
    return data["map1"], data["map2"], tuple(int(v) for v in data["roi"])
