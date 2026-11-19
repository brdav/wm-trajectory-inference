"""Small geometry and bookkeeping helpers shared by the odometry modules."""
import os
import re
import time

import numpy as np
import scipy.linalg


def sort_images_by_number(image_paths):
    """Sort frame paths by the (possibly decimal) number in the file name; files without one come last."""
    def extract_number(path):
        filename = os.path.basename(path)
        # digits (with optional decimal) followed by non-digits up to the extension
        match = re.search(r"\d+(?:\.\d+)?(?=[^\d]*\.[^.]+$)", filename)
        return float(match.group()) if match else float("inf")

    return sorted(image_paths, key=extract_number)


def decompose_camera(P):
    """Decompose a 3x4 or 4x4 camera projection matrix into intrinsics K, rotation R and translation t.

    Returns (K normalized to K[2, 2] = 1, R, t, scale), where scale is the K[2, 2] that was divided out.
    """
    if P.shape[0] != 3:
        P = P / P[-1, -1]
        P = P[0:3, :]
    assert P.shape == (3, 4)

    # RQ decomposition of the left 3x3 block
    K, R = scipy.linalg.rq(P[:, :3])

    # make the intrinsics' diagonal positive
    for i in range(3):
        if K[i, i] < 0:
            K[:, i] *= -1
            R[i, :] *= -1

    scale = K[2, 2]
    R = np.linalg.inv(R)
    t = -R @ np.linalg.inv(K) @ P[:, 3]
    K = K / scale
    return K, R, t, scale


class Accumulator:
    """Context manager that sums the wall-clock time spent inside its `with` blocks."""

    def __init__(self):
        self.total_time = 0

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.total_time += time.perf_counter() - self.start


def invert_se3(se3):
    """Inverse of each rigid transform of a batch: (N, 4, 4) or (N, 3, 4) -> (N, 4, 4)."""
    rotation = se3[:, :3, :3]
    translation = se3[:, :3, 3:]
    rotation_t = np.transpose(rotation, (0, 2, 1))
    inverse = np.tile(np.eye(4), (len(rotation), 1, 1))
    inverse[:, :3, :3] = rotation_t
    inverse[:, :3, 3:] = -np.matmul(rotation_t, translation)
    return inverse


def unproject_depth_maps(depth, extrinsics, intrinsics):
    """World coordinates of every pixel of a batch of depth maps.

    depth: (S, H, W, 1) or (S, H, W); extrinsics: (S, 3, 4) world-to-camera; intrinsics: (S, 3, 3) with zero skew.
    Returns (S, H, W, 3)."""
    points = []
    for frame_depth, extrinsic, intrinsic in zip(depth, extrinsics, intrinsics):
        frame_depth = frame_depth.reshape(frame_depth.shape[:2])
        height, width = frame_depth.shape
        fu, fv, cu, cv = intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        camera_points = np.stack(((u - cu) * frame_depth / fu, (v - cv) * frame_depth / fv, frame_depth),
                                 axis=-1).astype(np.float32)
        camera_to_world = invert_se3(extrinsic[None])[0]
        points.append(np.dot(camera_points, camera_to_world[:3, :3].T) + camera_to_world[:3, 3])
    return np.stack(points, axis=0)
