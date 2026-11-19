"""Depth Anything 3 as the feed-forward geometry model of the visual odometry.

Solver.run_predictions only sees `infer_submap` and `infer_loop_closure_pair`, so submap storage, the pose graph and
the scale alignment do not depend on the model. The predictions are torch tensors `images`, `extrinsic`, `intrinsic`,
`depth`, `depth_conf`; all but `images` carry a leading batch dimension of 1, which Solver squeezes.
"""
import cv2
import numpy as np
import torch

from natix_reality.ego.odometry import da3_ray_pose_patch
from natix_reality.ego.undistort import undistort_frame


def _da3_reprojection_match_ratio(depth, conf, extrinsic, intrinsic, conf_percentile=50.0, rel_depth_tol=0.1):
    """Match quality of a loop-closure pair.

    DA3 has no match-quality head. This unprojects the high-confidence pixels of the query frame (index 0)
    with the pair's own depth and pose and returns the fraction that land in bounds and depth-consistent in the
    retrieved frame (index 1): whether DA3's 2-view reconstruction is self-consistent, which it usually is not
    for two unrelated images.
    """
    H, W = depth.shape[1:3]
    K0, K1 = intrinsic[0], intrinsic[1]
    R0, t0 = extrinsic[0, :, :3], extrinsic[0, :, 3]
    R1, t1 = extrinsic[1, :, :3], extrinsic[1, :, 3]

    conf_thresh = np.percentile(conf[0], conf_percentile)
    ys, xs = np.nonzero(conf[0] > conf_thresh)
    if len(xs) == 0:
        return 0.0

    z0 = depth[0, ys, xs]
    pix0_h = np.stack([xs, ys, np.ones_like(xs)], axis=0).astype(np.float64)
    cam0 = np.linalg.inv(K0) @ pix0_h * z0[None, :]

    world = R0.T @ (cam0 - t0[:, None])
    cam1 = R1 @ world + t1[:, None]
    z1_pred = cam1[2, :]
    valid_depth = z1_pred > 1e-3

    pix1 = K1 @ cam1
    pix1 = pix1[:2, :] / np.clip(pix1[2:3, :], 1e-6, None)
    x1, y1 = pix1[0, :], pix1[1, :]

    in_bounds = (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H) & valid_depth
    x1i = np.clip(x1.astype(np.int32), 0, W - 1)
    y1i = np.clip(y1.astype(np.int32), 0, H - 1)
    z1_obs = depth[1, y1i, x1i]

    depth_consistent = np.abs(z1_pred - z1_obs) < rel_depth_tol * np.maximum(z1_obs, 1e-3)
    return float((in_bounds & depth_consistent).mean())


class DA3Model:
    """Depth Anything 3 (github.com/ByteDance-Seed/Depth-Anything-3).

    DA3's `.inference()` loads and resizes images itself, so it takes file paths (or decoded RGB arrays) instead
    of a tensor batch. Loop-closure pairs are scored geometrically (`_da3_reprojection_match_ratio`).

    The camera poses come from DA3's ray-pose estimation, patched by da3_ray_pose_patch. `known_intrinsics`
    (K in pixels and the calibration size) makes the patch fit the rotations against that K.
    """

    def __init__(self, model, ref_view_strategy="middle"):
        self.model = model
        self.ref_view_strategy = ref_view_strategy
        self._undistort_map1 = self._undistort_map2 = self._undistort_roi = None
        da3_ray_pose_patch.install()

    def set_undistort_maps(self, map1, map2, roi):
        """Rectify frames that are read from disk by path (loop-closure pairs) like the keyframe selection
        rectifies the cached ones, when the frames on disk are raw."""
        self._undistort_map1, self._undistort_map2, self._undistort_roi = map1, map2, roi

    def _resolve_image(self, p, frame_cache):
        if frame_cache and p in frame_cache:
            return frame_cache[p]
        if self._undistort_map1 is not None:
            img = undistort_frame(cv2.imread(p), self._undistort_map1, self._undistort_map2, self._undistort_roi)
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return p

    def _run(self, image_paths, device, known_intrinsics=None, frame_cache=None):
        if known_intrinsics is not None:
            K_pixel, ref_wh = known_intrinsics
            da3_ray_pose_patch.set_lock(K_pixel, ref_wh)
        # Frames cached by the keyframe selection are already decoded (RGB) and rectified; others are read by path.
        images_input = [self._resolve_image(p, frame_cache) for p in image_paths]
        try:
            pred = self.model.inference(images_input, use_ray_pose=True, ref_view_strategy=self.ref_view_strategy)
        finally:
            if known_intrinsics is not None:
                da3_ray_pose_patch.clear_lock()
        images = torch.from_numpy(pred.processed_images).to(device).float().permute(0, 3, 1, 2).contiguous() / 255.0
        extrinsic = torch.from_numpy(pred.extrinsics).to(device).float().unsqueeze(0)
        intrinsic = torch.from_numpy(pred.intrinsics).to(device).float().unsqueeze(0)
        depth = torch.from_numpy(pred.depth).to(device).float().unsqueeze(0).unsqueeze(-1)
        depth_conf = torch.from_numpy(pred.conf).to(device).float().unsqueeze(0)
        return images, extrinsic, intrinsic, depth, depth_conf, pred

    def infer_submap(self, image_names, device, known_intrinsics=None, frame_cache=None):
        images, extrinsic, intrinsic, depth, depth_conf, _ = self._run(
            image_names, device, known_intrinsics, frame_cache=frame_cache)
        return {
            # leading batch dimension of 1
            "images": images.unsqueeze(0),
            "extrinsic": extrinsic,
            "intrinsic": intrinsic,
            "depth": depth,
            "depth_conf": depth_conf,
        }

    def infer_loop_closure_pair(self, query_frame_path, retrieved_frame_path, device, known_intrinsics=None):
        images, extrinsic, intrinsic, depth, depth_conf, pred = self._run(
            [query_frame_path, retrieved_frame_path], device, known_intrinsics)
        match_score = _da3_reprojection_match_ratio(pred.depth, pred.conf, pred.extrinsics, pred.intrinsics)
        return {
            "match_score": match_score,
            "extrinsic_lc": extrinsic,
            "intrinsic_lc": intrinsic,
            "depth_lc": depth,
            "depth_conf_lc": depth_conf,
            "frames_lc": images,
        }
