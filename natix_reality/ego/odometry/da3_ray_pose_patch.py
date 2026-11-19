"""Patch of the ray-pose camera estimation of Depth Anything 3 (DA3), so that K and R come out consistent.

DA3's ray-pose path (DepthAnything3Net._process_ray_pose_estimation -> get_extrinsic_from_camray ->
camray_to_caminfo -> compute_optimal_rotation_intrinsics_batch) solves a free per-frame homography H = Q @ L by
RANSAC-weighted DLT and QL-decomposes it into a rotation Q and a triangular L that encodes (fx, fy, cx, cy).
Nothing ties K and R together across frames, so per-frame noise lands in either factor and K jitters for a
single physical camera. This module replaces the estimation in two ways:

  - fixed K (`set_lock`): the free homography solve is skipped and R is solved in closed form (Kabsch/Wahba)
    against the known K.

  - shared K (`set_capture`, `joint_refit`; K unknown but constant over the recording): the pipeline runs every
    submap's forward pass first with capture enabled, which stashes the raw ray-pose material of each call
    (rays_origin, rays_target, weights, z_mask) while DA3's free K estimate is used meanwhile. `joint_refit`
    then pools all free K estimates into one median and refits every frame's rotation against it with the same
    closed-form solve, without a second forward pass. The camera center T is estimated independently of K and R
    and is kept.

Math: H = Q @ L. For a fixed L let s_i = normalize(L @ p_origin_i) (canonical ray through the known camera) and
t_i = normalize(p_target_i) (the predicted ray). The Q that maps s_i to t_i and maximizes the confidence-weighted
sum of dot products is the Kabsch/Wahba solution, from the SVD of the weighted cross-covariance matrix.

This reaches into internals of the pinned `depth-anything-3` package (function names, argument order and the
L/Q matrix convention); a different version of that package can silently break it. The patch is applied at
runtime by `install()`; nothing is vendored.
"""
import numpy as np
import torch
from depth_anything_3.model import da3 as _da3
from depth_anything_3.utils import ray_utils as _ray_utils

_ORIGINAL_COMPUTE = _ray_utils.compute_optimal_rotation_intrinsics_batch
_ORIGINAL_PROCESS = _da3.DepthAnything3Net._process_ray_pose_estimation

# Set by DA3Backend around model.inference(...); the capture fields are toggled by the pipeline around its first
# pass. Not thread-safe: one forward pass at a time.
_state = {
    "K_pixel": None, "ref_wh": None, "width": None, "height": None,
    "capture": False, "captured": [],
}


def set_lock(K_pixel, ref_wh):
    """Lock K to `K_pixel` (3, 3), calibrated for ref_wh = (width, height). Call before model.inference(...)."""
    _state["K_pixel"] = np.asarray(K_pixel, dtype=np.float64)
    _state["ref_wh"] = (float(ref_wh[0]), float(ref_wh[1]))


def clear_lock():
    _state["K_pixel"] = None
    _state["ref_wh"] = None
    _state["width"] = None
    _state["height"] = None


def set_capture(enabled):
    """Enable or disable capturing the ray-pose material for the joint refit. Disabling only stops new
    entries; the buffer is emptied by `joint_refit` or `clear_captured`."""
    _state["capture"] = enabled


def clear_captured():
    """Drop everything captured so far (for an early exit before `joint_refit`)."""
    _state["captured"] = []


def discard_last_capture():
    """Drop the most recent captured entry.

    A loop-closure pair is captured by its forward pass before the caller knows whether the match is kept;
    for a rejected pair the entry must go, or the captured entries and the staged predictions get out of step
    and `joint_refit` fails. A no-op when capture is off.
    """
    if _state["capture"] and _state["captured"]:
        _state["captured"].pop()


def joint_refit(staged_predictions):
    """Refit K and R of all staged predictions against one consensus K, in place; returns that (3, 3) K.

    Call after every submap (and loop-closure pair) went through the backend with capture enabled and no lock.
    `staged_predictions` are the dicts of Solver.run_predictions (numpy). The consensus K is the median of the
    free per-frame estimates of the regular submaps (the noisier 2-view loop-closure estimates are excluded).
    Every frame's rotation, loop-closure frames included, is then refit against it from the captured ray-pose
    data; camera centers are untouched. Empties the capture buffer.
    """
    captured = _state["captured"]

    rows = []
    for pred in staged_predictions:
        for K in pred["intrinsic"]:
            rows.append([K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
    if not rows:
        raise ValueError("joint_refit: no staged predictions to pool a consensus K from")
    fx, fy, cx, cy = np.median(np.asarray(rows), axis=0)
    K_final = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

    expected = sum(1 + (1 if "intrinsic_lc" in p else 0) for p in staged_predictions)
    if len(captured) != expected:
        counts = [(p["intrinsic"].shape[0], "intrinsic_lc" in p) for p in staged_predictions]
        cap_sizes = [e["rays_origin"].shape[0] for e in captured]
        raise ValueError(
            f"joint_refit: captured {len(captured)} entries but staged_predictions implies "
            f"{expected} (len(staged_predictions)={len(staged_predictions)}, "
            f"per-submap (S, has_lc)={counts}, captured entry sizes={cap_sizes})"
        )

    idx = 0
    for pred in staged_predictions:
        entry = captured[idx]
        idx += 1
        pred["intrinsic"], pred["extrinsic"] = _refit_one(pred["intrinsic"], pred["extrinsic"], entry, K_final)
        if "intrinsic_lc" in pred:
            entry_lc = captured[idx]
            idx += 1
            pred["intrinsic_lc"], pred["extrinsic_lc"] = _refit_one(
                pred["intrinsic_lc"], pred["extrinsic_lc"], entry_lc, K_final)

    _state["captured"] = []
    return K_final


def _refit_one(intrinsic, extrinsic, entry, K_final):
    """Broadcast K_final over the (S, 3, 3) intrinsics and refit R of the (S, 3, 4) camera-to-world extrinsics
    from the call's captured ray-pose `entry`; the camera center is kept. Returns (intrinsic, extrinsic)."""
    width, height = entry["width"], entry["height"]
    f0, f1, pp0, pp1 = _build_L_scalars(K_final, (width, height), width, height)
    R_final = _solve_locked(entry["rays_origin"], entry["rays_target"], entry["weights"], entry["z_mask"],
                             f0, f1, pp0, pp1)
    R_final = R_final.detach().cpu().numpy()

    S = intrinsic.shape[0]
    new_intrinsic = np.tile(K_final[None, :, :], (S, 1, 1)).astype(intrinsic.dtype)
    new_extrinsic = extrinsic.copy()
    for i in range(S):
        c2w = np.eye(4)
        c2w[:3, :4] = extrinsic[i]
        w2c = np.linalg.inv(c2w)
        w2c[:3, :3] = R_final[i]
        new_extrinsic[i] = np.linalg.inv(w2c)[:3, :4]
    return new_intrinsic, new_extrinsic


def _build_L_scalars(K_pixel, ref_wh, width, height):
    """Convert a pixel K (calibrated for ref_wh) into the (f0, f1, pp0, pp1) scalars of DA3's normalized-plane
    convention (image width = height = 2), for a call at the resolution (width, height). Inverse of the
    conversion in DA3's `_process_ray_pose_estimation`."""
    ref_w, ref_h = ref_wh
    sx, sy = width / ref_w, height / ref_h
    fx, fy = K_pixel[0, 0] * sx, K_pixel[1, 1] * sy
    cx, cy = K_pixel[0, 2] * sx, K_pixel[1, 2] * sy
    f0 = width / (2.0 * fx)
    f1 = height / (2.0 * fy)
    pp0 = 2.0 * cx / width - 1.0
    pp1 = 2.0 * cy / height - 1.0
    return f0, f1, pp0, pp1


def _kabsch_batch(s, t, w):
    """Kabsch/Wahba rotation. s, t: (B, N, 3) unit vectors; w: (B, N) non-negative weights.
    Returns R (B, 3, 3) maximizing sum_n w[b, n] * (R[b] @ s[b, n]) . t[b, n]. Computed in float32, since SVD
    support for fp16/bf16 is inconsistent."""
    orig_dtype = s.dtype
    s32, t32, w32 = s.float(), t.float(), w.float()
    wn = w32 / w32.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    N_mat = torch.einsum("bn,bni,bnj->bij", wn, t32, s32)  # sum wn * outer(t, s)
    U, _, Vh = torch.linalg.svd(N_mat)
    V = Vh.transpose(-1, -2)
    d = torch.det(torch.matmul(U, V.transpose(-1, -2)))
    D = torch.eye(3, device=s.device, dtype=torch.float32).unsqueeze(0).repeat(s.shape[0], 1, 1)
    D[:, 2, 2] = d
    R = torch.matmul(torch.matmul(U, D), V.transpose(-1, -2))
    return R.to(orig_dtype)


def _solve_locked(rays_origin, rays_target, weights, z_mask, f0, f1, pp0, pp1):
    """Rotations fit against a known L. Preprocesses like DA3's compute_optimal_rotation_intrinsics_batch
    (divide by the third component, keep two dimensions) but replaces its RANSAC homography and QL
    decomposition by the closed-form fit."""
    device, dtype = rays_origin.device, rays_origin.dtype
    B, N, _ = rays_origin.shape
    ro, rt = rays_origin.clone(), rays_target.clone()
    ro[:, :, 0][z_mask] /= ro[:, :, 2][z_mask]
    ro[:, :, 1][z_mask] /= ro[:, :, 2][z_mask]
    rt[:, :, 0][z_mask] /= rt[:, :, 2][z_mask]
    rt[:, :, 1][z_mask] /= rt[:, :, 2][z_mask]

    ones = torch.ones(B, N, 1, device=device, dtype=dtype)
    p_origin_h = torch.cat([ro[:, :, :2], ones], dim=-1)  # (B, N, 3)
    p_target_h = torch.cat([rt[:, :, :2], ones], dim=-1)  # (B, N, 3)

    L = torch.tensor([[f0, 0.0, 0.0], [0.0, f1, 0.0], [pp0, pp1, 1.0]], device=device, dtype=dtype)
    s = torch.einsum("ij,bnj->bni", L, p_origin_h)
    s = s / s.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    t = p_target_h / p_target_h.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    return _kabsch_batch(s, t, weights)


def _patched_compute(
    rays_origin, rays_target, z_threshold=1e-4, reproj_threshold=0.2, weights=None,
    n_sample=None, n_iter=100, num_sample_for_ransac=8, rand_sample_iters_idx=None,
):
    locked = _state["K_pixel"] is not None
    capture = _state["capture"]

    if not locked and not capture:
        return _ORIGINAL_COMPUTE(
            rays_origin, rays_target, z_threshold=z_threshold, reproj_threshold=reproj_threshold,
            weights=weights, n_sample=n_sample, n_iter=n_iter,
            num_sample_for_ransac=num_sample_for_ransac, rand_sample_iters_idx=rand_sample_iters_idx,
        )

    assert weights is not None, "weights must be provided"
    # Same z-mask and in-place zeroing of `weights` as the original function: the caller (camray_to_caminfo)
    # reuses that tensor for the camera-center estimate and relies on the mutation on every path.
    z_mask = torch.logical_and(
        torch.abs(rays_target[:, :, 2]) > z_threshold, torch.abs(rays_origin[:, :, 2]) > z_threshold
    )
    weights[~z_mask] = 0

    if capture:
        _state["captured"].append({
            "rays_origin": rays_origin.detach().clone(),
            "rays_target": rays_target.detach().clone(),
            "weights": weights.detach().clone(),
            "z_mask": z_mask.detach().clone(),
            "width": _state["width"],
            "height": _state["height"],
        })

    if not locked:
        # capture only: this call keeps DA3's own free estimate until the joint refit
        return _ORIGINAL_COMPUTE(
            rays_origin, rays_target, z_threshold=z_threshold, reproj_threshold=reproj_threshold,
            weights=weights, n_sample=n_sample, n_iter=n_iter,
            num_sample_for_ransac=num_sample_for_ransac, rand_sample_iters_idx=rand_sample_iters_idx,
        )

    width, height = _state["width"], _state["height"]
    f0, f1, pp0, pp1 = _build_L_scalars(_state["K_pixel"], _state["ref_wh"], width, height)
    R_locked = _solve_locked(rays_origin, rays_target, weights, z_mask, f0, f1, pp0, pp1)
    f_locked = torch.tensor([f0, f1], device=rays_origin.device, dtype=rays_origin.dtype)
    f_locked = f_locked.unsqueeze(0).expand(R_locked.shape[0], 2).clone()
    pp_locked = torch.tensor([pp0, pp1], device=rays_origin.device, dtype=rays_origin.dtype)
    pp_locked = pp_locked.unsqueeze(0).expand(R_locked.shape[0], 2).clone()
    return R_locked, f_locked, pp_locked


def _patched_process(self, output, height, width):
    if _state["K_pixel"] is not None or _state["capture"]:
        _state["width"], _state["height"] = width, height
    return _ORIGINAL_PROCESS(self, output, height, width)


def install():
    """Install the patched functions into DA3. Idempotent."""
    _ray_utils.compute_optimal_rotation_intrinsics_batch = _patched_compute
    _da3.DepthAnything3Net._process_ray_pose_estimation = _patched_process
