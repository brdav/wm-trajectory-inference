"""Fixed camera intrinsics.

A recording comes from one physical camera, but the backend model estimates K independently for every submap
and loop-closure pair, so ordinary model noise shows up as frame-to-frame drift of K. When the calibration is
known, IntrinsicsLock replaces the estimates by it. Without a calibration the lock is inactive and every frame
keeps its estimated K. (Unknown but constant K is handled by da3_ray_pose_patch's joint refit.)

Backends resize images internally (DA3 turns 2896x1876 into 504x322) and their K and depth refer to that
resolution. The calibration refers to the original one, so it is rescaled to the working resolution of each
call; hence `fixed_intrinsics_size` (the resolution K was calibrated for) is required, and `apply()` takes
`actual_hw`.
"""
import numpy as np


class IntrinsicsLock:
    def __init__(self, fixed_intrinsics=None, fixed_intrinsics_size=None):
        if fixed_intrinsics is not None and fixed_intrinsics_size is None:
            raise ValueError("fixed_intrinsics requires fixed_intrinsics_size (the width,height it was calibrated for)")

        self._fixed_K = None
        self._fixed_ref_wh = None
        if fixed_intrinsics is not None:
            self._fixed_K = np.asarray(fixed_intrinsics, dtype=np.float64).reshape(3, 3)
            self._fixed_ref_wh = (float(fixed_intrinsics_size[0]), float(fixed_intrinsics_size[1]))

    @property
    def is_active(self):
        return self._fixed_K is not None

    def _fixed_K_for(self, actual_w, actual_h):
        ref_w, ref_h = self._fixed_ref_wh
        sx, sy = actual_w / ref_w, actual_h / ref_h
        K = self._fixed_K.copy()
        K[0, 0] *= sx  # fx
        K[0, 2] *= sx  # cx
        K[1, 1] *= sy  # fy
        K[1, 2] *= sy  # cy
        return K

    def apply(self, intrinsics, actual_hw=None):
        """Replace the (S, 3, 3) estimated intrinsics by the fixed K rescaled to `actual_hw`, the (H, W) of the
        depth maps the estimates belong to. Returns `intrinsics` unchanged if the lock is inactive."""
        if self._fixed_K is None:
            return intrinsics
        if actual_hw is None:
            raise ValueError("fixed_intrinsics mode requires actual_hw to rescale to the backend's working resolution")
        actual_h, actual_w = actual_hw
        K = self._fixed_K_for(actual_w, actual_h)
        return np.tile(K[None, :, :], (intrinsics.shape[0], 1, 1)).astype(intrinsics.dtype)

    def get_backend_lock(self):
        """(K in pixels, calibration resolution (width, height)) for backends that lock K internally (DA3 with
        ray pose, see da3_ray_pose_patch), or None if no K is fixed."""
        if self._fixed_K is not None:
            return self._fixed_K, self._fixed_ref_wh
        return None


def parse_fixed_intrinsics(s):
    """Parse a "fx,fy,cx,cy,width,height" string into ((3, 3) zero-skew K, (width, height)); (None, None) for None.

    width, height is the resolution K was calibrated for."""
    if s is None:
        return None, None
    parts = [float(x) for x in s.split(",")]
    if len(parts) != 6:
        raise ValueError('--fixed_intrinsics expects 6 comma-separated values "fx,fy,cx,cy,width,height"')
    fx, fy, cx, cy, width, height = parts
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    return K, (width, height)
