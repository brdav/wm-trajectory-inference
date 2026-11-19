"""Reading and writing the per-recording result.npz."""
import json
import os

import numpy as np
from scipy.spatial.transform import Rotation


def _poses_and_quats(rotations, translations):
    translations = np.asarray(translations)
    quaternions = Rotation.from_matrix(rotations).as_quat()  # x, y, z, w
    poses = np.tile(np.eye(4), (len(translations), 1, 1))
    poses[:, :3, :3] = rotations
    poses[:, :3, 3] = translations
    return poses, quaternions


def _atomic_savez(path, **fields):
    """np.savez to a temp file in the same directory, then os.replace into place, so a process killed
    mid-write never leaves a truncated result file behind."""
    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp_path = f"{path}.tmp-{os.getpid()}"
    with open(tmp_path, "wb") as f:
        np.savez(f, **fields)
    os.replace(tmp_path, path)


def save_result_npz(path, frame_ids, slam_rotations, slam_translations, extraction_fps, video,
                    fused_rotations=None, fused_translations=None, matched_line=None,
                    snapped=None, gps_fusion_info=None):
    """Write the per-recording result.npz: the SLAM trajectory plus, when available, the GPS-fused
    trajectory, the matched route and the per-point road snap.

    frame_ids, slam_poses (N,4,4), slam_quaternions (x, y, z, w), extraction_fps and video are always
    written. The fusion arguments are omitted from the file when None; gps_fusion_info (the status dict
    returned by GPS fusion) is stored as JSON. The pipeline writes the file twice: right after SLAM, so the
    SLAM result survives a later crash, and again after GPS fusion. See load_result_npz for the read side.
    """
    frame_ids = np.asarray(frame_ids, dtype=float)
    slam_poses, slam_quaternions = _poses_and_quats(slam_rotations, slam_translations)

    fields = dict(
        frame_ids=frame_ids, slam_poses=slam_poses, slam_quaternions=slam_quaternions,
        extraction_fps=np.asarray(extraction_fps, dtype=float), video=np.asarray(str(video)),
    )
    if fused_rotations is not None:
        fused_poses, fused_quaternions = _poses_and_quats(fused_rotations, fused_translations)
        fields["fused_poses"] = fused_poses
        fields["fused_quaternions"] = fused_quaternions
    if matched_line is not None:
        fields["matched_route_wkt"] = np.asarray(matched_line.wkt)
    if snapped is not None:
        fields["snapped"] = np.asarray(snapped)
    if gps_fusion_info is not None:
        fields["gps_fusion_json"] = np.asarray(json.dumps(gps_fusion_info))

    _atomic_savez(path, **fields)


def load_result_npz(path):
    """Read a result.npz into a dict (see save_result_npz).

    Always present: frame_ids, slam_rotations, slam_translations, extraction_fps, video. None when absent from
    the file: fused_rotations, fused_translations, snapped, matched_route_wkt, gps_fusion_info, and the depth-based
    metric scale added by natix_reality/ego/integrate_depth_scale.py (metric_scale, metric_poses,
    metric_scale_info).
    """
    data = np.load(path)
    out = {
        "frame_ids": data["frame_ids"],
        "slam_rotations": data["slam_poses"][:, :3, :3],
        "slam_translations": data["slam_poses"][:, :3, 3],
        "extraction_fps": float(data["extraction_fps"]),
        "video": str(data["video"]),
        "fused_rotations": None, "fused_translations": None,
        "snapped": None, "matched_route_wkt": None, "gps_fusion_info": None,
        "metric_scale": None, "metric_poses": None, "metric_scale_info": None,
    }
    if "fused_poses" in data:
        out["fused_rotations"] = data["fused_poses"][:, :3, :3]
        out["fused_translations"] = data["fused_poses"][:, :3, 3]
    if "snapped" in data:
        out["snapped"] = data["snapped"]
    if "matched_route_wkt" in data:
        out["matched_route_wkt"] = str(data["matched_route_wkt"])
    if "gps_fusion_json" in data:
        out["gps_fusion_info"] = json.loads(str(data["gps_fusion_json"]))
    if "metric_scale" in data:
        out["metric_scale"] = float(data["metric_scale"])
    if "metric_poses" in data:
        out["metric_poses"] = data["metric_poses"]
    if "metric_scale_json" in data:
        out["metric_scale_info"] = json.loads(str(data["metric_scale_json"]))
    return out
