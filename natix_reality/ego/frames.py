"""Preparing a recording for SLAM: camera calibration from its FIXED_METADATA.json, frame extraction with
ffmpeg, and the session-cached undistortion maps. Used by natix_reality/ego/batch.py and
natix_reality/ego/depth_scale.py."""
import json
import os
import struct
import subprocess
import threading
import time
import traceback

import cv2

from natix_reality.ego.undistort import compute_undistort_maps, save_undistort_maps, session_cache_dir

_CONTAINER_BOXES = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd", b"edts"}
_VIDEO_SAMPLE_ENTRY_TYPES = {b"avc1", b"hvc1", b"hev1", b"mp4v", b"vp09", b"av01"}


def _walk_mp4_boxes(f, start, end, in_stsd=False):
    """Depth-first search of the box tree for the video sample entry; returns (width, height) or None."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        header = f.read(8)
        if len(header) < 8:
            return None
        size = struct.unpack(">I", header[:4])[0]
        btype = header[4:8]
        header_len = 8
        if size == 1:
            size = struct.unpack(">Q", f.read(8))[0]
            header_len = 16
        if size == 0:
            size = end - pos
        box_end = pos + size

        if in_stsd and btype in _VIDEO_SAMPLE_ENTRY_TYPES:
            # VisualSampleEntry: box header(8) + reserved(6) + data_ref_idx(2) + pre_defined(2)
            # + reserved(2) + pre_defined[3](12) = 24 bytes in, then width/height (2 uint16 BE).
            f.seek(pos + 8 + 6 + 2 + 2 + 2 + 12)
            dims = f.read(4)
            if len(dims) == 4:
                return struct.unpack(">HH", dims)
            return None
        if btype == b"stsd":
            result = _walk_mp4_boxes(f, pos + header_len + 8, box_end, in_stsd=True)
            if result:
                return result
        elif btype in _CONTAINER_BOXES:
            result = _walk_mp4_boxes(f, pos + header_len, box_end, in_stsd=in_stsd)
            if result:
                return result
        pos = box_end
    return None


def read_mp4_dims(video_path):
    """(width, height) of the encoded video stream, read from the MP4 box structure without ffprobe.
    Only box headers are read, so the cost is independent of the file size. None if unparseable."""
    try:
        with open(video_path, "rb") as f:
            return _walk_mp4_boxes(f, 0, os.path.getsize(video_path))
    except Exception:
        return None


def resolve_camera_meta(video_path):
    """Camera intrinsics and distortion of a recording from the FIXED_METADATA.json of its session directory.

    Returns {"fx","fy","cx","cy","k1","k2","k3","p1","p2"} (used as-is, not rescaled) or None if the metadata
    is missing, unparseable, or inconsistent with the video. The metadata's declared frame size is not
    trusted (it can be off by a factor of two while the intrinsics are right for the real size); instead the
    principal point must lie near the center of the actual encoded frame.
    """
    try:
        # one delivery spells the file name in lower case
        meta_path = next((p for p in (video_path.parents[2] / n for n in ("FIXED_METADATA.json", "fixed_metadata.json"))
                          if p.exists()), None)
        if meta_path is None:
            return None
        meta = json.loads(meta_path.read_text())
        cam = next((d for d in meta.get("device_extrinsics", []) if d.get("device_name") == "camera_front"), None)
        if cam is None:
            return None
        fx, fy, cx, cy = cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        actual = read_mp4_dims(video_path)
        if not actual:
            return None
        aw, ah = actual
        if not (0.3 * aw < cx < 0.7 * aw and 0.3 * ah < cy < 0.7 * ah):
            return None  # principal point not near the frame center: do not trust the calibration
        return {
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "k1": cam.get("k1", 0.0), "k2": cam.get("k2", 0.0), "k3": cam.get("k3", 0.0),
            "p1": cam.get("p1", 0.0), "p2": cam.get("p2", 0.0),
        }
    except Exception:
        return None


def extract_one(recording, fps, ffmpeg_threads=0):
    """Extract the frames of one recording job and prepare its intrinsics.

    `recording` is a job dict (video_path, out_dir, frames_dir, camera_meta, ...). It is completed with
    image_folder, fixed_intrinsics_str ("fx,fy,cx,cy,width,height" of the undistorted frames, or None for
    self-calibration), undistort_maps_path and, if undistortion failed, undistort_warning.
    Returns (recording, error); error is the ffmpeg stderr tail or None.
    """
    frames_dir = recording["frames_dir"]
    frames_dir.mkdir(parents=True, exist_ok=True)
    if not any(frames_dir.iterdir()):
        t0 = time.time()
        try:
            subprocess.run(
                # -threads before -i sets the decode parallelism (0 = ffmpeg picks)
                ["ffmpeg", "-y", "-threads", str(ffmpeg_threads), "-i", str(recording["video_path"]),
                 "-vf", f"fps={fps}", str(frames_dir / "frame_%05d.jpg")],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as e:
            return recording, e.stderr.decode(errors="replace")[-2000:]
        print(f"ffmpeg extraction for {recording['video_path'].name} took {time.time() - t0:.2f}s", flush=True)

    cam_meta = recording["camera_meta"]
    if cam_meta is None:
        recording["image_folder"] = str(frames_dir)
        recording["fixed_intrinsics_str"] = None
        return recording, None

    # The remap tables depend only on the resolution and the calibration, so they are computed from one frame's
    # shape and cached once per session (all recordings of a session share the calibration). The odometry
    # pipeline applies them in memory. Workers may race on the cache; both writes are atomic.
    session_dir = session_cache_dir(recording["out_dir"])
    session_dir.mkdir(parents=True, exist_ok=True)
    new_k_path = session_dir / "undistorted_intrinsics.json"
    maps_path = session_dir / "undistort_maps.npz"
    recording["image_folder"] = str(frames_dir)
    try:
        if not new_k_path.exists() or not maps_path.exists():
            first = cv2.imread(sorted(frames_dir.iterdir())[0].as_posix())
            h, w = first.shape[:2]
            map1, map2, roi, result = compute_undistort_maps(
                w, h,
                fx=cam_meta["fx"], fy=cam_meta["fy"], cx=cam_meta["cx"], cy=cam_meta["cy"],
                k1=cam_meta["k1"], k2=cam_meta["k2"], k3=cam_meta["k3"],
                p1=cam_meta["p1"], p2=cam_meta["p2"],
            )
            save_undistort_maps(str(maps_path), map1, map2, roi)
            tmp_k_path = new_k_path.with_name(new_k_path.name + f".tmp-{os.getpid()}-{threading.get_ident()}")
            tmp_k_path.write_text(json.dumps(result))
            tmp_k_path.replace(new_k_path)
        else:
            result = json.loads(new_k_path.read_text())
        recording["undistort_maps_path"] = str(maps_path)
        recording["fixed_intrinsics_str"] = (
            f"{result['fx']},{result['fy']},{result['cx']},{result['cy']},"
            f"{result['width']},{result['height']}"
        )
    except Exception:
        # undistortion failed (bad coefficients, corrupt frame, degenerate crop): fall back to the raw
        # frames with self-calibration instead of losing the recording
        recording["undistort_maps_path"] = None
        recording["fixed_intrinsics_str"] = None
        recording["undistort_warning"] = traceback.format_exc()[-2000:]
    return recording, None
