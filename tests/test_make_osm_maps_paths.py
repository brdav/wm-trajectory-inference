"""Recording paths and release-zip loading of natix_reality/map_images/run.py."""
import io
import zipfile

import numpy as np
import pytest

try:
    from natix_reality.map_images import run as mm
except Exception as e:                      # heavy deps (cv2, scipy, pyarrow) missing or broken in this env
    pytest.skip(f"map_images.run not importable: {e}", allow_module_level=True)


def test_recording_path_gives_session_and_time_folder():
    rec = "Japan/2026-06-24/2026-06-24_abc_3/12-17-14/FRONT_FOLDER/FRONT_2026-06-24_12-17-14.mp4"
    assert mm.recording_files(rec) == ("Japan/2026-06-24/2026-06-24_abc_3", "12-17-14")
    us = "United States/Oregon/2025-08-30/2025-08-30_d09c_3/15-19-06/FRONT_FOLDER/FRONT_2025-08-30_15-19-06.mp4"
    assert mm.recording_files(us)[0] == "United States/Oregon/2025-08-30/2025-08-30_d09c_3"


def test_load_trajectory_reads_the_member_of_the_session_zip(tmp_path):
    buf = io.BytesIO()
    np.savez(buf, poses=np.eye(4)[None], utm_epsg=np.asarray(32632))
    (tmp_path / "Switzerland").mkdir()
    with zipfile.ZipFile(tmp_path / "Switzerland" / "s1.zip", "w") as zf:
        zf.writestr("08-49-52.npz", buf.getvalue())
    npz = mm.load_trajectory(str(tmp_path), "Switzerland/s1", "08-49-52")
    assert int(npz["utm_epsg"]) == 32632 and npz["poses"].shape == (1, 4, 4)
    assert mm.load_trajectory(str(tmp_path), "Switzerland/s1", "09-00-00") is None
    assert mm.load_trajectory(str(tmp_path), "Switzerland/missing", "08-49-52") is None
