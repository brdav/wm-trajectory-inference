"""result.npz round trip (natix_reality/ego/results.py). CPU only."""
import json

import numpy as np
import pytest

from natix_reality.ego.results import load_result_npz, save_result_npz


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def test_slam_only_round_trip(tmp_path):
    n = 5
    R = np.stack([rot_z(0.1 * i) for i in range(n)])
    T = np.stack([[i, 0.5 * i, 0.0] for i in range(n)])
    save_result_npz(tmp_path / "result.npz", np.arange(1, n + 1), R, T, 10.0, "v.mp4")
    r = load_result_npz(tmp_path / "result.npz")
    np.testing.assert_allclose(r["slam_rotations"], R, atol=1e-12)
    np.testing.assert_allclose(r["slam_translations"], T)
    assert r["extraction_fps"] == 10.0 and r["video"] == "v.mp4"
    assert r["fused_rotations"] is None and r["metric_scale"] is None and r["gps_fusion_info"] is None


def test_fusion_fields(tmp_path):
    n = 4
    R = np.stack([np.eye(3)] * n)
    T = np.arange(n * 3, dtype=float).reshape(n, 3)
    info = {"status": "ok", "map_match_error_mean_m": 2.5}
    save_result_npz(tmp_path / "r.npz", np.arange(1, n + 1), R, T, 10.0, "v.mp4",
                    fused_rotations=R, fused_translations=2 * T, gps_fusion_info=info)
    r = load_result_npz(tmp_path / "r.npz")
    np.testing.assert_allclose(r["fused_translations"], 2 * T)
    assert r["gps_fusion_info"] == info
    assert r["metric_scale"] is None


def test_metric_scale_fields_added_by_integration(tmp_path):
    """The depth-based metric scale is appended to an existing result.npz by integrate_depth_scale."""
    n = 4
    R = np.stack([np.eye(3)] * n)
    T = np.arange(n * 3, dtype=float).reshape(n, 3)
    save_result_npz(tmp_path / "r.npz", np.arange(1, n + 1), R, T, 10.0, "v.mp4")
    poses = np.tile(np.eye(4), (n, 1, 1))
    with np.load(tmp_path / "r.npz") as data:
        fields = dict(data)
    np.savez(tmp_path / "r.npz", **fields, metric_scale=np.asarray(1.7), metric_poses=poses,
             metric_scale_json=np.asarray(json.dumps({"n_frames_used": 9})))
    r = load_result_npz(tmp_path / "r.npz")
    assert r["metric_scale"] == 1.7 and r["metric_scale_info"] == {"n_frames_used": 9}
    np.testing.assert_allclose(r["metric_poses"], poses)


def test_point_cloud_round_trip(tmp_path):
    """The PCD written for the depth-based scale is read back by the depth-scale stage."""
    pytest.importorskip("torch")                       # the module of write_pcd imports torch
    from natix_reality.ego.depth_scale import read_pcd_xyz
    from natix_reality.ego.odometry.map import write_pcd

    xyz = np.random.default_rng(0).normal(size=(50, 3)) * 10
    write_pcd(tmp_path / "p.pcd", xyz, np.full((50, 3), 0.5))
    np.testing.assert_array_equal(read_pcd_xyz(tmp_path / "p.pcd", 1), xyz.astype(np.float32))
    np.testing.assert_array_equal(read_pcd_xyz(tmp_path / "p.pcd", 3), xyz.astype(np.float32)[::3])
