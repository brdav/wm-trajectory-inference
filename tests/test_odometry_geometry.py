"""Geometry helpers and loop-closure selection of the visual odometry. CPU only."""
import numpy as np
import pytest

from natix_reality.ego.odometry.geometry import depth_to_camera_points, invert_se3


def random_pose(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    return np.hstack([q, rng.normal(size=(3, 1))])


def test_invert_se3_is_the_inverse():
    rng = np.random.default_rng(0)
    poses = np.stack([random_pose(rng) for _ in range(4)])
    inverse = invert_se3(poses)
    homogeneous = np.concatenate([poses, np.tile([0, 0, 0, 1.0], (4, 1, 1))], axis=1)
    np.testing.assert_allclose(inverse @ homogeneous, np.tile(np.eye(4), (4, 1, 1)), atol=1e-12)


def test_invert_se3_accepts_4x4_and_3x4():
    pose = random_pose(np.random.default_rng(1))[None]
    full = np.concatenate([pose, [[[0, 0, 0, 1.0]]]], axis=1)
    np.testing.assert_array_equal(invert_se3(pose), invert_se3(full))


def test_camera_points_follow_the_pinhole_model():
    depth = np.full((1, 4, 6, 1), 2.0, dtype=np.float32)
    intrinsics = np.array([[[3.0, 0, 2.5], [0, 3.0, 1.5], [0, 0, 1]]], dtype=np.float32)
    points = depth_to_camera_points(depth, intrinsics)
    assert points.shape == (1, 4, 6, 3) and points.dtype == np.float32
    np.testing.assert_allclose(points[0, 1, 2], [(2 - 2.5) * 2 / 3, (1 - 1.5) * 2 / 3, 2.0], rtol=1e-6)


def test_camera_points_accept_depth_without_channel_axis():
    depth = np.random.default_rng(0).uniform(1, 5, size=(2, 3, 5)).astype(np.float32)
    intrinsics = np.tile(np.array([[2.0, 0, 2.0], [0, 2.0, 1.0], [0, 0, 1]], dtype=np.float32), (2, 1, 1))
    np.testing.assert_array_equal(depth_to_camera_points(depth, intrinsics),
                                  depth_to_camera_points(depth[..., None], intrinsics))


class FakeSubmap:
    def __init__(self, submap_id, vectors):
        self.id, self.vectors = submap_id, vectors

    def get_id(self):
        return self.id

    def get_all_retrieval_vectors(self):
        return self.vectors


class FakeMap:
    """Returns the score stored for each query vector: (score, detected submap, detected frame)."""

    def __init__(self, scores):
        self.scores = scores

    def retrieve_best_score_frame(self, vector, current_submap_id, ignore_last_submap=True):
        return self.scores[vector]


def test_loop_closure_is_the_best_match_below_the_threshold():
    torch = pytest.importorskip("torch")  # noqa: F841
    from natix_reality.ego.odometry.loop_closure import ImageRetrieval

    scores = {0: (0.9, 1, 3), 1: (0.4, 2, 5), 2: (0.7, 1, 1)}
    loop = ImageRetrieval.find_loop_closure(None, FakeMap(scores), FakeSubmap(7, [0, 1, 2]), max_similarity_thres=0.8)
    assert (loop.query_submap_id, loop.query_submap_frame) == (7, 1)
    assert (loop.detected_submap_id, loop.detected_submap_frame) == (2, 5)
    assert loop.similarity_score == 0.4


def test_no_loop_closure_when_nothing_is_below_the_threshold():
    pytest.importorskip("torch")
    from natix_reality.ego.odometry.loop_closure import ImageRetrieval

    scores = {0: (0.9, 1, 3), 1: (0.85, 2, 5)}
    loop = ImageRetrieval.find_loop_closure(None, FakeMap(scores), FakeSubmap(7, [0, 1]), max_similarity_thres=0.8)
    assert loop is None
