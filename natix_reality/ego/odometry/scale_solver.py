"""Relative scale between two submaps."""
import numpy as np


def estimate_scale_pairwise(X, Y):
    """Scale that maps points X onto Y: the median ratio of their distances to the origin. X, Y: (N, 3)."""
    assert X.shape == Y.shape
    x_dists = np.linalg.norm(X, axis=1)
    y_dists = np.linalg.norm(Y, axis=1)
    return np.median(y_dists / x_dists)
