"""SL(4) pose graph (gtsam): one homography node per keyframe, between-factors for the relative constraints."""
import gtsam
import numpy as np
from gtsam import SL4, NonlinearFactorGraph, PriorFactorSL4, Values, noiseModel
from gtsam.symbol_shorthand import X


class PoseGraph:
    """Factor graph of SL(4) homographies, optimized with Levenberg-Marquardt."""

    def __init__(self):
        self.graph = NonlinearFactorGraph()
        self.values = Values()
        self.inner_submap_noise = noiseModel.Diagonal.Sigmas(0.05 * np.ones(15, dtype=float))
        self.intra_submap_noise = noiseModel.Diagonal.Sigmas(0.05 * np.ones(15, dtype=float))
        self.anchor_noise = noiseModel.Diagonal.Sigmas([1e-6] * 15)
        self.initialized_nodes = set()
        self.num_loop_closures = 0

    def add_homography(self, key, global_h):
        """Add a homography node with the initial value `global_h`; a key that exists is left unchanged."""
        key = X(key)
        if key in self.initialized_nodes:
            print(f"SL4 {key} already exists.")
            return
        self.values.insert(key, SL4(global_h))
        self.initialized_nodes.add(key)

    def add_between_factor(self, key1, key2, relative_h, noise):
        """Add a relative SL(4) constraint between two existing nodes."""
        key1 = X(key1)
        key2 = X(key2)
        if key1 not in self.initialized_nodes or key2 not in self.initialized_nodes:
            raise ValueError(f"Both poses {key1} and {key2} must exist before adding a factor.")
        self.graph.add(gtsam.BetweenFactorSL4(key1, key2, SL4(relative_h), noise))

    def add_prior_factor(self, key, global_h):
        """Pin an existing node to `global_h`."""
        key = X(key)
        if key not in self.initialized_nodes:
            raise ValueError(f"Trying to add prior factor for key {key} but it is not in the graph.")
        self.graph.add(PriorFactorSL4(key, SL4(global_h), self.anchor_noise))

    def get_homography(self, node_id):
        """Current 4x4 homography matrix of a node."""
        return self.values.atSL4(X(node_id)).matrix()

    def optimize(self):
        """Optimize all node values with Levenberg-Marquardt."""
        optimizer = gtsam.LevenbergMarquardtOptimizer(self.graph, self.values, gtsam.LevenbergMarquardtParams())
        print(f"Initial total error: {self.graph.error(self.values):.6f}")
        self.values = optimizer.optimize()

    def increment_loop_closure(self):
        self.num_loop_closures += 1

    def get_num_loops(self):
        return self.num_loop_closures
