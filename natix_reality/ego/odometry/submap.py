"""A submap: the frames, poses and point clouds of one forward pass of the geometry model."""
import os
import re

import numpy as np


class Submap:
    """Per-frame data of one forward pass. Its frames are the pose-graph nodes submap_id + frame index.

    Loop-closure submaps hold the two frames of a loop-closure pair instead of a run of keyframes.
    """

    def __init__(self, submap_id):
        self.submap_id = submap_id
        self.poses = None                   # (S, 4, 4) world-to-camera, in the submap's own frame
        self.frames = None                  # (S, 3, H, W) model input images
        self.proj_mats = None               # (S, 4, 4) intrinsics K in the upper-left 3x3 block
        self.retrieval_vectors = None
        self.colors = None                  # (S, H, W, 3)
        self.conf = None                    # (S, H, W)
        self.conf_masks = None              # (S, H, W)
        self.conf_threshold = None
        self.pointclouds = None             # (S, H, W, 3)
        self.last_non_loop_frame_index = None
        self.frame_ids = None
        self.is_lc_submap = False
        self.img_names = []

    def set_lc_status(self, is_lc_submap):
        self.is_lc_submap = is_lc_submap

    def add_all_poses(self, poses):
        self.poses = poses

    def add_all_points(self, points, colors, conf, conf_threshold_percentile, proj_mats):
        """Store points, colors and confidences; the confidence threshold is the given percentile of `conf`."""
        self.pointclouds = points
        self.colors = colors
        self.conf = conf
        self.conf_threshold = np.percentile(self.conf, conf_threshold_percentile) + 1e-6
        self.proj_mats = proj_mats

    def set_img_names(self, img_names):
        self.img_names = img_names

    def add_all_frames(self, frames):
        self.frames = frames

    def get_lc_status(self):
        return self.is_lc_submap

    def get_id(self):
        return self.submap_id

    def get_conf_threshold(self):
        return self.conf_threshold

    def get_conf_masks_frame(self, index):
        return self.conf_masks[index]

    def get_frame_at_index(self, index):
        return self.frames[index, ...]

    def get_last_non_loop_frame_index(self):
        return self.last_non_loop_frame_index

    def get_img_names_at_index(self, index):
        return self.img_names[index]

    def get_all_frames(self):
        return self.frames

    def get_all_retrieval_vectors(self):
        return self.retrieval_vectors

    def get_all_poses(self):
        return self.poses

    def get_camera_matrices_world(self, graph):
        """(S, 4, 4) camera matrices of the frames in the world frame, from the optimized pose graph."""
        camera_matrices = []
        for index in range(len(self.poses)):
            homography_world = graph.get_homography(index + self.get_id())
            projection_mat = self.proj_mats[index] @ np.linalg.inv(homography_world)
            camera_matrices.append(projection_mat / projection_mat[-1, -1])
        return np.stack(camera_matrices, axis=0)

    def get_frame_pointcloud(self, pose_index):
        return self.pointclouds[pose_index]

    def set_frame_ids(self, file_paths):
        """Set the frame ids to the numbers (integer or decimal) in the file names; fails if one has none."""
        frame_ids = []
        for path in file_paths:
            filename = os.path.basename(path)
            match = re.search(r"\d+(?:\.\d+)?", filename)
            if match:
                frame_ids.append(float(match.group()))
            else:
                raise ValueError(f"No number found in image name: {filename}")
        self.frame_ids = frame_ids

    def set_last_non_loop_frame_index(self, last_non_loop_frame_index):
        self.last_non_loop_frame_index = last_non_loop_frame_index

    def set_all_retrieval_vectors(self, retrieval_vectors):
        self.retrieval_vectors = retrieval_vectors

    def set_conf_masks(self, conf_masks):
        self.conf_masks = conf_masks

    def get_frame_ids(self):
        return self.frame_ids

    def filter_data_by_confidence(self, data):
        return data[self.conf > self.conf_threshold]

    def get_points_in_world_frame(self, graph):
        """Confident points of all frames, transformed into the world frame by the optimized pose graph."""
        points_all = None
        for index in range(len(self.pointclouds)):
            homography = graph.get_homography(index + self.get_id())
            points = self.pointclouds[index]
            points_flat = points.reshape(-1, 3)
            points_homogeneous = np.hstack([points_flat, np.ones((points_flat.shape[0], 1))])
            points_transformed = (homography @ points_homogeneous.T).T
            points_transformed = (points_transformed[:, :3] / points_transformed[:, 3:]).reshape(points.shape)

            points_transformed = points_transformed[self.conf_masks[index] > self.conf_threshold]
            if index == 0:
                points_all = points_transformed
            else:
                points_all = np.vstack([points_all, points_transformed])
        return points_all

    def get_points_colors(self):
        """Colors of the confident points, matching the order of get_points_in_world_frame."""
        return self.filter_data_by_confidence(self.colors).reshape(-1, 3)
