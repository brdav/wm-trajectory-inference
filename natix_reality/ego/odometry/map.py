"""Collection of submaps: retrieval of loop-closure candidates and export of poses and points."""
import numpy as np
import torch

from natix_reality.ego.odometry.geometry import decompose_camera


class GraphMap:
    """The submaps of one recording, keyed by the id of their first pose-graph node."""

    def __init__(self):
        self.submaps = dict()
        self.non_lc_submap_ids = []

    def get_num_submaps(self):
        return len(self.submaps)

    def add_submap(self, submap):
        """Register a submap. Idempotent by id: with shared intrinsics a submap is registered once for
        loop-closure retrieval and again when its pose-graph data is attached."""
        submap_id = submap.get_id()
        already_present = submap_id in self.submaps
        self.submaps[submap_id] = submap
        if not submap.get_lc_status() and not already_present:
            self.non_lc_submap_ids.append(submap_id)

    def get_largest_key(self, ignore_loop_closure_submaps=False):
        """Largest submap id, or None if the map is empty."""
        if len(self.submaps) == 0:
            return None
        if ignore_loop_closure_submaps:
            return max(key for key, submap in self.submaps.items() if not submap.get_lc_status())
        return max(self.submaps.keys())

    def get_submap(self, id):
        return self.submaps[id]

    def get_latest_submap(self, ignore_loop_closure_submaps=False):
        return self.get_submap(self.get_largest_key(ignore_loop_closure_submaps))

    def retrieve_best_score_frame(self, query_vector, current_submap_id, ignore_last_submap=True):
        """Frame whose retrieval embedding is closest to `query_vector` (L2 distance, lower is better).

        Returns (score, submap id, frame index within that submap). The query's own submap, loop-closure
        submaps and, with `ignore_last_submap`, the latest regular submap are skipped.
        """
        overall_best_score = 1000
        overall_best_submap_id = 0
        overall_best_frame_index = 0
        for submap_key in sorted(self.submaps.keys()):
            if submap_key == current_submap_id:
                continue
            if self.non_lc_submap_ids and ignore_last_submap and submap_key == self.non_lc_submap_ids[-1]:
                continue
            submap = self.submaps[submap_key]
            if submap.get_lc_status():
                continue
            scores = [torch.linalg.norm(embedding - query_vector).item()
                      for embedding in submap.get_all_retrieval_vectors()]
            best_score_id = np.argmin(scores)
            best_score = scores[best_score_id]
            if best_score < overall_best_score:
                overall_best_score = best_score
                overall_best_submap_id = submap_key
                overall_best_frame_index = best_score_id

        return overall_best_score, overall_best_submap_id, overall_best_frame_index

    def get_loop_frame(self, loop):
        """The frame of the earlier submap that a loop closure matched."""
        return self.submaps[loop.detected_submap_id].get_frame_at_index(loop.detected_submap_frame)

    def ordered_submaps_by_key(self):
        for k in sorted(self.submaps):
            yield self.submaps[k]

    def get_all_camera_matrices(self, graph):
        """(N, 4, 4) camera matrices of every frame of every regular submap, in submap order."""
        cam_mats = []
        for submap in self.ordered_submaps_by_key():
            if submap.get_lc_status():
                continue
            cam_mats.append(submap.get_camera_matrices_world(graph))
        return np.vstack(cam_mats)

    def get_all_poses_and_frame_ids(self, graph):
        """Frame ids, rotations (N, 3, 3) and translations (N, 3) of the optimized trajectory."""
        all_poses = self.get_all_camera_matrices(graph)
        frame_ids, rotations, translations = [], [], []
        seen_frame_ids = set()
        count = 0
        for submap in self.ordered_submaps_by_key():
            if submap.get_lc_status():
                continue
            for frame_id in submap.get_frame_ids():
                pose = all_poses[count]
                count += 1
                # With an overlap, a submap starts with frames its predecessor already contains (same image,
                # solved again). Keeping the copies would make the time-ordered sequence jump backward at
                # every submap boundary, which breaks the chronological GPS matching downstream.
                if frame_id in seen_frame_ids:
                    continue
                seen_frame_ids.add(frame_id)
                _, rotation_matrix, t, _ = decompose_camera(pose)
                frame_ids.append(float(frame_id))
                rotations.append(rotation_matrix)
                translations.append(t)
        return np.array(frame_ids), np.stack(rotations), np.stack(translations)

    def write_points_to_file(self, graph, file_name):
        """Write the confident points of all submaps, in the world frame and with their colors, to a point cloud."""
        pcd_all = []
        colors_all = []
        for submap in self.ordered_submaps_by_key():
            pcd = submap.get_points_in_world_frame(graph)
            pcd_all.append(pcd.reshape(-1, 3))
            colors_all.append(submap.get_points_colors())
        write_pcd(file_name, np.concatenate(pcd_all, axis=0), np.concatenate(colors_all, axis=0))


def write_pcd(path, xyz, colors):
    """Write a binary PCD file (fields x y z rgb, float32 each; the color is packed as 0x00RRGGBB).

    xyz: (N, 3) positions; colors: (N, 3) in [0, 1], or in [0, 255] if the maximum exceeds 1."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    colors = np.asarray(colors, dtype=np.float64)
    if colors.max() > 1.0:
        colors = colors / 255.0
    channels = np.clip(np.rint(colors * 255.0), 0, 255).astype(np.uint32)
    rgb = (channels[:, 0] << 16) | (channels[:, 1] << 8) | channels[:, 2]
    data = np.empty((len(xyz), 4), dtype=np.float32)
    data[:, :3] = xyz
    data[:, 3] = rgb.view(np.float32)
    header = ("# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F F\n"
              f"COUNT 1 1 1 1\nWIDTH {len(xyz)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(xyz)}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())
