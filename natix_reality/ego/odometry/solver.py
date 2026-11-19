"""SLAM solver: runs the backend on a submap, finds loop closures and builds the SL(4) pose graph."""
import time

import numpy as np
import torch
from termcolor import colored
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map

from natix_reality.ego.odometry import da3_ray_pose_patch
from natix_reality.ego.odometry.frame_overlap import FrameTracker
from natix_reality.ego.odometry.geometry import Accumulator
from natix_reality.ego.odometry.graph import PoseGraph
from natix_reality.ego.odometry.intrinsics_lock import IntrinsicsLock
from natix_reality.ego.odometry.loop_closure import ImageRetrieval
from natix_reality.ego.odometry.map import GraphMap
from natix_reality.ego.odometry.scale_solver import estimate_scale_pairwise
from natix_reality.ego.odometry.submap import Submap


class Solver:
    """State of the SLAM of one recording: the submap map, the pose graph and the loop-closure retrieval.

    Node ids of the pose graph are submap_id + frame index; a submap's id is the id of its first node.
    """

    def __init__(self,
                 init_conf_threshold: float,  # percentage of lowest-confidence points to filter out
                 lc_thres: float = 0.80,
                 overlapping_window_size: int = 1,
                 fixed_intrinsics: np.ndarray = None,
                 fixed_intrinsics_size: tuple = None):
        self.init_conf_threshold = init_conf_threshold
        self.overlapping_window_size = overlapping_window_size
        self.intrinsics_lock = IntrinsicsLock(fixed_intrinsics, fixed_intrinsics_size)

        self.flow_tracker = FrameTracker()
        self.map = GraphMap()
        self.graph = PoseGraph()
        # The map that loop-closure retrieval searches. With shared intrinsics the pipeline runs all forward
        # passes before adding any submap to `self.map` (which must hold only committed submaps, see add_edge),
        # so it points this at a separate map that receives every submap right after its forward pass.
        self.retrieval_map = self.map

        self.image_retrieval = ImageRetrieval()
        self.current_working_submap = None
        # Next free submap id, tracked apart from `self.map` because add_points may run long after
        # run_predictions (shared intrinsics).
        self._next_submap_id = 0

        self.lc_thres = lc_thres

        self.backend_timer = Accumulator()
        self.loop_closure_timer = Accumulator()

    def add_edge(self, submap_id_curr, frame_id_curr, submap_id_prev=None, frame_id_prev=None,
                 is_loop_closure=False, overlap=1):
        """Add the pose-graph nodes and factors of the submap `submap_id_curr`.

        The first submap gets a prior on its first node. Any other submap is chained to `submap_id_prev` by a
        between-factor on the shared frames, with a relative scale estimated from their point clouds.

        overlap: number of consecutive frames shared between the previous and the current submap
        (frame_id_prev - overlap + 1 + k <-> frame_id_curr + k for k in range(overlap)); 1 for loop closures.
        """
        assert not (is_loop_closure and submap_id_prev is None), "Loop closure must have a previous submap"
        current_submap = self.map.get_submap(submap_id_curr)
        H_w_submap = np.eye(4)
        if submap_id_prev is not None:
            # frame_id_prev/frame_id_curr denote the last shared pair; the first shared pair (k=0) is the
            # anchor that seeds the new submap's global pose.
            anchor_frame_prev = frame_id_prev - overlap + 1
            overlapping_node_id_prev = submap_id_prev + anchor_frame_prev

            # scale between the submaps, pooled over every shared frame
            prior_submap = self.map.get_submap(submap_id_prev)

            t1_parts, t2_parts = [], []
            for k in range(overlap):
                curr_idx = frame_id_curr + k
                prev_idx = anchor_frame_prev + k

                current_conf = current_submap.get_conf_masks_frame(curr_idx)
                prior_conf = prior_submap.get_conf_masks_frame(prev_idx)
                good_mask = ((prior_conf > prior_submap.get_conf_threshold())
                             * (current_conf > prior_submap.get_conf_threshold()))
                good_mask = good_mask.reshape(-1)

                if np.sum(good_mask) < 100:
                    print(colored("Not enough overlapping points to estimate scale factor, "
                                  "using a less restrictive mask", "red"))
                    good_mask = (prior_conf > prior_submap.get_conf_threshold()).reshape(-1)
                    if np.sum(good_mask) < 100:  # loop-closure frames may have too few points
                        good_mask = (prior_conf > 0).reshape(-1)

                P_temp = np.linalg.inv(prior_submap.proj_mats[prev_idx]) @ current_submap.proj_mats[curr_idx]
                current_points = current_submap.get_frame_pointcloud(curr_idx).reshape(-1, 3)[good_mask]
                t1_parts.append((P_temp[0:3, 0:3] @ current_points.T).T)
                t2_parts.append(prior_submap.get_frame_pointcloud(prev_idx).reshape(-1, 3)[good_mask])

            t1 = np.concatenate(t1_parts, axis=0)
            t2 = np.concatenate(t2_parts, axis=0)
            scale_factor = estimate_scale_pairwise(t1, t2)
            print(colored("scale factor", "green"), scale_factor)
            H_scale = np.diag((scale_factor, scale_factor, scale_factor, 1.0))

            # first camera of the new submap in the world frame
            H_overlap_prior_overlap_current = (np.linalg.inv(prior_submap.proj_mats[anchor_frame_prev])
                                               @ current_submap.proj_mats[frame_id_curr] @ H_scale)
            H_w_submap = self.graph.get_homography(overlapping_node_id_prev) @ H_overlap_prior_overlap_current

            if not is_loop_closure:
                self.graph.add_homography(submap_id_curr + frame_id_curr, H_w_submap)

            # constraint between the submaps
            self.graph.add_between_factor(overlapping_node_id_prev, submap_id_curr + frame_id_curr,
                                          H_overlap_prior_overlap_current, self.graph.intra_submap_noise)


        else:
            assert (submap_id_curr == 0 and frame_id_curr == 0), "First added node must be submap 0 frame 0"
            self.graph.add_homography(submap_id_curr + frame_id_curr, H_w_submap)
            self.graph.add_prior_factor(submap_id_curr + frame_id_curr, H_w_submap)

        # a loop closure only constrains the two submaps to each other
        if is_loop_closure:
            return

        # nodes and between-factors along the frames of the submap
        world_to_cam = current_submap.get_all_poses()
        for index, pose in enumerate(world_to_cam):
            if index == 0:
                continue

            H_inner = world_to_cam[index-1] @ np.linalg.inv(pose)
            current_node = self.graph.get_homography(submap_id_curr + index - 1) @ H_inner

            self.graph.add_homography(submap_id_curr + index, current_node)
            self.graph.add_between_factor(submap_id_curr + index - 1, submap_id_curr + index, H_inner,
                                          self.graph.inner_submap_noise)

        # With overlap > 1, frames 1..overlap-1 of the current submap are the same images as the following
        # frames of the previous submap. Each such pair gets a between-factor like the anchor pair, so the drift
        # between the two independent solves is measured on more than one frame.
        if submap_id_prev is not None and overlap > 1:
            for k in range(1, overlap):
                curr_idx = frame_id_curr + k
                prev_idx = anchor_frame_prev + k
                H_overlap_k = (np.linalg.inv(prior_submap.proj_mats[prev_idx])
                               @ current_submap.proj_mats[curr_idx] @ H_scale)
                self.graph.add_between_factor(submap_id_prev + prev_idx, submap_id_curr + curr_idx, H_overlap_k,
                                              self.graph.intra_submap_noise)

    def add_points(self, pred_dict):
        """Add the submap of a prediction (from run_predictions) to the map and the pose graph, together with
        the submap of its loop closure, if one was kept.

        pred_dict holds numpy arrays: "extrinsic" (S, 3, 4), "intrinsic" (S, 3, 3), "depth" (S, H, W, 1),
        "depth_conf" (S, H, W), "images" (S, 3, H, W), "detected_loops", and "_submap", the Submap the
        prediction belongs to.
        """
        # With shared intrinsics every run_predictions runs before any add_points, so the working submap is
        # taken from the prediction instead of from the last run_predictions.
        self.current_working_submap = pred_dict["_submap"]
        images = pred_dict["images"]  # (S, 3, H, W)
        extrinsics_cam = pred_dict["extrinsic"]  # (S, 3, 4)
        intrinsics_cam = pred_dict["intrinsic"]  # (S, 3, 3)

        detected_loops = pred_dict["detected_loops"]

        depth_map = pred_dict["depth"]  # (S, H, W, 1)
        conf = pred_dict["depth_conf"]  # (S, H, W)

        world_points = unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam)

        colors = (images.transpose(0, 2, 3, 1) * 255).astype(np.uint8)  # (S, H, W, 3)
        cam_to_world = closed_form_inverse_se3(extrinsics_cam)  # (S, 4, 4)

        K_4x4 = np.tile(np.eye(4), (cam_to_world.shape[0], 1, 1))
        K_4x4[:, :3, :3] = intrinsics_cam
        world_to_cam = np.linalg.inv(cam_to_world)

        submap_id_prev = self.map.get_largest_key(ignore_loop_closure_submaps=True)
        submap_id_curr = self.current_working_submap.get_id()
        frame_id_curr = 0
        frame_id_prev = None
        if submap_id_prev is not None:
            frame_id_prev = self.map.get_latest_submap(ignore_loop_closure_submaps=True).get_last_non_loop_frame_index()

        self.current_working_submap.add_all_poses(world_to_cam)
        self.current_working_submap.add_all_points(world_points, colors, conf, self.init_conf_threshold, K_4x4)
        self.current_working_submap.set_conf_masks(conf)
        self.map.add_submap(self.current_working_submap)

        self.add_edge(submap_id_curr, frame_id_curr, submap_id_prev, frame_id_prev, is_loop_closure=False,
                      overlap=self.overlapping_window_size)

        # a loop closure becomes a 2-frame submap, connected to the query submap and to the detected one
        for loop in detected_loops:
            assert loop.query_submap_id == self.current_working_submap.get_id()

            cam_to_world_lc = closed_form_inverse_se3(pred_dict["extrinsic_lc"])
            K_4x4_lc = np.tile(np.eye(4), (2, 1, 1))
            K_4x4_lc[:, :3, :3] = pred_dict["intrinsic_lc"]
            world_to_cam_lc = np.linalg.inv(cam_to_world_lc)
            depth_map_lc = pred_dict["depth_lc"]  # (2, H, W, 1)
            conf_lc = pred_dict["depth_conf_lc"]  # (2, H, W)

            world_points_lc = unproject_depth_map_to_point_map(
                depth_map_lc, pred_dict["extrinsic_lc"], pred_dict["intrinsic_lc"])

            lc_submap_num = (self.map.get_largest_key()
                             + self.map.get_latest_submap().get_last_non_loop_frame_index() + 1)
            print(f"Creating new Loop closure submap with id {lc_submap_num}")
            lc_submap = Submap(lc_submap_num)
            lc_submap.set_lc_status(True)
            lc_submap.add_all_frames(pred_dict["frames_lc"])
            lc_submap.set_frame_ids(pred_dict["frames_lc_names"])
            lc_submap.set_last_non_loop_frame_index(1)

            lc_submap.add_all_poses(world_to_cam_lc)
            lc_colors = (np.transpose(pred_dict["frames_lc"].cpu().numpy(), (0, 2, 3, 1)) * 255).astype(np.uint8)
            lc_submap.add_all_points(world_points_lc, lc_colors, conf_lc, self.init_conf_threshold, K_4x4_lc)
            lc_submap.set_conf_masks(conf_lc)
            self.map.add_submap(lc_submap)

            self.add_edge(lc_submap_num, 0, loop.query_submap_id, loop.query_submap_frame, is_loop_closure=False)
            self.add_edge(loop.detected_submap_id, loop.detected_submap_frame, lc_submap_num, 1, is_loop_closure=True)

    def run_predictions(self, image_names, backend, max_loops, frame_cache=None):
        """Run the backend on the keyframes of one submap, look for a loop closure and return the predictions.

        Returns the backend output as numpy arrays (batch dimension removed), plus "_submap" (the new Submap),
        "detected_loops" and, for a kept loop closure, the "*_lc" arrays of its frame pair. Call add_points with
        the result to put it into the map.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        known_intrinsics = self.intrinsics_lock.get_backend_lock()
        t1 = time.time()
        with self.backend_timer:
            predictions = backend.infer_submap(
                image_names, device, known_intrinsics=known_intrinsics, frame_cache=frame_cache)
        # "images" keeps its leading batch dimension of 1 until the numpy conversion below (torch's squeeze
        # tolerates a different size, numpy's does not)
        images = predictions["images"].squeeze(0)
        print(f"Loaded, preprocessed, and ran backend inference on {len(image_names)} images in "
              f"{time.time() - t1:.2f} seconds")
        print(f"Preprocessed images shape: {images.shape}")

        new_pcd_num = self._next_submap_id

        print(f"Creating new submap with id {new_pcd_num}")
        t1 = time.time()
        new_submap = Submap(new_pcd_num)
        new_submap.add_all_frames(images)
        new_submap.set_frame_ids(image_names)
        new_submap.set_last_non_loop_frame_index(images.shape[0] - 1)
        new_submap.set_all_retrieval_vectors(self.image_retrieval.get_all_submap_embeddings(new_submap))
        new_submap.set_img_names(image_names)

        self.current_working_submap = new_submap
        predictions["_submap"] = new_submap
        print(f"Created new submap in {time.time() - t1:.2f} seconds")

        predictions_lc = None
        with self.loop_closure_timer:
            detected_loops = self.image_retrieval.find_loop_closures(
                self.retrieval_map, new_submap, max_loop_closures=max_loops, max_similarity_thres=self.lc_thres)
        loop_closure_frame_names = []
        if len(detected_loops) > 0:
            print(colored("detected_loops", "yellow"), detected_loops)
            retrieved_frames = self.retrieval_map.get_frames_from_loops(detected_loops)
            retrieved_submap = self.retrieval_map.get_submap(detected_loops[0].detected_submap_id)
            loop_closure_frame_names = [
                new_submap.get_img_names_at_index(detected_loops[0].query_submap_frame),
                retrieved_submap.get_img_names_at_index(detected_loops[0].detected_submap_frame),
            ]
            with torch.no_grad():
                predictions_lc = backend.infer_loop_closure_pair(
                    query_frame=new_submap.get_frame_at_index(detected_loops[0].query_submap_frame),
                    query_frame_path=loop_closure_frame_names[0],
                    retrieved_frame=retrieved_frames[0],
                    retrieved_frame_path=loop_closure_frame_names[1],
                    device=device,
                    known_intrinsics=known_intrinsics,
                )

        predictions["detected_loops"] = detected_loops

        if predictions_lc is not None:
            match_score = predictions_lc["match_score"]
            if match_score < 0.95:
                print(colored("Loop closure match score too low, skipping loop closure", "red"))
                predictions_lc = None
                predictions["detected_loops"] = []
                # the pair's forward pass was captured for the joint refit; drop it with the loop closure
                da3_ray_pose_patch.discard_last_capture()
            else:
                self.graph.increment_loop_closure()
                predictions["extrinsic_lc"] = predictions_lc["extrinsic_lc"]
                predictions["intrinsic_lc"] = predictions_lc["intrinsic_lc"]
                predictions["depth_lc"] = predictions_lc["depth_lc"]
                predictions["depth_conf_lc"] = predictions_lc["depth_conf_lc"]
                predictions["intrinsic_lc_locked_internally"] = predictions_lc["intrinsic_lc_locked_internally"]

        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor) and key != "target_tokens":
                predictions[key] = predictions[key].float().cpu().numpy().squeeze(0)  # drop the batch dimension

        if predictions_lc is not None:
            predictions["frames_lc"] = predictions_lc["frames_lc"][0:2, ...]
            predictions["frames_lc_names"] = loop_closure_frame_names

        if self.intrinsics_lock.is_active:
            # A backend that locked K internally already returns a consistent K and R; otherwise K is
            # overridden after the fact.
            if not predictions.get("intrinsics_locked_internally", False):
                predictions["intrinsic"] = self.intrinsics_lock.apply(
                    predictions["intrinsic"], actual_hw=predictions["depth"].shape[1:3])

            if "intrinsic_lc" in predictions and not predictions.get("intrinsic_lc_locked_internally", False):
                predictions["intrinsic_lc"] = self.intrinsics_lock.apply(
                    predictions["intrinsic_lc"], actual_hw=predictions["depth_lc"].shape[1:3])

        # Reserve the ids of this submap's frames and, for a loop closure, of its 2 frames, for when add_points
        # runs (see _next_submap_id).
        self._next_submap_id = new_pcd_num + images.shape[0] + (2 if predictions_lc is not None else 0)

        return predictions
