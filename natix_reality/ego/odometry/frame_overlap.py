"""Keyframe selection: a frame becomes a keyframe once the tracked features moved enough since the last one."""
import cv2
import numpy as np


class FrameTracker:
    """Tracks corner features of the last keyframe with Lucas-Kanade optical flow."""

    def __init__(self):
        self.last_kf = None
        self.kf_pts = None
        self.kf_gray = None

    def initialize_keyframe(self, image):
        self.last_kf = image
        self.kf_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.kf_pts = cv2.goodFeaturesToTrack(
            self.kf_gray,
            maxCorners=1000,
            qualityLevel=0.01,
            minDistance=8,
            blockSize=7,
        )

    def compute_disparity(self, image, min_disparity):
        """Return True (and make `image` the new keyframe) if the mean feature displacement since the last
        keyframe exceeds `min_disparity` pixels, or if too few features can be tracked."""
        if self.last_kf is None or self.kf_pts is None or len(self.kf_pts) < 10:
            self.initialize_keyframe(image)
            return True

        curr_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.kf_gray, curr_gray, self.kf_pts, None,
            winSize=(21, 21), maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        status = status.flatten()
        good_kf = self.kf_pts[status == 1]
        good_next = next_pts[status == 1]
        if len(good_kf) < 10:
            self.initialize_keyframe(image)
            return True

        mean_disparity = np.mean(np.linalg.norm(good_next - good_kf, axis=1))
        if mean_disparity > min_disparity:
            self.initialize_keyframe(image)
            return True
        return False
