"""Settings of the visual odometry. Kept apart from pipeline.py because that module imports torch, and the
batch driver must set its thread-count environment variables before torch is first imported."""
from dataclasses import dataclass


@dataclass
class SlamParams:
    """Settings shared by every recording of a run. The defaults are the production settings."""
    da3_checkpoint: str = "depth-anything/DA3-GIANT-1.1"  # local dir or Hugging Face repo id
    ref_view_strategy: str = "middle"                    # how DA3 picks the reference view of a submap
    submap_size: int = 16                                # new frames per submap, excluding overlap/loop-closure frames
    overlapping_window_size: int = 2                     # frames shared between consecutive submaps
    min_disparity: float = 25.0                          # minimum mean optical-flow disparity to take a keyframe
    conf_threshold: float = 25.0                         # percentage of lowest-confidence points to filter out
    lc_thres: float = 0.95                               # image-retrieval threshold for loop closures, [0, 1]
    lc_min_match_score: float = 0.95                     # minimum reprojection match ratio to keep a loop closure
