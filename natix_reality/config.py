"""The thresholds of the processing, in one place.

Every number here is a design choice of the dataset that the paper reports; the modules read them from these
objects instead of defining their own. Change a value and the whole pipeline follows.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SlamParams:
    """Visual odometry (natix_reality.ego.odometry): settings shared by every recording."""
    da3_checkpoint: str = "depth-anything/DA3-GIANT-1.1"  # local dir or Hugging Face repo id
    ref_view_strategy: str = "middle"                    # how DA3 picks the reference view of a submap
    submap_size: int = 16                                # new frames per submap, excluding overlap/loop-closure frames
    overlapping_window_size: int = 2                     # frames shared between consecutive submaps
    min_disparity: float = 25.0                          # minimum mean optical-flow disparity to take a keyframe
    conf_threshold: float = 25.0                         # percentage of lowest-confidence points to filter out
    lc_thres: float = 0.95                               # image-retrieval threshold for loop closures, [0, 1]
    lc_min_match_score: float = 0.95                     # minimum reprojection match ratio to keep a loop closure


@dataclass(frozen=True)
class TrajectoryChecks:
    """Quality control of the ego trajectory of a recording (natix_reality.ego.quality)."""
    gps_pairing_max_dt_s: float = 0.5        # a keyframe is paired with the GPS fix closest in time, within this
    min_keyframes: int = 4                   # fewer: the visual odometry failed (or the vehicle is static)
    jump_ratio: float = 50.0                 # a step this many times the typical step is a jump
    run_ratio: float = 10.0                  # ... or `run_len` consecutive steps above this ratio
    run_len: int = 6
    speed_window_s: float = 5.0              # window of the implied-speed check
    max_speed_mps: float = 50.0              # 180 km/h: a GPS scale implying more is rejected
    max_gps_length_ratio: float = 1.5        # trajectory length / GPS track length above this: GPS scale rejected
    length_ratio_min: float = 0.8            # a length ratio outside [min, max], or a mean map-matching error above
    length_ratio_max: float = 1.25           # `max_map_match_error_m`, sends the recording to the depth cross-check
    max_map_match_error_m: float = 10.0
    static_max_gps_extent_m: float = 30.0    # < min_keyframes keyframes and a GPS extent below this: static
    min_gps_length_m: float = 30.0           # below this the GPS track is jitter-dominated: no length ratio


@dataclass(frozen=True)
class GpsAlignment:
    """Placement of the trajectory with GPS and OSM (natix_reality.ego.gps_osm.alignment)."""
    max_iters: int = 50                      # alternations of map matching and alignment
    patience: int = 2                        # stop after this many without a closer fit to the matched route
    icp_max_iters: int = 30                  # iterations of one rigid fit
    rot_tol_deg: float = 0.02                # convergence: rotation and shift below these
    trans_tol_m: float = 0.02
    map_buffer_margin_m: float = 100.0       # margin added to the radius of the road-network crop
    map_match_fallback_error_m: float = 8.0  # above this mean error the raw GPS is matched on the manual network
    max_plausible_speed_mps: float = 45.0    # a fit implying a longer path than this speed allows is refused
    min_reverse_run: int = 5                 # consecutive backward steps that end the primary leg


@dataclass(frozen=True)
class DepthCrossCheck:
    """Cross-check of a GPS scale against the depth-based scale (natix_reality.ego.export)."""
    agree: tuple = (0.8, 1.25)               # depth/GPS scale ratio counted as agreement (depth scale is about +-10 %)
    clear: tuple = (1 / 1.5, 1.5)            # outside this the two scales clearly contradict each other
    min_frames: int = 5                      # a depth scale from fewer frames cannot contradict
    max_rel_iqr: float = 0.25                # per-frame scale spread (IQR / median) above this: noisy


@dataclass(frozen=True)
class DepthScale:
    """Depth-based scale of a recording without a usable GPS scale (natix_reality.ego.depth_scale)."""
    model: str = "depth-anything/DA3METRIC-LARGE"
    max_depth_m: float = 80.0                # farther points are ignored
    bottom_crop_fraction: float = 0.85       # ignore the bottom 15 % of the image (the hood)
    min_frames: int = 1                      # usable frames needed for a scale
    n_frames: int = 50                       # keyframes per recording to compare depth on
    pcd_stride: int = 3                      # every Nth point of the dense cloud of the odometry is used


@dataclass(frozen=True)
class MapImages:
    """Map images and road-topology descriptions (natix_reality.map_images, natix_reality.road_topology)."""
    resolution_m_per_px: float = 0.5
    horizon_s: float = 5.0                   # length of the path drawn on the map
    max_per_recording: int = 100             # images per recording at most
    max_mean_deviation_m: float = 6.0        # a segment is skipped if the mean ...
    max_max_deviation_m: float = 12.0        # ... or the maximum distance to the map-matched path is above this


@dataclass(frozen=True)
class AerialImages:
    """Aerial images (natix_reality.aerial)."""
    resolution_m_per_px: float = 0.5
    max_missing_fraction: float = 0.2        # a crop with more uncovered pixels gets no image


SLAM = SlamParams()
CHECKS = TrajectoryChecks()
DEPTH_CHECK = DepthCrossCheck()
GPS_ALIGNMENT = GpsAlignment()
DEPTH_SCALE = DepthScale()
MAP_IMAGES = MapImages()
AERIAL_IMAGES = AerialImages()
