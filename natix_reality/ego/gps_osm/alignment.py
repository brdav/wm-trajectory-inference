"""Scale and placement of the ego trajectory from GPS and OpenStreetMap.

The odometry trajectory has no metric scale or geographic placement. `align_trajectory_to_roads` gives it both
in a decoupled second stage: a planar similarity fit to the paired GPS fixes yields scale, heading and
translation, then map matching and a rigid ICP fit alternate to place the trajectory on the OSM road network.
Only similarity and rigid transforms are applied to the whole trajectory, so its shape never changes.
"""
import os

import numpy as np

from natix_reality.config import CHECKS


def _umeyama_similarity(src, dst):
    """Similarity transform (rotation R, translation t, scale) mapping src (N,2) onto dst (N,2) (Umeyama)."""
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src0, dst0 = src - mu_src, dst - mu_dst
    cov = dst0.T @ src0
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(src.shape[1])
    if np.linalg.det(cov) < 0:
        D[-1, -1] = -1.0
    R = U @ D @ Vt
    var_src = (src0 ** 2).sum() / src0.shape[0]
    scale = (S * np.diag(D)).sum() / (src0.shape[0] * var_src)
    t = mu_dst - scale * R @ mu_src
    return R, t, scale


def match_gps_to_frames(frame_ids, extraction_fps, gps, max_dt=CHECKS.gps_pairing_max_dt_s):
    """Pair keyframes one-to-one with GPS fixes by elapsed time, closest pairs first, within `max_dt` seconds.

    One-to-one because GPS fixes are sparser than keyframes: pairing every keyframe with its nearest fix would
    pull several consecutive keyframes onto the same point and distort the trajectory instead of correcting it.
    Returns a dict: keyframe index -> (easting, northing, accuracy_m).
    """
    video_time_s = (np.asarray(frame_ids, dtype=float) - 1.0) / extraction_fps
    dt = np.abs(video_time_s[:, None] - gps["elapsed_s"][None, :])  # (n_keyframes, n_gps)

    pairs = np.argwhere(dt <= max_dt)
    pairs = pairs[np.argsort(dt[pairs[:, 0], pairs[:, 1]])]

    matches = {}
    used_frames, used_gps = set(), set()
    for i, j in pairs:
        i, j = int(i), int(j)
        if i in used_frames or j in used_gps:
            continue
        used_frames.add(i)
        used_gps.add(j)
        matches[i] = (gps["easting"][j], gps["northing"][j], gps["accuracy_m"][j])
    return matches


def _rotation_between_vectors(a, b):
    """The minimal rotation mapping the direction of a onto that of b (Rodrigues' formula: axis a x b, no twist)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # a and b are opposite: any axis perpendicular to a gives a valid 180 degree flip
        perp = np.eye(3)[np.argmin(np.abs(a))]
        axis = np.cross(a, perp)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))


def relevel_to_global_down(rotations, translations):
    """Rotate the trajectory about the origin so the mean camera-down axis (rotations[:, :, 1]; x right, y down,
    z forward) maps onto world +y. The ground plane is then the (x, z) plane."""
    global_down = rotations[:, :, 1].mean(axis=0)
    global_down /= np.linalg.norm(global_down)
    R_level = _rotation_between_vectors(global_down, np.array([0.0, 1.0, 0.0]))
    releveled_rot = np.einsum("ij,njk->nik", R_level, rotations)
    releveled_trans = translations @ R_level.T
    return releveled_rot, releveled_trans


def _rigid_align_2d(src, dst):
    """Rotation + translation (no scale) mapping src (N,2) onto dst (N,2), via Kabsch."""
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src0, dst0 = src - mu_src, dst - mu_dst
    cov = dst0.T @ src0
    U, _, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(cov) < 0:
        D[-1, -1] = -1.0
    R = U @ D @ Vt
    t = mu_dst - R @ mu_src
    return R, t


def _nearest_on_line(points_xy, line):
    """Each point's nearest position on `line` (a shapely LineString).

    Unlike map_match._snap_points_to_line this ignores the travel direction: the ICP correspondence step works on
    a placement that may still be offset or rotated from the line, where a monotonic arc-length constraint is
    not yet meaningful."""
    from shapely.geometry import Point

    out = np.empty_like(points_xy)
    for k, (x, y) in enumerate(points_xy):
        s = line.project(Point(x, y))
        p = line.interpolate(s)
        out[k] = [p.x, p.y]
    return out


def _icp_rigid_to_line(points_xy, line, R_init, t_init, max_iters, rot_tol_deg, trans_tol_m):
    """Rigid ICP of points onto a line: repeatedly take each point's nearest point on `line` and refit the best
    rotation + translation (Kabsch), starting from (R_init, t_init) and stopping when a step is below the
    tolerances.

    Scale is never fitted: with unpaired nearest-point correspondences a free scale has a spurious optimum that
    shrinks everything toward the line, whatever the true scale. A good start (the caller's current placement,
    not the identity) matters because the loop can otherwise settle in a wrong local optimum.
    """
    R_cur, t_cur = R_init, t_init
    for _ in range(max_iters):
        transformed = points_xy @ R_cur.T + t_cur
        corr = _nearest_on_line(transformed, line)
        R_step, t_step = _rigid_align_2d(transformed, corr)
        center = transformed.mean(axis=0)
        shift = float(np.linalg.norm((center @ R_step.T + t_step) - center))
        rot_deg = np.degrees(np.arctan2(R_step[1, 0], R_step[0, 0]))
        R_cur = R_step @ R_cur
        t_cur = (R_step @ t_cur[:, None]).flatten() + t_step
        if abs(rot_deg) < rot_tol_deg and shift < trans_tol_m:
            break
    return R_cur, t_cur


def _runs(mask):
    """Contiguous index ranges [start, end) where mask is True."""
    runs, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _detect_primary_leg(translations, rotations, min_reverse_run=5):
    """Mask of the longest part of the trajectory that never moves backward.

    A frame interval is reversing when the displacement points against the camera's facing direction; runs of at
    least `min_reverse_run` such intervals (shorter ones are noise during near-zero motion) are excluded
    together with their end frames. Map matching cannot represent a reversal, so the placement is fitted on the
    longest remaining leg only; the transform still applies to the whole trajectory because it is rigid. Without
    a reversal the mask covers every frame.

    Returns (mask, reverse_spans), reverse_spans being the excluded (start, end) frame ranges.
    """
    xz = translations[:, [0, 2]]
    forward_xz = rotations[:, [0, 2], 2]
    forward_xz = forward_xz / np.linalg.norm(forward_xz, axis=1, keepdims=True)

    disp = np.diff(xz, axis=0)
    disp_norm = np.linalg.norm(disp, axis=1)
    fwd_avg = forward_xz[:-1] + forward_xz[1:]
    fwd_avg = fwd_avg / np.linalg.norm(fwd_avg, axis=1, keepdims=True)
    dot = np.einsum("ij,ij->i", disp, fwd_avg) / np.maximum(disp_norm, 1e-9)

    is_reverse_interval = dot < 0
    reverse_runs = [(s, e) for s, e in _runs(is_reverse_interval) if (e - s) >= min_reverse_run]

    exclude = np.zeros(len(translations), dtype=bool)
    reverse_spans = []
    for s, e in reverse_runs:
        # interval i connects frames i and i+1, so a reversing run [s, e) excludes frames [s, e]
        exclude[s:e + 1] = True
        reverse_spans.append((s, e + 1))

    legs = _runs(~exclude)
    if not legs:
        return np.ones(len(translations), dtype=bool), reverse_spans

    def leg_length(s, e):
        return float(np.linalg.norm(np.diff(xz[s:e], axis=0), axis=1).sum()) if e - s > 1 else 0.0

    best_s, best_e = max(legs, key=lambda se: leg_length(*se))
    mask = np.zeros(len(translations), dtype=bool)
    mask[best_s:best_e] = True
    return mask, reverse_spans


class _RoadNetwork:
    """The road network around one recording: the crop (centre, radius) is fixed up front and the network
    is built per profile on demand (map_match.build_network caches within network_dir)."""

    def __init__(self, center_lat, center_lon, buffer_m, to_utm, network_dir, region_pbf_path):
        self.center_lat, self.center_lon, self.buffer_m, self.to_utm = center_lat, center_lon, buffer_m, to_utm
        self.network_dir, self.region_pbf_path = network_dir, region_pbf_path

    def build(self, **kwargs):
        """(prepared_dir, edges), see map_match.build_network (kwargs: profile)."""
        from natix_reality.ego.gps_osm.map_match import build_network
        return build_network(self.center_lat, self.center_lon, self.buffer_m, self.to_utm, self.network_dir,
                             region_pbf_path=self.region_pbf_path, **kwargs)


def _apply_2d_transform(R2, t2, scale, rotations, translations):
    """Scale, then rotate and translate the whole trajectory in the ground plane (x, z of the leveled frame)."""
    R = np.eye(3)
    R[[0, 0, 2, 2], [0, 2, 0, 2]] = [R2[0, 0], R2[0, 1], R2[1, 0], R2[1, 1]]
    t = np.zeros(3)
    t[[0, 2]] = t2
    return np.einsum("ij,njk->nik", R, rotations), scale * (translations @ R.T) + t


def _select_region(center_lat, center_lon, buffer_m, to_utm, network_dir, region_pbf_path, fallback_region_pbf_path):
    """The region extract that has roads near the GPS fixes: the given one, else the first fallback that does.

    Returns (_RoadNetwork over that extract, region_used); region_used is None if none had roads (the network
    is then the given region's empty crop)."""
    net = _RoadNetwork(center_lat, center_lon, buffer_m, to_utm, network_dir, region_pbf_path)
    _, probe_edges = net.build()
    if probe_edges:
        return net, region_pbf_path
    if not fallback_region_pbf_path:
        return net, None
    candidates = ([fallback_region_pbf_path] if isinstance(fallback_region_pbf_path, (str, os.PathLike))
                  else list(fallback_region_pbf_path))
    for i, candidate_path in enumerate(candidates):
        print(f"align_trajectory_to_roads: no roads found near the GPS fixes in "
              f"{region_pbf_path if i == 0 else candidates[i - 1]} -- retrying "
              f"against fallback region extract {candidate_path} in case the recording is filed "
              f"under the wrong country.")
        candidate_dir = os.path.join(network_dir, f"fallback_region_{i}")
        os.makedirs(candidate_dir, exist_ok=True)
        candidate_net = _RoadNetwork(center_lat, center_lon, buffer_m, to_utm, candidate_dir, candidate_path)
        _, probe_edges = candidate_net.build()
        if probe_edges:
            return candidate_net, candidate_path
    print(f"align_trajectory_to_roads: no roads found in any fallback region extract "
          f"either ({candidates}) -- keeping the labeled region's (empty) crop.")
    return net, None


def _match_gps_route(net, gps_en_leg, gps_elapsed_leg, to_wgs84, to_utm, map_match_fallback_error_m):
    """Step 2: map-match the raw GPS track against the road network.

    Returns (gps_matched_line, prepared_dir, network_profile): the "car" profile unless its result looks bad and
    the "manual_drivable" network does better."""
    from natix_reality.ego.gps_osm.map_match import run_map_match

    prepared_dir, _ = net.build()
    network_profile = "car"
    _, dev_car, gps_matched_line = run_map_match(
        gps_en_leg, gps_elapsed_leg, prepared_dir, to_wgs84, to_utm, net.network_dir)
    mean_err_car = float(np.nanmean(dev_car)) if dev_car is not None else np.inf
    if gps_matched_line is None or mean_err_car > map_match_fallback_error_m:
        # the car profile's access filtering can exclude the road actually driven (e.g. tram or bus lanes);
        # switch to the weaker manual_drivable network only if it measurably does better
        print(f"align_trajectory_to_roads: car-profile raw-GPS map-match looked bad (mean "
              f"deviation {mean_err_car:.2f}m{'' if gps_matched_line is not None else ', no match'}"
              f") -- retrying against a manual/drivable-only network in case car-profile's own "
              f"access filtering excluded the correct road.")
        prepared_dir_fb, _ = net.build(profile="manual_drivable")
        _, dev_fb, gps_matched_line_fb = run_map_match(
            gps_en_leg, gps_elapsed_leg, prepared_dir_fb, to_wgs84, to_utm, net.network_dir)
        mean_err_fb = float(np.nanmean(dev_fb)) if dev_fb is not None else np.inf
        if gps_matched_line_fb is not None and mean_err_fb < mean_err_car:
            print(f"align_trajectory_to_roads: manual/drivable-only fallback did better "
                  f"(mean deviation {mean_err_fb:.2f}m vs {mean_err_car:.2f}m) -- using it for "
                  f"the rest of this recording.")
            prepared_dir, gps_matched_line, network_profile = prepared_dir_fb, gps_matched_line_fb, "manual_drivable"
        else:
            print(f"align_trajectory_to_roads: manual/drivable-only fallback didn't improve on "
                  f"the car-profile result (mean deviation "
                  f"{mean_err_fb:.2f}m{'' if gps_matched_line_fb is not None else ', no match'}) "
                  f"-- keeping the car-profile result.")
    return gps_matched_line, prepared_dir, network_profile


def _refine_placement(net, prepared_dir, network_profile, R_cur, t_cur, full_xz_scaled_leg, video_time_s_leg,
                      to_wgs84, to_utm, max_iters, icp_max_iters, rot_tol_deg, trans_tol_m, patience):
    """Step 3: alternate map matching and ICP on the primary leg, starting from the placement (R_cur, t_cur).

    Each iteration is scored before its correction is applied: the placement it started from is map-matched
    afresh and scored by the mean distance of the points to the matched route (as map_match_error_mean_m). The
    best-scoring placement is returned, not the last. Stops when the correction is negligible or the best score
    has not improved for `patience` iterations. Returns (R, t, prepared_dir)."""
    from natix_reality.ego.gps_osm.map_match import _snap_points_to_line, run_map_match

    best = None  # (mean_err, iteration, R, t)
    no_improve = 0
    for iteration in range(max_iters):
        placed = full_xz_scaled_leg @ R_cur.T + t_cur
        center_en = placed.mean(axis=0)
        prepared_dir, _ = net.build(profile=network_profile)

        traj_path_len = float(np.linalg.norm(np.diff(placed, axis=0), axis=1).sum())
        _, _, cur_matched_line = run_map_match(
            placed, video_time_s_leg, prepared_dir, to_wgs84, to_utm, net.network_dir)
        if cur_matched_line is None:
            print(f"align_trajectory_to_roads: iteration {iteration}: map-matching returned "
                  f"an empty/aborted match on the leg -- stopping refinement here (keeping the "
                  f"best fit found so far).")
            break

        _, dev_pre = _snap_points_to_line(placed, cur_matched_line)
        mean_err = float(np.nanmean(dev_pre))
        improved = best is None or mean_err < best[0]
        if improved:
            best = (mean_err, iteration, R_cur.copy(), t_cur.copy())
            no_improve = 0
        else:
            no_improve += 1

        length_ratio = cur_matched_line.length / traj_path_len
        print(f"align_trajectory_to_roads: iteration {iteration}: center=({center_en[0]:.1f},"
              f"{center_en[1]:.1f}) leg path length={traj_path_len:.1f}m vs. matched route "
              f"length={cur_matched_line.length:.1f}m (ratio={length_ratio:.2f}), mean "
              f"deviation={mean_err:.2f}m{'' if improved else f' (no improvement x{no_improve})'}")

        # `placed` already includes the current placement, so ICP starts from the identity
        R_new, t_new = _icp_rigid_to_line(placed, cur_matched_line, np.eye(2), np.zeros(2),
                                           max_iters=icp_max_iters, rot_tol_deg=rot_tol_deg,
                                           trans_tol_m=trans_tol_m)
        rot_deg = np.degrees(np.arctan2(R_new[1, 0], R_new[0, 0]))
        shift_mag = float(np.linalg.norm(center_en @ R_new.T + t_new - center_en))
        print(f"align_trajectory_to_roads: iteration {iteration}: ICP step "
              f"rotation={rot_deg:.3f}deg, net shift at centroid={shift_mag:.3f}m")

        R_cur = R_new @ R_cur
        t_cur = (R_new @ t_cur[:, None]).flatten() + t_new

        if abs(rot_deg) < rot_tol_deg and shift_mag < trans_tol_m:
            print(f"align_trajectory_to_roads: converged after {iteration + 1} iteration(s)")
            break
        if no_improve >= patience:
            print(f"align_trajectory_to_roads: stopping after {patience} iterations without "
                  f"improvement (best mean deviation {best[0]:.2f}m at iteration {best[1]})")
            break
    else:
        print(f"align_trajectory_to_roads: WARNING reached max_iters={max_iters} without "
              "stopping via either convergence or patience -- the returned trajectory may still "
              "be misaligned; increase max_iters.")

    if best is not None and best[1] != iteration:
        print(f"align_trajectory_to_roads: using outer iteration {best[1]}'s placement "
              f"(mean deviation {best[0]:.2f}m) instead of the last-run iteration {iteration}'s -- "
              f"it scored better.")
    if best is not None:
        _, _, R_cur, t_cur = best
    return R_cur, t_cur, prepared_dir


def align_trajectory_to_roads(rotations, translations, frame_ids, extraction_fps, gps, network_dir,
                               osm_region_pbf_path, max_dt=0.5, max_iters=50, rot_tol_deg=0.02,
                               trans_tol_m=0.02, map_buffer_margin_m=100.0, fallback_region_pbf_path=None,
                               icp_max_iters=30, patience=2, map_match_fallback_error_m=8.0,
                               max_plausible_speed_mps=45.0):
    """Scale and place the ego trajectory in the world from GPS and OSM, without changing its shape.

    Only a uniform scale and a rotation + translation in the ground plane are applied. Steps:

      1. Keyframes are paired one-to-one with GPS fixes by elapsed time (`match_gps_to_frames`) and a planar
         similarity fit gives scale, heading and translation. This is the only place scale is estimated; it
         is fixed afterwards.
      2. The raw GPS track is map-matched to the OSM road network and the GPS-covered part of the trajectory
         is aligned to the matched route by a rigid ICP fit, starting from step 1's rotation and translation.
      3. Map matching and alignment alternate: the trajectory is map-matched from its current placement and
         aligned to that route, until the correction is negligible or the fit stops improving. The iteration
         with the smallest distance to its matched route is kept.

    Steps 2 and 3 fit only the longest part that never moves backward (`_detect_primary_leg`), since map
    matching cannot represent reversing; the final transform applies to the whole trajectory, which is
    map-matched in full at the end.

    Raises ValueError for the expected precondition failures (fewer than 2 keyframes paired with a GPS fix,
    implausible GPS-derived scale, no roads near the fixes, no usable raw-GPS route); fusion.py maps their
    messages to statuses.

    osm_region_pbf_path: pre-downloaded OSM region extract (natix_reality/osm/download_extracts.py) the road
        network is cropped from.
    fallback_region_pbf_path: one path or a list tried in order if the region has no roads near the fixes
        (recordings are sometimes filed under the wrong country; see natix_reality/osm/regions.py).
    max_dt: max seconds between a keyframe and a GPS fix to pair them.
    max_iters / patience: cap on step 3's iterations / stop after this many without improvement.
    icp_max_iters, rot_tol_deg, trans_tol_m: ICP iteration cap and convergence tolerances.
    map_buffer_margin_m: margin added to the network crop radius.
    map_match_fallback_error_m: retry the raw-GPS map match on the "manual_drivable" network above this mean
        deviation, and keep it only if it does better.
    max_plausible_speed_mps: reject a step 1 fit implying a larger trajectory than this speed allows, before
        the expensive map matching.

    Returns (fused_rot, fused_trans, scale, matches, matched_line, snapped, region_used, network_profile).
    matched_line / snapped are a fresh map match of the FULL trajectory at its final placement (None if no
    route was found). region_used is the extract that had roads near the fixes. network_profile is "car" or
    "manual_drivable".
    """
    from pyproj import Transformer

    from natix_reality.ego.gps_osm.map_match import run_map_match

    rotations, translations = relevel_to_global_down(rotations, translations)
    matches = match_gps_to_frames(frame_ids, extraction_fps, gps, max_dt=max_dt)
    if len(matches) < 2:
        raise ValueError(
            f"Only {len(matches)} keyframe(s) matched to a GPS fix within {max_dt}s; "
            "need at least 2 to estimate scale."
        )

    # step 1: similarity fit to the paired GPS fixes
    idx = np.array(sorted(matches))
    R2, t2, scale = _umeyama_similarity(translations[idx][:, [0, 2]], np.array([matches[i][:2] for i in idx]))
    _, aligned_trans = _apply_2d_transform(R2, t2, scale, rotations, translations)

    video_time_s = (np.asarray(frame_ids, dtype=float) - 1.0) / extraction_fps
    to_wgs84 = Transformer.from_crs(gps["utm_crs"], "EPSG:4326", always_xy=True)
    to_utm = Transformer.from_crs("EPSG:4326", gps["utm_crs"], always_xy=True)
    os.makedirs(network_dir, exist_ok=True)

    primary_leg_mask, reverse_spans = _detect_primary_leg(translations, rotations)
    if reverse_spans:
        span_desc = ", ".join(f"{video_time_s[s]:.1f}-{video_time_s[e - 1]:.1f}s" for s, e in reverse_spans)
        print(f"align_trajectory_to_roads: detected {len(reverse_spans)} reverse-gear segment(s) "
              f"at [{span_desc}] -- restricting step 2/seed ICP/outer-loop fitting to the longest "
              f"non-reversing leg ({int(primary_leg_mask.sum())}/{len(primary_leg_mask)} frames); "
              f"the final result is still map-matched against the full trajectory.")

    # Network crop: centred on the raw GPS fixes (unlike a possibly badly fit trajectory), with a radius covering
    # both the fixes and the whole aligned trajectory, else map matching can be forced onto a wrong nearby road.
    gps_en = np.stack([gps["easting"], gps["northing"]], axis=1)
    gps_center_en = gps_en.mean(axis=0)
    crop_center_lon, crop_center_lat = to_wgs84.transform(*gps_center_en)
    gps_radius_m = float(np.linalg.norm(gps_en - gps_center_en, axis=1).max())
    traj_radius_m = float(np.linalg.norm(aligned_trans[:, [0, 2]] - gps_center_en, axis=1).max())

    # reject an implausible fit before the expensive OSM crop and map matching
    video_duration_s = float(video_time_s.max() - video_time_s.min())
    max_plausible_radius_m = video_duration_s * max_plausible_speed_mps + map_buffer_margin_m
    if traj_radius_m > max_plausible_radius_m:
        implied_speed_mps = traj_radius_m / video_duration_s if video_duration_s > 0 else float("inf")
        raise ValueError(
            f"implausible GPS-derived scale ({scale:.1f}x) from {len(matches)} matched "
            f"keyframe(s): implies a trajectory radius of {traj_radius_m:.0f}m within a "
            f"{video_duration_s:.1f}s recording (~{implied_speed_mps:.1f} m/s average, vs. the "
            f"{max_plausible_speed_mps:.0f} m/s plausibility bound) -- refusing to map-match."
        )

    net, region_used = _select_region(
        crop_center_lat, crop_center_lon, max(gps_radius_m, traj_radius_m) + map_buffer_margin_m, to_utm,
        network_dir, osm_region_pbf_path, fallback_region_pbf_path)
    if region_used is None:
        # distinct from "raw-GPS map-match unavailable" below: no road network at all near the fixes
        raise ValueError(
            f"no roads found near the GPS fixes in {osm_region_pbf_path} or any fallback region "
            f"({fallback_region_pbf_path})"
        )

    # step 2: restricted to the primary leg's time window (fixes during or after an excluded reversal would
    # contaminate the matched route)
    leg_lo_t = float(video_time_s[primary_leg_mask].min())
    leg_hi_t = float(video_time_s[primary_leg_mask].max())
    gps_leg_mask = (gps["elapsed_s"] >= leg_lo_t) & (gps["elapsed_s"] <= leg_hi_t)
    gps_en_leg, gps_elapsed_leg = gps_en[gps_leg_mask], gps["elapsed_s"][gps_leg_mask]

    extract_mask = np.zeros(len(frame_ids), dtype=bool)
    gps_matched_line = None
    network_profile = "car"
    prepared_dir = None
    if len(gps_en_leg) >= 2:
        gps_matched_line, prepared_dir, network_profile = _match_gps_route(
            net, gps_en_leg, gps_elapsed_leg, to_wgs84, to_utm, map_match_fallback_error_m)
        # keyframes inside an excluded reversal must not enter the ICP fit either
        extract_mask = ((video_time_s >= gps_elapsed_leg.min()) & (video_time_s <= gps_elapsed_leg.max())
                         & primary_leg_mask)

    if gps_matched_line is None or extract_mask.sum() < 10:
        # no weaker fallback: this precondition failure is reported as such
        raise ValueError(
            f"raw-GPS map-match unavailable (matched_line="
            f"{'found' if gps_matched_line is not None else 'none'}, "
            f"{int(extract_mask.sum())} points in GPS-covered extract, need >= 10) -- cannot "
            "ICP-refine placement against the real route the GPS traces out."
        )

    print(f"align_trajectory_to_roads: raw-GPS map match found a route "
          f"({gps_matched_line.length:.1f}m) -- ICP-refining the GPS-covered segment onto it "
          f"before iterating on the full trajectory.")
    # start ICP from step 1's (R2, t2), not the identity
    R_cur, t_cur = _icp_rigid_to_line(scale * translations[extract_mask][:, [0, 2]], gps_matched_line, R2, t2,
                                       max_iters=icp_max_iters, rot_tol_deg=rot_tol_deg, trans_tol_m=trans_tol_m)

    # step 3: alternate map matching and ICP
    R_cur, t_cur, prepared_dir = _refine_placement(
        net, prepared_dir, network_profile, R_cur, t_cur,
        (scale * translations[:, [0, 2]])[primary_leg_mask], video_time_s[primary_leg_mask],
        to_wgs84, to_utm, max_iters, icp_max_iters, rot_tol_deg, trans_tol_m, patience)

    aligned_rot, aligned_trans = _apply_2d_transform(R_cur, t_cur, scale, rotations, translations)

    # fitting used only the primary leg; this pass over the FULL trajectory (reversal included) gives the
    # returned route and per-point snaps
    snapped, _, matched_line = run_map_match(
        aligned_trans[:, [0, 2]], video_time_s, prepared_dir, to_wgs84, to_utm, net.network_dir)

    return aligned_rot, aligned_trans, scale, matches, matched_line, snapped, region_used, network_profile
