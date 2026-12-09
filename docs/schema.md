# Ego-trajectory release format

`python -m natix_reality.ego.export` writes, under the trajectory root (`$TRAJ_ROOT`):

```
recordings.jsonl      one row per recording
<session>.zip         one zip per recording session; it holds the working data of the processing and, per placed or
                      depth-scaled recording, the released trajectory `<HH-MM-SS>.npz`
release_config.json   thresholds and counts that produced the export
```

A *recording* is one source video of about one minute. `<session>` is the dataset path of its session folder,
e.g. `Switzerland/2025-10-03/2025-10-03_28c38012-..._1`. Segments of five seconds are cut from the recordings
later and use the trajectory of their recording.

## `recordings.jsonl`

One JSON object per recording, always with these keys (`null` where a key does not apply).

| key | content |
|---|---|
| `recording` | path of the source video, relative to the dataset root |
| `status` | `placed`, `scaled`, `static` or `failed` (below) |
| `failure_reason` | why there is no trajectory; `null` unless `status` is `failed` |
| `scale` | meters per unit of the visual odometry (`slam_poses`); `null` unless placed or scaled |
| `scale_source` | `gps` (placed) or `depth` (scaled) |
| `n_keyframes` | number of keyframes of the visual odometry |
| `calibrated` | the recording's own camera calibration was used (otherwise a shared one) |
| `osm_region` | OSM extract used for the map matching (placed only) |
| `map_match_error_m` | `{"mean", "max"}` distance in meters between the trajectory and the map-matched route (placed only) |
| `checks` | `gps_length_ratio` (trajectory length / GPS track length), `max_speed_mps` (largest speed over a 5 s window), `depth_gps_ratio` and `depth_check` (`confirmed`, `ambiguous`, `contradicted`, `unavailable`; only for recordings whose GPS scale was cross-checked against the depth-based scale) |

**Status.** The statuses follow the steps of the ego-trajectory estimation:

| `status` | meaning | `poses` |
|---|---|---|
| `placed` | metric scale and position on the OSM road network from GPS | GPS/OSM-fused poses |
| `scaled` | no usable GPS scale: metric scale from monocular depth (about ±10 %), no position on the map | visual odometry scaled by `scale` |
| `static` | the vehicle barely moved (fewer than 4 keyframes and a GPS extent below 30 m) | none |
| `failed` | no usable trajectory | none |

`failure_reason` names the cause, for example `slam_jump` (position jump in the visual odometry), `too_few_keyframes`,
`no_calibration`, `scale_contradicted` (GPS and depth scale disagree strongly), `rerun_poses_mismatch`,
`processing_error` (the run itself failed) or `export_error`.

## `<HH-MM-SS>.npz`

Only for `placed` and `scaled` recordings.

| array | shape | content |
|---|---|---|
| `frame_ids` | (N,) | index of each keyframe in the 10 fps frame sequence of the recording (first frame = 1); the time of a keyframe is `(frame_id - 1) / extraction_fps` |
| `extraction_fps` | () | 10 |
| `poses` | (N, 4, 4) | poses of the front camera, translation in meters. `placed`: x is east and z is north in the UTM zone `utm_epsg`; `scaled`: an arbitrary world frame |
| `slam_poses` | (N, 4, 4) | the visual odometry before scaling (unit: arbitrary) |
| `route_wkt` | () | map-matched route as WKT linestring in the UTM zone (placed only) |
| `snapped` | (N, 2) | each keyframe snapped onto the route (placed only) |
| `utm_epsg` | () | EPSG code of the UTM zone of `poses` and `route_wkt` (placed only) |

The frame shared by two adjacent submaps of the visual odometry appears twice with the same `frame_id`; drop one of the
pair before computing velocities.
