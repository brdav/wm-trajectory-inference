# NATIX-Reality processing code

Code that turns driving videos into the signals of the NATIX-Reality dataset that are grounded in the real world:

| Step | Package | Output |
|---|---|---|
| Ego trajectory: visual odometry, scale and placement from GPS and OSM, depth-based scale, quality control | `natix_reality.ego` | `recordings.jsonl` and one zip per session ([docs/schema.md](docs/schema.md)) |
| Map images | `natix_reality.map_images` | one zip per session of 768x768 px images and an index |
| Road-topology descriptions | `natix_reality.road_topology` | descriptions in the text index of the map step |
| Aerial images | `natix_reality.aerial` | one zip per country folder and month and an index |

The matching of street-level anchor images is not part of this repository.

A *recording* is one source video of about one minute; a *segment* is a five-second piece of it. The processing
estimates one ego trajectory per recording; map and aerial images are made per segment at its start. The inputs are
the dataset (videos with their GPS logs and camera metadata) and a segment manifest, a parquet file with one row per
segment and a `source_video_path` column.

## Setup

**Container.** The GPU steps run in a container built from the [Dockerfile](Dockerfile): the NVIDIA PyTorch image plus
the dependencies of `pyproject.toml`, OpenCV built with CUDA (GPU optical flow for the keyframe selection), `osmium` and the
`map_matching_2` binary. The image holds no code; the job scripts import the package from the checkout (`PYTHONPATH`).

```
podman build -t vggtslam_image .
enroot import -o vggtslam_image.sqsh podman://vggtslam_image
```

On Clariden the image is registered as the Pyxis environment `vggtslam_env_ext`; the job scripts take another one from
`EDF_ENV`.

**Without the container.** `pip install -e ".[slam,torch,opencv]"` installs the package and its Python dependencies (the
forks of VGGT and SALAD are pinned to a commit). The system tools `ffmpeg`, `osmium-tool` and the
[`map_matching_2`](https://github.com/addy90/map-matching-2) binary must be on the `PATH`, and `torch` must match your CUDA.
On aarch64, install Depth Anything 3 as the Dockerfile does (`pip install --no-deps depth-anything-3==0.1.1` plus an empty
`pycolmap` module). The extras: `slam` (visual odometry), `torch`, `opencv`, `dev` (pytest, ruff).

**Model weights.** `python -m natix_reality.weights` downloads, with checksums, the SALAD checkpoint and the DINOv2
repository (pinned commit) and weights into `$TORCH_HOME`, and the Depth Anything 3 models into `$HF_HOME`. Run it once
where there is internet access; compute nodes may have none. A copy of the first set is in
`/capstor/store/cscs/swissai/ab036/checkpoints/torch_hub`, the default `TORCH_HOME` of the job scripts.

**OSM extracts.** The GPS step and the map images read one OSM extract per country or US state:
`python -m natix_reality.osm.download_extracts --out_dir <dir>` (once, and for every new country).

Dataset paths are in `natix_reality/paths.py` and can be overridden with environment variables of the same name.

## Running

All job scripts are in `slurm/`; submit them from the root of the checkout. Every step is resumable.

| Step | Command |
|---|---|
| Ego trajectory 1: visual odometry, GPS and OSM, packs the sessions | `sbatch slurm/ego_trajectory.sbatch` |
| Ego trajectory 2-5: quality control, depth-based scale, export | `sbatch slurm/ego_scale.sbatch` |
| Map images 1: prepare the OSM regions (and `slurm/places.sbatch` for the city names and roundabouts) | `sbatch slurm/osm_prepare.sbatch` |
| Map images 2 and road-topology descriptions | `sbatch slurm/map_images.sbatch` |
| Aerial images 1: download the orthophoto tiles | `sbatch slurm/aerial_fetch.sbatch` |
| Aerial images 2: render the crops | `sbatch slurm/aerial_images.sbatch` |

The header of each script lists its options. To try a few recordings, point `TRAJ_ROOT` and `SAMPLE_MANIFEST` at a scratch
folder and a small manifest (see `slurm/ego_trajectory.sbatch`).

### Ego trajectory

1. **Visual odometry** (`ego.batch`): frames at 10 fps are undistorted with the calibration of the recording, keyframes are
   chosen by optical-flow disparity, Depth Anything 3 predicts poses and depth for overlapping submaps of 16 keyframes, and
   a pose graph chains them (`ego.odometry`). The trajectory has the correct shape but an arbitrary scale.
2. **Scale and placement from GPS and OSM** (`ego.gps_osm`): a similarity fit to the GPS fixes gives the scale, the GPS track
   is map-matched to the OSM road network, and the trajectory is aligned to the matched route.
3. **Quality control** (`ego.quality`): routes every recording to its scale source (GPS, depth cross-check, depth) or marks it
   static or failed. All thresholds are in `natix_reality/config.py`.
4. **Depth-based scale** (`ego.depth_scale`, `ego.integrate_depth_scale`) for recordings without a usable GPS scale.
5. **Export** (`ego.export`): `recordings.jsonl` and the trajectories of the placed and scaled recordings, see
   [docs/schema.md](docs/schema.md).

Working files of the steps are written under `$TRAJ_ROOT` (`_pipeline/` has the run log, the quality table and the
logs); the release files go to `$RELEASE_ROOT` (default `$TRAJ_ROOT/release`).

## Repository layout

```
natix_reality/
  config.py        every threshold of the processing
  paths.py         dataset and output locations
  segments.py      reading the segment manifest
  weights.py       downloads the pretrained models
  ego/             visual odometry (odometry/), GPS and OSM (gps_osm/), quality control, depth scale, export
  osm/             OSM extract download, regions
  map_images/      map rendering and the per-segment driver
  road_topology/   rule-based descriptions from OSM
  aerial/          orthophoto sources, tile cache, crops (LICENSES.md lists the sources)
slurm/             job scripts
pyproject.toml     package, dependencies (extras), pytest and ruff settings
Dockerfile         container image
docs/schema.md     release format of the ego trajectories
tests/             CPU tests: python -m pytest tests
```

## Tests

`python -m pytest tests` runs the CPU tests (synthetic data, a few seconds). Changes to the visual odometry, the GPS
step or the renderers need a run on a few recordings before and after; `tests/compare_results.py` compares the working
`result.npz` of two runs.

## License

The code is released under the MIT license ([LICENSE](LICENSE)). Third-party notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The licenses of the orthophoto sources are in
[natix_reality/aerial/LICENSES.md](natix_reality/aerial/LICENSES.md); OpenStreetMap data is © OpenStreetMap contributors
(ODbL).
