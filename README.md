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

The GPU steps run in a container built from the [Dockerfile](Dockerfile): the NVIDIA PyTorch image, the dependencies of
`pyproject.toml`, `osmium` and `map_matching_2`. The image holds no code; the job scripts import the package from the
checkout.

```
podman build -t natix_reality .
enroot import -o natix_reality.sqsh podman://natix_reality
```

On some systems `enroot import` exits with status 1 after it has written the file, because the cleanup of its podman step
fails; the squashfs file is complete, so check that it exists before looking for an error.

Register the squashfs file as a Pyxis environment, `~/.edf/natix_reality.toml` (the job scripts use that name unless
`EDF_ENV` says otherwise):

```
image = "/path/to/natix_reality.sqsh"
mounts = ["/path/to/storage"]            # everything the job reads and writes: DATA_ROOT and the checkout
```

Without a container, `pip install -e ".[slam,torch]"` installs the package, plus `pip install --no-deps "dinov2 @ git+https://github.com/facebookresearch/dinov2.git@7764ea0f912e53c92e82eb78a2a1631e92725fc8"` (the Dockerfile has the
pinned line), with `ffmpeg`, `osmium-tool` and the
[`map_matching_2`](https://github.com/addy90/map-matching-2) binary on the `PATH` (the Dockerfile shows the aarch64
workaround for Depth Anything 3).

## Configuration

Everything lives under one folder, `DATA_ROOT` (default `data/` in the directory you work from):

```
data/
  dataset/            input: the videos with their GPS logs and camera metadata
  segments.parquet    input: the segment manifest
  osm_extracts/       step 1: OpenStreetMap extracts
  trajectories/       step 2: working output of the ego trajectory (per-session zips, run log, quality control)
  release/            step 2: the released trajectories (recordings.jsonl and one zip per session)
  osm_prepared/       step 3: the extracts converted for rendering, city names and roundabouts
  map_images/         step 3: maps_<path>/ (images and index) and text_<path>/ (descriptions)
  aerial/             step 4: tiles/ (downloaded orthophotos) and images/ (the crops)
  models/             pretrained weights
  work/               transient files
```

Set `DATA_ROOT` to put it elsewhere; any single folder (`DATASET_ROOT`, `SEGMENT_MANIFEST`, `TRAJ_ROOT`, `RELEASE_ROOT`,
`OSM_EXTRACTS`, `OSM_DATA`, `MAP_IMAGES_ROOT`, `AERIAL_ROOT`, `MODEL_CACHE`, `WORK_DIR`) can be moved by its own variable,
for example when the videos are on another file system. Put the settings in a file `.env` in the checkout (copy
[`.env.example`](.env.example); git ignores it) or export them; the Python code and the job scripts read the same file,
and the environment wins over it. The layout is defined in [`natix_reality/paths.py`](natix_reality/paths.py) and
[`slurm/paths.sh`](slurm/paths.sh). The same `.env` holds the Croatian key (below) and the name of the container
environment (`EDF_ENV`).

The pretrained models (Depth Anything 3 and SALAD for the loop closure) are downloaded into `MODEL_CACHE` the
first time a GPU step needs them, with checksums and pinned versions. On a cluster whose compute nodes have no internet
access, run `python -m natix_reality.weights` once on a login node first.

## Running

Submit the job scripts in `slurm/` from the root of the checkout; the logs go to `logs/` there. They set no account or
partition: give them to `sbatch` (`--account`, `--partition`) or set `SBATCH_ACCOUNT` and `SBATCH_PARTITION`. The steps
depend on each other and run in this order; every step is resumable.

1. **OSM extracts** (once, and for every new country). One extract per country or US state, from Geofabrik. The GPS step
   and the map images read them; a recording without a matching extract skips the GPS step.
   ```
   sbatch slurm/osm_extracts.sbatch
   ```
2. **Ego trajectory.** `ego_odometry` runs the visual odometry and the GPS and OSM step and packs the sessions;
   `ego_finalize` does the quality control, the depth-based scale and the export to `$RELEASE_ROOT`.
   ```
   sbatch slurm/ego_odometry.sbatch
   sbatch slurm/ego_finalize.sbatch
   ```
3. **Map images and road-topology descriptions.** `map_images_prepare` converts the extracts for rendering,
   `road_topology_places` extracts the city names and roundabouts that the descriptions use, and `map_images_render` needs
   the export of step 2 and both of them.
   The map image shows the path of the next five seconds; the run below draws the estimated path. The road-snapped
   variant is a second run of `map_images_render` with `PATH_KIND=map_matched NO_TEXT=1`.
   ```
   sbatch slurm/map_images_prepare.sbatch
   sbatch slurm/road_topology_places.sbatch
   sbatch slurm/map_images_render.sbatch
   ```
4. **Aerial images.** `aerial_fetch` downloads the orthophoto tiles that the segments of the map index need (for Romania
   the two bulk zips, about 20 GB, once) and `aerial_render` cuts the crops. The Croatian services need a personal key
   (free account at the DGU geoportal): set `DGU_AUTHKEY=<key>` in `.env` or the environment; without it the Croatian
   sources are skipped.
   ```
   sbatch slurm/aerial_fetch.sbatch
   sbatch slurm/aerial_render.sbatch
   ```

The header of each script lists its options. To try a few recordings, point `DATA_ROOT` (or `TRAJ_ROOT` and `SEGMENT_MANIFEST`) at a
scratch folder and a small manifest (see `slurm/ego_odometry.sbatch`).

## Tests

`python -m pytest tests` runs the CPU tests (synthetic data, a few seconds; GitHub Actions runs them with `ruff check .` on every push; the few tests that need torch skip themselves without it). Changes to the visual odometry, the GPS
step or the renderers need a run on a few recordings before and after; `tests/compare_results.py` compares the working
`result.npz` of two runs.

## License

The code is released under the MIT license ([LICENSE](LICENSE)). The licenses of the orthophoto sources are in
[natix_reality/aerial/LICENSES.md](natix_reality/aerial/LICENSES.md); OpenStreetMap data is © OpenStreetMap contributors
(ODbL).
