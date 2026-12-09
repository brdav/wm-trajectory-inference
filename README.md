# NATIX-Reality processing code

Turns driving videos into the real-world-grounded signals of the NATIX-Reality dataset. Street-level anchor matching is
not part of this repository.

| Step | Package | Output |
|---|---|---|
| 1. OSM extracts | `natix_reality.osm` | OpenStreetMap extracts, one per country |
| 2. Ego trajectory (visual odometry, scale and placement from GPS and OSM, depth-based scale, quality control) | `natix_reality.ego` | `recordings.jsonl` and one zip per session ([schema](docs/schema.md)) |
| 3. Map images and road-topology descriptions | `natix_reality.map_images`, `natix_reality.road_topology` | one zip per session of 768x768 px images, an index with the descriptions |
| 4. Aerial images | `natix_reality.aerial` | one zip per country folder and month, an index |

A *recording* is one source video of about one minute; a *segment* is a five-second piece of it. One ego trajectory is
estimated per recording; map and aerial images are made per segment, at its start. The inputs are the dataset (videos
with GPS logs and camera metadata) and a segment manifest: a parquet file with one row per segment and a
`source_video_path` column.

## Setup

The GPU steps run in a container built from the [Dockerfile](Dockerfile) (NVIDIA PyTorch image, the dependencies of
`pyproject.toml`, `osmium`, `map_matching_2`). The image holds no code; the job scripts import the package from the
checkout.

```bash
podman build -t natix_reality .
enroot import -o natix_reality.sqsh podman://natix_reality
```

Register it as a Pyxis environment in `~/.edf/natix_reality.toml`:

```toml
image = "/path/to/natix_reality.sqsh"
mounts = ["/path/to/storage"]      # everything the jobs read and write: DATA_ROOT and the checkout
```

Without a container:

```bash
pip install -e ".[slam,torch]"
pip install --no-deps "dinov2 @ git+https://github.com/facebookresearch/dinov2.git@7764ea0f912e53c92e82eb78a2a1631e92725fc8"
```

`ffmpeg`, `osmium-tool` and the [`map_matching_2`](https://github.com/addy90/map-matching-2) binary must be on the
`PATH`. The Dockerfile shows the aarch64 workaround for Depth Anything 3.

## Configuration

Everything lives under `DATA_ROOT` (default `data/` in the working directory). Each folder can be moved by setting the
variable in its row, for example when the videos are on another file system.

| Variable | Default | Content |
|---|---|---|
| `DATASET_ROOT` | `dataset/` | input: videos with GPS logs and camera metadata |
| `SEGMENT_MANIFEST` | `segments.parquet` | input: segment manifest |
| `OSM_EXTRACTS` | `osm_extracts/` | step 1: OpenStreetMap extracts |
| `TRAJ_ROOT` | `trajectories/` | step 2: one zip per session (working data and released trajectories), `recordings.jsonl`, run log |
| `MAP_IMAGES_ROOT` | `map_images/` | step 3: `osm_prepared/` (extracts converted for rendering, city names, roundabouts), `maps_predicted/`, `maps_map_matched/` (images, index), `text_predicted/` (descriptions) |
| `AERIAL_ROOT` | `aerial/` | step 4: `tiles/` (orthophotos), `images/` (crops) |
| `MODEL_CACHE` | `models/` | pretrained weights |

Set variables in `.env` (copy [`.env.example`](.env.example)) or in the environment. Python
and the job scripts read the same settings.
`.env` also takes `EDF_ENV` (container name) and `DGU_AUTHKEY` (Croatian aerial images key, see below).

The pretrained models (Depth Anything 3, SALAD) download into `MODEL_CACHE` on first use. Alternatively, run `python -m natix_reality.weights` to download the weights in advance.

## Running

Submit the scripts in `slurm/` from the root of the checkout, in this order; each step is resumable and logs to `logs/`.
Account and partition are not set: pass `--account` and `--partition` to `sbatch`, or set `SBATCH_ACCOUNT` and
`SBATCH_PARTITION`. The header of each script lists its options.

```bash
# 1. OSM extracts: once, and for each new country (a recording without an extract skips the GPS step)
sbatch slurm/osm_extracts.sbatch

# 2. Ego trajectory: visual odometry + GPS/OSM step; then quality control, depth-based scale, export
sbatch slurm/ego_odometry.sbatch
sbatch slurm/ego_finalize.sbatch

# 3. Map images and descriptions (needs the export of step 2)
sbatch slurm/map_images_prepare.sbatch
sbatch slurm/road_topology_places.sbatch
sbatch slurm/map_images_render.sbatch

# 4. Aerial images: download the tiles the map index needs, cut the crops
sbatch slurm/aerial_fetch.sbatch
sbatch slurm/aerial_render.sbatch
```

The Croatian services need a personal key (free account at the DGU geoportal) as `DGU_AUTHKEY`; without it they are skipped.

## Tests

`python -m pytest tests` runs the CPU tests in a few seconds (synthetic data; tests that need torch skip themselves
without it). CI runs them with `ruff check .`. After changes to the visual odometry, the GPS step or the renderers, run a
few recordings before and after and compare with `tests/compare_results.py`.

## License

Code: MIT ([LICENSE](LICENSE)). Orthophoto sources: [natix_reality/aerial/LICENSES.md](natix_reality/aerial/LICENSES.md).
OpenStreetMap data: © OpenStreetMap contributors (ODbL).
