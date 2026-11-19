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
podman build -t vggtslam_image .
enroot import -o vggtslam_image.sqsh podman://vggtslam_image
```

Register the squashfs file as a Pyxis environment; the job scripts use `vggtslam_env_ext` unless `EDF_ENV` says otherwise.
Without a container, `pip install -e ".[slam,torch]"` installs the package, with `ffmpeg`, `osmium-tool` and the
[`map_matching_2`](https://github.com/addy90/map-matching-2) binary on the `PATH` (the Dockerfile shows the aarch64
workaround for Depth Anything 3).

`python -m natix_reality.weights` downloads the pretrained models, with checksums, into the model cache `$MODEL_CACHE`
(`torch_hub/` and `huggingface/` inside it); run it once where there is internet access. The job scripts default
`MODEL_CACHE` to `/capstor/store/cscs/swissai/ab036/checkpoints`. Dataset paths are in `natix_reality/paths.py` and can be
overridden with environment variables of the same name.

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

## Tests

`python -m pytest tests` runs the CPU tests (synthetic data, a few seconds). Changes to the visual odometry, the GPS
step or the renderers need a run on a few recordings before and after; `tests/compare_results.py` compares the working
`result.npz` of two runs.

## License

The code is released under the MIT license ([LICENSE](LICENSE)). Third-party notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The licenses of the orthophoto sources are in
[natix_reality/aerial/LICENSES.md](natix_reality/aerial/LICENSES.md); OpenStreetMap data is © OpenStreetMap contributors
(ODbL).
