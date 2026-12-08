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

Register the squashfs file as a Pyxis environment, `~/.edf/natix_reality.toml` (the job scripts use that name unless
`EDF_ENV` says otherwise):

```
image = "/path/to/natix_reality.sqsh"
mounts = ["/capstor", "/iopsstor"]       # the dataset, the scratch space and the checkout
```

Without a container, `pip install -e ".[slam,torch]"` installs the package, with `ffmpeg`, `osmium-tool` and the
[`map_matching_2`](https://github.com/addy90/map-matching-2) binary on the `PATH` (the Dockerfile shows the aarch64
workaround for Depth Anything 3).

`python -m natix_reality.weights` downloads the pretrained models, with checksums, into the model cache `$MODEL_CACHE`; run it once where there is internet access. The job scripts default
`MODEL_CACHE` to `/capstor/store/cscs/swissai/ab036/checkpoints`. Dataset paths are in `natix_reality/paths.py` and can be
overridden with environment variables of the same name.

## Running

Submit the job scripts in `slurm/` from the root of the checkout. The steps depend on each other and run in this order;
every step is resumable.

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
   (free account at the DGU geoportal): put it into a `.env` file in the checkout (`DGU_AUTHKEY=<key>`, see `.env.example`;
   git ignores the file) or export `DGU_AUTHKEY` before `sbatch`. Without it the Croatian sources are skipped.
   ```
   sbatch slurm/aerial_fetch.sbatch
   sbatch slurm/aerial_render.sbatch
   ```

The header of each script lists its options. To try a few recordings, point `TRAJ_ROOT` and `SEGMENT_MANIFEST` at a scratch
folder and a small manifest (see `slurm/ego_odometry.sbatch`).

## Tests

`python -m pytest tests` runs the CPU tests (synthetic data, a few seconds; GitHub Actions runs them with `ruff check .` on every push; the few tests that need torch skip themselves without it). Changes to the visual odometry, the GPS
step or the renderers need a run on a few recordings before and after; `tests/compare_results.py` compares the working
`result.npz` of two runs.

## License

The code is released under the MIT license ([LICENSE](LICENSE)). The licenses of the orthophoto sources are in
[natix_reality/aerial/LICENSES.md](natix_reality/aerial/LICENSES.md); OpenStreetMap data is © OpenStreetMap contributors
(ODbL).
