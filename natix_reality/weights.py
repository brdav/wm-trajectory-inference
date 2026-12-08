"""The pretrained models of the processing: downloaded into the model caches the first time they are needed.

The GPU steps (natix_reality.ego.batch, natix_reality.ego.depth_scale) call `ensure_models()` before they start their
workers, so nothing has to be fetched by hand. To fetch them ahead (compute nodes without internet access):

  python -m natix_reality.weights [--model_cache DIR] [--skip_hf]

The models go into the model cache, `--model_cache` or `MODEL_CACHE` (default: `models/` under `DATA_ROOT`, see
natix_reality/paths.py); `TORCH_HOME` and `HF_HOME` override the two parts:

* `<cache>/torch_hub`: the SALAD checkpoint that the loop closure of the visual odometry needs. It holds all weights of
  the model, DINOv2 backbone included (the DINOv2 code comes with the `dinov2` package, see loop_closure.py).
* `<cache>/huggingface`: the Depth Anything 3 models of the visual odometry and of the depth-based scale, from the
  Hugging Face hub.

Downloaded files are verified against a SHA-256 checksum; files that are already present and valid are kept.
"""
import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

from natix_reality.config import DEPTH_SCALE, SLAM

# name in hub/checkpoints -> (url, sha256)
CHECKPOINTS = {
    "dino_salad.ckpt": (
        "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt",
        "6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada"),
}
HF_MODELS = (SLAM.da3_checkpoint, DEPTH_SCALE.model)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hub_dir() -> Path:
    """torch.hub's cache folder (TORCH_HOME is set from MODEL_CACHE when the package is imported)."""
    return Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch")) / "hub"


def fetch_checkpoint(url: str, expected: str, dest: Path, trust_existing: bool = False) -> None:
    """Downloads `url` to `dest` unless `dest` already has the expected checksum (`trust_existing`: unless it exists;
    files are only ever put in place after their checksum is verified). The download goes to a file of its own, so
    processes that fetch the same file at the same time do not disturb each other."""
    if dest.exists() and (trust_existing or sha256(dest) == expected):
        print(f"ok       {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    print(f"download {url}")
    urllib.request.urlretrieve(url, tmp)
    if sha256(tmp) != expected:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {url}")
    os.replace(tmp, dest)


def fetch_hf(models) -> None:
    if not models:
        return
    from huggingface_hub import snapshot_download
    for model in models:
        try:
            snapshot_download(model, local_files_only=True)
            print(f"ok       {model} (Hugging Face)")
        except Exception:                                  # not in the cache yet
            print(f"download {model} (Hugging Face)")
            snapshot_download(model)


def ensure_models(hf_models=HF_MODELS) -> None:
    """Makes sure the loop-closure models and the Hugging Face models `hf_models` are in the model cache, downloading
    what is missing. Cheap when they are there: files that were put in place are trusted without a checksum. Call it in
    the main process before workers start."""
    hub = hub_dir()
    for name, (url, digest) in CHECKPOINTS.items():
        fetch_checkpoint(url, digest, hub / "checkpoints" / name, trust_existing=True)
    fetch_hf(hf_models)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_cache", help="folder of the model caches (default: MODEL_CACHE)")
    ap.add_argument("--skip_hf", action="store_true", help="do not download the Depth Anything 3 models")
    args = ap.parse_args()
    if args.model_cache:
        os.environ["TORCH_HOME"] = os.path.join(args.model_cache, "torch_hub")
        os.environ["HF_HOME"] = os.path.join(args.model_cache, "huggingface")
    hub = hub_dir()
    for name, (url, digest) in CHECKPOINTS.items():
        fetch_checkpoint(url, digest, hub / "checkpoints" / name)
    if not args.skip_hf:
        fetch_hf(HF_MODELS)


if __name__ == "__main__":
    main()
