"""MODEL_CACHE (default: DATA_ROOT/models) sets the torch.hub and Hugging Face caches (natix_reality/__init__.py)."""
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def caches(**env):
    base = {k: v for k, v in os.environ.items() if k not in ("MODEL_CACHE", "DATA_ROOT", "TORCH_HOME", "HF_HOME")}
    code = "import natix_reality, os; print(os.environ.get('TORCH_HOME')); print(os.environ.get('HF_HOME'))"
    out = subprocess.run([sys.executable, "-c", code], env={**base, **env, "PYTHONPATH": str(REPO)},
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return out[0], out[1]


def test_model_cache_gives_both_caches():
    assert caches(MODEL_CACHE="/models") == ("/models/torch_hub", "/models/huggingface")


def test_each_cache_can_be_overridden():
    assert caches(MODEL_CACHE="/models", HF_HOME="/hf") == ("/models/torch_hub", "/hf")
    assert caches(MODEL_CACHE="/models", TORCH_HOME="/t") == ("/t", "/models/huggingface")


def test_the_default_is_under_the_data_root():
    assert caches(DATA_ROOT="/d") == ("/d/models/torch_hub", "/d/models/huggingface")
