"""Processing code of NATIX-Reality."""
import os

# One setting for the model caches: MODEL_CACHE/torch_hub is torch.hub's cache (SALAD checkpoint, DINOv2) and
# MODEL_CACHE/huggingface is Hugging Face's (Depth Anything 3). TORCH_HOME and HF_HOME still override each of them.
# This runs when the package is first imported, before torch or huggingface_hub are.
if os.environ.get("MODEL_CACHE"):
    os.environ.setdefault("TORCH_HOME", os.path.join(os.environ["MODEL_CACHE"], "torch_hub"))
    os.environ.setdefault("HF_HOME", os.path.join(os.environ["MODEL_CACHE"], "huggingface"))
