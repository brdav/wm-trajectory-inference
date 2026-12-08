"""Loop-closure candidates by image retrieval with SALAD descriptors."""
import os
from typing import NamedTuple
from unittest import mock

import torch
import torchvision.transforms as T

device = "cuda"

tensor_transform = T.ToPILImage()


def input_transform(image_size=None):
    """ImageNet-normalized tensor transform, optionally preceded by a resize to `image_size`."""
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    transform_list = [T.ToTensor(), T.Normalize(mean=MEAN, std=STD)]
    if image_size:
        transform_list.insert(0, T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR))
    return T.Compose(transform_list)


class LoopMatch(NamedTuple):
    similarity_score: float
    query_submap_id: int
    query_submap_frame: int
    detected_submap_id: int
    detected_submap_frame: int


def _local_dinov2(repo, name, *args, **kwargs):
    """Stands in for `torch.hub.load("facebookresearch/dinov2", name)`, which SALAD calls to build its backbone: the
    DINOv2 code of the installed `dinov2` package (pinned in the Dockerfile) instead of a download from GitHub, and no
    DINOv2 weights, since the SALAD checkpoint holds every weight of the model."""
    assert repo == "facebookresearch/dinov2", repo
    from dinov2.hub import backbones
    return getattr(backbones, name)(pretrained=False)


class ImageRetrieval:
    """SALAD global descriptors of the frames; the retrieval distance is the L2 distance between them."""

    def __init__(self, input_size=224):
        from salad.eval import load_model

        from natix_reality.weights import ensure_models
        ensure_models(hf_models=())                      # downloads the SALAD checkpoint the first time
        ckpt_pth = os.path.join(torch.hub.get_dir(), "checkpoints/dino_salad.ckpt")
        with mock.patch.object(torch.hub, "load", _local_dinov2):
            self.model = load_model(ckpt_pth)
        self.model.eval()
        self.transform = input_transform((input_size, input_size))

    def get_batch_descriptors(self, imgs):
        """Descriptors of a batch of image tensors (B, C, H, W)."""
        with torch.no_grad():
            pil_imgs = [tensor_transform(img) for img in imgs]
            imgs = torch.stack([self.transform(img) for img in pil_imgs])
            return self.model(imgs.to(device))

    def get_all_submap_embeddings(self, submap):
        return self.get_batch_descriptors(submap.get_all_frames())

    def find_loop_closure(self, map, submap, max_similarity_thres=0.80):
        """The best match of a frame of `submap` against the earlier submaps of `map` with a distance below
        `max_similarity_thres`, or None."""
        best = None
        for query_id, query_vector in enumerate(submap.get_all_retrieval_vectors()):
            score, submap_id, frame_id = map.retrieve_best_score_frame(
                query_vector, submap.get_id(), ignore_last_submap=True)
            if score < max_similarity_thres and (best is None or score < best.similarity_score):
                best = LoopMatch(score, submap.get_id(), query_id, submap_id, frame_id)
        return best
