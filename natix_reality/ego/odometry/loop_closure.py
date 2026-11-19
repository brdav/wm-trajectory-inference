"""Loop-closure candidates by image retrieval with SALAD descriptors."""
import heapq
import os
from typing import NamedTuple

import torch
import torchvision.transforms as T
from salad.eval import load_model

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


class LoopMatchQueue:
    """Keeps the `max_size` matches with the lowest scores."""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.heap = []  # max-heap on the score, by negating it

    def add(self, match: LoopMatch):
        item = (-match.similarity_score, match)
        if len(self.heap) < self.max_size:
            heapq.heappush(self.heap, item)
        else:
            # push the new element and drop the one with the highest score
            heapq.heappushpop(self.heap, item)

    def get_matches(self):
        """Matches sorted by score, lowest first."""
        return [match for _, match in sorted(self.heap, reverse=True)]


class ImageRetrieval:
    """SALAD global descriptors of the frames; the retrieval distance is the L2 distance between them."""

    def __init__(self, input_size=224):
        ckpt_pth = os.path.join(torch.hub.get_dir(), "checkpoints/dino_salad.ckpt")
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

    def find_loop_closures(self, map, submap, max_similarity_thres=0.80, max_loop_closures=0):
        """Best matches of the frames of `submap` against the earlier submaps of `map`, with a distance below
        `max_similarity_thres`; at most `max_loop_closures` of them."""
        matches_queue = LoopMatchQueue(max_size=max_loop_closures)
        for query_id, query_vector in enumerate(submap.get_all_retrieval_vectors()):
            best_score, best_submap_id, best_frame_id = map.retrieve_best_score_frame(
                query_vector, submap.get_id(), ignore_last_submap=True)
            if best_score < max_similarity_thres:
                matches_queue.add(LoopMatch(best_score, submap.get_id(), query_id, best_submap_id, best_frame_id))
        return matches_queue.get_matches()
