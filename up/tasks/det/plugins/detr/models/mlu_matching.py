"""Batch DETR decoder costs on MLU while keeping per-image SciPy assignments."""
import os
import torch
from scipy.optimize import linear_sum_assignment

from ..official.box_ops import box_cxcywh_to_xyxy, generalized_box_iou
from up.utils.env.dist_helper import get_world_size
from ..official.misc import is_dist_avail_and_initialized


@torch.no_grad()
def _original_match_layers(matcher, layers, targets):
    """Transfer one cost tensor for all heads. Never match across images or heads."""
    batch, queries = layers[0]["pred_boxes"].shape[:2]
    sizes = [len(target["boxes"]) for target in targets]
    if not sum(sizes):
        return [
            [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
             for _ in targets] for _ in layers
        ]

    logits = torch.cat([layer["pred_logits"] for layer in layers])
    boxes = torch.cat([layer["pred_boxes"] for layer in layers]).flatten(0, 1)
    labels = torch.cat([target["labels"] for target in targets])
    truth = torch.cat([target["boxes"] for target in targets])
    classification = -logits.flatten(0, 1).softmax(-1)[:, labels]
    distance = torch.cdist(boxes, truth, p=1)
    giou = -generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(truth))
    cost = (matcher.cost_bbox * distance + matcher.cost_class * classification
            + matcher.cost_giou * giou)
    blocks = cost.view(len(layers), batch, queries, -1).cpu().numpy()
    assignments = [[] for _ in layers]
    start = 0
    for image, size in enumerate(sizes):
        for result, block in zip(assignments, blocks):
            i, j = linear_sum_assignment(block[image, :, start:start + size])
            result.append((torch.from_numpy(i), torch.from_numpy(j)))
        start += size
    return assignments


@torch.no_grad()
def match_layers(matcher, layers, targets):
    """Transfer one cost tensor for all heads. Never match across images or heads."""
    if os.getenv("UP_MLU590_DETR") not in ("G", "J") or layers[0]["pred_boxes"].device.type != "mlu":
        return _original_match_layers(matcher, layers, targets)
    batch, queries = layers[0]["pred_boxes"].shape[:2]
    sizes = [len(target["boxes"]) for target in targets]
    if not sum(sizes):
        return [
            [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
             for _ in targets] for _ in layers
        ]


    # Pack only the queries belonging to each target's image across all layers.
    logits = torch.stack([layer["pred_logits"] for layer in layers], dim=1)
    boxes = torch.stack([layer["pred_boxes"] for layer in layers], dim=1)
    truth = torch.cat([target["boxes"] for target in targets])
    labels = torch.cat([target["labels"]
                        for target in targets])
    owner = torch.tensor([i for i, n in enumerate(sizes) for _ in range(n)],
                         device=truth.device, dtype=torch.long)
    prob = logits.flatten(1, 2).softmax(-1)
    classification = -prob[owner, :, labels]
    pred = boxes.flatten(1, 2).index_select(0, owner)
    distance = (pred - truth[:, None]).abs().sum(-1)
    a = box_cxcywh_to_xyxy(pred)
    b = box_cxcywh_to_xyxy(truth)[:, None]
    def area(wh):
        return wh[..., 0] * wh[..., 1]
    lo, hi = a[..., :2], a[..., 2:]
    left, right = b[..., :2], b[..., 2:]
    inter = area((torch.minimum(hi, right) - torch.maximum(lo, left)).clamp_min(0))
    union = area(hi - lo) + area(right - left) - inter
    cover = area((torch.maximum(hi, right) - torch.minimum(lo, left)).clamp_min(0))
    giou = (cover - union) / cover - inter / union
    cost = (matcher.cost_bbox * distance + matcher.cost_class * classification
            + matcher.cost_giou * giou)
    blocks = cost.cpu().numpy().T.reshape(len(layers), queries, -1)
    assignments = [[] for _ in layers]
    start = 0
    for image, size in enumerate(sizes):
        for result, block in zip(assignments, blocks):
            i, j = linear_sum_assignment(block[:, start:start + size])
            result.append((torch.from_numpy(i), torch.from_numpy(j)))
        start += size
    return assignments


def decoder_losses(criterion, outputs, targets):
    """Preserve SetCriterion loss order, normalization and auxiliary key names."""
    layers = [outputs, *outputs["aux_outputs"]]
    matches = match_layers(criterion.matcher, layers, targets)
    num_boxes = torch.as_tensor(
        [sum(len(t["labels"]) for t in targets)],
        dtype=torch.float, device=outputs["pred_logits"].device,
    )
    if is_dist_avail_and_initialized():
        torch.distributed.all_reduce(num_boxes)
    num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

    losses = {}
    for index, (layer, pairs) in enumerate(zip(layers, matches)):
        suffix = f"_{index - 1}" if index else ""
        for loss in criterion.losses:
            kwargs = {"log": False} if index and loss == "labels" else {}
            values = criterion.get_loss(loss, layer, targets, pairs, num_boxes, **kwargs)
            losses.update({key + suffix: value for key, value in values.items()})
    return losses
