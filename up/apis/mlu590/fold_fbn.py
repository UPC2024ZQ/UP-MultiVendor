import torch, json
from torch import nn
from up.tasks.det.plugins.detr.official.backbone import FrozenBatchNorm2d


@torch.no_grad()
def fold(model):
    assert not model.training
    pairs = []
    for parent in list(model.modules()):
        children = list(parent.named_children())
        for (name, conv), (key, bn) in zip(children, children[1:]):
            if not isinstance(conv, nn.Conv2d) or not isinstance(bn, FrozenBatchNorm2d):
                continue
            assert (name, key) in [("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3"), ("0", "1")]
            scale = bn.weight * (bn.running_var + 1e-5).rsqrt()
            bias = bn.bias - bn.running_mean * scale
            if conv.bias is not None:
                bias = bias + conv.bias * scale
            conv.weight.copy_(conv.weight * scale[:, None, None, None])
            conv.bias = nn.Parameter(bias, requires_grad=False)
            setattr(parent, key, nn.Identity().eval())
            pairs.append((name, key))
    assert len(pairs) == 53 and not any(
        isinstance(m, FrozenBatchNorm2d) for m in model.modules()
    ), len(pairs)
    return len(pairs)


@torch.no_grad()
def prepare(e, files, root, validate):
    def predict():
        o = e.detector(e.fetch(files[:8]))["detr_outputs"]
        return {k: o[k].detach().cpu() for k in ["pred_logits", "pred_boxes"]}

    if validate:
        before = predict()
    n = fold(e.detector)
    if validate:
        after = predict()
        checks = {}
        for k, x in before.items():
            y = after[k]
            assert x.shape == y.shape and torch.isfinite(y).all()
            d = (x - y).abs()
            checks[k] = dict(mean=d.mean().item(), maximum=d.max().item())
        checks["query_label_agreement"] = (
            (before["pred_logits"].argmax(-1) == after["pred_logits"].argmax(-1))
            .float()
            .mean()
            .item()
        )
        print(checks)
        (root / "check.json").write_text(json.dumps(checks))
    return n
