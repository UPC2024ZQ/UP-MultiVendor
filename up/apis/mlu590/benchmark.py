"""Opt-in MLU590 measurement at the native BaseInference.predict boundary."""
import json
import math
import os
import time
from pathlib import Path

import cv2
import torch
from up.utils.mfu_counter import count


def fuse_pairs(model):
    n = 0
    for parent in list(model.modules()):
        pairs = list(parent.named_children())
        for (a, conv), (b, bn) in zip(pairs, pairs[1:]):
            if (
                isinstance(conv, torch.nn.Conv2d)
                and isinstance(bn, torch.nn.BatchNorm2d)
                and conv.out_channels == bn.num_features
            ):
                setattr(parent, a, torch.nn.utils.fuse_conv_bn_eval(conv, bn))
                setattr(parent, b, torch.nn.Identity())
                n += 1
    return n


def run(e, files, mode):
    if mode not in ("inference", "profile", "smoke"):
        raise ValueError(mode)
    root = Path(os.environ["RUN"])
    root.mkdir(parents=True, exist_ok=True)
    name = os.environ["MODEL"]
    trial = "fbn" if name == "detr-r50" else "C"
    if mode == "smoke":
        files = files[:80]
        assert len(files) == 80
    else:
        assert len(files) == (50000 if name == "resnet50" else 5000)
    assert e.batch_size == 8 and not e.detector.training and torch.mlu.device_count() == 1
    cv2.setNumThreads(1)
    torch.backends.cnnl.allow_tf32 = name != "resnet50"
    torch.backends.mlu.matmul.allow_tf32 = name == "yolo26s"
    info = dict(
        model=name,
        card=os.environ.get("CARD"),
        device=torch.mlu.get_device_name(0),
        batch=8,
        images=len(files),
        trial=trial,
        torch=torch.__version__,
        warmup=10,
        conv_tf32=torch.backends.cnnl.allow_tf32,
        matmul_tf32=torch.backends.mlu.matmul.allow_tf32,
        mode=mode,
        graph=trial == "C",
    )
    if name == "detr-r50":
        from .fold_fbn import prepare

        info["frozen_bn_pairs"] = prepare(e, files, root, mode != "profile")
    else:
        info["fused_pairs"] = fuse_pairs(e.detector)
        if name == "resnet50":
            e.detector.to(memory_format=torch.channels_last)
            from .resnet50_graph import capture
        elif name == "yolo26s":
            from .yolo26s_graph import capture

            e.recipe["conf"] = info["confidence"] = 0.001
            (head,) = [m for m in e.detector.modules() if hasattr(m, "one2one_cv2")]
            assert head.end2end and not head.training

            def one_branch(features):
                pred = head._predict([x.detach() for x in features], **head.one2one)
                out = head.decode(pred)
                return out if head.export else (out, {"one2one": pred})

            head.forward = one_branch
            info["branch"] = "one2one"
        else:
            raise ValueError(name)

    def warmup():
        for i in range(10):
            e.predict_batch(files[8 * i : 8 * i + 8])
        torch.mlu.synchronize()

    print(info, flush=True)
    warmup()
    plain = None
    if info["graph"]:
        plain = capture(e, files)
        warmup()
    if mode == "profile":
        if name == "resnet50":
            from .profile_classification import profile
        else:
            from .profile_detection import profile
        return profile(e, files, root, info, trial)
    a, b = [torch.mlu.Event(enable_timing=True) for _ in range(2)]
    times = []
    shapes = []
    distinct = {}

    def before(m, inputs):
        x = inputs[0]
        tensor = (
            x["samples"].tensors
            if name == "detr-r50"
            else x["img" if name == "yolo26s" else "image"]
        )
        shape = str(tuple(tensor.shape))
        shapes.append(shape)
        distinct.setdefault(shape, len(times))
        a.record()

    def after(m, inputs, out):
        b.record()
        b.synchronize()
        ms = a.elapsed_time(b)
        assert math.isfinite(ms) and ms > 0
        times.append(ms)
        if len(times) == 1 or len(times) % 125 == 0:
            print("progress", len(times) * 8, sum(times) / 1000)

    h = e.detector.register_forward_pre_hook(before)
    g = e.detector.register_forward_hook(after)
    start = time.monotonic()
    e._predict_files(files)
    torch.mlu.synchronize()
    wall = time.monotonic() - start
    h.remove()
    g.remove()
    assert len(times) * 8 == len(files)
    info.update(device_s=sum(times) / 1000, wall_s=wall, device_ms=times, shapes=shapes)
    (root / "timing.json").write_text(json.dumps(info))
    if plain is not None:
        e.detector.forward = plain
    flops = {}
    with torch.no_grad():
        for shape, i in distinct.items():
            x = e.fetch(files[i * 8 : i * 8 + 8])
            _, flops[shape] = count(e.detector, x)
    (root / "flops.json").write_text(json.dumps(flops, indent=2))
    print("complete", info["device_s"])
