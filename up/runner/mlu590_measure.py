"""Paired four-rank MLU event timing and independent operation counts."""
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from up.utils.env.dist_helper import env
from up.utils.mfu_counter import count


def measure(r, original):
    if os.environ["MODEL"] == "resnet50":
        from up.models.backbones.mlu590 import bn_relu

        assert r._mlu590_channels_last
        assert r.config["dataset"]["train"]["dataloader"]["kwargs"]["num_workers"] == 8
        assert all(
            m.weight.is_contiguous(memory_format=torch.channels_last)
            for m in r.model.modules()
            if isinstance(m, torch.nn.Conv2d)
        )
    model = os.environ["MODEL"]
    rank = env.rank
    n = r.train_epoch_size
    smoke = os.environ["MODE"] in ("train-smoke", "count-smoke")
    steps = 2 if smoke else n * 2
    if smoke:
        r.config["trainer"].pop("run_epochs", None)
        r.max_iter = steps
    timed = os.environ["MODE"] in ("time", "train-smoke")
    assert (
        env.world_size == 4
        and r.start_iter == 0
        and n == {"resnet50": 5005, "yolo26s": 925, "detr-r50": 3696}[model]
    ), (env.world_size, n)
    path = Path(os.environ["UP_MLU590_MFU_DIR"]) / f"rank{rank}.json"
    assert not path.exists()
    meta = dict(
        model=model,
        rank=rank,
        steps=steps,
        device=str(r.device),
        pid=os.getpid(),
        mode=os.environ["MODE"],
        torch=torch.__version__,
        conv_tf32=torch.backends.cnnl.allow_tf32,
        matmul_tf32=torch.backends.mlu.matmul.allow_tf32,
        seed=r.config["runtime"].get("random_seed"),
    )
    fw, bw, hooks = r.forward_train, r.backward, r._hooks
    rows = []
    losses = []
    bounds = []
    events = []
    if timed:
        for j in range(min(512, steps) if model == "resnet50" else steps):
            group = [torch.mlu.Event(enable_timing=True) for _ in range(3)]
            for e in group:
                e.record()
            events.append(group)

    def flush(start, end):
        for idx in range(start, end):
            a, b, c = events[idx % len(events)]
            row = rows[idx]
            row.update(train_ms=a.elapsed_time(c), fwd_bwd_ms=a.elapsed_time(b))
            assert row["train_ms"] > 0 and row["fwd_bwd_ms"] > 0

    def forward(batch):
        x = (
            batch["samples"].tensors
            if "samples" in batch
            else batch["img" if "img" in batch else "image"]
        )
        assert x.device.type == "mlu"
        row = dict(step=len(rows) + 1, shape=list(x.shape))
        if "im_file" in batch:
            row["image_order"] = hashlib.sha256(str(batch["im_file"]).encode()).hexdigest()
        rows.append(row)
        if timed:
            events[(len(rows) - 1) % len(events)][0].record()
            value = fw(batch)
        else:
            value, row["forward"] = count(fw, batch, r.model)
        losses.append(value.detach())
        return value

    def backward(loss):
        if timed:
            value = bw(loss)
            events[(len(rows) - 1) % len(events)][1].record()
        else:
            value, rows[-1]["backward"] = count(bw, loss)
        return value

    def mark():
        torch.mlu.synchronize()
        torch.distributed.barrier()
        torch.mlu.synchronize()
        bounds.append(time.time_ns())
        print("WINDOW", rank, len(rows), bounds[-1], flush=True)

    def hook(name, *args, **kwargs):
        if name == "before_train_step" and args[0] == 0:
            mark()
        if name == "after_train_step":
            index = args[0]
            if model == "resnet50" and index in (0, n - 1, steps - 1):
                assert bn_relu.calls == [32 * (index + 1)] * 2, bn_relu.calls
            if timed:
                events[index % len(events)][2].record()
            if (index + 1) % n == 0 or index + 1 == steps:
                mark()
            if timed and ((index + 1) % len(events) == 0 or index + 1 == steps):
                torch.mlu.synchronize()
                flush(index - index % len(events), index + 1)
            rows[index]["updates"] = int(r.optimizer_updates)
        return hooks(name, *args, **kwargs)

    r.forward_train, r.backward, r._hooks = forward, backward, hook
    r.is_test = r.is_save = lambda *a: False
    r.only_save_latest = False
    try:
        original()
    finally:
        r.forward_train, r.backward, r._hooks = fw, bw, hooks
    assert len(rows) == steps and len(bounds) == (2 if smoke else 3)
    for idx, row in enumerate(rows):
        row["loss"] = float(losses[idx])
        assert math.isfinite(row["loss"])
    path.write_text(json.dumps(dict(meta=meta, bounds_ns=bounds, records=rows), allow_nan=False))
    print("MEASURE_COMPLETE", meta, rows[-1], flush=True)
