"""Check paired four-card event and FLOP captures against the reference workbook."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("time_dir", type=Path)
p.add_argument("count_dir", type=Path)
a = p.parse_args()


def read(folder, rank):
    return json.loads((folder / f"rank{rank}.json").read_bytes())


model = read(a.time_dir, 0)["meta"]["model"]
n, ref = {
    "resnet50": (10010, 0.4765867892251605),
    "yolo26s": (1850, 0.012886158320075752),
    "detr-r50": (7392, 0.15384357277326),
}[model]
seconds = 0
delta = []
flops = {}
for rank in range(4):
    t = read(a.time_dir, rank)
    c = read(a.count_dir, rank)
    for data, mode in ((t, "time"), (c, "count")):
        meta = data["meta"]
        assert meta["model"] == model and meta["rank"] == rank and meta["mode"] == mode
        assert len(data["records"]) == n
    for key in ["seed", "conv_tf32", "matmul_tf32", "torch"]:
        assert t["meta"][key] == c["meta"][key]
    ut = uc = 0
    for i, (x, y) in enumerate(zip(t["records"], c["records"]), 1):
        assert x["step"] == y["step"] == i and x["shape"] == y["shape"] and x["train_ms"] > 0
        assert x.get("image_order") == y.get("image_order")
        if x["updates"] - ut != y["updates"] - uc:
            delta.append([rank, i])
        ut, uc = x["updates"], y["updates"]
        seconds += x["train_ms"] / 1000
        for phase in ("forward", "backward"):
            for key, v in y[phase]["ops"].items():
                op, dtype = key.split("/")
                if dtype == "float32" and meta["conv_tf32" if "conv" in op else "matmul_tf32"]:
                    dtype = "tf32"
                flops[dtype] = flops.get(dtype, 0) + v
peak = {"float32": 62.8, "tf32": 157, "float16": 314, "bfloat16": 314}
ideal = sum(v / peak[k] / 1e12 for k, v in flops.items())
print(
    json.dumps(
        dict(
            model=model,
            card_seconds=seconds,
            flops=flops,
            ideal_seconds=ideal,
            mfu_pct=100 * ideal / seconds,
            relative_pct=100 * ideal / seconds / ref,
            update_delta=delta,
            review="check updates" if delta else "paired",
        ),
        indent=2,
    )
)
