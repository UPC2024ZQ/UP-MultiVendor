"""Recompute validation metrics from UP prediction files."""
import os
import json, sys
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def score(folder):
    pred = [json.loads(x) for x in (folder / "val.jsonl").open()]
    keys = [p["file_name"] for p in pred]
    assert len(keys) == len(set(keys))
    if os.environ["MODEL"] == "resnet50":
        gt = {
            a: int(b)
            for a, b in (
                x.split() for x in Path("/datasets/imagenet/meta/val.txt").read_text().splitlines()
            )
        }
        assert len(gt) == 50000 and set(gt) == set(keys)
        stats = {"images": len(pred)}
        for k in (1, 5):
            stats[f"top{k}"] = (
                100 * sum(gt[p["file_name"]] in p["topk_idx"][:k] for p in pred) / len(pred)
            )
    else:
        gt = COCO("/datasets/coco/annotations/instances_val2017.json")
        ids = [int(Path(x).stem) for x in keys]
        assert len(ids) == 5000 and set(ids) == set(gt.getImgIds())
        assert all(p["class_id_space"] == "coco_category_id" for p in pred)
        boxes = [
            dict(image_id=i, category_id=b["class_id"], bbox=b["bbox"], score=b["score"])
            for i, p in zip(ids, pred)
            for b in p["detections"]
        ]
        ev = COCOeval(gt, gt.loadRes(boxes), "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        stats = dict(
            images=len(ids),
            boxes=len(boxes),
            ap=100 * float(ev.stats[0]),
            ap50=100 * float(ev.stats[1]),
        )
    print(folder, stats, flush=True)
    (folder / "accuracy.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    score(Path(sys.argv[1]))
