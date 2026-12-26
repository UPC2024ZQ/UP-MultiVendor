import copy
import torch
from torch_mlu.mlu.graphs import MLUGraph, graph


@torch.no_grad()
def capture(e, files):
    net = e.detector
    plain = net.forward
    x = e.fetch(files[:8])
    static = x["image"].clone()

    def run():
        batch = copy.copy(x)
        batch["image"] = static
        return plain(batch)["scores"]

    stream = torch.mlu.Stream()
    torch.mlu.synchronize()
    with torch.mlu.stream(stream):
        for _ in range(3):
            run()
    torch.mlu.synchronize()
    g = MLUGraph()
    with graph(g, stream=stream):
        scores = run()

    def replay(batch):
        image = batch["image"]
        if image.shape != static.shape or image.dtype != static.dtype:
            return plain(batch)
        static.copy_(image)
        g.replay()
        return {"scores": scores}

    for i in (0, 8, 20000, 49992):
        if i + 8 > len(files):
            continue
        data = e.fetch(files[i : i + 8])
        expected = plain(copy.copy(data))["scores"].clone()
        actual = replay(data)["scores"]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        print("graph parity", i, (actual - expected).abs().max().item())
    net.forward = replay
    return plain
