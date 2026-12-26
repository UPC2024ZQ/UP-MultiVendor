import torch
from torch_mlu.mlu.graphs import MLUGraph, graph


@torch.no_grad()
def capture(e, files):
    net = e.detector
    plain = net.forward
    batch = e.fetch(files[:8])
    static = batch["img"].clone()

    def run():
        return plain(dict(batch, img=static))

    stream = torch.mlu.Stream()
    torch.mlu.synchronize()
    with torch.mlu.stream(stream):
        for _ in range(3):
            run()
    torch.mlu.synchronize()
    graph_obj = MLUGraph()
    with graph(graph_obj, stream=stream):
        captured = run()

    def replay(data):
        image = data["img"]
        if image.shape != static.shape or image.dtype != static.dtype:
            return plain(data)
        static.copy_(image)
        graph_obj.replay()
        return dict(captured, origin_image=data["origin_image"], filenames=data["filenames"])

    def preds(result):
        x = result["official_predictions"]
        return x[0] if isinstance(x, (tuple, list)) else x

    for i in (0, 8, 2400, 4992):
        if i + 8 > len(files):
            continue
        data = e.fetch(files[i : i + 8])
        ref = preds(plain(dict(data))).clone()
        out = preds(replay(data))
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
        print("graph parity", i, (out - ref).abs().max().item())
    net.forward = replay
    return plain
