from collections import Counter

import torch
from torch.utils.flop_counter import FlopCounterMode


class ModelFlops(FlopCounterMode):
    def __init__(self):
        super().__init__(display=False)
        self.by_op = Counter()
        self.calls = Counter()
        self.missing = Counter()

    def _count_flops(self, func_packet, out, args, kwargs):
        name = str(func_packet).split(".")[-1]
        if func_packet not in self.flop_registry:
            if any(key in name for key in ("conv", "mm", "matmul", "attention", "linear")):
                self.missing[name] += 1
            return out
        prior = self.flop_counts["Global"][func_packet]
        super()._count_flops(func_packet, out, args, kwargs)
        flops = self.flop_counts["Global"][func_packet] - prior
        dtype = args[0].dtype
        if name == "convolution_backward":
            grad, _, weight = args[:3]
            assert not args[7]
            # Each requested gradient has one multiply-add per forward connection.
            dx, dw, _ = args[10]
            flops = 2 * grad.numel() * weight[0].numel() * (int(dx) + int(dw))
            name += "_dx" * int(dx) + "_dw" * int(dw)
        elif name in ("addmm", "baddbmm"):
            dtype = args[1].dtype
        key = name + "/" + str(dtype).split(".")[-1]
        self.by_op[key] += int(flops)
        self.calls[key] += 1
        return out


def count(function, arg, module=None):
    conv = []
    handles = []

    def check(layer, inputs, output):
        fwd = 2 * layer.weight[0].numel() * output.numel()
        bwd = fwd * (int(inputs[0].requires_grad) + int(layer.weight.requires_grad))
        conv.append((fwd, bwd))

    if module is not None:
        handles = [
            layer.register_forward_hook(check)
            for layer in module.modules()
            if isinstance(layer, torch.nn.Conv2d)
        ]
    try:
        with ModelFlops() as counter:
            value = function(arg)
    finally:
        for handle in handles:
            handle.remove()
    result = dict(
        ops=counter.by_op,
        calls=counter.calls,
        unchecked=counter.missing,
        raw=counter.get_total_flops(),
        total=sum(counter.by_op.values()),
    )
    if module is not None:
        result["conv_check"] = sum(pair[0] for pair in conv)
        result["grad_check"] = sum(pair[1] for pair in conv)
        result["layers"] = len(conv)
        assert result["conv_check"] == sum(
            v for k, v in counter.by_op.items() if "conv" in k
        ), result
    assert result["total"] > 0, result
    return value, result
