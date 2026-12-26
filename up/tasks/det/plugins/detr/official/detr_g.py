import ctypes as ct
import os
import torch
from torch import nn

from functools import lru_cache
from up.utils.mlu590 import kernel_path


@lru_cache(None)
def _launch():
    launch = ct.CDLL(str(kernel_path("g"))).launch
    launch.argtypes = [ct.c_int] + [ct.c_void_p] * 6 + [ct.c_int] * 3 + [ct.c_float, ct.c_void_p]
    launch.restype = None
    return launch


def enabled(x):
    return x.device.type == "mlu" and os.getenv("UP_MLU590_DETR") in ("G", "J")


def shared_mask():
    return os.getenv("UP_MLU590_DETR") == "J"


seen = set()


def kernel(op, x, other=None, scale=None, bias=None, skip=None, p=0.0):
    y = torch.empty_like(x)
    plane = 0
    if op < 2 and not x.is_contiguous(memory_format=torch.channels_last):
        plane = x.size(2) * x.size(3)
    key = (op, plane != 0, other is not None)
    if key not in seen:
        print("G kernel", key, tuple(x.shape), flush=True)
        seen.add(key)
    _launch()(
        op,
        *(a.data_ptr() if a is not None else None for a in (x, other, scale, bias, y, skip)),
        x.numel(),
        x.size(1),
        plane,
        p,
        torch.mlu.current_stream().mlu_stream
    )
    return y


class Affine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, s, b, r):
        ctx.residual = r is not None
        y = kernel(0, x, r, s, b)
        ctx.save_for_backward(s, y)
        return y

    @staticmethod
    def backward(ctx, dy):
        s, y = ctx.saved_tensors
        fmt = (
            torch.channels_last
            if y.is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )
        dr = torch.empty_like(y) if ctx.residual and ctx.needs_input_grad[3] else None
        dx = kernel(1, dy.contiguous(memory_format=fmt), y, s, skip=dr)
        return dx, None, None, dr


def affine(x, bn, r=None):
    fmt = (
        torch.channels_last
        if x.is_contiguous(memory_format=torch.channels_last)
        else torch.contiguous_format
    )
    if (
        x.dtype != torch.float32
        or x.device.type != "mlu"
        or x.size(1) not in (64, 128, 256, 512, 1024, 2048)
        or not x.is_contiguous(memory_format=fmt)
        or x.numel() >= 2**31
        or (
            r is not None
            and (r.shape != x.shape or r.dtype != x.dtype or not r.is_contiguous(memory_format=fmt))
        )
    ):
        return torch.relu(bn(x) if r is None else bn(x) + r)
    # Frozen statistics are fixed after checkpoint load and initial DDP broadcast.
    if not hasattr(bn, "_g_coeff"):
        s = bn.weight * (bn.running_var + 1e-5).rsqrt()
        bn._g_coeff = (s, bn.bias - bn.running_mean * s)
    return Affine.apply(x, *bn._g_coeff, r)


def bottleneck(m, x):
    a = affine(m.conv1(x), m.bn1)
    b = affine(m.conv2(a), m.bn2)
    out = m.conv3(b)
    r = m.downsample(x) if m.downsample is not None else x
    return affine(out, m.bn3, r)


def body_forward(body, x):
    out = {}
    for name, layer in body.items():
        if name in ("layer1", "layer2", "layer3", "layer4"):
            for block in layer:
                x = bottleneck(block, x)
        else:
            x = layer(x)
        if name in body.return_layers:
            out[body.return_layers[name]] = x
    return out


class DropAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, uniform, p):
        ctx.save_for_backward(uniform)
        ctx.p = p
        return kernel(2, x, uniform, r, p=p)

    @staticmethod
    def backward(ctx, dy):
        (u,) = ctx.saved_tensors
        return kernel(3, dy.contiguous(), u, p=ctx.p), dy, None, None


def dropadd(r, x, drop):
    if (
        drop.training
        and enabled(x)
        and x.dtype == r.dtype == torch.float32
        and x.shape == r.shape
        and x.is_contiguous()
        and r.is_contiguous()
        and 0 < drop.p < 1
        and 0 < x.numel() < 2**31
    ):
        return DropAdd.apply(x, r, torch.rand_like(x), drop.p)
    return r + drop(x)
