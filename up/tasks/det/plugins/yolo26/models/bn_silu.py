import ctypes as ct
import os
from functools import lru_cache

import torch


@lru_cache(None)
def _forward(path):
    fn = ct.CDLL(path).forward
    fn.argtypes = [ct.c_void_p] * 7 + [ct.c_int, ct.c_int, ct.c_void_p]
    fn.restype = None
    print("YOLO26 BN+SiLU: fused forward enabled", flush=True)
    return fn


class Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, mean, var, eps, momentum):
        with torch.mlu.device(x.device), torch.autocast('mlu', enabled=False):
            avg, inv = torch.batch_norm_stats(x, eps)
            count = x.new_full((1,), x.numel() // x.size(1), dtype=torch.float32)
            torch.batch_norm_gather_stats_with_counts(
                x, avg[None], inv[None], mean, var, momentum, eps, count)
            z, y = torch.empty_like(x), torch.empty_like(x)
            _forward(os.environ['UP_YOLO26_BNSILU_LIB'])(
                *(v.data_ptr() for v in (x, avg, inv, weight, bias, z, y)),
                x.numel(), x.size(1), torch.mlu.current_stream().mlu_stream)
            ctx.save_for_backward(x, weight, avg, inv, z)
            ctx.eps = eps
            return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, avg, inv, z = ctx.saved_tensors
        dz = torch.ops.aten.silu_backward.default(dy, z)
        dx, dw, db = torch.ops.aten.native_batch_norm_backward.default(
            dz, x, weight, None, None, avg, inv, True, ctx.eps, [True]*3)
        return dx, dw, db, None, None, None, None
