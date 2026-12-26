import torch, torch_mlu, ctypes as c, atexit
from up.utils.mlu590 import kernel_path

lib = c.CDLL(str(kernel_path("bn_relu")))
P = c.c_void_p
lib.init.argtypes = [c.POINTER(P)] + [c.c_int] * 4 + [P, c.POINTER(c.c_size_t)]
lib.fw.argtypes = [P] * 10 + [c.c_float] * 2
lib.bw.argtypes = [P] * 11 + [c.c_float]
lib.release.argtypes = [P]
lib.release.restype = None
plans = {}
calls = [0, 0]
cl = torch.channels_last


def check(code):
    if code:
        raise RuntimeError(f"CNNL bn_relu.cpp line {code//100} status {code%100}")


def handle(x):
    stream = torch.mlu.current_stream().mlu_stream
    key = (x.device, stream, x.shape)
    if key not in plans:
        ptr = P()
        size = c.c_size_t()
        check(lib.init(c.byref(ptr), *x.shape, stream, c.byref(size)))
        plans[key] = (ptr, size.value)
        atexit.register(lib.release, ptr)
    ptr, n = plans[key]
    return ptr, torch.empty(n, dtype=torch.uint8, device=x.device)


class BNRelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, m, v, eps, momentum):
        assert (
            x.device.type == "mlu"
            and x.ndim == 4
            and x.dtype == w.dtype == b.dtype == m.dtype == v.dtype == torch.float32
        )
        x = x.contiguous(memory_format=cl)
        y = torch.empty_like(x)
        mu = torch.empty_like(w)
        inv = torch.empty_like(w)
        ptr, ws = handle(x)
        check(lib.fw(ptr, *(a.data_ptr() for a in (x, w, b, m, v, y, mu, inv, ws)), eps, momentum))
        ctx.save_for_backward(x, w, y, mu, inv)
        ctx.eps = eps
        calls[0] += 1
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, y, mu, inv = ctx.saved_tensors
        dy = dy.contiguous(memory_format=cl)
        dx = torch.empty_like(x)
        dw = torch.empty_like(w)
        db = torch.empty_like(w)
        ptr, ws = handle(x)
        check(lib.bw(ptr, *(a.data_ptr() for a in (x, w, y, dy, mu, inv, dx, dw, db, ws)), ctx.eps))
        calls[1] += 1
        return dx, dw, db, None, None, None, None


def apply(m, x):
    assert m.training and m.track_running_stats and m.momentum is not None
    m.num_batches_tracked.add_(1)
    return BNRelu.apply(x, m.weight, m.bias, m.running_mean, m.running_var, m.eps, m.momentum)
