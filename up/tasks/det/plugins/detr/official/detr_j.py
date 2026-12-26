import ctypes as ct
import math
import torch
from torch.nn import functional as F
from functools import lru_cache
from up.utils.mlu590 import kernel_path


@lru_cache(None)
def _launch():
    launch = ct.CDLL(str(kernel_path("pad_rows"))).launch_pad
    launch.argtypes = [ct.c_void_p] * 2 + [ct.c_int] * 3 + [ct.c_void_p]
    launch.restype = None
    return launch


calls = 0


def pad_rows(mask, heads):
    mask = mask.contiguous()
    b, s = mask.shape
    out = torch.empty(b * heads, 1, s, dtype=torch.float32, device=mask.device)
    with torch.mlu.device(mask.device):
        _launch()(
            mask.data_ptr(),
            out.data_ptr(),
            b * heads,
            heads,
            s,
            torch.mlu.current_stream().mlu_stream,
        )
    return out


def attention(m, query, key, value, attn_mask=None, key_padding_mask=None):
    global calls
    if key_padding_mask is None or key_padding_mask.ndim == 2:
        return m(query, key, value, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
    t, b, c = query.shape
    s = key.shape[0]
    n = m.num_heads * b
    d = m.head_dim
    assert attn_mask is None and key_padding_mask.shape == (n, 1, s)
    assert m.training and not m.batch_first and m.bias_k is None and not m.add_zero_attn
    if calls == 0:
        print("DETR J shared pad_rows active", tuple(key_padding_mask.shape), flush=True)
    calls += 1
    q, k, v = F._in_projection_packed(query, key, value, m.in_proj_weight, m.in_proj_bias)
    q = q.view(t, n, d).transpose(0, 1)
    k = k.view(s, n, d).transpose(0, 1)
    v = v.view(s, n, d).transpose(0, 1)
    a = torch.baddbmm(key_padding_mask, q * math.sqrt(1.0 / d), k.transpose(1, 2))
    a = F.softmax(a, dim=-1)
    if m.dropout > 0:
        a = F.dropout(a, p=m.dropout, training=True)
    y = torch.bmm(a, v).transpose(0, 1).contiguous().view(t * b, c)
    y = F.linear(y, m.out_proj.weight, m.out_proj.bias).view(t, b, c)
    return y, a.view(b, m.num_heads, t, s).mean(dim=1)
