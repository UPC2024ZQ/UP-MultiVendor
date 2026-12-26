"""Fused MLU590 candidate and top-k masks for YOLO26s (640x640)."""
import ctypes as ct
import os
from functools import lru_cache

import torch


@lru_cache(None)
def _library(path):
    lib = ct.CDLL(path)
    ptr = ct.c_void_p
    lib.candidates.argtypes = [ptr, ptr, ptr, ptr, ct.c_int, ct.c_float, ptr]
    lib.selected.argtypes = [ptr, ptr, ptr, ct.c_int, ct.c_int, ptr]
    lib.candidates.restype = lib.selected.restype = None
    print("YOLO26 TAL: fused MLU candidate and top-k masks enabled", flush=True)
    return lib


def candidates(anchors, expanded, valid, eps):
    xy = anchors.T.float().contiguous()
    boxes = expanded.contiguous()
    flags = valid.float().contiguous()
    mask = boxes.new_empty((*boxes.shape[:2], 8400))
    with torch.mlu.device(boxes.device):
        _library(os.environ["UP_YOLO26_TAL_LIB"]).candidates(
            xy.data_ptr(), boxes.data_ptr(), flags.data_ptr(), mask.data_ptr(),
            flags.numel(), eps, torch.mlu.current_stream().mlu_stream)
    return mask


def select(metrics, mask, topk):
    indices = torch.topk(metrics, topk, dim=-1).indices.long().contiguous()
    out = torch.empty_like(mask)
    with torch.mlu.device(mask.device):
        _library(os.environ["UP_YOLO26_TAL_LIB"]).selected(
            indices.data_ptr(), mask.data_ptr(), out.data_ptr(),
            mask.numel() // 8400, topk, torch.mlu.current_stream().mlu_stream)
    return out

