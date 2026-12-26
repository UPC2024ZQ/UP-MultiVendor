"""Explicit opt-in for the validated MLU590 recipes. No accelerator import on CPU."""
import os
from pathlib import Path


def kernel_path(name):
    default = Path(__file__).resolve().parents[2] / "build" / "mlu590"
    return Path(os.getenv("UP_MLU590_LIB_DIR", default)) / (name + ".so")
