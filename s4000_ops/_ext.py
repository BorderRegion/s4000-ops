"""Lazy JIT loader for s4000-ops native MUSA C++ extensions (mp_22 IMMA kernels)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from .utils import ensure_ext_cache_dir, has_musa

_CSRC_DIR = os.path.join(os.path.dirname(__file__), "csrc")


@lru_cache(maxsize=1)
def get_native_ext() -> Optional[object]:
    """Compile (cached) and return the native MUSA extension module, or None on failure."""
    if not has_musa():
        return None
    if os.environ.get("S4000_OPS_DISABLE_NATIVE", "0") == "1":
        return None
    try:
        from torch_musa.utils.musa_extension import load
    except Exception:
        return None

    build_dir = ensure_ext_cache_dir("s4000_ops_native")
    sources = [
        os.path.join(_CSRC_DIR, "bindings.cpp"),
        os.path.join(_CSRC_DIR, "int8_gemm_mp22.mu"),
        os.path.join(_CSRC_DIR, "fast_ops_mp22.mu"),
    ]
    if not all(os.path.exists(s) for s in sources):
        return None

    extra_musa_cflags = ["-O3", "--offload-arch=mp_22"]
    extra_cflags = ["-O3", "-std=c++17"]
    # Keep build memory comfortably bounded.
    os.environ.setdefault("MAX_JOBS", "4")
    try:
        return load(
            name="s4000_ops_native_mp22_v10",
            sources=sources,
            extra_cflags=extra_cflags,
            extra_musa_cflags=extra_musa_cflags,
            build_directory=build_dir,
            verbose=False,
        )
    except Exception:
        return None
