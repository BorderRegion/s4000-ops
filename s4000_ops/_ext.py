"""Lazy JIT loader for s4000-ops native MUSA C++ extensions (mp_22 IMMA, GEMV, AdamW)."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from typing import Optional

from .utils import ensure_ext_cache_dir, has_musa

_CSRC_DIR = os.path.join(os.path.dirname(__file__), "csrc")
_SOURCE_FILES = ("bindings.cpp", "int8_gemm.mu", "quant_gemv.mu", "adamw.mu", "compat_ops.mu")
_HEADER_FILES = ("common.cuh",)


def _sources_digest(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(os.path.basename(p).encode("utf-8"))
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:8]


@lru_cache(maxsize=1)
def get_native_ext() -> Optional[object]:
    """Compile (content-hashed cache) and return the native MUSA extension module, or None."""
    if not has_musa():
        return None
    if os.environ.get("S4000_OPS_DISABLE_NATIVE", "0") == "1":
        return None
    try:
        from torch_musa.utils.musa_extension import load
    except Exception:
        return None

    sources = [os.path.join(_CSRC_DIR, name) for name in _SOURCE_FILES]
    headers = [os.path.join(_CSRC_DIR, name) for name in _HEADER_FILES]
    if not all(os.path.exists(p) for p in sources + headers):
        return None

    ext_name = f"s4000_ops_native_mp22_{_sources_digest(sources + headers)}"
    build_dir = ensure_ext_cache_dir("s4000_ops_native")
    os.environ.setdefault("MAX_JOBS", "4")
    try:
        return load(
            name=ext_name,
            sources=sources,
            extra_cflags=["-O3", "-std=c++17"],
            extra_musa_cflags=["-O3", "--offload-arch=mp_22"],
            extra_include_paths=[_CSRC_DIR],
            build_directory=build_dir,
            verbose=False,
        )
    except Exception:
        return None
