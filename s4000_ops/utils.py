"""Device utilities and shared Triton/MUSA helpers for s4000-ops."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAS_TRITON = False


def has_musa() -> bool:
    return hasattr(torch, "musa") and torch.musa.is_available()


@lru_cache(maxsize=1)
def get_musa_arch() -> Optional[int]:
    """Return integer MUSA arch (e.g. 22 for MTT S4000), or None if unavailable."""
    if not has_musa():
        return None
    try:
        major, minor = torch.musa.get_device_capability()
        return int(major) * 10 + int(minor)
    except Exception:
        try:
            archs = torch.musa.get_arch_list()
            if archs:
                return int(archs[0])
        except Exception:
            return None
    return None


@lru_cache(maxsize=1)
def get_device_info() -> dict:
    if not has_musa():
        return {"available": False}
    props = torch.musa.get_device_properties(0)
    return {
        "available": True,
        "name": torch.musa.get_device_name(0),
        "arch": get_musa_arch(),
        "total_memory_mb": round(props.total_memory / (1024**2), 1),
        "mp_count": getattr(props, "multi_processor_count", None),
        "bf16": bool(torch.musa.is_bf16_supported()),
        "tf32": bool(torch.musa.is_tf32_supported()),
        "allow_tf32": bool(getattr(torch.backends.musa.matmul, "allow_tf32", False)),
        "triton": getattr(triton, "__version__", None) if HAS_TRITON else None,
        "warp_size": triton_warp_size(),
    }


@lru_cache(maxsize=1)
def triton_warp_size() -> int:
    if not HAS_TRITON:
        return 32
    try:
        target = triton.runtime.driver.active.get_current_target()
        return int(getattr(target, "warp_size", 32))
    except Exception:
        return 128 if (get_musa_arch() == 22) else 32


def is_musa_tensor(t: Optional[torch.Tensor]) -> bool:
    return t is not None and t.device.type == "musa"


def next_pow2_capped(n: int, cap: int = 8192) -> int:
    if n <= 1:
        return 1
    p = 1 << (n - 1).bit_length()
    return min(p, cap)


def pick_num_warps(block_size: int, max_warps: int = 8) -> int:
    """Choose num_warps tuned for MTT S4000 (warp_size=128)."""
    ws = triton_warp_size()
    if ws >= 128:
        # Each warp has 128 threads; avoid over-allocating warps for small tiles.
        if block_size <= 512:
            return 1
        if block_size <= 1024:
            return 2
        if block_size <= 4096:
            return 4
        return min(max_warps, 8)
    if block_size <= 256:
        return 2
    if block_size <= 1024:
        return 4
    return min(max_warps, 8)


def ensure_ext_cache_dir(subdir: str = "torch_ext") -> str:
    base = os.environ.get("S4000_OPS_CACHE_DIR") or os.environ.get("TORCH_EXTENSIONS_DIR")
    if not base:
        base = os.path.join(os.path.expanduser("~"), ".cache", "s4000_ops", subdir)
    os.makedirs(base, exist_ok=True)
    return base
