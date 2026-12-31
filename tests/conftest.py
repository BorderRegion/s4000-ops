"""Shared device and CPU FP32/FP64 reference verification helpers for s4000-ops tests."""

from __future__ import annotations

import torch

DEVICE = torch.device("musa:0")


def check_close(
    actual: torch.Tensor,
    ref: torch.Tensor,
    dtype: torch.dtype,
    is_bwd: bool = False,
    tag: str = "",
) -> None:
    a = actual.detach().double().cpu()
    r = ref.detach().double().cpu()
    assert torch.isfinite(a).all(), (
        f"{tag}: non-finite values in output "
        f"(nan={torch.isnan(a).sum()}, inf={torch.isinf(a).sum()})"
    )
    assert torch.isfinite(r).all(), f"{tag}: non-finite values in reference"
    diff = (a - r).abs()
    max_abs = float(diff.max().item())
    rmse = float((diff * diff).mean().sqrt().item())
    an = float(a.norm().item())
    rn = float(r.norm().item())
    cos = (
        1.0
        if (an == 0.0 and rn == 0.0)
        else (0.0 if (an == 0.0 or rn == 0.0) else float(torch.dot(a.reshape(-1), r.reshape(-1)).item() / (an * rn)))
    )
    if dtype == torch.float32:
        atol, rtol, cmin = (2e-3, 2e-4, 0.9999) if not is_bwd else (1e-2, 1e-3, 0.9995)
    elif dtype == torch.float16:
        atol, rtol, cmin = (2e-2, 3e-3, 0.9995) if not is_bwd else (5e-2, 5e-3, 0.999)
    else:
        atol, rtol, cmin = (1.5e-1, 2e-2, 0.999) if not is_bwd else (2.5e-1, 3e-2, 0.998)
    assert (max_abs <= atol) or (rmse <= rtol and cos >= cmin), (
        f"{tag} ({dtype}): max_abs={max_abs:.3e} rmse={rmse:.3e} "
        f"cos={cos:.6f} ref_max={r.abs().max().item():.3e}"
    )
