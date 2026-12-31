"""One-click reversible PyTorch patch layer for MTT S4000 (mp_22)."""

from __future__ import annotations

import contextlib
from typing import Dict, Any

import torch
import torch.nn.functional as F

from .ops.attention import sdpa_s4000
from .ops.dit import conv2d_fp32_ieee
from .ops.loss import cross_entropy as _s4000_ce
from .ops.moe import grouped_mm as _s4000_grouped_mm
from .ops.norm import layer_norm as _s4000_ln
from .ops.norm import rms_norm as _s4000_rms_norm
from .ops.optim import S4000FusedAdamW
from .ops.quant import int8_mm as _s4000_int8_mm
from .ops.quant import scaled_mm_mp22 as _s4000_scaled_mm
from .utils import has_musa

_ORIG: Dict[str, Any] = {}
_PATCHED: bool = False


def patch(
    *,
    enable_tf32: bool = False,
    strict_fp32_conv: bool = False,
    patch_cross_entropy: bool = True,
    patch_norms: bool = True,
    patch_sdpa: bool = True,
    patch_sdpa_kernel: bool = True,
    patch_grouped_mm: bool = True,
    patch_int8_mm: bool = True,
    patch_scaled_mm: bool = True,
    patch_adamw_fused: bool = True,
) -> Dict[str, bool]:
    """Patch PyTorch ops in-place with MTT S4000 fixes and optimized kernels.

    - Set enable_tf32=True to turn on torch.backends.musa.matmul.allow_tf32
      (2.8x faster FP32 GEMM: 13.6 -> 38.4 TFLOPS; off by default to preserve IEEE FP32).
    - Set strict_fp32_conv=True to route F.conv2d FP32 calls through IEEE FP32 im2col+mm
      whenever torch.backends.cudnn.allow_tf32 is False (fixes muDNN ignoring the flag).
    """
    global _PATCHED
    if not has_musa():
        return {}
    applied: Dict[str, bool] = {}

    if enable_tf32:
        if "allow_tf32" not in _ORIG:
            _ORIG["allow_tf32"] = bool(torch.backends.musa.matmul.allow_tf32)
        torch.backends.musa.matmul.allow_tf32 = True
        applied["allow_tf32"] = True

    if strict_fp32_conv and "conv2d" not in _ORIG:
        orig_conv2d = F.conv2d
        _ORIG["conv2d"] = orig_conv2d

        def _conv2d_wrapper(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
            if (
                input.device.type == "musa"
                and input.dtype == torch.float32
                and not torch.backends.cudnn.allow_tf32
                and groups == 1
                and not isinstance(padding, str)
            ):
                return conv2d_fp32_ieee(input, weight, bias, stride, padding, dilation, groups)
            return orig_conv2d(input, weight, bias, stride, padding, dilation, groups)

        F.conv2d = _conv2d_wrapper
        applied["conv2d_strict_fp32"] = True

    if patch_cross_entropy and "cross_entropy" not in _ORIG:
        orig_ce = F.cross_entropy
        _ORIG["cross_entropy"] = orig_ce

        def _ce_wrapper(
            input,
            target,
            weight=None,
            size_average=None,
            ignore_index=-100,
            reduce=None,
            reduction="mean",
            label_smoothing=0.0,
        ):
            if size_average is not None or reduce is not None:
                return orig_ce(
                    input, target, weight=weight, size_average=size_average,
                    ignore_index=ignore_index, reduce=reduce,
                    reduction=reduction, label_smoothing=label_smoothing,
                )
            if (
                input.device.type == "musa"
                and weight is None
                and input.ndim == 2
                and (
                    (input.dtype == torch.float16 and label_smoothing > 0.0)
                    or input.shape[-1] >= 16384
                )
            ):
                return _s4000_ce(
                    input, target, ignore_index=ignore_index,
                    label_smoothing=label_smoothing, reduction=reduction,
                )
            return orig_ce(
                input, target, weight=weight, ignore_index=ignore_index,
                reduction=reduction, label_smoothing=label_smoothing,
            )

        F.cross_entropy = _ce_wrapper
        applied["cross_entropy"] = True

    if patch_norms and "norms" not in _ORIG:
        orig_ln = F.layer_norm
        orig_rms = getattr(F, "rms_norm", None)
        _ORIG["norms"] = (orig_ln, orig_rms)

        def _ln_wrapper(input, normalized_shape, weight=None, bias=None, eps=1e-5):
            if (
                input.device.type == "musa"
                and len(normalized_shape) == 1
                and input.shape[-1] == normalized_shape[0]
                and input.shape[-1] <= 8192
            ):
                return _s4000_ln(input, weight, bias, eps=eps)
            return orig_ln(input, normalized_shape, weight, bias, eps)

        F.layer_norm = _ln_wrapper
        if orig_rms is not None:
            def _rms_wrapper(input, normalized_shape, weight=None, eps=None):
                if (
                    input.device.type == "musa"
                    and len(normalized_shape) == 1
                    and input.shape[-1] == normalized_shape[0]
                ):
                    eff_eps = torch.finfo(input.dtype).eps if eps is None else eps
                    return _s4000_rms_norm(input, weight, eps=eff_eps)
                return orig_rms(input, normalized_shape, weight, eps)

            F.rms_norm = _rms_wrapper
        applied["norms"] = True

    if patch_sdpa and "sdpa" not in _ORIG:
        orig_sdpa = F.scaled_dot_product_attention
        _ORIG["sdpa"] = orig_sdpa

        def _sdpa_wrapper(
            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
        ):
            return sdpa_s4000(
                query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                is_causal=is_causal, scale=scale, enable_gqa=enable_gqa,
                orig_sdpa=orig_sdpa,
            )

        F.scaled_dot_product_attention = _sdpa_wrapper
        applied["sdpa"] = True

    if patch_sdpa_kernel and hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel") and "sdpa_kernel" not in _ORIG:
        orig_sdpa_kernel = torch.nn.attention.sdpa_kernel
        SDPBackend = torch.nn.attention.SDPBackend
        _ORIG["sdpa_kernel"] = orig_sdpa_kernel

        def _sdpa_kernel_wrapper(backends, set_priority: bool = False):
            blist = [backends] if isinstance(backends, SDPBackend) else list(backends)
            if SDPBackend.EFFICIENT_ATTENTION in blist:
                # Redirect unsupported EFFICIENT_ATTENTION cleanly on MUSA instead of raising!
                mapped = []
                for b in blist:
                    if b == SDPBackend.EFFICIENT_ATTENTION:
                        for cand in (SDPBackend.FLASH_ATTENTION, SDPBackend.MATH):
                            if cand not in mapped:
                                mapped.append(cand)
                    elif b not in mapped:
                        mapped.append(b)
                return orig_sdpa_kernel(mapped, set_priority=set_priority)
            return orig_sdpa_kernel(backends, set_priority=set_priority)

        torch.nn.attention.sdpa_kernel = _sdpa_kernel_wrapper
        applied["sdpa_kernel"] = True

    if patch_grouped_mm and "grouped_mm" not in _ORIG:
        orig_f_gmm = getattr(F, "grouped_mm", None)
        orig_t_gmm = getattr(torch, "grouped_mm", None)
        _ORIG["grouped_mm"] = (orig_f_gmm, orig_t_gmm)
        if orig_f_gmm is not None:
            F.grouped_mm = _s4000_grouped_mm
        if orig_t_gmm is not None:
            torch.grouped_mm = _s4000_grouped_mm
        applied["grouped_mm"] = True

    if patch_int8_mm and "_int_mm" not in _ORIG:
        orig_int_mm = torch._int_mm
        _ORIG["_int_mm"] = orig_int_mm

        def _int_mm_wrapper(self, mat2):
            if self.device.type == "musa" and self.dtype == torch.int8 and mat2.dtype == torch.int8:
                return _s4000_int8_mm(self, mat2)
            return orig_int_mm(self, mat2)

        torch._int_mm = _int_mm_wrapper
        applied["_int_mm"] = True

    if patch_scaled_mm and "_scaled_mm" not in _ORIG:
        orig_scaled_mm = torch._scaled_mm
        _ORIG["_scaled_mm"] = orig_scaled_mm

        def _scaled_mm_wrapper(
            input, mat2, scale_a, scale_b, bias=None, scale_result=None, out_dtype=None, use_fast_accum=False
        ):
            if input.device.type == "musa":
                return _s4000_scaled_mm(
                    input, mat2, scale_a=scale_a, scale_b=scale_b,
                    bias=bias, scale_result=scale_result, out_dtype=out_dtype,
                    use_fast_accum=use_fast_accum,
                )
            return orig_scaled_mm(
                input, mat2, scale_a=scale_a, scale_b=scale_b,
                bias=bias, scale_result=scale_result, out_dtype=out_dtype,
                use_fast_accum=use_fast_accum,
            )

        torch._scaled_mm = _scaled_mm_wrapper
        applied["_scaled_mm"] = True

    if patch_adamw_fused and "AdamW" not in _ORIG:
        orig_adamw = torch.optim.AdamW
        _ORIG["AdamW"] = orig_adamw

        def _adamw_factory(params, *args, fused=None, amsgrad=False, maximize=False, **kwargs):
            if fused:
                clean_kw = {
                    k: v for k, v in kwargs.items()
                    if k in ("lr", "betas", "eps", "weight_decay")
                }
                return S4000FusedAdamW(params, amsgrad=amsgrad, maximize=maximize, **clean_kw)
            return orig_adamw(params, *args, fused=fused, amsgrad=amsgrad, maximize=maximize, **kwargs)

        torch.optim.AdamW = _adamw_factory
        applied["AdamW"] = True

    _PATCHED = True
    return applied


def unpatch() -> None:
    """Restore all patched PyTorch functions to their original implementations."""
    global _PATCHED
    if "allow_tf32" in _ORIG:
        torch.backends.musa.matmul.allow_tf32 = _ORIG.pop("allow_tf32")
    if "conv2d" in _ORIG:
        F.conv2d = _ORIG.pop("conv2d")
    if "cross_entropy" in _ORIG:
        F.cross_entropy = _ORIG.pop("cross_entropy")
    if "norms" in _ORIG:
        orig_ln, orig_rms = _ORIG.pop("norms")
        F.layer_norm = orig_ln
        if orig_rms is not None:
            F.rms_norm = orig_rms
    if "sdpa" in _ORIG:
        F.scaled_dot_product_attention = _ORIG.pop("sdpa")
    if "sdpa_kernel" in _ORIG:
        torch.nn.attention.sdpa_kernel = _ORIG.pop("sdpa_kernel")
    if "grouped_mm" in _ORIG:
        orig_f_gmm, orig_t_gmm = _ORIG.pop("grouped_mm")
        if orig_f_gmm is not None:
            F.grouped_mm = orig_f_gmm
        if orig_t_gmm is not None:
            torch.grouped_mm = orig_t_gmm
    if "_int_mm" in _ORIG:
        torch._int_mm = _ORIG.pop("_int_mm")
    if "_scaled_mm" in _ORIG:
        torch._scaled_mm = _ORIG.pop("_scaled_mm")
    if "AdamW" in _ORIG:
        torch.optim.AdamW = _ORIG.pop("AdamW")
    _PATCHED = False


def is_patched() -> bool:
    return _PATCHED


@contextlib.contextmanager
def patched_context(**kwargs):
    """Context manager that applies s4000-ops patches temporarily."""
    patch(**kwargs)
    try:
        yield
    finally:
        unpatch()
