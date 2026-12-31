"""One-click reversible PyTorch patch layer for MTT S4000 (mp_22)."""

from __future__ import annotations

import contextlib
from typing import Any, Dict

import torch
import torch.nn.functional as F

from .ops.act import celu as _s4000_celu
from .ops.act import selu as _s4000_selu
from .ops.attention import _sdpa_backend_stack, sdpa_s4000
from .ops.compat import (
    _INT_DTYPES,
    fp64_clamp,
    fp64_cumprod,
    fp64_cumsum,
    fp64_layer_norm,
    fp64_log_softmax,
    fp64_softmax,
    fp64_unary,
    fp64_where,
    hfft as _s4000_hfft,
    hfft2 as _s4000_hfft2,
    hfftn as _s4000_hfftn,
    int_bmm as _s4000_int_bmm,
    int_matmul as _s4000_int_matmul,
    int_mm as _s4000_int_mm,
    irfft as _s4000_irfft,
    irfft2 as _s4000_irfft2,
    irfftn as _s4000_irfftn,
    stable_argsort as _s4000_stable_argsort,
    stable_sort as _s4000_stable_sort,
)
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

_FP64_UNARY_OPS = (
    "exp", "log", "log2", "log10", "sqrt", "rsqrt",
    "tan", "acos", "atan", "tanh", "erf", "sigmoid",
    "floor", "round", "relu",
)


def patch(
    *,
    enable_tf32: bool = False,
    strict_fp32_conv: bool = False,
    patch_cross_entropy: bool = True,
    patch_norms: bool = True,
    patch_activations: bool = True,
    patch_fft: bool = True,
    patch_sort: bool = True,
    patch_sdpa: bool = True,
    patch_sdpa_kernel: bool = True,
    patch_grouped_mm: bool = True,
    patch_int8_mm: bool = True,
    patch_int_matmul: bool = True,
    patch_scaled_mm: bool = True,
    patch_fp64: bool = True,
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
            if input.device.type == "musa":
                if input.dtype == torch.float64:
                    return fp64_layer_norm(input, normalized_shape, weight, bias, eps=eps)
                if len(normalized_shape) == 1 and input.shape[-1] == normalized_shape[0] and input.shape[-1] <= 8192:
                    return _s4000_ln(input, weight, bias, eps=eps)
            return orig_ln(input, normalized_shape, weight, bias, eps)

        F.layer_norm = _ln_wrapper
        if orig_rms is not None:
            def _rms_wrapper(input, normalized_shape, weight=None, eps=None):
                if (
                    input.device.type == "musa"
                    and len(normalized_shape) == 1
                    and input.shape[-1] == normalized_shape[0]
                    and input.dtype != torch.float64
                ):
                    eff_eps = torch.finfo(input.dtype).eps if eps is None else eps
                    return _s4000_rms_norm(input, weight, eps=eff_eps)
                return orig_rms(input, normalized_shape, weight, eps)

            F.rms_norm = _rms_wrapper
        applied["norms"] = True

    if patch_activations and "activations" not in _ORIG:
        orig_f_selu = F.selu
        orig_t_selu = torch.selu
        orig_t_selu_ = torch.selu_
        orig_f_celu = F.celu
        orig_t_celu = torch.celu
        orig_t_celu_ = torch.celu_
        _ORIG["activations"] = (
            orig_f_selu, orig_t_selu, orig_t_selu_,
            orig_f_celu, orig_t_celu, orig_t_celu_,
        )

        def _f_selu_wrapper(input, inplace=False):
            if input.device.type == "musa" and input.numel() > 0:
                return _s4000_selu(input, inplace=inplace)
            return orig_f_selu(input, inplace=inplace)

        def _t_selu_wrapper(input):
            if input.device.type == "musa" and input.numel() > 0:
                return _s4000_selu(input, inplace=False)
            return orig_t_selu(input)

        def _t_selu_inplace_wrapper(input):
            if input.device.type == "musa" and input.numel() > 0:
                return _s4000_selu(input, inplace=True)
            return orig_t_selu_(input)

        def _f_celu_wrapper(input, alpha=1.0, inplace=False):
            if input.device.type == "musa" and input.numel() > 0:
                return _s4000_celu(input, alpha=alpha, inplace=inplace)
            return orig_f_celu(input, alpha=alpha, inplace=inplace)

        def _t_celu_wrapper(input, alpha=1.0):
            if input.device.type == "musa" and input.numel() > 0:
                return _s4000_celu(input, alpha=alpha, inplace=False)
            return orig_t_celu(input, alpha=alpha)

        def _t_celu_inplace_wrapper(input, alpha=1.0):
            if input.device.type == "musa" and input.numel() > 0:
                return _s4000_celu(input, alpha=alpha, inplace=True)
            return orig_t_celu_(input, alpha=alpha)

        F.selu = _f_selu_wrapper
        torch.selu = _t_selu_wrapper
        torch.selu_ = _t_selu_inplace_wrapper
        F.celu = _f_celu_wrapper
        torch.celu = _t_celu_wrapper
        torch.celu_ = _t_celu_inplace_wrapper
        applied["activations"] = True

    if patch_fft and "fft" not in _ORIG:
        orig_fft_fns = {
            "irfft": torch.fft.irfft,
            "hfft": torch.fft.hfft,
            "irfft2": torch.fft.irfft2,
            "irfftn": torch.fft.irfftn,
            "hfft2": torch.fft.hfft2,
            "hfftn": torch.fft.hfftn,
        }
        _ORIG["fft"] = orig_fft_fns
        repl_fft = {
            "irfft": _s4000_irfft,
            "hfft": _s4000_hfft,
            "irfft2": _s4000_irfft2,
            "irfftn": _s4000_irfftn,
            "hfft2": _s4000_hfft2,
            "hfftn": _s4000_hfftn,
        }
        for name, orig_fn in orig_fft_fns.items():
            s4_fn = repl_fft[name]

            def _make_fft_wrapper(ofn, sfn):
                def _w(input, *args, **kwargs):
                    if isinstance(input, torch.Tensor) and input.device.type == "musa":
                        return sfn(input, *args, **kwargs)
                    return ofn(input, *args, **kwargs)
                return _w

            setattr(torch.fft, name, _make_fft_wrapper(orig_fn, s4_fn))
        applied["fft"] = True

    if patch_sort and "sort" not in _ORIG:
        orig_t_sort = torch.sort
        orig_t_argsort = torch.argsort
        orig_ten_sort = torch.Tensor.sort
        orig_ten_argsort = torch.Tensor.argsort
        _ORIG["sort"] = (orig_t_sort, orig_t_argsort, orig_ten_sort, orig_ten_argsort)

        def _sort_wrapper(input, dim=-1, descending=False, stable=False, *, out=None):
            if input.device.type == "musa" and (bool(stable) or input.dtype == torch.float64):
                res = _s4000_stable_sort(input, dim=dim, descending=descending, orig_sort=orig_t_sort)
                if out is not None:
                    out[0].copy_(res.values)
                    out[1].copy_(res.indices)
                    return out
                return res
            if out is not None:
                return orig_t_sort(input, dim=dim, descending=descending, stable=stable, out=out)
            return orig_t_sort(input, dim=dim, descending=descending, stable=stable)

        def _argsort_wrapper(input, dim=-1, descending=False, stable=False):
            if input.device.type == "musa" and (bool(stable) or input.dtype == torch.float64):
                return _s4000_stable_argsort(input, dim=dim, descending=descending, orig_sort=orig_t_sort)
            return orig_t_argsort(input, dim=dim, descending=descending, stable=stable)

        def _ten_sort_wrapper(self, dim=-1, descending=False, stable=False):
            if self.device.type == "musa" and (bool(stable) or self.dtype == torch.float64):
                return _s4000_stable_sort(self, dim=dim, descending=descending, orig_sort=orig_t_sort)
            return orig_ten_sort(self, dim=dim, descending=descending, stable=stable)

        def _ten_argsort_wrapper(self, dim=-1, descending=False, stable=False):
            if self.device.type == "musa" and (bool(stable) or self.dtype == torch.float64):
                return _s4000_stable_argsort(self, dim=dim, descending=descending, orig_sort=orig_t_sort)
            return orig_ten_argsort(self, dim=dim, descending=descending, stable=stable)

        torch.sort = _sort_wrapper
        torch.argsort = _argsort_wrapper
        torch.Tensor.sort = _ten_sort_wrapper
        torch.Tensor.argsort = _ten_argsort_wrapper
        applied["sort"] = True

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

        @contextlib.contextmanager
        def _sdpa_kernel_wrapper(backends, set_priority: bool = False):
            # Keep the exact PyTorch SDP flags intact! sdpa_s4000 reads torch._C._get_*_sdp_enabled()
            # directly so genuine O(N)-memory EFFICIENT_ATTENTION and D>128 FLASH_ATTENTION work
            # identically whether sdpa_kernel was imported before or after s4000_ops.patch().
            blist = [backends] if isinstance(backends, SDPBackend) else list(backends)
            bset = set(blist)
            stack = _sdpa_backend_stack()
            if bset == {SDPBackend.EFFICIENT_ATTENTION}:
                stack.append("efficient_only")
                try:
                    with orig_sdpa_kernel(backends, set_priority=set_priority):
                        yield
                finally:
                    stack.pop()
            elif bset == {SDPBackend.FLASH_ATTENTION}:
                stack.append("flash_only")
                try:
                    with orig_sdpa_kernel(backends, set_priority=set_priority):
                        yield
                finally:
                    stack.pop()
            else:
                with orig_sdpa_kernel(backends, set_priority=set_priority):
                    yield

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

    if patch_int_matmul and "int_matmul" not in _ORIG:
        orig_matmul = torch.matmul
        orig_mm = torch.mm
        orig_bmm = torch.bmm
        orig_ten_matmul = torch.Tensor.__matmul__
        orig_ten_matmul_m = torch.Tensor.matmul
        orig_ten_mm = torch.Tensor.mm
        orig_ten_bmm = torch.Tensor.bmm
        _ORIG["int_matmul"] = (
            orig_matmul, orig_mm, orig_bmm,
            orig_ten_matmul, orig_ten_matmul_m, orig_ten_mm, orig_ten_bmm,
        )

        def _is_musa_int(a, b) -> bool:
            return (
                isinstance(a, torch.Tensor)
                and isinstance(b, torch.Tensor)
                and a.device.type == "musa"
                and a.dtype in _INT_DTYPES
                and b.dtype in _INT_DTYPES
            )

        def _matmul_wrapper(input, other, *, out=None):
            if _is_musa_int(input, other):
                res = _s4000_int_matmul(input, other)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_matmul(input, other, out=out)
            return orig_matmul(input, other)

        def _mm_wrapper(input, mat2, *, out=None):
            if _is_musa_int(input, mat2):
                res = _s4000_int_mm(input, mat2)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_mm(input, mat2, out=out)
            return orig_mm(input, mat2)

        def _bmm_wrapper(input, mat2, *, out=None):
            if _is_musa_int(input, mat2):
                res = _s4000_int_bmm(input, mat2)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_bmm(input, mat2, out=out)
            return orig_bmm(input, mat2)

        def _ten_matmul_wrapper(self, other):
            if _is_musa_int(self, other):
                return _s4000_int_matmul(self, other)
            return orig_ten_matmul(self, other)

        def _ten_matmul_m_wrapper(self, other):
            if _is_musa_int(self, other):
                return _s4000_int_matmul(self, other)
            return orig_ten_matmul_m(self, other)

        def _ten_mm_wrapper(self, mat2):
            if _is_musa_int(self, mat2):
                return _s4000_int_mm(self, mat2)
            return orig_ten_mm(self, mat2)

        def _ten_bmm_wrapper(self, mat2):
            if _is_musa_int(self, mat2):
                return _s4000_int_bmm(self, mat2)
            return orig_ten_bmm(self, mat2)

        torch.matmul = _matmul_wrapper
        torch.mm = _mm_wrapper
        torch.bmm = _bmm_wrapper
        torch.Tensor.__matmul__ = _ten_matmul_wrapper
        torch.Tensor.matmul = _ten_matmul_m_wrapper
        torch.Tensor.mm = _ten_mm_wrapper
        torch.Tensor.bmm = _ten_bmm_wrapper
        applied["int_matmul"] = True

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

    if patch_fp64 and "fp64" not in _ORIG:
        saved_fp64: Dict[str, Any] = {"torch": {}, "tensor": {}, "F": {}}

        for op_name in _FP64_UNARY_OPS:
            orig_t = getattr(torch, op_name)
            saved_fp64["torch"][op_name] = orig_t

            def _make_t_unary(ofn, name):
                def _w(input, *args, out=None, **kwargs):
                    if (
                        isinstance(input, torch.Tensor)
                        and input.device.type == "musa"
                        and input.dtype == torch.float64
                        and not args
                        and not kwargs
                    ):
                        res = fp64_unary(input, name)
                        if out is not None:
                            out.copy_(res)
                            return out
                        return res
                    if out is not None:
                        return ofn(input, *args, out=out, **kwargs)
                    return ofn(input, *args, **kwargs)
                return _w

            setattr(torch, op_name, _make_t_unary(orig_t, op_name))

            if hasattr(torch.Tensor, op_name):
                orig_m = getattr(torch.Tensor, op_name)
                saved_fp64["tensor"][op_name] = orig_m

                def _make_m_unary(ofn, name):
                    def _w(self, *args, **kwargs):
                        if self.device.type == "musa" and self.dtype == torch.float64 and not args and not kwargs:
                            return fp64_unary(self, name)
                        return ofn(self, *args, **kwargs)
                    return _w

                setattr(torch.Tensor, op_name, _make_m_unary(orig_m, op_name))

        # Functional activations in FP64 (silu, gelu, relu, sigmoid, tanh)
        for fname in ("relu", "silu", "gelu", "sigmoid", "tanh", "softmax", "log_softmax"):
            orig_f = getattr(F, fname)
            saved_fp64["F"][fname] = orig_f

        orig_f_relu = saved_fp64["F"]["relu"]
        def _f_relu_w(input, inplace=False):
            if input.device.type == "musa" and input.dtype == torch.float64:
                res = fp64_unary(input, "relu")
                if inplace:
                    input.copy_(res)
                    return input
                return res
            return orig_f_relu(input, inplace=inplace)
        F.relu = _f_relu_w

        orig_f_silu = saved_fp64["F"]["silu"]
        def _f_silu_w(input, inplace=False):
            if input.device.type == "musa" and input.dtype == torch.float64:
                res = fp64_unary(input, "silu")
                if inplace:
                    input.copy_(res)
                    return input
                return res
            return orig_f_silu(input, inplace=inplace)
        F.silu = _f_silu_w

        orig_f_gelu = saved_fp64["F"]["gelu"]
        def _f_gelu_w(input, approximate="none"):
            if input.device.type == "musa" and input.dtype == torch.float64:
                return fp64_unary(input, "gelu_tanh" if approximate == "tanh" else "gelu_none")
            return orig_f_gelu(input, approximate=approximate)
        F.gelu = _f_gelu_w

        orig_f_sig = saved_fp64["F"]["sigmoid"]
        def _f_sig_w(input):
            if input.device.type == "musa" and input.dtype == torch.float64:
                return fp64_unary(input, "sigmoid")
            return orig_f_sig(input)
        F.sigmoid = _f_sig_w

        orig_f_tanh = saved_fp64["F"]["tanh"]
        def _f_tanh_w(input):
            if input.device.type == "musa" and input.dtype == torch.float64:
                return fp64_unary(input, "tanh")
            return orig_f_tanh(input)
        F.tanh = _f_tanh_w

        orig_f_sm = saved_fp64["F"]["softmax"]
        def _f_sm_w(input, dim=None, _stacklevel=3, dtype=None):
            if input.device.type == "musa" and input.dtype == torch.float64 and (dtype is None or dtype == torch.float64):
                d = (-1 if input.ndim <= 1 else 1) if dim is None else dim
                return fp64_softmax(input, d)
            return orig_f_sm(input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)
        F.softmax = _f_sm_w

        orig_f_lsm = saved_fp64["F"]["log_softmax"]
        def _f_lsm_w(input, dim=None, _stacklevel=3, dtype=None):
            if input.device.type == "musa" and input.dtype == torch.float64 and (dtype is None or dtype == torch.float64):
                d = (-1 if input.ndim <= 1 else 1) if dim is None else dim
                return fp64_log_softmax(input, d)
            return orig_f_lsm(input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)
        F.log_softmax = _f_lsm_w

        # torch.softmax / log_softmax / cumsum / cumprod (+ Tensor methods)
        for name, fn_impl in [
            ("softmax", fp64_softmax),
            ("log_softmax", fp64_log_softmax),
            ("cumsum", fp64_cumsum),
            ("cumprod", fp64_cumprod),
        ]:
            orig_t = getattr(torch, name)
            saved_fp64["torch"][name] = orig_t

            def _make_t_dim(ofn, sfn, is_cum):
                def _w(input, dim, *, dtype=None, out=None):
                    if input.device.type == "musa" and input.dtype == torch.float64 and (dtype is None or dtype == torch.float64):
                        res = sfn(input, dim)
                        if out is not None:
                            out.copy_(res)
                            return out
                        return res
                    kw = {}
                    if dtype is not None:
                        kw["dtype"] = dtype
                    if out is not None:
                        kw["out"] = out
                    return ofn(input, dim, **kw)
                return _w

            setattr(torch, name, _make_t_dim(orig_t, fn_impl, name.startswith("cum")))

            if hasattr(torch.Tensor, name):
                orig_m = getattr(torch.Tensor, name)
                saved_fp64["tensor"][name] = orig_m

                def _make_m_dim(ofn, sfn):
                    def _w(self, dim, dtype=None):
                        if self.device.type == "musa" and self.dtype == torch.float64 and (dtype is None or dtype == torch.float64):
                            return sfn(self, dim)
                        return ofn(self, dim, dtype=dtype) if dtype is not None else ofn(self, dim)
                    return _w

                setattr(torch.Tensor, name, _make_m_dim(orig_m, fn_impl))

        # torch.clamp & torch.where for float64 (missing in muDNN DOUBLE)
        orig_clamp = torch.clamp
        orig_t_clamp = torch.Tensor.clamp
        orig_where = torch.where
        saved_fp64["torch"]["clamp"] = orig_clamp
        saved_fp64["tensor"]["clamp"] = orig_t_clamp
        saved_fp64["torch"]["where"] = orig_where

        def _clamp_w(input, min=None, max=None, *, out=None):
            if (
                isinstance(input, torch.Tensor)
                and input.device.type == "musa"
                and input.dtype == torch.float64
                and not isinstance(min, torch.Tensor)
                and not isinstance(max, torch.Tensor)
            ):
                res = fp64_clamp(input, min=min, max=max)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_clamp(input, min=min, max=max, out=out)
            return orig_clamp(input, min=min, max=max)

        def _t_clamp_w(self, min=None, max=None):
            if (
                self.device.type == "musa"
                and self.dtype == torch.float64
                and not isinstance(min, torch.Tensor)
                and not isinstance(max, torch.Tensor)
            ):
                return fp64_clamp(self, min=min, max=max)
            return orig_t_clamp(self, min=min, max=max)

        def _where_w(condition, *args, **kwargs):
            if len(args) == 2 and not kwargs:
                a, b = args
                is_fp64_musa = (
                    isinstance(condition, torch.Tensor)
                    and condition.device.type == "musa"
                    and (
                        (isinstance(a, torch.Tensor) and a.dtype == torch.float64)
                        or (isinstance(b, torch.Tensor) and b.dtype == torch.float64)
                    )
                )
                if is_fp64_musa:
                    return fp64_where(condition, a, b)
            return orig_where(condition, *args, **kwargs)

        torch.clamp = _clamp_w
        torch.Tensor.clamp = _t_clamp_w
        torch.where = _where_w

        _ORIG["fp64"] = saved_fp64
        applied["fp64"] = True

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
    if "activations" in _ORIG:
        orig_f_selu, orig_t_selu, orig_t_selu_, orig_f_celu, orig_t_celu, orig_t_celu_ = _ORIG.pop("activations")
        F.selu = orig_f_selu
        torch.selu = orig_t_selu
        torch.selu_ = orig_t_selu_
        F.celu = orig_f_celu
        torch.celu = orig_t_celu
        torch.celu_ = orig_t_celu_
    if "fft" in _ORIG:
        for name, ofn in _ORIG.pop("fft").items():
            setattr(torch.fft, name, ofn)
    if "sort" in _ORIG:
        orig_t_sort, orig_t_argsort, orig_ten_sort, orig_ten_argsort = _ORIG.pop("sort")
        torch.sort = orig_t_sort
        torch.argsort = orig_t_argsort
        torch.Tensor.sort = orig_ten_sort
        torch.Tensor.argsort = orig_ten_argsort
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
    if "int_matmul" in _ORIG:
        orig_matmul, orig_mm, orig_bmm, orig_ten_matmul, orig_ten_matmul_m, orig_ten_mm, orig_ten_bmm = _ORIG.pop("int_matmul")
        torch.matmul = orig_matmul
        torch.mm = orig_mm
        torch.bmm = orig_bmm
        torch.Tensor.__matmul__ = orig_ten_matmul
        torch.Tensor.matmul = orig_ten_matmul_m
        torch.Tensor.mm = orig_ten_mm
        torch.Tensor.bmm = orig_ten_bmm
    if "_scaled_mm" in _ORIG:
        torch._scaled_mm = _ORIG.pop("_scaled_mm")
    if "fp64" in _ORIG:
        saved = _ORIG.pop("fp64")
        for name, ofn in saved["torch"].items():
            setattr(torch, name, ofn)
        for name, ofn in saved["tensor"].items():
            setattr(torch.Tensor, name, ofn)
        for name, ofn in saved["F"].items():
            setattr(F, name, ofn)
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
