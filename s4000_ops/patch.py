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
    fp64_addmm,
    fp64_addmv,
    fp64_argmax,
    fp64_argmin,
    fp64_baddbmm,
    fp64_bmm,
    fp64_clamp,
    fp64_cumprod,
    fp64_cumsum,
    fp64_dot,
    fp64_einsum,
    fp64_layer_norm,
    fp64_linear,
    fp64_log_softmax,
    fp64_logsumexp,
    fp64_matmul,
    fp64_matrix_exp,
    fp64_max_dim,
    fp64_maximum,
    fp64_min_dim,
    fp64_minimum,
    fp64_mv,
    fp64_slogdet,
    fp64_softmax,
    fp64_topk,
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
    linalg_matrix_rank as _s4000_matrix_rank,
    linalg_pinv as _s4000_pinv,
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
    patch_linalg: bool = True,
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

        # FP64 matmul / linear / einsum family
        raw_mm = _ORIG["int_matmul"][1] if "int_matmul" in _ORIG else torch.mm
        raw_sort = _ORIG["sort"][0] if "sort" in _ORIG else torch.sort

        for name in (
            "matmul", "bmm", "addmm", "baddbmm", "mv", "addmv", "dot", "einsum",
            "argmax", "argmin", "max", "min", "maximum", "minimum", "topk", "logsumexp",
        ):
            saved_fp64["torch"][name] = getattr(torch, name)
        for name in (
            "__matmul__", "matmul", "bmm", "addmm", "baddbmm", "mv", "addmv", "dot",
            "argmax", "argmin", "max", "min", "maximum", "minimum", "topk", "logsumexp",
        ):
            if hasattr(torch.Tensor, name):
                saved_fp64["tensor"][name] = getattr(torch.Tensor, name)
        saved_fp64["F"]["linear"] = F.linear

        def _is_musa_fp64(t) -> bool:
            return isinstance(t, torch.Tensor) and t.device.type == "musa" and t.dtype == torch.float64

        orig_mm_t = saved_fp64["torch"]["matmul"]
        def _fp64_matmul_w(input, other, *, out=None):
            if _is_musa_fp64(input) and _is_musa_fp64(other) and (input.ndim != 2 or other.ndim != 2):
                res = fp64_matmul(input, other, orig_mm=raw_mm)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_mm_t(input, other, out=out)
            return orig_mm_t(input, other)
        torch.matmul = _fp64_matmul_w

        orig_ten_dunder_mm = saved_fp64["tensor"]["__matmul__"]
        def _fp64_ten_dunder_mm_w(self, other):
            if _is_musa_fp64(self) and _is_musa_fp64(other) and (self.ndim != 2 or other.ndim != 2):
                return fp64_matmul(self, other, orig_mm=raw_mm)
            return orig_ten_dunder_mm(self, other)
        torch.Tensor.__matmul__ = _fp64_ten_dunder_mm_w

        orig_ten_mm_m = saved_fp64["tensor"]["matmul"]
        def _fp64_ten_mm_m_w(self, other):
            if _is_musa_fp64(self) and _is_musa_fp64(other) and (self.ndim != 2 or other.ndim != 2):
                return fp64_matmul(self, other, orig_mm=raw_mm)
            return orig_ten_mm_m(self, other)
        torch.Tensor.matmul = _fp64_ten_mm_m_w

        orig_bmm_t = saved_fp64["torch"]["bmm"]
        def _fp64_bmm_w(input, mat2, *, out=None):
            if _is_musa_fp64(input) and _is_musa_fp64(mat2):
                res = fp64_bmm(input, mat2)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_bmm_t(input, mat2, out=out)
            return orig_bmm_t(input, mat2)
        torch.bmm = _fp64_bmm_w

        orig_ten_bmm_m = saved_fp64["tensor"]["bmm"]
        def _fp64_ten_bmm_w(self, mat2):
            if _is_musa_fp64(self) and _is_musa_fp64(mat2):
                return fp64_bmm(self, mat2)
            return orig_ten_bmm_m(self, mat2)
        torch.Tensor.bmm = _fp64_ten_bmm_w

        orig_addmm_t = saved_fp64["torch"]["addmm"]
        def _fp64_addmm_w(input, mat1, mat2, *, beta=1, alpha=1, out=None):
            if _is_musa_fp64(input) and _is_musa_fp64(mat1) and _is_musa_fp64(mat2):
                res = fp64_addmm(input, mat1, mat2, beta=beta, alpha=alpha, orig_mm=raw_mm)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_addmm_t(input, mat1, mat2, beta=beta, alpha=alpha, out=out)
            return orig_addmm_t(input, mat1, mat2, beta=beta, alpha=alpha)
        torch.addmm = _fp64_addmm_w

        orig_ten_addmm = saved_fp64["tensor"]["addmm"]
        def _fp64_ten_addmm_w(self, mat1, mat2, *, beta=1, alpha=1):
            if _is_musa_fp64(self) and _is_musa_fp64(mat1) and _is_musa_fp64(mat2):
                return fp64_addmm(self, mat1, mat2, beta=beta, alpha=alpha, orig_mm=raw_mm)
            return orig_ten_addmm(self, mat1, mat2, beta=beta, alpha=alpha)
        torch.Tensor.addmm = _fp64_ten_addmm_w

        orig_baddbmm_t = saved_fp64["torch"]["baddbmm"]
        def _fp64_baddbmm_w(input, batch1, batch2, *, beta=1, alpha=1, out=None):
            if _is_musa_fp64(input) and _is_musa_fp64(batch1) and _is_musa_fp64(batch2):
                res = fp64_baddbmm(input, batch1, batch2, beta=beta, alpha=alpha)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_baddbmm_t(input, batch1, batch2, beta=beta, alpha=alpha, out=out)
            return orig_baddbmm_t(input, batch1, batch2, beta=beta, alpha=alpha)
        torch.baddbmm = _fp64_baddbmm_w

        orig_ten_baddbmm = saved_fp64["tensor"]["baddbmm"]
        def _fp64_ten_baddbmm_w(self, batch1, batch2, *, beta=1, alpha=1):
            if _is_musa_fp64(self) and _is_musa_fp64(batch1) and _is_musa_fp64(batch2):
                return fp64_baddbmm(self, batch1, batch2, beta=beta, alpha=alpha)
            return orig_ten_baddbmm(self, batch1, batch2, beta=beta, alpha=alpha)
        torch.Tensor.baddbmm = _fp64_ten_baddbmm_w

        orig_mv_t = saved_fp64["torch"]["mv"]
        def _fp64_mv_w(input, vec, *, out=None):
            if _is_musa_fp64(input) and _is_musa_fp64(vec):
                res = fp64_mv(input, vec, orig_mm=raw_mm)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_mv_t(input, vec, out=out)
            return orig_mv_t(input, vec)
        torch.mv = _fp64_mv_w

        orig_ten_mv = saved_fp64["tensor"]["mv"]
        def _fp64_ten_mv_w(self, vec):
            if _is_musa_fp64(self) and _is_musa_fp64(vec):
                return fp64_mv(self, vec, orig_mm=raw_mm)
            return orig_ten_mv(self, vec)
        torch.Tensor.mv = _fp64_ten_mv_w

        orig_addmv_t = saved_fp64["torch"]["addmv"]
        def _fp64_addmv_w(input, mat, vec, *, beta=1, alpha=1, out=None):
            if _is_musa_fp64(input) and _is_musa_fp64(mat) and _is_musa_fp64(vec):
                res = fp64_addmv(input, mat, vec, beta=beta, alpha=alpha, orig_mm=raw_mm)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_addmv_t(input, mat, vec, beta=beta, alpha=alpha, out=out)
            return orig_addmv_t(input, mat, vec, beta=beta, alpha=alpha)
        torch.addmv = _fp64_addmv_w

        orig_ten_addmv = saved_fp64["tensor"]["addmv"]
        def _fp64_ten_addmv_w(self, mat, vec, *, beta=1, alpha=1):
            if _is_musa_fp64(self) and _is_musa_fp64(mat) and _is_musa_fp64(vec):
                return fp64_addmv(self, mat, vec, beta=beta, alpha=alpha, orig_mm=raw_mm)
            return orig_ten_addmv(self, mat, vec, beta=beta, alpha=alpha)
        torch.Tensor.addmv = _fp64_ten_addmv_w

        orig_dot_t = saved_fp64["torch"]["dot"]
        def _fp64_dot_w(input, tensor, *, out=None):
            if _is_musa_fp64(input) and _is_musa_fp64(tensor):
                res = fp64_dot(input, tensor)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_dot_t(input, tensor, out=out)
            return orig_dot_t(input, tensor)
        torch.dot = _fp64_dot_w

        orig_ten_dot = saved_fp64["tensor"]["dot"]
        def _fp64_ten_dot_w(self, tensor):
            if _is_musa_fp64(self) and _is_musa_fp64(tensor):
                return fp64_dot(self, tensor)
            return orig_ten_dot(self, tensor)
        torch.Tensor.dot = _fp64_ten_dot_w

        orig_f_linear = saved_fp64["F"]["linear"]
        def _fp64_linear_w(input, weight, bias=None):
            if _is_musa_fp64(input) and _is_musa_fp64(weight):
                return fp64_linear(input, weight, bias, orig_mm=raw_mm)
            return orig_f_linear(input, weight, bias)
        F.linear = _fp64_linear_w

        orig_einsum = saved_fp64["torch"]["einsum"]
        def _fp64_einsum_w(*args):
            if len(args) >= 2 and isinstance(args[0], str):
                ops = list(args[1]) if (len(args) == 2 and isinstance(args[1], (list, tuple))) else list(args[1:])
                if ops and all(isinstance(t, torch.Tensor) and t.device.type == "musa" for t in ops) and any(
                    t.dtype == torch.float64 for t in ops
                ):
                    ops64 = [t.to(torch.float64) for t in ops]
                    return fp64_einsum(args[0], *ops64)
            return orig_einsum(*args)
        torch.einsum = _fp64_einsum_w

        # FP64 reductions & selection: argmax, argmin, max/min, maximum/minimum, topk, logsumexp
        orig_argmax = saved_fp64["torch"]["argmax"]
        def _fp64_argmax_w(input, dim=None, keepdim=False):
            if _is_musa_fp64(input):
                return fp64_argmax(input, dim=dim, keepdim=keepdim)
            return orig_argmax(input, dim=dim, keepdim=keepdim)
        torch.argmax = _fp64_argmax_w

        orig_ten_argmax = saved_fp64["tensor"]["argmax"]
        def _fp64_ten_argmax_w(self, dim=None, keepdim=False):
            if _is_musa_fp64(self):
                return fp64_argmax(self, dim=dim, keepdim=keepdim)
            return orig_ten_argmax(self, dim=dim, keepdim=keepdim)
        torch.Tensor.argmax = _fp64_ten_argmax_w

        orig_argmin = saved_fp64["torch"]["argmin"]
        def _fp64_argmin_w(input, dim=None, keepdim=False):
            if _is_musa_fp64(input):
                return fp64_argmin(input, dim=dim, keepdim=keepdim)
            return orig_argmin(input, dim=dim, keepdim=keepdim)
        torch.argmin = _fp64_argmin_w

        orig_ten_argmin = saved_fp64["tensor"]["argmin"]
        def _fp64_ten_argmin_w(self, dim=None, keepdim=False):
            if _is_musa_fp64(self):
                return fp64_argmin(self, dim=dim, keepdim=keepdim)
            return orig_ten_argmin(self, dim=dim, keepdim=keepdim)
        torch.Tensor.argmin = _fp64_ten_argmin_w

        orig_maximum = saved_fp64["torch"]["maximum"]
        def _fp64_maximum_w(input, other, *, out=None):
            if _is_musa_fp64(input) or _is_musa_fp64(other):
                if isinstance(input, torch.Tensor) and isinstance(other, torch.Tensor) and input.device.type == "musa" and other.device.type == "musa":
                    res = fp64_maximum(input, other)
                    if out is not None:
                        out.copy_(res)
                        return out
                    return res
            if out is not None:
                return orig_maximum(input, other, out=out)
            return orig_maximum(input, other)
        torch.maximum = _fp64_maximum_w

        orig_ten_maximum = saved_fp64["tensor"]["maximum"]
        def _fp64_ten_maximum_w(self, other):
            if (_is_musa_fp64(self) or _is_musa_fp64(other)) and isinstance(other, torch.Tensor) and self.device.type == "musa" and other.device.type == "musa":
                return fp64_maximum(self, other)
            return orig_ten_maximum(self, other)
        torch.Tensor.maximum = _fp64_ten_maximum_w

        orig_minimum = saved_fp64["torch"]["minimum"]
        def _fp64_minimum_w(input, other, *, out=None):
            if _is_musa_fp64(input) or _is_musa_fp64(other):
                if isinstance(input, torch.Tensor) and isinstance(other, torch.Tensor) and input.device.type == "musa" and other.device.type == "musa":
                    res = fp64_minimum(input, other)
                    if out is not None:
                        out.copy_(res)
                        return out
                    return res
            if out is not None:
                return orig_minimum(input, other, out=out)
            return orig_minimum(input, other)
        torch.minimum = _fp64_minimum_w

        orig_ten_minimum = saved_fp64["tensor"]["minimum"]
        def _fp64_ten_minimum_w(self, other):
            if (_is_musa_fp64(self) or _is_musa_fp64(other)) and isinstance(other, torch.Tensor) and self.device.type == "musa" and other.device.type == "musa":
                return fp64_minimum(self, other)
            return orig_ten_minimum(self, other)
        torch.Tensor.minimum = _fp64_ten_minimum_w

        orig_max = saved_fp64["torch"]["max"]
        def _fp64_max_w(input, *args, **kwargs):
            if _is_musa_fp64(input):
                if len(args) == 1 and isinstance(args[0], torch.Tensor) and args[0].device.type == "musa":
                    res = fp64_maximum(input, args[0])
                    out = kwargs.get("out")
                    if out is not None:
                        out.copy_(res)
                        return out
                    return res
                if (len(args) >= 1 and isinstance(args[0], int)) or "dim" in kwargs:
                    dim = args[0] if len(args) >= 1 else kwargs["dim"]
                    keepdim = args[1] if len(args) >= 2 else kwargs.get("keepdim", False)
                    res = fp64_max_dim(input, dim=dim, keepdim=keepdim)
                    out = kwargs.get("out")
                    if out is not None:
                        out[0].copy_(res.values)
                        out[1].copy_(res.indices)
                        return out
                    return res
            return orig_max(input, *args, **kwargs)
        torch.max = _fp64_max_w

        orig_ten_max = saved_fp64["tensor"]["max"]
        def _fp64_ten_max_w(self, *args, **kwargs):
            if _is_musa_fp64(self):
                if len(args) == 1 and isinstance(args[0], torch.Tensor) and args[0].device.type == "musa":
                    return fp64_maximum(self, args[0])
                if (len(args) >= 1 and isinstance(args[0], int)) or "dim" in kwargs:
                    dim = args[0] if len(args) >= 1 else kwargs["dim"]
                    keepdim = args[1] if len(args) >= 2 else kwargs.get("keepdim", False)
                    return fp64_max_dim(self, dim=dim, keepdim=keepdim)
            return orig_ten_max(self, *args, **kwargs)
        torch.Tensor.max = _fp64_ten_max_w

        orig_min = saved_fp64["torch"]["min"]
        def _fp64_min_w(input, *args, **kwargs):
            if _is_musa_fp64(input):
                if len(args) == 1 and isinstance(args[0], torch.Tensor) and args[0].device.type == "musa":
                    res = fp64_minimum(input, args[0])
                    out = kwargs.get("out")
                    if out is not None:
                        out.copy_(res)
                        return out
                    return res
                if (len(args) >= 1 and isinstance(args[0], int)) or "dim" in kwargs:
                    dim = args[0] if len(args) >= 1 else kwargs["dim"]
                    keepdim = args[1] if len(args) >= 2 else kwargs.get("keepdim", False)
                    res = fp64_min_dim(input, dim=dim, keepdim=keepdim)
                    out = kwargs.get("out")
                    if out is not None:
                        out[0].copy_(res.values)
                        out[1].copy_(res.indices)
                        return out
                    return res
            return orig_min(input, *args, **kwargs)
        torch.min = _fp64_min_w

        orig_ten_min = saved_fp64["tensor"]["min"]
        def _fp64_ten_min_w(self, *args, **kwargs):
            if _is_musa_fp64(self):
                if len(args) == 1 and isinstance(args[0], torch.Tensor) and args[0].device.type == "musa":
                    return fp64_minimum(self, args[0])
                if (len(args) >= 1 and isinstance(args[0], int)) or "dim" in kwargs:
                    dim = args[0] if len(args) >= 1 else kwargs["dim"]
                    keepdim = args[1] if len(args) >= 2 else kwargs.get("keepdim", False)
                    return fp64_min_dim(self, dim=dim, keepdim=keepdim)
            return orig_ten_min(self, *args, **kwargs)
        torch.Tensor.min = _fp64_ten_min_w

        orig_topk = saved_fp64["torch"]["topk"]
        def _fp64_topk_w(input, k, dim=-1, largest=True, sorted=True, *, out=None):
            if _is_musa_fp64(input):
                res = fp64_topk(input, k, dim=dim, largest=largest, sorted=sorted, orig_sort=raw_sort)
                if out is not None:
                    out[0].copy_(res.values)
                    out[1].copy_(res.indices)
                    return out
                return res
            if out is not None:
                return orig_topk(input, k, dim=dim, largest=largest, sorted=sorted, out=out)
            return orig_topk(input, k, dim=dim, largest=largest, sorted=sorted)
        torch.topk = _fp64_topk_w

        orig_ten_topk = saved_fp64["tensor"]["topk"]
        def _fp64_ten_topk_w(self, k, dim=-1, largest=True, sorted=True):
            if _is_musa_fp64(self):
                return fp64_topk(self, k, dim=dim, largest=largest, sorted=sorted, orig_sort=raw_sort)
            return orig_ten_topk(self, k, dim=dim, largest=largest, sorted=sorted)
        torch.Tensor.topk = _fp64_ten_topk_w

        orig_lse = saved_fp64["torch"]["logsumexp"]
        def _fp64_lse_w(input, dim, keepdim=False, *, out=None):
            if _is_musa_fp64(input):
                res = fp64_logsumexp(input, dim=dim, keepdim=keepdim)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if out is not None:
                return orig_lse(input, dim, keepdim=keepdim, out=out)
            return orig_lse(input, dim, keepdim=keepdim)
        torch.logsumexp = _fp64_lse_w

        orig_ten_lse = saved_fp64["tensor"]["logsumexp"]
        def _fp64_ten_lse_w(self, dim, keepdim=False):
            if _is_musa_fp64(self):
                return fp64_logsumexp(self, dim=dim, keepdim=keepdim)
            return orig_ten_lse(self, dim, keepdim=keepdim)
        torch.Tensor.logsumexp = _fp64_ten_lse_w

        _ORIG["fp64"] = saved_fp64
        applied["fp64"] = True

    if patch_linalg and "linalg" not in _ORIG:
        saved_linalg: Dict[str, Any] = {
            "linalg_pinv": torch.linalg.pinv,
            "linalg_matrix_rank": torch.linalg.matrix_rank,
            "linalg_slogdet": torch.linalg.slogdet,
            "linalg_matrix_exp": torch.linalg.matrix_exp,
            "torch_pinverse": getattr(torch, "pinverse", None),
            "torch_matrix_rank": getattr(torch, "matrix_rank", None),
            "torch_slogdet": getattr(torch, "slogdet", None),
            "torch_matrix_exp": getattr(torch, "matrix_exp", None),
        }

        orig_l_pinv = saved_linalg["linalg_pinv"]
        def _l_pinv_w(A, *args, atol=None, rtol=None, hermitian=False, out=None, **kwargs):
            rcond = kwargs.pop("rcond", None)
            if args:
                rcond = args[0]
            if isinstance(A, torch.Tensor) and A.device.type == "musa" and A.dtype in (torch.float32, torch.float64) and not kwargs:
                res = _s4000_pinv(A, atol=atol, rtol=rtol, hermitian=hermitian, rcond=rcond)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if rcond is not None:
                kwargs["rcond"] = rcond
            if out is not None:
                return orig_l_pinv(A, atol=atol, rtol=rtol, hermitian=hermitian, out=out, **kwargs)
            return orig_l_pinv(A, atol=atol, rtol=rtol, hermitian=hermitian, **kwargs)
        torch.linalg.pinv = _l_pinv_w

        if saved_linalg["torch_pinverse"] is not None:
            orig_pinverse = saved_linalg["torch_pinverse"]
            def _pinverse_w(input, rcond=1e-15):
                if isinstance(input, torch.Tensor) and input.device.type == "musa" and input.dtype in (torch.float32, torch.float64):
                    return _s4000_pinv(input, rtol=rcond)
                return orig_pinverse(input, rcond=rcond)
            torch.pinverse = _pinverse_w

        orig_l_rank = saved_linalg["linalg_matrix_rank"]
        def _l_rank_w(A, *args, atol=None, rtol=None, hermitian=False, out=None, **kwargs):
            tol = kwargs.pop("tol", None)
            if args:
                tol = args[0]
            if isinstance(A, torch.Tensor) and A.device.type == "musa" and A.dtype in (torch.float32, torch.float64) and not kwargs:
                res = _s4000_matrix_rank(A, atol=atol, rtol=rtol, hermitian=hermitian, tol=tol)
                if out is not None:
                    out.copy_(res)
                    return out
                return res
            if tol is not None:
                kwargs["tol"] = tol
            if out is not None:
                return orig_l_rank(A, atol=atol, rtol=rtol, hermitian=hermitian, out=out, **kwargs)
            return orig_l_rank(A, atol=atol, rtol=rtol, hermitian=hermitian, **kwargs)
        torch.linalg.matrix_rank = _l_rank_w

        if saved_linalg["torch_matrix_rank"] is not None:
            orig_t_rank = saved_linalg["torch_matrix_rank"]
            def _t_rank_w(input, tol=None, symmetric=False):
                if isinstance(input, torch.Tensor) and input.device.type == "musa" and input.dtype in (torch.float32, torch.float64):
                    return _s4000_matrix_rank(input, tol=tol, hermitian=symmetric)
                return orig_t_rank(input, tol=tol, symmetric=symmetric)
            torch.matrix_rank = _t_rank_w

        orig_l_slogdet = saved_linalg["linalg_slogdet"]
        def _l_slogdet_w(A, *, out=None):
            if isinstance(A, torch.Tensor) and A.device.type == "musa" and A.dtype == torch.float64:
                res = fp64_slogdet(A)
                if out is not None:
                    out[0].copy_(res.sign)
                    out[1].copy_(res.logabsdet)
                    return out
                return res
            if out is not None:
                return orig_l_slogdet(A, out=out)
            return orig_l_slogdet(A)
        torch.linalg.slogdet = _l_slogdet_w

        if saved_linalg["torch_slogdet"] is not None:
            orig_t_slogdet = saved_linalg["torch_slogdet"]
            def _t_slogdet_w(input):
                if isinstance(input, torch.Tensor) and input.device.type == "musa" and input.dtype == torch.float64:
                    return fp64_slogdet(input)
                return orig_t_slogdet(input)
            torch.slogdet = _t_slogdet_w

        orig_l_mexp = saved_linalg["linalg_matrix_exp"]
        def _l_mexp_w(A):
            if isinstance(A, torch.Tensor) and A.device.type == "musa" and A.dtype == torch.float64:
                return fp64_matrix_exp(A)
            return orig_l_mexp(A)
        torch.linalg.matrix_exp = _l_mexp_w

        if saved_linalg["torch_matrix_exp"] is not None:
            orig_t_mexp = saved_linalg["torch_matrix_exp"]
            def _t_mexp_w(input):
                if isinstance(input, torch.Tensor) and input.device.type == "musa" and input.dtype == torch.float64:
                    return fp64_matrix_exp(input)
                return orig_t_mexp(input)
            torch.matrix_exp = _t_mexp_w

        _ORIG["linalg"] = saved_linalg
        applied["linalg"] = True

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
    if "linalg" in _ORIG:
        saved = _ORIG.pop("linalg")
        torch.linalg.pinv = saved["linalg_pinv"]
        torch.linalg.matrix_rank = saved["linalg_matrix_rank"]
        torch.linalg.slogdet = saved["linalg_slogdet"]
        torch.linalg.matrix_exp = saved["linalg_matrix_exp"]
        if saved["torch_pinverse"] is not None:
            torch.pinverse = saved["torch_pinverse"]
        if saved["torch_matrix_rank"] is not None:
            torch.matrix_rank = saved["torch_matrix_rank"]
        if saved["torch_slogdet"] is not None:
            torch.slogdet = saved["torch_slogdet"]
        if saved["torch_matrix_exp"] is not None:
            torch.matrix_exp = saved["torch_matrix_exp"]
    # Restore fp64 BEFORE int_matmul & sort (strict LIFO unwind for shared hooks like torch.matmul/bmm!)
    if "fp64" in _ORIG:
        saved = _ORIG.pop("fp64")
        for name, ofn in saved["torch"].items():
            setattr(torch, name, ofn)
        for name, ofn in saved["tensor"].items():
            setattr(torch.Tensor, name, ofn)
        for name, ofn in saved["F"].items():
            setattr(F, name, ofn)
    if "_scaled_mm" in _ORIG:
        torch._scaled_mm = _ORIG.pop("_scaled_mm")
    if "int_matmul" in _ORIG:
        orig_matmul, orig_mm, orig_bmm, orig_ten_matmul, orig_ten_matmul_m, orig_ten_mm, orig_ten_bmm = _ORIG.pop("int_matmul")
        torch.matmul = orig_matmul
        torch.mm = orig_mm
        torch.bmm = orig_bmm
        torch.Tensor.__matmul__ = orig_ten_matmul
        torch.Tensor.matmul = orig_ten_matmul_m
        torch.Tensor.mm = orig_ten_mm
        torch.Tensor.bmm = orig_ten_bmm
    if "_int_mm" in _ORIG:
        torch._int_mm = _ORIG.pop("_int_mm")
    if "grouped_mm" in _ORIG:
        orig_f_gmm, orig_t_gmm = _ORIG.pop("grouped_mm")
        if orig_f_gmm is not None:
            F.grouped_mm = orig_f_gmm
        if orig_t_gmm is not None:
            torch.grouped_mm = orig_t_gmm
    if "sdpa_kernel" in _ORIG:
        torch.nn.attention.sdpa_kernel = _ORIG.pop("sdpa_kernel")
    if "sdpa" in _ORIG:
        F.scaled_dot_product_attention = _ORIG.pop("sdpa")
    if "sort" in _ORIG:
        orig_t_sort, orig_t_argsort, orig_ten_sort, orig_ten_argsort = _ORIG.pop("sort")
        torch.sort = orig_t_sort
        torch.argsort = orig_t_argsort
        torch.Tensor.sort = orig_ten_sort
        torch.Tensor.argsort = orig_ten_argsort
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
