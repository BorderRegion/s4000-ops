"""MTT S4000 (mp_22) correctness & completeness fixes:
  1. Hermitian FFTs (irfft, hfft, irfft2, irfftn, hfft2, hfftn) via exact conjugate mirror + ifft/fft
  2. 100% GPU-resident stable sort & argsort (fixes -0.0/+0.0 tie instability & float64 sort crash)
  3. Exact integer matmul / mm / bmm (int8 via 80 TOPS IMMA; uint8/int16/int32/int64 via tiled MUSA C++)
  4. Native IEEE FP64 math, activations, softmax, cumsum/cumprod, and layer_norm (fwd + bwd)
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .._ext import get_native_ext

# ===========================================================================
# 1. Exact Hermitian FFTs (fixes muFFT irfft/hfft errors on even n / nonzero DC/Nyquist imag)
# ===========================================================================

_DUAL_NORM = {
    None: "forward",
    "backward": "forward",
    "ortho": "ortho",
    "forward": "backward",
}


def _reconstruct_hermitian(x: torch.Tensor, n: Optional[int], dim: int) -> Tuple[torch.Tensor, int]:
    xt = x.movedim(dim, -1)
    if not xt.is_complex():
        cdtype = torch.complex128 if xt.dtype == torch.float64 else torch.complex64
        xt = xt.to(cdtype)
    L = xt.shape[-1]
    n_eff = (2 * (L - 1)) if n is None else int(n)
    if n_eff < 1:
        raise ValueError(f"Invalid FFT signal length n={n_eff}")
    if n_eff == 1:
        dc = torch.complex(xt[..., :1].real, torch.zeros_like(xt[..., :1].real))
        return dc, 1
    need_L = n_eff // 2 + 1
    if L > need_L:
        xt = xt[..., :need_L]
    elif L < need_L:
        xt = F.pad(xt, (0, need_L - L))
    zeros_1 = torch.zeros_like(xt[..., :1].real)
    dc = torch.complex(xt[..., :1].real, zeros_1)
    if n_eff % 2 == 0:
        mid = xt[..., 1:-1]
        nyq = torch.complex(xt[..., -1:].real, zeros_1)
        mirror = torch.conj(torch.flip(mid, dims=(-1,)))
        x_full = torch.cat([dc, mid, nyq, mirror], dim=-1)
    else:
        mid = xt[..., 1:]
        mirror = torch.conj(torch.flip(mid, dims=(-1,)))
        x_full = torch.cat([dc, mid, mirror], dim=-1)
    return x_full, n_eff


def _hermitian_bwd_1d(gy: torch.Tensor, orig_len: int, orig_dtype: torch.dtype, orig_is_complex: bool, n_eff: int, dim: int, norm: Optional[str], is_hfft: bool) -> torch.Tensor:
    # Exact Wirtinger gradient for y = irfft/hfft(z, n=n_eff, dim=dim, norm=norm) using accurate rfft.
    rfft_norm = norm if is_hfft else _DUAL_NORM[norm]
    g = torch.fft.rfft(gy, n=n_eff, dim=dim, norm=rfft_norm)
    if is_hfft:
        g = torch.conj(g)
    gt = g.movedim(dim, -1)
    need_L = gt.shape[-1]
    zeros_1 = torch.zeros_like(gt[..., :1].real)
    dc = torch.complex(gt[..., :1].real, zeros_1)
    if need_L == 1:
        gt = dc
    elif n_eff % 2 == 0:
        mid = gt[..., 1:-1] * 2.0
        nyq = torch.complex(gt[..., -1:].real, zeros_1)
        gt = torch.cat([dc, mid, nyq], dim=-1)
    else:
        mid = gt[..., 1:] * 2.0
        gt = torch.cat([dc, mid], dim=-1)
    if orig_len < need_L:
        gt = gt[..., :orig_len]
    elif orig_len > need_L:
        gt = F.pad(gt, (0, orig_len - need_L))
    out = gt.movedim(-1, dim).contiguous()
    if not orig_is_complex:
        return out.real.to(orig_dtype)
    return out.to(orig_dtype)


class _Hermitian1DFFTFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, n: Optional[int], dim: int, norm: Optional[str], is_hfft: bool):
        d = dim % x.ndim
        x_full, n_eff = _reconstruct_hermitian(x, n, d)
        if is_hfft:
            res = torch.fft.fft(x_full, n=n_eff, dim=-1, norm=norm).real
        else:
            res = torch.fft.ifft(x_full, n=n_eff, dim=-1, norm=norm).real
        ctx.meta = (x.shape[d], x.dtype, x.is_complex(), n_eff, d, norm, is_hfft)
        return res.movedim(-1, d).contiguous()

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        orig_len, orig_dtype, orig_is_complex, n_eff, d, norm, is_hfft = ctx.meta
        gx = _hermitian_bwd_1d(gy.contiguous(), orig_len, orig_dtype, orig_is_complex, n_eff, d, norm, is_hfft)
        return gx, None, None, None, None


class _ComplexFFTNFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, s: Optional[Tuple[int, ...]], dims: Tuple[int, ...], norm: Optional[str], is_ifft: bool):
        fn = torch.fft.ifftn if is_ifft else torch.fft.fftn
        out = fn(x, s=s, dim=dims, norm=norm)
        ctx.meta = (tuple(x.shape), x.dtype, x.is_complex(), dims, norm, is_ifft)
        return out

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        orig_shape, orig_dtype, orig_is_complex, dims, norm, is_ifft = ctx.meta
        bwd_fn = torch.fft.fftn if is_ifft else torch.fft.ifftn
        dual = _DUAL_NORM[norm]
        gx = bwd_fn(gy, dim=dims, norm=dual)
        # Match original shape along transformed dims if s padded/truncated
        for d in dims:
            L0 = orig_shape[d]
            L1 = gx.shape[d]
            if L1 > L0:
                gx = gx.narrow(d, 0, L0)
            elif L1 < L0:
                gt = gx.movedim(d, -1)
                gx = F.pad(gt, (0, L0 - L1)).movedim(-1, d)
        gx = gx.contiguous()
        if not orig_is_complex:
            gx = gx.real.to(orig_dtype)
        else:
            gx = gx.to(orig_dtype)
        return gx, None, None, None, None


def irfft(
    input: torch.Tensor,
    n: Optional[int] = None,
    dim: int = -1,
    norm: Optional[str] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact 1D inverse real FFT on MTT S4000 via Hermitian reconstruction + complex ifft (fwd + bwd)."""
    if input.device.type != "musa":
        return torch.fft.irfft(input, n=n, dim=dim, norm=norm, out=out)
    res = _Hermitian1DFFTFn.apply(input, n, int(dim), norm, False)
    if out is not None:
        out.copy_(res)
        return out
    return res


def hfft(
    input: torch.Tensor,
    n: Optional[int] = None,
    dim: int = -1,
    norm: Optional[str] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact 1D Hermitian FFT on MTT S4000 via Hermitian reconstruction + complex fft (fwd + bwd)."""
    if input.device.type != "musa":
        return torch.fft.hfft(input, n=n, dim=dim, norm=norm, out=out)
    res = _Hermitian1DFFTFn.apply(input, n, int(dim), norm, True)
    if out is not None:
        out.copy_(res)
        return out
    return res


def _normalize_fft_dims(ndim: int, s: Optional[Sequence[int]], dim: Optional[Sequence[int]]):
    if dim is None:
        if s is None:
            dims = tuple(range(ndim))
        else:
            dims = tuple(range(ndim - len(s), ndim))
    else:
        dims = tuple(d % ndim for d in dim)
    if s is None:
        ss = [None] * len(dims)
    else:
        ss = list(s)
        if len(ss) != len(dims):
            raise ValueError(f"s and dim must have same length, got {len(ss)} and {len(dims)}")
    return dims, ss


def irfftn(
    input: torch.Tensor,
    s: Optional[Sequence[int]] = None,
    dim: Optional[Sequence[int]] = None,
    norm: Optional[str] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact N-D inverse real FFT on MTT S4000 (fwd + bwd)."""
    if input.device.type != "musa":
        return torch.fft.irfftn(input, s=s, dim=dim, norm=norm, out=out)
    dims, ss = _normalize_fft_dims(input.ndim, s, dim)
    if len(dims) == 0:
        res = input.real.clone()
    elif len(dims) == 1:
        res = irfft(input, n=ss[0], dim=dims[0], norm=norm)
    else:
        other_s = None if all(v is None for v in ss[:-1]) else tuple(
            input.shape[d] if v is None else int(v) for d, v in zip(dims[:-1], ss[:-1])
        )
        tmp = _ComplexFFTNFn.apply(input, other_s, dims[:-1], norm, True)
        res = irfft(tmp, n=ss[-1], dim=dims[-1], norm=norm)
    if out is not None:
        out.copy_(res)
        return out
    return res


def irfft2(
    input: torch.Tensor,
    s: Optional[Sequence[int]] = None,
    dim: Tuple[int, int] = (-2, -1),
    norm: Optional[str] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return irfftn(input, s=s, dim=dim, norm=norm, out=out)


def hfftn(
    input: torch.Tensor,
    s: Optional[Sequence[int]] = None,
    dim: Optional[Sequence[int]] = None,
    norm: Optional[str] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact N-D Hermitian FFT on MTT S4000 (fwd + bwd)."""
    if input.device.type != "musa":
        return torch.fft.hfftn(input, s=s, dim=dim, norm=norm, out=out)
    dims, ss = _normalize_fft_dims(input.ndim, s, dim)
    if len(dims) == 0:
        res = input.real.clone()
    elif len(dims) == 1:
        res = hfft(input, n=ss[0], dim=dims[0], norm=norm)
    else:
        other_s = None if all(v is None for v in ss[:-1]) else tuple(
            input.shape[d] if v is None else int(v) for d, v in zip(dims[:-1], ss[:-1])
        )
        tmp = _ComplexFFTNFn.apply(input, other_s, dims[:-1], norm, False)
        res = hfft(tmp, n=ss[-1], dim=dims[-1], norm=norm)
    if out is not None:
        out.copy_(res)
        return out
    return res


def hfft2(
    input: torch.Tensor,
    s: Optional[Sequence[int]] = None,
    dim: Tuple[int, int] = (-2, -1),
    norm: Optional[str] = None,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return hfftn(input, s=s, dim=dim, norm=norm, out=out)


# ===========================================================================
# 2. 100% GPU-Resident Stable Sort & Argsort (fixes -0.0/+0.0 & float64 crash)
# ===========================================================================

_MASK32 = 0xFFFFFFFF


def _stable_argsort_2d_musa(x_2d: torch.Tensor, descending: bool, orig_sort) -> torch.Tensor:
    R, N = x_2d.shape
    if N <= 1 or R == 0:
        return torch.zeros((R, N), device=x_2d.device, dtype=torch.int64)
    ext = get_native_ext()
    if ext is not None and N < (1 << 31):
        if x_2d.dtype == torch.bool:
            x_work = x_2d.to(torch.uint8)
        else:
            x_work = x_2d
        if x_work.dtype in (
            torch.float32, torch.float16, torch.bfloat16,
            torch.int32, torch.int16, torch.int8, torch.uint8,
        ):
            keys = ext.stable_sort_pack32(x_work, bool(descending))
            sorted_keys, _ = orig_sort(keys, dim=-1, descending=False)
            return torch.bitwise_and(sorted_keys, _MASK32)
        if x_work.dtype in (torch.float64, torch.int64):
            # 2-pass GPU LSD radix sort on (hi32, lo32) — 100% stable & GPU-resident!
            lo_packed, hi_u32 = ext.stable_sort_split64(x_work, bool(descending))
            lo_sorted, _ = orig_sort(lo_packed, dim=-1, descending=False)
            idx1 = torch.bitwise_and(lo_sorted, _MASK32)
            hi_perm = torch.gather(hi_u32, 1, idx1)
            hi_packed = ext.stable_sort_pack_hi64(hi_perm)
            hi_sorted, _ = orig_sort(hi_packed, dim=-1, descending=False)
            idx2 = torch.bitwise_and(hi_sorted, _MASK32)
            return torch.gather(idx1, 1, idx2)
    # Fallback if native ext disabled: canonicalize -0.0 -> +0.0 on floats
    if x_2d.dtype == torch.float64:
        _, idx = torch.sort(x_2d.cpu(), dim=-1, descending=descending, stable=True)
        return idx.to(x_2d.device)
    xw = (x_2d + 0.0) if x_2d.is_floating_point() else x_2d
    _, idx = orig_sort(xw, dim=-1, descending=descending, stable=True)
    return idx


def stable_argsort(
    input: torch.Tensor,
    dim: int = -1,
    descending: bool = False,
    *,
    orig_sort=None,
) -> torch.Tensor:
    """100% GPU-resident stable argsort fixing -0.0/+0.0 ties and float64 sort crash."""
    if orig_sort is None:
        orig_sort = torch.sort
    if input.device.type != "musa":
        return orig_sort(input, dim=dim, descending=descending, stable=True).indices
    if input.ndim == 0:
        return torch.zeros((), device=input.device, dtype=torch.int64)
    d = dim % input.ndim
    xt = input.movedim(d, -1).contiguous()
    orig_shape = xt.shape
    N = orig_shape[-1]
    idx_2d = _stable_argsort_2d_musa(xt.reshape(-1, N), bool(descending), orig_sort)
    return idx_2d.view(orig_shape).movedim(-1, d).contiguous()


def stable_sort(
    input: torch.Tensor,
    dim: int = -1,
    descending: bool = False,
    *,
    orig_sort=None,
):
    """100% GPU-resident stable sort (exact tie order, autograd-safe, supports float64)."""
    if orig_sort is None:
        orig_sort = torch.sort
    if input.device.type != "musa":
        return orig_sort(input, dim=dim, descending=descending, stable=True)
    if input.ndim == 0:
        return torch.return_types.sort((input.clone(), torch.zeros((), device=input.device, dtype=torch.int64)))
    indices = stable_argsort(input, dim=dim, descending=descending, orig_sort=orig_sort)
    values = torch.gather(input, dim % input.ndim, indices)
    return torch.return_types.sort((values, indices))


# ===========================================================================
# 3. Exact Integer matmul / mm / bmm (int8 via IMMA; uint8/int16/int32/int64 via tiled C++)
# ===========================================================================

_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def int_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact integer batched matmul [B, M, K] @ [B, K, N] -> [B, M, N] on MUSA."""
    if a.device.type != "musa":
        return torch.bmm(a, b)
    assert a.ndim == 3 and b.ndim == 3 and a.shape[0] == b.shape[0] and a.shape[2] == b.shape[1]
    ext = get_native_ext()
    if ext is not None:
        if a.dtype == torch.int8 and b.dtype == torch.int8 and a.shape[0] == 1 and a.shape[1] >= 64 and b.shape[2] >= 64:
            return ext.int8_gemm_nt(a[0].contiguous(), b[0].t().contiguous()).to(torch.int8).unsqueeze(0)
        return ext.int_bmm(a.contiguous(), b.contiguous())
    return torch.bmm(a.cpu(), b.cpu()).to(a.device)


def int_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact integer 2D matmul [M, K] @ [K, N] -> [M, N] (uses 80 TOPS IMMA for int8)."""
    if a.device.type != "musa":
        return torch.mm(a, b)
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]
    ext = get_native_ext()
    if ext is not None:
        if a.dtype == torch.int8 and b.dtype == torch.int8:
            return ext.int8_gemm_nt(a.contiguous(), b.t().contiguous()).to(torch.int8)
        return ext.int_bmm(a.contiguous().unsqueeze(0), b.contiguous().unsqueeze(0)).squeeze(0)
    return torch.mm(a.cpu(), b.cpu()).to(a.device)


def int_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Full PyTorch-compatible integer matmul (1D/2D/ND broadcast) on MTT S4000."""
    if a.device.type != "musa":
        return torch.matmul(a, b)
    if a.dtype != b.dtype:
        dt = torch.promote_types(a.dtype, b.dtype)
        a = a.to(dt)
        b = b.to(dt)
    da, db = a.ndim, b.ndim
    if da == 1 and db == 1:
        return (a.to(torch.int64) * b.to(torch.int64)).sum().to(a.dtype)
    if da == 2 and db == 2:
        return int_mm(a, b)
    if da == 1 and db == 2:
        return int_mm(a.unsqueeze(0), b).squeeze(0)
    if da == 2 and db == 1:
        return int_mm(a, b.unsqueeze(1)).squeeze(1)
    # General ND batched matmul with NumPy/PyTorch batch broadcasting
    squeeze_a = da == 1
    squeeze_b = db == 1
    a_ = a.unsqueeze(0) if squeeze_a else a
    b_ = b.unsqueeze(-1) if squeeze_b else b
    batch_shape = torch.broadcast_shapes(a_.shape[:-2], b_.shape[:-2])
    M, K = a_.shape[-2], a_.shape[-1]
    K2, N = b_.shape[-2], b_.shape[-1]
    assert K == K2, f"matmul shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}"
    a_exp = a_.expand(*batch_shape, M, K).reshape(-1, M, K)
    b_exp = b_.expand(*batch_shape, K, N).reshape(-1, K, N)
    out = int_bmm(a_exp, b_exp).view(*batch_shape, M, N)
    if squeeze_a:
        out = out.squeeze(-2)
    if squeeze_b:
        out = out.squeeze(-1)
    return out


# ===========================================================================
# 4. Native IEEE FP64 Ops (fills all muDNN missing DOUBLE paths, fwd + bwd!)
# ===========================================================================

_FP64_OP_CODES = {
    "exp": 0, "log": 1, "log2": 2, "log10": 3, "sqrt": 4,
    "rsqrt": 5, "tan": 6, "acos": 7, "atan": 8, "tanh": 9,
    "erf": 10, "sigmoid": 11, "floor": 12, "round": 13, "relu": 14,
    "silu": 15, "gelu_none": 16, "gelu_tanh": 17, "selu": 18, "celu": 19,
}

_TWO_OVER_SQRT_PI = 1.12837916709551257390
_INV_SQRT_2PI = 0.39894228040143267794
_SQRT_2_OVER_PI = 0.79788456080286535588
_SELU_ALPHA = 1.67326324235437728482
_SELU_SCALE = 1.05070098735548049342


def _fp64_raw(x: torch.Tensor, op: str, alpha: float = 1.0) -> torch.Tensor:
    ext = get_native_ext()
    if ext is not None and x.device.type == "musa" and x.dtype == torch.float64:
        return ext.fp64_unary(x.contiguous(), _FP64_OP_CODES[op], float(alpha))
    # Fallback via CPU if native ext disabled
    xc = x.cpu()
    if op == "gelu_none":
        return F.gelu(xc, approximate="none").to(x.device)
    if op == "gelu_tanh":
        return F.gelu(xc, approximate="tanh").to(x.device)
    if op == "selu":
        return F.selu(xc).to(x.device)
    if op == "celu":
        return F.celu(xc, alpha=alpha).to(x.device)
    if op == "silu":
        return F.silu(xc).to(x.device)
    return getattr(torch, op)(xc).to(x.device)


class _FP64UnaryFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, op: str, alpha: float):
        y = _fp64_raw(x, op, alpha)
        ctx.op = op
        ctx.alpha = alpha
        if op in ("exp", "sqrt", "rsqrt", "tanh", "sigmoid"):
            ctx.save_for_backward(y)
        else:
            ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        op = ctx.op
        (t,) = ctx.saved_tensors
        if op in ("floor", "round"):
            return torch.zeros_like(dy), None, None
        if op == "exp":
            return dy * t, None, None
        if op == "log":
            return dy / t, None, None
        if op == "log2":
            return dy / (t * math.log(2.0)), None, None
        if op == "log10":
            return dy / (t * math.log(10.0)), None, None
        if op == "sqrt":
            return dy / (2.0 * t), None, None
        if op == "rsqrt":
            return -0.5 * dy * (t * t * t), None, None
        if op == "tan":
            c = torch.cos(t)
            return dy / (c * c), None, None
        if op == "acos":
            return -dy * _fp64_raw(1.0 - t * t, "rsqrt"), None, None
        if op == "atan":
            return dy / (1.0 + t * t), None, None
        if op == "tanh":
            return dy * (1.0 - t * t), None, None
        if op == "erf":
            return dy * (_TWO_OVER_SQRT_PI * _fp64_raw(-(t * t), "exp")), None, None
        if op == "sigmoid":
            return dy * t * (1.0 - t), None, None
        if op == "relu":
            ext = get_native_ext()
            if ext is not None:
                return ext.fp64_act_bwd(dy, t, 0, 1.0), None, None
            return dy * (t > 0.0).to(torch.float64), None, None
        if op == "silu":
            s = _fp64_raw(t, "sigmoid")
            return dy * (s * (1.0 + t * (1.0 - s))), None, None
        if op == "gelu_none":
            cdf = 0.5 * (1.0 + _fp64_raw(t * 0.70710678118654752440, "erf"))
            pdf = _INV_SQRT_2PI * _fp64_raw(-0.5 * t * t, "exp")
            return dy * (cdf + t * pdf), None, None
        if op == "gelu_tanh":
            c = 0.044715
            t2 = t * t
            inner = _SQRT_2_OVER_PI * (t + c * t * t2)
            th = _fp64_raw(inner, "tanh")
            dgelu = 0.5 * (1.0 + th) + 0.5 * t * (1.0 - th * th) * _SQRT_2_OVER_PI * (1.0 + 3.0 * c * t2)
            return dy * dgelu, None, None
        if op == "selu":
            ext = get_native_ext()
            if ext is not None:
                return ext.fp64_act_bwd(dy, t, 1, 1.0), None, None
            m = (t > 0.0).to(torch.float64)
            t_neg = t * (1.0 - m)
            return dy * (m * _SELU_SCALE + (1.0 - m) * (_SELU_SCALE * _SELU_ALPHA * _fp64_raw(t_neg, "exp"))), None, None
        if op == "celu":
            ext = get_native_ext()
            if ext is not None:
                return ext.fp64_act_bwd(dy, t, 2, float(ctx.alpha)), None, None
            m = (t > 0.0).to(torch.float64)
            t_neg = (t / ctx.alpha) * (1.0 - m)
            return dy * (m + (1.0 - m) * _fp64_raw(t_neg, "exp")), None, None
        raise ValueError(f"Unknown fp64 unary op {op}")


def fp64_unary(x: torch.Tensor, op: str, alpha: float = 1.0) -> torch.Tensor:
    return _FP64UnaryFn.apply(x, op, float(alpha))


def fp64_selu(x: torch.Tensor) -> torch.Tensor:
    return fp64_unary(x, "selu")


def fp64_celu(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return fp64_unary(x, "celu", float(alpha))


class _FP64CumSumFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int):
        d = dim % x.ndim
        xt = x.movedim(d, -1).contiguous()
        ext = get_native_ext()
        if ext is not None:
            y2 = ext.fp64_cum_lastdim(xt.reshape(-1, xt.shape[-1]), False)
            out = y2.view(xt.shape).movedim(-1, d).contiguous()
        else:
            out = torch.cumsum(x.cpu(), dim=d).to(x.device)
        ctx.dim = d
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        d = ctx.dim
        return torch.flip(_FP64CumSumFn.apply(torch.flip(dy, dims=(d,)), d), dims=(d,)), None


class _FP64CumProdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int):
        d = dim % x.ndim
        xt = x.movedim(d, -1).contiguous()
        ext = get_native_ext()
        if ext is not None:
            y2 = ext.fp64_cum_lastdim(xt.reshape(-1, xt.shape[-1]), True)
            out = y2.view(xt.shape).movedim(-1, d).contiguous()
        else:
            out = torch.cumprod(x.cpu(), dim=d).to(x.device)
        ctx.save_for_backward(x, out)
        ctx.dim = d
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, y = ctx.saved_tensors
        d = ctx.dim
        # General exact gradient for non-zero inputs (falls back to CPU if x contains exact zeros)
        if bool((x == 0).any().item()):
            xc = x.detach().cpu().requires_grad_(True)
            torch.cumprod(xc, dim=d).backward(dy.cpu())
            return xc.grad.to(x.device), None
        s = torch.flip(_FP64CumSumFn.apply(torch.flip(dy * y, dims=(d,)), d), dims=(d,))
        return s / x, None


def fp64_cumsum(x: torch.Tensor, dim: int) -> torch.Tensor:
    return _FP64CumSumFn.apply(x, int(dim))


def fp64_cumprod(x: torch.Tensor, dim: int) -> torch.Tensor:
    return _FP64CumProdFn.apply(x, int(dim))


class _FP64SoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, is_log: bool):
        d = dim % x.ndim
        xt = x.movedim(d, -1).contiguous()
        ext = get_native_ext()
        if ext is not None:
            y2 = ext.fp64_softmax_lastdim(xt.reshape(-1, xt.shape[-1]), bool(is_log))
            out = y2.view(xt.shape).movedim(-1, d).contiguous()
        else:
            fn = F.log_softmax if is_log else F.softmax
            out = fn(x.cpu(), dim=d).to(x.device)
        ctx.save_for_backward(out)
        ctx.dim = d
        ctx.is_log = is_log
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (y,) = ctx.saved_tensors
        d = ctx.dim
        if ctx.is_log:
            p = _fp64_raw(y, "exp")
            return dy - p * dy.sum(dim=d, keepdim=True), None, None
        return y * (dy - (dy * y).sum(dim=d, keepdim=True)), None, None


def fp64_softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    return _FP64SoftmaxFn.apply(x, int(dim), False)


def fp64_log_softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    return _FP64SoftmaxFn.apply(x, int(dim), True)


class _FP64LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, normalized_shape: Tuple[int, ...], weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float):
        k = len(normalized_shape)
        N = 1
        for s in normalized_shape:
            N *= int(s)
        x2 = x.contiguous().reshape(-1, N)
        w1 = weight.contiguous().reshape(N) if weight is not None else torch.empty(0, device=x.device, dtype=torch.float64)
        b1 = bias.contiguous().reshape(N) if bias is not None else torch.empty(0, device=x.device, dtype=torch.float64)
        ext = get_native_ext()
        if ext is not None:
            y2 = ext.fp64_layernorm_lastdim(x2, w1, b1, float(eps))
            out = y2.view(x.shape)
        else:
            out = F.layer_norm(
                x.cpu(), normalized_shape,
                weight.cpu() if weight is not None else None,
                bias.cpu() if bias is not None else None,
                eps,
            ).to(x.device)
        ctx.save_for_backward(x2, w1)
        ctx.meta = (x.shape, N, weight is not None, bias is not None, float(eps), weight.shape if weight is not None else None, bias.shape if bias is not None else None)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, w1 = ctx.saved_tensors
        x_shape, N, has_w, has_b, eps, w_shape, b_shape = ctx.meta
        dy2 = dy.contiguous().reshape(-1, N)
        mean = x2.mean(dim=-1, keepdim=True)
        xc = x2 - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        rstd = _fp64_raw(var + eps, "rsqrt")
        xhat = xc * rstd
        dw = (dy2 * xhat).sum(dim=0).view(w_shape) if (has_w and ctx.needs_input_grad[2]) else None
        db = dy2.sum(dim=0).view(b_shape) if (has_b and ctx.needs_input_grad[3]) else None
        dx = None
        if ctx.needs_input_grad[0]:
            dxhat = (dy2 * w1.unsqueeze(0)) if has_w else dy2
            c1 = dxhat.mean(dim=-1, keepdim=True)
            c2 = (dxhat * xhat).mean(dim=-1, keepdim=True)
            dx = ((dxhat - c1 - xhat * c2) * rstd).view(x_shape)
        return dx, None, dw, db, None


def fp64_layer_norm(
    x: torch.Tensor,
    normalized_shape: Sequence[int],
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    return _FP64LayerNormFn.apply(x, tuple(int(s) for s in normalized_shape), weight, bias, float(eps))


class _FP64ClampFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lo: Optional[float], hi: Optional[float]):
        has_lo = lo is not None
        has_hi = hi is not None
        lo_v = float(lo) if has_lo else 0.0
        hi_v = float(hi) if has_hi else 0.0
        ext = get_native_ext()
        if ext is not None:
            out = ext.fp64_clamp(x.contiguous(), lo_v, hi_v, has_lo, has_hi)
        else:
            out = torch.clamp(x.cpu(), min=lo, max=hi).to(x.device)
        ctx.save_for_backward(x)
        ctx.bounds = (lo, hi)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        lo, hi = ctx.bounds
        mask = torch.ones_like(x, dtype=torch.bool)
        if lo is not None:
            mask = mask & (x >= lo)
        if hi is not None:
            mask = mask & (x <= hi)
        return dy * mask.to(torch.float64), None, None


def fp64_clamp(x: torch.Tensor, min: Optional[float] = None, max: Optional[float] = None) -> torch.Tensor:
    return _FP64ClampFn.apply(x, None if min is None else float(min), None if max is None else float(max))


class _FP64WhereFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, cond: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
        cond_b, a_b, b_b = torch.broadcast_tensors(cond.to(torch.bool), a, b)
        ext = get_native_ext()
        if ext is not None:
            out = ext.fp64_where(cond_b.contiguous(), a_b.contiguous(), b_b.contiguous())
        else:
            out = torch.where(cond_b.cpu(), a_b.cpu(), b_b.cpu()).to(a.device)
        ctx.save_for_backward(cond_b)
        ctx.shapes = (a.shape, b.shape)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (cond_b,) = ctx.saved_tensors
        a_shape, b_shape = ctx.shapes
        m = cond_b.to(torch.float64)
        da = dy * m if ctx.needs_input_grad[1] else None
        db = dy * (1.0 - m) if ctx.needs_input_grad[2] else None
        for idx, (g, target_shape) in enumerate([(da, a_shape), (db, b_shape)]):
            if g is None:
                continue
            while g.ndim > len(target_shape):
                g = g.sum(dim=0)
            for d, s in enumerate(target_shape):
                if s == 1 and g.shape[d] != 1:
                    g = g.sum(dim=d, keepdim=True)
            if idx == 0:
                da = g
            else:
                db = g
        return None, da, db


def fp64_where(cond: torch.Tensor, a: Union[torch.Tensor, float, int], b: Union[torch.Tensor, float, int]) -> torch.Tensor:
    if not isinstance(a, torch.Tensor):
        a = torch.tensor(a, device=cond.device, dtype=torch.float64)
    if not isinstance(b, torch.Tensor):
        b = torch.tensor(b, device=cond.device, dtype=torch.float64)
    return _FP64WhereFn.apply(cond, a.to(torch.float64), b.to(torch.float64))


def _reduce_grad_to_shape(g: torch.Tensor, target_shape: Tuple[int, ...]) -> torch.Tensor:
    while g.ndim > len(target_shape):
        g = g.sum(dim=0)
    for d, s in enumerate(target_shape):
        if s == 1 and g.shape[d] != 1:
            g = g.sum(dim=d, keepdim=True)
    return g


class _FP64BinaryMinMaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, is_min: bool):
        ab, bb = torch.broadcast_tensors(a, b)
        ext = get_native_ext()
        if ext is not None:
            out = ext.fp64_binary_minmax(ab.contiguous(), bb.contiguous(), bool(is_min))
        else:
            fn = torch.minimum if is_min else torch.maximum
            out = fn(ab.cpu(), bb.cpu()).to(a.device)
        ctx.save_for_backward(ab, bb)
        ctx.meta = (tuple(a.shape), tuple(b.shape), bool(is_min))
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        ab, bb = ctx.saved_tensors
        a_shape, b_shape, is_min = ctx.meta
        eq = (ab == bb).to(torch.float64)
        a_wins = ((ab < bb) if is_min else (ab > bb)).to(torch.float64) + 0.5 * eq
        b_wins = ((bb < ab) if is_min else (bb > ab)).to(torch.float64) + 0.5 * eq
        da = _reduce_grad_to_shape(dy * a_wins, a_shape) if ctx.needs_input_grad[0] else None
        db = _reduce_grad_to_shape(dy * b_wins, b_shape) if ctx.needs_input_grad[1] else None
        return da, db, None


def fp64_maximum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _FP64BinaryMinMaxFn.apply(a.to(torch.float64), b.to(torch.float64), False)


def fp64_minimum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _FP64BinaryMinMaxFn.apply(a.to(torch.float64), b.to(torch.float64), True)


# ===========================================================================
# 5. Native IEEE FP64 Linear Algebra & Matmul Family (bmm, addmm, baddbmm, mv, linear, einsum)
# ===========================================================================

class _FP64BmmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor):
        ext = get_native_ext()
        if ext is not None:
            out = ext.fp64_bmm(a.contiguous(), b.contiguous())
        else:
            out = torch.bmm(a.cpu(), b.cpu()).to(a.device)
        ctx.save_for_backward(a, b)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a, b = ctx.saved_tensors
        da = _FP64BmmFn.apply(dy, b.transpose(-1, -2)) if ctx.needs_input_grad[0] else None
        db = _FP64BmmFn.apply(a.transpose(-1, -2), dy) if ctx.needs_input_grad[1] else None
        return da, db


def fp64_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Native IEEE FP64 batched matmul [B, M, K] @ [B, K, N] -> [B, M, N] on MUSA (fwd + bwd)."""
    if a.device.type != "musa":
        return torch.bmm(a, b)
    return _FP64BmmFn.apply(a, b)


def fp64_matmul(a: torch.Tensor, b: torch.Tensor, *, orig_mm=None) -> torch.Tensor:
    """Full PyTorch-compatible IEEE FP64 matmul (1D/2D/ND broadcast) on MTT S4000 (fwd + bwd)."""
    if a.device.type != "musa":
        return torch.matmul(a, b)
    da, db = a.ndim, b.ndim
    if da == 1 and db == 1:
        return (a * b).sum()
    if da == 2 and db == 2:
        if orig_mm is not None:
            return orig_mm(a, b)
        return fp64_bmm(a.unsqueeze(0), b.unsqueeze(0)).squeeze(0)
    if da == 1 and db == 2:
        return fp64_matmul(a.unsqueeze(0), b, orig_mm=orig_mm).squeeze(0)
    if da == 2 and db == 1:
        return fp64_matmul(a, b.unsqueeze(1), orig_mm=orig_mm).squeeze(1)
    squeeze_a = da == 1
    squeeze_b = db == 1
    a_ = a.unsqueeze(0) if squeeze_a else a
    b_ = b.unsqueeze(-1) if squeeze_b else b
    batch_shape = torch.broadcast_shapes(a_.shape[:-2], b_.shape[:-2])
    M, K = a_.shape[-2], a_.shape[-1]
    K2, N = b_.shape[-2], b_.shape[-1]
    assert K == K2, f"fp64_matmul shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}"
    a_exp = a_.expand(*batch_shape, M, K).reshape(-1, M, K)
    b_exp = b_.expand(*batch_shape, K, N).reshape(-1, K, N)
    out = fp64_bmm(a_exp, b_exp).view(*batch_shape, M, N)
    if squeeze_a:
        out = out.squeeze(-2)
    if squeeze_b:
        out = out.squeeze(-1)
    return out


def fp64_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum()


def fp64_mv(mat: torch.Tensor, vec: torch.Tensor, *, orig_mm=None) -> torch.Tensor:
    return fp64_matmul(mat, vec.unsqueeze(-1), orig_mm=orig_mm).squeeze(-1)


def fp64_addmm(
    input: torch.Tensor,
    mat1: torch.Tensor,
    mat2: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    orig_mm=None,
) -> torch.Tensor:
    prod = fp64_matmul(mat1, mat2, orig_mm=orig_mm)
    if alpha != 1.0:
        prod = prod * float(alpha)
    if beta == 0.0:
        return prod
    base = input * float(beta) if beta != 1.0 else input
    return base + prod


def fp64_baddbmm(
    input: torch.Tensor,
    batch1: torch.Tensor,
    batch2: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> torch.Tensor:
    prod = fp64_bmm(batch1, batch2)
    if alpha != 1.0:
        prod = prod * float(alpha)
    if beta == 0.0:
        return prod
    base = input * float(beta) if beta != 1.0 else input
    return base + prod


def fp64_addmv(
    input: torch.Tensor,
    mat: torch.Tensor,
    vec: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    orig_mm=None,
) -> torch.Tensor:
    prod = fp64_mv(mat, vec, orig_mm=orig_mm)
    if alpha != 1.0:
        prod = prod * float(alpha)
    if beta == 0.0:
        return prod
    base = input * float(beta) if beta != 1.0 else input
    return base + prod


def fp64_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    orig_mm=None,
) -> torch.Tensor:
    out = fp64_matmul(input, weight.t(), orig_mm=orig_mm)
    if bias is not None:
        out = out + bias
    return out


def _simplify_einsum_operand(t: torch.Tensor, labels: list[str], keep_labels: set[str]) -> Tuple[torch.Tensor, list[str]]:
    # Handle repeated indices within a single operand via torch.diagonal (exact on MUSA FP64)
    seen: dict[str, int] = {}
    i = 0
    while i < len(labels):
        lbl = labels[i]
        if lbl in seen:
            first = seen[lbl]
            # diagonal appends the diagonal axis to the end
            t = torch.diagonal(t, dim1=first, dim2=i)
            labels.pop(i)
            labels.pop(first)
            labels.append(lbl)
            seen = {}
            i = 0
        else:
            seen[lbl] = i
            i += 1
    # Sum out labels unique to this operand that aren't needed later
    sum_dims = [idx for idx, lbl in enumerate(labels) if lbl not in keep_labels]
    if sum_dims:
        t = t.sum(dim=sum_dims)
        labels = [lbl for idx, lbl in enumerate(labels) if idx not in set(sum_dims)]
    return t, labels


def fp64_einsum(equation: str, *operands) -> torch.Tensor:
    """100% GPU-resident IEEE FP64 einsum via diagonal/sum/permute + fp64_bmm (fwd + bwd)."""
    if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
        ops = list(operands[0])
    else:
        ops = list(operands)
    eq = equation.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->")
        explicit_out = True
    else:
        lhs, rhs = eq, ""
        explicit_out = False
    in_specs = lhs.split(",")
    if len(in_specs) != len(ops):
        raise RuntimeError(f"einsum(): expected {len(in_specs)} operands, got {len(ops)}")

    # Expand ellipsis '...' across all operands using broadcast_shapes
    ell_shapes = []
    for spec, op in zip(in_specs, ops):
        if "..." in spec:
            n_named = len(spec.replace("...", ""))
            n_ell = op.ndim - n_named
            if n_ell < 0:
                raise RuntimeError(f"einsum(): operand has {op.ndim} dims, spec '{spec}' needs >= {n_named}")
            idx = spec.index("...")
            ell_shapes.append(op.shape[idx : idx + n_ell])
    ell_bcast = tuple(torch.broadcast_shapes(*ell_shapes)) if ell_shapes else ()
    ell_labels = [f"__ell_{k}" for k in range(len(ell_bcast))]

    op_labels: list[list[str]] = []
    op_tensors: list[torch.Tensor] = []
    for spec, op in zip(in_specs, ops):
        if "..." in spec:
            pre, post = spec.split("...", 1)
            n_ell = op.ndim - len(pre) - len(post)
            pad = len(ell_bcast) - n_ell
            if pad > 0:
                new_shape = op.shape[: len(pre)] + (1,) * pad + op.shape[len(pre) :]
                op = op.reshape(new_shape)
            op_labels.append(list(pre) + list(ell_labels) + list(post))
        else:
            if op.ndim != len(spec):
                raise RuntimeError(f"einsum(): operand ndim {op.ndim} != spec '{spec}'")
            op_labels.append(list(spec))
        op_tensors.append(op)

    if explicit_out:
        if "..." in rhs:
            pre, post = rhs.split("...", 1)
            out_labels = list(pre) + list(ell_labels) + list(post)
        else:
            out_labels = list(rhs)
    else:
        counts: dict[str, int] = {}
        for lbls in op_labels:
            for l in lbls:
                counts[l] = counts.get(l, 0) + 1
        named_unique = sorted(l for l, c in counts.items() if c == 1 and not l.startswith("__ell_"))
        out_labels = (list(ell_labels) if ell_shapes else []) + named_unique

    # Simplify each operand independently first
    n_ops = len(op_tensors)
    for idx in range(n_ops):
        needed = set(out_labels)
        for j in range(n_ops):
            if j != idx:
                needed.update(op_labels[j])
        op_tensors[idx], op_labels[idx] = _simplify_einsum_operand(op_tensors[idx], op_labels[idx], needed)

    cur_t, cur_l = op_tensors[0], op_labels[0]
    for step in range(1, n_ops):
        nxt_t, nxt_l = op_tensors[step], op_labels[step]
        needed_later = set(out_labels)
        for j in range(step + 1, n_ops):
            needed_later.update(op_labels[j])

        cur_set, nxt_set = set(cur_l), set(nxt_l)
        shared = [l for l in cur_l if l in nxt_set]
        batch = [l for l in shared if l in needed_later]
        contract = [l for l in shared if l not in needed_later]
        left = [l for l in cur_l if l not in nxt_set and l in needed_later]
        right = [l for l in nxt_l if l not in cur_set and l in needed_later]

        # Resolve broadcast sizes for shared dimensions (batch + contract)
        cur_dim_map = {l: cur_t.shape[i] for i, l in enumerate(cur_l)}
        nxt_dim_map = {l: nxt_t.shape[i] for i, l in enumerate(nxt_l)}
        dim_size: dict[str, int] = {}
        for l in batch + contract:
            s1, s2 = cur_dim_map[l], nxt_dim_map[l]
            if s1 != s2:
                if s1 == 1:
                    dim_size[l] = s2
                elif s2 == 1:
                    dim_size[l] = s1
                else:
                    raise RuntimeError(f"einsum(): dimension mismatch for '{l}': {s1} vs {s2}")
            else:
                dim_size[l] = s1
        for l in left:
            dim_size[l] = cur_dim_map[l]
        for l in right:
            dim_size[l] = nxt_dim_map[l]

        # Permute & broadcast cur to (batch, left, contract)
        cur_order = batch + left + contract
        cur_perm = [cur_l.index(l) for l in cur_order]
        ct = cur_t.permute(cur_perm) if cur_perm != list(range(len(cur_l))) else cur_t
        cur_target = tuple(dim_size[l] for l in cur_order)
        if tuple(ct.shape) != cur_target:
            ct = ct.expand(cur_target)

        # Permute & broadcast nxt to (batch, contract, right)
        nxt_order = batch + contract + right
        nxt_perm = [nxt_l.index(l) for l in nxt_order]
        nt = nxt_t.permute(nxt_perm) if nxt_perm != list(range(len(nxt_l))) else nxt_t
        nxt_target = tuple(dim_size[l] for l in nxt_order)
        if tuple(nt.shape) != nxt_target:
            nt = nt.expand(nxt_target)

        B = math.prod(dim_size[l] for l in batch) if batch else 1
        M = math.prod(dim_size[l] for l in left) if left else 1
        K = math.prod(dim_size[l] for l in contract) if contract else 1
        N = math.prod(dim_size[l] for l in right) if right else 1

        out_3d = fp64_bmm(ct.reshape(B, M, K), nt.reshape(B, K, N))
        res_labels = batch + left + right
        res_shape = tuple(dim_size[l] for l in res_labels)
        cur_t = out_3d.reshape(res_shape)
        cur_l = res_labels

    # Final permutation / sum to exact out_labels
    extra = [i for i, l in enumerate(cur_l) if l not in set(out_labels)]
    if extra:
        cur_t = cur_t.sum(dim=extra)
        cur_l = [l for i, l in enumerate(cur_l) if i not in set(extra)]
    if cur_l != out_labels:
        perm = [cur_l.index(l) for l in out_labels]
        cur_t = cur_t.permute(perm)
    return cur_t.contiguous()


# ===========================================================================
# 6. Native IEEE FP64 Reductions & Selection (argmax, argmin, max/min(dim), topk, logsumexp)
# ===========================================================================

def _fp64_minmax_dim(x: torch.Tensor, dim: int, keepdim: bool, is_min: bool):
    d = dim % x.ndim
    xt = x.movedim(d, -1).contiguous()
    orig_shape = xt.shape
    N = orig_shape[-1]
    ext = get_native_ext()
    if ext is not None:
        _, idx_flat = ext.fp64_minmax_lastdim(xt.reshape(-1, N), bool(is_min))
    else:
        fn = torch.min if is_min else torch.max
        _, idx_flat = fn(xt.reshape(-1, N).cpu(), dim=-1)
        idx_flat = idx_flat.to(x.device)
    idx_shape = orig_shape[:-1]
    idxs = idx_flat.view(idx_shape)
    # Gather values from original x so PyTorch autograd computes exact gradients!
    vals = torch.gather(x, d, idxs.unsqueeze(d))
    if keepdim:
        idxs = idxs.unsqueeze(d)
    else:
        vals = vals.squeeze(d)
    return vals, idxs


def fp64_argmax(x: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False) -> torch.Tensor:
    if x.device.type != "musa":
        return torch.argmax(x, dim=dim, keepdim=keepdim)
    if dim is None:
        _, idxs = _fp64_minmax_dim(x.reshape(1, -1), dim=-1, keepdim=False, is_min=False)
        return idxs.squeeze(0)
    _, idxs = _fp64_minmax_dim(x, dim=int(dim), keepdim=bool(keepdim), is_min=False)
    return idxs


def fp64_argmin(x: torch.Tensor, dim: Optional[int] = None, keepdim: bool = False) -> torch.Tensor:
    if x.device.type != "musa":
        return torch.argmin(x, dim=dim, keepdim=keepdim)
    if dim is None:
        _, idxs = _fp64_minmax_dim(x.reshape(1, -1), dim=-1, keepdim=False, is_min=True)
        return idxs.squeeze(0)
    _, idxs = _fp64_minmax_dim(x, dim=int(dim), keepdim=bool(keepdim), is_min=True)
    return idxs


def fp64_max_dim(x: torch.Tensor, dim: int, keepdim: bool = False):
    vals, idxs = _fp64_minmax_dim(x, dim=int(dim), keepdim=bool(keepdim), is_min=False)
    return torch.return_types.max((vals, idxs))


def fp64_min_dim(x: torch.Tensor, dim: int, keepdim: bool = False):
    vals, idxs = _fp64_minmax_dim(x, dim=int(dim), keepdim=bool(keepdim), is_min=True)
    return torch.return_types.min((vals, idxs))


def fp64_topk(
    x: torch.Tensor,
    k: int,
    dim: int = -1,
    largest: bool = True,
    sorted: bool = True,
    *,
    orig_sort=None,
):
    """100% GPU-resident IEEE FP64 topk (fwd + exact autograd bwd)."""
    d = dim % x.ndim
    res = stable_sort(x, dim=d, descending=bool(largest), orig_sort=orig_sort)
    vals = res.values.narrow(d, 0, int(k)).contiguous()
    idxs = res.indices.narrow(d, 0, int(k)).contiguous()
    return torch.return_types.topk((vals, idxs))


class _FP64LogSumExpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: torch.Tensor):
        ext = get_native_ext()
        if ext is not None:
            lse = ext.fp64_logsumexp_lastdim(x_2d.contiguous())
        else:
            lse = torch.logsumexp(x_2d.cpu(), dim=-1).to(x_2d.device)
        ctx.save_for_backward(x_2d, lse)
        return lse

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, lse = ctx.saved_tensors
        p = _fp64_raw(x_2d - lse.unsqueeze(-1), "exp")
        return dy.unsqueeze(-1) * p


def fp64_logsumexp(x: torch.Tensor, dim: Union[int, Sequence[int]], keepdim: bool = False) -> torch.Tensor:
    """100% GPU-resident IEEE FP64 logsumexp supporting single or multi-dim tuples (fwd + bwd)."""
    if isinstance(dim, int):
        dims = (dim % x.ndim,)
    else:
        dims = tuple(sorted(set(d % x.ndim for d in dim)))
    if len(dims) == 0:
        return x.clone()
    keep_dims = [d for d in range(x.ndim) if d not in dims]
    perm = keep_dims + list(dims)
    xp = x.permute(perm).contiguous()
    keep_shape = [x.shape[d] for d in keep_dims]
    N = math.prod(x.shape[d] for d in dims)
    R = math.prod(keep_shape) if keep_shape else 1
    lse = _FP64LogSumExpFn.apply(xp.reshape(R, N))
    if keepdim:
        out_shape = [1 if d in dims else x.shape[d] for d in range(x.ndim)]
        return lse.view(out_shape)
    return lse.view(keep_shape) if keep_shape else lse.reshape(())


# ===========================================================================
# 7. GPU torch.linalg Fixes (FP32+FP64 pinv & matrix_rank; FP64 slogdet & matrix_exp)
# ===========================================================================

def _linalg_tol_tensor(val, ref: torch.Tensor) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.to(device=ref.device, dtype=ref.dtype)
    return torch.tensor(float(val), device=ref.device, dtype=ref.dtype)


def _linalg_compute_threshold(
    S: torch.Tensor,
    m: int,
    n: int,
    atol,
    rtol,
) -> torch.Tensor:
    dt = S.dtype
    eps = torch.finfo(dt).eps
    if atol is None and rtol is None:
        atol_v = 0.0
        rtol_v = max(m, n) * eps
    elif atol is not None and rtol is None:
        atol_v = atol
        rtol_v = 0.0
    elif atol is None and rtol is not None:
        atol_v = 0.0
        rtol_v = rtol
    else:
        atol_v = atol
        rtol_v = rtol

    max_s = S.amax(dim=-1, keepdim=True)
    atol_t = _linalg_tol_tensor(atol_v, S)
    rtol_t = _linalg_tol_tensor(rtol_v, S)
    if atol_t.ndim > 0 and atol_t.ndim < max_s.ndim:
        atol_t = atol_t.unsqueeze(-1)
    if rtol_t.ndim > 0 and rtol_t.ndim < max_s.ndim:
        rtol_t = rtol_t.unsqueeze(-1)
    rhs = rtol_t * max_s
    if dt == torch.float64:
        return fp64_maximum(atol_t, rhs)
    return torch.maximum(atol_t, rhs)


def linalg_pinv(
    A: torch.Tensor,
    *,
    atol=None,
    rtol=None,
    hermitian: bool = False,
    rcond=None,
) -> torch.Tensor:
    """100% GPU-resident torch.linalg.pinv for FP32 & FP64 (avoids muDNN DOUBLE MaximumTensor crash)."""
    if rcond is not None and atol is None and rtol is None:
        rtol = rcond
    m, n = A.shape[-2], A.shape[-1]
    if m == 0 or n == 0:
        return torch.empty(A.shape[:-2] + (n, m), device=A.device, dtype=A.dtype)
    dt = A.dtype
    mm_fn = fp64_matmul if dt == torch.float64 else torch.matmul
    where_fn = fp64_where if dt == torch.float64 else torch.where

    if hermitian:
        L, Q = torch.linalg.eigh(A)
        abs_L = L.abs()
        tol = _linalg_compute_threshold(abs_L, m, n, atol, rtol)
        mask = abs_L > tol
        safe_L = where_fn(mask, L, torch.ones_like(L))
        L_inv = where_fn(mask, 1.0 / safe_L, torch.zeros_like(L))
        return mm_fn(Q * L_inv.unsqueeze(-2), Q.transpose(-2, -1))

    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    tol = _linalg_compute_threshold(S, m, n, atol, rtol)
    mask = S > tol
    safe_S = where_fn(mask, S, torch.ones_like(S))
    S_inv = where_fn(mask, 1.0 / safe_S, torch.zeros_like(S))
    return mm_fn(Vh.transpose(-2, -1) * S_inv.unsqueeze(-2), U.transpose(-2, -1))


def linalg_matrix_rank(
    A: torch.Tensor,
    *,
    atol=None,
    rtol=None,
    hermitian: bool = False,
    tol=None,
) -> torch.Tensor:
    """100% GPU-resident torch.linalg.matrix_rank for FP32 & FP64 (avoids muDNN DOUBLE MaximumTensor crash)."""
    if tol is not None and atol is None and rtol is None:
        atol = tol
    m, n = A.shape[-2], A.shape[-1]
    if m == 0 or n == 0:
        return torch.zeros(A.shape[:-2], device=A.device, dtype=torch.int64)
    if hermitian:
        S = torch.linalg.eigh(A).eigenvalues.abs()
    else:
        S = torch.linalg.svdvals(A)
    thresh = _linalg_compute_threshold(S, m, n, atol, rtol)
    return (S > thresh).sum(dim=-1, dtype=torch.int64)


class _FP64SlogdetFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A: torch.Tensor):
        n = A.shape[-1]
        if n == 0:
            sign = torch.ones(A.shape[:-2], device=A.device, dtype=torch.float64)
            logabsdet = torch.zeros(A.shape[:-2], device=A.device, dtype=torch.float64)
            ctx.save_for_backward(A, sign)
            return sign, logabsdet
        LU, pivots, _ = torch.linalg.lu_factor_ex(A, check_errors=False)
        diag = torch.diagonal(LU, dim1=-2, dim2=-1)
        ar = torch.arange(1, n + 1, device=A.device, dtype=pivots.dtype)
        swaps = (pivots != ar).sum(dim=-1)
        perm_sign = 1.0 - 2.0 * (swaps % 2).to(torch.float64)
        is_zero = (diag == 0.0).any(dim=-1)
        negs = (diag < 0.0).sum(dim=-1)
        diag_sign = 1.0 - 2.0 * (negs % 2).to(torch.float64)
        sign = fp64_where(is_zero, 0.0, perm_sign * diag_sign)
        safe_abs = fp64_where(diag == 0.0, 1.0, diag.abs())
        logabsdet = fp64_where(is_zero, float("-inf"), _fp64_raw(safe_abs, "log").sum(dim=-1))
        ctx.save_for_backward(A, sign)
        return sign, logabsdet

    @staticmethod
    def backward(ctx, d_sign: torch.Tensor, d_logabsdet: torch.Tensor):
        A, _ = ctx.saved_tensors
        if d_logabsdet is None or A.shape[-1] == 0:
            return torch.zeros_like(A)
        inv_AT = torch.linalg.inv(A).transpose(-2, -1)
        return d_logabsdet.unsqueeze(-1).unsqueeze(-1) * inv_AT


def fp64_slogdet(A: torch.Tensor):
    """100% GPU-resident IEEE FP64 torch.linalg.slogdet via native lu_factor + fp64 log (fwd + bwd)."""
    sign, logabsdet = _FP64SlogdetFn.apply(A)
    return torch.return_types.linalg_slogdet((sign, logabsdet))


# Higham (2009) exact IEEE FP64 Padé-13 coefficients for matrix_exp
_PADE13_B = (
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
)
_PADE13_THETA = 5.371920351148152


class _FP64SolveFn(torch.autograd.Function):
    """Differentiable FP64 linear solve whose backward uses fp64_matmul (avoids C++ at::bmm DOUBLE crash)."""

    @staticmethod
    def forward(ctx, A: torch.Tensor, B: torch.Tensor):
        X = torch.linalg.solve(A, B)
        ctx.save_for_backward(A, X)
        return X

    @staticmethod
    def backward(ctx, dX: torch.Tensor):
        A, X = ctx.saved_tensors
        dB = torch.linalg.solve(A.transpose(-2, -1), dX)
        dA = -fp64_matmul(dB, X.transpose(-2, -1)) if ctx.needs_input_grad[0] else None
        return dA, (dB if ctx.needs_input_grad[1] else None)


def fp64_matrix_exp(A: torch.Tensor) -> torch.Tensor:
    """100% GPU-resident IEEE FP64 matrix_exp via Higham Padé-13 scaling-and-squaring (fwd + bwd)."""
    n = A.shape[-1]
    if n == 0:
        return A.clone()
    if n == 1:
        return fp64_unary(A, "exp")
    # Matrix 1-norm using native FP64 amax (avoids unsupported muDNN max(dim))
    norm1 = A.abs().sum(dim=-2).amax(dim=-1)
    max_norm = float(norm1.amax().item()) if norm1.numel() > 0 else 0.0
    if max_norm > _PADE13_THETA and math.isfinite(max_norm):
        s = max(0, math.ceil(math.log2(max_norm / _PADE13_THETA)))
    else:
        s = 0
    B = A * (2.0 ** (-s)) if s > 0 else A
    b = _PADE13_B
    eye = torch.eye(n, device=A.device, dtype=torch.float64).expand_as(B)
    B2 = fp64_matmul(B, B)
    B4 = fp64_matmul(B2, B2)
    B6 = fp64_matmul(B2, B4)
    U_inner = fp64_matmul(B6, b[13] * B6 + b[11] * B4 + b[9] * B2) + b[7] * B6 + b[5] * B4 + b[3] * B2 + b[1] * eye
    U = fp64_matmul(B, U_inner)
    V = fp64_matmul(B6, b[12] * B6 + b[10] * B4 + b[8] * B2) + b[6] * B6 + b[4] * B4 + b[2] * B2 + b[0] * eye
    R = _FP64SolveFn.apply(V - U, V + U)
    for _ in range(s):
        R = fp64_matmul(R, R)
    return R
