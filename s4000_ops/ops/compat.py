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
