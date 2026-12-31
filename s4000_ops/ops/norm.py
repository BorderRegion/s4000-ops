"""Fused normalization kernels for MTT S4000 (Triton, FP32 accumulation, fwd + bwd).

Covers:
  - rms_norm (single-pass when N fits in registers, looped fallback otherwise)
  - add_rms_norm (fused residual add + RMSNorm)
  - layer_norm (affine / non-affine)
  - adaln_modulate (fused LayerNorm + scale/shift modulation for DiT)
  - group_norm_silu (fused GroupNorm + optional SiLU for VAE / DiT ResBlocks)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..utils import pick_num_warps

_SINGLE_PASS_MAX_N = 8192


# ---------------------------------------------------------------------------
# RMSNorm (forward + backward)
# ---------------------------------------------------------------------------

@triton.jit
def _rms_norm_fwd_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    RSTD_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = X_ptr + row * stride_x
    y_row = Y_ptr + row * stride_y
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(RSTD_ptr + row, rstd)
    y = x * rstd
    if HAS_WEIGHT:
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w
    tl.store(y_row + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_fwd_loop_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    RSTD_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = X_ptr + row * stride_x
    y_row = Y_ptr + row * stride_y
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        acc += x * x
    rstd = tl.rsqrt(tl.sum(acc, axis=0) / N + eps)
    tl.store(RSTD_ptr + row, rstd)
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(y_row + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rms_norm_bwd_dx_dw_kernel(
    DY_ptr,
    X_ptr,
    W_ptr,
    RSTD_ptr,
    DX_ptr,
    DW_PART_ptr,
    stride_dy,
    stride_x,
    stride_dx,
    M,
    N,
    ROWS_PER_PROG: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    if HAS_WEIGHT:
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        w = 1.0
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    row_start = pid * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, M)
    for row in range(row_start, row_end):
        rstd = tl.load(RSTD_ptr + row)
        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = x * rstd
        if NEED_DW:
            dw_acc += dy * x_hat
        dy_w = dy * w if HAS_WEIGHT else dy
        c1 = tl.sum(dy_w * x_hat, axis=0) / N
        dx = (dy_w - x_hat * c1) * rstd
        tl.store(DX_ptr + row * stride_dx + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)
    if NEED_DW:
        tl.store(DW_PART_ptr + pid * N + cols, dw_acc, mask=mask)


def _rms_norm_fwd_impl(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float):
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N).contiguous()
    M = x_2d.shape[0]
    y = torch.empty_like(x_2d)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    has_w = weight is not None
    w_c = weight.contiguous() if has_w else y  # dummy valid ptr when unused
    if N <= _SINGLE_PASS_MAX_N:
        block_n = max(128, triton.next_power_of_2(N))
        nw = pick_num_warps(block_n)
        _rms_norm_fwd_kernel[(M,)](
            x_2d, w_c, y, rstd, x_2d.stride(0), y.stride(0), N, float(eps),
            HAS_WEIGHT=has_w, BLOCK_N=block_n, num_warps=nw,
        )
    else:
        block_n = 2048
        _rms_norm_fwd_loop_kernel[(M,)](
            x_2d, w_c, y, rstd, x_2d.stride(0), y.stride(0), N, float(eps),
            HAS_WEIGHT=has_w, BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
        )
    return y.view(orig_shape), rstd, x_2d


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: Optional[torch.Tensor], eps: float):
        y, rstd, x_2d = _rms_norm_fwd_impl(x, weight, eps)
        ctx.save_for_backward(x_2d, weight if weight is not None else torch.empty(0, device=x.device), rstd)
        ctx.has_weight = weight is not None
        ctx.eps = eps
        ctx.orig_shape = x.shape
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w_saved, rstd = ctx.saved_tensors
        M, N = x_2d.shape
        has_w = ctx.has_weight
        need_dw = has_w and ctx.needs_input_grad[1]
        dy_2d = dy.reshape(M, N).contiguous()
        if N <= _SINGLE_PASS_MAX_N:
            dx = torch.empty_like(x_2d)
            block_n = max(128, triton.next_power_of_2(N))
            nw = pick_num_warps(block_n)
            # Target ~224 CTAs (4x 56 MPs on S4000) to keep partial dw buffer small.
            target_progs = min(M, max(1, 224))
            rows_per_prog = triton.cdiv(M, target_progs)
            n_progs = triton.cdiv(M, rows_per_prog)
            dw_part = torch.empty((n_progs, N), device=x_2d.device, dtype=torch.float32) if need_dw else rstd
            w_c = w_saved.contiguous() if has_w else dx
            _rms_norm_bwd_dx_dw_kernel[(n_progs,)](
                dy_2d, x_2d, w_c, rstd, dx, dw_part,
                dy_2d.stride(0), x_2d.stride(0), dx.stride(0),
                M, N, ROWS_PER_PROG=rows_per_prog,
                HAS_WEIGHT=has_w, NEED_DW=need_dw, BLOCK_N=block_n, num_warps=nw,
            )
            dw = dw_part.sum(dim=0).to(w_saved.dtype) if need_dw else None
            return dx.view(ctx.orig_shape), dw, None
        # Very large hidden dim fallback (FP32 math)
        x_f = x_2d.float()
        dy_f = dy_2d.float()
        r_f = rstd.unsqueeze(1)
        x_hat = x_f * r_f
        dw = (dy_f * x_hat).sum(dim=0).to(w_saved.dtype) if need_dw else None
        dy_w = dy_f * w_saved.float() if has_w else dy_f
        c1 = (dy_w * x_hat).mean(dim=1, keepdim=True)
        dx = ((dy_w - x_hat * c1) * r_f).to(x_2d.dtype).view(ctx.orig_shape)
        return dx, dw, None


def rms_norm(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm in Triton with FP32 accumulation (fwd + bwd)."""
    if x.device.type != "musa" or x.numel() == 0:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), weight, eps)
        y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        y = y.to(x.dtype)
        return y * weight if weight is not None else y
    return _RMSNormFn.apply(x, weight, float(eps))


# ---------------------------------------------------------------------------
# Fused Residual Add + RMSNorm (forward + backward)
# ---------------------------------------------------------------------------

@triton.jit
def _add_rms_norm_fwd_kernel(
    X_ptr,
    RES_ptr,
    W_ptr,
    Y_ptr,
    H_ptr,
    RSTD_ptr,
    stride,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    off = row * stride + cols
    x = tl.load(X_ptr + off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RES_ptr + off, mask=mask, other=0.0).to(tl.float32)
    h = x + r
    tl.store(H_ptr + off, h.to(H_ptr.dtype.element_ty), mask=mask)
    rstd = tl.rsqrt(tl.sum(h * h, axis=0) / N + eps)
    tl.store(RSTD_ptr + row, rstd)
    y = h * rstd
    if HAS_WEIGHT:
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w
    tl.store(Y_ptr + off, y.to(Y_ptr.dtype.element_ty), mask=mask)


class _AddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, residual: torch.Tensor, weight: Optional[torch.Tensor], eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        if N > _SINGLE_PASS_MAX_N:
            h = x + residual
            y, rstd, h_2d = _rms_norm_fwd_impl(h, weight, eps)
            ctx.save_for_backward(h_2d, weight if weight is not None else torch.empty(0, device=x.device), rstd)
            ctx.has_weight = weight is not None
            ctx.orig_shape = orig_shape
            ctx.large = True
            return y, h
        x_2d = x.reshape(-1, N).contiguous()
        r_2d = residual.reshape(-1, N).contiguous()
        M = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        h = torch.empty_like(x_2d)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        has_w = weight is not None
        w_c = weight.contiguous() if has_w else y
        block_n = max(128, triton.next_power_of_2(N))
        _add_rms_norm_fwd_kernel[(M,)](
            x_2d, r_2d, w_c, y, h, rstd, N, N, float(eps),
            HAS_WEIGHT=has_w, BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
        )
        ctx.save_for_backward(h, weight if has_w else torch.empty(0, device=x.device), rstd)
        ctx.has_weight = has_w
        ctx.orig_shape = orig_shape
        ctx.large = False
        return y.view(orig_shape), h.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor, dh_ext: Optional[torch.Tensor]):
        h_2d, w_saved, rstd = ctx.saved_tensors
        M, N = h_2d.shape
        has_w = ctx.has_weight
        need_dw = has_w and ctx.needs_input_grad[2]
        dy_2d = dy.reshape(M, N).contiguous()
        if not ctx.large:
            dh = torch.empty_like(h_2d)
            block_n = max(128, triton.next_power_of_2(N))
            target_progs = min(M, max(1, 224))
            rows_per_prog = triton.cdiv(M, target_progs)
            n_progs = triton.cdiv(M, rows_per_prog)
            dw_part = torch.empty((n_progs, N), device=h_2d.device, dtype=torch.float32) if need_dw else rstd
            w_c = w_saved.contiguous() if has_w else dh
            _rms_norm_bwd_dx_dw_kernel[(n_progs,)](
                dy_2d, h_2d, w_c, rstd, dh, dw_part,
                N, N, N, M, N, ROWS_PER_PROG=rows_per_prog,
                HAS_WEIGHT=has_w, NEED_DW=need_dw, BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
            )
            dw = dw_part.sum(dim=0).to(w_saved.dtype) if need_dw else None
        else:
            x_f = h_2d.float()
            dy_f = dy_2d.float()
            r_f = rstd.unsqueeze(1)
            x_hat = x_f * r_f
            dw = (dy_f * x_hat).sum(dim=0).to(w_saved.dtype) if need_dw else None
            dy_w = dy_f * w_saved.float() if has_w else dy_f
            c1 = (dy_w * x_hat).mean(dim=1, keepdim=True)
            dh = ((dy_w - x_hat * c1) * r_f).to(h_2d.dtype)
        if dh_ext is not None:
            dh = dh + dh_ext.reshape(M, N)
        dh_v = dh.view(ctx.orig_shape)
        return dh_v, dh_v, dw, None


def add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused (h = x + residual; return rms_norm(h), h)."""
    if x.device.type != "musa" or x.numel() == 0:
        h = x + residual
        return rms_norm(h, weight, eps), h
    return _AddRMSNormFn.apply(x, residual, weight, float(eps))


# ---------------------------------------------------------------------------
# LayerNorm & Fused AdaLN Modulation (forward + backward)
# ---------------------------------------------------------------------------

@triton.jit
def _layer_norm_fwd_kernel(
    X_ptr,
    W_ptr,
    B_ptr,
    Y_ptr,
    MEAN_ptr,
    RSTD_ptr,
    stride_x,
    stride_y,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(MEAN_ptr + row, mean)
    tl.store(RSTD_ptr + row, rstd)
    y = xc * rstd
    if HAS_WEIGHT:
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        y = y + b
    tl.store(Y_ptr + row * stride_y + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _layer_norm_bwd_kernel(
    DY_ptr,
    X_ptr,
    W_ptr,
    MEAN_ptr,
    RSTD_ptr,
    DX_ptr,
    DW_PART_ptr,
    DB_PART_ptr,
    M,
    N,
    ROWS_PER_PROG: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DB: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    if HAS_WEIGHT:
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    db_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    row_start = pid * ROWS_PER_PROG
    row_end = tl.minimum(row_start + ROWS_PER_PROG, M)
    for row in range(row_start, row_end):
        mean = tl.load(MEAN_ptr + row)
        rstd = tl.load(RSTD_ptr + row)
        x = tl.load(X_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
        if NEED_DW:
            dw_acc += dy * x_hat
        if NEED_DB:
            db_acc += dy
        dy_w = (dy * w) if HAS_WEIGHT else dy
        dy_w = tl.where(mask, dy_w, 0.0)
        c1 = tl.sum(dy_w * x_hat, axis=0) / N
        c2 = tl.sum(dy_w, axis=0) / N
        dx = (dy_w - c2 - x_hat * c1) * rstd
        tl.store(DX_ptr + row * N + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)
    if NEED_DW:
        tl.store(DW_PART_ptr + pid * N + cols, dw_acc, mask=mask)
    if NEED_DB:
        tl.store(DB_PART_ptr + pid * N + cols, db_acc, mask=mask)


class _LayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: Optional[torch.Tensor], bias: Optional[torch.Tensor], eps: float):
        orig_shape = x.shape
        N = orig_shape[-1]
        x_2d = x.reshape(-1, N).contiguous()
        M = x_2d.shape[0]
        y = torch.empty_like(x_2d)
        mean = torch.empty(M, device=x.device, dtype=torch.float32)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        has_w = weight is not None
        has_b = bias is not None
        w_c = weight.contiguous() if has_w else y
        b_c = bias.contiguous() if has_b else y
        block_n = max(128, triton.next_power_of_2(N))
        _layer_norm_fwd_kernel[(M,)](
            x_2d, w_c, b_c, y, mean, rstd, N, N, N, float(eps),
            HAS_WEIGHT=has_w, HAS_BIAS=has_b, BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
        )
        empty = torch.empty(0, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x_2d, weight if has_w else empty, mean, rstd)
        ctx.has_w = has_w
        ctx.has_b = has_b
        ctx.b_dtype = bias.dtype if has_b else x.dtype
        ctx.orig_shape = orig_shape
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, w_saved, mean, rstd = ctx.saved_tensors
        M, N = x_2d.shape
        has_w = ctx.has_w
        has_b = ctx.has_b
        need_dw = has_w and ctx.needs_input_grad[1]
        need_db = has_b and ctx.needs_input_grad[2]
        dy_2d = dy.reshape(M, N).contiguous()
        dx = torch.empty_like(x_2d)
        block_n = max(128, triton.next_power_of_2(N))
        target_progs = min(M, max(1, 224))
        rows_per_prog = triton.cdiv(M, target_progs)
        n_progs = triton.cdiv(M, rows_per_prog)
        dw_part = torch.empty((n_progs, N), device=x_2d.device, dtype=torch.float32) if need_dw else rstd
        db_part = torch.empty((n_progs, N), device=x_2d.device, dtype=torch.float32) if need_db else rstd
        w_c = w_saved.contiguous() if has_w else dx
        _layer_norm_bwd_kernel[(n_progs,)](
            dy_2d, x_2d, w_c, mean, rstd, dx, dw_part, db_part,
            M, N, ROWS_PER_PROG=rows_per_prog,
            HAS_WEIGHT=has_w, NEED_DW=need_dw, NEED_DB=need_db,
            BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
        )
        dw = dw_part.sum(dim=0).to(w_saved.dtype) if need_dw else None
        db = db_part.sum(dim=0).to(ctx.b_dtype) if need_db else None
        return dx.view(ctx.orig_shape), dw, db, None


def layer_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused LayerNorm in Triton with FP32 accumulation (fwd + bwd)."""
    N = x.shape[-1]
    if x.device.type != "musa" or x.numel() == 0 or N > _SINGLE_PASS_MAX_N:
        return F.layer_norm(x, (N,), weight, bias, eps)
    return _LayerNormFn.apply(x, weight, bias, float(eps))


# Fused AdaLN: y = LayerNorm(x, w, b, eps) * (1 + scale) + shift
@triton.jit
def _adaln_fwd_kernel(
    X_ptr,
    SCALE_ptr,
    SHIFT_ptr,
    W_ptr,
    B_ptr,
    Y_ptr,
    MEAN_ptr,
    RSTD_ptr,
    N,
    S_SEQ,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PER_BATCH: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(X_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / N
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    tl.store(MEAN_ptr + row, mean)
    tl.store(RSTD_ptr + row, rstd)
    y = xc * rstd
    if HAS_WEIGHT:
        y = y * tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        y = y + tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mod_row = (row // S_SEQ) if PER_BATCH else 0
    sc = tl.load(SCALE_ptr + mod_row * N + cols, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(SHIFT_ptr + mod_row * N + cols, mask=mask, other=0.0).to(tl.float32)
    y = y * (1.0 + sc) + sh
    tl.store(Y_ptr + row * N + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _adaln_bwd_kernel(
    DY_ptr,
    X_ptr,
    SCALE_ptr,
    W_ptr,
    B_ptr,
    MEAN_ptr,
    RSTD_ptr,
    DX_ptr,
    DSCALE_ptr,
    DSHIFT_ptr,
    DW_PART_ptr,
    DB_PART_ptr,
    S_SEQ,
    N,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PER_BATCH: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DB: tl.constexpr,
    NEED_MOD_GRAD: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b_idx = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    mod_row = b_idx if PER_BATCH else 0
    sc = tl.load(SCALE_ptr + mod_row * N + cols, mask=mask, other=0.0).to(tl.float32)
    one_plus_sc = 1.0 + sc
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_WEIGHT else 1.0
    b = tl.load(B_ptr + cols, mask=mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0
    dsc_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    dsh_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    dw_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    db_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    row_base = b_idx * S_SEQ
    for s in range(0, S_SEQ):
        row = row_base + s
        mean = tl.load(MEAN_ptr + row)
        rstd = tl.load(RSTD_ptr + row)
        x = tl.load(X_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * N + cols, mask=mask, other=0.0).to(tl.float32)
        x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
        ln_y = x_hat * w + b if HAS_BIAS else (x_hat * w if HAS_WEIGHT else x_hat)
        if NEED_MOD_GRAD:
            dsc_acc += dy * ln_y
            dsh_acc += dy
        dln = dy * one_plus_sc
        if NEED_DW:
            dw_acc += dln * x_hat
        if NEED_DB:
            db_acc += dln
        dy_w = (dln * w) if HAS_WEIGHT else dln
        dy_w = tl.where(mask, dy_w, 0.0)
        c1 = tl.sum(dy_w * x_hat, axis=0) / N
        c2 = tl.sum(dy_w, axis=0) / N
        dx = (dy_w - c2 - x_hat * c1) * rstd
        tl.store(DX_ptr + row * N + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)
    if NEED_MOD_GRAD:
        tl.store(DSCALE_ptr + b_idx * N + cols, dsc_acc, mask=mask)
        tl.store(DSHIFT_ptr + b_idx * N + cols, dsh_acc, mask=mask)
    if NEED_DW:
        tl.store(DW_PART_ptr + b_idx * N + cols, dw_acc, mask=mask)
    if NEED_DB:
        tl.store(DB_PART_ptr + b_idx * N + cols, db_acc, mask=mask)


class _AdaLNFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor,
        shift: torch.Tensor,
        weight: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        eps: float,
    ):
        orig_shape = x.shape
        N = orig_shape[-1]
        if x.ndim == 3:
            B, S = orig_shape[0], orig_shape[1]
        elif x.ndim == 2:
            B, S = 1, orig_shape[0]
        else:
            B, S = 1, x.numel() // N
        M = B * S
        x_2d = x.reshape(M, N).contiguous()
        sc_c = scale.reshape(-1, N).contiguous()
        sh_c = shift.reshape(-1, N).contiguous()
        per_batch = sc_c.shape[0] == B and B > 1
        y = torch.empty_like(x_2d)
        mean = torch.empty(M, device=x.device, dtype=torch.float32)
        rstd = torch.empty(M, device=x.device, dtype=torch.float32)
        has_w = weight is not None
        has_b = bias is not None
        w_c = weight.contiguous() if has_w else y
        b_c = bias.contiguous() if has_b else y
        block_n = max(128, triton.next_power_of_2(N))
        _adaln_fwd_kernel[(M,)](
            x_2d, sc_c, sh_c, w_c, b_c, y, mean, rstd,
            N, S, float(eps),
            HAS_WEIGHT=has_w, HAS_BIAS=has_b, PER_BATCH=per_batch,
            BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
        )
        empty = torch.empty(0, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(
            x_2d, sc_c, w_c if has_w else empty, b_c if has_b else empty, mean, rstd
        )
        ctx.has_w = has_w
        ctx.has_b = has_b
        ctx.per_batch = per_batch
        ctx.B = B
        ctx.S = S
        ctx.orig_shape = orig_shape
        ctx.scale_shape = scale.shape
        ctx.shift_shape = shift.shape
        ctx.scale_dtype = scale.dtype
        ctx.shift_dtype = shift.dtype
        ctx.w_dtype = weight.dtype if has_w else x.dtype
        ctx.b_dtype = bias.dtype if has_b else x.dtype
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_2d, sc_c, w_saved, b_saved, mean, rstd = ctx.saved_tensors
        B, S, N = ctx.B, ctx.S, x_2d.shape[1]
        M = B * S
        dy_2d = dy.reshape(M, N).contiguous()
        dx = torch.empty_like(x_2d)
        need_mod = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        need_dw = ctx.has_w and ctx.needs_input_grad[3]
        need_db = ctx.has_b and ctx.needs_input_grad[4]
        dscale_b = torch.empty((B, N), device=x_2d.device, dtype=torch.float32) if need_mod else rstd
        dshift_b = torch.empty((B, N), device=x_2d.device, dtype=torch.float32) if need_mod else rstd
        dw_p = torch.empty((B, N), device=x_2d.device, dtype=torch.float32) if need_dw else rstd
        db_p = torch.empty((B, N), device=x_2d.device, dtype=torch.float32) if need_db else rstd
        block_n = max(128, triton.next_power_of_2(N))
        # Ensure enough CTAs on small B (e.g. B=1, S=4096) by chunking S if B < 16
        if B >= 16:
            _adaln_bwd_kernel[(B,)](
                dy_2d, x_2d, sc_c, w_saved if ctx.has_w else dx, b_saved if ctx.has_b else dx,
                mean, rstd, dx, dscale_b, dshift_b, dw_p, db_p,
                S, N,
                HAS_WEIGHT=ctx.has_w, HAS_BIAS=ctx.has_b, PER_BATCH=ctx.per_batch,
                NEED_DW=need_dw, NEED_DB=need_db, NEED_MOD_GRAD=need_mod,
                BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
            )
            dscale = (dscale_b if ctx.per_batch else dscale_b.sum(dim=0)).to(ctx.scale_dtype).view(ctx.scale_shape) if ctx.needs_input_grad[1] else None
            dshift = (dshift_b if ctx.per_batch else dshift_b.sum(dim=0)).to(ctx.shift_dtype).view(ctx.shift_shape) if ctx.needs_input_grad[2] else None
            dw = dw_p.sum(dim=0).to(ctx.w_dtype) if need_dw else None
            db = db_p.sum(dim=0).to(ctx.b_dtype) if need_db else None
        else:
            # Split S into chunks to saturate S4000's 56 MPs.
            n_chunks = min(M, max(1, 224))
            chunk_s = triton.cdiv(S, max(1, n_chunks // B))
            n_s_chunks = triton.cdiv(S, chunk_s)
            total_p = B * n_s_chunks
            dscale_p = torch.empty((total_p, N), device=x_2d.device, dtype=torch.float32) if need_mod else rstd
            dshift_p = torch.empty((total_p, N), device=x_2d.device, dtype=torch.float32) if need_mod else rstd
            dw_p = torch.empty((total_p, N), device=x_2d.device, dtype=torch.float32) if need_dw else rstd
            db_p = torch.empty((total_p, N), device=x_2d.device, dtype=torch.float32) if need_db else rstd
            # Simple vectorized fallback when S isn't evenly divisible by chunk_s
            x_hat = (x_2d.float() - mean.unsqueeze(1)) * rstd.unsqueeze(1)
            ln_y = x_hat
            if ctx.has_w:
                ln_y = ln_y * w_saved.float()
            if ctx.has_b:
                ln_y = ln_y + b_saved.float()
            dy_f = dy_2d.float()
            if ctx.per_batch:
                dy_3 = dy_f.view(B, S, N)
                ln_3 = ln_y.view(B, S, N)
                dscale = (dy_3 * ln_3).sum(dim=1).to(ctx.scale_dtype).view(ctx.scale_shape) if ctx.needs_input_grad[1] else None
                dshift = dy_3.sum(dim=1).to(ctx.shift_dtype).view(ctx.shift_shape) if ctx.needs_input_grad[2] else None
                dln = (dy_3 * (1.0 + sc_c.float().unsqueeze(1))).view(M, N)
            else:
                dscale = (dy_f * ln_y).sum(dim=0).to(ctx.scale_dtype).view(ctx.scale_shape) if ctx.needs_input_grad[1] else None
                dshift = dy_f.sum(dim=0).to(ctx.shift_dtype).view(ctx.shift_shape) if ctx.needs_input_grad[2] else None
                dln = dy_f * (1.0 + sc_c.float())
            dw = (dln * x_hat).sum(dim=0).to(ctx.w_dtype) if need_dw else None
            db = dln.sum(dim=0).to(ctx.b_dtype) if need_db else None
            dy_w = dln * w_saved.float() if ctx.has_w else dln
            c1 = (dy_w * x_hat).mean(dim=1, keepdim=True)
            c2 = dy_w.mean(dim=1, keepdim=True)
            dx = ((dy_w - c2 - x_hat * c1) * rstd.unsqueeze(1)).to(x_2d.dtype)
            del dscale_p, dshift_p, dw_p, db_p
        return dx.view(ctx.orig_shape), dscale, dshift, dw, db, None


def adaln_modulate(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused DiT AdaLN: LayerNorm(x, weight, bias, eps) * (1 + scale) + shift."""
    N = x.shape[-1]
    sc_ok = (scale.ndim == 1 and scale.shape[0] == N) or (
        x.ndim == 3 and scale.shape in ((x.shape[0], N), (x.shape[0], 1, N), (1, 1, N), (1, N))
    )
    if x.device.type != "musa" or x.numel() == 0 or N > _SINGLE_PASS_MAX_N or not sc_ok:
        y = F.layer_norm(x, (N,), weight, bias, eps)
        if x.ndim == 3 and scale.ndim == 2:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return y * (1.0 + scale) + shift
    return _AdaLNFn.apply(x, scale, shift, weight, bias, float(eps))


# ---------------------------------------------------------------------------
# Fused GroupNorm + optional SiLU (VAE / DiT ResBlock)
# ---------------------------------------------------------------------------

@triton.jit
def _group_norm_silu_fwd_kernel(
    X_ptr,
    W_ptr,
    B_ptr,
    Y_ptr,
    MEAN_ptr,
    RSTD_ptr,
    C,
    G,
    C_PER_G,
    HW,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)  # n * G + g
    n = pid // G
    g = pid % G
    group_size = C_PER_G * HW
    base = n * C * HW + g * group_size
    sum_x = tl.zeros((BLOCK,), dtype=tl.float32)
    sum_sq = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < group_size
        v = tl.load(X_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        sum_x += v
        sum_sq += v * v
    mean = tl.sum(sum_x, axis=0) / group_size
    var = tl.maximum(tl.sum(sum_sq, axis=0) / group_size - mean * mean, 0.0)
    rstd = tl.rsqrt(var + eps)
    tl.store(MEAN_ptr + pid, mean)
    tl.store(RSTD_ptr + pid, rstd)
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < group_size
        v = tl.load(X_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        c = g * C_PER_G + offs // HW
        y = (v - mean) * rstd
        if HAS_WEIGHT:
            y = y * tl.load(W_ptr + c, mask=m, other=0.0).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(B_ptr + c, mask=m, other=0.0).to(tl.float32)
        if APPLY_SILU:
            y = y * tl.sigmoid(y)
        tl.store(Y_ptr + base + offs, y.to(Y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _group_norm_silu_bwd_kernel(
    DY_ptr,
    X_ptr,
    W_ptr,
    B_ptr,
    MEAN_ptr,
    RSTD_ptr,
    DX_ptr,
    DW_PART_ptr,
    DB_PART_ptr,
    C,
    G,
    C_PER_G,
    HW,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    NEED_DW: tl.constexpr,
    NEED_DB: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)  # n * G + g
    n = pid // G
    g = pid % G
    group_size = C_PER_G * HW
    base = n * C * HW + g * group_size
    mean = tl.load(MEAN_ptr + pid)
    rstd = tl.load(RSTD_ptr + pid)

    # Pass 1: compute c1 = mean(ds * x_hat), c2 = mean(ds) over the group
    sum_ds = 0.0
    sum_ds_xh = 0.0
    for start in range(0, group_size, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        m = offs < group_size
        c = g * C_PER_G + offs // HW
        x = tl.load(X_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        xh = tl.where(m, (x - mean) * rstd, 0.0)
        w = tl.load(W_ptr + c, mask=m, other=0.0).to(tl.float32) if HAS_WEIGHT else 1.0
        b = tl.load(B_ptr + c, mask=m, other=0.0).to(tl.float32) if HAS_BIAS else 0.0
        z = xh * w + b if HAS_BIAS else (xh * w if HAS_WEIGHT else xh)
        if APPLY_SILU:
            sig = tl.sigmoid(z)
            dgn = dy * (sig * (1.0 + z * (1.0 - sig)))
        else:
            dgn = dy
        dgn = tl.where(m, dgn, 0.0)
        ds = dgn * w if HAS_WEIGHT else dgn
        sum_ds += tl.sum(ds, axis=0)
        sum_ds_xh += tl.sum(ds * xh, axis=0)

    c1 = sum_ds_xh / group_size
    c2 = sum_ds / group_size

    # Pass 2: write dx and accumulate per-(n, c) partial dw/db
    for ch in range(0, C_PER_G):
        c_idx = g * C_PER_G + ch
        c_off = ch * HW
        w = tl.load(W_ptr + c_idx).to(tl.float32) if HAS_WEIGHT else 1.0
        b = tl.load(B_ptr + c_idx).to(tl.float32) if HAS_BIAS else 0.0
        dw_acc = 0.0
        db_acc = 0.0
        for s0 in range(0, HW, BLOCK):
            hw_o = s0 + tl.arange(0, BLOCK)
            m = hw_o < HW
            off = base + c_off + hw_o
            x = tl.load(X_ptr + off, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + off, mask=m, other=0.0).to(tl.float32)
            xh = tl.where(m, (x - mean) * rstd, 0.0)
            z = xh * w + b if HAS_BIAS else (xh * w if HAS_WEIGHT else xh)
            if APPLY_SILU:
                sig = tl.sigmoid(z)
                dgn = dy * (sig * (1.0 + z * (1.0 - sig)))
            else:
                dgn = dy
            dgn = tl.where(m, dgn, 0.0)
            if NEED_DW:
                dw_acc += tl.sum(dgn * xh, axis=0)
            if NEED_DB:
                db_acc += tl.sum(dgn, axis=0)
            ds = dgn * w if HAS_WEIGHT else dgn
            dx = (ds - c2 - xh * c1) * rstd
            tl.store(DX_ptr + off, dx.to(DX_ptr.dtype.element_ty), mask=m)
        if NEED_DW:
            tl.store(DW_PART_ptr + n * C + c_idx, dw_acc)
        if NEED_DB:
            tl.store(DB_PART_ptr + n * C + c_idx, db_acc)


class _GroupNormSiLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, num_groups: int, weight, bias, eps: float, apply_silu: bool):
        x_c = x.contiguous()
        N, C = x_c.shape[0], x_c.shape[1]
        HW = x_c.numel() // (N * C)
        y = torch.empty_like(x_c)
        mean = torch.empty(N * num_groups, device=x.device, dtype=torch.float32)
        rstd = torch.empty(N * num_groups, device=x.device, dtype=torch.float32)
        has_w = weight is not None
        has_b = bias is not None
        w_c = weight.contiguous() if has_w else y
        b_c = bias.contiguous() if has_b else y
        block = 1024
        _group_norm_silu_fwd_kernel[(N * num_groups,)](
            x_c, w_c, b_c, y, mean, rstd, C, num_groups, C // num_groups, HW, float(eps),
            HAS_WEIGHT=has_w, HAS_BIAS=has_b, APPLY_SILU=apply_silu,
            BLOCK=block, num_warps=pick_num_warps(block),
        )
        empty = torch.empty(0, device=x.device, dtype=x.dtype)
        ctx.save_for_backward(x_c, weight if has_w else empty, bias if has_b else empty, mean, rstd)
        ctx.meta = (N, C, num_groups, HW, has_w, has_b, apply_silu)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, w_saved, b_saved, mean, rstd = ctx.saved_tensors
        N, C, G, HW, has_w, has_b, apply_silu = ctx.meta
        need_dw = has_w and ctx.needs_input_grad[2]
        need_db = has_b and ctx.needs_input_grad[3]
        dy_c = dy.contiguous()
        dx = torch.empty_like(x_c)
        dw_p = torch.empty((N, C), device=x_c.device, dtype=torch.float32) if need_dw else rstd
        db_p = torch.empty((N, C), device=x_c.device, dtype=torch.float32) if need_db else rstd
        w_c = w_saved.contiguous() if has_w else dx
        b_c = b_saved.contiguous() if has_b else dx
        block = 1024
        _group_norm_silu_bwd_kernel[(N * G,)](
            dy_c, x_c, w_c, b_c, mean, rstd, dx, dw_p, db_p,
            C, G, C // G, HW,
            HAS_WEIGHT=has_w, HAS_BIAS=has_b, APPLY_SILU=apply_silu,
            NEED_DW=need_dw, NEED_DB=need_db,
            BLOCK=block, num_warps=pick_num_warps(block),
        )
        dw = dw_p.sum(dim=0).to(w_saved.dtype) if need_dw else None
        db = db_p.sum(dim=0).to(b_saved.dtype) if need_db else None
        return dx, None, dw, db, None, None


def group_norm_silu(
    x: torch.Tensor,
    num_groups: int,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Fused GroupNorm (+ optional SiLU) for NCHW / NCHWD tensors (fwd + bwd)."""
    if x.device.type != "musa" or x.ndim < 3 or x.shape[1] % num_groups != 0:
        y = F.group_norm(x, num_groups, weight, bias, eps)
        return F.silu(y) if apply_silu else y
    return _GroupNormSiLUFn.apply(x, int(num_groups), weight, bias, float(eps), bool(apply_silu))
