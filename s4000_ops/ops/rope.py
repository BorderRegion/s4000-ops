"""Fused 1D / 2D / 3D RoPE and QK-Norm + RoPE kernels for MTT S4000 (Triton, fwd + bwd)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from ..utils import pick_num_warps


@triton.jit
def _rope_fwd_bwd_kernel(
    X_ptr,
    COS_ptr,
    SIN_ptr,
    Y_ptr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    B,
    S,
    H,
    HALF_D,
    COS_BATCHED: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0)
    b = bs // S
    s = bs % S
    c_off = (b * stride_cb + s * stride_cs) if COS_BATCHED else (s * stride_cs)
    d = tl.arange(0, BLOCK_HALF)
    dm = d < HALF_D
    cos = tl.load(COS_ptr + c_off + d, mask=dm, other=1.0).to(tl.float32)
    sin = tl.load(SIN_ptr + c_off + d, mask=dm, other=0.0).to(tl.float32)
    if BACKWARD:
        sin = -sin

    x_base = X_ptr + b * stride_xb + s * stride_xs
    y_base = Y_ptr + b * stride_xb + s * stride_xs
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        mask = hm[:, None] & dm[None, :]
        if INTERLEAVED:
            off0 = h[:, None] * stride_xh + (2 * d)[None, :]
            off1 = off0 + 1
        else:
            off0 = h[:, None] * stride_xh + d[None, :]
            off1 = off0 + HALF_D
        x0 = tl.load(x_base + off0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + off1, mask=mask, other=0.0).to(tl.float32)
        y0 = x0 * cos[None, :] - x1 * sin[None, :]
        y1 = x0 * sin[None, :] + x1 * cos[None, :]
        tl.store(y_base + off0, y0.to(Y_ptr.dtype.element_ty), mask=mask)
        tl.store(y_base + off1, y1.to(Y_ptr.dtype.element_ty), mask=mask)


def _normalize_cos_sin(cos: torch.Tensor, sin: torch.Tensor, B: int, S: int, D: int):
    half_d = D // 2
    if cos.shape[-1] == D:
        cos = cos[..., :half_d]
        sin = sin[..., :half_d]
    elif cos.shape[-1] != half_d:
        raise ValueError(f"Expected cos/sin last dim {half_d} or {D}, got {cos.shape[-1]}")
    if cos.ndim == 2:
        # [S, half_d]
        return cos.contiguous(), sin.contiguous(), False
    if cos.ndim == 3:
        # [B, S, half_d]
        return cos.contiguous(), sin.contiguous(), (cos.shape[0] == B and B > 1)
    if cos.ndim == 4:
        # [B, 1, S, half_d] or [1, 1, S, half_d]
        c = cos.squeeze(1).contiguous()
        s = sin.squeeze(1).contiguous()
        return c, s, (c.shape[0] == B and B > 1)
    raise ValueError(f"Unsupported cos/sin shape {tuple(cos.shape)}")


@triton.jit
def _rope_bhsd_kernel(
    X_ptr,
    COS_ptr,
    SIN_ptr,
    Y_ptr,
    stride_xb,
    stride_xh,
    stride_xs,
    stride_cb,
    stride_cs,
    H,
    S,
    HALF_D,
    COS_BATCHED: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bh = tl.program_id(0)
    sb = tl.program_id(1)
    b = bh // H
    h = bh % H
    s = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    sm = s < S
    d = tl.arange(0, BLOCK_HALF)
    dm = d < HALF_D
    mask = sm[:, None] & dm[None, :]

    c_base = (b * stride_cb) if COS_BATCHED else 0
    c_offs = c_base + s[:, None] * stride_cs + d[None, :]
    cos = tl.load(COS_ptr + c_offs, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(SIN_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)
    if BACKWARD:
        sin = -sin

    x_base = X_ptr + b * stride_xb + h * stride_xh
    y_base = Y_ptr + b * stride_xb + h * stride_xh
    if INTERLEAVED:
        off0 = s[:, None] * stride_xs + (2 * d)[None, :]
        off1 = off0 + 1
    else:
        off0 = s[:, None] * stride_xs + d[None, :]
        off1 = off0 + HALF_D
    x0 = tl.load(x_base + off0, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + off1, mask=mask, other=0.0).to(tl.float32)
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    tl.store(y_base + off0, y0.to(Y_ptr.dtype.element_ty), mask=mask)
    tl.store(y_base + off1, y1.to(Y_ptr.dtype.element_ty), mask=mask)


class _RoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool, bshd: bool):
        # Input x is either [B, S, H, D] (bshd=True) or [B, H, S, D] (bshd=False).
        if bshd:
            B, S, H, D = x.shape
            xc = x.contiguous()
            sxb, sxs, sxh = xc.stride(0), xc.stride(1), xc.stride(2)
        else:
            B, H, S, D = x.shape
            xc = x.contiguous()
            sxb, sxh, sxs = xc.stride(0), xc.stride(1), xc.stride(2)
        c, s, batched = _normalize_cos_sin(cos, sin, B, S, D)
        out = torch.empty_like(xc)
        half_d = D // 2
        block_half = max(32, triton.next_power_of_2(half_d))
        if not bshd:
            block_s = 32 if block_half <= 64 else 16
            nw = 4 if block_s * block_half >= 1024 else 2
            _rope_bhsd_kernel[(B * H, triton.cdiv(S, block_s))](
                xc, c, s, out,
                sxb, sxh, sxs,
                c.stride(0) if batched else 0,
                c.stride(-2),
                H, S, half_d,
                COS_BATCHED=batched, INTERLEAVED=interleaved, BACKWARD=False,
                BLOCK_S=block_s, BLOCK_HALF=block_half,
                num_warps=nw,
            )
        else:
            block_h = 8 if block_half <= 64 else 4
            _rope_fwd_bwd_kernel[(B * S,)](
                xc, c, s, out,
                sxb, sxs, sxh,
                c.stride(0) if batched else 0,
                c.stride(-2),
                B, S, H, half_d,
                COS_BATCHED=batched, INTERLEAVED=interleaved, BACKWARD=False,
                BLOCK_H=block_h, BLOCK_HALF=block_half,
                num_warps=pick_num_warps(block_h * block_half),
            )
        ctx.save_for_backward(c, s)
        ctx.meta = (B, S, H, D, sxb, sxs, sxh, batched, interleaved, bshd)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        c, s = ctx.saved_tensors
        B, S, H, D, sxb, sxs, sxh, batched, interleaved, bshd = ctx.meta
        dy_c = dy.contiguous()
        dx = torch.empty_like(dy_c)
        half_d = D // 2
        block_half = max(32, triton.next_power_of_2(half_d))
        if not bshd:
            block_s = 32 if block_half <= 64 else 16
            nw = 4 if block_s * block_half >= 1024 else 2
            _rope_bhsd_kernel[(B * H, triton.cdiv(S, block_s))](
                dy_c, c, s, dx,
                sxb, sxh, sxs,
                c.stride(0) if batched else 0,
                c.stride(-2),
                H, S, half_d,
                COS_BATCHED=batched, INTERLEAVED=interleaved, BACKWARD=True,
                BLOCK_S=block_s, BLOCK_HALF=block_half,
                num_warps=nw,
            )
        else:
            block_h = 8 if block_half <= 64 else 4
            _rope_fwd_bwd_kernel[(B * S,)](
                dy_c, c, s, dx,
                sxb, sxs, sxh,
                c.stride(0) if batched else 0,
                c.stride(-2),
                B, S, H, half_d,
                COS_BATCHED=batched, INTERLEAVED=interleaved, BACKWARD=True,
                BLOCK_H=block_h, BLOCK_HALF=block_half,
                num_warps=pick_num_warps(block_h * block_half),
            )
        return dx, None, None, None, None


def _rope_eager(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool, bshd: bool):
    if bshd:
        B, S, H, D = x.shape
        c, s, batched = _normalize_cos_sin(cos, sin, B, S, D)
        c = c.unsqueeze(2) if batched else c.view(1, S, 1, D // 2)
        s = s.unsqueeze(2) if batched else s.view(1, S, 1, D // 2)
    else:
        B, H, S, D = x.shape
        c, s, batched = _normalize_cos_sin(cos, sin, B, S, D)
        c = c.unsqueeze(1) if batched else c.view(1, 1, S, D // 2)
        s = s.unsqueeze(1) if batched else s.view(1, 1, S, D // 2)
    xf = x.float()
    cf, sf = c.float(), s.float()
    if interleaved:
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        y0 = x0 * cf - x1 * sf
        y1 = x0 * sf + x1 * cf
        return torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)
    x0, x1 = xf[..., : D // 2], xf[..., D // 2 :]
    return torch.cat((x0 * cf - x1 * sf, x0 * sf + x1 * cf), dim=-1).to(x.dtype)


def _rope_launch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, interleaved: bool, bshd: bool):
    if bshd:
        B, S, H, D = x.shape
        xc = x.contiguous()
        sxb, sxs, sxh = xc.stride(0), xc.stride(1), xc.stride(2)
    else:
        B, H, S, D = x.shape
        xc = x.contiguous()
        sxb, sxh, sxs = xc.stride(0), xc.stride(1), xc.stride(2)
    c, s, batched = _normalize_cos_sin(cos, sin, B, S, D)
    out = torch.empty_like(xc)
    half_d = D // 2
    block_half = max(32, triton.next_power_of_2(half_d))
    if not bshd:
        block_s = 32 if block_half <= 64 else 16
        nw = 4 if block_s * block_half >= 1024 else 2
        _rope_bhsd_kernel[(B * H, triton.cdiv(S, block_s))](
            xc, c, s, out,
            sxb, sxh, sxs,
            c.stride(0) if batched else 0,
            c.stride(-2),
            H, S, half_d,
            COS_BATCHED=batched, INTERLEAVED=interleaved, BACKWARD=False,
            BLOCK_S=block_s, BLOCK_HALF=block_half,
            num_warps=nw,
        )
    else:
        block_h = 8 if block_half <= 64 else 4
        _rope_fwd_bwd_kernel[(B * S,)](
            xc, c, s, out,
            sxb, sxs, sxh,
            c.stride(0) if batched else 0,
            c.stride(-2),
            B, S, H, half_d,
            COS_BATCHED=batched, INTERLEAVED=interleaved, BACKWARD=False,
            BLOCK_H=block_h, BLOCK_HALF=block_half,
            num_warps=pick_num_warps(block_h * block_half),
        )
    return out


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    layout: str = "bhsd",
) -> torch.Tensor:
    """Apply rotary embedding to [B, H, S, D] ('bhsd') or [B, S, H, D] ('bshd')."""
    bshd = layout == "bshd"
    if x.device.type != "musa" or x.numel() == 0 or x.shape[-1] > 512 or (x.shape[-1] % 2 != 0):
        return _rope_eager(x, cos, sin, interleaved, bshd)
    if not x.requires_grad:
        return _rope_launch(x, cos, sin, interleaved, bshd)
    return _RoPEFn.apply(x, cos, sin, interleaved, bshd)


def build_rope_cache_nd(
    grid_shape: Tuple[int, ...],
    axes_dims: Tuple[int, ...],
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build unified 1D / 2D / 3D RoPE cos/sin tables of shape [prod(grid_shape), sum(axes_dims)//2]."""
    assert len(grid_shape) == len(axes_dims)
    coords = torch.meshgrid(
        *[torch.arange(n, device=device, dtype=torch.float32) for n in grid_shape],
        indexing="ij",
    )
    freqs_list = []
    for pos, dim in zip(coords, axes_dims):
        assert dim % 2 == 0
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
        f = pos.reshape(-1, 1) * inv_freq.unsqueeze(0)
        freqs_list.append(f)
    angles = torch.cat(freqs_list, dim=-1)
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def rope_1d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    layout: str = "bhsd",
) -> Tuple[torch.Tensor, torch.Tensor]:
    return apply_rope(q, cos, sin, interleaved, layout), apply_rope(k, cos, sin, interleaved, layout)


def rope_2d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = True,
    layout: str = "bhsd",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """2D RoPE for DiT/Flux image tokens using prebuilt 2D cos/sin [H*W, D//2]."""
    return apply_rope(q, cos, sin, interleaved, layout), apply_rope(k, cos, sin, interleaved, layout)


def rope_3d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = True,
    layout: str = "bhsd",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """3D RoPE for video/multimodal DiT tokens using prebuilt 3D cos/sin [T*H*W, D//2]."""
    return apply_rope(q, cos, sin, interleaved, layout), apply_rope(k, cos, sin, interleaved, layout)


# ---------------------------------------------------------------------------
# Fused QK RMSNorm + RoPE (forward kernel; autograd-safe fallback when training)
# ---------------------------------------------------------------------------

@triton.jit
def _qk_norm_rope_fwd_kernel(
    X_ptr,
    W_ptr,
    COS_ptr,
    SIN_ptr,
    Y_ptr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    S,
    H,
    D,
    HALF_D,
    eps,
    COS_BATCHED: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0)
    b = bs // S
    s = bs % S
    c_off = (b * stride_cb + s * stride_cs) if COS_BATCHED else (s * stride_cs)
    d = tl.arange(0, BLOCK_HALF)
    dm = d < HALF_D
    cos = tl.load(COS_ptr + c_off + d, mask=dm, other=1.0).to(tl.float32)
    sin = tl.load(SIN_ptr + c_off + d, mask=dm, other=0.0).to(tl.float32)

    if INTERLEAVED:
        o0 = 2 * d
        o1 = o0 + 1
    else:
        o0 = d
        o1 = d + HALF_D
    w0 = tl.load(W_ptr + o0, mask=dm, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + o1, mask=dm, other=0.0).to(tl.float32)

    x_base = X_ptr + b * stride_xb + s * stride_xs
    y_base = Y_ptr + b * stride_xb + s * stride_xs
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        mask = hm[:, None] & dm[None, :]
        off0 = h[:, None] * stride_xh + o0[None, :]
        off1 = h[:, None] * stride_xh + o1[None, :]
        x0 = tl.load(x_base + off0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + off1, mask=mask, other=0.0).to(tl.float32)
        var = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / D
        rstd = tl.rsqrt(var + eps)
        n0 = x0 * rstd[:, None] * w0[None, :]
        n1 = x1 * rstd[:, None] * w1[None, :]
        y0 = n0 * cos[None, :] - n1 * sin[None, :]
        y1 = n0 * sin[None, :] + n1 * cos[None, :]
        tl.store(y_base + off0, y0.to(Y_ptr.dtype.element_ty), mask=mask)
        tl.store(y_base + off1, y1.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _qk_norm_rope_bwd_kernel(
    DY_ptr,
    X_ptr,
    W_ptr,
    COS_ptr,
    SIN_ptr,
    DX_ptr,
    DW_PART_ptr,
    stride_xb,
    stride_xs,
    stride_xh,
    stride_cb,
    stride_cs,
    S,
    H,
    D,
    HALF_D,
    eps,
    COS_BATCHED: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0)
    b = bs // S
    s = bs % S
    c_off = (b * stride_cb + s * stride_cs) if COS_BATCHED else (s * stride_cs)
    d = tl.arange(0, BLOCK_HALF)
    dm = d < HALF_D
    cos = tl.load(COS_ptr + c_off + d, mask=dm, other=1.0).to(tl.float32)
    sin = tl.load(SIN_ptr + c_off + d, mask=dm, other=0.0).to(tl.float32)

    if INTERLEAVED:
        o0 = 2 * d
        o1 = o0 + 1
    else:
        o0 = d
        o1 = d + HALF_D
    w0 = tl.load(W_ptr + o0, mask=dm, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + o1, mask=dm, other=0.0).to(tl.float32)
    dw0_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)
    dw1_acc = tl.zeros((BLOCK_HALF,), dtype=tl.float32)

    x_base = X_ptr + b * stride_xb + s * stride_xs
    dy_base = DY_ptr + b * stride_xb + s * stride_xs
    dx_base = DX_ptr + b * stride_xb + s * stride_xs
    for h0 in range(0, H, BLOCK_H):
        h = h0 + tl.arange(0, BLOCK_H)
        hm = h < H
        mask = hm[:, None] & dm[None, :]
        off0 = h[:, None] * stride_xh + o0[None, :]
        off1 = h[:, None] * stride_xh + o1[None, :]
        x0 = tl.load(x_base + off0, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(x_base + off1, mask=mask, other=0.0).to(tl.float32)
        dy0 = tl.load(dy_base + off0, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dy_base + off1, mask=mask, other=0.0).to(tl.float32)
        # Inverse RoPE rotation on grad output
        dn0 = dy0 * cos[None, :] + dy1 * sin[None, :]
        dn1 = -dy0 * sin[None, :] + dy1 * cos[None, :]
        # Recompute RMSNorm rstd and x_hat
        var = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / D
        rstd = tl.rsqrt(var + eps)
        xh0 = x0 * rstd[:, None]
        xh1 = x1 * rstd[:, None]
        if NEED_DW:
            dw0_acc += tl.sum(dn0 * xh0, axis=0)
            dw1_acc += tl.sum(dn1 * xh1, axis=0)
        dw_dn0 = dn0 * w0[None, :]
        dw_dn1 = dn1 * w1[None, :]
        c1 = (tl.sum(dw_dn0 * xh0, axis=1) + tl.sum(dw_dn1 * xh1, axis=1)) / D
        dx0 = (dw_dn0 - xh0 * c1[:, None]) * rstd[:, None]
        dx1 = (dw_dn1 - xh1 * c1[:, None]) * rstd[:, None]
        tl.store(dx_base + off0, dx0.to(DX_ptr.dtype.element_ty), mask=mask)
        tl.store(dx_base + off1, dx1.to(DX_ptr.dtype.element_ty), mask=mask)
    if NEED_DW:
        tl.store(DW_PART_ptr + bs * D + o0, dw0_acc, mask=dm)
        tl.store(DW_PART_ptr + bs * D + o1, dw1_acc, mask=dm)


@triton.jit
def _qk_norm_rope_bhsd_fwd_kernel(
    X_ptr,
    W_ptr,
    COS_ptr,
    SIN_ptr,
    Y_ptr,
    stride_xb,
    stride_xh,
    stride_xs,
    stride_cb,
    stride_cs,
    H,
    S,
    D,
    HALF_D,
    eps,
    COS_BATCHED: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bh = tl.program_id(0)
    sb = tl.program_id(1)
    b = bh // H
    h = bh % H
    s = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    sm = s < S
    d = tl.arange(0, BLOCK_HALF)
    dm = d < HALF_D
    mask = sm[:, None] & dm[None, :]

    c_base = (b * stride_cb) if COS_BATCHED else 0
    c_offs = c_base + s[:, None] * stride_cs + d[None, :]
    cos = tl.load(COS_ptr + c_offs, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(SIN_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)

    if INTERLEAVED:
        o0 = 2 * d
        o1 = o0 + 1
    else:
        o0 = d
        o1 = d + HALF_D
    w0 = tl.load(W_ptr + o0, mask=dm, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + o1, mask=dm, other=0.0).to(tl.float32)

    x_base = X_ptr + b * stride_xb + h * stride_xh
    y_base = Y_ptr + b * stride_xb + h * stride_xh
    off0 = s[:, None] * stride_xs + o0[None, :]
    off1 = s[:, None] * stride_xs + o1[None, :]
    x0 = tl.load(x_base + off0, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + off1, mask=mask, other=0.0).to(tl.float32)
    var = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / D
    rstd = tl.rsqrt(var + eps)
    n0 = x0 * rstd[:, None] * w0[None, :]
    n1 = x1 * rstd[:, None] * w1[None, :]
    y0 = n0 * cos - n1 * sin
    y1 = n0 * sin + n1 * cos
    tl.store(y_base + off0, y0.to(Y_ptr.dtype.element_ty), mask=mask)
    tl.store(y_base + off1, y1.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _qk_norm_rope_bhsd_bwd_kernel(
    DY_ptr,
    X_ptr,
    W_ptr,
    COS_ptr,
    SIN_ptr,
    DX_ptr,
    DW_PART_ptr,
    stride_xb,
    stride_xh,
    stride_xs,
    stride_cb,
    stride_cs,
    H,
    S,
    NUM_SB,
    D,
    HALF_D,
    eps,
    COS_BATCHED: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    NEED_DW: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bh = tl.program_id(0)
    sb = tl.program_id(1)
    b = bh // H
    h = bh % H
    s = sb * BLOCK_S + tl.arange(0, BLOCK_S)
    sm = s < S
    d = tl.arange(0, BLOCK_HALF)
    dm = d < HALF_D
    mask = sm[:, None] & dm[None, :]

    c_base = (b * stride_cb) if COS_BATCHED else 0
    c_offs = c_base + s[:, None] * stride_cs + d[None, :]
    cos = tl.load(COS_ptr + c_offs, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(SIN_ptr + c_offs, mask=mask, other=0.0).to(tl.float32)

    if INTERLEAVED:
        o0 = 2 * d
        o1 = o0 + 1
    else:
        o0 = d
        o1 = d + HALF_D
    w0 = tl.load(W_ptr + o0, mask=dm, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + o1, mask=dm, other=0.0).to(tl.float32)

    x_base = X_ptr + b * stride_xb + h * stride_xh
    dy_base = DY_ptr + b * stride_xb + h * stride_xh
    dx_base = DX_ptr + b * stride_xb + h * stride_xh
    off0 = s[:, None] * stride_xs + o0[None, :]
    off1 = s[:, None] * stride_xs + o1[None, :]
    x0 = tl.load(x_base + off0, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + off1, mask=mask, other=0.0).to(tl.float32)
    dy0 = tl.load(dy_base + off0, mask=mask, other=0.0).to(tl.float32)
    dy1 = tl.load(dy_base + off1, mask=mask, other=0.0).to(tl.float32)

    dn0 = dy0 * cos + dy1 * sin
    dn1 = -dy0 * sin + dy1 * cos
    var = (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)) / D
    rstd = tl.rsqrt(var + eps)
    xh0 = x0 * rstd[:, None]
    xh1 = x1 * rstd[:, None]
    if NEED_DW:
        pid_flat = bh * NUM_SB + sb
        dw0_acc = tl.sum(tl.where(mask, dn0 * xh0, 0.0), axis=0)
        dw1_acc = tl.sum(tl.where(mask, dn1 * xh1, 0.0), axis=0)
        tl.store(DW_PART_ptr + pid_flat * D + o0, dw0_acc, mask=dm)
        tl.store(DW_PART_ptr + pid_flat * D + o1, dw1_acc, mask=dm)
    dw_dn0 = dn0 * w0[None, :]
    dw_dn1 = dn1 * w1[None, :]
    c1 = (tl.sum(dw_dn0 * xh0, axis=1) + tl.sum(dw_dn1 * xh1, axis=1)) / D
    dx0 = (dw_dn0 - xh0 * c1[:, None]) * rstd[:, None]
    dx1 = (dw_dn1 - xh1 * c1[:, None]) * rstd[:, None]
    tl.store(dx_base + off0, dx0.to(DX_ptr.dtype.element_ty), mask=mask)
    tl.store(dx_base + off1, dx1.to(DX_ptr.dtype.element_ty), mask=mask)


class _QKNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float, interleaved: bool, bshd: bool):
        if bshd:
            B, S, H, D = x.shape
            xc = x.contiguous()
            sxb, sxs, sxh = xc.stride(0), xc.stride(1), xc.stride(2)
        else:
            B, H, S, D = x.shape
            xc = x.contiguous()
            sxb, sxh, sxs = xc.stride(0), xc.stride(1), xc.stride(2)
        c, s, batched = _normalize_cos_sin(cos, sin, B, S, D)
        w_c = w.contiguous()
        out = torch.empty_like(xc)
        half_d = D // 2
        block_half = max(32, triton.next_power_of_2(half_d))
        if not bshd:
            block_s = 32 if block_half <= 64 else 16
            nw = 4 if block_s * block_half >= 1024 else 2
            _qk_norm_rope_bhsd_fwd_kernel[(B * H, triton.cdiv(S, block_s))](
                xc, w_c, c, s, out,
                sxb, sxh, sxs,
                c.stride(0) if batched else 0, c.stride(-2),
                H, S, D, half_d, float(eps),
                COS_BATCHED=batched, INTERLEAVED=interleaved,
                BLOCK_S=block_s, BLOCK_HALF=block_half,
                num_warps=nw,
            )
            block_h = block_s
        else:
            block_h = 8 if block_half <= 64 else 4
            _qk_norm_rope_fwd_kernel[(B * S,)](
                xc, w_c, c, s, out,
                sxb, sxs, sxh,
                c.stride(0) if batched else 0, c.stride(-2),
                S, H, D, half_d, float(eps),
                COS_BATCHED=batched, INTERLEAVED=interleaved,
                BLOCK_H=block_h, BLOCK_HALF=block_half,
                num_warps=pick_num_warps(block_h * block_half),
            )
        ctx.save_for_backward(xc, w_c, c, s)
        ctx.meta = (B, S, H, D, half_d, sxb, sxs, sxh, batched, interleaved, bshd, eps, block_h, block_half)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        xc, w_c, c, s = ctx.saved_tensors
        B, S, H, D, half_d, sxb, sxs, sxh, batched, interleaved, bshd, eps, block_h, block_half = ctx.meta
        dy_c = dy.contiguous()
        dx = torch.empty_like(xc)
        need_dw = ctx.needs_input_grad[1]
        if not bshd:
            block_s = block_h
            num_sb = triton.cdiv(S, block_s)
            nw = 4 if block_s * block_half >= 1024 else 2
            dw_p = torch.empty((B * H * num_sb, D), device=xc.device, dtype=torch.float32) if need_dw else s
            _qk_norm_rope_bhsd_bwd_kernel[(B * H, num_sb)](
                dy_c, xc, w_c, c, s, dx, dw_p,
                sxb, sxh, sxs,
                c.stride(0) if batched else 0, c.stride(-2),
                H, S, num_sb, D, half_d, float(eps),
                COS_BATCHED=batched, INTERLEAVED=interleaved, NEED_DW=need_dw,
                BLOCK_S=block_s, BLOCK_HALF=block_half,
                num_warps=nw,
            )
        else:
            dw_p = torch.empty((B * S, D), device=xc.device, dtype=torch.float32) if need_dw else s
            _qk_norm_rope_bwd_kernel[(B * S,)](
                dy_c, xc, w_c, c, s, dx, dw_p,
                sxb, sxs, sxh,
                c.stride(0) if batched else 0, c.stride(-2),
                S, H, D, half_d, float(eps),
                COS_BATCHED=batched, INTERLEAVED=interleaved, NEED_DW=need_dw,
                BLOCK_H=block_h, BLOCK_HALF=block_half,
                num_warps=pick_num_warps(block_h * block_half),
            )
        dw = dw_p.sum(dim=0).to(w_c.dtype) if need_dw else None
        return dx, dw, None, None, None, None, None


def _qk_norm_rope_single(
    x: torch.Tensor, w: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, eps: float, interleaved: bool, layout: str
) -> torch.Tensor:
    from .norm import rms_norm

    bshd = layout == "bshd"
    if x.device.type != "musa" or x.shape[-1] > 512 or (x.shape[-1] % 2 != 0):
        return apply_rope(rms_norm(x, w, eps), cos, sin, interleaved=interleaved, layout=layout)
    if not x.requires_grad and not w.requires_grad:
        if bshd:
            B, S, H, D = x.shape
            xc = x.contiguous()
            sxb, sxs, sxh = xc.stride(0), xc.stride(1), xc.stride(2)
        else:
            B, H, S, D = x.shape
            xc = x.contiguous()
            sxb, sxh, sxs = xc.stride(0), xc.stride(1), xc.stride(2)
        c, s, batched = _normalize_cos_sin(cos, sin, B, S, D)
        w_c = w.contiguous()
        out = torch.empty_like(xc)
        half_d = D // 2
        block_half = max(32, triton.next_power_of_2(half_d))
        if not bshd:
            block_s = 32 if block_half <= 64 else 16
            nw = 4 if block_s * block_half >= 1024 else 2
            _qk_norm_rope_bhsd_fwd_kernel[(B * H, triton.cdiv(S, block_s))](
                xc, w_c, c, s, out,
                sxb, sxh, sxs,
                c.stride(0) if batched else 0, c.stride(-2),
                H, S, D, half_d, float(eps),
                COS_BATCHED=batched, INTERLEAVED=interleaved,
                BLOCK_S=block_s, BLOCK_HALF=block_half,
                num_warps=nw,
            )
        else:
            block_h = 8 if block_half <= 64 else 4
            _qk_norm_rope_fwd_kernel[(B * S,)](
                xc, w_c, c, s, out,
                sxb, sxs, sxh,
                c.stride(0) if batched else 0, c.stride(-2),
                S, H, D, half_d, float(eps),
                COS_BATCHED=batched, INTERLEAVED=interleaved,
                BLOCK_H=block_h, BLOCK_HALF=block_half,
                num_warps=pick_num_warps(block_h * block_half),
            )
        return out
    return _QKNormRoPEFn.apply(x, w, cos, sin, float(eps), interleaved, bshd)


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float = 1e-6,
    interleaved: bool = False,
    layout: str = "bhsd",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused QK RMSNorm + RoPE (single kernel per tensor during inference; autograd-safe during training)."""
    return (
        _qk_norm_rope_single(q, q_weight, cos, sin, eps, interleaved, layout),
        _qk_norm_rope_single(k, k_weight, cos, sin, eps, interleaved, layout),
    )
