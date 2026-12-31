"""Fused gated MLP activations for LLM & DiT (Triton, fwd + bwd)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from ..utils import pick_num_warps

_INV_SQRT2 = 0.7071067811865475
_SQRT_2_OVER_PI = 0.7978845608028654
_GELU_TANH_C = 0.044715


@triton.jit
def _swiglu_fwd_kernel(G_ptr, U_ptr, O_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    g = tl.load(G_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + offs, mask=m, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g)) * u
    tl.store(O_ptr + offs, out.to(O_ptr.dtype.element_ty), mask=m)


@triton.jit
def _swiglu_bwd_kernel(DO_ptr, G_ptr, U_ptr, DG_ptr, DU_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    do = tl.load(DO_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + offs, mask=m, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    silu_g = g * s
    du = do * silu_g
    dg = do * u * (s * (1.0 + g * (1.0 - s)))
    tl.store(DG_ptr + offs, dg.to(DG_ptr.dtype.element_ty), mask=m)
    tl.store(DU_ptr + offs, du.to(DU_ptr.dtype.element_ty), mask=m)


class _SwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        block = 2048
        _swiglu_fwd_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block, num_warps=pick_num_warps(block))
        ctx.save_for_backward(g, u)
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        g, u = ctx.saved_tensors
        do_c = do.contiguous()
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        n = g.numel()
        block = 2048
        _swiglu_bwd_kernel[(triton.cdiv(n, block),)](
            do_c, g, u, dg, du, n, BLOCK=block, num_warps=pick_num_warps(block)
        )
        return dg, du


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU: silu(gate) * up (fwd + bwd)."""
    if gate.device.type != "musa" or gate.numel() == 0:
        return F.silu(gate) * up
    return _SwiGLUFn.apply(gate, up)


def swiglu_packed(x: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU on a packed tensor whose last dim is 2 * D (gate, up)."""
    g, u = x.chunk(2, dim=-1)
    return swiglu(g, u)


@triton.jit
def _erf_approx(x):
    # Abramowitz & Stegun 7.1.26 (max |err| < 1.5e-7, fully backend-agnostic in Triton).
    sign = tl.where(x < 0.0, -1.0, 1.0)
    ax = tl.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * tl.exp(-ax * ax))


@triton.jit
def _geglu_fwd_kernel(G_ptr, U_ptr, O_ptr, n_elements, USE_TANH: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    g = tl.load(G_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + offs, mask=m, other=0.0).to(tl.float32)
    if USE_TANH:
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        # tanh(x) = 2*sigmoid(2x) - 1 (numerically stable in Triton)
        t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
        gelu_g = 0.5 * g * (1.0 + t)
    else:
        gelu_g = 0.5 * g * (1.0 + _erf_approx(g * 0.7071067811865475))
    out = gelu_g * u
    tl.store(O_ptr + offs, out.to(O_ptr.dtype.element_ty), mask=m)


@triton.jit
def _geglu_bwd_kernel(
    DO_ptr, G_ptr, U_ptr, DG_ptr, DU_ptr, n_elements, USE_TANH: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    do = tl.load(DO_ptr + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + offs, mask=m, other=0.0).to(tl.float32)
    if USE_TANH:
        k = 0.7978845608028654
        c = 0.044715
        g2 = g * g
        inner = k * (g + c * g * g2)
        t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
        gelu_g = 0.5 * g * (1.0 + t)
        dgelu = 0.5 * (1.0 + t) + 0.5 * g * (1.0 - t * t) * k * (1.0 + 3.0 * c * g2)
    else:
        cdf = 0.5 * (1.0 + _erf_approx(g * 0.7071067811865475))
        pdf = 0.3989422804014327 * tl.exp(-0.5 * g * g)
        gelu_g = g * cdf
        dgelu = cdf + g * pdf
    du = do * gelu_g
    dg = do * u * dgelu
    tl.store(DG_ptr + offs, dg.to(DG_ptr.dtype.element_ty), mask=m)
    tl.store(DU_ptr + offs, du.to(DU_ptr.dtype.element_ty), mask=m)


class _GeGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, use_tanh: bool):
        g = gate.contiguous()
        u = up.contiguous()
        out = torch.empty_like(g)
        n = g.numel()
        block = 2048
        _geglu_fwd_kernel[(triton.cdiv(n, block),)](
            g, u, out, n, USE_TANH=use_tanh, BLOCK=block, num_warps=pick_num_warps(block)
        )
        ctx.save_for_backward(g, u)
        ctx.use_tanh = use_tanh
        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        g, u = ctx.saved_tensors
        do_c = do.contiguous()
        dg = torch.empty_like(g)
        du = torch.empty_like(u)
        n = g.numel()
        block = 2048
        _geglu_bwd_kernel[(triton.cdiv(n, block),)](
            do_c, g, u, dg, du, n, USE_TANH=ctx.use_tanh, BLOCK=block, num_warps=pick_num_warps(block)
        )
        return dg, du, None


def geglu(gate: torch.Tensor, up: torch.Tensor, approximate: str = "tanh") -> torch.Tensor:
    """Fused GeGLU: gelu(gate, approximate=...) * up (fwd + bwd)."""
    if gate.device.type != "musa" or gate.numel() == 0:
        return F.gelu(gate, approximate=approximate) * up
    use_tanh = approximate == "tanh"
    if not use_tanh:
        # Check if Triton mtgpu supports libdevice.erf safely; fallback handled in caller if needed.
        try:
            return _GeGLUFn.apply(gate, up, False)
        except Exception:
            return F.gelu(gate, approximate="none") * up
    return _GeGLUFn.apply(gate, up, True)


def geglu_packed(x: torch.Tensor, approximate: str = "tanh") -> torch.Tensor:
    g, u = x.chunk(2, dim=-1)
    return geglu(g, u, approximate=approximate)
