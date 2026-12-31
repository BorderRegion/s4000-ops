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


# ---------------------------------------------------------------------------
# Exact SELU & CELU (fixes confirmed torch_musa/muDNN forward formula bugs!)
#   - muDNN SELU omits SCALE=1.050700987... on x > 0 (returns 4.0 instead of 4.20280)
#   - muDNN CELU omits division by alpha inside exp(x / alpha) when alpha != 1.0
# ---------------------------------------------------------------------------

_SELU_ALPHA = 1.6732632423543772848170429916717
_SELU_SCALE = 1.0507009873554804934193349852946


@triton.jit
def _selu_fwd_kernel(X_ptr, Y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    y = tl.where(x > 0.0, scale * x, scale * alpha * (tl.exp(tl.minimum(x, 0.0)) - 1.0))
    tl.store(Y_ptr + offs, y.to(Y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _selu_bwd_kernel(DY_ptr, X_ptr, DX_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    dy = tl.load(DY_ptr + offs, mask=m, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    grad = tl.where(x > 0.0, scale, scale * alpha * tl.exp(tl.minimum(x, 0.0)))
    tl.store(DX_ptr + offs, (dy * grad).to(DX_ptr.dtype.element_ty), mask=m)


class _SeLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        block = 2048
        _selu_fwd_kernel[(triton.cdiv(n, block),)](xc, out, n, BLOCK=block, num_warps=pick_num_warps(block))
        ctx.save_for_backward(xc)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (xc,) = ctx.saved_tensors
        dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        n = xc.numel()
        block = 2048
        _selu_bwd_kernel[(triton.cdiv(n, block),)](dyc, xc, dx, n, BLOCK=block, num_warps=pick_num_warps(block))
        return dx


def selu(x: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    """Exact SELU activation (fixes torch_musa/muDNN missing scale bug on x > 0)."""
    if x.device.type != "musa" or x.numel() == 0:
        return F.selu(x, inplace=inplace)
    if x.dtype == torch.float64:
        from .compat import fp64_selu

        out = fp64_selu(x)
        if inplace:
            x.copy_(out)
            return x
        return out
    if inplace and not x.requires_grad and x.is_contiguous():
        n = x.numel()
        block = 2048
        _selu_fwd_kernel[(triton.cdiv(n, block),)](x, x, n, BLOCK=block, num_warps=pick_num_warps(block))
        return x
    out = _SeLUFn.apply(x)
    if inplace:
        x.copy_(out)
        return x
    return out


@triton.jit
def _celu_fwd_kernel(X_ptr, Y_ptr, n_elements, alpha, inv_alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
    y = tl.where(x > 0.0, x, alpha * (tl.exp(tl.minimum(x * inv_alpha, 0.0)) - 1.0))
    tl.store(Y_ptr + offs, y.to(Y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _celu_bwd_kernel(DY_ptr, X_ptr, DX_ptr, n_elements, inv_alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    dy = tl.load(DY_ptr + offs, mask=m, other=0.0).to(tl.float32)
    x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
    grad = tl.where(x > 0.0, 1.0, tl.exp(tl.minimum(x * inv_alpha, 0.0)))
    tl.store(DX_ptr + offs, (dy * grad).to(DX_ptr.dtype.element_ty), mask=m)


class _CeLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        n = xc.numel()
        block = 2048
        inv_alpha = 1.0 / alpha
        _celu_fwd_kernel[(triton.cdiv(n, block),)](
            xc, out, n, float(alpha), float(inv_alpha), BLOCK=block, num_warps=pick_num_warps(block)
        )
        ctx.save_for_backward(xc)
        ctx.inv_alpha = float(inv_alpha)
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (xc,) = ctx.saved_tensors
        dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        n = xc.numel()
        block = 2048
        _celu_bwd_kernel[(triton.cdiv(n, block),)](
            dyc, xc, dx, n, ctx.inv_alpha, BLOCK=block, num_warps=pick_num_warps(block)
        )
        return dx, None


def celu(x: torch.Tensor, alpha: float = 1.0, inplace: bool = False) -> torch.Tensor:
    """Exact CELU activation (fixes torch_musa/muDNN missing 1/alpha scaling inside exp)."""
    alpha_f = float(alpha)
    if x.device.type != "musa" or x.numel() == 0:
        return F.celu(x, alpha=alpha_f, inplace=inplace)
    if x.dtype == torch.float64:
        from .compat import fp64_celu

        out = fp64_celu(x, alpha_f)
        if inplace:
            x.copy_(out)
            return x
        return out
    if inplace and not x.requires_grad and x.is_contiguous():
        n = x.numel()
        block = 2048
        _celu_fwd_kernel[(triton.cdiv(n, block),)](
            x, x, n, alpha_f, 1.0 / alpha_f, BLOCK=block, num_warps=pick_num_warps(block)
        )
        return x
    out = _CeLUFn.apply(x, alpha_f)
    if inplace:
        x.copy_(out)
        return x
    return out
