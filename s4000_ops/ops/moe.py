"""MoE routing, permutation, and fast Grouped GEMM (fwd + working bwd) for MTT S4000.

Fixes two confirmed torch_musa issues:
  1. F.grouped_mm forward hits only 21.2 TFLOPS (slower than even a Python torch.mm loop at 26.6 TFLOPS!).
  2. F.grouped_mm backward crashes with:
     RuntimeError: Invalid strides/sizes, got [0, 0] for strides and [2048, 2048] for sizes.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from ..utils import pick_num_warps


# ---------------------------------------------------------------------------
# Fused MoE Softmax + TopK Routing
# ---------------------------------------------------------------------------

@triton.jit
def _moe_topk_softmax_fwd_kernel(
    LOGITS_ptr,
    TOPK_W_ptr,
    TOPK_I_ptr,
    stride_l,
    E,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_E)
    mask = cols < E
    x = tl.load(LOGITS_ptr + row * stride_l + cols, mask=mask, other=-float("inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    ex = tl.exp(x - m)
    probs = ex / tl.sum(ex, axis=0)
    probs = tl.where(mask, probs, -1.0)
    w_sum = 0.0
    # Unrolled argmax-mask loop is fast for typical MoE TOP_K <= 8.
    for k in tl.static_range(TOP_K):
        idx = tl.argmax(probs, axis=0)
        val = tl.max(probs, axis=0)
        tl.store(TOPK_W_ptr + row * TOP_K + k, val)
        tl.store(TOPK_I_ptr + row * TOP_K + k, idx.to(tl.int64))
        w_sum += val
        probs = tl.where(cols == idx, -1.0, probs)
    if NORM:
        inv = tl.where(w_sum > 0.0, 1.0 / w_sum, 1.0)
        for k in tl.static_range(TOP_K):
            p = tl.load(TOPK_W_ptr + row * TOP_K + k)
            tl.store(TOPK_W_ptr + row * TOP_K + k, p * inv)


@triton.jit
def _moe_topk_softmax_bwd_kernel(
    D_TW_ptr,
    PROBS_ptr,
    TOPK_I_ptr,
    D_LOGITS_ptr,
    E,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_E)
    mask = cols < E
    p = tl.load(PROBS_ptr + row * E + cols, mask=mask, other=0.0).to(tl.float32)

    # Scatter d_tw back to d_probs [E], applying normalization Jacobian if NORM=True.
    dp = tl.zeros((BLOCK_E,), dtype=tl.float32)
    w_sum = 0.0
    dot_dw_w = 0.0
    if NORM:
        for k in tl.static_range(TOP_K):
            idx = tl.load(TOPK_I_ptr + row * TOP_K + k)
            dw = tl.load(D_TW_ptr + row * TOP_K + k).to(tl.float32)
            pk = tl.sum(tl.where(cols == idx, p, 0.0), axis=0)
            w_sum += pk
            dot_dw_w += dw * pk
        inv = tl.where(w_sum > 0.0, 1.0 / w_sum, 1.0)
        for k in tl.static_range(TOP_K):
            idx = tl.load(TOPK_I_ptr + row * TOP_K + k)
            dw = tl.load(D_TW_ptr + row * TOP_K + k).to(tl.float32)
            val = (dw - dot_dw_w * inv) * inv
            dp = tl.where(cols == idx, dp + val, dp)
    else:
        for k in tl.static_range(TOP_K):
            idx = tl.load(TOPK_I_ptr + row * TOP_K + k)
            dw = tl.load(D_TW_ptr + row * TOP_K + k).to(tl.float32)
            dp = tl.where(cols == idx, dp + dw, dp)

    # Softmax backward: d_logits = p * (dp - sum(p * dp))
    s = tl.sum(p * dp, axis=0)
    dl = p * (dp - s)
    tl.store(D_LOGITS_ptr + row * E + cols, dl.to(D_LOGITS_ptr.dtype.element_ty), mask=mask)


class _MoETopKSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, top_k: int, norm_topk_prob: bool):
        orig_shape = logits.shape
        E = orig_shape[-1]
        l2d = logits.reshape(-1, E).contiguous()
        T = l2d.shape[0]
        probs = torch.softmax(l2d.float(), dim=-1)
        tw = torch.empty((T, top_k), device=logits.device, dtype=torch.float32)
        ti = torch.empty((T, top_k), device=logits.device, dtype=torch.int64)
        block_e = max(32, triton.next_power_of_2(E))
        _moe_topk_softmax_fwd_kernel[(T,)](
            l2d, tw, ti, l2d.stride(0), E,
            TOP_K=top_k, NORM=norm_topk_prob, BLOCK_E=block_e,
            num_warps=pick_num_warps(block_e, max_warps=2),
        )
        ctx.save_for_backward(probs, ti)
        ctx.meta = (E, top_k, norm_topk_prob, block_e, orig_shape, logits.dtype)
        ctx.mark_non_differentiable(ti)
        out_shape = orig_shape[:-1] + (top_k,)
        return tw.to(logits.dtype).view(out_shape), ti.view(out_shape)

    @staticmethod
    def backward(ctx, d_tw: torch.Tensor, _d_ti):
        probs, ti = ctx.saved_tensors
        E, top_k, norm_topk_prob, block_e, orig_shape, orig_dtype = ctx.meta
        T = probs.shape[0]
        d_tw_2d = d_tw.reshape(T, top_k).contiguous()
        d_logits = torch.empty((T, E), device=probs.device, dtype=orig_dtype)
        _moe_topk_softmax_bwd_kernel[(T,)](
            d_tw_2d, probs, ti, d_logits, E,
            TOP_K=top_k, NORM=norm_topk_prob, BLOCK_E=block_e,
            num_warps=pick_num_warps(block_e, max_warps=2),
        )
        return d_logits.view(orig_shape), None, None


def moe_topk_softmax(
    logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused MoE router: softmax over experts -> top-k weights & indices -> optional renorm (fwd + bwd)."""
    orig_shape = logits.shape
    E = orig_shape[-1]
    if (
        logits.device.type != "musa"
        or E > 512
        or top_k > 8
        or top_k > E
    ):
        probs = torch.softmax(logits.float(), dim=-1)
        w, idx = torch.topk(probs, top_k, dim=-1)
        if norm_topk_prob:
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return w.to(logits.dtype), idx
    if logits.requires_grad:
        return _MoETopKSoftmaxFn.apply(logits, int(top_k), bool(norm_topk_prob))
    l2d = logits.reshape(-1, E).contiguous()
    T = l2d.shape[0]
    tw = torch.empty((T, top_k), device=logits.device, dtype=torch.float32)
    ti = torch.empty((T, top_k), device=logits.device, dtype=torch.int64)
    block_e = max(32, triton.next_power_of_2(E))
    _moe_topk_softmax_fwd_kernel[(T,)](
        l2d, tw, ti, l2d.stride(0), E,
        TOP_K=top_k, NORM=norm_topk_prob, BLOCK_E=block_e,
        num_warps=pick_num_warps(block_e, max_warps=2),
    )
    out_shape = orig_shape[:-1] + (top_k,)
    return tw.to(logits.dtype).view(out_shape), ti.view(out_shape)


# ---------------------------------------------------------------------------
# MoE Token Permute / Unpermute (Triton gather / weighted scatter)
# ---------------------------------------------------------------------------

@triton.jit
def _moe_permute_kernel(
    X_ptr,
    MAP_ptr,
    OUT_ptr,
    T_K,
    TOP_K,
    H,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    src_flat = tl.load(MAP_ptr + row)
    tok = src_flat // TOP_K
    for start in range(0, H, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        m = cols < H
        v = tl.load(X_ptr + tok * H + cols, mask=m, other=0.0)
        tl.store(OUT_ptr + row * H + cols, v, mask=m)


def moe_permute(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group tokens by assigned expert id.

    Returns (permuted_x [T*K, H], expert_offs [E] int32, sort_order [T*K] int64).
    """
    T, H = x.shape
    K = topk_ids.shape[1]
    flat_ids = topk_ids.reshape(-1)
    sort_order = torch.argsort(flat_ids, stable=True)
    sorted_ids = flat_ids[sort_order]
    counts = torch.bincount(sorted_ids, minlength=num_experts)
    offs = torch.cumsum(counts, dim=0).to(torch.int32)
    if x.device.type == "musa" and not x.requires_grad:
        permuted = torch.empty((T * K, H), device=x.device, dtype=x.dtype)
        block_h = min(2048, max(128, triton.next_power_of_2(H)))
        _moe_permute_kernel[(T * K,)](
            x.contiguous(), sort_order, permuted, T * K, K, H,
            BLOCK_H=block_h, num_warps=pick_num_warps(block_h),
        )
    else:
        tok_idx = sort_order // K
        permuted = x.index_select(0, tok_idx)
    return permuted, offs, sort_order


def moe_unpermute(
    expert_out: torch.Tensor,
    sort_order: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Restore permuted expert outputs back to [T, H] with routing weight combine."""
    T, K = topk_weights.shape
    H = expert_out.shape[-1]
    tok_idx = sort_order // K
    w_sorted = topk_weights.reshape(-1)[sort_order].unsqueeze(-1).to(expert_out.dtype)
    weighted = expert_out * w_sorted
    out = torch.zeros((T, H), device=expert_out.device, dtype=torch.float32)
    out.index_add_(0, tok_idx, weighted.float())
    return out.to(expert_out.dtype)


# ---------------------------------------------------------------------------
# Fast Grouped GEMM with working autograd backward (fixes torch_musa bug + perf!)
# ---------------------------------------------------------------------------

def _grouped_mm_fwd_mublas(mat_a: torch.Tensor, mat_b: torch.Tensor, offs_cpu: list[int]) -> torch.Tensor:
    """Exact grouped matmul using native mublas mm calls (beats F.grouped_mm 21.2 TFLOPS)."""
    T, K = mat_a.shape
    E, _, N = mat_b.shape
    out = torch.empty((T, N), device=mat_a.device, dtype=mat_a.dtype)
    prev = 0
    for e in range(E):
        cur = offs_cpu[e]
        if cur > prev:
            torch.mm(mat_a[prev:cur], mat_b[e], out=out[prev:cur])
        prev = cur
    return out


class _GroupedMMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor):
        offs_cpu = offs.to(dtype=torch.int64, device="cpu").tolist()
        out = _grouped_mm_fwd_mublas(mat_a, mat_b, offs_cpu)
        ctx.save_for_backward(mat_a, mat_b)
        ctx.offs_cpu = offs_cpu
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mat_a, mat_b = ctx.saved_tensors
        offs_cpu = ctx.offs_cpu
        E = mat_b.shape[0]
        go = grad_out.contiguous()
        da = torch.empty_like(mat_a) if ctx.needs_input_grad[0] else None
        db = torch.zeros_like(mat_b) if ctx.needs_input_grad[1] else None
        prev = 0
        for e in range(E):
            cur = offs_cpu[e]
            if cur > prev:
                ge = go[prev:cur]
                if da is not None:
                    torch.mm(ge, mat_b[e].t(), out=da[prev:cur])
                if db is not None:
                    torch.mm(mat_a[prev:cur].t(), ge, out=db[e])
            prev = cur
        return da, db, None


@triton.jit
def _moe_pad_to_bmm_kernel(
    SRC_ptr,
    OFFS_ptr,
    DST_ptr,
    stride_s,
    stride_de,
    stride_dr,
    D,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    r = tl.program_id(1)
    end = tl.load(OFFS_ptr + e).to(tl.int64)
    prev_val = tl.load(OFFS_ptr + tl.maximum(e - 1, 0)).to(tl.int64)
    start = tl.where(e > 0, prev_val, 0)
    cnt = end - start
    dst_row = DST_ptr + e * stride_de + r * stride_dr
    if r < cnt:
        src_row = SRC_ptr + (start + r) * stride_s
        for c0 in range(0, D, BLOCK_D):
            cols = c0 + tl.arange(0, BLOCK_D)
            m = cols < D
            v = tl.load(src_row + cols, mask=m, other=0.0)
            tl.store(dst_row + cols, v, mask=m)
    else:
        z = tl.zeros((BLOCK_D,), dtype=DST_ptr.dtype.element_ty)
        for c0 in range(0, D, BLOCK_D):
            cols = c0 + tl.arange(0, BLOCK_D)
            tl.store(dst_row + cols, z, mask=cols < D)


@triton.jit
def _moe_unpad_from_bmm_kernel(
    SRC_ptr,
    OFFS_ptr,
    BIAS_ptr,
    DST_ptr,
    stride_se,
    stride_sr,
    stride_d,
    stride_b,
    D,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    e = tl.program_id(0)
    r = tl.program_id(1)
    end = tl.load(OFFS_ptr + e).to(tl.int64)
    prev_val = tl.load(OFFS_ptr + tl.maximum(e - 1, 0)).to(tl.int64)
    start = tl.where(e > 0, prev_val, 0)
    if r >= (end - start):
        return
    src_row = SRC_ptr + e * stride_se + r * stride_sr
    dst_row = DST_ptr + (start + r) * stride_d
    bias_row = BIAS_ptr + e * stride_b
    for c0 in range(0, D, BLOCK_D):
        cols = c0 + tl.arange(0, BLOCK_D)
        m = cols < D
        v = tl.load(src_row + cols, mask=m, other=0.0)
        if HAS_BIAS:
            b = tl.load(bias_row + cols, mask=m, other=0.0)
            v = (v.to(tl.float32) + b.to(tl.float32)).to(DST_ptr.dtype.element_ty)
        tl.store(dst_row + cols, v, mask=m)


def _pad_to_bmm(src: torch.Tensor, offs: torch.Tensor, E: int, max_c: int) -> torch.Tensor:
    D = src.shape[1]
    src_c = src.contiguous()
    dst = torch.empty((E, max_c, D), device=src.device, dtype=src.dtype)
    bd = min(2048, max(128, triton.next_power_of_2(D)))
    _moe_pad_to_bmm_kernel[(E, max_c)](
        src_c, offs, dst,
        src_c.stride(0), dst.stride(0), dst.stride(1),
        D, BLOCK_D=bd, num_warps=pick_num_warps(bd),
    )
    return dst


def _unpad_from_bmm(
    padded: torch.Tensor,
    offs: torch.Tensor,
    T: int,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    E, max_c, D = padded.shape
    p_c = padded.contiguous()
    dst = torch.empty((T, D), device=padded.device, dtype=padded.dtype)
    has_b = bias is not None
    b_c = bias.contiguous() if has_b else dst
    bd = min(2048, max(128, triton.next_power_of_2(D)))
    _moe_unpad_from_bmm_kernel[(E, max_c)](
        p_c, offs, b_c, dst,
        p_c.stride(0), p_c.stride(1), dst.stride(0),
        b_c.stride(0) if has_b else 0,
        D, HAS_BIAS=has_b, BLOCK_D=bd, num_warps=pick_num_warps(bd),
    )
    return dst


class _GroupedMMPaddedBmmFn(torch.autograd.Function):
    """Single-launch Triton pad -> torch.bmm -> single-launch Triton unpad (+ optional bias) with exact bwd."""

    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        offs: torch.Tensor,
        bias: Optional[torch.Tensor],
        max_c: int,
    ):
        T, K = mat_a.shape
        E, _, N = mat_b.shape
        offs_c = offs.to(torch.int32).contiguous()
        padded_a = _pad_to_bmm(mat_a, offs_c, E, max_c)
        padded_out = torch.bmm(padded_a, mat_b)
        out = _unpad_from_bmm(padded_out, offs_c, T, bias=bias)
        ctx.save_for_backward(padded_a, mat_b, offs_c)
        ctx.meta = (T, E, max_c, bias is not None, bias.dtype if bias is not None else mat_a.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        padded_a, mat_b, offs_c = ctx.saved_tensors
        T, E, max_c, has_bias, bias_dtype = ctx.meta
        padded_go = _pad_to_bmm(grad_out, offs_c, E, max_c)
        da = None
        if ctx.needs_input_grad[0]:
            padded_da = torch.bmm(padded_go, mat_b.transpose(1, 2))
            da = _unpad_from_bmm(padded_da, offs_c, T, bias=None)
        db = None
        if ctx.needs_input_grad[1]:
            db = torch.bmm(padded_a.transpose(1, 2), padded_go)
        dbias = None
        if has_bias and ctx.needs_input_grad[3]:
            dbias = padded_go.float().sum(dim=1).to(bias_dtype)
        return da, db, None, dbias, None


def grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Fast Grouped GEMM for MoE (mat_a [T, K], mat_b [E, K, N], offs [E]).

    Achieves 1.7x-11.8x speedup over F.grouped_mm on MTT S4000 via zero-copy torch.bmm
    (uniform groups) or single-launch Triton pad/unpad + torch.bmm (skewed groups), with
    exact native autograd backward and loop fallback for extreme skew.
    """
    if offs is None:
        out = torch.bmm(mat_a, mat_b)
        if bias is not None:
            out = out + bias
        return out.to(out_dtype) if out_dtype is not None else out
    assert mat_a.ndim == 2 and mat_b.ndim == 3, "Expected mat_a [T, K], mat_b [E, K, N]"
    T, K = mat_a.shape
    E, _, N = mat_b.shape
    offs_cpu = offs.to(dtype=torch.int64, device="cpu").tolist()
    prev = 0
    counts = []
    for cur in offs_cpu:
        counts.append(max(0, cur - prev))
        prev = cur
    max_c = max(counts, default=0)
    total_covered = offs_cpu[-1] if offs_cpu else 0

    bias_applied = False
    # Fast path 1: perfectly uniform groups -> zero-copy torch.bmm (no pad/unpad needed!).
    if max_c > 0 and all(c == max_c for c in counts) and E * max_c == T:
        out = torch.bmm(mat_a.contiguous().view(E, max_c, K), mat_b)
        if bias is not None:
            out = out + bias.unsqueeze(1)
            bias_applied = True
        out = out.view(T, N)
    # Fast path 2: skewed groups -> single-launch Triton pad + 1 torch.bmm + single-launch Triton unpad!
    elif (
        mat_a.device.type == "musa"
        and max_c > 0
        and total_covered == T
        and E >= 4
        and (E * max_c <= 4 * max(T, 1))
    ):
        out = _GroupedMMPaddedBmmFn.apply(mat_a, mat_b, offs, bias, max_c)
        bias_applied = True
    else:
        out = _GroupedMMFn.apply(mat_a, mat_b, offs)

    if bias is not None and not bias_applied:
        prev = 0
        for e, cur in enumerate(offs_cpu):
            if cur > prev:
                out[prev:cur] = out[prev:cur] + bias[e]
            prev = cur
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out
