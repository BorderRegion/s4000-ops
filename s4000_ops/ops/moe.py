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


def moe_topk_softmax(
    logits: torch.Tensor,
    top_k: int,
    norm_topk_prob: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused MoE router: softmax over experts -> top-k weights & indices -> optional renorm."""
    orig_shape = logits.shape
    E = orig_shape[-1]
    if (
        logits.device.type != "musa"
        or logits.requires_grad
        or E > 512
        or top_k > 8
        or top_k > E
    ):
        probs = torch.softmax(logits.float(), dim=-1)
        w, idx = torch.topk(probs, top_k, dim=-1)
        if norm_topk_prob:
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return w.to(logits.dtype), idx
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


def grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Fast Grouped GEMM for MoE (mat_a [T, K], mat_b [E, K, N], offs [E]).

    Supports both forward and autograd backward cleanly without the torch_musa stride bug,
    and dispatches to native mublas mm calls which outperform F.grouped_mm on MTT S4000.
    """
    if offs is None:
        # Batched 3D x 3D fallback
        out = torch.bmm(mat_a, mat_b)
        if bias is not None:
            out = out + bias
        return out.to(out_dtype) if out_dtype is not None else out
    assert mat_a.ndim == 2 and mat_b.ndim == 3, "Expected mat_a [T, K], mat_b [E, K, N]"
    out = _GroupedMMFn.apply(mat_a, mat_b, offs)
    if bias is not None:
        offs_cpu = offs.to(dtype=torch.int64, device="cpu").tolist()
        prev = 0
        for e, cur in enumerate(offs_cpu):
            if cur > prev:
                out[prev:cur].add_(bias[e])
            prev = cur
    if out_dtype is not None and out.dtype != out_dtype:
        out = out.to(out_dtype)
    return out
