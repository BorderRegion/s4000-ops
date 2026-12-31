"""Memory-efficient fused LoRA linear operator (autograd-aware recompute backward)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


class _FusedLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scale: float,
        bias: Optional[torch.Tensor],
    ):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        # Compute base projection + scaled LoRA update without storing intermediate h = x @ A^T.
        base = F.linear(x2d, weight, bias)
        h = F.linear(x2d, lora_a)
        base.addmm_(h, lora_b.t(), alpha=float(scale), beta=1.0)
        ctx.save_for_backward(x2d, weight, lora_a, lora_b)
        ctx.scale = float(scale)
        ctx.orig_shape = orig_shape
        ctx.has_bias = bias is not None
        return base.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2d, weight, lora_a, lora_b = ctx.saved_tensors
        scale = ctx.scale
        go = grad_out.reshape(-1, weight.shape[0])
        dx = dw = da = db = dbias = None
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_da = ctx.needs_input_grad[2]
        need_db = ctx.needs_input_grad[3]
        need_dbias = ctx.has_bias and ctx.needs_input_grad[5]

        if need_dx:
            dx = torch.mm(go, weight)
            dx.addmm_(torch.mm(go, lora_b), lora_a, alpha=scale, beta=1.0)
            dx = dx.view(ctx.orig_shape)
        if need_dw:
            dw = torch.mm(go.t(), x2d)
        if need_da:
            # dA = scale * (go @ B)^T @ x
            da = torch.mm(torch.mm(go, lora_b).t(), x2d).mul_(scale)
        if need_db:
            # Recompute h = x @ A^T to avoid retaining [M, r] across checkpointed/deep graphs.
            h = F.linear(x2d, lora_a)
            db = torch.mm(go.t(), h).mul_(scale)
        if need_dbias:
            dbias = go.sum(dim=0)
        return dx, dw, da, db, None, dbias


def fused_lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale: float = 1.0,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused y = x @ W^T + bias + scale * (x @ A^T) @ B^T (saves memory by not retaining x@A^T)."""
    return _FusedLoRALinearFn.apply(x, weight, lora_a, lora_b, float(scale), bias)
