"""Fused Triton & MUSA C++ AdamW optimizer for MTT S4000 (single-launch multi-tensor!)."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional

import torch
import triton
import triton.language as tl

from ..utils import pick_num_warps


@triton.jit
def _adamw_kernel(
    P_ptr,
    G_ptr,
    M_ptr,
    V_ptr,
    MASTER_ptr,
    n_elements,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    inv_bc1,
    inv_bc2_sqrt,
    HAS_MASTER: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    if HAS_MASTER:
        p = tl.load(MASTER_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        p = tl.load(P_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if MAXIMIZE:
        g = -g
    m = tl.load(M_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(V_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    if weight_decay != 0.0:
        p = p * (1.0 - lr * weight_decay)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g
    denom = tl.sqrt(v) * inv_bc2_sqrt + eps
    p = p - lr * (m * inv_bc1) / denom

    if HAS_MASTER:
        tl.store(MASTER_ptr + offs, p, mask=mask)
    tl.store(P_ptr + offs, p.to(P_ptr.dtype.element_ty), mask=mask)
    tl.store(M_ptr + offs, m.to(M_ptr.dtype.element_ty), mask=mask)
    tl.store(V_ptr + offs, v.to(V_ptr.dtype.element_ty), mask=mask)


def fused_adamw_update(
    param: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: int,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    master_param: Optional[torch.Tensor] = None,
    maximize: bool = False,
):
    """Single-tensor fused AdamW step (FP32 internal math, optional FP32 master weight)."""
    n = param.numel()
    if n == 0:
        return
    bc1 = 1.0 - beta1**step
    bc2 = 1.0 - beta2**step
    inv_bc1 = 1.0 / bc1
    inv_bc2_sqrt = 1.0 / math.sqrt(bc2)
    has_master = master_param is not None
    if (
        not has_master
        and not maximize
        and param.device.type == "musa"
        and param.dtype == grad.dtype == exp_avg.dtype == exp_avg_sq.dtype
        and param.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        from .._ext import get_native_ext

        ext = get_native_ext()
        if ext is not None and hasattr(ext, "adamw_step"):
            ext.adamw_step(
                param, grad, exp_avg, exp_avg_sq,
                float(lr), float(beta1), float(beta2), float(eps), float(weight_decay),
                float(inv_bc1), float(inv_bc2_sqrt),
            )
            return
    block = 2048
    _adamw_kernel[(triton.cdiv(n, block),)](
        param, grad, exp_avg, exp_avg_sq, master_param if has_master else param,
        n, float(lr), float(beta1), float(beta2), float(eps), float(weight_decay),
        float(inv_bc1), float(inv_bc2_sqrt),
        HAS_MASTER=has_master, MAXIMIZE=maximize, BLOCK=block, num_warps=pick_num_warps(block),
    )


class S4000FusedAdamW(torch.optim.Optimizer):
    """Drop-in fused AdamW optimizer tuned for MTT S4000 HBM bandwidth.

    Supports single-launch multi-tensor updates (via native MUSA C++ extension),
    optional FP32 master weights, amsgrad=True, and maximize=True.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        maximize: bool = False,
        master_weights: bool = False,
    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            amsgrad=amsgrad, maximize=maximize, master_weights=master_weights,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        from .._ext import get_native_ext

        ext = get_native_ext()
        has_mt = ext is not None and hasattr(ext, "adamw_multi_tensor")

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            amsgrad = bool(group.get("amsgrad", False))
            maximize = bool(group.get("maximize", False))
            use_master = bool(group.get("master_weights", False))

            # Collect eligible tensors for single-launch multi-tensor native path (grouped by dtype & step)
            mt_buckets: dict[tuple[torch.dtype, int], List[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("S4000FusedAdamW does not support sparse gradients")
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    st_dtype = torch.float32 if (use_master and p.dtype != torch.float32) else p.dtype
                    state["exp_avg"] = torch.zeros_like(p, dtype=st_dtype)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=st_dtype)
                    if amsgrad:
                        state["max_exp_avg_sq"] = torch.zeros_like(p, dtype=st_dtype)
                    if use_master and p.dtype != torch.float32:
                        state["master_param"] = p.float().clone()
                state["step"] += 1
                step_i = int(state["step"])

                if (
                    has_mt
                    and not amsgrad
                    and not use_master
                    and p.device.type == "musa"
                    and p.is_contiguous()
                    and g.is_contiguous()
                    and p.dtype == g.dtype == state["exp_avg"].dtype == state["exp_avg_sq"].dtype
                    and p.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and p.numel() > 0
                ):
                    key = (p.dtype, step_i)
                    mt_buckets.setdefault(key, []).append((p, g, state["exp_avg"], state["exp_avg_sq"]))
                elif not amsgrad and p.device.type == "musa" and p.is_contiguous() and g.is_contiguous():
                    fused_adamw_update(
                        p, g, state["exp_avg"], state["exp_avg_sq"],
                        step_i, lr=lr, beta1=beta1, beta2=beta2,
                        eps=eps, weight_decay=wd,
                        master_param=state.get("master_param"),
                        maximize=maximize,
                    )
                else:
                    # Exact FP32 reference fallback (handles amsgrad, non-contiguous, CPU, mixed dtypes)
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    mp = state.get("master_param", p).float()
                    gf = (-g.float()) if maximize else g.float()
                    if wd != 0.0:
                        mp.mul_(1.0 - lr * wd)
                    m.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_i
                    bc2 = 1.0 - beta2**step_i
                    if amsgrad:
                        mv = state["max_exp_avg_sq"]
                        torch.maximum(mv, v, out=mv)
                        denom = (mv.float().sqrt() / math.sqrt(bc2)).add_(eps)
                    else:
                        denom = (v.float().sqrt() / math.sqrt(bc2)).add_(eps)
                    mp.addcdiv_(m.float(), denom, value=-lr / bc1)
                    if "master_param" in state:
                        state["master_param"].copy_(mp)
                    p.copy_(mp.to(p.dtype))

            # Launch multi-tensor kernel in batches of up to 16 tensors (1 launch per batch!)
            for (_, step_i), items in mt_buckets.items():
                bc1 = 1.0 - beta1**step_i
                bc2 = 1.0 - beta2**step_i
                inv_bc1 = 1.0 / bc1
                inv_bc2_sqrt = 1.0 / math.sqrt(bc2)
                ps = [it[0] for it in items]
                gs = [it[1] for it in items]
                ms = [it[2] for it in items]
                vs = [it[3] for it in items]
                ext.adamw_multi_tensor(
                    ps, gs, ms, vs,
                    float(lr), float(beta1), float(beta2), float(eps), float(wd),
                    float(inv_bc1), float(inv_bc2_sqrt), bool(maximize),
                )
        return loss
