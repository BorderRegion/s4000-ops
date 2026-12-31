#!/usr/bin/env python3
"""Minimal one-click PyTorch patch example for MTT S4000 (mp_22)."""

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

import s4000_ops


def main() -> None:
    device = torch.device("musa:0")
    applied = s4000_ops.patch(enable_tf32=False, strict_fp32_conv=False)
    print("Applied patches:", applied)

    # 1. FP16 cross_entropy with label_smoothing no longer overflows to +inf
    logits = torch.randn(64, 32000, device=device, dtype=torch.float16)
    targets = torch.randint(0, 32000, (64,), device=device)
    loss = F.cross_entropy(logits, targets, label_smoothing=0.1)
    print(f"FP16 CE (label_smoothing=0.1): {loss.item():.4f} (finite={torch.isfinite(loss).item()})")

    # 2. MLA attention (qk_head_dim != v_head_dim) works directly via F.scaled_dot_product_attention
    q = torch.randn(1, 8, 256, 192, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, 8, 256, 192, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 256, 128, device=device, dtype=torch.bfloat16)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print("MLA SDPA output shape:", tuple(out.shape))

    # 3. torch.optim.AdamW(fused=True) dispatches to multi-tensor MUSA C++ S4000FusedAdamW
    p = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    p.grad = torch.randn_like(p) * 0.01
    opt = torch.optim.AdamW([p], lr=1e-3, fused=True)
    opt.step()
    print("Fused AdamW step succeeded.")

    s4000_ops.unpatch()


if __name__ == "__main__":
    main()
