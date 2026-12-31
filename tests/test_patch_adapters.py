"""Reversible patch()/unpatch(), strict FP32 conv2d, sdpa_kernel redirect, and adapter tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F

import s4000_ops
from conftest import DEVICE


def test_patch_and_unpatch_roundtrip():
    with s4000_ops.patched_context():
        assert s4000_ops.is_patched()
        # FP16 label_smoothing CE must not overflow to +inf
        lc = torch.randn(64, 32000, device=DEVICE, dtype=torch.float16)
        tc = torch.randint(0, 32000, (64,), device=DEVICE)
        loss = F.cross_entropy(lc, tc, label_smoothing=0.1)
        assert torch.isfinite(loss), f"patched fp16 CE returned {loss}"

        # MLA SDPA must not crash
        q = torch.randn(1, 4, 64, 192, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 64, 192, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(1, 4, 64, 128, device=DEVICE, dtype=torch.bfloat16)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert o.shape == (1, 4, 64, 128) and torch.isfinite(o).all()

        # AdamW(fused=True) must dispatch cleanly
        p = torch.randn(128, 128, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        p.grad = torch.randn_like(p) * 0.01
        torch.optim.AdamW([p], lr=1e-3, fused=True).step()

        # torch._int_mm must match exact reference
        ai = torch.randint(-32, 32, (64, 128), dtype=torch.int8, device=DEVICE)
        bi = torch.randint(-32, 32, (128, 64), dtype=torch.int8, device=DEVICE)
        assert torch.equal(
            torch._int_mm(ai, bi).cpu(),
            torch.mm(ai.float().cpu(), bi.float().cpu()).to(torch.int32),
        )
    assert not s4000_ops.is_patched()


def test_strict_fp32_conv2d_and_sdpa_kernel_redirect():
    torch.manual_seed(25)
    cx = torch.randn(2, 16, 32, 32)
    cw = torch.randn(32, 16, 3, 3) * 0.2
    cb = torch.randn(32) * 0.1
    ref = F.conv2d(cx, cw, cb, padding=1)

    orig_c = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        with s4000_ops.patched_context(strict_fp32_conv=True, patch_sdpa_kernel=True):
            out = F.conv2d(cx.to(DEVICE), cw.to(DEVICE), cb.to(DEVICE), padding=1)
            assert (out.cpu() - ref).abs().max().item() < 1e-4, "strict_fp32_conv failed to enforce IEEE FP32"

            q = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.bfloat16)
            k = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.bfloat16)
            v = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.bfloat16)
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            assert o.shape == (1, 4, 64, 64) and torch.isfinite(o).all()
    finally:
        torch.backends.cudnn.allow_tf32 = orig_c


def test_optional_ecosystem_adapters():
    assert isinstance(s4000_ops.patch_transformers(), dict)
    assert isinstance(s4000_ops.patch_diffusers(), dict)
