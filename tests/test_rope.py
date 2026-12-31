"""1D/2D/3D RoPE and fused QK-Norm+RoPE forward + backward tests."""

from __future__ import annotations

import pytest
import torch

import s4000_ops
from conftest import DEVICE, check_close


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
def test_rope_1d_2d_3d_and_qk_norm_rope(interleaved, layout):
    torch.manual_seed(5)
    B, H, S, D = 2, 8, 64, 128
    cos, sin = s4000_ops.build_rope_cache_nd((8, 8), (64, 64), device="cpu")
    xc = torch.randn(B, H, S, D) if layout == "bhsd" else torch.randn(B, S, H, D)
    go = torch.randn_like(xc) * 0.1

    x0 = xc.clone().requires_grad_(True)
    y0 = s4000_ops.apply_rope(x0, cos, sin, interleaved=interleaved, layout=layout)
    y0.backward(go)
    xm = xc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.apply_rope(
        xm, cos.to(DEVICE, torch.bfloat16), sin.to(DEVICE, torch.bfloat16),
        interleaved=interleaved, layout=layout,
    )
    ym.backward(go.to(DEVICE, torch.bfloat16))
    check_close(ym, y0, torch.bfloat16, tag=f"rope_{interleaved}_{layout}_y")
    check_close(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag=f"rope_{interleaved}_{layout}_dx")

    c3, s3 = s4000_ops.build_rope_cache_nd((2, 4, 8), (32, 48, 48), device="cpu")
    wq, wk = torch.randn(D), torch.randn(D)
    qr = s4000_ops.apply_rope(s4000_ops.rms_norm(xc, wq, 1e-6), c3, s3, interleaved=interleaved, layout=layout)
    kr = s4000_ops.apply_rope(s4000_ops.rms_norm(xc, wk, 1e-6), c3, s3, interleaved=interleaved, layout=layout)
    qm, km = s4000_ops.qk_norm_rope(
        xc.to(DEVICE, torch.bfloat16), xc.to(DEVICE, torch.bfloat16),
        wq.to(DEVICE, torch.bfloat16), wk.to(DEVICE, torch.bfloat16),
        c3.to(DEVICE), s3.to(DEVICE), eps=1e-6, interleaved=interleaved, layout=layout,
    )
    check_close(qm, qr, torch.bfloat16, tag="qk_norm_rope_q")
    check_close(km, kr, torch.bfloat16, tag="qk_norm_rope_k")


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
def test_qk_norm_rope_bwd(interleaved, layout):
    torch.manual_seed(21)
    B, H, S, D = 2, 8, 32, 128
    cos, sin = s4000_ops.build_rope_cache_nd((S,), (D,), device="cpu")
    xc = torch.randn(B, H, S, D) if layout == "bhsd" else torch.randn(B, S, H, D)
    wc = torch.randn(D)
    go = torch.randn_like(xc) * 0.1

    x0, w0 = xc.clone().requires_grad_(True), wc.clone().requires_grad_(True)
    n0 = x0 * torch.rsqrt(x0.pow(2).mean(-1, keepdim=True) + 1e-6) * w0
    y0 = s4000_ops.apply_rope(n0, cos, sin, interleaved=interleaved, layout=layout)
    y0.backward(go)

    xm = xc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    wm = wc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    qm, _ = s4000_ops.qk_norm_rope(
        xm, xm.detach().clone(), wm, wm.detach().clone(),
        cos.to(DEVICE), sin.to(DEVICE), eps=1e-6, interleaved=interleaved, layout=layout,
    )
    qm.backward(go.to(DEVICE, torch.bfloat16))
    check_close(qm, y0, torch.bfloat16, tag="qk_norm_rope_bwd_y")
    check_close(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag="qk_norm_rope_bwd_dx")
    check_close(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag="qk_norm_rope_bwd_dw")


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("D", [64, 72, 192])
def test_rope_bhsd_nonpow2_and_batched_cos(interleaved, D):
    torch.manual_seed(29)
    B, H, S = 2, 6, 53
    cos = torch.randn(B, S, D // 2)
    sin = torch.randn(B, S, D // 2)
    xc = torch.randn(B, H, S, D)
    wc = torch.randn(D)
    go = torch.randn_like(xc) * 0.1

    x0 = xc.clone().requires_grad_(True)
    y0 = s4000_ops.ops.rope._rope_eager(x0, cos, sin, interleaved, False)
    y0.backward(go)
    xm = xc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.apply_rope(
        xm, cos.to(DEVICE, torch.bfloat16), sin.to(DEVICE, torch.bfloat16),
        interleaved=interleaved, layout="bhsd",
    )
    ym.backward(go.to(DEVICE, torch.bfloat16))
    check_close(ym, y0, torch.bfloat16, tag=f"rope_bhsd_d{D}_i{interleaved}_y")
    check_close(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag=f"rope_bhsd_d{D}_i{interleaved}_dx")

    x0, w0 = xc.clone().requires_grad_(True), wc.clone().requires_grad_(True)
    n0 = x0 * torch.rsqrt(x0.pow(2).mean(-1, keepdim=True) + 1e-6) * w0
    y0 = s4000_ops.ops.rope._rope_eager(n0, cos, sin, interleaved, False)
    y0.backward(go)
    xm = xc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    wm = wc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    qm, _ = s4000_ops.qk_norm_rope(
        xm, xm.detach().clone(), wm, wm.detach().clone(),
        cos.to(DEVICE), sin.to(DEVICE), eps=1e-6, interleaved=interleaved, layout="bhsd",
    )
    qm.backward(go.to(DEVICE, torch.bfloat16))
    check_close(qm, y0, torch.bfloat16, tag=f"qknr_bhsd_d{D}_i{interleaved}_y")
    check_close(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag=f"qknr_bhsd_d{D}_i{interleaved}_dx")
    check_close(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag=f"qknr_bhsd_d{D}_i{interleaved}_dw")
