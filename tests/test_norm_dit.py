"""Norms, DiT modulation/conv2d, and SwiGLU/GeGLU forward + backward gradcheck tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import s4000_ops
from conftest import DEVICE, check_close


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("D", [127, 768, 1152, 4096, 5121])
def test_rms_norm_fwd_bwd(dt, D):
    torch.manual_seed(0)
    xc = torch.randn(4, 32, D)
    wc = torch.randn(D)
    gc = torch.randn(4, 32, D) * 0.1
    x0, w0 = xc.clone().requires_grad_(True), wc.clone().requires_grad_(True)
    y0 = x0 * torch.rsqrt(x0.pow(2).mean(-1, keepdim=True) + 1e-6) * w0
    y0.backward(gc)

    xm = xc.to(DEVICE, dt).detach().requires_grad_(True)
    wm = wc.to(DEVICE, dt).detach().requires_grad_(True)
    ym = s4000_ops.rms_norm(xm, wm, eps=1e-6)
    ym.backward(gc.to(DEVICE, dt))
    check_close(ym, y0, dt, tag=f"rms_fwd_d{D}")
    check_close(xm.grad, x0.grad, dt, is_bwd=True, tag=f"rms_dx_d{D}")
    check_close(wm.grad, w0.grad, dt, is_bwd=True, tag=f"rms_dw_d{D}")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
def test_add_rms_norm_fwd_bwd(dt):
    torch.manual_seed(1)
    B, S, D = 4, 32, 1152
    xc, rc, wc = torch.randn(B, S, D), torch.randn(B, S, D), torch.randn(D)
    gc, ghc = torch.randn(B, S, D) * 0.1, torch.randn(B, S, D) * 0.05
    x0, r0, w0 = xc.clone().requires_grad_(True), rc.clone().requires_grad_(True), wc.clone().requires_grad_(True)
    h0 = x0 + r0
    y0 = h0 * torch.rsqrt(h0.pow(2).mean(-1, keepdim=True) + 1e-6) * w0
    (y0 * gc + h0 * ghc).sum().backward()

    xm = xc.to(DEVICE, dt).detach().requires_grad_(True)
    rm = rc.to(DEVICE, dt).detach().requires_grad_(True)
    wm = wc.to(DEVICE, dt).detach().requires_grad_(True)
    ym, hm = s4000_ops.add_rms_norm(xm, rm, wm, eps=1e-6)
    torch.autograd.backward([ym, hm], [gc.to(DEVICE, dt), ghc.to(DEVICE, dt)])
    check_close(ym, y0, dt, tag="add_rms_y")
    check_close(hm, h0, dt, tag="add_rms_h")
    check_close(xm.grad, x0.grad, dt, is_bwd=True, tag="add_rms_dx")
    check_close(rm.grad, r0.grad, dt, is_bwd=True, tag="add_rms_dr")
    check_close(wm.grad, w0.grad, dt, is_bwd=True, tag="add_rms_dw")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("D", [768, 1152, 4096])
def test_layer_norm_and_adaln(dt, D):
    torch.manual_seed(2)
    B, S = 20, 16
    xc, wc, bc = torch.randn(B, S, D), torch.randn(D), torch.randn(D)
    gc = torch.randn(B, S, D) * 0.1
    x0, w0, b0 = xc.clone().requires_grad_(True), wc.clone().requires_grad_(True), bc.clone().requires_grad_(True)
    y0 = F.layer_norm(x0, (D,), w0, b0, 1e-5)
    y0.backward(gc)
    xm = xc.to(DEVICE, dt).detach().requires_grad_(True)
    wm = wc.to(DEVICE, dt).detach().requires_grad_(True)
    bm = bc.to(DEVICE, dt).detach().requires_grad_(True)
    ym = s4000_ops.layer_norm(xm, wm, bm, 1e-5)
    ym.backward(gc.to(DEVICE, dt))
    check_close(ym, y0, dt, tag=f"ln_y_{D}")
    check_close(xm.grad, x0.grad, dt, is_bwd=True, tag=f"ln_dx_{D}")
    check_close(wm.grad, w0.grad, dt, is_bwd=True, tag=f"ln_dw_{D}")
    check_close(bm.grad, b0.grad, dt, is_bwd=True, tag=f"ln_db_{D}")

    sc, sh = torch.randn(B, D) * 0.2, torch.randn(B, D) * 0.2
    x0, w0, b0 = xc.clone().requires_grad_(True), wc.clone().requires_grad_(True), bc.clone().requires_grad_(True)
    sc0, sh0 = sc.clone().requires_grad_(True), sh.clone().requires_grad_(True)
    ya0 = F.layer_norm(x0, (D,), w0, b0, 1e-5) * (1.0 + sc0.unsqueeze(1)) + sh0.unsqueeze(1)
    ya0.backward(gc)

    xm = xc.to(DEVICE, dt).detach().requires_grad_(True)
    wm = wc.to(DEVICE, dt).detach().requires_grad_(True)
    bm = bc.to(DEVICE, dt).detach().requires_grad_(True)
    scm = sc.to(DEVICE, dt).detach().requires_grad_(True)
    shm = sh.to(DEVICE, dt).detach().requires_grad_(True)
    yam = s4000_ops.adaln_modulate(xm, scm, shm, wm, bm, 1e-5)
    yam.backward(gc.to(DEVICE, dt))
    check_close(yam, ya0, dt, tag=f"adaln_y_{D}")
    check_close(xm.grad, x0.grad, dt, is_bwd=True, tag=f"adaln_dx_{D}")
    check_close(scm.grad, sc0.grad, dt, is_bwd=True, tag=f"adaln_dsc_{D}")
    check_close(shm.grad, sh0.grad, dt, is_bwd=True, tag=f"adaln_dsh_{D}")


def test_group_norm_silu_and_adaln_zero():
    torch.manual_seed(3)
    x = torch.randn(2, 64, 16, 16)
    w, b = torch.randn(64), torch.randn(64)
    ref = F.silu(F.group_norm(x, 16, w, b, 1e-5))
    out = s4000_ops.group_norm_silu(
        x.to(DEVICE, torch.bfloat16), 16, w.to(DEVICE, torch.bfloat16), b.to(DEVICE, torch.bfloat16)
    )
    check_close(out, ref, torch.bfloat16, tag="gn_silu")

    r, h, g = torch.randn(4, 32, 256), torch.randn(4, 32, 256), torch.randn(4, 256) * 0.5
    go = torch.randn(4, 32, 256) * 0.1
    r0, h0, g0 = r.clone().requires_grad_(True), h.clone().requires_grad_(True), g.clone().requires_grad_(True)
    y0 = r0 + g0.unsqueeze(1) * h0
    y0.backward(go)
    rm = r.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    hm = h.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    gm = g.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.adaln_zero_gate_residual(rm, hm, gm)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    check_close(ym, y0, torch.bfloat16, tag="adaln_zero_y")
    check_close(gm.grad, g0.grad, torch.bfloat16, is_bwd=True, tag="adaln_zero_dg")


def test_group_norm_silu_bwd():
    torch.manual_seed(20)
    x = torch.randn(2, 64, 16, 16)
    w = torch.randn(64)
    b = torch.randn(64)
    go = torch.randn_like(x) * 0.1
    x0, w0, b0 = x.clone().requires_grad_(True), w.clone().requires_grad_(True), b.clone().requires_grad_(True)
    y0 = F.silu(F.group_norm(x0, 16, w0, b0, 1e-5))
    y0.backward(go)

    xm = x.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    wm = w.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = b.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.group_norm_silu(xm, 16, wm, bm, 1e-5, apply_silu=True)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    check_close(ym, y0, torch.bfloat16, tag="gn_silu_y")
    check_close(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag="gn_silu_dx")
    check_close(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag="gn_silu_dw")
    check_close(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="gn_silu_db")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
def test_swiglu_geglu_fwd_bwd(dt):
    torch.manual_seed(4)
    gc = torch.randn(16, 1024)
    uc = torch.randn(16, 1024)
    do = torch.randn(16, 1024) * 0.1

    g0, u0 = gc.clone().requires_grad_(True), uc.clone().requires_grad_(True)
    y0 = F.silu(g0) * u0
    y0.backward(do)
    gm = gc.to(DEVICE, dt).detach().requires_grad_(True)
    um = uc.to(DEVICE, dt).detach().requires_grad_(True)
    ym = s4000_ops.swiglu(gm, um)
    ym.backward(do.to(DEVICE, dt))
    check_close(ym, y0, dt, tag="swiglu_y")
    check_close(gm.grad, g0.grad, dt, is_bwd=True, tag="swiglu_dg")
    check_close(um.grad, u0.grad, dt, is_bwd=True, tag="swiglu_du")

    for approx in ["tanh", "none"]:
        g0, u0 = gc.clone().requires_grad_(True), uc.clone().requires_grad_(True)
        y0 = F.gelu(g0, approximate=approx) * u0
        y0.backward(do)
        gm = gc.to(DEVICE, dt).detach().requires_grad_(True)
        um = uc.to(DEVICE, dt).detach().requires_grad_(True)
        ym = s4000_ops.geglu(gm, um, approximate=approx)
        ym.backward(do.to(DEVICE, dt))
        check_close(ym, y0, dt, tag=f"geglu_{approx}_y")
        check_close(gm.grad, g0.grad, dt, is_bwd=True, tag=f"geglu_{approx}_dg")
        check_close(um.grad, u0.grad, dt, is_bwd=True, tag=f"geglu_{approx}_du")
