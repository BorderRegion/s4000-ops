"""Strict accuracy & backward gradcheck test suite for s4000-ops against CPU FP32/FP64 refs."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import s4000_ops

DEVICE = torch.device("musa:0")


def _check(actual: torch.Tensor, ref: torch.Tensor, dtype: torch.dtype, is_bwd: bool = False, tag: str = ""):
    a = actual.detach().double().cpu()
    r = ref.detach().double().cpu()
    assert torch.isfinite(a).all(), f"{tag}: non-finite values in output (nan={torch.isnan(a).sum()}, inf={torch.isinf(a).sum()})"
    assert torch.isfinite(r).all(), f"{tag}: non-finite values in reference"
    diff = (a - r).abs()
    max_abs = float(diff.max().item())
    rmse = float((diff * diff).mean().sqrt().item())
    an = float(a.norm().item())
    rn = float(r.norm().item())
    cos = 1.0 if (an == 0.0 and rn == 0.0) else (0.0 if (an == 0.0 or rn == 0.0) else float(torch.dot(a.reshape(-1), r.reshape(-1)).item() / (an * rn)))
    if dtype == torch.float32:
        atol, rtol, cmin = (2e-3, 2e-4, 0.9999) if not is_bwd else (1e-2, 1e-3, 0.9995)
    elif dtype == torch.float16:
        atol, rtol, cmin = (2e-2, 3e-3, 0.9995) if not is_bwd else (5e-2, 5e-3, 0.999)
    else:
        atol, rtol, cmin = (1.5e-1, 2e-2, 0.999) if not is_bwd else (2.5e-1, 3e-2, 0.998)
    assert (max_abs <= atol) or (rmse <= rtol and cos >= cmin), (
        f"{tag} ({dtype}): max_abs={max_abs:.3e} rmse={rmse:.3e} cos={cos:.6f} ref_max={r.abs().max().item():.3e}"
    )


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
    _check(ym, y0, dt, tag=f"rms_fwd_d{D}")
    _check(xm.grad, x0.grad, dt, is_bwd=True, tag=f"rms_dx_d{D}")
    _check(wm.grad, w0.grad, dt, is_bwd=True, tag=f"rms_dw_d{D}")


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

    xm, rm, wm = xc.to(DEVICE, dt).detach().requires_grad_(True), rc.to(DEVICE, dt).detach().requires_grad_(True), wc.to(DEVICE, dt).detach().requires_grad_(True)
    ym, hm = s4000_ops.add_rms_norm(xm, rm, wm, eps=1e-6)
    ym.backward(gc.to(DEVICE, dt)) if ghc is None else torch.autograd.backward([ym, hm], [gc.to(DEVICE, dt), ghc.to(DEVICE, dt)])
    _check(ym, y0, dt, tag="add_rms_y")
    _check(hm, h0, dt, tag="add_rms_h")
    _check(xm.grad, x0.grad, dt, is_bwd=True, tag="add_rms_dx")
    _check(rm.grad, r0.grad, dt, is_bwd=True, tag="add_rms_dr")
    _check(wm.grad, w0.grad, dt, is_bwd=True, tag="add_rms_dw")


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
    xm, wm, bm = xc.to(DEVICE, dt).detach().requires_grad_(True), wc.to(DEVICE, dt).detach().requires_grad_(True), bc.to(DEVICE, dt).detach().requires_grad_(True)
    ym = s4000_ops.layer_norm(xm, wm, bm, 1e-5)
    ym.backward(gc.to(DEVICE, dt))
    _check(ym, y0, dt, tag=f"ln_y_{D}")
    _check(xm.grad, x0.grad, dt, is_bwd=True, tag=f"ln_dx_{D}")
    _check(wm.grad, w0.grad, dt, is_bwd=True, tag=f"ln_dw_{D}")
    _check(bm.grad, b0.grad, dt, is_bwd=True, tag=f"ln_db_{D}")

    # AdaLN per-batch modulation
    sc, sh = torch.randn(B, D) * 0.2, torch.randn(B, D) * 0.2
    x0, w0, b0 = xc.clone().requires_grad_(True), wc.clone().requires_grad_(True), bc.clone().requires_grad_(True)
    sc0, sh0 = sc.clone().requires_grad_(True), sh.clone().requires_grad_(True)
    ya0 = F.layer_norm(x0, (D,), w0, b0, 1e-5) * (1.0 + sc0.unsqueeze(1)) + sh0.unsqueeze(1)
    ya0.backward(gc)

    xm, wm, bm = xc.to(DEVICE, dt).detach().requires_grad_(True), wc.to(DEVICE, dt).detach().requires_grad_(True), bc.to(DEVICE, dt).detach().requires_grad_(True)
    scm, shm = sc.to(DEVICE, dt).detach().requires_grad_(True), sh.to(DEVICE, dt).detach().requires_grad_(True)
    yam = s4000_ops.adaln_modulate(xm, scm, shm, wm, bm, 1e-5)
    yam.backward(gc.to(DEVICE, dt))
    _check(yam, ya0, dt, tag=f"adaln_y_{D}")
    _check(xm.grad, x0.grad, dt, is_bwd=True, tag=f"adaln_dx_{D}")
    _check(scm.grad, sc0.grad, dt, is_bwd=True, tag=f"adaln_dsc_{D}")
    _check(shm.grad, sh0.grad, dt, is_bwd=True, tag=f"adaln_dsh_{D}")


def test_group_norm_silu_and_adaln_zero():
    torch.manual_seed(3)
    x = torch.randn(2, 64, 16, 16)
    w, b = torch.randn(64), torch.randn(64)
    ref = F.silu(F.group_norm(x, 16, w, b, 1e-5))
    out = s4000_ops.group_norm_silu(x.to(DEVICE, torch.bfloat16), 16, w.to(DEVICE, torch.bfloat16), b.to(DEVICE, torch.bfloat16))
    _check(out, ref, torch.bfloat16, tag="gn_silu")

    r, h, g = torch.randn(4, 32, 256), torch.randn(4, 32, 256), torch.randn(4, 256) * 0.5
    go = torch.randn(4, 32, 256) * 0.1
    r0, h0, g0 = r.clone().requires_grad_(True), h.clone().requires_grad_(True), g.clone().requires_grad_(True)
    y0 = r0 + g0.unsqueeze(1) * h0
    y0.backward(go)
    rm, hm, gm = r.to(DEVICE, torch.bfloat16).detach().requires_grad_(True), h.to(DEVICE, torch.bfloat16).detach().requires_grad_(True), g.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.adaln_zero_gate_residual(rm, hm, gm)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    _check(ym, y0, torch.bfloat16, tag="adaln_zero_y")
    _check(gm.grad, g0.grad, torch.bfloat16, is_bwd=True, tag="adaln_zero_dg")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
def test_swiglu_geglu_fwd_bwd(dt):
    torch.manual_seed(4)
    gc = torch.randn(16, 1024)
    uc = torch.randn(16, 1024)
    do = torch.randn(16, 1024) * 0.1
    # SwiGLU
    g0, u0 = gc.clone().requires_grad_(True), uc.clone().requires_grad_(True)
    y0 = F.silu(g0) * u0
    y0.backward(do)
    gm, um = gc.to(DEVICE, dt).detach().requires_grad_(True), uc.to(DEVICE, dt).detach().requires_grad_(True)
    ym = s4000_ops.swiglu(gm, um)
    ym.backward(do.to(DEVICE, dt))
    _check(ym, y0, dt, tag="swiglu_y")
    _check(gm.grad, g0.grad, dt, is_bwd=True, tag="swiglu_dg")
    _check(um.grad, u0.grad, dt, is_bwd=True, tag="swiglu_du")

    # GeGLU tanh & exact
    for approx in ["tanh", "none"]:
        g0, u0 = gc.clone().requires_grad_(True), uc.clone().requires_grad_(True)
        y0 = F.gelu(g0, approximate=approx) * u0
        y0.backward(do)
        gm, um = gc.to(DEVICE, dt).detach().requires_grad_(True), uc.to(DEVICE, dt).detach().requires_grad_(True)
        ym = s4000_ops.geglu(gm, um, approximate=approx)
        ym.backward(do.to(DEVICE, dt))
        _check(ym, y0, dt, tag=f"geglu_{approx}_y")
        _check(gm.grad, g0.grad, dt, is_bwd=True, tag=f"geglu_{approx}_dg")
        _check(um.grad, u0.grad, dt, is_bwd=True, tag=f"geglu_{approx}_du")


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("layout", ["bhsd", "bshd"])
def test_rope_1d_2d_3d_and_qk_norm_rope(interleaved, layout):
    torch.manual_seed(5)
    B, H, S, D = 2, 8, 64, 128
    cos, sin = s4000_ops.build_rope_cache_nd((8, 8), (64, 64), device="cpu")
    xc = torch.randn(B, H, S, D) if layout == "bhsd" else torch.randn(B, S, H, D)
    go = torch.randn_like(xc) * 0.1
    # CPU reference
    x0 = xc.clone().requires_grad_(True)
    y0 = s4000_ops.apply_rope(x0, cos, sin, interleaved=interleaved, layout=layout)
    y0.backward(go)
    xm = xc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.apply_rope(xm, cos.to(DEVICE, torch.bfloat16), sin.to(DEVICE, torch.bfloat16), interleaved=interleaved, layout=layout)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    _check(ym, y0, torch.bfloat16, tag=f"rope_{interleaved}_{layout}_y")
    _check(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag=f"rope_{interleaved}_{layout}_dx")

    # 3D QK-Norm + RoPE (inference fused kernel)
    c3, s3 = s4000_ops.build_rope_cache_nd((2, 4, 8), (32, 48, 48), device="cpu")
    wq, wk = torch.randn(D), torch.randn(D)
    qr = s4000_ops.apply_rope(s4000_ops.rms_norm(xc, wq, 1e-6), c3, s3, interleaved=interleaved, layout=layout)
    kr = s4000_ops.apply_rope(s4000_ops.rms_norm(xc, wk, 1e-6), c3, s3, interleaved=interleaved, layout=layout)
    qm, km = s4000_ops.qk_norm_rope(
        xc.to(DEVICE, torch.bfloat16), xc.to(DEVICE, torch.bfloat16),
        wq.to(DEVICE, torch.bfloat16), wk.to(DEVICE, torch.bfloat16),
        c3.to(DEVICE), s3.to(DEVICE), eps=1e-6, interleaved=interleaved, layout=layout,
    )
    _check(qm, qr, torch.bfloat16, tag="qk_norm_rope_q")
    _check(km, kr, torch.bfloat16, tag="qk_norm_rope_k")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ls", [0.0, 0.1])
def test_cross_entropy_fixes_fp16_bug(dt, ls):
    torch.manual_seed(6)
    M, V = 64, 32000
    lc = torch.randn(M, V) * 2.0
    tc = torch.randint(0, V, (M,))
    tc[0] = -100
    l0 = lc.clone().requires_grad_(True)
    ref = F.cross_entropy(l0, tc, ignore_index=-100, label_smoothing=ls)
    ref.backward()

    lm = lc.to(DEVICE, dt).detach().requires_grad_(True)
    out = s4000_ops.cross_entropy(lm, tc.to(DEVICE), ignore_index=-100, label_smoothing=ls)
    out.backward()
    _check(out, ref, dt, tag=f"ce_fwd_ls{ls}")
    _check(lm.grad, l0.grad, dt, is_bwd=True, tag=f"ce_bwd_ls{ls}")


def test_fused_linear_cross_entropy():
    torch.manual_seed(7)
    M, H, V = 300, 256, 8192
    hc = torch.randn(M, H) * 0.2
    wc = torch.randn(V, H) * 0.2
    bc = torch.randn(V) * 0.05
    tc = torch.randint(0, V, (M,))
    tc[5] = -100
    h0, w0, b0 = hc.clone().requires_grad_(True), wc.clone().requires_grad_(True), bc.clone().requires_grad_(True)
    loss0 = F.cross_entropy(F.linear(h0, w0, b0), tc, ignore_index=-100, label_smoothing=0.1)
    loss0.backward()

    hm = hc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    wm = wc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = bc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    lossm = s4000_ops.fused_linear_cross_entropy(hm, wm, tc.to(DEVICE), bias=bm, ignore_index=-100, label_smoothing=0.1, chunk_tokens=128)
    lossm.backward()
    _check(lossm, loss0, torch.bfloat16, tag="flce_loss")
    _check(hm.grad, h0.grad, torch.bfloat16, is_bwd=True, tag="flce_dh")
    _check(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag="flce_dw")
    _check(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="flce_db")


def test_attention_decode_mla_sliding_window():
    torch.manual_seed(8)
    # 1. Split-K FlashDecoding GQA (Sq=1, sharp softmax to catch any dot-product bug!)
    q = torch.randn(2, 16, 1, 128) * 1.0
    k = torch.randn(2, 4, 1024, 128) * 1.0
    v = torch.randn(2, 4, 1024, 128) * 0.5
    ref = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    out = s4000_ops.flash_decode_gqa(q.to(DEVICE, torch.bfloat16), k.to(DEVICE, torch.bfloat16), v.to(DEVICE, torch.bfloat16))
    _check(out, ref, torch.bfloat16, tag="flash_decode_gqa")

    # 2. MLA (qk_dim != v_dim) fwd + bwd!
    for Dq, Dv, S in [(192, 128, 256), (576, 512, 128)]:
        qc = torch.randn(1, 4, S, Dq) * 0.15
        kc = torch.randn(1, 4, S, Dq) * 0.15
        vc = torch.randn(1, 4, S, Dv) * 0.15
        go = torch.randn(1, 4, S, Dv) * 0.1
        # Exact CPU ref
        q0, k0, v0 = qc.clone().requires_grad_(True), kc.clone().requires_grad_(True), vc.clone().requires_grad_(True)
        sc = (Dq ** -0.5)
        scores = torch.matmul(q0, k0.transpose(-1, -2)) * sc
        mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
        scores.masked_fill_(mask, -float("inf"))
        p = torch.softmax(scores, dim=-1)
        o0 = torch.matmul(p, v0)
        o0.backward(go)

        qm = qc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
        km = kc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
        vm = vc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
        om = s4000_ops.mla_attention(qm, km, vm, causal=True)
        om.backward(go.to(DEVICE, torch.bfloat16))
        _check(om, o0, torch.bfloat16, tag=f"mla_{Dq}_{Dv}_fwd")
        _check(qm.grad, q0.grad, torch.bfloat16, is_bwd=True, tag=f"mla_{Dq}_{Dv}_dq")
        _check(km.grad, k0.grad, torch.bfloat16, is_bwd=True, tag=f"mla_{Dq}_{Dv}_dk")
        _check(vm.grad, v0.grad, torch.bfloat16, is_bwd=True, tag=f"mla_{Dq}_{Dv}_dv")

    # 3. Triton FlashAttention-2 (en_wmma=True) for DiT d=72 and MLA 192/128
    q2 = torch.randn(1, 4, 256, 72) * 0.2
    k2 = torch.randn(1, 4, 256, 72) * 0.2
    v2 = torch.randn(1, 4, 256, 72) * 0.2
    ref2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=False)
    out2 = s4000_ops.flash_attention_triton_fwd(q2.to(DEVICE, torch.bfloat16), k2.to(DEVICE, torch.bfloat16), v2.to(DEVICE, torch.bfloat16), causal=False)
    _check(out2, ref2, torch.bfloat16, tag="triton_fa_d72")

    # 4. Sliding window attention
    S, W = 256, 64
    q3, k3, v3 = torch.randn(1, 4, S, 64) * 0.2, torch.randn(1, 4, S, 64) * 0.2, torch.randn(1, 4, S, 64) * 0.2
    iq, ik = torch.arange(S)[:, None], torch.arange(S)[None, :]
    sw_mask = (ik <= iq) & ((iq - ik) < W)
    ref3 = F.scaled_dot_product_attention(q3, k3, v3, attn_mask=sw_mask)
    out3 = s4000_ops.sliding_window_attention(q3.to(DEVICE, torch.bfloat16), k3.to(DEVICE, torch.bfloat16), v3.to(DEVICE, torch.bfloat16), window_size=W, causal=True)
    _check(out3, ref3, torch.bfloat16, tag="sliding_window")


def test_moe_and_grouped_mm_bwd():
    torch.manual_seed(9)
    logits = torch.randn(64, 16)
    w_ref, idx_ref = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1)
    w_ref = w_ref / w_ref.sum(-1, keepdim=True)
    w_m, idx_m = s4000_ops.moe_topk_softmax(logits.to(DEVICE, torch.bfloat16), top_k=2, norm_topk_prob=True)
    _check(w_m, w_ref, torch.bfloat16, tag="moe_topk_w")
    assert torch.equal(idx_m.cpu(), idx_ref), "moe_topk indices mismatch"

    x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
    perm, offs, order = s4000_ops.moe_permute(x, idx_m, 16)
    unp = s4000_ops.moe_unpermute(perm, order, w_m)
    _check(unp, x, torch.bfloat16, tag="moe_roundtrip_identity")

    # grouped_mm fwd + WORKING backward (uneven + empty expert!)
    ac = torch.randn(100, 128) * 0.1
    bc = torch.randn(4, 128, 256) * 0.1
    offs = torch.tensor([13, 13, 70, 100], dtype=torch.int32)
    go = torch.randn(100, 256) * 0.1
    a0, b0 = ac.clone().requires_grad_(True), bc.clone().requires_grad_(True)
    segs = []
    prev = 0
    for e, cur in enumerate(offs.tolist()):
        if cur > prev:
            segs.append(torch.mm(a0[prev:cur], b0[e]))
        prev = cur
    y0 = torch.cat(segs, dim=0)
    y0.backward(go)

    am = ac.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = bc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.grouped_mm(am, bm, offs=offs.to(DEVICE))
    ym.backward(go.to(DEVICE, torch.bfloat16))
    _check(ym, y0, torch.bfloat16, tag="grouped_mm_y")
    _check(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag="grouped_mm_da")
    _check(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="grouped_mm_db")


def test_lora_and_adamw():
    torch.manual_seed(10)
    x = torch.randn(8, 32, 256) * 0.2
    w = torch.randn(512, 256) * 0.2
    a = torch.randn(16, 256) * 0.1
    b = torch.randn(512, 16) * 0.1
    bias = torch.randn(512) * 0.05
    go = torch.randn(8, 32, 512) * 0.1
    x0, a0, b0, bi0 = x.clone().requires_grad_(True), a.clone().requires_grad_(True), b.clone().requires_grad_(True), bias.clone().requires_grad_(True)
    y0 = F.linear(x0, w, bi0) + 0.5 * F.linear(F.linear(x0, a0), b0)
    y0.backward(go)

    xm = x.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    am = a.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = b.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bim = bias.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.fused_lora_linear(xm, w.to(DEVICE, torch.bfloat16), am, bm, scale=0.5, bias=bim)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    _check(ym, y0, torch.bfloat16, tag="lora_y")
    _check(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag="lora_dx")
    _check(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag="lora_da")
    _check(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="lora_db")

    # S4000FusedAdamW vs torch.optim.AdamW
    p1 = torch.randn(256, 256, device=DEVICE, dtype=torch.float32, requires_grad=True)
    p2 = p1.detach().clone().requires_grad_(True)
    g = torch.randn_like(p1) * 0.1
    o1 = s4000_ops.S4000FusedAdamW([p1], lr=1e-2, weight_decay=0.01)
    o2 = torch.optim.AdamW([p2], lr=1e-2, weight_decay=0.01)
    for _ in range(3):
        p1.grad, p2.grad = g.clone(), g.clone()
        o1.step()
        o2.step()
    _check(p1, p2, torch.float32, tag="adamw_fp32")


@pytest.mark.parametrize("shape", [(128, 128, 128), (127, 313, 509), (256, 512, 256), (33, 67, 99)])
def test_quant_int8_imma_exact(shape):
    torch.manual_seed(11)
    M, K, N = shape
    a = torch.randint(-64, 64, (M, K), dtype=torch.int8)
    b = torch.randint(-64, 64, (N, K), dtype=torch.int8)
    ref = torch.mm(a.float(), b.float().t()).to(torch.int32)
    out = s4000_ops.int8_mm(a.to(DEVICE), b.to(DEVICE).t())
    assert torch.equal(out.cpu(), ref), f"int8_mm mismatch for {shape}: max_diff={(out.cpu()-ref).abs().max().item()}"

    # Fused W8A8 linear with per-row x_scale, per-channel w_scale, bias -> bf16
    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, torch.bfloat16))
    y = s4000_ops.int8_w8a8_linear(x.to(DEVICE, torch.bfloat16), wq, ws, bias=bias.to(DEVICE, torch.bfloat16))
    ref_y = F.linear(x, w, bias)
    _check(y, ref_y, torch.bfloat16, tag=f"w8a8_{shape}")


def test_quant_w8a16_fp8_w4a16_and_scaled_mm():
    torch.manual_seed(12)
    M, K, N = 4, 256, 512
    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    ref = F.linear(x, w, bias)

    # W8A16 INT8
    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, torch.bfloat16))
    y_i8 = s4000_ops.w8a16_int8_linear(x.to(DEVICE, torch.bfloat16), wq, ws, bias=bias.to(DEVICE, torch.bfloat16))
    _check(y_i8, ref, torch.bfloat16, tag="w8a16_int8_decode")

    # W8A16 FP8 E4M3 & E5M2
    for fp8_dt in [torch.float8_e4m3fn, torch.float8_e5m2]:
        w_f8 = w.to(fp8_dt).to(DEVICE)
        ws_f8 = torch.ones(N, device=DEVICE, dtype=torch.float32)
        y_f8 = s4000_ops.w8a16_fp8_linear(x.to(DEVICE, torch.bfloat16), w_f8, ws_f8, bias=bias.to(DEVICE, torch.bfloat16))
        ref_f8 = F.linear(x, w.to(fp8_dt).float(), bias)
        _check(y_f8, ref_f8, torch.bfloat16, tag=f"w8a16_{fp8_dt}")

    # scaled_mm_mp22
    a8 = x.to(torch.float8_e4m3fn).to(DEVICE)
    b8 = w.to(torch.float8_e4m3fn).to(DEVICE).t()
    sa = torch.tensor(1.0, device=DEVICE)
    sb = torch.tensor(1.0, device=DEVICE)
    y_smm = s4000_ops.scaled_mm_mp22(a8, b8, sa, sb, out_dtype=torch.bfloat16)
    _check(y_smm, torch.mm(x.to(torch.float8_e4m3fn).float(), w.to(torch.float8_e4m3fn).float().t()), torch.bfloat16, tag="scaled_mm_mp22")

    # W4A16 INT4 symmetric & asymmetric
    for sym in [True, False]:
        wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, torch.bfloat16), group_size=128, symmetric=sym)
        y_i4 = s4000_ops.w4a16_int4_linear(x.to(DEVICE, torch.bfloat16), wp, sc, zr, group_size=128, bias=bias.to(DEVICE, torch.bfloat16))
        # Compare against dequantized FP32 reference (quantization noise expected vs unquantized ref)
        w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, 128, torch.float32).cpu()
        ref_dq = F.linear(x, w_dq, bias)
        _check(y_i4, ref_dq, torch.bfloat16, tag=f"w4a16_sym{sym}_decode")


def test_patch_and_unpatch_roundtrip():
    with s4000_ops.patched_context():
        assert s4000_ops.is_patched()
        # FP16 label_smoothing CE must NOT return inf!
        lc = torch.randn(64, 32000, device=DEVICE, dtype=torch.float16)
        tc = torch.randint(0, 32000, (64,), device=DEVICE)
        loss = F.cross_entropy(lc, tc, label_smoothing=0.1)
        assert torch.isfinite(loss), f"patched fp16 CE returned {loss}"
        # MLA SDPA must NOT crash!
        q = torch.randn(1, 4, 64, 192, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 64, 192, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(1, 4, 64, 128, device=DEVICE, dtype=torch.bfloat16)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert o.shape == (1, 4, 64, 128) and torch.isfinite(o).all()
        # AdamW(fused=True) must NOT crash!
        p = torch.randn(128, 128, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        p.grad = torch.randn_like(p) * 0.01
        opt = torch.optim.AdamW([p], lr=1e-3, fused=True)
        opt.step()
        # torch._int_mm must match exact reference!
        ai = torch.randint(-32, 32, (64, 128), dtype=torch.int8, device=DEVICE)
        bi = torch.randint(-32, 32, (128, 64), dtype=torch.int8, device=DEVICE)
        assert torch.equal(torch._int_mm(ai, bi).cpu(), torch.mm(ai.float().cpu(), bi.float().cpu()).to(torch.int32))
    assert not s4000_ops.is_patched()


    assert not s4000_ops.is_patched()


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
    _check(ym, y0, torch.bfloat16, tag="gn_silu_y")
    _check(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag="gn_silu_dx")
    _check(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag="gn_silu_dw")
    _check(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="gn_silu_db")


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
    _check(qm, y0, torch.bfloat16, tag="qk_norm_rope_bwd_y")
    _check(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag="qk_norm_rope_bwd_dx")
    _check(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag="qk_norm_rope_bwd_dw")


@pytest.mark.parametrize("norm", [True, False])
def test_moe_topk_softmax_bwd(norm):
    torch.manual_seed(22)
    lc = torch.randn(32, 16)
    go = torch.randn(32, 2) * 0.2
    l0 = lc.clone().requires_grad_(True)
    p0 = torch.softmax(l0, dim=-1)
    w0, _ = torch.topk(p0, 2, dim=-1)
    if norm:
        w0 = w0 / w0.sum(dim=-1, keepdim=True)
    w0.backward(go)

    lm = lc.to(DEVICE, torch.float32).detach().requires_grad_(True)
    wm, _ = s4000_ops.moe_topk_softmax(lm, top_k=2, norm_topk_prob=norm)
    wm.backward(go.to(DEVICE, torch.float32))
    _check(wm, w0, torch.float32, tag=f"moe_topk_norm{norm}_y")
    _check(lm.grad, l0.grad, torch.float32, is_bwd=True, tag=f"moe_topk_norm{norm}_dl")


@pytest.mark.parametrize("counts", [[16, 16, 16, 16], [10, 22, 12, 20], [5, 0, 59, 0]])
def test_grouped_mm_all_paths_and_bias(counts):
    torch.manual_seed(23)
    T, K, N = sum(counts), 128, 192
    E = len(counts)
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0).to(torch.int32)
    ac = torch.randn(T, K) * 0.1
    bc = torch.randn(E, K, N) * 0.1
    bic = torch.randn(E, N) * 0.05
    go = torch.randn(T, N) * 0.1

    a0, b0, bi0 = ac.clone().requires_grad_(True), bc.clone().requires_grad_(True), bic.clone().requires_grad_(True)
    segs = []
    p = 0
    for e, c in enumerate(counts):
        if c > 0:
            segs.append(torch.mm(a0[p : p + c], b0[e]) + bi0[e])
        p += c
    y0 = torch.cat(segs, dim=0)
    y0.backward(go)

    am = ac.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = bc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bim = bic.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.grouped_mm(am, bm, offs=offs.to(DEVICE), bias=bim)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    _check(ym, y0, torch.bfloat16, tag=f"gmm_{counts}_y")
    _check(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag=f"gmm_{counts}_da")
    _check(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag=f"gmm_{counts}_db")
    _check(bim.grad, bi0.grad, torch.bfloat16, is_bwd=True, tag=f"gmm_{counts}_dbi")


def test_adamw_multitensor_amsgrad_maximize():
    torch.manual_seed(24)
    # Multi-tensor batch (20 tensors > MT_MAX=16 to test chunking!)
    ps1 = [torch.randn(128, 128, device=DEVICE, dtype=torch.float32, requires_grad=True) for _ in range(20)]
    ps2 = [p.detach().clone().requires_grad_(True) for p in ps1]
    o1 = s4000_ops.S4000FusedAdamW(ps1, lr=1e-2, weight_decay=0.01)
    o2 = torch.optim.AdamW(ps2, lr=1e-2, weight_decay=0.01)
    for _ in range(2):
        for p1, p2 in zip(ps1, ps2):
            g = torch.randn_like(p1) * 0.1
            p1.grad, p2.grad = g, g.clone()
        o1.step()
        o2.step()
    for i, (p1, p2) in enumerate(zip(ps1, ps2)):
        _check(p1, p2, torch.float32, tag=f"adamw_mt_{i}")

    for kw in [{"amsgrad": True}, {"maximize": True}]:
        q1 = torch.randn(128, 128, device=DEVICE, dtype=torch.float32, requires_grad=True)
        q2 = q1.detach().clone().requires_grad_(True)
        g = torch.randn_like(q1) * 0.1
        q1.grad, q2.grad = g, g.clone()
        s4000_ops.S4000FusedAdamW([q1], lr=1e-2, weight_decay=0.01, **kw).step()
        torch.optim.AdamW([q2], lr=1e-2, weight_decay=0.01, **kw).step()
        _check(q1, q2, torch.float32, tag=f"adamw_{kw}")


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

            # EFFICIENT_ATTENTION must redirect cleanly instead of crashing!
            q = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.bfloat16)
            k = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.bfloat16)
            v = torch.randn(1, 4, 64, 64, device=DEVICE, dtype=torch.bfloat16)
            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]):
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            assert o.shape == (1, 4, 64, 64) and torch.isfinite(o).all()
    finally:
        torch.backends.cudnn.allow_tf32 = orig_c


def test_w4a16_prefill_triton_dequant_and_adapters():
    torch.manual_seed(26)
    x = torch.randn(32, 256) * 0.2
    w = torch.randn(512, 256) * 0.2
    for sym in [True, False]:
        wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, torch.bfloat16), group_size=128, symmetric=sym)
        y = s4000_ops.w4a16_int4_linear(x.to(DEVICE, torch.bfloat16), wp, sc, zr, group_size=128)
        w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, 128, torch.float32).cpu()
        _check(y, F.linear(x, w_dq), torch.bfloat16, tag=f"w4a16_prefill_sym{sym}")

    # Optional ecosystem adapters should never raise
    assert isinstance(s4000_ops.patch_transformers(), dict)
    assert isinstance(s4000_ops.patch_diffusers(), dict)


def test_varlen_paged_attention_mp22():
    fn = getattr(getattr(torch.ops, "_MUSA_FLASH_ATTN", None), "mp22_flash_attn_varlen_func", None)
    if fn is None:
        pytest.skip("mp22_flash_attn_varlen_func not available")
    torch.manual_seed(27)
    page_size = 32
    H, D = 8, 128
    # 2 sequences of length 32 and 64 (1 and 2 pages of size 32)
    lens = [32, 64]
    total_q = sum(lens)
    total_pages = sum((l + page_size - 1) // page_size for l in lens)
    q = torch.randn(total_q, H, D, device=DEVICE, dtype=torch.bfloat16) * 0.2
    k_cache = torch.randn(total_pages, page_size, H, D, device=DEVICE, dtype=torch.bfloat16) * 0.2
    v_cache = torch.randn(total_pages, page_size, H, D, device=DEVICE, dtype=torch.bfloat16) * 0.2
    cu = torch.tensor([0, 32, 96], device=DEVICE, dtype=torch.int32)
    seq_k = torch.tensor([32, 64], device=DEVICE, dtype=torch.int32)
    bt = torch.tensor([[0, -1], [1, 2]], device=DEVICE, dtype=torch.int32)
    out = s4000_ops.varlen_paged_attention(
        q, k_cache, v_cache, cu, seq_k, bt, max_seqlen_q=64, max_seqlen_kv=64, causal=True
    )
    # Also verify cumulative cu_seqlens_kv [B+1] auto-conversion works
    out2 = s4000_ops.varlen_paged_attention(
        q, k_cache, v_cache, cu, cu, bt, max_seqlen_q=64, max_seqlen_kv=64, causal=True
    )
    assert torch.equal(out, out2)
    assert out.shape == q.shape and torch.isfinite(out).all()
    # Reference per sequence
    refs = []
    q_off = 0
    for bi, l in enumerate(lens):
        n_pg = l // page_size
        ks = torch.cat([k_cache[bt[bi, pi]] for pi in range(n_pg)], dim=0)[:l]
        vs = torch.cat([v_cache[bt[bi, pi]] for pi in range(n_pg)], dim=0)[:l]
        qs = q[q_off : q_off + l]
        r = F.scaled_dot_product_attention(
            qs.transpose(0, 1).unsqueeze(0),
            ks.transpose(0, 1).unsqueeze(0),
            vs.transpose(0, 1).unsqueeze(0),
            is_causal=True,
        ).squeeze(0).transpose(0, 1)
        refs.append(r)
        q_off += l
    _check(out, torch.cat(refs, dim=0), torch.bfloat16, tag="varlen_paged_attn")


@pytest.mark.parametrize(
    "B,Hq,Hkv,Sk,Dq,Dv,win,dt,ns",
    [
        (1, 32, 8, 1024, 128, 128, None, torch.bfloat16, None),
        (8, 32, 8, 512, 128, 128, None, torch.bfloat16, None),
        (2, 14, 2, 512, 128, 128, None, torch.bfloat16, None),      # non-pow2 GQA=7
        (2, 16, 4, 512, 64, 64, None, torch.float16, None),         # fp16 D=64
        (2, 16, 4, 512, 192, 128, None, torch.bfloat16, None),      # MLA decode Dq!=Dv
        (2, 16, 4, 512, 128, 128, 128, torch.bfloat16, None),       # sliding window
        (1, 16, 4, 100, 128, 128, None, torch.bfloat16, 16),        # empty splits guard (no NaN)
    ],
)
def test_flash_decode_gqa_wmma_variants(B, Hq, Hkv, Sk, Dq, Dv, win, dt, ns):
    torch.manual_seed(28)
    q = torch.randn(B, Hq, 1, Dq) * 1.0
    k = torch.randn(B, Hkv, Sk, Dq) * 1.0
    v = torch.randn(B, Hkv, Sk, Dv) * 0.5
    gqa = Hq // Hkv
    k_exp = k.unsqueeze(2).expand(B, Hkv, gqa, Sk, Dq).reshape(B, Hq, Sk, Dq)
    v_exp = v.unsqueeze(2).expand(B, Hkv, gqa, Sk, Dv).reshape(B, Hq, Sk, Dv)
    sc = Dq ** -0.5
    scores = torch.matmul(q.double(), k_exp.double().transpose(-1, -2)) * sc
    if win is not None and win < Sk:
        scores[..., : Sk - win] = -float("inf")
    ref = torch.matmul(torch.softmax(scores, dim=-1), v_exp.double())
    out = s4000_ops.flash_decode_gqa(
        q.to(DEVICE, dt), k.to(DEVICE, dt), v.to(DEVICE, dt),
        window_size=win, num_splits=ns,
    )
    _check(out, ref, dt, tag=f"fd_gqa_b{B}_h{Hq}_{Hkv}_s{Sk}_d{Dq}_{Dv}_w{win}_ns{ns}")


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("D", [64, 72, 192])
def test_rope_bhsd_nonpow2_and_batched_cos(interleaved, D):
    torch.manual_seed(29)
    B, H, S = 2, 6, 53  # non-multiple-of-32 S
    cos = torch.randn(B, S, D // 2)
    sin = torch.randn(B, S, D // 2)
    xc = torch.randn(B, H, S, D)
    wc = torch.randn(D)
    go = torch.randn_like(xc) * 0.1

    # RoPE bhsd fwd + bwd
    x0 = xc.clone().requires_grad_(True)
    y0 = s4000_ops.ops.rope._rope_eager(x0, cos, sin, interleaved, False)
    y0.backward(go)
    xm = xc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.apply_rope(
        xm, cos.to(DEVICE, torch.bfloat16), sin.to(DEVICE, torch.bfloat16),
        interleaved=interleaved, layout="bhsd",
    )
    ym.backward(go.to(DEVICE, torch.bfloat16))
    _check(ym, y0, torch.bfloat16, tag=f"rope_bhsd_d{D}_i{interleaved}_y")
    _check(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag=f"rope_bhsd_d{D}_i{interleaved}_dx")

    # QK-Norm + RoPE bhsd fwd + bwd (including non-pow2 D=72, 192)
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
    _check(qm, y0, torch.bfloat16, tag=f"qknr_bhsd_d{D}_i{interleaved}_y")
    _check(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag=f"qknr_bhsd_d{D}_i{interleaved}_dx")
    _check(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag=f"qknr_bhsd_d{D}_i{interleaved}_dw")


def test_grouped_mm_skewed_e64_triton_pad_unpad():
    torch.manual_seed(30)
    E, K, N = 64, 128, 192
    # Skewed distribution with multiple empty experts and max_c ~ 38 (E*max_c <= 4*T)
    counts = [0 if (i % 11 == 0) else (5 + (i * 7) % 34) for i in range(E)]
    T = sum(counts)
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0).to(torch.int32)
    ac = torch.randn(T, K) * 0.1
    bc = torch.randn(E, K, N) * 0.1
    bic = torch.randn(E, N) * 0.05
    go = torch.randn(T, N) * 0.1

    a0, b0, bi0 = ac.clone().requires_grad_(True), bc.clone().requires_grad_(True), bic.clone().requires_grad_(True)
    segs = []
    p = 0
    for e, c in enumerate(counts):
        if c > 0:
            segs.append(torch.mm(a0[p : p + c], b0[e]) + bi0[e])
        p += c
    y0 = torch.cat(segs, dim=0)
    y0.backward(go)

    am = ac.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = bc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bim = bic.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.grouped_mm(am, bm, offs=offs.to(DEVICE), bias=bim)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    _check(ym, y0, torch.bfloat16, tag="gmm_skewed_e64_y")
    _check(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag="gmm_skewed_e64_da")
    _check(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="gmm_skewed_e64_db")
    _check(bim.grad, bi0.grad, torch.bfloat16, is_bwd=True, tag="gmm_skewed_e64_dbi")


@pytest.mark.parametrize("shape", [(128, 16, 128), (128, 48, 128), (128, 15, 128), (256, 33, 256), (256, 256, 256)])
@pytest.mark.parametrize("out_dt", [torch.bfloat16, torch.float16, torch.float32])
def test_int8_imma_edge_k_and_dtypes(shape, out_dt):
    torch.manual_seed(31)
    M, K, N = shape
    a = torch.randint(-64, 64, (M, K), dtype=torch.int8)
    b = torch.randint(-64, 64, (N, K), dtype=torch.int8)
    ref = torch.mm(a.float(), b.float().t()).to(torch.int32)
    out = s4000_ops.int8_mm(a.to(DEVICE), b.to(DEVICE).t())
    assert torch.equal(out.cpu(), ref), f"int8_mm mismatch for {shape}"

    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    xq, xs = s4000_ops.quantize_int8_per_row(x.to(DEVICE, out_dt))
    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, out_dt))
    y = s4000_ops.int8_w8a8_linear(
        x.to(DEVICE, out_dt), wq, ws, bias=bias.to(DEVICE, out_dt),
        x_q=xq, x_scale=xs, out_dtype=out_dt,
    )
    # Exact quantized epilogue reference
    ref_q = torch.mm(xq.cpu().float(), wq.cpu().float().t()) * xs.cpu().float().unsqueeze(1) * ws.cpu().float().unsqueeze(0) + bias.float()
    _check(y, ref_q, out_dt, tag=f"w8a8_edge_{shape}_{out_dt}")
    # Also verify high cosine similarity vs unquantized FP32 linear (both with & without bias!)
    y_e2e = s4000_ops.int8_w8a8_linear(
        x.to(DEVICE, out_dt), wq, ws, bias=bias.to(DEVICE, out_dt), out_dtype=out_dt,
    )
    ref_fp = F.linear(x, w, bias)
    cos = float(F.cosine_similarity(y_e2e.cpu().float().reshape(1, -1), ref_fp.float().reshape(1, -1)).item())
    assert cos > 0.999, f"w8a8_e2e cosine too low: {cos}"

    y_nb = s4000_ops.int8_w8a8_linear(
        x.to(DEVICE, out_dt), wq, ws, bias=None, x_q=xq, x_scale=xs, out_dtype=out_dt,
    )
    ref_q_nb = torch.mm(xq.cpu().float(), wq.cpu().float().t()) * xs.cpu().float().unsqueeze(1) * ws.cpu().float().unsqueeze(0)
    _check(y_nb, ref_q_nb, out_dt, tag=f"w8a8_nobias_{shape}_{out_dt}")


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("M,gs,sym", [(1, 128, True), (1, 64, False), (5, 128, False), (8, 128, True)])
def test_w4a16_int4_subwarp_all_dtypes(dt, M, gs, sym):
    torch.manual_seed(32)
    K, N = 512, 384
    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, dt), group_size=gs, symmetric=sym)
    y = s4000_ops.w4a16_int4_linear(x.to(DEVICE, dt), wp, sc, zr, group_size=gs, bias=bias.to(DEVICE, dt))
    w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, gs, torch.float32).cpu()
    _check(y, F.linear(x, w_dq, bias), dt, tag=f"w4a16_subwarp_{dt}_m{M}_g{gs}_s{sym}")


@pytest.mark.parametrize("M", [1, 5, 8, 16, 24])
def test_w8a16_multi_row_decode(M):
    torch.manual_seed(33)
    K, N = 512, 384
    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, torch.bfloat16))
    y_i8 = s4000_ops.w8a16_int8_linear(x.to(DEVICE, torch.bfloat16), wq, ws, bias=bias.to(DEVICE, torch.bfloat16))
    _check(y_i8, F.linear(x, w, bias), torch.bfloat16, tag=f"w8a16_i8_m{M}")
    for fp8_dt in [torch.float8_e4m3fn, torch.float8_e5m2]:
        wf8 = w.to(fp8_dt).to(DEVICE)
        ws8 = torch.ones(N, device=DEVICE, dtype=torch.float32)
        y_f8 = s4000_ops.w8a16_fp8_linear(x.to(DEVICE, torch.bfloat16), wf8, ws8, bias=bias.to(DEVICE, torch.bfloat16))
        _check(y_f8, F.linear(x, w.to(fp8_dt).float(), bias), torch.bfloat16, tag=f"w8a16_{fp8_dt}_m{M}")
    for sym in [True, False]:
        wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, torch.bfloat16), group_size=128, symmetric=sym)
        y_i4 = s4000_ops.w4a16_int4_linear(x.to(DEVICE, torch.bfloat16), wp, sc, zr, group_size=128, bias=bias.to(DEVICE, torch.bfloat16))
        w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, 128, torch.float32).cpu()
        _check(y_i4, F.linear(x, w_dq, bias), torch.bfloat16, tag=f"w4a16_m{M}_sym{sym}")
