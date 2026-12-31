"""Loss, MoE routing/grouped_mm, LoRA, and multi-tensor AdamW tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import s4000_ops
from conftest import DEVICE, check_close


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
    check_close(out, ref, dt, tag=f"ce_fwd_ls{ls}")
    check_close(lm.grad, l0.grad, dt, is_bwd=True, tag=f"ce_bwd_ls{ls}")


def test_fused_linear_cross_entropy():
    torch.manual_seed(7)
    M, H, V = 300, 256, 8192
    hc = torch.randn(M, H) * 0.2
    wc = torch.randn(V, H) * 0.2
    bc = torch.randn(V) * 0.05
    tc = torch.randint(0, V, (M,))
    tc[5] = -100
    h0 = hc.clone().requires_grad_(True)
    w0 = wc.clone().requires_grad_(True)
    b0 = bc.clone().requires_grad_(True)
    loss0 = F.cross_entropy(F.linear(h0, w0, b0), tc, ignore_index=-100, label_smoothing=0.1)
    loss0.backward()

    hm = hc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    wm = wc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = bc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    lossm = s4000_ops.fused_linear_cross_entropy(
        hm, wm, tc.to(DEVICE), bias=bm, ignore_index=-100, label_smoothing=0.1, chunk_tokens=128
    )
    lossm.backward()
    check_close(lossm, loss0, torch.bfloat16, tag="flce_loss")
    check_close(hm.grad, h0.grad, torch.bfloat16, is_bwd=True, tag="flce_dh")
    check_close(wm.grad, w0.grad, torch.bfloat16, is_bwd=True, tag="flce_dw")
    check_close(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="flce_db")


def test_moe_and_grouped_mm_bwd():
    torch.manual_seed(9)
    logits = torch.randn(64, 16)
    w_ref, idx_ref = torch.topk(torch.softmax(logits, dim=-1), 2, dim=-1)
    w_ref = w_ref / w_ref.sum(-1, keepdim=True)
    w_m, idx_m = s4000_ops.moe_topk_softmax(logits.to(DEVICE, torch.bfloat16), top_k=2, norm_topk_prob=True)
    check_close(w_m, w_ref, torch.bfloat16, tag="moe_topk_w")
    assert torch.equal(idx_m.cpu(), idx_ref), "moe_topk indices mismatch"

    x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
    perm, offs, order = s4000_ops.moe_permute(x, idx_m, 16)
    unp = s4000_ops.moe_unpermute(perm, order, w_m)
    check_close(unp, x, torch.bfloat16, tag="moe_roundtrip_identity")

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
    check_close(ym, y0, torch.bfloat16, tag="grouped_mm_y")
    check_close(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag="grouped_mm_da")
    check_close(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="grouped_mm_db")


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
    check_close(wm, w0, torch.float32, tag=f"moe_topk_norm{norm}_y")
    check_close(lm.grad, l0.grad, torch.float32, is_bwd=True, tag=f"moe_topk_norm{norm}_dl")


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
    check_close(ym, y0, torch.bfloat16, tag=f"gmm_{counts}_y")
    check_close(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag=f"gmm_{counts}_da")
    check_close(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag=f"gmm_{counts}_db")
    check_close(bim.grad, bi0.grad, torch.bfloat16, is_bwd=True, tag=f"gmm_{counts}_dbi")


def test_grouped_mm_skewed_e64_triton_pad_unpad():
    torch.manual_seed(30)
    E, K, N = 64, 128, 192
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
    check_close(ym, y0, torch.bfloat16, tag="gmm_skewed_e64_y")
    check_close(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag="gmm_skewed_e64_da")
    check_close(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="gmm_skewed_e64_db")
    check_close(bim.grad, bi0.grad, torch.bfloat16, is_bwd=True, tag="gmm_skewed_e64_dbi")


def test_lora_and_adamw():
    torch.manual_seed(10)
    x = torch.randn(8, 32, 256) * 0.2
    w = torch.randn(512, 256) * 0.2
    a = torch.randn(16, 256) * 0.1
    b = torch.randn(512, 16) * 0.1
    bias = torch.randn(512) * 0.05
    go = torch.randn(8, 32, 512) * 0.1
    x0 = x.clone().requires_grad_(True)
    a0 = a.clone().requires_grad_(True)
    b0 = b.clone().requires_grad_(True)
    bi0 = bias.clone().requires_grad_(True)
    y0 = F.linear(x0, w, bi0) + 0.5 * F.linear(F.linear(x0, a0), b0)
    y0.backward(go)

    xm = x.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    am = a.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bm = b.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    bim = bias.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
    ym = s4000_ops.fused_lora_linear(xm, w.to(DEVICE, torch.bfloat16), am, bm, scale=0.5, bias=bim)
    ym.backward(go.to(DEVICE, torch.bfloat16))
    check_close(ym, y0, torch.bfloat16, tag="lora_y")
    check_close(xm.grad, x0.grad, torch.bfloat16, is_bwd=True, tag="lora_dx")
    check_close(am.grad, a0.grad, torch.bfloat16, is_bwd=True, tag="lora_da")
    check_close(bm.grad, b0.grad, torch.bfloat16, is_bwd=True, tag="lora_db")

    p1 = torch.randn(256, 256, device=DEVICE, dtype=torch.float32, requires_grad=True)
    p2 = p1.detach().clone().requires_grad_(True)
    g = torch.randn_like(p1) * 0.1
    o1 = s4000_ops.S4000FusedAdamW([p1], lr=1e-2, weight_decay=0.01)
    o2 = torch.optim.AdamW([p2], lr=1e-2, weight_decay=0.01)
    for _ in range(3):
        p1.grad, p2.grad = g.clone(), g.clone()
        o1.step()
        o2.step()
    check_close(p1, p2, torch.float32, tag="adamw_fp32")


def test_adamw_multitensor_amsgrad_maximize():
    torch.manual_seed(24)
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
        check_close(p1, p2, torch.float32, tag=f"adamw_mt_{i}")

    for kw in [{"amsgrad": True}, {"maximize": True}]:
        q1 = torch.randn(128, 128, device=DEVICE, dtype=torch.float32, requires_grad=True)
        q2 = q1.detach().clone().requires_grad_(True)
        g = torch.randn_like(q1) * 0.1
        q1.grad, q2.grad = g, g.clone()
        s4000_ops.S4000FusedAdamW([q1], lr=1e-2, weight_decay=0.01, **kw).step()
        torch.optim.AdamW([q2], lr=1e-2, weight_decay=0.01, **kw).step()
        check_close(q1, q2, torch.float32, tag=f"adamw_{kw}")
