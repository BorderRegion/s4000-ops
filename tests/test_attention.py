"""Attention operator tests: FlashDecoding GQA, MLA, Triton FA2, sliding window, varlen paged FA."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import s4000_ops
from conftest import DEVICE, check_close


def test_attention_decode_mla_sliding_window():
    torch.manual_seed(8)
    # 1. Split-K FlashDecoding GQA
    q = torch.randn(2, 16, 1, 128) * 1.0
    k = torch.randn(2, 4, 1024, 128) * 1.0
    v = torch.randn(2, 4, 1024, 128) * 0.5
    ref = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    out = s4000_ops.flash_decode_gqa(
        q.to(DEVICE, torch.bfloat16), k.to(DEVICE, torch.bfloat16), v.to(DEVICE, torch.bfloat16)
    )
    check_close(out, ref, torch.bfloat16, tag="flash_decode_gqa")

    # 2. MLA (qk_dim != v_dim) fwd + bwd
    for Dq, Dv, S in [(192, 128, 256), (576, 512, 128)]:
        qc = torch.randn(1, 4, S, Dq) * 0.15
        kc = torch.randn(1, 4, S, Dq) * 0.15
        vc = torch.randn(1, 4, S, Dv) * 0.15
        go = torch.randn(1, 4, S, Dv) * 0.1
        q0 = qc.clone().requires_grad_(True)
        k0 = kc.clone().requires_grad_(True)
        v0 = vc.clone().requires_grad_(True)
        scores = torch.matmul(q0, k0.transpose(-1, -2)) * (Dq ** -0.5)
        mask = torch.triu(torch.ones(S, S, dtype=torch.bool), diagonal=1)
        scores.masked_fill_(mask, -float("inf"))
        o0 = torch.matmul(torch.softmax(scores, dim=-1), v0)
        o0.backward(go)

        qm = qc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
        km = kc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
        vm = vc.to(DEVICE, torch.bfloat16).detach().requires_grad_(True)
        om = s4000_ops.mla_attention(qm, km, vm, causal=True)
        om.backward(go.to(DEVICE, torch.bfloat16))
        check_close(om, o0, torch.bfloat16, tag=f"mla_{Dq}_{Dv}_fwd")
        check_close(qm.grad, q0.grad, torch.bfloat16, is_bwd=True, tag=f"mla_{Dq}_{Dv}_dq")
        check_close(km.grad, k0.grad, torch.bfloat16, is_bwd=True, tag=f"mla_{Dq}_{Dv}_dk")
        check_close(vm.grad, v0.grad, torch.bfloat16, is_bwd=True, tag=f"mla_{Dq}_{Dv}_dv")

    # 3. Triton FlashAttention-2 (en_wmma=True) for DiT d=72
    q2 = torch.randn(1, 4, 256, 72) * 0.2
    k2 = torch.randn(1, 4, 256, 72) * 0.2
    v2 = torch.randn(1, 4, 256, 72) * 0.2
    ref2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=False)
    out2 = s4000_ops.flash_attention_triton_fwd(
        q2.to(DEVICE, torch.bfloat16), k2.to(DEVICE, torch.bfloat16), v2.to(DEVICE, torch.bfloat16), causal=False
    )
    check_close(out2, ref2, torch.bfloat16, tag="triton_fa_d72")

    # 4. Sliding window attention
    S, W = 256, 64
    q3 = torch.randn(1, 4, S, 64) * 0.2
    k3 = torch.randn(1, 4, S, 64) * 0.2
    v3 = torch.randn(1, 4, S, 64) * 0.2
    iq, ik = torch.arange(S)[:, None], torch.arange(S)[None, :]
    sw_mask = (ik <= iq) & ((iq - ik) < W)
    ref3 = F.scaled_dot_product_attention(q3, k3, v3, attn_mask=sw_mask)
    out3 = s4000_ops.sliding_window_attention(
        q3.to(DEVICE, torch.bfloat16), k3.to(DEVICE, torch.bfloat16), v3.to(DEVICE, torch.bfloat16),
        window_size=W, causal=True,
    )
    check_close(out3, ref3, torch.bfloat16, tag="sliding_window")


@pytest.mark.parametrize(
    "B,Hq,Hkv,Sk,Dq,Dv,win,dt,ns",
    [
        (1, 32, 8, 1024, 128, 128, None, torch.bfloat16, None),
        (8, 32, 8, 512, 128, 128, None, torch.bfloat16, None),
        (2, 14, 2, 512, 128, 128, None, torch.bfloat16, None),
        (2, 16, 4, 512, 64, 64, None, torch.float16, None),
        (2, 16, 4, 512, 192, 128, None, torch.bfloat16, None),
        (2, 16, 4, 512, 128, 128, 128, torch.bfloat16, None),
        (1, 16, 4, 100, 128, 128, None, torch.bfloat16, 16),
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
    scores = torch.matmul(q.double(), k_exp.double().transpose(-1, -2)) * (Dq ** -0.5)
    if win is not None and win < Sk:
        scores[..., : Sk - win] = -float("inf")
    ref = torch.matmul(torch.softmax(scores, dim=-1), v_exp.double())
    out = s4000_ops.flash_decode_gqa(
        q.to(DEVICE, dt), k.to(DEVICE, dt), v.to(DEVICE, dt),
        window_size=win, num_splits=ns,
    )
    check_close(out, ref, dt, tag=f"fd_gqa_b{B}_h{Hq}_{Hkv}_s{Sk}_d{Dq}_{Dv}_w{win}_ns{ns}")


def test_varlen_paged_attention_mp22():
    try:
        import flash_attn  # noqa: F401
    except Exception:
        pass
    fn = getattr(getattr(torch.ops, "_MUSA_FLASH_ATTN", None), "mp22_flash_attn_varlen_func", None)
    if fn is None:
        pytest.skip("mp22_flash_attn_varlen_func not available")
    torch.manual_seed(27)
    page_size = 32
    H, D = 8, 128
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
    out2 = s4000_ops.varlen_paged_attention(
        q, k_cache, v_cache, cu, cu, bt, max_seqlen_q=64, max_seqlen_kv=64, causal=True
    )
    assert torch.equal(out, out2)
    assert out.shape == q.shape and torch.isfinite(out).all()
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
    check_close(out, torch.cat(refs, dim=0), torch.bfloat16, tag="varlen_paged_attn")
