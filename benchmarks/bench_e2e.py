#!/usr/bin/env python3
"""End-to-end mini LLM (Llama/Qwen GQA style) & mini DiT (AdaLN + 2D RoPE) benchmarks on MTT S4000."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_musa  # noqa: F401

import s4000_ops

DEVICE = torch.device("musa:0")


def bench_ms(fn, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    s = torch.musa.Event(enable_timing=True)
    e = torch.musa.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.musa.synchronize()
    return s.elapsed_time(e) / iters


class MiniLLMBlock(nn.Module):
    def __init__(self, dim=1024, n_heads=16, n_kv=4, inter=2816, use_s4000=False):
        super().__init__()
        self.dim, self.n_heads, self.n_kv = dim, n_heads, n_kv
        self.hd = dim // n_heads
        self.use_s4000 = use_s4000
        self.n1 = nn.Parameter(torch.ones(dim))
        self.n2 = nn.Parameter(torch.ones(dim))
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, n_kv * self.hd, bias=False)
        self.wv = nn.Linear(dim, n_kv * self.hd, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.wg = nn.Linear(dim, inter, bias=False)
        self.wu = nn.Linear(dim, inter, bias=False)
        self.wd = nn.Linear(inter, dim, bias=False)

    def forward(self, x, cos, sin):
        B, S, D = x.shape
        if self.use_s4000:
            h = s4000_ops.rms_norm(x, self.n1)
        else:
            h = F.rms_norm(x, (D,), self.n1, 1e-6)
        q = self.wq(h).view(B, S, self.n_heads, self.hd).transpose(1, 2)
        k = self.wk(h).view(B, S, self.n_kv, self.hd).transpose(1, 2)
        v = self.wv(h).view(B, S, self.n_kv, self.hd).transpose(1, 2)
        if self.use_s4000:
            q, k = s4000_ops.rope_1d(q, k, cos, sin)
            attn = s4000_ops.sdpa_s4000(q, k, v, is_causal=True, enable_gqa=True)
        else:
            q = s4000_ops.ops.rope._rope_eager(q, cos, sin, False, False)
            k = s4000_ops.ops.rope._rope_eager(k, cos, sin, False, False)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        o = self.wo(attn.transpose(1, 2).reshape(B, S, D))
        if self.use_s4000:
            h2, mid = s4000_ops.add_rms_norm(o, x, self.n2)
            ffn = self.wd(s4000_ops.swiglu(self.wg(h2), self.wu(h2)))
            return mid + ffn
        mid = x + o
        h2 = F.rms_norm(mid, (D,), self.n2, 1e-6)
        return mid + self.wd(F.silu(self.wg(h2)) * self.wu(h2))


class MiniLLM(nn.Module):
    def __init__(self, vocab=32000, dim=1024, n_layers=4, n_heads=16, n_kv=4, inter=2816, use_s4000=False):
        super().__init__()
        self.use_s4000 = use_s4000
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([MiniLLMBlock(dim, n_heads, n_kv, inter, use_s4000) for _ in range(n_layers)])
        self.norm = nn.Parameter(torch.ones(dim))
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward_loss(self, ids, cos, sin, targets):
        h = self.emb(ids)
        for blk in self.blocks:
            h = blk(h, cos, sin)
        if self.use_s4000:
            h = s4000_ops.rms_norm(h, self.norm)
            return s4000_ops.fused_linear_cross_entropy(h, self.head.weight, targets, chunk_tokens=512)
        h = F.rms_norm(h, (h.shape[-1],), self.norm, 1e-6)
        return F.cross_entropy(self.head(h).view(-1, self.head.out_features), targets.view(-1))


class MiniDiTBlock(nn.Module):
    def __init__(self, dim=1152, n_heads=16, inter=4608, use_s4000=False):
        super().__init__()
        self.dim, self.n_heads, self.hd = dim, n_heads, dim // n_heads
        self.use_s4000 = use_s4000
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.fc1 = nn.Linear(dim, 2 * inter)
        self.fc2 = nn.Linear(inter, dim)
        self.ada = nn.Linear(dim, 6 * dim)

    def forward(self, x, cond, cos, sin):
        B, S, D = x.shape
        sc1, sh1, g1, sc2, sh2, g2 = self.ada(F.silu(cond)).chunk(6, dim=-1)
        if self.use_s4000:
            h = s4000_ops.adaln_modulate(x, sc1, sh1)
        else:
            h = F.layer_norm(x, (D,)) * (1.0 + sc1.unsqueeze(1)) + sh1.unsqueeze(1)
        q, k, v = self.qkv(h).view(B, S, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        if self.use_s4000:
            q, k = s4000_ops.rope_2d(q, k, cos, sin, interleaved=True)
            attn = s4000_ops.sdpa_s4000(q, k, v, is_causal=False)
        else:
            q = s4000_ops.ops.rope._rope_eager(q, cos, sin, True, False)
            k = s4000_ops.ops.rope._rope_eager(k, cos, sin, True, False)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        o = self.proj(attn.transpose(1, 2).reshape(B, S, D))
        if self.use_s4000:
            x = s4000_ops.adaln_zero_gate_residual(x, o, g1)
            h2 = s4000_ops.adaln_modulate(x, sc2, sh2)
            ffn = self.fc2(s4000_ops.geglu_packed(self.fc1(h2)))
            return s4000_ops.adaln_zero_gate_residual(x, ffn, g2)
        x = x + g1.unsqueeze(1) * o
        h2 = F.layer_norm(x, (D,)) * (1.0 + sc2.unsqueeze(1)) + sh2.unsqueeze(1)
        fg, fu = self.fc1(h2).chunk(2, dim=-1)
        return x + g2.unsqueeze(1) * self.fc2(F.gelu(fg, approximate="tanh") * fu)


def main():
    torch.manual_seed(0)
    print("=== E2E MINI LLM (4L, d=1024, GQA 16/4, V=32K, B=2, S=1024, bf16) ===")
    B, S = 2, 1024
    ids = torch.randint(0, 32000, (B, S), device=DEVICE)
    tgts = torch.randint(0, 32000, (B, S), device=DEVICE)
    cos, sin = s4000_ops.build_rope_cache_nd((S,), (64,), device=DEVICE, dtype=torch.bfloat16)

    for use_s4, label in [(False, "eager+torch_musa"), (True, "s4000-ops")]:
        m = MiniLLM(use_s4000=use_s4).to(DEVICE, torch.bfloat16)
        opt = (s4000_ops.S4000FusedAdamW(m.parameters(), lr=1e-4) if use_s4 else torch.optim.AdamW(m.parameters(), lr=1e-4, foreach=True))
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()
        def step():
            opt.zero_grad(set_to_none=True)
            loss = m.forward_loss(ids, cos, sin, tgts)
            loss.backward()
            opt.step()
        ms = bench_ms(step, warmup=2, iters=5)
        peak_mb = torch.musa.max_memory_allocated() / 1024**2
        print(f"  LLM train ({label:17s}): {ms:7.2f} ms/step ({B*S/(ms/1e3):7.0f} tok/s) peak_VRAM={peak_mb:.0f} MB")
        del m, opt

    print("\n=== E2E MINI DIT (4B, d=1152, h=16 d=72, 32x32=1024 tok, B=4, bf16) ===")
    BD, SD, DD = 4, 1024, 1152
    xd = torch.randn(BD, SD, DD, device=DEVICE, dtype=torch.bfloat16)
    cd = torch.randn(BD, DD, device=DEVICE, dtype=torch.bfloat16)
    cos2, sin2 = s4000_ops.build_rope_cache_nd((32, 32), (36, 36), device=DEVICE, dtype=torch.bfloat16)
    for use_s4, label in [(False, "eager+torch_musa"), (True, "s4000-ops")]:
        blks = nn.ModuleList([MiniDiTBlock(use_s4000=use_s4) for _ in range(4)]).to(DEVICE, torch.bfloat16)
        def fwd():
            h = xd
            for blk in blks:
                h = blk(h, cd, cos2, sin2)
            return h
        def fwd_bwd():
            h = xd.detach().requires_grad_(True)
            for blk in blks:
                h = blk(h, cd, cos2, sin2)
            (h.float().pow(2).mean()).backward()
        ms_i = bench_ms(lambda: fwd(), warmup=2, iters=8)
        ms_t = bench_ms(fwd_bwd, warmup=2, iters=5)
        print(f"  DiT infer ({label:17s}): {ms_i:7.2f} ms | train fwd+bwd: {ms_t:7.2f} ms")
        del blks

    # 3. Llama-3-8B Scale Single-Layer Decode Step (d=4096, h=32/8, inter=14336, Sk=4096, B=1 & B=8)
    print("\n=== E2E LLAMA-3-8B LAYER DECODE (d=4096, GQA 32/8, inter=14336, Sk=4096) ===")
    D8, Hq8, Hkv8, HD8, INT8 = 4096, 32, 8, 128, 14336
    n1 = torch.ones(D8, device=DEVICE, dtype=torch.bfloat16)
    n2 = torch.ones(D8, device=DEVICE, dtype=torch.bfloat16)
    wq = torch.randn(D8, D8, device=DEVICE, dtype=torch.bfloat16) * 0.02
    wk = torch.randn(Hkv8 * HD8, D8, device=DEVICE, dtype=torch.bfloat16) * 0.02
    wv = torch.randn(Hkv8 * HD8, D8, device=DEVICE, dtype=torch.bfloat16) * 0.02
    wo = torch.randn(D8, D8, device=DEVICE, dtype=torch.bfloat16) * 0.02
    wg = torch.randn(INT8, D8, device=DEVICE, dtype=torch.bfloat16) * 0.02
    wu = torch.randn(INT8, D8, device=DEVICE, dtype=torch.bfloat16) * 0.02
    wd = torch.randn(D8, INT8, device=DEVICE, dtype=torch.bfloat16) * 0.02
    w_list = [wq, wk, wv, wo, wg, wu, wd]
    w_i8 = [s4000_ops.quantize_int8_per_row(w) for w in w_list]
    w_i4 = [s4000_ops.quantize_int4_groupwise(w, group_size=128) for w in w_list]
    cos_1, sin_1 = s4000_ops.build_rope_cache_nd((1,), (HD8,), device=DEVICE, dtype=torch.bfloat16)

    for B_dec in [1, 8]:
        xd = torch.randn(B_dec, 1, D8, device=DEVICE, dtype=torch.bfloat16)
        k_cache = torch.randn(B_dec, Hkv8, 4096, HD8, device=DEVICE, dtype=torch.bfloat16) * 0.1
        v_cache = torch.randn(B_dec, Hkv8, 4096, HD8, device=DEVICE, dtype=torch.bfloat16) * 0.1

        def eager_dec():
            h = F.rms_norm(xd, (D8,), n1, 1e-6)
            q = F.linear(h, wq).view(B_dec, 1, Hq8, HD8).transpose(1, 2)
            _ = F.linear(h, wk); _ = F.linear(h, wv)
            q = s4000_ops.ops.rope._rope_eager(q, cos_1, sin_1, False, False)
            a = F.scaled_dot_product_attention(q, k_cache, v_cache, enable_gqa=True)
            o = F.linear(a.transpose(1, 2).reshape(B_dec, 1, D8), wo)
            mid = xd + o
            h2 = F.rms_norm(mid, (D8,), n2, 1e-6)
            return mid + F.linear(F.silu(F.linear(h2, wg)) * F.linear(h2, wu), wd)

        def s4_dec(mode="bf16"):
            def lin(inp, idx):
                if mode == "bf16":
                    return F.linear(inp, w_list[idx])
                if mode == "w8a16":
                    return s4000_ops.w8a16_int8_linear(inp, w_i8[idx][0], w_i8[idx][1])
                return s4000_ops.w4a16_int4_linear(inp, w_i4[idx][0], w_i4[idx][1], w_i4[idx][2], group_size=128)
            h = s4000_ops.rms_norm(xd, n1)
            q = lin(h, 0).view(B_dec, 1, Hq8, HD8).transpose(1, 2)
            _ = lin(h, 1); _ = lin(h, 2)
            q = s4000_ops.apply_rope(q, cos_1, sin_1, False, "bhsd")
            a = s4000_ops.flash_decode_gqa(q, k_cache, v_cache)
            o = lin(a.transpose(1, 2).reshape(B_dec, 1, D8), 3)
            h2, mid = s4000_ops.add_rms_norm(o, xd, n2)
            return mid + lin(s4000_ops.swiglu(lin(h2, 4), lin(h2, 5)), 6)

        with torch.no_grad():
            ms_e = bench_ms(eager_dec, warmup=3, iters=15)
            ms_bf = bench_ms(lambda: s4_dec("bf16"), warmup=3, iters=15)
            ms_i8 = bench_ms(lambda: s4_dec("w8a16"), warmup=3, iters=15)
            ms_i4 = bench_ms(lambda: s4_dec("w4a16"), warmup=3, iters=15)
        print(
            f"  Decode B={B_dec} | eager BF16: {ms_e:.3f} ms | s4000 BF16: {ms_bf:.3f} ms ({ms_e/ms_bf:.2f}x) "
            f"| W8A16: {ms_i8:.3f} ms ({ms_e/ms_i8:.2f}x) | W4A16: {ms_i4:.3f} ms ({ms_e/ms_i4:.2f}x)"
        )
        del xd, k_cache, v_cache
    del w_list, w_i8, w_i4, wq, wk, wv, wo, wg, wu, wd

    # 4. Skewed MoE Layer (E=64, top_k=8, d=2048, inter=1024, T=256 tokens -> 2048 routed pairs)
    print("\n=== E2E SKEWED MOE LAYER (E=64, top_k=8, d=2048, inter=1024, 2048 pairs, bf16) ===")
    T_m, D_m, I_m, E_m, K_m = 256, 2048, 1024, 64, 8
    xm = torch.randn(T_m, D_m, device=DEVICE, dtype=torch.bfloat16) * 0.1
    # Skewed router logits (higher variance creates realistic load imbalance across experts)
    gate_logits = torch.randn(T_m, E_m, device=DEVICE, dtype=torch.bfloat16) * 1.5
    w_gu = torch.randn(E_m, D_m, 2 * I_m, device=DEVICE, dtype=torch.bfloat16) * 0.05
    w_dn = torch.randn(E_m, I_m, D_m, device=DEVICE, dtype=torch.bfloat16) * 0.05

    def eager_moe():
        probs = torch.softmax(gate_logits.float(), dim=-1)
        tw, ti = torch.topk(probs, K_m, dim=-1)
        tw = (tw / tw.sum(-1, keepdim=True)).to(torch.bfloat16)
        flat = ti.reshape(-1)
        order = torch.argsort(flat, stable=True)
        offs = torch.bincount(flat[order], minlength=E_m).cumsum(0).to(torch.int32)
        px = xm.index_select(0, order // K_m)
        gu = F.grouped_mm(px, w_gu, offs=offs)
        g, u = gu.chunk(2, dim=-1)
        h = F.silu(g) * u
        eo = F.grouped_mm(h, w_dn, offs=offs)
        return s4000_ops.moe_unpermute(eo, order, tw)

    def s4_moe():
        tw, ti = s4000_ops.moe_topk_softmax(gate_logits, K_m, norm_topk_prob=True)
        px, offs, order = s4000_ops.moe_permute(xm, ti, E_m)
        gu = s4000_ops.grouped_mm(px, w_gu, offs=offs)
        h = s4000_ops.swiglu_packed(gu)
        eo = s4000_ops.grouped_mm(h, w_dn, offs=offs)
        return s4000_ops.moe_unpermute(eo, order, tw)

    with torch.no_grad():
        ms_me = bench_ms(eager_moe, warmup=3, iters=10)
        ms_ms = bench_ms(s4_moe, warmup=3, iters=10)
    print(f"  MoE Layer | eager F.grouped_mm: {ms_me:.3f} ms | s4000-ops: {ms_ms:.3f} ms ({ms_me/ms_ms:.2f}x)")
    del xm, gate_logits, w_gu, w_dn

    # 5. Large-Vocab (128K Llama-3) LM Head + CrossEntropy Training Step (VRAM + Speed!)
    print("\n=== E2E 128K-VOCAB LM HEAD + CE TRAIN STEP (M=8192, H=4096, V=128256, bf16) ===")
    M_v, H_v, V_v = 8192, 4096, 128256
    hv = torch.randn(M_v, H_v, device=DEVICE, dtype=torch.bfloat16) * 0.1
    wv = torch.randn(V_v, H_v, device=DEVICE, dtype=torch.bfloat16) * 0.02
    tv = torch.randint(0, V_v, (M_v,), device=DEVICE)

    for fused, label in [(False, "eager linear+CE"), (True, "s4000 fused LCE")]:
        torch.musa.empty_cache()
        torch.musa.reset_peak_memory_stats()
        def step_v():
            h_ = hv.detach().requires_grad_(True)
            w_ = wv.detach().requires_grad_(True)
            if fused:
                loss = s4000_ops.fused_linear_cross_entropy(h_, w_, tv, chunk_tokens=2048)
            else:
                loss = F.cross_entropy(F.linear(h_, w_), tv)
            loss.backward()
        ms_v = bench_ms(step_v, warmup=2, iters=5)
        peak_mb = torch.musa.max_memory_allocated() / 1024**2
        print(f"  LMHead+CE ({label:16s}): {ms_v:7.2f} ms | peak_VRAM = {peak_mb:7.0f} MB")
    del hv, wv, tv


if __name__ == "__main__":
    main()
