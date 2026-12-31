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


if __name__ == "__main__":
    main()
