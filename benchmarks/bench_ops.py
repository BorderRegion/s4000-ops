#!/usr/bin/env python3
"""Micro-benchmarks comparing s4000-ops against PyTorch / torch_musa baselines on MTT S4000."""

from __future__ import annotations

import json
import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
from torch_musa.optim import FusedAdamW as MusaFusedAdamW

import s4000_ops

DEVICE = torch.device("musa:0")


def bench_ms(fn, warmup: int = 5, iters: int = 20) -> float:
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


def show(name: str, base_ms: float, opt_ms: float, metric_fn=None):
    sp = base_ms / opt_ms if opt_ms > 0 else float("inf")
    m_b = metric_fn(base_ms) if metric_fn else ""
    m_o = metric_fn(opt_ms) if metric_fn else ""
    print(f"  {name:34s} | base: {base_ms:8.4f} ms {m_b:12s} | s4000: {opt_ms:8.4f} ms {m_o:12s} | {sp:6.2f}x")
    return {"name": name, "base_ms": round(base_ms, 4), "opt_ms": round(opt_ms, 4), "speedup": round(sp, 2)}


def main():
    print("Device:", s4000_ops.get_device_info())
    rows = []

    # 1. Norms & DiT AdaLN
    x = torch.randn(4096, 4096, device=DEVICE, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    w = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
    sc = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
    sh = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
    rows.append(show(
        "rms_norm 4096x4096 bf16",
        bench_ms(lambda: F.rms_norm(x, (4096,), w, 1e-6)),
        bench_ms(lambda: s4000_ops.rms_norm(x, w, 1e-6)),
        lambda ms: f"{2*x.numel()*2/1e9/(ms/1e3):.1f}GB/s",
    ))
    rows.append(show(
        "add_rms_norm 4096x4096 bf16",
        bench_ms(lambda: (lambda h: (F.rms_norm(h, (4096,), w, 1e-6), h))(x + res)),
        bench_ms(lambda: s4000_ops.add_rms_norm(x, res, w, 1e-6)),
        lambda ms: f"{4*x.numel()*2/1e9/(ms/1e3):.1f}GB/s",
    ))
    rows.append(show(
        "layer_norm 4096x4096 bf16",
        bench_ms(lambda: F.layer_norm(x, (4096,), w, b, 1e-5)),
        bench_ms(lambda: s4000_ops.layer_norm(x, w, b, 1e-5)),
        lambda ms: f"{2*x.numel()*2/1e9/(ms/1e3):.1f}GB/s",
    ))
    rows.append(show(
        "adaln_modulate 4096x4096 bf16",
        bench_ms(lambda: F.layer_norm(x, (4096,), w, b, 1e-5) * (1.0 + sc) + sh),
        bench_ms(lambda: s4000_ops.adaln_modulate(x, sc, sh, w, b, 1e-5)),
        lambda ms: f"{2*x.numel()*2/1e9/(ms/1e3):.1f}GB/s",
    ))

    # 2. SwiGLU / GeGLU
    g = torch.randn(4096, 11008, device=DEVICE, dtype=torch.bfloat16)
    u = torch.randn(4096, 11008, device=DEVICE, dtype=torch.bfloat16)
    rows.append(show(
        "swiglu 4096x11008 bf16",
        bench_ms(lambda: F.silu(g) * u),
        bench_ms(lambda: s4000_ops.swiglu(g, u)),
        lambda ms: f"{3*g.numel()*2/1e9/(ms/1e3):.1f}GB/s",
    ))
    rows.append(show(
        "geglu_tanh 4096x11008 bf16",
        bench_ms(lambda: F.gelu(g, approximate="tanh") * u),
        bench_ms(lambda: s4000_ops.geglu(g, u, approximate="tanh")),
        lambda ms: f"{3*g.numel()*2/1e9/(ms/1e3):.1f}GB/s",
    ))
    del x, res, g, u

    # 3. RoPE & QK-Norm+RoPE
    q_r = torch.randn(2, 32, 2048, 128, device=DEVICE, dtype=torch.bfloat16)
    k_r = torch.randn(2, 8, 2048, 128, device=DEVICE, dtype=torch.bfloat16)
    cos, sin = s4000_ops.build_rope_cache_nd((2048,), (128,), device=DEVICE, dtype=torch.bfloat16)
    wq = torch.randn(128, device=DEVICE, dtype=torch.bfloat16)
    wk = torch.randn(128, device=DEVICE, dtype=torch.bfloat16)
    rows.append(show(
        "rope_1d b2 h32 s2048 d128 bf16",
        bench_ms(lambda: s4000_ops.ops.rope._rope_eager(q_r, cos, sin, False, False)),
        bench_ms(lambda: s4000_ops.apply_rope(q_r, cos, sin, False, "bhsd")),
        lambda ms: f"{2*q_r.numel()*2/1e9/(ms/1e3):.1f}GB/s",
    ))
    rows.append(show(
        "qk_norm_rope b2 h32/8 s2048 d128",
        bench_ms(lambda: (
            s4000_ops.ops.rope._rope_eager(F.rms_norm(q_r, (128,), wq, 1e-6), cos, sin, False, False),
            s4000_ops.ops.rope._rope_eager(F.rms_norm(k_r, (128,), wk, 1e-6), cos, sin, False, False),
        )),
        bench_ms(lambda: s4000_ops.qk_norm_rope(q_r, k_r, wq, wk, cos, sin, 1e-6)),
    ))
    del q_r, k_r

    # 4. CrossEntropy (large vocab)
    for V in [32000, 128256, 151936]:
        lg = torch.randn(2048, V, device=DEVICE, dtype=torch.bfloat16)
        tg = torch.randint(0, V, (2048,), device=DEVICE)
        rows.append(show(
            f"cross_entropy 2048x{V} bf16",
            bench_ms(lambda: F.cross_entropy(lg, tg), warmup=3, iters=10),
            bench_ms(lambda: s4000_ops.cross_entropy(lg, tg), warmup=3, iters=10),
            lambda ms, n=lg.numel()*2: f"{n/1e9/(ms/1e3):.1f}GB/s",
        ))
        del lg, tg

    # 5. Attention: FlashDecoding GQA & DiT d=72
    q_d = torch.randn(1, 32, 1, 128, device=DEVICE, dtype=torch.bfloat16) * 0.2
    k_d = torch.randn(1, 8, 4096, 128, device=DEVICE, dtype=torch.bfloat16) * 0.2
    v_d = torch.randn(1, 8, 4096, 128, device=DEVICE, dtype=torch.bfloat16) * 0.2
    kv_bytes = 2 * k_d.numel() * 2
    rows.append(show(
        "flash_decode b1 h32/8 sk4096",
        bench_ms(lambda: F.scaled_dot_product_attention(q_d, k_d, v_d, enable_gqa=True), warmup=3, iters=15),
        bench_ms(lambda: s4000_ops.flash_decode_gqa(q_d, k_d, v_d), warmup=3, iters=15),
        lambda ms: f"{kv_bytes/1e9/(ms/1e3):.1f}GB/s",
    ))
    q_d8 = torch.randn(8, 32, 1, 128, device=DEVICE, dtype=torch.bfloat16) * 0.2
    k_d8 = torch.randn(8, 8, 4096, 128, device=DEVICE, dtype=torch.bfloat16) * 0.2
    v_d8 = torch.randn(8, 8, 4096, 128, device=DEVICE, dtype=torch.bfloat16) * 0.2
    kv_bytes8 = 2 * k_d8.numel() * 2
    rows.append(show(
        "flash_decode b8 h32/8 sk4096",
        bench_ms(lambda: F.scaled_dot_product_attention(q_d8, k_d8, v_d8, enable_gqa=True), warmup=3, iters=15),
        bench_ms(lambda: s4000_ops.flash_decode_gqa(q_d8, k_d8, v_d8), warmup=3, iters=15),
        lambda ms: f"{kv_bytes8/1e9/(ms/1e3):.1f}GB/s",
    ))
    del q_d, k_d, v_d, q_d8, k_d8, v_d8

    # 6. MoE grouped_mm (E=8 and E=64) & AdamW (multi-tensor)
    for E, T, K, N in [(8, 2048, 2048, 2048), (64, 2048, 2048, 1024)]:
        ga = torch.randn(T, K, device=DEVICE, dtype=torch.bfloat16) * 0.1
        gb = torch.randn(E, K, N, device=DEVICE, dtype=torch.bfloat16) * 0.1
        offs = torch.linspace(T // E, T, E, device=DEVICE, dtype=torch.int32)
        rows.append(show(
            f"grouped_mm E{E} T{T} K{K} N{N}",
            bench_ms(lambda: F.grouped_mm(ga, gb, offs=offs), warmup=3, iters=15),
            bench_ms(lambda: s4000_ops.grouped_mm(ga, gb, offs=offs), warmup=3, iters=15),
            lambda ms, fl=2.0*T*K*N: f"{fl/(ms*1e9):.2f}TFLOPS",
        ))
        del ga, gb

    # Skewed MoE E=64 (Triton pad/unpad + bmm vs F.grouped_mm)
    E_sk, K_sk, N_sk = 64, 2048, 1024
    counts_sk = [0 if (i % 13 == 0) else (12 + (i * 11) % 48) for i in range(E_sk)]
    T_sk = sum(counts_sk)
    ga_sk = torch.randn(T_sk, K_sk, device=DEVICE, dtype=torch.bfloat16) * 0.1
    gb_sk = torch.randn(E_sk, K_sk, N_sk, device=DEVICE, dtype=torch.bfloat16) * 0.1
    offs_sk = torch.tensor(counts_sk, device=DEVICE, dtype=torch.int32).cumsum(0).to(torch.int32)
    rows.append(show(
        f"grouped_mm E64 skewed T{T_sk}",
        bench_ms(lambda: F.grouped_mm(ga_sk, gb_sk, offs=offs_sk), warmup=3, iters=15),
        bench_ms(lambda: s4000_ops.grouped_mm(ga_sk, gb_sk, offs=offs_sk), warmup=3, iters=15),
        lambda ms, fl=2.0*T_sk*K_sk*N_sk: f"{fl/(ms*1e9):.2f}TFLOPS",
    ))
    del ga_sk, gb_sk, offs_sk

    # MLA V-pad vs tiled online attention
    for Dq, Dv, S, B, H in [(192, 128, 1024, 2, 16), (576, 512, 512, 1, 8)]:
        qm = torch.randn(B, H, S, Dq, device=DEVICE, dtype=torch.bfloat16) * 0.2
        km = torch.randn(B, H, S, Dq, device=DEVICE, dtype=torch.bfloat16) * 0.2
        vm = torch.randn(B, H, S, Dv, device=DEVICE, dtype=torch.bfloat16) * 0.2
        qc = 256 if max(Dq, Dv) > 256 else 512
        rows.append(show(
            f"mla_{Dq}_{Dv} s{S} (vs tiled)",
            bench_ms(lambda: s4000_ops.tiled_attention_forward(qm, km, vm, causal=True, q_chunk=qc, k_chunk=qc), warmup=2, iters=8),
            bench_ms(lambda: s4000_ops.mla_attention(qm, km, vm, causal=True), warmup=2, iters=8),
        ))
        del qm, km, vm

    ps1 = [torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16, requires_grad=True) for _ in range(16)]
    ps2 = [p.detach().clone().requires_grad_(True) for p in ps1]
    for p1, p2 in zip(ps1, ps2):
        g_ = torch.randn_like(p1) * 0.01
        p1.grad, p2.grad = g_, g_.clone()
    opt1 = MusaFusedAdamW(ps1, lr=1e-3)
    opt2 = s4000_ops.S4000FusedAdamW(ps2, lr=1e-3)
    opt1.step(); opt2.step()
    adam_bytes = 16 * 1024 * 1024 * 7 * 2
    rows.append(show(
        "adamw 16x1M bf16 (vs FusedAdamW)",
        bench_ms(lambda: opt1.step(), warmup=2, iters=10),
        bench_ms(lambda: opt2.step(), warmup=2, iters=10),
        lambda ms: f"{adam_bytes/1e9/(ms/1e3):.1f}GB/s",
    ))
    del ps1, ps2, opt1, opt2

    # 7. Quantization: INT8 W8A8 IMMA (vs torch._int_mm & vs bf16 F.linear!) & W8A16 & W4A16 decode
    M, K, N = 2048, 4096, 4096
    ai = torch.randint(-64, 64, (M, K), dtype=torch.int8, device=DEVICE)
    bi = torch.randint(-64, 64, (N, K), dtype=torch.int8, device=DEVICE).t()
    rows.append(show(
        "int8_mm 2048x4096x4096 (IMMA)",
        bench_ms(lambda: torch._int_mm(ai, bi), warmup=2, iters=5),
        bench_ms(lambda: s4000_ops.int8_mm(ai, bi), warmup=3, iters=15),
        lambda ms: f"{2.0*M*K*N/(ms*1e9):.2f}TOPS",
    ))
    del ai, bi

    xm = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16) * 0.1
    wm = torch.randn(N, K, device=DEVICE, dtype=torch.bfloat16) * 0.05
    wq_m, ws_m = s4000_ops.quantize_int8_per_row(wm)
    rows.append(show(
        "int8_w8a8_linear 2048x4096x4096",
        bench_ms(lambda: F.linear(xm, wm), warmup=3, iters=15),
        bench_ms(lambda: s4000_ops.int8_w8a8_linear(xm, wq_m, ws_m), warmup=3, iters=15),
        lambda ms: f"{2.0*M*K*N/(ms*1e9):.2f}TFLOPS",
    ))
    del xm, wm, wq_m, ws_m

    x1 = torch.randn(1, 4096, device=DEVICE, dtype=torch.bfloat16)
    w_bf16 = torch.randn(11008, 4096, device=DEVICE, dtype=torch.bfloat16) * 0.05
    wq_i8, ws_i8 = s4000_ops.quantize_int8_per_row(w_bf16)
    w_fp8 = w_bf16.cpu().to(torch.float8_e4m3fn).to(DEVICE)
    ws_fp8 = torch.ones(11008, device=DEVICE, dtype=torch.float32)
    wp_i4, sc_i4, _ = s4000_ops.quantize_int4_groupwise(w_bf16, group_size=128)
    bf16_ms = bench_ms(lambda: F.linear(x1, w_bf16), warmup=5, iters=20)
    rows.append(show(
        "w8a16_int8 decode 1x4096x11008",
        bf16_ms,
        bench_ms(lambda: s4000_ops.w8a16_int8_linear(x1, wq_i8, ws_i8), warmup=5, iters=20),
        lambda ms: f"{(11008*4096*2)/1e9/(ms/1e3):.0f}eqGB/s",
    ))
    rows.append(show(
        "w8a16_fp8 decode 1x4096x11008",
        bf16_ms,
        bench_ms(lambda: s4000_ops.w8a16_fp8_linear(x1, w_fp8, ws_fp8), warmup=5, iters=20),
        lambda ms: f"{(11008*4096*2)/1e9/(ms/1e3):.0f}eqGB/s",
    ))
    rows.append(show(
        "w4a16_int4 decode 1x4096x11008",
        bf16_ms,
        bench_ms(lambda: s4000_ops.w4a16_int4_linear(x1, wp_i4, sc_i4, group_size=128), warmup=5, iters=20),
        lambda ms: f"{(11008*4096*2)/1e9/(ms/1e3):.0f}eqGB/s",
    ))
    x8 = torch.randn(8, 4096, device=DEVICE, dtype=torch.bfloat16)
    bf16_ms8 = bench_ms(lambda: F.linear(x8, w_bf16), warmup=5, iters=20)
    rows.append(show(
        "w8a16_int8 decode 8x4096x11008",
        bf16_ms8,
        bench_ms(lambda: s4000_ops.w8a16_int8_linear(x8, wq_i8, ws_i8), warmup=5, iters=20),
        lambda ms: f"{(11008*4096*2)/1e9/(ms/1e3):.0f}eqGB/s",
    ))
    rows.append(show(
        "w4a16_int4 decode 8x4096x11008",
        bf16_ms8,
        bench_ms(lambda: s4000_ops.w4a16_int4_linear(x8, wp_i4, sc_i4, group_size=128), warmup=5, iters=20),
        lambda ms: f"{(11008*4096*2)/1e9/(ms/1e3):.0f}eqGB/s",
    ))

    with open("bench_ops_results.json", "w") as f:
        json.dump(rows, f, indent=2)
    print("\nSaved bench_ops_results.json")


if __name__ == "__main__":
    main()
