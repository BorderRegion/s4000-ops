# s4000-ops

Bugfixes, missing operators, and fused MUSA C++ / Triton kernels optimized for **Moore Threads MTT S4000 (`mp_22`)** single-GPU LLM and DiT training & inference on PyTorch + `torch_musa`.

> **License:** Source-available under [MIT + No Capture License (MITNC-1.1)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). Not OSI Open Source.

---

## Verified Test Environment & Measured Hardware Limits

- **GPU:** 1× MTT S4000 (`mp_22`, 56 MPs, `warp_size=128`, `smemPerMP=72 KB`, `regsPerMP=128K`, 48 GB VRAM)
- **Software stack:** MUSA Toolkit `5.2.0` (`mcc 5.2.0`, `muDNN 3.4.0`), `torch 2.11.0.post1`, `torch_musa 2.11.0.post1+b431668`, `triton 3.2.0`
- **Measured hardware ceilings:**
  - HBM bandwidth (`copy_512MB`): **715.9 GB/s** (`triton` elementwise: **711.4 GB/s** = 99.4% peak)
  - FP32 GEMM (`allow_tf32=False`, default): **13.6–13.9 TFLOPS**
  - FP32 GEMM (`allow_tf32=True`): **38.4 TFLOPS** (**2.8×**)
  - FP16 / BF16 GEMM (`4096³`): **71.2 / 73.5 TFLOPS**
  - Raw register-resident `IMMA m32n32k32` INT8 peak: **163.56 TOPS**

---

## Confirmed `torch_musa` / `mp_22` Issues Fixed

| Issue | Observed behavior on S4000 (`mp_22`) | Fix in `s4000-ops` |
|---|---|---|
| **FP16 `cross_entropy` + `label_smoothing > 0`** | Forward overflows to `+inf` (100% of rows `inf` with `reduction="none"` for `V >= 8192`; `mean=inf` even at `V=1000`) | Fused online Triton `cross_entropy` with FP32 accumulation (fwd + bwd) |
| **`fp8.to(bf16/fp16)` silent corruption** | `muDNN` logs `NOT_SUPPORTED in Tensor::SetType` and leaves uninitialized garbage/`NaN` instead of raising | Pure bitwise Triton FP8 (`e4m3fn` / `e5m2`) decoder + branchless 256-entry LUT GEMV |
| **`F.conv2d` FP32 ignores `cudnn.allow_tf32=False`** | Even after disabling `cudnn.allow_tf32`, `conv2d` FP32 returns TF32 accuracy (`max_abs=3.70e-3`) | `conv2d_fp32_ieee` (`im2col + mm` with `allow_tf32=False`, `max_abs=5.72e-6`, **646×** more accurate) + `patch(strict_fp32_conv=True)` |
| **`torch._int_mm` (INT8 GEMM)** | Runs at **0.56 TOPS** (130× slower than BF16); `mublasGemmEx` / `mublasLt` INT8 return `MUBLAS_STATUS_NOT_SUPPORTED (8)` | Native `mp_22` `mtmusa::wmma` **`IMMA m32n32k32`** MUSA C++ kernel (**77.1–80.3 TOPS**, **138–143×** speedup) + fused W8A8 dequant epilogue |
| **`torch._scaled_mm` (FP8 GEMM)** | Raises `scaled_gemm is only supported for MUSA_ARCH >= 310` (`mublasLt` status 14) | Non-crashing `scaled_mm_mp22` compatibility op + fast `w8a16_fp8_linear` decode GEMV |
| **`torch._weight_int4pack_mm` (INT4)** | Raises `only supported on MUSA devices with compute capability 3.1 or higher` | Group-wise symmetric/asymmetric `w4a16_int4_linear` (4× weight compression, vectorized `mp_22` decode GEMV, fused Triton prefill dequant) |
| **`F.grouped_mm` (MoE)** | Forward hits 21.5 TFLOPS (`E=8`) / **1.69 TFLOPS** (`E=64`); **backward crashes** (`Invalid strides/sizes, got [0, 0]`) | `grouped_mm` using `torch.bmm` fast paths (**1.73×** at `E=8`, **9.24×** at `E=64`) with working autograd backward (handles uneven & empty experts) |
| **SDPA MLA (`qk_head_dim != v_head_dim`)** | Crashes (`MuDNNMathSDPAFwd: INVALID_PARAMETER: Validate q dim`) | Fast **V-pad to `Dq`** on native SDPA (**3.1×–4.3×** faster than tiled online softmax, exact autograd backward) + tiled fallback for `Dv > Dq` / sliding window |
| **`SDPBackend.EFFICIENT_ATTENTION`** | Raises `Invalid backend configuration for musa!` | `patch_sdpa_kernel=True` redirects `EFFICIENT_ATTENTION` to `[FLASH_ATTENTION, MATH]` cleanly |
| **`mp22_flash_attn_varlen_func` schema trap** | Only supports `page_size=32`, mislabels `seqused_k` (`[B]`) as `cu_kv_seqlen`, and produces `NaN` on negative `block_table` padding | Safe `varlen_paged_attention` wrapper accepting `[B]` or `[B+1]`, validating `page_size=32`, clamping negative block indices to `0` |
| **`torch.optim.AdamW(fused=True)`** | Raises instead of dispatching to `torch_musa.optim.FusedAdamW` | Single-launch multi-tensor `uint4` MUSA C++ `S4000FusedAdamW` (**607.8 GB/s = 2.35×** vs `FusedAdamW`), plus `amsgrad`, `maximize`, and FP32 master weights |
| **Triton `tl.dot` default on `mp_22`** | `en_wmma=False` by default → `0.33–1.50 TFLOPS`; `int8` `tl.dot` crashes compiler | Passes `en_wmma=True` (**30.2 TFLOPS** on untuned BF16); uses `mcc` `IMMA` for INT8 |
| **`allow_tf32` default mismatch** | `torch.backends.musa.matmul.allow_tf32` defaults to `False` (13.6 vs 38.4 TFLOPS) | Optional `patch(enable_tf32=True)` flag (off by default to preserve IEEE FP32) |
| **Sub-warp shuffle trap on `mp_22`** | `__shfl_down_sync` operates on 32-lane sub-warps inside the 128-lane wavefront (offsets `>= 32` wrap mod 32) | All native reductions combine 32-lane shuffle with 4-way shared-memory reduction |

---

## Benchmarks (MTT S4000, `v0.2.0`, `bf16` unless noted)

All numbers below were measured on the verified environment using `benchmarks/bench_ops.py` and `benchmarks/bench_e2e.py` (**65/65** tests in `tests/test_all_ops.py` passing against CPU FP32/FP64 references).

### Micro-benchmarks

| Operator | Baseline | `s4000-ops v0.2.0` | Speedup |
|---|---:|---:|---:|
| `int8_mm 2048×4096×4096` (vs `torch._int_mm`) | 122.73 ms (0.56 TOPS) | **0.89 ms (77.1 TOPS)** | **137.7×** |
| `grouped_mm` (`E=64, T=2048, K=2048, N=1024`) | 5.07 ms (1.69 TFLOPS) | **0.55 ms (15.66 TFLOPS)** | **9.24×** |
| `qk_norm_rope` (B=2, H=32/8, S=2048, D=128) | 2.15 ms | **0.28 ms** | **7.71×** |
| `rope_1d` (B=2, H=32, S=2048, D=128) | 1.29 ms (52 GB/s) | **0.17 ms (389 GB/s)** | **7.48×** |
| `mla_576_512 s512` (V-pad vs tiled) | 1.66 ms | **0.39 ms** | **4.26×** |
| `mla_192_128 s1024` (V-pad vs tiled) | 4.12 ms | **1.33 ms** | **3.11×** |
| `flash_decode` GQA (B=8, H=32/8, Sk=4096, D=128) | 2.46 ms (54.5 GB/s) | **0.81 ms (165 GB/s)** | **3.02×** |
| `flash_decode` GQA (B=1, H=32/8, Sk=4096, D=128) | 0.51 ms (32.9 GB/s) | **0.17 ms (98.1 GB/s)** | **2.98×** |
| `cross_entropy 2048×151936` | 3.29 ms (189 GB/s) | **1.35 ms (460 GB/s)** | **2.43×** |
| `adaln_modulate 4096×4096` | 0.38 ms (177 GB/s) | **0.16 ms (429 GB/s)** | **2.42×** |
| `adamw 16×1M` (vs `torch_musa.optim.FusedAdamW`) | 0.91 ms (258 GB/s) | **0.39 ms (608 GB/s)** | **2.35×** |
| `cross_entropy 2048×128256` | 2.59 ms (203 GB/s) | **1.21 ms (435 GB/s)** | **2.15×** |
| `grouped_mm` (`E=8, T=2048, K=2048, N=2048`) | 0.80 ms (21.5 TFLOPS) | **0.46 ms (37.3 TFLOPS)** | **1.73×** |
| `geglu_tanh 4096×11008` | 0.66 ms (408 GB/s) | **0.39 ms (693 GB/s)** | **1.70×** |
| `swiglu 4096×11008` | 0.65 ms (417 GB/s) | **0.39 ms (695 GB/s)** | **1.67×** |
| `w8a16_int8 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (558 eqGB/s) | **0.112 ms (806 eqGB/s)** | **1.44×** |
| `add_rms_norm 4096×4096` | 0.29 ms (459 GB/s) | **0.21 ms (628 GB/s)** | **1.37×** |
| `w8a16_fp8 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (558 eqGB/s) | **0.140 ms (643 eqGB/s)** | **1.15×** |
| `w4a16_int4 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (558 eqGB/s) | **0.147 ms (613 eqGB/s)** | **1.10×** |
| `rms_norm 4096×4096` | 0.125 ms (539 GB/s) | 0.122 ms (549 GB/s) | 1.02× |
| `layer_norm 4096×4096` | 0.137 ms (492 GB/s) | 0.137 ms (489 GB/s) | 0.99× |

*(Peak `int8_mm` reached `0.856 ms` / `80.28 TOPS` / `143.4×`; `cross_entropy` at `V=32000` is routed to native unless FP16 `label_smoothing > 0` because native is `0.515 ms` vs `0.615 ms` there.)*

### End-to-End Mini Workloads

| Workload | Baseline | `s4000-ops v0.2.0` | Speedup |
|---|---:|---:|---:|
| Mini DiT **inference** (4 blocks, `d=1152`, `h=16`, `d_head=72`, `32×32`, `B=4`) | 44.17 ms | **18.67 ms** | **2.37×** |
| Mini DiT **train** fwd+bwd (same config) | 94.10 ms | **68.38 ms** | **1.38×** |
| Mini LLM **train** (4 layers, `d=1024`, GQA 16/4, `V=32K`, `B=2`, `S=1024`, incl. AdamW) | 46.05 ms (44.5K tok/s, 1326 MB) | **40.07 ms (51.1K tok/s, 1247 MB)** | **1.15×** (`-79 MB` VRAM) |

---

## Install

Requires a system with `torch`, `torch_musa`, `triton`, and MUSA Toolkit (`mcc` for the native `mp_22` extension; Triton kernels still run if `S4000_OPS_DISABLE_NATIVE=1`).

```bash
pip install --no-build-isolation --no-deps -e .
```

Environment variables:
- `S4000_OPS_CACHE_DIR`: directory for JIT-compiled native extension cache.
- `S4000_OPS_DISABLE_NATIVE=1`: disable compiling/loading the MUSA C++ extension.
- `ENABLE_MUSA_MMA=true`: enables `en_wmma=True` globally for Triton `tl.dot` on `mp_22`.

---

## Quick Start

```python
import s4000_ops

# Patch PyTorch ops (cross_entropy, layer_norm, rms_norm, sdpa, sdpa_kernel,
# grouped_mm, _int_mm, _scaled_mm, AdamW(fused=True)).
# Optional: enable_tf32=True (2.8x FP32 GEMM), strict_fp32_conv=True (IEEE FP32 conv2d).
s4000_ops.patch(enable_tf32=False, strict_fp32_conv=False)

# Optional lightweight ecosystem adapters (safe no-op if packages are absent):
s4000_ops.patch_transformers()
s4000_ops.patch_diffusers()
```

### API Summary

- **Norms & DiT (fwd + bwd):** `rms_norm`, `add_rms_norm`, `layer_norm`, `adaln_modulate`, `adaln_zero_gate_residual`, `group_norm_silu`, `conv2d_fp32_ieee`, `patchify_2d`, `unpatchify_2d`
- **Activations (fwd + bwd):** `swiglu`, `swiglu_packed`, `geglu`, `geglu_packed`
- **RoPE (fwd + bwd):** `build_rope_cache_nd`, `apply_rope`, `rope_1d`, `rope_2d`, `rope_3d`, `qk_norm_rope`
- **Attention:** `flash_decode_gqa`, `flash_attention_triton_fwd`, `mla_attention`, `sliding_window_attention`, `tiled_attention_forward`, `varlen_paged_attention`, `sdpa_s4000`
- **Loss (fwd + bwd):** `cross_entropy`, `fused_linear_cross_entropy`
- **MoE & Training (fwd + bwd):** `moe_topk_softmax`, `moe_permute`, `moe_unpermute`, `grouped_mm`, `fused_lora_linear`, `S4000FusedAdamW`
- **Quantization:** `quantize_int8_per_row`, `int8_mm`, `int8_w8a8_linear`, `w8a16_int8_linear`, `w8a16_fp8_linear`, `scaled_mm_mp22`, `quantize_int4_groupwise`, `pack_int4_weight`, `w4a16_int4_linear`
- **Adapters:** `patch_transformers`, `patch_diffusers`

---

## Testing & Benchmarks

```bash
pytest -v tests/test_all_ops.py
python benchmarks/bench_ops.py
python benchmarks/bench_e2e.py
```

---

## Remaining Scope Boundaries

- Single-GPU compute and memory efficiency only (no distributed / MCCL collectives).
- Native `IMMA` and vectorized GEMV extensions target `mp_22` (MTT S4000); `mp_31+` GPUs provide native FP8/INT4 paths in `torch_musa`.
- `torch._weight_int4pack_mm` uses an opaque `mp_31+` packing layout and is intentionally left unhooked in `patch()`; use `quantize_int4_groupwise` + `w4a16_int4_linear` on `mp_22`.
- On `mp_22`, `F.scaled_dot_product_attention` already achieves 31.5–38.5 TFLOPS for `Dq == Dv` (`d=72/192/256`), outperforming pure Triton/tiled fallbacks; `flash_decode_gqa` improves decode by ~3× (`98–165 GB/s`), with further bandwidth headroom still theoretically available.
- `int8_mm` reaches `77–80 TOPS` (~47–49% of the 163.6 TOPS raw register-resident `IMMA` ceiling).
