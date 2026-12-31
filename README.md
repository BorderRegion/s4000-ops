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
| **`torch._int_mm` (INT8 GEMM)** | Runs at **0.56 TOPS** (130× slower than BF16); `mublasGemmEx` / `mublasLt` INT8 return `MUBLAS_STATUS_NOT_SUPPORTED (8)` | Native `mp_22` `mtmusa::wmma` register-pipelined **`IMMA m32n32k32`** MUSA C++ kernel (**79.5–84.5 TOPS**, **142–151×** speedup); full `int8_w8a8_linear` (dynamic quant + IMMA + fused BF16 dequant) beats native BF16 `F.linear` by **1.18×** |
| **`torch._scaled_mm` (FP8 GEMM)** | Raises `scaled_gemm is only supported for MUSA_ARCH >= 310` (`mublasLt` status 14) | Non-crashing `scaled_mm_mp22` compatibility op + fast `w8a16_fp8_linear` (256-entry LUT GEMV for `M=1`, `en_wmma=True` Triton for `M=2..64`) |
| **`torch._weight_int4pack_mm` (INT4)** | Raises `only supported on MUSA devices with compute capability 3.1 or higher` | Group-wise symmetric/asymmetric `w4a16_int4_linear` (4× weight compression, zero-barrier 32-lane sub-warp GEMV hitting **996 eqGB/s = 1.79×** vs BF16 at `M=1`, `en_wmma=True` Triton for `M=9..64`) |
| **`F.grouped_mm` (MoE)** | Forward hits 21.5 TFLOPS (`E=8`) / **1.69 TFLOPS** (`E=64`); **backward crashes** (`Invalid strides/sizes, got [0, 0]`) | `grouped_mm` using zero-copy `torch.bmm` (uniform: **9.18×** at `E=64`, **1.74×** at `E=8`) and single-launch Triton pad/unpad + `bmm` (skewed `E=64`: **4.39×**) with exact autograd backward (handles empty experts & fused bias) |
| **SDPA MLA (`qk_head_dim != v_head_dim`)** | Crashes (`MuDNNMathSDPAFwd: INVALID_PARAMETER: Validate q dim`) | Fast **V-pad to `Dq`** on native SDPA (**3.1×–4.6×** faster than tiled online softmax, exact autograd backward) + tiled fallback for `Dv > Dq` / sliding window; GQA-grouped `en_wmma=True` `flash_decode_gqa` (**3.62×–5.67×**) |
| **`SDPBackend.EFFICIENT_ATTENTION`** | Raises `Invalid backend configuration for musa!` | `patch_sdpa_kernel=True` redirects `EFFICIENT_ATTENTION` to `[FLASH_ATTENTION, MATH]` cleanly |
| **`mp22_flash_attn_varlen_func` schema trap** | Only supports `page_size=32`, mislabels `seqused_k` (`[B]`) as `cu_kv_seqlen`, and produces `NaN` on negative `block_table` padding | Safe `varlen_paged_attention` wrapper accepting `[B]` or `[B+1]`, validating `page_size=32`, clamping negative block indices to `0` |
| **`torch.optim.AdamW(fused=True)`** | Raises instead of dispatching to `torch_musa.optim.FusedAdamW` | Single-launch multi-tensor `uint4` MUSA C++ `S4000FusedAdamW` (**614 GB/s = 2.24×** vs `FusedAdamW`), plus `amsgrad`, `maximize`, and FP32 master weights |
| **Triton `tl.dot` default on `mp_22`** | `en_wmma=False` by default → `0.33–1.50 TFLOPS`; `int8` `tl.dot` crashes compiler | Passes `en_wmma=True` (powers GQA `flash_decode` and batched `W8A16`/`W4A16` decode); uses `mcc` `IMMA` for INT8 |
| **`allow_tf32` default mismatch** | `torch.backends.musa.matmul.allow_tf32` defaults to `False` (13.6 vs 38.4 TFLOPS) | Optional `patch(enable_tf32=True)` flag (off by default to preserve IEEE FP32) |
| **Sub-warp shuffle trap on `mp_22`** | `__shfl_down_sync` operates on 32-lane sub-warps inside the 128-lane wavefront (offsets `>= 32` wrap mod 32) | All native reductions either use zero-barrier 32-lane sub-warps directly (`w4a16_int4`) or combine 32-lane shuffle with 4-way shared-memory reduction |

---

## Benchmarks (MTT S4000, `v0.3.0`, `bf16` unless noted)

All numbers below were measured on the verified environment using `benchmarks/bench_ops.py` and `benchmarks/bench_e2e.py` (**111/111** tests in `tests/test_all_ops.py` passing against CPU FP32/FP64 references).

### Micro-benchmarks

| Operator | Baseline | `s4000-ops v0.3.0` | Speedup |
|---|---:|---:|---:|
| `int8_mm 2048×4096×4096` (vs `torch._int_mm`) | 122.73 ms (0.56 TOPS) | **0.86 ms (79.5 TOPS)** | **142.0×** |
| `rope_1d` (B=2, H=32, S=2048, D=128, `bhsd`) | 1.29 ms (52 GB/s) | **0.133 ms (504 GB/s)** | **9.69×** |
| `grouped_mm` (`E=64, T=2048, K=2048, N=1024`, uniform) | 5.07 ms (1.69 TFLOPS) | **0.55 ms (15.6 TFLOPS)** | **9.18×** |
| `qk_norm_rope` (B=2, H=32/8, S=2048, D=128) | 2.14 ms | **0.27 ms** | **7.88×** |
| `flash_decode` GQA (B=8, H=32/8, Sk=4096, D=128) | 2.46 ms (54.5 GB/s) | **0.43 ms (309 GB/s)** | **5.67×** |
| `mla_576_512 s512` (V-pad vs tiled) | 1.76 ms | **0.38 ms** | **4.63×** |
| `grouped_mm` (`E=64, T=2014`, skewed w/ empty experts) | 4.89 ms (1.73 TFLOPS) | **1.11 ms (7.58 TFLOPS)** | **4.39×** |
| `flash_decode` GQA (B=1, H=32/8, Sk=4096, D=128) | 0.51 ms (32.9 GB/s) | **0.14 ms (119 GB/s)** | **3.62×** |
| `cross_entropy 2048×151936` | 3.29 ms (189 GB/s) | **1.05 ms (593 GB/s)** | **3.14×** |
| `mla_192_128 s1024` (V-pad vs tiled) | 4.11 ms | **1.32 ms** | **3.12×** |
| `cross_entropy 2048×128256` | 2.59 ms (203 GB/s) | **0.91 ms (577 GB/s)** | **2.84×** |
| `adaln_modulate 4096×4096` | 0.38 ms (176 GB/s) | **0.16 ms (430 GB/s)** | **2.44×** |
| `adamw 16×1M` (vs `torch_musa.optim.FusedAdamW`) | 0.86 ms (274 GB/s) | **0.38 ms (614 GB/s)** | **2.24×** |
| `w4a16_int4 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (556 eqGB/s) | **0.091 ms (996 eqGB/s)** | **1.79×** |
| `grouped_mm` (`E=8, T=2048, K=2048, N=2048`) | 0.80 ms (21.5 TFLOPS) | **0.46 ms (37.3 TFLOPS)** | **1.74×** |
| `geglu_tanh 4096×11008` | 0.66 ms (408 GB/s) | **0.39 ms (693 GB/s)** | **1.70×** |
| `swiglu 4096×11008` | 0.65 ms (417 GB/s) | **0.39 ms (696 GB/s)** | **1.67×** |
| `cross_entropy 2048×32000` | 0.51 ms (255 GB/s) | **0.33 ms (394 GB/s)** | **1.54×** |
| `w8a16_int8 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (556 eqGB/s) | **0.116 ms (777 eqGB/s)** | **1.40×** |
| `add_rms_norm 4096×4096` | 0.29 ms (459 GB/s) | **0.22 ms (616 GB/s)** | **1.34×** |
| `int8_w8a8_linear 2048×4096×4096` (vs BF16 `F.linear`) | 1.08 ms (63.5 TFLOPS) | **0.92 ms (74.8 TFLOPS)** | **1.18×** |
| `w8a16_fp8 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (556 eqGB/s) | **0.140 ms (644 eqGB/s)** | **1.16×** |
| `rms_norm 4096×4096` | 0.124 ms (542 GB/s) | 0.122 ms (552 GB/s) | 1.02× |
| `layer_norm 4096×4096` | 0.136 ms (492 GB/s) | 0.137 ms (490 GB/s) | 1.00× |

### End-to-End Workloads

| Workload | Baseline | `s4000-ops v0.3.0` | Speedup / Memory |
|---|---:|---:|---:|
| Skewed **MoE LLM layer** (`E=64, top_k=8, d=2048, inter=1024`) | 10.75 ms | **4.45 ms** | **2.42×** |
| **Llama-3-8B layer decode** (`B=8, Sk=4096`, BF16 / W8A16) | 3.77 ms | **1.68 ms (BF16)** / **2.31 ms (W8A16)** | **2.25×** / **1.63×** (2× smaller weights) |
| **Llama-3-8B layer decode** (`B=1, Sk=4096`, W4A16 / W8A16 / BF16) | 1.57 ms | **0.75 ms (W4A16)** / **0.80 ms (W8A16)** / **1.02 ms (BF16)** | **2.08×** / **1.97×** / **1.54×** |
| Mini **DiT inference** (4B, `d=1152, h=16, d_head=72, 32×32, B=4`) | 44.11 ms | **21.48 ms** | **2.05×** |
| Mini **DiT train** fwd+bwd (same config) | 94.09 ms | **69.54 ms** | **1.35×** |
| Mini **LLM train** (4L, `d=1024`, GQA 16/4, `V=32K, B=2, S=1024`, +AdamW) | 46.06 ms (44.5K tok/s, 1326 MB) | **35.48 ms (57.7K tok/s, 1024 MB)** | **1.30×** (`-302 MB` VRAM) |
| **128K-vocab LM Head + CE train** (`M=8192, H=4096, V=128256`) | 357.76 ms (**7078 MB**) | **364.07 ms (2634 MB)** | **-4.44 GB VRAM (-63%)** |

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
- On `mp_22`, `F.scaled_dot_product_attention` already achieves 31.5–38.5 TFLOPS for `Dq == Dv` (`d=72/192/256`), outperforming pure Triton/tiled fallbacks; `flash_decode_gqa` improves GQA decode by **3.6×–5.7×** (`119–309 GB/s`).
- `int8_mm` reaches `79.5–84.5 TOPS` (~49–52% of the 163.6 TOPS raw register-resident `IMMA` ceiling), while full `int8_w8a8_linear` (including dynamic per-row quantization and fused BF16 dequantization) outperforms native BF16 `F.linear` by **1.18×**.
