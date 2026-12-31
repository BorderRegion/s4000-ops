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

## Confirmed `torch_musa` / `mp_22` Issues Fixed or Documented

| Issue | Observed behavior on S4000 (`mp_22`) | Fix in `s4000-ops` |
|---|---|---|
| **FP16 `cross_entropy` + `label_smoothing > 0`** | Forward overflows to `+inf` (100% of rows `inf` with `reduction="none"` for `V >= 8192`; `mean=inf` even at `V=1000`) | Fused online Triton `cross_entropy` with FP32 accumulation (fwd + bwd) |
| **`torch._int_mm` (INT8 GEMM)** | Runs at **0.56 TOPS** (130× slower than BF16); `mublasGemmEx` / `mublasLt` INT8 return `MUBLAS_STATUS_NOT_SUPPORTED (8)` | Native `mp_22` `mtmusa::wmma` **`IMMA m32n32k32`** MUSA C++ kernel (**76.6–80.3 TOPS**, **137–143×** speedup) + fused W8A8 dequant epilogue |
| **`fp8.to(bf16/fp16)` silent corruption** | `muDNN` logs `NOT_SUPPORTED in Tensor::SetType` and leaves uninitialized garbage/`NaN` instead of raising | Pure bitwise Triton FP8 (`e4m3fn` / `e5m2`) decoder + branchless 256-entry LUT GEMV |
| **`torch._scaled_mm` (FP8 GEMM)** | Raises `scaled_gemm is only supported for MUSA_ARCH >= 310` (`mublasLt` status 14) | Non-crashing `scaled_mm_mp22` compatibility op + fast `w8a16_fp8_linear` decode GEMV |
| **`torch._weight_int4pack_mm` (INT4)** | Raises `only supported on MUSA devices with compute capability 3.1 or higher` | Group-wise symmetric/asymmetric `w4a16_int4_linear` (4× weight compression + vectorized `mp_22` decode GEMV) |
| **`F.grouped_mm` (MoE)** | Forward hits 21.6 TFLOPS; **backward crashes** (`Invalid strides/sizes, got [0, 0]`) | `grouped_mm` with native `mublas` dispatch and working autograd backward (handles uneven & empty experts) |
| **SDPA MLA (`qk_head_dim != v_head_dim`)** | Crashes (`MuDNNMathSDPAFwd: INVALID_PARAMETER: Validate q dim`) | Memory-efficient tiled online-softmax `mla_attention` + Triton FlashAttention-2 (`en_wmma=True`) (fwd + bwd) |
| **SDPA `head_dim > 128` / `EFFICIENT_ATTENTION`** | FlashAttention rejects `head_dim=192/256/512`; `SDPBackend.EFFICIENT_ATTENTION` throws `Invalid backend configuration` | Smart `sdpa_s4000` dispatcher routing `Sq=1` decode to Split-K FlashDecoding and MLA/large `D` to tiled attention |
| **`torch.optim.AdamW(fused=True)`** | Raises instead of dispatching to `torch_musa.optim.FusedAdamW` | Vectorized `uint4` MUSA C++ `adamw_step` + `S4000FusedAdamW` (also supports FP32 master weights via Triton) |
| **Triton `tl.dot` default on `mp_22`** | `en_wmma=False` by default → `0.33–1.50 TFLOPS`; `int8` `tl.dot` crashes compiler | Passes `en_wmma=True` (**30.2 TFLOPS** on untuned BF16); uses `mcc` `IMMA` for INT8 |
| **`allow_tf32` mismatch** | `torch.backends.musa.matmul.allow_tf32` defaults to `False` (13.6 vs 38.4 TFLOPS), while `F.conv2d` FP32 ignores `cudnn.allow_tf32=False` | Optional `patch(enable_tf32=True)` flag (off by default to preserve IEEE FP32) |
| **Sub-warp shuffle trap on `mp_22`** | `__shfl_down_sync` operates on 32-lane sub-warps inside the 128-lane wavefront (offsets `>= 32` wrap mod 32) | All native reductions combine 32-lane shuffle with 4-way shared-memory reduction |

> Note: `flashinfer` in the tested image also had a C++ symbol ABI mismatch against `torch_musa` and was not relied upon.

---

## Benchmarks (MTT S4000, `bf16` unless noted)

All numbers below were measured on the verified environment using `benchmarks/bench_ops.py` and `benchmarks/bench_e2e.py` (51/51 tests in `tests/test_all_ops.py` passing against CPU FP32/FP64 references).

### Micro-benchmarks

| Operator | Baseline | `s4000-ops` | Speedup |
|---|---:|---:|---:|
| `int8_mm 2048×4096×4096` (vs `torch._int_mm`) | 122.73 ms (0.56 TOPS) | **0.90 ms (76.6 TOPS)** | **136.8×** |
| `qk_norm_rope` (B=2, H=32/8, S=2048, D=128) | 2.15 ms | **0.28 ms** | **7.77×** |
| `rope_1d` (B=2, H=32, S=2048, D=128) | 1.29 ms (52 GB/s) | **0.17 ms (390 GB/s)** | **7.49×** |
| `flash_decode` GQA (B=8, H=32/8, Sk=4096, D=128) | 2.46 ms (54.5 GB/s) | **0.82 ms (164 GB/s)** | **3.01×** |
| `flash_decode` GQA (B=1, H=32/8, Sk=4096, D=128) | 0.51 ms (32.9 GB/s) | **0.17 ms (97.7 GB/s)** | **2.97×** |
| `cross_entropy 2048×151936` | 3.29 ms (189 GB/s) | **1.36 ms (459 GB/s)** | **2.43×** |
| `adaln_modulate 4096×4096` | 0.38 ms (177 GB/s) | **0.16 ms (431 GB/s)** | **2.43×** |
| `cross_entropy 2048×128256` | 2.59 ms (203 GB/s) | **1.21 ms (435 GB/s)** | **2.15×** |
| `geglu_tanh 4096×11008` | 0.66 ms (408 GB/s) | **0.39 ms (692 GB/s)** | **1.70×** |
| `swiglu 4096×11008` | 0.65 ms (417 GB/s) | **0.39 ms (696 GB/s)** | **1.67×** |
| `adamw 16×1M` (vs `torch_musa.optim.FusedAdamW`) | 0.87 ms (269 GB/s) | **0.59 ms (398 GB/s)** | **1.48×** |
| `w8a16_int8 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (558 eqGB/s) | **0.112 ms (804 eqGB/s)** | **1.44×** |
| `add_rms_norm 4096×4096` | 0.29 ms (459 GB/s) | **0.22 ms (622 GB/s)** | **1.36×** |
| `w8a16_fp8 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (558 eqGB/s) | **0.140 ms (643 eqGB/s)** | **1.15×** |
| `w4a16_int4 decode 1×4096×11008` (vs BF16 linear) | 0.162 ms (558 eqGB/s) | **0.150 ms (601 eqGB/s)** | **1.08×** |
| `grouped_mm` (E=8, T=2048, K=2048, N=2048) | 0.80 ms (21.6 TFLOPS) | **0.75 ms (22.8 TFLOPS)** | **1.06×** (+ bwd fix) |
| `rms_norm 4096×4096` | 0.124 ms (539 GB/s) | 0.122 ms (550 GB/s) | 1.02× |
| `layer_norm 4096×4096` | 0.137 ms (491 GB/s) | 0.138 ms (486 GB/s) | 0.99× |

*(Note: peak `int8_mm` reached `0.856 ms` / `80.28 TOPS` / `143.4×` across runs; `cross_entropy` at `V=32000` is routed to native unless FP16 `label_smoothing > 0` because native is `0.514 ms` vs `0.618 ms` there.)*

### End-to-End Mini Workloads

| Workload | Baseline | `s4000-ops` | Speedup |
|---|---:|---:|---:|
| Mini DiT **inference** (4 blocks, `d=1152`, `h=16`, `d_head=72`, `32×32`, `B=4`) | 44.15 ms | **18.65 ms** | **2.37×** |
| Mini DiT **train** fwd+bwd (same config) | 94.04 ms | **68.54 ms** | **1.37×** |
| Mini LLM **train** (4 layers, `d=1024`, GQA 16/4, `V=32K`, `B=2`, `S=1024`, incl. AdamW) | 46.05 ms (44.5K tok/s, 1326 MB) | **40.59 ms (50.5K tok/s, 1247 MB)** | **1.13×** (`-79 MB` VRAM) |

*(Using `fused_linear_cross_entropy` saves multiple GBs of VRAM on 128K/152K vocab LLMs by avoiding full `[B*S, V]` logit materialization.)*

---

## Install

Requires a system with `torch`, `torch_musa`, `triton`, and MUSA Toolkit (`mcc` for the native `mp_22` extension; Triton kernels still run if `S4000_OPS_DISABLE_NATIVE=1`).

```bash
pip install --no-build-isolation --no-deps -e .
```

Optional environment variables:
- `S4000_OPS_CACHE_DIR`: directory for JIT-compiled native extension cache (recommended on hosts with small `/` overlays).
- `S4000_OPS_DISABLE_NATIVE=1`: disable compiling/loading the MUSA C++ extension and run pure-Triton/PyTorch paths.
- `ENABLE_MUSA_MMA=true`: enables `en_wmma=True` globally across Triton `tl.dot` kernels on `mp_22`.

---

## Quick Start

### One-click reversible PyTorch patch

```python
import torch
import torch.nn.functional as F
import s4000_ops

# Patch F.cross_entropy, F.layer_norm, F.rms_norm, F.scaled_dot_product_attention,
# F.grouped_mm, torch._int_mm, torch._scaled_mm, and torch.optim.AdamW(fused=True).
# Set enable_tf32=True for 2.8x faster FP32 GEMM (13.6 -> 38.4 TFLOPS).
s4000_ops.patch(enable_tf32=False)

# Or use temporarily:
with s4000_ops.patched_context(enable_tf32=True):
    ...

s4000_ops.unpatch()
```

### Direct Operator API

- **Norms & DiT:** `rms_norm`, `add_rms_norm`, `layer_norm`, `adaln_modulate`, `adaln_zero_gate_residual`, `group_norm_silu`, `patchify_2d`, `unpatchify_2d`
- **Activations:** `swiglu`, `swiglu_packed`, `geglu`, `geglu_packed`
- **RoPE:** `build_rope_cache_nd`, `apply_rope`, `rope_1d`, `rope_2d`, `rope_3d`, `qk_norm_rope`
- **Attention:** `flash_decode_gqa`, `flash_attention_triton_fwd`, `mla_attention`, `sliding_window_attention`, `tiled_attention_forward`, `sdpa_s4000`
- **Loss:** `cross_entropy`, `fused_linear_cross_entropy`
- **MoE & Training:** `moe_topk_softmax`, `moe_permute`, `moe_unpermute`, `grouped_mm`, `fused_lora_linear`, `S4000FusedAdamW`
- **Quantization:** `quantize_int8_per_row`, `int8_mm`, `int8_w8a8_linear`, `w8a16_int8_linear`, `w8a16_fp8_linear`, `scaled_mm_mp22`, `quantize_int4_groupwise`, `pack_int4_weight`, `w4a16_int4_linear`

---

## Testing & Benchmarks

```bash
pytest -v tests/test_all_ops.py
python benchmarks/bench_ops.py
python benchmarks/bench_e2e.py
```

---

## Scope & Limitations

- Single-GPU compute and memory efficiency only (no distributed / MCCL collectives).
- Native `IMMA` and vectorized GEMV extensions target `mp_22` (MTT S4000); `mp_31+` GPUs already expose native FP8/INT4 paths in `torch_musa`.
- `ENABLE_MUSA_MMA=true` / `en_wmma=True` unlocks ~30 TFLOPS in Triton 3.2.0 `tl.dot`, still below `mublas` (~62–73 TFLOPS); compute-bound dense GEMMs remain best on `mublas` or native `mcc` `IMMA` kernels.
- First-time native extension compilation and Triton JIT compilation incur one-time startup latency (cached afterwards).
