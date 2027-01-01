<div align="center">

# s4000-ops

**Bugfixes, missing operators, and fused MUSA C++ / Triton kernels for Moore Threads MTT S4000 (`mp_22`)**

[![Version](https://img.shields.io/badge/version-0.4.1-blue.svg)](CHANGELOG.md)
[![Target](https://img.shields.io/badge/MUSA-MTT%20S4000%20(mp__22)-0D9488.svg)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20torch__musa-EE4C2C.svg)](#install)
[![Tests](https://img.shields.io/badge/tests-152%20passed-059669.svg)](tests/)
[![License](https://img.shields.io/badge/License-MITNC--1.1-4F46E5.svg)](LICENSE)

**English** | [简体中文](README_zh.md)

</div>

---

`s4000-ops` is a lightweight, standalone PyTorch operator package for single-GPU **LLM**, **MoE**, and **DiT** training and inference on **MTT S4000 (`mp_22`)**. It fixes confirmed correctness and crash bugs in `torch_musa`, adds missing `mp_22` low-bit quantization and attention operators, and provides a reversible one-line `s4000_ops.patch()` hook.

## Performance Overview

![s4000-ops v0.4.1 Benchmarks](docs/benchmarks.png)

> Measured on 1× MTT S4000 (48 GB, 56 MPs), MUSA Toolkit `5.2.0`, `torch 2.11.0`, `torch_musa 2.11.0`, `triton 3.2.0`. All operators verified against CPU FP32/FP64 references (`152/152` tests). Full tables and hardware ceilings are in [docs/benchmarks.md](docs/benchmarks.md).

## Key Fixes & Capabilities

| Area | Issue on MTT S4000 (`mp_22`) | What `s4000-ops` Provides |
|---|---|---|
| **INT8 & Integer GEMM** | `torch._int_mm` runs at 0.56 TOPS; `torch.matmul`/`mm`/`bmm` on `int8`/`uint8`/`int16`/`int32`/`int64` error | Native `IMMA m32n32k32` MUSA C++ kernel (**79.5 TOPS / 142×**; W8A8 **1.18×** vs BF16) + exact `int_matmul`/`mm`/`bmm` for all 5 integer dtypes |
| **FP8 & INT4** | `_scaled_mm` & `_weight_int4pack_mm` error on `arch < 310`; `fp8.to(bf16)` silently outputs `NaN` | Bitwise FP8 decoder, `scaled_mm_mp22`, `w8a16_int8` / `w8a16_fp8`, and sub-warp `w4a16_int4` (**1.79×** vs BF16 at `B=1`) |
| **Correctness, FP64 & Linalg** | `SELU`/`CELU` wrong (`selu(4)=4.0`); `irfft`/`hfft` error (`0.047`); `argsort(stable=True)` breaks `-0.0/+0.0` ties & crashes on `fp64`; 40+ `fp64` ops & `fp32/fp64` `pinv`/`matrix_rank` crash | Exact Triton `selu`/`celu`, Hermitian `irfft`/`hfft` (`<1e-7`), GPU stable `sort`/`argsort` (all 9 dtypes), native `fp64` math/matmul/`einsum`/`linear`/reductions (`<1e-14`), and GPU `pinv`/`matrix_rank`/`slogdet`/`matrix_exp` |
| **Loss & VRAM** | FP16 `cross_entropy` with `label_smoothing > 0` overflows to `+inf` | Sync-free FP32-accumulated Triton `cross_entropy` (**1.54×–3.14×**) + chunked `fused_linear_cross_entropy` (**-63% VRAM** on 128K vocab) |
| **Attention** | MLA (`Dq != Dv`) crashes SDPA; `EFFICIENT_ATTENTION` & `D>128` `FLASH_ATTENTION` throw; GQA decode hits 33 GB/s; varlen FA traps on `seqused_k` | Genuine $O(N)$-memory online-softmax for `EFFICIENT_ATTENTION` (**4.2 MB vs 142.6 MB** Math at `S=2048`) & `D>128` `FLASH_ATTENTION`, V-pad MLA (**3.1×–4.6×**), GQA `flash_decode_gqa` (**3.6×–5.7×**), safe `varlen_paged_attention` |
| **MoE** | `F.grouped_mm` backward crashes and `E=64` forward hits 1.7 TFLOPS | Zero-copy `bmm` (uniform **9.18×**) & single-launch Triton pad/unpad + `bmm` (skewed **4.39×**) with exact backward + fused router |
| **LLM / DiT Ops** | Unfused norms, RoPE, activations; FP32 `conv2d` ignores `cudnn.allow_tf32=False` | Contiguous `bhsd` RoPE (**9.69×**), `qk_norm_rope` (**7.88×**), `adaln_modulate` (**2.44×**), `swiglu`/`geglu` (97% HBM), `conv2d_fp32_ieee` |
| **Optimizer** | `torch.optim.AdamW(fused=True)` raises on MUSA | Single-launch multi-tensor `uint4` MUSA C++ `S4000FusedAdamW` (**614 GB/s = 2.24×** vs `torch_musa.optim.FusedAdamW`) |

## Install

Requires a MUSA environment with `torch`, `torch_musa`, `triton`, and MUSA Toolkit (`mcc` for native `mp_22` extensions; set `S4000_OPS_DISABLE_NATIVE=1` for Triton-only mode).

```bash
git clone https://github.com/BorderRegion/s4000-ops.git
cd s4000-ops
pip install --no-build-isolation --no-deps -e .
```

## Quick Start

```python
import torch
import s4000_ops

# Reversible one-line patch for PyTorch ops:
# cross_entropy, rms_norm, layer_norm, selu/celu, irfft/hfft, stable sort/argsort,
# sdpa (O(N) EFFICIENT_ATTENTION & D>128 FLASH_ATTENTION), grouped_mm,
# _int_mm, integer matmul/mm/bmm, _scaled_mm, 40+ FP64 & linalg ops, and AdamW(fused=True).
s4000_ops.patch(
    enable_tf32=False,      # True enables 2.8x faster FP32 GEMM (off by default)
    strict_fp32_conv=False, # True enforces IEEE FP32 conv2d when cudnn.allow_tf32=False
)

# Optional lightweight ecosystem adapters (safe no-op if not installed)
s4000_ops.patch_transformers()
s4000_ops.patch_diffusers()
```

See runnable examples in [examples/quickstart_patch.py](examples/quickstart_patch.py) and [examples/quant_decode.py](examples/quant_decode.py).

## API Summary

- **Patch & Adapters:** `patch`, `unpatch`, `is_patched`, `patched_context`, `patch_transformers`, `patch_diffusers`
- **Norms & DiT:** `rms_norm`, `add_rms_norm`, `layer_norm`, `adaln_modulate`, `adaln_zero_gate_residual`, `group_norm_silu`, `conv2d_fp32_ieee`, `patchify_2d`, `unpatchify_2d`
- **Activations & RoPE:** `selu`, `celu`, `swiglu`, `swiglu_packed`, `geglu`, `geglu_packed`, `build_rope_cache_nd`, `apply_rope`, `rope_1d`, `rope_2d`, `rope_3d`, `qk_norm_rope`
- **Compat, FFT, Sort, FP64 & Linalg:** `irfft`, `hfft`, `irfft2`, `irfftn`, `hfft2`, `hfftn`, `stable_sort`, `stable_argsort`, `int_matmul`, `int_mm`, `int_bmm`, `fp64_unary`, `fp64_bmm`, `fp64_matmul`, `fp64_addmm`, `fp64_baddbmm`, `fp64_linear`, `fp64_einsum`, `fp64_argmax`, `fp64_argmin`, `fp64_topk`, `fp64_logsumexp`, `fp64_slogdet`, `fp64_matrix_exp`, `linalg_pinv`, `linalg_matrix_rank`
- **Attention:** `sdpa_s4000`, `flash_decode_gqa`, `mla_attention`, `sliding_window_attention`, `flash_attention_triton_fwd`, `tiled_attention_forward`, `varlen_paged_attention`
- **Loss, MoE & Training:** `cross_entropy`, `fused_linear_cross_entropy`, `moe_topk_softmax`, `moe_permute`, `moe_unpermute`, `grouped_mm`, `fused_lora_linear`, `S4000FusedAdamW`
- **Quantization:** `quantize_int8_per_row`, `int8_mm`, `int8_w8a8_linear`, `w8a16_int8_linear`, `w8a16_fp8_linear`, `scaled_mm_mp22`, `quantize_int4_groupwise`, `pack_int4_weight`, `w4a16_int4_linear`

## Repository Structure

```text
s4000-ops/
├── s4000_ops/          # Core package (Triton ops/, native MUSA csrc/, patch.py, adapters.py)
├── tests/              # Modular CPU FP32/FP64 forward & backward gradcheck suite (152 tests)
├── benchmarks/         # Micro-benchmarks, E2E LLM/MoE/DiT benchmarks, chart generator
├── examples/           # Minimal patch & quantized decode scripts
└── docs/               # Summary chart (benchmarks.png) & detailed tables (benchmarks.md)
```

## Verification

```bash
pytest
python benchmarks/bench_ops.py
python benchmarks/bench_e2e.py
```

## Scope & License

- Focused on single-GPU **MTT S4000 (`mp_22`)** PyTorch compute and memory efficiency (no distributed/MCCL collectives).
- Out of scope: broken third-party C++ ABI wheels (`flashinfer`, `torchaudio`, `torchvision.ops`), and `FP32` under `SDPBackend.FLASH_ATTENTION` (FlashAttention requires `fp16`/`bf16`, matching CUDA; use `SDPBackend.EFFICIENT_ATTENTION` for $O(N)$-memory FP32 attention).
- Source-available under the [MIT + No Capture License (MITNC-1.1)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). Not OSI Open Source.
