# Changelog

All notable changes to `s4000-ops` are documented in this file.

## [0.3.0] - 2026-12-31

### Added
- Register-pipelined `IMMA m32n32k32` fast aligned kernel (`BK=32, PAD=0`, `union` smem epilogue, templated `HAS_BIAS`) reaching **79.5 TOPS (142.0×)** on `int8_mm` and **1.18×** over BF16 `F.linear` on full `int8_w8a8_linear`.
- Zero-barrier 32-lane sub-warp `w4a16_int4` decode kernel (**996 eqGB/s = 1.79×** vs BF16 at `B=1`) and `en_wmma=True` fused Triton batched-decode kernels for `w8a16_int8`/`fp8` (`M=2..64`) and `w4a16_int4` (`M=9..64`).
- GQA-grouped `en_wmma=True` `flash_decode_gqa` (**3.62×** at `B=1`, **5.67×** at `B=8`) supporting arbitrary `2 <= GQA <= 16`, MLA decode (`Dq != Dv`), and sliding windows.
- Contiguous `bhsd` RoPE and QK-Norm+RoPE Triton kernels with zero-overhead inference fast path (`rope_1d` **9.69× / 504 GB/s**, `qk_norm_rope` **7.88×**).
- Single-launch Triton pad/unpad autograd `Function` for skewed MoE `grouped_mm` (**4.39×** on skewed `E=64` with empty experts and fused bias).
- Sync-free GPU-resident `cross_entropy` (`BLOCK_V=4096, num_warps=2`: **1.54×–3.14×** across 32K/128K/152K vocab) and in-place `addmm_` `fused_linear_cross_entropy` (**-4.44 GB / -63% VRAM** on 128K vocab).
- Expanded and modularized test suite to **112 tests** and added real-scale Llama-3-8B decode, skewed `E=64` MoE layer, and 128K-vocab LCE end-to-end benchmarks.
- Added Chinese README (`README_zh.md`), summary benchmark figure (`docs/benchmarks.png`), detailed docs (`docs/benchmarks.md`), and minimal usage examples (`examples/`).

## [0.2.0] - 2026-12-31

### Added
- Complete fused backwards for `group_norm_silu`, `qk_norm_rope`, and `moe_topk_softmax`.
- Single-launch multi-tensor `uint4` MUSA C++ `S4000FusedAdamW` (**2.24×–2.35×** vs `torch_musa.optim.FusedAdamW`) with `amsgrad`, `maximize`, and FP32 master weights.
- Fast V-pad MLA attention (**3.1×–4.6×** vs tiled), safe `varlen_paged_attention` wrapper over `mp22_flash_attn_varlen_func`, `conv2d_fp32_ieee` + `patch(strict_fp32_conv=True)`, `sdpa_kernel` redirect for `EFFICIENT_ATTENTION`, and optional `patch_transformers` / `patch_diffusers` adapters.
- Vectorized native `w8a16_int8` / `w8a16_fp8` / `w4a16_int4` decode GEMV kernels and fused Triton INT4 prefill dequant.

## [0.1.0] - 2026-12-31

### Added
- Initial release with MTT S4000 (`mp_22`) audit-driven bugfixes and Triton/MUSA C++ kernels for norms, DiT AdaLN, SwiGLU/GeGLU, 1D/2D/3D RoPE, online FP32-accumulated CrossEntropy, Split-K FlashDecoding, MLA/sliding-window attention, MoE routing & `grouped_mm`, LoRA, INT8 `IMMA`, FP8/INT4 quantization, and reversible `patch()`/`unpatch()`.
