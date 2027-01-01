# Changelog

All notable changes to `s4000-ops` are documented in this file.

## [0.4.1] - 2027-01-01

### Fixed & Added
- **FP64 Matmul / Linear / Einsum Family (`csrc/compat_ops.mu`, `ops/compat.py`, `patch.py`)**: Added native tiled IEEE `double` FMA `fp64_bmm_mp22` MUSA C++ kernel and full autograd support for `FP64` 3D/ND `matmul`, `bmm`, `addmm`, `baddbmm`, `mv`, `addmv`, `dot`, `F.linear`/`nn.Linear`, and general GPU `torch.einsum` (ellipsis, diagonal/trace, multi-operand contractions; max error `<= 3.6e-15`).
- **FP64 Reductions & Selection (`csrc/compat_ops.mu`, `ops/compat.py`)**: Added native block-reduction `fp64_minmax_lastdim_mp22`, `fp64_logsumexp_lastdim_mp22`, and `fp64_binary_minmax_mp22` MUSA C++ kernels fixing `FP64` `argmax`, `argmin`, `max(dim)`, `min(dim)`, `maximum`, `minimum`, `topk`, and `logsumexp` (single & multi-dim tuples, fwd + bwd, `0.000e+00` error).
- **GPU `torch.linalg` Fixes (`FP32` + `FP64`)**:
  - Fixed **`FP32` & `FP64` `torch.linalg.pinv` / `torch.pinverse`** (`5.96e-8` / `1.11e-16` error, fwd + bwd) and **`FP32` & `FP64` `torch.linalg.matrix_rank` / `torch.matrix_rank`** (exact match, incl. `hermitian=True`), bypassing `muDNN`'s unsupported `DOUBLE` `MaximumTensor` crash using native GPU `svd`/`svdvals`/`eigh`.
  - Fixed **`FP64` `torch.linalg.slogdet` / `torch.slogdet`** (`8.88e-16` error, handles singular matrices via `lu_factor_ex`, fwd + bwd) and **`FP64` `torch.linalg.matrix_exp` / `torch.matrix_exp`** (`2.66e-14` error via Higham Padé-13 scaling-and-squaring with differentiable `_FP64SolveFn`).
- Expanded regression suite to **152 tests** (`152/152` passed on MTT S4000).

## [0.4.0] - 2026-12-31

### Fixed & Added
- **Exact `SELU` & `CELU` (`ops/act.py`)**: Fixes confirmed `muDNN` forward bugs (`selu(4)=4.0` missing `SCALE=1.050701...`; `celu(-1, alpha=0.8)` missing `1/alpha` scaling inside `exp`) via fused Triton kernels (`fp16`/`bf16`/`fp32`) + native IEEE `fp64` kernels, supporting `F.selu`/`F.celu`/`torch.selu`/`torch.celu`/`nn.SELU`/`nn.CELU` and `inplace=True` (fwd + bwd).
- **Exact Hermitian FFTs (`ops/compat.py`)**: Fixes `muFFT` `irfft`/`hfft`/`irfft2`/`irfftn`/`hfft2`/`hfftn` numerical errors (`0.0472` -> `5.2e-8`) on even lengths and non-zero DC/Nyquist imaginary bins via Hermitian conjugate reconstruction + complex `ifft`/`fft`, with analytical Wirtinger autograd backward (`rfft`/`fftn`/`ifftn`) and zero autograd warnings.
- **100% GPU-Resident Stable Sort & Argsort (`csrc/compat_ops.mu`, `ops/compat.py`)**: Fixes `muDNN` radix sort `-0.0` vs `+0.0` tie instability (`110/256` -> `256/256` exact match) and `float64` sort crash using order-preserving 1-pass (`<=32-bit`) and 2-pass LSD (`float64`/`int64`) GPU key packing across all 9 numeric dtypes.
- **General Integer `matmul`/`mm`/`bmm` (`csrc/compat_ops.mu`, `ops/compat.py`)**: Fixes `torch.matmul`, `torch.mm`, `torch.bmm`, `@`, and Tensor methods for `int8`, `uint8`, `int16`, `int32`, `int64` (1D/2D/ND broadcast), routing `int8` through our 80 TOPS `IMMA` kernel and other integer dtypes through exact tiled unsigned-accumulator MUSA C++ `int_bmm`.
- **26 Native IEEE `FP64` Ops (`csrc/compat_ops.mu`, `ops/compat.py`)**: Implements native `mp_22` `double` kernels (fwd + bwd `<1e-11`) for all missing `muDNN` `DOUBLE` paths: `exp`, `log`, `log2`, `log10`, `sqrt`, `rsqrt`, `tan`, `acos`, `atan`, `tanh`, `erf`, `sigmoid`, `floor`, `round`, `relu`, `silu`, `gelu` (exact & tanh), `selu`, `celu`, `clamp`, `where`, `cumsum`, `cumprod`, `softmax`, `log_softmax`, and `layer_norm`.
- **Genuine $O(N)$-Memory `EFFICIENT_ATTENTION` & `D>128` `FLASH_ATTENTION` (`ops/attention.py`, `patch.py`)**: Reads live `torch._C._get_*_sdp_enabled()` flags directly inside `sdpa_s4000` (independent of `sdpa_kernel` import order) so `SDPBackend.EFFICIENT_ATTENTION` runs genuine $O(N)$-memory online-softmax (**4.2 MB vs 142.6 MB** Math at `S=2048`) instead of redirecting to Flash/Math, and standalone `SDPBackend.FLASH_ATTENTION` seamlessly handles `bf16`/`fp16` `D=192/256/512` and MLA.
- Expanded regression suite to **147 tests** (`tests/test_compat_fixes.py`, `147/147` passed on MTT S4000).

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
