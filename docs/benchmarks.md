# Detailed Benchmarks & Hardware Characterization (`v0.4.1`)

## Verified Environment & Measured Hardware Ceilings

- **GPU:** 1× Moore Threads MTT S4000 (`mp_22`, 56 MPs, `warp_size=128`, `smemPerMP=72 KB`, `regsPerMP=128K`, 48 GB VRAM)
- **Software stack:** MUSA Toolkit `5.2.0` (`mcc 5.2.0`, `muDNN 3.4.0`), `torch 2.11.0.post1`, `torch_musa 2.11.0.post1+b431668`, `triton 3.2.0`
- **Measured hardware ceilings:**
  - HBM bandwidth (`copy_512MB`): **715.9 GB/s** (`triton` elementwise: **711.4 GB/s** = 99.4% peak)
  - FP32 GEMM (`allow_tf32=False`, default): **13.6–13.9 TFLOPS**
  - FP32 GEMM (`allow_tf32=True`): **38.4 TFLOPS** (**2.8×**)
  - FP16 / BF16 GEMM (`4096³`): **71.2 / 73.5 TFLOPS**
  - Raw register-resident `IMMA m32n32k32` INT8 peak: **163.56 TOPS**

---

## Micro-Benchmarks (`benchmarks/bench_ops.py`, BF16 unless noted)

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

---

## End-to-End Workloads (`benchmarks/bench_e2e.py`)

| Workload | Baseline | `s4000-ops v0.3.0` | Speedup / Memory |
|---|---:|---:|---:|
| Skewed **MoE LLM layer** (`E=64, top_k=8, d=2048, inter=1024`) | 10.75 ms | **4.45 ms** | **2.42×** |
| **Llama-3-8B layer decode** (`B=8, Sk=4096`, BF16 / W8A16) | 3.77 ms | **1.68 ms (BF16)** / **2.31 ms (W8A16)** | **2.25×** / **1.63×** |
| **Llama-3-8B layer decode** (`B=1, Sk=4096`, W4A16 / W8A16 / BF16) | 1.57 ms | **0.75 ms (W4A16)** / **0.80 ms (W8A16)** / **1.02 ms (BF16)** | **2.08×** / **1.97×** / **1.54×** |
| Mini **DiT inference** (4B, `d=1152, h=16, d_head=72, 32×32, B=4`) | 44.11 ms | **21.48 ms** | **2.05×** |
| Mini **DiT train** fwd+bwd (same config) | 94.09 ms | **69.54 ms** | **1.35×** |
| Mini **LLM train** (4L, `d=1024`, GQA 16/4, `V=32K, B=2, S=1024`, +AdamW) | 46.06 ms (44.5K tok/s, 1326 MB) | **35.48 ms (57.7K tok/s, 1024 MB)** | **1.30×** (`-302 MB` VRAM) |
| **128K-vocab LM Head + CE train** (`M=8192, H=4096, V=128256`) | 357.76 ms (**7078 MB**) | **364.07 ms (2634 MB)** | **-4.44 GB VRAM (-63%)** |

---

## Architecture Notes & Scope Boundaries

- **Sub-warp shuffle behavior on `mp_22`**: `__shfl_down_sync` operates on 32-lane sub-warps inside the 128-lane wavefront (offsets `>= 32` wrap mod 32). All native kernels either use zero-barrier 32-lane sub-warps directly (`w4a16_int4`) or combine 32-lane shuffle with 4-way shared-memory reduction.
- **Triton `tl.dot` on `mp_22`**: `en_wmma` defaults to `False` in `triton 3.2.0` (`0.33–1.50 TFLOPS`). Passing `en_wmma=True` enables WMMA TensorCores for GQA `flash_decode` and batched `W8A16`/`W4A16` decode; INT8 TensorCores use native `mcc` `IMMA` C++ kernels because INT8 `tl.dot` hits a Triton compiler error.
- **Batched quantized decode (`M=2..64`)**: `w8a16_int8` and `w8a16_fp8` dispatch to fused `en_wmma=True` Triton kernels (`0.217 ms` at `M=8` vs `0.63 ms` dequant+mm), while `w4a16_int4` uses zero-barrier sub-warp GEMV for `M=1..8` and interleaved `en_wmma=True` Triton for `M=9..64`.
- **`torch._weight_int4pack_mm`**: Uses an opaque `mp_31+` layout and is left unhooked in `patch()`; use `quantize_int4_groupwise` + `w4a16_int4_linear` directly on `mp_22`.
- **`EFFICIENT_ATTENTION` $O(N)$ memory verification**: On `B=2, H=8, S=2048, D=64` (`bf16`, causal), `sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])` allocates **4.2 MB** peak delta via Triton online-softmax vs **142.6 MB** for `SDPBackend.MATH` (34× lower peak activation memory).
