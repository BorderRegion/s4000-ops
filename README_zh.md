<div align="center">

# s4000-ops

**面向摩尔线程 MTT S4000 (`mp_22`) 的 PyTorch 算子修复、缺失补全与 MUSA C++ / Triton 融合加速库**

[![Version](https://img.shields.io/badge/version-0.4.1-blue.svg)](CHANGELOG.md)
[![Target](https://img.shields.io/badge/MUSA-MTT%20S4000%20(mp__22)-0D9488.svg)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20torch__musa-EE4C2C.svg)](#安装)
[![Tests](https://img.shields.io/badge/tests-152%20passed-059669.svg)](tests/)
[![License](https://img.shields.io/badge/License-MITNC--1.1-4F46E5.svg)](LICENSE)

[English](README.md) | **简体中文**

</div>

---

`s4000-ops` 是专为 **MTT S4000 (`mp_22`)** 单卡 **LLM / MoE / DiT** 训练与推理打造的轻量级独立 PyTorch 算子包。它修复了 `torch_musa` 中已确认的精度与崩溃问题，补齐了 `mp_22` 缺失的低比特量化、MLA/滑窗/解码注意力与 MoE 算子，并支持一行可逆 `s4000_ops.patch()` 无侵入接入。

## 性能一览

![s4000-ops v0.4.1 Benchmarks](docs/benchmarks.png)

> 实测环境：单卡 MTT S4000（48 GB, 56 MPs）、MUSA Toolkit `5.2.0`、`torch 2.11.0`、`torch_musa 2.11.0`、`triton 3.2.0`。所有算子均通过 CPU FP32/FP64 严格精度与反向梯度校验（`152/152` 项通过）。完整测试数据与硬件实测上限见 [docs/benchmarks.md](docs/benchmarks.md)。

## 核心修复与能力

| 模块 | MTT S4000 (`mp_22`) 原生痛点 | `s4000-ops` 解决方案 |
|---|---|---|
| **INT8 与整数矩阵乘** | `torch._int_mm` 仅 0.56 TOPS；`torch.matmul`/`mm`/`bmm` 在 `int8`/`uint8`/`int16`/`int32`/`int64` 上报错 | 原生 `IMMA m32n32k32` MUSA C++ 核（**79.5 TOPS / 142×**，W8A8 比 BF16 快 **1.18×**）+ 全 5 种整数类型精确 `int_matmul`/`mm`/`bmm` |
| **FP8 与 INT4** | `_scaled_mm` / `_weight_int4pack_mm` 在 `arch < 310` 报错；`fp8.to(bf16)` 静默输出 `NaN` | 纯位运算 FP8 解码、`scaled_mm_mp22`、`w8a16_int8` / `w8a16_fp8`、无屏障子 warp `w4a16_int4`（`B=1` 比 BF16 快 **1.79×**） |
| **数值修复、FP64 与 Linalg** | `SELU`/`CELU` 算错；`irfft`/`hfft` 误差 `0.047`；`argsort(stable=True)` 并列乱序且 `fp64` 崩溃；40+ 项 `fp64` 算子及 `fp32/fp64` `pinv`/`matrix_rank` 报错 | 精确 Triton `selu`/`celu`、Hermitian `irfft`/`hfft`（`<1e-7`）、全 GPU 稳定 `sort`/`argsort`、原生 `fp64` 数学/矩阵乘/`einsum`/`linear`/规约（`<1e-14`）及纯 GPU `pinv`/`matrix_rank`/`slogdet`/`matrix_exp` |
| **损失与显存** | FP16 `cross_entropy` 在 `label_smoothing > 0` 时前向溢出为 `+inf` | 零同步 FP32 累加 Triton `cross_entropy`（**1.54×–3.14×**）+ 分块 `fused_linear_cross_entropy`（128K 词表训练 **省 63% 显存**） |
| **注意力** | MLA (`Dq != Dv`) 崩溃；`EFFICIENT_ATTENTION` 与 `D>128` `FLASH_ATTENTION` 报错；GQA 解码仅 33 GB/s；varlen FA 参数错位 | 真正 $O(N)$ 显存在线 Softmax 承接 `EFFICIENT_ATTENTION`（`S=2048` 峰值 **4.2 MB vs Math 142.6 MB**）与 `D>128` `FLASH_ATTENTION`、V-pad MLA（**3.1×–4.6×**）、GQA `flash_decode_gqa`（**3.6×–5.7×**） |
| **MoE** | `F.grouped_mm` 反向崩溃且 `E=64` 前向仅 1.7 TFLOPS | 均匀零拷贝 `bmm`（**9.18×**）与偏斜单次启动 Triton pad/unpad + `bmm`（**4.39×**），完整支持反向、空专家与融合路由 |
| **LLM / DiT** | Norm、RoPE、激活未融合；FP32 `conv2d` 忽略 `cudnn.allow_tf32=False` | 连续 `bhsd` RoPE（**9.69×**）、`qk_norm_rope`（**7.88×**）、`adaln_modulate`（**2.44×**）、`swiglu`/`geglu`（97% HBM 带宽）、`conv2d_fp32_ieee` |
| **优化器** | `torch.optim.AdamW(fused=True)` 在 MUSA 上报错 | 单次启动多张量 `uint4` MUSA C++ `S4000FusedAdamW`（**614 GB/s = 2.24×** vs `torch_musa.optim.FusedAdamW`） |

## 安装

依赖已安装 `torch`、`torch_musa`、`triton` 与 MUSA Toolkit（需 `mcc` 编译原生 `mp_22` 扩展；也可设 `S4000_OPS_DISABLE_NATIVE=1` 仅使用 Triton 核）。

```bash
git clone https://github.com/BorderRegion/s4000-ops.git
cd s4000-ops
pip install --no-build-isolation --no-deps -e .
```

## 快速开始

```python
import torch
import s4000_ops

# 一键可逆补丁：自动接管 cross_entropy, rms_norm, layer_norm, selu/celu,
# irfft/hfft, stable sort/argsort, sdpa（真 O(N) EFFICIENT 与 D>128 FLASH）,
# grouped_mm, _int_mm, 整数 matmul/mm/bmm, _scaled_mm, 40+ 项 FP64/linalg 算子与 AdamW(fused=True)
s4000_ops.patch(
    enable_tf32=False,      # 设为 True 可开启 2.8x FP32 GEMM（默认关闭以保持 IEEE FP32）
    strict_fp32_conv=False, # 设为 True 在 cudnn.allow_tf32=False 时强制 IEEE FP32 conv2d
)

# 可选生态轻适配（未安装对应库时安全跳过）
s4000_ops.patch_transformers()
s4000_ops.patch_diffusers()
```

完整示例见 [examples/quickstart_patch.py](examples/quickstart_patch.py) 与 [examples/quant_decode.py](examples/quant_decode.py)。

## API 总览

- **补丁与适配：** `patch`, `unpatch`, `is_patched`, `patched_context`, `patch_transformers`, `patch_diffusers`
- **归一化与 DiT：** `rms_norm`, `add_rms_norm`, `layer_norm`, `adaln_modulate`, `adaln_zero_gate_residual`, `group_norm_silu`, `conv2d_fp32_ieee`, `patchify_2d`, `unpatchify_2d`
- **激活与 RoPE：** `selu`, `celu`, `swiglu`, `swiglu_packed`, `geglu`, `geglu_packed`, `build_rope_cache_nd`, `apply_rope`, `rope_1d`, `rope_2d`, `rope_3d`, `qk_norm_rope`
- **兼容修复、FFT、排序、FP64 与 Linalg：** `irfft`, `hfft`, `irfft2`, `irfftn`, `hfft2`, `hfftn`, `stable_sort`, `stable_argsort`, `int_matmul`, `int_mm`, `int_bmm`, `fp64_unary`, `fp64_bmm`, `fp64_matmul`, `fp64_addmm`, `fp64_baddbmm`, `fp64_linear`, `fp64_einsum`, `fp64_argmax`, `fp64_argmin`, `fp64_topk`, `fp64_logsumexp`, `fp64_slogdet`, `fp64_matrix_exp`, `linalg_pinv`, `linalg_matrix_rank`
- **注意力：** `sdpa_s4000`, `flash_decode_gqa`, `mla_attention`, `sliding_window_attention`, `flash_attention_triton_fwd`, `tiled_attention_forward`, `varlen_paged_attention`
- **损失、MoE 与训练：** `cross_entropy`, `fused_linear_cross_entropy`, `moe_topk_softmax`, `moe_permute`, `moe_unpermute`, `grouped_mm`, `fused_lora_linear`, `S4000FusedAdamW`
- **低比特量化：** `quantize_int8_per_row`, `int8_mm`, `int8_w8a8_linear`, `w8a16_int8_linear`, `w8a16_fp8_linear`, `scaled_mm_mp22`, `quantize_int4_groupwise`, `pack_int4_weight`, `w4a16_int4_linear`

## 仓库结构

```text
s4000-ops/
├── s4000_ops/          # 核心包（Triton ops/、原生 MUSA csrc/、patch.py、adapters.py）
├── tests/              # 模块化 CPU FP32/FP64 前反向严格校验套件（152 项测试）
├── benchmarks/         # 微基准、端到端 LLM/MoE/DiT 基准与图表生成脚本
├── examples/           # 一键补丁与低比特解码最小示例
└── docs/               # 汇总性能图（benchmarks.png）与完整明细表（benchmarks.md）
```

## 验证与基准

```bash
pytest
python benchmarks/bench_ops.py
python benchmarks/bench_e2e.py
```

## 适用边界与许可

- 聚焦 **MTT S4000 (`mp_22`)** 单卡 PyTorch 算子正确性与性能（不包含多卡通信 / MCCL）。
- 明确不在本包范围内：第三方预编译 C++ ABI 轮子环境问题（`flashinfer`、`torchaudio`、`torchvision.ops`），以及 `SDPBackend.FLASH_ATTENTION` 下的 `FP32` 输入（与 CUDA FlashAttention 一致，仅支持 `fp16`/`bf16`；`FP32` $O(N)$ 显存注意力请使用 `SDPBackend.EFFICIENT_ATTENTION`）。
- 采用 [MIT + No Capture License (MITNC-1.1)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.1`），属于源代码可用（Source-Available）协议，非 OSI 开源协议。
