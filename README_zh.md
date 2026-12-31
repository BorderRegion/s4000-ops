<div align="center">

# s4000-ops

**面向摩尔线程 MTT S4000 (`mp_22`) 的 PyTorch 算子修复、缺失补全与 MUSA C++ / Triton 融合加速库**

[![Version](https://img.shields.io/badge/version-0.3.0-blue.svg)](CHANGELOG.md)
[![Target](https://img.shields.io/badge/MUSA-MTT%20S4000%20(mp__22)-0D9488.svg)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20%2B%20torch__musa-EE4C2C.svg)](#安装)
[![Tests](https://img.shields.io/badge/tests-111%20passed-059669.svg)](tests/test_all_ops.py)
[![License](https://img.shields.io/badge/License-MITNC--1.1-4F46E5.svg)](LICENSE)

[English](README.md) | **简体中文**

</div>

---

`s4000-ops` 是专为 **MTT S4000 (`mp_22`)** 单卡 **LLM / MoE / DiT** 训练与推理打造的轻量级独立 PyTorch 算子包。它修复了 `torch_musa` 中已确认的精度与崩溃问题，补齐了 `mp_22` 缺失的低比特量化、MLA/滑窗/解码注意力与 MoE 算子，并支持一行可逆 `s4000_ops.patch()` 无侵入接入。

## 性能一览

![s4000-ops v0.3.0 Benchmarks](assets/benchmarks.png)

> 实测环境：单卡 MTT S4000（48 GB, 56 MPs）、MUSA Toolkit `5.2.0`、`torch 2.11.0`、`torch_musa 2.11.0`、`triton 3.2.0`。所有算子均通过 CPU FP32/FP64 严格精度与反向梯度校验（`111/111` 项通过）。完整测试数据与硬件实测上限见 [docs/benchmarks.md](docs/benchmarks.md)。

## 核心修复与能力

| 模块 | MTT S4000 (`mp_22`) 原生痛点 | `s4000-ops` 解决方案 |
|---|---|---|
| **INT8 W8A8** | `torch._int_mm` 仅 0.56 TOPS（`mublas` 不支持 INT8） | 原生 `IMMA m32n32k32` MUSA C++ 核（**79.5 TOPS / 142×**）；端到端 `int8_w8a8_linear` 比原生 BF16 `F.linear` 快 **1.18×** |
| **FP8 与 INT4** | `_scaled_mm` / `_weight_int4pack_mm` 在 `arch < 310` 报错；`fp8.to(bf16)` 静默输出 `NaN` | 纯位运算 FP8 解码、`scaled_mm_mp22`、`w8a16_int8` / `w8a16_fp8`、无屏障子 warp `w4a16_int4`（`B=1` 比 BF16 快 **1.79×**） |
| **损失与显存** | FP16 `cross_entropy` 在 `label_smoothing > 0` 时前向溢出为 `+inf` | 零同步 FP32 累加 Triton `cross_entropy`（**1.54×–3.14×**）+ 分块 `fused_linear_cross_entropy`（128K 词表训练 **省 63% 显存**） |
| **注意力** | MLA (`Dq != Dv`) 崩溃；`EFFICIENT_ATTENTION` 报错；GQA 解码仅 33 GB/s；varlen FA 参数错位 | V-pad MLA（**3.1×–4.6×**）、`en_wmma=True` 分组 `flash_decode_gqa`（**3.6×–5.7×**）、安全封装 `varlen_paged_attention`、滑窗与 `sdpa_kernel` 重定向 |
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

# 一键可逆补丁：自动接管 cross_entropy, rms_norm, layer_norm, sdpa,
# sdpa_kernel, grouped_mm, _int_mm, _scaled_mm 与 AdamW(fused=True)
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
- **激活与 RoPE：** `swiglu`, `swiglu_packed`, `geglu`, `geglu_packed`, `build_rope_cache_nd`, `apply_rope`, `rope_1d`, `rope_2d`, `rope_3d`, `qk_norm_rope`
- **注意力：** `sdpa_s4000`, `flash_decode_gqa`, `mla_attention`, `sliding_window_attention`, `flash_attention_triton_fwd`, `tiled_attention_forward`, `varlen_paged_attention`
- **损失、MoE 与训练：** `cross_entropy`, `fused_linear_cross_entropy`, `moe_topk_softmax`, `moe_permute`, `moe_unpermute`, `grouped_mm`, `fused_lora_linear`, `S4000FusedAdamW`
- **低比特量化：** `quantize_int8_per_row`, `int8_mm`, `int8_w8a8_linear`, `w8a16_int8_linear`, `w8a16_fp8_linear`, `scaled_mm_mp22`, `quantize_int4_groupwise`, `pack_int4_weight`, `w4a16_int4_linear`

## 仓库结构

```text
s4000-ops/
├── s4000_ops/          # 核心包（Triton 算子、MUSA C++ csrc/、补丁层与生态适配）
├── tests/              # CPU FP32/FP64 前反向严格校验套件（111 项测试）
├── benchmarks/         # 微基准、端到端 LLM/MoE/DiT 基准与图表生成脚本
├── examples/           # 一键补丁与低比特解码最小可运行示例
├── docs/               # 完整基准明细表与硬件实测报告
└── assets/             # 汇总性能图表
```

## 验证与基准

```bash
pytest -v tests/test_all_ops.py
python benchmarks/bench_ops.py
python benchmarks/bench_e2e.py
```

## 适用边界与许可

- 聚焦 **MTT S4000 (`mp_22`)** 单卡计算与显存效率（不包含多卡通信 / MCCL）。
- 采用 [MIT + No Capture License (MITNC-1.1)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.1`），属于源代码可用（Source-Available）协议，非 OSI 开源协议。
