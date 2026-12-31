#!/usr/bin/env python3
"""Minimal W8A8 (IMMA), W8A16 (INT8/FP8), and W4A16 (INT4) example on MTT S4000."""

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

import s4000_ops


def main() -> None:
    device = torch.device("musa:0")
    K, N = 4096, 11008
    w = torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02

    # Prefill W8A8 via native mp_22 IMMA TensorCore (1.18x faster than BF16 F.linear at M=2048)
    x_prefill = torch.randn(256, K, device=device, dtype=torch.bfloat16) * 0.1
    wq_i8, ws_i8 = s4000_ops.quantize_int8_per_row(w)
    y_w8a8 = s4000_ops.int8_w8a8_linear(x_prefill, wq_i8, ws_i8)

    # Decode (B=1) via W8A16-INT8, W8A16-FP8, and zero-barrier sub-warp W4A16-INT4
    x_decode = torch.randn(1, K, device=device, dtype=torch.bfloat16) * 0.1
    ref = F.linear(x_decode, w)

    y_w8a16 = s4000_ops.w8a16_int8_linear(x_decode, wq_i8, ws_i8)

    w_fp8 = w.cpu().to(torch.float8_e4m3fn).to(device)
    ws_fp8 = torch.ones(N, device=device, dtype=torch.float32)
    y_fp8 = s4000_ops.w8a16_fp8_linear(x_decode, w_fp8, ws_fp8)

    wp_i4, sc_i4, zp_i4 = s4000_ops.quantize_int4_groupwise(w, group_size=128, symmetric=True)
    y_w4a16 = s4000_ops.w4a16_int4_linear(x_decode, wp_i4, sc_i4, zp_i4, group_size=128)

    for name, out in [("W8A16-INT8", y_w8a16), ("W8A16-FP8", y_fp8), ("W4A16-INT4", y_w4a16)]:
        cos = F.cosine_similarity(out.float(), ref.float(), dim=-1).item()
        print(f"{name:12s} | shape={tuple(out.shape)} | cosine vs BF16={cos:.6f}")
    print(f"W8A8 prefill | shape={tuple(y_w8a8.shape)}")


if __name__ == "__main__":
    main()
