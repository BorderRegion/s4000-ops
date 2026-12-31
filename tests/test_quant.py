"""Quantization operator tests: INT8 IMMA, W8A8, W8A16 INT8/FP8, scaled_mm, W4A16 INT4."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import s4000_ops
from conftest import DEVICE, check_close


@pytest.mark.parametrize("shape", [(128, 128, 128), (127, 313, 509), (256, 512, 256), (33, 67, 99)])
def test_quant_int8_imma_exact(shape):
    torch.manual_seed(11)
    M, K, N = shape
    a = torch.randint(-64, 64, (M, K), dtype=torch.int8)
    b = torch.randint(-64, 64, (N, K), dtype=torch.int8)
    ref = torch.mm(a.float(), b.float().t()).to(torch.int32)
    out = s4000_ops.int8_mm(a.to(DEVICE), b.to(DEVICE).t())
    assert torch.equal(out.cpu(), ref), f"int8_mm mismatch for {shape}: max_diff={(out.cpu()-ref).abs().max().item()}"

    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, torch.bfloat16))
    y = s4000_ops.int8_w8a8_linear(x.to(DEVICE, torch.bfloat16), wq, ws, bias=bias.to(DEVICE, torch.bfloat16))
    check_close(y, F.linear(x, w, bias), torch.bfloat16, tag=f"w8a8_{shape}")


@pytest.mark.parametrize("shape", [(128, 16, 128), (128, 48, 128), (128, 15, 128), (256, 33, 256), (256, 256, 256)])
@pytest.mark.parametrize("out_dt", [torch.bfloat16, torch.float16, torch.float32])
def test_int8_imma_edge_k_and_dtypes(shape, out_dt):
    torch.manual_seed(31)
    M, K, N = shape
    a = torch.randint(-64, 64, (M, K), dtype=torch.int8)
    b = torch.randint(-64, 64, (N, K), dtype=torch.int8)
    ref = torch.mm(a.float(), b.float().t()).to(torch.int32)
    out = s4000_ops.int8_mm(a.to(DEVICE), b.to(DEVICE).t())
    assert torch.equal(out.cpu(), ref), f"int8_mm mismatch for {shape}"

    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    xq, xs = s4000_ops.quantize_int8_per_row(x.to(DEVICE, out_dt))
    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, out_dt))
    y = s4000_ops.int8_w8a8_linear(
        x.to(DEVICE, out_dt), wq, ws, bias=bias.to(DEVICE, out_dt),
        x_q=xq, x_scale=xs, out_dtype=out_dt,
    )
    ref_q = (
        torch.mm(xq.cpu().float(), wq.cpu().float().t())
        * xs.cpu().float().unsqueeze(1)
        * ws.cpu().float().unsqueeze(0)
        + bias.float()
    )
    check_close(y, ref_q, out_dt, tag=f"w8a8_edge_{shape}_{out_dt}")

    y_e2e = s4000_ops.int8_w8a8_linear(
        x.to(DEVICE, out_dt), wq, ws, bias=bias.to(DEVICE, out_dt), out_dtype=out_dt,
    )
    cos = float(F.cosine_similarity(y_e2e.cpu().float().reshape(1, -1), F.linear(x, w, bias).float().reshape(1, -1)).item())
    assert cos > 0.999, f"w8a8_e2e cosine too low: {cos}"

    y_nb = s4000_ops.int8_w8a8_linear(
        x.to(DEVICE, out_dt), wq, ws, bias=None, x_q=xq, x_scale=xs, out_dtype=out_dt,
    )
    ref_q_nb = (
        torch.mm(xq.cpu().float(), wq.cpu().float().t())
        * xs.cpu().float().unsqueeze(1)
        * ws.cpu().float().unsqueeze(0)
    )
    check_close(y_nb, ref_q_nb, out_dt, tag=f"w8a8_nobias_{shape}_{out_dt}")


def test_quant_w8a16_fp8_w4a16_and_scaled_mm():
    torch.manual_seed(12)
    M, K, N = 4, 256, 512
    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    ref = F.linear(x, w, bias)

    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, torch.bfloat16))
    y_i8 = s4000_ops.w8a16_int8_linear(x.to(DEVICE, torch.bfloat16), wq, ws, bias=bias.to(DEVICE, torch.bfloat16))
    check_close(y_i8, ref, torch.bfloat16, tag="w8a16_int8_decode")

    for fp8_dt in [torch.float8_e4m3fn, torch.float8_e5m2]:
        w_f8 = w.to(fp8_dt).to(DEVICE)
        ws_f8 = torch.ones(N, device=DEVICE, dtype=torch.float32)
        y_f8 = s4000_ops.w8a16_fp8_linear(x.to(DEVICE, torch.bfloat16), w_f8, ws_f8, bias=bias.to(DEVICE, torch.bfloat16))
        check_close(y_f8, F.linear(x, w.to(fp8_dt).float(), bias), torch.bfloat16, tag=f"w8a16_{fp8_dt}")

    a8 = x.to(torch.float8_e4m3fn).to(DEVICE)
    b8 = w.to(torch.float8_e4m3fn).to(DEVICE).t()
    sa = torch.tensor(1.0, device=DEVICE)
    sb = torch.tensor(1.0, device=DEVICE)
    y_smm = s4000_ops.scaled_mm_mp22(a8, b8, sa, sb, out_dtype=torch.bfloat16)
    check_close(
        y_smm,
        torch.mm(x.to(torch.float8_e4m3fn).float(), w.to(torch.float8_e4m3fn).float().t()),
        torch.bfloat16,
        tag="scaled_mm_mp22",
    )

    for sym in [True, False]:
        wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, torch.bfloat16), group_size=128, symmetric=sym)
        y_i4 = s4000_ops.w4a16_int4_linear(
            x.to(DEVICE, torch.bfloat16), wp, sc, zr, group_size=128, bias=bias.to(DEVICE, torch.bfloat16)
        )
        w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, 128, torch.float32).cpu()
        check_close(y_i4, F.linear(x, w_dq, bias), torch.bfloat16, tag=f"w4a16_sym{sym}_decode")


def test_w4a16_prefill_triton_dequant():
    torch.manual_seed(26)
    x = torch.randn(32, 256) * 0.2
    w = torch.randn(512, 256) * 0.2
    for sym in [True, False]:
        wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, torch.bfloat16), group_size=128, symmetric=sym)
        y = s4000_ops.w4a16_int4_linear(x.to(DEVICE, torch.bfloat16), wp, sc, zr, group_size=128)
        w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, 128, torch.float32).cpu()
        check_close(y, F.linear(x, w_dq), torch.bfloat16, tag=f"w4a16_prefill_sym{sym}")


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("M,gs,sym", [(1, 128, True), (1, 64, False), (5, 128, False), (8, 128, True)])
def test_w4a16_int4_subwarp_all_dtypes(dt, M, gs, sym):
    torch.manual_seed(32)
    K, N = 512, 384
    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, dt), group_size=gs, symmetric=sym)
    y = s4000_ops.w4a16_int4_linear(x.to(DEVICE, dt), wp, sc, zr, group_size=gs, bias=bias.to(DEVICE, dt))
    w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, gs, torch.float32).cpu()
    check_close(y, F.linear(x, w_dq, bias), dt, tag=f"w4a16_subwarp_{dt}_m{M}_g{gs}_s{sym}")


@pytest.mark.parametrize("M", [1, 5, 8, 16, 24])
def test_w8a16_multi_row_decode(M):
    torch.manual_seed(33)
    K, N = 512, 384
    x = torch.randn(M, K) * 0.2
    w = torch.randn(N, K) * 0.2
    bias = torch.randn(N) * 0.05
    wq, ws = s4000_ops.quantize_int8_per_row(w.to(DEVICE, torch.bfloat16))
    y_i8 = s4000_ops.w8a16_int8_linear(x.to(DEVICE, torch.bfloat16), wq, ws, bias=bias.to(DEVICE, torch.bfloat16))
    check_close(y_i8, F.linear(x, w, bias), torch.bfloat16, tag=f"w8a16_i8_m{M}")
    for fp8_dt in [torch.float8_e4m3fn, torch.float8_e5m2]:
        wf8 = w.to(fp8_dt).to(DEVICE)
        ws8 = torch.ones(N, device=DEVICE, dtype=torch.float32)
        y_f8 = s4000_ops.w8a16_fp8_linear(x.to(DEVICE, torch.bfloat16), wf8, ws8, bias=bias.to(DEVICE, torch.bfloat16))
        check_close(y_f8, F.linear(x, w.to(fp8_dt).float(), bias), torch.bfloat16, tag=f"w8a16_{fp8_dt}_m{M}")
    for sym in [True, False]:
        wp, sc, zr = s4000_ops.quantize_int4_groupwise(w.to(DEVICE, torch.bfloat16), group_size=128, symmetric=sym)
        y_i4 = s4000_ops.w4a16_int4_linear(
            x.to(DEVICE, torch.bfloat16), wp, sc, zr, group_size=128, bias=bias.to(DEVICE, torch.bfloat16)
        )
        w_dq = s4000_ops.ops.quant._dequant_int4_weight(wp, sc, zr, 128, torch.float32).cpu()
        check_close(y_i4, F.linear(x, w_dq, bias), torch.bfloat16, tag=f"w4a16_m{M}_sym{sym}")
