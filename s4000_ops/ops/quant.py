"""Quantization operators for MTT S4000 (mp_22): INT8 W8A8/W8A16, FP8 W8A16/fallback, INT4 W4A16.

Audit-driven design:
  - torch._int_mm runs at 0.56 TOPS on MTT S4000 (130x slower than BF16), and mublas/mublasLt
    INT8 return MUBLAS_STATUS_NOT_SUPPORTED (8), YET mp_22 hardware has native
    __musa_imma_m32n32k32_mma TensorCore instructions!
    -> int8_mm / int8_w8a8_linear route to our native mp_22 IMMA MUSA C++ kernel.
  - torch._scaled_mm (FP8) crashes on arch < 310 (no native FP8 TensorCore on mp_22).
    -> scaled_mm_mp22 provides non-crashing compatibility; w8a16_fp8_linear gives fast
       Triton register-dequant GEMV for decode (2x weight bandwidth reduction!).
  - torch._weight_int4pack_mm crashes on arch < 310.
    -> w4a16_int4_linear provides Triton fused INT4 unpack + group-wise dequant GEMV for decode
       (4x weight memory reduction!) and fast dequant+mublas linear for large M.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .._ext import get_native_ext
from ..utils import pick_num_warps


# ---------------------------------------------------------------------------
# 1. INT8 per-row quantization & W8A8 GEMM (native mp_22 IMMA!)
# ---------------------------------------------------------------------------

@triton.jit
def _quant_int8_row_kernel(
    X_ptr,
    Q_ptr,
    SCALE_ptr,
    stride_x,
    stride_q,
    K,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = X_ptr + row * stride_x
    q_row = Q_ptr + row * stride_q
    amax = 0.0
    for start in range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K
        x = tl.load(x_row + offs, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    scale = tl.where(amax > 0.0, amax / 127.0, 1.0)
    inv_scale = 1.0 / scale
    tl.store(SCALE_ptr + row, scale)
    for start in range(0, K, BLOCK_K):
        offs = start + tl.arange(0, BLOCK_K)
        m = offs < K
        x = tl.load(x_row + offs, mask=m, other=0.0).to(tl.float32)
        v = x * inv_scale
        q = tl.where(v >= 0.0, (v + 0.5).to(tl.int32), (v - 0.5).to(tl.int32))
        q = tl.minimum(tl.maximum(q, -127), 127).to(tl.int8)
        tl.store(q_row + offs, q, mask=m)


def quantize_int8_per_row(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization -> (x_q [M, K] int8, scale [M] fp32)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    if x.device.type != "musa":
        amax = x2d.float().abs().amax(dim=-1)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        q = (x2d.float() / scale.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
        return q.view(orig_shape), scale.view(orig_shape[:-1])
    q = torch.empty_like(x2d, dtype=torch.int8)
    scale = torch.empty(M, device=x.device, dtype=torch.float32)
    block_k = min(4096, max(128, triton.next_power_of_2(K)))
    try:
        _quant_int8_row_kernel[(M,)](
            x2d, q, scale, x2d.stride(0), q.stride(0), K,
            BLOCK_K=block_k, num_warps=pick_num_warps(block_k),
        )
    except Exception:
        amax = x2d.float().abs().amax(dim=-1)
        scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        q = (x2d.float() / scale.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return q.view(orig_shape), scale.view(orig_shape[:-1])


def int8_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fast INT8 x INT8 -> INT32 matmul using native mp_22 IMMA TensorCore instructions."""
    assert a.dtype == torch.int8 and b.dtype == torch.int8
    assert a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[0]
    if a.device.type == "musa":
        ext = get_native_ext()
        if ext is not None:
            # Fast path when b is transposed view of contiguous (N, K) weight matrix
            if b.stride(0) == 1 and b.stride(1) == b.shape[0]:
                w_nk = b.t().contiguous()
                return ext.int8_gemm_nt(a.contiguous(), w_nk)
            # General row-major (K, N): transpose to (N, K)
            return ext.int8_gemm_nt(a.contiguous(), b.t().contiguous())
    return torch._int_mm(a, b)


def int8_w8a8_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    x_q: Optional[torch.Tensor] = None,
    x_scale: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """W8A8 INT8 linear: y = (x_q @ w_q^T) * x_scale[:,None] * w_scale[None,:] + bias."""
    if out_dtype is None:
        out_dtype = x.dtype if x.is_floating_point() else torch.bfloat16
    orig_shape = x.shape
    K = orig_shape[-1]
    N = w_q.shape[0]
    if x_q is None or x_scale is None:
        x_q, x_scale = quantize_int8_per_row(x.reshape(-1, K))
    else:
        x_q = x_q.reshape(-1, K)
        x_scale = x_scale.reshape(-1)
    M = x_q.shape[0]
    ws = w_scale.reshape(-1).float().contiguous()
    if ws.numel() == 1:
        ws = ws.expand(N).contiguous()
    if x.device.type == "musa":
        ext = get_native_ext()
        if ext is not None and out_dtype in (torch.bfloat16, torch.float16, torch.float32):
            bias_f = bias.float().contiguous() if bias is not None else torch.empty(0, device=x.device, dtype=torch.float32)
            out = ext.int8_linear_nt(
                x_q.contiguous(), w_q.contiguous(),
                x_scale.float().contiguous(), ws,
                bias_f, out_dtype,
            )
            return out.view(*orig_shape[:-1], N)
    # Fallback
    acc = torch.mm(x_q.float(), w_q.float().t())
    acc = acc * x_scale.float().unsqueeze(1) * ws.unsqueeze(0)
    if bias is not None:
        acc = acc + bias.float()
    return acc.to(out_dtype).view(*orig_shape[:-1], N)


# ---------------------------------------------------------------------------
# 2. W8A16 INT8 Weight-Only Linear (Triton GEMV for decode + dequant-mm for prefill)
# ---------------------------------------------------------------------------

@triton.jit
def _w8a16_int8_gemv_kernel(
    X_ptr,
    WQ_ptr,
    WS_ptr,
    BIAS_ptr,
    Y_ptr,
    N,
    K,
    GROUP_SIZE,
    PER_GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pn = tl.program_id(0)
    m_row = tl.program_id(1)
    n_offs = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    nm = n_offs < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    x_base = X_ptr + m_row * K
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        km = k_offs < K
        x = tl.load(x_base + k_offs, mask=km, other=0.0).to(tl.float32)
        wq = tl.load(
            WQ_ptr + n_offs[:, None] * K + k_offs[None, :],
            mask=nm[:, None] & km[None, :],
            other=0,
        ).to(tl.float32)
        if PER_GROUP:
            g_idx = k0 // GROUP_SIZE
            num_groups = tl.cdiv(K, GROUP_SIZE)
            sc = tl.load(WS_ptr + n_offs * num_groups + g_idx, mask=nm, other=0.0).to(tl.float32)
            acc += tl.sum(wq * x[None, :], axis=1) * sc
        else:
            acc += tl.sum(wq * x[None, :], axis=1)
    if not PER_GROUP:
        sc = tl.load(WS_ptr + n_offs, mask=nm, other=0.0).to(tl.float32)
        acc = acc * sc
    if HAS_BIAS:
        acc += tl.load(BIAS_ptr + n_offs, mask=nm, other=0.0).to(tl.float32)
    tl.store(Y_ptr + m_row * N + n_offs, acc.to(Y_ptr.dtype.element_ty), mask=nm)


def _dequant_int8_weight(w_q: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype, group_size: int) -> torch.Tensor:
    N, K = w_q.shape
    if group_size > 0 and w_scale.ndim == 2:
        G = w_scale.shape[1]
        pad = G * group_size - K
        wf = w_q.to(dtype)
        if pad > 0:
            wf = F.pad(wf, (0, pad))
        wf = (wf.view(N, G, group_size) * w_scale.to(dtype).unsqueeze(-1)).view(N, G * group_size)
        return wf[:, :K]
    return w_q.to(dtype) * w_scale.to(dtype).view(N, 1)


@triton.jit
def _w8a16_int8_wmma_kernel(
    X_ptr,
    WQ_ptr,
    WS_ptr,
    BIAS_ptr,
    Y_ptr,
    M,
    N,
    K,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = rm < M
    nm = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        km = rk < K
        x = tl.load(X_ptr + rm[:, None] * K + rk[None, :], mask=mm[:, None] & km[None, :], other=0.0)
        wq = tl.load(WQ_ptr + rn[None, :] * K + rk[:, None], mask=nm[None, :] & km[:, None], other=0).to(x.dtype)
        acc = tl.dot(x, wq, acc)
    ws = tl.load(WS_ptr + rn, mask=nm, other=0.0).to(tl.float32)
    acc = acc * ws[None, :]
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + rn, mask=nm, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    tl.store(Y_ptr + rm[:, None] * N + rn[None, :], acc.to(Y_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


def w8a16_int8_linear(
    x: torch.Tensor,
    w_q: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = -1,
) -> torch.Tensor:
    """W8A16 INT8 weight-only linear (2x smaller weights; C++ GEMV for M=1, WMMA Triton for M=2..64)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = w_q.shape[0]
    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    per_group = group_size > 0 and w_scale.ndim == 2
    if (
        x.device.type == "musa"
        and 2 <= M <= 64
        and not per_group
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        wq_c = w_q.contiguous()
        ws_c = w_scale.reshape(-1).contiguous()
        if ws_c.numel() == 1:
            ws_c = ws_c.expand(N).contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        bm = 16 if M <= 16 else 32
        has_b = bias is not None
        _w8a16_int8_wmma_kernel[(triton.cdiv(N, 64), triton.cdiv(M, bm))](
            x2d, wq_c, ws_c, bias.contiguous() if has_b else y, y,
            M, N, K, HAS_BIAS=has_b, BLOCK_M=bm, BLOCK_N=64, BLOCK_K=64,
            num_warps=2, num_stages=2, en_wmma=True,
        )
        return y.view(*orig_shape[:-1], N)
    if x.device.type == "musa" and M <= 8 and (not per_group or group_size >= 64):
        ext = get_native_ext()
        if ext is not None and (K % 16 == 0) and hasattr(ext, "w8a16_int8_gemv") and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
            empty = torch.empty(0, device=x.device, dtype=torch.float32)
            y = ext.w8a16_int8_gemv(
                x2d, w_q, w_scale, bias if bias is not None else empty,
                int(group_size if per_group else -1),
            )
            return y.view(*orig_shape[:-1], N)
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        wq_c = w_q.contiguous()
        ws_c = w_scale.contiguous()
        bk = 64 if (not per_group or group_size % 64 == 0) else 32
        bn = 8
        has_b = bias is not None
        _w8a16_int8_gemv_kernel[(triton.cdiv(N, bn), M)](
            x2d, wq_c, ws_c, bias.contiguous() if has_b else y, y,
            N, K, int(group_size if per_group else K),
            PER_GROUP=per_group, HAS_BIAS=has_b, BLOCK_N=bn, BLOCK_K=bk,
            num_warps=2,
        )
        return y.view(*orig_shape[:-1], N)
    w = _dequant_int8_weight(w_q, w_scale, x.dtype, group_size)
    return F.linear(x2d, w, bias).view(*orig_shape[:-1], N)


# ---------------------------------------------------------------------------
# 3. W8A16 FP8 Weight-Only & torch._scaled_mm Compatibility on mp_22
# ---------------------------------------------------------------------------

@triton.jit
def _fp8_e4m3_to_fp32(bits):
    # Pure bitwise decode of IEEE-like float8_e4m3fn (1 sign, 4 exp bias 7, 3 mantissa)
    u = bits.to(tl.uint32) & 0xFF
    sign = (u >> 7) & 1
    exp = (u >> 3) & 0xF
    mant = u & 0x7
    # Subnormal: (-1)^s * 2^(-6) * (mant / 8) = mant * 2^(-9)
    sub_val = mant.to(tl.float32) * (1.0 / 512.0)
    # Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8) -> exact IEEE fp32 bit construct!
    f32_exp = (exp + 120) << 23
    f32_mant = mant << 20
    norm_val = (f32_exp | f32_mant).to(tl.float32, bitcast=True)
    val = tl.where(exp == 0, sub_val, norm_val)
    return tl.where(sign != 0, -val, val)


@triton.jit
def _fp8_e5m2_to_fp32(bits):
    # Pure bitwise decode of IEEE float8_e5m2 (1 sign, 5 exp bias 15, 2 mantissa)
    u = bits.to(tl.uint32) & 0xFF
    sign = (u >> 7) & 1
    exp = (u >> 2) & 0x1F
    mant = u & 0x3
    sub_val = mant.to(tl.float32) * (1.0 / 65536.0)
    f32_exp = (exp + 112) << 23
    f32_mant = mant << 21
    norm_val = (f32_exp | f32_mant).to(tl.float32, bitcast=True)
    val = tl.where(exp == 0, sub_val, norm_val)
    return tl.where(sign != 0, -val, val)


@triton.jit
def _w8a16_fp8_gemv_kernel(
    X_ptr,
    WU8_ptr,
    WS_ptr,
    BIAS_ptr,
    Y_ptr,
    N,
    K,
    GROUP_SIZE,
    IS_E5M2: tl.constexpr,
    PER_GROUP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pn = tl.program_id(0)
    m_row = tl.program_id(1)
    n_offs = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    nm = n_offs < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    x_base = X_ptr + m_row * K
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + tl.arange(0, BLOCK_K)
        km = k_offs < K
        x = tl.load(x_base + k_offs, mask=km, other=0.0).to(tl.float32)
        raw = tl.load(
            WU8_ptr + n_offs[:, None] * K + k_offs[None, :],
            mask=nm[:, None] & km[None, :],
            other=0,
        )
        wf = _fp8_e5m2_to_fp32(raw) if IS_E5M2 else _fp8_e4m3_to_fp32(raw)
        if PER_GROUP:
            g_idx = k0 // GROUP_SIZE
            num_groups = tl.cdiv(K, GROUP_SIZE)
            sc = tl.load(WS_ptr + n_offs * num_groups + g_idx, mask=nm, other=0.0).to(tl.float32)
            acc += tl.sum(wf * x[None, :], axis=1) * sc
        else:
            acc += tl.sum(wf * x[None, :], axis=1)
    if not PER_GROUP:
        sc = tl.load(WS_ptr + n_offs, mask=nm, other=0.0).to(tl.float32)
        acc = acc * sc
    if HAS_BIAS:
        acc += tl.load(BIAS_ptr + n_offs, mask=nm, other=0.0).to(tl.float32)
    tl.store(Y_ptr + m_row * N + n_offs, acc.to(Y_ptr.dtype.element_ty), mask=nm)


@triton.jit
def _decode_fp8_kernel(
    SRC_ptr,
    DST_ptr,
    n_elements,
    IS_E5M2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    raw = tl.load(SRC_ptr + offs, mask=m, other=0)
    val = _fp8_e5m2_to_fp32(raw) if IS_E5M2 else _fp8_e4m3_to_fp32(raw)
    tl.store(DST_ptr + offs, val.to(DST_ptr.dtype.element_ty), mask=m)


def _dequant_fp8_tensor(t_fp8: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Exact bitwise FP8 (e4m3fn / e5m2) -> float decode on mp_22.

    Avoids torch_musa/muDNN bug where fp8.to(bf16/fp16) logs NOT_SUPPORTED and leaves garbage/NaNs.
    """
    if t_fp8.device.type != "musa":
        return t_fp8.to(dtype)
    src = t_fp8.view(torch.uint8).contiguous()
    dst = torch.empty(t_fp8.shape, device=t_fp8.device, dtype=dtype)
    n = src.numel()
    if n == 0:
        return dst
    block = 2048
    _decode_fp8_kernel[(triton.cdiv(n, block),)](
        src, dst, n,
        IS_E5M2=(t_fp8.dtype == torch.float8_e5m2),
        BLOCK=block, num_warps=pick_num_warps(block),
    )
    return dst


@triton.jit
def _w8a16_fp8_wmma_kernel(
    X_ptr,
    WU8_ptr,
    WS_ptr,
    BIAS_ptr,
    Y_ptr,
    M,
    N,
    K,
    IS_E5M2: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = rm < M
    nm = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        km = rk < K
        x = tl.load(X_ptr + rm[:, None] * K + rk[None, :], mask=mm[:, None] & km[None, :], other=0.0)
        raw = tl.load(WU8_ptr + rn[None, :] * K + rk[:, None], mask=nm[None, :] & km[:, None], other=0)
        wf = (_fp8_e5m2_to_fp32(raw) if IS_E5M2 else _fp8_e4m3_to_fp32(raw)).to(x.dtype)
        acc = tl.dot(x, wf, acc)
    ws = tl.load(WS_ptr + rn, mask=nm, other=0.0).to(tl.float32)
    acc = acc * ws[None, :]
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + rn, mask=nm, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    tl.store(Y_ptr + rm[:, None] * N + rn[None, :], acc.to(Y_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


def w8a16_fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    group_size: int = -1,
) -> torch.Tensor:
    """W8A16 FP8 weight-only linear for mp_22 (supports float8_e4m3fn & float8_e5m2)."""
    assert w_fp8.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    orig_shape = x.shape
    K = orig_shape[-1]
    N = w_fp8.shape[0]
    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    per_group = group_size > 0 and w_scale.ndim == 2
    if (
        x.device.type == "musa"
        and 2 <= M <= 64
        and not per_group
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        w_u8 = w_fp8.view(torch.uint8).contiguous()
        ws_c = w_scale.reshape(-1).contiguous()
        if ws_c.numel() == 1:
            ws_c = ws_c.expand(N).contiguous()
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        bm = 16 if M <= 16 else 32
        has_b = bias is not None
        _w8a16_fp8_wmma_kernel[(triton.cdiv(N, 64), triton.cdiv(M, bm))](
            x2d, w_u8, ws_c, bias.contiguous() if has_b else y, y,
            M, N, K,
            IS_E5M2=(w_fp8.dtype == torch.float8_e5m2),
            HAS_BIAS=has_b, BLOCK_M=bm, BLOCK_N=64, BLOCK_K=64,
            num_warps=2, num_stages=2, en_wmma=True,
        )
        return y.view(*orig_shape[:-1], N)
    if x.device.type == "musa" and M <= 8 and (not per_group or group_size >= 64):
        w_u8 = w_fp8.view(torch.uint8).contiguous()
        ws_c = w_scale.contiguous()
        if not per_group and ws_c.numel() == 1:
            ws_c = ws_c.reshape(1).expand(N).contiguous()
        ext = get_native_ext()
        if ext is not None and (K % 16 == 0) and hasattr(ext, "w8a16_fp8_gemv") and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
            empty = torch.empty(0, device=x.device, dtype=torch.float32)
            y = ext.w8a16_fp8_gemv(
                x2d, w_u8, ws_c, bias if bias is not None else empty,
                int(group_size if per_group else -1),
                w_fp8.dtype == torch.float8_e5m2,
            )
            return y.view(*orig_shape[:-1], N)
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        bk = 64 if (not per_group or group_size % 64 == 0) else 32
        bn = 8
        has_b = bias is not None
        _w8a16_fp8_gemv_kernel[(triton.cdiv(N, bn), M)](
            x2d, w_u8, ws_c, bias.contiguous() if has_b else y, y,
            N, K, int(group_size if per_group else K),
            IS_E5M2=(w_fp8.dtype == torch.float8_e5m2),
            PER_GROUP=per_group, HAS_BIAS=has_b, BLOCK_N=bn, BLOCK_K=bk,
            num_warps=2,
        )
        return y.view(*orig_shape[:-1], N)
    wf = _dequant_fp8_tensor(w_fp8, x.dtype)
    if per_group:
        G = w_scale.shape[1]
        pad = G * group_size - K
        if pad > 0:
            wf = F.pad(wf, (0, pad))
        wf = (wf.view(N, G, group_size) * w_scale.to(x.dtype).unsqueeze(-1)).view(N, G * group_size)[:, :K]
    else:
        wf = wf * w_scale.to(x.dtype).reshape(-1, 1) if w_scale.numel() == N else wf * w_scale.to(x.dtype)
    return F.linear(x2d, wf, bias).view(*orig_shape[:-1], N)


def scaled_mm_mp22(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    scale_result: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """Compatibility implementation of torch._scaled_mm for MTT S4000 (mp_22)."""
    compute_dt = out_dtype if out_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
    a = _dequant_fp8_tensor(mat_a, compute_dt)
    b = _dequant_fp8_tensor(mat_b, compute_dt)
    out = torch.mm(a, b).float()
    sa = scale_a.float()
    sb = scale_b.float()
    if sa.ndim == 2 and sa.shape[1] == 1:
        out = out * sa
    elif sa.numel() == 1:
        out = out * sa.reshape(1)
    if sb.ndim == 2 and sb.shape[0] == 1:
        out = out * sb
    elif sb.numel() == 1:
        out = out * sb.reshape(1)
    if bias is not None:
        out = out + bias.float()
    if scale_result is not None:
        out = out / scale_result.float()
    return out.to(out_dtype if out_dtype is not None else compute_dt)


# ---------------------------------------------------------------------------
# 4. W4A16 INT4 Group-Wise Quantization (4x smaller weights, Triton GEMV!)
# ---------------------------------------------------------------------------

def pack_int4_weight(w_q_uint: torch.Tensor) -> torch.Tensor:
    """Pack uint8 values in [0, 15] of shape [N, K] (K even) -> uint8 [N, K//2]."""
    assert w_q_uint.dtype == torch.uint8 and w_q_uint.shape[1] % 2 == 0
    lo = w_q_uint[:, 0::2] & 0x0F
    hi = (w_q_uint[:, 1::2] & 0x0F) << 4
    return (lo | hi).contiguous()


def quantize_int4_groupwise(
    w: torch.Tensor, group_size: int = 128, symmetric: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Quantize [N, K] weight to packed uint8 INT4 [N, K//2], scales [N, G], optional zeros [N, G]."""
    N, K = w.shape
    assert K % group_size == 0 and group_size % 2 == 0
    G = K // group_size
    wg = w.float().view(N, G, group_size)
    if symmetric:
        amax = wg.abs().amax(dim=-1).clamp_min(1e-8)
        scales = (amax / 7.0).contiguous()
        q = (wg / scales.unsqueeze(-1)).round().clamp(-8, 7) + 8.0
        packed = pack_int4_weight(q.to(torch.uint8).view(N, K))
        return packed, scales, None
    wmin = wg.amin(dim=-1)
    wmax = wg.amax(dim=-1)
    scales = ((wmax - wmin).clamp_min(1e-8) / 15.0).contiguous()
    zeros = wmin.contiguous()
    q = ((wg - wmin.unsqueeze(-1)) / scales.unsqueeze(-1)).round().clamp(0, 15)
    packed = pack_int4_weight(q.to(torch.uint8).view(N, K))
    return packed, scales, zeros


@triton.jit
def _w4a16_int4_gemv_kernel(
    X_ptr,
    WP_ptr,
    SCALES_ptr,
    ZEROS_ptr,
    BIAS_ptr,
    Y_ptr,
    N,
    K,
    NUM_GROUPS,
    GROUP_SIZE,
    HAS_ZEROS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    pn = tl.program_id(0)
    m_row = tl.program_id(1)
    n_offs = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    nm = n_offs < N
    K2 = K // 2
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    x_base = X_ptr + m_row * K
    for k20 in range(0, K2, BLOCK_K2):
        k2 = k20 + tl.arange(0, BLOCK_K2)
        km2 = k2 < K2
        packed = tl.load(
            WP_ptr + n_offs[:, None] * K2 + k2[None, :],
            mask=nm[:, None] & km2[None, :],
            other=0,
        ).to(tl.uint32)
        lo = (packed & 0x0F).to(tl.float32)
        hi = ((packed >> 4) & 0x0F).to(tl.float32)
        x_lo = tl.load(x_base + 2 * k2, mask=km2, other=0.0).to(tl.float32)
        x_hi = tl.load(x_base + 2 * k2 + 1, mask=km2, other=0.0).to(tl.float32)
        g_idx = (2 * k20) // GROUP_SIZE
        sc = tl.load(SCALES_ptr + n_offs * NUM_GROUPS + g_idx, mask=nm, other=0.0).to(tl.float32)
        if HAS_ZEROS:
            zp = tl.load(ZEROS_ptr + n_offs * NUM_GROUPS + g_idx, mask=nm, other=0.0).to(tl.float32)
            w_lo = lo * sc[:, None] + zp[:, None]
            w_hi = hi * sc[:, None] + zp[:, None]
        else:
            w_lo = (lo - 8.0) * sc[:, None]
            w_hi = (hi - 8.0) * sc[:, None]
        acc += tl.sum(w_lo * x_lo[None, :] + w_hi * x_hi[None, :], axis=1)
    if HAS_BIAS:
        acc += tl.load(BIAS_ptr + n_offs, mask=nm, other=0.0).to(tl.float32)
    tl.store(Y_ptr + m_row * N + n_offs, acc.to(Y_ptr.dtype.element_ty), mask=nm)


@triton.jit
def _dequant_int4_kernel(
    WP_ptr,
    SC_ptr,
    ZP_ptr,
    OUT_ptr,
    N,
    K2,
    NUM_GROUPS,
    GROUP_SIZE2,
    HAS_ZEROS: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    row = tl.program_id(0)
    k2_base = tl.program_id(1) * BLOCK_K2
    offs = k2_base + tl.arange(0, BLOCK_K2)
    m = offs < K2
    packed = tl.load(WP_ptr + row * K2 + offs, mask=m, other=0).to(tl.uint32)
    lo = (packed & 0x0F).to(tl.float32)
    hi = ((packed >> 4) & 0x0F).to(tl.float32)
    g = offs // GROUP_SIZE2
    sc = tl.load(SC_ptr + row * NUM_GROUPS + g, mask=m, other=0.0).to(tl.float32)
    if HAS_ZEROS:
        zp = tl.load(ZP_ptr + row * NUM_GROUPS + g, mask=m, other=0.0).to(tl.float32)
        w_lo = lo * sc + zp
        w_hi = hi * sc + zp
    else:
        w_lo = (lo - 8.0) * sc
        w_hi = (hi - 8.0) * sc
    out_row = OUT_ptr + row * (K2 * 2)
    tl.store(out_row + offs * 2, w_lo.to(OUT_ptr.dtype.element_ty), mask=m)
    tl.store(out_row + offs * 2 + 1, w_hi.to(OUT_ptr.dtype.element_ty), mask=m)


def _dequant_int4_weight(
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    group_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    N, K2 = w_packed.shape
    K = K2 * 2
    if w_packed.device.type == "musa" and group_size % 2 == 0:
        wp_c = w_packed.contiguous()
        sc_c = scales.contiguous()
        has_z = zeros is not None
        out = torch.empty((N, K), device=w_packed.device, dtype=dtype)
        bk2 = min(1024, max(128, triton.next_power_of_2(K2)))
        _dequant_int4_kernel[(N, triton.cdiv(K2, bk2))](
            wp_c, sc_c, zeros.contiguous() if has_z else sc_c, out,
            N, K2, sc_c.shape[1], group_size // 2,
            HAS_ZEROS=has_z, BLOCK_K2=bk2, num_warps=pick_num_warps(bk2),
        )
        return out
    lo = (w_packed & 0x0F).to(dtype)
    hi = ((w_packed >> 4) & 0x0F).to(dtype)
    w_u = torch.stack((lo, hi), dim=-1).view(N, K)
    G = scales.shape[1]
    wg = w_u.view(N, G, group_size)
    if zeros is not None:
        w = wg * scales.to(dtype).unsqueeze(-1) + zeros.to(dtype).unsqueeze(-1)
    else:
        w = (wg - 8.0) * scales.to(dtype).unsqueeze(-1)
    return w.view(N, K)


@triton.jit
def _w4a16_int4_wmma_kernel(
    X_ptr,
    WP_ptr,
    SC_ptr,
    ZP_ptr,
    BIAS_ptr,
    Y_ptr,
    M,
    N,
    K,
    NUM_GROUPS,
    GROUP_SIZE: tl.constexpr,
    HAS_ZEROS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mm = rm < M
    nm = rn < N
    K2 = K // 2
    BK2: tl.constexpr = BLOCK_K // 2
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X_ptr + rm[:, None] * K + rk[None, :], mask=mm[:, None] & (rk[None, :] < K), other=0.0)
        rk2 = (k0 // 2) + tl.arange(0, BK2)
        p = tl.load(WP_ptr + rn[:, None] * K2 + rk2[None, :], mask=nm[:, None] & (rk2[None, :] < K2), other=0).to(tl.uint32)
        lo = (p & 0x0F).to(tl.float32)
        hi = ((p >> 4) & 0x0F).to(tl.float32)
        g = k0 // GROUP_SIZE
        sc = tl.load(SC_ptr + rn * NUM_GROUPS + g, mask=nm, other=0.0).to(tl.float32)
        if HAS_ZEROS:
            zp = tl.load(ZP_ptr + rn * NUM_GROUPS + g, mask=nm, other=0.0).to(tl.float32)
            w_lo = (lo * sc[:, None] + zp[:, None]).to(x.dtype)
            w_hi = (hi * sc[:, None] + zp[:, None]).to(x.dtype)
        else:
            w_lo = ((lo - 8.0) * sc[:, None]).to(x.dtype)
            w_hi = ((hi - 8.0) * sc[:, None]).to(x.dtype)
        w = tl.interleave(w_lo, w_hi)
        acc = tl.dot(x, tl.trans(w), acc)
    if HAS_BIAS:
        b = tl.load(BIAS_ptr + rn, mask=nm, other=0.0).to(tl.float32)
        acc = acc + b[None, :]
    tl.store(Y_ptr + rm[:, None] * N + rn[None, :], acc.to(Y_ptr.dtype.element_ty), mask=mm[:, None] & nm[None, :])


def w4a16_int4_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    group_size: int = 128,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """W4A16 INT4 group-wise linear (4x smaller weights; C++ sub-warp GEMV for M=1..8, WMMA Triton for M=9..64)."""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = w_packed.shape[0]
    x2d = x.reshape(-1, K).contiguous()
    M = x2d.shape[0]
    if x.device.type == "musa" and M <= 8 and group_size >= 64 and (group_size % 64 == 0):
        ext = get_native_ext()
        if ext is not None and (K % 32 == 0) and hasattr(ext, "w4a16_int4_gemv") and x.dtype in (torch.bfloat16, torch.float16, torch.float32):
            empty = torch.empty(0, device=x.device, dtype=torch.float32)
            y = ext.w4a16_int4_gemv(
                x2d, w_packed, scales,
                zeros if zeros is not None else empty,
                bias if bias is not None else empty,
                int(group_size),
            )
            return y.view(*orig_shape[:-1], N)
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        wp_c = w_packed.contiguous()
        sc_c = scales.contiguous()
        has_z = zeros is not None
        has_b = bias is not None
        bk2 = 32  # covers 64 elements per K tile (<= group_size)
        bn = 8
        _w4a16_int4_gemv_kernel[(triton.cdiv(N, bn), M)](
            x2d, wp_c, sc_c, zeros.contiguous() if has_z else sc_c,
            bias.contiguous() if has_b else y, y,
            N, K, sc_c.shape[1], int(group_size),
            HAS_ZEROS=has_z, HAS_BIAS=has_b, BLOCK_N=bn, BLOCK_K2=bk2,
            num_warps=2,
        )
        return y.view(*orig_shape[:-1], N)
    if (
        x.device.type == "musa"
        and 9 <= M <= 64
        and group_size >= 64
        and (group_size % 64 == 0)
        and (K % 2 == 0)
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        wp_c = w_packed.contiguous()
        sc_c = scales.contiguous()
        has_z = zeros is not None
        has_b = bias is not None
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        bm = 16 if M <= 16 else 32
        _w4a16_int4_wmma_kernel[(triton.cdiv(N, 64), triton.cdiv(M, bm))](
            x2d, wp_c, sc_c, zeros.contiguous() if has_z else sc_c,
            bias.contiguous() if has_b else y, y,
            M, N, K, sc_c.shape[1], int(group_size),
            HAS_ZEROS=has_z, HAS_BIAS=has_b, BLOCK_M=bm, BLOCK_N=64, BLOCK_K=64,
            num_warps=2, num_stages=2, en_wmma=True,
        )
        return y.view(*orig_shape[:-1], N)
    w = _dequant_int4_weight(w_packed, scales, zeros, group_size, x.dtype)
    return F.linear(x2d, w, bias).view(*orig_shape[:-1], N)
