"""DiT-specific fused kernels: AdaLN-Zero gate+residual and Patchify/Unpatchify."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..utils import pick_num_warps


@triton.jit
def _adaln_zero_gate_res_fwd_kernel(
    RES_ptr,
    X_ptr,
    GATE_ptr,
    OUT_ptr,
    S_SEQ,
    N,
    PER_BATCH: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    b_idx = (row // S_SEQ) if PER_BATCH else 0
    for start in range(0, N, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        m = cols < N
        off = row * N + cols
        r = tl.load(RES_ptr + off, mask=m, other=0.0).to(tl.float32)
        x = tl.load(X_ptr + off, mask=m, other=0.0).to(tl.float32)
        g = tl.load(GATE_ptr + b_idx * N + cols, mask=m, other=0.0).to(tl.float32)
        out = r + g * x
        tl.store(OUT_ptr + off, out.to(OUT_ptr.dtype.element_ty), mask=m)


class _AdaLNZeroGateResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor):
        orig_shape = x.shape
        N = orig_shape[-1]
        if x.ndim == 3:
            B, S = orig_shape[0], orig_shape[1]
        elif x.ndim == 2:
            B, S = 1, orig_shape[0]
        else:
            B, S = 1, x.numel() // N
        M = B * S
        r_2d = residual.reshape(M, N).contiguous()
        x_2d = x.reshape(M, N).contiguous()
        g_2d = gate.reshape(-1, N).contiguous()
        per_batch = g_2d.shape[0] == B and B > 1
        out = torch.empty_like(x_2d)
        block_n = min(4096, max(128, triton.next_power_of_2(N)))
        _adaln_zero_gate_res_fwd_kernel[(M,)](
            r_2d, x_2d, g_2d, out, S, N, PER_BATCH=per_batch,
            BLOCK_N=block_n, num_warps=pick_num_warps(block_n),
        )
        ctx.save_for_backward(x_2d, g_2d)
        ctx.meta = (B, S, N, per_batch, orig_shape, gate.shape, gate.dtype)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        x_2d, g_2d = ctx.saved_tensors
        B, S, N, per_batch, orig_shape, gate_shape, gate_dtype = ctx.meta
        do = dout.reshape(B, S, N).float()
        g = g_2d.float().unsqueeze(1) if per_batch else g_2d.float().view(1, 1, N)
        dres = dout.view(orig_shape) if ctx.needs_input_grad[0] else None
        dx = (do * g).to(x_2d.dtype).view(orig_shape) if ctx.needs_input_grad[1] else None
        if ctx.needs_input_grad[2]:
            xf = x_2d.view(B, S, N).float()
            dg = (do * xf).sum(dim=1 if per_batch else (0, 1)).to(gate_dtype).view(gate_shape)
        else:
            dg = None
        return dres, dx, dg


def adaln_zero_gate_residual(
    residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """Fused DiT AdaLN-Zero residual update: residual + gate * x."""
    N = x.shape[-1]
    g_ok = (gate.ndim == 1 and gate.shape[0] == N) or (
        x.ndim == 3 and gate.shape in ((x.shape[0], N), (x.shape[0], 1, N), (1, 1, N), (1, N))
    )
    if x.device.type != "musa" or x.numel() == 0 or not g_ok:
        if x.ndim == 3 and gate.ndim == 2:
            gate = gate.unsqueeze(1)
        return residual + gate * x
    return _AdaLNZeroGateResFn.apply(residual, x, gate)


def conv2d_fp32_ieee(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
) -> torch.Tensor:
    """Strict IEEE FP32 conv2d bypassing muDNN's TF32 bug on MTT S4000 (max_abs ~5e-6 vs ~3.7e-3)."""
    import torch.nn.functional as F

    if input.device.type != "musa" or input.dtype != torch.float32 or groups != 1 or isinstance(padding, str):
        return F.conv2d(input, weight, bias, stride, padding, dilation, groups)
    s_ = (stride, stride) if isinstance(stride, int) else stride
    p_ = (padding, padding) if isinstance(padding, int) else padding
    d_ = (dilation, dilation) if isinstance(dilation, int) else dilation
    B, Cin, H, W = input.shape
    Cout, _, Kh, Kw = weight.shape
    Hout = (H + 2 * p_[0] - d_[0] * (Kh - 1) - 1) // s_[0] + 1
    Wout = (W + 2 * p_[1] - d_[1] * (Kw - 1) - 1) // s_[1] + 1
    orig_tf32 = bool(torch.backends.musa.matmul.allow_tf32)
    try:
        torch.backends.musa.matmul.allow_tf32 = False
        cols = F.unfold(input, kernel_size=(Kh, Kw), dilation=d_, padding=p_, stride=s_)
        out = torch.matmul(weight.view(Cout, -1), cols).view(B, Cout, Hout, Wout)
        if bias is not None:
            out = out + bias.view(1, Cout, 1, 1)
        return out
    finally:
        torch.backends.musa.matmul.allow_tf32 = orig_tf32


def patchify_2d(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert [B, C, H, W] -> [B, (H/p)*(W/p), C*p*p]."""
    B, C, H, W = x.shape
    p = patch_size
    assert H % p == 0 and W % p == 0
    gh, gw = H // p, W // p
    return x.reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(B, gh * gw, C * p * p).contiguous()


def unpatchify_2d(tokens: torch.Tensor, patch_size: int, channels: int, h: int, w: int) -> torch.Tensor:
    """Convert [B, (h/p)*(w/p), C*p*p] -> [B, C, h, w]."""
    B = tokens.shape[0]
    p = patch_size
    gh, gw = h // p, w // p
    return (
        tokens.reshape(B, gh, gw, channels, p, p)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(B, channels, h, w)
        .contiguous()
    )
