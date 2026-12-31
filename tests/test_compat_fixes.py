"""Regression tests for SELU/CELU, Hermitian FFTs, stable sort, integer matmul, FP64 ops, and SDPA backends."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import s4000_ops
from conftest import DEVICE, check_close


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
def test_selu_and_celu_exact_fwd_bwd_and_patch(dt):
    torch.manual_seed(40)
    xc = torch.linspace(-4.0, 4.0, 256, dtype=torch.float64)
    gc = torch.randn(256, dtype=torch.float64) * 0.2

    with s4000_ops.patched_context():
        # Exact spot checks from reported bugs: selu(4) == 4.20280..., celu(-1, alpha=0.8) == -0.570796...
        if dt in (torch.float32, torch.float64):
            s4 = F.selu(torch.tensor([4.0], device=DEVICE, dtype=dt)).item()
            assert abs(s4 - 4.2028039784) < 1e-5, f"selu(4) wrong: {s4}"
            c1 = F.celu(torch.tensor([-1.0], device=DEVICE, dtype=dt), alpha=0.8).item()
            assert abs(c1 - (-0.5707961634)) < 1e-5, f"celu(-1, 0.8) wrong: {c1}"

        # SELU fwd + bwd + nn.SELU + inplace
        x0 = xc.to(dt).clone().requires_grad_(True)
        y0 = F.selu(x0)
        y0.backward(gc.to(dt))
        xm = xc.to(DEVICE, dt).detach().requires_grad_(True)
        ym = nn.SELU()(xm)
        ym.backward(gc.to(DEVICE, dt))
        check_close(ym, y0, dt, tag=f"selu_fwd_{dt}")
        check_close(xm.grad, x0.grad, dt, is_bwd=True, tag=f"selu_bwd_{dt}")

        xi = xc.to(DEVICE, dt).clone()
        F.selu(xi, inplace=True)
        check_close(xi, y0, dt, tag=f"selu_inplace_{dt}")

        # CELU(alpha=0.8 & 1.5) fwd + bwd + nn.CELU + inplace
        for alpha in [0.8, 1.5]:
            x0 = xc.to(dt).clone().requires_grad_(True)
            y0 = F.celu(x0, alpha=alpha)
            y0.backward(gc.to(dt))
            xm = xc.to(DEVICE, dt).detach().requires_grad_(True)
            ym = nn.CELU(alpha=alpha)(xm)
            ym.backward(gc.to(DEVICE, dt))
            check_close(ym, y0, dt, tag=f"celu_{alpha}_fwd_{dt}")
            check_close(xm.grad, x0.grad, dt, is_bwd=True, tag=f"celu_{alpha}_bwd_{dt}")

            xi = xc.to(DEVICE, dt).clone()
            F.celu(xi, alpha=alpha, inplace=True)
            check_close(xi, y0, dt, tag=f"celu_{alpha}_inplace_{dt}")


@pytest.mark.parametrize("shape,n,norm", [
    ((65,), 128, "backward"),
    ((65,), 129, "backward"),
    ((4, 33), 64, "ortho"),
    ((4, 65), None, "forward"),
    ((2, 17, 33), 64, "backward"),
    ((2, 17, 33), 65, "ortho"),
])
def test_fft_irfft_and_hfft_exact(shape, n, norm):
    torch.manual_seed(41)
    # Random complex input (nonzero DC & Nyquist imag parts trigger muFFT error!)
    z = torch.randn(*shape, dtype=torch.complex64)
    with s4000_ops.patched_context():
        for name in ("irfft", "hfft"):
            fn = getattr(torch.fft, name)
            z0 = z.clone().requires_grad_(True)
            ref = fn(z0, n=n, norm=norm)
            g = torch.randn_like(ref)
            ref.backward(g)

            zm = z.to(DEVICE).detach().requires_grad_(True)
            out = fn(zm, n=n, norm=norm)
            out.backward(g.to(DEVICE))
            assert (out.cpu() - ref).abs().max().item() < 1e-4, (
                f"{name} {shape} n={n} norm={norm}: err={(out.cpu() - ref).abs().max().item():.3e}"
            )
            assert (zm.grad.cpu() - z0.grad).abs().max().item() < 1e-4

        # Also test irfft2 / hfft2 fwd + bwd on batched 2D random complex spectrum
        z2 = torch.randn(2, 16, 17, dtype=torch.complex64)
        for name in ("irfft2", "hfft2"):
            fn = getattr(torch.fft, name)
            z2_0 = z2.clone().requires_grad_(True)
            ref2 = fn(z2_0, s=(16, 32), norm=norm)
            g2 = torch.randn_like(ref2)
            ref2.backward(g2)

            z2_m = z2.to(DEVICE).detach().requires_grad_(True)
            out2 = fn(z2_m, s=(16, 32), norm=norm)
            out2.backward(g2.to(DEVICE))
            assert (out2.cpu() - ref2).abs().max().item() < 1e-4
            assert (z2_m.grad.cpu() - z2_0.grad).abs().max().item() < 1e-4


@pytest.mark.parametrize("dt", [
    torch.float32, torch.float16, torch.bfloat16, torch.float64,
    torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
])
@pytest.mark.parametrize("desc", [False, True])
def test_stable_sort_and_argsort_exact_ties(dt, desc):
    torch.manual_seed(42)
    with s4000_ops.patched_context():
        if dt.is_floating_point:
            # Includes -0.0 and +0.0 ties (muDNN radix sort breaks stability here!)
            x = torch.randn(256).round().to(dt)
            x2d = torch.randn(4, 64).round().to(dt)
        elif dt == torch.uint8:
            x = torch.randint(0, 6, (256,), dtype=dt)
            x2d = torch.randint(0, 6, (4, 64), dtype=dt)
        else:
            x = torch.randint(-4, 4, (256,), dtype=dt)
            x2d = torch.randint(-4, 4, (4, 64), dtype=dt)

        ref_idx = torch.argsort(x, descending=desc, stable=True)
        out_idx = torch.argsort(x.to(DEVICE), descending=desc, stable=True).cpu()
        assert torch.equal(out_idx, ref_idx), (
            f"argsort({dt}, desc={desc}) match={(out_idx == ref_idx).sum().item()}/256"
        )
        # Tensor method + torch.sort(stable=True) on 2D dim=0
        ref_v, ref_i = torch.sort(x2d, dim=0, descending=desc, stable=True)
        out_v, out_i = x2d.to(DEVICE).sort(dim=0, descending=desc, stable=True)
        assert torch.equal(out_v.cpu(), ref_v)
        assert torch.equal(out_i.cpu(), ref_i)


@pytest.mark.parametrize("dt", [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64])
def test_integer_matmul_mm_bmm_exact(dt):
    torch.manual_seed(43)
    lo = 0 if dt == torch.uint8 else -10
    hi = 10
    with s4000_ops.patched_context():
        # 2D mm & matmul & @
        a = torch.randint(lo, hi, (37, 65), dtype=dt)
        b = torch.randint(lo, hi, (65, 43), dtype=dt)
        ref = torch.matmul(a, b)
        assert torch.equal(torch.matmul(a.to(DEVICE), b.to(DEVICE)).cpu(), ref)
        assert torch.equal(torch.mm(a.to(DEVICE), b.to(DEVICE)).cpu(), ref)
        assert torch.equal((a.to(DEVICE) @ b.to(DEVICE)).cpu(), ref)
        assert torch.equal(a.to(DEVICE).matmul(b.to(DEVICE)).cpu(), ref)
        assert torch.equal(a.to(DEVICE).mm(b.to(DEVICE)).cpu(), ref)

        # Batched ND broadcast matmul & bmm
        ab = torch.randint(lo, hi, (3, 19, 33), dtype=dt)
        bb = torch.randint(lo, hi, (1, 33, 21), dtype=dt)
        ref_b = torch.matmul(ab, bb)
        assert torch.equal(torch.matmul(ab.to(DEVICE), bb.to(DEVICE)).cpu(), ref_b)
        assert torch.equal(torch.bmm(ab.to(DEVICE), bb.expand(3, 33, 21).to(DEVICE)).cpu(), ref_b)
        assert torch.equal(ab.to(DEVICE).bmm(bb.expand(3, 33, 21).to(DEVICE)).cpu(), ref_b)

        # 1D dot & matvec
        v1 = torch.randint(lo, hi, (65,), dtype=dt)
        v2 = torch.randint(lo, hi, (65,), dtype=dt)
        assert torch.equal(torch.matmul(v1.to(DEVICE), v2.to(DEVICE)).cpu(), torch.matmul(v1, v2))
        assert torch.equal(torch.matmul(a.to(DEVICE), v1.to(DEVICE)).cpu(), torch.matmul(a, v1))


def test_fp64_all_missing_ops_fwd_and_bwd():
    torch.manual_seed(44)
    xf = torch.linspace(0.15, 0.85, 64, dtype=torch.float64)
    g = torch.randn(64, dtype=torch.float64) * 0.2

    unary_ops = [
        "exp", "log", "log2", "log10", "sqrt", "rsqrt",
        "tan", "acos", "atan", "tanh", "erf", "sigmoid",
        "floor", "round", "relu",
    ]
    with s4000_ops.patched_context():
        for name in unary_ops:
            x0 = xf.clone().requires_grad_(True)
            y0 = getattr(torch, name)(x0)
            if name not in ("floor", "round"):
                y0.backward(g)
            xm = xf.to(DEVICE).detach().requires_grad_(True)
            ym = getattr(torch, name)(xm)
            assert (ym.detach().cpu() - y0.detach()).abs().max().item() < 1e-12, f"fp64 {name} fwd err"
            if name not in ("floor", "round"):
                ym.backward(g.to(DEVICE))
                assert (xm.grad.cpu() - x0.grad).abs().max().item() < 1e-11, f"fp64 {name} bwd err"

        # Functional activations in FP64
        for name, fn in [
            ("silu", lambda t: F.silu(t)),
            ("gelu_none", lambda t: F.gelu(t, approximate="none")),
            ("gelu_tanh", lambda t: F.gelu(t, approximate="tanh")),
            ("softmax", lambda t: F.softmax(t, dim=-1)),
            ("log_softmax", lambda t: F.log_softmax(t, dim=-1)),
            ("cumsum", lambda t: torch.cumsum(t, dim=-1)),
            ("cumprod", lambda t: torch.cumprod(t, dim=-1)),
            ("clamp", lambda t: torch.clamp(t, min=0.25, max=0.75)),
            ("where", lambda t: torch.where(t > 0.5, t * 2.0, -t)),
        ]:
            x0 = xf.clone().requires_grad_(True)
            y0 = fn(x0)
            y0.backward(g)
            xm = xf.to(DEVICE).detach().requires_grad_(True)
            ym = fn(xm)
            ym.backward(g.to(DEVICE))
            assert (ym.detach().cpu() - y0.detach()).abs().max().item() < 1e-12, f"fp64 {name} fwd err"
            assert (xm.grad.cpu() - x0.grad).abs().max().item() < 1e-11, f"fp64 {name} bwd err"

        # FP64 LayerNorm fwd + bwd
        x2 = torch.randn(4, 32, dtype=torch.float64)
        w2 = torch.randn(32, dtype=torch.float64)
        b2 = torch.randn(32, dtype=torch.float64)
        g2 = torch.randn(4, 32, dtype=torch.float64) * 0.1
        x0, w0, b0 = x2.clone().requires_grad_(True), w2.clone().requires_grad_(True), b2.clone().requires_grad_(True)
        y0 = F.layer_norm(x0, (32,), w0, b0, 1e-5)
        y0.backward(g2)
        xm = x2.to(DEVICE).detach().requires_grad_(True)
        wm = w2.to(DEVICE).detach().requires_grad_(True)
        bm = b2.to(DEVICE).detach().requires_grad_(True)
        ym = F.layer_norm(xm, (32,), wm, bm, 1e-5)
        ym.backward(g2.to(DEVICE))
        assert (ym.detach().cpu() - y0.detach()).abs().max().item() < 1e-12
        assert (xm.grad.cpu() - x0.grad).abs().max().item() < 1e-11
        assert (wm.grad.cpu() - w0.grad).abs().max().item() < 1e-11
        assert (bm.grad.cpu() - b0.grad).abs().max().item() < 1e-11


def test_sdpa_efficient_and_flash_standalone_backends():
    torch.manual_seed(45)
    # Intentionally import sdpa_kernel BEFORE patched_context() to prove import-order independence!
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with s4000_ops.patched_context():
        # 1. EFFICIENT_ATTENTION runs genuine O(N)-memory kernel across bf16/fp32 & D=64/192 (fwd + bwd)
        for dt, D, grad in [
            (torch.bfloat16, 64, False),
            (torch.bfloat16, 192, False),
            (torch.float32, 64, True),
            (torch.bfloat16, 128, True),
        ]:
            q = (torch.randn(1, 4, 64, D) * 0.2).requires_grad_(grad)
            k = (torch.randn(1, 4, 64, D) * 0.2).requires_grad_(grad)
            v = (torch.randn(1, 4, 64, D) * 0.2).requires_grad_(grad)
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            g = torch.randn_like(ref) * 0.1
            if grad:
                ref.backward(g)
            qm = q.detach().to(DEVICE, dt).requires_grad_(grad)
            km = k.detach().to(DEVICE, dt).requires_grad_(grad)
            vm = v.detach().to(DEVICE, dt).requires_grad_(grad)
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                assert torch._C._get_mem_efficient_sdp_enabled()
                assert not torch._C._get_flash_sdp_enabled()
                assert not torch._C._get_math_sdp_enabled()
                out = F.scaled_dot_product_attention(qm, km, vm, is_causal=True)
                if grad:
                    out.backward(g.to(DEVICE, dt))
            check_close(out, ref, dt, tag=f"sdpa_eff_{dt}_d{D}")
            if grad:
                check_close(qm.grad, q.grad, dt, is_bwd=True, tag=f"sdpa_eff_dq_{dt}_d{D}")
                check_close(km.grad, k.grad, dt, is_bwd=True, tag=f"sdpa_eff_dk_{dt}_d{D}")
                check_close(vm.grad, v.grad, dt, is_bwd=True, tag=f"sdpa_eff_dv_{dt}_d{D}")

        # 2. Standalone FLASH_ATTENTION works for bf16/fp16 including D=64, 128, 192, 256 (fwd + bwd)
        for D, grad in [(64, False), (128, True), (192, False), (256, True)]:
            q = (torch.randn(1, 4, 64, D) * 0.2).requires_grad_(grad)
            k = (torch.randn(1, 4, 64, D) * 0.2).requires_grad_(grad)
            v = (torch.randn(1, 4, 64, D) * 0.2).requires_grad_(grad)
            ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            g = torch.randn_like(ref) * 0.1
            if grad:
                ref.backward(g)
            qm = q.detach().to(DEVICE, torch.bfloat16).requires_grad_(grad)
            km = k.detach().to(DEVICE, torch.bfloat16).requires_grad_(grad)
            vm = v.detach().to(DEVICE, torch.bfloat16).requires_grad_(grad)
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                out = F.scaled_dot_product_attention(qm, km, vm, is_causal=True)
                if grad:
                    out.backward(g.to(DEVICE, torch.bfloat16))
            check_close(out, ref, torch.bfloat16, tag=f"sdpa_flash_only_d{D}")
            if grad:
                check_close(qm.grad, q.grad, torch.bfloat16, is_bwd=True, tag=f"sdpa_flash_dq_d{D}")
