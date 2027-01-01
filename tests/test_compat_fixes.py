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


def test_fp64_matmul_linear_einsum_family():
    torch.manual_seed(46)
    a = torch.randn(19, 25, dtype=torch.float64)
    b = torch.randn(25, 13, dtype=torch.float64)
    c = torch.randn(19, 13, dtype=torch.float64)
    v = torch.randn(25, dtype=torch.float64)
    v_out = torch.randn(19, dtype=torch.float64)
    ba = torch.randn(3, 17, 23, dtype=torch.float64)
    bb = torch.randn(3, 23, 11, dtype=torch.float64)
    bc = torch.randn(3, 17, 11, dtype=torch.float64)
    w = torch.randn(13, 25, dtype=torch.float64)
    bias = torch.randn(13, dtype=torch.float64)

    with s4000_ops.patched_context():
        # 1. addmm (with alpha/beta + backward)
        c0, a0, b0 = c.clone().requires_grad_(True), a.clone().requires_grad_(True), b.clone().requires_grad_(True)
        r0 = torch.addmm(c0, a0, b0, beta=0.5, alpha=1.25)
        g = torch.randn_like(r0)
        r0.backward(g)
        cm, am, bm = c.to(DEVICE).requires_grad_(True), a.to(DEVICE).requires_grad_(True), b.to(DEVICE).requires_grad_(True)
        rm = torch.addmm(cm, am, bm, beta=0.5, alpha=1.25)
        rm.backward(g.to(DEVICE))
        assert (rm.detach().cpu() - r0.detach()).abs().max().item() < 1e-11
        assert (cm.grad.cpu() - c0.grad).abs().max().item() < 1e-11
        assert (am.grad.cpu() - a0.grad).abs().max().item() < 1e-11
        assert (bm.grad.cpu() - b0.grad).abs().max().item() < 1e-11

        # 2. bmm & baddbmm & 3D matmul (fwd + bwd)
        ba0, bb0, bc0 = ba.clone().requires_grad_(True), bb.clone().requires_grad_(True), bc.clone().requires_grad_(True)
        rb0 = torch.baddbmm(bc0, ba0, bb0, beta=0.75, alpha=0.5) + torch.bmm(ba0, bb0) + (ba0 @ bb0)
        gb = torch.randn_like(rb0)
        rb0.backward(gb)
        bam, bbm, bcm = ba.to(DEVICE).requires_grad_(True), bb.to(DEVICE).requires_grad_(True), bc.to(DEVICE).requires_grad_(True)
        rbm = torch.baddbmm(bcm, bam, bbm, beta=0.75, alpha=0.5) + torch.bmm(bam, bbm) + (bam @ bbm)
        rbm.backward(gb.to(DEVICE))
        assert (rbm.detach().cpu() - rb0.detach()).abs().max().item() < 1e-11
        assert (bam.grad.cpu() - ba0.grad).abs().max().item() < 1e-11
        assert (bbm.grad.cpu() - bb0.grad).abs().max().item() < 1e-11
        assert (bcm.grad.cpu() - bc0.grad).abs().max().item() < 1e-11

        # 3. mv, addmv, dot
        assert (torch.mv(a.to(DEVICE), v.to(DEVICE)).cpu() - torch.mv(a, v)).abs().max().item() < 1e-12
        assert (
            torch.addmv(v_out.to(DEVICE), a.to(DEVICE), v.to(DEVICE), beta=0.3, alpha=1.7).cpu()
            - torch.addmv(v_out, a, v, beta=0.3, alpha=1.7)
        ).abs().max().item() < 1e-12
        assert abs(torch.dot(v.to(DEVICE), v.to(DEVICE)).item() - torch.dot(v, v).item()) < 1e-12

        # 4. F.linear & nn.Linear in FP64 (2D & 3D, with bias, fwd + bwd)
        x3 = torch.randn(2, 7, 25, dtype=torch.float64)
        lin_ref = F.linear(x3, w, bias)
        lin_out = F.linear(x3.to(DEVICE), w.to(DEVICE), bias.to(DEVICE))
        assert (lin_out.cpu() - lin_ref).abs().max().item() < 1e-12
        mod = nn.Linear(25, 13, dtype=torch.float64).to(DEVICE)
        y_mod = mod(x3.to(DEVICE))
        assert y_mod.shape == (2, 7, 13) and torch.isfinite(y_mod).all()

        # 5. einsum (bmm, attention, trace, outer, ellipsis, 3-operand, implicit, fwd + bwd)
        q = torch.randn(2, 4, 8, 12, dtype=torch.float64)
        k = torch.randn(2, 4, 9, 12, dtype=torch.float64)
        sq = torch.randn(3, 10, 10, dtype=torch.float64)
        p1 = torch.randn(5, 7, dtype=torch.float64)
        p2 = torch.randn(7, 6, dtype=torch.float64)
        p3 = torch.randn(6, 4, dtype=torch.float64)
        cases = [
            ("bik,bkj->bij", [ba, bb]),
            ("bhqd,bhkd->bhqk", [q, k]),
            ("bii->b", [sq]),
            ("i,j->ij", [v[:8], v[:5]]),
            ("...ij,...jk->...ik", [ba, bb]),
            ("ij,jk,kl->il", [p1, p2, p3]),
            ("ij,jk", [p1, p2]),
        ]
        for eq, ops in cases:
            ops0 = [t.clone().requires_grad_(True) for t in ops]
            e0 = torch.einsum(eq, *ops0)
            ge = torch.randn_like(e0)
            e0.backward(ge)
            opsm = [t.to(DEVICE).detach().requires_grad_(True) for t in ops]
            em = torch.einsum(eq, *opsm)
            em.backward(ge.to(DEVICE))
            assert (em.detach().cpu() - e0.detach()).abs().max().item() < 1e-11, f"einsum {eq} fwd"
            for o0, om in zip(ops0, opsm):
                assert (om.grad.cpu() - o0.grad).abs().max().item() < 1e-11, f"einsum {eq} bwd"


def test_fp64_reductions_and_selection():
    torch.manual_seed(47)
    x = torch.randn(4, 37, dtype=torch.float64)
    y = torch.randn(4, 37, dtype=torch.float64)
    g = torch.randn(4, dtype=torch.float64)

    with s4000_ops.patched_context():
        # argmax / argmin (dim and global None, keepdim)
        assert torch.equal(torch.argmax(x.to(DEVICE), dim=-1).cpu(), torch.argmax(x, dim=-1))
        assert torch.equal(torch.argmax(x.to(DEVICE), dim=0, keepdim=True).cpu(), torch.argmax(x, dim=0, keepdim=True))
        assert torch.equal(torch.argmax(x.to(DEVICE)).cpu(), torch.argmax(x))
        assert torch.equal(torch.argmin(x.to(DEVICE), dim=-1).cpu(), torch.argmin(x, dim=-1))
        assert torch.equal(torch.argmin(x.to(DEVICE)).cpu(), torch.argmin(x))

        # max(dim) / min(dim) fwd + bwd
        for fn_name in ("max", "min"):
            fn = getattr(torch, fn_name)
            x0 = x.clone().requires_grad_(True)
            v0, i0 = fn(x0, dim=-1)
            v0.backward(g)
            xm = x.to(DEVICE).detach().requires_grad_(True)
            vm, im = fn(xm, dim=-1)
            vm.backward(g.to(DEVICE))
            assert torch.equal(vm.detach().cpu(), v0.detach())
            assert torch.equal(im.cpu(), i0)
            assert (xm.grad.cpu() - x0.grad).abs().max().item() < 1e-12

        # maximum / minimum fwd + bwd
        for fn_name in ("maximum", "minimum"):
            fn = getattr(torch, fn_name)
            x0, y0 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
            r0 = fn(x0, y0)
            gm = torch.randn_like(r0)
            r0.backward(gm)
            xm, ym = x.to(DEVICE).detach().requires_grad_(True), y.to(DEVICE).detach().requires_grad_(True)
            rm = fn(xm, ym)
            rm.backward(gm.to(DEVICE))
            assert torch.equal(rm.detach().cpu(), r0.detach())
            assert (xm.grad.cpu() - x0.grad).abs().max().item() < 1e-12
            assert (ym.grad.cpu() - y0.grad).abs().max().item() < 1e-12

        # topk (largest=True/False, fwd + bwd)
        for largest in (True, False):
            x0 = x.clone().requires_grad_(True)
            tv0, ti0 = torch.topk(x0, 7, dim=-1, largest=largest)
            gt = torch.randn_like(tv0)
            tv0.backward(gt)
            xm = x.to(DEVICE).detach().requires_grad_(True)
            tvm, tim = torch.topk(xm, 7, dim=-1, largest=largest)
            tvm.backward(gt.to(DEVICE))
            assert torch.equal(tvm.detach().cpu(), tv0.detach())
            assert torch.equal(tim.cpu(), ti0)
            assert (xm.grad.cpu() - x0.grad).abs().max().item() < 1e-12

        # logsumexp (single dim & multi-dim tuple, keepdim, fwd + bwd)
        x3 = torch.randn(2, 5, 19, dtype=torch.float64)
        for dim, kd in [(-1, False), ((1, 2), True), (0, False)]:
            x0 = x3.clone().requires_grad_(True)
            l0 = torch.logsumexp(x0, dim=dim, keepdim=kd)
            gl = torch.randn_like(l0)
            l0.backward(gl)
            xm = x3.to(DEVICE).detach().requires_grad_(True)
            lm = torch.logsumexp(xm, dim=dim, keepdim=kd)
            lm.backward(gl.to(DEVICE))
            assert (lm.detach().cpu() - l0.detach()).abs().max().item() < 1e-12
            assert (xm.grad.cpu() - x0.grad).abs().max().item() < 1e-11


@pytest.mark.parametrize("dt", [torch.float32, torch.float64])
def test_linalg_pinv_and_matrix_rank_fp32_fp64(dt):
    torch.manual_seed(48)
    tol_val = 1e-4 if dt == torch.float32 else 1e-10
    with s4000_ops.patched_context():
        # Full-rank rectangular + batched + rank-deficient + hermitian
        A = torch.randn(12, 8, dtype=dt)
        Ab = torch.randn(3, 8, 12, dtype=dt)
        u = torch.randn(10, 4, dtype=dt)
        v = torch.randn(4, 10, dtype=dt)
        A_low = u @ v  # exact rank 4
        H = torch.randn(10, 10, dtype=dt)
        H = 0.5 * (H + H.T) + 2.0 * torch.eye(10, dtype=dt)

        for M, herm in [(A, False), (Ab, False), (A_low, False), (H, True)]:
            ref_rank = torch.linalg.matrix_rank(M, hermitian=herm)
            out_rank = torch.linalg.matrix_rank(M.to(DEVICE), hermitian=herm).cpu()
            assert torch.equal(out_rank, ref_rank), f"matrix_rank mismatch {dt} herm={herm}"

            ref_pinv = torch.linalg.pinv(M, hermitian=herm)
            out_pinv = torch.linalg.pinv(M.to(DEVICE), hermitian=herm).cpu()
            assert (out_pinv - ref_pinv).abs().max().item() < tol_val, (
                f"pinv err {dt} herm={herm}: {(out_pinv - ref_pinv).abs().max().item():.3e}"
            )

        # Autograd check on well-conditioned matrix
        A0 = A.clone().requires_grad_(True)
        p0 = torch.linalg.pinv(A0)
        gp = torch.randn_like(p0) * 0.1
        p0.backward(gp)
        Am = A.to(DEVICE).detach().requires_grad_(True)
        pm = torch.linalg.pinv(Am)
        pm.backward(gp.to(DEVICE))
        assert (Am.grad.cpu() - A0.grad).abs().max().item() < tol_val * 5


def test_fp64_linalg_slogdet_and_matrix_exp():
    torch.manual_seed(49)
    with s4000_ops.patched_context():
        # Batched well-conditioned matrices (both positive and negative determinants)
        A = torch.randn(3, 12, 12, dtype=torch.float64) * 0.5 + 1.5 * torch.eye(12, dtype=torch.float64)
        A[1, 0] = -A[1, 0]  # flip sign of det for batch 1

        # slogdet fwd + bwd
        A0 = A.clone().requires_grad_(True)
        s0, l0 = torch.linalg.slogdet(A0)
        gl = torch.randn_like(l0)
        l0.backward(gl)
        Am = A.to(DEVICE).detach().requires_grad_(True)
        sm, lm = torch.linalg.slogdet(Am)
        lm.backward(gl.to(DEVICE))
        assert torch.equal(sm.detach().cpu(), s0.detach())
        assert (lm.detach().cpu() - l0.detach()).abs().max().item() < 1e-11
        assert (Am.grad.cpu() - A0.grad).abs().max().item() < 1e-10

        # Singular matrix -> sign == 0, logabsdet == -inf
        As = A[0].clone()
        As[3] = As[2]
        ss, ls = torch.linalg.slogdet(As.to(DEVICE))
        assert ss.item() == 0.0 and ls.item() == float("-inf")

        # matrix_exp (small norm & large norm requiring scaling-and-squaring, fwd + bwd)
        for scale in [0.1, 2.5]:
            M = (torch.randn(2, 10, 10, dtype=torch.float64) * scale)
            M0 = M.clone().requires_grad_(True)
            e0 = torch.linalg.matrix_exp(M0)
            ge = torch.randn_like(e0) * 0.01
            e0.backward(ge)
            Mm = M.to(DEVICE).detach().requires_grad_(True)
            em = torch.linalg.matrix_exp(Mm)
            em.backward(ge.to(DEVICE))
            rel = (em.detach().cpu() - e0.detach()).abs().max().item() / max(1.0, e0.detach().abs().max().item())
            assert rel < 1e-11, f"matrix_exp scale={scale} fwd rel={rel:.3e}"
            rel_g = (Mm.grad.cpu() - M0.grad).abs().max().item() / max(1.0, M0.grad.abs().max().item())
            assert rel_g < 1e-10, f"matrix_exp scale={scale} bwd rel={rel_g:.3e}"
