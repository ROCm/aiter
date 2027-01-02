# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import os
import time
from unittest import mock

import pandas as pd
import torch
import torch.nn.functional as F
import torch.profiler as tpf
from torch.autograd import DeviceType

import aiter
import aiter.ops.rmsnorm as rmsnorm_ops
from aiter import dtypes, logger
from aiter.jit.utils import chip_info
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import (
    benchmark,
    checkAllclose,
    perftest,
    run_perftest,
)

# rmsnorm() runs its whole-row kernels for bf16 rows of hidden <= 8192 (n % 8 == 0) on these archs, except rows that
# are not whole 128-byte lines (n % 64 != 0 here) whose input (m * n * 2 bytes) fills the L2 (128 KiB per CU on
# gfx950). One-wave rows (n <= 512) run four to a workgroup (row_rmsnorm_rows_kernel) once m >= 8 * the CU count
# (3 * the CU count on gfx942);
# otherwise row_rmsnorm_kernel runs one row per workgroup: one 16-byte chunk per thread while m <= the CU count, above
# it two where that takes fewer waves, the thread count rounded up to whole 64-lane waves. On gfx942 below
# SMALL_GFX942_CUS CUs, rows wider than one wave run the other kernel past SMALL_GFX942_TWO_CHUNK_ROWS_PER_CU * the
# CU count rows unless two chunks per thread fill 1, 2, 4 or 8 whole waves. Must match rmsnorm() and
# row_rmsnorm::launch in csrc/kernels/rmsnorm_quant_kernels.cu.
ROW_KERNEL_GFX = ("gfx950", "gfx942")
ROWS_MIN_ROWS_PER_CU = 8
ROWS_MIN_ROWS_PER_CU_GFX942 = 3
SMALL_GFX942_CUS = 160
SMALL_GFX942_TWO_CHUNK_ROWS_PER_CU = 8


def kernels_launched(fn, fresh=None, label="", pattern=""):
    # fn's result and the kernels matching pattern it launched. The profiler now and then records no device kernel
    # at all; then the call fresh() returns, the same op on new operands made outside the profile, is profiled again
    # after a short pause, up to 3 times, with a warning each time. A profile with device kernels but not the
    # expected one is taken as it is.
    call = fn
    for attempt in range(4):
        if attempt:
            logger.warning(
                "profile recorded no device kernel, re-profiling %s (attempt %d/4)",
                label,
                attempt + 1,
            )
            call = fresh()
            time.sleep(0.075)
        torch.cuda.synchronize()
        with tpf.profile(activities=[tpf.ProfilerActivity.CUDA]) as prof:
            res = call()
            torch.cuda.synchronize()
        if attempt == 0:
            out = res
        events = prof.key_averages()
        names = [e.key for e in events if pattern in e.key]
        if fresh is None or any(e.device_type == DeviceType.CUDA for e in events):
            break
    return out, names


def rows_min_rows_per_cu(gfx=None):
    gfx = get_gfx_runtime() if gfx is None else gfx
    return ROWS_MIN_ROWS_PER_CU_GFX942 if gfx == "gfx942" else ROWS_MIN_ROWS_PER_CU


def cu_count():
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count


def row_kernel_config(dtype, m, n, gfx=None, cu_num=None, model_sensitive=False):
    """(kernel, template arguments, summary label) of the whole-row kernel rms_norm runs for a contiguous or
    row-strided (m, n) input, or None when it runs another kernel. gfx and cu_num are the device's by default;
    model_sensitive is the T5 call, which takes the same kernel with the T5 rounding.
    """
    gfx = get_gfx_runtime() if gfx is None else gfx
    if dtype != dtypes.bf16 or n % 8 or n > 8192 or gfx not in ROW_KERNEL_GFX:
        return None
    cu_num = cu_count() if cu_num is None else cu_num
    if n % 64 and m * n * 2 >= cu_num * (128 << 10):
        return None
    waves1, waves2 = -(-n // (8 * 64)), -(-n // (16 * 64))
    if waves1 == 1 and m >= rows_min_rows_per_cu(gfx) * cu_num:
        return "row_rmsnorm_rows_kernel", (4, model_sensitive), "4 rows x 64"
    if (
        gfx == "gfx942"
        and cu_num < SMALL_GFX942_CUS
        and waves1 > 1
        and m > SMALL_GFX942_TWO_CHUNK_ROWS_PER_CU * cu_num
        and (n % 1024 or (n // 1024) & (n // 1024 - 1))
    ):
        return None
    cpt, nt = (2, waves2 * 64) if m > cu_num and waves2 < waves1 else (1, waves1 * 64)
    return "row_rmsnorm_kernel", (cpt, nt, model_sensitive), f"{cpt} x {nt}"


def is_kernel(key, kernel, args):
    """Whether a profiler kernel name is aiter::row_rmsnorm::<kernel><args...>, demangled or mangled (the profiler
    reports either, depending on the stack)."""
    demangled = f"row_rmsnorm::{kernel}<{', '.join(str(a).lower() for a in args)}>"
    mangled = f"11row_rmsnorm{len(kernel)}{kernel}I{''.join(f'Lb{int(a)}E' if isinstance(a, bool) else f'Li{a}E' for a in args)}E"
    return demangled in key or mangled in key


@perftest()
def run_torch(input, weight, eps, residual=None):
    if residual is None:
        residual_out = None
        output = F.rms_norm(
            input=input, normalized_shape=(input.shape[-1],), weight=weight, eps=eps
        )
    else:
        residual_out = input + residual
        output = F.rms_norm(
            input=residual_out,
            normalized_shape=(input.shape[-1],),
            weight=weight,
            eps=eps,
        )
    return output, residual_out


@perftest()
def run_ck(input, weight, eps, residual=None, use_model_sensitive_rmsnorm=0):
    if residual is None:
        residual_out = None
        output = aiter.rms_norm(input, weight, eps, use_model_sensitive_rmsnorm)
    else:
        residual_out = torch.empty_like(input)
        output = torch.empty_like(input)
        aiter.rmsnorm2d_fwd_with_add(
            output,
            input,
            residual,
            residual_out,
            weight,
            eps,
            use_model_sensitive_rmsnorm=use_model_sensitive_rmsnorm,
        )
    return output, residual_out


@perftest()
def run_cu(input, weight, eps, residual=None):
    if residual is None:
        residual_out = None
        output = torch.empty_like(input)
        aiter.rms_norm_cu(output, input, weight, eps)
    else:
        aiter.fused_add_rms_norm_cu(input, residual, weight, eps)
        output = input
        residual_out = residual
    return output, residual_out


def test_rmsnorm_bf16_prefill(rows):
    width = 4096
    epsilon = 1e-5
    x = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(width, dtype=torch.bfloat16, device="cuda")
    expected = F.rms_norm(x.float(), (width,), weight.float(), epsilon).to(x.dtype)

    output = torch.full((rows + 1, width), 123, dtype=x.dtype, device=x.device)
    rmsnorm_ops.rmsnorm(output[:rows], x, weight, epsilon)
    torch.testing.assert_close(output[:rows], expected, rtol=1e-2, atol=2e-3)
    assert (output[rows] == 123).all()


def test_rmsnorm2d_fuseAdd(dtype, m, n):
    dim = (m, n)
    input = torch.randn(dim, dtype=dtype, device="cuda")
    weight = torch.randn(n, dtype=dtype, device="cuda")
    res = torch.randn(dim, dtype=dtype, device="cuda")
    # q, k, v = torch.split(hidden_stats, [6*n, n, n], dim=1)
    # input = k
    (a, res_a, *_), avg_a = run_torch(input, weight, 1e-5, residual=res)
    (b, res_b, *_), avg_b = run_ck(input, weight, 1e-5, residual=res)
    (c, res_c, *_), avg_c = run_ck(
        input, weight, 1e-5, residual=res, use_model_sensitive_rmsnorm=1
    )
    (_d, _res_d, *_), _avg_d = run_cu(input, weight, 1e-5, residual=res)

    msg = f"[perf] dim: {dim!s:<20}, dtype: {dtype}, torch avg: {avg_a:<8.2f} us, ck avg: {avg_b:<8.2f} us, cu avg: {avg_c:<8.2f} us,uplift: {avg_a/avg_b-1:<5.1%}"
    checkAllclose(a, b, atol=0.03, msg=msg)
    checkAllclose(res_a, res_b, msg="ck res check (NO_SPECIFIC_MODEL)")

    checkAllclose(a, c, atol=0.03, msg=msg)
    checkAllclose(res_a, res_c, msg="ck res check (T5_MODEL_LIKE)")
    # checkAllclose(a, d, atol=0.03, msg='cu')
    # checkAllclose(res_a, res_d, atol=0.01, msg='cu res check')

    # gemma_norm: opus folds (weight + 1); reference uses weight (w + 1). Fresh tensors
    # because run_cu above rewrites input/res in place.
    gx = torch.randn(dim, dtype=dtype, device="cuda")
    gr = torch.randn(dim, dtype=dtype, device="cuda")
    gout = torch.empty_like(gx)
    gres = torch.empty_like(gx)
    aiter.rmsnorm2d_fwd_with_add(gout, gx, gr, gres, weight, 1e-5, gemma_norm=True)
    (g, gres_ref, *_), _ = run_torch(gx, (weight + 1).to(dtype), 1e-5, residual=gr)
    checkAllclose(g, gout, atol=0.03, msg="gemma out")
    checkAllclose(gres_ref, gres, msg="gemma res check")


def _check_t5(x, weight, eps, out, msg, residual=None, gemma_norm=False, max_ulps=16):
    """Each row of out has to be the T5 formula exactly (the sum rounded to the input dtype
    before it is normalized, the normalized value rounded before the weight multiply), for
    some 1/rms within max_ulps of the reference one: the kernel sums the squares in another
    order and uses a fast rsqrt. Comparing against one 1/rms instead fails at random, since
    equal sums that land on a rounding tie flip together. max_ulps is not a tolerance on
    out: the window only selects the 1/rms, and the row still has to match bitwise."""
    s = x if residual is None else (x.float() + residual.float()).to(x.dtype)
    sf = s.float()
    rcp_bits = torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + eps).view(torch.int32)
    w = weight.float() + (1.0 if gemma_norm else 0.0)
    matched = torch.zeros(rcp_bits.shape, dtype=torch.bool, device=x.device)
    for k in range(-max_ulps, max_ulps + 1):
        rcp = (rcp_bits + k).view(torch.float32)
        ref = ((sf * rcp).to(x.dtype).float() * w).to(x.dtype)
        matched |= (ref == out).all(-1, keepdim=True)
    bad = int((~matched).sum())
    assert bad == 0, msg + f": {bad} rows fit no 1/rms within {max_ulps} ulps"


def _check_within_2_ulps(ref, out, msg):
    """A 1-ulp flip of the rounded normalized value can become 2 ulps after the weight
    multiply."""
    info = torch.finfo(ref.dtype)
    a, b = ref.float(), out.float()
    ulp = info.eps * torch.maximum(a.abs(), b.abs()) + info.tiny * info.eps
    off = (a - b).abs() > 2 * ulp
    assert not off.any(), msg + f": {int(off.sum())} elements off by more than 2 ulps"


def test_rmsnorm2d_model_sensitive(dtype, m, n):
    """use_model_sensitive_rmsnorm=1 gives the T5 rounding on the HIP path, in agreement
    with opus T5."""
    eps = 1e-6
    x = torch.randn((m, n), dtype=dtype, device="cuda") * 4
    res = torch.randn((m, n), dtype=dtype, device="cuda") * 30
    res[:, 7] = 2900.0  # a massive activation, as on an attention sink token
    weight = (torch.rand(n, device="cuda") * 2).to(dtype)
    msg = f"[model sensitive] dim: {(m, n)!s:<12}, dtype: {dtype}, "
    if not rmsnorm_ops._use_hip_common(x, 1, hip_model_sensitive=True):
        return False  # this test covers the HIP path; e.g. gfx1250 sends N % 8 != 0 to opus
    ref_res = (x.float() + res.float()).to(dtype)
    for gemma in (False, True):
        out, res_out = torch.empty_like(x), torch.empty_like(x)
        aiter.rmsnorm2d_fwd_with_add(
            out,
            x,
            res,
            res_out,
            weight,
            eps,
            gemma_norm=gemma,
            use_model_sensitive_rmsnorm=1,
        )
        opus_out, opus_res = torch.empty_like(x), torch.empty_like(x)
        rmsnorm_ops.rmsnorm2d_fwd_with_add_opus(
            opus_out,
            x,
            res,
            opus_res,
            weight,
            eps,
            use_model_sensitive_rmsnorm=1,
            gemma_norm=gemma,
        )
        assert torch.equal(res_out, ref_res), msg + f"gemma {gemma} residual_out"
        _check_t5(x, weight, eps, out, msg + f"gemma {gemma} add out", res, gemma)
        _check_within_2_ulps(opus_out, out, msg + f"gemma {gemma} add out vs opus")
        # in place, as vLLM calls it: out aliases input, residual_out aliases residual
        xi, ri = x.clone(), res.clone()
        aiter.rmsnorm2d_fwd_with_add(
            xi,
            xi,
            ri,
            ri,
            weight,
            eps,
            gemma_norm=gemma,
            use_model_sensitive_rmsnorm=1,
        )
        assert torch.equal(xi, out) and torch.equal(ri, res_out), (
            msg + f"gemma {gemma} in place"
        )
    y = aiter.rms_norm(res, weight, eps, 1)
    _check_t5(res, weight, eps, y, msg + "out")
    _check_within_2_ulps(
        rmsnorm_ops.rmsnorm2d_fwd_opus(res, weight, eps, 1), y, msg + "out vs opus"
    )
    return True


def test_rmsnorm2d_model_sensitive_row(m, n, strided=False):
    """T5 bf16 rms_norm runs the whole-row kernel wherever the call without T5 does, with the T5 rounding."""
    dtype = dtypes.bf16
    eps = 1e-6
    weight = (torch.rand(n, device="cuda") * 2).to(dtype)
    label = f"[model sensitive row] ({m}, {n}){' strided' if strided else ''}"

    def make_x():
        shape = (m, n + 64) if strided else (m, n)
        return torch.randn(shape, dtype=dtype, device="cuda")[:, :n].mul_(4)

    def fresh():
        x2 = make_x()
        return lambda: aiter.rms_norm(x2, weight, eps, 1)

    x = make_x()
    y, names = kernels_launched(
        lambda: aiter.rms_norm(x, weight, eps, 1),
        fresh,
        label=label,
        pattern="row_rmsnorm",
    )
    cfg = row_kernel_config(dtype, m, n, model_sensitive=True)
    ok = (
        not names
        if cfg is None
        else len(names) == 1 and is_kernel(names[0], cfg[0], cfg[1])
    )
    assert (
        ok
    ), f"{label}: expected {'no row kernel' if cfg is None else f'{cfg[0]}{list(cfg[1])}'}, got {names}"
    _check_t5(x, weight, eps, y, label)


def test_rmsnorm2d_model_sensitive_dispatch():
    """T5 takes the HIP kernel only where it has the T5 variant: rmsnorm and add +
    rmsnorm without quant."""
    x = torch.empty((1, 4096), dtype=dtypes.bf16)
    assert not rmsnorm_ops._use_hip_common(
        x, 1
    ), "T5 without hip_model_sensitive (the quant callers) expected on opus"
    assert rmsnorm_ops._use_hip_common(
        x, 1, hip_model_sensitive=True
    ), "T5 rmsnorm expected on HIP"
    assert not rmsnorm_ops._use_hip_common(
        torch.empty((1, 16384), dtype=dtypes.bf16), 1, hip_model_sensitive=True
    ), "T5 with hidden > 8192 expected on opus"
    assert not rmsnorm_ops._use_hip_common(
        torch.empty((1, 8192), dtype=dtypes.bf16)[:, ::2], 1, hip_model_sensitive=True
    ), "T5 with a column stride other than 1 expected on opus"


def test_rmsnorm2d_model_sensitive_bad_operands():
    """T5 rejects the operands that opus rejects: the HIP kernel checks neither the weight
    nor the dtypes of out and the residuals."""
    n = 2048
    x = torch.randn((4, n), dtype=dtypes.bf16, device="cuda")
    buf = torch.randn(2 * n, dtype=dtypes.bf16, device="cuda")
    ok = {
        "weight": buf[:n].clone(),
        "out": torch.empty_like(x),
        "residual_in": x.clone(),
        "residual_out": torch.empty_like(x),
    }
    for name, key, bad in (
        ("short weight", "weight", buf[: n // 2]),
        ("fp32 weight", "weight", buf[:n].float()),
        ("strided weight", "weight", buf[::2]),
        ("fp16 out", "out", torch.empty_like(x, dtype=dtypes.fp16)),
        ("fp32 residual_in", "residual_in", x.float()),
        ("fp32 residual_out", "residual_out", torch.empty_like(x, dtype=torch.float32)),
    ):
        t = {**ok, key: bad}
        for add in (False, True) if key == "weight" else (True,):
            try:
                if add:
                    aiter.rmsnorm2d_fwd_with_add(
                        t["out"],
                        x,
                        t["residual_in"],
                        t["residual_out"],
                        t["weight"],
                        1e-5,
                        use_model_sensitive_rmsnorm=1,
                    )
                else:
                    aiter.rms_norm(x, t["weight"], 1e-5, 1)
            except AssertionError:
                continue
            raise AssertionError(f"[model sensitive] {name} accepted, add {add}")


def test_rmsnorm2d_model_sensitive_strided(dtype, m, n):
    """T5 with a column stride other than 1, or with rows of out or residual_out that overlap,
    gives the opus result: the HIP kernel takes only the row stride, so it must not get these
    tensors."""
    eps = 1e-5
    x = torch.randn((m, 2 * n), dtype=dtype, device="cuda")[:, ::2]
    xc = x.contiguous()
    res = torch.randn((m, n), dtype=dtype, device="cuda")
    weight = torch.randn(n, dtype=dtype, device="cuda")
    msg = f"[model sensitive strided] dim: {(m, n)!s:<12}, dtype: {dtype}, "
    ref_y = rmsnorm_ops.rmsnorm2d_fwd_opus(xc, weight, eps, 1)
    assert torch.equal(aiter.rms_norm(x, weight, eps, 1), ref_y), msg + "rms_norm"
    ref_out, ref_res = torch.empty_like(xc), torch.empty_like(xc)
    rmsnorm_ops.rmsnorm2d_fwd_with_add_opus(
        ref_out, xc, res, ref_res, weight, eps, use_model_sensitive_rmsnorm=1
    )

    def strided(v):
        return torch.empty((m, 2 * n), dtype=dtype, device="cuda")[:, ::2].copy_(v)

    def overlapping(v):
        # every row at the same address
        return torch.empty((1, n), dtype=dtype, device="cuda").expand(m, n)

    for name, layout in [
        (name, strided) for name in ("input", "out", "residual_in", "residual_out")
    ] + [(name, overlapping) for name in ("out", "residual_out")]:
        t = {
            "input": xc,
            "out": torch.empty_like(xc),
            "residual_in": res.clone(),
            "residual_out": torch.empty_like(xc),
        }
        t[name] = layout(t[name])
        try:
            aiter.rmsnorm2d_fwd_with_add(
                t["out"],
                t["input"],
                t["residual_in"],
                t["residual_out"],
                weight,
                eps,
                use_model_sensitive_rmsnorm=1,
            )
        except AssertionError:
            continue  # opus refuses this layout
        assert torch.equal(t["out"], ref_out), msg + f"out, {layout.__name__} {name}"
        assert torch.equal(t["residual_out"], ref_res), (
            msg + f"residual_out, {layout.__name__} {name}"
        )


def test_rmsnorm2d_row_tail(dtype, m, n):
    """Every element of rows whose length is not a multiple of 8 is written."""
    x = torch.randn((m, n), dtype=dtype, device="cuda")
    res = torch.randn((m, n), dtype=dtype, device="cuda")
    weight = torch.randn(n, dtype=dtype, device="cuda")
    out = torch.full_like(x, float("nan"))
    res_out = torch.full_like(x, float("nan"))
    aiter.rmsnorm2d_fwd_with_add(out, x, res, res_out, weight, 1e-5)
    y = aiter.rms_norm(x, weight, 1e-5)
    added = x.float() + res.float()
    ref = F.rms_norm(added, (n,), weight.float(), 1e-5)
    ref_y = F.rms_norm(x.float(), (n,), weight.float(), 1e-5)
    msg = f"[row tail] dim: {(m, n)!s:<12}, dtype: {dtype}, "
    assert torch.isfinite(out).all() and torch.isfinite(res_out).all(), (
        msg + "unwritten"
    )
    tail = slice(n - 8, n)
    for name, a, b in (
        ("out", out, ref),
        ("residual_out", res_out, added),
        ("y", y, ref_y),
    ):
        err = checkAllclose(
            b[:, tail], a[:, tail].float(), atol=0.03, tol_err_ratio=0, msg=msg + name
        )
        assert err == 0, msg + name


_GUARD_PAD = 64


def _guarded(m, n, dtype, guard):
    """An ``(m, n)`` tensor inside a larger buffer; every other element holds ``guard``."""
    numel = m * n
    if dtype == dtypes.fp8:
        buf = torch.full(
            (2 * _GUARD_PAD + numel,), guard, dtype=torch.uint8, device="cuda"
        )
        return buf, buf[_GUARD_PAD : _GUARD_PAD + numel].view(dtype).view(m, n)
    buf = torch.full((2 * _GUARD_PAD + numel,), guard, dtype=dtype, device="cuda")
    return buf, buf[_GUARD_PAD : _GUARD_PAD + numel].view(m, n)


def _guards_changed(buf, numel, guard):
    """Guard elements of ``_guarded``'s buffer that no longer hold ``guard``."""
    g = torch.full((1,), guard, dtype=buf.dtype, device=buf.device)
    return int((buf[:_GUARD_PAD] != g).sum() + (buf[_GUARD_PAD + numel :] != g).sum())


def test_rmsnorm2d_row_bound(dtype, m, n):
    """Nothing is read or written past a row that is not a whole number of 4-byte words.

    That is an odd N for the 16-bit input and output, and N % 4 != 0 for the 8-bit
    output of the fused quant. Outputs sit inside sentinel-filled buffers, so a write
    past a row lands on a sentinel or on the next row; inputs sit inside buffers whose
    guards are large, so a read past the last row changes that row."""
    eps = 1e-5
    _, x = _guarded(m, n, dtype, 100.0)
    _, res = _guarded(m, n, dtype, 100.0)
    w = _guarded(1, n, dtype, 100.0)[1].view(n)
    x.copy_(torch.randn((m, n), dtype=dtype, device="cuda"))
    res.copy_(torch.randn((m, n), dtype=dtype, device="cuda"))
    w.copy_(torch.rand(n, device="cuda").add(0.5).to(dtype))
    added = x.float() + res.float()
    ref_add = F.rms_norm(added, (n,), w.float(), eps)
    ref = F.rms_norm(x.float(), (n,), w.float(), eps)
    msg = f"[row bound] dim: {(m, n)!s:<12}, dtype: {dtype}, "

    out_buf, out = _guarded(m, n, dtype, 12345.0)
    res_buf, res_out = _guarded(m, n, dtype, 12345.0)
    aiter.rmsnorm2d_fwd_with_add(out, x, res, res_out, w, eps)
    y = aiter.rms_norm(x, w, eps)
    for name, buf in (("out", out_buf), ("residual_out", res_buf)):
        changed = _guards_changed(buf, m * n, 12345.0)
        assert changed == 0, msg + f"{name}: {changed} elements written past the tensor"
    for name, a, b in (
        ("out", out, ref_add),
        ("residual_out", res_out, added),
        ("y", y, ref),
    ):
        err = checkAllclose(b, a.float(), atol=0.03, tol_err_ratio=0, msg=msg + name)
        assert err == 0, msg + name

    for name, with_add, q_ref in (("quant", False, ref), ("add quant", True, ref_add)):
        q_buf, q = _guarded(m, n, dtypes.fp8, 0xA5)
        s_buf = torch.full(
            (2 * _GUARD_PAD + m,), 12345.0, dtype=dtypes.fp32, device="cuda"
        )
        scale = s_buf[_GUARD_PAD : _GUARD_PAD + m].view(m, 1)
        written = [("out", q_buf, m * n, 0xA5), ("scale", s_buf, m, 12345.0)]
        if with_add:
            r_buf, r_out = _guarded(m, n, dtype, 12345.0)
            aiter.rmsnorm2d_fwd_with_add_dynamicquant(q, x, res, r_out, scale, w, eps)
            written.append(("residual_out", r_buf, m * n, 12345.0))
            err = checkAllclose(
                added,
                r_out.float(),
                atol=0.03,
                tol_err_ratio=0,
                msg=msg + f"{name} residual_out",
            )
            assert err == 0, msg + f"{name} residual_out"
        else:
            aiter.rmsnorm2d_fwd_with_dynamicquant(q, x, scale, w, eps)
        for what, buf, numel, guard in written:
            changed = _guards_changed(buf, numel, guard)
            assert changed == 0, (
                msg + f"{name} {what}: {changed} elements written past the tensor"
            )
        # fp8 (e4m3) rounds a value by up to 1/16 of itself; a byte that another row
        # wrote, or that was computed from an element past the row, is further off.
        tol = 0.07 * q_ref.abs() + q_ref.abs().amax(dim=1, keepdim=True) / 448
        bad = ((q.float() * scale - q_ref).abs() > tol).sum().item()
        assert bad == 0, msg + f"{name} out: {bad} elements off the reference"


def test_rmsnorm_hip_refuses_partial_words():
    """Each of the four HIP entry points refuses a row that is not a whole number of
    4-byte words (an odd N, and N % 4 != 0 with the 8-bit output of the two quant
    entries) and writes nothing."""
    for name, n in (
        ("rmsnorm", 1003),
        ("add_rmsnorm", 1003),
        ("rmsnorm_quant", 1002),
        ("rmsnorm_quant", 1003),
        ("add_rmsnorm_quant", 1002),
        ("add_rmsnorm_quant", 1003),
    ):
        quant = name.endswith("_quant")
        x = torch.randn((2, n), dtype=dtypes.bf16, device="cuda")
        w = torch.ones(n, dtype=dtypes.bf16, device="cuda")
        out_buf, out = _guarded(2, n, dtypes.fp8 if quant else dtypes.bf16, 0x5A)
        args, written = [out, x], [("out", out_buf, 0x5A)]
        if name.startswith("add_"):
            res_buf, res_out = _guarded(2, n, dtypes.bf16, 12345.0)
            args += [torch.randn_like(x), res_out]
            written.append(("residual_out", res_buf, 12345.0))
        if quant:
            scale = torch.full((2, 1), 12345.0, dtype=dtypes.fp32, device="cuda")
            args.append(scale)
            written.append(("scale", scale, 12345.0))
        try:
            getattr(rmsnorm_ops, name)(*args, w, 1e-5)
        except RuntimeError as exc:
            assert "whole 4-byte words" in str(exc), exc
        else:
            raise AssertionError(f"[row bound] {name} accepted n = {n}")
        torch.cuda.synchronize()
        for what, buf, guard in written:
            g = torch.full((1,), guard, dtype=buf.dtype, device="cuda")
            assert bool((buf == g).all()), f"[row bound] {name}, n = {n}: wrote {what}"


def _strided_views():
    """(label, x, row stride for opus, HIP serves it) per layout. The row stride is what
    opus addresses the view with, None where it has to copy it.

    The first two transposes lie in larger buffers. Code that takes stride(-2) for the row
    stride reads other elements there, and none past the end."""
    bf16, fp16, fp32 = dtypes.bf16, dtypes.fp16, dtypes.fp32

    def randn(*shape, dtype=bf16):
        return torch.randn(shape, dtype=dtype, device="cuda")

    return (
        ("3d slice", randn(4, 5, 16)[:, :2, :], None, False),
        ("3d transpose", randn(8, 2, 4, 16)[0].transpose(0, 1), None, False),
        ("3d size1 transpose", randn(8, 1, 4, 16)[0].transpose(0, 1), 16, False),
        (
            "3d size1 stride0",
            randn(4, 1, 16).as_strided((4, 1, 16), (16, 0, 1)),
            16,
            False,
        ),
        ("3d size1 slice", randn(4, 5, 16)[:, :1, :], 80, False),
        ("3d last-dim slice", randn(2, 4, 32)[:, :, :16], 32, False),
        ("3d leading-size1 slice", randn(1, 4, 32)[:, :, :16], 32, False),
        ("3d last-dim step", randn(2, 4, 32)[:, :, ::2], None, False),
        ("hidden1 transpose", randn(1, 4).transpose(0, 1), 1, False),
        ("hidden1 step", randn(4, 8).transpose(0, 1)[::2, :1], 2, False),
        ("2d fp32 row-strided", randn(4, 32, dtype=fp32)[:, :16], 32, False),
        ("2d bf16 row-strided", randn(4, 32)[:, :16], 32, True),
        ("2d bf16 last-dim step", randn(4, 2048)[:, ::2], None, False),
        ("2d fp16 last-dim step", randn(4, 32, dtype=fp16)[:, ::2], None, False),
        ("2d bf16 last-dim expand", randn(4, 16)[:, :1].expand(4, 16), None, False),
        ("2d bf16 transpose", randn(16, 4).transpose(0, 1), None, False),
    )


def _check_strided_view(label, x, row_stride, hip):
    eps = 1e-5
    hidden = x.shape[-1]
    atol = 1e-4 if x.dtype == dtypes.fp32 else 0.03
    w = torch.randn(hidden, dtype=x.dtype, device="cuda")
    res = torch.randn(x.shape, dtype=x.dtype, device="cuda")
    out = torch.full(x.shape, float("nan"), dtype=x.dtype, device="cuda")
    res_out = torch.full(x.shape, float("nan"), dtype=x.dtype, device="cuda")
    aiter.rmsnorm2d_fwd_with_add(out, x, res, res_out, w, eps)
    out_plain = aiter.rms_norm(x, w, eps)
    added = x.float() + res.float()
    for name, got, expected in (
        ("add out", out, F.rms_norm(added, (hidden,), w.float(), eps)),
        ("add residual_out", res_out, added),
        ("plain out", out_plain, F.rms_norm(x.float(), (hidden,), w.float(), eps)),
    ):
        err = checkAllclose(
            expected,
            got.float(),
            atol=atol,
            tol_err_ratio=0,
            msg=f"[{label}] {name}",
        )
        assert err == 0, f"[{label}] {name}"
    # The opus wrapper alone and the fake op of torch.compile return the same layout.
    for make in (rmsnorm_ops.rmsnorm2d_fwd_opus, rmsnorm_ops._rms_norm_fwd_fake):
        got = make(x, w, eps).stride()
        assert got == out_plain.stride(), f"[{label}] {make.__name__}: strides {got}"
    # The values are right with a needless copy or on the slower kernel too.
    got = rmsnorm_ops._opus_row_stride(x)
    assert got == row_stride, f"[{label}] row stride {got}, expected {row_stride}"
    got = rmsnorm_ops._use_hip_common(x, 0)
    assert got == hip, f"[{label}] expected on {'HIP' if hip else 'opus'}"


def test_rmsnorm2d_opus_strided():
    """rms_norm and rmsnorm2d_fwd_with_add read strided and size-1-axis views right.

    opus takes one row stride: a view that matches row * in_s + col is passed as it is and
    any other one is copied. The HIP kernel takes 2-D views with adjacent row elements.
    """
    for case in _strided_views():
        _check_strided_view(*case)


def test_rmsnorm2d_model_sensitive_views():
    """T5 uses the same input row strides and contiguous result layout as plain RMSNorm."""
    eps = 1e-5
    for label, x, _, hip in _strided_views():
        w = torch.randn(x.shape[-1], dtype=x.dtype, device=x.device)
        res = torch.randn(x.shape, dtype=x.dtype, device=x.device)
        out, res_out = torch.empty_like(res), torch.empty_like(res)
        assert rmsnorm_ops._use_hip_common(x, 1, hip_model_sensitive=True) == hip, label
        y = aiter.rmsnorm2d_fwd(x, w, eps, 1)
        assert y.is_contiguous(), label
        assert (
            y.stride() == rmsnorm_ops._rms_norm_fwd_fake(x, w, eps, 1).stride()
        ), label
        _check_t5(x, w, eps, y, label)
        aiter.rmsnorm2d_fwd_with_add(
            out, x, res, res_out, w, eps, use_model_sensitive_rmsnorm=1
        )
        assert torch.equal(res_out, (x.float() + res.float()).to(x.dtype)), label
        _check_t5(x, w, eps, out, label, res)


def test_rmsnorm_empty_stepped_view():
    """With zero rows even a unit column stride must not select a zero-block HIP launch."""
    w = torch.ones(32, dtype=dtypes.bf16, device="cuda")
    buf = torch.empty((0, 64), dtype=dtypes.bf16, device="cuda")
    for x, t5 in itertools.product((buf[:, :32], buf[:, ::2]), (1, 0)):
        assert not rmsnorm_ops._use_hip_common(
            x, t5, hip_model_sensitive=True
        ), "empty view selected HIP"
        assert aiter.rms_norm(x, w, 1e-5, t5).shape == (0, 32)
        out, res_out = torch.empty_like(x), torch.empty_like(x)
        aiter.rmsnorm2d_fwd_with_add(
            out, x, x, res_out, w, 1e-5, use_model_sensitive_rmsnorm=t5
        )
    assert float(torch.ones(1, device="cuda").add_(1)) == 2


# The operands of each op whose layout is checked. The first four are the HIP entry points;
# the smoothquant op runs on opus only.
_ROW_OPERANDS = {
    "rmsnorm": ("out", "input", "weight"),
    "add_rmsnorm": ("out", "input", "residual_in", "residual_out", "weight"),
    "rmsnorm_quant": ("out", "input", "weight", "scale"),
    "add_rmsnorm_quant": (
        "out",
        "input",
        "residual_in",
        "residual_out",
        "weight",
        "scale",
    ),
    "rmsnorm2d_fwd_with_dynamicquant": ("out", "input"),
    "rmsnorm2d_fwd_with_add_smoothquant": (
        "out",
        "input",
        "residual_in",
        "residual_out",
        "unquant",
        "scale",
        "xscale",
    ),
}


def _refuses_stepped_row(op, stepped, step=2, m=4, n=64):
    """Call `op` with a view of a wider buffer as its operand `stepped`: every second element
    of each row, or its first element n times with step = 0."""
    msg = f"[stepped row] {op}, {stepped}, step {step}"
    quant, opus = "quant" in op, op.endswith("smoothquant")
    dtype = dtypes.fp32 if opus else dtypes.bf16
    written, args = [], {}
    for name in ("out", "input", "residual_in", "residual_out", "unquant", "weight"):
        shape = (n,) if name == "weight" else (m, n)
        wide = (*shape[:-1], 2 * n) if name == stepped else shape
        if name in ("out", "residual_out", "unquant"):
            dt = dtypes.i8 if quant and name == "out" else dtype
            buf = torch.full(wide, 77, dtype=dt, device="cuda")
            written.append((name, buf))
        else:
            buf = torch.randn(wide, dtype=dtype, device="cuda")
        if name == stepped:
            buf = buf[..., ::2] if step else buf[..., :1].expand(shape)
        args[name] = buf
    a, eps = args, 1e-5
    call = [a["out"], a["input"]]
    if "add" in op:
        call += [a["residual_in"], a["residual_out"]]
    if opus:
        cols = 2 if stepped == "xscale" else 1
        call.append(torch.ones(cols * n, dtype=dtypes.fp32, device="cuda")[::cols])
    if quant:
        cols = 2 if stepped == "scale" else 1
        scale = torch.full((m, cols), 77.0, dtype=dtypes.fp32, device="cuda")
        call.append(scale[:, ::cols])
        written.append(("scale", scale))
    call += [a["weight"], eps]
    if opus:
        call.append(a["unquant"])
    try:
        getattr(rmsnorm_ops, op)(*call)
    except (RuntimeError, AssertionError) as exc:
        assert "adjacent elements" in str(exc) or "contiguous" in str(exc), exc
    else:
        raise AssertionError(f"{msg}: accepted")
    torch.cuda.synchronize()
    for name, buf in written:
        assert bool((buf == 77).all()), f"{msg}: wrote {name}"


def test_rmsnorm_refuses_stepped_rows():
    """An operand whose row elements are not adjacent, or a scale that is not packed, is
    refused with nothing written where no kernel can address it: by the four HIP entry points
    and by the fused quant on opus."""
    for op, operands in _ROW_OPERANDS.items():
        for stepped in operands:
            _refuses_stepped_row(op, stepped)
    for op in ("rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"):
        _refuses_stepped_row(op, "weight", step=0)


def test_rmsnorm_transposed_shuffled_scale():
    """With shuffle_scale the kernel writes the scale of group g, row r at g * m + r, so a
    (m, groups) scale may be the transpose of a packed (groups, m) buffer."""
    m, n, group = 4, 256, 128
    x = torch.randn((m, n), dtype=dtypes.bf16, device="cuda")
    w = torch.ones(n, dtype=dtypes.bf16, device="cuda")
    out = torch.empty((m, n), dtype=dtypes.i8, device="cuda")
    res_out = torch.empty_like(x)
    for name, rows in (
        ("rmsnorm_quant", (out, x)),
        ("add_rmsnorm_quant", (out, x, x, res_out)),
    ):
        op = getattr(rmsnorm_ops, name)
        packed = torch.full((m, n // group), -1.0, dtype=dtypes.fp32, device="cuda")
        turned = torch.full((n // group, m), -2.0, dtype=dtypes.fp32, device="cuda").t()
        op(*rows, packed, w, 1e-5, group)
        op(*rows, turned, w, 1e-5, group, True)
        assert torch.equal(packed, turned), f"[shuffled scale] {name}"


def test_rmsnorm2d_fuseAdd_deterministic(dtype, m, n, runs=5):
    """The block reduction does not race: repeated calls on the same inputs agree bit for bit."""
    x = torch.randn((m, n), dtype=dtype, device="cuda")
    res = torch.randn((m, n), dtype=dtype, device="cuda")
    weight = torch.randn(n, dtype=dtype, device="cuda")
    first = None
    for _ in range(runs):
        out = torch.empty_like(x)
        res_out = torch.empty_like(x)
        aiter.rmsnorm2d_fwd_with_add(out, x, res, res_out, weight, 1e-5)
        if first is None:
            first = out
        else:
            bad_rows = (out != first).any(dim=1).sum().item()
            assert (
                bad_rows == 0
            ), f"[deterministic] dim: {(m, n)}, {bad_rows} rows differ"


def test_rmsnorm2d_repeatable(dtype, m, n, runs=5):
    """rms_norm gives the same bits on every call with the same input. A store whose data registers are overwritten
    before it has read them gives a different wrong result from run to run, at large M.
    """
    x = torch.randn((m, n), dtype=dtype, device="cuda")
    weight = torch.randn(n, dtype=dtype, device="cuda")
    first = aiter.rms_norm(x, weight, 1e-5).view(torch.int16)
    for i in range(1, runs):
        out = aiter.rms_norm(x, weight, 1e-5).view(torch.int16)
        bad = (out != first).sum().item()
        assert (
            bad == 0
        ), f"[repeatable] dim: {(m, n)}, run {i}: {bad} elements differ from run 0"


def test_rmsnorm2d_extremes(m, n):
    """bf16 rows at both ends of the range against torch, which forms (x * r) * w. Near the bf16 maximum the sum of
    squares overflows, r is 0 and the output is 0; with a weight above 1, x * w formed first overflows to inf and
    gives NaN. Tiny rows (all below 1e-37) with weights below 1 keep their values, scaled up by r; x * w formed first
    falls below the smallest normal float and is flushed to 0. Denormal inputs are left out: the module is built to
    flush them to zero, which rms_norm's kernels all do and torch does not."""
    dtype = dtypes.bf16
    big = torch.finfo(dtype).max
    g = torch.Generator(device="cuda").manual_seed(m * n)
    p = torch.randn((6, n), generator=g, device="cuda")
    sign = torch.where(p[5] < 0, -1.0, 1.0)
    p[0] = big
    p[1] = big
    p[1, 1::2] = -big
    p[2] = p[2] * 0.01
    p[2, n - 1] = big
    p[3] = 1.2e-38
    p[4] = torch.finfo(torch.float32).tiny
    p[5] = (1.2e-38 + torch.rand(n, generator=g, device="cuda") * 8.8e-38) * sign
    u = torch.rand(n, generator=g, device="cuda")
    for name, rows, wname, w, rtol in (
        ("near max", p[:3], "w = 2", torch.full((n,), 2.0, device="cuda"), 0),
        ("near max", p[:3], "w in [1, 2)", 1 + u, 0),
        ("tiny", p[3:], "w = 0.5", torch.full((n,), 0.5, device="cuda"), 1e-2),
        ("tiny", p[3:], "w in [0.25, 1)", 0.25 + 0.75 * u, 1e-2),
    ):
        x = rows.to(dtype).repeat(-(-m // 3), 1)[:m].contiguous()
        w = w.to(dtype)
        out = aiter.rms_norm(x, w, 1e-5).float()
        ref = F.rms_norm(x.float(), (n,), w.float(), 1e-5)
        msg = f"[extremes] dim: {(m, n)!s:<12}, {name}, {wname}"
        err = checkAllclose(ref, out, rtol=rtol, atol=0, tol_err_ratio=0, msg=msg)
        assert err == 0, msg


def test_rmsnorm2d_tail_dispatch_follows_device():
    """GPU_ARCHS names the build target. A gfx1250 device keeps rows with N % 8 != 0
    off the HIP kernel whatever GPU_ARCHS says."""
    x = torch.empty((1, 1002), dtype=dtypes.bf16)
    x_odd = torch.empty((1, 1003), dtype=dtypes.bf16)
    old_archs = os.environ.get("GPU_ARCHS")
    os.environ["GPU_ARCHS"] = "gfx942"
    chip_info.get_gfx.cache_clear()
    chip_info.get_gfx_custom_op_core.cache_clear()
    try:
        for device, hip in (("gfx1250", False), ("gfx942", True)):
            with mock.patch.object(
                rmsnorm_ops, "get_gfx_runtime", return_value=device, create=True
            ):
                assert rmsnorm_ops._use_hip_common(x, 0) == hip, (
                    f"[tail dispatch] device {device}, GPU_ARCHS=gfx942: "
                    f"expected {'HIP' if hip else 'opus'}"
                )
                # No device takes a row that is not a whole number of 4-byte words:
                # an odd N, or N % 4 != 0 with the 8-bit output of the fused quant.
                assert not rmsnorm_ops._use_hip_common(
                    x_odd, 0
                ), f"[tail dispatch] device {device}: odd N expected on opus"
                assert not rmsnorm_ops._use_hip_common(x, 0, 1), (
                    f"[tail dispatch] device {device}: N % 4 != 0 with an 8-bit "
                    "output expected on opus"
                )
    finally:
        if old_archs is None:
            os.environ.pop("GPU_ARCHS", None)
        else:
            os.environ["GPU_ARCHS"] = old_archs
        chip_info.get_gfx.cache_clear()
        chip_info.get_gfx_custom_op_core.cache_clear()


@benchmark()
def test_rmsnorm2d(dtype, m, n, strided=False, unaligned=None):
    """aiter.rms_norm and the Opus RMSNorm (rms_norm_cu) against torch in fp32, on a contiguous or a row-strided
    input (the first n columns of an (m, n + 64) tensor); asserts that the whole-row kernel runs exactly where it
    should, in the configuration the dispatch rule gives. unaligned breaks the whole-row kernel's alignment gate:
    "x stride" (rows n + 4 elements apart), "x offset" or "w offset" (the tensor starts 8 bytes into its buffer).
    """

    def make_x():
        if unaligned == "x stride":
            return torch.randn((m, n + 4), dtype=dtype, device="cuda")[:, :n]
        if unaligned == "x offset":
            return torch.randn(m * n + 4, dtype=dtype, device="cuda")[4:].view(m, n)
        return (
            torch.randn((m, n + 64), dtype=dtype, device="cuda")[:, :n]
            if strided
            else torch.randn((m, n), dtype=dtype, device="cuda")
        )

    x = make_x()
    if unaligned == "w offset":
        weight = torch.randn(n + 4, dtype=dtype, device="cuda")[4:]
    else:
        weight = torch.randn(n, dtype=dtype, device="cuda")
    ref = F.rms_norm(x.float(), (n,), weight.float(), 1e-5)
    label = f"rms_norm {dtype} ({m}, {n}){' strided' if strided else ''}{f' {unaligned}' if unaligned else ''}"
    out_cu = torch.empty_like(x)

    def opus(x, weight, eps):
        aiter.rms_norm_cu(out_cu, x, weight, eps)
        return out_cu

    # rms_norm_opus takes a 2-D row-strided input as it is, so both layouts here run on Opus
    candidates = {"aiter": aiter.rms_norm, "opus": opus}
    cfg = None if unaligned else row_kernel_config(dtype, m, n)
    nbytes = (2 * m * n + n) * x.element_size()
    ret = {"row kernel": "" if cfg is None else cfg[2]}
    for name, fn in candidates.items():
        out, us = run_perftest(fn, x, weight, 1e-5)
        err = checkAllclose(ref, out.float(), msg=f"{label} {name}")
        # checkAllclose only logs an out-of-tolerance result; every element must be within tolerance
        assert err == 0, f"{label} {name}: {err:.2%} of the elements out of tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = m * (4 * n + 3) / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err

    def fresh():
        x2 = make_x()
        return lambda: aiter.rms_norm(x2, weight, 1e-5)

    _, names = kernels_launched(
        lambda: aiter.rms_norm(x, weight, 1e-5),
        fresh,
        label=label,
        pattern="row_rmsnorm",
    )
    ok = (
        not names
        if cfg is None
        else len(names) == 1 and is_kernel(names[0], cfg[0], cfg[1])
    )
    assert (
        ok
    ), f"{label}: expected {'no row kernel' if cfg is None else f'{cfg[0]}{list(cfg[1])}'}, got {names}"
    return ret


def main():
    l_dtype = ["fp16", "bf16", "fp32"]
    l_m = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    l_n = [4096, 8192, 16384, 32768, 65536]
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        choices=l_dtype,
        nargs="?",
        const=None,
        default=None,
        help="""Data type.
        e.g.: -d bf16""",
    )
    parser.add_argument(
        "-m",
        "--m",
        type=int,
        nargs="?",
        default=None,
        help="""M of mnk.
        e.g.: -m 32""",
    )
    parser.add_argument(
        "-n",
        "--n",
        type=int,
        nargs="?",
        default=None,
        help="""N of mnk.
        e.g.: -n 1024""",
    )

    args = parser.parse_args()
    if args.dtype is None:
        l_dtype = [dtypes.d_dtypes[key] for key in l_dtype]
    else:
        l_dtype = [dtypes.d_dtypes[args.dtype]]
    if args.m is not None:
        l_m = [args.m]
    if args.n is not None:
        l_n = [args.n]

    print("\nstart fuse add test")
    for dtype in l_dtype:
        for m in l_m:
            for n in l_n:
                test_rmsnorm2d_fuseAdd(dtype, m, n)

    print("\nstart model sensitive tests")
    test_rmsnorm2d_model_sensitive_dispatch()
    test_rmsnorm2d_model_sensitive_bad_operands()
    ran = 0
    for dtype in [d for d in l_dtype if d in (dtypes.fp16, dtypes.bf16)]:
        for m in [1, 37, 256]:
            for n in [512, 1024, 1280, 1282, 2048, 3584, 4094, 4096, 8192]:
                ran += test_rmsnorm2d_model_sensitive(dtype, m, n)
        test_rmsnorm2d_model_sensitive_strided(dtype, 1, 2048)
        test_rmsnorm2d_model_sensitive_strided(dtype, 37, 1280)
    print(f"model sensitive: {ran} shapes on the HIP path")
    assert ran > 0 or not any(
        d in (dtypes.fp16, dtypes.bf16) for d in l_dtype
    ), "no model sensitive shape ran on the HIP path"
    if dtypes.bf16 in l_dtype:
        # every launch of the whole-row kernels: one and two chunks per thread, row-strided, four rows per workgroup
        m_rows = rows_min_rows_per_cu() * cu_count()
        for m, n, strided in (
            (1, 512, False),
            (1, 8192, False),
            (37, 2048, True),
            (cu_count() + 1, 3584, False),
            (m_rows, 512, False),
            (m_rows + 3, 264, False),
        ):
            test_rmsnorm2d_model_sensitive_row(m, n, strided)

    print("\nstart row tail and determinism tests")
    test_rmsnorm2d_tail_dispatch_follows_device()
    if dtypes.bf16 in l_dtype and chip_info.get_gfx_runtime() == "gfx1250":
        for rows in (2047, 2048, 4099):
            test_rmsnorm_bf16_prefill(rows)
    for dtype in [d for d in l_dtype if d in (dtypes.fp16, dtypes.bf16)]:
        for m in [1, 64]:
            for n in [1002, 4094, 8190]:
                test_rmsnorm2d_row_tail(dtype, m, n)
        for m in [1, 4, 64]:
            for n in [255, 257, 1001, 1002, 1003, 4095]:
                test_rmsnorm2d_row_bound(dtype, m, n)
        test_rmsnorm2d_row_bound(dtype, 7, 769)  # the shape reported in #5044
        test_rmsnorm2d_fuseAdd_deterministic(dtype, 8192, 65536)
    test_rmsnorm_hip_refuses_partial_words()
    test_rmsnorm2d_opus_strided()
    test_rmsnorm2d_model_sensitive_views()
    test_rmsnorm_refuses_stepped_rows()
    test_rmsnorm_transposed_shuffled_scale()
    test_rmsnorm_empty_stepped_view()

    print("\nstart plain rms_norm test")
    l_n_plain = (
        l_n
        if args.n is not None
        else [
            512,
            1024,
            1536,
            2048,
            2560,
            3072,
            3584,
            4096,
            5120,
            5376,
            6144,
            7168,
            8192,
            16384,
            32768,
            65536,
        ]
    )
    l_m_plain = l_m if args.m is not None else [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]
    # row-strided inputs at fewer M, to keep the run short
    l_m_strided = l_m_plain if args.m is not None else [1, 16, 64, 128, 256, 1024]
    # the copy of the gfx942 rule on both sides of the 160-CU split, on any device: below it, rows wider than one
    # wave take two chunks per thread past 8 rows per CU only when that fills 1, 2, 4 or 8 whole waves
    for cu_num, m, n, kernel in (
        (159, 8 * 159, 5120, "row_rmsnorm_kernel"),
        (159, 8 * 159 + 1, 5120, None),
        (160, 8 * 160 + 1, 5120, "row_rmsnorm_kernel"),
        (159, 8 * 159 + 1, 1536, None),
        (159, 8 * 159 + 1, 4096, "row_rmsnorm_kernel"),
        (159, 16384, 8192, "row_rmsnorm_kernel"),
        (159, 16384, 512, "row_rmsnorm_rows_kernel"),
    ):
        cfg = row_kernel_config(dtypes.bf16, m, n, gfx="gfx942", cu_num=cu_num)
        assert (cfg and cfg[0]) == kernel, (cu_num, m, n, cfg)
    rows = [
        test_rmsnorm2d(dtype, m, n, strided)
        for dtype, m, n, strided in itertools.product(
            l_dtype, l_m_plain, l_n_plain, (False, True)
        )
        if not strided or m in l_m_strided
    ]
    if args.m is None and args.n is None and dtypes.bf16 in l_dtype:
        # the most rows at which widths that are not 1024 * 2^j (3584, 8184) still take two chunks per thread: 8 per
        # CU below 160 CUs on gfx942
        small_gfx942 = get_gfx_runtime() == "gfx942" and cu_count() < SMALL_GFX942_CUS
        m_two = (
            SMALL_GFX942_TWO_CHUNK_ROWS_PER_CU * cu_count() if small_gfx942 else 16384
        )
        # rows that are not whole 128-byte lines: the whole-row kernel at the last row count whose input fits the L2
        # (and m_two), the other one from the first that does not fit
        m_l2 = -(-cu_count() * (128 << 10) // (2 * 8184))
        rows += [
            test_rmsnorm2d(dtypes.bf16, m, 8184) for m in (min(m_l2 - 1, m_two), m_l2)
        ]
        # a prefill-size batch at a latent-MoE width: two chunks per thread, 256 threads (from 160 CUs on; below 160
        # CUs on gfx942 the other kernel)
        rows += [test_rmsnorm2d(dtypes.bf16, 16384, 3584)]
        # the same bits on every call at large M: two chunks per thread (3584 at m_two rows, and 1024 in one wave)
        # and four rows per workgroup (512)
        for m, n in ((m_two, 3584), (4096, 1024), (16384, 512)):
            test_rmsnorm2d_repeatable(dtypes.bf16, m, n)
        # rows near the bf16 maximum and tiny rows: one chunk per thread at 512, 3584 and 7168, two at 3584, and four
        # rows per workgroup at 512 and 264
        for m, n in ((8, 512), (8, 3584), (8, 7168), (min(1024, m_two), 3584)) + tuple(
            (rows_min_rows_per_cu() * cu_count(), n) for n in (512, 264)
        ):
            test_rmsnorm2d_extremes(m, n)
        # one-wave rows around the four-row threshold: one row per workgroup just below it, four from it on, also with
        # a partial last workgroup; 520 (two waves) stays on one row per workgroup
        m_rows = rows_min_rows_per_cu() * cu_count()
        rows += [
            test_rmsnorm2d(dtypes.bf16, m_rows + dm, n, strided)
            for n, dm, strided in itertools.product(
                (256, 264, 512), (-1, 0, 1, 2, 3), (False, True)
            )
        ]
        rows += [
            test_rmsnorm2d(dtypes.bf16, m_rows, 520, strided)
            for strided in (False, True)
        ]
        if get_gfx_runtime() == "gfx942":
            # rows wider than one wave at 8 rows per CU and one row more: below 160 CUs only the whole-wave widths
            # (1024, 2048, 4096, 8192) keep the row kernel past it; from 160 CUs on every width does
            rows += [
                test_rmsnorm2d(dtypes.bf16, 8 * cu_count() + dm, n)
                for n in (1024, 2048, 4096, 8192, 1536, 3584, 5120, 7168)
                for dm in (0, 1)
            ]
        # inputs the alignment gate keeps off the whole-row kernel
        rows += [
            test_rmsnorm2d(dtypes.bf16, 16, 4096, unaligned=u)
            for u in ("x stride", "x offset", "w offset")
        ]
    aiter.logger.info(
        "rms_norm summary (markdown):\n%s", pd.DataFrame(rows).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
