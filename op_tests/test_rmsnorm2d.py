# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import os
from unittest import mock

import torch
import torch.nn.functional as F

import aiter
import aiter.ops.rmsnorm as rmsnorm_ops
from aiter import dtypes
from aiter.jit.utils import chip_info
from aiter.test_common import checkAllclose, perftest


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


def test_rmsnorm2d(dtype, m, n):
    dim = (m, n)
    input = torch.randn(dim, dtype=dtype, device="cuda")
    weight = torch.randn(n, dtype=dtype, device="cuda")
    # q, k, v = torch.split(hidden_stats, [6*n, n, n], dim=1)
    # input = k
    (a, *_), avg_a = run_torch(input, weight, 1e-5)
    (b, *_), avg_b = run_ck(input, weight, 1e-5)
    (c, *_), avg_c = run_cu(input, weight, 1e-5)
    msg = f"[perf] dim: {dim!s:<20}, dtype: {dtype}, torch avg: {avg_a:<8.2f} us, ck avg: {avg_b:<8.2f} us, cu avg: {avg_c:<8.2f} us, uplift: {avg_a/avg_b-1:<5.1%}"
    checkAllclose(a, b, msg=msg)
    checkAllclose(a, c, msg="cu")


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
    """T5 with a column stride other than 1 gives the opus result: the HIP kernel takes only
    the row stride, so it must not get these tensors."""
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
    for name in ("input", "out", "residual_in", "residual_out"):
        t = {
            "input": xc,
            "out": torch.empty_like(xc),
            "residual_in": res.clone(),
            "residual_out": torch.empty_like(xc),
        }
        strided = torch.empty((m, 2 * n), dtype=dtype, device="cuda")[:, ::2]
        t[name] = strided.copy_(t[name])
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
        assert torch.equal(t["out"], ref_out), msg + f"out, strided {name}"
        assert torch.equal(t["residual_out"], ref_res), (
            msg + f"residual_out, strided {name}"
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


# for dtype in [dtypes.fp16, dtypes.bf16]:
#     for m in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
#         for n in [4096, 8192, 16384, 32768, 65536]:
#             test_rmsnorm2d(dtype, m, n)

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
        for n in [1280, 1282, 2048, 3584, 4094, 4096, 8192]:
            ran += test_rmsnorm2d_model_sensitive(dtype, m, n)
    test_rmsnorm2d_model_sensitive_strided(dtype, 1, 2048)
    test_rmsnorm2d_model_sensitive_strided(dtype, 37, 1280)
print(f"model sensitive: {ran} shapes on the HIP path")
assert ran > 0 or not any(
    d in (dtypes.fp16, dtypes.bf16) for d in l_dtype
), "no model sensitive shape ran on the HIP path"

print("\nstart row tail and determinism tests")
test_rmsnorm2d_tail_dispatch_follows_device()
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
