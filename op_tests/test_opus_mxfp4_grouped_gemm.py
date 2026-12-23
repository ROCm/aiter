# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 MXFP4 K-grouped GEMM (the weight gradient of a grouped linear layer): correctness and latency.

    d[g] = (c[g] +) (a * a_scale)[rows of g].T @ (b * b_scale)[rows of g]

a [R, ceil(M/2)] / b [R, ceil(N/2)] fp4x2 by rows, E8M0 scales 32x1 along the rows, d [G, M, N] fp32
(aiter.ops.opus.k_grouped_mxfp4_gemm_tn_contiguous). The reference is fp64 torch on the dequantized operands,
so the tolerance is the fp32 accumulation of the kernel, not a quantization error.
Before the timed shapes: small shapes against the reference, a group of 32768 segments, the launcher's
rejections, the trap on an unchecked layout past the rows (child processes), and FakeTensor / meta tracing.

Usage:
    python3 op_tests/test_opus_mxfp4_grouped_gemm.py
    python3 op_tests/test_opus_mxfp4_grouped_gemm.py -g 112 -s 3072,3584,16384 --dist skewed --src none inplace
    # GLM-5.3, EP8 (32 experts per rank): FC1 [4096, 6144] (gate + up), FC2 [6144, 2048]; 69632 rows per rank
    python3 op_tests/test_opus_mxfp4_grouped_gemm.py -g 32 -s 4096,6144,69632 6144,2048,69632
"""

import argparse
import itertools
import os
import resource
import subprocess
import sys

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.opus import k_grouped_mxfp4_gemm_tn_contiguous
from aiter.ops.opus.gemm_op_a4w4_grouped import a4w4_k_grouped_kids
from aiter.test_common import (
    benchmark,
    checkAllclose,
    run_perftest,
)

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
GROUP_ALIGN = 128  # rows every group is padded to
SCALE_ROWS = 32  # rows of one E8M0 scale
DISTS = ["balanced", "skewed", "empty"]
SRCS = ["none", "inplace"]
# fp4 (e2m1) values of the 16 codes
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 = E2M1 + [-v for v in E2M1]


def make_group_rows(groups, rows, dist, seed=0):
    """Rows of each group (int64 [G], cpu) for `rows` received rows; a group takes no row in 'empty' for every
    third group and for the first and the last one."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    if dist == "balanced":
        w = torch.ones(groups, dtype=torch.float64, device="cpu")
    else:  # Zipf-like load, in random group order
        w = 1.0 / torch.arange(1, groups + 1, dtype=torch.float64, device="cpu")
        w = w[torch.randperm(groups, generator=g, device="cpu")]
    if dist == "empty":
        w[::3] = 0
        w[-1] = 0
    if float(w.sum()) == 0:
        w[groups // 2] = 1
    counts = torch.floor(w / w.sum() * rows).to(torch.int64)
    counts[int(torch.argmax(w))] += rows - int(counts.sum())
    return counts


def padded_rows(counts):
    """Rows of a / b: every group rounded up to GROUP_ALIGN (at least one block)."""
    return max(
        int(((counts + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN).sum()),
        GROUP_ALIGN,
    )


def make_operand(counts, width, seed):
    """fp4x2 [R, ceil(width / 2)] by rows and its E8M0 scales [R / 32, width], random codes and one random scale per
    (32 rows, column). The rows no group owns hold random codes too, and the scale blocks entirely inside them
    0xFF (NaN): the kernel must not read either."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = padded_rows(counts)
    codes = torch.randint(
        0, 16, (rows, width + width % 2), dtype=torch.uint8, generator=g
    )
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).contiguous()
    scale = torch.randint(
        119, 132, (rows // SCALE_ROWS, width), dtype=torch.uint8, generator=g
    )
    off = 0
    for n in counts.tolist():
        end = off + (n + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN
        scale[(off + n + SCALE_ROWS - 1) // SCALE_ROWS : end // SCALE_ROWS] = 255
        off = end
    scale[off // SCALE_ROWS :] = 255
    return codes[:, :width], packed, scale


def dequant(codes, scale, cols):
    """fp64 values of the columns `cols` of an operand."""
    table = torch.tensor(E2M1, dtype=torch.float64)
    exp = scale[:, cols].to(torch.float64) - 127
    return table[codes[:, cols].long()] * torch.pow(2.0, exp).repeat_interleave(
        SCALE_ROWS, dim=0
    )


def run_torch(va, vb, counts):
    """Reference only: d[g] = va[rows of g].T @ vb[rows of g] in fp64 and the sum of the |products| (the scale
    of the kernel's fp32 rounding). Not timed."""
    groups = counts.numel()
    ref = torch.zeros((groups, va.shape[1], vb.shape[1]), dtype=torch.float64)
    mag = torch.zeros_like(ref)
    off = 0
    for g, n in enumerate(counts.tolist()):
        ref[g] = va[off : off + n].T @ vb[off : off + n]
        mag[g] = va[off : off + n].abs().T @ vb[off : off + n].abs()
        off += (n + GROUP_ALIGN - 1) // GROUP_ALIGN * GROUP_ALIGN
    return ref, mag


def sample_columns(width, per_block, seed):
    """`per_block` columns of every 16-column block (one MFMA fragment), all of them when per_block is 16."""
    if per_block >= 16:
        return torch.arange(width)
    g = torch.Generator(device="cpu").manual_seed(seed)
    pick = [
        start
        + torch.randperm(min(16, width - start), generator=g, device="cpu")[:per_block]
        for start in range(0, width, 16)
    ]
    return torch.cat(pick).sort().values.to("cuda") if pick else torch.arange(0)


def check_output(d, counts, va, vb, mi, ni, src, what):
    """d[:, mi][:, :, ni] against the fp64 reference, element by element.

    The kernel adds a group's rows 128 at a time in fp32 (a scaled fp4 MFMA each), so an element is off by at
    most (MFMAs + the MFMA's own 128 terms) roundings of the sum of its |products|: tolerance
    (rows / 32 + 16) * 2^-24 * sum |a| |b| (+ the same on |src|). Returns the fraction of elements outside it.
    """
    ref, mag = run_torch(va, vb, counts)
    got = d[:, mi][:, :, ni].to(torch.float64)
    if src is not None:
        s = src[:, mi][:, :, ni].to(torch.float64)
        ref, mag = ref + s, mag + s.abs()
    steps = counts.to(d.device).to(torch.float64) / SCALE_ROWS + 16
    tol = steps[:, None, None] * 2.0**-24 * mag
    # error in units of the tolerance: 0 is exact, <= 1 passes
    unit = (got - ref).abs() / tol.clamp(min=1e-300)
    unit = torch.where(got == ref, torch.zeros_like(unit), unit)
    return checkAllclose(
        torch.zeros_like(unit, dtype=dtypes.fp32),
        unit.to(dtypes.fp32),
        rtol=0,
        atol=1,
        msg=what,
    )


def check_empty_groups(d, counts, src, what):
    """A group without rows: d[g] is src[g] (0 without src), to the bit."""
    empty = (counts == 0).to(d.device)
    want = src[empty] if src is not None else torch.zeros_like(d[empty])
    assert torch.equal(d[empty], want), f"{what}: the plane of a group without rows"


def launch(packed_a, scale_a, packed_b, scale_b, layout, d, c, seg_len=None, kid=None):
    k_grouped_mxfp4_gemm_tn_contiguous(
        packed_a,
        scale_a,
        packed_b,
        scale_b,
        d,
        layout,
        c=c,
        seg_len=seg_len,
        kid=kid,
    )
    return d


def check_case(
    groups, m, n, counts, src_mode, seg_len=None, per_block=16, seed=0, kid=None
):
    """One launch into a fresh buffer against the reference (not timed); returns the operands and the error."""
    what = f"kid={kid} G={groups} M={m} N={n} rows={counts.tolist() if groups <= 8 else int(counts.sum())} src={src_mode} seg_len={seg_len}"
    codes_a, packed_a, scale_a = make_operand(counts, m, 2 * seed + 1)
    codes_b, packed_b, scale_b = make_operand(counts, n, 2 * seed + 2)
    layout = counts.to(torch.int32).to("cuda")
    inplace = src_mode == "inplace"
    # none: the kernel writes every element, a NaN left behind fails the comparison
    src = (
        torch.randn((groups, m, n), dtype=dtypes.fp32) * 1000
        if src_mode != "none"
        else None
    )
    d = src.clone() if inplace else torch.full((groups, m, n), float("nan"))
    launch(
        packed_a,
        scale_a,
        packed_b,
        scale_b,
        layout,
        d,
        d if inplace else src,
        seg_len,
        kid,
    )
    mi, ni = sample_columns(m, per_block, seed + 11), sample_columns(
        n, per_block, seed + 12
    )
    err = check_output(
        d,
        counts,
        dequant(codes_a, scale_a, mi),
        dequant(codes_b, scale_b, ni),
        mi,
        ni,
        src,
        what,
    )
    assert err == 0, f"{what}: {err:.2%} of the checked elements outside the tolerance"
    check_empty_groups(d, counts, src, what)
    # the same launch again gives the same bits (the segments of a group add in order)
    again = src.clone() if inplace else torch.full((groups, m, n), float("nan"))
    launch(
        packed_a,
        scale_a,
        packed_b,
        scale_b,
        layout,
        again,
        again if inplace else src,
        seg_len,
        kid,
    )
    assert torch.equal(d, again), f"{what}: two launches differ"
    return (packed_a, scale_a, packed_b, scale_b, layout), err


@benchmark()
def test_k_grouped_mxfp4(kid, groups, m, n, rows, dist, src):
    # kid: the kernel (K tiles of 256 rows, the MXFP4 NT pipeline's flow).
    # groups: experts of the rank; m / n: output / input width of the layer (d [G, m, n]); rows: the rows the
    # rank received (the contraction, all groups together); dist: how they spread over the groups; src: none
    # (d = the gradient) or inplace (d += the gradient, d = main_grad).
    counts = make_group_rows(groups, rows, dist)
    # every MFMA fragment of every tile of every group is checked on 2 of its 16 rows / columns
    operands, err = check_case(groups, m, n, counts, src, per_block=2, kid=kid)
    inplace = src == "inplace"
    d = torch.zeros((groups, m, n), dtype=dtypes.fp32)

    candidates = {
        "opus": lambda: launch(*operands, d, d if inplace else None, kid=kid),
    }

    # 2 flops per product; bytes: the fp4 operands and their scales read, d written (and read: += or split).
    flops = 2 * m * n * rows
    r_pad = operands[0].shape[0]
    nbytes = (
        rows * ((m + 1) // 2 + (n + 1) // 2)
        + r_pad // SCALE_ROWS * (m + n)
        + (2 if inplace else 1) * d.numel() * 4
    )

    ret = {"gfx": get_gfx_runtime(), "R": r_pad}
    for name, fn in candidates.items():
        _, us = run_perftest(fn, use_cuda_event=True)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_small_shapes(kid=None):
    """Every element against the reference (not timed) on shapes around the kernel's boundaries: groups of 1 /
    31 / 32 / 33 / 127 / 128 / 129 / 255 / 257 rows (scale block, K tile), no rows at all, one / several tiles
    of C, and segments of 128 / 256 / 1024 rows so that a group takes several segments in order.
    """
    layouts = [
        [1],
        [0],
        [32],
        [127, 129],
        [31, 0, 33, 128],
        [255, 257, 1, 0],
        [0, 0, 700, 0],
        [1000, 3, 2049],
    ]
    shapes = [(256, 256), (512, 256), (256, 768)]
    cases = 0
    for (m, n), rows, src, seg_len in itertools.product(
        shapes, layouts, SRCS, (None, 0, 128, 256, 1024)
    ):
        counts = torch.tensor(rows, dtype=torch.int64, device="cpu")
        check_case(len(rows), m, n, counts, src, seg_len=seg_len, seed=cases, kid=kid)
        cases += 1
    seg_len = 512
    counts = torch.tensor(
        [0, 1, 3, 15, 17, 63, 65, 127, 129, 255, 257, seg_len - 1, seg_len + 1],
        dtype=torch.int64,
        device="cpu",
    )
    edge_shapes = [
        (1, 1),
        (15, 17),
        (31, 33),
        (96, 160),
        (127, 129),
        (130, 258),
        (255, 256),
        (256, 257),
        (257, 259),
        (511, 513),
    ]
    for (m, n), src in itertools.product(edge_shapes, (*SRCS, "separate")):
        check_case(len(counts), m, n, counts, src, seg_len=seg_len, seed=cases, kid=kid)
        cases += 1
    # Several scale panels and both ping-pong LDS stages in one unsplit edge tile.
    counts = torch.tensor([0, 2049], dtype=torch.int64, device="cpu")
    check_case(2, 257, 259, counts, "inplace", seg_len=0, seed=cases, kid=kid)
    cases += 1
    aiter.logger.info(
        "k_grouped_mxfp4 kid %s: %d small cases match the reference", kid, cases
    )


def test_last_channel_scale(kid=None):
    """Only the last channel contributes, immediately before and after a 512-token split and at the end of storage."""
    layout = torch.tensor([513, 128], dtype=torch.int32)
    rows = 640 + 128  # group 1 starts after group 0's 128-row padding

    def byte_matrix(height, width, fill):
        # One-byte-offset base, no suffix after the final row of the view.
        return torch.full((height * width + 1,), fill, dtype=torch.uint8)[1:].view(
            height, width
        )

    for m, n in ((1, 1), (17, 31), (257, 259)):
        a = byte_matrix(rows, (m + 1) // 2, 0)
        b = byte_matrix(rows, (n + 1) // 2, 0)
        sa = byte_matrix(rows // SCALE_ROWS, m, 127)
        sb = byte_matrix(rows // SCALE_ROWS, n, 127)
        for r, exp_a, exp_b in ((511, 128, 129), (512, 129, 127), (767, 126, 128)):
            a[r, -1] = 0xE2  # low nibble +1, unused high nibble -4
            b[r, -1] = 0xF4  # low nibble +2, unused high nibble -6
            sa[r // SCALE_ROWS, -1] = exp_a
            sb[r // SCALE_ROWS, -1] = exp_b
        a[513:640, -1] = b[513:640, -1] = 0x77
        expected = torch.zeros((2, m, n), dtype=torch.float32)
        expected[0, -1, -1] = 16 + 8
        expected[1, -1, -1] = 2
        for seg_len in (0, 512):
            d = torch.full_like(expected, float("nan"))
            launch(a, sa, b, sb, layout, d, None, seg_len=seg_len, kid=kid)
            assert torch.equal(d, expected), (m, n, seg_len)


def test_pitched_channel_tails(kid=None):
    """Offsets and gaps between rows and groups in every operand, with a distinct FP32 source."""
    counts = torch.tensor([0, 17, 513, 127], dtype=torch.int64, device="cpu")
    m, n = 257, 259
    layout = counts.to(device="cuda", dtype=torch.int32)
    ca, a, sa = make_operand(counts, m, 13)
    cb, b, sb = make_operand(counts, n, 17)

    def pitched(x):
        base = torch.full((x.size(0), x.size(1) + 5), 255, dtype=x.dtype)
        view = base[:, 1 : 1 + x.size(1)]
        view.copy_(x)
        return view

    shape = (len(counts), m + 1, n + 6)
    guard = -1234567.0
    backing = torch.full(shape, guard)
    source = torch.randn(shape)
    original = source.clone()
    d = backing[:, :m, 1 : n + 1]
    c = source[:, :m, 1 : n + 1]
    launch(
        pitched(a),
        pitched(sa),
        pitched(b),
        pitched(sb),
        layout,
        d,
        c,
        seg_len=512,
        kid=kid,
    )
    mi, ni = torch.arange(m), torch.arange(n)
    assert (
        check_output(
            d,
            counts,
            dequant(ca, sa, mi),
            dequant(cb, sb, ni),
            mi,
            ni,
            c,
            "pitched odd M/N",
        )
        == 0
    )
    assert torch.equal(source, original)
    assert (backing[:, m:] == guard).all()
    assert (backing[:, :m, 0] == guard).all()
    assert (backing[:, :m, n + 1 :] == guard).all()


def test_empty_dimensions(kid=None):
    for groups, m, n in ((0, 257, 259), (2, 0, 259), (2, 257, 0), (2, 257, 259)):
        a, sa, b, sb, d = layout_operands(0, groups, m=m, n=n)
        layout = torch.zeros(groups, dtype=torch.int32)
        d.fill_(float("nan"))
        launch(a, sa, b, sb, layout, d, None, kid=kid)
        assert torch.equal(d, torch.zeros_like(d))
        c = torch.randn_like(d)
        launch(a, sa, b, sb, layout, d, c, kid=kid)
        assert torch.equal(d, c)


def test_many_segments(kid=None):
    """A group of 32768 segments (seg_len 128): a table entry packs the segment's index and the group's segment
    count in 16 bits each, unsigned. Checked on 2 columns of every MFMA fragment."""
    counts = torch.tensor([32767 * GROUP_ALIGN + 1, 5], dtype=torch.int64, device="cpu")
    for src in SRCS:
        check_case(2, 256, 256, counts, src, seg_len=GROUP_ALIGN, per_block=2, kid=kid)
    aiter.logger.info("k_grouped_mxfp4 kid %s: a group of 32768 segments", kid)


def layout_operands(rows, groups, dev="cuda", m=256, n=256):
    """Zero operands of R = rows for the layout checks: a, a_scale, b, b_scale, d."""

    def u8(*shape):
        return torch.zeros(*shape, dtype=torch.uint8, device=dev)

    d = torch.zeros((groups, m, n), dtype=dtypes.fp32, device=dev)
    return (
        u8(rows, (m + 1) // 2),
        u8(rows // SCALE_ROWS, m),
        u8(rows, (n + 1) // 2),
        u8(rows // SCALE_ROWS, n),
        d,
    )


# A grouped_layout past the rows of a / b, unchecked: (rows per group, R, seg_len). The plan kernel traps, which
# fails the process, so every case runs in a child process (this file with --trap-case); "valid" is the control.
TRAP_CASES = {
    "valid": ([256, 128], 384, 128),
    "group_past_r": ([129], 128, None),
    "group_past_r_split": ([513], 512, 128),
    "padded_sum_past_r": ([100, 100], 128, None),
    "sum_past_r_split": ([256, 257], 384, 128),  # its last full segment has no slot
}


def run_trap_case(case):
    """One unchecked launch of a trap case (the child process of test_layout_traps)."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    layout, rows, seg_len = TRAP_CASES[case]
    a, sa, b, sb, d = layout_operands(rows, len(layout))
    k_grouped_mxfp4_gemm_tn_contiguous(
        a, sa, b, sb, d, torch.tensor(layout, dtype=torch.int32), seg_len=seg_len
    )
    torch.cuda.synchronize()


def test_layout_traps():
    """Without check_layout a layout past the rows fails the process (the plan kernel traps: the runtime aborts,
    or the next launch raises a HIP launch failure) instead of dropping rows or waiting forever; a legal layout
    returns. check_layout=True raises ValueError for the same layouts before any launch.
    """
    for case, (layout, rows, seg_len) in TRAP_CASES.items():
        child = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--trap-case", case],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,  # a launch that never returns fails here
        )
        if case == "valid":
            assert child.returncode == 0, f"{case}: {child.stderr[-2000:]}"
        else:
            trapped = (
                "HSA_STATUS_ERROR_EXCEPTION" in child.stderr
                or "launch failure" in child.stderr
            )
            assert (
                child.returncode != 0 and trapped
            ), f"{case}: exit {child.returncode}, no trap: {child.stderr[-2000:]}"
        a, sa, b, sb, d = layout_operands(rows, len(layout))
        args = (a, sa, b, sb, d, torch.tensor(layout, dtype=torch.int32))
        try:
            k_grouped_mxfp4_gemm_tn_contiguous(
                *args, seg_len=seg_len, check_layout=True
            )
            checked = True
        except ValueError:
            checked = False
        assert checked == (case == "valid"), f"{case}: check_layout"
    aiter.logger.info(
        "k_grouped_mxfp4: a layout past the rows traps (%d cases)", len(TRAP_CASES) - 1
    )


def test_traced():
    """FakeTensor (torch.compile's tracing) and meta tensors go through the API: no device is selected or read
    back (check_layout included), nothing is launched."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    def call_all(dev):
        for check_layout, seg_len in itertools.product((False, True), (None, 0, 128)):
            a, sa, b, sb, d = layout_operands(1024, 2, dev, m=257, n=259)
            layout = torch.empty(2, dtype=torch.int32, device=dev)
            k_grouped_mxfp4_gemm_tn_contiguous(
                a, sa, b, sb, d, layout, seg_len=seg_len, check_layout=check_layout
            )
            k_grouped_mxfp4_gemm_tn_contiguous(
                a, sa, b, sb, d, layout, c=d, seg_len=seg_len, check_layout=check_layout
            )

    with FakeTensorMode():
        call_all("cuda")
    call_all("meta")
    aiter.logger.info("k_grouped_mxfp4 under FakeTensor / meta tracing: passed")


def test_api_rejects_bad_inputs():
    counts = torch.tensor([128], dtype=torch.int64, device="cpu")
    _, a, sa = make_operand(counts, 256, 1)
    _, b, sb = make_operand(counts, 256, 2)
    layout = counts.to(torch.int32).to("cuda")
    good = torch.zeros((1, 256, 256), dtype=dtypes.fp32)
    bad = [
        ("bf16 d", (a, sa, b, sb, good.to(dtypes.bf16), layout)),
        (
            "missing packed byte for odd N",
            (
                a,
                sa,
                b[:, :64].contiguous(),
                sb[:, :129].contiguous(),
                good[:, :, :129].contiguous(),
                layout,
            ),
        ),
        ("scales of another shape", (a, sa[:2], b, sb, good, layout)),
        ("int64 layout", (a, sa, b, sb, good, layout.to(torch.int64))),
    ]
    for what, args in bad:
        try:
            k_grouped_mxfp4_gemm_tn_contiguous(*args)
        except (RuntimeError, ValueError):
            continue
        raise AssertionError(f"k_grouped_mxfp4 accepted {what}")
    # 65535 full segments: one more than a table entry's 16 bits count
    args = (*layout_operands(65535 * GROUP_ALIGN, 1), layout)
    try:
        k_grouped_mxfp4_gemm_tn_contiguous(*args, seg_len=GROUP_ALIGN)
    except RuntimeError as e:
        assert "at most 65534" in str(e), e
    else:
        raise AssertionError("k_grouped_mxfp4 accepted 65535 full segments")


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "k_grouped_mxfp4 unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MXFP4 K-grouped GEMM (OPUS)",
    )
    parser.add_argument(
        "-g",
        "--groups",
        type=int,
        nargs="*",
        default=[112],
        help="groups (experts of the rank)",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        # Kimi-K3 LatentMoE, EP8 (112 experts per rank): w1 / w3 [3072, 3584], w2 [3584, 3072]
        default=[
            (3072, 3584, 16384),
            (3584, 3072, 16384),
            (3072, 3584, 131072),
            (3584, 3072, 131072),
        ],
        help="m,n,k: d [G, m, n], k = the rows of all groups together (the contraction)",
    )
    parser.add_argument("--dist", type=str, nargs="*", default=DISTS, choices=DISTS)
    # inplace is the training call: Megatron accumulates the weight gradient into the fp32 main_grad
    # (the small cases cover both).
    parser.add_argument("--src", type=str, nargs="*", default=["inplace"], choices=SRCS)
    parser.add_argument(
        "--kid",
        type=int,
        nargs="*",
        default=sorted(a4w4_k_grouped_kids),
        help="kernels to run (default: every kid whose image is built)",
    )
    parser.add_argument(
        "--trap-case", choices=list(TRAP_CASES), default=None, help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.trap_case is not None:
        run_trap_case(args.trap_case)
        return

    test_api_rejects_bad_inputs()
    test_traced()
    test_layout_traps()
    for kid in args.kid:
        test_small_shapes(kid)
        test_last_channel_scale(kid)
        test_pitched_channel_tails(kid)
        test_empty_dimensions(kid)
        test_many_segments(kid)
    df = [
        test_k_grouped_mxfp4(kid, g, m, n, k, dist, src)
        for g, (m, n, k), dist, src, kid in itertools.product(
            args.groups, args.mnk, args.dist, args.src, args.kid
        )
    ]
    aiter.logger.info(
        "k_grouped_mxfp4 summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
