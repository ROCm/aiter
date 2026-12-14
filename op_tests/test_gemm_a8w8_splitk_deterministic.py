# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Deterministic split-K for the tuned a8w8 GEMM dispatchers.

A tuned row with K split in two or more parts adds the partial sums into the
bf16/fp16 output with atomics (CK ``gemm_a8w8_CK``: KBatch = 2 ** splitK; ASM
``gemm_a8w8_ASM`` and ``gemm_a8w8_blockscale_bpreshuffle``: splitK parts), so
the bits depend on the order in which the parts arrive. The switch
(``deterministic=``, ``AITER_GEMM_DETERMINISTIC``,
``torch.use_deterministic_algorithms``) runs the same kernel with one K part.

* Host only (any machine): the switch's precedence, and that the CK and ASM
  per-token dispatchers and the ASM blockscale bpreshuffle dispatch pass one K
  part to the kernel when it is on and the tuned value when it is off, and that
  ``scales_preshuffled=True`` (8-wave kernel, no split rows) reaches its helper
  unchanged and never the ASM dispatch. The kernel entry points are stubbed.
* Device, one check per tuned split-K row of this GPU (rows are read from the
  merged tables, so the shapes follow the tables; no row, no check):

  - the switch on: ``REPEATS`` calls give one bit pattern; for the CK rows every
    requested splitK (0 to 3, from the table or from the caller) gives that
    same pattern; the pattern equals the one-K-part launch of the same kernel;
  - the error against a float64 reference of the dequantised operands is no
    larger than that of the one-K-part launch of the same kernel (the outputs
    are bit-identical, so this is a check on the reference, and the ratio to the
    float64 result rounded once to the output dtype is reported). That ratio is
    a property of the kernel: about 2.0x for the single-split ASM kernels on
    gfx942, so it is not bounded in absolute terms; the tuned split-K path
    measures about 2.5x on gfx950 (#9184);
  - the switch off (the shipped behaviour) is only reported: the number of
    distinct outputs in ``REPEATS`` calls and the error ratio. They are not
    asserted, because a split-K row may be stable on a given run.
"""

import contextlib
import csv
import hashlib
import os
import sys
import traceback
import types
from unittest import mock

import torch

import aiter
from aiter import dtypes
from aiter.jit.core import AITER_CONFIGS
from aiter.ops import gemm_op_a8w8
from aiter.ops.gemm_op_common import gemm_deterministic
from aiter.ops.shuffle import shuffle_weight

REPEATS = 20
# Relative slack on comparing a launch's error with the one-K-part launch's
# error. Equal bits give equal error; this only absorbs float64 summation order
# in the norm. There is no absolute bound: the single-split ASM kernels measure
# about 2.0x of the correctly rounded result on gfx942.
ERR_SLACK = 1.0 + 1e-9
MAX_ROWS = 6  # rows checked per table, spread over the table's split-K rows

ENV = "AITER_GEMM_DETERMINISTIC"


@contextlib.contextmanager
def switch(value):
    """AITER_GEMM_DETERMINISTIC set to ``value`` (None: unset) for a block."""
    old = os.environ.get(ENV)
    if value is None:
        os.environ.pop(ENV, None)
    else:
        os.environ[ENV] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(ENV, None)
        else:
            os.environ[ENV] = old


@contextlib.contextmanager
def torch_deterministic(on):
    old = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(on)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(old)


def digest(t):
    t = t.detach().contiguous().view(-1).cpu()
    return hashlib.sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()


def distinct(fn, n=REPEATS):
    outs = set()
    for _ in range(n):
        outs.add(digest(fn()))
    return len(outs)


def rel_err(out, ref):
    return ((out.double() - ref).norm() / ref.norm()).item()


# --------------------------------------------------------------------------
# Host only
# --------------------------------------------------------------------------


def test_switch_precedence():
    with switch(None), torch_deterministic(False):
        assert gemm_deterministic() is False
        assert gemm_deterministic(True) is True
    with switch("1"), torch_deterministic(False):
        assert gemm_deterministic() is True
        assert gemm_deterministic(False) is False  # the argument wins
    for on in ("1", "true", "TRUE", " yes ", "on"):
        with switch(on):
            assert gemm_deterministic() is True, on
    for off in ("0", "false", "off", "", "2"):
        with switch(off), torch_deterministic(True):
            assert gemm_deterministic() is False, off  # the variable beats torch
    with switch(None), torch_deterministic(True):
        assert gemm_deterministic() is True


def run_ck_routed(table_split_k, call_split_k, **kwargs):
    """The splitK gemm_a8w8_CK hands to the kernel, with both entry points stubbed."""
    x = torch.zeros(4, 256, dtype=torch.int8)
    w = torch.zeros(128, 256, dtype=torch.int8)
    scale = torch.ones(4, 1)
    seen = []

    def kernel(XQ, WQ, x_scale, w_scale, Y, bias, splitK):
        seen.append(splitK)
        return Y

    row = {"splitK": table_split_k}
    with mock.patch.object(
        gemm_op_a8w8, "get_GEMM_config_with_quant_type", return_value=row
    ), mock.patch.object(gemm_op_a8w8, "gemm_a8w8_ck", side_effect=kernel):
        gemm_op_a8w8.gemm_a8w8_CK(
            x, w, scale, scale, None, dtypes.bf16, call_split_k, **kwargs
        )
    return seen[0]


def test_ck_routing():
    with switch(None), torch_deterministic(False):
        assert run_ck_routed(3, None) == 3  # shipped behaviour is unchanged
        assert run_ck_routed(0, None) == 0
        assert run_ck_routed(3, 2) == 2
        assert run_ck_routed(3, None, deterministic=True) == 0
        assert run_ck_routed(3, 2, deterministic=True) == 0  # a caller's value too
    with switch("1"):
        assert run_ck_routed(3, None) == 0
        assert run_ck_routed(2, 1) == 0
        assert run_ck_routed(0, None) == 0
        assert run_ck_routed(3, None, deterministic=False) == 3
    with switch(None), torch_deterministic(True):
        assert run_ck_routed(3, None) == 0


def run_asm_routed(table_split_k, **kwargs):
    """The splitK gemm_a8w8_ASM hands to the kernel, with both entry points stubbed."""
    x = torch.zeros(4, 256, dtype=torch.int8)
    w = torch.zeros(128, 256, dtype=torch.int8)
    scale = torch.ones(4, 1)
    bias = torch.zeros(1, 128)
    seen = []

    def kernel(XQ, WQ, x_scale, w_scale, Out, kernelName, bias, splitK):
        seen.append(splitK)
        return Out

    row = {"splitK": table_split_k, "kernelName": "k", "libtype": "asm"}
    with mock.patch.object(
        gemm_op_a8w8, "get_GEMM_config_with_quant_type", return_value=row
    ), mock.patch.object(gemm_op_a8w8, "gemm_a8w8_asm", side_effect=kernel):
        gemm_op_a8w8.gemm_a8w8_ASM(x, w, scale, scale, bias, **kwargs)
    return seen[0]


def test_asm_routing():
    with switch(None), torch_deterministic(False):
        assert run_asm_routed(4) == 4
        assert run_asm_routed(1) == 1
        assert run_asm_routed(4, deterministic=True) == 1
        assert run_asm_routed(1, deterministic=True) == 1
    with switch("1"):
        assert run_asm_routed(8) == 1
        assert run_asm_routed(8, deterministic=False) == 8


def run_blockscale_routed(table_split_k, **kwargs):
    """The splitK gemm_a8w8_blockscale_bpreshuffle hands to the asm kernel (None:
    it did not run), with the arch, the table row and both kernels stubbed."""
    m, n, k = 4, 128, 256
    x = torch.zeros(m, k, dtype=torch.int8)
    w = torch.zeros(n, k, dtype=torch.int8)
    x_scale = torch.ones(m, k // 128)
    w_scale = torch.ones(n // 128, k // 128)
    seen = []

    def kernel(XQ, WQ, Y, x_scale, w_scale, splitK, kernelName):
        seen.append(splitK)
        return Y

    row = {"splitK": table_split_k, "kernelName": "k", "libtype": "asm"}
    arch = types.ModuleType("aiter.ops.opus._arch")
    arch._device_arch_and_cu = lambda device: ("gfx942", 304)
    opus = types.ModuleType("aiter.ops.opus")
    opus._arch = arch
    modules = {"aiter.ops.opus": opus, "aiter.ops.opus._arch": arch}
    with mock.patch.object(
        gemm_op_a8w8, "get_gfx", return_value="gfx942"
    ), mock.patch.object(
        gemm_op_a8w8, "_hip_blockscale_supported", return_value=True
    ), mock.patch.object(
        gemm_op_a8w8, "get_CKGEMM_config", return_value=row
    ), mock.patch.dict(
        sys.modules, modules
    ), mock.patch.object(
        gemm_op_a8w8, "gemm_a8w8_blockscale_bpreshuffle_asm", side_effect=kernel
    ):
        gemm_op_a8w8._gemm_a8w8_blockscale_bpreshuffle_native(
            x, w, x_scale, w_scale, **kwargs
        )
    return seen[0] if seen else None


def test_blockscale_asm_routing():
    with switch(None), torch_deterministic(False):
        assert run_blockscale_routed(4) == 4
        assert run_blockscale_routed(1) == 1
    with switch("1"):
        assert run_blockscale_routed(4) == 1
        assert run_blockscale_routed(1) == 1
    with switch(None), torch_deterministic(True):
        assert run_blockscale_routed(8) == 1


def test_blockscale_preshuffled_scales_skip_the_split_dispatch():
    """scales_preshuffled=True goes to the 8-wave helper with the operands as
    given, under either switch state, and never reaches the asm dispatch."""
    m, n, k = 4, 128, 256
    x = torch.zeros(m, k, dtype=torch.int8)
    w = torch.zeros(n, k, dtype=torch.int8)
    xs = torch.zeros(256 * k // 32, dtype=torch.uint8)
    ws = torch.zeros(256 * k // 32, dtype=torch.uint8)
    for on in (None, "1"):
        with switch(on), mock.patch.object(
            gemm_op_a8w8, "_gemm_mxscale_bpreshuffle_preshuffled"
        ) as helper, mock.patch.object(
            gemm_op_a8w8, "gemm_a8w8_blockscale_bpreshuffle_asm"
        ) as asm:
            y = gemm_op_a8w8._gemm_a8w8_blockscale_bpreshuffle_native(
                x, w, xs, ws, scales_preshuffled=True
            )
        helper.assert_called_once()
        args = helper.call_args.args
        assert args[:4] == (x, w, xs, ws) and args[4] is y
        asm.assert_not_called()


# --------------------------------------------------------------------------
# Device
# --------------------------------------------------------------------------


def device_rows(path, wanted, min_split):
    """Rows of ``path`` for this GPU with ``splitK >= min_split`` and
    ``wanted(row)``, at most MAX_ROWS of them, spread over the table."""
    gfx = gemm_op_a8w8.get_gfx()
    cu_num = str(torch.cuda.get_device_properties(0).multi_processor_count)
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(ln for ln in f if not ln.startswith("#")):
            if row.get("gfx", gfx) != gfx or row.get("cu_num") != cu_num:
                continue
            try:
                split_k = int(float(row["splitK"]))
            except (KeyError, ValueError):
                continue
            if split_k >= min_split and wanted(row):
                rows.append(row)
    if len(rows) > MAX_ROWS:
        step = (len(rows) - 1) / (MAX_ROWS - 1)
        rows = [rows[round(i * step)] for i in range(MAX_ROWS)]
    return rows


def check_ck_row(row, dtype):
    m, n, k = int(row["M"]), int(row["N"]), int(row["K"])
    q_dtype = dtypes.fp8 if "float8" in row["q_dtype_w"] else dtypes.i8
    torch.manual_seed(0)
    xq, xs = aiter.pertoken_quant(
        torch.randn(m, k, device="cuda", dtype=dtype), quant_dtype=q_dtype
    )
    wq, ws = aiter.pertoken_quant(
        torch.randn(n, k, device="cuda", dtype=dtype), quant_dtype=q_dtype
    )
    ref = (xq.double() * xs.double()) @ (wq.double() * ws.double()).t()
    best = rel_err(ref.to(dtype), ref)

    def call(split_k=None, deterministic=None):
        return lambda: aiter.gemm_a8w8_CK(
            xq, wq, xs, ws, None, dtype, split_k, deterministic=deterministic
        )

    tag = f"ck {q_dtype} {dtype} M={m} N={n} K={k} tuned splitK={row['splitK']}"
    with switch(None), torch_deterministic(False):
        shipped = call()
        shipped_distinct = distinct(shipped)
        shipped_err = rel_err(shipped(), ref) / best
        one_part = digest(call(0)())  # splitK=0 is KBatch=1: no atomics
        assert distinct(call(0)) == 1, f"{tag}: splitK=0 is not repeatable"
        # The switch on, from the argument, the variable and torch.
        assert distinct(call(deterministic=True)) == 1, f"{tag}: not repeatable"
        assert digest(call(deterministic=True)()) == one_part, tag
        for split_k in range(4):
            got = digest(call(split_k, deterministic=True)())
            assert got == one_part, f"{tag}: splitK={split_k} differs"
        with switch("1"):
            assert digest(call()()) == one_part, f"{tag}: variable"
        with torch_deterministic(True):
            assert digest(call()()) == one_part, f"{tag}: torch flag"
        err = rel_err(call(deterministic=True)(), ref) / best
        one_part_err = rel_err(call(0)(), ref) / best
        assert (
            err <= one_part_err * ERR_SLACK
        ), f"{tag}: error {err:.2f}x vs one-part {one_part_err:.2f}x of correctly rounded"
    print(
        f"  {tag}: switch on 1 distinct, {err:.2f}x error; "
        f"shipped {shipped_distinct} distinct, {shipped_err:.2f}x error"
    )


def test_ck_rows():
    rows = device_rows(
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE,
        lambda r: "float8" in r["q_dtype_w"] or "int8" in r["q_dtype_w"],
        min_split=1,
    )
    if not rows:
        print("  no tuned CK split-K row for this GPU")
    for row in rows:
        for dtype in (dtypes.bf16, dtypes.fp16):
            check_ck_row(row, dtype)


def check_asm_blockscale_row(row):
    m, n, k = int(row["M"]), int(row["N"]), int(row["K"])
    split_k, kernel_name = int(float(row["splitK"])), row["kernelName"]
    if n % 128 or k % 128:
        return
    torch.manual_seed(0)
    x = (torch.randn(m, k, device="cuda") * 0.5).to(dtypes.fp8)
    w = (torch.randn(n, k, device="cuda") * 0.5).to(dtypes.fp8)
    x_scale = torch.rand(m, k // 128, device="cuda") + 0.5
    w_scale = torch.rand(n // 128, k // 128, device="cuda") + 0.5
    ref = (x.double() * x_scale.double().repeat_interleave(128, 1)) @ (
        w.double()
        * w_scale.double().repeat_interleave(128, 0).repeat_interleave(128, 1)
    ).t()
    best = rel_err(ref.to(dtypes.bf16), ref)
    # The asm kernel reads x_scale column-major: the bytes of the (K/128, M)
    # tensor, shaped (M, K/128) (as op_tests/test_gemm_a8w8_blockscale.py does).
    x_scale_t = x_scale.t().contiguous().view(m, -1)
    w_shuffled = shuffle_weight(w, layout=(16, 16))

    def routed():
        return aiter.gemm_a8w8_blockscale_bpreshuffle(
            x, w_shuffled, x_scale_t, w_scale, dtypes.bf16
        )

    def direct(parts):
        def run():
            out = torch.empty(m, n, dtype=dtypes.bf16, device="cuda")
            return aiter.gemm_a8w8_blockscale_bpreshuffle_asm(
                x,
                w_shuffled,
                out,
                x_scale_t,
                w_scale,
                splitK=parts,
                kernelName=kernel_name,
            )

        return run

    tag = f"asm blockscale M={m} N={n} K={k} tuned splitK={split_k}"
    with switch("0"), torch_deterministic(False):
        shipped_distinct = distinct(routed)
        shipped_err = rel_err(routed(), ref) / best
    one_part = digest(direct(1)())
    with switch("1"):
        assert distinct(routed) == 1, f"{tag}: not repeatable"
        assert digest(routed()) == one_part, f"{tag}: not the one-part launch"
        err = rel_err(routed(), ref) / best
        one_part_err = rel_err(direct(1)(), ref) / best
        assert (
            err <= one_part_err * ERR_SLACK
        ), f"{tag}: error {err:.2f}x vs one-part {one_part_err:.2f}x of correctly rounded"
    print(
        f"  {tag}: switch on 1 distinct, {err:.2f}x error; "
        f"shipped {shipped_distinct} distinct, {shipped_err:.2f}x error"
    )


def test_asm_blockscale_rows():
    rows = device_rows(
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE,
        lambda r: r.get("libtype") == "asm",
        min_split=2,
    )
    if not rows:
        print("  no tuned asm blockscale split-K row for this GPU")
    for row in rows:
        check_asm_blockscale_row(row)


def check_asm_per_token_row(row):
    m, n, k = int(row["M"]), int(row["N"]), int(row["K"])
    torch.manual_seed(0)
    xq, xs = aiter.pertoken_quant(
        torch.randn(m, k, device="cuda", dtype=dtypes.bf16), quant_dtype=dtypes.i8
    )
    wq, ws = aiter.pertoken_quant(
        torch.randn(n, k, device="cuda", dtype=dtypes.bf16), quant_dtype=dtypes.i8
    )
    ref = (xq.double() * xs.double()) @ (wq.double() * ws.double()).t()
    best = rel_err(ref.to(dtypes.bf16), ref)
    w_shuffled = shuffle_weight(wq, layout=(16, 16))
    # The kernel reads bias as fp32 (4 bytes per column).
    bias = torch.zeros(1, n, dtype=dtypes.fp32, device="cuda")

    def call(deterministic):
        return lambda: aiter.gemm_a8w8_ASM(
            xq, w_shuffled, xs, ws, bias, deterministic=deterministic
        )

    def direct_one_part():
        out = torch.empty(m, n, dtype=dtypes.bf16, device="cuda")
        return gemm_op_a8w8.gemm_a8w8_asm(
            xq, w_shuffled, xs, ws, out, row["kernelName"], bias, splitK=1
        )

    tag = f"asm per-token int8 M={m} N={n} K={k} tuned splitK={row['splitK']}"
    with switch(None), torch_deterministic(False):
        shipped_distinct = distinct(call(False))
        shipped_err = rel_err(call(False)(), ref) / best
        assert distinct(call(True)) == 1, f"{tag}: not repeatable"
        assert digest(call(True)()) == digest(
            direct_one_part()
        ), f"{tag}: not the one-part launch"
        err = rel_err(call(True)(), ref) / best
        one_part_err = rel_err(direct_one_part(), ref) / best
        assert (
            err <= one_part_err * ERR_SLACK
        ), f"{tag}: error {err:.2f}x vs one-part {one_part_err:.2f}x of correctly rounded"
    print(
        f"  {tag}: switch on 1 distinct, {err:.2f}x error; "
        f"shipped {shipped_distinct} distinct, {shipped_err:.2f}x error"
    )


def test_asm_per_token_rows():
    rows = device_rows(
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE,
        lambda r: r.get("libtype") == "asm" and "int8" in r.get("q_dtype_w", ""),
        min_split=2,
    )
    if not rows:
        print("  no tuned asm per-token split-K row for this GPU")
    for row in rows:
        check_asm_per_token_row(row)


HOST_TESTS = [
    test_switch_precedence,
    test_ck_routing,
    test_asm_routing,
    test_blockscale_asm_routing,
    test_blockscale_preshuffled_scales_skip_the_split_dispatch,
]
DEVICE_TESTS = [test_ck_rows, test_asm_blockscale_rows, test_asm_per_token_rows]


def main():
    tests = list(HOST_TESTS)
    if torch.cuda.is_available():
        tests += DEVICE_TESTS
    else:
        print("no GPU: device checks skipped")
    failed = []
    for test in tests:
        print(test.__name__)
        try:
            test()
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            failed.append(test.__name__)
    print(f"{len(tests) - len(failed)}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
