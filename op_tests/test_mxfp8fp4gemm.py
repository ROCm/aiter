# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# ===============================================================================
# gfx1250 F8GEMM ASM Support Matrix
# -------------------------------------------------------------------------------
#  OUTTYPE | A_PRESHUFFLE | B_PRESHUFFLE | B_INTYPE |   M    |   N    |   K
# ---------+--------------+----------+--------+--------+------------------------
#  BF16    |      0       |      1       |  MXFP8   | %1==0  | %16==0 | %128==0
#  BF16    |      0       |      1       |  MXFP4   | %1==0  | %16==0 | %128==0
#  BF16    |      1       |      1       |  MXFP8   | %2==0  | %16==0 | %128==0
#  BF16    |      1       |      1       |  MXFP4   | %2==0  | %16==0 | %128==0
# -------------------------------------------------------------------------------
# Notes:
#  - B_PRESHUFFLE is always 1 (B is always pre-shuffled).
#  - A_PRESHUFFLE=1 tightens the M constraint from %1==0 to %2==0.
#  - K is always a multiple of 128.
#  - The 128x128 kernels require positive M/N multiples of 512 for both A
#    layouts (complete 4x4 clusters), K>=1024, and splitk=1.
#  - OUTTYPE is BF16-only today. fp8 out (e4m3 + per-block E8M0, as f4gemm does)
#    is planned; the sweep axis and dispatch seam below are already in place.
# ===============================================================================

import argparse
import itertools
import sys

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.benchmark_data_init import (
    fill_fp4,
    fill_fp8,
    fill_scale_e8m0,
    make_generator,
)
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.gemm_op_a8w8 import (
    _mxfp8_kernel_configs,
    _normalize_mxfp8_splitk,
    _resolve_mxfp8_gemm_config,
    _validate_mxfp8_splitk,
)
from aiter.ops.mxfp8fp4gemm_common import get_mxfp8_asm_dir
from aiter.ops.shuffle import (
    shuffle_mxfp8fp4_a,
    shuffle_mxfp8fp4_b,
    shuffle_mxfp8fp4_scale,
)
from aiter.test_common import (
    benchmark,
    checkAllclose,
    run_perftest,
)
from aiter.utility import fp4_utils

torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 1000)

SUPPORTED_GFX = ["gfx1250"]

_OUT_DTYPE = {"bf16": dtypes.bf16}

# gfx1250 F8GEMM .co is a persistent shader: it always launches PERSISTENT_TG
# threadgroups regardless of problem size (must match the .co's WG_MAX).
PERSISTENT_TG = 256


def _kernel_geometry(M, kernel_name=""):
    if not kernel_name:
        # Native heuristic used when no tuned or explicit kernel is selected.
        return (64, 512, 4, 1) if M <= 64 else (256, 256, 4, 4)
    try:
        config = _mxfp8_kernel_configs(get_mxfp8_asm_dir(get_gfx()))[kernel_name]
        geometry = tuple(
            int(config[key]) for key in ("tile_m", "tile_n", "cluster_x", "cluster_y")
        )
        if any(value <= 0 for value in geometry):
            raise ValueError("nonpositive tile/cluster dimension")
        return geometry
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        # Reporting must not veto an explicit name; native dispatch validates it.
        aiter.logger.warning(
            "Unknown geometry for %s in HSA manifest: %s", kernel_name, exc
        )
        return None


def _report_active_tg(M, N, tile_m, tile_n, label, splitk=1):
    """Warn when the persistent shader's TG slots aren't fully packed.

    The .co always launches PERSISTENT_TG (256) threadgroups. The real work is
    splitk * ceil(M/tile_m) * ceil(N/tile_n) logical work units. When that is
    not a multiple of 256, the final wave has unused slots. This counts logical
    work, not measured hardware occupancy or the cost of padded cluster tiles.
    (Moved here from the cpp dispatch so the report lives with the test.)
    """
    tg_m = (M + tile_m - 1) // tile_m
    tg_n = (N + tile_n - 1) // tile_n
    active_tg = splitk * tg_m * tg_n
    wave_active = (
        PERSISTENT_TG if active_tg % PERSISTENT_TG == 0 else active_tg % PERSISTENT_TG
    )
    info = (
        f"{label}: active {wave_active}/{PERSISTENT_TG} TG "
        f"in the final wave ({tg_m} M-tiles x {tg_n} N-tiles x {splitk} splits, "
        f"{active_tg} work units, tile_m={tile_m}, tile_n={tile_n})"
    )
    if active_tg % PERSISTENT_TG == 0:
        aiter.logger.info("dispatch to %s", info)
    else:
        tag = "\033[31mpoor perf\033[0m" if sys.stderr.isatty() else "poor perf"
        aiter.logger.warning("dispatch to %s - %s!", info, tag)
    return active_tg, wave_active


PERF_SHAPES = {
    "a8w8": [
        (32768, 16384, 8192),  # compute-bound
        (2, 1048576, 16384),  # memory-bound (N16K x BS64 folded into M)
        # Tuned CSV shapes; default timing includes Split-K reduction.
        (512, 2048, 7168),
        (512, 7168, 16384),
        (512, 6144, 7168),
        (512, 7168, 3072),
        (512, 65536, 1536),
        (512, 8192, 1536),
    ],
    "a8w4": [
        (16384, 16384, 16384),  # compute-bound
        (2, 1048576, 16384),  # memory-bound
    ],
}
FUNC_SHAPES = [
    # qkv_proj
    (1, 1280, 8192),
    (32, 1280, 8192),
    (64, 1280, 8192),
    (128, 1280, 8192),
    (192, 1280, 8192),
    (256, 1280, 8192),
    (320, 1280, 8192),
    (512, 1280, 8192),
    (1024, 1280, 8192),
    (2048, 1280, 8192),
    (4096, 1280, 8192),
    (8192, 1280, 8192),
    (16384, 1280, 8192),
    # attn_out
    (1, 8192, 1024),
    (32, 8192, 1024),
    (64, 8192, 1024),
    (128, 8192, 1024),
    (192, 8192, 1024),
    (256, 8192, 1024),
    (320, 8192, 1024),
    (512, 8192, 1024),
    (512, 8192, 1536),  # 128x128 AP0/AP1
    (1024, 8192, 1024),
    (2048, 8192, 1024),
    (4096, 8192, 1024),
    (8192, 8192, 1024),
    (16384, 8192, 1024),
    # hipmm gelu_bias
    (32, 3072, 768),
    (4096, 3072, 768),
    (8192, 3072, 768),
    # hipmm preshuffle
    (16, 7424, 8192),
    (32, 7424, 8192),
    (48, 7424, 8192),
    (64, 7424, 8192),
    (4096, 7424, 8192),
    (5120, 7424, 8192),
    (8192, 7424, 8192),
    # partial_tile.
    (128, 384, 8192),
    (66, 384, 8192),
    (65, 384, 8192),
    # Remaining tuned MXFP8 shapes: exercise the CSV defaults, including reduction.
    (512, 2048, 7168),
    (512, 7168, 16384),
    (512, 6144, 7168),
    (512, 7168, 3072),
    (512, 65536, 1536),
]

MX_SCALE_BLOCK = 32

# checkAllclose returns 0 when all-close, else the mismatch fraction. Its own
# verdict thresholds: pass (0) / warning (<= tol_err_ratio) / failed (above).
_TOL_ERR_RATIO = 0.05  # matches checkAllclose default tol_err_ratio
_RTOL = 1e-1
_ATOL = 1.0
# BF16 partials introduce additional rounding before the cross-split sum.
# Keep the existing elementwise criterion, but also bound the total error:
# ||actual - reference||_2 / ||reference||_2 <= 1%. This is independent of
# split count; increasing split-K must not automatically relax admission.
_SPLITK_MAX_RELATIVE_L2 = 1e-2


def _check_splitk_accuracy(actual, reference, msg="", *, raise_on_error=True):
    """Check final-output accuracy; optionally return metrics for CLI reporting.

    The reference is the full-K FP32 matmul rounded once to the output dtype,
    or a splitk=1 output for a paired comparison. Neither comparison uses a
    reference that has already rounded each K partition to BF16.
    """
    assert actual.shape == reference.shape, f"{msg}: output shape mismatch"
    actual, reference = actual.float(), reference.float()
    assert (
        torch.isfinite(actual).all() and torch.isfinite(reference).all()
    ), f"{msg}: nonfinite output/reference (possibly an unwritten split plane)"
    # Preserve the native benchmark's isclose argument order and 5% policy.
    err = checkAllclose(
        reference,
        actual,
        rtol=_RTOL,
        atol=_ATOL,
        tol_err_ratio=_TOL_ERR_RATIO,
        catastrophic_check=True,
        msg=msg,
    )
    delta_norm = torch.linalg.vector_norm(
        actual - reference, dtype=torch.float64
    ).item()
    ref_norm = torch.linalg.vector_norm(reference, dtype=torch.float64).item()
    # A zero reference requires a zero result; do not hide it behind an epsilon.
    relative_l2 = (
        delta_norm / ref_norm if ref_norm else (float("inf") if delta_norm else 0.0)
    )
    if raise_on_error:
        assert (
            err <= _TOL_ERR_RATIO
        ), f"{msg}: {err:.3%} of elements exceed atol={_ATOL} rtol={_RTOL}"
        assert relative_l2 <= _SPLITK_MAX_RELATIVE_L2, (
            f"{msg}: relative L2 error {relative_l2:.6%} exceeds "
            f"{_SPLITK_MAX_RELATIVE_L2:.2%}"
        )
    return err, relative_l2


def _verdict(err):
    if err == 0:
        return "pass"
    return "warning" if err <= _TOL_ERR_RATIO else "failed"


def _support_reason(outtype, apre, M, N, K):
    """Support matrix gate. Returns None if the (outtype,apre,M,N,K) combo
    is supported, else a short reason string (row marked "not support"). Mirrors
    the dispatch heuristic in asm_mxfp8fp4gemm.cu so shapes are skipped before the
    shuffle/prep step rather than crashing on an assert."""
    if outtype not in _OUT_DTYPE:
        return f"outtype {outtype}"  # no kernel for this output format yet
    if K % 128 != 0:
        return "K%128"  # A (m/2,k/128) preshuffle
    if N % 16 != 0:
        return "N%16"  # B 16x16 preshuffle
    if apre and M % 2 != 0:
        return "apre M%2"  # A (m/2,k/128) preshuffle
    return None


def _ref(intype, A, B, sA, sB, M, N, splitk=1):
    # Reference only: fp32 math, cast back. Not timed, not in the table.
    A_f32 = A.to(torch.float32)[:M]
    if intype == "a8w4":
        B_f32 = fp4_utils.mxfp4_to_f32(B)[:N]
    else:
        B_f32 = B.to(torch.float32)[:N]
    sA_f = fp4_utils.e8m0_to_f32(sA).repeat_interleave(MX_SCALE_BLOCK, dim=1)
    sB_f = fp4_utils.e8m0_to_f32(sB).repeat_interleave(MX_SCALE_BLOCK, dim=1)
    lhs, rhs = A_f32 * sA_f, B_f32 * sB_f
    if splitk > 1:
        step = lhs.shape[1] // splitk
        return torch.stack(
            [
                lhs[:, s * step : (s + 1) * step] @ rhs[:, s * step : (s + 1) * step].T
                for s in range(splitk)
            ]
        )
    return lhs @ rhs.T


def _prep(
    intype: str,
    M: int,
    N: int,
    K: int,
    apre: int,
    data_init: str,
    scale_init: str,
    gen,
    reference_splitk=1,
):
    """Build raw + shuffled device tensors and the f32 golden reference.

    DATA and SCALE are sampled *independently* (test_common), selected by
    ``data_init`` / ``scale_init``:
      data_init  : uniform (FP8 U(-6,6) / FP4 U(-3,3)) [default] | norm |
                   zero | constant (A/B = 0.5)
      scale_init : auto (E8M0 -> pow2_binomial) [default] | pow2_binomial |
                   zero | uniform | norm | constant (neutral 0x7F -> 2^0 = 1.0)
    """
    # DATA: A is mxfp8 (e4m3); B is mxfp4 (e2m1 packed) for a8w4, else mxfp8.
    # constant is built inside fill_fp8/fill_fp4 via constant=: A/B = 0.5, and
    # the a8w4 fp4 B uses the e2m1 nibble byte 0x11 (= 0.5).
    A = fill_fp8((M, K), data_init, gen, constant=0.5)
    if intype == "a8w4":
        B = fill_fp4((N, K), data_init, gen, constant=0x11)
    else:
        B = fill_fp8((N, K), data_init, gen, constant=0.5)

    # SCALE: e8m0 per-32 for both operands. auto -> pow2_binomial for E8M0;
    # constant default is the neutral e8m0 byte 0x7F (2^0 = 1.0).
    sA = fill_scale_e8m0((M, K // MX_SCALE_BLOCK), scale_init, gen)
    sB = fill_scale_e8m0((N, K // MX_SCALE_BLOCK), scale_init, gen)

    # fp32 golden; the caller casts/quantizes it to the requested outtype.
    ref_f32 = _ref(intype, A, B, sA, sB, M, N, reference_splitk)

    inp = {
        "A": shuffle_mxfp8fp4_a(A) if apre else A,  # B always preshuffled, A per `apre`
        "B": shuffle_mxfp8fp4_b(B),
        "sA": shuffle_mxfp8fp4_scale(sA),
        "sB": shuffle_mxfp8fp4_scale(sB),
    }
    return inp, ref_f32


@benchmark()
def test_gemm(
    intype,
    M,
    N,
    K,
    apre,
    outtype="bf16",
    data_init="uniform",
    scale_init="auto",
    seed=0,
    mode="perf",
    knl_name=None,
    splitk=None,
    no_reduce=False,
    num_warmup=2,
    num_iters=None,
    test_graph=False,
    num_rotate=0,
    check_stock=False,
):
    explicit_splitk = splitk is not None
    if explicit_splitk:
        # Reject malformed counts even when the shape would otherwise be skipped.
        splitk = _normalize_mxfp8_splitk(splitk)
        if splitk & (splitk - 1):
            raise ValueError("splitk must be a power of two")

    # Preserve the user's arguments for the public op. Resolved values below
    # are for reporting, compatibility checks, and the raw partial-output path.
    requested_splitk = splitk
    requested_knl = "" if knl_name in (None, "", "auto") else knl_name
    knl = requested_knl
    geometry = _kernel_geometry(M, knl)
    # Skip unfittable shapes up front (before prep/shuffle) so they show as
    # "not support" rather than crashing on a shape assert / missing kernel.
    reason = _support_reason(outtype, apre, M, N, K)
    if reason is None:
        out_dtype = _OUT_DTYPE[outtype]
        try:
            # Resolve before building the partial reference so --no-reduce
            # validates the actual split count.
            knl, splitk = _resolve_mxfp8_gemm_config(
                M,
                N,
                K,
                apre,
                out_dtype,
                knl,
                splitk,
                b_intype="mxfp4" if intype == "a8w4" else "mxfp8",
            )
            geometry = _kernel_geometry(M, knl)
            if explicit_splitk:
                kernel = None
                if geometry is not None:
                    kernel = dict(
                        zip(("tile_m", "tile_n", "cluster_x", "cluster_y"), geometry),
                        b_intype="mxfp4" if intype == "a8w4" else "mxfp8",
                        outtype=outtype,
                    )
                # Validate against the resolved geometry; unknown metadata
                # stays native dispatch's concern.
                _validate_mxfp8_splitk(M, N, K, splitk, kernel)
        except ValueError as exc:
            if not explicit_splitk:
                raise
            # The count itself is well-formed, but this shape/kernel cannot
            # host it. Record a skipped row and continue the sweep.
            reason = str(exc)
    if reason is not None:
        aiter.logger.warning(
            "mxfp8fp4 not supported (%s): intype=%s outtype=%s apre=%s M=%s N=%s K=%s",
            reason,
            intype,
            outtype,
            apre,
            M,
            N,
            K,
        )
        return {
            "gfx": get_gfx(),
            "knl_name": knl or knl_name or "(heuristic)",
            "splitk": splitk,
            "tile": f"{geometry[0]}x{geometry[1]}" if geometry else "unknown",
            "cluster": f"{geometry[2]}x{geometry[3]}" if geometry else "unknown",
            "asm us": float("nan"),
            "asm TFLOPS": float("nan"),
            "asm TB/s": float("nan"),
            "asm err": float("nan"),
            "asm result": f"not support ({reason})",
        }

    assert K % MX_SCALE_BLOCK == 0, f"K must be a multiple of {MX_SCALE_BLOCK}"
    if knl_name == "auto" and not knl:
        _tile_m, _tile_n, _cx, _cy = geometry
        middle = "mxfp8fp8" if intype == "a8w8" else "mxfp8fp4"
        pre = "ABpreShuffle" if apre else "BpreShuffle"
        base = f"f8gemm_{outtype}_{middle}_{pre}_{_tile_m}x{_tile_n}_{_cx}x{_cy}_ps"
        knl = f"_ZN5aiter{len(base)}{base}E"

    gen = make_generator(seed)  # fixed seed -> bit-identical buffers
    inp, ref_f32 = _prep(
        intype,
        M,
        N,
        K,
        apre,
        data_init,
        scale_init,
        gen,
        reference_splitk=splitk if no_reduce else 1,
    )
    ref = ref_f32.to(out_dtype)
    needTrace = mode == "profile"
    # --iters overrides; unset keeps the mode default (func=5, perf/profile=101).
    num_iters = num_iters if num_iters is not None else (5 if mode == "func" else 101)

    # Single ASM kernel under test, dispatched by intype. Inputs passed as ARGS so
    # run_perftest can rotate them (defeats the L2 hot-cache). Dispatch is
    # CSV-configured when available, otherwise native heuristic (kernelName="").
    kern = aiter.gemm_a8w4_mxfp8 if intype == "a8w4" else aiter.gemm_a8w8_mxfp8

    if no_reduce:
        from aiter.ops.gemm_op_a8w4 import _mxfp8_mxfp4_gemm_asm
        from aiter.ops.gemm_op_a8w8 import _mxfp8_mxfp8_gemm_asm

        raw_kern = _mxfp8_mxfp4_gemm_asm if intype == "a8w4" else _mxfp8_mxfp8_gemm_asm
        # NaN-prefilled: an unwritten plane region survives every iteration and
        # fails the isfinite check (the public op relies on full coverage).
        partials = torch.full(
            (splitk, M, N) if splitk > 1 else (M, N),
            float("nan"),
            dtype=out_dtype,
            device=inp["A"].device,
        )

    def run_asm(A, B, sA, sB):
        if no_reduce:
            raw_kern(A, B, sA, sB, partials, knl or None, int(apre), splitk)
            return partials
        return kern(
            A,
            B,
            sA,
            sB,
            dtype=out_dtype,
            a_preshuffle=bool(apre),
            # 'auto' is an explicit-kernel debug mode. Ordinary default calls
            # must let the public op perform its own CSV lookup and fallback.
            kernelName=knl if knl_name == "auto" else requested_knl,
            splitk=splitk if knl_name == "auto" else requested_splitk,
        )

    tap_unsup = None
    if (
        intype == "a8w8"
        and outtype == "bf16"
        and apre
        and knl
        and ("_tap" in knl or "_iod" in knl)
    ):
        from aiter.ops.gemm_tap import prepare_mxfp8_tap

        try:
            b_tap, sb_tap = prepare_mxfp8_tap(
                inp["B"],
                inp["sB"],
                M,
                N,
                K,
                splitk=splitk,
                cluster_y=geometry[3] if geometry else 4,
            )
            asm_args = (inp["A"], b_tap, inp["sA"], sb_tap)
        except ValueError as exc:
            tap_unsup = str(exc)
            asm_args = (inp["A"], inp["B"], inp["sA"], inp["sB"])
    else:
        asm_args = (inp["A"], inp["B"], inp["sA"], inp["sB"])
    candidates = {"asm": (run_asm, asm_args)}

    flops = 2 * M * N * K
    # Scale bytes use the LOGICAL (unpadded) size: shuffle_mxfp8fp4_scale pads rows
    # to a multiple of 32, but the shader clamps its scale dim and never reads the
    # padding, so the padded buffer's .nbytes would inflate the reported bandwidth.
    # (A/B shuffles are pure reshapes -- no padding -- so their .nbytes is exact.)
    scale_bytes = (M + N) * (K // MX_SCALE_BLOCK)  # e8m0: 1 byte per 32-K block
    in_bytes = inp["A"].nbytes + inp["B"].nbytes + scale_bytes

    ret = {"gfx": get_gfx(), "knl_name": knl or "(heuristic)"}
    # Never substitute heuristic geometry for an unrecognized explicit kernel.
    if geometry is None:
        ret.update(
            tile="unknown", cluster="unknown", work_units=None, last_wave_tg=None
        )
    else:
        _tile_m, _tile_n, _cx, _cy = geometry
        ret["work_units"], ret["last_wave_tg"] = _report_active_tg(
            M, N, _tile_m, _tile_n, knl or f"{intype} heuristic", splitk
        )
        ret["tile"] = f"{_tile_m}x{_tile_n}"
        ret["cluster"] = f"{_cx}x{_cy}"
    ret["splitk"] = splitk
    ret["reference_splitk"] = splitk if no_reduce else 1
    ret["reduced"] = not no_reduce and splitk > 1
    ret["timing_scope"] = "gemm_with_reduce" if ret["reduced"] else "gemm_only"
    # Shape-incompatible explicit splits and unavailable default kernels are
    # skipped. Other failures (OOM, memory faults, ...) must propagate.
    # An explicit --knl-name that isn't in the cfg is a real error (typo / missing
    # build). A name resolved from the CSV is still a default selection.
    if check_stock:
        ret["stock bitmatch"] = "not checked"
    _NOT_SUPPORTED_MARKERS = ("cannot get heuristic kernel", "TAP requires")
    if not knl_name:
        _NOT_SUPPORTED_MARKERS += ("kernel not in cfg_mxfp8fp4gemm",)
    if explicit_splitk:
        _NOT_SUPPORTED_MARKERS += ("invalid splitk=",)
    for name, (cand, cand_args) in candidates.items():
        try:
            if tap_unsup is not None:
                raise ValueError(tap_unsup)
            out, us = run_perftest(
                cand,
                *cand_args,
                num_iters=num_iters,
                num_warmup=num_warmup,
                testGraph=test_graph,
                num_rotate_args=num_rotate,
                needTrace=needTrace,
            )
        except Exception as e:
            if not any(m in str(e) for m in _NOT_SUPPORTED_MARKERS):
                raise
            aiter.logger.warning(
                "mxfp8fp4 no dispatchable kernel: intype=%s outtype=%s apre=%s "
                "M=%s N=%s K=%s: %s",
                intype,
                outtype,
                apre,
                M,
                N,
                K,
                e,
            )
            ret[f"{name} us"] = float("nan")
            ret[f"{name} TFLOPS"] = float("nan")
            ret[f"{name} TB/s"] = float("nan")
            ret[f"{name} err"] = float("nan")
            ret[f"{name} result"] = "not support"
            continue
        # Split-K rounds each partial to BF16. Cancellation can therefore
        # increase elementwise mismatches even when the total error is small.
        # Enforce both criteria on the public reduced output, including perf
        # runs. --no-reduce remains a separate per-plane diagnostic.
        accuracy_error = None
        try:
            if splitk > 1 and not no_reduce:
                err, relative_l2 = _check_splitk_accuracy(
                    out, ref, f"{intype} {name}", raise_on_error=False
                )
                ret[f"{name} relative_l2"] = relative_l2
                if relative_l2 > _SPLITK_MAX_RELATIVE_L2:
                    accuracy_error = (
                        f"relative L2 error {relative_l2:.6%} exceeds "
                        f"{_SPLITK_MAX_RELATIVE_L2:.2%}"
                    )
            else:
                err = checkAllclose(
                    ref.to(dtypes.fp32),
                    out.to(dtypes.fp32),
                    rtol=_RTOL,
                    atol=_ATOL,
                    msg=f"{intype} {name}",
                )
        except AssertionError as exc:
            # Accuracy assertions (e.g. nonfinite output) become failed rows.
            # Kernel execution errors above still propagate immediately.
            err = float("nan")
            accuracy_error = str(exc)
        if accuracy_error is not None:
            ret[f"{name} accuracy_error"] = accuracy_error
            aiter.logger.error("%s %s: %s", intype, name, accuracy_error)
        # Logical traffic for the timed scope, not measured HBM traffic:
        # raw mode writes S BF16 planes; reduction also reads those S planes
        # and writes the final [M,N] output. Input partitions cover K once.
        output_io_bytes = (
            out.nbytes * (2 * splitk + 1) if ret["reduced"] else out.nbytes
        )
        io_bytes = in_bytes + output_io_bytes
        ret[f"{name} io_bytes"] = io_bytes
        ret[f"{name} output_io_bytes"] = output_io_bytes
        ret[f"{name} us"] = round(us, 2)
        ret[f"{name} TFLOPS"] = round(flops / us / 1e6, 1)
        ret[f"{name} TB/s"] = round(io_bytes / us / 1e6, 2)
        ret[f"{name} err"] = err
        ret[f"{name} result"] = (
            "failed" if accuracy_error is not None else _verdict(err)
        )
        if (
            check_stock
            and knl
            and any(tag in knl for tag in ("_ps_tapE", "_ps_iodE", "_ps_pf3E"))
        ):
            stock_knl = (
                knl.replace("58f8gemm_", "48f8gemm_")
                .replace("52f8gemm_", "48f8gemm_")
                .replace("_k7168_ps_pf3E", "_psE")
                .replace("_k3072_ps_pf3E", "_psE")
                .replace("_k1536_ps_pf3E", "_psE")
                .replace("_ps_tapE", "_psE")
                .replace("_ps_iodE", "_psE")
                .replace("_ps_pf3E", "_psE")
            )
            if no_reduce:
                stock_out = torch.full_like(partials, float("nan"))
                raw_kern(
                    inp["A"],
                    inp["B"],
                    inp["sA"],
                    inp["sB"],
                    stock_out,
                    stock_knl,
                    int(apre),
                    splitk,
                )
            else:
                stock_out = kern(
                    inp["A"],
                    inp["B"],
                    inp["sA"],
                    inp["sB"],
                    dtype=out_dtype,
                    a_preshuffle=bool(apre),
                    kernelName=stock_knl,
                    splitk=splitk,
                )
            mismatches = int(
                (out.view(torch.uint16) != stock_out.view(torch.uint16)).sum().item()
            )
            ret["stock_bit_mismatches"] = mismatches
            ret["stock bitmatch"] = (
                "pass" if mismatches == 0 else f"failed ({mismatches})"
            )
        if needTrace:
            ret[f"{name} trace"] = f"./aiter_logs/gpu_id_{torch.cuda.current_device()}"
    return ret


def main():
    # Whole-op arch gate goes HERE, not inside test_gemm: @benchmark always
    # returns the call-args dict, so an in-fn `return` still emits an args-only row.
    if get_gfx() not in SUPPORTED_GFX or not aiter.is_gfx1250_asm_supported():
        aiter.logger.warning(
            "mxfp8fp4 gemm (a8w8/a8w4) requires gfx1250 B0+, got %s; skipping",
            get_gfx(),
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Test/benchmark gfx1250 MXFP8x{FP8,FP4} (a8w8 / a8w4) ASM kernels",
    )
    parser.add_argument(
        "--mode",
        choices=["func", "perf", "profile"],
        default="perf",
        help="func=acc only, perf=acc+timing, profile=perf+trace",
    )
    parser.add_argument(
        "--intype",
        nargs="*",
        choices=["a8w8", "a8w4"],
        default=["a8w8", "a8w4"],
        help="input-type sweep list (a8w8 and/or a8w4)",
    )
    parser.add_argument(
        "--apre",
        type=int,
        nargs="*",
        choices=[1, 0],
        default=None,
        help="A-preshuffle sweep list: 1 preshuffles A (M%%2), 0 sends it "
        "row-major (M%%1). Default (unset): perf/profile = [1], func = [1, 0].",
    )
    parser.add_argument(
        "--outtype",
        nargs="*",
        choices=["bf16"],
        default=["bf16"],
        help="output-format sweep list (default: bf16):\n"
        "  bf16 = bf16 [M,N]                     [only format with a kernel]",
    )
    parser.add_argument(
        "--data-init",
        dest="data_init",
        nargs="+",
        choices=["zero", "constant", "uniform", "norm"],
        default=None,
        help="DATA init distribution(s) (sampled independently of scale).\n"
        "Paired position-wise with --scale-init (length-1 broadcasts).\n"
        "Default (unset): perf/profile = 'constant uniform', func = 'uniform'\n"
        "  zero     = all-zero on-wire codes\n"
        "  constant = A/B = 0.5 (deterministic)\n"
        "  uniform  = FP8 U(-6,6) / FP4 U(-3,3)  [default]\n"
        "  norm     = N(0,1)                     [norm-dist / LLM-like]",
    )
    parser.add_argument(
        "--scale-init",
        dest="scale_init",
        nargs="+",
        choices=["auto", "pow2_binomial", "zero", "constant", "uniform", "norm"],
        default=None,
        help="SCALE init distribution(s) (e8m0 for both operands)\n"
        "Default (unset): perf/profile = 'constant auto', func = 'auto'\n"
        "  auto          = E8M0 -> pow2_binomial          [default]\n"
        "  pow2_binomial = 2^(Binomial(21,0.5)-11)\n"
        "  zero          = all-zero e8m0 bytes\n"
        "  constant      = neutral scale 0x7F (2^0 = 1.0)\n"
        "  uniform       = U(0.5,2) -> nearest e8m0 byte\n"
        "  norm          = N(1,0.25) -> nearest e8m0 byte",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed; same seed -> bit-identical data/scale buffers",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="warmup iterations before timing (run_perftest num_warmup)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=None,
        help="timed iterations (run_perftest num_iters); unset -> mode default "
        "(func=5, perf/profile=101)",
    )
    parser.add_argument(
        "--graph",
        action="store_true",
        help="also time via HIP graph replay (run_perftest testGraph), "
        "minimizing inter-kernel gaps",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        default=0,
        help="rotating input-buffer copies to defeat the L2 hot-cache "
        "(run_perftest num_rotate_args); 0 = auto-size from L2",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        default=None,
        help="also write the full summary table (all columns) as JSON records "
        "to this path, for CI/regression",
    )
    parser.add_argument(
        "--knl-name",
        dest="knl_name",
        default=None,
        help="Default: use the shared a8w8/a8w4 tuned CSV, falling back to the native heuristic. "
        "'auto' makes the selected kernel name explicit; any other value forces "
        "that exact mangled knl_name for all runs (developer debug).",
    )
    # intype x shape is a full product, so each shape is run for both a8w8/a8w4.
    parser.add_argument(
        "-s",
        "-mnk",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="(M,N,K) tuples, e.g. -s 16384,16384,8192 128,16384,16384; "
        "unset uses PERF_SHAPES (perf/profile) or FUNC_SHAPES (func)",
    )
    parser.add_argument(
        "--splitk",
        type=int,
        nargs="+",
        default=None,
        help="Power-of-two split counts for a8w8/a8w4 (not log2). Unset: use the tuned CSV; "
        "a config miss or explicit kernel defaults to 1. Each K partition must be "
        "a multiple of 128 and at least 512 (768 for a8w4 64x512); "
        "split count times tile count must not exceed 256. 128x128 requires splitk=1. "
        "Malformed counts raise; shape-incompatible counts produce not-support rows.",
    )
    parser.add_argument(
        "--no-reduce",
        action="store_true",
        help="Measure ASM GEMM only and compare each BF16 split-K plane independently (a8w8/a8w4)",
    )
    parser.add_argument(
        "--check-stock",
        action="store_true",
        help="compare _tap ASM output bit-for-bit against the corresponding stock ASM "
        "kernel on the same inputs (outside timing); exits nonzero on any mismatch or unchecked row",
    )
    args = parser.parse_args()

    # DATA and SCALE init are paired position-wise (NOT crossed). Mode-aware
    # defaults when unset: perf/profile run constant+constant and uniform+auto;
    # func drops the constant pair (its exact-boundary values trigger e8m0/e4m3
    # edge rounding -> spurious warnings) and runs just uniform+auto. A length-1
    # list broadcasts against the other axis.
    if args.mode == "func":
        default_di, default_si = ["uniform"], ["auto"]
    else:
        default_di, default_si = ["constant", "uniform"], ["constant", "auto"]
    di_list = args.data_init if args.data_init is not None else default_di
    si_list = args.scale_init if args.scale_init is not None else default_si
    if len(di_list) == 1:
        di_list = di_list * len(si_list)
    if len(si_list) == 1:
        si_list = si_list * len(di_list)
    if len(di_list) != len(si_list):
        parser.error(
            "--data-init and --scale-init must have equal length "
            "(or length 1 to broadcast)"
        )
    init_pairs = list(zip(di_list, si_list))

    # A-preshuffle sweep. Mode-aware default when unset: perf/profile exercise only
    # the preshuffled path ([1]); func sweeps both ([1, 0]).
    if args.apre is not None:
        apre_list = args.apre
    elif args.mode in ("perf", "profile"):
        apre_list = [1]
    else:
        apre_list = [1, 0]

    def shapes_for(intype):
        if args.shape is not None:
            return args.shape
        if args.mode == "func":
            return FUNC_SHAPES
        return PERF_SHAPES[intype]

    rows = [
        test_gemm(
            intype,
            M,
            N,
            K,
            apre,
            outtype,
            di,
            si,
            seed=args.seed,
            mode=args.mode,
            knl_name=args.knl_name,
            splitk=splitk,
            no_reduce=args.no_reduce,
            num_warmup=args.warmup,
            num_iters=args.iters,
            test_graph=args.graph,
            num_rotate=args.rotate,
            check_stock=args.check_stock,
        )
        for apre, (di, si), intype, outtype in itertools.product(
            apre_list, init_pairs, args.intype, args.outtype
        )
        for (M, N, K) in shapes_for(intype)
        for splitk in (args.splitk if args.splitk is not None else [None])
    ]
    df_full = pd.DataFrame(rows)
    # JSON keeps every column (config + algo details + results) so each record is
    # self-describing for CI/regression; the markdown table below drops columns
    # that are constant within a run for readability.
    if args.json_out:
        df_full.to_json(args.json_out, orient="records", indent=2)
        aiter.logger.info(
            "wrote JSON summary (%d rows) to %s", len(df_full), args.json_out
        )
    # Keep kernel, tile, cluster, and split-K details in the displayed table.
    df = df_full.drop(
        columns=[
            "seed",
            "gfx",
            "mode",
            "num_warmup",
            "num_iters",
            "test_graph",
            "num_rotate",
            "asm io_bytes",
            "asm output_io_bytes",
        ],
        errors="ignore",
    )
    aiter.logger.info(
        "mxfp8fp4gemm (F8GEMM) summary (markdown):\n%s",
        df.to_markdown(index=False),
    )
    if args.mode == "profile":
        aiter.logger.info("profiler traces written under ./aiter_logs/")
    if any(row.get("asm result") == "failed" for row in rows):
        raise RuntimeError("F8GEMM correctness failed; see the summary above")
    if args.check_stock and any(row.get("stock bitmatch") != "pass" for row in rows):
        raise RuntimeError("F8GEMM stock bitmatch failed; see the summary above")


if __name__ == "__main__":
    main()
