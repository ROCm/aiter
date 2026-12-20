# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Single-GPU round-trip correctness and edge-case test for MegaMoE's INT4 combine wire codec (``wire_int4.py``).

Exercises the exact device primitives (``quant_int4_1x16``, ``pack_ew_to_vec4``, ``bcast_gb_even_to_pair``,
``decode_step16d_f32``, ``decode_int4_x8_raw``) and packed row layout ``[nibs | gb | ew]`` on CDNA4 (gfx950):
  1. Sweep over production ``model_dim`` values (512..8192) comparing decoded fp32 outputs against an independent
     PyTorch fp32 oracle and checking quantization SQNR/relL2 against the original input.
  2. Boundary/clamp matrix: zeros, tiny subnormals, huge values near/above the ``~1.595e38`` decode clamp,
     asymmetric mixed-sign peaks and multi-scale groups, isolated/all-``NaN``, and ``+/-Inf`` finite saturation.
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]
DEFAULT_ROWS = [1, 64]
DEFAULT_DIMS = [512, 3584, 5120, 7168, 8192]
EDGE_CASES = [
    "zeros",
    "subnormals",
    "huge_clamp",
    "mixed_sign_peak",
    "isolated_nan",
    "all_nan",
    "pos_inf",
    "neg_inf",
]
_LAUNCHERS = {}


def _row_stride_bytes(model_dim: int) -> int:
    from aiter.ops.flydsl.kernels.mega_moe.wire_int4 import int4_row_nbytes

    return (int4_row_nbytes(model_dim) + 127) // 128 * 128


def _compile_roundtrip(model_dim: int, device_index: int):
    """Compile one single-wave encode+decode kernel exercising every wire_int4.py primitive."""
    key = (model_dim, device_index)
    if key in _LAUNCHERS:
        return _LAUNCHERS[key]

    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr
    from flydsl.expr.typing import T

    from aiter.ops.flydsl.kernels.mega_moe.wire_int4 import (
        INT4_BLOCK_COLS,
        bcast_gb_even_to_pair,
        decode_int4_x8_raw,
        decode_step16d_f32,
        int4_gb_nbytes,
        int4_payload_nbytes,
        pack_ew_to_vec4,
        quant_int4_1x16,
        validate_int4_model_dim,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import (
        buf_copy_load,
        buf_copy_store,
        ptr_buf_tensor,
    )

    nb = validate_int4_model_dim(model_dim)
    row_bytes = _row_stride_bytes(model_dim)
    row_i32 = row_bytes // 4
    gb_off = int4_payload_nbytes(model_dim)
    ew_off = gb_off + int4_gb_nbytes(model_dim)

    @flyc.kernel
    def _wire_int4_roundtrip_kernel(
        x_ptr: fx.Int64,
        wire_ptr: fx.Int64,
        out_ptr: fx.Int64,
        n_rows: fx.Int32,
    ):
        row = fx.Int32(fx.block_idx.x)
        lane = fx.Int32(fx.thread_idx.x)
        total_f32_bytes = n_rows * fx.Int32(model_dim * 4)
        total_wire_bytes = n_rows * fx.Int32(row_bytes)

        x_buf = ptr_buf_tensor(x_ptr, fx.Float32, num_records_bytes=total_f32_bytes)
        out_buf = ptr_buf_tensor(out_ptr, fx.Float32, num_records_bytes=total_f32_bytes)
        wire_i32 = ptr_buf_tensor(
            wire_ptr, fx.Int32, num_records_bytes=total_wire_bytes
        )
        wire_i8 = ptr_buf_tensor(wire_ptr, fx.Int8, num_records_bytes=total_wire_bytes)
        wire_u4 = ptr_buf_tensor(
            wire_ptr, fx.Int32, unit_elems=4, num_records_bytes=total_wire_bytes
        )

        # ---- Encode: [rows, model_dim] f32 -> [nibs | gb | ew] wire buffer ----
        x_row_base = row * fx.Int32(model_dim)
        w_row_bytes = row * fx.Int32(row_bytes)
        w_row_i32 = row * fx.Int32(row_i32)
        ew_lane = fx.Int32(0)
        is_gb_writer = (lane & fx.Int32(7)) == fx.Int32(0)
        gb_word_lane = lane >> fx.Int32(3)
        oob_i32 = total_wire_bytes >> fx.Int32(2)

        for b in range_constexpr(nb):
            col_base = (
                x_row_base + fx.Int32(b * INT4_BLOCK_COLS) + (lane << fx.Int32(3))
            )
            vals = [
                fx.Float32(buf_copy_load(x_buf, col_base + fx.Int32(i), fx.Float32))
                for i in range_constexpr(8)
            ]
            nib_word, gb_quad, ew = quant_int4_1x16(vals)
            buf_copy_store(
                wire_i32, w_row_i32 + fx.Int32(b * 64) + lane, nib_word, fx.Int32
            )
            gb_dst = is_gb_writer.select(
                w_row_i32 + fx.Int32(gb_off // 4 + b * 8) + gb_word_lane, oob_i32
            )
            buf_copy_store(wire_i32, gb_dst, gb_quad, fx.Int32)
            ew_lane = (lane == fx.Int32(b)).select(ew, ew_lane)

        ew_vec4 = pack_ew_to_vec4(ew_lane)
        ew_dst_u4 = (lane == fx.Int32(0)).select(
            (w_row_bytes + fx.Int32(ew_off)) >> fx.Int32(4),
            total_wire_bytes >> fx.Int32(4),
        )
        buf_copy_store(wire_u4, ew_dst_u4, ew_vec4, fx.Int32, unit_elems=4)
        fx.rocdl.s_waitcnt(vmcnt=0)

        # ---- Decode: [nibs | gb | ew] wire buffer -> [rows, model_dim] f32 ----
        ew_idx = (lane < fx.Int32(nb)).select(
            w_row_bytes + fx.Int32(ew_off) + lane, total_wire_bytes
        )
        ew_dec_b = buf_copy_load(wire_i8, ew_idx, fx.Int8)
        ew_dec_lane = ew_dec_b.bitcast(fx.Uint8).to(fx.Uint32).bitcast(fx.Int32)
        even_lane = (lane & fx.Int32(1)) == fx.Int32(0)

        for b in range_constexpr(nb):
            raw_i32 = fx.Int32(
                buf_copy_load(wire_i32, w_row_i32 + fx.Int32(b * 64) + lane, fx.Int32)
            )
            gb_idx = even_lane.select(
                w_row_bytes + fx.Int32(gb_off + b * 32) + (lane >> fx.Int32(1)),
                total_wire_bytes,
            )
            gb_even = (
                buf_copy_load(wire_i8, gb_idx, fx.Int8)
                .bitcast(fx.Uint8)
                .to(fx.Uint32)
                .bitcast(fx.Int32)
            )
            gb_i32 = bcast_gb_even_to_pair(gb_even)
            ew_b = fx.Int32(fx.rocdl.readlane(T.i32, ew_dec_lane, b))
            step16d = decode_step16d_f32(gb_i32, ew_b)
            dec_raw = decode_int4_x8_raw(raw_i32)
            col_base = (
                x_row_base + fx.Int32(b * INT4_BLOCK_COLS) + (lane << fx.Int32(3))
            )
            for i in range_constexpr(8):
                val = fx.Float32(dec_raw[i]) * step16d
                buf_copy_store(out_buf, col_base + fx.Int32(i), val, fx.Float32)

    @flyc.jit
    def _launch(
        x_ptr: fx.Int64,
        wire_ptr: fx.Int64,
        out_ptr: fx.Int64,
        n_rows: fx.Int32,
        stream: fx.Stream,
    ):
        _wire_int4_roundtrip_kernel(x_ptr, wire_ptr, out_ptr, n_rows).launch(
            grid=(n_rows, 1, 1), block=(64, 1, 1), stream=stream
        )

    _LAUNCHERS[key] = _launch
    return _launch


def _run_gpu_roundtrip(x: torch.Tensor, wire: torch.Tensor, out: torch.Tensor):
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    launcher = _compile_roundtrip(x.shape[1], x.device.index or 0)
    stream = fx.Stream(torch.cuda.current_stream(x.device).cuda_stream)
    _run_compiled(
        launcher,
        fx.Int64(x.data_ptr()),
        fx.Int64(wire.data_ptr()),
        fx.Int64(out.data_ptr()),
        fx.Int32(x.shape[0]),
        stream,
    )
    return out


def run_torch(x: torch.Tensor):
    """Independent fp32 PyTorch oracle for ``int4_blockwise_1x16`` encode + decode."""
    from aiter.ops.flydsl.kernels.mega_moe.wire_int4 import INT4_EW_MAX, INT4_EW_MIN

    rows, model_dim = x.shape
    nb = model_dim // 512
    # [rows, nb, 32 groups, 16 elems]; IEEE-754-2019 maximumf/minimumf propagate NaN.
    xf = x.to(torch.float32).view(rows, nb, 32, 16)
    mx = xf.amax(dim=-1)
    mn = xf.amin(dim=-1)
    abs_mx = mx.abs()
    abs_mn = mn.abs()
    ext = torch.where(abs_mx >= abs_mn, mx, mn)
    agrp = torch.maximum(abs_mx, abs_mn)
    # Wave-64 absmax: unsigned u32 max across lanes (NaN bits 0x7FC00000 > Inf 0x7F800000 > finite).
    w_bits = agrp.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    w_bits_max = w_bits.max(dim=-1).values  # [rows, nb]
    ew_raw = ((w_bits_max + 0x080000) >> 23) & 0xFF
    ew = ew_raw.clamp(INT4_EW_MIN, INT4_EW_MAX).to(torch.int32)  # [rows, nb]

    # Per-16 log-scale em in [0, 127].
    f_scale_bits = ((269 - ew) << 23).to(torch.int32)
    f_scale = f_scale_bits.view(torch.float32).unsqueeze(-1)
    f_val = agrp * f_scale
    em_raw = (
        ((f_val.view(torch.int32).to(torch.int64) & 0xFFFFFFFF) + 0x80000) >> 20
    ) - (127 << 3)
    em = em_raw.clamp(0, 127).to(torch.int32)
    sign_gb = torch.where(ext < 0.0, 0x80, 0).to(torch.int32)
    gb = sign_gb | em  # [rows, nb, 32]

    ew_base = (ew.unsqueeze(-1) << 3) - 144
    d_bits = ((sign_gb ^ 0x80) << 24) | ((ew_base + em) << 20)
    d_f32 = d_bits.to(torch.int32).view(torch.float32)
    inv_d = 1.0 / d_f32

    q_raw = xf * inv_d.unsqueeze(-1) + 8.0
    # CDNA4 v_med3_f32(NaN, 0.0, 15.0) = 0.0.
    clamped = torch.where(torch.isnan(q_raw), torch.zeros_like(q_raw), q_raw).clamp(
        0.0, 15.0
    )
    q_int = torch.round(clamped).to(torch.int32)  # RNE matches magic-add 12582912.0

    # Decode via decode_step16d_f32 and signed int4 / 16.
    pk = ((ew.unsqueeze(-1) << 3) + (gb & 0x7F) - 112).clamp(0, 0x7F7)
    step16d_bits = (((gb & 0x80) ^ 0x80) << 24) | (pk << 20)
    step16d = step16d_bits.to(torch.int32).view(torch.float32)
    signed_q = (q_int - 8).to(torch.float32) / 16.0
    decoded = (signed_q * step16d.unsqueeze(-1)).reshape(rows, model_dim)
    return decoded, ew.to(torch.uint8), gb.to(torch.uint8)


def _extract_wire_ew_gb(wire: torch.Tensor, rows: int, model_dim: int):
    from aiter.ops.flydsl.kernels.mega_moe.wire_int4 import (
        int4_gb_nbytes,
        int4_payload_nbytes,
    )

    row_bytes = _row_stride_bytes(model_dim)
    nb = model_dim // 512
    gb_off = int4_payload_nbytes(model_dim)
    ew_off = gb_off + int4_gb_nbytes(model_dim)
    w = wire.view(torch.uint8).view(rows, row_bytes)
    gb = w[:, gb_off : gb_off + 32 * nb].reshape(rows, nb, 32)
    ew = w[:, ew_off : ew_off + nb]
    return ew, gb


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(torch.linalg.vector_norm(b.to(torch.float64)).item())
    if denom == 0.0:
        return float(torch.linalg.vector_norm(a.to(torch.float64)).item())
    return float(torch.linalg.vector_norm((a - b).to(torch.float64)).item()) / denom


@benchmark()
def test_wire_int4_roundtrip(rows: int, model_dim: int):
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(1000 + rows * 31 + model_dim)
    # Distinct per-row and per-block scales so wrong row/block scale indexing fails immediately.
    row_scales = torch.linspace(0.25, 4.0, rows, device=device).unsqueeze(1)
    x = torch.randn(
        (rows, model_dim), dtype=torch.float32, device=device, generator=gen
    )
    x = (x * row_scales).contiguous()

    ref_out, ref_ew, ref_gb = run_torch(x)
    row_bytes = _row_stride_bytes(model_dim)
    wire = torch.full((rows, row_bytes), 0xA5, dtype=torch.uint8, device=device)
    # Sentinel NaN output so any unwritten element fails immediately.
    out = torch.full(
        (rows, model_dim), float("nan"), dtype=torch.float32, device=device
    )

    _, us = run_perftest(lambda: _run_gpu_roundtrip(x, wire, out))
    out.fill_(float("nan"))
    wire.fill_(0xA5)
    _run_gpu_roundtrip(x, wire, out)
    torch.cuda.synchronize()

    assert torch.isfinite(
        out
    ).all(), f"non-finite output for rows={rows}, D={model_dim}"
    ew, gb = _extract_wire_ew_gb(wire, rows, model_dim)
    assert torch.equal(ew, ref_ew), f"ew mismatch for rows={rows}, D={model_dim}"
    assert torch.equal(gb, ref_gb), f"gb mismatch for rows={rows}, D={model_dim}"
    err = checkAllclose(
        ref_out.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-4,
        atol=1e-5,
        msg=f"wire_int4 roundtrip rows={rows} D={model_dim}",
    )
    assert (
        err == 0
    ), f"wire_int4 oracle mismatch: {err:.2%} of elements outside rtol/atol"
    rel_vs_x = _rel_l2(out, x)
    assert (
        rel_vs_x < 0.085
    ), f"wire_int4 quantization relL2={rel_vs_x:.5f} >= 0.085 (rows={rows}, D={model_dim})"

    nbytes = rows * (model_dim * 4 * 2 + row_bytes * 2)
    flops = rows * model_dim * 16
    return {
        "gfx": get_gfx_runtime(),
        "wire_int4 us": us,
        "wire_int4 TFLOPS": flops / us / 1e6,
        "wire_int4 TB/s": nbytes / us / 1e6,
        "wire_int4 err": err,
        "relL2_vs_x": rel_vs_x,
    }


def _make_edge_input(case: str, model_dim: int, device: torch.device) -> torch.Tensor:
    assert (
        model_dim == 1024
    )  # 2 blocks of 512 cols: block 0 = edge case, block 1 = normal control
    gen = torch.Generator(device=device).manual_seed(42)
    x = torch.randn((4, model_dim), dtype=torch.float32, device=device, generator=gen)
    if case == "zeros":
        x.zero_()
        x[1].fill_(-0.0)
    elif case == "subnormals":
        x.zero_()
        x[0, :512] = 1e-40
        x[1, :512] = -1e-38
        x[2, 0:16] = 1e-35
        x[2, 16:32] = -1e-35
        x[3, :512] = torch.linspace(-1e-38, 1e-38, 512, device=device)
    elif case == "huge_clamp":
        x[:, :512] = 0.0
        x[0, 0:16] = torch.tensor(
            [1.0e38, -1.0e38, 1.5e38, -1.5e38, 2.0e38, -2.0e38, 3.0e38, -3.0e38] * 2,
            device=device,
        )
        x[1, :512] = 3.0e38
        x[2, :512] = -3.0e38
        x[3, 0:16] = 1.59e38
        x[3, 16:32] = -1.59e38
    elif case == "mixed_sign_peak":
        x.zero_()
        # Group 0: negative peak (-10.0) -> bit 7 of gb == 0x80; Group 1: positive peak (+10.0) -> 0x00.
        x[:, 0:16] = 1.0
        x[:, 0] = -10.0
        x[:, 16:32] = -1.0
        x[:, 16] = 10.0
        # Multi-scale groups within the same 512-col block (tests em dynamic range).
        x[:, 32:48] = 100.0
        x[:, 48:64] = -0.1
        x[:, 512:] = torch.randn(
            (4, 512), dtype=torch.float32, device=device, generator=gen
        )
    elif case == "isolated_nan":
        # Single NaN inside block 0 with finite siblings; block 1 stays a normal control.
        x[:, 7] = float("nan")
    elif case == "all_nan":
        # Whole block 0 is NaN -> pins ew=254 and saturates finitely; block 1 stays unaffected.
        x[:, :512] = float("nan")
    elif case == "pos_inf":
        x[:, 3] = float("inf")
    elif case == "neg_inf":
        x[:, 5] = float("-inf")
    else:
        raise ValueError(f"unknown edge case {case!r}")
    return x.contiguous()


@benchmark()
def test_wire_int4_edge_cases(case: str, model_dim: int):
    from aiter.ops.flydsl.kernels.mega_moe.wire_int4 import INT4_EW_MAX, INT4_EW_MIN

    device = torch.device("cuda")
    x = _make_edge_input(case, model_dim, device)
    rows = x.shape[0]
    ref_out, ref_ew, ref_gb = run_torch(x)

    row_bytes = _row_stride_bytes(model_dim)
    wire = torch.full((rows, row_bytes), 0xA5, dtype=torch.uint8, device=device)
    out = torch.full(
        (rows, model_dim), float("nan"), dtype=torch.float32, device=device
    )

    _, us = run_perftest(lambda: _run_gpu_roundtrip(x, wire, out))
    out.fill_(float("nan"))
    wire.fill_(0xA5)
    _run_gpu_roundtrip(x, wire, out)
    torch.cuda.synchronize()

    # Every edge case — including NaN and +/-Inf — MUST produce 100% finite outputs bounded by ~1.6e38.
    assert torch.isfinite(out).all(), f"{case}: non-finite decoded output"
    max_abs = float(out.abs().max().item())
    assert max_abs <= 1.6e38, f"{case}: max_abs={max_abs:.3e} exceeded 1.6e38 clamp"

    ew, gb = _extract_wire_ew_gb(wire, rows, model_dim)
    assert int(ew.min().item()) >= INT4_EW_MIN and int(ew.max().item()) <= INT4_EW_MAX

    if case == "zeros":
        assert (ew == INT4_EW_MIN).all(), f"zeros did not clamp ew to {INT4_EW_MIN}"
        err = checkAllclose(
            torch.zeros_like(out), out, rtol=0.0, atol=1e-30, msg=f"edge:{case}"
        )
    elif case == "subnormals":
        assert (
            ew == INT4_EW_MIN
        ).all(), f"subnormals did not clamp ew to {INT4_EW_MIN}"
        err = checkAllclose(ref_out, out, rtol=1e-4, atol=1e-30, msg=f"edge:{case}")
    elif case == "huge_clamp":
        # Rows 0..2 exceed 2^127 (clamping ew to 254 and pk to 0x7F7); row 3 sits just below at ew=253.
        assert (
            ew[:3, 0] == INT4_EW_MAX
        ).all(), f"huge_clamp rows 0..2 did not clamp ew to {INT4_EW_MAX}"
        assert (
            int(ew[3, 0].item()) == INT4_EW_MAX - 1
        ), f"huge_clamp row 3 expected ew={INT4_EW_MAX - 1}, got {int(ew[3, 0].item())}"
        assert (
            1.59e38 <= max_abs <= 1.60e38
        ), f"huge_clamp did not hit ~1.595e38 ceiling: {max_abs:.4e}"
        # Signs of huge inputs are preserved while magnitudes saturate at <= 1.6e38.
        assert (out[1, :512] > 1.0e38).all() and (out[2, :512] < -1.0e38).all()
        assert torch.equal(ew, ref_ew) and torch.equal(gb, ref_gb)
        err = checkAllclose(ref_out, out, rtol=1e-4, atol=1e33, msg=f"edge:{case}")
    elif case == "mixed_sign_peak":
        assert (
            gb[:, 0, 0] & 0x80 == 0x80
        ).all(), "negative-peak group missing sign bit"
        assert (gb[:, 0, 1] & 0x80 == 0).all(), "positive-peak group set wrong sign bit"
        assert torch.equal(ew, ref_ew) and torch.equal(gb, ref_gb)
        # Bit-7 sign bit maps both -10.0 and +10.0 peaks onto signed -8 without 7/8 clipping.
        assert (out[:, 0] == -10.0).all() and (out[:, 16] == 10.0).all()
        # 1000x multi-scale dynamic range within one 512-col block (+100.0 vs -0.1).
        assert float((out[:, 48] + 0.1).abs().max().item()) < 0.01
        err = checkAllclose(ref_out, out, rtol=1e-4, atol=1e-5, msg=f"edge:{case}")
    elif case in ("isolated_nan", "all_nan"):
        # IEEE maximumf/minimumf propagate NaN -> pins block 0 ew=254, saturates finitely to ~1.595e38,
        # zeroes O(1) siblings in block 0, and leaves control block 1 unaffected.
        assert (ew[:, 0] == INT4_EW_MAX).all(), f"{case}: block 0 did not pin ew=254"
        assert 1.59e38 <= max_abs <= 1.60e38, f"{case}: max_abs={max_abs:.4e}"
        finite_blk0 = torch.isfinite(x[:, :512])
        if finite_blk0.any():
            assert float(out[:, :512][finite_blk0].abs().max().item()) == 0.0
        assert _rel_l2(out[:, 512:], x[:, 512:]) < 0.09
        err = checkAllclose(
            ref_out[:, 512:],
            out[:, 512:],
            rtol=1e-4,
            atol=1e-5,
            msg=f"edge:{case}:blk1",
        )
    else:  # pos_inf / neg_inf
        assert (ew[:, 0] == INT4_EW_MAX).all(), f"{case}: block 0 did not pin ew=254"
        inf_col = 3 if case == "pos_inf" else 5
        if case == "pos_inf":
            assert (out[:, inf_col] > 1.5e38).all()
        else:
            assert (out[:, inf_col] < -1.5e38).all()
        # Normal O(1) siblings in block 0 collapse to 0 while control block 1 stays accurate.
        finite_blk0 = torch.isfinite(x[:, :512])
        assert float(out[:, :512][finite_blk0].abs().max().item()) == 0.0
        assert _rel_l2(out[:, 512:], x[:, 512:]) < 0.09
        err = checkAllclose(
            ref_out[:, 512:],
            out[:, 512:],
            rtol=1e-4,
            atol=1e-5,
            msg=f"edge:{case}:blk1",
        )
    assert err == 0, f"{case}: {err:.2%} of elements outside rtol/atol"

    nbytes = rows * (model_dim * 4 * 2 + row_bytes * 2)
    flops = rows * model_dim * 16
    return {
        "gfx": get_gfx_runtime(),
        "wire_int4 us": us,
        "wire_int4 TFLOPS": flops / us / 1e6,
        "wire_int4 TB/s": nbytes / us / 1e6,
        "wire_int4 err": err,
        "max_abs": max_abs,
    }


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "wire_int4 codec test needs gfx950; skipping on %s", get_gfx_runtime()
        )
        return
    try:
        import flydsl  # noqa: F401
    except ImportError:
        aiter.logger.warning("flydsl unavailable; skipping wire_int4 codec test")
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="MegaMoE INT4 combine wire codec (wire_int4.py) round-trip and edge-case test",
    )
    parser.add_argument(
        "-m", "--rows", type=int, nargs="*", default=DEFAULT_ROWS, help="row counts"
    )
    parser.add_argument(
        "-d", "--dims", type=int, nargs="*", default=DEFAULT_DIMS, help="model_dim list"
    )
    parser.add_argument(
        "-c",
        "--cases",
        type=str,
        nargs="*",
        default=EDGE_CASES,
        choices=EDGE_CASES,
        help="edge cases to verify",
    )
    args = parser.parse_args()

    roundtrip_rows = [
        test_wire_int4_roundtrip(rows, dim)
        for rows, dim in itertools.product(args.rows, args.dims)
    ]
    df_rt = pd.DataFrame(roundtrip_rows)
    aiter.logger.info(
        "wire_int4 round-trip summary (markdown):\n%s", df_rt.to_markdown(index=False)
    )

    edge_rows = [test_wire_int4_edge_cases(case, 1024) for case in args.cases]
    df_edge = pd.DataFrame(edge_rows)
    aiter.logger.info(
        "wire_int4 edge-case summary (markdown):\n%s", df_edge.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
