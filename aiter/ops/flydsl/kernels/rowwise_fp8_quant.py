"""BF16 to E4M3 per-token quantization with the native group-quant ABI."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T


def _select(condition, yes, no):
    return condition.select(yes, no)


def _native_fp8(values, inverse):
    # Native scaled_cast uses V_MED3_NUM_F32 before conversion. The CDNA5 ISA
    # (15.14, page 566) specifies minnum of the three operands for a NaN.
    # fmin(fmax(value, -448), 448) preserves that result with typed operations.
    low = fx.Vector.from_elements([fx.Float32(-448.0) for _ in range(16)])
    high = fx.Vector.from_elements([fx.Float32(448.0) for _ in range(16)])
    clipped = fx.minnumf(fx.maxnumf(values.to(fx.Float32) * inverse, low), high)
    return clipped.to(fx.Float8E4M3FN)


@cache
def build_query_quant(device, width, threads=256):
    """Specialize the native 12-argument group-quant contract for BF16 rows."""
    assert width in (32, 64, 128)
    elements = 32
    lanes = width // elements
    rows_per_block = threads // lanes

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def dynamic_per_group_scaled_quant_contract12(
        out: fx.Pointer,
        scale: fx.Pointer,
        input: fx.Pointer,
        scale_ub: fx.Pointer,
        ori_rows: fx.Int64,
        ori_cols: fx.Int32,
        ori_row_stride: fx.Int32,
        oob_size: fx.Int64,
        num_rows: fx.Pointer,
        num_cols_factor: fx.Int32,
        out_row_stride: fx.Int64,
        scale_row_stride: fx.Int64,
    ):
        # No typed FlyDSL API sets arg preloads; native preloads all 88B.
        # Keep the same visible fields while avoiding redundant SMEM loads.
        owner = ir.InsertionPoint.current.block.owner
        assert (
            owner.operation.name == "gpu.func"
            and len(owner.regions[0].blocks[0].arguments) == 12
        )
        owner.attributes["arg_attrs"] = ir.ArrayAttr.get(
            [ir.DictAttr.get({"llvm.inreg": ir.UnitAttr.get()}) for _ in range(12)]
        )
        # scale_ub is also unused by the corresponding native group kernel.
        rows = ori_rows
        if fx.Int64(fx.ptrtoint(num_rows)) != 0:
            rows = num_rows.load().to(fx.Int64) * num_cols_factor
        group = fx.block_idx.x.to(fx.Int64) * rows_per_block + fx.thread_idx.x // lanes
        groups_per_row = ori_cols // width
        # Native supports several groups per row. Preserve that contract,
        # while complete query rows avoid its generic 64-bit quotient/remainder.
        row = group
        column = fx.Int64(0)
        if ori_cols != width:
            row = group // groups_per_row
            column = (group % groups_per_row) * width
        lane = fx.thread_idx.x % lanes
        if row < rows:
            base = row * ori_row_stride + column + lane * 16
            low = fx.add_offset(input, base).load(T.vec(16, T.bf16))
            high = fx.add_offset(input, base + lanes * 16).load(T.vec(16, T.bf16))
            # Paired unsigned-16 max follows native's packed BF16 amax path.
            # Only lanes containing a NaN need the FP32 NaN-skipping fallback.
            bits = [low.bitcast(fx.Uint16), high.bitcast(fx.Uint16)]
            peaks = []
            for chunk in range_constexpr(2):
                for i in range_constexpr(8):
                    peaks.append(
                        fx.Vector.from_elements(
                            [
                                bits[chunk][2 * i] & fx.Uint16(0x7FFF),
                                bits[chunk][2 * i + 1] & fx.Uint16(0x7FFF),
                            ]
                        )
                    )
            for level in range_constexpr(4):
                next_peaks = []
                for i in range_constexpr(16 >> (level + 1)):
                    next_peaks.append(fx.max(peaks[2 * i], peaks[2 * i + 1]))
                peaks = next_peaks
            magnitude = fx.max(peaks[0][0], peaks[0][1])
            peak = (magnitude.to(fx.Uint32) << 16).bitcast(fx.Float32)
            if magnitude > fx.Uint16(0x7F80):
                peak = fx.Float32(1e-10)
                for i in range_constexpr(16):
                    peak = fx.maxnumf(peak, fx.absf(low[i].to(fx.Float32)))
                    peak = fx.maxnumf(peak, fx.absf(high[i].to(fx.Float32)))
            for level in range_constexpr(lanes.bit_length() - 1):
                peak = fx.maxnumf(peak, peak.shuffle_xor(1 << level, 32))
            row_scale = fx.maxnumf(peak, fx.Float32(1e-10)) * fx.Float32(1.0 / 448.0)
            inverse = fx.Float32(1.0) / row_scale
            output_pitch = _select(
                out_row_stride >= 0, out_row_stride, ori_cols.to(fx.Int64)
            )
            offset = row * output_pitch + column + lane * 16
            # Native buffer stores leave bytes beyond oob_size untouched.
            if offset + 16 <= oob_size:
                fx.add_offset(out, offset).store(_native_fp8(low, inverse))
            if offset + lanes * 16 + 16 <= oob_size:
                fx.add_offset(out, offset + lanes * 16).store(
                    _native_fp8(high, inverse)
                )
            if lane == 0:
                scale_pitch = _select(
                    scale_row_stride >= 0, scale_row_stride, groups_per_row.to(fx.Int64)
                )
                fx.add_offset(scale, row * scale_pitch + column // width).store(
                    row_scale
                )

    @flyc.jit
    def launch(
        values: fx.Tensor,
        query: fx.Tensor,
        scales: fx.Tensor,
        rows: fx.Int64,
        scale_ub: fx.Pointer,
        num_rows: fx.Pointer,
        stream: fx.Stream,
    ):
        dynamic_per_group_scaled_quant_contract12(
            fx.get_iter(values),
            fx.get_iter(scales),
            fx.get_iter(query),
            scale_ub,
            rows,
            fx.Int32(width),
            fx.Int32(width),
            rows * width,
            num_rows,
            fx.Int32(1),
            fx.Int64(-1),
            fx.Int64(-1),
        ).launch(
            grid=((rows + rows_per_block - 1) // rows_per_block, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch
