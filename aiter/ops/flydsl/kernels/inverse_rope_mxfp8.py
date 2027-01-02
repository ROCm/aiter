"""Interleaved inverse rotary embedding and group-32 MXFP8 quantization."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import tdm_ops as tdm
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)


@cache
def _build_generic_inverse_rope(device, width, pairs, cache_rows):
    """Keep rotary pairs local and reduce each MXFP8 group within a wave."""

    elements = min(8 if pairs >= 64 else 4, 2 * (pairs & -pairs))
    lanes = 32 // elements
    threads = width // elements
    if threads > 256:
        threads = min(threads & -threads, 256)
    first_rotary = width - pairs * 2

    @flyc.kernel
    def inverse_rope_mxfp8(
        hidden: fx.Pointer,
        positions: fx.Pointer,
        cosine: fx.Pointer,
        sine: fx.Pointer,
        output: fx.Pointer,
        scales: fx.Pointer,
        heads: fx.Int32,
    ):
        row = fx.block_idx.x
        head = fx.block_idx.y
        raw = fx.Int64(fx.add_offset(positions, row).load())
        column = (fx.thread_idx.x + fx.block_idx.z * threads) * elements
        head_index = row.to(fx.Int64) * heads + head
        offset = head_index * width + column
        packed = fx.add_offset(hidden, offset).load(T.vec(elements, T.bf16))
        values = []
        for index in range_constexpr(elements):
            values.append(packed[index].to(fx.Float32))
        if column >= first_rotary:
            bounded = (raw < fx.Int64(0)).select(fx.Int64(0), raw)
            position = (bounded >= fx.Int64(cache_rows)).select(
                fx.Int64(cache_rows - 1), bounded
            )
            pair = position * pairs + (column - first_rotary) // 2
            for index in range_constexpr(elements // 2):
                real = fx.add_offset(cosine, pair + index).load().to(fx.Float32)
                imag = fx.add_offset(sine, pair + index).load().to(fx.Float32)
                even = values[2 * index]
                odd = values[2 * index + 1]
                values[2 * index] = fx.fma(odd, imag, even * real)
                values[2 * index + 1] = fx.fma(even, -imag, odd * real)
        peak = fx.Float32(1e-10)
        for index in range_constexpr(elements):
            peak = fx.maxnumf(fx.absf(values[index]), peak)
        for stage in range_constexpr(lanes.bit_length() - 1):
            peak = fx.maxnumf(peak, peak.shuffle_xor(1 << stage, 32))
        bits = peak.bitcast(fx.Int32)
        finite_code = ((bits + 0x1FFFFF) >> 23) - 8
        invalid = bits >= fx.Int32(0x7F800000)
        code = invalid.select(fx.Int32(255), finite_code)
        multiplier = ((fx.Int32(254) - finite_code) << 23).bitcast(fx.Float32)
        for index in range_constexpr(elements):
            values[index] = values[index] * multiplier
        converted = (
            fx.Vector.from_elements(values, fx.Float32)
            .to(fx.Float8E4M3FN)
            .bitcast(fx.Uint8)
        )
        # Match native invalid-group bytes for an Inf amax, including finite
        # survivors; using the finite multiplier alone would leave them valid.
        converted = fx.Vector.from_elements(
            [
                invalid.select(fx.Uint8(255), converted[i])
                for i in range_constexpr(elements)
            ],
            fx.Uint8,
        )
        fx.add_offset(output, offset).store(converted.bitcast(fx.Float8E4M3FN))
        if column % 32 == 0:
            scale_index = head_index * (width // 32) + column // 32
            fx.add_offset(scales, scale_index).store(code.to(fx.Uint8))

    @flyc.jit
    def launch(
        hidden: fx.Tensor,
        positions: fx.Tensor,
        cosine: fx.Tensor,
        sine: fx.Tensor,
        output: fx.Pointer,
        scales: fx.Pointer,
        rows: fx.Int32,
        heads: fx.Int32,
        stream: fx.Stream,
    ):
        inverse_rope_mxfp8(
            fx.get_iter(hidden),
            fx.get_iter(positions),
            fx.get_iter(cosine),
            fx.get_iter(sine),
            output,
            scales,
            heads,
        ).launch(
            grid=(rows, heads, width // (threads * elements)),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch._pointer_outputs = True
    return launch


@cache
def _build_small_inverse_rope(
    device,
    width,
    pairs,
    cache_rows,
    elements=16,
    heads_per_block=8,
    tier_half=False,
    buffer_io=False,
    tier_run=0,
    tier_full=False,
    heads_static=0,
    native_nan_before=0,
):
    lanes = 32 // elements
    head_threads = width // elements
    threads = head_threads * heads_per_block
    first_rotary = width - pairs * 2

    @flyc.jit
    def scale_for_peak(peak: fx.Float32):
        peak = fx.maxnumf(peak, fx.Float32(1e-10))
        for level in range_constexpr(lanes.bit_length() - 1):
            peak = fx.maxnumf(peak, peak.shuffle_xor(1 << level, 32))
        bits = peak.bitcast(fx.Int32)
        code = ((bits + 0x1FFFFF) >> 23) - 8
        code = (bits >= fx.Int32(0x7F800000)).select(fx.Int32(255), code)
        scale = (code << 23).bitcast(fx.Float32)
        return code, scale

    @flyc.jit
    def scale_for_bf16(bits: fx.Int32):
        for level in range_constexpr(lanes.bit_length() - 1):
            bits = fx.max(bits, bits.shuffle_xor(1 << level, 32))
        # The 1e-10 floor has E8M0 code 85. BF16 carries the same eight
        # exponent bits as FP32, so widening is unnecessary for this amax.
        code = fx.max(
            ((bits + 31) >> 7) - 8,
            fx.Int32(85),
        )
        code = (bits >= fx.Int32(0x7F80)).select(fx.Int32(255), code)
        return code, (code << 23).bitcast(fx.Float32)

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def inverse_rope_mxfp8(
        hidden: fx.Pointer,
        positions: fx.Pointer,
        cosine: fx.Pointer,
        sine: fx.Pointer,
        output: fx.Pointer,
        scales: fx.Pointer,
        heads: fx.Int32,
    ):
        row = fx.block_idx.x
        if fx.const_expr(tier_full):
            nope_threads = first_rotary // elements
            tail_threads = (width - first_rotary) // elements
            head = fx.Int32(0)
            column = fx.Int32(0)
            if fx.thread_idx.x < nope_threads * heads_per_block:
                head = (
                    fx.block_idx.y * heads_per_block + fx.thread_idx.x // nope_threads
                )
                column = (fx.thread_idx.x % nope_threads) * elements
            else:
                tail = fx.thread_idx.x - nope_threads * heads_per_block
                head = fx.block_idx.y * heads_per_block + tail // tail_threads
                column = first_rotary + (tail % tail_threads) * elements
        elif fx.const_expr(tier_run != 0):
            run_threads = tier_run * 32 // elements
            slot = fx.thread_idx.x % (run_threads * heads_per_block)
            head = fx.block_idx.y * heads_per_block + slot // run_threads
            column = (slot % run_threads) * elements + (
                fx.thread_idx.x // (run_threads * heads_per_block)
            ) * tier_run * 32
        elif fx.const_expr(tier_half):
            half_threads = width // 2 // elements
            head = (
                fx.block_idx.y * heads_per_block
                + (fx.thread_idx.x // half_threads) % heads_per_block
            )
            column = (fx.thread_idx.x % half_threads) * elements + (
                fx.thread_idx.x // (half_threads * heads_per_block)
            ) * (width // 2)
        else:
            head = fx.block_idx.y * heads_per_block + fx.thread_idx.x // head_threads
            column = (fx.thread_idx.x % head_threads) * elements
        head_index = fx.Int32(0)
        offset = fx.Int32(0)
        if fx.const_expr(heads_static > 0 and heads_static % heads_per_block == 0):
            valid_head = fx.Int32(1)
        else:
            valid_head = (head < heads).to(fx.Int32)
        if valid_head != fx.Int32(0):
            head_index = row * (heads_static if heads_static else heads) + head
            offset = head_index * width + column
            if fx.const_expr(buffer_io):
                source = ptr_buf_tensor(
                    hidden, fx.BFloat16, unit_elems=8, unit_stride=1
                )
                components = []
                for part in range_constexpr(elements // 8):
                    chunk = buf_copy_load(
                        source,
                        (offset + part * 8).to(fx.Int32),
                        fx.BFloat16,
                        unit_elems=8,
                    )
                    for item in range_constexpr(8):
                        components.append(chunk[item])
                packed = fx.Vector.from_elements(components, fx.BFloat16)
            else:
                packed = fx.add_offset(hidden, offset).load(T.vec(elements, T.bf16))
            code = fx.Int32(0)
            converted = fx.Vector.filled(elements, 0.0, fx.Float8E4M3FN)
            if column >= first_rotary:
                raw = fx.Int64(fx.add_offset(positions, row).load())
                bounded = (raw < fx.Int64(0)).select(fx.Int64(0), raw)
                position = (
                    (bounded >= fx.Int64(cache_rows))
                    .select(fx.Int64(cache_rows - 1), bounded)
                    .to(fx.Int32)
                )
                pair = position * pairs + (column - first_rotary) // 2
                cos = fx.add_offset(cosine, pair).load(T.vec(elements // 2, T.bf16))
                sin = fx.add_offset(sine, pair).load(T.vec(elements // 2, T.bf16))
                values = []
                for i in range_constexpr(elements // 2):
                    real = cos[i].to(fx.Float32)
                    imag = sin[i].to(fx.Float32)
                    even, odd = packed[2 * i].to(fx.Float32), packed[2 * i + 1].to(
                        fx.Float32
                    )
                    values += [
                        fx.fma(odd, imag, even * real),
                        fx.fma(even, -imag, odd * real),
                    ]
                peaks = []
                for i in range_constexpr(elements):
                    peaks.append(fx.absf(values[i]))
                for level in range_constexpr(elements.bit_length() - 1):
                    next_peaks = []
                    for i in range_constexpr(elements >> (level + 1)):
                        next_peaks.append(fx.maxnumf(peaks[i * 2], peaks[i * 2 + 1]))
                    peaks = next_peaks
                code, scale = scale_for_peak(peaks[0])
                words_out = []
                for i in range_constexpr(elements // 8):
                    src = fx.Vector.from_elements(values[i * 8 : i * 8 + 8], fx.Float32)
                    # FlyDSL 0.5.5 has no typed PK8 scaled-FP8 converter. The
                    # intrinsic emits V_CVT_SCALEF32_PK8_FP8_F32 (CDNA5 ISA 15.14).
                    raw = llvm.call_intrinsic(
                        T.vec(2, T.i32),
                        "llvm.amdgcn.cvt.scalef32.pk8.fp8.f32",
                        [ir.Value(src), scale.ir_value()],
                        [],
                        [],
                    )
                    words_out += [fx.Vector(raw)[0], fx.Vector(raw)[1]]
                converted = fx.Vector.from_elements(words_out, fx.Int32).bitcast(
                    fx.Float8E4M3FN
                )
            else:
                words = packed.bitcast(fx.Uint16)
                peaks = []
                for i in range_constexpr(elements // 2):
                    peaks.append(
                        fx.Vector.from_elements(
                            [
                                words[2 * i] & fx.Uint16(0x7FFF),
                                words[2 * i + 1] & fx.Uint16(0x7FFF),
                            ],
                            fx.Uint16,
                        )
                    )
                for level in range_constexpr((elements // 2).bit_length() - 1):
                    next_peaks = []
                    for i in range_constexpr(elements >> (level + 2)):
                        next_peaks.append(fx.max(peaks[i * 2], peaks[i * 2 + 1]))
                    peaks = next_peaks
                hi = fx.max(peaks[0][0], peaks[0][1])
                # Native row/32 drops NaNs on the general FP32 path. Only the
                # first half-head of its narrow tier uses an invalid-group marker.
                if (hi > fx.Uint16(0x7F80)) & (column >= native_nan_before):
                    finite_peak = fx.Uint16(0)
                    for item in range_constexpr(elements):
                        magnitude = words[item] & fx.Uint16(0x7FFF)
                        magnitude = (magnitude > fx.Uint16(0x7F80)).select(
                            fx.Uint16(0), magnitude
                        )
                        finite_peak = fx.max(finite_peak, magnitude)
                    hi = finite_peak
                bits = fx.min(hi, fx.Uint16(0x7F80)).to(fx.Int32)
                code, scale = scale_for_bf16(bits)
                words_out = []
                for i in range_constexpr(elements // 8):
                    src = fx.Vector.from_elements(
                        [packed[i * 8 + j] for j in range_constexpr(8)], fx.BFloat16
                    )
                    # The BF16 PK8 intrinsic avoids FP32 widening on this path;
                    # its scale uses only the exponent (CDNA5 ISA 15.14, p.604).
                    raw = llvm.call_intrinsic(
                        T.vec(2, T.i32),
                        "llvm.amdgcn.cvt.scalef32.pk8.fp8.bf16",
                        [ir.Value(src), scale.ir_value()],
                        [],
                        [],
                    )
                    words_out += [fx.Vector(raw)[0], fx.Vector(raw)[1]]
                converted = fx.Vector.from_elements(words_out, fx.Int32).bitcast(
                    fx.Float8E4M3FN
                )
            if fx.const_expr(buffer_io):
                store_elements = min(elements, 16)
                target = ptr_buf_tensor(
                    output, fx.Float8E4M3FN, unit_elems=store_elements, unit_stride=1
                )
                for part in range_constexpr(elements // store_elements):
                    chunk = converted[
                        part * store_elements : (part + 1) * store_elements
                    ]
                    buf_copy_store(
                        target,
                        (offset + part * store_elements).to(fx.Int32),
                        chunk,
                        fx.Float8E4M3FN,
                        unit_elems=store_elements,
                    )
            else:
                fx.add_offset(output, offset).store(converted)
            if column % 32 == 0:
                fx.add_offset(scales, head_index * (width // 32) + column // 32).store(
                    code.to(fx.Uint8)
                )

    @flyc.jit
    def launch(
        hidden: fx.Tensor,
        positions: fx.Tensor,
        cosine: fx.Tensor,
        sine: fx.Tensor,
        output: fx.Pointer,
        scales: fx.Pointer,
        rows: fx.Int32,
        heads: fx.Int32,
        stream: fx.Stream,
    ):
        inverse_rope_mxfp8(
            fx.get_iter(hidden),
            fx.get_iter(positions),
            fx.get_iter(cosine),
            fx.get_iter(sine),
            output,
            scales,
            heads,
        ).launch(
            grid=(
                rows,
                (
                    (heads_static + heads_per_block - 1) // heads_per_block
                    if heads_static
                    else (heads + heads_per_block - 1) // heads_per_block
                ),
                1,
            ),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch._pointer_outputs = True
    return launch


@cache
def _build_tdm_inverse_rope(
    device,
    width,
    pairs,
    cache_rows,
    elements=16,
    heads_per_block=4,
    passes=2,
    use_tdm=True,
    buffer_io=True,
    pad=0,
    split=2,
    heads_static=0,
    bf16_adjacent=True,
    bf16_integer_scale=True,
    native_nan_before=0,
    wave_local_wait=True,
):
    lanes = 32 // elements
    tile_width = width // split
    head_threads = tile_width // (elements * passes)
    threads = head_threads * heads_per_block
    heads_per_wave = 32 // head_threads
    physical_width = tile_width + tile_width // 32 * pad
    first_rotary = width - pairs * 2
    head_stride = heads_static

    @fx.struct
    class Shared:
        data: fx.Array[fx.BFloat16, heads_per_block * physical_width, 128]

    @flyc.jit
    def scale_for_peak(peak: fx.Float32):
        peak = fx.maxnumf(peak, fx.Float32(1e-10))
        for level in range_constexpr(lanes.bit_length() - 1):
            peak = fx.maxnumf(peak, peak.shuffle_xor(1 << level, 32))
        bits = peak.bitcast(fx.Int32)
        code = ((bits + 0x1FFFFF) >> 23) - 8
        code = (bits >= fx.Int32(0x7F800000)).select(fx.Int32(255), code)
        scale = (code << 23).bitcast(fx.Float32)
        return code, scale

    @flyc.jit
    def scale_for_bf16(bits: fx.Int32):
        for level in range_constexpr(lanes.bit_length() - 1):
            bits = fx.max(bits, bits.shuffle_xor(1 << level, 32))
        # The 1e-10 floor has E8M0 code 85. BF16 carries the same eight
        # exponent bits as FP32, so widening is unnecessary for this amax.
        code = fx.max(
            ((bits + 31) >> 7) - 8,
            fx.Int32(85),
        )
        code = (bits >= fx.Int32(0x7F80)).select(fx.Int32(255), code)
        return code, (code << 23).bitcast(fx.Float32)

    @flyc.kernel(known_block_size=(threads, 1, 1))
    def inverse_rope_mxfp8(
        hidden: fx.Tensor,
        positions: fx.Pointer,
        cosine: fx.Pointer,
        sine: fx.Pointer,
        output: fx.Pointer,
        scales: fx.Pointer,
        heads: fx.Int32,
    ):
        row = fx.block_idx.x
        head = fx.block_idx.y * heads_per_block + fx.thread_idx.x // head_threads
        if fx.const_expr(use_tdm):
            lds = fx.SharedAllocator().allocate(Shared).peek()
            shared = fx.make_view(
                lds.data.ptr, fx.make_layout(heads_per_block * physical_width, 1)
            )
            wave = fx.Int32(fx.rocdl.wave_id())
            # The descriptor builder takes raw MLIR index operands; use the
            # typed Index conversion before crossing that builder boundary.
            desc = tdm.make_tensor_descriptor_2d(
                hidden,
                shared,
                global_offset=(
                    fx.Index(
                        row * (head_stride if head_stride else heads)
                        + fx.block_idx.y * heads_per_block
                        + wave * heads_per_wave
                    ).ir_value(),
                    fx.Index(fx.block_idx.z * tile_width).ir_value(),
                ),
                tensor_shape=(heads_per_wave, tile_width),
                strides=(width, 1),
                tile_shape=(heads_per_wave, tile_width),
                elem_bytes=2,
                pad_interval=32 if pad else 0,
                pad_amount=pad,
                num_warps=1,
                lds_byte_offset=fx.Index(
                    wave * heads_per_wave * physical_width * 2
                ).ir_value(),
            )
            tdm.tensor_load_2d(desc)
            tdm.tensor_wait(0)
            # Each wave loads and consumes its own LDS head region.
            # S_WAIT_TENSORCNT tracks this wave (MI400 Shader Guide 4.10.1).
            if fx.const_expr(threads > 32 and not wave_local_wait):
                fx.barrier()
        for part in range_constexpr(passes):
            column = (
                fx.block_idx.z * tile_width
                + (fx.thread_idx.x % head_threads) * elements
                + part * head_threads * elements
            )
            head_index = fx.Int32(0)
            offset = fx.Int32(0)
            if fx.const_expr(heads_static > 0 and heads_static % heads_per_block == 0):
                valid_head = fx.Int32(1)
            else:
                valid_head = (head < heads).to(fx.Int32)
            if valid_head != fx.Int32(0):
                head_index = row * (head_stride if head_stride else heads) + head
                offset = head_index * width + column
                if fx.const_expr(use_tdm):
                    local_offset = (
                        (head - fx.block_idx.y * heads_per_block) * tile_width
                        + column
                        - fx.block_idx.z * tile_width
                    )
                    physical_offset = local_offset + (local_offset // 32) * pad
                    packed = fx.add_offset(lds.data.ptr, physical_offset).load(
                        T.vec(elements, T.bf16)
                    )
                elif fx.const_expr(buffer_io):
                    source = ptr_buf_tensor(
                        fx.get_iter(hidden), fx.BFloat16, unit_elems=8, unit_stride=1
                    )
                    components = []
                    for part in range_constexpr(elements // 8):
                        chunk = buf_copy_load(
                            source,
                            (offset + part * 8).to(fx.Int32),
                            fx.BFloat16,
                            unit_elems=8,
                        )
                        for item in range_constexpr(8):
                            components.append(chunk[item])
                    packed = fx.Vector.from_elements(components, fx.BFloat16)
                else:
                    packed = fx.add_offset(fx.get_iter(hidden), offset).load(
                        T.vec(elements, T.bf16)
                    )
                code = fx.Int32(0)
                converted = fx.Vector.filled(elements, 0.0, fx.Float8E4M3FN)
                if column >= first_rotary:
                    raw = fx.Int64(fx.add_offset(positions, row).load())
                    bounded = (raw < fx.Int64(0)).select(fx.Int64(0), raw)
                    position = (
                        (bounded >= fx.Int64(cache_rows))
                        .select(fx.Int64(cache_rows - 1), bounded)
                        .to(fx.Int32)
                    )
                    pair = position * pairs + (column - first_rotary) // 2
                    cos = fx.add_offset(cosine, pair).load(T.vec(elements // 2, T.bf16))
                    sin = fx.add_offset(sine, pair).load(T.vec(elements // 2, T.bf16))
                    values = []
                    for i in range_constexpr(elements // 2):
                        real = cos[i].to(fx.Float32)
                        imag = sin[i].to(fx.Float32)
                        even, odd = packed[2 * i].to(fx.Float32), packed[2 * i + 1].to(
                            fx.Float32
                        )
                        values += [
                            fx.fma(odd, imag, even * real),
                            fx.fma(even, -imag, odd * real),
                        ]
                    peaks = []
                    for i in range_constexpr(elements):
                        peaks.append(fx.absf(values[i]))
                    for level in range_constexpr(elements.bit_length() - 1):
                        next_peaks = []
                        for i in range_constexpr(elements >> (level + 1)):
                            next_peaks.append(
                                fx.maxnumf(peaks[i * 2], peaks[i * 2 + 1])
                            )
                        peaks = next_peaks
                    code, scale = scale_for_peak(peaks[0])
                    words_out = []
                    for i in range_constexpr(elements // 8):
                        src = fx.Vector.from_elements(
                            values[i * 8 : i * 8 + 8], fx.Float32
                        )
                        # FlyDSL 0.5.5 has no typed PK8 scaled-FP8 converter. The
                        # intrinsic emits V_CVT_SCALEF32_PK8_FP8_F32 (CDNA5 ISA 15.14).
                        raw = llvm.call_intrinsic(
                            T.vec(2, T.i32),
                            "llvm.amdgcn.cvt.scalef32.pk8.fp8.f32",
                            [ir.Value(src), scale.ir_value()],
                            [],
                            [],
                        )
                        words_out += [fx.Vector(raw)[0], fx.Vector(raw)[1]]
                    converted = fx.Vector.from_elements(words_out, fx.Int32).bitcast(
                        fx.Float8E4M3FN
                    )
                else:
                    words = packed.bitcast(fx.Uint16)
                    peaks = []
                    for i in range_constexpr(elements // 2):
                        peaks.append(
                            fx.Vector.from_elements(
                                [
                                    words[2 * i if bf16_adjacent else i]
                                    & fx.Uint16(0x7FFF),
                                    words[
                                        (
                                            2 * i + 1
                                            if bf16_adjacent
                                            else i + elements // 2
                                        )
                                    ]
                                    & fx.Uint16(0x7FFF),
                                ],
                                fx.Uint16,
                            )
                        )
                    for level in range_constexpr((elements // 2).bit_length() - 1):
                        next_peaks = []
                        for i in range_constexpr(elements >> (level + 2)):
                            next_peaks.append(fx.max(peaks[i * 2], peaks[i * 2 + 1]))
                        peaks = next_peaks
                    hi = fx.max(peaks[0][0], peaks[0][1])
                    # Native row/32 drops NaNs on the general FP32 path. Only the
                    # first half-head of its narrow tier uses an invalid-group marker.
                    if (hi > fx.Uint16(0x7F80)) & (column >= native_nan_before):
                        finite_peak = fx.Uint16(0)
                        for item in range_constexpr(elements):
                            magnitude = words[item] & fx.Uint16(0x7FFF)
                            magnitude = (magnitude > fx.Uint16(0x7F80)).select(
                                fx.Uint16(0), magnitude
                            )
                            finite_peak = fx.max(finite_peak, magnitude)
                        hi = finite_peak
                    bits = fx.min(hi, fx.Uint16(0x7F80)).to(fx.Int32)
                    if fx.const_expr(bf16_integer_scale):
                        code, scale = scale_for_bf16(bits)
                    else:
                        code, scale = scale_for_peak((bits << 16).bitcast(fx.Float32))
                    words_out = []
                    for i in range_constexpr(elements // 8):
                        src = fx.Vector.from_elements(
                            [packed[i * 8 + j] for j in range_constexpr(8)], fx.BFloat16
                        )
                        # The BF16 PK8 intrinsic avoids FP32 widening on this path;
                        # its scale uses only the exponent (CDNA5 ISA 15.14, p.604).
                        raw = llvm.call_intrinsic(
                            T.vec(2, T.i32),
                            "llvm.amdgcn.cvt.scalef32.pk8.fp8.bf16",
                            [ir.Value(src), scale.ir_value()],
                            [],
                            [],
                        )
                        words_out += [fx.Vector(raw)[0], fx.Vector(raw)[1]]
                    converted = fx.Vector.from_elements(words_out, fx.Int32).bitcast(
                        fx.Float8E4M3FN
                    )
                if fx.const_expr(buffer_io):
                    store_elements = min(elements, 16)
                    target = ptr_buf_tensor(
                        output,
                        fx.Float8E4M3FN,
                        unit_elems=store_elements,
                        unit_stride=1,
                    )
                    for part in range_constexpr(elements // store_elements):
                        chunk = converted[
                            part * store_elements : (part + 1) * store_elements
                        ]
                        buf_copy_store(
                            target,
                            (offset + part * store_elements).to(fx.Int32),
                            chunk,
                            fx.Float8E4M3FN,
                            unit_elems=store_elements,
                        )
                else:
                    fx.add_offset(output, offset).store(converted)
                if column % 32 == 0:
                    fx.add_offset(
                        scales, head_index * (width // 32) + column // 32
                    ).store(code.to(fx.Uint8))

    @flyc.jit
    def launch(
        hidden: fx.Tensor,
        positions: fx.Tensor,
        cosine: fx.Tensor,
        sine: fx.Tensor,
        output: fx.Pointer,
        scales: fx.Pointer,
        rows: fx.Int32,
        heads: fx.Int32,
        stream: fx.Stream,
    ):
        inverse_rope_mxfp8(
            hidden,
            fx.get_iter(positions),
            fx.get_iter(cosine),
            fx.get_iter(sine),
            output,
            scales,
            heads,
        ).launch(
            grid=(
                rows,
                (
                    (heads_static + heads_per_block - 1) // heads_per_block
                    if heads_static
                    else (heads + heads_per_block - 1) // heads_per_block
                ),
                split,
            ),
            block=(threads, 1, 1),
            stream=stream,
        )

    launch._pointer_outputs = True
    return launch


@cache
def build_inverse_rope(device, width, pairs, cache_rows, heads_static=0, rows_static=0):
    """Use full-head specializations for the captured V4.1 attention output."""
    if not (
        width == 512
        and pairs == 32
        and heads_static == 64
        and 0 < rows_static < (1 << 31) // (64 * 512)
        and 0 < cache_rows <= (1 << 31) // 32
    ):
        return _build_generic_inverse_rope(device, width, pairs, cache_rows)
    if 4 < rows_static <= 64:
        return _build_small_inverse_rope(
            device,
            width,
            pairs,
            cache_rows,
            elements=8,
            heads_per_block=4,
            tier_run=1 if rows_static <= 32 else 2,
            buffer_io=True,
            heads_static=heads_static,
        )
    if rows_static <= 256:
        return _build_small_inverse_rope(
            device,
            width,
            pairs,
            cache_rows,
            elements=16,
            heads_per_block=16,
            tier_run=2 if rows_static <= 4 else 4,
            buffer_io=True,
            heads_static=heads_static,
        )
    # Mirror main's GS=32, wave32 narrow-slice threshold for NaN groups.
    cus = torch.cuda.get_device_properties(device).multi_processor_count
    native_nan_before = 256 if rows_static * 64 * 512 >= cus * 4 * 48 * 32 * 32 else 0
    # Four heads keep the intermediate streaming tiles within one wave.
    # Full-head tiles also avoid a second workgroup for each half-head.
    return _build_tdm_inverse_rope(
        device,
        width,
        pairs,
        cache_rows,
        elements=32,
        heads_per_block=8 if 2048 < rows_static < 2816 else 4,
        passes=2,
        split=1,
        # Pointer stores save buffer descriptor setup in this row band.
        buffer_io=not (2816 <= rows_static <= 3072),
        heads_static=heads_static,
        bf16_adjacent=True,
        bf16_integer_scale=True,
        native_nan_before=native_nan_before,
    )
