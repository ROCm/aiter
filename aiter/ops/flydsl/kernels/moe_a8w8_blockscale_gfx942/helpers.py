# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Buffer, lane, load / store, activation and conversion helpers of the gfx942 FP8 block-scale MoE kernels.

Names follow the gfx942 FP8 block-scale GEMM (gemm_a8w8_blockscale_8wave_gfx942.py). Offsets are bytes from the
descriptor base (the scalar load takes a dword index). A load or store prepares no address and inserts no wait: the
caller owns alignment, the buffer range, the wave-uniformity of soffset and the wait / barrier contract of the
pipeline.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..kernels_common import LOG2E

# Numerical Recipes erfcc, fractional error below 1.2e-7:
# erfc(z) = t exp(-z^2 + sum_i ERFCC[i] t^i), t = 1 / (1 + z / 2).
ERFCC = (
    -1.26551223,
    1.00002368,
    0.37409196,
    0.09678418,
    -0.18628806,
    0.27886807,
    -1.13520398,
    1.48851587,
    -0.82215223,
    0.17087277,
)
# Phi(-|x|) = erfc(|x| / sqrt 2) / 2 = t exp2(-x^2 LOG2E / 2 + sum_i GELU_TAIL[i] t^i), t = 1 / (1 + |x| / (2 sqrt 2)):
# the erfcc terms times LOG2E, the 1/2 as -1 in the constant term.
GELU_TAIL = tuple(c * LOG2E - (i == 0) for i, c in enumerate(ERFCC))
GELU_T_SCALE = 0.5 / 2**0.5


def _buffer_ptr(ptr, num_records_bytes):
    """Buffer-descriptor pointer of num_records_bytes bytes from ptr (rocdl.s_buffer_load takes it as is)."""
    return fx.get_iter(
        rocdl.make_buffer_tensor(
            fx.make_view(ptr, fx.make_layout(1, 1)),
            max_size=False,
            num_records_bytes=num_records_bytes,
        )
    )


def _buffer_resource(ptr, num_records_bytes):
    """Buffer descriptor of num_records_bytes bytes from ptr: loads past them return zero, stores are dropped."""
    return rocdl.get_buffer_rsrc(_buffer_ptr(ptr, num_records_bytes))


def _buffer_load_dwordx4(rsrc, voffset_bytes, soffset_bytes, aux=0):
    """One buffer_load_dwordx4 ... offen of four i32 at byte voffset + soffset; aux: cache policy bits."""
    # Raw load, not fx.copy(BufferCopy128b): a copy atom addresses a layout coordinate, while these pipelines
    # issue a precomputed voffset (gathered rows; rows without a route point past the descriptor and read zero)
    # with the K-tile offset in soffset, as a single buffer_load_dwordx4.
    return Vec(
        rocdl.raw_ptr_buffer_load(
            T.i32x4,
            rsrc,
            fx.Int32(voffset_bytes).ir_value(),
            fx.Int32(soffset_bytes).ir_value(),
            aux,
        )
    )


def _buffer_load_dword(rsrc, voffset_bytes, soffset_bytes=0, dtype=fx.Int32):
    """One buffer_load_dword ... offen of an Int32 or Float32 at byte voffset + soffset."""
    # Raw load for the same reason as _buffer_load_dwordx4: one value per lane at a precomputed byte offset
    # (sorted IDs, scales, routing weights); lanes past the descriptor read zero.
    return dtype(
        rocdl.raw_ptr_buffer_load(
            dtype.ir_type,
            rsrc,
            fx.Int32(voffset_bytes).ir_value(),
            fx.Int32(soffset_bytes).ir_value(),
            0,
        )
    )


def _s_buffer_load_f32(ptr, dword_index):
    """One s_buffer_load_dword of the Float32 at dword dword_index (wave-uniform) of _buffer_ptr ptr, into an SGPR."""
    return rocdl.s_buffer_load(ptr, dword_index).bitcast(fx.Float32)


def _buffer_store(vdata, rsrc, voffset_bytes, soffset_bytes=0):
    """One buffer_store_dword{,x4} ... offen of vdata at byte voffset + soffset; stores past the descriptor drop."""
    # Raw store, not fx.copy(BufferCopy*b): the stores take a precomputed voffset (OOB_OFFSET drops a lane's store)
    # and, for the rows the zero kernel clears, the row offset in soffset.
    rocdl.raw_ptr_buffer_store(
        vdata.ir_value(),
        rsrc,
        fx.Int32(voffset_bytes).ir_value(),
        fx.Int32(soffset_bytes).ir_value(),
        aux=ir.IntegerAttr.get(T.i32, 0),
    )


def _global_ptr(base, offset_bytes, dtype):
    """4-byte aligned global pointer to dtype at base + offset_bytes (a non-negative Int32, zero-extended)."""
    # The zero extension lets LLVM select the saddr form: SGPR base plus one 32-bit VGPR offset.
    return fx.inttoptr(
        fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, 4),
        fx.ptrtoint(base) + fx.Int64(fx.Uint32(offset_bytes)),
    )


def _global_store_dword(base, offset_bytes, word):
    """global_store_dword of the Int32 word at base + offset_bytes."""
    fx.generic_store(_global_ptr(base, offset_bytes, fx.Int32), word)


def _global_atomic_pk_add_bf16(base, offset_bytes, word):
    """global_atomic_pk_add_bf16 without return of the BF16 pair in the Int32 word at base + offset_bytes."""
    previous = fx.llvm.atomic_add(
        _global_ptr(base, offset_bytes, fx.BFloat16),
        Vec.from_elements([word], fx.Int32).bitcast(fx.BFloat16),
        syncscope=fx.rocdl.SyncScope.Agent,
    )
    # The outputs are device memory, neither fine-grained nor remote: LLVM keeps the native atomic and never expands
    # it into a CAS loop. fx.llvm.atomic_add takes no memory attributes.
    atomic = previous.ir_value().owner
    atomic.attributes["rocdl.no_fine_grained_memory"] = ir.UnitAttr.get()
    atomic.attributes["rocdl.no_remote_memory"] = ir.UnitAttr.get()


def _opaque_copies(values, register="v"):
    """The values (all Int32 or all Float32) through one empty inline asm, in VGPRs ("v") or, wave-uniform, in SGPRs
    ("s"): their loads complete together, before it."""
    # Inline asm (it emits no instruction): LLVM can sink none of the loads into the branch that uses its value, which
    # in the Down epilogues serializes the LDS round trips. Volatile loads or identity DPP moves keep the loads out of
    # the branches without asm, but measured 0.1-0.2% slower (no ds_read2 pairs, or one more VALU per value).
    dtype = type(values[0])
    copies = llvm.inline_asm(
        ir.Type.parse(
            "!llvm.struct<(" + ", ".join([str(dtype.ir_type)] * len(values)) + ")>"
        ),
        [value.ir_value() for value in values],
        "",
        ",".join(
            [f"={register}"] * len(values)
            + [str(index) for index in range(len(values))]
        ),
        has_side_effects=True,
    )
    return [
        dtype(llvm.extractvalue(dtype.ir_type, copies, [index]))
        for index in range(len(values))
    ]


def _readfirstlane(value):
    """An Int32 the whole wave shares, as the scalar (SGPR) value of the first active lane."""
    # Raw readfirstlane: no fx op makes a value wave-uniform. The kernels take it for values every lane already
    # holds (wave indices, the valid-row count, sorted and expert IDs), so branches on them and addresses from them
    # stay scalar.
    return fx.Int32(rocdl.readfirstlane(T.i32, value.ir_value()))


def silu_mul(gate_values, up_values):
    """SiLU(gate) * up of the four values a lane holds: exp2 / v_rcp_f32 as act.silu_mul_batch, per element."""
    # Not act.silu_mul_batch itself: it emits all exponentials before the reciprocals, the same instructions in an
    # order that changes the GateUp epilogues' ISA. Raw rcp: fx has no reciprocal.
    result = []
    for elem in range(4):
        gate = gate_values[elem]
        exponent = fx.exp2(gate * -LOG2E, fastmath="afn")
        inverse = fx.Float32(rocdl.rcp(T.f32, (exponent + 1.0).ir_value()))
        result.append(gate * inverse * up_values[elem])
    return result


def gelu_mul(gate_values, up_values):
    """GELU(gate) * up of the four values a lane holds: x Phi(x), the erf GELU of torch.nn.functional.gelu (not its
    tanh form), to a relative error of about 1e-5.

    Phi(-|x|) comes from GELU_TAIL with one v_exp_f32 and one v_rcp_f32, so the tail keeps that accuracy;
    Phi(x) = 1 - Phi(-x) for x >= 0.
    """
    # Not fx.erf: it lowers to a call of __ocml_erf_f32 per value, which the epilogue cannot schedule around.
    result = []
    for elem in range(4):
        gate = gate_values[elem]
        t = fx.Float32(
            rocdl.rcp(T.f32, (fx.absf(gate) * GELU_T_SCALE + 1.0).ir_value())
        )
        poly = fx.Float32(GELU_TAIL[-1])
        for coeff in reversed(GELU_TAIL[:-1]):
            poly = fx.fma(poly, t, fx.Float32(coeff))
        exponent = fx.fma(gate, gate * (-0.5 * LOG2E), poly)
        tail = t * fx.exp2(exponent, fastmath="afn")
        cdf = (gate >= fx.Float32(0.0)).select(fx.Float32(1.0) - tail, tail)
        result.append(gate * cdf * up_values[elem])
    return result


# GateUp epilogue of each activation, act(gate) * up.
ACTIVATION_MULS = {"silu": silu_mul, "gelu": gelu_mul}


def pack_bf16x2_rne(values):
    """Four FP32 -> two BF16x2 dwords, rounded to nearest even."""
    # Integer rounding, not .to(fx.BFloat16): gfx942 has no BF16 convert instruction, and LLVM's expansion adds a
    # NaN check per value to this epilogue. The bits match it for every non-NaN input; a NaN with mantissa <= 0x8000
    # comes out as +-Inf.
    bits = [values[index].bitcast(fx.Int32) for index in range(4)]
    rounded = [bit + (0x7FFF + (bit >> 16 & 1)) for bit in bits]
    return [
        rounded[pair * 2] >> 16 & 0xFFFF | rounded[pair * 2 + 1] & -65536
        for pair in range(2)
    ]
