# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compile-only feasibility packet: a complete native schedule in one FlyDSL ASM.

The native CO is not imported, loaded, linked, or called by this implementation.
The complete mnemonic body is a transparent, generated source constant. Actual
compilation, ABI/resource/prologue audits and GPU correctness remain gates.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr.rocdl import experimental
from flydsl.expr.typing import T

from .sparse_mla_main112_s1_asm import ASM_BODY
from .sparse_mla_main112_s1_packed import PackedMainPrimary, pack_main_primary


# The actual compiler prefix must absorb exactly these four native rows.
_native_rows = ASM_BODY.splitlines()
assert [row.strip() for row in _native_rows[:4]] == ['s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1', 's_mov_b64 s[64:65], 0', 'v_nop', 'global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE']
ASM_BODY_AFTER_PREFIX = "\n".join(_native_rows[4:]) + "\n"

PRIMARY_BASE = "native_opus_h64_primary_main112_s1_fullisa_inline_raw_lds_imm_absorb28_metadata7_r0"
ELEMENTS = 148480
assert ELEMENTS * 2 == 296960

# Mutable fixed-register live-ins are tied early-clobber outputs. The entire
# kernel has no SSA value or memory operation after this terminal native body.
# High VGPRs are internal scratch of the terminal ASM; low clobber legality and
# the honest high-bank resource marker require the actual emitted IR/CO audit.
CONSTRAINTS = ",".join(
    ["=&{s[0:1]}", "=&{v0}", "=&{s103}", "=&{s104}",
     "=&{v4}", "0", "1", "2", "3", "4", "i"]
    + ["~{s" + str(register) + "}" for register in range(2, 103)]
    + ["~{v" + str(register) + "}" for register in (*range(1, 4), *range(5, 256))]
    + ["~{scc}", "~{vcc}", "~{exec}", "~{memory}"]
)


def _result_type():
    return _ir.Type.parse("!llvm.struct<(i64, i32, i32, i32, i32)>")


def _kernarg_pointer():
    pointer = _llvm.call_intrinsic(_ir.Type.parse("!llvm.ptr<4>"),
                                  "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
    return _llvm.PtrToIntOp(T.i64, pointer).result


@cache
def build_native_h64_main_s1(device, width=512, heads=64):
    """Preserve the existing full main112/S1 public-launcher interface."""
    assert width == 512 and heads == 64

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, ELEMENTS, 16]

    @flyc.kernel(known_block_size=(128, 1, 1))
    def native_opus_h64_primary_main112_s1_fullisa_inline_raw_lds_imm_absorb28_metadata7_r0(args: PackedMainPrimary):
        # The signature itself is the same single18-field112B aggregate. The
        # exact native loads use the raw kernarg pointer, not re-packed values.
        raw_kernarg = _kernarg_pointer()
        thread_x = fx.Int32(fx.thread_idx.x).ir_value()
        grid_x = _llvm.call_intrinsic(T.i32, "llvm.amdgcn.cluster.id.x", [], [], [])
        grid_y = _llvm.call_intrinsic(T.i32, "llvm.amdgcn.cluster.id.y", [], [], [])
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(ELEMENTS, 1))
        shared_pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), 0))
        shared_address = _llvm.PtrToIntOp(T.i32, shared_pointer).result
        # A real scheduled SSA scalar makes the high physical bank visible to
        # backend resource accounting. This is not descriptor-byte patching.
        marker = fx.Int32(experimental.sched_vgpr(fx.Int32(0), 1023, soft=False))
        _llvm.inline_asm(
            _result_type(),
            [raw_kernarg, thread_x, grid_x, grid_y, marker.ir_value(), shared_address],
            "s_set_vgpr_msb 0\n" + ASM_BODY_AFTER_PREFIX,
            CONSTRAINTS,
            has_side_effects=True,
        )

    @flyc.jit
    def launch(query: fx.Pointer, prefix: fx.Pointer, extend: fx.Pointer,
               sink: fx.Pointer, output: fx.Pointer, prefix_ptr: fx.Pointer,
               prefix_ids: fx.Pointer, extend_ptr: fx.Pointer, extend_ids: fx.Pointer,
               tokens: fx.Int32, runtime_heads: fx.Int32, runtime_width: fx.Int32,
               prefix_rows: fx.Int32, extend_rows: fx.Int32, qo_n: fx.Int32,
               qo_h: fx.Int32, kv_stride: fx.Int32, scale: fx.Float32,
               stream: fx.Stream):
        args = pack_main_primary(
            (query, prefix, extend, sink, output, prefix_ptr, prefix_ids, extend_ptr, extend_ids),
            (tokens, runtime_heads, runtime_width, prefix_rows, extend_rows,
             qo_n, qo_h, kv_stride, scale),
        )
        native_opus_h64_primary_main112_s1_fullisa_inline_raw_lds_imm_absorb28_metadata7_r0(args).launch(
            # H64 keeps Y=1. Retain a runtime Y dimension to prevent launch
            # specialization from deleting the Grid Y/Z initialization anchor.
            grid=(tokens, runtime_heads // 64, 1), block=(128, 1, 1), stream=stream)

    return launch
