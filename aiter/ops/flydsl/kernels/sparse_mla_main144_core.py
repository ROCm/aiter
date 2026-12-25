# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Complete original H64 split primary, with its natural main144 GPU ABI.

All primary work, including FP32 normalized partials and natural-log maxima,
stays in this one kernel. It neither applies the sink nor launches a reduce.
The original instruction source is compiled by FlyDSL; no native CO is used
by the implementation.
"""

from functools import cache
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr.rocdl import experimental
from flydsl.expr.typing import T
from .sparse_mla_main144_asm import ASM_BODY
from .sparse_mla_main144_packed import PackedMainPrimarySplit, pack_main_primary_split

# Stock055 already emits the native four-instruction initialization prefix.
# Keep that one prefix and the entire remaining original primary body.
_INITIALIZATION_PREFIX = (
    "    s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 25, 1), 1",
    "    s_mov_b64 s[64:65], 0",
    "    v_nop",
    "    global_prefetch_b8 v0, s[64:65] scope:SCOPE_SE",
)
assert tuple(ASM_BODY.splitlines()[:4]) == _INITIALIZATION_PREFIX
ASM_BODY_SINGLE_INIT = "\n".join(ASM_BODY.splitlines()[4:]) + "\n"

ELEMENTS = 148480
PRIMARY_BASE = "sparse_mla_main144_h64_full_primary"
CONSTRAINTS = ",".join(
    ["=&{s[0:1]}", "=&{v0}", "=&{s102}", "=&{s103}", "=&{s104}",
     "=&{s105}", "=&{v4}", "0", "1", "2", "3", "4", "5", "6"]
    + ["~{s" + str(register) + "}" for register in range(2, 102)]
    + ["~{v" + str(register) + "}" for register in (*range(1, 4), *range(5, 256))]
    + ["~{scc}", "~{vcc}", "~{exec}", "~{memory}"]
)

def kernarg_pointer():
    pointer = llvm.call_intrinsic(ir.Type.parse("!llvm.ptr<4>"),
                                 "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
    return llvm.PtrToIntOp(T.i64, pointer).result

@cache
def build_sparse_mla_main144(device, width=512, heads=64, tokens=1, num_splits=2,
                             qo_n=32768, qo_h=512, kv_stride=512):
    assert (width, heads) == (512, 64)

    @fx.struct
    class Scratch:
        values: fx.Array[fx.BFloat16, ELEMENTS, 16]

    @flyc.kernel(known_block_size=(128, 1, 1))
    def sparse_mla_main144_h64_full_primary(args: PackedMainPrimarySplit):
        raw_kernarg = kernarg_pointer()
        thread_x = fx.Int32(fx.thread_idx.x).ir_value()
        grid_x = llvm.call_intrinsic(T.i32, "llvm.amdgcn.cluster.id.x", [], [], [])
        grid_y = llvm.call_intrinsic(T.i32, "llvm.amdgcn.cluster.id.y", [], [], [])
        grid_z = llvm.call_intrinsic(T.i32, "llvm.amdgcn.cluster.id.z", [], [], [])
        shared = fx.SharedAllocator().allocate(Scratch)
        tile = shared.values.peek().view(fx.make_layout(ELEMENTS, 1))
        pointer = fx.to_llvm_ptr(fx.add_offset(fx.get_iter(tile), 0))
        address = llvm.PtrToIntOp(T.i32, pointer).result
        # Keep the real high-bank reservation, but bypass its unused copies.
        # This output is only a compile-time liveness edge into the scheduling
        # hint. No mathematical body reads its value or the compiler temporaries.
        seed = llvm.inline_asm(T.i32, [],
            "s_branch .LtaskC_main144_math_entry\nv_mov_b32_e32 v4, 0\n",
            "=&{v4},~{scc},~{memory}", has_side_effects=True)
        marker = fx.Int32(experimental.sched_vgpr(fx.Int32(seed), 1023, soft=False))
        result_type = ir.Type.parse("!llvm.struct<(i64, i32, i32, i32, i32, i32, i32)>")
        llvm.inline_asm(result_type,
            [raw_kernarg, thread_x, address, grid_x, grid_y, grid_z, marker.ir_value()],
            ".LtaskC_main144_math_entry:\ns_set_vgpr_msb 0\n" + ASM_BODY_SINGLE_INIT, CONSTRAINTS, has_side_effects=True)

    @flyc.jit
    def launch(query: fx.Pointer, prefix: fx.Pointer, extend: fx.Pointer,
               sink: fx.Pointer, output: fx.Pointer, prefix_ptr: fx.Pointer,
               prefix_ids: fx.Pointer, extend_ptr: fx.Pointer, extend_ids: fx.Pointer,
               prefix_rows: fx.Int32, extend_rows: fx.Int32, scale: fx.Float32,
               partial_o: fx.Pointer, partial_max: fx.Pointer,
               partial_sum: fx.Pointer, stream: fx.Stream):
        args = pack_main_primary_split(
            (query, prefix, extend, sink, output, prefix_ptr, prefix_ids, extend_ptr, extend_ids),
            (fx.Int32(tokens), fx.Int32(heads), fx.Int32(width),
             prefix_rows, extend_rows, fx.Int32(qo_n), fx.Int32(qo_h),
             fx.Int32(kv_stride), scale), (partial_o, partial_max, partial_sum), fx.Int32(num_splits))
        sparse_mla_main144_h64_full_primary(args).launch(
            grid=(tokens, heads // 64, num_splits), block=(128, 1, 1), stream=stream)
    return launch
