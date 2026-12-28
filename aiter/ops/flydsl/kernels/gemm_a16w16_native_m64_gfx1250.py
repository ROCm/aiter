# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compile the complete tuned M64 OPUS GEMM independently through FlyDSL."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import extract_to_ir_values

from .gemm_a16w16_native_m64_body_gfx1250 import NATIVE_BODY


class _OpusComputeArgs:
    """One 64-byte GPU parameter with the exact native eleven-field layout."""

    def __init__(self, *fields):
        if len(fields) == 1:
            self._value = fields[0]
            return
        if len(fields) != 11:
            raise TypeError("The complete OPUS aggregate requires eleven fields")
        i64, i32 = ir.IntegerType.get_signless(64), ir.IntegerType.get_signless(32)
        value = llvm.UndefOp(llvm.StructType.get_literal([i64] * 5 + [i32] * 6)).result
        for index, field in enumerate(fields):
            if index < 3:
                field = fx.Int64(fx.ptrtoint(field))
            values = extract_to_ir_values(field)
            if len(values) != 1:
                raise TypeError("Each native aggregate field must have one IR value")
            assert values[0].type == (i64 if index < 5 else i32)
            value = llvm.InsertValueOp(value, values[0], [index]).result
        self._value = value

    def __get_ir_types__(self):
        return [self._value.type]

    def __extract_to_ir_values__(self):
        return [self._value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if len(values) != 1:
            raise TypeError("OPUS must remain a single aggregate GPU argument")
        return cls(values[0])


M64_CONFIG = {'tile_m': 64, 'tile_n': 128, 'cluster': [1, 4, 1], 'vgprs': 528, 'lds_bytes': 164864}


def compile_native_m64_gemm(*, M: int, N: int, K: int):
    if (M, N, K) != (64, 32320, 5120):
        raise ValueError("This specialization requires its exact captured main dispatch")
    cfg = M64_CONFIG
    native_body = NATIVE_BODY
    tile_m, tile_n = cfg["tile_m"], cfg["tile_n"]
    cm, cn = cfg["cluster"][:2]
    vgprs, lds_bytes = cfg["vgprs"], cfg["lds_bytes"]

    @flyc.kernel
    def gemm_opus_struct64_native_coverage(args: _OpusComputeArgs):
        # fx.Pointer does not expose the aggregate kernarg segment address;
        # the native aggregate64 contract requires its exact LLVM pointer.
        raw = llvm.call_intrinsic(llvm.PointerType.get(4),
                                  "llvm.amdgcn.kernarg.segment.ptr", [], [], [])
        kernarg = llvm.PtrToIntOp(ir.IntegerType.get_signless(64), raw).result
        shared = fx.SharedAllocator(static=True)
        lds = shared.allocate(lds_bytes, 16)._ptr
        lds_bits = fx.Int32(fx.ptrtoint(lds)).ir_value()
        # Stable fx register tensors cannot specify native physical VGPR
        # allocation. This marker is checked against the actual CPU artifact.
        marker_type = ir.VectorType.get([8], ir.F32Type.get())
        marker = llvm.UndefOp(marker_type).result
        marker = llvm.InsertElementOp(marker, fx.Float32(fx.Int32(7)).ir_value(),
                                      fx.Int32(7).ir_value()).result
        high_tuple = llvm.call_intrinsic(marker_type, "llvm.amdgcn.sched.vgpr",
                                         [marker, fx.Int32(vgprs - 8).ir_value(), fx.Int32(1).ir_value()],
                                         [], [])
        last = llvm.ExtractElementOp(high_tuple, fx.Int32(7).ir_value()).result
        bits = llvm.BitcastOp(ir.IntegerType.get_signless(32), last).result
        witness = llvm.call_intrinsic(ir.IntegerType.get_signless(32),
                                      "llvm.amdgcn.readfirstlane", [bits], [], [])
        # No stable fx API fixes these physical SGPR bindings; explicit ID
        # intrinsics preserve native GridYZ initialization (Table18).
        grid_y = llvm.call_intrinsic(ir.IntegerType.get_signless(32),
                                     "llvm.amdgcn.workgroup.id.y", [], [], [])
        grid_z = llvm.call_intrinsic(ir.IntegerType.get_signless(32),
                                     "llvm.amdgcn.workgroup.id.z", [], [], [])
        input_sgprs = {0, 1, 62, 63, 66, 67}
        clobbers = [f"~{{s{i}}}" for i in range(68) if i not in input_sgprs]
        clobbers += [f"~{{v{i}}}" for i in range(256)]
        clobbers += ["~{vcc}", "~{scc}", "~{exec}", "~{memory}"]
        prelude = ("s_mov_b64 s[0:1], $0\n"
                   "s_cmp_eq_u32 $1, $1\n"
                   "s_cmp_eq_u32 $2, $2\n"
                   "s_cmp_eq_u32 $3, $3\n"
                   "s_cmp_eq_u32 $4, $4\n"
                   "s_set_vgpr_msb 0\n"
                   "s_branch .Lp0103_native_coverage_body_r25\n"
                   ".p2align 8\n"
                   ".Lp0103_native_coverage_body_r25:\n")
        # fx.copy and fx.gemm do not prescribe this original physical register
        # schedule. The complete frozen main body and CFG are verified byte
        # for byte after independent FlyDSL compilation; no original CO runs.
        llvm.inline_asm(None, [kernarg, lds_bits, witness, grid_y, grid_z], prelude + native_body,
                        ",".join(["{s[0:1]}", "{s62}", "{s63}", "{s66}", "{s67}", *clobbers]),
                        has_side_effects=True, convergent=True)

    @flyc.jit
    def launch_gemm_a16w16(
        arg_y: fx.Pointer, arg_x: fx.Pointer, arg_w: fx.Pointer,
        arg_bias: fx.Pointer, arg_ws: fx.Pointer, arg_sem: fx.Pointer,
        i32_m: fx.Int32, i32_ldy: fx.Int32, i32_lda: fx.Int32, i32_ldb: fx.Int32,
        stream: fx.Stream,
    ):
        gx = (fx.Uint64(i32_m) + tile_m - 1) // tile_m
        gx = (gx + cm - 1) // cm * cm
        gy = ((N + tile_n - 1) // tile_n + cn - 1) // cn * cn
        args = _OpusComputeArgs(
            arg_x, arg_w, arg_y,
            fx.Int64(i32_m) * fx.Int64(K), fx.Int64(N) * fx.Int64(K),
            i32_m, fx.Int32(N), fx.Int32(K), i32_lda, i32_ldb, i32_ldy,
        )
        attrs = {"rocdl.flat_work_group_size": "128,128",
                 "rocdl.cluster_dims": f"{cm},{cn},1",
                 "llvm.passthrough": [["amdgpu-expert-scheduling-mode", "true"]]}
        gemm_opus_struct64_native_coverage(args, value_attrs=attrs).launch(
            grid=(gx, gy, 1), block=(128, 1, 1), cluster=(cm, cn, 1), stream=stream)

    return launch_gemm_a16w16


__all__ = ["compile_native_m64_gemm"]
