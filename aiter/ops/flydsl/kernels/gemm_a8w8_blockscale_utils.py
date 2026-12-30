# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Helpers of the 8-wave FP8 blockscale GEMM kernels only
(gemm_a8w8_blockscale_8wave_gfx942.py, gemm_a8w8_blockscale_8wave_gfx950.py)."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl as _mlir_rocdl
from flydsl.expr.meta import dsl_loc_tracing


@dsl_loc_tracing
def s_buffer_load_dword(t, index, cache_modifier=0):
    """``t[index]`` as one s_buffer_load_dword into an SGPR; *index* counts
    dwords and must be wave-uniform.

    A raw rocdl op until requirements.txt pins a FlyDSL whose
    fx.rocdl.s_buffer_load takes a raw resource. The pinned one, like the
    shared tensor_shim.buf_scalar_load, emits the legacy <4 x i32>
    llvm.amdgcn.s.buffer.load, whose memory operand has no address space, so
    the backend waits (vmcnt) on in-flight LDS DMA before it: two extra
    s_waitcnt vmcnt(0) per K step in the gfx950 kernel (1.38x slower). This is
    the llvm.amdgcn.ptr.s.buffer.load the newer fx.rocdl.s_buffer_load emits.
    """
    i32 = ir.IntegerType.get_signless(32)
    return _mlir_rocdl.ptr_s_buffer_load(
        i32,
        fx.rocdl.get_buffer_rsrc(fx.get_iter(t)),
        (fx.Int32(index) * 4).ir_value(),
        aux=ir.IntegerAttr.get(i32, cache_modifier),
    )
