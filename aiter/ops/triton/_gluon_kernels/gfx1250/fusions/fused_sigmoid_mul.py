# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.common.utils import fast_sigmoid
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_rms_sigmoid_mul_repr = make_kernel_repr(
    "_rms_sigmoid_mul_gfx1250",
    ["BLOCK_ROWS", "BLOCK_COLS", "num_warps"],
)


@gluon.jit(repr=_rms_sigmoid_mul_repr, do_not_specialize=["rows"])
def _rms_sigmoid_mul_gfx1250(
    x_ptr,
    gate_ptr,
    out_ptr,
    rows,
    x_stride,
    gate_stride,
    out_stride,
    eps,
    BLOCK_ROWS: gl.constexpr,
    BLOCK_COLS: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [1, 32], [1, gl.num_warps()], [1, 0]
    )
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    tile_shape: gl.constexpr = [BLOCK_ROWS, BLOCK_COLS]
    x_smem = gl.allocate_shared_memory(gl.bfloat16, tile_shape, shared)
    gate_smem = gl.allocate_shared_memory(gl.bfloat16, tile_shape, shared)
    x_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        x_ptr, [rows, BLOCK_COLS], [x_stride, 1], tile_shape, shared
    )
    gate_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        gate_ptr, [rows, BLOCK_COLS], [gate_stride, 1], tile_shape, shared
    )
    out_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        out_ptr, [rows, BLOCK_COLS], [out_stride, 1], tile_shape, shared
    )
    row = gl.program_id(0) * BLOCK_ROWS
    gl.amd.gfx1250.tdm.async_load(x_desc, [row, 0], x_smem)
    gl.amd.gfx1250.tdm.async_load(gate_desc, [row, 0], gate_smem)
    gl.amd.gfx1250.tdm.async_wait(1)

    x = x_smem.load(layout).to(gl.float32)
    heads = x.reshape((BLOCK_ROWS * BLOCK_COLS // 64, 64))
    inv_rms = gl.rsqrt(gl.sum(heads * heads, 1) * (1.0 / 64) + eps)
    norm = (heads * inv_rms[:, None]).to(gl.bfloat16)
    norm = gl.convert_layout(norm.reshape((BLOCK_ROWS, BLOCK_COLS)), layout)

    gl.amd.gfx1250.tdm.async_wait(0)
    sigmoid = fast_sigmoid(gate_smem.load(layout)).to(gl.bfloat16)
    out = (norm.to(gl.float32) * sigmoid.to(gl.float32)).to(gl.bfloat16)
    x_smem.store(out)
    gl.amd.gfx1250.tdm.async_store(out_desc, [row, 0], x_smem)
    gl.amd.gfx1250.tdm.async_wait(0)
