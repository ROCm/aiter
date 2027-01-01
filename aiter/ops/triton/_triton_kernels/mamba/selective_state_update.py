# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao, Albert Gu.
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from vLLM, which adapted it from
# https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/selective_state_update.py

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.activation import _silu
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_selective_state_update_repr = make_kernel_repr(
    "_selective_state_update_kernel",
    [
        "BLOCK_SIZE_M",
        "BLOCK_SIZE_DSTATE",
        "TIE_HDIM",
        "DT_SOFTPLUS",
        "HAS_DT_BIAS",
        "HAS_D",
        "HAS_Z",
        "HAS_STATE_BATCH_INDICES",
        "num_warps",
    ],
)


@triton.heuristics({"HAS_DT_BIAS": lambda args: args["dt_bias_ptr"] is not None})
@triton.heuristics({"HAS_D": lambda args: args["D_ptr"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["z_ptr"] is not None})
@triton.heuristics(
    {
        "HAS_STATE_BATCH_INDICES": lambda args: (
            args["state_batch_indices_ptr"] is not None
        )
    }
)
@triton.heuristics(
    {"BLOCK_SIZE_DSTATE": lambda args: triton.next_power_of_2(args["dstate"])}
)
@triton.jit(repr=_selective_state_update_repr)
def _selective_state_update_kernel(
    # Pointers
    state_ptr,
    x_ptr,
    dt_ptr,
    dt_bias_ptr,
    A_ptr,
    B_ptr,
    C_ptr,
    D_ptr,
    z_ptr,
    out_ptr,
    state_batch_indices_ptr,
    dst_state_batch_indices_ptr,
    null_block_id,
    # Sizes
    nheads,
    dim,
    dstate,
    nheads_ngroups_ratio,
    # Strides
    stride_state_batch,
    stride_state_head,
    stride_state_dim,
    stride_state_dstate,
    stride_x_batch,
    stride_x_head,
    stride_x_dim,
    stride_dt_batch,
    stride_dt_head,
    stride_dt_dim,
    stride_dt_bias_head,
    stride_dt_bias_dim,
    stride_A_head,
    stride_A_dim,
    stride_A_dstate,
    stride_B_batch,
    stride_B_group,
    stride_B_dstate,
    stride_C_batch,
    stride_C_group,
    stride_C_dstate,
    stride_D_head,
    stride_D_dim,
    stride_z_batch,
    stride_z_head,
    stride_z_dim,
    stride_out_batch,
    stride_out_head,
    stride_out_dim,
    stride_state_indices_batch,
    stride_dst_state_indices_batch,
    # Meta-parameters
    DT_SOFTPLUS: tl.constexpr,
    TIE_HDIM: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    HAS_D: tl.constexpr,
    HAS_Z: tl.constexpr,
    HAS_STATE_BATCH_INDICES: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
):
    """Do one decode step of the Mamba2 selective state update.

    The grid is (cdiv(dim, BLOCK_SIZE_M), batch, nheads). One program updates
    BLOCK_SIZE_M rows of the (dim, dstate) state of one sequence and one head.
    It also writes the BLOCK_SIZE_M output values of these rows.
    """
    pid_m = tl.program_id(axis=0)
    pid_b = tl.program_id(axis=1).to(tl.int64)
    pid_h = tl.program_id(axis=2)

    # Find the source and dst state slots. A null source slot skips the state.
    if HAS_STATE_BATCH_INDICES:
        src_slot = tl.load(
            state_batch_indices_ptr + pid_b * stride_state_indices_batch
        ).to(tl.int64)
        dst_slot = tl.load(
            dst_state_batch_indices_ptr + pid_b * stride_dst_state_indices_batch
        ).to(tl.int64)
    else:
        src_slot = pid_b
        dst_slot = pid_b
    head_off = pid_h.to(tl.int64) * stride_state_head
    state_src_ptr = state_ptr + src_slot * stride_state_batch + head_off
    state_dst_ptr = state_ptr + dst_slot * stride_state_batch + head_off

    x_ptr += pid_b * stride_x_batch + pid_h * stride_x_head
    dt_ptr += pid_b * stride_dt_batch + pid_h * stride_dt_head
    A_ptr += pid_h * stride_A_head
    group = pid_h // nheads_ngroups_ratio
    B_ptr += pid_b * stride_B_batch + group * stride_B_group
    C_ptr += pid_b * stride_C_batch + group * stride_C_group
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_DSTATE)
    mask_m = offs_m < dim
    mask_n = offs_n < dstate
    mask = mask_m[:, None] & mask_n[None, :]
    if HAS_STATE_BATCH_INDICES:
        mask &= src_slot != null_block_id
    state_offs = (
        offs_m[:, None] * stride_state_dim + offs_n[None, :] * stride_state_dstate
    )
    state = tl.load(state_src_ptr + state_offs, mask=mask, other=0.0).to(tl.float32)

    x = tl.load(x_ptr + offs_m * stride_x_dim, mask=mask_m, other=0.0).to(tl.float32)
    B = tl.load(B_ptr + offs_n * stride_B_dstate, mask=mask_n, other=0.0).to(tl.float32)
    C = tl.load(C_ptr + offs_n * stride_C_dstate, mask=mask_n, other=0.0).to(tl.float32)

    # Tied: one dt and one A for the head. Not tied: dt per row, A per element.
    if TIE_HDIM:
        dt = tl.load(dt_ptr).to(tl.float32)
        if HAS_DT_BIAS:
            dt += tl.load(dt_bias_ptr + pid_h * stride_dt_bias_head).to(tl.float32)
        A = tl.load(A_ptr).to(tl.float32)
    else:
        dt = tl.load(dt_ptr + offs_m * stride_dt_dim, mask=mask_m, other=0.0)
        dt = dt.to(tl.float32)
        if HAS_DT_BIAS:
            dt_bias_ptrs = (
                dt_bias_ptr + pid_h * stride_dt_bias_head + offs_m * stride_dt_bias_dim
            )
            dt += tl.load(dt_bias_ptrs, mask=mask_m, other=0.0).to(tl.float32)
        A_ptrs = (
            A_ptr + offs_m[:, None] * stride_A_dim + offs_n[None, :] * stride_A_dstate
        )
        A = tl.load(A_ptrs, mask=mask, other=0.0).to(tl.float32)
        dt = dt[:, None]
    if DT_SOFTPLUS:
        # Above 20, softplus(dt) is dt in fp32.
        dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)

    dA = tl.exp(A * dt)
    state = state * dA + (B[None, :] * dt) * x[:, None]

    out = tl.sum(state * C[None, :], axis=1)
    if HAS_D:
        D_ptrs = D_ptr + pid_h * stride_D_head + offs_m * stride_D_dim
        out += x * tl.load(D_ptrs, mask=mask_m, other=0.0).to(tl.float32)
    if HAS_Z:
        z_ptrs = z_ptr + pid_b * stride_z_batch + pid_h * stride_z_head
        z = tl.load(z_ptrs + offs_m * stride_z_dim, mask=mask_m, other=0.0)
        out *= _silu(z.to(tl.float32))
    tl.store(out_ptr + offs_m * stride_out_dim, out, mask=mask_m)
    tl.store(
        state_dst_ptr + state_offs,
        state.to(state_dst_ptr.dtype.element_ty),
        mask=mask,
    )
