# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao, Albert Gu.
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Adapted from vLLM, which adapted it from
# https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/ops/triton/selective_state_update.py

import torch
import triton

from aiter.ops.triton._triton_kernels.mamba.selective_state_update import (
    _selective_state_update_kernel,
)
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()
_CONFIG_NAME = "SELECTIVE_STATE_UPDATE"


def _get_config(dstate: int, batch_heads: int) -> dict:
    # Keys: DSTATE_LEQ_<n>. Tuned files can also use BH_LEQ_<n>, BH = batch * nheads.
    config_dir = resolve_config_dir("mamba", _CONFIG_NAME)
    configs = load_config_json(f"{config_dir}/DEFAULT.json")
    return select_leq_config(
        configs, axes=("DSTATE", "BH"), DSTATE=dstate, BH=batch_heads
    )


def _to_1d(idx: torch.Tensor | None) -> torch.Tensor | None:
    # vLLM passes a (batch, 1) slice. The column view keeps stride(0).
    if idx is not None and idx.dim() == 2:
        assert idx.shape[1] == 1, "MTP is not supported"
        idx = idx[:, 0]
    assert idx is None or idx.dim() == 1, "index tensor must be (N,) or (N, 1)"
    return idx


def selective_state_update(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_softplus: bool = False,
    state_batch_indices: torch.Tensor | None = None,
    dst_state_batch_indices: torch.Tensor | None = None,
    null_block_id: int = 0,
    out: torch.Tensor | None = None,
    config: dict | None = None,
) -> torch.Tensor:
    """Do one Mamba2 selective scan decode step for each sequence.

    The function updates the SSM state in place and computes the output y,
    as selective_state_update in state-spaces/mamba v2.2.4 does.

    The kernel reads the state from the slot in state_batch_indices. It writes
    the new state to the slot in dst_state_batch_indices. The kernel does not
    read or write the state of a sequence whose source slot is null_block_id.

    Args:
        state: SSM state cache, (slots, nheads, dim, dstate) or
            (slots, dim, dstate). The kernel changes it in place.
        x: Input, (batch, nheads, dim) or (batch, dim).
        dt: Time step, same shape as x.
        A: (nheads, dim, dstate) or (dim, dstate).
        B: (batch, ngroups, dstate) or (batch, dstate).
        C: Same shape as B.
        D: Optional skip weight, (nheads, dim) or (dim,).
        dt_bias: Optional dt bias, (nheads, dim) or (dim,).
        z: Optional gate, same shape as x.
        dt_softplus: If True, apply softplus to dt + dt_bias.
        state_batch_indices: Optional state slot of each sequence, int32 or
            int64, (N,) or (N, 1) with N >= batch. The kernel reads the
            first batch entries. If None, sequence b uses slot b.
        dst_state_batch_indices: Optional slot that gets the new state, same
            layout as state_batch_indices. If None, the kernel writes to the
            source slot.
        null_block_id: Slot value that marks a padded sequence. The default 0
            is the null block of vLLM.
        out: Optional output, same shape as x. If None, the function
            allocates it.
        config: Optional launch config with BLOCK_SIZE_M and num_warps. If
            None, the function loads it from the DEFAULT.json of this arch.

    Returns:
        The output y, same shape and dtype as x. The output of a padded
        sequence is not defined.

    Limits:
        - One token for each sequence. There is no speculative decoding, so
          a 2-D index tensor must have one column.
        - A, dt and dt_bias with stride 0 on the last dims (one value for each
          head) select the tied-head path. Mamba2 models use this path.
        - nheads must be a multiple of ngroups.
    """
    _LOGGER.info(
        "SELECTIVE_STATE_UPDATE: state=%s x=%s B=%s",
        tuple(state.shape),
        tuple(x.shape),
        tuple(B.shape),
    )
    if out is None:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    y = out
    if state.dim() == 3:
        state = state.unsqueeze(1)
    if x.dim() == 2:
        x = x.unsqueeze(1)
    if dt.dim() == 2:
        dt = dt.unsqueeze(1)
    if A.dim() == 2:
        A = A.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(1)
    if C.dim() == 2:
        C = C.unsqueeze(1)
    if D is not None and D.dim() == 1:
        D = D.unsqueeze(0)
    if dt_bias is not None and dt_bias.dim() == 1:
        dt_bias = dt_bias.unsqueeze(0)
    if z is not None and z.dim() == 2:
        z = z.unsqueeze(1)
    if out.dim() == 2:
        out = out.unsqueeze(1)

    _, nheads, dim, dstate = state.shape
    batch = x.shape[0]
    ngroups = B.shape[1]
    assert x.shape == (batch, nheads, dim), f"x shape {tuple(x.shape)}"
    assert dt.shape == x.shape, f"dt shape {tuple(dt.shape)}"
    assert A.shape == (nheads, dim, dstate), f"A shape {tuple(A.shape)}"
    assert nheads % ngroups == 0, "nheads must be a multiple of ngroups"
    assert B.shape == (batch, ngroups, dstate), f"B shape {tuple(B.shape)}"
    assert C.shape == B.shape, f"C shape {tuple(C.shape)}"
    assert D is None or D.shape == (nheads, dim), f"D shape {tuple(D.shape)}"
    assert dt_bias is None or dt_bias.shape == (nheads, dim), "dt_bias shape"
    assert z is None or z.shape == x.shape, f"z shape {tuple(z.shape)}"
    assert out.shape == x.shape, f"out shape {tuple(out.shape)}"
    state_batch_indices = _to_1d(state_batch_indices)
    dst_state_batch_indices = _to_1d(dst_state_batch_indices)
    if state_batch_indices is None:
        assert dst_state_batch_indices is None, "dst indices need src indices"
        assert state.shape[0] >= batch, "state has fewer slots than batch"
    else:
        assert state_batch_indices.shape[0] >= batch, "state_batch_indices shape"
    if dst_state_batch_indices is None:
        dst_state_batch_indices = state_batch_indices
    else:
        assert dst_state_batch_indices.shape[0] >= batch, "dst indices shape"

    tie_hdim = (
        A.stride(-1) == 0
        and A.stride(-2) == 0
        and dt.stride(-1) == 0
        and (dt_bias is None or dt_bias.stride(-1) == 0)
    )
    # No autotune: trial runs would change the state in place.
    if config is None:
        config = _get_config(dstate, batch * nheads)
    block_size_m = config["BLOCK_SIZE_M"]
    grid = (triton.cdiv(dim, block_size_m), batch, nheads)
    with torch.cuda.device(x.device):
        _selective_state_update_kernel[grid](
            state,
            x,
            dt,
            dt_bias,
            A,
            B,
            C,
            D,
            z,
            out,
            state_batch_indices,
            dst_state_batch_indices,
            null_block_id,
            nheads,
            dim,
            dstate,
            nheads // ngroups,
            *state.stride(),
            *x.stride(),
            *dt.stride(),
            *(dt_bias.stride() if dt_bias is not None else (0, 0)),
            *A.stride(),
            *B.stride(),
            *C.stride(),
            *(D.stride() if D is not None else (0, 0)),
            *(z.stride() if z is not None else (0, 0, 0)),
            *out.stride(),
            state_batch_indices.stride(0) if state_batch_indices is not None else 0,
            (
                dst_state_batch_indices.stride(0)
                if dst_state_batch_indices is not None
                else 0
            ),
            DT_SOFTPLUS=dt_softplus,
            TIE_HDIM=tie_hdim,
            BLOCK_SIZE_M=block_size_m,
            num_warps=config["num_warps"],
        )
    return y
