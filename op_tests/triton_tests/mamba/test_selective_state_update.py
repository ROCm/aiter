# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

from aiter.ops.triton.mamba.selective_state_update import selective_state_update
from aiter.ops.triton.utils._triton.arch_info import get_arch

ARCH = get_arch()
pytestmark = pytest.mark.skipif(
    ARCH not in ("gfx942", "gfx950"),
    reason=f"selective_state_update has configs for gfx942 and gfx950, got {ARCH}",
)

NULL_BLOCK_ID = 0
DTYPE = torch.bfloat16
STATE_DTYPE = torch.float32

# (nheads, headdim, dstate, ngroups). (4, 50, 48, 2) is not a power of 2, so
# the row and column masks are used. The last shape is Nemotron 3 Super.
SHAPES = [(4, 16, 16, 1), (4, 50, 48, 2), (8, 64, 128, 2), (128, 64, 128, 8)]


def make_state(slots, nheads, headdim, dstate, dtype=STATE_DTYPE):
    return torch.randn(slots, nheads, headdim, dstate, dtype=dtype, device="cuda")


def make_inputs(
    batch,
    nheads,
    headdim,
    dstate,
    ngroups,
    slots,
    tie_hdim=True,
    has_D=True,
    has_z=True,
    has_dt_bias=True,
):
    """Return (x, dt, A, B, C, D, dt_bias, z, state_batch_indices).

    Slot NULL_BLOCK_ID is never used. Tied tensors have stride 0 on the head
    dims, as Mamba2 models pass them.
    """
    act = {"dtype": DTYPE, "device": "cuda"}
    f32 = {"dtype": torch.float32, "device": "cuda"}
    x = torch.randn(batch, nheads, headdim, **act)
    z = torch.randn(batch, nheads, headdim, **act) if has_z else None
    B = torch.randn(batch, ngroups, dstate, **act)
    C = torch.randn(batch, ngroups, dstate, **act)
    D = torch.randn(nheads, headdim, **f32) if has_D else None
    if tie_hdim:
        dt = torch.randn(batch, nheads, **act)[:, :, None].expand(-1, -1, headdim)
        A = (-torch.rand(nheads, **f32))[:, None, None].expand(-1, headdim, dstate)
        dt_bias = torch.randn(nheads, **f32)[:, None].expand(-1, headdim)
    else:
        dt = torch.randn(batch, nheads, headdim, **act)
        A = -torch.rand(nheads, headdim, dstate, **f32)
        dt_bias = torch.randn(nheads, headdim, **f32)
    if not has_dt_bias:
        dt_bias = None
    idx = (torch.randperm(slots - 1, device="cuda")[:batch] + 1).to(torch.int32)
    return x, dt, A, B, C, D, dt_bias, z, idx


def ref_selective_state_update(
    state, x, dt, A, B, C, D, dt_bias, z, dt_softplus, idx, dst_idx
):
    """Plain PyTorch reference on 4-D state and 3-D inputs. Returns (y, state)."""
    rep = x.shape[1] // B.shape[1]
    dt = dt.float()
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    s = state[idx].float()
    dA = torch.exp(dt[..., None] * A.float())
    Bh = B.float().repeat_interleave(rep, dim=1)[:, :, None, :]
    Ch = C.float().repeat_interleave(rep, dim=1)[:, :, None, :]
    s = s * dA + dt[..., None] * Bh * x.float()[..., None]
    y = (s * Ch).sum(-1)
    if D is not None:
        y = y + x.float() * D.float()
    if z is not None:
        y = y * F.silu(z.float())
    new_state = state.clone()
    new_state[dst_idx] = s.to(state.dtype)
    return y.to(x.dtype), new_state


def _check(y, y_ref, state, state_ref):
    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("nheads, headdim, dstate, ngroups", SHAPES)
@pytest.mark.parametrize("tie_hdim", [True, False])
@pytest.mark.parametrize("has_opt", [True, False])
def test_selective_state_update(nheads, headdim, dstate, ngroups, tie_hdim, has_opt):
    # has_opt turns D, z and dt_bias on or off together.
    has_D = has_z = has_dt_bias = has_opt
    torch.manual_seed(0)
    batch = 8
    slots = batch + 2
    state = make_state(slots, nheads, headdim, dstate)
    x, dt, A, B, C, D, dt_bias, z, idx = make_inputs(
        batch,
        nheads,
        headdim,
        dstate,
        ngroups,
        slots,
        tie_hdim,
        has_D,
        has_z,
        has_dt_bias,
    )
    y_ref, state_ref = ref_selective_state_update(
        state, x, dt, A, B, C, D, dt_bias, z, True, idx, idx
    )
    y = selective_state_update(
        state, x, dt, A, B, C, D, dt_bias, z, dt_softplus=True, state_batch_indices=idx
    )
    _check(y, y_ref, state, state_ref)


@pytest.mark.parametrize(
    "null_block_id, separate_dst, give_out",
    [(NULL_BLOCK_ID, False, False), (-1, True, True)],
)
def test_null_and_dst_slots(null_block_id, separate_dst, give_out):
    torch.manual_seed(0)
    batch, nheads, headdim, dstate, ngroups = 8, 8, 64, 128, 2
    slots = 2 * batch + 1
    state = make_state(slots, nheads, headdim, dstate)
    x, dt, A, B, C, D, dt_bias, z, _ = make_inputs(
        batch, nheads, headdim, dstate, ngroups, slots
    )
    perm = torch.randperm(slots - 1, device="cuda") + 1
    src, dst = perm[:batch], perm[batch : 2 * batch]
    if not separate_dst:
        dst = src
    pad = torch.tensor([0, 3, 7], device="cuda")
    src_in, dst_in = src.clone(), dst.clone()
    src_in[pad] = null_block_id
    dst_in[pad] = null_block_id
    valid = torch.ones(batch, dtype=torch.bool, device="cuda")
    valid[pad] = False

    y_ref, full_ref = ref_selective_state_update(
        state, x, dt, A, B, C, D, dt_bias, z, True, src, dst
    )
    # Only the dst slots of valid rows change. Source and null slots do not.
    state_ref = state.clone()
    state_ref[dst[valid]] = full_ref[dst[valid]]
    out = torch.full_like(x, float("nan")) if give_out else None
    y = selective_state_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        z,
        dt_softplus=True,
        state_batch_indices=src_in,
        dst_state_batch_indices=dst_in if separate_dst else None,
        null_block_id=null_block_id,
        out=out,
    )
    if give_out:
        assert y is out
    # The output of a padded row is not defined.
    _check(y[valid], y_ref[valid], state, state_ref)


def test_null_src_valid_dst():
    # As in vLLM, a null source slot skips the state store, also to dst.
    torch.manual_seed(0)
    batch, nheads, headdim, dstate, ngroups = 4, 8, 64, 128, 2
    slots = 2 * batch + 1
    state = make_state(slots, nheads, headdim, dstate)
    x, dt, A, B, C, D, dt_bias, z, src = make_inputs(
        batch, nheads, headdim, dstate, ngroups, slots
    )
    dst = src.clone()
    src[1] = NULL_BLOCK_ID
    before = state.clone()
    selective_state_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        z,
        dt_softplus=True,
        state_batch_indices=src,
        dst_state_batch_indices=dst,
    )
    torch.testing.assert_close(state[dst[1]], before[dst[1]], atol=0, rtol=0)


def test_bf16_state():
    torch.manual_seed(0)
    batch, nheads, headdim, dstate, ngroups = 4, 8, 64, 128, 2
    slots = batch + 1
    state = make_state(slots, nheads, headdim, dstate, dtype=torch.bfloat16)
    x, dt, A, B, C, D, dt_bias, z, idx = make_inputs(
        batch, nheads, headdim, dstate, ngroups, slots
    )
    y_ref, state_ref = ref_selective_state_update(
        state, x, dt, A, B, C, D, dt_bias, z, True, idx, idx
    )
    y = selective_state_update(
        state, x, dt, A, B, C, D, dt_bias, z, dt_softplus=True, state_batch_indices=idx
    )
    torch.testing.assert_close(y, y_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(state, state_ref, atol=1e-2, rtol=1e-2)


def test_vllm_layout():
    # x, B and C are views of one packed tensor. D is expanded. The indices
    # are a strided (batch, 1) int32 slice, passed as source and dst.
    torch.manual_seed(0)
    batch, nheads, headdim, dstate, ngroups = 8, 8, 64, 128, 2
    slots = batch + 4
    state = make_state(slots, nheads, headdim, dstate)
    _, dt, A, _, _, D, dt_bias, z, idx = make_inputs(
        batch, nheads, headdim, dstate, ngroups, slots
    )
    xd, bd = nheads * headdim, ngroups * dstate
    packed = torch.randn(batch, xd + 2 * bd, dtype=DTYPE, device="cuda")
    x = packed[:, :xd].view(batch, nheads, headdim)
    B = packed[:, xd : xd + bd].view(batch, ngroups, dstate)
    C = packed[:, xd + bd :].view(batch, ngroups, dstate)
    D = D[:, :1].expand(-1, headdim)
    blocks = torch.zeros(batch, 4, dtype=torch.int32, device="cuda")
    blocks[:, 0] = idx
    idx2d = blocks[:, :1]

    y_ref, state_ref = ref_selective_state_update(
        state, x, dt, A, B, C, D, dt_bias, z, True, idx, idx
    )
    y = selective_state_update(
        state,
        x,
        dt,
        A,
        B,
        C,
        D,
        dt_bias,
        z,
        dt_softplus=True,
        state_batch_indices=idx2d,
        dst_state_batch_indices=idx2d,
        out=torch.empty_like(x),
    )
    _check(y, y_ref, state, state_ref)


@pytest.mark.parametrize("dt_softplus", [True, False])
def test_2d_inputs(dt_softplus):
    torch.manual_seed(0)
    batch, headdim, dstate = 5, 32, 16
    state = make_state(batch, 1, headdim, dstate)
    x, dt, A, B, C, D, dt_bias, z, _ = make_inputs(
        batch, 1, headdim, dstate, 1, batch + 1, tie_hdim=False
    )
    idx = torch.arange(batch, device="cuda")
    y_ref, state_ref = ref_selective_state_update(
        state, x, dt, A, B, C, D, dt_bias, z, dt_softplus, idx, idx
    )
    state2d = state.squeeze(1)
    y = selective_state_update(
        state2d,
        x.squeeze(1),
        dt.squeeze(1),
        A.squeeze(0),
        B.squeeze(1),
        C.squeeze(1),
        D.squeeze(0),
        dt_bias.squeeze(0),
        z.squeeze(1),
        dt_softplus=dt_softplus,
    )
    assert y.shape == (batch, headdim)
    _check(y, y_ref.squeeze(1), state2d, state_ref.squeeze(1))
