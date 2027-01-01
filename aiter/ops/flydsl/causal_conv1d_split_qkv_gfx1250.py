# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 prefill causal convolution with split q, k, v and SiLU.

``causal_conv1d_split_qkv`` has the call, the result bits and the state update of
``causal_conv1d_split_qkv_triton_tile_fn``. The kernel does bf16 rows with contiguous
channels: width 4, no bias, q, k and v of 24 or 12 heads of 128 channels, from
``MIN_TOKENS`` on. The Triton function does the rest.
"""

import functools
import os

import torch

from aiter.ops.triton.gated_delta_net import causal_conv1d_split_qkv_triton_tile_fn
from aiter.ops.triton.utils._triton import arch_info

from .comm_collectives_host_shared import launch_preloaded, preload_launcher
from .kernels.kda.causal_conv1d_split_qkv_gfx1250 import (
    MAX_TILE_ROWS,
    TEAMS,
    make_causal_conv1d_split_qkv_kernel,
)
from .kernels.tensor_shim import current_stream_arg
from .topk_host_gfx1250 import overlap

# Channels of q, k and v each, and the fewest tokens for this kernel. With other
# kernels in between the Triton one is faster below that.
MIN_TOKENS = {3072: 1472, 1536: 2049}
_TILES = 85  # a block per compute unit has q, k or v of a tile: 3 * 85 of 256 units
_MAX_BLOCKS = 256


def tile_rows(tokens: int) -> int:
    """Rows of a tile, in half row blocks of 4: at most ``_TILES`` tiles for every pass
    over the compute units. Fewer and longer tiles are faster for few tokens."""
    passes = -(-tokens // (_TILES * MAX_TILE_ROWS))
    least = 12 if tokens <= 12 * _TILES else 28
    rows = -(-tokens // (_TILES * passes * 4)) * 4
    return min(max(rows, least), MAX_TILE_ROWS)


def _job_shift(tokens: int, rows: int, tiles: int, seqs: int) -> int:
    """The tile ``tiles - shift`` does the first three rows of sequence 0, the next tile
    those of sequence 1 and so on, around the end.

    That is work after the rows of the tile, so it goes to the tiles that are done
    first: a last one that is a row block shorter, tiles without rows, and then from
    tile 0 on, because these start first. With more sequences than tiles the first ones
    get another, so these are the tiles without rows.
    """
    used = -(-tokens // rows)
    short = used * rows - tokens >= 8 and seqs <= tiles
    return (tiles - used + short) % tiles


@functools.cache
def _launcher(k_dim: int, device: int):
    """One per device: a launcher keeps the module of the device that loaded it."""
    if k_dim not in MIN_TOKENS:
        raise ValueError(f"no kernel for q, k and v of {k_dim} channels")
    return make_causal_conv1d_split_qkv_kernel(k_dim // 3)


def _args(ptrs, x_stride, seqs, tokens, rows, slots_stride, strides, pad, device):
    *ptrs, states = ptrs
    # A block per tile and part. More only for the first rows of many sequences.
    blocks = max(TEAMS * -(-tokens // rows), min(TEAMS * seqs, _MAX_BLOCKS))
    shift = _job_shift(tokens, rows, blocks // TEAMS, seqs)
    sizes = x_stride, seqs, tokens, rows, blocks, slots_stride
    return *ptrs, *sizes, states, *strides, pad, shift, current_stream_arg(device)


def preload_causal_conv1d_split_qkv(k_dim: int) -> None:
    """Compile and load the kernel for *k_dim* channels on the current device, so that a
    graph capture can launch it."""
    device = torch.cuda.current_device()
    args = _args([0] * 7, 0, 1, 4, 4, 1, (0, 1, 0), -1, device)
    preload_launcher(_launcher(k_dim, device), *args)


def _plain(t, dtype, device):
    return (
        t.is_cuda
        and t.dtype == dtype
        and t.device == device
        and t.layout == torch.strided
        and not t.is_neg()
        and t.data_ptr() % t.element_size() == 0
    )


def takes_causal_conv1d_split_qkv(
    x, weight, bias, states, starts, k_dim, v_dim, indices, init, act, pad
) -> bool:
    """True if the kernel does this call."""
    if bias is not None or act not in ("silu", "swish"):
        return False
    if not isinstance(pad, int) or not -(1 << 31) <= pad < 1 << 31:
        return False
    if os.environ.get("AITER_CONV1D_SPLIT_QKV_WINDOW", "1") == "0":
        return False
    if k_dim not in MIN_TOKENS or v_dim != k_dim or x.dim() != 2:
        return False
    channels = 3 * k_dim
    if x.shape[0] != channels or weight.shape != (channels, 4) or states.dim() != 3:
        return False
    if states.shape[1:] != (channels, 3) or starts.dim() != 1:
        return False
    seqs, tokens = starts.numel() - 1, x.shape[1]
    if not 1 <= seqs < 1 << 29 or not MIN_TOKENS[k_dim] <= tokens < 1 << 20:
        return False
    if not all(_plain(t, torch.bfloat16, x.device) for t in (x, weight, states)):
        return False
    if not _plain(starts, torch.int32, x.device) or not starts.is_contiguous():
        return False
    if indices is None:
        if seqs > states.shape[0]:
            return False
    else:
        if not _plain(indices, torch.int32, x.device) or indices.dim() != 1:
            return False
        if indices.numel() < seqs or not 1 <= indices.stride(0) < 1 << 31:
            return False
    if init is not None:
        if not _plain(init, torch.bool, x.device) or init.dim() != 1:
            return False
        if init.numel() < seqs or not init.is_contiguous():
            return False
    # The tensor data mover needs addresses and strides in multiples of 16 bytes.
    x_at, weight_at, states_at = x.data_ptr(), weight.data_ptr(), states.data_ptr()
    channel_stride, row_stride = x.stride()
    seq_stride, dim_stride, tok_stride = states.stride()
    by_token = dim_stride == 1 and tok_stride >= channels and tok_stride % 8 == 0
    by_channel = dim_stride == 3 and tok_stride == 1
    slot = 3 * channels if by_channel else 2 * tok_stride + channels
    # Some blocks write new states while others still read the rows and the taps.
    states_end = states_at + 2 * ((states.shape[0] - 1) * seq_stride + slot)
    x_end = x_at + 2 * ((tokens - 1) * row_stride + channels)
    written = states_at, states_end
    return (
        weight.is_contiguous()
        and channel_stride == 1
        and row_stride >= channels
        and row_stride % 8 == 0
        and (tokens + 3) * row_stride + channels < 1 << 31
        and (by_token or by_channel)
        and tok_stride < 1 << 30
        and seq_stride % 8 == 0
        and seq_stride >= slot  # slots do not overlap
        and (x_at | weight_at | states_at) % 16 == 0
        and not overlap(written, (x_at, x_end))
        and not overlap(written, (weight_at, weight_at + 8 * channels))
        and x.device.index == torch.cuda.current_device()
        and arch_info.get_arch() == "gfx1250"
    )


def causal_conv1d_split_qkv(
    x,
    weight,
    bias,
    conv_states,
    query_start_loc,
    k_dim,
    v_dim,
    cache_indices=None,
    has_initial_state=None,
    activation="silu",
    pad_slot_id=-1,
    **options,
):
    """x [dim, tokens] to q, k, v [tokens, dim]. Updates *conv_states* in place.

    *options*: the other arguments of the Triton function, for the calls that it gets.
    """
    call = (x, weight, bias, conv_states, query_start_loc, k_dim, v_dim)
    rest = (cache_indices, has_initial_state, activation, pad_slot_id)
    if not takes_causal_conv1d_split_qkv(*call, *rest):
        return causal_conv1d_split_qkv_triton_tile_fn(
            *call,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation=activation,
            pad_slot_id=pad_slot_id,
            **options,
        )
    tokens, seqs = x.shape[1], query_start_loc.numel() - 1
    if cache_indices is None:
        cache_indices = torch.arange(seqs, dtype=torch.int32, device=x.device)
    if has_initial_state is None:
        has_initial_state = torch.zeros(seqs, dtype=torch.bool, device=x.device)
    out = torch.empty(3, tokens, k_dim, dtype=x.dtype, device=x.device)
    tensors = (x, weight, query_start_loc, out, cache_indices, has_initial_state)
    launch_preloaded(
        _launcher(k_dim, x.device.index),
        *_args(
            [t.data_ptr() for t in (*tensors, conv_states)],
            x.stride(1),
            seqs,
            tokens,
            tile_rows(tokens),
            cache_indices.stride(0),
            conv_states.stride(),
            pad_slot_id,
            x.device,
        ),
        owner="causal_conv1d_split_qkv",
    )
    return tuple(out.unbind(0))
