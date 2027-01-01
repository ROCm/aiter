# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 KDA decode step with external replay records.

``kda_replay_decode`` has the call of ``kda_mono_core`` with replay records and changes
the same tensors: the convolution history, the recurrent state, the output and the
records.
"""

import functools

import torch

from aiter.ops.triton.utils._triton import arch_info

from .comm_collectives_host_shared import launch_preloaded, preload_launcher
from .kernels.kda.replay_decode_gfx1250 import (
    HEADS,
    LOWER_BOUND,
    MATRIX_COLS,
    MAX_COLS,
    NORM_EPS,
    PLACES,
    K,
    make_kda_replay_decode_kernel,
    make_kda_replay_decode_many_kernel,
)
from .kernels.tensor_shim import current_stream_arg
from .topk_host_gfx1250 import overlap

COLUMNS = range(1, MAX_COLS + 1)
MAX_REQUESTS = 128
MAX_TOKENS = 1024
_MAX_ROWS = 65535  # slots, rows of the records, and pages of a slot
_UNITS = 256  # compute units
_PAGE = 2048  # bytes of a page of the paged cache
# Places in the list of tensors: history, state, out and records, then the others.
_WRITTEN = 5, 6, 11, 12
_READ = 0, 1, 2, 3, 4, 7, 8, 9, 10, 13


def _variant(cols: int, blocks: int) -> str | None:
    """The fastest kernel for *blocks* heads of all requests. None: the HIP kernel for
    the same call is as fast or faster."""
    if blocks > PLACES:
        # HIP keeps the most columns without matrix products while no compute unit has
        # two blocks with a second head, and one column from there on: its rounds are so
        # short that both kernels take the same time.
        few = blocks - PLACES <= _UNITS
        return None if cols == (MATRIX_COLS - 1 if few else 1) else "many"
    # The state goes through shared memory where some compute units have two blocks. With
    # few columns the kernel is so short that it is faster without that.
    most = 0 if cols < 3 else _UNITS * 3 // 2 if cols < 6 else 2 * _UNITS
    return "lds" if _UNITS < blocks <= most else "direct"


@functools.cache
def _launcher(cols: int, heads: int, variant: str, device: int):
    """One per device: a launcher keeps the module of the device that loaded it."""
    if variant == "many":
        return make_kda_replay_decode_many_kernel(cols, heads)
    return make_kda_replay_decode_kernel(cols, heads, variant == "lds")


def _signed(word: int) -> int:
    return word - (word >> 31 << 32)


def _args(
    ptrs, slots, record_rows, record_tokens, tokens, pages, cols, requests, heads, many
):
    counts = _signed(record_rows << 16 | slots)
    shape = pages << 16 | (tokens - 1) << 6 | (record_tokens - 1) << 3 | (cols - 1)
    blocks = requests * heads
    launch = (requests, min(blocks, PLACES)) if many else (blocks,)
    return *ptrs, counts, _signed(shape), *launch


def preload_kda_replay_decode(heads: int, columns=COLUMNS) -> None:
    """Compile and load the kernels for *heads* heads a rank and slot tables of *columns*
    columns on the current device, so that a graph capture can launch them."""
    device = torch.cuda.current_device()
    for cols in columns:
        for variant in ("direct", "many", "lds")[: 3 if cols > 2 else 2]:
            args = _args([0] * 14, 1, 1, 1, 1, 0, cols, 1, heads, variant == "many")
            launcher = _launcher(cols, heads, variant, device)
            preload_launcher(launcher, *args, current_stream_arg(device))


def _plain(t, dtype, device) -> bool:
    return (
        t.dtype == dtype
        and t.device == device
        and t.layout == torch.strided
        and not t.is_neg()
    )


def _sizes(tensors, requests: int, cols: int):
    """The first six arguments of ``_args``. None: there is no kernel for the call."""
    proj, w_fb, a_log, dt_bias, conv_w, history, state, slots, *rest = tensors
    starts, accepted, norm_w, out, records, record_rows = rest
    device, heads = proj.device, a_log.numel()
    bf16 = (proj, w_fb, history, norm_w, out)
    fp32 = (a_log, dt_bias, conv_w, state, records)
    int32 = (slots, starts, accepted, record_rows)
    if (
        not proj.is_cuda
        or device.index != torch.cuda.current_device()
        or arch_info.get_arch() != "gfx1250"
        or not all(_plain(t, torch.bfloat16, device) for t in bf16)
        or not all(_plain(t, torch.float32, device) for t in fp32)
        or not all(_plain(t, torch.int32, device) for t in int32)
        or heads not in HEADS
        or cols not in COLUMNS
        or not 1 <= requests <= MAX_REQUESTS
        or (proj.dim(), out.dim(), slots.dim()) != (2, 2, 2)
        or (history.dim(), state.dim(), records.dim()) != (3, 4, 4)
    ):
        return None
    width, tokens = heads * K, proj.shape[0]
    used = 4 * width + K + heads  # of a row of proj
    row = (used + 15) // 16 * 16
    record_tokens = records.shape[2]
    record = record_tokens * 3 * K  # of a head
    if not (
        1 <= tokens <= MAX_TOKENS
        and proj.shape[1] >= used
        and proj.stride() == (row, 1)
        and out.shape == (tokens, width)
        and out.stride() == (width, 1)
        and w_fb.shape == (width, K)
        and dt_bias.numel() == width
        and conv_w.shape == (3, 4, width)
        and conv_w.stride() == (4 * width, width, 1)
        and norm_w.numel() == K
        and state.shape[1:] == (heads, K, K)
        and state.stride()[1:] == (K * K, K, 1)
        and history.shape[1] == 3 * width
        and history.shape[2] >= cols + 2
        and history.stride()[1:] == (1, 3 * width)
        and records.shape[1] == heads
        and records.shape[3] == 3 * K
        and records.stride() == (heads * record, record, 3 * K, 1)
        and max(cols - 1, 1) <= record_tokens <= MAX_COLS
        and requests <= records.shape[0] <= _MAX_ROWS
        and slots.shape[1] == cols
        and slots.stride() == (cols, 1)
        and slots.shape[0] >= requests
        and starts.numel() > requests
        and min(accepted.numel(), record_rows.numel()) >= requests
    ):
        return None
    dense = (w_fb, a_log, dt_bias, norm_w, starts, accepted, record_rows)
    if not all(t.is_contiguous() for t in dense):
        return None
    # The slots of the state and of the history are dense, or both lie in the same pages.
    slot, history_slot = 4 * state.stride(0), 2 * history.stride(0)
    state_bytes, history_bytes = 4 * width * K, 6 * width * history.shape[2]
    pages = 0
    if (slot, history_slot) != (state_bytes, 6 * width * (cols + 2)):
        pages = slot // _PAGE
        if slot % _PAGE or history_slot != slot or pages > _MAX_ROWS:
            return None
    count = min(state.shape[0], history.shape[0])
    if (
        slot < state_bytes
        or history_slot < history_bytes
        or not 1 <= count <= _MAX_ROWS
    ):
        return None
    ptrs = [t.data_ptr() for t in tensors]
    # The tensor data mover needs multiples of 16 bytes. The strides above are.
    wide = (proj, w_fb, conv_w, history, state, norm_w, out, records)
    if any(p % 4 for p in ptrs) or any(t.data_ptr() % 16 for t in wide):
        return None
    ends = [p + t.nbytes for p, t in zip(ptrs, tensors)]
    ends[0] = ptrs[0] + 2 * ((tokens - 1) * row + used)
    ends[5] = ptrs[5] + (history.shape[0] - 1) * history_slot + history_bytes
    ends[6] = ptrs[6] + (state.shape[0] - 1) * slot + state_bytes
    spans = list(zip(ptrs, ends))
    history_at, state_at, out_at, records_at = (spans[i] for i in _WRITTEN)
    read = [spans[i] for i in _READ]
    if (
        overlap(history_at, *read, out_at, records_at)
        or overlap(state_at, *read, out_at, records_at)
        or overlap(out_at, *read, records_at)
        or overlap(records_at, *read)
    ):
        return None
    if overlap(history_at, state_at):  # the state lies between the histories
        gap = (state_at[0] - history_at[0]) % slot
        if history_slot != slot or gap < history_bytes or gap + state_bytes > slot:
            return None
    return ptrs, count, records.shape[0], record_tokens, tokens, pages


def kda_replay_decode(
    proj,
    w_fb,
    a_log,
    dt_bias,
    conv_w,
    conv_state,
    state,
    slots,
    starts,
    accepted,
    norm_w,
    out,
    num_seqs,
    cols,
    lower_bound,
    norm_eps,
    cache_updates,
    records,
    record_rows,
    variant=None,
) -> bool:
    """One decode step of *num_seqs* requests. False: there is no kernel for the call,
    or the HIP kernel is as fast, and nothing has changed.

    *proj*: bf16 [tokens, q | k | v | gate | f_a | beta], rows padded to 16 values.
    Request r has the rows ``starts[r]`` to ``starts[r + 1]``, at most *cols*. *slots*
    [num_seqs, cols]: column 0 is the slot of the history, bf16 [slots, 3 x width, 2 +
    cols], and of the state, fp32 [slots, heads, 128, 128]. The state behind the first
    token is stored. With a slot in column t the decay, the key and the error of token t
    go to the row ``record_rows[r]`` of *records*, fp32 [rows, heads, tokens, 384]. The
    first ``accepted[r] - 1`` tokens there are replayed before this step. *out*: bf16
    [tokens, width]. *variant*: the kernel, for tests.
    """
    if not cache_updates or lower_bound != LOWER_BOUND or norm_eps != NORM_EPS:
        return False
    tensors = (proj, w_fb, a_log, dt_bias, conv_w, conv_state, state, slots)
    tensors += (starts, accepted, norm_w, out, records, record_rows)
    if any(t is None for t in tensors):
        return False
    heads, device = a_log.numel(), proj.device
    variant = variant or _variant(cols, num_seqs * heads)
    sizes = variant and _sizes(tensors, num_seqs, cols)
    if not sizes:
        return False
    launch_preloaded(
        _launcher(cols, heads, variant, device.index),
        *_args(*sizes, cols, num_seqs, heads, variant == "many"),
        current_stream_arg(device),
        owner="kda_replay_decode",
    )
    return True
