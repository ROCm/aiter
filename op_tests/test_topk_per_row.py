import argparse
import contextlib
import ctypes
import faulthandler
import functools
import itertools
import os
from unittest import mock

import numpy as np
import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils import chip_info
from aiter.jit.utils.chip_info import get_cu_num_device, get_gfx, get_gfx_runtime
from aiter.ops import topk
from aiter.ops import topk as T
from aiter.ops import topk_decode_gate as G
from aiter.ops import topk_select as S
from aiter.ops.asm.asm_utils import load_hip
from aiter.ops.flydsl.kernels.kernels_common import get_warp_size
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, wave_size_of
from aiter.ops.flydsl.kernels.topk import (
    topk_per_row_decode_adaptive as adaptive_kernel,
)
from aiter.ops.flydsl.kernels.topk.topk_launch import (
    _launcher_on,
    run_topk_launcher,
)
from aiter.ops.flydsl.kernels.topk.topk_per_row_decode_persistent import (
    _COMPACT_LIMIT,
    _COMPACT_MIN_ROW,
    build_topk_per_row_decode_one_workgroup_module,
)
from aiter.ops.flydsl.topk import topk_per_row as flydsl_decode_host
from aiter.ops.flydsl.topk.topk_per_row import (
    _FLYDSL_TOPK_ONE_BLOCK_ARCHES,
    _ONE_WORKGROUP_MAX_ROW_WIDTH,
)
from aiter.ops.topk import _FLYDSL_TOPK_DECODE_GATES
from aiter.ops.topk_select import _choose as topk_select_backend_for
from aiter.ops.topk_select import topk_select
from aiter.test_common import benchmark, checkAllclose, perftest, run_perftest


def create_random_logits(
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    dtype: torch.dtype,
    seed: int,
    data_generation: str = "random",
    physical_width: int | None = None,
) -> torch.Tensor:
    """Create random logits tensor for testing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    width = physical_width if physical_width is not None else max(row_ends)
    # Generate logits with some structure to make testing more meaningful
    if data_generation == "random":
        logits = torch.randn(row_starts.shape[0], width, dtype=dtype, device="cuda")
    elif data_generation == "10LSBits" or data_generation == "mixed":
        top_22_bits_mask = 0xFFFFFC00
        last_10_bits_mask = 0x000003FF
        fixed_top_22_bits = 0x3F900000
        # Generate random bits for the last 10 bits
        random_bottom_bits = torch.randint(
            0,
            2**10,
            (row_starts.shape[0], width),
            dtype=torch.int32,
            device="cuda",
        )
        # Combine: fixed top 22 bits with random last 10 bits
        logits_bits = (fixed_top_22_bits & top_22_bits_mask) | (
            random_bottom_bits & last_10_bits_mask
        )
        logits = logits_bits.view(dtype)

    if data_generation == "mixed":
        logits_random = torch.randn(
            row_starts.shape[0], width, dtype=dtype, device="cuda"
        )
        # Mix the two logits tensors randomly
        mask = torch.randint(0, 2, (row_starts.shape[0], 1), device="cuda").bool()
        logits = torch.where(mask, logits, logits_random)

    for i, end in enumerate(row_ends):
        logits[i, end:] = float("-inf")
    return logits


def create_row_boundaries(
    num_rows: int, num_prefix: int = 0, top_k: int = 2048
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create row start and end indices for testing."""
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    row_ends = torch.arange(
        num_prefix + 1, num_prefix + num_rows + 1, device="cuda", dtype=torch.int32
    )
    return row_starts, row_ends


def compare_topk_results(
    logits: torch.Tensor,
    cuda_indices: torch.Tensor,
    torch_indices: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    top_k: int,
    tolerance: float = 1e-5,
    stable: bool = False,
    values: torch.Tensor | None = None,
) -> bool:
    """
    Compare results from CUDA top_k_per_row with torch.topk.
    Both results should be sorted and contain the same top-k elements.
    """
    num_rows = cuda_indices.shape[0]

    for row_idx in range(num_rows):
        # Get valid elements using row boundaries
        row_start = row_starts[row_idx].item()
        row_end = row_ends[row_idx].item()
        row_length = row_end - row_start
        num_valid = min(top_k, row_length)
        cuda_row_indices = cuda_indices[row_idx][:num_valid].cpu()
        torch_row_indices = torch_indices[row_idx][:num_valid].cpu()

        # Compare the sets of indices first
        cuda_set = set(cuda_row_indices.tolist())
        torch_set = set(torch_row_indices.tolist())
        if cuda_set == torch_set:
            continue

        # Any difference in elements, compare the values
        logits_row = logits[row_idx]
        cuda_row_values = [logits_row[i] for i in cuda_row_indices]
        torch_row_values = [logits_row[i] for i in torch_row_indices]

        cuda_only_values, torch_only_values = [], []
        for idx in cuda_set - torch_set:
            cuda_pos = (cuda_row_indices == idx).nonzero(as_tuple=True)[0]
            cuda_only_values.append(cuda_row_values[cuda_pos[0]])

        for idx in torch_set - cuda_set:
            torch_pos = (torch_row_indices == idx).nonzero(as_tuple=True)[0]
            torch_only_values.append(torch_row_values[torch_pos[0]])

        if len(cuda_only_values) != len(torch_only_values):
            return False
        if not torch.allclose(
            torch.tensor(cuda_only_values),
            torch.tensor(torch_only_values),
            rtol=tolerance,
            atol=tolerance,
        ):
            return False

    if stable:
        for row, row_end in enumerate(row_ends.tolist()):
            valid_count = min(top_k, row_end)
            if valid_count > 1 and not bool(
                torch.all(
                    cuda_indices[row, 1:valid_count]
                    >= cuda_indices[row, : valid_count - 1]
                )
            ):
                return False

    if values is not None:
        valid = cuda_indices >= 0
        gathered = torch.gather(
            logits,
            1,
            cuda_indices.clamp_min(0).to(torch.int64),
        )
        if not torch.equal(values[valid], gathered[valid]):
            return False
        if not bool(torch.all(torch.isneginf(values[~valid]))):
            return False

    return True


@perftest()
def run_top_k_per_row_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    num_rows: int,
    stride_row: int,
    stride_col: int,
    k: int = 2048,
    flydsl: bool = False,
    stable: bool = False,
) -> None:
    """
    Run the top_k_per_row kernel. `flydsl=True` bypasses dispatch and calls the
    one-block radix kernel directly.
    """
    if flydsl:
        return aiter.flydsl_radix_topk_one_block_prefill(
            logits,
            row_starts,
            row_ends,
            indices,
            values,
            num_rows,
            stride_row,
            stride_col,
            k,
            stable,
        )
    return aiter.top_k_per_row_prefill(
        logits,
        row_starts,
        row_ends,
        indices,
        values,
        num_rows,
        stride_row,
        stride_col,
        k=k,
        stable=stable,
    )


@perftest()
def run_top_k_per_row_prefill_sampled(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor,
    num_rows: int,
    stride_row: int,
    stride_col: int,
    k: int = 2048,
) -> None:
    """Run the sampled kernels through the same timing path.

    Same arguments as run_top_k_per_row_prefill so the two are measured under
    one decorator rather than two, which is the only way the numbers are
    comparable: @perftest() sizes its argument rotation from the input, so a
    separately written loop would not defeat L2 the same way.
    """
    return aiter.top_k_per_row_prefill_sampled(
        logits,
        row_starts,
        row_ends,
        indices,
        values,
        num_rows,
        stride_row,
        stride_col,
        k=k,
    )


@perftest()
def run_top_k_per_row_decode(
    logits: torch.Tensor,
    next_n: int,
    seqLens: torch.Tensor,
    indices: torch.Tensor,
    numRows: int,
    stride0: int,
    stride1: int,
    fast: bool,
    k: int = 2048,
    flydsl: bool = False,
    stable: bool = False,
    values: torch.Tensor | None = None,
    max_row_len: int | None = None,
    row_starts: torch.Tensor | None = None,
    plane_width: int | None = None,
) -> None:
    """
    Run the top_k_per_row kernel.

    Note: the `_fast` ASM-kernel variant has `kTopK=2048` baked into its
    precompiled `.co`; it ignores any caller-supplied `k`. The dispatch
    here only allows `_fast` when k == 2048.
    """
    if flydsl:
        assert not fast, "fast and flydsl cannot both be enabled"
        return aiter.flydsl_top_k_per_row_decode(
            logits,
            next_n,
            seqLens,
            indices,
            numRows,
            stride0,
            stride1,
            k,
            stable,
            values,
            max_row_len=max_row_len,
        )
    elif fast:
        assert k == 2048, "top_k_per_row_decode_fast only supports k=2048"
        assert not stable and values is None
        return aiter.top_k_per_row_decode_fast(
            logits,
            next_n,
            seqLens,
            indices,
            numRows,
            stride0,
            stride1,
        )
    else:
        return aiter.top_k_per_row_decode(
            logits,
            next_n,
            seqLens,
            indices,
            numRows,
            stride0,
            stride1,
            k=k,
            stable=stable,
            values=values,
            max_row_len=max_row_len,
            row_starts=row_starts,
            plane_width=plane_width,
        )


@benchmark()
def test_top_k_per_row_prefill(
    num_rows: int,
    num_prefix: int,
    top_k: int,
    data_generation: str = "random",
    flydsl: bool = False,
    stable: bool = False,
    backend: str = "aiter",
    write_values: bool = False,
) -> dict:
    """
    Test topk_per_row_prefill.

    `backend` picks which selector runs: "aiter" for top_k_per_row_prefill,
    "sampled" for top_k_per_row_prefill_sampled. Both go through the same data,
    the same torch.topk reference and the same @perftest timing, so the `us`
    column is comparable across the two rows of the summary table.

    `write_values` also requests the selected scores. They are checked by
    gathering the logits at the indices the SAME call returned, so a score that
    is self-consistently wrong cannot pass.
    """
    ret = {}
    torch.set_default_device("cuda:0")

    # Create test data
    row_starts, row_ends = create_row_boundaries(num_rows, num_prefix)
    logits = create_random_logits(
        row_starts,
        row_ends,
        torch.float32,
        42,
        data_generation,
        physical_width=max(int(max(row_ends)), top_k) if flydsl else None,
    )

    # Create output tensors
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    values = (
        torch.empty((num_rows, top_k), dtype=torch.float32, device="cuda")
        if write_values
        else None
    )

    # The sampled kernels honour rowEnds per row and emit indices only, so record
    # the shortest row: it is what exercises the per-row extent and the -1
    # padding, and it is the column to look at when a result disagrees.
    min_row_len = int((row_ends - row_starts).min())
    ret["backend"] = backend
    ret["min_row_len"] = min_row_len
    ret["write_values"] = write_values
    if backend == "sampled":
        if not aiter.topk_sampled_supports(num_rows, logits.stride(0), top_k):
            ret["context_len"] = logits.shape[1]
            ret["all_close"] = None
            ret["us"] = float("nan")
            ret["note"] = "unsupported geometry"
            return ret
        _, us = run_top_k_per_row_prefill_sampled(
            logits,
            row_starts,
            row_ends,
            indices,
            values,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            k=top_k,
        )
        ret["note"] = "" if min_row_len >= top_k else "ragged rows"
    else:
        _, us = run_top_k_per_row_prefill(
            logits,
            row_starts,
            row_ends,
            indices,
            values,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            k=top_k,
            flydsl=flydsl,
            stable=stable,
        )
        ret["note"] = ""

    # Run reference implementation
    torch_indices = logits.topk(min(top_k, max(row_ends)), dim=-1)[1]
    mask_lo = torch_indices >= 0
    mask_hi = (torch_indices - (row_ends - row_starts)[:, None]) < 0
    mask = mask_lo & mask_hi
    torch_indices = torch_indices.masked_fill(~mask, -1)

    # Compare results
    all_close = compare_topk_results(
        logits,
        indices,
        torch_indices,
        row_starts,
        row_ends,
        top_k,
        stable=stable,
        values=values,
    )

    # measure performance
    ret["context_len"] = logits.shape[1]
    ret["all_close"] = all_close
    ret["us"] = us
    return ret


@benchmark()
def test_top_k_per_row_decode(
    batch_size: int,
    context_len: int,
    top_k: int,
    next_n: int,
    data_generation: str = "random",
    fast: bool = False,
    flydsl: bool = False,
    stable: bool = False,
    write_values: bool = False,
    ragged: bool = False,
) -> dict:
    """
    Test top_k_per_row_decode with seq_lens tensor.

    ragged gives the requests different lengths in one buffer, so a launch
    mixes rows that one CTA finishes with rows split across CTAs.
    """
    torch.set_default_device("cuda:0")
    ret = {}
    # Create test data
    num_rows = batch_size * next_n
    if ragged:
        lengths = [context_len, context_len // 8, context_len // 64, context_len // 2]
        seq_lens = torch.tensor(
            [max(next_n, lengths[i % len(lengths)]) for i in range(batch_size)],
            dtype=torch.int32,
            device="cuda",
        )
    else:
        seq_lens = torch.empty(batch_size, dtype=torch.int32, device="cuda").fill_(
            context_len
        )
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    row_indices = torch.arange(num_rows, device="cuda") // next_n
    next_n_offset = torch.arange(num_rows, device="cuda") % next_n
    row_ends = seq_lens[row_indices] - next_n + next_n_offset + 1
    logits = create_random_logits(
        row_starts,
        row_ends,
        torch.float32,
        42,
        data_generation,
        physical_width=max(context_len, top_k) if flydsl else None,
    )

    # Create output tensors
    indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
    values = (
        torch.empty((num_rows, top_k), dtype=torch.float32, device="cuda")
        if write_values
        else None
    )

    # Run the kernel
    _, us = run_top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        num_rows,
        logits.stride(0),
        logits.stride(1),
        fast,
        k=top_k,
        flydsl=flydsl,
        stable=stable,
        values=values,
    )

    torch.cuda.synchronize()

    # Run reference implementation
    torch_indices = logits.topk(min(top_k, max(row_ends)), dim=-1)[1]
    mask_lo = torch_indices >= 0
    mask_hi = (torch_indices - (row_ends - row_starts)[:, None]) < 0
    mask = mask_lo & mask_hi
    torch_indices = torch_indices.masked_fill(~mask, -1)

    # Compare results
    all_close = compare_topk_results(
        logits,
        indices,
        torch_indices,
        row_starts,
        row_ends,
        top_k,
        stable=stable,
        values=values,
    )

    # measure performance
    ret["width"] = logits.shape[1]
    ret["all_close"] = all_close
    ret["us"] = us
    ret["fast"] = fast
    return ret


def create_planted_logits(seq_lens: torch.Tensor, width: int, top_k: int):
    """Distinct logits whose top k sit at known positions inside each row's live
    length, with padding that outranks all of them, so a read past a row's end
    selects padding."""
    rows = seq_lens.shape[0]
    logits = -torch.arange(width, dtype=torch.float32, device="cuda").repeat(rows, 1)
    for r, n in enumerate(seq_lens.tolist()):
        stride = n // top_k
        pos = torch.arange(top_k, device="cuda") * stride + r % stride
        logits[r, pos] = 1000.0 + torch.arange(top_k, device="cuda")
        logits[r, n:] = 1e4
    return logits


def pack_rows(logits: torch.Tensor, row_ends: torch.Tensor, flat=None):
    """Each row's live part laid end to end in `flat`, between gaps of padding
    that outranks every planted key and whose random lengths put most starts off
    a 16-byte boundary. Returns the buffer and the int32 starts."""
    lens = row_ends.tolist()
    starts, pos = [], 0
    for n, gap in zip(lens, torch.randint(1, 68, (len(lens),)).tolist()):
        starts.append(pos + gap)
        pos += gap + n
    if flat is None:
        flat = torch.empty(pos + 67, device="cuda")
    assert flat.numel() >= pos + 67, "packed buffer too small"
    flat.fill_(1e4)
    for r, (s, n) in enumerate(zip(starts, lens)):
        flat[s : s + n] = logits[r, :n]
    return flat, torch.tensor(starts, dtype=torch.int32, device="cuda")


@benchmark()
def test_top_k_per_row_decode_bounded(
    batch_size: int,
    context_len: int,
    top_k: int,
    stable: bool = False,
    next_n: int = 1,
    packed: bool = False,
) -> dict:
    """Decode rows of ragged length in a buffer 4x the bound, the longest row on
    the bound, called with `max_row_len` as a serving stack would. With
    `next_n > 1` each sequence owns `next_n` rows, slot `s` ending at
    `seq_len - next_n + s + 1`. `packed` hands the same rows over as a flat
    buffer with `row_starts`, the plane's width as `plane_width`."""
    seq_lens = torch.randint(
        top_k + next_n - 1,
        context_len + 1,
        (batch_size,),
        dtype=torch.int32,
        device="cuda",
    )
    seq_lens[0] = context_len
    rows = batch_size * next_n
    slot = torch.arange(rows, dtype=torch.int32, device="cuda") % next_n
    row_ends = seq_lens.repeat_interleave(next_n) - next_n + slot + 1
    logits = create_planted_logits(row_ends, 4 * context_len, top_k)
    indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    args = (logits, next_n, seq_lens, indices, rows, *logits.stride())
    call_args, gate_args = args, args
    gate_kw = {"max_row_len": context_len}
    call_kw = {"k": top_k, "stable": stable, "max_row_len": context_len}
    if packed:
        flat, starts = pack_rows(logits, row_ends)
        view = flat.as_strided((rows, flat.numel()), (0, 1))
        call_args = (flat, next_n, seq_lens, indices, rows, 0, 1)
        gate_args = (view, *call_args[1:])
        gate_kw["width"] = logits.shape[1]
        call_kw.update(row_starts=starts, plane_width=logits.shape[1])

    _, us = run_top_k_per_row_decode(*call_args, False, **call_kw)
    torch.cuda.synchronize()

    # The reference sees each row's live part only.
    row_starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    live = torch.arange(logits.shape[1], device="cuda")[None, :] < row_ends[:, None]
    masked = torch.where(live, logits, float("-inf"))
    torch_indices = masked.topk(top_k, dim=-1)[1]

    return {
        "backend": topk.decode_backend_for_call(*gate_args, top_k, stable, **gate_kw),
        "all_close": compare_topk_results(
            masked, indices, torch_indices, row_starts, row_ends, top_k, stable=stable
        ),
        "us": us,
    }


@benchmark()
def test_top_k_per_row_decode_bounded_graph(
    batch_size: int,
    context_len: int,
    top_k: int,
    stable: bool = False,
    replays: int = 3,
    packed: bool = False,
) -> dict:
    """The bounded decode captured once in a CUDAGraph, then replayed on logits and
    `seq_lens` rewritten in place, as a serving stack replays its decode step.
    `packed` also rewrites `row_starts` and the flat buffer, sized at capture."""
    width = 4 * context_len
    seq_lens = torch.full((batch_size,), context_len, dtype=torch.int32, device="cuda")
    logits = create_planted_logits(seq_lens, width, top_k)
    indices = torch.empty((batch_size, top_k), dtype=torch.int32, device="cuda")
    args = (logits, 1, seq_lens, indices, batch_size, *logits.stride())
    gate_args, gate_kw, call_args, call_kw = args, {}, args, {}
    if packed:
        flat = torch.empty(batch_size * (context_len + 67) + 67, device="cuda")
        _, starts = pack_rows(logits, seq_lens, flat)
        view = flat.as_strided((batch_size, flat.numel()), (0, 1))
        call_args = (flat, 1, seq_lens, indices, batch_size, 0, 1)
        gate_args = (view, *call_args[1:])
        gate_kw = {"width": width}
        call_kw = {"row_starts": starts, "plane_width": width}

    def decode():
        aiter.top_k_per_row_decode(
            *call_args, k=top_k, stable=stable, max_row_len=context_len, **call_kw
        )

    # Warm up outside the capture so the build is not in the captured time.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        decode()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        decode()

    row_starts = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
    all_close = True
    for _ in range(replays):
        fresh = torch.randint(
            top_k, context_len + 1, (batch_size,), dtype=torch.int32, device="cuda"
        )
        seq_lens.copy_(fresh)
        logits.copy_(create_planted_logits(fresh, width, top_k))
        if packed:
            starts.copy_(pack_rows(logits, fresh, flat)[1])
        indices.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
        masked = torch.where(live, logits, float("-inf"))
        torch_indices = masked.topk(top_k, dim=-1)[1]
        all_close &= compare_topk_results(
            masked, indices, torch_indices, row_starts, seq_lens, top_k, stable=stable
        )

    return {
        "backend": topk.decode_backend_for_call(
            *gate_args, top_k, stable, max_row_len=context_len, **gate_kw
        ),
        "replays": replays,
        "all_close": all_close,
    }


def short_tier_exit_pass(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Per row, the radix pass whose boundary bucket holds exactly the count still
    needed: 1 or 2, or 3 when only the last pass settles the row."""
    bits = logits.view(torch.int32).long() & 0xFFFFFFFF
    key = torch.where(bits >= 1 << 31, 0xFFFFFFFF - bits, bits | 1 << 31)
    kth = key.topk(top_k, dim=-1).values[:, -1:]
    exit_pass = torch.full((key.shape[0],), 3, device=key.device)
    for radix_pass, shift in ((2, 10), (1, 21)):
        exact = ((key >> shift) >= (kth >> shift)).sum(-1) == top_k
        exit_pass[exact] = radix_pass
    return exit_pass


@benchmark()
def test_top_k_per_row_decode_short_rows(
    batch_size: int, context_len: int, top_k: int, data: str
) -> dict:
    """Bounded decode whose rows all fit the single-workgroup short tier, on data
    that settles a row after the first radix pass (`planted`), mostly after the
    second (`random`), or only after the last (`ties`)."""
    short_max = adaptive_kernel.decode_adaptive_short_max(batch_size)
    seq_lens = torch.randint(
        top_k + 1,
        min(short_max, context_len) + 1,
        (batch_size,),
        dtype=torch.int32,
        device="cuda",
    )
    width = 4 * context_len
    if data == "planted":
        logits = create_planted_logits(seq_lens, width, top_k)
    else:
        shape = (batch_size, width)
        if data == "random":
            logits = torch.randn(shape, device="cuda")
        else:
            logits = torch.randint(0, 50, shape, device="cuda").float()
        live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
        logits = torch.where(live, logits, 1e4)
    indices = torch.empty((batch_size, top_k), dtype=torch.int32, device="cuda")
    args = (logits, 1, seq_lens, indices, batch_size, *logits.stride())

    _, us = run_top_k_per_row_decode(
        *args, False, k=top_k, stable=False, max_row_len=context_len
    )
    torch.cuda.synchronize()

    row_starts = torch.zeros(batch_size, dtype=torch.int32, device="cuda")
    live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
    masked = torch.where(live, logits, float("-inf"))
    torch_indices = masked.topk(top_k, dim=-1)[1]
    exits = short_tier_exit_pass(masked[:, : int(seq_lens.max())], top_k)

    return {
        "backend": topk.decode_backend_for_call(
            *args, top_k, False, max_row_len=context_len
        ),
        "data": data,
        "exit_passes": "".join(str(p) for p in sorted(set(exits.tolist()))),
        "all_close": compare_topk_results(
            masked, indices, torch_indices, row_starts, seq_lens, top_k
        ),
        "us": us,
    }


def adaptive_band_cells(card, next_n=1):
    """One bounded cell per band `card` ships, at the band's smallest corner, with
    each k group's members taken in turn across its bands. The batch counts
    sequences of `next_n` rows; a band too narrow for one sequence is skipped."""
    for stable, per_group in topk._ADAPTIVE_BANDS_BY_K_GROUP[card].items():
        for ks, bands in per_group.items():
            for i, (min_width, _, min_rows, max_rows) in enumerate(bands):
                batch = -(-min_rows // next_n)
                if batch * next_n <= max_rows:
                    yield batch, min_width, ks[i % len(ks)], stable


def adaptive_ragged_cells(card):
    """Per k group, a batch of 4 and of 16 rows at the bound of a band that takes
    it, so ragged rows sit at different starts in one launch; a batch no band
    of the group takes is skipped."""
    for stable, per_group in topk._ADAPTIVE_BANDS_BY_K_GROUP[card].items():
        for ks, bands in per_group.items():
            for i, batch in enumerate((4, 16)):
                band = next((b for b in bands if b[2] <= batch <= b[3]), None)
                if band is not None:
                    yield batch, band[0], ks[i % len(ks)], stable


def test_decode_bound_gate():
    """Host-side rules of the decode gate: the band matcher on a synthetic table,
    then every carried card's bands at their own corners; no kernel runs."""
    synthetic = ((1000, 2000, 2, 4), (4096, None, 1, 8))
    for width, rows, admitted in (
        (1000, 2, True),
        (2000, 4, True),
        (999, 2, False),
        (2001, 4, False),
        (1500, 1, False),
        (1500, 5, False),
        (4096, 8, True),
        (1 << 24, 1, True),
        (1 << 24, 9, False),
    ):
        assert topk._in_bands(synthetic, width, rows) == admitted, (width, rows)
    table = topk._ADAPTIVE_BANDS_BY_K_GROUP
    for (arch, cu), per_emit in table.items():
        unmeasured = next(c for c in range(1, 1024) if (arch, c) not in table)
        for stable, per_group in per_emit.items():
            for ks, bands in per_group.items():
                # Ascending and disjoint: a malformed band admits an unmeasured
                # shape rather than failing.
                seen_to = 0
                for min_w, max_w, min_r, max_r in bands:
                    assert seen_to < min_w <= max_w and 0 < min_r <= max_r, bands
                    seen_to = max_w
                corners = [
                    (w, r) for b in bands for w, r in ((b[0], b[2]), (b[1], b[3]))
                ]
                for k, (bound, rows) in itertools.product(ks, corners):
                    call = (stable, 4 * bound, rows, k, True)
                    cell = (arch, cu, *call)
                    bounded = topk._decode_backend(arch, cu, *call, bound)
                    assert bounded == topk.BACKEND_ADAPTIVE, cell
                    # A CU count the table does not carry never routes to the
                    # adaptive kernel, and `None` declines its bands and nothing else.
                    plain = topk._decode_backend(arch, unmeasured, *call, bound)
                    assert plain != topk.BACKEND_ADAPTIVE, cell
                    assert topk._decode_backend(arch, cu, *call, None) == plain, cell
    print(f"[decode_bound_gate] PASS: {len(table)} cards")


def test_decode_bound_rounds_up():
    """A bound between two measured widths is gated on the next one up and
    configured there, never past the buffer; below the narrowest it declines and
    past the widest the widest stands in. Then every carried band admits the
    off-grid bounds that round to it; no kernel runs."""
    widths = topk._ADAPTIVE_WIDTHS
    gate, config = topk.decode_adaptive_gate_width, topk.decode_adaptive_width
    top = widths[-1]
    for buffer, bound, gated, configured in (
        (top, widths[0] - 1, None, widths[0] - 1),
        (top, widths[0], widths[0], widths[0]),
        (top, widths[0] + 1, widths[1], widths[1]),
        (top, 98_304, 131_072, 131_072),
        (98_304, top, 131_072, 98_304),
        (2 * top, 1_310_720, top, top),
        (2 * top, 2 * top, top, top),
    ):
        assert gate(buffer, bound) == gated, (buffer, bound)
        assert config(buffer, bound) == configured, (buffer, bound)
    buffer = 4 * top
    for (arch, cu), per_emit in topk._ADAPTIVE_BANDS_BY_K_GROUP.items():
        for stable, per_group in per_emit.items():
            for ks, bands in per_group.items():
                for min_w, max_w, min_r, _ in bands:
                    # A band edge off the grid admits no rounded bound past it.
                    assert min_w in widths and max_w in widths, bands
                    below = max((w for w in widths if w < min_w), default=0)
                    for bound in (below + 1, (below + min_w) // 2, min_w):
                        cell = (arch, cu, stable, bound, min_r, ks[0])
                        key = gate(buffer, bound)
                        assert key == (min_w if bound >= widths[0] else None), cell
                        got = topk._decode_backend(
                            arch, cu, stable, buffer, min_r, ks[0], True, key
                        )
                        admitted = key is not None
                        assert (got == topk.BACKEND_ADAPTIVE) == admitted, cell
    print(f"[decode_bound_rounds_up] PASS: {len(widths)} widths")


def test_decode_mixed_node():
    """Decode runs when the node-wide `get_cu_num()` asserts, as beside an iGPU."""
    rows, width, top_k = 4, 65536, 2048
    torch.manual_seed(0)
    logits = torch.randn(rows, width, device="cuda")
    seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    want = stable_reference(logits, top_k)
    mixed = AssertionError("GPUs on this node differ in CU count")
    # Every importer of `get_cu_num` shares its cache, so clear it to reach the probe.
    chip_info.get_cu_num.cache_clear()
    # The adaptive kernel's scan is laid out for wave64; the other two run anywhere.
    backends = (None, topk.BACKEND_SINGLE)
    if wave_size_of(torch.cuda.current_device()) == 64:
        backends += (topk.BACKEND_ADAPTIVE,)
    with mock.patch.object(chip_info, "get_cu_num_custom_op", side_effect=mixed):
        for backend in backends:
            out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
            flydsl_decode_host._decode_with_backend(
                logits,
                1,
                seq_lens,
                out,
                rows,
                width,
                1,
                top_k,
                True,
                None,
                backend,
                width,
            )
            torch.cuda.synchronize()
            assert torch.equal(out.long(), want), backend
    print("[decode_mixed_node] PASS")


def test_decode_cu_num_lowers_never_raises():
    """`CU_NUM` may lower the decode CU count but not raise it past the card, so
    the gate never picks a larger card's bands nor sizes a grid for absent CUs."""
    cases = [
        # gfx, multi_processor_count, CU_NUM, expected
        ("gfx942:sramecc+:xnack-", 80, None, 80),
        ("gfx942:sramecc+:xnack-", 80, "64", 64),
        ("gfx942:sramecc+:xnack-", 80, "304", 80),
        # RDNA reports WGPs, two CUs each in the default WGP mode.
        ("gfx1100", 48, None, 96),
        ("gfx1100", 48, "304", 96),
    ]
    unset = ("CU_NUM", "GPU_ENABLE_WGP_MODE")
    for gfx, count, cu_num, expected in cases:
        props = mock.Mock(gcnArchName=gfx, multi_processor_count=count)
        env = {k: v for k, v in os.environ.items() if k not in unset}
        if cu_num is not None:
            env["CU_NUM"] = cu_num
        on_env = mock.patch.dict(os.environ, env, clear=True)
        on_card = mock.patch.object(
            torch.cuda, "get_device_properties", return_value=props
        )
        chip_info.get_cu_num_device.cache_clear()
        try:
            with on_env, on_card:
                got = chip_info.get_cu_num_device(0)
        finally:
            chip_info.get_cu_num_device.cache_clear()
        assert got == expected, (gfx, count, cu_num, got)
    print("[decode_cu_num_lowers_never_raises] PASS")


def test_decode_adaptive_two_gpus():
    """One shape on GPU 0, then GPU 1, then GPU 0 again: each GPU launches a build
    loaded on itself, not the one the first call loaded. Then each GPU's tensors
    with the other GPU current: the call runs on the tensors' GPU."""
    gpus = [d for d in range(torch.cuda.device_count()) if wave_size_of(d) == 64]
    if len(gpus) < 2:
        print("[decode_adaptive_two_gpus] SKIP: needs two wave64 GPUs")
        return
    rows, width, top_k = 4, 65536, 2048
    cases = [(d, d) for d in (gpus[0], gpus[1], gpus[0])]
    cases += [(gpus[1], gpus[0]), (gpus[0], gpus[1])]
    for dev, current in cases:
        with torch.cuda.device(current):
            torch.manual_seed(dev)
            logits = torch.randn(rows, width, device=f"cuda:{dev}")
            seq_lens = torch.full(
                (rows,), width, dtype=torch.int32, device=logits.device
            )
            out = torch.full((rows, top_k), -7, dtype=torch.int32, device=logits.device)
            flydsl_decode_host._decode_with_backend(
                logits,
                1,
                seq_lens,
                out,
                rows,
                width,
                1,
                top_k,
                True,
                None,
                topk.BACKEND_ADAPTIVE,
                width,
            )
            torch.cuda.synchronize(dev)
            assert torch.equal(
                out.long(), stable_reference(logits, top_k)
            ), f"tensors on GPU {dev}, GPU {current} current"
    print("[decode_adaptive_two_gpus] PASS")


def test_adaptive_short_rows_padded():
    """Rows of length 0, 5, k - 1 and k beside long rows, forced adaptive: each
    selects exactly its live part, stable and unstable, and every slot past it
    holds -1."""
    top_k, width = 2048, 65536
    lens = [width, 0, top_k - 1, 5, top_k, width // 2]
    rows = len(lens)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    torch.manual_seed(5)
    logits = torch.randn(rows, width, device="cuda")
    live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
    masked = torch.where(live, logits, float("-inf"))
    for stable in (False, True):
        out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            out,
            rows,
            *logits.stride(),
            top_k,
            stable,
            None,
            topk.BACKEND_ADAPTIVE,
            width,
        )
        torch.cuda.synchronize()
        for r, n in enumerate(lens):
            m = min(top_k, n)
            what = f"row of {n}, stable={stable}"
            assert (out[r, m:] == -1).all(), f"slot past the {what} not -1"
            if stable:
                want = stable_reference(masked[r : r + 1], m)[0]
                assert torch.equal(out[r, :m].long(), want), f"{what} mismatch"
        if not stable:
            assert compare_topk_results(
                masked,
                out,
                masked.topk(top_k, dim=-1)[1],
                torch.zeros_like(seq_lens),
                seq_lens,
                top_k,
            ), "short rows mismatch, stable=False"
    print(f"[adaptive_short_rows_padded] PASS: rows of {lens}, k {top_k}")


def test_adaptive_row_pitch_past_int32():
    """A row pitch of 2**31 elements, past int32, still reaches row 1: the adaptive
    kernel takes stride0 64-bit. Needs an 8 GiB buffer."""
    rows, width, top_k, pitch = 2, 8192, 512, 2**31
    if torch.cuda.mem_get_info()[0] < (pitch + width) * 4 + (1 << 30):
        print("[adaptive_row_pitch_past_int32] SKIP: needs 9 GiB free")
        return
    storage = torch.empty(pitch + width, device="cuda")
    logits = storage.as_strided((rows, width), (pitch, 1))
    torch.manual_seed(7)
    logits.copy_(torch.randn(rows, width, device="cuda"))
    seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
    flydsl_decode_host._decode_with_backend(
        logits,
        1,
        seq_lens,
        out,
        rows,
        *logits.stride(),
        top_k,
        False,
        None,
        topk.BACKEND_ADAPTIVE,
        width,
    )
    torch.cuda.synchronize()
    assert compare_topk_results(
        logits,
        out,
        logits.topk(top_k, dim=-1)[1],
        torch.zeros_like(seq_lens),
        seq_lens,
        top_k,
    ), f"row pitch {pitch} mismatch"
    del storage, logits
    print(f"[adaptive_row_pitch_past_int32] PASS: rows {rows}, pitch {pitch}")


def test_decode_row_starts_checked():
    """Packed `row_starts` the kernels cannot read -- on the CPU, strided, int64 or
    short -- raise before any launch, also when the caller passed `validated`."""
    rows, width, top_k = 4, 65536, 512
    seq_lens = torch.tensor([width, 3000, width // 2, 1000], dtype=torch.int32)
    seq_lens = seq_lens.cuda()
    flat, starts = pack_rows(torch.randn(rows, width, device="cuda"), seq_lens)
    view = flat.as_strided((rows, flat.numel()), (0, 1))
    out = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    bad = {
        "cpu": starts.cpu(),
        "strided": starts.repeat_interleave(2)[::2],
        "int64": starts.long(),
        "short": starts[:-1],
    }
    calls = {
        f"{backend}{' validated' if validated else ''}": functools.partial(
            flydsl_decode_host._decode_with_backend,
            view,
            1,
            seq_lens,
            out,
            rows,
            0,
            1,
            top_k,
            False,
            None,
            backend,
            width,
            plane_width=width,
            validated=validated,
        )
        for backend in (topk.BACKEND_ADAPTIVE, topk.BACKEND_SINGLE)
        for validated in (False, True)
    }
    calls["flydsl_top_k_per_row_decode"] = functools.partial(
        flydsl_decode_host.flydsl_top_k_per_row_decode,
        view, 1, seq_lens, out, rows, 0, 1, top_k, False, None, width,
        plane_width=width,
    )  # fmt: skip
    for name, call in calls.items():
        for what, row_starts in bad.items():
            try:
                call(row_starts=row_starts)
            except ValueError as e:
                assert "row_starts" in str(e), f"{name}, {what}: {e}"
            else:
                raise AssertionError(f"{name} accepted {what} row_starts")
    print(f"[decode_row_starts_checked] PASS: {', '.join(bad)} on {len(calls)} calls")


def test_decode_no_bound_skips_gate():
    """Without `max_row_len`, or with one below 1, the FlyDSL entry runs the
    single-launch kernel without asking the gate; with one it asks."""
    rows, width, top_k = 4, 65536, 2048
    torch.manual_seed(0)
    logits = torch.randn(rows, width, device="cuda")
    seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    want = stable_reference(logits, top_k)
    host = flydsl_decode_host
    with mock.patch.object(
        host, "decode_backend_for_shape", wraps=host.decode_backend_for_shape
    ) as gate:
        for bound, asked in ((None, 0), (0, 0), (width, 1)):
            out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
            host.flydsl_top_k_per_row_decode(
                logits, 1, seq_lens, out, rows, width, 1, top_k, True,
                max_row_len=bound,
            )  # fmt: skip
            torch.cuda.synchronize()
            assert gate.call_count == asked, f"bound {bound}: {gate.call_count} asks"
            assert torch.equal(out.long(), want), f"bound {bound}: mismatch"
            gate.reset_mock()
    print("[decode_no_bound_skips_gate] PASS")


def test_decode_bound_below_one():
    """A `max_row_len` below 1 is no bound: calls that can never route adaptive
    (`values`, a k no band carries, `topk_select`) return what `None` returns,
    and a batch of empty rows, which 0 truly bounds, pads every slot."""
    rows, width = 4, 65536
    torch.manual_seed(0)
    logits = torch.randn(rows, width, device="cuda")
    full = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    empty = torch.zeros(rows, dtype=torch.int32, device="cuda")

    def decode(seq_lens, k, with_values, bound):
        indices = torch.full((rows, k), -7, dtype=torch.int32, device="cuda")
        values = torch.full((rows, k), -7.0, device="cuda") if with_values else None
        topk.top_k_per_row_decode(
            logits, 1, seq_lens, indices, rows, width, 1, k, True, values,
            max_row_len=bound,
        )  # fmt: skip
        return indices, values

    calls = {
        "values": lambda b: decode(full, 2048, True, b),
        "k=7": lambda b: decode(full, 7, False, b),
        "empty rows": lambda b: decode(empty, 2048, False, b),
        "topk_select": lambda b: topk_select(
            logits, 2048, end=full, tie="low", max_row_len=b
        ),
    }
    for name, call in calls.items():
        want = call(None)
        for bound in (0, -1):
            got = call(bound)
            torch.cuda.synchronize()
            for w, g in zip(want, got):
                assert (w is None) == (g is None), f"{name} bound {bound}"
                if w is not None:
                    assert torch.equal(w, g), f"{name} bound {bound}: mismatch"
    indices, _ = decode(empty, 2048, False, 0)
    torch.cuda.synchronize()
    assert (indices == -1).all(), "empty rows at bound 0 left a slot unpadded"
    print(f"[decode_bound_below_one] PASS: {', '.join(calls)} at bounds 0, -1")


def test_decode_bound_entry_points(card):
    """`topk_select`, `top_k_per_row_decode` on strided and packed rows, and the
    public FlyDSL wrapper each carry `max_row_len` to the adaptive kernel. A dropped bound still returns correct indices, so the launch
    itself is checked, not only the result."""
    dev = torch.cuda.current_device()
    wave = wave_size_of(dev)
    rows, context_len, top_k, _ = next(
        (m, n, k, s)
        for m, n, k, s in adaptive_band_cells(card)
        if s
        and topk_select_backend_for(
            m, 4 * n, 4 * n, k, wave, True, "low", False, True, dev, True
        )
        == "decode"
    )
    width = 4 * context_len
    seq_lens = torch.randint(
        top_k, context_len + 1, (rows,), dtype=torch.int32, device="cuda"
    )
    seq_lens[0] = context_len
    logits = create_planted_logits(seq_lens, width, top_k)
    live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
    masked = torch.where(live, logits, float("-inf"))
    torch_indices = masked.topk(top_k, dim=-1)[1]
    row_starts = torch.zeros(rows, dtype=torch.int32, device="cuda")

    def flydsl_wrapper():
        indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
        aiter.flydsl_top_k_per_row_decode(
            logits,
            1,
            seq_lens,
            indices,
            rows,
            *logits.stride(),
            top_k,
            True,
            max_row_len=context_len,
        )
        return indices

    def public_decode(packed):
        indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
        args, kw = (logits, 1, seq_lens, indices, rows, *logits.stride()), {}
        if packed:
            flat, starts = pack_rows(logits, seq_lens)
            args = (flat, 1, seq_lens, indices, rows, 0, 1)
            kw = {"row_starts": starts, "plane_width": width}
        aiter.top_k_per_row_decode(
            *args, k=top_k, stable=True, max_row_len=context_len, **kw
        )
        return indices

    entry_points = {
        "topk_select": lambda: topk_select(
            logits, top_k, end=seq_lens, tie="low", max_row_len=context_len
        )[1],
        "top_k_per_row_decode": lambda: public_decode(False),
        "top_k_per_row_decode packed": lambda: public_decode(True),
        "flydsl_top_k_per_row_decode": flydsl_wrapper,
    }
    for name, call in entry_points.items():
        with mock.patch.object(
            flydsl_decode_host,
            "_run_adaptive",
            wraps=flydsl_decode_host._run_adaptive,
        ) as run_adaptive:
            indices = call()
        torch.cuda.synchronize()
        launches = [c.kwargs["cfg_width"] for c in run_adaptive.call_args_list]
        assert launches == [
            context_len
        ], f"{name} launched the adaptive kernel as {launches}, not [{context_len}]"
        assert compare_topk_results(
            masked, indices, torch_indices, row_starts, seq_lens, top_k, stable=True
        ), f"{name} mismatch at rows={rows} width={width} bound={context_len}"
    print(
        f"[decode_bound_entry_points] PASS: {', '.join(entry_points)} at "
        f"rows={rows} width={width} bound={context_len} k={top_k}"
    )


def test_adaptive_control_stays_zero(card):
    """Every launch leaves the control buffer all zero, eager and under replay, with
    nothing on the host clearing it. Cells cover the multi-part tiers with and without
    the candidate buffer and the certificate, and a one-workgroup grid; short rows
    share each launch with long ones."""
    top_k = 2048
    device = torch.device("cuda", torch.cuda.current_device())

    def cfg(rows, width, stable):
        return adaptive_kernel.decode_adaptive_config(
            rows, width, top_k, ordered=stable, cu_count=card[1]
        )

    picks = {
        "compact": lambda c: c.compact and c.parts > 1,
        "certified": lambda c: not c.compact
        and c.parts > 1
        and c.kw.get("histogram_certificate", False),
        "uncertified": lambda c: not c.compact
        and c.parts > 1
        and not c.kw.get("histogram_certificate", False),
        "one workgroup": lambda c: c.grid == 1,
    }
    candidates = [
        (m, n) for m in (4, 8, 32, 64, 256) for n in (49152, 65536, 131072, 262144)
    ]

    def case(rows, width, seed):
        torch.manual_seed(seed)
        seq_lens = torch.randint(
            top_k + 1, width + 1, (rows,), dtype=torch.int32, device="cuda"
        )
        seq_lens[0] = width
        if rows >= 3:
            seq_lens[1] = adaptive_kernel.decode_adaptive_short_max(rows)
            seq_lens[2] = top_k
        logits = torch.randint(0, 50, (rows, width), device="cuda").float()
        return logits, seq_lens

    def decode(logits, seq_lens, out, stable):
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            out,
            *(logits.shape[0], *logits.stride()),
            top_k,
            stable,
            None,
            topk.BACKEND_ADAPTIVE,
            logits.shape[1],
        )

    def check(logits, seq_lens, out, stable, control, what):
        torch.cuda.synchronize()
        rows, width = logits.shape
        live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
        masked = torch.where(live, logits, float("-inf"))
        if stable:
            ok = torch.equal(out.long(), stable_reference(masked, top_k))
        else:
            ok = compare_topk_results(
                masked,
                out,
                masked.topk(top_k, dim=-1)[1],
                torch.zeros(rows, dtype=torch.int32, device="cuda"),
                seq_lens,
                top_k,
            )
        assert ok, f"{what}: wrong indices"
        assert not control.any(), f"{what}: control left dirty"

    def eager_control():
        key = (device, torch.cuda.current_stream().cuda_stream)
        return flydsl_decode_host._adaptive_control[key]

    seen = []
    for stable in (False, True):
        for name, pick in picks.items():
            cell = next(
                ((m, n) for m, n in candidates if pick(cfg(m, n, stable))), None
            )
            if cell is None:
                assert name == "one workgroup", f"no {name} cell, stable={stable}"
                continue
            seen.append((name, stable, *cell))
            for seed in (1, 2):
                logits, seq_lens = case(*cell, seed)
                out = torch.full((cell[0], top_k), -7, dtype=torch.int32, device="cuda")
                decode(logits, seq_lens, out, stable)
                what = f"{name} stable={stable} cell={cell} seed={seed}"
                check(logits, seq_lens, out, stable, eager_control(), what)

    # Replay: the graph owns its buffer, even on a stream warmed up eagerly.
    rows, width = next(
        (m, n) for m, n in candidates if picks["compact"](cfg(m, n, True))
    )
    logits, seq_lens = case(rows, width, 3)
    out = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(logits, seq_lens, out, True)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        decode(logits, seq_lens, out, True)
        decode(logits, seq_lens, out, True)
    (graph_control,) = [
        buf
        for key, buf in flydsl_decode_host._captured_adaptive_control.items()
        if key[:2] == (device, stream.cuda_stream)
    ]
    for seed in (4, 5):
        fresh_logits, fresh_lens = case(rows, width, seed)
        logits.copy_(fresh_logits)
        seq_lens.copy_(fresh_lens)
        out.fill_(-7)
        graph.replay()
        check(logits, seq_lens, out, True, graph_control, f"replay seed={seed}")
    print(
        f"[adaptive_control_stays_zero] PASS: {seen}, replay rows={rows} width={width}"
    )


def test_adaptive_control_per_capture(card):
    """Each capture owns its control buffer, zeroed once per replay rather than per
    call, whether or not its stream ran eagerly. It is zero for every replay order
    and whatever the pool left in it, and eager launches on the stream use another."""
    top_k, width, calls = 2048, 262144, 3
    device = torch.device("cuda", torch.cuda.current_device())
    multi = [
        m
        for m in (2, 4, 8, 16)
        if adaptive_kernel.decode_adaptive_config(
            m, width, top_k, ordered=True, cu_count=card[1]
        ).parts
        > 1
    ]
    assert len(multi) >= 2, f"no two multi-part row counts at width {width}"
    rows, grown = multi[0], multi[-1]
    hip = load_hip()
    hip.hipGraphGetNodes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]

    def nodes(graph):
        n = ctypes.c_size_t()
        assert hip.hipGraphGetNodes(graph.raw_cuda_graph(), None, ctypes.byref(n)) == 0
        return n.value

    def inputs(m, seed):
        torch.manual_seed(seed)
        logits = torch.randint(0, 50, (m, width), device="cuda").float()
        seq_lens = torch.full((m,), width, dtype=torch.int32, device="cuda")
        out = torch.full((m, top_k), -7, dtype=torch.int32, device="cuda")
        return logits, seq_lens, out

    def decode(logits, seq_lens, out):
        m = logits.shape[0]
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            out,
            m,
            width,
            1,
            top_k,
            True,
            None,
            topk.BACKEND_ADAPTIVE,
            width,
        )

    def check(case, what):
        torch.cuda.synchronize()
        logits, _, out = case
        assert torch.equal(out.long(), stable_reference(logits, top_k)), what

    def capture(stream, cases):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, stream=stream):
            for case in cases:
                decode(*case)
        graph.instantiate()
        return graph

    def replay(graph, stream, cases, seed, what):
        for i, case in enumerate(cases):
            case[0].copy_(inputs(case[0].shape[0], seed + i)[0])
            case[2].fill_(-7)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.replay()
        for case in cases:
            check(case, what)

    def captured(stream):
        (buf,) = [
            buf
            for key, buf in flydsl_decode_host._captured_adaptive_control.items()
            if key[:2] == (device, stream.cuda_stream)
        ]
        return buf

    def poison(buf):
        # The graph's zeroing node must run on every replay; make the pool's leftovers
        # garbage rather than trust them to be zero.
        buf.fill_(0x01010101)
        torch.cuda.synchronize()

    flydsl_decode_host.clear_topk_per_row_decode_workspace_cache()

    warm = torch.cuda.Stream()
    warm_cases = [inputs(rows, 10 + i) for i in range(calls)]
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        decode(*warm_cases[0])
    check(warm_cases[0], "eager warm-up")
    eager_w = flydsl_decode_host._adaptive_control[(device, warm.cuda_stream)]
    graph_w = capture(warm, warm_cases)
    assert captured(warm).data_ptr() != eager_w.data_ptr(), "capture took eager buffer"
    assert (
        device,
        warm.cuda_stream,
    ) not in flydsl_decode_host._adaptive_control, "capture kept the warm-up buffer"
    del eager_w
    baseline = nodes(graph_w)

    # Two graphs on one stream, the later one replayed first.
    cold = torch.cuda.Stream()
    a_cases = [inputs(rows, 20 + i) for i in range(calls)]
    b_cases = [inputs(rows, 30 + i) for i in range(calls)]
    graph_a = capture(cold, a_cases)
    buf_a = captured(cold)
    graph_b = capture(cold, b_cases)
    buf_b = captured(cold)
    assert buf_a.data_ptr() != buf_b.data_ptr(), "two captures share a buffer"
    assert nodes(graph_a) == baseline, (nodes(graph_a), baseline)
    assert nodes(graph_b) == baseline, (nodes(graph_b), baseline)
    poison(buf_a)
    poison(buf_b)
    replay(graph_b, cold, b_cases, 40, "graph B replayed before graph A")
    replay(graph_a, cold, a_cases, 50, "graph A after graph B")
    assert not buf_a.any() and not buf_b.any(), "control left dirty after replay"

    # An eager launch on the capture stream between replays.
    eager = inputs(rows, 70)
    cold.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cold):
        decode(*eager)
    check(eager, "eager launch on the capture stream")
    replay(graph_a, cold, a_cases, 80, "graph A after the eager launch")

    # Growing inside a capture zeroes the new buffer once more.
    grow = torch.cuda.Stream()
    g_cases = [inputs(rows, 90), inputs(grown, 91), inputs(grown, 92)]
    graph_g = capture(grow, g_cases)
    assert nodes(graph_g) == baseline + 1, (nodes(graph_g), baseline)
    replay(graph_g, grow, g_cases, 100, "graph grown inside the capture")
    assert not captured(grow).any(), "grown control left dirty after replay"
    print(
        f"[adaptive_control_per_capture] PASS: rows {rows} and {grown}, "
        f"width {width}, {calls} calls per graph, {baseline} nodes per graph"
    )


def test_adaptive_control_concurrent_replays(card, stable):
    """Graphs replayed at once, and a replay beside eager launches on its capture
    stream, never share control slots: every row stays exact. With one buffer per
    stream these returned wrong rows, and the uncapped waits never finished."""
    top_k, width, calls, rounds = 2048, 1 << 20, 4, 50
    device = torch.device("cuda", torch.cuda.current_device())

    def inputs(m, seed):
        torch.manual_seed(seed)
        logits = torch.randn(m, width, device="cuda")
        seq_lens = torch.full((m,), width, dtype=torch.int32, device="cuda")
        out = torch.full((m, top_k), -7, dtype=torch.int32, device="cuda")
        return logits, seq_lens, out

    def decode(logits, seq_lens, out):
        m = logits.shape[0]
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            out,
            m,
            width,
            1,
            top_k,
            stable,
            None,
            topk.BACKEND_ADAPTIVE,
            width,
        )

    def check(cases, what):
        torch.cuda.synchronize()
        for logits, seq_lens, out in cases:
            if stable:
                assert torch.equal(out.long(), stable_reference(logits, top_k)), what
                continue
            assert compare_topk_results(
                logits,
                out.long(),
                logits.topk(top_k, dim=-1)[1],
                torch.zeros_like(seq_lens),
                seq_lens,
                top_k,
            ), what

    def capture(stream, cases):
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.graph(graph, stream=stream):
            for case in cases:
                decode(*case)
        return graph

    for m in (8, 4):
        warm = inputs(m, m)
        decode(*warm)
        check([warm], f"eager warm-up, {m} rows")

    home, s1, s2 = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    a_cases = [inputs(8, 10 + i) for i in range(calls)]
    b_cases = [inputs(4, 20 + i) for i in range(calls)]
    c_cases = [inputs(8, 30 + i) for i in range(calls)]

    # Two graphs captured on one stream, replayed at once on two others.
    for what, first, second in (
        ("8 and 4 rows", a_cases, b_cases),
        ("same shape", a_cases, c_cases),
    ):
        graph_1, graph_2 = capture(home, first), capture(home, second)
        for stream in (s1, s2):
            stream.wait_stream(torch.cuda.current_stream())
        for _ in range(rounds):
            with torch.cuda.stream(s1):
                graph_1.replay()
            with torch.cuda.stream(s2):
                graph_2.replay()
        check(first + second, f"concurrent replays, {what}")

    # A replay beside eager launches on the stream it was captured on.
    graph_a = capture(home, a_cases)
    eager = inputs(8, 40)
    s1.wait_stream(torch.cuda.current_stream())
    home.wait_stream(torch.cuda.current_stream())
    for _ in range(rounds):
        with torch.cuda.stream(s1):
            graph_a.replay()
        with torch.cuda.stream(home):
            decode(*eager)
    check(a_cases + [eager], "replay beside eager launches on its capture stream")
    control = flydsl_decode_host._adaptive_control[(device, home.cuda_stream)]
    assert not control.any(), "eager control left dirty"
    print(
        f"[adaptive_control_concurrent_replays] PASS: stable {stable}, width {width}, "
        f"k {top_k}, {calls} calls per graph, {rounds} rounds per case"
    )


def test_adaptive_forced_takeover(card):
    """Parts past a narrowed grid never start, so the running workgroups must take
    them over: every row stays exact, ordered or not, down to one workgroup."""
    device = torch.cuda.current_device()
    cells = (
        (1, 1 << 16, 2048, True),
        (1, 1 << 20, 2048, True),
        (1, 1 << 16, 2048, False),
        (4, 1 << 20, 2048, False),
    )
    n = 0
    for rows, width, top_k, stable in cells:
        launcher, scratch_slots, launch = flydsl_decode_host._adaptive_plan(
            rows, width, top_k, stable, card[1], False, device
        )
        grid, parts = launch[:2]
        assert parts > 2 and grid >= parts, (rows, width, top_k, stable, launch)
        torch.manual_seed(rows + width)
        logits = torch.randn(rows, width, device="cuda")
        seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        for narrow in (parts - 1, parts // 2, 1):
            # Parts that never start leave their row's control set, so each launch
            # takes buffers of its own rather than the stream's.
            control = torch.zeros(
                adaptive_kernel.decode_control_slots(rows),
                dtype=torch.int32,
                device="cuda",
            )
            scratch = (
                torch.zeros(scratch_slots, dtype=torch.int32, device="cuda")
                if scratch_slots
                else control
            )
            out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
            _run_compiled(
                launcher, logits, 1, seq_lens, seq_lens, out, control, scratch,
                rows, width, width, 1, narrow, *launch[1:],
                torch.cuda.current_stream(),
            )  # fmt: skip
            torch.cuda.synchronize()
            what = f"{rows} x {width}, k {top_k}, stable {stable}, grid {narrow}"
            if stable:
                assert torch.equal(out.long(), stable_reference(logits, top_k)), what
            else:
                assert compare_topk_results(
                    logits,
                    out.long(),
                    logits.topk(top_k, dim=-1)[1],
                    torch.zeros_like(seq_lens),
                    seq_lens,
                    top_k,
                ), what
            n += 1
    print(f"[adaptive_forced_takeover] PASS: {n} launches")


def _scratch_harness(width, top_k):
    """Inputs, a forced-adaptive decode and an exact check, for the candidate buffer
    tests. Every row is `width` long, so every launch reaches the compact path."""

    def inputs(m, seed, data="random"):
        torch.manual_seed(seed)
        if data == "ties":
            logits = torch.randint(0, 50, (m, width), device="cuda").float()
        else:
            logits = torch.randn(m, width, device="cuda")
        seq_lens = torch.full((m,), width, dtype=torch.int32, device="cuda")
        out = torch.full((m, top_k), -7, dtype=torch.int32, device="cuda")
        return logits, seq_lens, out

    def decode(logits, seq_lens, out, stable=False):
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            out,
            logits.shape[0],
            width,
            1,
            top_k,
            stable,
            None,
            topk.BACKEND_ADAPTIVE,
            width,
        )

    def check(case, what, stable=False):
        torch.cuda.synchronize()
        logits, _, out = case
        if stable:
            ok = torch.equal(out.long(), stable_reference(logits, top_k))
        else:
            ends = torch.full((logits.shape[0],), width, dtype=torch.int32)
            ok = compare_topk_results(
                logits,
                out.long(),
                logits.topk(top_k, dim=-1)[1],
                torch.zeros_like(ends),
                ends,
                top_k,
            )
        assert ok, what

    return inputs, decode, check


def _compact_slots(card, rows, width, top_k, stable=False):
    cfg = adaptive_kernel.decode_adaptive_config(
        rows, width, top_k, ordered=stable, cu_count=card[1]
    )
    assert cfg.compact, f"{rows} rows of {width} do not compact"
    return cfg.scratch_slots


def test_adaptive_scratch_reused(card):
    """Eager compact launches on a stream share one candidate buffer, grown to the
    largest launch and never shrunk, so a repeat allocates nothing; a capture takes
    its own and drops that one. Growing releases the old buffer while a launch
    may still be using it, and the freed block is at once taken again on the stream.
    Every row stays exact throughout."""
    top_k, width = 2048, 1 << 20
    device = torch.device("cuda", torch.cuda.current_device())
    inputs, decode, check = _scratch_harness(width, top_k)
    # A stream id can be reused, so start from no buffer for this stream.
    flydsl_decode_host.clear_topk_per_row_decode_workspace_cache()
    stream = torch.cuda.Stream()
    key = (device, stream.cuda_stream)
    slots = {m: _compact_slots(card, m, width, top_k) for m in (4, 8)}

    def held():
        return flydsl_decode_host._adaptive_scratch.get(key)

    small, large = inputs(4, 50), inputs(8, 51)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(*small)
    check(small, "first eager launch")
    first = held()
    assert first is not None and first.numel() == slots[4], "no buffer kept"

    with torch.cuda.stream(stream):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
        decode(*small)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated(device) - base
    check(small, "repeat eager launch")
    assert held() is first, "repeat launch replaced the buffer"
    assert extra < slots[4] * 4, f"repeat launch allocated {extra} B"
    del first  # else growing cannot free the old buffer for `taker` to take

    in_flight = inputs(4, 53)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        decode(*in_flight)
        decode(*large)
        taker = torch.full((slots[4],), -1, dtype=torch.int32, device=device)
        decode(*small)
    check(in_flight, "launch whose buffer was released and taken again behind it")
    check(large, "eager launch that grows the buffer")
    check(small, "smaller launch after the buffer grew")
    del taker
    grown = held()
    assert grown.numel() == slots[8], "buffer did not grow to the larger launch"

    graph = torch.cuda.CUDAGraph()
    captured = inputs(4, 52)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        decode(*captured)
    assert held() is None, "capture kept the warm-up buffer"
    del grown
    captured[2].fill_(-7)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
        decode(*small)
    check(captured, "replay")
    check(small, "eager launch after a replay")

    flydsl_decode_host.clear_topk_per_row_decode_workspace_cache()
    assert held() is None, "clear kept the buffer"
    print(
        f"[adaptive_scratch_reused] PASS: rows 4 and 8, width {width}, k {top_k}, "
        f"slots {slots[4]} -> {slots[8]}"
    )


def test_adaptive_scratch_poisoned(card):
    """Whatever an eager candidate buffer holds when a launch starts, -1, random words
    or another batch's candidates, the result is exact, stable and unstable: a launch
    reads only the entries it wrote itself."""
    top_k, width, rows = 2048, 1 << 20, 4
    device = torch.device("cuda", torch.cuda.current_device())
    inputs, decode, check = _scratch_harness(width, top_k)
    flydsl_decode_host.clear_topk_per_row_decode_workspace_cache()
    stream = torch.cuda.Stream()
    key = (device, stream.cuda_stream)
    seen = []
    for stable, data in ((False, "random"), (True, "random"), (True, "ties")):
        _compact_slots(card, rows, width, top_k, stable)
        case, other = inputs(rows, 60, data), inputs(rows, 61, data)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            decode(*case, stable=stable)
        check(case, f"stable={stable} {data}, warm-up", stable)
        buf = flydsl_decode_host._adaptive_scratch[key]
        for poison in ("minus one", "random words", "another batch"):
            with torch.cuda.stream(stream):
                if poison == "minus one":
                    buf.fill_(-1)
                elif poison == "random words":
                    buf.copy_(
                        torch.randint(
                            -(2**31),
                            2**31 - 1,
                            buf.shape,
                            dtype=torch.int32,
                            device=device,
                        )
                    )
                else:
                    decode(*other, stable=stable)
                case[2].fill_(-7)
                decode(*case, stable=stable)
            check(case, f"stable={stable} {data}, buffer held {poison}", stable)
            assert flydsl_decode_host._adaptive_scratch[key] is buf
        seen.append(f"{'stable' if stable else 'unstable'} {data}")
    flydsl_decode_host.clear_topk_per_row_decode_workspace_cache()
    print(
        f"[adaptive_scratch_poisoned] PASS: {', '.join(seen)}, rows {rows}, "
        f"width {width}, k {top_k}"
    )


def test_adaptive_scratch_two_streams(card):
    """Eager compact launches on two streams at once use two candidate buffers, so
    neither overwrites the other's candidates: every row of every round is exact."""
    top_k, width, rounds = 2048, 1 << 20, 10
    device = torch.device("cuda", torch.cuda.current_device())
    inputs, decode, check = _scratch_harness(width, top_k)
    flydsl_decode_host.clear_topk_per_row_decode_workspace_cache()
    for m in (8, 4):
        _compact_slots(card, m, width, top_k)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    a = [inputs(8, 70 + r) for r in range(rounds)]
    b = [inputs(4, 80 + r) for r in range(rounds)]
    for stream in (s1, s2):
        stream.wait_stream(torch.cuda.current_stream())
    for r in range(rounds):
        with torch.cuda.stream(s1):
            decode(*a[r])
        with torch.cuda.stream(s2):
            decode(*b[r])
    for r in range(rounds):
        check(a[r], f"stream 1, round {r}")
        check(b[r], f"stream 2, round {r}")
    one = flydsl_decode_host._adaptive_scratch[(device, s1.cuda_stream)]
    two = flydsl_decode_host._adaptive_scratch[(device, s2.cuda_stream)]
    lo, hi = sorted((one, two), key=lambda t: t.data_ptr())
    assert lo.data_ptr() + lo.numel() * 4 <= hi.data_ptr(), "streams share a buffer"
    flydsl_decode_host.clear_topk_per_row_decode_workspace_cache()
    print(
        f"[adaptive_scratch_two_streams] PASS: 8 and 4 rows, width {width}, "
        f"k {top_k}, {rounds} rounds"
    )


def test_adaptive_plan(card):
    """The cached plan holds what `decode_adaptive_config` and the kernel factory
    give for the shape, on this card's CU count and on others, with a launcher of
    its own per GPU. The further GPU is an id nothing is launched on."""
    plan = flydsl_decode_host._adaptive_plan
    plan.cache_clear()
    dev = torch.cuda.current_device()
    other = dev + 4096
    cells = itertools.product(
        sorted({card[1], 80, 256, 304}),
        (1, 2, 3, 4, 7, 8, 16, 31, 32, 33, 64, 128, 256, 512),
        (1024, 4096, 16384, 28416, 28417, 40960, 40961, 65536, 131072, 1 << 20),
        (1024, 2048),
        (False, True),
        (False, True),
    )
    n = 0
    for cu, rows, seq, k, ordered, packed in cells:
        cfg = adaptive_kernel.decode_adaptive_config(
            rows, seq, k, ordered=ordered, cu_count=cu
        )
        got = plan(rows, seq, k, ordered, cu, packed, dev)
        cell = f"cu={cu} rows={rows} seq={seq} k={k} ordered={ordered} packed={packed}"
        exe = adaptive_kernel.create_topk_per_row_decode_adaptive_kernel(
            top_k=k, packed_rows=packed, **cfg.kw
        )
        assert got[0] is _launcher_on(exe, dev), cell
        on_other = plan(rows, seq, k, ordered, cu, packed, other)
        assert on_other[0] is _launcher_on(exe, other), cell
        assert on_other[0] is not got[0], cell
        assert on_other[1:] == got[1:], cell
        assert got[1] == cfg.scratch_slots, cell
        assert got[2] == (
            cfg.grid,
            cfg.parts,
            cfg.parts_magic,
            cfg.short_max,
            cfg.compact_min,
        ), cell
        assert plan(rows, seq, k, ordered, cu, packed, dev) is got, cell
        n += 1
    print(f"[adaptive_plan] PASS: {n} shapes")


def test_decode_validated_once(card):
    """The public call checks its tensors once, in the gate; a direct
    `_decode_with_backend` still checks them and rejects a bad one."""
    rows, width, top_k, stable = next(adaptive_band_cells(card))
    torch.manual_seed(0)
    logits = torch.randn(rows, width, device="cuda")
    seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices = torch.empty(rows, top_k, dtype=torch.int32, device="cuda")
    call = (logits, 1, seq_lens, indices, rows, *logits.stride(), top_k, stable, None)
    host = flydsl_decode_host
    with mock.patch.object(
        host, "_validate_flydsl_topk_call", wraps=host._validate_flydsl_topk_call
    ) as validate:
        assert topk.decode_backend_for_call(*call, max_row_len=width) == (
            topk.BACKEND_ADAPTIVE
        )
        topk.top_k_per_row_decode(*call, max_row_len=width)
        torch.cuda.synchronize()
        assert validate.call_count == 0, "the public call checked its tensors again"
        if stable:
            ok = torch.equal(indices.long(), stable_reference(logits, top_k))
        else:
            ok = compare_topk_results(
                logits,
                indices.long(),
                logits.topk(top_k, dim=-1)[1],
                torch.zeros_like(seq_lens),
                seq_lens,
                top_k,
            )
        assert ok, "public adaptive call mismatch"
        host._decode_with_backend(*call, topk.BACKEND_ADAPTIVE, width)
        assert validate.call_count == 1, "a direct call skipped its tensor check"
    wide = torch.empty(rows, top_k, dtype=torch.int64, device="cuda")
    bad = (logits, 1, seq_lens, wide, rows, *logits.stride(), top_k, stable, None)
    assert topk.decode_backend_for_call(*bad, max_row_len=width) == (
        topk.BACKEND_DEFAULT
    ), "the gate admitted int64 indices"
    try:
        host._decode_with_backend(*bad, topk.BACKEND_ADAPTIVE, width)
    except (RuntimeError, TypeError, ValueError):
        pass
    else:
        raise AssertionError("a direct call ran with int64 indices")
    print(f"[decode_validated_once] PASS: rows={rows} width={width} k={top_k}")


def test_adaptive_row_past_width(card):
    """A `seq_lens` entry past the buffer width reads the row to its width, as the
    other decode kernels do, and not into the outranking padding behind it."""
    pad = 4096
    for rows, width, top_k, stable in adaptive_band_cells(card):
        storage = torch.full((rows, width + pad), 1e4, device="cuda")
        logits = storage[:, :width]
        full = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        logits.copy_(create_planted_logits(full, width, top_k))
        seq_lens = torch.randint(
            top_k, width + 1, (rows,), dtype=torch.int32, device="cuda"
        )
        seq_lens[::2] = width + pad
        row_ends = seq_lens.clamp(max=width)
        indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            indices,
            rows,
            *logits.stride(),
            top_k,
            stable,
            None,
            topk.BACKEND_ADAPTIVE,
            width + pad,
        )
        torch.cuda.synchronize()
        cell = f"rows={rows} width={width} k={top_k} stable={stable}"
        assert (indices < width).all(), f"read past the width at {cell}"
        live = torch.arange(width, device="cuda")[None, :] < row_ends[:, None]
        masked = torch.where(live, logits, float("-inf"))
        torch_indices = masked.topk(top_k, dim=-1)[1]
        row_starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
        assert compare_topk_results(
            masked, indices, torch_indices, row_starts, row_ends, top_k, stable=stable
        ), f"row past width mismatch at {cell}"
    print("[adaptive_row_past_width] PASS")


def test_adaptive_bound_below_rows(card):
    """A `max_row_len` below the live rows only shrinks the config; rows are still
    read to `seq_lens`, so the planted top k past the bound are found."""
    for rows, width, top_k, stable in adaptive_band_cells(card):
        seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
        logits = create_planted_logits(seq_lens, width, top_k)
        torch_indices = logits.topk(top_k, dim=-1)[1]
        row_starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
        for bound in sorted({top_k + 1, max(top_k + 1, width // 4)}):
            indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
            flydsl_decode_host._decode_with_backend(
                logits,
                1,
                seq_lens,
                indices,
                rows,
                *logits.stride(),
                top_k,
                stable,
                None,
                topk.BACKEND_ADAPTIVE,
                bound,
            )
            torch.cuda.synchronize()
            cell = f"rows={rows} width={width} k={top_k} stable={stable} bound={bound}"
            assert compare_topk_results(
                logits,
                indices,
                torch_indices,
                row_starts,
                seq_lens,
                top_k,
                stable=stable,
            ), f"bound below rows mismatch at {cell}"
    print("[adaptive_bound_below_rows] PASS")


def test_adaptive_nan_ranks_first(card):
    """A NaN of either sign and any payload ranks above +inf, as `torch.topk` ranks
    it on the CPU, on every band `card` ships and on rows of every tier."""
    nans = torch.tensor(
        [0x7FC00000, 0x7F800001, -0x400000, -1], dtype=torch.int32
    ).view(torch.float32)
    special = torch.cat([nans, torch.tensor([float("inf"), float("-inf")])]).cuda()
    cols = torch.arange(special.numel(), device="cuda") * 2 + 1
    for rows, width, top_k, stable in adaptive_band_cells(card):
        seq_lens = torch.randint(
            top_k + 16, width + 1, (rows,), dtype=torch.int32, device="cuda"
        )
        seq_lens[0] = width
        logits = create_planted_logits(seq_lens, width, top_k)
        logits[:, cols] = special
        indices = torch.empty((rows, top_k), dtype=torch.int32, device="cuda")
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            indices,
            rows,
            *logits.stride(),
            top_k,
            stable,
            None,
            topk.BACKEND_ADAPTIVE,
            width,
        )
        torch.cuda.synchronize()
        live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
        ranked = torch.where(logits.isnan(), float("inf"), logits)
        ranked = torch.where(live, ranked, float("-inf"))
        want = stable_reference(ranked, top_k)
        got = indices.long() if stable else indices.long().sort(dim=-1).values
        cell = f"rows={rows} width={width} k={top_k} stable={stable}"
        assert torch.equal(got, want), f"NaN ranking mismatch at {cell}"
    print("[adaptive_nan_ranks_first] PASS")


def test_adaptive_nan_ties_stable(card):
    """More NaNs than k, of mixed sign and payload: a stable call keeps the
    smallest columns, because every NaN ties with every other.

    `test_adaptive_nan_ranks_first` plants fewer NaNs than k, so every NaN is
    selected and their order among themselves never shows."""
    del card  # one shape, forced onto the adaptive kernel; run_adaptive gates the card
    rows, width, top_k = 1, 65536, 256
    seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    # (first k columns, next k): in each pair the later block's raw bits outrank
    # the earlier block's. -0x400000 is -qNaN 0xFFC00000.
    for early, late in ((0x7FC00000, -0x400000), (0x7FC00000, 0x7FC00001)):
        torch.manual_seed(0)
        logits = torch.randn(rows, width, device="cuda")
        # Written through an int view, so the exact NaN bits land.
        logits.view(torch.int32)[:, :top_k] = early
        logits.view(torch.int32)[:, top_k : 2 * top_k] = late
        indices = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
        flydsl_decode_host._decode_with_backend(
            logits,
            1,
            seq_lens,
            indices,
            rows,
            *logits.stride(),
            top_k,
            True,
            None,
            topk.BACKEND_ADAPTIVE,
            width,
        )
        torch.cuda.synchronize()
        want = torch.arange(top_k, device="cuda").expand(rows, top_k)
        pair = f"{early & 0xFFFFFFFF:#x} then {late & 0xFFFFFFFF:#x}"
        assert torch.equal(indices.long(), want), f"stable NaN ties broken: {pair}"
    print("[adaptive_nan_ties_stable] PASS")


def stable_reference(masked: torch.Tensor, top_k: int) -> torch.Tensor:
    """The k largest per row in ascending column order, ties to the smallest column.

    Index for index, where `compare_topk_results` accepts any member of a tie.
    """
    order = torch.sort(masked, dim=-1, descending=True, stable=True).indices
    return order[:, :top_k].sort(dim=-1).values


def test_adaptive_ordered_early_stop(card):
    """Stable decode on rows that settle before the last pass and rows that do not,
    on a multi-part cell with the pass-0 certificate, one without it, and a
    one-part cell: index for index the stable reference."""
    top_k = 2048

    def cfg(rows, width):
        return adaptive_kernel.decode_adaptive_config(
            rows, width, top_k, ordered=True, cu_count=card[1]
        )

    def multi_part(rows, width, certified):
        # A row no longer than short_max runs on one part whatever the grid.
        short_max = adaptive_kernel.decode_adaptive_short_max(rows)
        c = cfg(rows, width)
        return (
            c.parts > 1
            and width > short_max
            and c.kw.get("histogram_certificate", False) == certified
        )

    candidates = [(m, n) for m in (4, 8, 32, 64, 256) for n in (8192, 49152, 65536)]
    picks = (
        lambda m, n: multi_part(m, n, True),
        lambda m, n: multi_part(m, n, False),
        lambda m, n: cfg(m, n).grid == 1,
    )
    cells = [
        next((m, n) for m, n in candidates if not cfg(m, n).compact and pick(m, n))
        for pick in picks
    ]

    def logits_for(data, seq_lens, width):
        rows = seq_lens.shape[0]
        if data == "planted":
            return create_planted_logits(seq_lens, width, top_k)
        if data == "random":
            logits = torch.randn(rows, width, device="cuda")
        elif data == "ties":
            logits = torch.randint(0, 50, (rows, width), device="cuda").float()
        else:
            # Duplicated top values that all fall in one second-pass bucket.
            logits = 900.0 + 90.0 * torch.rand(rows, width, device="cuda")
            top = 1000.0 + (torch.arange(top_k, device="cuda") // 8) / 1024.0
            for r, n in enumerate(seq_lens.tolist()):
                logits[r, torch.arange(top_k, device="cuda") * (n // top_k)] = top
        live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
        return torch.where(live, logits, 1e4)

    for rows, width in cells:
        exits = set()
        for data in ("planted", "duplicated", "random", "ties"):
            torch.manual_seed(0)
            seq_lens = torch.randint(
                top_k + 1, width + 1, (rows,), dtype=torch.int32, device="cuda"
            )
            seq_lens[0] = width
            logits = logits_for(data, seq_lens, width)
            live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
            masked = torch.where(live, logits, float("-inf"))
            exits |= set(short_tier_exit_pass(masked, top_k).tolist())
            out = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
            flydsl_decode_host._decode_with_backend(
                logits,
                1,
                seq_lens,
                out,
                rows,
                *logits.stride(),
                top_k,
                True,
                None,
                topk.BACKEND_ADAPTIVE,
                width,
            )
            torch.cuda.synchronize()
            assert torch.equal(
                out.long(), stable_reference(masked, top_k)
            ), f"ordered early stop mismatch: {data} rows={rows} width={width}"
        assert {1, 2} & exits and 3 in exits, f"exits {exits} at rows={rows}"
    print(f"[adaptive_ordered_early_stop] PASS: cells={cells} k={top_k}")


def test_adaptive_compact_cells(card):
    """The compact builds no band corner reaches, stable, packed and both: stable
    index for index the stable reference, unstable the set torch.topk picks. Rows
    either side of short_max share the launch, so the buffer and the row both emit,
    and random stable rows reach the early stop the short ones alone take."""
    top_k = 2048
    rows, width = next(
        (m, n)
        for m in (32, 64, 128)
        for n in (131072, 262144)
        if adaptive_kernel.decode_adaptive_config(m, n, top_k, cu_count=card[1]).compact
    )
    torch.manual_seed(0)
    seq_lens = torch.randint(
        top_k + 1, width + 1, (rows,), dtype=torch.int32, device="cuda"
    )
    seq_lens[0] = width
    short_max = adaptive_kernel.decode_adaptive_short_max(rows)
    seq_lens[1:5] = torch.tensor([short_max, short_max + 1, top_k + 1, top_k])
    live = torch.arange(width, device="cuda")[None, :] < seq_lens[:, None]
    row_starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    for data, stable, packed in (
        ("ties", True, False),
        ("random", True, False),
        ("random", False, True),
        ("ties", True, True),
    ):
        if data == "ties":
            logits = torch.randint(0, 50, (rows, width), device="cuda").float()
        else:
            logits = torch.randn(rows, width, device="cuda")
        logits = torch.where(live, logits, 1e4)
        masked = torch.where(live, logits, float("-inf"))
        indices = torch.full((rows, top_k), -7, dtype=torch.int32, device="cuda")
        src, strides, packed_kw = logits, logits.stride(), {}
        if packed:
            flat, starts = pack_rows(logits, seq_lens)
            src, strides = flat.as_strided((rows, flat.numel()), (0, 1)), (0, 1)
            packed_kw = {"row_starts": starts, "plane_width": width}
        flydsl_decode_host._decode_with_backend(
            src,
            1,
            seq_lens,
            indices,
            rows,
            *strides,
            top_k,
            stable,
            None,
            topk.BACKEND_ADAPTIVE,
            width,
            **packed_kw,
        )
        torch.cuda.synchronize()
        if stable:
            ok = torch.equal(indices.long(), stable_reference(masked, top_k))
        else:
            ref = masked.topk(top_k, dim=-1)[1]
            ok = compare_topk_results(masked, indices, ref, row_starts, seq_lens, top_k)
        assert ok, f"compact mismatch: {data} stable={stable} packed={packed}"
    print(f"[adaptive_compact_cells] PASS: rows={rows} width={width} k={top_k}")


def _decode_reference(logits, row_ends, top_k):
    ref = logits.topk(min(top_k, int(max(row_ends))), dim=-1)[1]
    mask = (ref >= 0) & ((ref - row_ends[:, None]) < 0)
    return ref.masked_fill(~mask, -1)


def _ordered_keys(x):
    """The kernel's ranking: ascending key is descending value, -0.0 below +0.0."""
    bits = x.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(bits >> 31 == 1, bits, bits ^ 0x7FFFFFFF)


@benchmark()
def test_flydsl_one_block_rows(mode, num_rows, width, top_k, stable, data, lens):
    """One-block radix top-k, values written, against an exact reference.

    Stable rows must return the reference columns index for index; unstable
    rows the same key multiset, each in-row column once. lens "causal" mixes
    rows the gfx1250 row cache takes, rows it does not, and rows longer than it.
    """
    torch.set_default_device("cuda:0")
    gen = torch.Generator(device="cuda").manual_seed(top_k + num_rows)
    logits = {
        "randn": lambda: torch.randn(num_rows, width, generator=gen),
        # 64 distinct values overflow a sampled bound's candidate buffer, so
        # those rows take the two-pass fallback.
        "ties": lambda: torch.randint(0, 64, (num_rows, width), generator=gen).float(),
        "const": lambda: torch.full((num_rows, width), 1.5),
    }[data]()
    row_lens = torch.full((num_rows,), width, dtype=torch.int32)
    if lens == "causal":
        row_lens = torch.linspace(1, width, num_rows).round().to(torch.int32)
    indices = torch.empty((num_rows, top_k), dtype=torch.int32)
    values = torch.empty((num_rows, top_k))
    if mode == "prefill":
        starts = torch.zeros(num_rows, dtype=torch.int32)
        args = (logits, starts, row_lens, indices, values, num_rows, width, 1)
        run = lambda: aiter.flydsl_radix_topk_one_block_prefill(*args, top_k, stable)
    else:
        args = (logits, 1, row_lens, indices, num_rows, width, 1, top_k, stable)
        run = lambda: aiter.flydsl_radix_topk_one_block_decode(*args, values)
    _, us = run_perftest(run, num_iters=5, num_warmup=1)

    # Columns past a row's end rank last; slots past min(k, len) are not compared.
    past = torch.arange(width)[None] >= row_lens[:, None]
    keys = _ordered_keys(logits).masked_fill(past, 1 << 32)
    ref = torch.sort(keys, dim=1, stable=True)[1][:, :top_k]
    valid = torch.arange(top_k)[None] < row_lens.clamp(max=top_k)[:, None]
    got = indices.long()
    safe = got.clamp(0, width - 1)
    if stable:
        ref = _stable_reference(logits, row_lens, top_k)[0].long()
        ok = torch.equal(got[valid], ref[valid])
    else:
        in_row = (got >= 0) & (got < row_lens[:, None])
        cols = torch.sort(got.masked_fill(~valid, -1), dim=1)[0]
        dup = (cols[:, 1:] == cols[:, :-1]) & (cols[:, 1:] >= 0)
        key_sets = [
            torch.sort(keys.gather(1, c).masked_fill(~valid, 1 << 32), dim=1)[0]
            for c in (safe, ref)
        ]
        ok = bool((in_row | ~valid).all() and not dup.any())
        ok = ok and torch.equal(*key_sets)
    ok = ok and torch.equal(values[valid], logits.gather(1, safe)[valid])
    return {"us": us, "all_close": ok}


def test_flydsl_one_block_long_rows():
    """Sampled-bound selection, its fallback, and blocks that walk several rows."""
    if get_gfx_runtime() not in _FLYDSL_TOPK_ONE_BLOCK_ARCHES:
        print("[flydsl_one_block_long_rows] one-block kernel not served here; skip")
        return
    # 768 and 1024 rows exceed a 256-CU part, so blocks walk rows; stable
    # k = 4096 at 300 decode rows takes 512-thread blocks without the row cache,
    # and decode rows of 6144 at k = 2048, too short to sample, without the bound.
    cases = [
        ("decode", 768, 32768, 512, "randn", "full"),
        ("decode", 768, 16384, 512, "ties", "full"),
        ("decode", 768, 32768, 2048, "randn", "full"),
        ("decode", 768, 6144, 2048, "randn", "full"),
        ("decode", 300, 20000, 4096, "randn", "full"),
        ("prefill", 1024, 40000, 512, "randn", "causal"),
        ("prefill", 300, 9000, 2048, "randn", "causal"),
        ("prefill", 512, 8192, 512, "const", "full"),
    ]
    df = pd.DataFrame(
        [
            test_flydsl_one_block_rows(mode, rows, width, k, stable, data, lens)
            for mode, rows, width, k, data, lens in cases
            for stable in (False, True)
        ]
    )
    df_md = df.to_markdown(index=False)
    aiter.logger.info("flydsl one-block long rows summary (markdown):\n%s", df_md)
    assert df["all_close"].all(), f"flydsl one-block long rows mismatch:\n{df_md}"
    print("[flydsl_one_block_long_rows] PASS")


def test_flydsl_decode_split_reuse():
    """Long rows split across CTAs and merge in the same launch.

    The per-row arrival counters rearm themselves; this drives repeated eager
    calls, same-stream CUDA graph warmup/replay and two streams, stable and not,
    over a buffer that mixes split rows with rows one CTA finishes.
    """
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        print("[flydsl_decode_split_reuse] FlyDSL decode not served here; skipping")
        return
    torch.set_default_device("cuda:0")
    num_rows, width, top_k = 16, 1 << 19, 2048
    seq_lens = torch.tensor(
        [[width, 4096, 300_001, 70_003][i % 4] for i in range(num_rows)],
        dtype=torch.int32,
    )
    row_starts = torch.zeros(num_rows, dtype=torch.int32)

    def run(logits, indices, stable, values=None):
        aiter.flydsl_top_k_per_row_decode(
            logits, 1, seq_lens, indices, num_rows, width, 1, top_k, stable, values
        )

    def check(logits, indices, stable, what):
        ref = _decode_reference(logits, seq_lens, top_k)
        assert compare_topk_results(
            logits, indices, ref, row_starts, seq_lens, top_k, stable=stable
        ), f"flydsl decode split mismatch: {what}"

    def new_logits(seed):
        return create_random_logits(
            row_starts, seq_lens, torch.float32, seed, physical_width=width
        )

    for stable in (False, True):
        for call_idx, seed in enumerate((11, 22, 33)):
            logits = new_logits(seed)
            indices = torch.empty((num_rows, top_k), dtype=torch.int32)
            run(logits, indices, stable)
            check(logits, indices, stable, f"eager call #{call_idx} stable={stable}")

    logits = new_logits(34)
    indices = torch.empty((num_rows, top_k), dtype=torch.int32)
    values = torch.empty((num_rows, top_k), dtype=torch.float32)
    run(logits, indices, True, values)
    reference = _decode_reference(logits, seq_lens, top_k)
    assert compare_topk_results(
        logits,
        indices,
        reference,
        row_starts,
        seq_lens,
        top_k,
        stable=True,
        values=values,
    ), "stable merge values mismatch"

    graphs, buffers = [], []
    for seed in (44, 55):
        logits = new_logits(seed)
        indices = torch.empty((num_rows, top_k), dtype=torch.int32)
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            run(logits, indices, False)
        capture_stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            run(logits, indices, False)
        graphs.append(graph)
        buffers.append((logits, indices, capture_stream))
    graph_buffers = list(zip(graphs, buffers))
    for replay in range(20):
        # Replay the second graph first once: capture order must not initialize
        # or otherwise affect another graph's counter.
        replay_order = reversed(graph_buffers) if replay == 0 else graph_buffers
        for graph, (logits, indices, capture_stream) in replay_order:
            logits.copy_(new_logits(100 + replay))
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                graph.replay()
            capture_stream.synchronize()
            check(logits, indices, False, f"graph replay #{replay}")

    # Warm the stream-local counter, then capture with a temporary output view.
    logits = new_logits(58)
    output_owner = torch.empty((num_rows + 1, top_k), dtype=torch.int32)
    capture_stream = torch.cuda.Stream()
    warmup_indices = torch.empty((num_rows, top_k), dtype=torch.int32)
    capture_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(capture_stream):
        run(logits, warmup_indices, False)
    capture_stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        run(logits, output_owner[:num_rows], False)
    victims = (
        torch.full((num_rows, 16 * top_k), 17, dtype=torch.int32),
        torch.full((num_rows, 16 * top_k), 19.0, dtype=torch.float32),
        torch.full((num_rows,), 23, dtype=torch.int32),
    )
    for seed in (59, 60, 61):
        eager_logits = new_logits(seed)
        eager_indices = torch.empty((num_rows, top_k), dtype=torch.int32)
        run(eager_logits, eager_indices, False)
        check(eager_logits, eager_indices, False, "eager after capture")
    for replay in range(3):
        logits.copy_(new_logits(80 + replay))
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            graph.replay()
        capture_stream.synchronize()
        check(logits, output_owner[:num_rows], False, "temporary-view graph replay")
        assert bool((victims[0] == 17).all())
        assert bool((victims[1] == 19).all())
        assert bool((victims[2] == 23).all())

    streams = [torch.cuda.Stream() for _ in range(2)]
    outs = []
    for seed, stream in zip((66, 77), streams):
        logits = new_logits(seed)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            calls = [
                torch.empty((num_rows, top_k), dtype=torch.int32) for _ in range(10)
            ]
            for indices in calls:
                run(logits, indices, False)
        outs.append((logits, calls))
    torch.cuda.synchronize()
    for logits, calls in outs:
        for indices in calls:
            check(logits, indices, False, "concurrent streams")
    print("[flydsl_decode_split_reuse] PASS: eager, graph replay and streams")


def test_flydsl_decode_gates():
    """Each FlyDSL decode gate of this arch routes there and matches torch.topk.

    Walks the gate table itself, at each gate's smallest width and its row
    limit, so narrowing the sweep shapes cannot leave a gate untested.
    """
    arch = get_gfx_runtime()
    if arch not in _FLYDSL_TOPK_DECODE_GATES or G._FLYDSL_TOPK_DECODE_DISABLED:
        print("[flydsl_decode_gates] FlyDSL decode not served here; skipping")
        return
    torch.set_default_device("cuda:0")
    for stable, gates in _FLYDSL_TOPK_DECODE_GATES[arch].items():
        for min_width, max_width, num_rows in gates:
            for k in T._FLYDSL_TOPK_DECODE_KS:
                # At least 2k wide, so each row selects rather than copies.
                width = max(min_width, 2 * k)
                if max_width is not None and width > max_width:
                    continue
                seq_lens = torch.full((num_rows,), width, dtype=torch.int32)
                row_starts = torch.zeros(num_rows, dtype=torch.int32)
                logits = create_random_logits(row_starts, seq_lens, torch.float32, k)
                indices = torch.empty((num_rows, k), dtype=torch.int32)
                args = (logits, 1, seq_lens, indices, num_rows, width, 1)
                what = f"stable={stable} width={width} rows={num_rows} k={k}"
                assert (
                    T.decode_backend_for_call(*args, k, stable) == T.BACKEND_SINGLE
                ), f"not routed to FlyDSL decode: {what}"
                aiter.top_k_per_row_decode(*args, k=k, stable=stable)
                ref = _decode_reference(logits, seq_lens, k)
                assert compare_topk_results(
                    logits, indices, ref, row_starts, seq_lens, k, stable=stable
                ), f"flydsl decode gate mismatch: {what}"
    print("[flydsl_decode_gates] PASS: every gate routes and matches torch.topk")


def _stable_reference(logits, row_lens, top_k):
    """Stable decode top-k, exactly: the k best of each row's first row_lens
    columns, ties to the smaller index, in ascending column order; -1 past
    min(k, len)."""
    width = logits.shape[1]
    past = torch.arange(width, device=logits.device)[None] >= row_lens[:, None]
    keys = _ordered_keys(logits).masked_fill(past, 1 << 32)
    ref = torch.sort(keys, dim=1, stable=True)[1][:, :top_k]
    valid = (
        torch.arange(top_k, device=logits.device)[None]
        < row_lens.clamp(max=top_k)[:, None]
    )
    ref = torch.sort(ref.masked_fill(~valid, width), dim=1)[0]
    return ref.masked_fill(~valid, -1).to(torch.int32), valid


def test_flydsl_decode_stable_launch_forms():
    """gfx950 stable decode: the launch forms this arch picks by shape give the
    exact stable selection, and the same selection, index for index within
    min(k, len), as the form they replace.

    - planes 8193..20000 wide (up to 128 rows) go to the one-block kernel, not
      the single-launch one-workgroup kernel (`flydsl_top_k_per_row_decode`),
      which keeps 8192 and below;
    - the one-block kernel sorts a streaming row's selected indices from 4096
      keys (8192 for k > 1024): row lengths around both crossovers;
    - long rows of planes wider than 65536 split into 32768-element parts at
      k <= 1024, any part count the CUs allow at k <= 512.
    Data with heavy ties (64 values, one value) and lengths at k and at the
    crossovers.
    """
    arch = get_gfx_runtime()
    if arch != "gfx950" or G._FLYDSL_TOPK_DECODE_DISABLED:
        print("[flydsl_decode_stable_launch_forms] gfx950 only; skipping")
        return
    torch.set_default_device("cuda:0")
    gen = torch.Generator(device="cuda").manual_seed(4097)
    data = {
        "randn": lambda r, w: torch.randn(r, w, generator=gen),
        "ties": lambda r, w: torch.randint(0, 64, (r, w), generator=gen).float(),
        "const": lambda r, w: torch.full((r, w), 1.5),
    }
    checked = 0

    def lengths(rows, width, k):
        edges = [1, k - 1, k, k + 1, 4095, 4096, 4097, 8191, 8192, 8193, width]
        edges += [32767, 32768, 32769, 65536, 98305]
        edges = [e for e in edges if 1 <= e <= width]
        lens = [edges[i % len(edges)] for i in range(rows)]
        return torch.tensor(lens, dtype=torch.int32)

    # Short planes: one-block (the gate's answer) against one-workgroup.
    for width in (8192, 8193, 12000, 16384, 20000):
        for k in T._FLYDSL_TOPK_DECODE_KS:
            if k >= width:
                continue
            for rows in (1, 6, 128):
                for name, make in data.items():
                    logits = make(rows, width)
                    lens = lengths(rows, width, k)
                    args = (logits, 1, lens)
                    what = f"short {name} width={width} k={k} rows={rows}"
                    want = T.BACKEND_SINGLE if width <= 8192 else T.BACKEND_DEFAULT
                    slot = torch.empty(rows, k, dtype=torch.int32)
                    call = (logits, 1, lens, slot, rows, width, 1, k, True)
                    got_backend = T.decode_backend_for_call(*call)
                    assert got_backend == want, f"routed to {got_backend}: {what}"
                    got = torch.full((rows, k), -7, dtype=torch.int32)
                    old = torch.full((rows, k), -7, dtype=torch.int32)
                    aiter.top_k_per_row_decode(
                        *args, got, rows, width, 1, k=k, stable=True
                    )
                    aiter.flydsl_top_k_per_row_decode(
                        *args, old, rows, width, 1, k, True
                    )
                    ref, valid = _stable_reference(logits, lens, k)
                    assert torch.equal(got[valid], ref[valid]), what
                    assert torch.equal(got[valid], old[valid]), f"{what}: forms differ"
                    checked += 1
    # Long planes: the split kernel (single launch) against the one-block kernel.
    for width, k, rows_set in (
        (65536, 512, (1, 8, 16)),
        (131072, 2048, (6, 24, 48)),
        (262144, 1024, (8, 24)),
        (524288, 512, (24, 36, 66, 90, 126)),
        (1048576, 512, (40,)),
    ):
        for rows in rows_set:
            for name, make in data.items():
                logits = make(rows, width)
                lens = lengths(rows, width, k)
                what = f"split {name} width={width} k={k} rows={rows}"
                got = torch.full((rows, k), -7, dtype=torch.int32)
                one = torch.full((rows, k), -7, dtype=torch.int32)
                aiter.flydsl_top_k_per_row_decode(
                    logits, 1, lens, got, rows, width, 1, k, True
                )
                aiter.flydsl_radix_topk_one_block_decode(
                    logits, 1, lens, one, rows, width, 1, k, True
                )
                ref, valid = _stable_reference(logits, lens, k)
                assert torch.equal(got[valid], ref[valid]), what
                assert torch.equal(got[valid], one[valid]), f"{what}: forms differ"
                checked += 1
    print(f"[flydsl_decode_stable_launch_forms] PASS: {checked} cases exact")


def test_mb_workspace_reuse():
    """Regression for the persistent multi-block workspace + kernel self-reset.

    The mb path now runs on a cached, zeroed-once buffer (no per-call memset);
    the kernel must reset its counters/histograms to zero on exit so the *next*
    call on the same buffer is correct. This drives 3 calls with DIFFERENT data
    on the same cached buffer -- if self-reset were broken, a later call would be
    corrupted by an earlier call's leftover atomic counters / histograms.
    """
    num_rows, num_prefix, top_k = 4, 131072, 2048
    row_starts, row_ends = create_row_boundaries(num_rows, num_prefix)
    probe = create_random_logits(row_starts, row_ends, torch.float32, 0)
    stride0 = probe.stride(0)
    if not aiter.topk_use_mulblocks(num_rows, stride0):
        print(
            f"[mb_workspace_reuse] mb path not selected on this HW "
            f"(num_rows={num_rows}, seq={stride0}); skipping"
        )
        return
    max_end = int(max(row_ends))
    for call_idx, seed in enumerate((11, 22, 33)):
        logits = create_random_logits(row_starts, row_ends, torch.float32, seed)
        indices = torch.empty((num_rows, top_k), dtype=torch.int32, device="cuda")
        aiter.top_k_per_row_prefill(
            logits,
            row_starts,
            row_ends,
            indices,
            None,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            k=top_k,
        )
        ref = logits.topk(min(top_k, max_end), dim=-1)[1]
        mask = (ref >= 0) & ((ref - (row_ends - row_starts)[:, None]) < 0)
        ref = ref.masked_fill(~mask, -1)
        assert compare_topk_results(
            logits, indices, ref, row_starts, row_ends, top_k
        ), f"mb workspace reuse mismatch on call #{call_idx} (seed={seed})"
    print("[mb_workspace_reuse] PASS: 3 reused-buffer mb calls matched torch.topk")


# `sampled` only offers a faster algorithm, so the checks below hold it to what
# the entries it serves already do.
_SAMPLED_N = 131072
_SAMPLED_K = 2048


@contextlib.contextmanager
def _use_sampled(on):
    """AITER_DISABLE_TOPK_SAMPLED set for the block and restored after it, with
    the memoised routing dropped on the way in and out."""
    flag = {"AITER_DISABLE_TOPK_SAMPLED": "0" if on else "1"}
    with mock.patch.dict(os.environ, flag):
        S._available.cache_clear()
        S._choose.cache_clear()
        try:
            yield
        finally:
            S._available.cache_clear()
            S._choose.cache_clear()


def _bounds(rows, width, device="cuda"):
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    ends = torch.full((rows,), width, dtype=torch.int32, device=device)
    return starts, ends


def _sign_key(v):
    """fp32 bits made monotone: a negative NaN below -inf, a positive one above +inf."""
    b = v.contiguous().view(torch.int32).long() & 0xFFFFFFFF
    return torch.where(b >= 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)


def _nan_high_key(v):
    """topk_select's order: every NaN above +inf, tied with the others."""
    return torch.where(
        torch.isnan(v), torch.full_like(_sign_key(v), 0xFFFFFFFF), _sign_key(v)
    )


def _selected_keys_match(x, idx, k, key):
    ref = torch.topk(key(x), k, dim=1).values.sort(dim=1).values
    got = key(x.gather(1, idx.long())).sort(dim=1).values
    return torch.equal(got, ref)


def test_sampled_layout_contract():
    """The sampled entry refuses tensors its kernels would address wrongly, and
    the router leaves such calls on the path that served them before."""
    rows, N, K = 2, _SAMPLED_N, _SAMPLED_K
    if not aiter.topk_sampled_supports(rows, N, K):
        print("[sampled_layout] SKIP: `sampled` does not serve this shape here")
        return
    torch.manual_seed(0)
    x = torch.randn(rows, N, device="cuda")
    rs, re = _bounds(rows, N)

    def refused(**over):
        a = {
            "logits": x,
            "rowStarts": rs,
            "rowEnds": re,
            "indices": torch.empty(rows, K, dtype=torch.int32, device="cuda"),
            "values": None,
            "stride0": N,
            "workspace": None,
        }
        a.update(over)
        try:
            aiter.top_k_per_row_prefill_sampled(
                a["logits"],
                a["rowStarts"],
                a["rowEnds"],
                a["indices"],
                a["values"],
                rows,
                a["stride0"],
                1,
                K,
                workspace=a["workspace"],
            )
        except ValueError:
            return True
        return False

    guard = torch.full((rows, K + 17), -7, dtype=torch.int32, device="cuda")
    assert refused(indices=guard[:, :K]), "a row-strided indices view must be refused"
    assert bool((guard == -7).all()), "a refused call must not write"
    vguard = torch.zeros(rows, K + 17, device="cuda")
    assert refused(values=vguard[:, :K]), "a row-strided values view must be refused"
    assert bool((vguard == 0).all()), "a refused call must not write values"
    assert refused(rowStarts=rs.long()), "int64 rowStarts must be refused"
    assert refused(
        rowEnds=torch.full((rows, 2), N, dtype=torch.int32, device="cuda")[:, 0]
    )
    cpu_out = torch.empty(rows, K, dtype=torch.int32, device="cpu")
    assert refused(indices=cpu_out), "a CPU output"
    assert refused(logits=x[:1]), "fewer logits rows than numRows"
    assert refused(logits=x.t().contiguous().t()), "logits with an inner stride"
    wide = torch.zeros(rows, N + 64, device="cuda")[:, :N]
    assert refused(logits=wide), "a row stride other than stride0"
    two_k = torch.empty(rows, 2 * K, dtype=torch.int32, device="cuda")
    assert refused(indices=two_k), "indices rows wider than k"
    size = T._sampled_workspace_size_cached(rows, N, K)
    ws = torch.empty(size + 512, dtype=torch.uint8, device="cuda")[1 : 1 + size]
    assert refused(workspace=ws), "a workspace off the 256-byte grid"

    # Through the router an output whose rows are not k wide is what the
    # pre-`sampled` paths make of it: rows of k from its data pointer, and
    # nothing past them. Each row is checked against its own logits row, and
    # the slots past rows * k on their own, so a row written in another row's
    # place or a write past the end cannot hide in a sorted whole buffer.
    for shape, label in (
        ((rows, K + 17), "row-strided"),
        ((rows, 2 * K), "[rows, 2k]"),
    ):
        got = {}
        for on in (True, False):
            with _use_sampled(on):
                g = torch.full(shape, -7, dtype=torch.int32, device="cuda")
                T.top_k_per_row_prefill(x, rs, re, g[:, :K], None, rows, N, 1, K)
                torch.cuda.synchronize()
            flat = g.view(-1)
            tag = f"{label} output, sampled {'on' if on else 'off'}"
            assert bool((flat[rows * K :] == -7).all()), f"{tag}: wrote past rows*k"
            got[on] = flat[: rows * K].view(rows, K).sort(dim=1).values
            for r in range(rows):
                assert _selected_keys_match(
                    x[r : r + 1], got[on][r : r + 1], K, _sign_key
                ), f"{tag}: row {r} is not its own top-k"
        same = (got[True] == got[False]).all(dim=1)
        assert bool(same.all()), (
            f"the router changed a {label} call in rows "
            f"{(~same).nonzero().flatten().tolist()}"
        )
    print("[sampled_layout] PASS")


def test_sampled_nan_order():
    """topk_select ranks a NaN of either sign above +inf and returns the input's
    own bits; top_k_per_row_prefill keeps the sign order its radix paths use."""
    rows, N, k = T._SAMPLED_PREFILL_MAX_ROWS, _SAMPLED_N, 512
    if not aiter.topk_sampled_supports(rows, N, k):
        print("[sampled_nan] SKIP: `sampled` does not serve this shape here")
        return
    torch.manual_seed(1)
    x = torch.rand(rows, N, device="cuda") + 1.0
    bits = x.view(torch.int32)
    payloads = (-4194304, -4194303, 0x7FC00001, 0x7F800001, -8388607)
    for j, p in enumerate(payloads):
        bits[:, 1000 * j + 7] = p
    nan_cols = torch.tensor([1000 * j + 7 for j in range(len(payloads))], device="cuda")

    with _use_sampled(True):
        avail = S._available(
            N, k, 64, False, True, T._sampled_on_device(0), T._device_arch(0)
        )
        assert (
            S.topk_select_backend(rows, N, k, avail, device=0) == "sampled"
        ), "this shape must exercise `sampled`"
        vals, idx = aiter.topk_select(x, k, return_value=True)
        torch.cuda.synchronize()
    assert _selected_keys_match(x, idx, k, _nan_high_key), "topk_select NaN order"
    assert bool(torch.isin(nan_cols, idx).all()), "every NaN must be selected"
    assert torch.equal(
        vals.view(torch.int32), x.gather(1, idx.long()).view(torch.int32)
    ), "returned values must be the input's bits"

    rs, re = _bounds(rows, N)
    pidx = torch.empty(rows, k, dtype=torch.int32, device="cuda")
    pval = torch.empty(rows, k, device="cuda")
    with _use_sampled(True):
        assert T._should_use_sampled_prefill(
            rows, N, 1, k, False, 0
        ), "this shape must exercise `sampled`"
        T.top_k_per_row_prefill(x, rs, re, pidx, pval, rows, N, 1, k)
        torch.cuda.synchronize()
    assert _selected_keys_match(x, pidx, k, _sign_key), "prefill sign order"
    assert torch.equal(
        pval.view(torch.int32), x.gather(1, pidx.long()).view(torch.int32)
    ), "prefill values must be the input's bits"
    print("[sampled_nan] PASS")


def test_sampled_overflow_all_equal():
    """Every score equal: the threshold admits the whole row, every wave
    overflows its reservation, and the row is answered by the exact fallback."""
    rows, N, K = 128, _SAMPLED_N, _SAMPLED_K
    if not aiter.topk_sampled_supports(rows, N, K):
        print("[sampled_overflow] SKIP: `sampled` does not serve this shape here")
        return
    x = torch.ones(rows, N, device="cuda")
    rs, re = _bounds(rows, N)
    idx = torch.empty(rows, K, dtype=torch.int32, device="cuda")
    val = torch.empty(rows, K, device="cuda")
    aiter.top_k_per_row_prefill_sampled(x, rs, re, idx, val, rows, N, 1, K)
    torch.cuda.synchronize()
    i = idx.long()
    assert bool(((i >= 0) & (i < N)).all()), "index out of range"
    s = i.sort(dim=1).values
    assert not bool((s[:, 1:] == s[:, :-1]).any()), "duplicate index"
    assert bool((val == 1.0).all()), "values"
    print("[sampled_overflow] PASS")


def test_sampled_eligibility_per_device():
    """Eligibility belongs to the GPU a call runs on, whichever GPU was asked
    about first. One process can drive gfx942 and gfx950 side by side; on a host
    with one kind, device 1 is made to read as gfx942 so both orders can run."""
    if torch.cuda.device_count() < 2 or not all(
        T._device_arch(d) == "gfx950" for d in (0, 1)
    ):
        print("[sampled_per_device] SKIP: needs two gfx950 GPUs")
        return
    rows, N, K = 4, _SAMPLED_N, _SAMPLED_K
    real_arch = T._device_arch

    def fake_arch(d):
        return "gfx942" if d == 1 else real_arch(d)

    def reset():
        T._sampled_supports_cached.cache_clear()
        S._available.cache_clear()
        S._choose.cache_clear()

    def routes_to_sampled(dev):
        x = torch.randn(rows, N, device=f"cuda:{dev}")
        rs, re = _bounds(rows, N, x.device)
        idx = torch.empty(rows, K, dtype=torch.int32, device=x.device)
        with mock.patch.object(T, "_top_k_per_row_prefill_sampled") as fn:
            T.top_k_per_row_prefill(x, rs, re, idx, None, rows, N, 1, K)
            prefill = fn.called
        select = S._choose(rows, N, N, K, 64, False, None, False, True, dev, True)
        return prefill, select == "sampled"

    for order in ((0, 1), (1, 0)):
        reset()
        T._device_arch = S._device_arch = fake_arch
        try:
            with _use_sampled(True):
                got = {dev: routes_to_sampled(dev) for dev in order}
        finally:
            T._device_arch = S._device_arch = real_arch
            reset()
        assert got[0] == (True, True), f"order {order}: gfx950 must route to sampled"
        assert got[1] == (False, False), f"order {order}: gfx942 must not"

    # The capability check answers for the device it is given, not the current one.
    for current, asked in ((0, 1), (1, 0)):
        with torch.cuda.device(current):
            assert aiter.topk_sampled_supports(rows, N, K, asked)

    # A tensor on a GPU that is not the current one is served on its own GPU.
    with torch.cuda.device(0):
        x = torch.randn(rows, N, device="cuda:1")
        rs, re = _bounds(rows, N, x.device)
        idx = torch.empty(rows, K, dtype=torch.int32, device="cuda:1")
        aiter.top_k_per_row_prefill_sampled(x, rs, re, idx, None, rows, N, 1, K)
        torch.cuda.synchronize(1)
    assert _selected_keys_match(x, idx, K, _sign_key), "cross-device call"
    print("[sampled_per_device] PASS")


def test_prefill_sampled_routing():
    """Which prefill calls top_k_per_row_prefill hands to `sampled`.

    Asserts on whether `sampled` ran and nothing else: which of the other paths
    takes a shape this routing declined is their dispatch's business.
    """
    floor = T._SAMPLED_MIN_STRIDE0.get(get_gfx_runtime())
    if floor is None:
        print("[prefill_sampled_routing] SKIP: `sampled` does not route on this arch")
        return
    rows, k = 4, _SAMPLED_K

    def routed(width, stable=False, k=k, rows=rows):
        torch.manual_seed(0)
        x = torch.randn(rows, width, device="cuda")
        rs, re = _bounds(rows, width)
        idx = torch.empty(rows, k, dtype=torch.int32, device="cuda")
        with mock.patch.object(
            T, "_top_k_per_row_prefill_sampled", autospec=True
        ) as fn:
            fn.side_effect = lambda *a, **kw: None
            T.top_k_per_row_prefill(
                x, rs, re, idx, None, rows, x.stride(0), 1, k=k, stable=stable
            )
            return fn.called

    assert not routed(floor // 2), f"stride0={floor // 2} is below the floor"
    assert routed(floor), f"stride0={floor} is at the floor and must use `sampled`"
    assert not routed(floor, stable=True), "stable=True must not use `sampled`"
    assert not routed(floor, k=T._SAMPLED_MIN_K - 1), "k below the k floor"
    assert not routed(floor, k=2 * T._SAMPLED_MAX_K), "k past the k bound"
    many = T._SAMPLED_PREFILL_MAX_ROWS + 1
    assert not routed(floor, rows=many), f"{many} rows must not use `sampled`"
    with mock.patch.dict(os.environ, {"AITER_DISABLE_TOPK_SAMPLED": "1"}):
        assert not routed(floor), "AITER_DISABLE_TOPK_SAMPLED must withdraw it"
    print("[prefill_sampled_routing] PASS: by stride0 / rows / k / stable / env")


def _stable_ref(x, starts, ends, k, key):
    """The stable contract (op_tests/test_topk_per_row_stable.py): rank by key, a
    tie to the smaller column, the selected columns ascending; a window of at most
    k columns whole, -1 padded."""
    cols = torch.arange(x.shape[1], device=x.device)
    live = (cols >= starts[:, None].long()) & (cols < ends[:, None].long())
    kk = key(x).masked_fill(~live, -1)
    top = torch.sort(-kk, dim=1, stable=True).indices[:, :k]
    out = torch.sort(top, dim=1).values.to(torch.int32)
    n = (ends - starts).long()
    pad = torch.arange(k, device=x.device)[None] >= n[:, None]
    ident = (starts[:, None].long() + torch.arange(k, device=x.device)).to(torch.int32)
    out = torch.where((n <= k)[:, None], ident, out)
    return torch.where(pad, torch.full_like(out, -1), out)


def _tie_heavy(rows, width, g):
    """bf16-rounded scores with +-0 and NaNs of either sign mixed in."""
    x = torch.randn(rows, width, generator=g, device="cuda").to(torch.bfloat16).float()
    z = torch.rand(rows, width, generator=g, device="cuda")
    x = torch.where(z < 0.02, torch.zeros_like(x), x)
    x = torch.where((z >= 0.02) & (z < 0.04), -torch.zeros_like(x), x)
    nan = torch.full_like(x, float("nan"))
    x = torch.where((z >= 0.04) & (z < 0.042), nan, x)
    return torch.where((z >= 0.042) & (z < 0.044), -nan, x)


def _sampled_stable(x, rs, re, k, values=False, nan_high=False):
    """The entry's stable mode, its outputs followed by guard slots it must not
    touch."""
    rows, width = x.shape
    buf = torch.full((rows * k + 1024,), -7, dtype=torch.int32, device="cuda")
    vbuf = torch.full((rows * k + 1024,), 7.0, device="cuda") if values else None
    idx = buf[: rows * k].view(rows, k)
    val = vbuf[: rows * k].view(rows, k) if values else None
    aiter.top_k_per_row_prefill_sampled(
        x, rs, re, idx, val, rows, width, 1, k, nan_high=nan_high, stable=True
    )
    assert bool((buf[rows * k :] == -7).all()), "an index written past rows * k"
    if values:
        assert bool((vbuf[rows * k :] == 7.0).all()), "a value written past rows * k"
    return idx, val


def _per_row_stable(x, rs, re, k, flydsl):
    rows, width = x.shape
    idx = torch.empty(rows, k, dtype=torch.int32, device="cuda")
    with mock.patch.object(T, "_FLYDSL_TOPK_PREFILL_DISABLED", not flydsl):
        T.top_k_per_row_prefill(x, rs, re, idx, None, rows, width, 1, k, stable=True)
    return idx


def test_sampled_stable_contract():
    """`sampled`'s stable mode gives exactly what the stable paths give:
    smallest-column ties, ascending columns, and the same answer for a row
    wherever it sits in a batch. By sign it is the HIP one-block kernel's NaN
    order, and with nan_high FlyDSL's and topk_select's tie='low': every NaN one
    value."""
    rows, N = 8, _SAMPLED_N
    if not aiter.topk_sampled_supports(rows, N, _SAMPLED_K):
        assert get_gfx() != "gfx950", "`sampled` has to serve this shape on gfx950"
        print("[sampled_stable] SKIP: `sampled` does not serve this shape here")
        return
    g = torch.Generator(device="cuda").manual_seed(3)
    for k in (T._SAMPLED_MIN_K, _SAMPLED_K):
        x = _tie_heavy(rows, N, g)
        lens = torch.tensor([N, N - 3, k, k - 5, 70001, 4099, N // 2, 1], device="cuda")
        rs = (torch.rand(rows, generator=g, device="cuda") * (N - lens + 1)).int()
        re = (rs + lens).int()

        idx, val = _sampled_stable(x, rs, re, k, values=True)
        assert torch.equal(idx, _stable_ref(x, rs, re, k, _sign_key)), f"k={k}: sign"
        assert torch.equal(idx, _per_row_stable(x, rs, re, k, False)), f"k={k}: HIP"
        want = torch.where(idx >= 0, x.gather(1, idx.clamp(min=0).long()), -torch.inf)
        assert torch.equal(val.view(torch.int32), want.view(torch.int32)), "values"
        idx = _sampled_stable(x, rs, re, k, nan_high=True)[0]
        ref = _stable_ref(x, rs, re, k, _nan_high_key)
        assert torch.equal(idx, ref), f"k={k}: nan_high"

        # Rows that fall back, their candidates past the cap: a few values, one
        # value, +-0 only, and zeros with k / 2 ones across the row. The fallback
        # emits them in column order, by chunks; only the last needs every chunk.
        few = torch.randint(0, 6, (rows, N), generator=g, device="cuda").float()
        zero = torch.zeros(rows, N, device="cuda")
        signs = torch.rand(rows, N, generator=g, device="cuda") < 0.5
        ones_at = torch.rand(rows, N, generator=g, device="cuda").argsort(dim=1)[
            :, : k // 2
        ]
        spread = zero.scatter(1, ones_at, 1.0)
        full = _bounds(rows, N)
        for name, xf in (
            ("few values", few),
            ("one value", torch.ones(rows, N, device="cuda")),
            ("+-0", torch.where(signs, zero, -zero)),
            ("ones across zeros", spread),
        ):
            for nan_high, key in ((False, _sign_key), (True, _nan_high_key)):
                got = _sampled_stable(xf, *full, k, nan_high=nan_high)[0]
                assert torch.equal(
                    got, _stable_ref(xf, *full, k, key)
                ), f"k={k}: fallback rows, {name}, nan_high={nan_high}"

        # Past one block a CU the launch carries no stable region (300 rows:
        # every wave a bitmap; 600: five of them).
        for m in (300, 600):
            xm = _tie_heavy(m, N, g)
            ln = torch.randint(1, N + 1, (m,), generator=g, device="cuda")
            sm = (torch.rand(m, generator=g, device="cuda") * (N - ln + 1)).int()
            em = (sm + ln).int()
            for nan_high, key in ((False, _sign_key), (True, _nan_high_key)):
                got = _sampled_stable(xm, sm, em, k, nan_high=nan_high)[0]
                assert torch.equal(
                    got, _stable_ref(xm, sm, em, k, key)
                ), f"k={k}: {m} rows, nan_high={nan_high}"
        assert torch.equal(idx, _per_row_stable(x, rs, re, k, True)), f"k={k}: FlyDSL"

        with _use_sampled(True):
            assert (
                S._choose(rows, N, N, k, 64, False, "low", False, True, 0, True)
                == "sampled"
            ), f"k={k}: tie='low' must exercise `sampled`"
            got = aiter.topk_select(x, k, tie="low")[1]
        full = _bounds(rows, N)
        assert torch.equal(
            got, _stable_ref(x, *full, k, _nan_high_key)
        ), f"k={k}: tie='low'"

        # One row, three batch sizes, first and last place: one answer.
        probe = x[3:4]
        outs = []
        with _use_sampled(True):
            for m in (1, 5, 33):
                for pos in (0, m - 1):
                    b = torch.randn(m, N, generator=g, device="cuda")
                    b[pos] = probe[0]
                    s, e = _bounds(m, N)
                    idx = _sampled_stable(b, s, e, k)[0]
                    sel = aiter.topk_select(b, k, tie="low")[1]
                    outs.append((idx[pos], sel[pos]))
        for a, b in outs[1:]:
            assert torch.equal(a, outs[0][0]) and torch.equal(
                b, outs[0][1]
            ), f"k={k}: a row's answer moved with its batch"

    # tie='low' takes -0.0 and +0.0 as one value on `stream`, and `sampled`
    # does not, so it stands in for `decode` only; `deterministic` promises no
    # direction and takes it on both. Neither takes it past
    # _SAMPLED_STABLE_MAX_PITCH.
    wide = 2 * S._SAMPLED_STABLE_MAX_PITCH
    with _use_sampled(True):
        for m, n, other in ((8, N, "decode"), (128, N, "stream"), (8, wide, None)):
            args = (m, n, n, T._SAMPLED_MIN_K, 64, False)
            low = S._choose(*args, "low", False, True, 0, True)
            det = S._choose(*args, None, True, True, 0, True)
            main_low = S._choose(*args, "low", False, True, 0, False)
            main_det = S._choose(*args, None, True, True, 0, False)
            tag = f"{m}x{n}"
            if other is None:
                assert S._choose(*args, None, False, True, 0, True) == "sampled", tag
                assert (low, det) == (main_low, main_det), f"{tag}: past the pitch"
                continue
            assert main_low == other, f"{tag}: tie='low' without `sampled`"
            assert low == ("sampled" if other == "decode" else other), f"{tag}: low"
            assert det == "sampled", f"{tag}: deterministic"
    print("[sampled_stable] PASS")


class _F32Bits(int):
    """A float32 bit pattern that must reach the device unchanged.

    A Python float is a double, and float32 to double quiets a signalling NaN,
    so these are written through an int32 view of the tensor, never as floats.
    """


def _f32_row_with_bits(row):
    """Build a [1, n] float32 CUDA tensor, writing `_F32Bits` entries bit-exact."""
    exact = [i for i, v in enumerate(row) if isinstance(v, _F32Bits)]
    logits = torch.tensor(
        [[0.0 if isinstance(v, _F32Bits) else v for v in row]],
        dtype=torch.float32,
        device="cuda",
    )
    bits = logits.view(torch.int32)
    for i in exact:
        pattern = int(row[i])
        bits[0, i] = pattern if pattern < 2**31 else pattern - 2**32
    got = bits[0, exact].tolist()
    want = [int(row[i]) - (2**32 if int(row[i]) >= 2**31 else 0) for i in exact]
    if got != want:
        raise AssertionError(
            f"device bits {[hex(g & 0xFFFFFFFF) for g in got]} "
            f"!= intended {[hex(w & 0xFFFFFFFF) for w in want]}"
        )
    return logits


def test_flydsl_decode_finite_only_drops_nonfinite():
    """finite_only keeps torch.isfinite columns. NaN and +inf stay unselected.

    The short row has one finite score, so the pack path writes that column
    and pads with -1, including when k covers the whole row. The ranked row
    has at least k finite scores, so the radix returns those and not the
    nonfinites. finite_only=False still ranks NaN above +inf.
    """
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        print("[finite-only] FlyDSL decode not served here; skipping")
        return
    torch.set_default_device("cuda:0")
    pos_inf = float("inf")
    neg_inf = float("-inf")
    qnan = _F32Bits(0x7FC00000)
    nnan = _F32Bits(0xFFC00000)
    snan = _F32Bits(0x7F800001)

    def run(row, k, finite_only):
        logits = _f32_row_with_bits(row)
        indices = torch.empty(1, k, dtype=torch.int32, device="cuda")
        flydsl_decode_host.flydsl_top_k_per_row_decode(
            logits,
            1,
            None,
            indices,
            1,
            logits.stride(0),
            1,
            k,
            finite_only=finite_only,
        )
        torch.cuda.synchronize()
        return indices[0].tolist()

    short = [pos_inf, qnan, 1.0, neg_inf, nnan, snan, neg_inf, neg_inf]
    got = run(short, 2, True)
    if got != [2, -1]:
        raise AssertionError(f"short finite_only k=2: {got}")
    got = run(short, 8, True)
    if got != [2, -1, -1, -1, -1, -1, -1, -1]:
        raise AssertionError(f"short finite_only k=8: {got}")

    ranked = [pos_inf, 4.0, qnan, 3.0, nnan, 2.0, neg_inf, 1.0]
    got = run(ranked, 2, True)
    if got != [1, 3]:
        raise AssertionError(f"ranked finite_only k=2: {got}")
    got = run(ranked, 4, True)
    if got != [1, 3, 5, 7]:
        raise AssertionError(f"ranked finite_only k=4: {got}")

    # k=1 so the winner is the single selected column. At k=2 both specials
    # are above the cutoff and the scatter writes them in column order.
    got = run([pos_inf, qnan, 1.0, neg_inf], 1, False)
    if got != [1]:
        raise AssertionError(f"default order, quiet NaN above +inf: {got}")
    got = run([nnan, pos_inf, 1.0, neg_inf], 1, False)
    if got != [0]:
        raise AssertionError(f"default order, negative NaN above +inf: {got}")
    got = run([pos_inf, qnan, 1.0, neg_inf], 1, True)
    if got != [2]:
        raise AssertionError(f"finite_only k=1 kept a nonfinite: {got}")
    print("[finite-only] PASS")


def _nonfinite_cycle(cols):
    """NaN of three bit patterns, +inf and -inf, chosen by column.

    Built from int32 bit patterns, never Python floats: a float is a double, and
    float32 to double quiets the signalling NaN.
    """
    patterns = (0x7FC00000, 0xFFC00000, 0x7F800001, 0x7F800000, 0xFF800000)
    signed = [p if p < 2**31 else p - 2**32 for p in patterns]
    bad = torch.tensor(signed, dtype=torch.int32, device="cuda").view(torch.float32)
    if [b & 0xFFFFFFFF for b in bad.view(torch.int32).tolist()] != list(patterns):
        raise AssertionError("nonfinite patterns did not reach the device bit-exact")
    return bad[cols % 5]


def _live_with_finite_count(length, n_finite, generator):
    """A live row of `length` columns with exactly n_finite finite scores.

    The finite scores are distinct (negative ones included, so they still beat
    -inf) and below 1e4. They sit at random columns. Every other column is NaN
    of three bit patterns, +inf or -inf.
    """
    if n_finite > length:
        raise AssertionError(f"{n_finite} finites do not fit in row {length}")
    order = torch.randperm(length, device="cuda", generator=generator)
    finite = torch.zeros(length, dtype=torch.bool, device="cuda")
    finite[order[:n_finite]] = True
    scores = torch.randperm(length, device="cuda", generator=generator)
    scores = scores.to(torch.float32) * 0.25 - 50.0
    return torch.where(
        finite, scores, _nonfinite_cycle(torch.arange(length, device="cuda"))
    )


def _check_finite_only_row(name, got, live, top_k):
    """got is one row of indices. live is the row's live prefix.

    Fewer than k finite scores: those columns in column order, then -1. Otherwise
    the selected set is torch.topk's on the live prefix with nonfinites at -inf.
    Returns the finite count.
    """
    finite = torch.isfinite(live)
    cols = finite.nonzero(as_tuple=False).flatten().tolist()
    got = got.tolist()
    if len(cols) < top_k:
        want = cols + [-1] * (top_k - len(cols))
        if got != want:
            raise AssertionError(
                f"{name}: {len(cols)} finites, k {top_k}, expected {want[:12]}, "
                f"got {got[:12]}"
            )
    else:
        ranked = torch.where(finite, live, torch.full_like(live, float("-inf")))
        want = ranked.topk(top_k).indices.tolist()
        if sorted(got) != sorted(want):
            raise AssertionError(
                f"{name}: {len(cols)} finites, k {top_k}, selected set differs: "
                f"missing {sorted(set(want) - set(got))[:8]}, "
                f"extra {sorted(set(got) - set(want))[:8]}"
            )
    return len(cols)


def test_flydsl_decode_finite_only_errors():
    """finite_only is rejected where the one-workgroup kernel cannot serve it.

    A row wider than _ONE_WORKGROUP_MAX_ROW_WIDTH, from the logits' width or
    from plane_width, and the adaptive backend each raise ValueError naming
    finite_only. Both are checked before any kernel is built. The support
    predicate refuses the wide rows up front, judged by plane_width as the
    wrapper does and not by the buffer's width.
    """
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        print("[finite-only-errors] FlyDSL decode not served here; skipping")
        return
    top_k = 512

    def expect_value_error(label, call):
        try:
            call()
        except ValueError as err:
            if "finite_only" not in str(err):
                raise AssertionError(f"{label}: message lacks finite_only: {err}")
            return
        raise AssertionError(f"{label}: expected ValueError, none raised")

    rows, width = 2, _ONE_WORKGROUP_MAX_ROW_WIDTH + 1
    logits = torch.zeros(rows, width, device="cuda")
    seq_lens = torch.full((rows,), width, dtype=torch.int32, device="cuda")
    indices = torch.empty(rows, top_k, dtype=torch.int32, device="cuda")
    expect_value_error(
        "wide row",
        lambda: flydsl_decode_host.flydsl_top_k_per_row_decode(
            logits,
            1,
            seq_lens,
            indices,
            rows,
            logits.stride(0),
            logits.stride(1),
            top_k,
            finite_only=True,
        ),
    )

    # A packed buffer is narrow, so the plane's width alone makes the row wide.
    flat = torch.zeros(4 * width, device="cuda")
    view = flat.as_strided((rows, flat.numel()), (0, 1))
    starts = torch.tensor([0, width], dtype=torch.int32, device="cuda")
    expect_value_error(
        "wide plane",
        lambda: flydsl_decode_host.flydsl_top_k_per_row_decode(
            view,
            1,
            seq_lens,
            indices,
            rows,
            0,
            1,
            top_k,
            row_starts=starts,
            plane_width=width,
            finite_only=True,
        ),
    )

    narrow = torch.zeros(rows, 4096, device="cuda")
    narrow_lens = torch.full((rows,), 4096, dtype=torch.int32, device="cuda")
    expect_value_error(
        "adaptive backend",
        lambda: flydsl_decode_host._decode_with_backend(
            narrow,
            1,
            narrow_lens,
            indices,
            rows,
            narrow.stride(0),
            narrow.stride(1),
            top_k,
            False,
            None,
            topk.BACKEND_ADAPTIVE,
            4096,
            finite_only=True,
        ),
    )

    # The support predicate answers for the same row width the wrapper uses, which
    # is plane_width for packed rows. Its buffer width disagrees with the plane's
    # in both directions below, so a predicate that read the buffer would be wrong
    # in each.
    limit = _ONE_WORKGROUP_MAX_ROW_WIDTH

    def expect_supported(label, want, got):
        if got != want:
            raise AssertionError(f"{label}: predicate returned {got}, expected {want}")

    def predicate(view, lens, stride0, stride1, plane_width=None, finite_only=True):
        return flydsl_decode_host.is_flydsl_top_k_per_row_decode_supported(
            view,
            1,
            lens,
            indices,
            rows,
            stride0,
            stride1,
            top_k,
            finite_only=finite_only,
            plane_width=plane_width,
        )

    expect_supported(
        "wide row", False, predicate(logits, seq_lens, logits.stride(0), 1)
    )
    expect_supported(
        "wide row without finite_only",
        True,
        predicate(logits, seq_lens, logits.stride(0), 1, finite_only=False),
    )

    short_lens = torch.full((rows,), 4096, dtype=torch.int32, device="cuda")
    short_flat = torch.zeros(4096, device="cuda")
    short_view = short_flat.as_strided((rows, short_flat.numel()), (0, 1))
    short_starts = torch.zeros(rows, dtype=torch.int32, device="cuda")
    # A narrow buffer holding a plane wider than the limit: the buffer's width
    # alone says supported, and the wrapper raises.
    expect_supported(
        "narrow buffer, wide plane",
        False,
        predicate(short_view, short_lens, 0, 1, plane_width=limit + 1),
    )
    expect_value_error(
        "narrow buffer, wide plane",
        lambda: flydsl_decode_host.flydsl_top_k_per_row_decode(
            short_view,
            1,
            short_lens,
            indices,
            rows,
            0,
            1,
            top_k,
            row_starts=short_starts,
            plane_width=limit + 1,
            finite_only=True,
        ),
    )
    expect_supported(
        "plane at the limit",
        True,
        predicate(short_view, short_lens, 0, 1, plane_width=limit),
    )
    expect_supported(
        "wide plane without finite_only",
        True,
        predicate(
            short_view, short_lens, 0, 1, plane_width=limit + 1, finite_only=False
        ),
    )

    # A wide buffer of narrow rows: the buffer's width says unsupported, and the
    # wrapper serves it.
    wide_flat = torch.zeros(4 * limit, device="cuda")
    wide_view = wide_flat.as_strided((rows, wide_flat.numel()), (0, 1))
    wide_starts = torch.tensor([0, 4096], dtype=torch.int32, device="cuda")
    expect_supported(
        "wide buffer, narrow plane",
        True,
        predicate(wide_view, short_lens, 0, 1, plane_width=4096),
    )
    flydsl_decode_host.flydsl_top_k_per_row_decode(
        wide_view,
        1,
        short_lens,
        indices,
        rows,
        0,
        1,
        top_k,
        row_starts=wide_starts,
        plane_width=4096,
        finite_only=True,
    )
    torch.cuda.synchronize()
    print("[finite-only-errors] PASS")


def test_flydsl_decode_finite_only_packed():
    """finite_only on rows read from a flat buffer through row_starts.

    Rows are NaN, +inf and -inf mixed with distinct finite scores, in a plane
    20000 wide. The flat buffer's gaps hold 1e4, above every finite score, so a
    read past a row's end selects it. A row with fewer than k finites returns
    them in column order, then -1. A row with more than k returns torch.topk's
    set with nonfinites at -inf.
    """
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        print("[finite-only-packed] FlyDSL decode not served here; skipping")
        return
    plane = _ONE_WORKGROUP_MAX_ROW_WIDTH
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    for top_k in (512, 2048):
        # (row end, finite count): short, one under k, one over k, long.
        specs = [
            (5, 2),
            (300, 7),
            (top_k + 700, top_k - 1),
            (3 * top_k, top_k + 1),
            (9001, 2 * top_k + 5),
            (plane, 6 * top_k),
        ]
        rows = len(specs)
        row_ends = torch.tensor([n for n, _ in specs], dtype=torch.int32, device="cuda")
        lives = [_live_with_finite_count(n, f, generator) for n, f in specs]
        logits = torch.full((rows, plane), 1.0e9, device="cuda")
        for r, live in enumerate(lives):
            logits[r, : live.numel()] = live
        flat, starts = pack_rows(logits, row_ends)
        view = flat.as_strided((rows, flat.numel()), (0, 1))
        indices = torch.full((rows, top_k), -2, dtype=torch.int32, device="cuda")
        flydsl_decode_host.flydsl_top_k_per_row_decode(
            view,
            1,
            row_ends,
            indices,
            rows,
            0,
            1,
            top_k,
            row_starts=starts,
            plane_width=plane,
            finite_only=True,
        )
        torch.cuda.synchronize()
        counts = [
            _check_finite_only_row(f"packed k={top_k} row {r}", indices[r], live, top_k)
            for r, live in enumerate(lives)
        ]
        if not (min(counts) < top_k < max(counts)):
            raise AssertionError(f"packed rows do not straddle k {top_k}: {counts}")
    print("[finite-only-packed] PASS")


def test_flydsl_decode_finite_only_next_n():
    """finite_only with next_n > 1: each sequence owns next_n rows.

    Slot s of a sequence of length L ends at L - next_n + s + 1, so the slots
    share one score row and differ in how much of it is live. The columns past a
    row's end hold 1e9, which a read that ignores the row's end selects. Each
    row is compared with a torch reference on its live prefix alone.
    """
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        print("[finite-only-next-n] FlyDSL decode not served here; skipping")
        return
    width = _ONE_WORKGROUP_MAX_ROW_WIDTH
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1)
    for top_k in (512, 2048):
        for next_n in (2, 4):
            # (sequence length, finite count of the full row)
            specs = [
                (next_n + 2, 3),
                (top_k + 300, top_k - 2),
                (top_k + 300, top_k + 2),
                (3 * top_k + 7, top_k + 50),
                (13001, 5),
                (width, 7 * top_k // 2),
            ]
            batch = len(specs)
            rows = batch * next_n
            seq_lens = torch.tensor(
                [n for n, _ in specs], dtype=torch.int32, device="cuda"
            )
            slot = torch.arange(rows, dtype=torch.int32, device="cuda") % next_n
            row_ends = seq_lens.repeat_interleave(next_n) - next_n + slot + 1
            logits = torch.full((rows, width), 1.0e9, device="cuda")
            for seq, (n, f) in enumerate(specs):
                base = _live_with_finite_count(n, f, generator)
                for s in range(next_n):
                    end = n - next_n + s + 1
                    logits[seq * next_n + s, :end] = base[:end]
            indices = torch.full((rows, top_k), -2, dtype=torch.int32, device="cuda")
            flydsl_decode_host.flydsl_top_k_per_row_decode(
                logits,
                next_n,
                seq_lens,
                indices,
                rows,
                logits.stride(0),
                logits.stride(1),
                top_k,
                finite_only=True,
            )
            torch.cuda.synchronize()
            ends = row_ends.tolist()
            counts = [
                _check_finite_only_row(
                    f"next_n={next_n} k={top_k} row {r} (end {ends[r]})",
                    indices[r],
                    logits[r, : ends[r]],
                    top_k,
                )
                for r in range(rows)
            ]
            if not (min(counts) < top_k < max(counts)):
                raise AssertionError(
                    f"next_n={next_n} rows do not straddle k {top_k}: {counts}"
                )
    print("[finite-only-next-n] PASS")


def test_flydsl_decode_compact_long_row():
    """The compact build keeps a short candidate list and falls back past it.

    Each row is a few vectors past ``_COMPACT_MIN_ROW``. The tied row and the
    ranked row stay within ``_COMPACT_LIMIT`` candidates, so they take the
    compact passes. The overflow row has one more, so the same build finishes
    on the full row. k is 512, the indexer block budget. Higher scores sit at
    lower columns, which is the column order the stable scatter writes.

    The live row runs through the band the gate opens: exactly
    ``_COMPACT_MIN_ROW`` (which keeps the full passes), one past it with a tail
    short of a vector, a vector-aligned row, and the L=81920 and 98304 QSA
    rows. The buffer is vector-aligned and holds a huge finite score past the
    live row, so a read that ignores the row length selects it.
    """
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        print("[compact] FlyDSL decode not served here; skipping")
        return
    torch.set_default_device("cuda:0")
    k = 512
    tie_n = 600
    overflow_n = _COMPACT_LIMIT + 1
    arch = get_gfx_runtime()
    launcher = build_topk_per_row_decode_one_workgroup_module(
        k,
        wave_size=get_warp_size(arch),
        write_values=False,
        compact=True,
    )
    for row_len in (
        _COMPACT_MIN_ROW,
        _COMPACT_MIN_ROW + 1,
        _COMPACT_MIN_ROW + 4,
        20480,
        24576,
        32768,
    ):
        width = (row_len + 3) // 4 * 4
        if not k < tie_n <= _COMPACT_LIMIT < overflow_n < row_len:
            raise AssertionError(
                f"compact bounds do not separate the rows: row_len={row_len} "
                f"k={k} tie={tie_n} limit={_COMPACT_LIMIT} overflow={overflow_n}"
            )
        rows = 3
        logits = torch.zeros(rows, width, dtype=torch.float32, device="cuda")
        logits[:, row_len:] = 1.0e9
        logits[0, :tie_n] = 1.0
        base = row_len - k
        logits[1, base:row_len] = torch.arange(
            k, 0, -1, device="cuda", dtype=torch.float32
        )
        logits[2, :overflow_n] = 1.0
        row_ends = torch.full((rows,), row_len, dtype=torch.int32, device="cuda")
        indices = torch.full((rows, k), -2, dtype=torch.int32, device="cuda")
        run_topk_launcher(
            launcher,
            logits,
            row_ends,
            row_ends,
            indices,
            logits,
            width,
            1,
            int(logits.stride(0)),
            rows,
            torch.cuda.current_stream(),
        )
        torch.cuda.synchronize()
        expected = torch.tensor(
            [list(range(k)), list(range(base, row_len)), list(range(k))],
            dtype=torch.int32,
            device="cuda",
        )
        if not torch.equal(indices, expected):
            raise AssertionError(
                f"compact indices at row_len {row_len}:\n{indices.tolist()}"
            )
    print("[compact] PASS")


# (case, width, row_len, top_k). all_finite: the isfinite remap on a full row.
# sparse_pack: k-1 finite scores on a row longer than k (histogram, then
# finish_finite). short_pack: the live row is shorter than k, so the early
# finish_finite runs. The buffer stays at least k wide: the wrapper rejects
# k past the allocated width. Widths stay inside the one-workgroup band.
# These go through the public wrapper, which paged QSA also calls for a table of
# at most _ONE_WORKGROUP_MAX_ROW_WIDTH columns.
_FINITE_ONLY_SHAPES = (
    ("all_finite", 4096, 4096, 512),
    ("all_finite", 4096, 4096, 2048),
    ("all_finite", 16384, 16384, 512),
    ("all_finite", 16384, 16384, 2048),
    ("all_finite", 20000, 20000, 512),
    ("all_finite", 20000, 20000, 2048),
    ("sparse_pack", 16384, 16384, 512),
    ("short_pack", 4096, 64, 512),
)
# Row counts: one row, the 16-row MTP block, and the 64-row decode limit that
# paged QSA takes the one-workgroup kernel up to, plus 8 and 32.
_FINITE_ONLY_ROWS = (1, 8, 16, 32, 64)

# The same cases past the wrapper's width, which the wrapper rejects with
# finite_only. They build the one-workgroup module with compact=True and
# finite_only=True, the call qsa_paged makes for a row-bounded table, and
# time it against the same build with compact=False. mixed_*: NaN, +inf and
# -inf scattered through a row longer than _COMPACT_MIN_ROW, with n_high
# finite candidates in one first-pass bucket (tight: k, at_limit:
# _COMPACT_LIMIT, overflow: one past it, so the compact build finishes on
# the full row). A row_len below width is the QSA padded table: the buffer
# past row_len holds a huge finite score.
_FINITE_ONLY_WIDE_SHAPES = (
    ("all_finite", 32768, 32768, 512),
    ("sparse_pack", 32768, 32768, 512),
    ("mixed_tight", 32768, 32768, 512),
    ("mixed_at_limit", 32768, 32768, 512),
    ("mixed_overflow", 32768, 32768, 512),
    ("mixed_tight", 65536, 32768, 512),
    ("mixed_at_limit", 65536, 32768, 512),
    ("mixed_tight", 32768, 32768, 2048),
    ("mixed_at_limit", 32768, 32768, 2048),
    # The band past the gate: a row one past it in an aligned buffer, the
    # QSA shapes at L=81920 and 98304, and a padded table around a 24576 row.
    ("mixed_tight", 20004, 20001, 512),
    ("mixed_at_limit", 20004, 20001, 512),
    ("mixed_tight", 20480, 20480, 512),
    ("mixed_tight", 24576, 24576, 512),
    ("mixed_at_limit", 24576, 24576, 512),
    ("mixed_overflow", 24576, 24576, 512),
    ("mixed_tight", 32768, 24576, 512),
    ("mixed_at_limit", 32768, 24576, 512),
    # QSA at L=256k and 512k: rows past 32768 take finite_only with compact.
    ("mixed_tight", 65536, 65536, 512),
    ("mixed_at_limit", 65536, 65536, 512),
    ("mixed_tight", 131072, 131072, 512),
    ("mixed_at_limit", 131072, 131072, 512),
)


def _mixed_n_high(case, top_k):
    return {
        "mixed_tight": top_k,
        "mixed_at_limit": _COMPACT_LIMIT,
        "mixed_overflow": _COMPACT_LIMIT + 1,
    }[case]


# Every non-candidate score is random filler in [0, _COMPACT_FILLER), below all
# candidates and spread over many first-pass buckets. QSA's real scores are
# continuous: on them the full build takes 33-34 us at 32768 columns, as it does
# on this filler, while a constant filler takes 58 us.
_COMPACT_FILLER = 100.0

# n_high scores above the filler, so the first-threshold candidate count is
# n_high. tight and at_limit stay within _COMPACT_LIMIT; overflow is one past
# it and both builds finish on the full row. Widths are past _COMPACT_MIN_ROW,
# which the public wrapper never hands to this kernel.
# Rows between _COMPACT_MIN_ROW and 32768 are the band just past the gate: paged
# QSA reaches it at L=81920 (20480 columns) to L=131072. k is 512 there, the
# indexer block budget, so only k=512 is swept. 20004 is the first vector-aligned
# width past the gate. Each width stays a multiple of 4: the buffer rows are
# vector loads, as QSA's page-aligned score rows are.
_COMPACT_BAND_WIDTHS = (_COMPACT_MIN_ROW + 4, 20480, 24576, 28672)
_COMPACT_SHAPES = (
    tuple(
        (distribution, width, top_k, n_high)
        for width in (32768, 65536, 131072)
        for top_k in (512, 2048)
        for distribution, n_high in (("tight", top_k), ("at_limit", _COMPACT_LIMIT))
    )
    + tuple(("overflow", 32768, top_k, _COMPACT_LIMIT + 1) for top_k in (512, 2048))
    + tuple(
        (distribution, width, 512, n_high)
        for width in _COMPACT_BAND_WIDTHS
        for distribution, n_high in (("tight", 512), ("at_limit", _COMPACT_LIMIT))
    )
    + tuple(("overflow", width, 512, _COMPACT_LIMIT + 1) for width in (24576,))
)
_COMPACT_ROWS = _FINITE_ONLY_ROWS
# (placement, highs). contiguous_tied: the candidates are one run of equal
# scores from a per-row start, the control. scattered_tied: equal scores at
# random columns, so the kernel's column-order tie-break picks the lowest
# candidate columns out of order in memory. scattered_distinct: distinct
# scores at random columns, which exercises the second and third radix passes
# and is the closest to real indexer scores.
_COMPACT_LAYOUTS = (
    ("contiguous", "tied"),
    ("scattered", "tied"),
    ("scattered", "distinct"),
)


def _selection_traffic(logits, indices, values, row_len):
    """Shared roofline: one key classification per live score, one read of
    that span, and the index write. Value writes count only when the build
    stores them. The full path rereads the row for the later passes; compact
    rereads it once into LDS. Both candidates use this count so the columns
    compare.
    """
    rows = logits.shape[0]
    flops = rows * row_len
    nbytes = rows * row_len * logits.element_size()
    nbytes += indices.numel() * indices.element_size()
    if values is not None:
        nbytes += values.numel() * values.element_size()
    return flops, nbytes


def _check_exact(name, ref, got):
    err = checkAllclose(
        ref.to(dtypes.fp32),
        got.to(dtypes.fp32),
        rtol=0,
        atol=0,
        tol_err_ratio=0,
        msg=f"{name}: ",
    )
    assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
    return err


def _emit_summary(title, rows):
    frame = pd.DataFrame(rows)
    text = frame.to_markdown(index=False)
    aiter.logger.info("%s summary (markdown):\n%s", title, text)
    print(f"[{title}] PASS")


def _pack_logits(num_rows, width, row_len, n_finite):
    """NaN, +inf and -inf in the live prefix, plus n_finite finite scores.

    The finite columns are not a prefix and shift by row. Column 0 is +inf,
    column 1 is -inf, and the middle of the live row is +inf. Past row_len
    the buffer holds a huge finite score, so a read that ignores the length
    selects it.
    """
    live = torch.full((num_rows, row_len), float("nan"), device="cuda")
    live[:, 0] = float("inf")
    live[:, 1] = float("-inf")
    live[:, row_len // 2] = float("inf")
    blocked = torch.zeros(row_len, dtype=torch.bool, device="cuda")
    blocked[0] = True
    blocked[1] = True
    blocked[row_len // 2] = True
    pool = (~blocked).nonzero(as_tuple=False).flatten()
    if n_finite > int(pool.numel()):
        raise AssertionError(f"{n_finite} finites do not fit in row {row_len}")
    for row in range(num_rows):
        shift = row % int(pool.numel())
        cols = torch.sort(torch.cat((pool[shift:], pool[:shift]))[:n_finite]).values
        live[row, cols] = torch.arange(
            1, n_finite + 1, device="cuda", dtype=torch.float32
        )
    if row_len == width:
        return live
    logits = torch.full((num_rows, width), 1.0e9, device="cuda")
    logits[:, :row_len] = live
    return logits


def _mixed_logits(num_rows, width, row_len, n_high):
    """NaN, +inf, -inf and random filler in the live prefix, plus n_high highs.

    The nonfinite columns repeat on every row and cover about a third of it.
    The other columns are random finite filler in [0, _COMPACT_FILLER), below
    every high and spread over many first-pass buckets, as real scores are.
    Constant filler puts the whole row in one bucket and slows the first pass
    by about 40%. Each row scatters its n_high highs over the finite columns:
    distinct values 2048 + j/16, all inside one first-pass bucket, so the first
    threshold's candidate count is n_high. finite_only sends the nonfinites to
    -inf's bucket, so they are never candidates. Past row_len the buffer holds
    a huge finite score, so a read that ignores the length selects it.
    Returns the logits and the finite count of a row.
    """
    cols = torch.arange(row_len, device="cuda")
    pattern = torch.zeros(row_len, device="cuda")
    pattern[cols % 13 == 8] = float("-inf")
    pattern[cols % 11 == 5] = float("inf")
    pattern[cols % 7 == 3] = float("nan")
    pool = torch.isfinite(pattern).nonzero(as_tuple=False).flatten()
    if n_high > int(pool.numel()) or n_high > 8192:
        raise AssertionError(f"{n_high} highs do not fit in row {row_len}")
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    filler = (
        torch.rand(num_rows, row_len, generator=generator, device="cuda")
        * _COMPACT_FILLER
    )
    live = torch.where(torch.isfinite(pattern), filler, pattern)
    for row in range(num_rows):
        order = torch.randperm(int(pool.numel()), generator=generator, device="cuda")
        high_cols = pool[order[:n_high]]
        rank = torch.randperm(n_high, generator=generator, device="cuda")
        live[row, high_cols] = 2048.0 + rank.to(torch.float32) / 16.0
    if row_len == width:
        return live, int(pool.numel())
    logits = torch.full((num_rows, width), 1.0e9, device="cuda")
    logits[:, :row_len] = live
    return logits, int(pool.numel())


def _ranked_logits(num_rows, width):
    """Distinct finite scores, a different permutation on every row."""
    logits = torch.empty(num_rows, width, device="cuda", dtype=torch.float32)
    for row in range(num_rows):
        logits[row] = torch.randperm(width, device="cuda") + row * width
    return logits


def _finite_reference(logits, top_k, case, row_len):
    live = logits[:, :row_len]
    if case == "all_finite" or case.startswith("mixed_"):
        ranked = torch.where(
            torch.isfinite(live), live, torch.full_like(live, -torch.inf)
        )
        values, indices = torch.topk(ranked, top_k, dim=-1)
        return indices.to(torch.int32), values
    rows = live.shape[0]
    ref_idx = torch.full((rows, top_k), -1, dtype=torch.int32, device=live.device)
    ref_vals = torch.full((rows, top_k), float("-inf"), device=live.device)
    for row in range(rows):
        cols = torch.isfinite(live[row]).nonzero(as_tuple=False).flatten()
        n = min(top_k, int(cols.numel()))
        ref_idx[row, :n] = cols[:n].to(torch.int32)
        ref_vals[row, :n] = live[row, cols[:n]]
    return ref_idx, ref_vals


@benchmark()
def test_flydsl_decode_finite_only(num_rows, width, row_len, top_k, case, write_values):
    """finite_only through the call QSA makes for the row's width.

    Up to _ONE_WORKGROUP_MAX_ROW_WIDTH columns that is
    flydsl_top_k_per_row_decode, as topk_select and qsa_paged call it, with
    next_n 1 and seq_lens row_len. Past it the wrapper rejects finite_only, so
    the one-workgroup module is built with compact=True and finite_only=True
    and launched with row_len as row_starts and row_ends, as qsa_paged does for
    a row-bounded table. That build is timed against compact=False.
    all_finite and mixed_* compare the selected set: the scatter writes
    radix-group column order, which is not torch.topk's value order. The pack
    cases compare indices in column order, then -1.
    """
    torch.set_default_device("cuda:0")
    wide = width > _ONE_WORKGROUP_MAX_ROW_WIDTH
    if row_len > width or top_k > width:
        raise AssertionError(f"row_len {row_len} k {top_k} width {width}")
    if case == "short_pack":
        if row_len > top_k:
            raise AssertionError(f"short_pack row {row_len} exceeds k {top_k}")
        n_finite = 3
    elif case == "sparse_pack":
        if row_len != width or top_k >= row_len:
            raise AssertionError(f"sparse_pack row {row_len} k {top_k} width {width}")
        n_finite = top_k - 1
    elif case == "all_finite":
        if row_len != width or top_k >= row_len:
            raise AssertionError(f"all_finite row {row_len} k {top_k} width {width}")
        n_finite = row_len
    elif case in ("mixed_tight", "mixed_at_limit", "mixed_overflow"):
        if not wide or row_len <= _COMPACT_MIN_ROW:
            raise AssertionError(
                f"{case} needs a row past {_COMPACT_MIN_ROW}, got {row_len} in {width}"
            )
        n_high = _mixed_n_high(case, top_k)
        if n_high < top_k:
            raise AssertionError(f"{case} has {n_high} highs for k {top_k}")
        if (case == "mixed_overflow") != (n_high > _COMPACT_LIMIT):
            raise AssertionError(f"{case} candidate count {n_high}")
        logits, n_finite = _mixed_logits(num_rows, width, row_len, n_high)
    else:
        raise AssertionError(f"unknown finite_only case {case}")

    selects_set = case == "all_finite" or case.startswith("mixed_")
    if case == "all_finite":
        logits = _ranked_logits(num_rows, width)
    elif not case.startswith("mixed_"):
        logits = _pack_logits(num_rows, width, row_len, n_finite)
    live = logits[:, :row_len]
    finite_per_row = torch.isfinite(live).sum(dim=1)
    if not torch.equal(finite_per_row, finite_per_row[0].expand_as(finite_per_row)):
        raise AssertionError("finite counts differ across rows")
    if int(finite_per_row[0].item()) != n_finite:
        raise AssertionError(f"expected {n_finite} finites, got {finite_per_row[0]}")
    if case != "all_finite":
        if not bool(torch.isposinf(logits).any() and torch.isneginf(logits).any()):
            raise AssertionError("row is missing an infinity")
        if not bool(torch.isnan(logits).any()):
            raise AssertionError("row is missing a NaN")
    if case.startswith("mixed_"):
        highs = (torch.isfinite(live) & (live >= 2048.0)).sum(dim=1)
        if not bool((highs == n_high).all()):
            raise AssertionError(f"expected {n_high} highs per row, got {highs}")
    elif case != "all_finite" and n_finite >= top_k:
        raise AssertionError("pack row has a full top-k of finite scores")

    ref_idx, ref_vals = _finite_reference(logits, top_k, case, row_len)
    seq_lens = torch.full((num_rows,), row_len, dtype=torch.int32, device="cuda")
    # default ranks NaN above +inf, so it is not a finite_only result. Past
    # the wrapper's width the modes are the two builds of the module.
    if wide:
        modes = (("compact", True), ("full", False))
    elif case == "all_finite":
        modes = (("default", False), ("finite_only", True))
    else:
        modes = (("finite_only", True),)

    ret = {"gfx": get_gfx_runtime()}
    for name, flag in modes:
        indices = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
        values = (
            torch.full((num_rows, top_k), float("nan"), device="cuda")
            if write_values
            else None
        )

        if wide:
            launcher = build_topk_per_row_decode_one_workgroup_module(
                top_k,
                wave_size=get_warp_size(get_gfx_runtime()),
                write_values=write_values,
                compact=flag,
                finite_only=True,
            )

            def run(logits, indices, values, launcher=launcher):
                run_topk_launcher(
                    launcher,
                    logits,
                    seq_lens,
                    seq_lens,
                    indices,
                    logits if values is None else values,
                    width,
                    1,
                    int(logits.stride(0)),
                    num_rows,
                    torch.cuda.current_stream(),
                )
                return indices, values

        else:

            def run(logits, indices, values, finite_only=flag):
                flydsl_decode_host.flydsl_top_k_per_row_decode(
                    logits,
                    1,
                    seq_lens,
                    indices,
                    num_rows,
                    int(logits.stride(0)),
                    int(logits.stride(1)),
                    top_k,
                    values=values,
                    arch=get_gfx_runtime(),
                    finite_only=finite_only,
                )
                return indices, values

        (got_idx, got_vals), us = run_perftest(run, logits, indices, values)
        if selects_set:
            got_cmp = torch.sort(got_idx, dim=1).values
            ref_cmp = torch.sort(ref_idx, dim=1).values
        else:
            got_cmp, ref_cmp = got_idx, ref_idx
        err = _check_exact(f"{name} indices", ref_cmp, got_cmp)
        if write_values:
            if selects_set:
                got_vals = torch.sort(got_vals, dim=1).values
                vals_ref = torch.sort(ref_vals, dim=1).values
            else:
                vals_ref = ref_vals
            _check_exact(f"{name} values", vals_ref, got_vals)
        flops, nbytes = _selection_traffic(logits, got_idx, got_vals, row_len)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def _compact_problem(num_rows, width, top_k, n_high, placement, highs):
    """n_high candidates per row over random filler, and the expected top-k.

    placement: contiguous is one run from a per-row column, scattered is a
    random set of columns. highs: tied is one value per row, 4096 + row, all
    inside one first-pass bucket; distinct is 2048 + j/16 for a random
    permutation j, also inside one bucket. Either way the first threshold's
    candidate count is n_high, because the filler is below 2048.

    The expected indices are the k selected columns in column order and the
    values at them. Tied candidates select the lowest columns; distinct ones
    select the k largest.
    """
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    logits = (
        torch.rand(num_rows, width, generator=generator, device="cuda")
        * _COMPACT_FILLER
    )
    ref_idx = torch.empty(num_rows, top_k, dtype=torch.int32, device="cuda")
    for row in range(num_rows):
        if placement == "contiguous":
            shift = row % 7
            if shift + n_high > width:
                raise AssertionError(f"spike of {n_high} at {shift} exceeds {width}")
            cols = torch.arange(shift, shift + n_high, device="cuda")
        elif placement == "scattered":
            perm = torch.randperm(width, generator=generator, device="cuda")
            cols = torch.sort(perm[:n_high]).values
        else:
            raise AssertionError(f"unknown compact placement {placement}")
        if highs == "tied":
            logits[row, cols] = 4096.0 + row
            ref_idx[row] = cols[:top_k].to(torch.int32)
        elif highs == "distinct":
            rank = torch.randperm(n_high, generator=generator, device="cuda")
            logits[row, cols] = 2048.0 + rank.to(torch.float32) / 16.0
            best = torch.topk(logits[row], top_k).indices
            ref_idx[row] = torch.sort(best).values.to(torch.int32)
        else:
            raise AssertionError(f"unknown compact highs {highs}")
    ref_vals = torch.gather(logits, 1, ref_idx.long())
    return logits, ref_idx, ref_vals


@benchmark()
def test_flydsl_decode_compact(
    num_rows, width, top_k, distribution, n_high, placement, highs, write_values
):
    """compact=True against the same one-workgroup build with compact=False.

    The wrapper never sets compact and does not launch this kernel past
    20000 columns, so both candidates call the builder. The candidate count is
    n_high; the filler below them is random, as real scores are. Tied
    candidates select the lowest columns, in column order. Distinct ones are
    compared by column, since the scatter writes them in radix-group order.
    Each written value must also equal the score at its written index.
    """
    torch.set_default_device("cuda:0")
    if width <= _COMPACT_MIN_ROW:
        raise AssertionError(f"compact needs a row longer than {_COMPACT_MIN_ROW}")
    if distribution == "tight":
        if n_high != top_k:
            raise AssertionError(f"tight candidate count {n_high} is not k {top_k}")
    elif distribution == "at_limit":
        if n_high != _COMPACT_LIMIT:
            raise AssertionError(f"at_limit candidate count {n_high}")
    elif distribution == "overflow":
        if n_high != _COMPACT_LIMIT + 1:
            raise AssertionError(f"overflow candidate count {n_high}")
    else:
        raise AssertionError(f"unknown compact distribution {distribution}")
    if not top_k <= n_high < width:
        raise AssertionError(f"k {top_k} candidates {n_high} width {width}")

    logits, ref_idx, ref_vals = _compact_problem(
        num_rows, width, top_k, n_high, placement, highs
    )
    # The candidates are the only scores of 2048 or more.
    candidates = (logits >= 2048.0).sum(dim=1)
    if not bool((candidates == n_high).all()):
        raise AssertionError(f"expected {n_high} candidates per row, got {candidates}")
    row_starts = torch.zeros(num_rows, dtype=torch.int32, device="cuda")
    row_ends = torch.full((num_rows,), width, dtype=torch.int32, device="cuda")
    wave_size = get_warp_size(get_gfx_runtime())
    ret = {"gfx": get_gfx_runtime()}
    for name, compact in (("full", False), ("compact", True)):
        indices = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
        values = (
            torch.full((num_rows, top_k), float("nan"), device="cuda")
            if write_values
            else None
        )
        launcher = build_topk_per_row_decode_one_workgroup_module(
            top_k,
            wave_size=wave_size,
            write_values=write_values,
            compact=compact,
        )

        def run(logits, indices, values, launcher=launcher):
            run_topk_launcher(
                launcher,
                logits,
                row_starts,
                row_ends,
                indices,
                logits if values is None else values,
                width,
                1,
                int(logits.stride(0)),
                num_rows,
                torch.cuda.current_stream(),
            )
            return indices, values

        (got_idx, got_vals), us = run_perftest(run, logits, indices, values)
        if highs == "tied":
            cmp_idx, cmp_vals = got_idx, got_vals
        else:
            order = torch.argsort(got_idx, dim=1)
            cmp_idx = torch.gather(got_idx, 1, order)
            cmp_vals = None if got_vals is None else torch.gather(got_vals, 1, order)
        err = _check_exact(f"{name} indices", ref_idx, cmp_idx)
        if write_values:
            _check_exact(f"{name} values", ref_vals, cmp_vals)
            # An unwritten slot still holds -2 or NaN, which this rejects.
            _check_exact(
                f"{name} value at index",
                torch.gather(logits, 1, got_idx.long().clamp(min=0)),
                got_vals,
            )
        flops, nbytes = _selection_traffic(logits, got_idx, got_vals, width)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


# (width, row_len) of the QSA indexer's score table in the compact band: L=81920
# to 524288 at compress ratio 4, and a padded table of 65536 columns around a
# 24576 or 32768 row. k is 512, the indexer block budget.
_QSA_LIKE_SHAPES = (
    (20480, 20480),
    (24576, 24576),
    (32768, 32768),
    (65536, 65536),
    (131072, 131072),
    (65536, 32768),
    (65536, 24576),
)
_QSA_LIKE_HEADS = 4
_QSA_LIKE_HEAD_DIM = 128


def _qsa_like_logits(num_rows, width, row_len):
    """Indexer scores as QSA computes them: ReLU-sum over heads of q . k_bar.

    q and k_bar are seeded normals rounded through bf16, scaled by
    head_dim ** -0.5. The scores are continuous with about 6% exact zeros
    (every head's dot negative), and no nonfinite column in the live row. Past
    row_len the buffer holds a huge finite score, so a read that ignores the
    length selects it.
    """
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    q = torch.randn(
        num_rows,
        _QSA_LIKE_HEADS,
        _QSA_LIKE_HEAD_DIM,
        generator=generator,
        device="cuda",
    ).to(dtypes.bf16)
    k_bar = torch.randn(
        row_len, _QSA_LIKE_HEAD_DIM, generator=generator, device="cuda"
    ).to(dtypes.bf16)
    dots = torch.einsum("mhd,nd->mhn", q.float(), k_bar.float())
    live = torch.relu(dots).sum(dim=1) * _QSA_LIKE_HEAD_DIM**-0.5
    if row_len == width:
        return live.contiguous()
    logits = torch.full((num_rows, width), 1.0e9, device="cuda")
    logits[:, :row_len] = live
    return logits


def _first_pass_candidates(live, top_k):
    """Per row: scores in or above the first-pass bucket of the k-th largest,
    and how many of those are strictly above it.

    This is the kernel's first radix pass: the 11 high bits of the ordered key.
    The compact path holds the first count, which must fit _COMPACT_LIMIT, and
    the second is the part that is already selected before the later passes.
    """
    bits = live.view(torch.int32)
    key = torch.where(bits < 0, ~bits, bits | torch.iinfo(torch.int32).min)
    bucket = (key >> 21) & 0x7FF
    kth = torch.topk(live, top_k, dim=1).values[:, -1:]
    kth_bits = kth.view(torch.int32)
    kth_key = torch.where(
        kth_bits < 0, ~kth_bits, kth_bits | torch.iinfo(torch.int32).min
    )
    kth_bucket = (kth_key >> 21) & 0x7FF
    return (bucket >= kth_bucket).sum(dim=1), (bucket > kth_bucket).sum(dim=1)


@benchmark()
def test_flydsl_decode_compact_qsa_like(num_rows, width, row_len, write_values):
    """compact=True against compact=False, both finite_only, on QSA-like scores.

    qsa_paged builds the one-workgroup module with compact=True and
    finite_only=True for a row-bounded table, so both candidates carry
    finite_only. The scores are what the QSA indexer produces, not planted
    candidates: the first-threshold candidates are mostly a few hundred to a
    couple of thousand, and some of them lie above the threshold bucket, the
    path the planted-bucket cases leave out. Each build is compared with
    torch.topk by the values at its selected columns (a boundary tie may pick
    either column), and the two builds must select the same columns.
    """
    torch.set_default_device("cuda:0")
    top_k = 512
    if row_len <= _COMPACT_MIN_ROW or row_len > width:
        raise AssertionError(f"row_len {row_len} width {width}")
    logits = _qsa_like_logits(num_rows, width, row_len)
    live = logits[:, :row_len]
    candidates, above = _first_pass_candidates(live, top_k)
    if int(candidates.max()) > _COMPACT_LIMIT:
        raise AssertionError(
            f"QSA-like candidates {candidates.tolist()} overflow {_COMPACT_LIMIT}"
        )
    # The planted cases have nothing above the threshold bucket. Some real row
    # must, or this case repeats them.
    if int(above.max()) == 0:
        raise AssertionError("no QSA-like row has candidates above the threshold")
    ref_vals = torch.topk(live, top_k, dim=1).values
    row_lens = torch.full((num_rows,), row_len, dtype=torch.int32, device="cuda")
    wave_size = get_warp_size(get_gfx_runtime())
    ret = {
        "gfx": get_gfx_runtime(),
        "candidates min": int(candidates.min()),
        "candidates max": int(candidates.max()),
        "above max": int(above.max()),
    }
    selected = {}
    for name, compact in (("full", False), ("compact", True)):
        indices = torch.full((num_rows, top_k), -2, dtype=torch.int32, device="cuda")
        values = (
            torch.full((num_rows, top_k), float("nan"), device="cuda")
            if write_values
            else None
        )
        launcher = build_topk_per_row_decode_one_workgroup_module(
            top_k,
            wave_size=wave_size,
            write_values=write_values,
            compact=compact,
            finite_only=True,
        )

        def run(logits, indices, values, launcher=launcher):
            run_topk_launcher(
                launcher,
                logits,
                row_lens,
                row_lens,
                indices,
                logits if values is None else values,
                width,
                1,
                int(logits.stride(0)),
                num_rows,
                torch.cuda.current_stream(),
            )
            return indices, values

        (got_idx, got_vals), us = run_perftest(run, logits, indices, values)
        if bool((got_idx < 0).any()) or bool((got_idx >= row_len).any()):
            raise AssertionError(f"{name}: index outside the live row")
        picked = torch.gather(logits, 1, got_idx.long())
        err = _check_exact(
            f"{name} values at indices",
            torch.sort(ref_vals, dim=1, descending=True).values,
            torch.sort(picked, dim=1, descending=True).values,
        )
        if write_values:
            _check_exact(f"{name} written values", picked, got_vals)
        selected[name] = torch.sort(got_idx, dim=1).values
        flops, nbytes = _selection_traffic(logits, got_idx, got_vals, row_len)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    builds_differ = bool((selected["full"] != selected["compact"]).any())
    ret["builds err"] = float(builds_differ)
    assert not builds_differ, (
        f"QSA-like rows={num_rows} width={width} row_len={row_len} "
        f"write_values={write_values}: full and compact builds selected "
        "different indices"
    )
    return ret


def test_flydsl_decode_compact_qsa_like_bench():
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        aiter.logger.warning(
            "QSA-like compact bench unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    _emit_summary(
        "flydsl decode compact qsa-like",
        [
            test_flydsl_decode_compact_qsa_like(num_rows, width, row_len, write_values)
            for (width, row_len), num_rows, write_values in itertools.product(
                _QSA_LIKE_SHAPES, _COMPACT_ROWS, (False, True)
            )
        ],
    )


def test_flydsl_decode_finite_only_bench():
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        aiter.logger.warning(
            "finite_only bench unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    _emit_summary(
        "flydsl decode finite_only",
        [
            test_flydsl_decode_finite_only(
                num_rows, width, row_len, top_k, case, write_values
            )
            for (case, width, row_len, top_k), num_rows, write_values in (
                itertools.product(
                    _FINITE_ONLY_SHAPES + _FINITE_ONLY_WIDE_SHAPES,
                    _FINITE_ONLY_ROWS,
                    (False, True),
                )
            )
        ],
    )


def test_flydsl_decode_compact_bench():
    if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
        aiter.logger.warning(
            "compact bench unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    _emit_summary(
        "flydsl decode compact",
        [
            test_flydsl_decode_compact(
                num_rows,
                width,
                top_k,
                distribution,
                n_high,
                placement,
                highs,
                write_values,
            )
            for (
                (distribution, width, top_k, n_high),
                num_rows,
                (placement, highs),
                write_values,
            ) in itertools.product(
                _COMPACT_SHAPES, _COMPACT_ROWS, _COMPACT_LAYOUTS, (False, True)
            )
        ],
    )


_REGRESSIONS = {
    "mb-workspace-reuse": test_mb_workspace_reuse,
    "flydsl-decode-split-reuse": test_flydsl_decode_split_reuse,
    "flydsl-decode-gates": test_flydsl_decode_gates,
    "flydsl-decode-stable-launch-forms": test_flydsl_decode_stable_launch_forms,
    "flydsl-one-block-long-rows": test_flydsl_one_block_long_rows,
    "finite-only": test_flydsl_decode_finite_only_drops_nonfinite,
    "finite-only-errors": test_flydsl_decode_finite_only_errors,
    "finite-only-packed": test_flydsl_decode_finite_only_packed,
    "finite-only-next-n": test_flydsl_decode_finite_only_next_n,
    "compact": test_flydsl_decode_compact_long_row,
    "sampled-routing": test_prefill_sampled_routing,
    "sampled-layout": test_sampled_layout_contract,
    "sampled-nan": test_sampled_nan_order,
    "sampled-overflow": test_sampled_overflow_all_equal,
    "sampled-per-device": test_sampled_eligibility_per_device,
    "sampled-stable": test_sampled_stable_contract,
}

# Benchmark sweeps: selectable with --regressions but not run by default.
_BENCHMARKS = {
    "finite-only-bench": test_flydsl_decode_finite_only_bench,
    "compact-bench": test_flydsl_decode_compact_bench,
    "compact-qsa-like-bench": test_flydsl_decode_compact_qsa_like_bench,
}

# CI runs `python3 <file>` with no arguments, so the defaults below stay small.
_FULL_MATRIX = {
    "context_len": [8, 128, 1024, 3072, 4096, 8192, 16384, 32768, 65536, 90000, 128000],
    "top_k": [512, 1024, 2048],
    "decode_batch_size": [4, 8, 16, 24],
    "next_n": [1, 2, 3, 4],
}


def build_parser():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-c",
        "--context_len",
        type=int,
        default=[8, 4096, 32768, 90000],
        nargs="+",
        help="""number of kv.
        e.g.: -c 64""",
    )

    parser.add_argument(
        "-k",
        "--top_k",
        type=int,
        default=[512, 2048],
        nargs="+",
        help="""top-k elements per row. The radix backend supports any positive
        int; the `_fast` ASM-kernel path only supports 2048 and is skipped
        for other values.
        e.g.: -k 512 1024 2048""",
    )

    parser.add_argument(
        "--num_prefix",
        type=int,
        default=[0],
        nargs="+",
        help="""top-k elements per row.
        e.g.: --num_prefix 8000 16000 24000 32000 40000 48000 56000""",
    )

    parser.add_argument(
        "--prefill_backend",
        type=str,
        default=["aiter"],
        choices=["aiter", "sampled"],
        nargs="+",
        help="""which prefill selector to measure: `aiter` for
        top_k_per_row_prefill, `sampled` for top_k_per_row_prefill_sampled. Pass
        both to get one summary table with a row per backend per shape.
        e.g.: --prefill_backend aiter sampled""",
    )

    parser.add_argument(
        "-b",
        "--decode_batch_size",
        type=int,
        default=[4],
        nargs="+",
        help="""decode_batch_size batch size.
        e.g.: -b 4""",
    )

    parser.add_argument(
        "-n",
        "--next_n",
        type=int,
        default=[1, 4],
        nargs="+",
        help="""next_n elements per sequence in a row.
        e.g.: -n 4""",
    )

    parser.add_argument(
        "-d",
        "--data_generation",
        type=str,
        default=["random"],
        choices=["random", "10LSBits", "mixed"],
        nargs="+",
        help="""Specify method for generating logits.
        e.g.: -d random""",
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="""run the full benchmark matrix; overrides -c, -k, -b and -n.""",
    )

    parser.add_argument(
        "--regressions",
        choices=list(_REGRESSIONS) + list(_BENCHMARKS),
        nargs="*",
        default=list(_REGRESSIONS),
        help=f"""Regression checks the `regressions` section runs.
        The benchmark sweeps ({", ".join(_BENCHMARKS)}) are not run by
        default; name them explicitly to run them.
        Pass --regressions with no values to skip them all.""",
    )
    parser.add_argument(
        "--sections",
        type=str,
        default=["regressions", "prefill", "decode", "adaptive"],
        choices=["regressions", "prefill", "decode", "adaptive"],
        nargs="+",
        help="""Which parts to run; all of them by default.
        e.g.: --sections adaptive""",
    )
    return parser


def run_prefill(args):
    # Ask each path which arches it serves rather than keeping a second copy
    # here: a copy drifts, and a test that drives a kernel production never
    # dispatches reports on something nobody runs.
    one_block_available = get_gfx() in _FLYDSL_TOPK_ONE_BLOCK_ARCHES
    df = []
    for data_generation in args.data_generation:
        for m in args.context_len:
            for k in args.top_k:
                for num_prefix in args.num_prefix:
                    for backend in args.prefill_backend:
                        # Both ways round, matching the decode loop: the value
                        # stores are a separate instantiation of the output
                        # kernels, so skipping one leaves half of them untested.
                        for write_values in (False, True):
                            ret = test_top_k_per_row_prefill(
                                m,
                                num_prefix,
                                k,
                                data_generation,
                                backend=backend,
                                write_values=write_values,
                            )
                            df.append(ret)
                    # Cover the one-block radix kernel directly, so a dispatch
                    # change cannot hide a kernel regression.
                    if not one_block_available:
                        continue
                    for stable in (False, True):
                        for write_values in (False, True):
                            ret = test_top_k_per_row_prefill(
                                m,
                                num_prefix,
                                k,
                                data_generation,
                                flydsl=True,
                                stable=stable,
                                write_values=write_values,
                            )
                            df.append(ret)

    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("topk_per_row_prefill summary (markdown):\n%s", df_md)
    assert df["all_close"].all(), f"topk_per_row_prefill mismatch:\n{df_md}"


def run_decode(args):
    flydsl_decode_available = get_gfx() in _FLYDSL_TOPK_DECODE_GATES
    df = []
    for data_generation in args.data_generation:
        for m in args.decode_batch_size:
            for ctx in args.context_len:
                for k in args.top_k:
                    for n in args.next_n:
                        for stable in (False, True):
                            for write_values in (False, True):
                                ret = test_top_k_per_row_decode(
                                    m,
                                    ctx,
                                    k,
                                    n,
                                    data_generation,
                                    stable=stable,
                                    write_values=write_values,
                                )
                                df.append(ret)
                                if flydsl_decode_available:
                                    # Ragged lengths only matter once some rows
                                    # are long enough to be split.
                                    for ragged in (
                                        (False, True) if ctx >= 65536 else (False,)
                                    ):
                                        ret = test_top_k_per_row_decode(
                                            m,
                                            ctx,
                                            k,
                                            n,
                                            data_generation,
                                            flydsl=True,
                                            stable=stable,
                                            write_values=write_values,
                                            ragged=ragged,
                                        )
                                        df.append(ret)
                            # `_fast` ASM kernel hardcodes k=2048 and is not stable.
                            if get_gfx() == "gfx942" and k == 2048 and not stable:
                                ret = test_top_k_per_row_decode(
                                    m,
                                    ctx,
                                    k,
                                    n,
                                    data_generation,
                                    fast=True,
                                )
                                df.append(ret)

    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("topk_per_row_decode summary (markdown):\n%s", df_md)
    assert df["all_close"].all(), f"topk_per_row_decode mismatch:\n{df_md}"


# Several cold runs of the section, and well inside CI's own job timeout.
_ADAPTIVE_TIMEOUT_S = 900


def run_adaptive():
    test_decode_bound_gate()
    test_decode_bound_rounds_up()
    test_decode_mixed_node()
    test_decode_cu_num_lowers_never_raises()
    test_decode_adaptive_two_gpus()
    test_adaptive_short_rows_padded()
    test_adaptive_row_pitch_past_int32()
    test_decode_row_starts_checked()
    test_decode_no_bound_skips_gate()
    test_decode_bound_below_one()
    card = (get_gfx_runtime(), get_cu_num_device(torch.cuda.current_device()))
    if card not in topk._ADAPTIVE_BANDS_BY_K_GROUP:
        aiter.logger.warning(
            "%s at %d CU carries no adaptive decode bands; bounded decode skipped",
            *card,
        )
        return
    # The table picks these shapes and k, not the command line: every band this
    # card ships runs once, at a corner small enough to allocate here.
    for name, next_n, run in (
        ("bounded", 1, test_top_k_per_row_decode_bounded),
        ("bounded graph", 1, test_top_k_per_row_decode_bounded_graph),
        (
            "bounded next_n=2",
            2,
            lambda m, n, k, s: test_top_k_per_row_decode_bounded(m, n, k, s, next_n=2),
        ),
        (
            "bounded packed",
            1,
            lambda m, n, k, s: test_top_k_per_row_decode_bounded(
                m, n, k, s, packed=True
            ),
        ),
        (
            "bounded packed next_n=2",
            2,
            lambda m, n, k, s: test_top_k_per_row_decode_bounded(
                m, n, k, s, next_n=2, packed=True
            ),
        ),
        (
            "bounded packed graph",
            1,
            lambda m, n, k, s: test_top_k_per_row_decode_bounded_graph(
                m, n, k, s, packed=True
            ),
        ),
    ):
        torch.manual_seed(0)
        df = pd.DataFrame([run(*c) for c in adaptive_band_cells(card, next_n)])
        df_md = df.to_markdown(index=False)
        aiter.logger.info("topk_per_row_decode %s summary (markdown):\n%s", name, df_md)
        assert df["all_close"].all(), f"topk_per_row_decode {name} mismatch:\n{df_md}"
        assert (
            df["backend"] == topk.BACKEND_ADAPTIVE
        ).all(), f"{name} decode left the adaptive kernel:\n{df_md}"
    # Band corners can be single-row; packing only matters once ragged rows sit at
    # different starts in one launch.
    torch.manual_seed(0)
    df = pd.DataFrame(
        [
            run(*cell, packed=True)
            for run in (
                test_top_k_per_row_decode_bounded,
                test_top_k_per_row_decode_bounded_graph,
            )
            for cell in adaptive_ragged_cells(card)
        ]
    )
    df_md = df.to_markdown(index=False)
    aiter.logger.info("topk_per_row_decode packed rows summary (markdown):\n%s", df_md)
    assert df["all_close"].all(), f"packed-row decode mismatch:\n{df_md}"
    assert (
        df["backend"] == topk.BACKEND_ADAPTIVE
    ).all(), f"packed-row decode left the adaptive kernel:\n{df_md}"
    # The short tier is unordered only, so it runs under the unstable bands.
    rows, context_len, top_k, _ = next(c for c in adaptive_band_cells(card) if not c[3])
    torch.manual_seed(0)
    df = pd.DataFrame(
        [
            test_top_k_per_row_decode_short_rows(rows, context_len, top_k, data)
            for data in ("planted", "random", "ties")
        ]
    )
    df_md = df.to_markdown(index=False)
    aiter.logger.info("topk_per_row_decode short rows summary (markdown):\n%s", df_md)
    assert df["all_close"].all(), f"short-row decode mismatch:\n{df_md}"
    assert (
        df["backend"] == topk.BACKEND_ADAPTIVE
    ).all(), f"short-row decode left the adaptive kernel:\n{df_md}"
    assert set("".join(df["exit_passes"])) == set(
        "123"
    ), f"short-row decode does not reach every radix pass exit:\n{df_md}"
    test_decode_bound_entry_points(card)
    test_adaptive_control_stays_zero(card)
    test_adaptive_control_per_capture(card)
    test_adaptive_control_concurrent_replays(card, stable=False)
    test_adaptive_control_concurrent_replays(card, stable=True)
    test_adaptive_forced_takeover(card)
    test_adaptive_scratch_reused(card)
    test_adaptive_scratch_poisoned(card)
    test_adaptive_scratch_two_streams(card)
    test_adaptive_plan(card)
    test_decode_validated_once(card)
    test_adaptive_row_past_width(card)
    test_adaptive_bound_below_rows(card)
    test_adaptive_nan_ranks_first(card)
    test_adaptive_nan_ties_stable(card)
    test_adaptive_ordered_early_stop(card)
    test_adaptive_compact_cells(card)


def main():
    args = build_parser().parse_args()
    if args.full:
        vars(args).update(_FULL_MATRIX)
    # The default regressions (not the benchmarks) run in CI via `python3 <file>`.
    if "regressions" in args.sections:
        for name in args.regressions:
            (_REGRESSIONS.get(name) or _BENCHMARKS[name])()
    if "prefill" in args.sections:
        run_prefill(args)
    if "decode" in args.sections:
        run_decode(args)
    if "adaptive" in args.sections:
        # A broken row barrier hangs rather than fails: dump where, then exit.
        faulthandler.dump_traceback_later(_ADAPTIVE_TIMEOUT_S, exit=True)
        try:
            run_adaptive()
        finally:
            faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
