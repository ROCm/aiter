# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MoE decode routing + expert sort in one launch (E 256, H 8192, top 8, sigmoid + correction bias, gfx950).

``moe_route_sort_decode`` takes ``x bf16 [M, 8192]`` (``M <= MAX_ROWS``), the gate in ``shuffle_gate``'s layout and
the fp32 correction bias, and writes in one launch the top-8 routing, the sort of one expert-parallel rank's 32
experts in the experts kernel's row blocks, and the MXFP8 rows (``kernels/moe_route_sort_decode.py``). A caller whose
experts launch would re-sort the top-8 takes the sort from here instead. Above ``MAX_ROWS`` rows callers keep their
own router.

Requirement, checked before every launch (``moe_route_sort_supported`` tells a caller ahead of time): a gfx950
device. The workgroups hand partials and routes to each other through memory, but no wait is unbounded: a waiter
that has polled ``SPIN_CAP`` times computes what it waits for itself (the same bits), so a launch completes with any
number of compute units free (a concurrent kernel, a CU mask, a compute partition); no co-residency is assumed.

Workspace: per (device, row tier) one buffer of GEMM partial slabs and published routes (0.3 MiB at 1-16 rows to
5 MiB at 257-288 rows; about 47 MiB per device once ``warm_up`` has made all 18 tiers) and 256 epoch words. It is
shared by every stream of the device, so calls on one device must not overlap: one stream at a time (graph replays
on one stream are ordered). Two streams calling it concurrently (for example two overlapped micro-batches) would
interleave their hand-offs and give wrong routes; nothing detects it.

Each row tier's compiled launch is cached once per process, not per device: call the op on one GPU per process (as
a serving worker does).
"""

import functools
import struct
from dataclasses import dataclass

import torch

from .kernels.moe_route_sort_decode import (
    FLAG_WORDS,
    MAX_M,
    NE,
    TOPK,
    E,
    H,
    compile_route_sort_decode,
    max_blocks,
    partial_bytes,
)
from .kernels.tensor_shim import _run_compiled

SUPPORTED_GFX = ("gfx950",)
MAX_ROWS = MAX_M


@functools.cache
def _device_limits(index: int) -> tuple[str, int]:
    """(gfx arch, compute units) of CUDA device ``index``."""
    props = torch.cuda.get_device_properties(index)
    return props.gcnArchName.split(":")[0], props.multi_processor_count


def _why_unsupported(n: int, device) -> str | None:
    """Why ``n`` rows cannot run on ``device``, or None: the arch (the gfx950 bf16 MFMA 16x16x32 and scaled fp8
    conversion). The CU count does not matter: the launch needs no workgroup to be co-resident with another.
    """
    arch, _ = _device_limits(device.index)
    if arch not in SUPPORTED_GFX:
        return f"gfx950 only; {device} is {arch}"
    return None


def moe_route_sort_supported(n: int = MAX_ROWS, device=None) -> bool:
    """True when ``moe_route_sort_decode`` runs ``n`` rows (default: every row count up to ``MAX_ROWS``) on
    ``device`` (default: the current CUDA device): a gfx950 device.
    """
    device = torch.device("cuda" if device is None else device)
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return 1 <= n <= MAX_ROWS and _why_unsupported(n, device) is None


def block_m_for(n: int) -> int:
    """Row block of the sort for ``n`` rows: 16 up to 256 rows, 32 above."""
    return 16 if n <= 256 else 32


def shuffle_gate(w: torch.Tensor) -> torch.Tensor:
    """The gate ``[256, 8192]`` bf16 in the kernel's layout [16-row fragment, 32-K step, lane, 8]
    (lane = 16 * (k // 8 % 4) + row % 16), as ``[256, 8192]``: a bit-exact permutation, made once at load.
    """
    assert tuple(w.shape) == (E, H) and w.dtype == torch.bfloat16
    return (
        w.view(E // 16, 16, H // 32, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view(E, H)
    )


@dataclass
class RouteSort:
    """One call's outputs: ``topk_weights`` fp32 / ``topk_ids`` int32 (global ids) ``[n, 8]``; the sort
    (``sorted_ids`` token | slot << 24, ``sorted_weights``, ``sorted_expert_ids`` per ``block_m`` block,
    ``num_valid_ids`` [1]; ``max_blocks(n, block_m) * block_m`` rows, of which only the first ``num_valid_ids``
    (and their ``num_valid_ids / block_m`` blocks) are written: a consumer bounds its blocks by ``num_valid_ids``);
    the MXFP8 rows (``codes`` e4m3 ``[n, 8192]`` uint8, ``scales`` e8m0 ``[n, 256]`` uint8).
    """

    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    sorted_ids: torch.Tensor
    sorted_weights: torch.Tensor
    sorted_expert_ids: torch.Tensor
    num_valid_ids: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor
    block_m: int


def make_outputs(n: int, device, block_m: int | None = None) -> RouteSort:
    """Output buffers of one ``n``-row call (allocate outside graph capture and reuse)."""
    bm = block_m or block_m_for(n)
    rows = max_blocks(n, bm) * bm
    i32, u8 = torch.int32, torch.uint8
    return RouteSort(
        torch.empty(n, TOPK, dtype=torch.float32, device=device),
        torch.empty(n, TOPK, dtype=i32, device=device),
        torch.empty(rows, dtype=i32, device=device),
        torch.empty(rows, dtype=torch.float32, device=device),
        torch.empty(rows // bm, dtype=i32, device=device),
        torch.empty(1, dtype=i32, device=device),
        torch.empty(n, H, dtype=u8, device=device),
        torch.empty(n, H // 32, dtype=u8, device=device),
        bm,
    )


# (device index, row tier) -> (partial slabs + published routes, epoch words). Per device, not per stream: one
# call at a time per device (graph capture runs on its own stream and replays in order).
_WORKSPACE: dict = {}


def _workspace(device, mt: int):
    key = (device.index, mt)
    ws = _WORKSPACE.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "moe_route_sort_decode: the first call of a row tier allocates its workspace; "
                "call warm_up() before graph capture"
            )
        # zero: the epochs before the first call, and partial / route words without its parity (1)
        ws = _WORKSPACE[key] = (
            torch.zeros(partial_bytes(mt), dtype=torch.uint8, device=device),
            torch.zeros(FLAG_WORDS, dtype=torch.int32, device=device),
        )
    return ws


def moe_route_sort_decode(
    x: torch.Tensor,
    gate: torch.Tensor,
    bias: torch.Tensor,
    routed_scaling_factor: float = 1.0,
    *,
    expert_offset: int = 0,
    out: RouteSort | None = None,
) -> RouteSort:
    """Routing, sort and MXFP8 rows of ``x`` bf16 ``[n, 8192]``, ``1 <= n <= MAX_ROWS``, for the 32 experts from
    ``expert_offset``: ``gate`` bf16 ``[256, 8192]`` in ``shuffle_gate``'s layout, ``bias`` fp32 ``[256]``.
    Deterministic for a given row count (not batch-invariant across row tiers), CUDA-graph safe after ``warm_up``;
    one call at a time per device, one device per process (see the module docstring).

    Raises ``ValueError`` for a bad input or ``out`` buffer and ``RuntimeError`` where the device cannot run it (not
    gfx950), before anything is launched.
    """
    if not (
        x.ndim == 2
        and x.shape[1] == H
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    ):
        raise ValueError("moe_route_sort_decode: x must be contiguous bf16 [n, 8192]")
    n = x.shape[0]
    if not 1 <= n <= MAX_ROWS:
        raise ValueError(f"moe_route_sort_decode: 1 <= n <= {MAX_ROWS}, got {n}")
    if not (
        tuple(gate.shape) == (E, H)
        and gate.dtype == torch.bfloat16
        and gate.is_contiguous()
    ):
        raise ValueError(
            "moe_route_sort_decode: gate must be contiguous bf16 [256, 8192] (shuffle_gate)"
        )
    if not (
        tuple(bias.shape) == (E,)
        and bias.dtype == torch.float32
        and bias.is_contiguous()
    ):
        raise ValueError("moe_route_sort_decode: bias must be contiguous fp32 [256]")
    if not 0 <= expert_offset <= E - NE:
        raise ValueError(
            f"moe_route_sort_decode: expert_offset in [0, {E - NE}], got {expert_offset}"
        )
    if not (x.device == gate.device == bias.device):
        raise ValueError("moe_route_sort_decode: x, gate and bias on one device")
    if out is not None:
        _check_out(out, n, x.device)
    if x.device.type != "cuda":
        raise ValueError(
            f"moe_route_sort_decode: x must be on a CUDA device, got {x.device}"
        )
    if out is None:
        out = make_outputs(n, x.device)
    why = _why_unsupported(n, x.device)
    if why is not None:
        raise RuntimeError(f"moe_route_sort_decode: {why}")
    bm = out.block_m
    rows = out.sorted_ids.numel()
    mt = (n + 15) // 16
    part, flags = _workspace(x.device, mt)
    scale = struct.unpack("<i", struct.pack("<f", float(routed_scaling_factor)))[0]
    with torch.cuda.device(x.device):
        _run_compiled(
            compile_route_sort_decode(mt, bm),
            x.data_ptr(),
            gate.data_ptr(),
            bias.data_ptr(),
            part.data_ptr(),
            flags.data_ptr(),
            out.codes.data_ptr(),
            out.scales.data_ptr(),
            out.topk_weights.data_ptr(),
            out.topk_ids.data_ptr(),
            out.sorted_ids.data_ptr(),
            out.sorted_weights.data_ptr(),
            out.sorted_expert_ids.data_ptr(),
            out.num_valid_ids.data_ptr(),
            n,
            expert_offset,
            scale,
            rows,
            torch.cuda.current_stream(x.device),
        )
    return out


def _check_out(out: RouteSort, n: int, device) -> None:
    """Every buffer the kernel writes by raw pointer has ``make_outputs(n, device, out.block_m)``'s shape and dtype,
    is contiguous and on ``device``."""
    bm = out.block_m
    if bm not in (16, 32):
        raise ValueError(
            f"moe_route_sort_decode: out.block_m must be 16 or 32, got {bm}"
        )
    rows = max_blocks(n, bm) * bm
    i32, u8 = torch.int32, torch.uint8
    want = {
        "topk_weights": ((n, TOPK), torch.float32),
        "topk_ids": ((n, TOPK), i32),
        "sorted_ids": ((rows,), i32),
        "sorted_weights": ((rows,), torch.float32),
        "sorted_expert_ids": ((rows // bm,), i32),
        "num_valid_ids": ((1,), i32),
        "codes": ((n, H), u8),
        "scales": ((n, H // 32), u8),
    }
    for name, (shape, dtype) in want.items():
        t = getattr(out, name)
        if not (
            isinstance(t, torch.Tensor)
            and tuple(t.shape) == shape
            and t.dtype == dtype
            and t.device == device
            and t.is_contiguous()
        ):
            raise ValueError(
                f"moe_route_sort_decode: out.{name} must be contiguous {dtype} {list(shape)} on {device} "
                f"(make_outputs({n}, ..., block_m={bm}))"
            )


def warm_up(gate: torch.Tensor, bias: torch.Tensor, rows=None) -> None:
    """Compile each row tier of ``rows`` (default: all 18) at its default ``block_m`` (``block_m_for``) and allocate
    the workspaces (before graph capture)."""
    rows = range(1, MAX_ROWS + 1, 16) if rows is None else rows
    sizes = {int(r) for r in rows if 1 <= int(r) <= MAX_ROWS}
    sizes |= {min(MAX_ROWS, 16 * ((r + 15) // 16)) for r in sizes}
    for n in sorted(sizes):
        moe_route_sort_decode(
            torch.zeros(n, H, dtype=torch.bfloat16, device=gate.device), gate, bias
        )
    torch.cuda.synchronize(gate.device)
