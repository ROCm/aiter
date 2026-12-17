# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL BF16 routes behind the public unified-attention entry point.

Validated scope: BF16 paged attention on gfx950 with the linear
``[blocks, page, kv_heads, dim]`` KV cache, the MiMo V2.6 attention geometry
(Q/K 192, V/output 128, 16 query heads per KV head), page sizes 64 and 128,
causal full attention and causal sliding windows. The KV cache may also be
float8_e4m3fn with per-tensor ``k_descale``/``v_descale``; queries and output
stay BF16. The scales are per tensor: the kernels read element 0, so
a scalar, a one-element tensor or a broadcast view of one is accepted and
anything addressing more than one element is declined rather than silently read
as a global scale. Give both or neither, since the Triton fallback reads its
descales only when both are present. Omitting them is 1.0. The caller owes a
finite positive ``softmax_scale * k_descale``: the kernels compare unscaled
maxima and pre-mask with ``-inf``, so a zero or negative K scale yields NaN
rather than the uniform attention the mathematics would give. Reading the value
here would synchronize on a device scalar, so that contract belongs to whoever
produces the scales.

- Uniform query length 1 to 8 per sequence (q holds ``num_seqs *
  max_seqlen_q`` rows; shorter sequences and padding follow ``cu_seqlens_q``),
  with or without sinks: the ping-pong decode kernel, planner and reducer.
  Without ``explicit``, batches below ``_MIN_AUTO_UNIFORM_WORK`` query tokens x
  KV heads x ``max_seqlen_k`` return None for Triton, which is faster there.
  Without sinks, a batch with
  one task slot per sequence instead runs the varlen launch below with one
  block per sequence, writing ``out`` directly.
- Other query lengths (prefill and mixed batches, without sinks): each
  sequence's queries split into blocks of 16 that run as pseudo-sequences of
  the ping-pong kernel, or of the optimized varlen kernel (below).
- Sliding windows, with or without sinks, any query lengths: one CTA per query
  block and KV head covers its window and writes ``out`` directly.

``unified_attention_flydsl`` returns ``None`` for anything else;
``flydsl_decline_reason`` names the first unsupported property.

The optimized varlen specialization (``unified_attention_varlen``) covers
BF16 or FP8 KV, page 128, one KV head, ``max_seqlen_k >= 4096``, a
direct-output plan and 256 CUs. ``AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED=0``
keeps the generic varlen kernel while leaving other FlyDSL routes enabled.
It writes unsplit blocks directly to ``out`` and reduces only split tail blocks.

With FP8 KV it widens V to BF16 (exact) but runs QK as scaled E4M3 MFMAs: Q is
scaled per row and split into two E4M3 terms, and K is read from LDS unwidened.
So this is not a quantize-the-cache-only path, and its accuracy is a property
of Q's distribution rather than of the cache: the two terms add mantissa and
not exponent range, so a row's components far below the one that sets its scale
reach neither term. The generic, window and decode routes instead widen both K
and V and keep Q in BF16, which is distribution-independent;
``AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED=0`` is the way to get that
precision for a model whose Q range exceeds what two terms carry.
``AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA=1`` instead takes one E4M3 Q term and
quantizes P to E4M3, running PV in E4M3 too. Both the default QK quantization
and that flag apply only to this specialization.

That flag is experimental and should not be enabled in serving yet. P is cast
to E4M3 with no per-row scale, so a probability far enough below its row's peak
leaves the numerator while the denominator, summed in FP32, keeps it. A row
that attends sharply over a long context loses the whole tail that way, even
when the tail carries most of its mass. An aggregate error figure over random
batches will not show this, because the rows it happens to are rare. Raising P
into range would need a lower rescale threshold for this path, which costs
rescales.

Hardware: every route accepts any gfx950 device, and the optimized
specialization additionally asks for 256 CUs. Correctness depends on the ISA,
not the SKU: plans read the device's CU count. Everything here, the FP8 routes
included, was developed and measured on one configuration, a full MI355X
(gfx950, 8 XCDs, 256 CUs, memory unpartitioned), which is the intended target.

A CU count is not a product identity, so that gate admits more than has been
validated. Full MI350X also has 256 CUs and takes the specialization unmeasured;
it is the same chip at a lower power cap and clock, so the schedule should hold,
but no number here was taken on one. Memory partition mode is not queried
anywhere, and a mode that changes cache bandwidth would change the tuning
without changing the gate. MI350P (4 XCDs, 128 CUs) and compute-partitioned
devices fall below 256 CUs and keep the generic varlen kernel, which is the
documented fallback. ``AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED=0`` keeps that
kernel everywhere and ``AITER_UNIFIED_ATTN_FLYDSL=0`` leaves FlyDSL entirely, so
an unvalidated configuration that regresses has two ways out. Deploying to a
configuration other than full MI355X should measure it first, or gate the route
on the device name rather than on the CU count.

Compilation: ``softmax_scale``, page size, KV dtype, sink dtype and the host
shapes that pick a route are compile-time constants, so each new combination
of them compiles (or loads) a kernel. Tensor dimensions and strides passed at
run time do not, unless they select a different one of those keys: a batch
that grows or sequences that lengthen reuse the kernel already built.

``max_seqlen_k`` is a trusted launch bound rather than a hint, in the same way
as the scales above: the host sizes the plan, the reducer's partition cap and
the workspace from it, while the plan on the device reads the actual
``seqused_k``. It must cover every sequence's length. Only the properties a
host can see are checked here -- that it fits the block table -- because
comparing it against ``seqused_k`` would synchronize on device memory.

Graph capture: first run an uncaptured call on the capture stream with the same
route-selecting host arguments as the call to capture. A larger workspace alone
is not enough: changes to ``max_seqlen_k``, batch/query geometry or direct-output
eligibility can select another kernel specialization. The uniform and varlen
routes record a GPU plan refresh from ``seqused_k`` on every call, and window
routes read it directly, so tensor lengths may change between replays up to the
captured ``max_seqlen_k``. Calls and replays sharing a workspace must not
overlap. Workspaces and compiled kernels persist until
``release_flydsl_resources``.
"""

from __future__ import annotations

import functools
import math
import os
import typing

import torch
from torch._subclasses.fake_tensor import is_fake

from aiter import logger
from aiter.jit.utils.lds_capacity import get_lds_capacity_bytes

__all__ = [
    "flydsl_decline_reason",
    "release_flydsl_resources",
    "unified_attention_flydsl",
]

_HEAD_DIM = 192
_VALUE_DIM = 128
_GQA = 16
_PAGE_SIZES = (64, 128)
_KV_DTYPES = {torch.bfloat16: "bf16", torch.float8_e4m3fn: "fp8"}
_MAX_QUERY_LENGTH = 8
_MAX_BATCH = 4096
# Queries per varlen pseudo-sequence.
_QUERY_BLOCK = 16
# Queries per windowed varlen block: the kernel's two-CTAs-per-CU layout.
_WINDOW_QUERY_BLOCK = 8
_GFX950_LDS_BYTES = get_lds_capacity_bytes("gfx950")
# Varlen pseudo-sequences the planner's LDS holds on gfx950.
_MAX_PSEUDO_SEQS = 40000
# The planner's KV tile: a task, and so a reducer partition, spans whole tiles.
_PLAN_TILE_TOKENS = 256
# Auto routing leaves uniform decode below this many query tokens x KV heads x
# max_seqlen_k to Triton: the ping-pong kernel's fixed latency (plan refresh,
# DMA ring fill) loses to it there, by up to 2.3x. Crossover measured on
# MI355X with one KV head.
_MIN_AUTO_UNIFORM_WORK = 49152


@functools.cache
def _tuning(path: str) -> dict:
    import json

    with open(path) as f:
        tuning = json.load(f)
    unknown = set(tuning) - {"reduce_partitions", "min_uniform_work"}
    if unknown:
        raise ValueError(f"{path}: unknown FlyDSL unified-attention keys {unknown}")
    rungs = tuning.get("reduce_partitions")
    if rungs is not None and (
        not rungs or any(type(r) is not int or r < 1 for r in rungs)
    ):
        raise ValueError(f"{path}: reduce_partitions must be positive ints")
    work = tuning.get("min_uniform_work")
    if work is not None and (type(work) is not int or work < 0):
        raise ValueError(f"{path}: min_uniform_work must be a non-negative int")
    return tuning


def _tuned(key, default):
    """``key`` of the ``AITER_UNIFIED_ATTN_FLYDSL_TUNING`` JSON file, else ``default``.

    The file is read once per path. AOT builds must see the same file: its
    values select kernels, so a serving process with another file compiles.
    """
    path = os.environ.get("AITER_UNIFIED_ATTN_FLYDSL_TUNING")
    if not path:
        return default
    return _tuning(path).get(key, default)


def _reduce_partitions(bound, num_cu):
    """Reducer partition bound: ``bound``, or with tuned ``reduce_partitions``
    the smallest rung at or above it (capped at the CU count). The reducer
    launcher itself compiles exact counts up to 64 and rounds larger ones up to
    a power of two, so rungs only matter up to 64. Rounding up is exact:
    partitions past a sequence's live count are zero-filled."""
    rungs = _tuned("reduce_partitions", None)
    if rungs is None:
        return bound
    return min(num_cu, min((r for r in rungs if r >= bound), default=bound))


def _sliding_window(window_size) -> int | None:
    """Keys a query sees including its own (0: all), as Triton's 1 + left; None if unsupported."""
    if window_size is None:
        return 0
    left, right = (int(x) for x in window_size)
    if left < -1 or right not in (-1, 0):
        return None
    return left + 1


def _env_enabled() -> bool:
    return os.environ.get("AITER_UNIFIED_ATTN_FLYDSL", "1") != "0"


def _swa_enabled() -> bool:
    return os.environ.get("AITER_UNIFIED_ATTN_FLYDSL_SWA", "1") != "0"


def _varlen_enabled() -> bool:
    return os.environ.get("AITER_UNIFIED_ATTN_FLYDSL_VARLEN", "1") != "0"


def _varlen_optimized_enabled() -> bool:
    return os.environ.get("AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED", "1") != "0"


def _fp8_mfma_enabled() -> bool:
    return os.environ.get("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", "0") == "1"


def _pseudo_capacity(num_tokens, num_seqs, block=_QUERY_BLOCK):
    # An upper bound on the batch's query blocks, from host-visible shapes only:
    # sequence i has ceil(q_i / b) <= q_i / b + (b - 1) / b of them. Callers size
    # workspaces by it, so it has to bound the real count; they must not read it
    # as the count, which it overshoots by up to one block per sequence and by
    # the whole of any padding row.
    return -(-num_tokens // block) + num_seqs


@functools.cache
def _num_cu(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _arch() -> str | None:
    # The node-wide arch, not q.device's: AOT replay substitutes this function
    # to compile without a GPU.
    try:
        from aiter.jit.utils.chip_info import get_gfx_runtime

        return get_gfx_runtime()
    except (ModuleNotFoundError, KeyError, RuntimeError):
        return None


def flydsl_decline_reason(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    q_scales=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    sinks=None,
    shuffled_kv_cache: bool = False,
    skip_reduce: bool = False,
) -> str | None:
    """Return why this configuration is unsupported, or None if a route covers it.

    Host-side checks only: tensor values (lengths, offsets, page ids) are not read.
    A supported call may still go to Triton without ``explicit``: small uniform
    decode (``_MIN_AUTO_UNIFORM_WORK``) and graph capture without a warmup.
    """
    return _route(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        q_scales,
        alibi_slopes,
        output_scale,
        qq_bias,
        sinks,
        shuffled_kv_cache,
        skip_reduce,
    )[1]


def _route(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    q_scales,
    alibi_slopes,
    output_scale,
    qq_bias,
    sinks,
    shuffled_kv_cache,
    skip_reduce,
) -> tuple[str | None, str | None]:
    """(route, None) or (None, reason); routes "window" and "window_varlen"
    are the sliding-window variants of "uniform" and "varlen"."""
    reason = _common_decline(
        q,
        k,
        v,
        out,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        q_scales,
        alibi_slopes,
        output_scale,
        qq_bias,
        sinks,
        shuffled_kv_cache,
        skip_reduce,
    )
    if reason is not None:
        return None, reason
    num_tokens = q.shape[0]
    num_seqs = seqused_k.numel()
    query_length = int(max_seqlen_q)
    uniform = (
        1 <= query_length <= _MAX_QUERY_LENGTH and num_tokens == num_seqs * query_length
    )
    windowed = bool(_sliding_window(window_size))
    if not uniform:
        if not _varlen_enabled():
            return None, (
                "non-uniform or > 8 query lengths are disabled by "
                "AITER_UNIFIED_ATTN_FLYDSL_VARLEN=0"
            )
        if sinks is not None and not windowed:
            return (
                None,
                "sinks without a sliding window require a uniform query length of 1..8",
            )
    # Every route reads query rows from cu_seqlens_q: q may be padded.
    if (
        cu_seqlens_q is None
        or cu_seqlens_q.dtype != torch.int32
        or not cu_seqlens_q.is_contiguous()
        or cu_seqlens_q.device != q.device
        or cu_seqlens_q.shape != (num_seqs + 1,)
    ):
        return None, "cu_seqlens_q must be a contiguous int32 [num_seqs + 1] tensor"
    if uniform:
        return ("window" if windowed else "uniform"), None
    if query_length < 1:
        return None, f"requires max_seqlen_q >= 1, got {query_length}"
    if not windowed and _pseudo_capacity(num_tokens, num_seqs) > _MAX_PSEUDO_SEQS:
        return None, f"{num_tokens} query tokens exceed the varlen planner"
    return ("window_varlen" if windowed else "varlen"), None


def _common_decline(
    q,
    k,
    v,
    out,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    q_scales,
    alibi_slopes,
    output_scale,
    qq_bias,
    sinks,
    shuffled_kv_cache,
    skip_reduce,
) -> str | None:
    if not _env_enabled():
        return "disabled by AITER_UNIFIED_ATTN_FLYDSL=0"
    if not q.is_cuda:
        return "query is not on a GPU"
    if any(
        is_fake(t)
        for t in (q, k, v, out, seqused_k, block_table, sinks, k_descale, v_descale)
    ):
        # AOT deliberately traces FakeTensors under compile-only. Outside that
        # mode ptr_arg turns them into null pointers, which must never launch.
        from flydsl.utils import env

        if not env.compile.compile_only:
            return "FakeTensor inputs require AOT compile-only mode"
    arch = _arch()
    if arch != "gfx950":
        return f"requires gfx950, got {arch}"
    if shuffled_kv_cache or k.dim() != 4 or v.dim() != 4:
        return "requires the linear [blocks, page, kv_heads, dim] KV cache"
    for name, t in (("q", q), ("out", out)):
        if t.dtype != torch.bfloat16:
            return f"requires bfloat16 q/out, got {name} {t.dtype}"
    if k.dtype != v.dtype or k.dtype not in _KV_DTYPES:
        return f"requires bfloat16 or float8_e4m3fn k/v, got {k.dtype}/{v.dtype}"
    if q_descale is not None or q_scales is not None:
        return "BF16 queries take no q_descale or q_scales"
    if k.dtype == torch.bfloat16:
        if k_descale is not None or v_descale is not None:
            return "BF16 KV takes no k/v descales"
    else:
        for name, s in (("k_descale", k_descale), ("v_descale", v_descale)):
            if s is None:
                continue
            if s.dtype != torch.float32 or s.numel() < 1 or s.device != q.device:
                return f"{name} must be a float32 tensor on the query device"
            if s.layout != torch.strided:
                return f"{name} must be a strided tensor, got {s.layout}"
            # Per-tensor: the kernels read element 0. Accept what addresses
            # exactly one element, a scalar or a broadcast view of one as a
            # serving adapter passes, and decline the rest rather than read a
            # per-head or per-sequence scale as if it were global.
            if any(
                size != 1 and stride != 0 for size, stride in zip(s.shape, s.stride())
            ):
                return (
                    f"{name} is per-tensor: pass a scalar, a one-element tensor "
                    f"or a broadcast of one, got shape {tuple(s.shape)} with "
                    f"strides {tuple(s.stride())}"
                )
        if (k_descale is None) != (v_descale is None):
            # Triton's 2D kernel reads its descales only when both are given, so
            # one alone would mean different math on either side of the fallback.
            return "k_descale and v_descale must be given together or not at all"
    if output_scale is not None:
        return "output_scale is not supported"
    if alibi_slopes is not None or qq_bias is not None:
        return "alibi_slopes and qq_bias are not supported"
    if softcap not in (None, 0, 0.0):
        return f"softcap is not supported, got {softcap}"
    # The kernels keep a raw-score running max and divide by the scale.
    if not (0.0 < float(softmax_scale) < math.inf):
        return f"requires a finite positive softmax_scale, got {softmax_scale}"
    if skip_reduce:
        return "skip_reduce is not supported"
    if not causal:
        return "requires causal attention"
    window = _sliding_window(window_size)
    if window is None:
        return f"requires a causal left window, got window_size={tuple(window_size)}"
    if window and not _swa_enabled():
        return "sliding windows are disabled by AITER_UNIFIED_ATTN_FLYDSL_SWA=0"
    if q.dim() != 3 or out.dim() != 3:
        return "q and out must be [tokens, heads, dim]"
    num_tokens, num_q_heads, head_dim = q.shape
    num_blocks, block_size, num_kv_heads, key_dim = k.shape
    if (head_dim, key_dim) != (_HEAD_DIM, _HEAD_DIM):
        return f"requires Q/K head dim {_HEAD_DIM}, got {head_dim}/{key_dim}"
    if tuple(v.shape) != (num_blocks, block_size, num_kv_heads, _VALUE_DIM):
        return (
            f"requires V [{num_blocks}, {block_size}, {num_kv_heads}, {_VALUE_DIM}], "
            f"got {tuple(v.shape)}"
        )
    if tuple(out.shape) != (num_tokens, num_q_heads, _VALUE_DIM):
        return f"out must be [{num_tokens}, {num_q_heads}, {_VALUE_DIM}]"
    if block_size not in _PAGE_SIZES:
        return f"requires page size in {_PAGE_SIZES}, got {block_size}"
    if num_kv_heads < 1 or num_q_heads != _GQA * num_kv_heads:
        return (
            f"requires {_GQA} query heads per KV head, got {num_q_heads}/{num_kv_heads}"
        )
    if any(t.device != q.device for t in (k, v, out)):
        return "k, v and out must be on the query device"
    if not (k.is_contiguous() and v.is_contiguous() and out.is_contiguous()):
        return "k, v and out must be contiguous"
    if q.stride(2) != 1:
        return "q must have a contiguous head_dim axis"
    # The kernels address q rows with 32-bit element offsets.
    if num_tokens * q.stride(0) >= 1 << 31:
        return "q spans 2**31 or more elements"
    if sinks is not None and (
        sinks.shape != (num_q_heads,)
        or sinks.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not sinks.is_contiguous()
        or sinks.device != q.device
    ):
        return (
            "sinks must be a contiguous [num_query_heads] float tensor "
            "on the query device"
        )
    for name, t in (("seqused_k", seqused_k), ("block_table", block_table)):
        if t.dtype != torch.int32 or not t.is_contiguous() or t.device != q.device:
            return f"{name} must be a contiguous int32 tensor on the query device"
    num_seqs = seqused_k.numel()
    if not 1 <= num_seqs <= _MAX_BATCH:
        return f"requires 1..{_MAX_BATCH} sequences, got {num_seqs}"
    if block_table.dim() != 2 or block_table.shape[0] != num_seqs:
        return "block_table must be [num_seqs, max_blocks_per_seq]"
    if not 0 <= int(max_seqlen_k) <= block_table.shape[1] * block_size:
        return "max_seqlen_k exceeds the block-table capacity"
    return None


# One grow-only backing allocation per device, stream and geometry. Calls take
# exact-sized views. Growth during capture is impossible, so a captured call
# needs an uncaptured warmup of at least its batch. Replaced allocations that a
# graph captured stay referenced so replays keep valid pointers. Nothing here
# knows when a graph or stream dies, so only release_flydsl_resources frees them.
_WORKSPACES: dict = {}
_COLD_CAPTURE_WARNED: set = set()


def release_flydsl_resources() -> None:
    """Free the workspaces and the kernels only FlyDSL unified attention compiles.

    Workspaces (including allocations pinned for captured graphs) and compiled
    kernels otherwise live for the whole process. The PA decode planner and
    reducer (``compile_pa_decode_plan``, ``compile_pa_decode_ps_reduce``) are
    shared with ``pa_decode`` and stay cached.

    Call only once no CUDA graph that captured a FlyDSL unified-attention call
    will replay again: replays read the freed workspaces, and dropping a compiled
    kernel unloads its HIP module. Do not call it concurrently with a
    unified-attention call on any thread or stream. The next call allocates and
    compiles again, on the JIT path rather than from the FlyDSL AOT cache for
    the rest of the process, so capture once more needs an uncaptured warmup.
    """
    import sys

    _WORKSPACES.clear()
    _COLD_CAPTURE_WARNED.clear()
    for name, factories in (
        (f"{__package__}.kernels.pa_decode_pingpong", ("compile_pa_decode_pingpong",)),
        (f"{__package__}.kernels.pa_decode_plan", ("compile_query_block_map",)),
        (
            f"{__package__}.unified_attention_varlen",
            ("compile_tile_kernel", "compile_plan", "compile_tail_reduce"),
        ),
    ):
        # A module not yet imported has compiled nothing.
        module = sys.modules.get(name)
        if module is not None:
            for factory in factories:
                getattr(module, factory).cache_clear()


def _plan_capacity(num_seqs, num_kv_heads, num_cu):
    # plan_pa_decode's default: a 2-per-CU task budget, at least one per sequence.
    return min(num_seqs * num_cu, max(num_seqs, -(-2 * num_cu // num_kv_heads)))


def _workspace(q, route, need, describe, explicit):
    """Grow-only buffers ``need`` = {name: (numel, dtype)}, or None if capturing."""
    stream = torch.cuda.current_stream(q.device)
    key = (q.device.index, stream.cuda_stream, route, q.shape[1])
    state = _WORKSPACES.get(key)
    current = None if state is None else state["current"]
    if current is not None and all(
        n in current and current[n].numel() >= c for n, (c, _) in need.items()
    ):
        return current
    if torch.cuda.is_current_stream_capturing():
        message = (
            "FlyDSL unified_attention needs an uncaptured warmup call with at least "
            f"this batch ({describe}) on the capturing stream before graph capture"
        )
        if explicit:
            raise RuntimeError(message)
        if key not in _COLD_CAPTURE_WARNED:
            _COLD_CAPTURE_WARNED.add(key)
            logger.warning(f"[FlyDSL] {message}; falling back to Triton/Gluon")
        return None
    # Buffers that fit are kept, others grow, rounded up so a growing batch
    # reallocates a logarithmic number of times. Buffers this call does not
    # need (another plan of the same route) are kept for later calls.
    replacement = {} if current is None else dict(current)
    replacement["captured"] = False
    for name, (count, dtype) in need.items():
        old = replacement.get(name)
        if old is None or old.numel() < count:
            size = 1 << max(count - 1, 1).bit_length()
            if old is not None:
                size = max(size, old.numel())
            replacement[name] = torch.empty(size, dtype=dtype, device=q.device)
    if state is None:
        _WORKSPACES[key] = {"current": replacement, "pinned": []}
    else:
        if current["captured"]:
            state["pinned"].append(current)
        state["current"] = replacement
    return replacement


def _partial_need(num_kv_heads, capacity, rows):
    scalars = num_kv_heads * capacity * rows
    return {
        "exp_sums": (scalars, torch.float32),
        "max_logits": (scalars, torch.float32),
        "temporary_output": (scalars * _VALUE_DIM, torch.bfloat16),
    }


class _KVLaunch(typing.NamedTuple):
    """The KV half of a kernel launch: the compile-time ``kv_dtype`` and the four
    device operands that go with it. Every launcher takes the same five, so they
    travel as one value instead of four parallel positional arguments, and a
    callee reads them by name rather than by position."""

    kv_dtype: str
    k: object
    v: object
    k_scale: object
    v_scale: object


def _kv_launch_args(k, v, k_descale, v_descale):
    """The ping-pong kernel's ``kv_dtype`` and its K, V, K-scale and V-scale
    launch arguments. FP8 without a descale reads a unit scale."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from .kernels.tensor_shim import ptr_arg

    kv_dtype = _KV_DTYPES[k.dtype]
    if kv_dtype == "bf16":
        null = flyc.from_c_void_p(fx.Float32, 0)
        return _KVLaunch(
            kv_dtype, ptr_arg(k, fx.BFloat16), ptr_arg(v, fx.BFloat16), null, null
        )
    from .pa_decode import _constant_scale

    scales = (
        ptr_arg(_constant_scale(k.device, 1.0) if s is None else s, fx.Float32)
        for s in (k_descale, v_descale)
    )
    return _KVLaunch(kv_dtype, ptr_arg(k, fx.Int8), ptr_arg(v, fx.Int8), *scales)


def _canonical_out(q, out):
    """Whether ``out`` has the dense [tokens, heads, 128] strides that direct
    stores assume. Size-one dimensions can pass ``out.is_contiguous()`` with
    other strides."""
    return out.stride() == (q.shape[1] * _VALUE_DIM, _VALUE_DIM, 1)


def _varlen_optimized_eligible(q, k, out, max_seqlen_k):
    """Whether the optimized varlen specialization (``unified_attention_varlen``)
    covers this call: BF16 or FP8 KV, one KV head, page 128, a context of at
    least 4096 tokens and a canonical ``out``. Every miss runs the generic
    varlen kernel.
    """
    if not _varlen_optimized_enabled() or k.dtype not in _KV_DTYPES:
        return False
    if k.shape[1] != 128 or k.shape[2] != 1 or int(max_seqlen_k) < 4096:
        return False
    return _canonical_out(q, out)


def _varlen_optimized_spec(q, k, out, num_seqs, max_seqlen_k, num_cu):
    """The optimized specialization's workspace spec, or None if it does not
    cover this call."""
    # _route has already applied the generic varlen kill switch.
    if not _varlen_optimized_eligible(q, k, out, max_seqlen_k):
        return None
    # The specialization's schedule is tuned on the full MI355X, the one
    # configuration it was measured on. A CU count is not a product identity:
    # full MI350X has the same 256 CUs and takes it unmeasured, and memory
    # partition mode is not read at all. Parts with fewer CUs, including MI350P
    # and every compute partition, keep the generic kernel.
    if num_cu != 256:
        return None
    from . import unified_attention_varlen

    return unified_attention_varlen.workspace_requirements(q.shape[0], num_seqs, num_cu)


def _unified_attention_varlen_optimized(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    softmax_scale,
    block_table,
    num_cu,
    spec,
    explicit,
    k_descale=None,
    v_descale=None,
):
    from . import unified_attention_varlen

    need = spec[0]
    with torch.cuda.device(q.device):
        workspace = _workspace(
            q,
            "varlen_optimized",
            need,
            f"{seqused_k.numel()} sequences, {q.shape[0]} query tokens",
            explicit,
        )
        if workspace is None:
            return None
        if torch.cuda.is_current_stream_capturing():
            workspace["captured"] = True
        return unified_attention_varlen.run(
            q,
            out,
            cu_seqlens_q,
            seqused_k,
            block_table,
            softmax_scale,
            workspace,
            num_cu,
            spec,
            _kv_launch_args(k, v, k_descale, v_descale),
            # Validated by _varlen_optimized_eligible.
            int(k.shape[1]),
            fp8_mfma=_fp8_mfma_enabled(),
        )


def _unified_attention_varlen(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    block_table,
    explicit,
    query_block=_QUERY_BLOCK,
    uniform=False,
    k_descale=None,
    v_descale=None,
):
    """Generic varlen launch over pseudo-sequences of ``query_block`` queries.

    ``uniform`` marks a uniform batch whose query length is ``query_block``:
    exactly one pseudo-sequence per sequence.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from .kernels.pa_decode_pingpong import compile_pa_decode_pingpong
    from .kernels.pa_decode_plan import (
        PADecodePlan,
        _lds_max_batch,
        build_query_block_map,
        refresh_plan,
    )
    from .kernels.tensor_shim import _run_compiled, ptr_arg
    from .pa_decode import launch_pa_decode_ps_reduce

    num_tokens = q.shape[0]
    num_seqs = seqused_k.numel()
    num_kv_heads = k.shape[2]
    group = q.shape[1] // num_kv_heads
    rows = query_block * group
    pseudo = (
        num_seqs if uniform else _pseudo_capacity(num_tokens, num_seqs, query_block)
    )
    dev = q.device
    with torch.cuda.device(dev):
        num_cu = _num_cu(dev.index)
        capacity = _plan_capacity(pseudo, num_kv_heads, num_cu)
        # With a slot per pseudo-sequence the batch already fills the CUs:
        # one task each, written straight to out, and no reducer.
        direct = capacity == pseudo and _canonical_out(q, out)
        # Otherwise spare slots go to the longest rows: a row has at most one
        # task plus the slots beyond the live rows, of which there are at least
        # ceil(tokens / b).
        max_partitions = (
            1 if direct else min(num_cu, capacity - -(-num_tokens // query_block) + 1)
        )
        need = {
            "query_map": (pseudo * 4, torch.int32),
            "context_lengths": (pseudo, torch.int32),
            "work_info": (capacity * 4, torch.int32),
            "reduce_info": (pseudo * 2, torch.int32),
            **({} if direct else _partial_need(num_kv_heads, capacity, rows)),
        }
        workspace = _workspace(
            q,
            (
                ("varlen_direct" if direct else "varlen")
                if query_block == _QUERY_BLOCK
                else f"uniform_varlen_{query_block}"
            ),
            need,
            f"{num_seqs} sequences, {num_tokens} query tokens",
            explicit,
        )
        if workspace is None:
            return None
        if torch.cuda.is_current_stream_capturing():
            workspace["captured"] = True
        query_map = workspace["query_map"][: pseudo * 4].view(pseudo, 4)
        context_lengths = workspace["context_lengths"][:pseudo]
        build_query_block_map(
            cu_seqlens_q,
            seqused_k,
            num_tokens,
            query_block,
            query_map,
            context_lengths,
            longest_first=True,
        )
        plan = PADecodePlan(
            work_info=workspace["work_info"][: capacity * 4].view(capacity, 4),
            reduce_info=workspace["reduce_info"][: pseudo * 2].view(pseudo, 2),
            num_kv_heads=num_kv_heads,
            max_partitions=max_partitions,
            query_length=query_block,
            max_batch_size=pseudo,
        )
        stream = torch.cuda.current_stream(dev)
        # The plan is valid by construction, so skip plan_pa_decode's checks.
        refresh_plan(
            plan, context_lengths, _lds_max_batch(_GFX950_LDS_BYTES), True, stream
        )
        null_f32 = flyc.from_c_void_p(fx.Float32, 0)
        if direct:
            partials = (null_f32, null_f32, flyc.from_c_void_p(fx.BFloat16, 0))
        else:
            shape = (num_kv_heads, capacity, rows)
            scalars = shape[0] * shape[1] * shape[2]
            pmax = workspace["max_logits"][:scalars].view(shape)
            psum = workspace["exp_sums"][:scalars].view(shape)
            pout = workspace["temporary_output"][: scalars * _VALUE_DIM].view(
                *shape, _VALUE_DIM
            )
            partials = (
                ptr_arg(pmax, fx.Float32),
                ptr_arg(psum, fx.Float32),
                ptr_arg(pout, fx.BFloat16),
            )
        kv_dtype, k_arg, v_arg, k_scale, v_scale = _kv_launch_args(
            k, v, k_descale, v_descale
        )
        compiled = compile_pa_decode_pingpong.lazy(
            head_dim=_HEAD_DIM,
            value_dim=_VALUE_DIM,
            query_group_size=group,
            query_length=query_block,
            block_size=k.shape[1],
            softmax_scale=float(softmax_scale),
            varlen=True,
            direct_output=bool(direct),
            kv_dtype=kv_dtype,
        )
        _run_compiled(
            compiled,
            *partials,
            ptr_arg(q, fx.BFloat16),
            k_arg,
            v_arg,
            ptr_arg(block_table, fx.Int32),
            # Read only by the direct-output specialization.
            ptr_arg(out, fx.BFloat16) if direct else null_f32,
            int(block_table.shape[1]),
            num_kv_heads,
            int(q.stride(0)),
            int(q.stride(1)),
            ptr_arg(plan.work_info, fx.Int32),
            capacity,
            ptr_arg(query_map, fx.Int32),
            k_scale,
            v_scale,
            stream,
        )
        if direct:
            return out
        # Pseudo-sequence p writes rows query_map[p, 0] + [0, valid) of out; the
        # view supplies the batch and head geometry, and fits short outputs.
        output = out.as_strided(
            (pseudo, 1, num_kv_heads, group, _VALUE_DIM),
            (0, out.stride(0), group * out.stride(1), out.stride(1), 1),
        )
        launch_pa_decode_ps_reduce(
            output,
            psum,
            pmax,
            pout,
            None,
            0,
            output.stride(1),
            output.stride(2),
            output.stride(3),
            pmax.stride(0),
            pmax.stride(1),
            pout.stride(0),
            pout.stride(1),
            pout.stride(2),
            query_seq_len=query_block,
            query_group_size=group,
            head_size=_VALUE_DIM,
            max_partitions=_reduce_partitions(
                max(1, min(max_partitions, -(-int(max_seqlen_k) // _PLAN_TILE_TOKENS))),
                num_cu,
            ),
            stream=stream,
            reduce_info=plan.reduce_info,
            query_map=query_map,
        )
    return out


def _unified_attention_uniform(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    block_table,
    sinks,
    explicit,
    query_length,
    k_descale=None,
    v_descale=None,
):
    """At most ``query_length`` queries per sequence: the plan reads
    ``seqused_k`` directly, and the tile kernel and reducer read each
    sequence's rows from ``cu_seqlens_q``. The reducer folds in ``sinks``."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from .kernels.pa_decode_pingpong import compile_pa_decode_pingpong
    from .kernels.pa_decode_plan import PADecodePlan, _lds_max_batch, refresh_plan
    from .kernels.tensor_shim import _run_compiled, ptr_arg
    from .pa_decode import launch_pa_decode_ps_reduce

    num_seqs = seqused_k.numel()
    num_kv_heads = k.shape[2]
    group = q.shape[1] // num_kv_heads
    rows = query_length * group
    dev = q.device
    with torch.cuda.device(dev):
        num_cu = _num_cu(dev.index)
        capacity = _plan_capacity(num_seqs, num_kv_heads, num_cu)
        workspace = _workspace(
            q,
            f"uniform_{query_length}",
            {
                "work_info": (capacity * 4, torch.int32),
                "reduce_info": (num_seqs * 2, torch.int32),
                **_partial_need(num_kv_heads, capacity, rows),
            },
            f"{num_seqs} sequences, query length {query_length}",
            explicit,
        )
        if workspace is None:
            return None
        if torch.cuda.is_current_stream_capturing():
            workspace["captured"] = True
        plan = PADecodePlan(
            work_info=workspace["work_info"][: capacity * 4].view(capacity, 4),
            reduce_info=workspace["reduce_info"][: num_seqs * 2].view(num_seqs, 2),
            num_kv_heads=num_kv_heads,
            max_partitions=num_cu,
            query_length=query_length,
            max_batch_size=num_seqs,
        )
        stream = torch.cuda.current_stream(dev)
        refresh_plan(plan, seqused_k, _lds_max_batch(_GFX950_LDS_BYTES), True, stream)
        shape = (num_kv_heads, capacity, rows)
        scalars = shape[0] * shape[1] * shape[2]
        pmax = workspace["max_logits"][:scalars].view(shape)
        psum = workspace["exp_sums"][:scalars].view(shape)
        pout = workspace["temporary_output"][: scalars * _VALUE_DIM].view(
            *shape, _VALUE_DIM
        )
        live_task_upper_bound = num_kv_heads * min(
            capacity, num_seqs * -(-int(max_seqlen_k) // _PLAN_TILE_TOKENS)
        )
        kv_dtype, k_arg, v_arg, k_scale, v_scale = _kv_launch_args(
            k, v, k_descale, v_descale
        )
        compiled = compile_pa_decode_pingpong.lazy(
            head_dim=_HEAD_DIM,
            value_dim=_VALUE_DIM,
            query_group_size=group,
            query_length=query_length,
            block_size=k.shape[1],
            softmax_scale=float(softmax_scale),
            # One CTA per CU: fuse task pairs when live tasks can exceed the CUs.
            pair_ctas=live_task_upper_bound > num_cu,
            kv_dtype=kv_dtype,
        )
        null_f32 = flyc.from_c_void_p(fx.Float32, 0)
        _run_compiled(
            compiled,
            ptr_arg(pmax, fx.Float32),
            ptr_arg(psum, fx.Float32),
            ptr_arg(pout, fx.BFloat16),
            ptr_arg(q, fx.BFloat16),
            k_arg,
            v_arg,
            ptr_arg(block_table, fx.Int32),
            # Unread: this route writes partials for the reducer.
            null_f32,
            int(block_table.shape[1]),
            num_kv_heads,
            int(q.stride(0)),
            int(q.stride(1)),
            ptr_arg(plan.work_info, fx.Int32),
            capacity,
            ptr_arg(cu_seqlens_q, fx.Int32),
            k_scale,
            v_scale,
            stream,
        )
        output = out.as_strided(
            (num_seqs, query_length, num_kv_heads, group, _VALUE_DIM),
            (
                query_length * out.stride(0),
                out.stride(0),
                group * out.stride(1),
                out.stride(1),
                1,
            ),
        )
        launch_pa_decode_ps_reduce(
            output,
            psum,
            pmax,
            pout,
            sinks,
            *output.stride()[:4],
            pmax.stride(0),
            pmax.stride(1),
            pout.stride(0),
            pout.stride(1),
            pout.stride(2),
            query_seq_len=query_length,
            query_group_size=group,
            head_size=_VALUE_DIM,
            max_partitions=_reduce_partitions(
                max(
                    1, min(num_cu, capacity, -(-int(max_seqlen_k) // _PLAN_TILE_TOKENS))
                ),
                num_cu,
            ),
            stream=stream,
            reduce_info=plan.reduce_info,
            cu_seqlens_q=cu_seqlens_q,
        )
    return out


_SINK_DTYPES = {torch.float32: "f32", torch.bfloat16: "bf16", torch.float16: "f16"}


def _unified_attention_window(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    query_length,
    softmax_scale,
    block_table,
    window,
    sinks,
    explicit,
    k_descale=None,
    v_descale=None,
):
    """One CTA per (sequence, KV head) over its window; writes out directly.

    ``query_length`` 1..8 bounds each sequence's queries, which CTAs read from
    ``cu_seqlens_q``; None splits ``cu_seqlens_q`` into pseudo-sequences.
    """
    import flydsl.expr as fx

    from .kernels.pa_decode_pingpong import compile_pa_decode_pingpong
    from .kernels.pa_decode_plan import build_query_block_map
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    num_tokens = q.shape[0]
    num_seqs = seqused_k.numel()
    num_kv_heads = k.shape[2]
    group = q.shape[1] // num_kv_heads
    dev = q.device
    with torch.cuda.device(dev):
        num_cu = _num_cu(dev.index)
        cta_queries = query_length
        if query_length is None:
            pseudo = _pseudo_capacity(num_tokens, num_seqs, _WINDOW_QUERY_BLOCK)
            need = {
                "query_map": (pseudo * 4, torch.int32),
                "context_lengths": (pseudo, torch.int32),
            }
            workspace = _workspace(
                q,
                "window_varlen",
                need,
                f"{num_seqs} sequences, {num_tokens} query tokens",
                explicit,
            )
            if workspace is None:
                return None
            if torch.cuda.is_current_stream_capturing():
                workspace["captured"] = True
            query_map = workspace["query_map"][: pseudo * 4].view(pseudo, 4)
            contexts = workspace["context_lengths"][:pseudo]
            build_query_block_map(
                cu_seqlens_q,
                seqused_k,
                num_tokens,
                _WINDOW_QUERY_BLOCK,
                query_map,
                contexts,
            )
            grid_seqs = pseudo
        else:
            # A CTA's fixed latency dwarfs a window's few tiles: spread each
            # sequence's queries over CTAs while they fit the CUs.
            cta_queries = next(
                d
                for d in range(1, query_length + 1)
                if query_length % d == 0
                and (
                    num_seqs * num_kv_heads * (query_length // d) <= num_cu
                    or d == query_length
                )
            )
            query_map = cu_seqlens_q
            contexts = seqused_k
            grid_seqs = num_seqs * (query_length // cta_queries)
        sink_dtype = None if sinks is None else _SINK_DTYPES[sinks.dtype]
        kv_dtype, k_arg, v_arg, k_scale, v_scale = _kv_launch_args(
            k, v, k_descale, v_descale
        )
        compiled = compile_pa_decode_pingpong.lazy(
            head_dim=_HEAD_DIM,
            value_dim=_VALUE_DIM,
            query_group_size=group,
            query_length=_WINDOW_QUERY_BLOCK if query_length is None else cta_queries,
            block_size=k.shape[1],
            softmax_scale=float(softmax_scale),
            varlen=query_length is None,
            window=window,
            sink_dtype=sink_dtype,
            seq_query_length=query_length or 0,
            kv_dtype=kv_dtype,
        )
        sink_arg = ptr_arg(contexts, fx.Int32)
        if sinks is not None:
            sink_arg = ptr_arg(
                sinks,
                {"f32": fx.Float32, "bf16": fx.BFloat16, "f16": fx.Float16}[sink_dtype],
            )
        _run_compiled(
            compiled,
            ptr_arg(out, fx.BFloat16),
            ptr_arg(q, fx.BFloat16),
            k_arg,
            v_arg,
            ptr_arg(block_table, fx.Int32),
            int(block_table.shape[1]),
            int(q.stride(0)),
            int(q.stride(1)),
            ptr_arg(contexts, fx.Int32),
            sink_arg,
            ptr_arg(query_map, fx.Int32),
            grid_seqs,
            num_kv_heads,
            k_scale,
            v_scale,
            torch.cuda.current_stream(dev),
        )
    return out


def unified_attention_flydsl(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    q_scales=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    sinks=None,
    shuffled_kv_cache: bool = False,
    skip_reduce: bool = False,
    explicit: bool = False,
) -> torch.Tensor | None:
    """Run a validated configuration and return ``out``, else return None.

    ``cu_seqlens_q`` is read on the GPU and must cover q; rows of q past
    ``cu_seqlens_q[-1]`` are padding. ``seqused_k`` holds KV lengths including
    the query tokens, as for Triton; each must be at least its query count.
    With ``explicit``, a declined configuration or an unprepared graph capture
    raises RuntimeError naming the cause instead of returning None. Without it,
    uniform decode below ``_MIN_AUTO_UNIFORM_WORK`` also returns None.
    """
    route, reason = _route(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        q_scales,
        alibi_slopes,
        output_scale,
        qq_bias,
        sinks,
        shuffled_kv_cache,
        skip_reduce,
    )
    if route is None:
        if explicit:
            raise RuntimeError(
                "FlyDSL unified_attention does not support this configuration: "
                f"{reason}"
            )
        return None
    if q.shape[0] == 0:
        # Nothing to attend over, but the routes size their grids from the
        # sequence count and the captured query bound, not from the row count:
        # a packed batch of empty sequences launches CTAs whose Q load falls
        # back to row zero, which this buffer does not have. The contract
        # checks above have already run, so the answer is the empty out.
        return out
    if (
        route == "uniform"
        and not explicit
        and q.shape[0] * k.shape[2] * int(max_seqlen_k)
        < _tuned("min_uniform_work", _MIN_AUTO_UNIFORM_WORK)
    ):
        return None
    if route in ("window", "window_varlen"):
        return _unified_attention_window(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            seqused_k,
            int(max_seqlen_q) if route == "window" else None,
            softmax_scale,
            block_table,
            min(_sliding_window(window_size), 1 << 30),
            sinks,
            explicit,
            k_descale=k_descale,
            v_descale=v_descale,
        )
    if route == "varlen":
        num_cu = _num_cu(q.device.index)
        spec = _varlen_optimized_spec(
            q, k, out, seqused_k.numel(), max_seqlen_k, num_cu
        )
        if spec is not None:
            return _unified_attention_varlen_optimized(
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                seqused_k,
                softmax_scale,
                block_table,
                num_cu,
                spec,
                explicit,
                k_descale=k_descale,
                v_descale=v_descale,
            )
        return _unified_attention_varlen(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            seqused_k,
            max_seqlen_k,
            softmax_scale,
            block_table,
            explicit,
            k_descale=k_descale,
            v_descale=v_descale,
        )
    # pa_decode takes the vectorized rank-5 K/V layout, not this linear cache, so
    # uniform batches launch the ping-pong kernel here. With one task per
    # sequence the varlen launch writes out directly instead; it takes no sinks.
    num_seqs = seqused_k.numel()
    if (
        sinks is None
        and _plan_capacity(num_seqs, k.shape[2], _num_cu(q.device.index)) == num_seqs
    ):
        return _unified_attention_varlen(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            seqused_k,
            max_seqlen_k,
            softmax_scale,
            block_table,
            explicit,
            query_block=int(max_seqlen_q),
            uniform=True,
            k_descale=k_descale,
            v_descale=v_descale,
        )
    return _unified_attention_uniform(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        block_table,
        sinks,
        explicit,
        int(max_seqlen_q),
        k_descale=k_descale,
        v_descale=v_descale,
    )
