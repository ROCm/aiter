# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Portions derived from inferact/amd-kernels (indexer/indexer_nvfp4_d128_p128_top16:
# split4/host.py, hip_ipc.py, score_prefill/host.py), licensed under the Apache
# License, Version 2.0:
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# You may obtain a copy of the Apache License at
# http://www.apache.org/licenses/LICENSE-2.0

"""Host side of the four-GPU MiniMax-M3 NVFP4 decode index scorer
(``kernels.minimax_m3_index_score_split4``).

``score_flydsl_nvfp4(..., split4=True)`` (``minimax_m3_index_score_nvfp4_flydsl``;
opt-in, default off) calls ``maybe_score_split4`` first and takes its result
when it is not None: the same scores in its ``out`` (bit for bit on every live
block). The split has a fixed cost (the exchange and the restore), so it pays
on long contexts only, and the host cannot see the contexts (a captured graph
replays any lengths): a caller whose decode contexts are long (MiniMax-M3 at
TP4) opts in.

The route depends only on values every rank of the TP group shares: the opt-in,
the switch, the architecture, the group (aiter's ``parallel_state`` TP group,
which must have four ranks), the call's shapes (one index head a rank, an e4m3
query, ``S`` rows a request, the request count, the score bound ``max_block``),
whether the buffers exist, and whether the stream is capturing. The scorer is a
collective: every rank of the group must make the same calls in the same order,
with the same request count and ``S``. The caller's NVFP4 index-K cache must hold the same pages on every rank
(MiniMax-M3: one index-K head shared by every index head).

The buffers (uncached device memory mapped by the peers) are made on the first
eager call of a shape class (``S``, score width): a collective on the group's
CPU (gloo) group. A capturing call without buffers takes the one-GPU scorer, so
a caller that runs a step eagerly before capturing it (as serving engines do
for their graphs' warm-up) has them by capture time.

``AITER_MINIMAX_M3_INDEX_SPLIT4=0`` (the rollback switch) turns the route off; it
is part of the route, so it must be set the same on every rank.

A rank that disagrees anyway (another request count, a skipped or reordered
call) is caught by the kernel's bounded wait: it traps after
``MAX_POLLS`` polls (minutes) instead of hanging the GPUs.

Memory: per (S, score width) class, uncached device memory outside torch's
allocator, kept for the process: 256 * S * width * 4 B of scores + 4 * 256 * S *
128 B of index-q + 12 KB of flags (S = 8: 12.6 MB at a 196K-token model length,
64 MB at 1M). It is allocated at the first eager call, i.e. in a serving
engine's graph warm-up after the KV cache was sized, so it comes out of the
non-KV headroom (as the graph pools do); the size is logged.

Fused top-16 (``minimax_m3_index_split4_topk``; opt-in, a separate entry): up to
TK_MAX_ROWS (128) rows, one launch scores on the four GPUs, pushes the scaled
scores into a receive buffer of its own (all MARKER between calls), and its last
workgroups select each row's top 16 block ids into the caller's ``topk_idx``,
exactly the ids ``sparse_pa_nvfp4_decode(index_score=..., init_blocks=...,
local_blocks=...)`` would pick from the scorer's ``out`` (no restore, no score
tensor, no selection in the attention: the caller then runs the attention on
``topk_idx``). Same route, gates, collective contract and fallbacks as the
scorer, plus rows <= TK_MAX_ROWS; its receive buffer (128 x width x 4 B: 0.8 MB
at a 196K-token bound, 8 MB at 2M) is made, filled and its kernels compiled and
run once at the first eager call of a shape class (a collective), and a capture
without it falls back (returns False). That setup runs kernels on the shape
class's buffers, holding their lock, so another host thread's calls on them
wait for it; ids are published only once it succeeded on every rank. A setup
failure after its kernels ran retires the whole buffer set (the unfused route
of that shape class too: its counter and flags may then disagree across ranks),
one before frees what it made. A first fused call of a shape class also makes
the unfused route's buffers (the 256 * S * width * 4 B score buffer included,
12.6 MB at S = 8 and a 196K-token bound), which the fused calls do not read
(their index-q mailbox, flags and counter they do). The fused entry's request
bound defaults to TK_MAX_ROWS // S (16 requests at S = 8: the most that fit, where
the split is known to pay); a caller with long contexts may pass a lower one.
"""

import ctypes
import functools
import logging
import os
import struct
import threading

import torch

from aiter.ops.flydsl.kernels import minimax_m3_index_score_split4 as K

logger = logging.getLogger("aiter")

LOG2E = 1.4426950409
BLK = K.BLK
# rows per request the route takes, and from how many requests. MI355X, 4 GPUs,
# S = 8, graph replay, us. Scorer + sparse_pa_nvfp4_decode selecting from the
# scores, 142K contexts, 4 layers of distinct caches (cold), one-GPU -> split4:
# 8 requests 29.2 -> 29.7, 16: 45.1 -> 35.8, 32: 82.1 -> 47.6, 64: 147.3 -> 79.7.
# Scorer alone, one layer replayed (warm caches; op test --perf): 16 requests at
# 142K 11.7 -> 17.9, at 3K 4.1 -> 19.4; 32 at 142K 27.4 -> 22.5; 33 at 100K
# 21.3 -> 19.3; 64 at 142K 55.5 -> 33.4. The split's fixed cost (the exchange
# and the restore) loses where the one-GPU scorer is short (few requests, short
# or cached contexts), and the route cannot see the contexts (they are on the
# device), so it starts at 32 requests of 8 rows. S = 4 was not measured cold.
# A caller that knows its contexts are long may start it earlier
# (``split4_min_reqs``). Scorer alone, 8 layers of distinct caches (cold), every
# request at the full context, a 196K bound, one-GPU -> split4: at 142K, 4
# requests 10.2 -> 16.9, 8: 16.8 -> 17.5, 16: 28.9 -> 21.8, 32: 54.6 -> 28.5; 16
# requests at 64K 15.5 -> 16.7, at 32K 9.3 -> 13.4, at 16K 7.0 -> 11.8.
SUPPORTED_S = (8,)
SPLIT4_MIN_REQS = 32
# The score bound the caller passes (``max_block``, its model length in blocks) is
# rank-invariant, the contexts are not visible on the host: the route needs a
# bound of at least 64K tokens (where long contexts are possible at all; the
# routed losses above are 3K / 9K contexts under a 3K / 9K bound) and at most 2M
# tokens (the 128 MB score buffer at S = 8; every buffer offset stays below 2^31
# bytes, the masked-store offset of the buffer descriptors). A short context
# under a long bound still takes the route: the contract is a long-context
# decode, as MiniMax-M3's.
SPLIT4_MIN_BLOCKS = 512
SPLIT4_MAX_BLOCKS = 16384
MAX_REQS = K.MAX_REQS  # one request per thread in the kernel's prefix sum
# rows (requests x S) the fused top-16 takes: its selector workgroups spin and
# must stay resident beside the scoring ones
TK_MAX_ROWS = K.TK_MAX_ROWS
TOPK = 16
_RESTORE_TILE = 512
_HIP_DEVICE_MALLOC_UNCACHED = 0x3
_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1


def enabled() -> bool:
    return os.environ.get("AITER_MINIMAX_M3_INDEX_SPLIT4", "1") != "0"


# ---------------------------------------------------------------------------
# Uncached IPC buffers, through aiter's HIP runtime handle (the copy torch
# loaded; versioned sonames of split ROCm layouts too). Never freed: they live
# as long as the process. The handle is shared, so its functions' argtypes are
# left alone and every argument is passed as an explicit ctypes value.
# ---------------------------------------------------------------------------
class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


def _hip() -> ctypes.CDLL:
    from aiter.jit.utils.hip_runtime import load_hip_runtime

    return load_hip_runtime()


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed: hipError {rc}")


def _alloc_uncached(nbytes: int) -> tuple[int, bytes]:
    hip = _hip()
    ptr = ctypes.c_void_p()
    _check(
        hip.hipExtMallocWithFlags(
            ctypes.byref(ptr),
            ctypes.c_size_t(nbytes),
            ctypes.c_uint(_HIP_DEVICE_MALLOC_UNCACHED),
        ),
        "hipExtMallocWithFlags",
    )
    _check(hip.hipMemset(ptr, ctypes.c_int(0), ctypes.c_size_t(nbytes)), "hipMemset")
    _check(hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
    handle = _IpcHandle()
    _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ptr), "hipIpcGetMemHandle")
    return ptr.value, bytes(bytearray(handle.reserved))


def _open_handle(raw: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(h.reserved, raw, 64)
    ptr = ctypes.c_void_p()
    _check(
        _hip().hipIpcOpenMemHandle(
            ctypes.byref(ptr), h, ctypes.c_uint(_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS)
        ),
        "hipIpcOpenMemHandle",
    )
    return ptr.value


class _DevicePointer:
    """A raw device allocation as a tensor (``__cuda_array_interface__``)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


_LUT: dict = {}


def nvfp4_e4m3_lut(device: torch.device) -> torch.Tensor:
    """[256] int64: byte j of entry s is e4m3_rn_satfinite(m_j * e4m3(s)) for the
    E2M1 magnitudes m = 0, 0.5, 1, 1.5, 2, 3, 4, 6."""
    lut = _LUT.get(device)
    if lut is None:
        scales = torch.arange(256, dtype=torch.uint8, device=device)
        scales = scales.view(torch.float8_e4m3fn).float()
        code = torch.arange(8, device=device)
        exp, man = code // 2, (code % 2).float()
        mags = torch.where(
            exp == 0, man * 0.5, torch.exp2((exp - 1).float()) * (1.0 + man * 0.5)
        )
        # e2m1 * e4m3 is exact in fp32; saturate, then round once to e4m3
        values = (scales[:, None] * mags[None, :]).clamp(-448.0, 448.0)
        lut = values.to(torch.float8_e4m3fn).view(torch.int64).reshape(256)
        _LUT[device] = lut
    return lut


# ---------------------------------------------------------------------------
# The group: aiter's TP group, as the caller set it up
# ---------------------------------------------------------------------------
def _tp_group():
    """aiter's TP group when it has four ranks, else None (rank-invariant)."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return None
    try:
        from aiter.dist.parallel_state import get_tp_group

        tp = get_tp_group()
    except Exception:  # noqa: BLE001 - no aiter TP group: the one-GPU scorer
        return None
    if tp is None or tp.world_size != K.WORLD or tp.cpu_group is None:
        return None
    return tp


@functools.cache
def _arch_ok() -> bool:
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx950"


def _agree(ok: bool, cpu_group) -> bool:
    import torch.distributed as dist

    flags = [None] * dist.get_world_size(group=cpu_group)
    dist.all_gather_object(flags, bool(ok), group=cpu_group)
    return all(flags)


class Split4Buffers:
    """This rank's receive buffers (scores [max_rows, width] fp32, index-q
    [4, max_rows, 128] e4m3, flag words), the peers' mapped ones, and the device
    call counter. Made by a collective on the TP CPU group, outside capture."""

    def __init__(self, tp, device: torch.device, query_len: int, width: int):
        import torch.distributed as dist

        self.rank = tp.rank_in_group
        self.device = device
        self.query_len = query_len
        self.width = width
        self.max_rows = MAX_REQS * query_len
        sizes = (self.max_rows * width * 4, K.WORLD * self.max_rows * K.D, K.FLAG_BYTES)
        self.nbytes = sum(sizes)
        # buffer offsets are 32-bit and a masked store's is 0x7FFFFFFF
        assert sizes[0] < 2**31 - 64, sizes[0]
        failure = None
        mine = []
        # every rank-local step that can fail (device memory included) comes
        # before an agreement, so a failure turns split4 off on every rank
        try:
            with torch.cuda.device(device):
                mine = [_alloc_uncached(n) for n in sizes]
                self.counts = torch.zeros(K.CNT_WORDS, dtype=torch.int32, device=device)
                self.lut = nvfp4_e4m3_lut(device)
        except Exception as error:  # noqa: BLE001 - agreed below
            failure = error
        if not _agree(failure is None, tp.cpu_group):
            raise RuntimeError(f"split4 buffers: allocation failed ({failure})")
        handles = [None] * K.WORLD
        dist.all_gather_object(handles, [h for _, h in mine], group=tp.cpu_group)
        try:
            with torch.cuda.device(device):
                self.ptrs = [
                    [
                        p if r == self.rank else _open_handle(handles[r][k])
                        for r in range(K.WORLD)
                    ]
                    for k, (p, _) in enumerate(mine)
                ]
            self.score_ptrs, self.iq_ptrs, self.flag_ptrs = self.ptrs
            self.score_rcv = torch.as_tensor(
                _DevicePointer(self.score_ptrs[self.rank], sizes[0]), device=device
            ).view(torch.float32)
            self.flags = torch.as_tensor(
                _DevicePointer(self.flag_ptrs[self.rank], K.FLAG_BYTES), device=device
            ).view(torch.int32)
            torch.cuda.synchronize(device)
        except Exception as error:  # noqa: BLE001 - agreed below
            failure = error
        if not _agree(failure is None, tp.cpu_group):
            raise RuntimeError(f"split4 buffers: peer mapping failed ({failure})")
        # the stream (and its capture state) of the last call: a call on another
        # stream is ordered after it (`_order_after_last`)
        self.last_stream = None
        self.last_capturing = False
        # one call at a time from this process's threads (TBO / DBO micro-batches):
        # the stream ordering and the enqueue of the push and the restore happen
        # under it, so two threads never interleave on the counter, the flags, the
        # index-q mailbox or the score buffer. Across ranks the calls must still
        # come in the same order (the threads' own schedule, e.g. TBO's yields).
        self.lock = threading.RLock()  # re-entered by the fused setup
        # the fused top-16's MARKER receive buffer (``_create_marker``): False
        # until a first eager top-16 call makes it, None once refused
        self.mark = False
        self.mark_ptrs = None
        self.mark_rows = 0
        # set (with _BUFFERS[key] = None) when a failed fused setup retired the
        # set: launches still holding it decline under the lock
        self.retired = False
        dist.barrier(group=tp.cpu_group)

    def calls(self) -> int:
        """Calls made so far on these buffers (the device counter; syncs)."""
        return int(self.counts[K.CNT_SC].item())

    def set_epoch(self, value: int) -> None:
        """Test hook: put the call counter and this rank's flag words at ``value``
        (every rank, between calls, then synchronize and barrier on the group)."""
        self.counts[K.CNT_SC] = value
        self.flags.fill_(value)


# (group name, group ranks, device index, S, width) -> Split4Buffers, or None once
# refused. The group is part of the key: a replaced TP group (other ranks) maps its
# own peers' buffers in a collective of its own.
_BUFFERS: dict = {}
# Guards _BUFFERS' check / create / publish: one setup collective at a time in a
# process (two threads could otherwise enter two setups and pair them differently
# across ranks), and a thread that finds a setup under way waits for its result.
_BUFFERS_LOCK = threading.RLock()
# Buffer sets a failed fused setup retired: kept alive for the process, since a
# graph captured before the failure still holds their raw addresses (the device
# counter and the LUT are torch allocations). Replaying such a graph after a real
# launch failure may meet peers whose counters disagree; the kernel's bounded
# waits then trap instead of hanging the GPUs.
_RETIRED: list = []
# Test hook: fail the fused warm-up after its launches (every rank sets it).
_TEST_FAIL_TOPK_WARM_UP = False


def buffers_key(tp, device_index: int, S: int, width: int) -> tuple:
    return (tp.unique_name, tuple(tp.ranks), device_index, S, width)


def buffers_for(device_index: int, S: int, max_block: int):
    """The current TP group's buffers of this shape class, or None (tests)."""
    tp = _tp_group()
    if tp is None:
        return None
    return _BUFFERS.get(buffers_key(tp, device_index, S, -(-max_block // 64) * 64))


@functools.cache
def _push_kernel(device_index: int, query_len: int, small: bool):
    """One launcher per device: a compiled FlyDSL handle is bound to the device
    it was compiled on (``_run_compiled`` keeps one handle a launcher)."""
    return K.compile_score_push(query_len, small)


@functools.cache
def _topk_kernel(device_index: int, query_len: int, small: bool, pins: bool):
    """The fused top-16 launcher of a device (``_push_kernel``)."""
    return K.compile_score_push(query_len, small, topk=True, pins=pins)


def _end_bytes(t: torch.Tensor) -> int:
    return (
        sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    ) * t.element_size()


@functools.cache
def _restore_kernel():
    import triton
    import triton.language as tl

    # one compiled variant for every stride and alignment (no "== 1" or
    # divisibility specialization): a capture never meets an uncompiled variant
    @triton.jit(
        do_not_specialize=[
            "Src",
            "Dst",
            "Lengths",
            "SRC_STRIDE",
            "DST_STRIDE",
            "DST_COL_STRIDE",
            "SCALE",
        ]
    )
    def _split4_restore(
        Src,
        Dst,
        Lengths,
        SRC_STRIDE,
        DST_STRIDE,
        DST_COL_STRIDE,
        SCALE,
        QUERY_LEN: tl.constexpr,
        TILE: tl.constexpr,
    ):
        """Row ``pid``'s live blocks (the blocks its visible tokens reach) from the
        rank-owned order (block 64 c + 4 j + r at 64 c + 16 r + j) into natural
        order, times SCALE (fp32, applied after the max as the one-GPU scorer
        does). Columns past the row's live blocks are not written."""
        row = tl.program_id(0)
        length = tl.load(Lengths + row // QUERY_LEN)
        live = (length - QUERY_LEN + row % QUERY_LEN + 1 + 127) // 128
        for t in range(tl.cdiv(live, TILE)):
            b = t * TILE + tl.arange(0, TILE)
            src = (b // 64) * 64 + (b % 4) * 16 + (b % 64) // 4
            ok = b < live
            v = tl.load(Src + row * SRC_STRIDE + src, mask=ok)
            tl.store(Dst + row * DST_STRIDE + b * DST_COL_STRIDE, v * SCALE, mask=ok)

    return _split4_restore


def split4_takes(
    batch: int,
    S: int,
    H: int,
    q_fp8: bool,
    max_block: int,
    min_reqs: int | None = None,
) -> bool:
    """Whether a call of these (rank-invariant) shapes may take the four-GPU route,
    from ``min_reqs`` requests (None: ``SPLIT4_MIN_REQS``)."""
    if min_reqs is None:
        min_reqs = SPLIT4_MIN_REQS
    return (
        enabled()
        and H == 1
        and q_fp8
        and S in SUPPORTED_S
        and min_reqs <= batch <= MAX_REQS
        and SPLIT4_MIN_BLOCKS <= max_block <= SPLIT4_MAX_BLOCKS
        and _arch_ok()
    )


def _order_after_last(buf: Split4Buffers, device) -> None:
    """Calls on one buffer set must reach the GPU in one order on every rank and
    must not overlap: a call reuses the counter, the flag words, the index-q and
    the score buffers of the one before. A call on another stream than the last
    one therefore waits for it (its restore included). Only between two eager
    streams or two streams of one capture: an eager call is complete before a
    graph that follows it replays, and a replay is ordered by its caller."""
    cur = torch.cuda.current_stream(device)
    capturing = torch.cuda.is_current_stream_capturing()
    last = buf.last_stream
    if last is not None and last != cur and capturing == buf.last_capturing:
        cur.wait_stream(last)
    buf.last_stream, buf.last_capturing = cur, capturing


def maybe_score_split4(
    idx_q,
    k_data,
    k_scale,
    block_table,
    seq_lens,
    S,
    H,
    sm_scale,
    max_block,
    out,
    min_reqs=None,
):
    """The scores of ``score_flydsl_nvfp4`` (k_round "e4m3", no CP shard) on four
    GPUs, written into ``out`` (allocated as ``alloc_score`` does when None), or
    None when the call takes the one-GPU scorer. Only the live blocks of each row
    are written, as the one-GPU scorer does. The caller has validated the
    arguments (``_validate_metadata``). ``min_reqs``: the route's request bound
    (None: ``SPLIT4_MIN_REQS``); it must be the same on every rank.

    The route is a function of rank-invariant values only (see the module
    docstring). A call that takes it but whose tensors this route cannot read
    (the NVFP4 page layout of `minimax_m3_index_score`'s cache views) raises
    instead of falling back: a rank-local fallback would leave the peers waiting
    in the collective."""
    from aiter import dtypes

    batch = seq_lens.shape[0]
    if not split4_takes(batch, S, H, idx_q.dtype == dtypes.fp8, max_block, min_reqs):
        return None
    tp = _tp_group()
    if tp is None:
        return None
    width = -(-max_block // 64) * 64
    device = idx_q.device
    key = buffers_key(tp, device.index, S, width)
    buf = _BUFFERS.get(key, False)
    if buf is False:
        buf = _create_buffers(key, tp, device, S, width)
    if buf is None:
        return None
    return _score_with(
        buf,
        idx_q,
        k_data,
        k_scale,
        block_table,
        seq_lens,
        S,
        H,
        sm_scale,
        max_block,
        out,
        batch,
    )


def _capturing(device) -> bool:
    """Whether ``device``'s current stream is capturing a graph."""
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _create_buffers(key, tp, device, S, width):
    """The buffers of ``key``, made once (a collective, eager only), or None."""
    with _BUFFERS_LOCK:
        buf = _BUFFERS.get(key, False)
        if buf is not False:
            return buf
        if _capturing(device):
            return None  # the same on every rank: they capture the same graphs
        try:
            buf = Split4Buffers(tp, device, S, width)
            _warm_up(buf, tp)
            logger.info(
                "minimax_m3 index split4: four-GPU decode scorer, %d rows a request, "
                "%d blocks, from %d requests by default; %.1f MiB of IPC buffers here",
                S,
                width,
                SPLIT4_MIN_REQS,
                buf.nbytes / 2**20,
            )
        except RuntimeError as error:  # agreed by every rank (setup and warm-up)
            logger.warning("minimax_m3 index split4 off: %s", error)
            buf = None
        _BUFFERS[key] = buf
        return buf


def _page_stride(k_data, k_scale, block_table) -> int:
    """The page stride of the NVFP4 index cache views (data [pages, 128, 64], then
    scale [pages, 128, 8] of one page); raises for layouts the route cannot read."""
    page_stride = k_data.stride(0)
    if (
        k_scale.stride(0) != page_stride
        or k_scale.data_ptr() != k_data.data_ptr() + K.PAGE_CODES
        or page_stride < K.PAGE_BYTES
        or k_data.stride(1) != 64
        or k_scale.stride(1) != 8
        or block_table.stride(1) != 1
    ):
        raise ValueError(
            "minimax_m3 index split4 reads the NVFP4 index cache as pages of "
            f"[{K.BLK} x 64 B data | {K.BLK} x 8 B scales] (page stride >= "
            f"{K.PAGE_BYTES}) and a row-major block table; set "
            "AITER_MINIMAX_M3_INDEX_SPLIT4=0 on every rank for other layouts"
        )
    return page_stride


def _score_with(
    buf,
    idx_q,
    k_data,
    k_scale,
    block_table,
    seq_lens,
    S,
    H,
    sm_scale,
    max_block,
    out,
    batch,
):
    """One routed call on ``buf`` (see ``maybe_score_split4``)."""
    page_stride = _page_stride(k_data, k_scale, block_table)

    from aiter.ops.flydsl.kernels.minimax_m3_index_score import alloc_score

    if out is None:
        out = alloc_score(batch, S, H, max_block, idx_q.device)
    rows = batch * S
    iq = (
        idx_q.view(rows, K.D)
        if idx_q.stride(0) == K.D and idx_q.stride(2) == 1
        else idx_q.reshape(rows, K.D).contiguous()
    )
    if not _launch(
        buf, iq, k_data, page_stride, block_table, seq_lens, sm_scale, out[0]
    ):
        return None  # retired by a failed fused setup (every rank): one GPU
    return out


def _push_args(buf, iq, pages, page_stride, block_table, seq_lens):
    """The push kernel's launcher and its arguments for this call."""
    device = buf.device
    batch, S, width = seq_lens.shape[0], buf.query_len, buf.width
    rows = batch * S
    exe = _push_kernel(device.index, S, batch <= K.GRID_SMALL_REQS)
    args = (
        iq.data_ptr(),
        pages.data_ptr(),
        buf.lut.data_ptr(),
        *buf.score_ptrs,
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        buf.counts.data_ptr(),
        *buf.flag_ptrs,
        *buf.iq_ptrs,
        int(buf.max_rows),
        int(page_stride),
        int(width),
        int(rows * width * 4),
        int(block_table.stride(0)),
        _end_bytes(block_table),
        int(batch),
        int(buf.rank),
        int(K.grid_for(batch, S)),
        0,  # the fused top-16's arguments, unused here
        0,
        0,
        0,
        0,
        0,
        torch.cuda.current_stream(device).cuda_stream,
    )
    return exe, args


def _restore(buf, seq_lens, sm_scale, dst):
    rows = seq_lens.shape[0] * buf.query_len
    score = buf.score_rcv[: rows * buf.width].view(rows, buf.width)
    _restore_kernel()[(rows,)](
        score,
        dst,
        seq_lens,
        score.stride(0),
        dst.stride(0),
        dst.stride(1),
        float(sm_scale * LOG2E),
        QUERY_LEN=buf.query_len,
        TILE=_RESTORE_TILE,
    )


def _launch(buf, iq, pages, page_stride, block_table, seq_lens, sm_scale, dst):
    """The push kernel, then the restore into ``dst`` [rows, max_block] (any
    strides), on the current stream of ``buf``'s device; False (nothing
    launched) once the set is retired."""
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    device = buf.device
    with buf.lock, torch.cuda.device(device):
        if buf.retired:
            return False
        _order_after_last(buf, device)
        exe, args = _push_args(buf, iq, pages, page_stride, block_table, seq_lens)
        _run_compiled(exe, *args)
        _restore(buf, seq_lens, sm_scale, dst)
    return True


def _warm_up(buf, tp) -> None:
    """Compile both push variants (<= GRID_SMALL_REQS requests and more) and run
    them once, then the restore on both score layouts, eagerly, at buffer setup
    (every rank, the same calls): a later capture of either variant finds a
    compiled launcher. The inputs are allocated and both launchers compiled
    without a launch (``_preload_compiled``) before a failure agreement on the TP
    group, and the launches are agreed too, so a rank-local failure (device
    memory, compilation, a launch error) turns the route off on every rank and
    no rank is left waiting in the kernel; raises RuntimeError then."""
    from aiter.ops.flydsl.kernels.tensor_shim import _preload_compiled

    device, S = buf.device, buf.query_len
    failure, calls = None, []
    try:
        with torch.cuda.device(device):
            pages = torch.zeros((1, K.PAGE_BYTES), dtype=torch.uint8, device=device)
            for batch in (1, K.GRID_SMALL_REQS + 1):
                rows = batch * S
                iq = torch.zeros((rows, K.D), dtype=torch.float8_e4m3fn, device=device)
                table = torch.zeros((batch, 1), dtype=torch.int32, device=device)
                seq = torch.full((batch,), S, dtype=torch.int32, device=device)
                # page-contiguous [rows, 64] and feature-contiguous [64, rows].T
                dsts = (
                    torch.empty((rows, 64), dtype=torch.float32, device=device),
                    torch.empty((64, rows), dtype=torch.float32, device=device).t(),
                )
                calls.append((iq, table, seq, dsts))
                _preload_compiled(
                    *_flat(_push_args(buf, iq, pages, K.PAGE_BYTES, table, seq))
                )
            _restore_kernel()
    except Exception as error:  # noqa: BLE001 - agreed below
        failure = error
    if not _agree(failure is None, tp.cpu_group):
        raise RuntimeError(f"split4 warm-up: setup failed ({failure})")
    try:
        before = buf.calls()
        for iq, table, seq, dsts in calls:
            _launch(buf, iq, pages, K.PAGE_BYTES, table, seq, 1.0, dsts[0])
            with torch.cuda.device(device):
                _restore(buf, seq, 1.0, dsts[1])
        torch.cuda.synchronize(device)
        if not _advanced(before, buf.calls(), len(calls)):
            raise RuntimeError("a warm-up launch did not run (call counter)")
    except Exception as error:  # noqa: BLE001 - agreed below
        failure = error
    if not _agree(failure is None, tp.cpu_group):
        raise RuntimeError(f"split4 warm-up: launch failed ({failure})")


def _advanced(before: int, after: int, n: int) -> bool:
    """Whether the int32 call counter went from ``before`` to ``after`` by ``n``
    (wrap-safe): every launch of a warm-up ran. A launch wrapper that rejects a
    submission may log instead of raising, so a clean synchronize alone does not
    show it."""
    return (after - before) & 0xFFFFFFFF == n


def _flat(exe_args):
    exe, args = exe_args
    return (exe, *args)


# ---------------------------------------------------------------------------
# The fused top-16 (``minimax_m3_index_split4_topk``)
# ---------------------------------------------------------------------------
def _f32_bits(x: float) -> int:
    """The int32 bits of ``x`` rounded to fp32 (as a Triton fp32 argument is)."""
    return struct.unpack("<i", struct.pack("<f", x))[0]


def _topk_small_variants(S: int) -> tuple:
    """The ``small`` push variants the fused top-16 reaches at S rows a request."""
    max_batch = TK_MAX_ROWS // S
    return (True, False) if max_batch > K.GRID_SMALL_REQS else (True,)


class _LaunchFailure(RuntimeError):
    """An agreed failure of a setup whose kernels had started on the buffers."""


def _topk_args(
    buf,
    mark,
    iq,
    pages,
    page_stride,
    block_table,
    seq_lens,
    scale_bits,
    ids,
    init,
    local,
):
    """The fused top-16 launcher and its arguments for this call; ``mark``: the
    receive buffer's (peer pointers, rows)."""
    mark_ptrs, mark_rows = mark
    device = buf.device
    batch, S, width = seq_lens.shape[0], buf.query_len, buf.width
    rows = batch * S
    grid = K.grid_for(batch, S)
    # one collector and one selector a row; the selectors stay few enough to be
    # resident beside the scoring workgroups
    assert grid >= 2 and min(grid - 1, rows) <= TK_MAX_ROWS, (grid, rows)
    assert rows <= mark_rows, rows
    exe = _topk_kernel(device.index, S, batch <= K.GRID_SMALL_REQS, bool(init or local))
    args = (
        iq.data_ptr(),
        pages.data_ptr(),
        buf.lut.data_ptr(),
        *mark_ptrs,
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        buf.counts.data_ptr(),
        *buf.flag_ptrs,
        *buf.iq_ptrs,
        int(buf.max_rows),
        int(page_stride),
        int(width),
        int(rows * width * 4),
        int(block_table.stride(0)),
        _end_bytes(block_table),
        int(batch),
        int(buf.rank),
        int(grid),
        ids.data_ptr(),
        int(ids.stride(1)),
        int(width),
        int(scale_bits),
        int(init),
        int(local),
        torch.cuda.current_stream(device).cuda_stream,
    )
    return exe, args


def _launch_topk_locked(buf, mark, *call):
    """The fused top-16 on the current stream; the caller holds ``buf.lock``."""
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    with torch.cuda.device(buf.device):
        _order_after_last(buf, buf.device)
        exe, args = _topk_args(buf, mark, *call)
        _run_compiled(exe, *args)


def _launch_topk(
    buf, iq, pages, page_stride, block_table, seq_lens, sm_scale, ids, init, local
) -> bool:
    """The fused top-16 into ``ids`` [1, >= rows, 16] on the current stream, or
    False (nothing launched) when the set has no published top-16 buffer or was
    retired. Checked under the lock the setup holds, so the answer is the setup's
    outcome, which every rank agreed on."""
    scale_bits = _f32_bits(float(sm_scale * LOG2E))
    with buf.lock:
        if buf.retired or not isinstance(buf.mark, torch.Tensor):
            return False
        _launch_topk_locked(
            buf,
            (buf.mark_ptrs, buf.mark_rows),
            iq,
            pages,
            page_stride,
            block_table,
            seq_lens,
            scale_bits,
            ids,
            init,
            local,
        )
    return True


def _free_marker(mine, opened, device) -> None:
    """Release a top-16 buffer no kernel ran on: close the peers' mapped handles,
    free the local allocation (best effort; logged)."""
    hip = _hip()
    try:
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)  # the MARKER fill
            for ptr in opened:
                _check(
                    hip.hipIpcCloseMemHandle(ctypes.c_void_p(ptr)),
                    "hipIpcCloseMemHandle",
                )
            if mine:
                _check(hip.hipFree(ctypes.c_void_p(mine)), "hipFree")
    except Exception as error:  # noqa: BLE001 - a leak at worst
        logger.warning("minimax_m3 index split4 top-16: release failed (%s)", error)


def _create_marker(buf, tp, key) -> None:
    """``buf``'s MARKER receive buffer [min(max_rows, TK_MAX_ROWS), width] fp32
    (uncached, mapped by the peers, all MARKER), then the fused kernels' warm-up:
    a collective on the TP CPU group, eager only, every rank-local failure agreed.
    Published (``buf.mark``) only once the warm-up succeeded on every rank. On a
    failure ``buf.mark`` is None (the fused route stays off for this shape class);
    a failure after the warm-up's kernels started also retires the whole set
    (``_BUFFERS[key] = None``: its counter, flags and mailbox may disagree across
    ranks), and leaves its memory mapped (a peer's kernel may still reach it);
    one before frees what it made. Caller holds _BUFFERS_LOCK and ``buf.lock``."""
    import torch.distributed as dist

    device = buf.device
    rows = min(buf.max_rows, TK_MAX_ROWS)
    nbytes = rows * buf.width * 4
    failure, mine, opened = None, (0, b""), []
    try:
        with torch.cuda.device(device):
            mine = _alloc_uncached(nbytes)
    except Exception as error:  # noqa: BLE001 - agreed below
        failure = error
    try:
        if not _agree(failure is None, tp.cpu_group):
            raise RuntimeError(f"allocation failed ({failure})")
        handles = [None] * K.WORLD
        dist.all_gather_object(handles, mine[1], group=tp.cpu_group)
        ptrs = []
        try:
            with torch.cuda.device(device):
                for r in range(K.WORLD):
                    if r == buf.rank:
                        ptrs.append(mine[0])
                    else:
                        ptrs.append(_open_handle(handles[r]))
                        opened.append(ptrs[-1])
                mark = torch.as_tensor(
                    _DevicePointer(mine[0], nbytes), device=device
                ).view(torch.int32)
                mark.fill_(K.MARKER)
            torch.cuda.synchronize(device)
        except Exception as error:  # noqa: BLE001 - agreed below
            failure = error
        if not _agree(failure is None, tp.cpu_group):
            raise RuntimeError(f"peer mapping failed ({failure})")
        # every rank's buffer is all MARKER before any rank pushes into it
        dist.barrier(group=tp.cpu_group)
        _warm_up_topk(buf, tp, (ptrs, rows))
    except _LaunchFailure as error:  # agreed by every rank
        logger.warning(
            "minimax_m3 index split4 off for this shape class (fused top-16 "
            "warm-up): %s",
            error,
        )
        buf.mark, buf.retired = None, True
        _RETIRED.append(buf)
        _BUFFERS[key] = None
        return
    except RuntimeError as error:  # agreed by every rank, before any launch
        logger.warning("minimax_m3 index split4 top-16 off: %s", error)
        buf.mark = None
        _free_marker(mine[0], opened, device)
        return
    buf.mark_ptrs, buf.mark_rows, buf.mark = ptrs, rows, mark
    logger.info(
        "minimax_m3 index split4: fused top-16 up to %d rows, %.1f MiB more "
        "IPC buffer here",
        TK_MAX_ROWS,
        nbytes / 2**20,
    )


def _warm_up_topk(buf, tp, mark) -> None:
    """Compile every fused variant the shape class reaches (``small``, pins) and
    run each once on the unpublished buffer ``mark``, eagerly, at setup (every
    rank, the same calls), as ``_warm_up`` does for the push: compile failures
    (RuntimeError) and launch failures (_LaunchFailure) are agreed, so the route
    turns off on every rank. The caller holds ``buf.lock``."""
    from aiter.ops.flydsl.kernels.tensor_shim import _preload_compiled

    device, S = buf.device, buf.query_len
    failure, calls = None, []
    try:
        with torch.cuda.device(device):
            pages = torch.zeros((1, K.PAGE_BYTES), dtype=torch.uint8, device=device)
            for small in _topk_small_variants(S):
                batch = 1 if small else K.GRID_SMALL_REQS + 1
                rows = batch * S
                iq = torch.zeros((rows, K.D), dtype=torch.float8_e4m3fn, device=device)
                table = torch.zeros((batch, 1), dtype=torch.int32, device=device)
                seq = torch.full((batch,), S, dtype=torch.int32, device=device)
                ids = torch.empty((1, rows, TOPK), dtype=torch.int32, device=device)
                for pins in (False, True):
                    init, local = (1, 1) if pins else (0, 0)
                    call = (iq, pages, K.PAGE_BYTES, table, seq, 0, ids, init, local)
                    calls.append(call)
                    exe, args = _topk_args(buf, mark, *call)
                    _preload_compiled(exe, *args)
    except Exception as error:  # noqa: BLE001 - agreed below
        failure = error
    if not _agree(failure is None, tp.cpu_group):
        raise RuntimeError(f"warm-up: setup failed ({failure})")
    try:
        before = buf.calls()
        for call in calls:
            _launch_topk_locked(buf, mark, *call)
        torch.cuda.synchronize(device)
        if not _advanced(before, buf.calls(), len(calls)):
            raise RuntimeError("a warm-up launch did not run (call counter)")
        if _TEST_FAIL_TOPK_WARM_UP:
            raise RuntimeError("injected (test)")
    except Exception as error:  # noqa: BLE001 - agreed below
        failure = error
    if not _agree(failure is None, tp.cpu_group):
        raise _LaunchFailure(f"warm-up: launch failed ({failure})")


def topk_warm_up_calls(S: int) -> int:
    """Calls the fused top-16's setup makes on the buffers (tests)."""
    return 2 * len(_topk_small_variants(S))


def _check_topk_out(topk_idx, rows, device) -> None:
    if not (
        isinstance(topk_idx, torch.Tensor)
        and topk_idx.dtype == torch.int32
        and topk_idx.dim() == 3
        and topk_idx.shape[0] == 1
        and topk_idx.shape[1] >= rows
        and topk_idx.shape[2] == TOPK
        and topk_idx.stride(2) == 1
        and (rows <= 1 or topk_idx.stride(1) >= TOPK)
        and topk_idx.device == device
    ):
        raise ValueError(
            "topk_idx must be int32 [1, >= rows, 16] (unit last stride, rows not "
            "overlapping) on idx_q's device"
        )


def minimax_m3_index_split4_topk(
    idx_q,
    k_data,
    k_scale,
    block_table,
    seq_lens,
    S,
    H,
    sm_scale,
    max_block,
    topk_idx,
    init_blocks: int = 0,
    local_blocks: int = 0,
    min_reqs: int | None = None,
) -> bool:
    """The MiniMax-M3 NVFP4 decode index scorer and its top-16 selection in one
    launch on the four GPUs of aiter's TP group (opt-in; see the module
    docstring). Arguments as ``score_flydsl_nvfp4`` (``k_round="e4m3"``, no CP
    shard, no ``out``) plus ``topk_idx`` [1, >= rows, 16] int32 and the pins
    ``init_blocks`` / ``local_blocks`` of ``sparse_pa_nvfp4_decode``.

    Returns True when the fused route took the call: ``topk_idx[0, :rows]`` then
    holds, per row, exactly the ids ``sparse_pa_nvfp4_decode(..., index_score=
    <the scorer's out>, init_blocks=init_blocks, local_blocks=local_blocks)``
    would select and store (descending score, ties to the larger block, NaN on
    top, the pins, -1 past the row's live blocks), ready for the attention's
    ``topk_idx`` path. Returns False when the caller must use its usual path
    (scorer plus selection), which is the case for anything outside the split4
    route (``split4_takes`` with ``min_reqs``), above TK_MAX_ROWS rows, without
    a four-rank TP group, after an agreed setup failure, and in a capture before
    an eager call made the buffers. ``min_reqs`` None: TK_MAX_ROWS // S requests
    (16 at S = 8; the split4 scorer's own default, 32, never fits 128 rows). Every rank of the group must make the same
    calls in the same order, with the same shapes, ``min_reqs`` and pins; the
    route is rank-invariant. Invalid arguments raise ValueError (with the route
    switched on, on gfx950; elsewhere the call returns False first)."""
    if not enabled() or not _arch_ok():
        return False  # the caller's path, before the scorer's arch validation
    if min_reqs is not None and (
        isinstance(min_reqs, bool) or not isinstance(min_reqs, int) or min_reqs < 1
    ):
        raise ValueError(f"min_reqs must be a positive int or None, got {min_reqs!r}")
    for name, v in (("init_blocks", init_blocks), ("local_blocks", local_blocks)):
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**31:
            raise ValueError(f"{name} must be a non-negative int, got {v!r}")
    from aiter import dtypes
    from aiter.ops.flydsl.kernels.minimax_m3_index_score import _validate_call

    _validate_call(
        idx_q,
        k_data,
        S,
        H,
        max_block,
        block_table,
        seq_lens,
        None,
        None,
        k_scale,
        "e4m3",
        1,
        0,
        sm_scale,
    )
    batch = seq_lens.shape[0]
    rows = batch * S
    _check_topk_out(topk_idx, rows, idx_q.device)
    if min_reqs is None:
        min_reqs = max(1, TK_MAX_ROWS // S)
    if rows > TK_MAX_ROWS or not split4_takes(
        batch, S, H, idx_q.dtype == dtypes.fp8, max_block, min_reqs
    ):
        return False
    tp = _tp_group()
    if tp is None:
        return False
    width = -(-max_block // 64) * 64
    device = idx_q.device
    key = buffers_key(tp, device.index, S, width)
    buf = _BUFFERS.get(key, False)
    if buf is False:
        buf = _create_buffers(key, tp, device, S, width)
    if buf is None:
        return False
    if buf.mark is False and not _capturing(device):
        with _BUFFERS_LOCK:
            if buf.mark is False and not buf.retired:
                # hold the launches of other host threads on this shape class
                # until the setup (a collective with launches) is done
                with buf.lock:
                    _create_marker(buf, key=key, tp=tp)
    page_stride = _page_stride(k_data, k_scale, block_table)
    iq = (
        idx_q.view(rows, K.D)
        if idx_q.stride(0) == K.D and idx_q.stride(2) == 1
        else idx_q.reshape(rows, K.D).contiguous()
    )
    # False: refused, retired, or a capture before the first eager call (the
    # setup's agreed outcome, read under the lock it holds)
    return _launch_topk(
        buf,
        iq,
        k_data,
        page_stride,
        block_table,
        seq_lens,
        sm_scale,
        topk_idx,
        init_blocks,
        local_blocks,
    )
