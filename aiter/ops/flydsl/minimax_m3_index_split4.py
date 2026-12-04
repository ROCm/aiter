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

``score_flydsl_nvfp4`` (``minimax_m3_index_score_nvfp4_flydsl``) calls
``maybe_score_split4`` first and takes its result when it is not None, so a TP4
caller gets the split with no change: same arguments, the same scores in its
``out`` (bit for bit on every live block), only faster from SPLIT4_MIN_REQS
requests.

The route depends only on values every rank of the TP group shares: the
switch, the architecture, the group (aiter's ``parallel_state`` TP group, which
must have four ranks), the call's shapes (one index head a rank, an e4m3 query,
``S`` rows a request, the request count), whether the buffers exist, and
whether the stream is capturing. The scorer is a collective: every rank of the
group must make the same calls in the same order, with the same request count
and ``S``; a rank that takes the other route, or skips a call, deadlocks the
others. The caller's NVFP4 index-K cache must hold the same pages on every rank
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
"""

import ctypes
import functools
import logging
import os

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
SUPPORTED_S = (8,)
SPLIT4_MIN_REQS = 32
MAX_REQS = K.MAX_REQS  # one request per thread in the kernel's prefix sum
_RESTORE_TILE = 512
_HIP_DEVICE_MALLOC_UNCACHED = 0x3
_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1


def enabled() -> bool:
    return os.environ.get("AITER_MINIMAX_M3_INDEX_SPLIT4", "1") != "0"


# ---------------------------------------------------------------------------
# Uncached IPC buffers (ctypes on torch's own HIP runtime: an image can carry
# several libamdhip64.so). Never freed: they live as long as the process.
# ---------------------------------------------------------------------------
class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


@functools.cache
def _hip() -> ctypes.CDLL:
    path = os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so")
    lib = ctypes.CDLL(path if os.path.exists(path) else "libamdhip64.so")
    lib.hipExtMallocWithFlags.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _IpcHandle,
        ctypes.c_uint,
    ]
    return lib


def _check(rc: int, what: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{what} failed: hipError {rc}")


def _alloc_uncached(nbytes: int) -> tuple[int, bytes]:
    hip = _hip()
    ptr = ctypes.c_void_p()
    _check(
        hip.hipExtMallocWithFlags(
            ctypes.byref(ptr), nbytes, _HIP_DEVICE_MALLOC_UNCACHED
        ),
        "hipExtMallocWithFlags",
    )
    _check(hip.hipMemset(ptr, 0, nbytes), "hipMemset")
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
            ctypes.byref(ptr), h, _HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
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


def _end_bytes(t: torch.Tensor) -> int:
    return (
        sum((n - 1) * s for n, s in zip(t.shape, t.stride())) + 1
    ) * t.element_size()


@functools.cache
def _restore_kernel():
    import triton
    import triton.language as tl

    @triton.jit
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


def split4_takes(batch: int, S: int, H: int, q_fp8: bool) -> bool:
    """Whether a call of these (rank-invariant) shapes may take the four-GPU route."""
    return (
        enabled()
        and H == 1
        and q_fp8
        and S in SUPPORTED_S
        and SPLIT4_MIN_REQS <= batch <= MAX_REQS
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
    idx_q, k_data, k_scale, block_table, seq_lens, S, H, sm_scale, max_block, out
):
    """The scores of ``score_flydsl_nvfp4`` (k_round "e4m3", no CP shard) on four
    GPUs, written into ``out`` (allocated as ``alloc_score`` does when None), or
    None when the call takes the one-GPU scorer. Only the live blocks of each row
    are written, as the one-GPU scorer does. The caller has validated the
    arguments (``_validate_metadata``).

    The route is a function of rank-invariant values only (see the module
    docstring). A call that takes it but whose tensors this route cannot read
    (the NVFP4 page layout of `minimax_m3_index_score`'s cache views) raises
    instead of falling back: a rank-local fallback would leave the peers waiting
    in the collective."""
    from aiter import dtypes

    batch = seq_lens.shape[0]
    if not split4_takes(batch, S, H, idx_q.dtype == dtypes.fp8):
        return None
    tp = _tp_group()
    if tp is None:
        return None
    width = -(-max_block // 64) * 64
    device = idx_q.device
    key = buffers_key(tp, device.index, S, width)
    buf = _BUFFERS.get(key, False)
    if buf is False:
        if torch.cuda.is_current_stream_capturing():
            return None  # the same on every rank: they capture the same graphs
        try:
            buf = Split4Buffers(tp, device, S, width)
            logger.info(
                "minimax_m3 index split4: four-GPU decode scorer, %d rows a request, "
                "%d blocks, from %d requests; %.1f MiB of IPC buffers on this GPU",
                S,
                width,
                SPLIT4_MIN_REQS,
                buf.nbytes / 2**20,
            )
        except RuntimeError as error:  # agreed by every rank
            logger.warning("minimax_m3 index split4 off: %s", error)
            buf = None
        _BUFFERS[key] = buf
    if buf is None:
        return None

    # the page views: data [pages, 128, 64] then scale [pages, 128, 8] of one page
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

    from aiter.ops.flydsl.kernels.minimax_m3_index_score import alloc_score
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    rows = batch * S
    if out is None:
        out = alloc_score(batch, S, H, max_block, device)
    with torch.cuda.device(device):
        _order_after_last(buf, device)
        iq = (
            idx_q.view(rows, K.D)
            if idx_q.stride(0) == K.D and idx_q.stride(2) == 1
            else idx_q.reshape(rows, K.D).contiguous()
        )
        exe = _push_kernel(device.index, S, batch <= K.GRID_SMALL_REQS)
        args = (
            iq.data_ptr(),
            k_data.data_ptr(),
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
            torch.cuda.current_stream(device).cuda_stream,
        )
        _run_compiled(exe, *args)
        score = buf.score_rcv[: rows * width].view(rows, width)
        dst = out[0]
        _restore_kernel()[(rows,)](
            score,
            dst,
            seq_lens,
            score.stride(0),
            dst.stride(0),
            dst.stride(1),
            float(sm_scale * LOG2E),
            QUERY_LEN=S,
            TILE=_RESTORE_TILE,
        )
    return out
