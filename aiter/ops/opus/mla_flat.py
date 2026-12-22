# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Opus fp8 MLA decode on flat-row plans (gfx950).

q/o rows are ``token * H + head``; the host planner cuts each request into 128-row chunks and its
KV into pieces balanced over the XCDs and their workgroups, stage 1 runs the pieces, and a merge
combines the split chunks' bf16 partials. Built for MTP decode, where a request's tokens and heads
pack into whole workgroups at any head count (96 heads under 8-way round-robin CP, 12 or 16 without).

The output-only ``mla_decode_fwd`` route can instead derive work directly from GPU metadata
on MI355X. It supports single-token H96 and 8-way round-robin H96/H128, using the live
indptrs and scales on each graph replay. The route requires contiguous, aligned FP8 inputs,
a cache below 4 GiB and an index capacity of 768-32768 entries per request on average.
These are dispatch bounds, not assumed sequence lengths. Other calls keep the existing
dispatch. No explicit host plan is required.

Explicit plan usage, once per decode step (built on the CPU, outside any CUDA graph)::

    dec = OpusMlaFlatDecode(max_batch=128, max_q_len=q_len, num_heads=num_heads)
    # a step where supports(num_heads, q_len, cp_world_size, bs, kv_dtype=kv.dtype):
    dec.plan(kv_indptr_host, q_len, num_heads, cp_world_size)
    lse = dec(q, kv, out, qo_indptr, kv_indptr, kv_indices, sm_scale, q_scale, kv_scale,
              g_kv_indptr, cp_world_size, cp_rank)

The plan and partial buffers keep fixed addresses, so a graph captured around ``__call__`` replays
with every later plan of up to ``max_batch`` requests.

``q_len`` is either one token count for the whole batch or a per-request array, so a step of
adaptive verification carries each request's own query count instead of a uniform rectangle. The
kernel already reads the causal span from ``qo_indptr`` and takes its rows from the work item, so
only the planner distinguishes the two.

Requirements (``unsupported_reason``): gfx950, fp8 Q / KV with per-tensor descales, 576-wide
KV rows, page_size 1, one KV head, a KV cache below 4 GiB, causal decode, and at most
``128 * max_chunks`` rows (``q_len * num_heads``) for the widest request. A plan that needs more
than ``item_cap`` work items makes ``plan`` raise a ``ValueError`` naming both numbers; a decoder
given ``max_q_len`` and ``num_heads`` sizes ``item_cap`` so that no plan of up to ``max_batch``
such requests does (``item_cap_for``), and given neither takes 1024 (128 heads x 8 tokens x batch
128 under CP takes all 1024 at uniform contexts and about 1200 at mixed ones). Each item holds about
128.5 KiB of partials (``ITEM_BYTES``).

When to use it (``min_batch``; ``supports`` adds the requirements). Speedup over the faster of
the original ``mla_decode_fwd`` paths (asm or ``AITER_MLA_USE_OPUS=1``), on MI355X at 8k and
131k tokens of context per request and batch 1-64. Rows per request are ``q_len * num_heads``.
Only the measured head counts and CP sizes take the kernel (``MEASURED_HEADS``, up to 8 tokens).

- Use it for 2 or more query tokens per request: with round-robin CP (2-, 4- and 8-way) from 96
  rows per request (0.97-3.54x from batch 8, 0.91-2.90x at batch 1-4), without CP at 48 or 96
  heads at any batch (1.03-2.23x) and at 12 or 16 heads from batch 4 (0.99-1.32x).
- Keep ``mla_decode_fwd`` with CP under 96 rows per request (0.59-1.22x), without CP at 12 or 16
  heads at batch 1-2 (0.90-1.32x at 8k, 0.73-1.08x at 131k) and at 16 heads with 3-4 tokens
  below batch 8 (0.92-1.00x of the default path at batch 4, 1.05-1.11x at batch 8), and with one
  token per request, except from batch 8 at 96 or more heads with CP and at 48 or more heads
  without (1.02-2.77x).

Toolchain: the kernel keeps O in all 256 AccVGPRs and issues its PV MFMAs as inline asm, so the
module is built with ``--amdgpu-mfma-vgpr-form`` to keep the compiler's own MFMA results out of
the AccVGPRs. Validated with ROCm 7.2.4 and ROCm 10.1.
"""

import functools
import math

import numpy as np
import torch

from ...jit.utils.chip_info import (
    get_cu_num_device,
    get_gfx_runtime,
    get_gfx_runtime_device,
)
from ...utility import dtypes
from .mla import (
    DECODE_MD_NAME,
    opus_mla_decode_csr_fwd,
    opus_mla_decode_flat_fwd,
    opus_mla_decode_flat_plan,
)

SLOT_ROWS = 128  # rows per chunk and per partial slot
NUM_XCD = 8
MAX_CHUNKS = 8
KV_DIM = 576  # 512 latent + 64 rope lanes
KV_BYTES_LIMIT = 1 << 32  # KV is addressed through one 32-bit buffer descriptor
# Dedicated three-compute-wave H96 path: cap slots by batch, keeping all
# workgroups in one pass and avoiding overly short KV pieces on small batches.
_H96_SPLITS = (64, 80, 64, 48, 48, 40)
CP_MIN_ROWS = 96
ONE_TOKEN_MIN_BATCH = 8
# The grid min_batch's boundaries were measured on (MI355X, batch 1-64, 1k-131k tokens of context
# per request): head counts by round-robin CP size (1 is no CP), at 1 to MEASURED_MAX_Q tokens.
MEASURED_HEADS = {
    1: (12, 16, 48, 96),
    2: (96,),
    4: (96,),
    8: (12, 16, 32, 64, 96, 128),
}
MEASURED_MAX_Q = 8
# Partials a work item holds: SLOT_ROWS rows of bf16 O (512 lanes) and fp32 LSE, about 128.5 KiB.
ITEM_BYTES = SLOT_ROWS * (512 * 2 + 4)


def _csr_splits(batch: int, heads: int, q_len: int, cp: int, capacity: int) -> int:
    """Static columns per request. The GPU redistributes and clips them on replay."""
    if batch <= 0 or not 768 * batch <= capacity <= 32768 * batch:
        return 0
    if cp == 1:
        if heads != 96 or q_len != 1 or batch > 64:
            return 0
        if batch <= len(_H96_SPLITS):
            return _H96_SPLITS[batch - 1]
        return min(16 if capacity <= batch * 4096 else 64, 256 // batch)
    if cp != 8 or batch > 96:
        return 0
    if not ((heads == 128 and 5 <= q_len <= 8) or (heads == 96 and q_len in (3, 4))):
        return 0
    if capacity <= 1536 * batch:
        if batch == 1:
            return 8
        if batch > 8:
            return 1
        if batch == 8 and capacity <= 1152 * batch:
            return 1 if q_len >= 7 else 2
        return 4
    # Each XCD needs depth workers per column. Do not put the remainder
    # in a second wave of workgroups on just one or two XCDs.
    depth = -(-heads * q_len // SLOT_ROWS)
    return max(1, min(16, NUM_XCD * (32 // depth) // batch))


@functools.lru_cache(maxsize=1)
def _csr_kernel_available() -> bool:
    """A persistent JIT directory may still contain the pre-CSR Opus module."""
    import ctypes

    from ... import logger
    from ...jit.core import build_ctypes_module

    path = build_ctypes_module(DECODE_MD_NAME)
    if hasattr(ctypes.CDLL(path), "opus_mla_decode_csr_fwd"):
        return True
    logger.warning("Rebuild %s to enable MLA device CSR; using legacy dispatch", path)
    return False


def try_csr_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    work_info: torch.Tensor,
    reduce_indptr: torch.Tensor,
    q_len: int,
    scale: float | None,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
    g_kv_indptr: torch.Tensor | None,
    cp: int,
    rank: int,
) -> torch.Tensor | None:
    """Native output-only path. No host plan, synchronization or data-dependent allocation."""
    if q.ndim != 3 or q.dtype != torch.float8_e4m3fn or not q.is_cuda:
        return None
    total_q, heads, width = q.shape
    batch = qo_indptr.numel() - 1
    splits = _csr_splits(batch, heads, q_len, cp, kv_indices.numel())
    if (
        not splits
        or total_q != batch * q_len
        or width != KV_DIM
        or kv.ndim != 4
        or kv.shape[1:] != (1, 1, KV_DIM)
        or kv.dtype != q.dtype
        or not 0 < kv.numel() < KV_BYTES_LIMIT
        or out.shape != (total_q, heads, 512)
        or out.dtype != torch.bfloat16
        or (
            scale is not None
            and (
                not isinstance(scale, (int, float))
                or not math.isfinite(scale)
                or scale < 0
            )
        )
        or not 0 <= rank < cp
        or (g_kv_indptr is not None) != (cp > 1)
        or get_gfx_runtime_device(q.device.index) != "gfx950"
        or get_cu_num_device(q.device.index) != 256
    ):
        return None
    offsets = (qo_indptr, kv_indptr)
    if g_kv_indptr is not None:
        offsets += (g_kv_indptr,)
    if (
        any(p.shape != (batch + 1,) for p in offsets)
        or kv_indices.ndim != 1
        or work_info.ndim != 2
        or work_info.shape[1] != 8
        or work_info.shape[0] < batch
        or reduce_indptr.numel() < batch + 1
    ):
        return None
    ints = (*offsets, kv_indices, work_info, reduce_indptr)
    if (
        any(t.dtype != torch.int32 for t in ints)
        or any(t.dtype != torch.float32 or t.numel() != 1 for t in (q_scale, kv_scale))
        or any(
            t.device != q.device or not t.is_contiguous()
            for t in (q, kv, out, q_scale, kv_scale, *ints)
        )
        or any(t.data_ptr() % 16 for t in (q, kv, out))
        or not _csr_kernel_available()
    ):
        return None
    units = partials = partial_lse = None
    if splits > 1 or batch > NUM_XCD:
        depth = -(-q_len * heads // SLOT_ROWS)
        chunks = batch * depth
        # Normally unsplit batches reserve only a small pool for skewed requests.
        slots = chunks * splits if splits > 1 else depth * min(batch, 16)
        small_h96 = cp == 1 and batch <= len(_H96_SPLITS)
        rows = slots * (heads if small_h96 else SLOT_ROWS)
        # Striped partials store a pair per row, not just the partial LSE.
        stats = 2 if small_h96 or (1 < splits <= 8 and cp > 1) else 1
        units = torch.empty((chunks, 4), dtype=torch.int32, device=q.device)
        partials = torch.empty((rows, 512), dtype=torch.bfloat16, device=q.device)
        partial_lse = torch.empty(rows * stats, dtype=torch.float32, device=q.device)
    lse = torch.empty((total_q, heads), dtype=torch.float32, device=q.device)
    opus_mla_decode_csr_fwd(
        q,
        kv,
        qo_indptr,
        kv_indptr,
        kv_indices,
        work_info,
        reduce_indptr,
        units,
        partials,
        partial_lse,
        out,
        lse,
        q_scale,
        kv_scale,
        KV_DIM**-0.5 if scale is None else scale,
        g_kv_indptr,
        cp,
        rank,
        splits,
    )
    return lse


def unsupported_reason(
    num_heads: int,
    q_len: int,
    *,
    kv_dtype: torch.dtype,
    q_dtype: torch.dtype | None = None,
    kv_dim: int = KV_DIM,
    page_size: int = 1,
    kv_bytes: int = 0,
    max_chunks: int = MAX_CHUNKS,
) -> str | None:
    """Why the kernel cannot run a causal decode of ``q_len`` query tokens per request over
    ``num_heads`` heads on these inputs, or None. ``q_dtype`` defaults to ``kv_dtype``;
    ``kv_bytes`` is the KV cache's size in bytes (0 skips the check)."""
    gfx = get_gfx_runtime()
    if gfx != "gfx950":
        return f"arch {gfx} (needs gfx950)"
    for name, dtype in (("KV", kv_dtype), ("Q", q_dtype or kv_dtype)):
        if dtype != dtypes.fp8:
            return f"{name} dtype {dtype} (needs {dtypes.fp8})"
    if kv_dim != KV_DIM:
        return f"KV rows of {kv_dim} (needs {KV_DIM})"
    if page_size != 1:
        return f"page size {page_size} (needs 1)"
    if kv_bytes >= KV_BYTES_LIMIT:
        return f"a KV cache of {kv_bytes / 2**30:.2f} GiB (needs less than 4 GiB)"
    if q_len * num_heads > SLOT_ROWS * max_chunks:
        return (
            f"{q_len} tokens x {num_heads} heads (needs at most "
            f"{SLOT_ROWS * max_chunks} rows per request)"
        )
    return None


def min_batch(num_heads: int, q_len: int, cp_world_size: int = 1) -> int | None:
    """Smallest batch at which this kernel is the one to use over ``mla_decode_fwd`` for
    ``q_len`` query tokens per request over ``num_heads`` heads, or None where
    ``mla_decode_fwd`` stays the choice at every batch ("When to use it" above). The answer
    depends on the shape only, so a caller that captures CUDA graphs per batch can ask it once
    per graph.

    The boundaries were measured on MI355X at batch 1-64 and 1k to 131k tokens of context per
    request, on the grid ``MEASURED_HEADS`` names: without CP at 12, 16, 48 and 96 heads, with
    8-way round-robin CP at 12, 16, 32, 64, 96 and 128 heads, with 2- and 4-way at 96, each at
    1 to ``MEASURED_MAX_Q`` (8) tokens. Any other shape (another head count or CP size, more
    tokens) gets None and stays on ``mla_decode_fwd``. On gfx950 parts other than MI355X the
    boundaries are unmeasured, and this does not tell the parts apart.
    """
    if not 1 <= q_len <= MEASURED_MAX_Q:
        return None
    if num_heads not in MEASURED_HEADS.get(cp_world_size, ()):
        return None
    if q_len == 1:
        wide = num_heads >= (96 if cp_world_size > 1 else 48)
        return ONE_TOKEN_MIN_BATCH if wide else None
    if cp_world_size > 1:
        return 1 if q_len * num_heads >= CP_MIN_ROWS else None
    if num_heads in (48, 96):
        return 1
    return 8 if num_heads == 16 and q_len in (3, 4) else 4


def supports(
    num_heads: int,
    q_len: int,
    cp_world_size: int,
    batch: int,
    *,
    kv_dtype: torch.dtype,
    q_dtype: torch.dtype | None = None,
    kv_dim: int = KV_DIM,
    page_size: int = 1,
    kv_bytes: int = 0,
    max_chunks: int = MAX_CHUNKS,
) -> bool:
    """Whether to run a decode step of ``batch`` requests of up to ``q_len`` query tokens through
    this kernel instead of ``mla_decode_fwd``: it can (``unsupported_reason``, for a decoder of
    ``max_chunks``) and is the faster one there (``min_batch``)."""
    least = min_batch(num_heads, q_len, cp_world_size)
    return (
        least is not None
        and batch >= least
        and unsupported_reason(
            num_heads,
            q_len,
            kv_dtype=kv_dtype,
            q_dtype=q_dtype,
            kv_dim=kv_dim,
            page_size=page_size,
            kv_bytes=kv_bytes,
            max_chunks=max_chunks,
        )
        is None
    )


def item_cap_for(
    max_batch: int, max_q_len: int, num_heads: int, num_workers: int
) -> int:
    """Work items enough for any plan of up to ``max_batch`` requests of up to ``max_q_len``
    query tokens over ``num_heads`` heads, at any contexts. The planner makes one item per
    (request, chunk) unit and one more per cut: a workgroup's share ends in at most one cut, and
    an XCD boundary cuts at most one request, across its chunks. A decoder holds ``ITEM_BYTES``
    (about 128.5 KiB) of partials per item: 128.5 MiB at 1024 items, about 553 MiB for 128 heads
    x 8 tokens at ``max_batch`` 512 on 256 workgroups (4408 items)."""
    chunks = -(-max_q_len * num_heads // SLOT_ROWS)
    return (max_batch + NUM_XCD - 1) * chunks + num_workers


class OpusMlaFlatDecode:
    """Persistent plan, partial buffers and planner state of the flat-row decode on one device.

    With round-robin CP the merge normally loads 4 partials per round trip. On MI355X, up to
    8 short 128-head requests with 5-8 query tokens share KV tiles within an XCD and spread
    the pieces across XCDs. A single such request with 8-way CP uses the 16-deep merge, as
    does non-CP decode. The general planner still handles ragged steps and smaller buffers.
    """

    def __init__(
        self,
        max_batch: int,
        max_chunks: int = MAX_CHUNKS,
        item_cap: int | None = None,
        num_workers: int | None = None,
        device: torch.device | None = None,
        *,
        max_q_len: int | None = None,
        num_heads: int | None = None,
    ):
        """``item_cap`` defaults to ``item_cap_for(max_batch, max_q_len, num_heads, ...)`` when
        both ``max_q_len`` and ``num_heads`` are given, and to 1024 when neither is; one without
        the other raises a ``ValueError``. The partials take ``item_cap * ITEM_BYTES`` of device
        memory (about 128.5 KiB per item)."""
        if (max_q_len is None) != (num_heads is None):
            raise ValueError(
                "give both max_q_len and num_heads to size item_cap, or neither "
                f"(got max_q_len={max_q_len}, num_heads={num_heads})"
            )
        assert (
            not torch.cuda.is_current_stream_capturing()
        ), "create OpusMlaFlatDecode outside graph capture"
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        if num_workers is None:
            num_workers = torch.cuda.get_device_properties(
                self.device
            ).multi_processor_count
        if num_workers % NUM_XCD:
            raise ValueError(
                f"num_workers {num_workers} is not a multiple of {NUM_XCD}"
            )
        if item_cap is None:
            if max_q_len is not None:
                if max_q_len * num_heads > SLOT_ROWS * max_chunks:
                    raise ValueError(
                        f"{max_q_len} tokens x {num_heads} heads > "
                        f"{SLOT_ROWS * max_chunks} rows"
                    )
                item_cap = item_cap_for(max_batch, max_q_len, num_heads, num_workers)
            else:
                item_cap = 1024
        self.max_batch = max_batch
        self.max_chunks = max_chunks
        self.num_workers = num_workers
        self.item_cap = item_cap
        self.max_units = max_batch * max_chunks
        n_wip = num_workers + 1
        n_wis = item_cap * 8
        self.plan_ints = n_wip + n_wis + self.max_units * 4
        i32 = {"dtype": torch.int32, "device": self.device}
        self.plan_buf = torch.zeros(self.plan_ints, **i32)
        self.work_indptr = self.plan_buf[:n_wip]
        self.work_info = self.plan_buf[n_wip : n_wip + n_wis]
        self.unit_info = self.plan_buf[n_wip + n_wis :]
        self.o_accum = torch.empty(
            item_cap * SLOT_ROWS, 512, dtype=torch.bfloat16, device=self.device
        )
        self.lse_accum = torch.empty(
            item_cap * SLOT_ROWS, dtype=torch.float32, device=self.device
        )
        # Two pinned staging buffers: one is rewritten while the other's copy may be in flight.
        # The planner's buffers are host memory whatever the caller's default device is.
        self._host = [
            torch.zeros(self.plan_ints, dtype=torch.int32, device="cpu").pin_memory()
            for _ in range(2)
        ]
        self._events = [torch.cuda.Event(), torch.cuda.Event()]
        self._busy = [False, False]
        self._stats = torch.zeros(2, dtype=torch.int32, device="cpu")
        self._step = 0
        self.last = {}

    def _staging(self) -> torch.Tensor:
        slot = self._step & 1
        if self._busy[slot]:
            self._events[slot].synchronize()
        return self._host[slot]

    def _publish(self, host: torch.Tensor) -> None:
        slot = self._step & 1
        self.plan_buf.copy_(host, non_blocking=True)
        self._events[slot].record()
        self._busy[slot] = True
        self._step += 1

    def plan(
        self,
        kv_indptr: np.ndarray | torch.Tensor,
        q_len: int | np.ndarray | torch.Tensor,
        num_heads: int,
        cp_world_size: int = 1,
        bucketed: bool = True,
    ) -> dict:
        """Builds this step's plan from the host rank-local ``kv_indptr`` [B+1] and queues its copy
        to the GPU on the current stream. Returns {bs, items, units}.

        ``q_len`` is either one token count for the whole batch or a per-request [B] array (a [B+1]
        indptr is also accepted), which is what adaptive verification produces: a decode step then
        carries per-request query counts instead of a uniform rectangle. ``bucketed`` groups each
        XCD's requests by chunk depth so no worker idles above a shallow request; it has no effect
        when every request is the same width.
        """
        kv = torch.as_tensor(np.asarray(kv_indptr), dtype=torch.int32, device="cpu")
        if not kv.is_contiguous():
            kv = kv.contiguous()
        bs = kv.numel() - 1
        if bs > self.max_batch:
            raise ValueError(f"batch {bs} > max_batch {self.max_batch}")

        qo, scalar_q = None, 0
        if isinstance(q_len, (int, np.integer)):
            scalar_q = int(q_len)
            max_q = scalar_q
        else:
            lens = np.asarray(q_len, dtype=np.int64).ravel()
            if lens.size == bs + 1 and lens[0] == 0 and np.all(np.diff(lens) >= 0):
                lens = np.diff(lens)  # already an indptr
            if lens.size != bs:
                raise ValueError(f"q_len has {lens.size} entries, batch is {bs}")
            if np.any(lens < 0):
                raise ValueError(f"q_len is negative: {lens.tolist()}")
            if np.all(lens == lens[:1]):
                scalar_q = int(lens[0])  # uniform: the scalar path plans it identically
                max_q = scalar_q
            else:
                indptr = np.zeros(bs + 1, dtype=np.int32)
                np.cumsum(lens, out=indptr[1:], dtype=np.int32)
                qo = torch.from_numpy(indptr)
                max_q = int(lens.max(initial=0))
        if max_q * num_heads > SLOT_ROWS * self.max_chunks:
            raise ValueError(
                f"{max_q} tokens x {num_heads} heads > {SLOT_ROWS * self.max_chunks} rows"
            )

        host = self._staging()
        try:
            opus_mla_decode_flat_plan(
                kv,
                qo,
                scalar_q,
                num_heads,
                self.num_workers,
                cp_world_size == 1,
                bucketed,
                NUM_XCD,
                self.item_cap,
                self.max_units,
                host,
                self._stats,
            )
        except RuntimeError as err:
            # Publish an empty plan, so a later __call__ cannot run the previous step's plan
            # on this step's tensors.
            host.zero_()
            self._publish(host)
            self.last = {"bs": bs, "items": 0, "units": 0}
            if "item_cap" in str(err):
                raise ValueError(
                    f"batch {bs} x {max_q} tokens x {num_heads} heads (cp_world_size "
                    f"{cp_world_size}) needs {int(self._stats[0])} work items, item_cap is "
                    f"{self.item_cap}: build OpusMlaFlatDecode with a larger item_cap, or run "
                    "this step through mla_decode_fwd"
                ) from err
            raise
        self._publish(host)
        items, units = self._stats.tolist()
        self.last = {"bs": bs, "items": items, "units": units}
        return self.last

    def clear(self) -> None:
        """Publishes a plan with no work, for a capture warm-up before any step plan exists: stage
        1 and the merge then launch and exit."""
        host = self._staging()
        host.zero_()
        self._publish(host)

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        out: torch.Tensor,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        sm_scale: float,
        q_scale: torch.Tensor,
        kv_scale: torch.Tensor,
        g_kv_indptr: torch.Tensor | None = None,
        cp_world_size: int = 1,
        cp_rank: int = 0,
        lse: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Runs the last published plan: writes ``out`` [total_q, H, 512] bf16 and returns the LSE
        [total_q, H] fp32 (into ``lse`` when given)."""
        if lse is None:
            lse = torch.empty(
                q.shape[0], q.shape[1], dtype=torch.float32, device=q.device
            )
        # Only captured tensor shapes may select the merge: plan() can change KV lengths on replay.
        deep_reduce = cp_world_size == 1 or (
            self.num_workers == 256
            and cp_world_size == 8
            and qo_indptr.numel() == 2
            and q.shape[1] == SLOT_ROWS
            and 5 <= q.shape[0] <= 8
        )
        opus_mla_decode_flat_fwd(
            q,
            kv.view(-1, kv.shape[-1]),
            qo_indptr,
            kv_indptr,
            kv_indices,
            self.work_indptr,
            self.work_info,
            self.unit_info,
            self.o_accum,
            self.lse_accum,
            out,
            lse,
            q_scale,
            kv_scale,
            sm_scale,
            True,
            g_kv_indptr,
            cp_world_size,
            cp_rank,
            deep_reduce,
        )
        return lse
