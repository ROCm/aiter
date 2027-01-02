# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Page placement and opt-in single-token head routing for gfx1250 FP8 caches."""

from importlib.util import find_spec

import numpy as np
import torch

from aiter import dtypes
from aiter.jit.core import compile_ops
from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported
from aiter.jit.utils.chip_info import (
    get_asic_revision_device,
    get_gfx_runtime_for_device,
)

from .. import attention as pa

_KV_HEADS = 4
_KV_PAGE_BYTES = 2 * _KV_HEADS * pa._PA_HM_HEAD_BYTES
_MIN_POOL_PAGES = 1024
_UNKNOWN = 2
_WORKERS = 256
_READERS_PER_WORKER = 2
_PAIR_RING_SLOTS = 6
_POLICIES = {"fixed": 0, "local": 1, "auto": 2}  # pa_q1::Policy


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_local_supported",
    ffi_type="ctypes",
)
def _pa_hm_local_supported() -> int: ...


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_routed_records",
    ffi_type="ctypes",
)
def _pa_hm_local_records(
    base: torch.Tensor,
    indices: torch.Tensor,
    colors: torch.Tensor,
    scores: torch.Tensor,
    records: torch.Tensor,
    table: torch.Tensor | None,
    selected: torch.Tensor,
    max_batch: int,
    policy: int,
) -> None: ...


@compile_ops(
    "module_pa_decode_bf16_asm",
    fc_name="pa_decode_bf16_hm_routed_asm",
    ffi_type="ctypes",
)
def _pa_hm_local_asm(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info: torch.Tensor,
    split_o: torch.Tensor,
    split_lse: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    request_table: torch.Tensor,
    counters: torch.Tensor,
    records: torch.Tensor,
    out: torch.Tensor,
    sinks: torch.Tensor | None,
    status: torch.Tensor,
    gate: torch.Tensor | None,
    ring_slots: int,
    fuse_mode: int,
    timeout_us: int,
    automatic: bool,
    softmax_scale: float,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    eps: float,
) -> int: ...


def _page_homes_unavailable() -> str | None:
    if torch.version.hip is None or not torch.cuda.is_available():
        return "requires a HIP device"
    device = torch.cuda.current_device()
    if (
        get_gfx_runtime_for_device(device) != "gfx1250"
        or get_asic_revision_device(device) < 1
    ):
        return "requires gfx1250 B0 or later"
    if find_spec("flydsl") is None:
        return "requires FlyDSL for the IOD phase probe"
    from ..flydsl.iod_locality import _PARTITION, partition

    if partition(device) != _PARTITION:
        return f"requires a confirmed {'/'.join(_PARTITION)} partition"
    return None


def _page_colors(
    num_pages: int, offset: int, phase: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    """Even-head physical home, relative to the first probed 2 MiB region."""
    from ..flydsl.iod_loc1 import granule_bit

    first = offset + np.arange(num_pages, dtype=np.int64) * _KV_PAGE_BYTES
    last = first + _KV_PAGE_BYTES - pa._PA_HM_HEAD_BYTES
    covered = (first >= 0) & ((last >> 21) < len(phase))

    def home(address):
        a = address[covered]
        # In a 32 KiB pair, the same XOR maps granule parity back to reader domain.
        domain = granule_bit((a >> 14) & 1, a >> 15, phase, 0)
        return domain ^ 1, valid[a >> 21]

    # Eight 16 KiB blocks cross at most one 128 KiB boundary. Only there can
    # the higher bits break alternation, in which case the two ends agree.
    even, first_valid = home(first)
    odd, last_valid = home(last)
    known = first_valid & last_valid & (even != odd)
    colors = np.full(num_pages, _UNKNOWN, dtype=np.int32)
    colors[covered] = np.where(known, even, _UNKNOWN)
    return colors


def _pool_colors(cache: torch.Tensor) -> np.ndarray:
    from ..flydsl.kernels.iod.probe import NGRAN, PAGE, probe_pages

    # Only probe regions whose first 256 KiB are wholly within this view.
    start = cache.data_ptr()
    base = -(-start // PAGE) * PAGE
    window = NGRAN * pa._PA_HM_HEAD_BYTES
    count = (start + cache.nbytes - base - window) // PAGE + 1
    result = probe_pages(
        base, np.arange(count, dtype=np.int32), cache.device, return_validity=True
    )
    if result is None:
        raise RuntimeError("page homes: the IOD probe found no stable phase")
    phase, valid = result
    return _page_colors(len(cache), start - base, phase, valid)


class PaDecodeBf16PageHomes:
    """Classify head-major FP8 pages once, before assignment and graph capture.

    Survey equal-sized, 16 KiB-aligned [P, 2, 4, 16384] pools (P >= 1024).
    Colors 0 and 1 name the physical home of even heads. A page has color 2
    (unknown) if it touches an unprobed or low-confidence 2 MiB region, or
    if homes do not alternate across K and V.
    Recompute after relocating a pool. Only order unused page IDs, never a
    live page table::

        if aiter.PaDecodeBf16PageHomes.is_supported():
            homes = aiter.PaDecodeBf16PageHomes([kv0, kv1])
            free_ids = homes.order_free_pages(free_ids)
            if homes.is_local_q1_supported():
                meta = homes.metadata(block_table, max_batch)
                # After assigning pages, once per step before the layer launches:
                aiter.update_pa_decode_bf16_metadata_(meta, context_lens)
    """

    @staticmethod
    def is_supported() -> bool:
        """Whether the current device supports the IOD phase probe."""
        return _page_homes_unavailable() is None

    @staticmethod
    def is_local_q1_supported() -> bool:
        """Decode also requires the ASM gate, 256 CUs and unmasked cluster launches."""
        return (
            PaDecodeBf16PageHomes.is_supported()
            and is_gfx1250_asm_supported()
            and bool(_pa_hm_local_supported())
        )

    def __init__(self, caches: list[torch.Tensor]):
        if not caches:
            raise ValueError("page homes: expected at least one layer pool")
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("page homes: probe pools before graph capture")
        reason = _page_homes_unavailable()
        if reason is not None:
            raise ValueError(f"page homes: {reason}")
        self.device = torch.device("cuda", torch.cuda.current_device())
        shape = caches[0].shape
        if shape[1:] != (2, _KV_HEADS, pa._PA_HM_HEAD_BYTES):
            raise ValueError("page homes: expected [P, 2, 4, 16384] layer pools")
        self.num_pages = shape[0]
        if self.num_pages < _MIN_POOL_PAGES:
            raise ValueError(f"page homes: expected at least {_MIN_POOL_PAGES} pages")
        self.caches = tuple(caches)  # Keep the probed storage alive for graph replay.
        self.layers = {}
        for layer, cache in enumerate(self.caches):
            if cache.device != self.device:
                raise ValueError("page homes: expected pools on the current device")
            if cache.dtype != dtypes.fp8 or cache.shape != shape:
                raise ValueError("page homes: expected equal-sized FP8 pools")
            if not cache.is_contiguous() or cache.data_ptr() % pa._PA_HM_HEAD_BYTES:
                raise ValueError("page homes: expected contiguous 16 KiB-aligned pools")
            if cache.data_ptr() in self.layers:
                raise ValueError("page homes: duplicate layer pool")
            self.layers[cache.data_ptr()] = layer
        self.colors = torch.as_tensor(
            np.stack([_pool_colors(cache) for cache in caches]), device=self.device
        )

    def order_free_pages(self, free: torch.Tensor) -> torch.Tensor:
        """Return free IDs stably ordered by their tuple of layer colors."""
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("page homes: order pages on the probed device")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("page homes: order free pages before graph capture")
        if (
            free.device != self.device
            or free.ndim != 1
            or free.dtype != torch.int32
            or (free < 0).any()
            or (free >= self.num_pages).any()
            or free.unique().numel() != free.numel()
        ):
            raise ValueError(
                "page homes: expected unique, in-range int32 free page IDs"
            )
        for colors in reversed(self.colors.unbind()):
            free = free[colors[free.long()].argsort(stable=True)]
        return free

    def metadata(
        self,
        kv_indices: torch.Tensor,
        max_batch: int,
        *,
        row_stride: int | None = None,
        policy: str = "auto",
    ) -> pa.PaDecodeBf16Metadata:
        """Bind a page table to an empty GPU schedule before capture.

        A contiguous 2-D table has one row per request. Its width in pages
        determines row_stride; an explicit value must match. A 1-D table is
        packed by default (row_stride=0). Pass a positive row_stride for a
        flattened fixed-width table.

        Auto selects head pairs per layer with >=4 scheduled requests and
        >=95% matching 64-token chunks (unknowns count as misses), otherwise
        the four-head loop. Local and fixed force the same six-slot paired
        object, with or without the majority vote. All policies require
        16-workgroup clusters, regardless of AITER_PA_DECODE_BF16_CLUSTER.
        Concurrent kernels on other streams can delay a cluster launch.
        Use ordinary metadata with cluster=0 if PA must overlap that work.

        Refresh with update_pa_decode_bf16_metadata_ once per step before
        launching any layer. Use the same device lengths and table until
        those launches finish. A dataclasses.replace copy shares the
        schedule; allocate separate metadata for concurrent steps.
        """
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("local Q1: allocate metadata on the surveyed device")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("local Q1: allocate metadata before graph capture")
        if not self.is_local_q1_supported():
            raise ValueError("local Q1: unsupported device, build or CU mask")
        if len(self.caches) > 65535:
            raise ValueError("local Q1: at most 65535 layers fit in grid.y")
        if policy not in _POLICIES:
            raise ValueError(f"local Q1: unknown routing policy {policy!r}")
        if not 1 <= max_batch <= pa._PA_HM_GPU_MAX:
            raise ValueError(f"local Q1: max_batch must be in [1, {pa._PA_HM_GPU_MAX}]")
        if kv_indices.ndim == 2:
            width = kv_indices.size(1)
            if row_stride is not None and row_stride != width:
                raise ValueError(
                    f"local Q1: row_stride {row_stride} must match the 2-D page table width {width}"
                )
            row_stride = width
        elif kv_indices.ndim == 1:
            if row_stride is None:
                row_stride = 0
        else:
            raise ValueError("local Q1: expected a 1-D or 2-D page table")
        meta = pa.get_pa_decode_bf16_metadata(
            None,
            1,
            _KV_HEADS,
            num_workers=_WORKERS,
            ring_slots=None if policy == "auto" else _PAIR_RING_SLOTS,
            cluster=pa._PA_HM_CLUSTER,
            device=self.device,
            max_batch=max_batch,
            row_stride=row_stride,
            counters=torch.zeros(
                max_batch * (pa._PA_HM_COUNTER_BYTES // 4),
                device=self.device,
                dtype=torch.int32,
            ),
        )
        meta._locality = _PaHmLocality(self, meta, kv_indices, policy)
        return meta


class _PaHmLocality:
    """Per-schedule scratch and storage bindings shared by all surveyed layers."""

    def __init__(
        self,
        homes: PaDecodeBf16PageHomes,
        meta: pa.PaDecodeBf16Metadata,
        indices: torch.Tensor,
        policy: str,
    ):
        self.homes = homes
        self.indices = indices
        self.identity = (indices.data_ptr(), indices.shape)
        self.row_stride = meta.row_stride
        self.policy = _POLICIES[policy]
        self.is_auto = policy == "auto"
        self.variant = "q1_auto" if self.is_auto else "q1_paired"
        self.lens_binding = None
        self.validate(meta)
        layers = len(homes.caches)
        self.scores = indices.new_empty((layers, _WORKERS, 4))
        self.records = indices.new_empty(
            (layers, _READERS_PER_WORKER * _WORKERS, meta.records.size(1))
        )
        self.selected = indices.new_zeros((layers,))
        self.paired_table = (
            None if self.is_auto else torch.empty_like(meta.request_table)
        )

    def validate(self, meta: pa.PaDecodeBf16Metadata) -> None:
        idx = self.indices
        if (
            idx.device != self.homes.device
            or idx.dtype != torch.int32
            or not idx.is_contiguous()
            or not 0 < idx.numel() < 2**31
            or (idx.data_ptr(), idx.shape) != self.identity
            or meta.row_stride != self.row_stride
            or torch.cuda.current_device() != self.homes.device.index
            or self.homes.colors.shape != (len(self.homes.caches), self.homes.num_pages)
        ):
            raise ValueError("local Q1: expected the original int32 device page table")
        if (
            meta.generator != "gpu"
            or meta.q_len != 1
            or meta.kv_heads != _KV_HEADS
            or meta.num_workers != _WORKERS
            or meta.window_left != -1
            or meta.cluster != pa._PA_HM_CLUSTER
            or meta.use_q8
            or meta.use_h2
            or meta.records is None
            or meta.status is None
            or meta.fuse_mode not in ("last", "wait")
            or not 3 <= meta.ring_slots <= _PAIR_RING_SLOTS
            or (not self.is_auto and meta.ring_slots != _PAIR_RING_SLOTS)
        ):
            raise ValueError("local Q1: incompatible full decode metadata")

    def update(self, meta: pa.PaDecodeBf16Metadata, lens: torch.Tensor) -> None:
        _pa_hm_local_records(
            meta._buffer,
            self.indices,
            self.homes.colors,
            self.scores,
            self.records,
            self.paired_table,
            self.selected,
            meta.max_batch,
            self.policy,
        )
        # Shallow metadata copies share the schedule, but not the batch field.
        self.lens_binding = (lens.data_ptr(), lens.numel())
        self.lens = lens  # Retain the allocation used by the captured update.

    def launch(
        self,
        meta: pa.PaDecodeBf16Metadata,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        lens: torch.Tensor,
        indices: torch.Tensor,
        window_left: int,
        out: torch.Tensor,
        sink: torch.Tensor | None,
        gate: torch.Tensor | None,
        fuse_mode: int,
        scales: list[float],
        eps: float,
    ) -> int:
        self.validate(meta)
        layer = self.homes.layers.get(key.data_ptr())
        if (
            layer is None
            or key.size(0) != self.homes.num_pages
            or self.homes.caches[layer].data_ptr() != key.data_ptr()
            or key.device != self.homes.device
            or window_left != -1
            or (indices.data_ptr(), indices.shape) != self.identity
            or (lens.data_ptr(), lens.numel()) != self.lens_binding
            or lens.numel() != meta.batch
        ):
            raise ValueError(
                "local Q1: use the surveyed cache, updated lengths and bound page table"
            )
        table = meta.request_table if self.is_auto else self.paired_table
        return _pa_hm_local_asm(
            query,
            key,
            value,
            lens,
            meta.kv_indptr,
            indices,
            meta.work_indptr,
            meta.work_info,
            meta.split_o,
            meta.split_lse,
            meta.reduce_indptr,
            meta.reduce_partial_map,
            table,
            meta.counters,
            self.records[layer],
            out,
            sink,
            meta.status,
            gate,
            meta.ring_slots,
            fuse_mode,
            int(meta.timeout_us),
            self.is_auto,
            *scales,
            eps,
        )
