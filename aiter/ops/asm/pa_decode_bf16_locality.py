# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Page placement and GPU routing records for gfx1250 head-major FP8 caches."""

from importlib.util import find_spec

import numpy as np
import torch

from aiter import dtypes
from aiter.jit.core import compile_ops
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
_POLICIES = {"fixed": 0, "local": 1, "auto": 2}  # pa_q1::Policy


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
    """

    @staticmethod
    def is_supported() -> bool:
        """Whether the current device supports the IOD phase probe."""
        return _page_homes_unavailable() is None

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
        seen = set()
        for cache in caches:
            if cache.device != self.device:
                raise ValueError("page homes: expected pools on the current device")
            if cache.dtype != dtypes.fp8 or cache.shape != shape:
                raise ValueError("page homes: expected equal-sized FP8 pools")
            if not cache.is_contiguous() or cache.data_ptr() % pa._PA_HM_HEAD_BYTES:
                raise ValueError("page homes: expected contiguous 16 KiB-aligned pools")
            if cache.data_ptr() in seen:
                raise ValueError("page homes: duplicate layer pool")
            seen.add(cache.data_ptr())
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

    def _routing_plan(
        self,
        kv_indices: torch.Tensor,
        max_batch: int,
        *,
        row_stride: int | None = None,
        policy: str = "auto",
    ) -> pa.PaDecodeBf16Metadata:
        """Allocate the base GPU schedule and its per-layer routing workspace.

        A contiguous 2-D table has one row per request. Its width in pages
        determines row_stride; an explicit value must match. A 1-D table is
        packed by default (row_stride=0). Pass a positive row_stride for a
        flattened fixed-width table.

        Auto selects head pairs per layer with >=4 scheduled requests and
        >=95% matching 64-token chunks (unknowns count as misses), otherwise
        the four-head loop. Local and fixed force head pairs, with or
        without the majority vote. update_pa_decode_bf16_metadata_ builds
        the records for all layers on the schedule's stream.
        """
        if torch.cuda.current_device() != self.device.index:
            raise ValueError("local Q1: allocate metadata on the surveyed device")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("local Q1: allocate metadata before graph capture")
        if len(self.colors) > 65535:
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
        self.layers = len(homes.colors)
        self.validate(meta)
        self.scores = indices.new_empty((self.layers, _WORKERS, 4))
        self.records = indices.new_empty(
            (self.layers, _READERS_PER_WORKER * _WORKERS, meta.records.size(1))
        )
        self.selected = indices.new_zeros((self.layers,))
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
            or self.homes.colors.shape != (self.layers, self.homes.num_pages)
        ):
            raise ValueError("local Q1: expected the original int32 device page table")
        if (
            meta.generator != "gpu"
            or meta.q_len != 1
            or meta.kv_heads != _KV_HEADS
            or meta.num_workers != _WORKERS
            or meta.window_left != -1
            or meta.records is None
        ):
            raise ValueError("local Q1: incompatible full decode metadata")

    def update(self, meta: pa.PaDecodeBf16Metadata) -> None:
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
