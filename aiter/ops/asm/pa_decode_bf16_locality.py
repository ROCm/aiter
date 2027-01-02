# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Setup-time page placement for head-major FP8 KV caches on gfx1250."""

from importlib.util import find_spec

import numpy as np
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import (
    get_asic_revision_device,
    get_gfx_runtime_for_device,
)

from ..attention import _PA_HM_HEAD_BYTES

_KV_HEADS = 4
_KV_PAGE_BYTES = 2 * _KV_HEADS * _PA_HM_HEAD_BYTES
_MIN_POOL_PAGES = 1024
_UNKNOWN = 2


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
    last = first + _KV_PAGE_BYTES - _PA_HM_HEAD_BYTES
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
    window = NGRAN * _PA_HM_HEAD_BYTES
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
        if shape[1:] != (2, _KV_HEADS, _PA_HM_HEAD_BYTES):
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
            if not cache.is_contiguous() or cache.data_ptr() % _PA_HM_HEAD_BYTES:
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
