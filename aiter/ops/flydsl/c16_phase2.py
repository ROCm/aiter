# SPDX-License-Identifier: MIT
"""Bounded immutable decode layouts with per-graph, per-stream queue state."""

import logging
import os
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock

import torch

from .c16_attn_bank import PAGE, SHAPES, Bank

_log = logging.getLogger(__name__)
_decode = ContextVar("c16_decode", default=False)
_lock = RLock()
placed_cache = {}
_moe_cache = {}
_used = {}
_ready = {}
_eager = {}
_captures = {}
_forked = set()
_fallbacks = {}
_warned = set()
_prepare = ContextVar("c16_prepare", default=False)


def _limit():
    try:
        return max(0, int(os.getenv("AITER_C16_MAX_PLACED_GIB", "112"))) << 30
    except ValueError:
        _log.warning("Invalid C16 placement limit; using stock layouts")
        return 0


_CACHE_LIMIT = _limit()
# In addition to backing storage allow packing, inverse checks, the eviction
# sweep and per-graph maps. Allow for overlapping stage and inverse allocations exceeding 4 GiB.
RESERVE_BYTES = _CACHE_LIMIT + (6 << 30) if _CACHE_LIMIT else 0


def enabled() -> bool:
    phase = os.getenv("AITER_C16_PHASE2")
    if phase is not None:
        return phase == "1"
    return os.getenv("AITER_DSV41_PROFILE") == "tp4_c16"


def active():
    return enabled() and _decode.get()


@contextmanager
def decode_scope(enabled=True, *, prepare: bool = False):
    preparing = _prepare.set(bool(enabled and prepare))
    token = _decode.set(bool(enabled))
    try:
        yield
    finally:
        _decode.reset(token)
        _prepare.reset(preparing)


def _versions(weights):
    return tuple(None if w.is_inference() else w._version for w in weights)


class _Views:
    def __init__(self, weights, value, cost):
        self.sources = tuple(w.detach() for w in weights)
        self.versions = _versions(weights)
        self.value = value
        self.cost = cost
        self.pool = []
        self.eager = {}
        self.captured = {}

    def matches(self, weights):
        return self.versions == _versions(weights) and all(
            a.data_ptr() == b.data_ptr()
            and a.device == b.device
            and a.dtype == b.dtype
            and a.shape == b.shape
            for a, b in zip(self.sources, weights, strict=True)
        )

    def prepare(self, stream, index, moe):
        # Never put the phase-table copy or an allocator call in a graph. Each
        # stream also needs private eager scratch: the scan mutates both sides
        # of the read-only interval [896,1280), including the deque at 2048.
        device = self.sources[0].device
        key = (index, stream.cuda_stream)
        pool = _ready.setdefault(index, [])
        if len(pool) < 384:
            slab = torch.full((513, 32), -1, dtype=torch.int32, device=device)
            stream.synchronize()
            pool.extend(slab[:, :1].unbind())
        if key not in _eager:
            _eager[key] = pool.pop()
        if moe:
            if len(self.pool) < 64:
                maps = torch.empty((128, 3072), dtype=torch.int32, device=device)
                maps[:, 896:1280].copy_(self.value[4])
                stream.synchronize()
                self.pool.extend(maps.unbind())
            if key not in self.eager:
                self.eager[key] = self.pool.pop()
        return _eager[key], self.eager.get(key)


def _evict(cache, key):
    entry = cache.pop(key, None)
    if entry is not None:
        index = entry.sources[0].device.index
        _used[index] -= entry.cost


def invalidate(ptr: int | None = None):
    """Evict a source (including either scale) or all sources after weight sync.

    Quiesce forwards before mutation. Recreate workers with live graph pins.
    """
    with _lock:
        if _captures or any(e is not None and e.captured for e in _moe_cache.values()):
            raise RuntimeError(
                "Cannot invalidate C16 placed weights while HIP graphs hold raw pointers"
            )
        for cache in (placed_cache, _moe_cache):
            for key in tuple(cache):
                pointers = key[:1] if cache is placed_cache else key
                if ptr is None or ptr in pointers:
                    _evict(cache, key)


def stats(device=None):
    """Active immutable views and cumulative stock lookup fallbacks per device."""
    if device is None:
        device = torch.cuda.current_device()
    elif not isinstance(device, int):
        device = torch.device(device).index
        if device is None:
            device = torch.cuda.current_device()
    with _lock:

        def placed(cache):
            return sum(
                entry is not None and entry.sources[0].device.index == device
                for entry in cache.values()
            )

        return {
            "placed_moe": placed(_moe_cache),
            "placed_attention": placed(placed_cache),
            "stock_fallbacks": _fallbacks.get(device, 0),
        }


def _fallback(index, reason=None):
    # Called under _lock. Count Python dispatch decisions, not HIP replays.
    _fallbacks[index] = _fallbacks.get(index, 0) + 1
    if reason and (index, reason) not in _warned:
        _warned.add((index, reason))
        _log.warning("C16 device %d using stock layout: %s", index, reason)


def projection_miss(index, name):
    with _lock:
        _fallback(index, f"projection not prepared: {name}")


def _reject(index, cache, key, reason):
    _evict(cache, key)
    cache[key] = None
    kind = "attention" if cache is placed_cache else "expert"
    return _fallback(index, f"{kind} placement skipped: {reason}")


def _capture_id(handle):
    from aiter.utility.graph_alloc import _capture_id as query

    return query(handle)


def _branch(device, parallel):
    # HIP may lower the main branch of a fork to a different hardware queue
    # than the serial part, even when both have the same raw stream handle.
    with torch.cuda.device(device), _lock:
        if not torch.cuda.is_current_stream_capturing():
            return
        handle = torch.cuda.current_stream(device).cuda_stream
        try:
            capture = _capture_id(handle)
        except (OSError, RuntimeError):
            return
        if capture is not None:
            key = (torch.cuda.current_device(), capture, handle)
            if parallel:
                _forked.add(key)
            else:
                _forked.discard(key)


def on_stream_fork(device):
    _branch(device, True)


def on_stream_join(device):
    _branch(device, False)


def preparing():
    return _prepare.get() and not torch.cuda.is_current_stream_capturing()


def _refresh(slot, stream, index, prepare):
    import flydsl.expr as fx

    from .kernels.dep4 import refresh_phi
    from .kernels.tensor_shim import _launcher_on, _run_compiled, ptr_arg

    refresh_phi = _launcher_on(refresh_phi, index)

    if (
        not prepare
        and getattr(refresh_phi, "_cf_by_specialization", {}).get(index) is None
    ):
        return False
    _run_compiled(
        refresh_phi, ptr_arg(slot), fx.Stream(stream), specialization_key=index
    )
    return True


def _lookup(cache, key, weights, make, cost):
    w = weights[0]
    index = w.device.index
    moe = cache is _moe_cache
    with torch.cuda.device(w.device), _lock:
        stream = torch.cuda.current_stream(w.device)
        capturing = torch.cuda.is_current_stream_capturing()
        entry = cache.get(key)
        # Each bucket has its own eager preparation followed by capture. An
        # earlier graph pins its inputs, not the set of eligible future keys.
        if entry is None and (key in cache or capturing or not _prepare.get()):
            return _fallback(index)
        if entry is not None and not entry.matches(weights):
            return _fallback(index, "source metadata changed")
        if capturing:
            try:
                capture = _capture_id(stream.cuda_stream)
            except (OSError, RuntimeError):
                return _fallback(index, "stream capture query failed")
            if capture is None:
                return _fallback(index, "missing stream capture ID")
            segment = (index, capture, stream.cuda_stream)
            latch_key = (*segment, int(segment in _forked))
            slot = _captures.get(latch_key)
            if slot is None and not _ready.get(index):
                return _fallback(index, "phase slot pool exhausted")
            psum = entry.captured.get(segment)
            if moe and psum is None and not entry.pool:
                return _fallback(index, "expert map pool exhausted")
            if slot is not None:
                if moe and psum is None:
                    psum = entry.captured[segment] = entry.pool.pop()
                return entry.value, slot, psum
            slot = _ready[index][-1]
        elif not _prepare.get():
            eager_key = (index, stream.cuda_stream)
            slot = _eager.get(eager_key)
            psum = entry.eager.get(eager_key)
            if slot is None or (moe and psum is None):
                return _fallback(index, "unprepared eager stream")
        else:
            try:
                cold = entry is None
                if cold:
                    if _used.get(index, 0) + cost > _CACHE_LIMIT:
                        return _reject(index, cache, key, "per-device budget exhausted")
                    value = make()
                    if value is None:
                        return _reject(index, cache, key, "unverified pages")
                    # Publish finished placement even if a different stream captures.
                    stream.synchronize()
                    entry = _Views(weights, value, cost)
                    cache[key] = entry
                    _used[index] = _used.get(index, 0) + cost
                slot, psum = entry.prepare(stream, index, moe)
            except (torch.OutOfMemoryError, MemoryError):
                if cold:
                    _evict(cache, key)
                return _fallback(index, "insufficient memory during preparation")
            except (
                RuntimeError,
                OSError,
                ValueError,
                TypeError,
                IndexError,
                KeyError,
                AssertionError,
            ) as exc:
                if cold:
                    return _reject(index, cache, key, exc)
                # A previously published view can still be pinned by a graph.
                return _fallback(index, "stream scratch preparation failed")
        if not _refresh(slot, stream, index, not capturing and _prepare.get()):
            return _fallback(index, "phase latch not prepared")
        if capturing:
            # Publish the map only after the latch was successfully recorded.
            if moe and psum is None:
                psum = entry.captured[segment] = entry.pool.pop()
            _ready[index].pop()
            _captures[latch_key] = slot
        return entry.value, slot, psum


def attention_config(w, rows):
    """Return (kernel, B prefetch distance); keep unmeasured rows on pipelined bucket defaults."""
    if not active() or not 18 <= rows <= 96 or not w.is_contiguous():
        return None
    role = next((k for k, s in SHAPES.items() if tuple(w.shape) == s), None)
    if role is None or w.dtype != torch.float8_e4m3fn:
        return None
    exact = _EXACT.get(role, {})
    if rows in exact:
        return exact[rows]
    if rows > 32:
        name = NAMES[48 if rows <= 48 else 72 if rows <= 72 else 96].get(role)
        if name is not None:
            return name, 0
    return None


def attention_name(w, rows):
    entry = attention_config(w, rows)
    return entry[0] if entry is not None else None


def attention_args(w, rows, name, cfg):
    role = next(k for k, s in SHAPES.items() if tuple(w.shape) == s)
    ptr = w.data_ptr()
    key = (ptr, cfg["tile_n"], cfg["tile_k"])
    cost = ((w.nbytes + PAGE - 1) // PAGE + 1) * PAGE

    def resolve(bucket, kernel, tile):
        layout = (ptr, tile["tile_n"], tile["tile_k"])
        return _lookup(
            placed_cache,
            layout,
            (w,),
            lambda: Bank(role, w, bucket, kernel, tile),
            cost,
        )

    # Reserve the requested layout before optional warmups so an auxiliary
    # bucket never consumes the last available page budget for the active row.
    warm_others = _prepare.get() and key not in placed_cache
    found = resolve(rows, name, cfg)
    if found is None:
        return None
    if warm_others:
        from .batched_gemm_a8w8_gfx1250 import parse_bmm_mx32_kernel_name

        with torch.cuda.device(w.device):
            if not torch.cuda.is_current_stream_capturing():
                seen = {key}
                for bucket, kernel in _LAYOUTS[role]:
                    tile = parse_bmm_mx32_kernel_name(kernel)
                    other = (ptr, tile["tile_n"], tile["tile_k"])
                    if other not in seen and other not in placed_cache:
                        seen.add(other)
                        resolve(bucket, kernel, tile)
    bank, slot, _ = found
    return bank.weight, bank.mask, slot


def moe_args(w1, w2, s1, s2):
    if not active():
        return None
    from .c16_pack import pack

    weights = (w1, w2, s1, s2)
    key = tuple(w.data_ptr() for w in weights)
    cost = sum(w.nbytes + 2 * PAGE for w in weights) + 384 * 4
    found = _lookup(_moe_cache, key, weights, lambda: pack(*weights, 2), cost)
    if found is None:
        return None
    packed, slot, psum = found
    return (*packed[:4], psum, slot)


_T32X32X1024_MW2_NB4 = "flydsl_bmm_mxfp8_32_wmma_t32x32x1024_mw2_nw2_nb4_sk1_cm1_cn1_pl"
_T16X128X256_MW1_NB4 = "flydsl_bmm_mxfp8_32_wmma_t16x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl"
_T32X128X256_MW1_NB4 = "flydsl_bmm_mxfp8_32_wmma_t32x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl"
_T32X64X512_MW2_NB4 = "flydsl_bmm_mxfp8_32_wmma_t32x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pl"
_T16X128X512_MW1_NB4 = "flydsl_bmm_mxfp8_32_wmma_t16x128x512_mw1_nw4_nb4_sk1_cm1_cn1_pl"
_T32X64X1024_MW2_NB3 = "flydsl_bmm_mxfp8_32_wmma_t32x64x1024_mw2_nw2_nb3_sk1_cm1_cn1_pl"

NAMES = {
    48: {
        "wqkv_a": _T32X32X1024_MW2_NB4,
        "wq_b": _T16X128X256_MW1_NB4,
        "wo_a": _T32X64X1024_MW2_NB3,
        "wo_b": _T16X128X512_MW1_NB4,
        "indexer.wq_b": _T16X128X256_MW1_NB4,
    },
    72: {
        "wqkv_a": _T32X32X1024_MW2_NB4,
        "wq_b": _T32X128X256_MW1_NB4,
        "wo_a": _T32X64X1024_MW2_NB3,
        "wo_b": _T16X128X512_MW1_NB4,
        "indexer.wq_b": _T16X128X256_MW1_NB4,
    },
    96: {
        "wqkv_a": _T32X32X1024_MW2_NB4,
        "wq_b": _T32X128X256_MW1_NB4,
        "wo_a": _T32X64X1024_MW2_NB3,
        "wo_b": _T16X128X512_MW1_NB4,
        "indexer.wq_b": _T32X128X256_MW1_NB4,
    },
}

# Measured capture sizes with verified B-only GL2 prefetch distances.
_EXACT = {
    "wqkv_a": {
        36: (_T32X32X1024_MW2_NB4, 0),
        42: (_T32X32X1024_MW2_NB4, 0),
        48: (_T32X32X1024_MW2_NB4, 0),
        72: (_T32X32X1024_MW2_NB4, 0),
        96: (_T32X32X1024_MW2_NB4, 0),
    },
    "wq_b": {
        18: (_T16X128X256_MW1_NB4, 2),
        24: (_T16X128X256_MW1_NB4, 3),
        30: (_T16X128X256_MW1_NB4, 3),
        36: (_T16X128X256_MW1_NB4, 1),
        42: (_T16X128X256_MW1_NB4, 1),
        48: (_T16X128X256_MW1_NB4, 1),
        72: (_T32X128X256_MW1_NB4, 1),
        96: (_T32X128X256_MW1_NB4, 0),
    },
    "wo_b": {
        18: (_T32X64X512_MW2_NB4, 0),
        24: (_T16X128X512_MW1_NB4, 1),
        30: (_T16X128X512_MW1_NB4, 1),
        36: (_T16X128X512_MW1_NB4, 1),
        42: (_T16X128X512_MW1_NB4, 1),
        48: (_T16X128X512_MW1_NB4, 1),
        72: (_T16X128X512_MW1_NB4, 0),
        96: (_T16X128X512_MW1_NB4, 0),
    },
    "indexer.wq_b": {
        18: (_T16X128X256_MW1_NB4, 2),
        24: (_T16X128X256_MW1_NB4, 2),
        30: (_T16X128X256_MW1_NB4, 1),
        36: (_T16X128X256_MW1_NB4, 1),
        42: (_T16X128X256_MW1_NB4, 1),
        48: (_T16X128X256_MW1_NB4, 1),
        72: (_T16X128X256_MW1_NB4, 1),
        96: (_T32X128X256_MW1_NB4, 1),
    },
    "wo_a": {
        18: (_T32X64X1024_MW2_NB3, 0),
        24: (_T32X64X1024_MW2_NB3, 0),
        30: (_T32X64X1024_MW2_NB3, 0),
        36: (_T32X64X1024_MW2_NB3, 0),
        42: (_T32X64X1024_MW2_NB3, 0),
        48: (_T32X64X1024_MW2_NB3, 0),
        72: (_T32X64X1024_MW2_NB3, 0),
        96: (_T32X64X1024_MW2_NB3, 1),
    },
}

_LAYOUTS = {
    role: [(m, names[role]) for m, names in NAMES.items() if role in names]
    + [(m, entry[0]) for m, entry in _EXACT.get(role, {}).items() if entry is not None]
    for role in SHAPES
}
