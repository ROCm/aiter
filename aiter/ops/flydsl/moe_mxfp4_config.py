# SPDX-License-Identifier: MIT
"""Pure gfx942 W4A8 MoE scheduling. No device state or tensors in the cache.

ne counts global experts (routing density), e counts resident experts (grid
size). Compact kernels specialize on an inclusive token bucket. Sorted kernels
use the actual number of routes. Keep AOT replay boundaries with these rules.
"""

from bisect import bisect_left
from functools import lru_cache
from typing import NamedTuple

_DECODE_EDGES = (1, 4, 32, 128, 256, 512, 704, 1024, 1536)
_STREAM_END = 3072
_MAX_ROUTES = 8192
# Rows per global expert. These are the transitions for block height,
# streaming loads, and column tiling, respectively.
_BM32, _REUSE, _DENSE, _BM64, _WIDE = 12, 24, 64, 128, 256


class W13(NamedTuple):
    tile_n: int
    tile_k: int
    b_nt: int
    xcd_swizzle: int = 0
    waves_per_eu: int | None = None
    k_wave: int = 1
    prefetch: int = 1
    stream_tail: bool = False


class W2(NamedTuple):
    tile_n: int
    tile_k: int
    b_nt: int
    xcd_swizzle: int = 1
    waves_per_eu: int | None = None


class Compact(NamedTuple):
    stop: int


class Sorted(NamedTuple):
    block: int
    w13: W13
    w2: W2
    skip_remote: bool
    quantize_routed: bool


@lru_cache(maxsize=512)
def select_config(m, h, i, ne, e, k, act, masked, deterministic) -> Compact | Sorted:
    """Select both projections together so their padding and sorting agree."""
    tuned = (h, i, ne, k, act) == (5120, 2304, 384, 6, "silu")
    if _use_compact(m, h, i, ne, k, tuned):
        return Compact(_DECODE_EDGES[bisect_left(_DECODE_EDGES, m)])

    routes = m * k
    if tuned:
        block = 64
        first, second = _bm64_tiles(m, e, compact=False)
    else:
        block = _sorted_block(routes, ne, h, i, e)
        first, second = _general_tiles(block, deterministic, e, routes / ne, h, i)
    # Masked Q1 saves bandwidth when most experts are remote. The specialized
    # Q2 is selected by row width independently of activation or ownership.
    return Sorted(block, first, second, tuned and masked and e <= 96, i == 2304)


def _single_sum(m, h, i, k):
    # This W2 variant keeps the complete set of six slots in LDS.
    return m == 1 and (h, i, k) == (5120, 2304, 6)


def _use_compact(m, h, i, ne, k, target):
    """Keep the scan and its scratch buffers within build_front's bounds."""
    if target:
        return m <= _DECODE_EDGES[-1]
    if not (1024 <= h <= 8192 and h % 512 == 0 and i <= 4096 and ne <= 896 and k <= 16):
        return False
    if m <= 32 or (m <= 128 and k <= 12):
        return True
    # For larger batches and fan-outs bound the per-thread route state.
    # Switch to the regular sort once there are enough rows per expert.
    routes = m * k
    # With a short hidden dimension the single sort block dominates sooner.
    limit = 704 if h == 1024 else 1024
    return m <= limit and routes <= _MAX_ROUTES and routes < _REUSE * ne and i <= h


def _compact_block(m, ne, h, i):
    # The workspace and both projections share this padding unit.
    # Large expert counts and narrow projections need more M tiles.
    narrow = i == 256 and h >= 3072 and ne >= 256
    if m <= 32 or (m <= 128 and (ne > 384 or narrow)):
        return 16
    return 32 if m <= 704 or i <= 1024 else 64


def _wide_experts(h, i, e):
    return i >= 2 * h and i % 256 == 0 and e <= 32


def _sorted_block(routes, ne, h, i, e):
    """Choose one block height for sorting and both projections."""
    if routes < _BM32 * ne:
        return 16
    # Amortize padding over more rows per expert. Retain BM32 for
    # narrow output tiles and for 4096-aligned hidden dimensions.
    if 512 <= i <= h and h >= 1024 and h % 4096:
        if e >= 128 and i in (2048, 3072) and routes >= _DENSE * ne:
            return 64
        if routes >= _BM64 * ne:
            if e >= 128 and i < 2048:
                return 64
            if e >= 16 and i in (2048, 2304, 3072):
                return 64
    if routes >= _WIDE * ne and h >= 1024 and _wide_experts(h, i, e):
        return 64
    return 32


def _general_tiles(block, deterministic, e, rows, h, i):
    """Choose (N, K, B cache modifier) and optional wave and XCD overrides."""
    if block == 64:
        # Limit live gate/up operands for wide experts.
        first = W13(128, 128, 0) if i > h else W13(128, 256, 0, xcd_swizzle=1)
        return first, W2(128, 128, 0, xcd_swizzle=8)
    if not deterministic and _wide_experts(h, i, e):
        if rows < _REUSE:
            return W13(32 if block == 16 else 64, 128, 2, k_wave=2), W2(128, 256, 2)
        if rows >= _BM64:
            return W13(128, 256, 0), W2(256, 128, 0, xcd_swizzle=8)

    aligned = 2048 <= i <= h and i % 1024 == 0
    if aligned and e >= 256 and 1 < rows < _REUSE:
        return W13(128, 256, 2), W2(128, 256, 2)
    if rows < _REUSE:
        # Sparse blocks need more N tiles. A fixed accumulation order
        # cannot change the K split across batch sizes.
        if rows <= 1 and not deterministic:
            first = W13(32, 128, 2, xcd_swizzle=1, k_wave=2, prefetch=2)
        else:
            first = W13(64, 256, 2, xcd_swizzle=1, prefetch=1 if block == 16 else 2)
        return first, W2(128, 128, 2)
    if i > h:
        return W13(128, 128, 0), W2(128, 128, 0)
    if rows >= _DENSE and aligned:
        return W13(128, 128, 0), W2(256, 128, 0, xcd_swizzle=8)
    return W13(128, 256, 0, xcd_swizzle=1), W2(256, 128, 0)


def _bm64_tiles(m, e, *, compact):
    # Compact shards have fewer live tiles. Use more column tiles there.
    full_grid = compact and e >= 96
    size = 128 if compact and not full_grid else 256
    return (
        W13(
            64 if compact and e < 384 else 128,
            256,
            0,
            xcd_swizzle=1,
            waves_per_eu=3,
            stream_tail=m <= _STREAM_END,
            prefetch=2,
        ),
        W2(size, size, 0, xcd_swizzle=1 if full_grid else 8, waves_per_eu=4),
    )


def _compact_tiles(block, m, deterministic, e):
    if block == 64:
        return _bm64_tiles(m, e, compact=True)
    if block == 32:
        return (
            W13(64, 256, 2, xcd_swizzle=1, waves_per_eu=3),
            W2(
                128,
                256 if m <= 128 else 128,
                2,
                xcd_swizzle=int(m > 128),
                waves_per_eu=4 if m > 128 else None,
            ),
        )
    tiny = m == 1 and not deterministic
    waves = 1 if deterministic else (4 if tiny else 2)
    small = m <= 4
    return (
        W13(
            64 // waves,
            128 if tiny else 256,
            2,
            xcd_swizzle=1,
            waves_per_eu=2,
            k_wave=waves,
            prefetch=2 if not small and deterministic else 1,
        ),
        W2(
            64 if small and e < 384 else 128,
            128 if small and e == 384 else 256,
            2,
            xcd_swizzle=0,
            waves_per_eu=3 if small else None,
        ),
    )


def _decode_tiles(xcds, e, stop, masked, sub13, sub2, deterministic, h, i, ne, k, act):
    bm = _compact_block(stop, ne, h, i)
    first, second = _compact_tiles(bm, stop, deterministic, e)
    mode = "compact1" if stop == 1 else "compact4" if stop <= 4 else "compact"

    def opts(tile, sub):
        return {
            "BM": bm,
            "NE": e,
            "D_INTER": i,
            "TILE_N": tile.tile_n,
            "TILE_K": tile.tile_k,
            "b_cache_mod": tile.b_nt,
            "xcd_swizzle": tile.xcd_swizzle,
            "num_xcds": xcds,
            "waves_per_eu": tile.waves_per_eu,
            "rocm_arch": "gfx942",
            "a_dtype": "fp8",
            "fp8_subnormals": sub,
            "row_mode": mode,
        }

    one = opts(first, sub13)
    one.update(
        D_HIDDEN=h,
        TOPK=k,
        act="silu_clamped" if act == "silu" else act,
        k_wave=first.k_wave,
        prefetch=first.prefetch,
        stream_tail=first.stream_tail,
    )
    two = opts(second, sub2)
    if bm == 64 and second.tile_n == 256:
        two["stream_tail"] = True
    if i % 256:
        two["TILE_K"] = 128
    two.update(N_OUT=h, topk=k, epilog="reduce" if deterministic else "atomic")
    if deterministic and _single_sum(stop, h, i, k):
        one.update(TILE_N=32, TILE_K=256, k_wave=2, row_mode="compact1_pair")
        two.update(
            TILE_N=32,
            TILE_K=256,
            waves_per_eu=None,
            row_mode="single_sum",
            epilog="slot_sum",
            prefetch=3,
        )
    return one, two


def _tile_edges(signature, arch, cu_num):
    edges = (1, 2) + _DECODE_EDGES[1:] + (_STREAM_END,)
    args = dict(signature.args)
    k = args["topk_ids"].shape[1]
    mask = getattr(args.get("expert_mask"), "shape", ())
    ne = mask[0] if mask else args["down_weight"].shape[0]
    return (
        edges
        + (ne // k, _MAX_ROUTES // k)
        + tuple((n * ne - 1) // k for n in (_BM32, _REUSE, _DENSE, _BM64, _WIDE))
    )
