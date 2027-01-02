# SPDX-License-Identifier: MIT
"""Opt-in, immutable MXFP8 decode views. The caller supplies decode provenance."""

import os
import threading
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Literal, NamedTuple

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None  # Permit offline inspection of the dispatch tables.

_PAGE = 1 << 21
_GRAIN = 1 << 14
_MIN_ROWS = 6
_MAX_ROWS = 768
_Q = (1, 32768, 1280)
_IDX = (1, 8192, 1280)  # Full 64-head V4.1 indexer.wq_b
_IDX_FLASH = (1, 4096, 1280)  # 32-head V4.1-Flash indexer.wq_b
_O = (1, 5120, 8192)
_A = (8, 1024, 4096)
_QKV = (1, 1792, 5120)
_DOWN = (1, 5120, 2304)
_GATE = (1, 4608, 5120)
_SHAPES = (_Q, _IDX, _O, _A)
_INDEX_SHAPES = (_IDX, _IDX_FLASH)

# Only measured rows. A gap is an explicit return to tuned stock, not a
# request to run a stock tile against a placed buffer.
_DENSE = {
    _IDX_FLASH: {
        **dict.fromkeys(
            (6, 12, 18, 24, 30, 36, 42, 48, 72),
            ("16x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl", 1),
        ),
        96: ("32x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl", 1),
        144: ("32x128x256_mw1_nw4_nb3_sk1_cm1_cn1_pl", 2),
        192: ("32x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl", 0),
        **dict.fromkeys(
            (240, 288, 336, 384), ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)
        ),
        352: ("64x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
        480: ("64x128x256_mw1_nw4_nb3_sk1_cm1_cn1_pl", 0),
        **dict.fromkeys((576, 672), ("128x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)),
        **dict.fromkeys((608, 768), ("128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0)),
    },
    _QKV: {
        **dict.fromkeys(
            (6, 12, 35, 36, 40, 42, 48, 60, 72, 80, 96),
            ("32x32x1024_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        ),
        **dict.fromkeys(
            (120, 144, 160, 192, 200, 240, 280),
            ("32x64x1024_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
        ),
        **dict.fromkeys(
            (320, 360, 384, 400, 440, 480),
            ("64x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        ),
        **dict.fromkeys(
            (520, 560, 576, 600, 640, 672, 768),
            ("64x128x512_mw2_nw2_nb3_sk1_cm1_cn1_pl", 1),
        ),
    },
    _DOWN: {
        **dict.fromkeys(
            (6, 12, 24, 30, 36, 42, 72, 80),
            ("32x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl", 3),
        ),
        **dict.fromkeys(
            (18, 35, 40, 48, 60, 96, 120, 144, 160, 192),
            ("32x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl", 2),
        ),
        **dict.fromkeys((200, 240, 280), ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 2)),
        320: ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 1),
        **dict.fromkeys(
            (288, 336, 360, 384, 400, 440),
            ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        ),
        **dict.fromkeys(
            (480, 520, 560, 576), ("96x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)
        ),
        **dict.fromkeys((512, 600, 640), ("128x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)),
    },
    _GATE: {
        **dict.fromkeys(
            (6, 12, 30, 35, 40, 42, 72, 80, 160, 192),
            ("32x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 3),
        ),
        **dict.fromkeys(
            (18, 24, 36, 48, 60, 96, 120, 144),
            ("32x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 2),
        ),
        **dict.fromkeys((200, 240, 320), ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 2)),
        **dict.fromkeys((280, 288), ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 3)),
        **dict.fromkeys(
            (336, 360, 384, 400, 440),
            ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        ),
        **dict.fromkeys(
            (480, 520, 560, 576), ("96x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)
        ),
        **dict.fromkeys((512, 600, 640), ("128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 3)),
    },
}


def _pages(size: int) -> int:
    return (size + _PAGE - 1) // _PAGE


# Ladders cover non-bucket rows >= 30; None rungs prevent interpolating across
# vetoed small-M zones when non-multiple-of-6 capture sizes occur.
_LADDERS = {
    _Q: (
        (48, None, 0),
        (64, "64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        (120, "128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
        (256, "256x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
        (512, "256x256x128_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
        (768, "256x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
    ),
    _IDX: (
        (256, "64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        (768, "128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
    ),
    _O: (
        (34, None, 0),
        (192, "64x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        (384, "64x128x512_mw1_nw4_nb3_sk1_cm1_cn1_pl", 0),
        (511, "128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 3),
        (544, "128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 1),
        (640, "128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 3),
        (768, "128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
    ),
    _A: (
        (41, None, 0),
        (42, "32x64x512_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
        (120, "64x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        (256, "64x128x512_mw1_nw4_nb3_sk1_cm1_cn1", 0),
        (512, "128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0),
        (768, None, 0),
    ),
}

# Exact rows take priority over ladders. None means tuned stock, not a
# request to run the stock tile on the placed bank.
_OVERRIDES = {
    _Q: {
        **dict.fromkeys((6, 12), ("16x128x256_mw1_nw4_nb4_sk1_cm1_cn1_pl", 0)),
        **dict.fromkeys((18, 24), ("32x128x256_mw1_nw4_nb3_sk1_cm1_cn1_pl", 0)),
        **dict.fromkeys((30, 35, 36, 40, 42, 48, 576, 768), None),
        **dict.fromkeys((72, 80, 96), ("96x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)),
        **dict.fromkeys((144, 160, 192), ("192x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0)),
        **dict.fromkeys((240, 672), ("128x256x128_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)),
    },
    _O: {
        6: ("16x64x512_mw1_nw4_nb4_sk1_cm1_cn1_pl", 2),
        **dict.fromkeys((12, 18, 24, 30, 672, 768), None),
        **dict.fromkeys(
            (35, 36, 40, 42, 48), ("16x64x512_mw1_nw4_nb4_sk1_cm1_cn1_pl", 0)
        ),
        **dict.fromkeys((72, 80, 96), ("32x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)),
        **dict.fromkeys((192, 240), ("64x128x512_mw2_nw2_nb3_sk1_cm1_cn1_pl", 1)),
        **dict.fromkeys((280, 320), ("64x128x512_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0)),
        384: ("64x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        480: ("96x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        576: ("96x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 3),
    },
    _A: {
        **dict.fromkeys((6, 12, 18, 24, 30), None),
        **dict.fromkeys(
            (35, 36, 40, 42, 48), ("32x64x512_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0)
        ),
        **dict.fromkeys((144, 160, 192), ("64x128x512_mw2_nw2_nb3_sk1_cm1_cn1_pl", 1)),
        **dict.fromkeys(
            (280, 288, 320, 336, 360, 384),
            ("96x128x256_mw2_nw2_nb4_sk1_cm1_cn1_pl", 0),
        ),
        **dict.fromkeys(
            (520, 560, 600, 640), ("128x128x256_mw2_nw2_nb3_sk1_cm1_cn1_pl", 0)
        ),
    },
}

_local = threading.local()
_lock = threading.Lock()


def _select_entry(rows: int, shape: tuple[int, int, int]):
    if not _MIN_ROWS <= rows <= _MAX_ROWS:
        return None
    if shape in _DENSE:
        return _DENSE[shape].get(rows, False)
    overrides = _OVERRIDES.get(shape)
    if overrides is not None and rows in overrides:
        return overrides[rows] or False
    if rows < 30:
        return False  # No interpolation below the original ladder floor.
    for upper, tile, dist in _LADDERS.get(shape, ()):
        if rows <= upper:
            return (tile, dist) if tile is not None else False
    return None


# Keep the four historical inspection keys synchronized with actual dispatch.
_TILES = {
    (rows, shape): (_select_entry(rows, shape) or (None, 0))[0]
    for rows in (144, 336)
    for shape in (_Q, _O)
}


def prefetch_for(rows: int, shape: tuple[int, int, int]) -> int:
    entry = _select_entry(rows, shape)
    if not entry:
        return 0
    return int(entry[1])


def reserve_bytes(
    max_rows: int = _MAX_ROWS,
    num_layers: int = 40,
    index_layers: int | None = None,
) -> int:
    """Reserve worst-case aligned backing per rank for active [6, max_rows] layouts."""
    clamped = min(int(max_rows), _MAX_ROWS)
    if clamped < _MIN_ROWS:
        return 0
    layers = max(1, int(num_layers))
    idx_count = (
        min(layers, max(0, int(index_layers)))
        if index_layers is not None
        else min(layers, max(1, (layers + 4) // 5))
    )
    unique_layouts = set()
    # The fused shared gate can allocate a bank after KV sizing. Count its
    # layout once per layer, even when some rows use the unfused fallback.
    for shape in (_Q, _O, _A, _IDX_FLASH, _QKV, _GATE, _DOWN):
        tiles = {
            entry[0]
            for rows in range(_MIN_ROWS, clamped + 1)
            if (entry := _select_entry(rows, shape))
        }
        for tile in tiles:
            _, tn, tk = map(int, tile.split("_", 1)[0].split("x"))
            unique_layouts.add((shape, tn, tk))
    total = sum(
        (_pages(b * n * k) + 1)
        * _PAGE
        * (idx_count if (b, n, k) in _INDEX_SHAPES else layers)
        for (b, n, k), _, _ in unique_layouts
    )
    return min(RESERVE_BYTES, total + (1 << 30))


def enabled() -> bool:
    phase = os.getenv("AITER_DEP4_PHASE2")
    if phase is not None:
        return phase == "1"
    return os.getenv("AITER_DSV41_PROFILE") == "dep4"


def dsv41_flash_profile() -> Literal["tp4_c16", "dep4"] | None:
    raw = os.getenv("AITER_DSV41_PROFILE")
    if raw is None or raw.strip() in ("", "0", "off", "none"):
        return None
    if raw in ("tp4_c16", "dep4"):
        return raw
    raise ValueError(
        f"Unsupported AITER_DSV41_PROFILE={raw!r}; expected 'tp4_c16' or 'dep4'"
    )


def validate_dsv41_flash_profile(
    expected_profile: str, device_index: int | None = None
) -> None:
    """Check the deployment contract before preparing any device layouts."""
    if expected_profile not in ("tp4_c16", "dep4"):
        raise ValueError(f"Unsupported Flash profile: {expected_profile!r}")
    if dsv41_flash_profile() != expected_profile:
        raise ValueError(f"Expected AITER_DSV41_PROFILE={expected_profile}")

    from . import c16_phase2

    tp4 = expected_profile == "tp4_c16"
    if c16_phase2.enabled() != tp4 or enabled() == tp4:
        raise ValueError(
            f"AITER_C16_PHASE2 or AITER_DEP4_PHASE2 conflicts with {expected_profile}"
        )
    if tp4:
        from aiter import plugin

        from .grouped_moe_gfx1250 import tp4_compact_compatible

        # H16 inverse RoPE has no provider fallback in this profile.
        if os.getenv("AITER_MLA_SPARSE_V41_H16_ASM", "1") != "1":
            raise ValueError("Flash TP4 requires AITER_MLA_SPARSE_V41_H16_ASM=1")
        cfg = plugin._config()
        if cfg.enabled and not cfg.kill_switch:
            raise ValueError("Flash TP4 H16 requires native dispatch without plugins")
        if device_index is not None:
            from aiter.jit.utils.asm_guard import is_gfx1250_asm_supported
            from aiter.ops.mla_sparse_prefill import _v41_runtime_arch

            if (
                _v41_runtime_arch(torch.device("cuda", device_index)) != "gfx1250"
                or not is_gfx1250_asm_supported()
            ):
                raise ValueError(
                    f"Unsupported Flash TP4 H16 ASM on device {device_index}"
                )
        if not tp4_compact_compatible():
            raise ValueError("Incompatible compact TP4 MoE tuning overrides")
        return
    # DEP4 uses grouped IOD placement, not the megakernel weight layout.
    for name in ("AITER_PREFILL_IOD", "AITER_COMBINE_FUSE_SYNC", "AITER_MOE_LOC"):
        if os.getenv(name) not in (None, "", "0"):
            raise ValueError(f"Flash DEP4 requires {name} disabled")
    if os.getenv("AITER_MEGAKERNEL", "").strip() not in ("", "0", "off", "none"):
        raise ValueError("Flash DEP4 requires AITER_MEGAKERNEL disabled")
    if os.getenv("AITER_MEGA_S1F") not in (None, "", "1"):
        raise ValueError("Flash DEP4 requires AITER_MEGA_S1F enabled")
    if os.getenv("AITER_IOD_PLACE") == "0":
        raise ValueError("Flash DEP4 requires AITER_IOD_PLACE enabled")
    if device_index is not None and not partition_supported(device_index):
        raise ValueError(f"Unsupported Flash DEP4 partition on device {device_index}")


@contextmanager
def decode_scope(*, prepare=False):
    """Only explicit eager preparation may allocate layouts and compile kernels."""
    previous = active()
    previous_prepare = getattr(_local, "prepare", False)
    _local.prepare = prepare
    _local.decode = enabled()
    try:
        yield
    finally:
        _local.decode = previous
        _local.prepare = previous_prepare


def active():
    return getattr(_local, "decode", False)


class _View(NamedTuple):
    source: "torch.Tensor"  # Retain the source storage, not just its address.
    version: int | None
    weight: "torch.Tensor"
    mask: int
    cost: int | None = None


# Inference weights and all captured arguments live for the worker's lifetime.
placed_cache = {}
_slots = []
_captures = {}
_ready = {}
_eager = {}
_rejected = set()
_used = {}
_hits = {}
_fallbacks = {}
# Upper bound across all layouts; dynamic callers size via reserve_bytes().
_CACHE_LIMIT = 24 << 30
RESERVE_BYTES = _CACHE_LIMIT + (1 << 30)


def note_hit(shape, rows: int, dist: int = 0) -> None:
    key = (tuple(shape), int(rows), int(dist))
    _hits[key] = _hits.get(key, 0) + 1


def note_fallback(reason: str, shape=None, rows: int = 0) -> None:
    key = f"{reason}:{tuple(shape) if shape is not None else 'any'}:{int(rows)}"
    _fallbacks[key] = _fallbacks.get(key, 0) + 1


def stats(index: int | None = None) -> dict:
    with _lock:
        used = _used.get(index, 0) if index is not None else sum(_used.values())
        placed = sum(
            1
            for k, v in placed_cache.items()
            if index is None or v.source.device.index == index
        )
        return {
            "placed_weights": placed,
            "used_bytes": used,
            "captured_segments": len(_captures),
            "hits_total": sum(_hits.values()),
            "hits_by_bucket": {
                f"{s}:{r}:pf{d}": c for (s, r, d), c in sorted(_hits.items())
            },
            "fallbacks_total": sum(_fallbacks.values()),
            "fallbacks_by_reason": dict(sorted(_fallbacks.items())),
        }


def reset_stats() -> None:
    with _lock:
        _hits.clear()
        _fallbacks.clear()


def finish_capture(index: int | None = None, rank: int = 0) -> None:
    """Seal late mid-serving EPS_DIRECT JIT and log capture placement/hit telemetry."""
    import json
    import logging

    from .grouped_gemm_mxfp4 import eps_direct_stats, seal_eps_direct

    seal_eps_direct(True)
    combine_report = None
    try:
        from .kernels.mega_moe_gfx1250.stages.combine_dep4 import combine_stats

        combine_report = combine_stats()
    except (ImportError, RuntimeError):
        pass
    prefill_iod_report = None
    try:
        from aiter.ops.gemm_iod_prefill import seal_prefill_iod
        from aiter.ops.gemm_iod_prefill import stats as prefill_iod_stats

        seal_prefill_iod(True, index=index)
        prefill_iod_report = prefill_iod_stats(index)
    except (ImportError, RuntimeError):
        pass
    dspark_rtk_report = None
    try:
        from .kernels.dspark_rtk_gfx1250 import dspark_rtk_stats

        dspark_rtk_report = dspark_rtk_stats()
    except Exception:
        logging.getLogger("aiter").debug("DSpark RTK stats unavailable", exc_info=True)
    logger = logging.getLogger("aiter")
    report = {
        "dep4": stats(index),
        "eps_direct": eps_direct_stats(),
        "combine": combine_report,
        "dspark_rtk": dspark_rtk_report,
        "prefill_iod": prefill_iod_report,
    }
    path = os.getenv("AITER_DEP4_STATS_FILE")
    if path and type(rank) is int and rank in range(4):
        try:
            ranked_path = Path(path).with_name(f"dep4_stats.dp{rank}.json")
            ranked_path.write_text(
                json.dumps({"rank": rank, **report}, default=str) + "\n",
                encoding="utf-8",
            )
        except (OSError, TypeError, ValueError) as exc:
            logger.warning(
                "[dep4] could not write per-rank capture statistics: %s", exc
            )
    if rank == 0:
        logger.warning("[dep4] capture summary: %s", report)
        if prefill_iod_report is not None:
            logger.warning("[prefill_iod] capture summary: %s", prefill_iod_report)
            pf_path = os.getenv("AITER_PREFILL_IOD_STATS_FILE")
            if pf_path:
                try:
                    Path(pf_path).write_text(
                        json.dumps(prefill_iod_report, default=str) + "\n",
                        encoding="utf-8",
                    )
                except (OSError, TypeError, ValueError) as exc:
                    logger.warning(
                        "[prefill_iod] could not write capture statistics: %s", exc
                    )
        if path:
            try:
                Path(path).write_text(
                    json.dumps(report, default=str) + "\n", encoding="utf-8"
                )
            except (OSError, TypeError, ValueError) as exc:
                logger.warning("[dep4] could not write capture statistics: %s", exc)


@cache
def _partition(index):
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.utility.package_power import _hip_pci_bus_id

    if get_gfx_runtime() != "gfx1250":
        return False
    if torch.cuda.get_device_properties(index).multi_processor_count != 256:
        return False
    bdf = _hip_pci_bus_id(index)
    if not bdf:
        return False
    root = Path("/sys/bus/pci/devices") / bdf.lower()
    try:
        return (root / "current_compute_partition").read_text().strip() == "SPX" and (
            root / "current_memory_partition"
        ).read_text().strip() == "NPS1"
    except OSError:
        return False


def partition_supported(index: int) -> bool:
    """Use the same live-device check for KV sizing and decode placement."""
    try:
        return _partition(index)
    except (RuntimeError, OSError):
        return False


def invalidate(ptr: int | None = None) -> None:
    """Drop every layout and failed probe for one source, or all sources.

    Quiesce forwards before invalidation. Recreate workers with graph pins:
    graph nodes contain raw addresses, and cache eviction cannot rebind them.
    """
    with _lock:
        if _captures:
            raise RuntimeError(
                "Cannot invalidate DEP4 placed weights while HIP graphs hold raw pointers"
            )
        for key in list(placed_cache):
            if ptr is None or key[0] == ptr:
                view = placed_cache.pop(key)
                index = view.source.device.index
                charged = (
                    view.cost if view.cost is not None else view.weight.nbytes + _PAGE
                )
                _used[index] -= charged
                if not _used[index]:
                    del _used[index]
        for key in list(_rejected):
            if ptr is None or key[0] == ptr:
                _rejected.remove(key)


def _version(w):
    return None if w.is_inference() else w._version


MAX_PASSES = 18  # Includes the discarded warm-up dispatch.


def probe_pages(buf):
    """Require six unanimous passes by all XCDs in every 256 KiB window."""
    import flydsl.expr as fx
    import numpy as np

    from .kernels.dep4 import _probe, domains_match
    from .kernels.iod.probe import _PAR, NGRAN, PROBERS, _drain_dirty_lines
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    windows = buf.nbytes >> 18
    lat = torch.empty(
        PROBERS * (windows * NGRAN + 2), dtype=torch.int32, device=buf.device
    )
    stream = fx.Stream(torch.cuda.current_stream(buf.device))
    _drain_dirty_lines(buf.device)
    phase = None
    clean = 0
    for attempt in range(MAX_PASSES):
        # Eight 128 B lines per launch, strictly inside each 16 KiB grain.
        # Reserve slot 0 for warm-up; retries 16 and 17 reuse slots 1 and 2.
        line = 0 if not attempt else 1 + (attempt - 1) % 15
        if attempt == 16:
            _drain_dirty_lines(buf.device)
        # A failed fast dispatch must not count the previous sample twice.
        lat[-2 * PROBERS : -PROBERS].fill_(-1)
        _run_compiled(
            _probe,
            buf.data_ptr(),
            ptr_arg(lat),
            windows,
            line,
            stream,
            specialization_key=buf.device.index,
        )
        if not line:
            continue
        data = lat.cpu().numpy()
        ids, rotations = data[-2 * PROBERS :].reshape(2, PROBERS)
        if (rotations != rotations[0]).any() or not domains_match(ids, rotations[0]):
            _drain_dirty_lines(buf.device)
            continue
        t = data[: -2 * PROBERS].reshape(PROBERS, windows, NGRAN)
        diff = np.median(t[:, :, _PAR == 1], 2) - np.median(t[:, :, _PAR == 0], 2)
        # Undo bit 20, then require agreement across XCDs, windows and passes.
        votes = (ids[:, None] >> 2) ^ (diff < 0) ^ ((np.arange(windows) >> 2) & 1)
        votes = votes.reshape(PROBERS, -1, 8)
        candidate = votes[0, :, 0]
        if phase is not None:
            page_nonzero = (diff.reshape(PROBERS, -1, 8) != 0).all(axis=(0, 2))
            page_unanimous = (votes == candidate[None, :, None]).all(axis=(0, 2))
            if np.any(page_nonzero & page_unanimous & (candidate != phase)):
                _drain_dirty_lines(buf.device)
                return None
        if (diff == 0).any() or (votes != candidate[None, :, None]).any():
            _drain_dirty_lines(buf.device)
            continue
        if phase is None:
            phase = candidate.copy()
        elif not np.array_equal(phase, candidate):
            # Coherent disagreement is not a noisy window. Reject this
            # allocation rather than selecting a majority across passes.
            _drain_dirty_lines(buf.device)
            return None
        clean += 1
        if clean == 6:
            return phase
    return None


def _pack(w, tn, tk):
    pages = _pages(w.nbytes)
    alloc_bytes = pages * _PAGE
    if w.nbytes % (2 * _GRAIN) or not 0 < pages <= 31:
        return None  # One bit per probed 2 MiB page in the signed i32 launch argument.
    from .kernels import dep4 as _kdep4

    probe_fn = (
        _kdep4.probe_pages
        if _kdep4.probe_pages is not getattr(_kdep4, "_ORIG_PROBE_PAGES", None)
        else probe_pages
    )
    # Quiesce concurrent streams (e.g. routed MoE next to alt_stream) before latency probing.
    torch.cuda.synchronize(w.device)
    rejected = []
    partial = w.nbytes != alloc_bytes
    for _ in range(8 if partial else 5):
        # Try the exact page count first for partial-page layouts. A caching allocator
        # can return a suballocation that needs an extra alignment page.
        raw = torch.empty(
            alloc_bytes if partial else alloc_bytes + _PAGE,
            dtype=torch.uint8,
            device=w.device,
        )
        if partial and raw.data_ptr() % _PAGE:
            raw = torch.empty(alloc_bytes + _PAGE, dtype=torch.uint8, device=w.device)
        dst = raw.narrow(0, -raw.data_ptr() % _PAGE, alloc_bytes)
        dst.zero_()
        phase = probe_fn(dst)
        if phase is not None:
            break
        rejected.append(raw)  # Never reuse a rejected allocation for the retry.
    else:
        return None
    if len(phase) != pages or any(bit not in (0, 1) for bit in phase):
        return None
    mask = sum(int(bit) << i for i, bit in enumerate(phase))
    # q indexes a pair of opposite-home 16 KiB grains. The 2 MiB aligned
    # allocation makes its within-page bits identical to address bits 15:20.
    q = torch.arange(w.nbytes // (2 * _GRAIN), device=w.device)
    even = 2 * q + (((mask >> (q >> 6)) ^ (q >> 2) ^ (q >> 5)) & 1)
    k = w.shape[-1]
    src = w.view(torch.uint8)
    if tuple(w.shape) == _GATE:
        # Reproduce the fused TDM order: 32 gate rows, then the matching
        # 32 up rows. Only the placed destination survives preparation.
        src = src.view(2, -1, 32, k).transpose(0, 1).contiguous()
    src = src.view(-1, 2, tn // 16, k // tk, tk * 16).transpose(2, 3)
    for owner in (0, 1):
        dst.view(-1, _GRAIN).index_copy_(
            0, even ^ owner, src[:, owner].reshape(-1, _GRAIN)
        )
    # Warmup and capture need not use the same stream. Publish only completed banks.
    torch.cuda.current_stream(w.device).synchronize()
    return _View(
        w.detach(),
        _version(w),
        dst[: w.nbytes].view(w.dtype).view_as(w),
        mask,
        raw.nbytes,
    )


def _eligible(shape, rows, fused, cfg):
    if (
        (shape not in _SHAPES and shape not in _DENSE)
        or fused != (shape in (_A, _GATE))
        or not _MIN_ROWS <= rows <= _MAX_ROWS
        or not cfg
        or (cfg["split_k"], cfg["cluster_m"], cfg["cluster_n"]) != (1, 1, 1)
    ):
        return False
    tn, tk = cfg["tile_n"], cfg["tile_k"]
    if shape == _GATE and (tn, tk, cfg["n_warp"]) != (128, 256, 2):
        return False
    return (
        tn > 0
        and tk > 0
        and not tk % 128
        and not tn % 32
        and not shape[1] % ((2 if shape in (_QKV, _GATE) else 8) * tn)
        and not shape[2] % tk
        and tn * tk in (2 * _GRAIN, 4 * _GRAIN)
        and shape[2] // tk >= cfg["num_buffers"]
    )


def _refill(pool, device):
    # Two segmented recordings can consume 2 * 61 * 2 slots without a warmup.
    # Refill eagerly; a captured initialization would reset slots on every replay.
    if len(pool) < 384:
        # Keep independently latched slots on separate 128-byte cache lines.
        slab = torch.full((512 - len(pool), 32), -1, dtype=torch.int32, device=device)
        slab[:, 0].fill_(-8)
        slots = slab[:, :2]
        torch.cuda.current_stream(device).synchronize()
        pool.extend(slots.unbind())


def preparing():
    return (
        getattr(_local, "prepare", False)
        and not torch.cuda.is_current_stream_capturing()
    )


def projection_name(w, rows, fused, stock, parse):
    shape = tuple(w.shape)
    entry = _select_entry(rows, shape)
    if entry is False:
        return None
    tile = entry[0] if entry is not None else None
    name = "flydsl_bmm_mxfp8_32_wmma_t" + tile if tile else stock
    if _eligible(shape, rows, fused, parse(name)):
        return name
    return None


def resolve(w, rows, fused, stock, parse):
    """Return only a verified layout and a stream-local, initialized phase slot.

    Eager preparation runs the same latch and placed GEMM as capture. A warmup
    slot is never taken from the graph pool: replay can overlap an eager call.
    """
    if not active() or not w.is_cuda or not w.is_contiguous() or w.element_size() != 1:
        return None
    name = projection_name(w, rows, fused, stock, parse)
    index = w.device.index
    if name is None or torch.cuda.current_device() != index:
        return None
    cfg = parse(name)
    tn, tk = cfg["tile_n"], cfg["tile_k"]
    key = (w.data_ptr(), tn, tk)
    capture = torch.cuda.is_current_stream_capturing()
    with _lock:
        view = placed_cache.get(key)
        if key in _rejected or (
            view is not None
            and (
                view.version != _version(w)
                or view.source.device != w.device
                or view.source.dtype != w.dtype
                or view.source.shape != w.shape
            )
        ):
            note_fallback("rejected_or_mutated", w.shape, rows)
            return None
        if capture:
            if view is None:
                note_fallback("capture_unprepared_view", w.shape, rows)
                return None
            slot = _capture_slot(w.device)
        else:
            stream = torch.cuda.current_stream(w.device)
            eager_key = (index, stream.cuda_stream)
            slot = _eager.get(eager_key)
            prepare = getattr(_local, "prepare", False)
            if not prepare and (view is None or slot is None):
                note_fallback("eager_unprepared", w.shape, rows)
                return None
            if prepare:
                try:
                    if view is None:
                        cost = (_pages(w.nbytes) + 1) * _PAGE
                        if (
                            not partition_supported(index)
                            or _used.get(index, 0) + cost > _CACHE_LIMIT
                        ):
                            note_fallback("partition_or_cache_limit", w.shape, rows)
                            return None
                        view = _pack(w, tn, tk)
                        if view is None:
                            _rejected.add(key)
                            note_fallback("pack_probe_failed", w.shape, rows)
                            return None
                        actual_cost = view.cost if view.cost is not None else cost
                        _used[index] = _used.get(index, 0) + actual_cost
                        placed_cache[key] = view
                    _refill(_ready.setdefault(index, []), w.device)
                    if slot is None:
                        slot = torch.full((2,), -1, dtype=torch.int32, device=w.device)
                        _eager[eager_key] = slot
                except (RuntimeError, OSError, MemoryError):
                    if view is None:
                        _rejected.add(key)
                    note_fallback("prepare_exception", w.shape, rows)
                    return None
            if not _latch(slot, stream, index, prepare):
                note_fallback("latch_uncompiled", w.shape, rows)
                return None
        if slot is None:
            note_fallback("no_capture_slot", w.shape, rows)
            return None
        return name, view.weight, view.mask, slot


def _latch(slot, stream, index, prepare):
    import flydsl.expr as fx

    from .kernels.dep4 import latch_phi_once
    from .kernels.tensor_shim import _launcher_on, _run_compiled, ptr_arg

    latch_phi_once = _launcher_on(latch_phi_once, index)

    if (
        not prepare
        and getattr(latch_phi_once, "_cf_by_specialization", {}).get(index) is None
    ):
        return False
    _run_compiled(
        latch_phi_once, ptr_arg(slot), fx.Stream(stream), specialization_key=index
    )
    return True


def _capture_slot(device):
    """Called under _lock. A new HIP capture segment needs its own latch node,
    even when it belongs to the same Python forward on the same stream.
    """
    from aiter.utility.graph_alloc import _capture_id

    stream = torch.cuda.current_stream(device)
    try:
        capture = _capture_id(stream.cuda_stream)
    except (OSError, RuntimeError):
        return None
    if capture is None:
        return None
    key = (device.index, capture, stream.cuda_stream)
    if key in _captures:
        return _captures[key]
    pool = _ready.get(device.index)
    if not pool:
        return None
    slot = pool[-1]
    if not _latch(slot, stream, device.index, False):
        return None
    pool.pop()
    _captures[key] = slot
    _slots.append(slot)
    return slot
