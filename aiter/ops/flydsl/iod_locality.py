# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IOD-local placement of MoE GEMM weights on gfx1250 (SPX + NPS1).

On SPX + NPS1 a byte at ``addr`` is homed on IOD
``a14 ^ a17 ^ a20 ^ a23 ^ a26``. In a physically contiguous allocation of at
least 128 MiB, which the driver aligns to 128 MiB, those address bits are the
offset's, so every 16 KiB granule's home follows from its offset and nothing
needs to be probed. Workgroup b runs on domain ``((b + c) % 8) >= 4``, c the
rotation of its launch, which the kernels read at run time
(``kernels/iod/device.launch_rotation``); domain d runs on home d ^ 1.

``place`` (``aiter.ops.shuffle.moe_shuffle_weight_scale``, at weight-load
time) packs a raw MXFP4 weight ([E, N, K/2] bytes) and its e8m0 scales
([E, N, K/32] bytes) on the GPU straight into such allocations. Its unit
(expert e, column c, k-block a) is n rows [256 c, 256 c + 256) x k
[128 a, 128 a + 128): one 16 KiB granule of B, the 16 row groups' 1 KiB
16x16-shuffled pieces back to back, and 1 KiB of scales, the column's 8
n32k4 super-rows' 128 B pieces. A tile_n x tile_k tile, tile_k a multiple of
128 and tile_n a multiple of 256 or a divisor of it, is whole units or one
contiguous row range of each.

A column's units are on one domain. Runs of ``GROUP`` columns of an expert
alternate domains (``column_domains``); the last runs balance: when the run
count is odd the last run and the leftover columns, else the leftover
columns, split in half, an odd middle column's k-blocks alternating domains.
A unit's address follows from (e, c, a) alone (``kernels/iod/compact_math``),
the same arithmetic in the packer and in the kernels.

Tuned K4 weights use the same contiguous origin, with scales after B and a
LOC1 reader table derived from the allocation offsets at load time.
When the HIP version cannot support the contiguous path or the initial
weight allocation runs out of memory, SPX + NPS1 can instead use the LOC1
phase table at load time. The storage registry fixes the reader variant per
weight. It is possible for W13 and W2 to have different readers.

The compact weight and its scales prefer separate contiguous allocations. The placement
registry holds the scale until the weight storage is released, so the scale
must not keep that storage alive. The contiguous flag is best effort. On a
fragmented heap, a run can be misaligned. When AITER_MOE_IOD_ALIGN_CHECK=1,
a phase probe checks sampled pages of each allocation before packing. A
failed check leaves the weight unplaced.
"""

import csv
import ctypes
import functools
import logging
import os
import weakref
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from .kernels.iod.compact_math import column_plan, compact_units, origin_half

logger = logging.getLogger("aiter")

GRAN = 16384
UNIT_N, UNIT_K = 256, 128
SC_UNIT = 1024
SC_PER_GRAN = GRAN // SC_UNIT
# Columns per domain run: a 1024-wide cluster span (512 x 2 or 256 x 4) reads
# one domain.
GROUP = 4
_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


class Loc1Layout(NamedTuple):
    stride: int = 0
    panel: int = 1
    group: int = GROUP

    @property
    def code(self):
        return 2 + self.stride + {1: 0, 2: 64, 4: 128}[self.panel]


K4_LAYOUT = Loc1Layout(8, 4, GROUP)


@functools.cache
def k4_schedules():
    """Exact launch buckets only. Do not cap a miss at the largest tuned M."""
    path = os.getenv(
        "AITER_CONFIG_MOE_IOD_SCHEDULE",
        str(_CONFIG_DIR / "gfx1250_moe_iod_schedule.csv"),
    )
    if not path:
        return ()
    with open(path, newline="") as f:
        return tuple(csv.DictReader(f))


def _check_layout(key, layout):
    e, n, k = key
    stride, panel, group = layout
    if (
        min(key) <= 0
        or not supported(n, k)
        or not fits(e, n, k)
        or not 0 <= stride <= 32
        or panel not in (1, 2, 4)
        or group not in (1, 2, 4)
        or (not stride and panel != 1)
    ):
        raise ValueError(f"invalid IOD layout {key}: {layout}")
    columns = e * (n // UNIT_N) // 2
    blocks = k // UNIT_K
    if stride and (
        (n // UNIT_N) % 2
        or columns % stride
        or (panel == 2 and blocks % 2)
        or (panel == 4 and columns * blocks % 32)
    ):
        raise ValueError(f"incomplete IOD panels for {key}: {layout}")
    return layout


@functools.cache
def _layout_rows(path):
    rows = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[name]) for name in ("expert", "n", "k"))
            if key in rows:
                raise ValueError(f"duplicate IOD weight configuration {key} in {path}")
            layout = Loc1Layout(
                *(int(row[c]) for c in ("k_stride", "k_panel", "group"))
            )
            rows[key] = _check_layout(key, layout)
    return rows


@functools.cache
def loc1_layout(experts, n, k):
    """One physical layout per weight geometry, fixed before graph capture.

    AITER_CONFIG_MOE_IOD replaces the built-in CSV. The old experiment
    overrides are sampled only at first use, never per launch or per M.
    """
    path = os.environ.get("AITER_CONFIG_MOE_IOD") or _CONFIG_DIR / "gfx1250_moe_iod.csv"
    key = experts, n, k
    layout = _layout_rows(path).get(key, Loc1Layout())
    if (n, k) in ((4608, 5120), (1280, 5120)):
        override = os.getenv("EXP_W13")
    elif (n, k) in ((5120, 2304), (5120, 640)):
        override = os.getenv("EXP_W2")
    else:
        override = None
    if override:
        stride, panel, group = map(int, override.split(":"))
        layout = _check_layout(key, Loc1Layout(stride, panel, group))
    return layout


# hipExtMallocWithFlags: physically contiguous; at least PERIOD bytes, so the
# allocation starts on a home-hash period.
_HIP_DEVICE_MALLOC_CONTIGUOUS = 0x4
_HIP_ERROR_OUT_OF_MEMORY = 2
PERIOD = 128 << 20
PAGE = 2 << 20
# Pages the alignment check probes per allocation, spread over it.
PROBE_PAGES = 64
# The home formula holds on one compute partition over one memory partition.
_PARTITION = ("SPX", "NPS1")
_SYSFS_PCI = "/sys/bus/pci/devices"
# CLR 7.16 maps a contiguous allocation uncached (no L2 / MALL), slower than
# the placement gains.
_MIN_HIP_RUNTIME = (7, 17, 26405)

# Placed weight address -> (scale, N, K, LOC1 table or None, E, W13 flag).
# The entry keeps the placed scale
# alive while the weight's storage lives, and is dropped when that storage is
# freed, before its address can be reused.
_PLACED = {}
# LOC1 placed weight address -> cached device (B granule, scale slot) index,
# decoded from phase_table(weight) on first read_experts / write_experts.
_UNIT_INDEX = {}
_WARNED = set()
_NOTED = set()


def _drop(key, entry) -> None:
    if _PLACED.get(key) is entry:
        del _PLACED[key]
        _UNIT_INDEX.pop(key, None)


def supported(N, K) -> bool:
    """Whether a weight of N x K per expert has a placed layout."""
    if not (N % UNIT_N == 0 and K % UNIT_K == 0 and K // UNIT_K <= 64):
        return False
    # A split column's k-blocks alternate domains: an odd count of them leaves
    # the domains a unit apart per expert.
    return (K // UNIT_K) % 2 == 0 or not (column_domains(N // UNIT_N) < 0).any()


def fits(E, N, K) -> bool:
    """Whether E experts' scale units (1 KiB each) fill whole granule pairs on
    each domain; the B units (one granule each) then do too."""
    return (E * (N // UNIT_N) * (K // UNIT_K)) % (2 * SC_PER_GRAN) == 0


def readable(tile_n, tile_k) -> bool:
    """Whether a grouped GEMM tiled tile_n x tile_k reads the placed layout."""
    return tile_k % UNIT_K == 0 and (
        tile_n % UNIT_N == 0 or (UNIT_N % tile_n == 0 and tile_n % 32 == 0)
    )


def column_domains(nc, group=GROUP):
    """[nc] domain of each column (0, 1), -1 for a split column; balanced."""
    group = max(1, min(group, nc))
    dom = (np.arange(nc) // group) & 1
    full = nc // group
    tail0 = (full - 1) * group if full % 2 else full * group
    tail = nc - tail0
    if tail:
        half = tail // 2
        dom[tail0 : tail0 + half] = 0
        dom[tail0 + tail - half :] = 1
        if tail % 2:
            dom[tail0 + half] = -1
    return dom


def domain_tile(t, d, n_mu, nt, run, cn, sel):
    """(m-unit, first n-tile) of task t of domain d's persistent schedule.

    n-tiles come ``run`` (a power of two, a multiple of ``cn``) to a domain
    run; clusters of ``cn`` n-tiles, n fastest within an m-unit. Domain d takes
    the clusters of its runs, then its half of the balancing tail (first half
    domain 0), and m-units in turn of a middle tail cluster. ``sel(c, a, b)``
    is ``a if c else b`` for the caller's integer type; ``nt`` may be traced.
    Returns also the task count of domain d.
    """
    full = nt // run
    nreg = full - (full & 1)
    tu = (nt - nreg * run) // cn
    ru = run // cn
    creg = (nreg >> 1) * ru
    own = creg + (tu >> 1)
    shared = tu & 1
    tasks = n_mu * own + shared * ((n_mu + 1 - d) >> 1)
    own1 = sel(own > 0, own, own * 0 + 1)
    mu = t // own1
    c = t - mu * own1
    r = c // ru
    n_reg = ((r << 1) + d) * run + (c - r * ru) * cn
    n_tail = nreg * run + (d * (tu - (tu >> 1)) + c - creg) * cn
    n_own = sel(c < creg, n_reg, n_tail)
    is_shared = t >= n_mu * own
    k = t - n_mu * own
    mu = sel(is_shared, (k << 1) + d, mu)
    n = sel(is_shared, nreg * run + (tu >> 1) * cn, n_own)
    return mu, n, tasks


def strip_task(t, n_mu, own, strip, sel):
    """Visit M first within complete strips of locally owned N clusters.

    ``own`` excludes a possibly shared last cluster. Only the prefix of
    complete strips is transposed; partial strips and shared tasks keep their
    original indices, including when a replay changes the live row count.
    """
    if own == 0 or strip == 1:
        return t
    span = own * strip
    first = t // span * span
    lane = t - first
    reordered = first + (lane % strip) * own + lane // strip
    return sel(first + span <= n_mu * own, reordered, t)


def striped_domain_tile(t, d, nt, run, cn, strip, sel):
    """M-first order within a fixed-height strip, including shared columns.

    Each domain gets exactly half a strip's work: split the last odd
    cluster on alternating M units. The grid rounds capacity up to a full
    strip; the caller discards rows outside the current route on replay.
    """
    clusters = nt // cn
    span = clusters * (strip // 2)
    block = t // span
    lane = t - block * span
    col = lane // strip
    row = lane - col * strip
    own = clusters // 2
    # A normal column belongs to one domain. The final shared column
    # follows the private columns in domain_tile's enumeration.
    rank = sel(col < own, row * own + col, strip * own + row)
    mu, n, _ = domain_tile(rank, d, strip, nt, run, cn, sel)
    return block * strip + mu, n


def schedule_run(tile_n, cn, group=GROUP):
    """n-tiles per domain run of a tile_n-wide, cn-cluster schedule."""
    return max(max(1, group * UNIT_N // tile_n), cn)


def schedule_fits(tile_n, cn, group=GROUP) -> bool:
    """Whether ``domain_tile`` covers a tile_n-wide, cn-cluster grid: its runs
    must be whole clusters (not so for cn = 3 below tile_n 512)."""
    return schedule_run(tile_n, cn, group) % cn == 0


def unit_slots(E, N, K):
    """([E NC KA] granule of B, [E NC KA] 1 KiB slot of scales) of each unit,
    in (e, c, a) order, in the placed weight and scale."""
    nc, ka = N // UNIT_N, K // UNIT_K
    e, c, a = (x.reshape(-1) for x in np.indices((E, nc, ka), dtype=np.int64))
    d, q, u = compact_units(column_plan(e, c, nc, ka, np.where), a, ka, np.where)
    qs = u >> 4
    return 2 * q + origin_half(q, d), (2 * qs + origin_half(qs, d)) * SC_PER_GRAN + (
        u & (SC_PER_GRAN - 1)
    )


def _units(t, E, N, KA, interleave, scale):
    """[E, NC, KA, unit bytes] view of a raw weight (or scale) [E, N, ...] in
    each unit's byte order; ``interleave`` takes GGUU rows as GUGU."""
    NC = N // UNIT_N
    if scale:
        # Row r's 4 scale bytes of k-block a, rows in order.
        if interleave:
            v = t.view(E, 2, NC, 128, KA, 4).permute(0, 2, 4, 3, 1, 5)
        else:
            v = t.view(E, NC, 256, KA, 4).permute(0, 1, 3, 2, 4)
        return v, SC_UNIT
    # 16-byte vector v = row group * 64 + k vector * 16 + row (16x16 shuffle).
    if interleave:
        v = t.view(E, 2, NC, 16, 8, KA, 4, 16).permute(0, 2, 5, 3, 6, 4, 1, 7)
    else:
        v = t.view(E, NC, 16, 16, KA, 4, 16).permute(0, 1, 4, 2, 5, 3, 6)
    return v, GRAN


def pack(weight, scale, out_w, out_s, interleave=False, *, k4=False):
    """Write raw ``weight`` [E, N, K/2] and ``scale`` [E, N, K/32] (bytes, row
    major, contiguous) into ``out_w`` / ``out_s`` (same sizes) in the placed
    layout: on the GPU one kernel pass (``kernels/iod/pack``), elsewhere
    ``pack_reference``. ``interleave``: GGUU rows in, GUGU rows placed."""
    if not out_w.is_cuda:
        if k4:
            raise ValueError("contiguous K4 packing requires a GPU")
        pack_reference(weight, scale, out_w, out_s, interleave)
        return
    import flydsl.expr as fx

    from .kernels.iod.pack import build_pack
    from .kernels.tensor_shim import _run_compiled

    E, N = int(weight.shape[0]), int(weight.shape[1])
    K = int(weight.shape[-1]) * 2
    _run_compiled(
        build_pack.lazy(k4=k4),
        weight.data_ptr(),
        scale.data_ptr(),
        out_w.data_ptr(),
        out_s.data_ptr(),
        E,
        N // UNIT_N,
        K // UNIT_K,
        int(bool(interleave)),
        fx.Stream(torch.cuda.current_stream(out_w.device)),
        specialization_key=out_w.device,
    )


_CHUNK_BYTES = 256 << 20


def _experts_per_chunk(units_per_expert, chunk_bytes):
    return max(1, chunk_bytes // (units_per_expert * GRAN))


def pack_reference(
    weight, scale, out_w, out_s, interleave=False, chunk_bytes=_CHUNK_BYTES
):
    """``pack`` with torch gathers and scatters, on any device."""
    E, N = int(weight.shape[0]), int(weight.shape[1])
    K = int(weight.shape[-1]) * 2
    KA = K // UNIT_K
    nu = (N // UNIT_N) * KA
    b_slot, s_slot = (torch.from_numpy(x).to(out_w.device) for x in unit_slots(E, N, K))
    step = _experts_per_chunk(nu, chunk_bytes)
    for src, dst, slots, is_scale in (
        (weight, out_w, b_slot, False),
        (scale, out_s, s_slot, True),
    ):
        v, ub = _units(
            src.reshape(-1).view(torch.uint8), E, N, KA, interleave, is_scale
        )
        dst_u = dst.reshape(-1).view(torch.uint8).view(-1, ub)
        for e0 in range(0, E, step):
            e1 = min(E, e0 + step)
            dst_u[slots[e0 * nu : e1 * nu]] = v[e0:e1].reshape(-1, ub)


class _DeviceBytes:
    """A raw device allocation as a tensor (``__cuda_array_interface__``)."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _hip_free(hip, ptr: int) -> None:
    hip.hipFree(ctypes.c_void_p(ptr))


def contiguous_empty(nbytes: int, device) -> torch.Tensor | None:
    """[nbytes] uint8 in a physically contiguous allocation of at least
    ``PERIOD`` bytes on ``device``, freed with the tensor. Returns None only
    when HIP reports an out-of-memory allocation failure. The contiguous
    flag is best effort: on fragmented VRAM the pages keep their homes but
    leave the formula, which costs locality, not correctness."""
    from aiter.jit.utils.hip_runtime import load_hip_runtime

    hip = load_hip_runtime()
    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        rc = hip.hipExtMallocWithFlags(
            ctypes.byref(ptr),
            ctypes.c_size_t(max(PERIOD, int(nbytes))),
            ctypes.c_uint(_HIP_DEVICE_MALLOC_CONTIGUOUS),
        )
        if rc == _HIP_ERROR_OUT_OF_MEMORY:
            # Consume this handled error before the stock shuffles launch.
            hip.hipGetLastError()
            return None
    if rc != 0 or not ptr.value:
        raise MemoryError(f"hipExtMallocWithFlags(contiguous) failed: hipError {rc}")
    holder = _DeviceBytes(ptr.value, int(nbytes))
    # The tensor's storage holds ``holder``; at exit the runtime may be gone.
    weakref.finalize(holder, _hip_free, hip, ptr.value).atexit = False
    return torch.as_tensor(holder, device=device)


def align_check_enabled() -> bool:
    return os.environ.get("AITER_MOE_IOD_ALIGN_CHECK", "0") == "1"


def probe_sample(pages: int, run: int = PROBE_PAGES // 2):
    """(head, tail) pages the alignment check probes out of ``pages``: the
    first ``run``, whose phases name the origin's offset in its 128 MiB period
    (any other offset breaks at least an eighth of 32), and as many more drawn
    over the rest (a later stretch the driver did not keep contiguous)."""
    head = np.arange(min(run, pages))
    rest = np.arange(len(head), pages)
    rng = np.random.default_rng(pages)
    tail = np.sort(rng.choice(rest, min(run, rest.size), replace=False))
    return head, tail


def misaligned(t: torch.Tensor, nbytes=None):
    """Why the 2 MiB pages from ``t``'s first byte (``nbytes`` of them, by
    default its allocation's) do not follow the home formula, or None."""
    from .kernels.iod.probe import NGRAN, probe_pages

    if t.data_ptr() % PAGE:
        return f"it starts {t.data_ptr() % PAGE} B into a 2 MiB page"
    span = nbytes or max(PERIOD, t.numel() * t.element_size())
    # Each probed page reads its first NGRAN granules.
    head, tail = probe_sample((span - NGRAN * GRAN) // PAGE + 1)
    p = np.concatenate([head, tail])
    phase = probe_pages(t.data_ptr(), p, t.device)
    if phase is None:
        return "the phase probe found no stable phase"
    off = phase != (((p >> 2) ^ (p >> 5) ^ 1) & 1)
    # Each group may lose a sixteenth of its pages to probe noise.
    for name, group in (("first", off[: head.size]), ("other", off[head.size :])):
        if int(group.sum()) * 16 > group.size:
            return (
                f"{int(group.sum())} of {group.size} probed {name} pages are off "
                "the home formula"
            )
    return None


class _WeightOOM(Exception):
    """Only the first HIP contiguous allocation failed."""


def _fallback(w, s, e, interleave, reason):
    # Static per weight. Never consult this policy during graph replay.
    from .iod_loc1 import try_place

    result = None
    try:
        result = try_place(w, s, e, interleave)
    except torch.OutOfMemoryError:
        # Leave the except block before stock shuffling so temporary storage
        # held by the traceback can be freed.
        pass
    if reason is None and result is not None:
        return result
    target = "LOC1" if result is not None else "stock (LOC1 unavailable)"
    reason = reason or "tuned LOC1 placement unavailable"
    message = f"{reason}, static fallback to {target}"
    if message not in _WARNED:
        _WARNED.add(message)
        logger.warning("[iod_locality] %s", message)
    return result


def _k4_storage(b_bytes, s_bytes, device):
    """One allocation rather than a separate 128 MiB minimum for each scale.

    Give each region its own Torch storage. The registry retains the scale,
    so sharing the weight's Torch storage would prevent its finalizer running.
    """
    allocation = contiguous_empty(b_bytes + s_bytes, device)
    if allocation is None:
        raise _WeightOOM
    if align_check_enabled() and (why := misaligned(allocation)):
        _warn_once(f"K4 allocation is not aligned: {why}")
        return None

    def region(offset, size):
        view = _DeviceBytes(allocation.data_ptr() + offset, size)
        view.owner = allocation
        return torch.as_tensor(view, device=device)

    return region(0, b_bytes), region(b_bytes, s_bytes)


def _storage(b_bytes: int, s_bytes: int, device):
    """Keep the packed layout even if only the weight can get local storage."""
    weight = contiguous_empty(b_bytes, device)
    if weight is None:
        raise _WeightOOM
    scale = contiguous_empty(s_bytes, device)
    if scale is None:
        # The packer and GEMM agree on byte offsets for any base address.
        # Ordinary storage loses only the scale's physical home guarantee.
        try:
            scale = torch.empty(s_bytes, dtype=torch.uint8, device=device)
        except torch.OutOfMemoryError:
            del weight
            _warn_once("out of memory allocating IOD scales")
            return None
        _note_once(
            "using ordinary device memory for packed scales after contiguous "
            "allocation OOM; only the weight has IOD affinity"
        )
        check = (weight,)
    else:
        check = (weight, scale)
    if align_check_enabled():
        for a in check:
            why = misaligned(a)
            if why:
                logger.warning(
                    "[iod_locality] a %d B contiguous allocation is not aligned "
                    "(%s); the weight stays unplaced",
                    a.numel(),
                    why,
                )
                return None
    return weight, scale


def mode() -> int:
    """1 on gfx1250 (place the MoE weights at load time and run the
    domain-parity persistent schedule on the IOD-local B), 0 elsewhere or with
    ``AITER_IOD_PLACE=0``: placed weights are readable only by the gfx1250
    grouped MoE, so the switch keeps every other path open."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if os.environ.get("AITER_IOD_PLACE", "1") == "0":
        return 0
    return 1 if get_gfx_runtime() == "gfx1250" else 0


def is_packed_weight(weight: torch.Tensor, experts_cnt=None) -> bool:
    """IOD units describe only [E, N, K/2] MXFP4 (also passed as bytes)."""
    return (
        weight.ndim == 3
        and weight.numel() > 0
        and weight.dtype in (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None))
        and (experts_cnt is None or experts_cnt == weight.shape[0])
    )


def _warn_once(why: str) -> None:
    if why not in _WARNED:
        _WARNED.add(why)
        logger.warning("[iod_locality] MoE weights stay unplaced: %s", why)


def _note_once(msg: str) -> None:
    if msg not in _NOTED:
        _NOTED.add(msg)
        logger.info("[iod_locality] %s", msg)


@functools.cache
def partition(device_index: int):
    """(compute, memory) partition of HIP device ``device_index`` from sysfs,
    e.g. ("SPX", "NPS1"), or None when it cannot be read."""
    from aiter.jit.utils.hip_runtime import load_hip_runtime

    try:
        buf = ctypes.create_string_buffer(64)
        rc = load_hip_runtime().hipDeviceGetPCIBusId(
            buf, ctypes.c_int(64), ctypes.c_int(int(device_index))
        )
        if rc:
            return None
        bdf = buf.value.decode().strip().lower()
        out = []
        for name in ("current_compute_partition", "current_memory_partition"):
            with open(os.path.join(_SYSFS_PCI, bdf, name)) as f:
                out.append(f.read().strip().upper())
        return tuple(out)
    except (OSError, ValueError):
        return None


def _runtime_ok(device) -> bool:
    """Whether the HIP runtime and the GPU partition suit placement."""
    from aiter.jit.utils.hip_runtime import get_hip_runtime_version

    version = get_hip_runtime_version()
    if version is None or tuple(version) < _MIN_HIP_RUNTIME:
        _warn_once(
            f"HIP runtime {version} maps contiguous memory uncached; "
            f"placement needs {'.'.join(map(str, _MIN_HIP_RUNTIME))} or newer"
        )
        return False
    part = partition(torch.device(device).index or 0)
    if part is None:
        _note_once(
            "cannot read the GPU partition from sysfs; placing as on "
            f"{' + '.join(_PARTITION)}"
        )
    elif part != _PARTITION:
        _warn_once(
            f"the GPU runs {' + '.join(part)}; the home formula holds on "
            f"{' + '.join(_PARTITION)}"
        )
        return False
    return True


def place(
    weight: torch.Tensor, scale: torch.Tensor, experts_cnt=None, interleave=False
):
    """(weight, scale) packed IOD-placed from one stage's raw MXFP4 weight
    [E, N, K/2] and its e8m0 scales [E, N, K/32] (or [E N, K/32]), or None.

    ``interleave`` takes the GGUU stage-1 rows as GUGU. The results have the
    shapes ``moe_shuffle_weight`` / ``moe_shuffle_scale`` return (weight
    dtype kept, scale [E, N/32, K] uint8) but hold the placed layout, which
    only the gfx1250 grouped MoE / S1F GEMMs read (``lookup``). On contiguous
    scale allocation OOM, pack the same layout in ordinary device memory
    and retain weight locality. None, the
    inputs untouched, when the shape has no placed layout, the runtime cannot
    allocate the storage cached, or the alignment check finds the storage off
    the home formula. Call at weight-load time, outside CUDA graph capture.
    """
    if not is_packed_weight(weight, experts_cnt):
        return None
    E, N, packed_k = weight.shape
    K = packed_k * 2
    if (
        scale.device != weight.device
        or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
        or scale.shape not in ((E, N, K // 32), (E * N, K // 32))
        or not (weight.is_contiguous() and scale.is_contiguous())
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("IOD placement must run before CUDA graph capture")
    w = weight.detach()
    if w.dtype != torch.uint8:
        w = w.view(torch.uint8)
    s = scale.detach().view(torch.uint8) if scale.dtype != torch.uint8 else scale
    if not (supported(N, K) and fits(E, N, K)):
        logger.info(
            "[iod_locality] weight %s stays unplaced: no placed layout for "
            "E=%d N=%d K=%d",
            tuple(weight.shape),
            E,
            N,
            K,
        )
        return None
    k4 = False
    if w.is_cuda and partition(w.device.index or 0) == _PARTITION:
        from aiter.jit.utils.hip_runtime import get_hip_runtime_version

        # A tuned LOC1 weight must not switch to Compact after a HIP upgrade.
        layout = loc1_layout(E, N, K)
        k4 = layout == K4_LAYOUT
        version = get_hip_runtime_version()
        old_hip = version is None or tuple(version) < _MIN_HIP_RUNTIME
        if layout.stride and (not k4 or old_hip):
            return _fallback(weight, scale, E, interleave, None)
        if old_hip:
            return _fallback(
                weight,
                scale,
                E,
                interleave,
                f"HIP runtime {version} below required {_MIN_HIP_RUNTIME} or unknown",
            )
    if not _runtime_ok(w.device):
        return None
    try:
        allocate = _k4_storage if k4 else _storage
        storage = allocate(w.numel(), s.numel(), w.device)
    except _WeightOOM:
        if w.is_cuda and partition(w.device.index or 0) == _PARTITION:
            return _fallback(
                weight, scale, E, interleave, "contiguous weight allocation OOM"
            )
        _warn_once("out of memory allocating contiguous IOD weight storage")
        return None
    if storage is None:
        return None
    out_w, out_s = storage
    phase = None
    with torch.cuda.device(w.device):
        if k4:
            from .iod_loc1 import contiguous_k4_table

            phase = contiguous_k4_table(E, N, K).to(w.device)
            phase.iod_code = K4_LAYOUT.code
            phase.iod_group = K4_LAYOUT.group
            pack(w, s, out_w, out_s, interleave, k4=True)
            _note_once(f"packed contiguous K4 weight E={E} N={N} K={K}")
        else:
            pack(w, s, out_w, out_s, interleave)
    out_w = out_w.view(E, N, K // 2).view(weight.dtype)
    out_w.is_shuffled = True
    out_w.aiter_shuffle_layout = (16, 16)
    out_w.aiter_shuffle_is_guinterleave = False
    out_s = out_s.view(E, N // 32, K)
    register(out_w, out_s, N, K, phase=phase, w13=interleave)
    from aiter.jit.utils.hip_runtime import get_hip_runtime_version

    part = partition(w.device.index or 0)
    _note_once(
        "placing MoE weights IOD-local (gfx1250, HIP runtime "
        f"{'.'.join(map(str, get_hip_runtime_version()))}, "
        f"{' + '.join(part) if part else 'partition unknown'})"
    )
    return out_w, out_s


def phase_table(weight):
    """LOC1 owns this table for exactly the lifetime of weight storage."""
    return _PLACED[weight.data_ptr()][3]


def register(weight, scale, N, K, phase=None, *, w13=True) -> None:
    """Record ``weight`` / ``scale`` as placed for ``lookup``."""
    key = weight.data_ptr()
    entry = (scale, N, K, phase, int(weight.shape[0]), w13)
    _PLACED[key] = entry
    _UNIT_INDEX.pop(key, None)
    weakref.finalize(weight.untyped_storage(), _drop, key, entry)


def loc1_unit_slots(phase: torch.Tensor, E: int, N: int, K: int):
    """([E, NC KA] B granules, [E, NC KA] 1 KiB scale slots) decoded from
    LOC1's ``phase`` table, on ``phase.device``. Interleaved panels use
    words 0..4 instead of the original split-column format (words 0..9)."""
    nc, ka = N // UNIT_N, K // UNIT_K
    w = phase.to(torch.int64).view(E, nc, 16)
    a = torch.arange(ka, device=phase.device, dtype=torch.int64)
    code = getattr(phase, "iod_code", 2)
    if code > 2:
        # Mirror the grouped GEMM's loc_unit. Only B is panel-interleaved;
        # scale slots advance in logical K order from their own base.
        stride = (code - 2) & 63
        g = w[..., 0:1] + a * stride
        if code > 130:
            g = (g & ~27) | ((g & 3) << 3) | ((g >> 3) & 3)
        elif code > 66:
            g = w[..., 0:1] + (a >> 1) * (2 * stride) + (a & 1)
        mask = (w[..., 3:4] & 0xFFFFFFFF) | (w[..., 4:5] << 32)
        b_slot = (g << 1) + ((mask >> a) & 1)
        first = w[..., 1:2]
        u = first + a
        shift = (u >> 4) - (first >> 4)
        s_slot = ((u >> 4) << 5) + (((w[..., 2:3] >> shift) & 1) << 4) + (u & 15)
        return b_slot.reshape(E, nc * ka), s_slot.reshape(E, nc * ka)
    split = w[..., 2:3] != 0
    d1 = torch.where(split, (a & 1) == 1, w[..., 0:1] < 0)
    j = torch.where(split, a >> 1, a)
    g0 = torch.where(d1, w[..., 1:2], w[..., 0:1])
    g = g0 + j
    u32 = 0xFFFFFFFF
    mb0 = (w[..., 4:5] & u32) | ((w[..., 5:6] & u32) << 32)
    mb1 = (w[..., 6:7] & u32) | ((w[..., 7:8] & u32) << 32)
    mb = torch.where(d1, mb1, mb0)
    ms = torch.where(d1, w[..., 9:10], w[..., 8:9]) & u32
    b_slot = (g << 1) + ((mb >> j) & 1)
    sg = g // SC_PER_GRAN
    s_bit = (ms >> (sg - g0 // SC_PER_GRAN)) & 1
    s_slot = ((sg << 1) + s_bit) * SC_PER_GRAN + (g & (SC_PER_GRAN - 1))
    return b_slot.reshape(E, nc * ka), s_slot.reshape(E, nc * ka)


@functools.cache
def _compact_index(E, N, K, device):
    return tuple(
        torch.from_numpy(u.reshape(E, -1)).to(device) for u in unit_slots(E, N, K)
    )


def _unit_index(weight, entry):
    """[E, NC KA] B granules and scale slots of each expert's units, (c, a)
    order, on the weight's device. Compact's index is cached in
    ``_compact_index`` per (E, N, K, device) for the process; LOC1's is
    decoded from ``phase_table(weight)`` on first use and dropped with the
    weight."""
    _, N, K, phase, E, _ = entry
    if phase is None:
        return _compact_index(E, N, K, weight.device)
    key = weight.data_ptr()
    index = _UNIT_INDEX.get(key)
    if index is None:
        index = _UNIT_INDEX[key] = loc1_unit_slots(phase_table(weight), E, N, K)
    return index


def _stock_units(weight, scale, n, N, K):
    """[n, NC, KA, unit bytes] views of ``n`` experts' stock shuffled weight
    [n, N, K/2] and scale [n, N/32, K] (``moe_shuffle_weight`` /
    ``moe_shuffle_scale``, gate/up interleaved as placed)."""
    nc, ka = N // UNIT_N, K // UNIT_K
    w = weight.view(torch.uint8).view(n, nc, 16, ka, GRAN // 16)
    s = scale.view(torch.uint8).view(n, nc, 8, ka, SC_UNIT // 8)
    return w.permute(0, 1, 3, 2, 4), s.permute(0, 1, 3, 2, 4)


def _experts_of(weight, scale, experts, w, s):
    """The placed pair's (B slots, scale slots), experts-per-chunk step, and
    stock views of ``w`` / ``s`` for ``experts``, after checking the operands."""
    entry = _PLACED.get(weight.data_ptr())
    if entry is None or entry[0].data_ptr() != scale.data_ptr():
        raise ValueError(
            f"[iod_locality] weight {tuple(weight.shape)} and this scale are not "
            "IOD-placed together"
        )
    n, N, K = len(experts), entry[1], entry[2]
    if tuple(w.shape) != (n, N, K // 2) or tuple(s.shape) != (n, N // 32, K):
        raise ValueError(
            f"[iod_locality] {n} experts take [{n}, {N}, {K // 2}] weights and "
            f"[{n}, {N // 32}, {K}] scales, got {tuple(w.shape)} and "
            f"{tuple(s.shape)}"
        )
    b_slot, s_slot = (u[experts] for u in _unit_index(weight, entry))
    step = _experts_per_chunk(b_slot.shape[1], _CHUNK_BYTES)
    return b_slot, s_slot, step, _stock_units(w, s, n, N, K)


def read_experts(weight, scale, experts, out_w, out_s) -> None:
    """Copy ``experts`` of placed ``weight`` / ``scale`` into ``out_w``
    [n, N, K/2] / ``out_s`` [n, N/32, K] in the stock shuffled layout an
    unplaced pair of the same stage holds, e.g. to move experts between ranks
    whose placements differ. ``experts``: distinct indices in [0, E), on the
    weight's device. Temporaries are bounded by ``_CHUNK_BYTES``."""
    b_slot, s_slot, step, (dst_w, dst_s) = _experts_of(
        weight, scale, experts, out_w, out_s
    )
    w = weight.view(torch.uint8).view(-1, GRAN)
    s = scale.view(torch.uint8).view(-1, SC_UNIT)
    for i in range(0, len(experts), step):
        sl = slice(i, i + step)
        dst_w[sl].copy_(w[b_slot[sl]].view(dst_w[sl].shape))
        dst_s[sl].copy_(s[s_slot[sl]].view(dst_s[sl].shape))


def write_experts(weight, scale, experts, src_w, src_s) -> None:
    """Write ``src_w`` / ``src_s`` (stock shuffled, as ``read_experts`` gives)
    into ``experts`` of placed ``weight`` / ``scale``, in place. Temporaries
    are bounded by ``_CHUNK_BYTES``. ``experts`` as in ``read_experts``."""
    b_slot, s_slot, step, (src_wu, src_su) = _experts_of(
        weight, scale, experts, src_w, src_s
    )
    w = weight.view(torch.uint8).view(-1, GRAN)
    s = scale.view(torch.uint8).view(-1, SC_UNIT)
    for i in range(0, len(experts), step):
        sl = slice(i, i + step)
        w.index_copy_(0, b_slot[sl].reshape(-1), src_wu[sl].reshape(-1, GRAN))
        s.index_copy_(0, s_slot[sl].reshape(-1), src_su[sl].reshape(-1, SC_UNIT))


def live_layout_mask(device, experts, n, k):
    """Match all live placements readable as W13. Same-shape models can
    conservatively add a layout. Never keep weights alive for planning.
    """
    mask = 0
    for scale, pn, pk, phase, e, w13 in tuple(_PLACED.values()):
        if w13 and (pn, pk, e) == (n, k, experts) and scale.device == device:
            mask |= 1 if phase is None else 2
    return mask


def is_placed(w) -> bool:
    return bool(_PLACED) and w.data_ptr() in _PLACED


def is_k4_placed(w) -> bool:
    """Check actual registered storage, not the requested packing policy."""
    if not _PLACED:
        return False
    entry = _PLACED.get(w.data_ptr())
    if entry is None:
        return False
    phase = entry[3]
    return (
        getattr(phase, "iod_code", None) == K4_LAYOUT.code
        and getattr(phase, "iod_group", None) == K4_LAYOUT.group
    )


def lookup(w, w_scales, N, K, tile_n, tile_k, *, grouped=False):
    """(reader code, domain group) for a placed ``w`` read by a tile_n x tile_k GEMM, or
    (0, 0) when ``w`` was not placed. Raises when ``w`` was placed but this
    GEMM cannot read it."""
    if not _PLACED:
        return 0, 0
    hit = _PLACED.get(w.data_ptr())
    if hit is None:
        return 0, 0
    scale, pn, pk, phase, _, _ = hit
    why = None
    if scale.data_ptr() != w_scales.data_ptr():
        why = "the scale tensor is not the one placed with it"
    elif (pn, pk) != (N, K):
        why = f"it is placed for N={pn} K={pk}, not N={N} K={K}"
    elif not readable(tile_n, tile_k):
        why = f"a {tile_n}x{tile_k} tile does not read 256 x 128 units"
    elif N % tile_n:
        why = f"tile_n {tile_n} does not divide N={N}"
    elif K % tile_k:
        why = f"tile_k {tile_k} does not divide K={K}"
    if why:
        raise ValueError(
            f"[iod_locality] weight {tuple(w.shape)} is IOD-placed and this "
            f"GEMM cannot read it: {why}"
        )
    if phase is None:
        return 1, GROUP
    code = getattr(phase, "iod_code", 2)
    group = getattr(phase, "iod_group", GROUP)
    if not grouped:
        # S1F precompiles one LOC1 reader per geometry across all live layers.
        layout = loc1_layout(int(w.shape[0]), N, K)
        if (code, group) != (layout.code, layout.group):
            raise ValueError("S1F weight does not match its configured LOC1 reader")
    return code, group
