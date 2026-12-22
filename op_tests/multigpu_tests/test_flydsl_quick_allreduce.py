# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Runtime correctness and timing for FlyDSL quick all-reduce (``FlyQuickAllReduce``).

``--scenario`` selects what a run does: ``verify`` (the default) checks the
kernels, and ``bench`` compares them with aiter's HIP quick all-reduce.

**verify** covers what production dispatch can run on this host, and each
sweep ends in a markdown table. The default run (what CI runs) starts ONE
process group per world size, in which every engine is built in turn
(``_ci_rank``). It runs the shipping rows below with their coverage, edge-input,
divisor and run-ahead checks, the fused shipped walk and the fused host checks,
and a smoke subset of ``transport`` (the TP8 mesh), ``hier_forced`` (TP8
``normal``, ``boundary`` and ``run_ahead``) and ``lamport_finegrained`` (TP8,
fp16 bit-exact, ``boundary`` and ``run_ahead``, plain and fused) --
``TRANSPORT_SMOKE``, ``FORCED_HIER_SMOKE_CASES``,
``LAMPORT_FINEGRAINED_SMOKE_CASES``. ``--full`` adds the other sweeps, each
in a spawn of its own or, when it needs only an engine, as a job on shared rank
workers (``_SHARED_TARGETS``): zero bytes, hier_local, production dispatch
(plain, and with one rank skewed), first call in capture, the other fused
sweeps and what production never selects (below), and widens ``transport``,
``hier_forced`` and ``lamport_finegrained`` to every case.

* ``test_quick_allreduce`` -- the shipping configuration (codecs and
  super-tile left to the per-world defaults and ladders, as production dispatch
  constructs the engine), timed on a CUDA graph of ``GRAPH_INNER``
  back-to-back calls and checked again after every replay. The payloads come
  from ``allreduce_policy``: for every schedule it routes to at each world
  size, the smallest payload that reaches each kernel it can select there,
  plus the top of its window. A schedule the policy never selects on this
  host (the ring on xGMI) gets one row, for a user who moves the boundary with
  ``AITER_FLY_AR_MESH_MAX_BYTES``.
* ``test_quick_allreduce_coverage`` -- the kernels those rows ran include
  every kernel the engine's own ``cfgs_for`` says the window selects.
* ``test_quick_allreduce_low_latency_knobs`` -- where the mesh ships on the
  Lamport handshake: the low-latency ``MeshKnobs`` (``atoms``, ``one_tile``,
  ``stagger``, ``rs_stream``; ``LL_KNOB_COVERAGE``) on a rung at block 256 and
  512, against the default knobs at the block that tiles alike. Each must give
  the default build's output bit for bit, the same on every rank, over
  back-to-back calls with fresh inputs. A cold JIT cache takes minutes; raise
  ``FLYDSL_QR_TIMEOUT`` if a spawn times out compiling.
* ``test_quick_allreduce_one_tile_guard`` -- a ladder whose ``one_tile`` rung
  could get more tiles than its grid is rejected at construction.
* ``test_quick_allreduce_edge_inputs`` -- payloads that land on the group
  scale's edge cases, sums above E4M3's old ceiling of 480 on every rank, and
  degenerate groups that must stay finite, and ``-Inf``/``+Inf``/NaN inputs,
  which a Lamport build must return from rather than spin on (completion only).
  ``BOUNDARY_FILL`` rows hold the Lamport sentinel's collision inputs in bands
  of rows (``+Inf``, ``-Inf``, the all-ones NaN, zeros, a constant at each
  end of the code range, and 0.99 with one -1.0 per group, which leaves the
  other half of the group with INT4's top code in every nibble) next to
  ordinary ones: the call must return, every
  rank must hold the same bits, and the finite rows must still be accurate.
* ``test_quick_allreduce_divisor`` -- the mesh's shared divisor at TP8: an
  outlier fill must reach the SQNR floor at divisor 1 (the E5M2 scale does not
  clip it) and lose at most ``DIVISOR_MAX_LOSS_DB`` at divisor 8, and a
  small-magnitude fill must keep full SQNR at the default.
* ``test_quick_allreduce_transport`` -- the ``fp16`` wire format, a lossless
  passthrough, on an exactly representable input: the result must be
  bit-identical to the fp32 reference, which separates a chunk-addressing or
  flag-protocol bug from a codec one. Run through each production schedule's
  ladder on the shipping payloads, so it covers the geometry that ships.
* ``test_quick_allreduce_hier_local`` -- where the GPUs split into two groups
  and production runs the hierarchical schedule: each schedule of its local
  all-gather, on the fp16 wire, on the default codecs, and back to back.
* ``test_quick_allreduce_hier_forced`` -- elsewhere (xGMI), a minimal
  hierarchical sweep, the split forced through
  ``AITER_FLY_AR_GROUPS`` in every rank (``FORCED_HIER_CASES``) on the ladder
  of ``HIER_TEST_LADDER_CELL``. Each row also checks that the engine was built
  on the forced groups.
* ``test_quick_allreduce_lamport_finegrained`` -- the mesh on the Lamport
  handshake and a fine-grained inbox at the world sizes where that ships
  (gfx950/PCIe TP4 and TP8), on any host: the fp16 wire on a pinned
  geometry, and the PCIe ladder itself (its knobs and blocks) back to back
  and on the boundary fill.

``--full`` adds what production never selects: the legacy fixed shipping
shapes; ``test_quick_allreduce`` again, as a second table, with ``block``
overridden on every rung of the shipping ladder (``KNOB_CASES``), including
the narrow blocks where a VMEM store-data hazard once showed up; the fp16
transport over a matrix of pinned ``super_tile``/``block``; and
``test_quick_allreduce_pinned_codec`` -- the ring with its wire formats
pinned per lap: all-INT4 at TP8, and one lap lossless to isolate the other;
and the mesh on its opt-in INT5 and INT6 wire formats at TP4 and TP8.

Every row also checks that all ranks wrote bit-identical output: each rank
decodes every chunk from the same packets, its own included -- its own from the
packet it sent, since it never round-trips through its own inbox. The ring's
owner decodes its chunk from the packet that it quantizes for the all-gather,
as the mesh does, so the ring holds to the same check.

``test_quick_allreduce_run_ahead`` makes ``RUN_AHEAD_ITERS`` back-to-back calls
on the shipping engine, each on a new input and into its own output, with
no barrier between them and rank 0 deliberately late. The sweeps above wait for
all ranks after every call, so they never reuse a colour or an inbox slot while a
peer is still reading it. A stale or overwritten slot is the wrong answer for a
new input, and the SQNR and cross-rank identity checks see it.

**bench** times each FlyDSL schedule (``mesh``, ``ring``) against the one
stock kernel of the INT4 regime: ``hip``, aiter's HIP quick all-reduce
(``QuickAllReduce`` with ``AITER_QUICK_REDUCE_QUANTIZATION=INT4``), on the
same payloads. The comparison is ``hip us / <schedule> us``, so above 1.0 the
FlyDSL schedule is faster; ``flydsl vs hip`` is the schedule the policy routes
the payload to (``route``), where that is a quantized one. The HIP kernel runs
below its production floor (``QuickAllReduce._QR_MIN_SIZE``) too: that floor
is a speed policy, and the comparison is between kernels. ``hip prod`` says
whether production would run it on the payload.

``--operation ar_rmsnorm`` runs the fused epilogue instead
(``FlyQuickAllReduceRMSNorm``: all-reduce + residual add + RMSNorm), and verify
runs both unless one is named. Its ``test_quick_allreduce_rmsnorm_*`` sweeps
end in one table each. ``test_quick_allreduce_rmsnorm_shipped`` runs every
shipped instance on the shipping engine: the shapes come from the ladder file
and the payload regime from the fused dispatch policy (the schedule's window).
A retuned ladder is covered without editing the test. Each shape is graded on
SQNR against an fp32 oracle. The transport is guarded by the
bit-exactness of ``residual_out`` on the lossless wire (native, padded-width
and pinned-super-tile geometries), a run-ahead and graph-replay check, and
``test_quick_allreduce_host_checks``. ``--full`` adds padded widths on the INT4
wire (SQNR),
``test_quick_allreduce_rmsnorm_low_latency``, the mesh with the low-latency
build pinned on every rung, and ``test_quick_allreduce_rmsnorm_wide_rows``, the
default mesh build at the same 256-thread block where its row spans several
ranks' reduce-scatter chunks (a geometry only the mesh has).

With ``--operation ar_rmsnorm``, bench times each fused schedule
(``FlyQuickAllReduceRMSNorm`` as production builds it) against two sets of
stock fused paths. ``FUSED_STOCK`` is quantized: ``hip_fused``, the HIP quick
all-reduce's own fused kernel, where its row constraint allows, and
``hip+norm``, the HIP quick all-reduce followed by ``rmsnorm2d_fwd_with_add``.
``EXACT_STOCK`` is exact: ``CustomAllreduce``'s fused kernel at one and two
stages where it accepts the payload, and ``cdr+norm`` and ``rccl+norm``.
``route`` is the family the fused policy picks with
``AITER_QUICK_REDUCE_QUANTIZATION=INT4``, and ``flydsl`` that family's kernel --
the one-shot (``OneShotAllReduceRMSNorm``, timed only on those rows) at decode
sizes. Each schedule is also timed unfused, as ``<schedule>+norm``
(``FlyQuickAllReduce`` then ``rmsnorm2d_fwd_with_add``), and ``--mxfp4`` adds
its MXFP4-quantizing kernel against the unfused path followed by
``per_1x32_f4_quant_hip`` (gfx950). Each row compares ``flydsl`` with the
fastest quantized and the fastest exact stock path that clear their accuracy
floors, and a geomean table sums that up per TP and route. Its default shapes
are ``FUSED_BENCH_SHAPES``.

``flydsl_allreduce_bench.py`` describes how the comparison is kept unbiased.
The default payloads are the verify sweep's shipping payloads of both
schedules; ``-s`` or ``--shape-csv`` replace them, ``-a`` picks the schedules,
and ``--grid-cap`` and ``--block`` pin their geometry. ``--candidates`` adds
the pinned configurations of a candidate file
(``flydsl_allreduce_bench.load_candidates``) as more columns of the same
spawn, and ``--candidate-set`` selects its rows. ``--list-candidates`` prints
every configuration the ``-a`` schedules can pin as such a file.
``--baselines reference`` times, of the stock paths, only the HIP quick
all-reduce at INT4 the schedules replace: ``hip`` (``REFERENCE``, the plain
bench's only stock kernel anyway), or for ``ar_rmsnorm`` ``hip_fused``
(``FUSED_REFERENCE``), with no unfused paths. ``--report``, ``--csv`` and
``-o`` save the tables.

Every rank is a ``multiprocessing`` spawn worker that builds its own engine.
All rows that share an engine configuration ride one spawn. The oracle is an
untimed fp32 NCCL all-reduce of the same per-rank inputs. INT4/INT6 are lossy,
so those rows gate on SQNR, a calibrated mismatch ratio and a per-tile SQNR
floor.

The kernels see a flat payload, so the derived shapes use one width, 4096,
whose rows land exactly on every policy and ladder boundary.
FlyQuickAllReduce runs on gfx942/gfx950 at TP in {2, 4, 8}; ``main()`` fails on
an unsupported arch, and on a world size that is named with ``--tp`` but has
fewer GPUs than ranks. ``--full`` skips the world sizes that do not fit, and
fails if none does.

Arguments
---------
The default run (what CI runs: no arguments) takes ONE world size, the largest
of {2, 4, 8} that fits (8 on an 8-GPU gfx9 machine), and bf16, the only dtype,
in one process group: the shipping and fused shipped rows described under
**verify**, at that world size. Rows pinned to another world size (e.g. the TP8
divisor rows) run only when that world size does. ``--full`` runs every world
size in {2, 4, 8} that fits on the visible GPUs, and every sweep, with the
extra sweeps above; a sweep that needs only an engine runs on shared rank
workers (``_SHARED_TARGETS``). ``--tp`` names world sizes instead.

    python3 test_flydsl_quick_allreduce.py              # TP8, bf16
    python3 test_flydsl_quick_allreduce.py --full       # TP 2, 4, 8
    python3 test_flydsl_quick_allreduce.py --tp 4 -a mesh --operation ar
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import itertools
import json
import math
import multiprocessing
import os
import re
import sys
from multiprocessing import Pool, freeze_support, get_context, set_start_method

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
# The repo root for ``aiter``, this directory for ``flydsl_allreduce_bench``.
# The ranks are spawned, so they re-import this file and need the same paths.
for _path in (_REPO_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import flydsl_allreduce_bench as fab
import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.jit.utils.chip_info import get_gfx
from aiter.test_common import (
    add_multigpu_args,
    benchmark,
    checkAllclose,
    resolve_multigpu_args,
)

set_start_method("spawn", force=True)

from aiter.ops.flydsl import allreduce_policy as fly_policy
from aiter.ops.flydsl.allreduce_policy import (
    MAX_PAYLOAD_BYTES,
    SUPPORTED_ARCHS,
    SUPPORTED_BLOCKS,
    SUPPORTED_WORLDS,
    MeshKnobs,
    TwoShotRung,
    hier_st_ladder,
    mesh_st_ladder,
    ring_st_ladder,
)
from aiter.ops.flydsl.comm_collectives_host_shared import clamp_grid_cap
from aiter.ops.flydsl.kernels.comm.quick_allreduce_mesh import DEFAULT_DIVISOR
from aiter.ops.flydsl.kernels.comm.transport import (
    ATOMS,
    has_release_fence,
)
from aiter.ops.flydsl.quick_allreduce import (
    _engine_sort_key,
    batches_publishes,
    resolve_inbox_flags,
)

ARCH = get_gfx()
ALGORITHMS = ("mesh", "ring", "hier")
# The schedules that have a fused all-reduce + RMSNorm build.
FUSED_ALGORITHMS = ("mesh", "ring")

# One SQNR floor for both schedules, in their shipping configuration.
#
# The ring's reduce-scatter lap requantizes N-1 times where the mesh requantizes
# once, and the partial sum it requantizes grows with the contributions folded
# in, so on an all-INT4 wire the ring's SQNR degrades with N: 17.9 dB at TP4
# and 15.3 at TP8 with the E5M2 group scale (gfx950). Defaulting the
# ring's reduce-scatter lap to INT6 from TP4 (RS_INT6_MIN_WORLD) lifts it to
# ~21 dB, so anything below 18.0 is a regression, not a known cost of the
# schedule.
SQNR_MIN_DB = 18.0
HIER_SQNR_MIN_DB = SQNR_MIN_DB

# INT4 at TP8 on the ring is still a supported configuration -- pinning both
# laps reaches it -- and is held to what it actually delivers, not to the
# shipping floor.
SQNR_MIN_DB_TP8_INT4_RING = 15.0

# A tile the kernel never wrote scores ~0 dB; codec noise stays above 8.
# Per-tile rather than whole-payload, so one unwritten tile cannot be averaged
# away by the rest of a large message. The tile is the engine's own, which
# ``block`` sets.
TILE_SQNR_MIN_DB = 8.0

# Calibrated to the INT4 group-16 codec vs fp32 all-reduce, not bit identity.
CLOSE_RTOL = 1e-1
CLOSE_ATOL = 1e-1
CLOSE_ERR_RATIO = 0.5

# Each replay advances the per-block colour and alternates the inbox parity
# slot, so a graph that froze either would pass the first replay and fail a
# later one. Four covers both parities twice.
GRAPH_REPLAYS = 4

# Calls captured in each timed CUDA graph.
GRAPH_INNER = fab.GRAPH_INNER

# bench: the regime of the HIP quick all-reduce, and its accuracy floor. It
# measures ~18.3 dB; the floor leaves ~4 dB of headroom.
HIP_QR_REGIME = "INT4"
HIP_SQNR_FLOOR_DB = 14.0
REFERENCE = ("hip",)
# bench, ar_rmsnorm: the stock quantized fused paths. ``hip_fused`` is the HIP
# quick all-reduce's own fused kernel (``qr_all_reduce_rmsnorm``), which takes
# rows that divide its 32 KiB tile; ``hip+norm`` is the HIP quick all-reduce,
# then ``rmsnorm2d_fwd_with_add``.
FUSED_STOCK = ("hip_fused", "hip+norm")
FUSED_REFERENCE = ("hip_fused",)
# bench, ar_rmsnorm: the exact stock fused paths -- ``CustomAllreduce``'s fused
# kernel and ``<cdr|rccl>+norm`` -- and their accuracy floor. Shared with the
# one-shot's bench, which owns the decode sizes they are fastest at.
EXACT_STOCK = fab.EXACT_FUSED_STOCK
EXACT_SQNR_FLOOR_DB = fab.EXACT_FUSED_SQNR_FLOOR_DB
# bench, ar_rmsnorm: default shapes, decode to prefill at three model widths,
# out to the 64-128 MiB prefill payloads of the published comparison (4681 x
# 7168 is its 64 MiB row at that width).
FUSED_BENCH_SHAPES = [
    (m, h) for h in (4096, 7168, 8192) for m in (16, 64, 256, 1024, 4096, 8192)
] + [(4681, 7168)]

# Shipping payloads are derived from the dispatch policy (``_ship_payloads``)
# and laid out at this width. A row is 8 KiB and every policy and ladder
# boundary is a multiple of that, so rounding a payload up to whole rows never
# carries it across one.
HIDDEN = 4096
_ROW_BYTES = HIDDEN * 2

# Back-to-back calls of ``test_quick_allreduce_run_ahead``, and the shape of each
# (a 4 MiB payload). ``_run_ahead_shape`` moves it into the schedule's dispatch
# window when it is outside it.
RUN_AHEAD_ITERS = 48
RUN_AHEAD_SHAPE = (512, HIDDEN)

# Where an unbounded dispatch window is cut for its production-scale row.
TOP_PAYLOAD_BYTES = 64 << 20

# Under one tile at every block, so a single block owns the whole payload.
SUB_TILE_SHAPE = (8, 1024)

# The fixed shapes the shipping sweep used before it was derived from the
# policy. ``--full`` only: they time the schedules outside the windows
# production routes to them.
LEGACY_SHAPES_PER_WORLD_SIZE = {
    8: [(8, 1024), (512, 5120), (9216, 4096), (32768, 5120)],
    4: [(512, 5120), (9216, 4096)],
    2: [(512, 5120), (9216, 4096)],
}

# The divisor cases: ``outlier`` at this divisor against ``outlier`` at 1. With
# the E5M2 group scale divisor 1 no longer clips, so the opt-in divisor has
# nothing to recover and may cost at most this much.
OUTLIER_DIVISOR = 8.0
DIVISOR_MAX_LOSS_DB = 1.0

# The fused two-shot routes a platform ships, ``(arch, link, tp)`` -> algorithms
# with a fused window. Spelled out, not read from the policy, so a regression
# that empties a window fails ``test_quick_allreduce_rmsnorm_shipped`` instead
# of leaving its walk empty and the row skipped.
FUSED_SHIPPED_ROUTES = {
    ("gfx942", "xgmi", 2): ("mesh",),
    ("gfx942", "xgmi", 4): ("mesh",),
    ("gfx942", "xgmi", 8): ("mesh",),
    ("gfx950", "xgmi", 2): ("ring",),
    ("gfx950", "xgmi", 4): ("mesh",),
    ("gfx950", "xgmi", 8): ("mesh",),
    ("gfx950", "pcie", 2): ("ring",),
    ("gfx950", "pcie", 4): ("mesh", "ring"),
    ("gfx950", "pcie", 8): ("mesh",),
}

# The fill that holds the Lamport sentinel's collision inputs; see ``_make_inp``.
BOUNDARY_FILL = "sentinel_boundary"

# (tp, algorithm, tokens, hidden, fill).
EDGE_CASES = (
    (2, "mesh", 16, 1024, "pos_underflow"),
    (2, "mesh", 16, 1024, "neg_underflow"),
    (2, "mesh", 16, 1024, "overflow_512"),
    (2, "mesh", 16, 1024, "large_every_rank"),
    (8, "ring", 512, 5120, "large_every_rank"),
    (2, "mesh", 16, 1024, "zeros"),
    (2, "mesh", 512, 5120, "degenerate"),
    (8, "ring", 512, 5120, "degenerate"),
    (8, "hier", 512, 5120, "large_every_rank"),
    (8, "hier", 512, 5120, "degenerate"),
    (2, "mesh", 16, 1024, "neg_inf"),
    (2, "mesh", 16, 1024, "inf_mix"),
    (8, "mesh", 512, 5120, "neg_inf"),
    (8, "ring", 512, 5120, "neg_inf"),
    (8, "ring", 512, 5120, "inf_mix"),
    (8, "hier", 512, 5120, "neg_inf"),
    # 333 rows of 7168: a partial last tile at every block.
    (2, "mesh", 333, 7168, BOUNDARY_FILL),
    (4, "mesh", 333, 7168, BOUNDARY_FILL),
    (8, "mesh", 333, 7168, BOUNDARY_FILL),
    (8, "hier", 333, 7168, BOUNDARY_FILL),
)

# (tp, algorithm, tokens, hidden, rs_codec, ag_codec). ``--full`` only:
# production leaves both laps at the per-world default.
PINNED_CODEC_CASES = (
    (8, "ring", 512, 5120, "int4", "int4"),
    # The ring's shipping default at TP8 (RS_INT6_MIN_WORLD), pinned as well.
    (8, "ring", 512, 5120, "int6", "int4"),
    (8, "ring", 512, 5120, "fp16", "int4"),
    (8, "ring", 512, 5120, "int4", "fp16"),
    # The mesh's opt-in wire formats, on a decode payload and on a
    # TOP_PAYLOAD_BYTES payload, which runs on the mesh ladder's top rung.
    *(
        (tp, "mesh", tokens, hidden, codec, codec)
        for tp in (4, 8)
        for codec in ("int5", "int6")
        for tokens, hidden in ((512, 5120), (TOP_PAYLOAD_BYTES // _ROW_BYTES, HIDDEN))
    ),
)

# The mesh's pinned INT5/INT6 floors, so a wider codec that decodes at INT4
# quality fails.
MESH_PINNED_SQNR_MIN_DB = {"int5": 23.0, "int6": 29.0}

# (tp, algorithm, tokens, hidden, super_tile, block) on the lossless
# fp16 wire, with the geometry pinned. ``--full`` only, beside the fp16 wire
# through each schedule's own ladder on the payloads that reach every kernel
# production selects (a default run: ``TRANSPORT_SMOKE``'s).
TRANSPORT_CASES = (
    (8, "ring", 8, 1024, 1, 256),
    (8, "ring", 512, 5120, 1, 256),
    (8, "ring", 4096, 4096, 8, 256),
    (4, "ring", 512, 5120, 1, 256),
    (4, "ring", 4096, 4096, 8, 256),
    (2, "ring", 512, 5120, 1, 256),
    (8, "mesh", 512, 5120, 1, 256),
    (8, "mesh", 4096, 4096, 8, 256),
    (8, "mesh", 512, 5120, 1, 128),
    (8, "mesh", 4096, 4096, 8, 64),
    (8, "ring", 512, 5120, 8, 128),
    (4, "mesh", 512, 5120, 1, 64),
    (4, "mesh", 4096, 4096, 8, 64),
    (4, "mesh", 512, 5120, 1, 128),
    (4, "mesh", 4096, 4096, 8, 128),
    (4, "mesh", 512, 5120, 1, 256),
    (4, "mesh", 4096, 4096, 8, 256),
    (4, "mesh", 512, 5120, 1, 512),
    (4, "mesh", 4096, 4096, 8, 512),
    (4, "ring", 512, 5120, 1, 64),
    (4, "ring", 4096, 4096, 8, 128),
    (4, "ring", 4096, 4096, 8, 512),
    (2, "mesh", 512, 5120, 1, 64),
    (2, "mesh", 4096, 4096, 8, 128),
    (2, "mesh", 512, 5120, 1, 512),
    (2, "mesh", 4096, 4096, 8, 256),
    (2, "ring", 4096, 4096, 8, 64),
    (2, "ring", 512, 5120, 1, 512),
    # Sub-tile and single-tile payloads, where one block owns the lot.
    (4, "mesh", 8, 1024, 1, 64),
    (2, "mesh", 8, 1024, 8, 512),
)
TRANSPORT_GRID_CAP = 64
# The default run's share of the fp16-wire sweep through each schedule's own
# ladder: the TP8 mesh, the Lamport handshake on the inbox the host ships
# (uncached on xGMI, where the re-arm follows the poll). ``--full`` takes
# every production schedule.
TRANSPORT_SMOKE = ((8, "mesh"),)

# The hierarchical schedule's local all-gather, ``local_ag``, pinned on every
# rung (the local reduce-scatter is a mesh). Whatever the ladder picks, each
# schedule runs where the GPUs
# split into two groups: on the fp16 wire through each geometry of
# ``HIER_LOCAL_TRANSPORT``, on its default codecs at ``HIER_LOCAL_SHAPES``
# through the shipping ladder, and back to back under rank skew.
HIER_LOCAL_AGS = ("mesh", "ring")
# (tokens, hidden, super_tile, block): under one tile, a partial tile at ST 1,
# a partial super-tile group at ST 8, and several groups per block at ST 32.
HIER_LOCAL_TRANSPORT = (
    (8, 1024, 1, 256),
    (333, 7168, 1, 256),
    (1031, 7168, 8, 512),
    (4097, 7168, 32, 512),
)
HIER_LOCAL_SHAPES = ((64, 7168), (1024, 7168), (8192, 7168))

# The hierarchical schedule where the GPUs do not split (xGMI), a minimal
# sweep with the split forced through ``AITER_FLY_AR_GROUPS``:
# ``(tp, split, check, local, super_tile, block, tokens, hidden,
# inbox_memory)``. *split* is ``"halves"`` (``0..G-1`` and ``G..2G-1``, or the
# exported value when it holds ``tp`` ranks) or ``"interleaved"`` (even and odd
# ranks). The exact rows pin the fp16 wire and a geometry; ``local`` is the
# pinned ``local_ag``. The ``normal`` and ``run_ahead`` rows run
# ``HIER_TEST_LADDER_CELL``'s ladder at its default codecs: 14 MiB and 28 MiB
# on its first rung (mesh reduce-scatter, ring all-gather, ST=16). One runs
# back to back on a fine-grained inbox, the late re-arm's reason. The ``graph`` row
# is a ``normal`` one replayed in a CUDA graph, as production serves it. The
# ``boundary`` rows run ``BOUNDARY_FILL`` on the ladder, on both inbox types,
# and on the fp16 wire.
FORCED_HIER_CASES = (
    (8, "halves", "exact", "mesh", 8, 512, 1031, 7168, None),
    (8, "halves", "exact", "ring", 8, 512, 1031, 7168, None),
    (8, "halves", "normal", None, None, None, 1024, 7168, None),
    (8, "halves", "normal", None, None, None, 2048, 7168, None),
    (8, "halves", "graph", None, None, None, 1024, 7168, None),
    (8, "halves", "run_ahead", None, None, None, *RUN_AHEAD_SHAPE, None),
    (8, "interleaved", "exact", "ring", 1, 256, 333, 7168, None),
    (4, "halves", "exact", "mesh", 8, 512, 1031, 7168, None),
    (8, "halves", "run_ahead", None, None, None, *RUN_AHEAD_SHAPE, "finegrained"),
    (8, "halves", "boundary", None, None, None, 333, 7168, None),
    (8, "halves", "boundary", None, None, None, 333, 7168, "finegrained"),
    (8, "halves", "boundary", "ring", 8, 512, 333, 7168, None),
    (4, "halves", "boundary", "mesh", 8, 512, 333, 7168, None),
)

# The mesh on the Lamport handshake and a fine-grained inbox, where it re-arms
# a round late (``lamport_defers_rearm``). That combination ships on PCIe at
# TP4 and TP8 (``default_inbox_memory``), and these rows run it on any host:
# ``(tp, check, super_tile, block, tokens, hidden)``. With a geometry, the row
# pins it on the fp16 wire at the default knobs; 1031 rows leave every block
# several super-tile groups and a partial last one, so the inbox buffers
# rotate more than once per call. Without one, the row runs the gfx950/PCIe
# ladder as shipped, its knobs and blocks included. ``exact`` is bit-identical
# to the fp32 reference, ``run_ahead`` runs back to back under rank skew, and
# ``boundary`` is ``BOUNDARY_FILL``. The ring ships Lamport only at TP2, on
# an uncached inbox, so it has no row here.
LAMPORT_FINEGRAINED_LINK = "pcie"
LAMPORT_FINEGRAINED_CASES = tuple(
    (tp, *case)
    for tp in (4, 8)
    for case in (
        ("exact", 4, 256, 1031, 7168),
        ("boundary", 4, 256, 333, 7168),
        ("run_ahead", None, None, *RUN_AHEAD_SHAPE),
        ("boundary", None, None, 333, 7168),
    )
)

# The default run's share of the two sweeps above, on the one process group of
# ``_ci_rank``: the TP8 halves split forced with the default codecs (``normal``
# on the uncached inbox, ``boundary`` and ``run_ahead`` on the fine-grained one
# a split PCIe host ships), and the TP8 fine-grained Lamport mesh pinned
# on the fp16 wire (``exact``, ``boundary``) and on the PCIe ladder
# (``run_ahead``). The rest runs with ``--full``.
FORCED_HIER_SMOKE_CASES = tuple(
    c
    for c in FORCED_HIER_CASES
    if c[0] == 8
    and c[1] == "halves"
    and c[2] in ("normal", "boundary", "run_ahead")
    and c[3] is None
    and c[8] == (None if c[2] == "normal" else "finegrained")
    and c[6:8] != (2048, 7168)
)
LAMPORT_FINEGRAINED_SMOKE_CASES = tuple(
    c
    for c in LAMPORT_FINEGRAINED_CASES
    if c[0] == 8
    and (c[1], c[2]) in (("exact", 4), ("boundary", 4), ("run_ahead", None))
)

# (tp, algorithm, tokens, hidden, block): the shipping INT4 ladder with
# ``block`` overridden on every rung. ``--full`` only: no production rung
# uses most of these widths.
#
# The TP4 mesh rows at blocks 64 and 128 are where the VMEM store-data hazard in
# ``_store_v4i32_peer`` was caught, back when the mesh still had a variant that
# round-tripped through its own inbox: INT4's peer-major fanout at those widths
# is where the register allocator recycles the store's data VGPRs. The fp16
# transport rows at the same geometry never did.
KNOB_CASES = (
    (4, "mesh", 512, 5120, 64),
    (4, "mesh", 512, 5120, 128),
    (8, "mesh", 512, 5120, 128),
    (8, "ring", 512, 5120, 128),
    (4, "mesh", 9216, 4096, 128),
    (4, "mesh", 9216, 4096, 512),
    (4, "ring", 9216, 4096, 64),
    (2, "mesh", 512, 5120, 128),
    (2, "mesh", 9216, 4096, 512),
    (2, "ring", 9216, 4096, 128),
)

# The low-latency knobs, singly and together. They need their own geometry:
# ``atoms=4`` tiles like the default at twice the block (so the default build
# runs at half the block), and a ``one_tile`` rung must hold each payload it
# runs in one launch's grid, so its ladder ends in a rung without it
# (``_ll_ladders``). ``atoms=4`` splits a tile over at most 4 ranks.
LL_KNOB_COVERAGE = (
    "atoms=4",
    "one_tile=1",
    "one_tile=1;stagger=8;rs_stream=1",
    "atoms=4;one_tile=1",
    "atoms=4;one_tile=1;stagger=8",
    "atoms=4;one_tile=1;rs_stream=1",
    "stripe=full;fanout=peer;lds_bufs=2;one_tile=1;rs_stream=1",
    "stripe=full;fanout=peer;lds_bufs=2;atoms=4;one_tile=1;stagger=24;rs_stream=1",
)
LL_HIDDEN = 5120
# Per block of the low-latency rung: where the rung ends, and payloads below
# that in tokens of LL_HIDDEN (near the top, a partial last tile, one token).
LL_RUNGS = {
    256: (2 * 1024 * 1024, ((160, LL_HIDDEN), (77, LL_HIDDEN), (1, LL_HIDDEN))),
    512: (8 * 1024 * 1024, ((640, LL_HIDDEN), (301, LL_HIDDEN), (1, LL_HIDDEN))),
}
LL_GRID_CAP = 1024
LL_ITERS = 6

# Seconds to wait for each rank of a spawn. The kernels spin on flags written
# by peers, so a protocol bug or a dead rank hangs the rest.
SPAWN_TIMEOUT_S = 600

# ``--operation``: the plain all-reduce, or all-reduce + residual add + RMSNorm.
OPERATIONS = ("ar", "ar_rmsnorm")

_FILLS = (
    "normal",
    "outlier",
    "small",
    "degenerate",
    "exact",
    "pos_underflow",
    "neg_underflow",
    "overflow_512",
    "large_every_rank",
    "zeros",
    "neg_inf",
    "inf_mix",
    BOUNDARY_FILL,
)

# ``BOUNDARY_FILL``'s bands of rows, in a cycle: what each row holds on every
# rank. A row is a whole number of 16-value scale groups, so a group is all of
# one kind.
BOUNDARY_BANDS = (
    "pos_inf",
    "neg_inf",
    "nan",
    "zeros",
    "pos",
    "neg",
    "nibble_lo",
    "nibble_hi",
    "normal",
    "normal",
)
BOUNDARY_VALUE = 0.5
# The ``nibble_*`` bands: every value but one per 16-value group is
# ``NIBBLE_VALUE``, and that one is ``NIBBLE_EXTREME``, the group's bottom, in
# the first (``nibble_lo``) or the second (``nibble_hi``) half of the group. The
# half without it quantizes to the top code in all eight nibbles, which is the
# one INT4 packet word that equals the sentinel.
NIBBLE_VALUE = 0.99
NIBBLE_EXTREME = -1.0
NIBBLE_GROUP = 16

# Fills with Inf or NaN. Only completion is asserted: a Lamport build must not
# spin on a scale dword that four -Inf pairs make equal to the sentinel.
NON_FINITE_FILLS = ("neg_inf", "inf_mix")


def _make_inp(
    tokens: int, hidden: int, fill: str, *, rank: int, device: torch.device
) -> torch.Tensor:
    """One rank's contribution, for whichever edge case *fill* names."""
    shape = (tokens, hidden)
    gen = torch.Generator().manual_seed(1234 + rank)
    if fill in ("normal", "outlier", "small"):
        std = {"normal": 0.1, "outlier": 100.0, "small": 0.005}[fill]
        src = torch.randn(shape, generator=gen, dtype=torch.float32) * std
    elif fill == "degenerate":
        # Half the rows exactly zero, half far below the scale's magnitude
        # floor (2^-12 for INT4, 2^-10 for INT6). Both drive the group extremum to (or under) zero, which is
        # where the encode reciprocal blows up.
        src = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.1
        src[0::2] = 0.0
        src[1::2] *= 1e-8
    elif fill == "exact":
        # Grid of 1/16, magnitude < 0.5: exact in both bf16 and fp16, and every
        # partial sum over up to 8 ranks stays exact in both too (integer
        # multiple of 1/16, magnitude <= 4 -- 7 significant bits). Paired with
        # the fp16 wire this makes the whole reduce lossless, so the result is
        # bit-identical to the fp32 reference regardless of accumulation order.
        # For the same reason, it cannot tell one accumulation order from another.
        src = torch.randint(-8, 8, shape, generator=gen).float() * (2.0**-4)
    elif fill in (
        "pos_underflow",
        "neg_underflow",
        "overflow_512",
        "large_every_rank",
        "zeros",
    ):
        val = {
            "pos_underflow": 2.0**-8,
            "neg_underflow": -(2.0**-8),
            # Above E4M3's old largest scale (480) on rank 0 only, so only
            # the first pack sees it.
            "overflow_512": 512.0 if rank == 0 else 0.0,
            # Every partial and the reduced sum above 480: the E4M3 scale
            # clipped both packs here (SQNR about 1 dB), and on the ring every
            # requantized hop. MiniMax-M3 all-reduce outputs reach 6400-16800.
            "large_every_rank": 2048.0,
            "zeros": 0.0,
        }[fill]
        return torch.full(shape, val, device=device, dtype=torch.bfloat16)
    elif fill == "neg_inf":
        # Every pair extremum is -Inf, so every scale byte is the overflow byte
        # and every scale dword four of them.
        return torch.full(shape, float("-inf"), device=device, dtype=torch.bfloat16)
    elif fill == "inf_mix":
        # -Inf, +Inf, NaN and a finite value in turn: every 16-value pair holds
        # a -Inf, and the +Inf and NaN take the other overflow paths.
        src = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.1
        flat = src.view(-1)
        flat[0::4] = float("-inf")
        flat[1::4] = float("inf")
        flat[2::4] = float("nan")
    elif fill == BOUNDARY_FILL:
        # The inputs a packet word can meet the Lamport sentinel (all ones)
        # on, a band of rows each (``BOUNDARY_BANDS``): both infinities, whose
        # scale byte is the overflow byte; the NaN whose bf16 bits are all
        # ones, which the fp16 wire would pass through as the sentinel itself;
        # zero groups; constant groups, where every value is its group's
        # extremum, so every code of a packet word is the top or the bottom
        # one; and groups with one bottom value, whose other half is all top
        # codes (the INT4 nibble word). Ordinary rows sit next to them and must
        # come out as usual.
        src = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.1
        out = src.to(torch.bfloat16)
        fills = {
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "zeros": 0.0,
            "pos": BOUNDARY_VALUE,
            "neg": -BOUNDARY_VALUE,
        }
        for band, kind in enumerate(BOUNDARY_BANDS):
            rows = slice(band, None, len(BOUNDARY_BANDS))
            if kind == "nan":
                out.view(torch.int16)[rows] = -1  # 0xFFFF
            elif kind.startswith("nibble"):
                groups = out[rows].view(-1, hidden // NIBBLE_GROUP, NIBBLE_GROUP)
                groups[:] = NIBBLE_VALUE
                groups[:, :, 0 if kind == "nibble_lo" else NIBBLE_GROUP // 2] = (
                    NIBBLE_EXTREME
                )
            elif kind != "normal":
                out[rows] = fills[kind]
        return out.to(device)
    else:
        raise ValueError(f"unknown fill {fill!r}; expected one of {_FILLS}")
    return src.to(device=device, dtype=torch.bfloat16)


def _tile_bytes(block: int) -> int:
    return block * ATOMS * 16


def _num_tiles(nbytes: int, block: int) -> int:
    tile = _tile_bytes(block)
    return max(1, (nbytes + tile - 1) // tile)


# The hierarchical ladder of a platform with none in production -- every
# xGMI host, whose GPUs do not split into groups -- for the sweep that forces
# a split with ``AITER_FLY_AR_GROUPS`` (``FORCED_HIER_CASES``): the shipped
# gfx950 PCIe TP8 rungs.
HIER_TEST_LADDER_CELL = ("gfx950", "pcie", 8)


def _ladder(algorithm: str, world_size: int, link: str) -> tuple:
    if algorithm == "mesh":
        return mesh_st_ladder(world_size=world_size, link=link)
    if algorithm == "hier":
        if not _has_hier_ladder(world_size, link):
            return fly_policy.HIER_ST_LADDER[HIER_TEST_LADDER_CELL]
        return hier_st_ladder(world_size=world_size, link=link)
    return ring_st_ladder(world_size=world_size, link=link)


def _has_hier_ladder(world_size: int, link: str) -> bool:
    """Whether production has a hierarchical ladder for this host."""
    return (ARCH, link, int(world_size)) in fly_policy.HIER_ST_LADDER


def _host_groups(world_size: int):
    """The two socket groups the first *world_size* GPUs split into, as
    production dispatch would find them (``AITER_FLY_AR_GROUPS`` first), or
    None when they do not split into two. As in ``probe_peer_topology``, an
    ``AITER_FLY_AR_GROUPS`` that does not hold *world_size* ranks is ignored."""
    from aiter.ops.flydsl import comm_collectives_host_shared as H

    groups = _env_groups(world_size)
    if groups is None:
        nodes = [H.kfd_node_of_device(i) for i in range(int(world_size))]
        weights = None if None in nodes else H.kfd_link_weights(nodes)
        groups = None if weights is None else H.socket_groups(weights)
    return groups if groups is not None and len(groups) == 2 else None


def _env_groups(world_size: int):
    """``AITER_FLY_AR_GROUPS`` parsed for *world_size* ranks, or None when it
    is unset or holds another number of ranks."""
    from aiter.ops.flydsl import comm_collectives_host_shared as H

    text = os.environ.get(H.GROUPS_ENV, "").strip()
    if not text:
        return None
    try:
        return H.parse_groups_env(text, world_size)
    except ValueError:
        return None


def _policy(world_size: int, link: str):
    """The plain policy production dispatch runs on this host: the table row
    with its overrides, and the hierarchical window on when the GPUs split."""
    policy = fly_policy.resolve_family_policy(world_size=world_size, link=link)
    return policy.with_topology(hierarchical=_host_groups(world_size) is not None)


def _ships(world_size: int, algorithm: str, link: str, fused: bool = False) -> bool:
    """Whether production has a ladder for algorithm at world_size on this
    host, a fused one (any width) when *fused*. A schedule without one is never
    built, so nothing that runs the shipped ladder sweeps it. The pinned-ladder
    transport cases still run its kernel. The hierarchical schedule also needs
    the GPUs to split."""
    if algorithm == "hier" and _host_groups(world_size) is None:
        return False
    return fly_policy._has_ladder(
        fly_policy.AllReduceAlgorithm(algorithm),
        (ARCH, link, int(world_size)),
        fused=fused,
    )


def _expected_cfg(
    nbytes: int,
    *,
    ladder: tuple,
    batched: bool,
    grid_by_cfg: dict[tuple, int],
    block: int | None = None,
) -> tuple:
    """Mirror of ``FlyQuickAllReduce._pick_cfg``: the engine key,
    ``(super_tile, block)`` plus a hierarchical rung's local schedules, of the
    kernel an engine with no super-tile pinned runs *nbytes* on. *block* is the
    override the engine was built with, ``None`` for the rung's own.

    Two rules compose. The payload one: the schedule's ladder assigns a
    super-tile by size -- publishes per rank are ``num_tiles / ST * 2(N-1)``,
    so a bigger payload wants a bigger one. The interconnect one: when the
    engine *batched* publishes (a release fence, or the ring on PCIe) it takes
    the super-tile as soon as there is a whole one, while otherwise ST=1 is
    preferred until there are more tiles than blocks.

    *grid_by_cfg* must hold the engines' *clamped* grids, not the requested
    caps: the host reduces them to the measured resident workgroups per CU,
    and the clamped value is what the selection compares against.
    """
    key = ladder[0].engine_key
    for rung in ladder:
        if nbytes >= rung.min_bytes:
            key = rung.engine_key
    if block is not None:
        key = (key[0], block, *key[2:])
    want, b = key[0], key[1]
    if want == 1:
        return key
    tiles = _num_tiles(nbytes, b)
    if batched:
        return (want if tiles >= want else 1, *key[1:])
    return (want if tiles > grid_by_cfg[key] else 1, *key[1:])


def _expected_st(
    nbytes: int,
    *,
    algorithm: str,
    world_size: int,
    link: str,
    inbox_memory: str,
    grid_by_cfg: dict[tuple, int],
    block: int | None = None,
) -> int:
    """The super-tile ``_expected_cfg`` picks, on the host a rank reported.

    Whether publishes are batched is a property of the host, so it comes from
    the rank's reported ``inbox_memory`` and ``link`` rather than being assumed.
    """
    return _expected_cfg(
        nbytes,
        ladder=_ladder(algorithm, world_size, link),
        batched=batches_publishes(inbox_memory, algorithm, link),
        grid_by_cfg=grid_by_cfg,
        block=block,
    )[0]


def _rung_grids(world_size: int, ladder: tuple) -> dict[tuple, int]:
    """Each rung's clamped grid, computed as the engine computes it.

    The parent has no engine to ask: payloads are chosen before any spawn.
    """
    cu_count = int(torch.cuda.get_device_properties(0).multi_processor_count)
    grids = {}
    for rung in ladder:
        grids.setdefault(
            rung.engine_key,
            clamp_grid_cap(
                rung.grid_cap,
                arch=ARCH,
                world_size=world_size,
                super_tile=rung.super_tile,
                cu_count=cu_count,
                block=rung.block,
                handshake=rung.handshake,
            ),
        )
    return grids


def _kernel_payloads(
    world_size: int, algorithm: str, link: str, lo: int, hi: int
) -> dict[tuple, int]:
    """Smallest whole-row payload in ``lo..hi`` bytes (inclusive) that selects
    each kernel (engine key) the shipping engine can run there.

    Within one rung the choice is a fixed kernel, or the rung's super-tile
    once the tile count crosses a threshold and its ST=1 fallback below it, so
    the start of each rung's slice and that threshold between them reach
    everything.
    """
    ladder = _ladder(algorithm, world_size, link)
    inbox_memory = resolve_inbox_flags("auto", world_size)[1]
    batched = batches_publishes(inbox_memory, algorithm, link)
    grids = _rung_grids(world_size, ladder)
    ends = [rung.min_bytes - 1 for rung in ladder[1:]] + [hi]
    out: dict[tuple, int] = {}
    for rung, end in zip(ladder, ends):
        st, b = rung.super_tile, rung.block
        start, end = max(lo, rung.min_bytes), min(hi, end)
        probes = [start]
        if st > 1:
            # The first payload with a whole super-tile when batched, and with
            # more tiles than blocks when not.
            tiles = st - 1 if batched else grids[rung.engine_key]
            probes.append(tiles * _tile_bytes(b) + 1)
        for probe in probes:
            nbytes = -(-max(probe, start) // _ROW_BYTES) * _ROW_BYTES
            if nbytes <= end:
                cfg = _expected_cfg(
                    nbytes, ladder=ladder, batched=batched, grid_by_cfg=grids
                )
                out[cfg] = min(out.get(cfg, nbytes), nbytes)
    return out


def _ship_payloads(
    world_size: int, algorithm: str, link: str
) -> tuple[list[int], tuple[int, int] | None]:
    """Shipping-sweep payloads for one schedule, and the dispatch window they
    cover.

    A schedule the policy selects on this host gets the smallest payload
    reaching each kernel it can run in its window, plus the window's top (cut
    at ``TOP_PAYLOAD_BYTES``) for a production-scale timing row. The window
    comes back so the run can check that kernel list against the engine's own.
    """
    policy = _policy(world_size, link)
    window = policy.window(fly_policy.AllReduceAlgorithm(algorithm), quantized=True)
    if window is not None:
        lo, hi = window.inclusive_range()
        payloads = set(_kernel_payloads(world_size, algorithm, link, lo, hi).values())
        top = min(hi, TOP_PAYLOAD_BYTES) // _ROW_BYTES * _ROW_BYTES
        if top >= lo:
            payloads.add(top)
        return sorted(payloads), (lo, hi)
    # Every payload a quantized algorithm runs, from the smallest.
    quant = [
        w
        for alg in (
            fly_policy.AllReduceAlgorithm.TwoShotMesh,
            fly_policy.AllReduceAlgorithm.TwoShotRing,
            fly_policy.AllReduceAlgorithm.TwoShotHierarchical,
        )
        if (w := policy.window(alg, quantized=True)) is not None
    ]
    lo = min((w.min for w in quant), default=0)
    by_cfg = _kernel_payloads(world_size, algorithm, link, lo, MAX_PAYLOAD_BYTES)
    first = _ladder(algorithm, world_size, link)[0]
    return [by_cfg.get(first.engine_key, min(by_cfg.values()))], None


def _run_ahead_shape(window: tuple[int, int] | None) -> tuple[int, int]:
    """``RUN_AHEAD_SHAPE``, moved to the nearest whole-row payload of *window*,
    the inclusive dispatch range of the schedule, so the run-ahead runs a kernel
    that production dispatches. The top of an unbounded window is cut at
    ``TOP_PAYLOAD_BYTES``; a window starting above that runs at its start.
    """
    tokens, hidden = RUN_AHEAD_SHAPE
    if window is None:
        return RUN_AHEAD_SHAPE
    lo, hi = window
    rlo = -(-lo // _ROW_BYTES) * _ROW_BYTES
    rhi = max(min(hi, TOP_PAYLOAD_BYTES) // _ROW_BYTES * _ROW_BYTES, rlo)
    nbytes = min(max(tokens * hidden * 2, rlo), rhi)
    return nbytes // _ROW_BYTES, HIDDEN


def _fmt_bytes(nbytes: int) -> str:
    if nbytes >= MAX_PAYLOAD_BYTES:
        return "inf"
    for unit, shift in (("MiB", 20), ("KiB", 10)):
        if nbytes >= 1 << shift:
            return f"{nbytes / (1 << shift):g} {unit}"
    return f"{nbytes} B"


def _sqnr(ref_pow: torch.Tensor, mse: torch.Tensor) -> torch.Tensor:
    score = torch.where(
        (ref_pow <= 0) & (mse <= 0),
        torch.full_like(mse, float("inf")),
        10.0 * torch.log10(ref_pow / mse),
    )
    return torch.nan_to_num(score, nan=float("-inf"), neginf=float("-inf"))


def _sqnr_db(got: torch.Tensor, reference: torch.Tensor) -> float:
    return float(
        _sqnr((reference * reference).mean(), ((got - reference) ** 2).mean()).item()
    )


def _min_tile_sqnr_db(
    got: torch.Tensor, reference: torch.Tensor, tile_bytes: int
) -> float:
    """Worst per-tile SQNR, so one unwritten tile cannot be averaged away."""
    tile_elems = tile_bytes // 2
    g = got.reshape(-1)
    r = reference.reshape(-1)
    n = int(g.numel())
    n_full = (n // tile_elems) * tile_elems
    vals = []
    if n_full:
        gt = g[:n_full].view(-1, tile_elems)
        rt = r[:n_full].view(-1, tile_elems)
        mse = ((gt - rt) ** 2).mean(dim=1)
        pow_ = (rt * rt).mean(dim=1)
        vals.append(float(_sqnr(pow_, mse).min().item()))
    if n > n_full:
        vals.append(_sqnr_db(g[n_full:], r[n_full:]))
    return min(vals) if vals else _sqnr_db(got, reference)


def _rel_mae(got: torch.Tensor, reference: torch.Tensor) -> float:
    scale = float(reference.abs().mean().item())
    err = float((got - reference).abs().mean().item())
    return err / scale if scale else 0.0


def _lanes_differing(out: torch.Tensor, group) -> int:
    """bf16 lanes where any rank's output differs, bit for bit, from rank 0's."""
    import torch.distributed as dist

    gathered = [torch.empty_like(out) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, out.contiguous(), group=group)
    bits = [g.view(torch.int16) for g in gathered]
    return max(int((b != bits[0]).sum().item()) for b in bits)


def _metrics(
    out: torch.Tensor, ref: torch.Tensor, rank: int, tile_bytes: int, group
) -> dict:
    got = out.to(torch.float32)
    mismatch = got != ref
    n_mismatch = int(mismatch.sum().item())
    first_bad = -1
    if n_mismatch:
        first_bad = int(torch.nonzero(mismatch.reshape(-1), as_tuple=False)[0].item())
    diff = (got - ref).abs()
    err = checkAllclose(
        ref,
        got,
        rtol=CLOSE_RTOL,
        atol=CLOSE_ATOL,
        tol_err_ratio=CLOSE_ERR_RATIO,
        printLog=False,
        msg=f"quick_allreduce rank {rank}",
    )
    return {
        "sqnr_db": _sqnr_db(got, ref),
        "min_tile_sqnr_db": _min_tile_sqnr_db(got, ref, tile_bytes),
        "lanes_differing": _lanes_differing(out, group),
        "rel_mae": _rel_mae(got, ref),
        "err": float(err),
        "n_mismatch": n_mismatch,
        "max_abs_err": float(diff.max().item()) if diff.numel() else 0.0,
        "first_bad": first_bad,
    }


def _boundary_metrics(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """``BOUNDARY_FILL``'s own metrics: the SQNR over the rows whose reference
    is finite, and the largest magnitude a zero row came out with."""
    got = out.to(torch.float32)
    kinds = [BOUNDARY_BANDS[r % len(BOUNDARY_BANDS)] for r in range(out.shape[0])]
    finite = torch.tensor(
        [k not in ("pos_inf", "neg_inf", "nan") for k in kinds], device=out.device
    )
    zeros = torch.tensor([k == "zeros" for k in kinds], device=out.device)
    return {
        "finite_sqnr_db": _sqnr_db(got[finite], ref[finite]),
        "finite_rows_ok": bool(torch.isfinite(got[finite]).all().item()),
        "zero_row_max_abs": (
            float(got[zeros].abs().max().item()) if zeros.any() else 0.0
        ),
    }


def _worst(a: dict, b: dict) -> dict:
    """Per-field worst of two metric dicts, for a row checked several times."""
    out = dict(a)
    for key in ("sqnr_db", "min_tile_sqnr_db"):
        out[key] = min(a[key], b[key])
    for key in ("err", "n_mismatch", "max_abs_err", "lanes_differing"):
        out[key] = max(a[key], b[key])
    # NaN must win, so compare with isfinite rather than max().
    if not math.isfinite(b["rel_mae"]) or b["rel_mae"] > a["rel_mae"]:
        out["rel_mae"] = b["rel_mae"]
    if a["first_bad"] < 0:
        out["first_bad"] = b["first_bad"]
    return out


def _init_dist(rank: int, tp: int, init_method: str, hip: bool, custom=False):
    """Join a TP group as production does. Returns the ``GroupCoordinator``.

    ``QuickAllReduce`` is built only if *hip* is set, and ``CustomAllreduce``
    only if *custom* is: their IPC buffers are large, and only the bench
    scenario runs their kernels (the latter only for ``ar_rmsnorm``).
    """
    _check_shared_tp_flags(hip=hip, custom=custom)
    # This test builds its own FlyDSL engines. The dispatcher must not build
    # more into ``QuickAllReduce``, which would then send the HIP kernel's
    # payloads to FlyDSL.
    os.environ["AITER_FLY_AR"] = "0"
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = HIP_QR_REGIME if hip else "NONE"
    set_custom_all_reduce(custom)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    return get_tp_group()


def _test_ladder(
    algorithm: str,
    world_size: int,
    *,
    super_tile: int | None = None,
    grid_cap: int | None = None,
    block: int | None = None,
    handshake: str | None = None,
    tuning=None,
) -> tuple:
    """The ladder of a test engine, from the knobs this test pins: the
    production ladder, with *super_tile* and *block* overriding and *grid_cap*
    bounding every rung. *handshake* and *tuning* (``MeshKnobs``, or its
    string form) override every rung, as the engine's own ``handshake`` does. A
    schedule with no production ladder on this host (the ring on xGMI) gets one
    rung, if every knob is pinned.

    Under a pinned geometry and no *tuning*, a rung keeps its knobs except
    those tied to its own geometry: ``atoms`` sets the tile with the block,
    and ``one_tile`` (with ``stagger`` and ``rs_stream``, which need it) needs
    ST=1 and a grid that holds every tile of the rung.
    """
    link = fly_policy.detect_link()
    pinned = None not in (super_tile, grid_cap, block)
    if pinned and not _ships(world_size, algorithm, link):
        # A hierarchical rung is on the Lamport handshake, the only one it has.
        rung_cls = fly_policy.HierRung if algorithm == "hier" else TwoShotRung
        ladder = (
            rung_cls(
                min_bytes=0,
                super_tile=int(super_tile),
                grid_cap=int(grid_cap),
                block=int(block),
            ),
        )
    else:
        ladder = _ladder(algorithm, world_size, link)
    geometry_pinned = (super_tile, grid_cap, block) != (None, None, None)

    def knobs_of(r):
        if tuning is not None:
            return MeshKnobs.parse(tuning)
        if geometry_pinned and isinstance(r.knobs, MeshKnobs):
            return dataclasses.replace(
                r.knobs, atoms=MeshKnobs().atoms, one_tile=0, stagger=0, rs_stream=0
            )
        return r.knobs

    return tuple(
        dataclasses.replace(
            r,
            super_tile=r.super_tile if super_tile is None else int(super_tile),
            grid_cap=r.grid_cap if grid_cap is None else min(r.grid_cap, grid_cap),
            block=r.block if block is None else int(block),
            handshake=r.handshake if handshake is None else handshake,
            knobs=knobs_of(r),
        )
        for r in ladder
    )


def _ll_ladders(block: int, knobs: MeshKnobs) -> tuple[tuple, tuple]:
    """The (default, knobs) ladders of a low-latency knob case: a rung with
    *knobs* at *block* up to ``LL_RUNGS[block]``'s end, against the default
    knobs at the block that tiles alike, each followed by the same plain rung."""
    top, _ = LL_RUNGS[block]

    def ladder(kn: MeshKnobs, b: int) -> tuple:
        return (
            TwoShotRung(
                min_bytes=0,
                super_tile=1,
                grid_cap=LL_GRID_CAP,
                block=b,
                handshake="lamport",
                knobs=kn,
            ),
            TwoShotRung(
                min_bytes=top,
                super_tile=1,
                grid_cap=LL_GRID_CAP,
                block=block,
                handshake="lamport",
            ),
        )

    default = MeshKnobs()
    return (
        ladder(default, block * knobs.atoms // default.atoms),
        ladder(knobs, block),
    )


def _engine(rank: int, tp: int, gloo, device, engine_kw: dict):
    """A ``FlyQuickAllReduce`` with every binary compiled.

    The ``super_tile``, ``grid_cap`` and ``block`` keys of *engine_kw* become
    the engine's ladder; refer to ``_test_ladder``. A hierarchical engine on a
    host with no production ladder for it runs ``HIER_TEST_LADDER_CELL``'s.
    ``groups_env``, if given, is exported as ``AITER_FLY_AR_GROUPS`` in this
    rank's process while the engine is built, so the engine's topology probe
    reads its groups from there, as production would, and restored after.
    """
    from aiter.ops.flydsl import FlyQuickAllReduce
    from aiter.ops.flydsl.comm_collectives_host_shared import GROUPS_ENV

    engine_kw = dict(engine_kw)
    groups_env = engine_kw.pop("groups_env", None)
    saved_groups_env = os.environ.get(GROUPS_ENV)
    if groups_env is not None:
        os.environ[GROUPS_ENV] = groups_env
    knobs = {
        k: engine_kw.pop(k)
        for k in ("super_tile", "grid_cap", "block", "tuning")
        if k in engine_kw
    }
    if knobs or (
        engine_kw["algorithm"] == "hier"
        and not _has_hier_ladder(tp, fly_policy.detect_link())
    ):
        engine_kw["ladder"] = _test_ladder(
            engine_kw["algorithm"], tp, handshake=engine_kw.get("handshake"), **knobs
        )
    try:
        fly = FlyQuickAllReduce(
            group=gloo,
            device=device,
            rank=rank,
            world_size=tp,
            # The cases deliberately include sub-threshold shapes (8x1024 is
            # 16 KiB, well under the default floor) to cover the partial-tile
            # path, and the bench times every payload it is given.
            min_bytes=0,
            **engine_kw,
        )
        fly.preload()
    finally:
        # ``_ci_rank`` builds every engine in one process: the next must not
        # inherit this one's forced groups.
        if groups_env is not None:
            if saved_groups_env is None:
                os.environ.pop(GROUPS_ENV, None)
            else:
                os.environ[GROUPS_ENV] = saved_groups_env
    return fly


def _teardown(engines, gloo) -> None:
    import torch.distributed as dist

    torch.cuda.synchronize()
    dist.barrier(group=gloo)
    for fly in engines:
        fly.close()
    if _PERSISTENT:
        # A shared worker keeps its groups for the next job.
        return
    destroy_model_parallel()
    destroy_distributed_environment()


def _run_ahead_part(it: int, r: int, tokens: int, hidden: int, device) -> torch.Tensor:
    """Rank *r*'s input of call *it*. Every rank can build every other rank's,
    so the reference needs no collective."""
    gen = torch.Generator(device=device).manual_seed(7000 + it * 16 + r)
    x = torch.randn(tokens, hidden, generator=gen, device=device, dtype=torch.float32)
    return (x * 0.1).to(torch.bfloat16)


def _run_ahead(fly, rank: int, tp: int, device, tokens: int, hidden: int, group):
    """``RUN_AHEAD_ITERS`` back-to-back calls with a new input each, into
    separate outputs and with no host sync or barrier between them. Rank 0 is
    dragged now and then so that the others run ahead into the next call.

    Afterwards, every output is checked against its own fp32 reference, and
    against the other ranks' outputs. The reference check is per tile as well
    as over the payload: a tile consumed stale decodes the same on every rank,
    and among the hundreds of tiles of a large payload it moves the payload's
    SQNR by under a dB.
    """
    drag = torch.randn(2048, 2048, device=device, dtype=torch.float32)
    cfg_used, _ = fly._pick_cfg(tokens * hidden * 2)
    tile_bytes = _tile_bytes(cfg_used[1])
    outs = []
    for it in range(RUN_AHEAD_ITERS):
        if rank == 0 and it % 4 == 0:
            drag = drag @ drag.T * 1e-6
        inp = _run_ahead_part(it, rank, tokens, hidden, device)
        out = torch.empty_like(inp)
        fly.allreduce(inp, out)
        outs.append(out)
    torch.cuda.synchronize()
    sqnr = tile_sqnr = float("inf")
    lanes = 0
    for it, out in enumerate(outs):
        ref = sum(
            _run_ahead_part(it, r, tokens, hidden, device).float() for r in range(tp)
        )
        sqnr = min(sqnr, _sqnr_db(out.float(), ref))
        tile_sqnr = min(tile_sqnr, _min_tile_sqnr_db(out.float(), ref, tile_bytes))
        lanes = max(lanes, _lanes_differing(out, group))
    return {
        "calls": len(outs),
        "sqnr_db": sqnr,
        "min_tile_sqnr_db": tile_sqnr,
        "lanes_differing": lanes,
    }


def _run_rank(
    rank: int,
    tp: int,
    init_method: str,
    engine_kw: dict,
    cases: list[tuple],
    timing: tuple[int, int],
    window: tuple[int, int] | None = None,
    own_dist: bool = True,
) -> list[dict]:
    """One rank of one verify spawn: build the engine, then run every case.

    With *own_dist* False the process group is already up (``_ci_rank``): the
    engine is closed at the end, the group is left alone.

    A case is ``(tokens, hidden, fill, time_it)``, with an optional fifth
    element: the ``divisor`` its all-reduces pass. The engine is built once, so
    every case shares its compiled binaries and IPC inbox. *timing* is
    ``(reps, rounds)`` for ``fab.time_graphs``. *window* is the payload range
    production dispatch routes to this engine, if any; every row then carries
    the kernels the engine itself says that range selects.
    """
    import torch.distributed as dist

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    tp_group = (
        _init_dist(rank, tp, init_method, hip=False) if own_dist else get_tp_group()
    )
    # FlyQuickAllReduce exchanges IPC metadata over the gloo group; NCCL stays
    # for the fp32 reference all-reduce.
    gloo = tp_group.cpu_group
    group = tp_group.device_group
    fly = _engine(rank, tp, gloo, device, engine_kw)
    production_cfgs = None
    if window is not None:
        production_cfgs = [tuple(cfg) for cfg in fly.cfgs_for(*window)]
    reps, rounds = timing

    rows = []
    try:
        for ntok, hidden, fill, time_it, *extra in cases:
            divisor = extra[0] if extra else DEFAULT_DIVISOR
            if fill == "run_ahead":
                rows.append(
                    {
                        **_run_ahead(fly, rank, tp, device, ntok, hidden, group),
                        "link": fly.link,
                        "inbox_memory": fly.inbox_memory,
                        "handshake": fly.handshake,
                        "groups": fly.groups,
                    }
                )
                continue
            inp = _make_inp(ntok, hidden, fill, rank=rank, device=device)
            ref = inp.to(torch.float32)
            dist.all_reduce(ref, group=group)
            dist.barrier(group=group)

            nbytes = int(inp.numel()) * int(inp.element_size())
            cfg_used, _ = fly._pick_cfg(nbytes)
            tile_bytes = _tile_bytes(cfg_used[1])

            out = torch.zeros_like(inp)
            fly.allreduce(inp, out, divisor=divisor)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            m = _metrics(out, ref, rank, tile_bytes, group)
            if fill == BOUNDARY_FILL:
                m.update(_boundary_metrics(out, ref))

            us = None
            if time_it:
                # The IPC inbox is allocated at init, so the captured launch is
                # safe to replay.
                g = fab.capture(
                    lambda src=inp, dst=out, div=divisor: fly.allreduce(
                        src, dst, divisor=div
                    )
                )
                for _ in range(GRAPH_REPLAYS):
                    out.zero_()
                    g.replay()
                    torch.cuda.synchronize()
                    dist.barrier(group=group)
                    m = _worst(m, _metrics(out, ref, rank, tile_bytes, group))
                us = fab.time_graphs({"flydsl": g}, gloo, reps=reps, rounds=rounds)[
                    "flydsl"
                ]
                del g

            st_used, block_used = cfg_used[0], cfg_used[1]
            spec = fly._by_cfg[cfg_used].spec
            rows.append(
                {
                    **m,
                    "link": fly.link,
                    "inbox_memory": fly.inbox_memory,
                    # Resolved, not requested: these come from the
                    # per-world-size default unless the caller pinned a lap,
                    # and a regression should name the codec that produced it.
                    # Those of the engine that ran: a hierarchical engine
                    # resolves them per rung (the mesh's spec has one codec).
                    "rs_codec": spec.get("rs_codec", fly.rs_codec),
                    "ag_codec": spec.get("ag_codec", fly.ag_codec),
                    "local": spec.get("local_ag"),
                    "cfg_used": tuple(cfg_used),
                    "handshake": fly.handshake,
                    "groups": fly.groups,
                    "st_used": int(st_used),
                    "block_used": int(block_used),
                    "grid_by_cfg": {cfg: int(e.grid) for cfg, e in fly._by_cfg.items()},
                    "production_cfgs": production_cfgs,
                    "us": us,
                }
            )
            del inp, out, ref
            torch.cuda.empty_cache()
    finally:
        if own_dist:
            _teardown([fly], gloo)
        else:
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            fly.close()
    return rows


def _one_tile_guard_rank(rank: int, tp: int, init_method: str) -> list[str]:
    """One rank of the ``one_tile`` host guard: a ladder whose ``one_tile``
    rung can be handed more tiles than its grid holds must fail to build."""
    from aiter.ops.flydsl import FlyQuickAllReduce

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    tp_group = _init_dist(rank, tp, init_method, hip=False)
    gloo = tp_group.cpu_group

    def rung(min_bytes: int, **knobs) -> TwoShotRung:
        return TwoShotRung(
            min_bytes=min_bytes,
            super_tile=1,
            grid_cap=LL_GRID_CAP,
            block=256,
            handshake="lamport",
            **knobs,
        )

    one = MeshKnobs.parse("one_tile=1")
    cases = {
        "one_tile on the last rung": (rung(0, knobs=one),),
        "one_tile up to 64 MiB": (rung(0, knobs=one), rung(64 * 1024 * 1024)),
    }
    fails = []
    try:
        for name, ladder in cases.items():
            try:
                fly = FlyQuickAllReduce(
                    group=gloo,
                    device=device,
                    rank=rank,
                    world_size=tp,
                    algorithm="mesh",
                    handshake="lamport",
                    ladder=ladder,
                    min_bytes=0,
                )
            except ValueError as e:
                if "one_tile" not in str(e):
                    fails.append(
                        f"rank {rank} {name}: rejected for another reason: {e}"
                    )
            else:
                fly.close()
                fails.append(f"rank {rank} {name}: built")
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
    return fails


def _knob_rank(
    rank: int,
    tp: int,
    init_method: str,
    tunings: tuple[str, ...],
    shapes: tuple[tuple[int, int], ...],
    ladders,
) -> list[dict]:
    """One rank of a knob spawn: for each of *tunings*, a Lamport mesh engine
    with those knobs next to the default-knob engine, on the same inputs.
    *ladders* maps a ``MeshKnobs`` to the (default, knobs) engines' ladders.

    Per tuning, ``LL_ITERS`` back-to-back calls of each engine on every
    shape of *shapes*, a fresh input per call and no barrier between them,
    with rank 0 dragged now and then so the others run ahead into the next call
    (a stale or overwritten inbox slot is the wrong answer; a lost wake-up is a
    hang, which the spawn's timeout reports). Returned per tuning: how many
    outputs differ from the default build's, bit for bit, how many lanes differ
    between ranks, and the worst SQNR against an fp32 reference.
    """
    import torch.distributed as dist

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    tp_group = _init_dist(rank, tp, init_method, hip=False)
    gloo = tp_group.cpu_group
    group = tp_group.device_group
    drag = torch.randn(2048, 2048, device=device, dtype=torch.float32)
    rows = []
    try:
        for tuning in tunings:
            knobs = MeshKnobs.parse(tuning)
            engines = {}
            ladder = dict(zip(("default", "knobs"), ladders(knobs)))
            for name in ("default", "knobs"):
                engines[name] = _engine(
                    rank,
                    tp,
                    gloo,
                    device,
                    {
                        "algorithm": "mesh",
                        "handshake": "lamport",
                        "ladder": ladder[name],
                    },
                )
            outs = {name: [] for name in engines}
            refs = []
            for shape_i, (tokens, hidden) in enumerate(shapes):
                for it in range(LL_ITERS):
                    seq = shape_i * LL_ITERS + it
                    if rank == 0 and it % 3 == 0:
                        drag = drag @ drag.T * 1e-6
                    inp = _run_ahead_part(seq, rank, tokens, hidden, device)
                    for name, eng in engines.items():
                        out = torch.empty_like(inp)
                        eng.allreduce(inp, out)
                        outs[name].append(out)
                    refs.append((seq, tokens, hidden))
            torch.cuda.synchronize()
            differing = lanes = 0
            sqnr = float("inf")
            for i, (seq, tokens, hidden) in enumerate(refs):
                got, base = outs["knobs"][i], outs["default"][i]
                differing += int(
                    (got.view(torch.int16) != base.view(torch.int16)).sum()
                )
                lanes = max(lanes, _lanes_differing(got, group))
                ref = sum(
                    _run_ahead_part(seq, r, tokens, hidden, device).float()
                    for r in range(tp)
                )
                sqnr = min(sqnr, _sqnr_db(got.float(), ref))
            rows.append(
                {
                    "tuning": str(knobs),
                    "calls": len(refs),
                    "differing_from_default": differing,
                    "lanes_differing": lanes,
                    "sqnr_db": sqnr,
                    "symbol": engines["knobs"].variant(shapes[0][0] * shapes[0][1] * 2),
                }
            )
            del outs, refs
            torch.cuda.synchronize()
            dist.barrier(group=gloo)
            for eng in engines.values():
                eng.close()
            torch.cuda.empty_cache()
    finally:
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        destroy_model_parallel()
        destroy_distributed_environment()
    return rows


def _hip_runs(qr, nbytes: int) -> bool:
    """Whether the HIP quick all-reduce can run a bf16 payload of *nbytes*.

    ``QuickAllReduce._should_hip`` without the production size floor.
    """
    return qr is not None and nbytes % 16 == 0 and nbytes <= qr.qr_max_size


def _bench_rank(
    rank: int,
    tp: int,
    init_method: str,
    algorithms: tuple[str, ...],
    engine_kw: dict,
    cases: list[tuple],
    timing: tuple[int, int],
    extra: tuple = (),
) -> list[dict]:
    """One rank of one bench spawn: every candidate on every case.

    One engine per schedule in *algorithms*, each with *engine_kw*, and the
    HIP quick all-reduce. *extra* is ``(name, algorithm, knobs)`` per pinned
    engine from ``--candidates``. A case is ``(tokens, hidden)``. Returns, per
    case, whether production would run the HIP kernel on it and each
    candidate's per-rank result.
    """
    import torch.distributed as dist

    from aiter.dist.device_communicators.quick_all_reduce import QuickReduceRegime

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    tp_group = _init_dist(rank, tp, init_method, hip=True)
    gloo = tp_group.cpu_group
    group = tp_group.device_group
    qr = tp_group.device_communicator.qr_comm
    if qr is not None and qr.disabled:
        qr = None
    level = QuickReduceRegime[HIP_QR_REGIME]
    # Built in a fixed order: each engine's IPC exchange is a collective.
    engines = {
        a: _engine(rank, tp, gloo, device, {"algorithm": a, **engine_kw})
        for a in algorithms
    }
    for name, algorithm, knobs in extra:
        engines[name] = _engine(
            rank, tp, gloo, device, {"algorithm": algorithm, **dict(knobs)}
        )
    reps, rounds = timing

    # The input and every candidate's output, for the whole spawn. Refer to
    # flydsl_allreduce_bench for why the addresses must not change.
    names = (*engines, "hip")
    max_bytes = max(m * hidden * 2 for m, hidden in cases)
    bufs = {
        name: torch.empty(max_bytes, dtype=torch.uint8, device=device)
        for name in ("inp", *names)
    }

    def _view(name, m, hidden):
        return bufs[name][: m * hidden * 2].view(torch.bfloat16).view(m, hidden)

    def _fly(eng, x, out):
        return lambda: eng.allreduce(x, out)

    def _hip(x, out):
        def thunk():
            # Set in the thunk, as production sets it once at init: nothing
            # else here changes it, but nothing then depends on that.
            qr.qr_quant_level = level
            qr.quick_all_reduce(x, out=out)

        return thunk

    rows = []
    try:
        for m, hidden in cases:
            x = _view("inp", m, hidden)
            x.copy_(_make_inp(m, hidden, "normal", rank=rank, device=device))
            ref = x.to(torch.float32)
            dist.all_reduce(ref, group=group)
            nbytes = m * hidden * 2
            outs = {name: _view(name, m, hidden) for name in names}

            thunks = {a: _fly(eng, x, outs[a]) for a, eng in engines.items()}
            hip_prod = False
            if _hip_runs(qr, nbytes):
                thunks["hip"] = _hip(x, outs["hip"])
                qr.qr_quant_level = level
                hip_prod = qr._should_hip(x)

            graphs, res = {}, {}
            for name, thunk in thunks.items():
                graphs[name] = fab.capture(thunk)
                got = fab.graded_replay(graphs[name], outs[name], gloo).float()
                res[name] = {"sqnr_db": _sqnr_db(got, ref)}
            times = fab.time_graphs(graphs, gloo, reps=reps, rounds=rounds)
            for name, us in times.items():
                res[name]["us"] = us
            for name, eng in engines.items():
                res[name]["variant"] = eng.variant(nbytes)
            if "hip" in res:
                wire = "fp16" if qr.use_fp16_kernels else "bf16"
                res["hip"]["variant"] = f"{HIP_QR_REGIME.lower()}/{wire}"
            rows.append({"hip prod": hip_prod, "candidates": res})
            del graphs
    finally:
        _teardown(engines.values(), gloo)
    return rows


def _dispatch_rank(rank: int, tp: int, init_method: str, skewed: bool = False) -> dict:
    """One rank of the production-dispatch spawn.

    Unlike every other spawn here, this one does not build its own engines: it
    stands up the real production ``QuickAllReduce`` with ``AITER_FLY_AR=1`` and
    ``AITER_QUICK_REDUCE_QUANTIZATION=INT4``, then drives payloads across each
    schedule's dispatch window through the top-level ``CudaCommunicator.all_reduce``,
    which tries quick reduce before custom all-reduce. ``_init_fly_backend`` builds
    the ``FlyDSLQuickAllReduce`` backend; its ``should_fly_ar`` is the gate
    ``quick_all_reduce`` applies to route a payload to one of its engines.

    Per probe it records which schedule the policy selects, which engine actually
    ran (a wrapper on each engine's ``allreduce`` records it), and the accuracy of
    the all-reduce the top-level returned. Unbounded windows are cut at
    ``TOP_PAYLOAD_BYTES``, as everywhere else in this file.

    *skewed* leaves FlyDSL off on the last rank alone. The init must then
    return on every rank, with nothing built, instead of leaving the other
    ranks waiting in the engines' collectives.
    """
    import torch.distributed as dist

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    os.environ["AITER_FLY_AR"] = "0" if skewed and rank == tp - 1 else "1"
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = "INT4"
    # No candidate here uses custom all-reduce; only the quick-reduce slot.
    set_custom_all_reduce(False)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    tp_group = get_tp_group()
    gloo = tp_group.cpu_group
    group = tp_group.device_group
    comm = tp_group.device_communicator
    qr = comm.qr_comm
    fly = None if qr is None else qr._fly_ar
    built = fly is not None

    probes = []
    try:
        if built and not skewed:
            ran = []
            for alg, eng in fly.engines.items():

                def allreduce(*args, _run=eng.allreduce, _alg=alg, **kw):
                    ran.append(_alg)
                    return _run(*args, **kw)

                eng.allreduce = allreduce
            # Whole-row payloads at both ends of every served window, plus one row
            # below the smallest (expected to route to HIP or the fallback).
            sizes = set()
            lows = []
            for alg in fly.engines:
                lo, hi = fly.policy.window(alg, quantized=True).inclusive_range()
                rlo = -(-lo // _ROW_BYTES) * _ROW_BYTES
                rhi = min(hi, TOP_PAYLOAD_BYTES) // _ROW_BYTES * _ROW_BYTES
                if rlo <= rhi:
                    sizes.update((rlo, rhi))
                    lows.append(rlo)
            if lows:
                below = min(lows) - _ROW_BYTES
                if below > 0:
                    sizes.add(below)
            for nbytes in sorted(sizes):
                m = nbytes // _ROW_BYTES
                inp = _make_inp(m, HIDDEN, "normal", rank=rank, device=device)
                ref = inp.to(torch.float32)
                dist.all_reduce(ref, group=group)
                ran.clear()
                out = comm.all_reduce(inp)
                torch.cuda.synchronize()
                alg = fly.policy.select(nbytes, quantized=True)
                probes.append(
                    {
                        "nbytes": nbytes,
                        "algorithm": None if alg is None else alg.value,
                        "expect_served": alg in fly.engines,
                        "served": bool(ran),
                        "ran": [a.value for a in ran],
                        "sqnr_db": _sqnr_db(out.float(), ref),
                    }
                )
    finally:
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        destroy_model_parallel()
        destroy_distributed_environment()
    return {"built": built, "probes": probes}


def _capture_first_rank(rank: int, tp: int, init_method: str) -> dict:
    """One rank of the first-call-in-capture spawn.

    Stands up the production ``QuickAllReduce`` with ``AITER_FLY_AR=1`` and
    ``AITER_QUICK_REDUCE_QUANTIZATION=INT4``, as ``_dispatch_rank`` does, but
    makes no eager call. The first launch of every kernel the mesh and the ring
    serve is inside one HIP graph capture.

    It records the served kernels that were not loaded at init. That check
    does not depend on whether HIP tolerates a module load during capture. It
    then replays the graph and checks every output against an fp32 reference.
    """
    import torch.distributed as dist

    from aiter.dist.parallel_state import graph_capture
    from aiter.ops.flydsl.comm_collectives_host_shared import launcher_loaded

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    os.environ["AITER_FLY_AR"] = "1"
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = "INT4"
    set_custom_all_reduce(False)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    tp_group = get_tp_group()
    gloo = tp_group.cpu_group
    group = tp_group.device_group
    comm = tp_group.device_communicator
    qr = comm.qr_comm
    fly = None if qr is None else qr._fly_ar
    built = fly is not None and fly.policy is not None
    res = {"built": built, "unloaded": [], "rows": []}

    try:
        if built:
            link = fly_policy.detect_link()
            cases = []
            for alg, eng in fly.engines.items():
                lo, hi = fly.policy.window(alg, quantized=True).inclusive_range()
                res["unloaded"] += [
                    f"{alg.value} {key}"
                    for key in eng.cfgs_for(lo, hi)
                    if not launcher_loaded(eng._by_cfg[key].launch)
                ]
                payloads = _kernel_payloads(
                    tp, alg.value, link, lo, min(hi, TOP_PAYLOAD_BYTES)
                )
                for cfg, nbytes in sorted(payloads.items(), key=lambda kv: kv[1]):
                    inp = _make_inp(
                        nbytes // _ROW_BYTES, HIDDEN, "normal", rank=rank, device=device
                    )
                    ref = inp.to(torch.float32)
                    dist.all_reduce(ref, group=group)
                    cases.append((alg, cfg, nbytes, inp, ref))

            ran = []
            for alg, eng in fly.engines.items():

                def allreduce(*args, _run=eng.allreduce, _alg=alg, **kw):
                    ran.append(_alg)
                    return _run(*args, **kw)

                eng.allreduce = allreduce
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            error = None
            try:
                with graph_capture() as gc, torch.cuda.graph(g, stream=gc.stream):
                    outs = [comm.all_reduce(case[3]) for case in cases]
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {e}"
            res["capture_error"] = error
            res["ran"] = [a.value for a in ran]
            res["expected"] = [case[0].value for case in cases]
            # Replay only if every rank captured: the graph launches peers'
            # kernels that wait for each other.
            vote = torch.tensor([error is None], dtype=torch.int32)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=gloo)
            if vote.item():
                sqnr = [float("inf")] * len(cases)
                for _ in range(GRAPH_REPLAYS):
                    torch.cuda.synchronize()
                    dist.barrier(group=gloo)
                    for out in outs:
                        out.fill_(float("nan"))
                    torch.cuda.synchronize()
                    dist.barrier(group=gloo)
                    g.replay()
                    torch.cuda.synchronize()
                    for i, (case, out) in enumerate(zip(cases, outs)):
                        sqnr[i] = min(sqnr[i], _sqnr_db(out.float(), case[4]))
                res["rows"] = [
                    {
                        "algorithm": alg.value,
                        "cfg": str(cfg),
                        "nbytes": nbytes,
                        "sqnr_db": s,
                    }
                    for (alg, cfg, nbytes, _inp, _ref), s in zip(cases, sqnr)
                ]
    finally:
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        destroy_model_parallel()
        destroy_distributed_environment()
    return res


# ---------------------------------------------------------------------------
# Shared rank workers (see ``flydsl_allreduce_bench``)
# ---------------------------------------------------------------------------
# The spawns that only need an engine (``_SHARED_TARGETS``) run as jobs on one
# long-lived process per rank and world size. True inside such a worker: the
# groups are then joined once, by ``_shared_setup``, and kept.
_PERSISTENT = False
_SHARED_GLOO = None

# The ``_init_dist`` flags of the first job in a shared worker. That job builds
# the TP group and later jobs reuse it as built, so one that asked for other
# flags would silently run without what they build.
_SHARED_TP_FLAGS = None


def _check_shared_tp_flags(**flags) -> None:
    """In a shared worker, raise if *flags* differ from those its TP group was
    built with. A fresh spawn builds its own group, so any flags go there."""
    global _SHARED_TP_FLAGS
    if not _PERSISTENT:
        return
    if _SHARED_TP_FLAGS is None:
        _SHARED_TP_FLAGS = flags
    elif flags != _SHARED_TP_FLAGS:
        raise RuntimeError(
            f"this shared worker's TP group was built with {_SHARED_TP_FLAGS}, "
            f"not {flags}: run the job in a fresh spawn"
        )


def _shared_setup(rank: int, tp: int, init_method: str) -> None:
    """Join the world the way the engine-only workers do: NCCL as the default
    group, and a gloo group for the engines' host exchanges."""
    import torch.distributed as dist

    global _PERSISTENT, _SHARED_GLOO
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=tp,
        rank=rank,
        device_id=device,
    )
    _SHARED_GLOO = dist.new_group(backend="gloo")
    _PERSISTENT = True


def _shared_teardown(rank: int, tp: int) -> None:
    destroy_model_parallel()
    destroy_distributed_environment()


def _join_world(rank: int, tp: int, init_method: str, device):
    """The gloo group of an engine-only worker, after joining the world."""
    import torch.distributed as dist

    if _PERSISTENT:
        return _SHARED_GLOO
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=tp,
        rank=rank,
        device_id=device,
    )
    return dist.new_group(backend="gloo")


def _leave_world() -> None:
    import torch.distributed as dist

    if not _PERSISTENT:
        dist.destroy_process_group()


def _shared(world_size: int, fn, kwds: dict, timeout: float) -> list:
    return fab.rank_server(
        world_size,
        _shared_setup,
        _shared_teardown,
        lambda: get_distributed_init_method(get_ip(), get_open_port()),
    ).run(fn, kwds, timeout)


def _spawn(target, world_size: int, **kwds) -> list:
    """*target* on every rank of a new spawn, with *kwds* and the rendezvous."""
    if world_size not in SUPPORTED_WORLDS:
        raise ValueError(f"unsupported world_size={world_size}")
    if target in _SHARED_TARGETS:
        timeout = float(os.environ.get("FLYDSL_QR_TIMEOUT", str(SPAWN_TIMEOUT_S)))
        return _shared(world_size, target, kwds, timeout)
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    pool = Pool(processes=world_size)
    try:
        results = [
            pool.apply_async(
                target,
                kwds={
                    "rank": rank,
                    "tp": world_size,
                    "init_method": init_method,
                    **kwds,
                },
            )
            for rank in range(world_size)
        ]
        # A bench spawn times every candidate at every shape: it may need far
        # longer than a verify spawn on a cold JIT cache.
        timeout = float(os.environ.get("FLYDSL_QR_TIMEOUT", str(SPAWN_TIMEOUT_S)))
        ranks = [fut.get(timeout=timeout) for fut in results]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return ranks


# Rows are registered up front, grouped by the engine they need, so that each
# engine is built by exactly one spawn however many tables read from it.
# A spawn key is ``(tp, sorted engine kwargs)``; a case is
# ``(tokens, hidden, fill, time_it[, divisor])``, or ``(tokens, hidden)`` in a bench
# spawn, whose key also names its schedules.
_CASES: dict[tuple, list[tuple]] = {}
# Production dispatch window of a shipping engine whose kernel coverage is
# checked, per spawn key.
_WINDOWS: dict[tuple, tuple[int, int]] = {}
_RESULTS: dict[tuple, dict[tuple, list[dict]]] = {}
# Per-rank production-dispatch results, per ``(tp, skewed)``. Not keyed by
# knobs: the dispatch spawn builds the production communicator, not a
# knob-pinned engine.
_DISPATCH: dict[tuple[int, bool], list] = {}
_FAILURES: list[str] = []
# ``(reps, rounds)`` for every timed graph; set by ``main()``.
_TIMING = (fab.DEFAULT_REPS, fab.DEFAULT_ROUNDS)
_BASELINES = "all"
# ``--handshake``: the handshake of every mesh and ring engine of the verify
# spawns; None keeps each engine's ladder's. The hierarchical engines run the
# Lamport handshake only.
_HANDSHAKE: str | None = None


def _with_handshake(engine_kw: dict) -> dict:
    """*engine_kw* with ``--handshake`` on a mesh engine that does not name its
    own. Not the ring: its Lamport build takes an uncached inbox only, and the
    PCIe ring runs on a fine-grained one."""
    algorithm = engine_kw.get("algorithm")
    handshake = _HANDSHAKE
    if handshake is not None and algorithm == "mesh":
        return {"handshake": handshake, **engine_kw}
    return engine_kw


def _key(tp: int, **engine_kw) -> tuple:
    return (tp, tuple(sorted(engine_kw.items())))


def _register(key: tuple, case: tuple) -> None:
    cases = _CASES.setdefault(key, [])
    if case not in cases:
        cases.append(case)


def _result(key: tuple, case: tuple) -> list[dict]:
    """Per-rank rows for *case*, spawning *key*'s engine on first use."""
    if key not in _RESULTS:
        _ensure_ci()
    if key not in _RESULTS:
        cases = _CASES[key]
        kw = dict(key[1])
        if "algorithms" in kw:
            op = kw.pop("op")
            fused_kw = (
                {}
                if op == "ar"
                else {"mxfp4": kw.pop("mxfp4", False), "baselines": _BASELINES}
            )
            ranks = _spawn(
                _bench_rank if op == "ar" else _bench_fused_rank,
                key[0],
                algorithms=kw.pop("algorithms"),
                extra=kw.pop("extra"),
                engine_kw=kw,
                cases=cases,
                timing=_TIMING,
                **fused_kw,
            )
        else:
            ranks = _spawn(
                _run_rank,
                key[0],
                engine_kw=_with_handshake(kw),
                cases=cases,
                timing=_TIMING,
                window=_WINDOWS.get(key),
            )
        _RESULTS[key] = {
            c: [rank_rows[i] for rank_rows in ranks] for i, c in enumerate(cases)
        }
    return _RESULTS[key][case]


# Set by ``main()`` for the default run: ``(tps, algorithms, operation)``.
# ``_ensure_ci`` then runs every engine of the run in one process group per
# world size. None under --full, where every key has its own spawn.
_CI_SPEC: tuple | None = None
_CI_DONE = False


def _ci_rank(
    rank: int,
    tp: int,
    init_method: str,
    plain_jobs: list[tuple],
    fused_jobs: list[tuple],
    timing: tuple[int, int],
):
    """One rank of the default run's only process group: every plain engine of
    *plain_jobs* (``(engine_kw, cases, window)``), then every fused one of
    *fused_jobs* (``(cases, kwargs)``), built and closed in turn.

    The group is aiter.dist's, as ``_run_rank`` has it. Returns the rows of each
    job, in order: ``(plain, fused)``.
    """
    _init_dist(rank, tp, init_method, hip=False)
    plain, fused = [], []
    try:
        for engine_kw, cases, window in plain_jobs:
            plain.append(
                _run_rank(
                    rank, tp, init_method, engine_kw, cases, timing, window, False
                )
            )
        for cases, kwargs in fused_jobs:
            fused.append(
                _run_rank_fused(rank, tp, init_method, cases, own_dist=False, **kwargs)
            )
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
    return plain, fused


def _fused_shipped_jobs(tp: int, algos) -> list[tuple]:
    """``(key, cases, kwargs)`` of the fused shipped walks, as
    ``test_quick_allreduce_rmsnorm_shipped`` batches them."""
    jobs = []
    for algorithm in algos:
        walk = _shipped_cases(tp, algorithm)
        if walk:
            kwargs = {"algorithm": algorithm, "unfused": True, "mxfp4": True}
            jobs.append(((tp, "shipped", algorithm), [w[:4] for w in walk], kwargs))
    return jobs


def _ensure_ci() -> None:
    """Run every engine of the default run in one process group per world size,
    and fill the caches its tables read (``_RESULTS``, ``_FUSED_BATCH_CACHE``).
    The plain engines are the keys registered so far; the fused ones are the
    shipped walks and ``_FUSED_LAMPORT_FINEGRAINED_SMOKE_CASES``."""
    global _CI_DONE
    if _CI_SPEC is None or _CI_DONE:
        return
    _CI_DONE = True
    tps, algos, operation = _CI_SPEC
    for tp in tps:
        plain = [
            (key, _with_handshake(dict(key[1])), cases)
            for key, cases in _CASES.items()
            if key[0] == tp and "algorithms" not in dict(key[1])
        ]
        fused = []
        if operation in (None, "ar_rmsnorm"):
            fused = _fused_shipped_jobs(tp, [a for a in algos if a in FUSED_ALGORITHMS])
            fused += [
                _fused_lamport_finegrained_job(*case)
                for case in _FUSED_LAMPORT_FINEGRAINED_SMOKE_CASES
                if case[0] == tp and case[1] in algos
            ]
        if not plain and not fused:
            continue
        ranks = _spawn(
            _ci_rank,
            tp,
            plain_jobs=[(kw, cases, _WINDOWS.get(key)) for key, kw, cases in plain],
            fused_jobs=[
                (
                    cases,
                    {"codecs": (None, None), "solo": False, "eps": RMS_EPS, **kwargs},
                )
                for _key_, cases, kwargs in fused
            ],
            timing=_TIMING,
        )
        for i, (key, _kw, cases) in enumerate(plain):
            _RESULTS[key] = {
                c: [rank[0][i][j] for rank in ranks] for j, c in enumerate(cases)
            }
        for i, (key, cases, _kwargs) in enumerate(fused):
            _FUSED_BATCH_CACHE[key] = {
                c: [rank[1][i][j] for rank in ranks] for j, c in enumerate(cases)
            }


def _dispatch_ranks(tp: int, skewed: bool = False) -> list[dict]:
    if (tp, skewed) not in _DISPATCH:
        _DISPATCH[tp, skewed] = _spawn(_dispatch_rank, tp, skewed=skewed)
    return _DISPATCH[tp, skewed]


def _check(label: str, fails: list[str]) -> bool:
    if fails:
        msg = f"{label}: " + "; ".join(fails)
        aiter.logger.error(msg)
        _FAILURES.append(msg)
    return not fails


def _identity_fails(rows: list[dict], algorithm: str) -> list[str]:
    """Cross-rank bit-identity, asserted for both schedules."""
    return [
        f"rank {rank}: {row['lanes_differing']} bf16 lanes differ between ranks"
        for rank, row in enumerate(rows)
        if row["lanes_differing"]
    ]


def _check_sqnr(
    label: str,
    rows: list[dict],
    *,
    floor: float,
    expected_st: int | None,
    algorithm: str,
    check_close: bool = True,
) -> bool:
    fails = _identity_fails(rows, algorithm)
    for rank, row in enumerate(rows):
        if expected_st is not None and row["st_used"] != expected_st:
            fails.append(f"rank {rank}: ST={row['st_used']}, expected {expected_st}")
        if row["sqnr_db"] < floor:
            fails.append(
                f"rank {rank}: SQNR {row['sqnr_db']:.2f} dB < {floor} "
                f"(rel MAE {row['rel_mae']:.3e})"
            )
        if row["min_tile_sqnr_db"] < TILE_SQNR_MIN_DB:
            fails.append(
                f"rank {rank}: min-tile SQNR {row['min_tile_sqnr_db']:.2f} dB "
                f"< {TILE_SQNR_MIN_DB}"
            )
        if check_close and row["err"] >= CLOSE_ERR_RATIO:
            fails.append(
                f"rank {rank}: checkAllclose err {row['err']:.3f} >= {CLOSE_ERR_RATIO}"
            )
    return _check(label, fails)


def _boundary_fails(rows: list[dict], algorithm: str) -> list[str]:
    """``BOUNDARY_FILL``: the call returned (the rows exist), every rank holds
    the same bits, and the rows without Inf or NaN are finite and accurate."""
    fails = _identity_fails(rows, algorithm)
    for rank, row in enumerate(rows):
        if not row["finite_rows_ok"]:
            fails.append(f"rank {rank}: Inf or NaN leaked into a finite row")
        if row["finite_sqnr_db"] < SQNR_MIN_DB:
            fails.append(
                f"rank {rank}: SQNR {row['finite_sqnr_db']:.2f} dB < {SQNR_MIN_DB} "
                "over the finite rows"
            )
        if row["zero_row_max_abs"] != 0.0:
            fails.append(
                f"rank {rank}: a zero row came out as {row['zero_row_max_abs']:.3e}"
            )
    return fails


def _shipping_st(
    rows: list[dict],
    nbytes: int,
    algorithm: str,
    tp: int,
    block: int | None = None,
) -> int:
    return _expected_st(
        nbytes,
        algorithm=algorithm,
        world_size=tp,
        link=rows[0]["link"],
        inbox_memory=rows[0]["inbox_memory"],
        grid_by_cfg=rows[0]["grid_by_cfg"],
        block=block,
    )


def _summary(rows: list[dict]) -> dict:
    return {
        "gfx": ARCH,
        "inbox_memory": rows[0]["inbox_memory"],
        "rs_codec": rows[0]["rs_codec"],
        "ag_codec": rows[0]["ag_codec"],
        "local": rows[0]["local"],
        "st_used": rows[0]["st_used"],
        "block_used": rows[0]["block_used"],
        "lanes_differing": max(r["lanes_differing"] for r in rows),
        "err": max(r["err"] for r in rows),
        "sqnr_db": min(r["sqnr_db"] for r in rows),
        "min_tile_sqnr_db": min(r["min_tile_sqnr_db"] for r in rows),
    }


def _ship_key(
    tp: int,
    algorithm: str,
    grid_cap: int | None,
    block: int | None = None,
) -> tuple:
    kw = {"algorithm": algorithm}
    for name, val in (("grid_cap", grid_cap), ("block", block)):
        if val is not None:
            kw[name] = val
    return _key(tp, **kw)


def _transport_key(
    tp: int,
    algorithm: str,
    super_tile: int | None = None,
    block: int | None = None,
) -> tuple:
    """The fp16-wire engine: the schedule's own ladder when *super_tile* is
    None, otherwise that geometry pinned at ``TRANSPORT_GRID_CAP``."""
    kw = {"algorithm": algorithm, "rs_codec": "fp16", "ag_codec": "fp16"}
    if algorithm == "hier":
        kw["x_codec"] = "fp16"
    if super_tile is not None:
        kw.update(
            super_tile=super_tile,
            grid_cap=TRANSPORT_GRID_CAP,
            block=block,
        )
    return _key(tp, **kw)


@benchmark()
def test_quick_allreduce(
    tokens,
    hidden,
    dtype,
    tp,
    algorithm,
    grid_cap=None,
    block=None,
):
    """Shipping configuration: no codec or super-tile pinned."""
    rows = _result(
        _ship_key(tp, algorithm, grid_cap, block),
        (tokens, hidden, "normal", True),
    )
    nbytes = tokens * hidden * 2
    _check_sqnr(
        f"tp={tp} {algorithm} {tokens}x{hidden} block={block}",
        rows,
        floor=HIER_SQNR_MIN_DB if algorithm == "hier" else SQNR_MIN_DB,
        expected_st=_shipping_st(rows, nbytes, algorithm, tp, block),
        algorithm=algorithm,
    )
    # (tp - 1) adds per element; codec ALU work is not counted.
    flops = tokens * hidden * (tp - 1)
    # The slowest rank is when the collective finishes.
    us = max(r["us"] for r in rows)
    ret = _summary(rows)
    ret.update(
        {
            "flydsl us": us,
            "flydsl TFLOPS": flops / us / 1e6,
            "flydsl TB/s": nbytes / us / 1e6,
            "flydsl err": ret.pop("err"),
        }
    )
    return ret


def _bench_key(
    tp: int, algorithms, grid_cap, block, extra=(), op="ar", mxfp4=False
) -> tuple:
    kw = {"algorithms": tuple(algorithms), "extra": tuple(extra), "op": op}
    for name, val in (("grid_cap", grid_cap), ("block", block)):
        if val is not None:
            kw[name] = val
    if mxfp4:
        kw["mxfp4"] = True
    return _key(tp, **kw)


@benchmark()
def bench_quick_allreduce(
    tokens,
    hidden,
    tp,
    algorithms,
    route,
    grid_cap=None,
    block=None,
    extra=(),
):
    """Each FlyDSL schedule against the HIP quick all-reduce.

    *route* is the algorithm production dispatch picks for the payload:
    ``mesh``, ``ring``, ``oneshot``, or ``fallback`` for
    ``cross_device_reduce`` and RCCL. *extra* are the ``--candidates``
    engines, timed in the same spawn.
    """
    key = _bench_key(tp, algorithms, grid_cap, block, extra)
    rows = _result(key, (tokens, hidden))
    pinned = tuple(name for name, _alg, _knobs in extra)
    names = [n for n in (*algorithms, *pinned, "hip") if n in rows[0]["candidates"]]
    got = {n: fab.collapse([r["candidates"][n] for r in rows]) for n in names}

    fails = []
    for name, c in got.items():
        floor = HIP_SQNR_FLOOR_DB if name == "hip" else SQNR_MIN_DB
        if c["SQNR dB"] < floor:
            fails.append(f"{name}: SQNR {c['SQNR dB']:.2f} dB below {floor} dB")
        if c["variant"] is not None and c["variant"].startswith("MIXED"):
            fails.append(f"{name}: ranks ran different kernels: {c['variant']}")
    _check(f"tp={tp} {tokens}x{hidden} grid_cap={grid_cap} block={block}", fails)

    hip_us = got["hip"]["us"] if "hip" in got else None
    ret = {
        "gfx": ARCH,
        "operation": "ar",
        "KiB": tokens * hidden * 2 / 1024,
        "hip prod": rows[0]["hip prod"],
        "flydsl vs hip": (
            fab.speedup(hip_us, got[route]["us"]) if route in got else None
        ),
    }
    for algorithm in algorithms:
        ret[f"{algorithm} vs hip"] = fab.speedup(hip_us, got[algorithm]["us"])
    for name, c in got.items():
        ret.update({f"{name} {field}": v for field, v in c.items()})
    return ret


@benchmark()
def test_quick_allreduce_edge_inputs(tokens, hidden, tp, algorithm, fill):
    """Edge-case payloads on the shipping engine; correctness only."""
    rows = _result(_ship_key(tp, algorithm, None), (tokens, hidden, fill, False))
    label = f"tp={tp} {algorithm} {tokens}x{hidden} fill={fill}"
    if fill in NON_FINITE_FILLS:
        # Getting here is the check: the call returned on every rank. The
        # output is garbage by design, so no accuracy metric means anything.
        _check(label, [])
        return {"gfx": ARCH, "completed": len(rows)}
    if fill == BOUNDARY_FILL:
        _check(label, _boundary_fails(rows, algorithm))
        return {
            "gfx": ARCH,
            "completed": len(rows),
            "sqnr_db": min(r["finite_sqnr_db"] for r in rows),
            "lanes_differing": max(r["lanes_differing"] for r in rows),
        }
    if fill == "degenerate":
        # A group whose extremum is zero decodes to a zero scale, so the encode
        # reciprocal saturates; before it was clamped, that reached the codec
        # as Inf and 0 * Inf poisoned the tile. Only finiteness is asserted.
        _check(
            label,
            [
                f"rank {rank}: rel MAE {row['rel_mae']}"
                for rank, row in enumerate(rows)
                if not math.isfinite(row["rel_mae"])
            ],
        )
    else:
        _check_sqnr(
            label,
            rows,
            floor=SQNR_MIN_DB,
            expected_st=_shipping_st(rows, tokens * hidden * 2, algorithm, tp),
            algorithm=algorithm,
        )
    ret = _summary(rows)
    ret["rel_mae"] = max(r["rel_mae"] for r in rows)
    return ret


@benchmark()
def test_quick_allreduce_divisor(tokens, hidden, tp, fill, divisor):
    """The shared divisor on the shipping mesh engine; correctness only.

    ``small`` at the default divisor must keep the plain INT4 accuracy. An
    ``outlier`` fill used to clip the E4M3 scale at divisor 1, which the
    divisor existed to recover. The E5M2 scale does not clip it, so divisor 1
    must reach the SQNR floor and the opt-in divisor may cost at most
    ``DIVISOR_MAX_LOSS_DB``.
    """
    key = _ship_key(tp, "mesh", None)
    nbytes = tokens * hidden * 2
    label = f"tp={tp} mesh {tokens}x{hidden} fill={fill} divisor={divisor:g}"
    rows = _result(key, (tokens, hidden, fill, False, divisor))
    ret = _summary(rows)
    ret["divisor"] = divisor
    ret["sqnr_vs_divisor1_db"] = None
    if fill == "outlier":
        base = _result(key, (tokens, hidden, fill, False, DEFAULT_DIVISOR))
        base_db = min(r["sqnr_db"] for r in base)
        ret["sqnr_vs_divisor1_db"] = ret["sqnr_db"] - base_db
        fails = []
        if base_db < SQNR_MIN_DB:
            fails.append(
                f"SQNR {base_db:.2f} dB at divisor 1 < {SQNR_MIN_DB}; "
                "the group scale clips"
            )
        if ret["sqnr_vs_divisor1_db"] < -DIVISOR_MAX_LOSS_DB:
            fails.append(
                f"SQNR {ret['sqnr_db']:.2f} dB is "
                f"{-ret['sqnr_vs_divisor1_db']:.2f} dB below divisor 1; the "
                f"opt-in divisor should cost at most {DIVISOR_MAX_LOSS_DB} dB"
            )
        _check(label, fails)
    # CLOSE_ATOL is calibrated to the 0.1-std fill, not to the outlier's 100.
    _check_sqnr(
        label,
        rows,
        floor=SQNR_MIN_DB,
        expected_st=_shipping_st(rows, nbytes, "mesh", tp),
        algorithm="mesh",
        check_close=fill != "outlier",
    )
    return ret


@benchmark()
def test_quick_allreduce_pinned_codec(
    tokens, hidden, tp, algorithm, rs_codec, ag_codec
):
    """One schedule with both laps' wire formats pinned; correctness only."""
    key = _key(tp, algorithm=algorithm, rs_codec=rs_codec, ag_codec=ag_codec)
    rows = _result(key, (tokens, hidden, "normal", False))
    label = f"tp={tp} {algorithm} {tokens}x{hidden} rs={rs_codec} ag={ag_codec}"
    if algorithm == "mesh":
        floor = MESH_PINNED_SQNR_MIN_DB[rs_codec]
    else:
        floor = SQNR_MIN_DB_TP8_INT4_RING
    _check_sqnr(
        label,
        rows,
        floor=floor,
        expected_st=_shipping_st(rows, tokens * hidden * 2, algorithm, tp),
        algorithm=algorithm,
    )
    _check(
        label,
        [
            f"rank {rank}: resolved codecs {row['rs_codec']}/{row['ag_codec']}"
            for rank, row in enumerate(rows)
            if (row["rs_codec"], row["ag_codec"]) != (rs_codec, ag_codec)
        ],
    )
    return _summary(rows)


@benchmark()
def test_quick_allreduce_transport(tokens, hidden, tp, algorithm, super_tile, block):
    """fp16 wire, exact-grid input: bit-identical to the fp32 reference.

    Exercises chunk/slot addressing, the flag protocol and the super-tile loop
    with the codec taken out of the picture. It does not check the accumulate
    order: on the 1/16 grid every partial sum is exact, so any order gives the
    same bits. The one-shot test checks its order against ``_rank_order_sum``,
    and the codec tests cover the arithmetic. With super_tile None the engine
    walks its ladder, and the ``*_used`` columns name the geometry that ran;
    pinned, there is no selection to check.
    """
    rows = _result(
        _transport_key(tp, algorithm, super_tile, block),
        (tokens, hidden, "exact", False),
    )
    _check(
        f"tp={tp} {algorithm} {tokens}x{hidden} st={super_tile} block={block} "
        "fp16-exact",
        [
            f"rank {rank}: {row['n_mismatch']} mismatched elements, "
            f"max |err| {row['max_abs_err']:.3e}, "
            f"first bad flat index {row['first_bad']}"
            for rank, row in enumerate(rows)
            if row["n_mismatch"]
        ],
    )
    return {
        "gfx": ARCH,
        "st_used": rows[0]["st_used"],
        "block_used": rows[0]["block_used"],
        "n_mismatch": max(r["n_mismatch"] for r in rows),
        "max_abs_err": max(r["max_abs_err"] for r in rows),
    }


def _hier_local_key(tp: int, local_ag: str, super_tile=None, block=None):
    """The hierarchical engine with its local all-gather pinned: on the shipping
    ladder and codecs when *super_tile* is None, else on the fp16 wire with
    that geometry pinned at ``TRANSPORT_GRID_CAP``."""
    kw = {"algorithm": "hier", "local_ag": local_ag}
    if super_tile is not None:
        kw.update(
            rs_codec="fp16",
            x_codec="fp16",
            ag_codec="fp16",
            super_tile=super_tile,
            grid_cap=TRANSPORT_GRID_CAP,
            block=block,
        )
    return _key(tp, **kw)


@benchmark()
def test_quick_allreduce_hier_local(
    tokens, hidden, tp, local_ag, check, super_tile=None, block=None
):
    """The hierarchical schedule with its local all-gather pinned; correctness
    only.

    *check* is ``exact`` (the fp16 wire on an exact-grid input, bit-identical
    to the fp32 reference, at the pinned geometry), ``normal`` (the default
    codecs on the shipping ladder, held to the SQNR floor) or ``run_ahead``.
    """
    label = (
        f"tp={tp} hier {local_ag} all-gather {tokens}x{hidden} {check} "
        f"st={super_tile} block={block}"
    )
    key = _hier_local_key(tp, local_ag, super_tile, block)
    if check == "exact":
        rows = _result(key, (tokens, hidden, "exact", False))
        fails = [
            f"rank {rank}: {row['n_mismatch']} mismatched elements, "
            f"max |err| {row['max_abs_err']:.3e}, "
            f"first bad flat index {row['first_bad']}"
            for rank, row in enumerate(rows)
            if row["n_mismatch"]
        ]
        fails += [
            f"rank {rank}: ran {row['local']}"
            for rank, row in enumerate(rows)
            if row["local"] != local_ag
        ]
        _check(label, fails)
    elif check == "normal":
        rows = _result(key, (tokens, hidden, "normal", False))
        _check_sqnr(
            label,
            rows,
            floor=SQNR_MIN_DB,
            expected_st=_shipping_st(rows, tokens * hidden * 2, "hier", tp),
            algorithm="hier",
        )
    else:
        rows = _result(key, (tokens, hidden, "run_ahead", False))
        _check(label, _run_ahead_fails(rows, "hier"))
    return {
        "gfx": ARCH,
        "local": local_ag,
        "rs_codec": rows[0].get("rs_codec"),
        "ag_codec": rows[0].get("ag_codec"),
        "st_used": rows[0].get("st_used"),
        "lanes_differing": max(r["lanes_differing"] for r in rows),
        "sqnr_db": min(r["sqnr_db"] for r in rows),
        "n_mismatch": (
            max(r["n_mismatch"] for r in rows) if check == "exact" else None
        ),
    }


def _forced_groups(tp: int, split: str) -> str:
    """The ``AITER_FLY_AR_GROUPS`` value of a ``FORCED_HIER_CASES`` split."""
    if split == "interleaved":
        groups = (tuple(range(0, tp, 2)), tuple(range(1, tp, 2)))
    else:
        groups = _env_groups(tp) or (tuple(range(tp // 2)), tuple(range(tp // 2, tp)))
    return ";".join(",".join(str(r) for r in g) for g in groups)


def _forced_hier_key(
    tp, split, local=None, super_tile=None, block=None, inbox_memory=None
):
    kw = {"algorithm": "hier", "groups_env": _forced_groups(tp, split)}
    if local is not None:
        kw.update(local_ag=local)
    if super_tile is not None:
        kw.update(
            rs_codec="fp16",
            x_codec="fp16",
            ag_codec="fp16",
            super_tile=super_tile,
            grid_cap=TRANSPORT_GRID_CAP,
            block=block,
        )
    if inbox_memory is not None:
        kw["inbox_memory"] = inbox_memory
    return _key(tp, **kw)


@benchmark()
def test_quick_allreduce_hier_forced(
    tp,
    split,
    check,
    local,
    super_tile,
    block,
    tokens,
    hidden,
    inbox_memory,
):
    """The hierarchical schedule on a host that does not split, with the
    split forced through ``AITER_FLY_AR_GROUPS`` (``FORCED_HIER_CASES``);
    correctness only.

    Every rank must have built its engine on the forced groups and on the
    Lamport handshake. *check* is ``exact`` (the fp16 wire on an exact-grid input,
    bit-identical to the fp32 reference, on the pinned local laps),
    ``normal`` (the default codecs, held to the SQNR floor, on the expected
    super-tile), ``graph`` (``normal``, replayed in a CUDA graph),
    ``run_ahead`` or ``boundary`` (``BOUNDARY_FILL``).
    """
    from aiter.ops.flydsl.comm_collectives_host_shared import parse_groups_env

    groups_env = _forced_groups(tp, split)
    label = (
        f"tp={tp} hier forced {groups_env} {check} {tokens}x{hidden} "
        f"local={local} st={super_tile} block={block} inbox={inbox_memory}"
    )
    key = _forced_hier_key(tp, split, local, super_tile, block, inbox_memory)
    rows = _result(key, _check_case(tokens, hidden, check))
    want = parse_groups_env(groups_env, tp)
    fails = [
        f"rank {rank}: built on groups {row['groups']}, handshake "
        f"{row['handshake']}"
        for rank, row in enumerate(rows)
        if row["groups"] != want or row["handshake"] != "lamport"
    ]
    if check == "exact":
        fails += _identity_fails(rows, "hier")
        fails += [
            f"rank {rank}: {row['n_mismatch']} mismatched elements, "
            f"max |err| {row['max_abs_err']:.3e}, "
            f"first bad flat index {row['first_bad']}"
            for rank, row in enumerate(rows)
            if row["n_mismatch"]
        ]
        fails += [
            f"rank {rank}: ran {row['local']}"
            for rank, row in enumerate(rows)
            if row["local"] != local
        ]
        _check(label, fails)
    elif check in ("normal", "graph"):
        _check(label, fails)
        _check_sqnr(
            label,
            rows,
            floor=HIER_SQNR_MIN_DB,
            expected_st=_shipping_st(rows, tokens * hidden * 2, "hier", tp),
            algorithm="hier",
        )
    elif check == "boundary":
        _check(label, fails + _boundary_fails(rows, "hier"))
    else:
        _check(label, fails + _run_ahead_fails(rows, "hier"))
    sqnr = "finite_sqnr_db" if check == "boundary" else "sqnr_db"
    return {
        "gfx": ARCH,
        "groups": groups_env,
        "local": rows[0].get("local"),
        "rs_codec": rows[0].get("rs_codec"),
        "ag_codec": rows[0].get("ag_codec"),
        "st_used": rows[0].get("st_used"),
        "lanes_differing": max(r["lanes_differing"] for r in rows),
        "sqnr_db": min(r[sqnr] for r in rows),
        "n_mismatch": (
            max(r["n_mismatch"] for r in rows) if check == "exact" else None
        ),
    }


def _check_case(tokens, hidden, check):
    """The ``_run_rank`` case of a row's *check*: ``graph`` is the ``normal``
    fill replayed in a CUDA graph, ``boundary`` is ``BOUNDARY_FILL``, and the
    others name their fill."""
    fill = {"graph": "normal", "boundary": BOUNDARY_FILL}.get(check, check)
    return (tokens, hidden, fill, check == "graph")


def _lamport_finegrained_key(tp, super_tile, block):
    """A pinned geometry on the fp16 wire and the default knobs, or the
    ``LAMPORT_FINEGRAINED_LINK`` ladder as shipped."""
    if super_tile is None:
        return _key(tp, algorithm="mesh", link=LAMPORT_FINEGRAINED_LINK)
    return _key(
        tp,
        algorithm="mesh",
        handshake="lamport",
        inbox_memory="finegrained",
        rs_codec="fp16",
        ag_codec="fp16",
        super_tile=super_tile,
        grid_cap=TRANSPORT_GRID_CAP,
        block=block,
    )


@benchmark()
def test_quick_allreduce_lamport_finegrained(
    tp, check, super_tile, block, tokens, hidden
):
    """The mesh on the Lamport handshake and a fine-grained inbox, which
    re-arms a round late (``LAMPORT_FINEGRAINED_CASES``); correctness only.
    *check* is ``exact`` (the fp16 wire, bit-identical to the fp32
    reference), ``run_ahead`` or ``boundary`` (``BOUNDARY_FILL``)."""
    label = (
        f"tp={tp} mesh lamport finegrained {check} {tokens}x{hidden} "
        f"st={super_tile} block={block}"
    )
    rows = _result(
        _lamport_finegrained_key(tp, super_tile, block),
        _check_case(tokens, hidden, check),
    )
    fails = [
        f"rank {rank}: ran handshake {row['handshake']} on {row['inbox_memory']}"
        for rank, row in enumerate(rows)
        if row["handshake"] != "lamport" or row["inbox_memory"] != "finegrained"
    ]
    if check == "exact":
        fails += _identity_fails(rows, "mesh")
        fails += [
            f"rank {rank}: {row['n_mismatch']} mismatched elements, "
            f"max |err| {row['max_abs_err']:.3e}, "
            f"first bad flat index {row['first_bad']}"
            for rank, row in enumerate(rows)
            if row["n_mismatch"]
        ]
    elif check == "boundary":
        fails += _boundary_fails(rows, "mesh")
    else:
        fails += _run_ahead_fails(rows, "mesh")
    _check(label, fails)
    sqnr = "finite_sqnr_db" if check == "boundary" else "sqnr_db"
    return {
        "gfx": ARCH,
        "st_used": rows[0].get("st_used"),
        "lanes_differing": max(r["lanes_differing"] for r in rows),
        "sqnr_db": min(r[sqnr] for r in rows),
        "n_mismatch": (
            max(r["n_mismatch"] for r in rows) if check == "exact" else None
        ),
    }


def _run_ahead_fails(rows: list[dict], algorithm: str) -> list[str]:
    fails = _identity_fails(rows, algorithm)
    fails += [
        f"rank {rank}: SQNR {row['sqnr_db']:.2f} dB < {SQNR_MIN_DB} over "
        f"{row['calls']} calls"
        for rank, row in enumerate(rows)
        if row["sqnr_db"] < SQNR_MIN_DB
    ]
    fails += [
        f"rank {rank}: min-tile SQNR {row['min_tile_sqnr_db']:.2f} dB < "
        f"{TILE_SQNR_MIN_DB} over {row['calls']} calls"
        for rank, row in enumerate(rows)
        if row["min_tile_sqnr_db"] < TILE_SQNR_MIN_DB
    ]
    return fails


@benchmark()
def test_quick_allreduce_run_ahead(tokens, hidden, tp, algorithm):
    """Back-to-back calls with new inputs, under rank skew; correctness only."""
    rows = _result(_ship_key(tp, algorithm, None), (tokens, hidden, "run_ahead", False))
    fails = _run_ahead_fails(rows, algorithm)
    _check(f"tp={tp} {algorithm} run-ahead", fails)
    return {
        "gfx": ARCH,
        "calls": rows[0]["calls"],
        "lanes_differing": max(r["lanes_differing"] for r in rows),
        "sqnr_db": min(r["sqnr_db"] for r in rows),
    }


@benchmark()
def test_quick_allreduce_coverage(tp, algorithm, window):
    """Every kernel production dispatch can select on this host ran in the
    shipping sweep.

    The engine's own ``cfgs_for`` is the reference, so a retuned ladder or
    policy that the payload derivation does not follow fails here rather than
    silently leaving a kernel untested.
    """
    key = _ship_key(tp, algorithm, None)
    by_case = {c: _result(key, c) for c in _CASES[key]}
    production = set(next(iter(by_case.values()))[0]["production_cfgs"])
    ran = {
        tuple(rows[0]["cfg_used"])
        for case, rows in by_case.items()
        if case[2] == "normal"
    }
    missing = _cfg_labels(production - ran)
    _check(
        f"tp={tp} {algorithm} coverage of {window}",
        [f"production kernels never run: {missing}"] if missing else [],
    )
    return {
        "gfx": ARCH,
        "production_kernels": _cfg_labels(production),
        "missing": missing,
    }


def _cfg_labels(cfgs) -> list[tuple]:
    """Engine keys in build order, with ``MeshKnobs`` in their string form
    (``""`` at the defaults), for a summary table."""
    return [
        tuple(str(v) if isinstance(v, MeshKnobs) else v for v in cfg)
        for cfg in sorted(cfgs, key=_engine_sort_key)
    ]


@benchmark()
def test_quick_allreduce_low_latency_knobs(tp, block):
    """The low-latency knobs (``LL_KNOB_COVERAGE``) on a rung at *block*, against
    the default knobs at the block that tiles alike: bit for bit, the same on
    every rank, over back-to-back calls with a rank dragged, on payloads up to
    the rung's end (``LL_RUNGS``). At TP8 only the cases with 8 atoms run.
    """
    tunings = tuple(t for t in LL_KNOB_COVERAGE if MeshKnobs.parse(t).atoms % tp == 0)
    _, shapes = LL_RUNGS[block]
    ranks = _spawn(
        _knob_rank,
        tp,
        tunings=tunings,
        shapes=shapes,
        ladders=functools.partial(_ll_ladders, block),
    )
    return _check_knob_rows(
        f"tp={tp} mesh lamport low-latency knobs block={block}", ranks
    )


@benchmark()
def test_quick_allreduce_one_tile_guard(tp):
    """A ladder whose ``one_tile`` rung could get more tiles than its grid (the
    last rung, or one reaching 64 MiB) is rejected at construction on every rank."""
    fails = [f for rank_fails in _spawn(_one_tile_guard_rank, tp) for f in rank_fails]
    _check(f"tp={tp} one_tile guard", fails)
    return {"gfx": ARCH, "rejected": not fails}


def _check_knob_rows(label: str, ranks: list) -> dict:
    """Fail *label* on any knob row of *ranks* that differs from the default
    build, differs between ranks or falls under ``SQNR_MIN_DB``."""
    fails = []
    for rank, rank_rows in enumerate(ranks):
        for row in rank_rows:
            where = f"rank {rank} [{row['tuning']}]"
            if row["differing_from_default"]:
                fails.append(
                    f"{where}: {row['differing_from_default']} lanes differ from "
                    "the default-knob build"
                )
            if row["lanes_differing"]:
                fails.append(
                    f"{where}: {row['lanes_differing']} lanes differ between ranks"
                )
            if row["sqnr_db"] < SQNR_MIN_DB:
                fails.append(f"{where}: SQNR {row['sqnr_db']:.2f} dB < {SQNR_MIN_DB}")
    _check(label, fails)
    return {
        "gfx": ARCH,
        "tunings": len(ranks[0]),
        "calls": ranks[0][0]["calls"],
        "differing_from_default": max(
            r["differing_from_default"] for rr in ranks for r in rr
        ),
        "lanes_differing": max(r["lanes_differing"] for rr in ranks for r in rr),
        "sqnr_db": min(r["sqnr_db"] for rr in ranks for r in rr),
    }


@benchmark()
def test_quick_allreduce_dispatch(tp):
    """Production dispatch with ``AITER_FLY_AR=1``: the quick-reduce slot builds the
    FlyDSL mesh/ring engines and ``CudaCommunicator.all_reduce`` routes each payload
    in a schedule's window to it, reducing it within the INT4 floor.
    """
    ranks = _dispatch_ranks(tp)
    fails = []
    for rank, r in enumerate(ranks):
        if not r["built"]:
            fails.append(
                f"rank {rank}: the FlyDSL backend was not built under AITER_FLY_AR=1"
            )
            continue
        if not any(p["expect_served"] for p in r["probes"]):
            fails.append(f"rank {rank}: no payload landed in a dispatch window")
        for p in r["probes"]:
            if p["served"] != p["expect_served"]:
                fails.append(
                    f"rank {rank}: {p['nbytes']} B routed to FlyDSL={p['served']}, "
                    f"expected {p['expect_served']} ({p['algorithm']})"
                )
            elif p["served"] and p["ran"] != [p["algorithm"]]:
                fails.append(
                    f"rank {rank}: {p['nbytes']} B ran {p['ran']}, expected "
                    f"[{p['algorithm']!r}]"
                )
            if p["expect_served"] and p["sqnr_db"] < SQNR_MIN_DB:
                fails.append(
                    f"rank {rank}: {p['nbytes']} B SQNR {p['sqnr_db']:.2f} dB below "
                    f"the {SQNR_MIN_DB} dB floor"
                )
    _check(f"tp={tp} dispatch", fails)
    probes0 = ranks[0]["probes"]
    served = [p for p in probes0 if p["expect_served"]]
    return {
        "gfx": ARCH,
        "built": ranks[0]["built"],
        "served_probes": len(served),
        "total_probes": len(probes0),
        "min_sqnr_db": min((p["sqnr_db"] for p in served), default=float("nan")),
    }


# Fused epilogue: FlyQuickAllReduceRMSNorm (all-reduce + residual add + RMSNorm)
# ---------------------------------------------------------------------------

RMS_EPS = 1e-6

# Floor for the fused ``out`` and ``residual_out`` against the fp32 oracle.
#
# Lower than SQNR_MIN_DB, and not because the epilogue is noisy: the reference
# for a fused run adds the residual, and the residual is signal the all-reduce
# noise is measured against. The numbers land 21-27 dB across TP2..TP8, so 18.0
# leaves the same headroom the plain floor does.
FUSED_SQNR_MIN_DB = 18.0

# ``out`` recomputed from the kernel's own ``residual_out`` must match the
# kernel's ``out``. Both are bf16 and the two rstds differ (the kernel norms the
# unrounded fp32 x, this reference norms the rounded bf16 one), so it is a high
# floor rather than equality -- but far above anything a row-grouping or
# weight-indexing bug could survive, since those move whole rows.
FUSED_SELF_SQNR_MIN_DB = 40.0

# Sentinel rows after each fused output. A tile holds at most ATOMS (8) rows, so
# a partial last tile has at most 7 dead rows; 8 covers every one of them. The
# bits are a bf16 NaN, which no live store produces.
_GUARD_ROWS = 8
_GUARD_BITS = 0x7FC1

# The fused kernel against the unfused one -- ``FlyQuickAllReduce.allreduce``
# then an fp32 add + RMSNorm -- on the same schedule and block. Both quantize
# the same tiles the same way, so the only difference is the bf16 rounding of
# the reduced sum that the fused kernel skips: a tight tolerance, not an SQNR.
UNFUSED_RTOL = 2e-2
UNFUSED_ATOL = 2e-2
UNFUSED_ERR_RATIO = 0.01


def _live_scale_idx(rows: int, hidden: int, device) -> torch.Tensor:
    """Flat indices of the real rows in the shuffled e8m0 scale buffer of
    ``mxfp4_scale_shape(rows, hidden)``, whose padding rows hold garbage."""
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        mxfp4_scale_shape,
    )

    scale_n = mxfp4_scale_shape(rows, hidden)[1]
    x = torch.arange(rows, device=device)[:, None]
    y = torch.arange(hidden // 32, device=device)[None, :]
    idx = (
        (x // 32) * scale_n * 32
        + (y // 8) * 256
        + (y % 4) * 64
        + (x % 16) * 4
        + (y % 8) // 4 * 2
        + (x % 32) // 16
    )
    return idx.flatten()


def _mxfp4_buffers(rows: int, hidden: int, device) -> tuple[torch.Tensor, ...]:
    """Packed fp4x2 values and shuffled e8m0 scales of an MXFP4 call."""
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        mxfp4_scale_shape,
    )

    return (
        torch.empty((rows, hidden // 2), dtype=torch.uint8, device=device),
        torch.empty(mxfp4_scale_shape(rows, hidden), dtype=torch.uint8, device=device),
    )


def _fused_inputs(tokens, hidden, rank, device):
    """Per-rank input, and the residual and gain every rank shares.

    Values stay inside fp16's exponent range so the ``fp16`` passthrough wire
    is genuinely lossless -- the exactness case below depends on it.

    ``inp`` and ``residual`` are followed by _GUARD_ROWS rows of ones. A load
    past row M would otherwise read whatever the allocator left there -- which
    can be a previous case's NaN sentinel, and a dead row computed from it
    writes the sentinel's own bits back, hiding the store the guard is for.
    """

    def _head(values):
        buf = torch.ones(tokens + _GUARD_ROWS, hidden, dtype=dtypes.bf16, device=device)
        buf[:tokens] = values.to(device, dtypes.bf16)
        return buf[:tokens]

    g = torch.Generator().manual_seed(1234 + rank)
    inp = _head(torch.randn(tokens, hidden, generator=g) * 0.25)
    gs = torch.Generator().manual_seed(99)
    residual = _head(torch.randn(tokens, hidden, generator=gs) * 0.5)
    weight = (torch.randn(hidden, generator=gs) * 0.1 + 1.0).to(device, dtypes.bf16)
    return inp, residual, weight


def _run_rank_fused(
    rank: int,
    tp: int,
    init_method: str,
    cases: list[tuple],
    algorithm: str,
    codecs: tuple[str | None, str | None],
    solo: bool,
    engine_kw: dict | None = None,
    eps: float = 1e-6,
    unfused: bool = False,
    mxfp4: bool = False,
    own_dist: bool = True,
) -> list[dict]:
    """One rank of a fused run, over every case in one spawn.

    With *own_dist* False the process group is already up (``_ci_rank``): the
    engines are closed at the end, the group is left alone.

    Every case rides a single engine object and a single process, as the plain
    worker above does. That is not only startup cost: each fused engine holds an
    IPC inbox per (hidden, super-tile) rung, hundreds of MiB at the ring's high
    rungs, and a pool per test leaves those in flight while the next pool tries
    to allocate. ``FlyQuickAllReduceRMSNorm`` builds per-hidden engines on
    demand, so one object covers every width here.

    A case is ``(tokens, hidden)`` or ``(tokens, hidden, gemma_norm, inplace)``:
    ``gemma_norm`` scales by ``1 + weight``, and ``inplace`` passes the same
    tensor as ``residual_in`` and ``residual_out``.

    ``solo`` zeroes every rank but 0, which -- paired with the ``fp16``
    passthrough wire -- makes the all-reduce exact. That is the only
    configuration in which ``residual_out`` can be checked for bit-equality,
    and it is the cheapest detector for a dropped bf16 round-trip: SQNR on a
    quantized wire is far too loose to notice one, and the error it hides
    compounds per layer.

    ``unfused`` also runs ``FlyQuickAllReduce`` on the same schedule, codecs and
    block, and grades the fused outputs against its all-reduce followed by an
    fp32 add + RMSNorm (see ``UNFUSED_RTOL``). Only where the plain kernel has
    the fused block and the row is not padded; elsewhere the columns are None.

    ``mxfp4`` also runs ``allreduce_rmsnorm_mxfp4`` where the engine supports
    it (gfx950): its ``out`` and ``residual_out`` must equal the bf16 call's
    bit for bit, and its packed values and live scales must equal
    ``per_1x32_f4_quant_hip(out, shuffle=True)``.
    """
    import torch.distributed as dist

    from aiter.ops.flydsl.quick_allreduce import (
        FlyQuickAllReduce,
        FlyQuickAllReduceRMSNorm,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    if own_dist:
        gloo = _join_world(rank, tp, init_method, device)
    else:
        # aiter.dist's own CPU group (``_ci_rank``): no extra Gloo group per job.
        gloo = get_tp_group().cpu_group
    rs_codec, ag_codec = codecs

    engines = []
    eng = FlyQuickAllReduceRMSNorm(
        group=gloo,
        device=device,
        rank=rank,
        world_size=tp,
        algorithm=algorithm,
        rs_codec=rs_codec,
        ag_codec=ag_codec,
        **(engine_kw or {}),
    )
    engines.append(eng)
    # The cases here are deliberately small; the floor is a speed policy, not a
    # correctness limit, so it must not decide what this test covers.
    eng.min_bytes = 0

    # The unfused all-reduce per fused block, pinned to it: the plain ladder
    # picks its own block by payload, and a different block quantizes different
    # tiles. Built on first use, which every rank reaches in the same order.
    plains = {}

    def _plain(block: int):
        if block not in plains:
            plains[block] = FlyQuickAllReduce(
                group=gloo,
                device=device,
                rank=rank,
                world_size=tp,
                algorithm=algorithm,
                rs_codec=rs_codec,
                ag_codec=ag_codec,
                min_bytes=0,
                ladder=(
                    TwoShotRung(min_bytes=0, super_tile=1, grid_cap=64, block=block),
                ),
            )
            engines.append(plains[block])
            plains[block].preload()
        return plains[block]

    mxfp4 = mxfp4 and eng.supports_mxfp4
    rows = []
    try:
        for case in cases:
            tokens, hidden = case[:2]
            gemma_norm, inplace = case[2:] or (False, False)
            inp, residual, weight = _fused_inputs(tokens, hidden, rank, device)
            if gemma_norm:
                # The same gain as the other cases, as Gemma stores it.
                weight = (weight.to(torch.float32) - 1.0).to(dtypes.bf16)
            gain = weight.to(torch.float32) + (1.0 if gemma_norm else 0.0)
            if solo and rank != 0:
                inp.zero_()

            # Build and JIT this width up front, so the checked call below is
            # never the one that compiles. It must cover every build the calls
            # below pick.
            eng.preload(hidden)
            if mxfp4:
                eng.preload(hidden, mxfp4=True)
            preloaded = set(eng._by_cfg)

            # Both outputs are the head of a buffer with a sentinel tail of
            # _GUARD_ROWS rows, so a store past row M -- a dead row of a partial
            # last tile -- shows up here rather than in whatever allocation
            # happens to follow the tensor.
            guard = torch.full(
                (2, tokens + _GUARD_ROWS, hidden), _GUARD_BITS, dtype=torch.int16
            ).to(device)
            out = guard[0, :tokens].view(dtypes.bf16)
            res_out = guard[1, :tokens].view(dtypes.bf16)
            res_in = residual
            if inplace:
                # Overwritten by the call; the tail keeps the sentinel.
                res_out.copy_(residual)
                res_in = res_out
            eng.allreduce_rmsnorm(
                inp,
                res_in,
                weight,
                eps,
                out=out,
                residual_out=res_out,
                gemma_norm=gemma_norm,
            )
            torch.cuda.synchronize()
            dist.barrier()
            tail_intact = bool((guard[:, tokens:] == _GUARD_BITS).all())

            # fp32 oracle of the contract, through an untimed NCCL all-reduce.
            ar = inp.to(torch.float32)
            dist.all_reduce(ar, group=dist.group.WORLD)
            x = ar.to(dtypes.bf16).to(torch.float32) + residual.to(torch.float32)
            res_ref = x.to(dtypes.bf16)
            rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
            out_ref = (x * rstd * gain).to(dtypes.bf16)

            # The epilogue judged on its own, with the codec noise factored
            # out: re-norm the kernel's residual_out and compare to its out.
            xr = res_out.to(torch.float32)
            out_self = (
                xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + eps) * gain
            ).to(dtypes.bf16)

            nbytes = int(inp.numel()) * 2
            num_tiles = max(1, -(-nbytes // eng._tile_bytes(hidden)))
            cfg = eng._pick_cfg(hidden, nbytes, num_tiles)
            block = eng._by_cfg[cfg][1]["block"]
            handshake = eng._by_cfg[cfg][1]["handshake"]
            row = {
                "rank": rank,
                "tokens": tokens,
                "hidden": hidden,
                "gemma": gemma_norm,
                "inplace": inplace,
                "variant": eng.variant(hidden, nbytes),
                "block": block,
                "low_latency": cfg[3],
                "knobs": str(cfg[4]),
                "handshake": handshake,
                "out_sqnr_db": _sqnr_db(
                    out.to(torch.float32), out_ref.to(torch.float32)
                ),
                "res_sqnr_db": _sqnr_db(
                    res_out.to(torch.float32), res_ref.to(torch.float32)
                ),
                "self_sqnr_db": _sqnr_db(
                    out.to(torch.float32), out_self.to(torch.float32)
                ),
                "res_exact": bool(torch.equal(res_out, res_ref)),
                "tail_intact": tail_intact,
                "finite": bool(torch.isfinite(out.to(torch.float32)).all()),
                # Cheap cross-rank fingerprints; see the mesh identity test.
                "out_bits": int(
                    out.view(torch.int16).to(torch.int64).abs().sum().item()
                ),
                "res_bits": int(
                    res_out.view(torch.int16).to(torch.int64).abs().sum().item()
                ),
                # None where not run; see ``unfused`` and ``mxfp4`` above.
                "unfused_out_err": None,
                "unfused_res_err": None,
                "mxfp4_equal": None,
            }

            # Only where the plain kernel can run the fused block on the same
            # tiles: not on a block it does not build, nor on a padded row.
            if (
                unfused
                and block in SUPPORTED_BLOCKS
                and eng.pads_hidden(hidden) == hidden
            ):
                ar_q = torch.empty_like(inp)
                _plain(block).allreduce(inp, ar_q)
                xq = ar_q.to(torch.float32) + residual.to(torch.float32)
                rstd_q = torch.rsqrt(xq.pow(2).mean(-1, keepdim=True) + eps)
                tag = f"rank {rank} {tokens}x{hidden}"
                for key, got, want in (
                    ("unfused_out_err", out, xq * rstd_q * gain),
                    ("unfused_res_err", res_out, xq),
                ):
                    row[key] = float(
                        checkAllclose(
                            want.to(dtypes.bf16).to(torch.float32),
                            got.to(torch.float32),
                            rtol=UNFUSED_RTOL,
                            atol=UNFUSED_ATOL,
                            tol_err_ratio=UNFUSED_ERR_RATIO,
                            printLog=False,
                            msg=f"{tag} {key}",
                        )
                    )
                del ar_q, xq, rstd_q

            if mxfp4:
                out_q = torch.empty_like(out)
                res_out_q = torch.empty_like(res_out)
                res_in_q = residual
                if inplace:
                    res_out_q.copy_(residual)
                    res_in_q = res_out_q
                q, q_s = _mxfp4_buffers(tokens, hidden, device)
                eng.allreduce_rmsnorm_mxfp4(
                    inp,
                    res_in_q,
                    weight,
                    eps,
                    q,
                    q_s,
                    out=out_q,
                    residual_out=res_out_q,
                    gemma_norm=gemma_norm,
                )
                torch.cuda.synchronize()
                ref_q, ref_s = aiter.per_1x32_f4_quant_hip(out_q, shuffle=True)
                live = _live_scale_idx(tokens, hidden, device)
                row["mxfp4_equal"] = (
                    torch.equal(out_q, out)
                    and torch.equal(res_out_q, res_out)
                    and torch.equal(q, ref_q.view(torch.uint8))
                    and torch.equal(
                        q_s.flatten()[live], ref_s.view(torch.uint8).flatten()[live]
                    )
                )
                dist.barrier()
                del out_q, res_out_q, res_in_q, q, q_s, ref_q, ref_s, live

            row["preloaded"] = set(eng._by_cfg) == preloaded
            rows.append(row)
            del inp, residual, res_in, weight, gain, out, res_out, ar, x, res_ref
            del out_ref, xr, out_self, guard
            torch.cuda.empty_cache()
    finally:
        # A faster rank must not free its IPC inbox while a peer's kernel
        # still reads or writes it.
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        for e in engines:
            e.close()
        if own_dist:
            _leave_world()
    return rows


def _spawn_ranks(worker, world_size: int, *, timeout: float | None = None, **kwds):
    """*worker* once per rank in a spawn pool, with ``rank``, ``tp`` and
    ``init_method`` added to *kwds*. Returns each rank's result."""
    timeout = float(os.environ.get("FLYDSL_QR_TIMEOUT", str(timeout or 3600)))
    if worker in _SHARED_TARGETS:
        return _shared(world_size, worker, kwds, timeout)
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    pool = get_context("spawn").Pool(processes=world_size)
    try:
        futs = [
            pool.apply_async(
                worker,
                kwds={
                    "rank": rank,
                    "tp": world_size,
                    "init_method": init_method,
                    **kwds,
                },
            )
            for rank in range(world_size)
        ]
        # A fused build is a persistent kernel whose blocks wait on the same
        # block id at every peer, so a co-residency bug hangs rather than
        # returning a wrong number. The timeout is what turns that into a
        # failed test instead of a wedged run.
        ranks = [f.get(timeout=timeout) for f in futs]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return ranks


def _spawn_fused(
    world_size: int,
    cases: list[tuple],
    *,
    algorithm: str = "ring",
    codecs: tuple[str | None, str | None] = (None, None),
    solo: bool = False,
    engine_kw: dict | None = None,
    eps: float = RMS_EPS,
    unfused: bool = False,
    mxfp4: bool = False,
) -> list[list[dict]]:
    return _spawn_ranks(
        _run_rank_fused,
        world_size,
        cases=cases,
        algorithm=algorithm,
        codecs=codecs,
        solo=solo,
        engine_kw=engine_kw,
        eps=eps,
        unfused=unfused,
        mxfp4=mxfp4,
    )


_FUSED_BATCH_CACHE: dict[tuple, dict[tuple, list[dict]]] = {}


def _fused_batch(key: tuple, cases: list[tuple], **spawn_kwargs) -> dict:
    """One ``_spawn_fused`` per *key*, memoized, indexed by case.

    Same bargain as ``_result`` above and for a sharper reason: a fused
    engine's IPC inboxes are large, and a pool per test leaves the previous
    one's still resident when the next allocates.
    """
    if key not in _FUSED_BATCH_CACHE:
        _ensure_ci()
    if key not in _FUSED_BATCH_CACHE:
        ranks = _spawn_fused(key[0], cases, **spawn_kwargs)
        _FUSED_BATCH_CACHE[key] = {
            case: [rank_rows[i] for rank_rows in ranks] for i, case in enumerate(cases)
        }
    return _FUSED_BATCH_CACHE[key]


#: The fused mesh is tested at both super-tile paths it has: ST=1 carries the
#: own share and chunk in registers across the waits, ST>1 reloads the share
#: from the input and parks the chunk in ``out`` between its three loops.
_FUSED_MESH_STS = (1, 8)

#: Widths with no native row geometry, which run on a *padded* workgroup.
#:
#: Graded with a **lossless** wire on purpose. Padding must be invisible to the
#: answer, so under fp16 a padded build has to produce the same bits a native
#: one would.
#:
#: 2880 -> 3072 is the gpt-oss width (BLOCK 384, three waves) and is run at every
#: world size, where a rank owns 4, 2 and 1 atoms of a tile. 7680 -> 8192 at TP8
#: is the widest block there is (1024 threads, one atom per row), so a pad lane
#: reaching past it has nowhere left to hide. The ``11``-token rows leave a
#: partial last tile.
_FUSED_PAD_CASES = (
    (2, 512, 1536, "tp2-1536pad2048"),
    (2, 11, 1536, "tp2-1536pad2048-partial-tile"),
    (2, 512, 2880, "tp2-2880pad3072"),
    (4, 512, 2880, "tp4-2880pad3072"),
    (4, 11, 2880, "tp4-2880pad3072-partial-tile"),
    (8, 512, 2880, "tp8-2880pad3072"),
    (8, 11, 2880, "tp8-2880pad3072-partial-tile"),
    (8, 64, 7680, "tp8-7680pad8192-widest-block"),
)

#: Case list for the fp16 bit-exact test. The widest-block case above needs
#: 115 KiB of mesh LDS on the fp16 wire (TP8/block-1024) when gfx942 has 64 KiB.
#: On gfx942, we use the widest fp16 block that fits: block 896 (TP2, 6656 -> 7168).
#: The INT4 sqnr test keeps ``_FUSED_PAD_CASES`` (its TP8/7680 tile is 32 KiB).
_FUSED_PAD_EXACT_CASES = (
    _FUSED_PAD_CASES
    if ARCH != "gfx942"
    else tuple(
        (
            c
            if c != (8, 64, 7680, "tp8-7680pad8192-widest-block")
            else (2, 64, 6656, "tp2-6656pad7168-widest-942-block")
        )
        for c in _FUSED_PAD_CASES
    )
)

# (tp, tokens, hidden) of the lossless one-live-rank residual equality.
_FUSED_EXACT_CASES = ((2, 512, 4096),)

#: ``tokens`` is large enough that a pinned ST=8 really runs ST=8 at every
#: world size and inbox type here; the test checks it.
_FUSED_MESH_ST_EXACT_CASES = ((2, 4096, 4096), (4, 4096, 4096), (2, 4096, 1536))

# Off the row-sized-block grid: 2560 and 640 are not multiples of 128 threads
# per block, 12288 is wider than 1024.
_FUSED_REJECTED_HIDDENS = (2560, 640, 12288)

# With a lossless wire and one live rank the all-reduce is exact, so ``out``
# differs from the oracle only by rsqrt's hardware approximation.
FUSED_EXACT_OUT_SQNR_MIN_DB = 60.0


#: Cases of the pinned low-latency build and of the default mesh build at the
#: same block (``--full``), kept at the widths that have one
#: (``_low_latency_hidden_ok``).
_FUSED_LOW_LATENCY_CASES = (
    (1, 2048, False, False),
    (37, 2048, False, False),
    (256, 2048, True, False),
    (37, 4096, True, False),
    (37, 4096, False, True),
    (512, 4096, False, False),
    (512, 4096, True, True),
    (3072, 4096, True, False),
    (37, 8192, False, True),
    (1536, 8192, False, False),
    (1536, 8192, False, True),
    (4096, 8192, False, False),
    (4096, 8192, True, True),
    (16384, 8192, False, False),
    (37, 16384, True, True),
)

#: The low-latency build is a mesh build at this block.
_LOW_LATENCY_BLOCK = 256


def _low_latency_hidden_ok(hidden: int, tp: int) -> bool:
    """Whether *hidden* has a native ``_LOW_LATENCY_BLOCK``-thread mesh build:
    a row of 2048-element atoms spanning a divisor of the tile's ``ATOMS``.
    The mesh normalizes the gathered tile, so the row need not fit one rank's
    chunk, and this holds at every *tp*."""
    del tp  # a mesh row may span several ranks' chunks
    atoms_per_row, rem = divmod(hidden, 2048)
    return rem == 0 and atoms_per_row >= 1 and ATOMS % atoms_per_row == 0


def _pinned_st_kw(super_tile: int) -> dict:
    # The low-latency build is ST=1 only. Where the ladder ships it (a mesh
    # width tuned to it), an ST>1 pin means the default build at that ST.
    return {"super_tile": super_tile} | (
        {"low_latency": False} if super_tile > 1 else {}
    )


def _fused_sqnr_fails(rows: list[dict]) -> list[str]:
    """The SQNR gates of the fused cases, per rank."""
    fails = []
    for row in rows:
        if not row["finite"]:
            fails.append(f"rank {row['rank']}: non-finite output")
        if not row["tail_intact"]:
            fails.append(f"rank {row['rank']}: stored past the last row")
        if row["out_sqnr_db"] < FUSED_SQNR_MIN_DB:
            fails.append(
                f"rank {row['rank']}: out SQNR {row['out_sqnr_db']:.2f} dB < "
                f"{FUSED_SQNR_MIN_DB}"
            )
        if row["res_sqnr_db"] < FUSED_SQNR_MIN_DB:
            fails.append(
                f"rank {row['rank']}: residual_out SQNR {row['res_sqnr_db']:.2f} dB "
                f"< {FUSED_SQNR_MIN_DB}"
            )
        if row["self_sqnr_db"] < FUSED_SELF_SQNR_MIN_DB:
            fails.append(
                f"rank {row['rank']}: out vs norm(residual_out) "
                f"{row['self_sqnr_db']:.2f} dB < {FUSED_SELF_SQNR_MIN_DB} -- the "
                "epilogue disagrees with its own residual"
            )
        if not row["preloaded"]:
            fails.append(f"rank {row['rank']}: a call built an engine preload missed")
    return fails


def _fused_unfused_fails(rows: list[dict]) -> list[str]:
    """The fused outputs against the unfused all-reduce + add + RMSNorm."""
    return [
        f"rank {r['rank']}: {key} {r[key]:.4f} >= {UNFUSED_ERR_RATIO}"
        for r in rows
        for key in ("unfused_out_err", "unfused_res_err")
        if r[key] is not None and r[key] >= UNFUSED_ERR_RATIO
    ]


def _fused_mxfp4_fails(rows: list[dict]) -> list[str]:
    return [
        f"rank {r['rank']}: the MXFP4 call differs from the bf16 call + "
        "per_1x32_f4_quant_hip"
        for r in rows
        if r["mxfp4_equal"] is False
    ]


def _fused_tail_fails(rows: list[dict], why: str) -> list[str]:
    bad = [r["rank"] for r in rows if not r["tail_intact"]]
    return [f"stored past the last row on ranks {bad} -- {why}"] if bad else []


def _fused_exact_fails(rows: list[dict], why: str) -> list[str]:
    """``residual_out`` bit-exact and ``out`` near-exact, on a lossless wire."""
    bad = [r["rank"] for r in rows if not r["res_exact"]]
    fails = (
        [f"residual_out is not bit-exact on ranks {bad} with a lossless wire -- {why}"]
        if bad
        else []
    )
    fails += [
        f"rank {r['rank']}: out SQNR {r['out_sqnr_db']:.2f} dB, not above "
        f"{FUSED_EXACT_OUT_SQNR_MIN_DB}"
        for r in rows
        if not r["out_sqnr_db"] > FUSED_EXACT_OUT_SQNR_MIN_DB
    ]
    return fails


def _fused_disagree_fails(rows: list[dict]) -> list[str]:
    first = rows[0]
    return [
        f"rank {r['rank']} disagrees with rank 0"
        for r in rows
        if (r["out_bits"], r["res_bits"]) != (first["out_bits"], first["res_bits"])
    ]


def _fused_summary(rows: list[dict]) -> dict:
    return {
        "gfx": ARCH,
        "variant": rows[0]["variant"],
        "out_sqnr_db": min(r["out_sqnr_db"] for r in rows),
        "res_sqnr_db": min(r["res_sqnr_db"] for r in rows),
        "self_sqnr_db": min(r["self_sqnr_db"] for r in rows),
        "res_exact": all(r["res_exact"] for r in rows),
        "tail_intact": all(r["tail_intact"] for r in rows),
    }


def _worst_err(rows: list[dict], key: str) -> float | None:
    errs = [r[key] for r in rows if r[key] is not None]
    return max(errs) if errs else None


def _option_summary(rows: list[dict]) -> dict:
    """``_fused_summary`` plus the unfused comparison and the MXFP4 check;
    ``None`` where a column was not run."""
    mxfp4 = [r["mxfp4_equal"] for r in rows if r["mxfp4_equal"] is not None]
    return {
        **_fused_summary(rows),
        "low_latency": rows[0]["low_latency"],
        "unfused_out_err": _worst_err(rows, "unfused_out_err"),
        "unfused_res_err": _worst_err(rows, "unfused_res_err"),
        "mxfp4_equal": all(mxfp4) if mxfp4 else None,
    }


def _fused_ladder(algorithm: str, hidden: int, tp: int) -> tuple:
    """The shipped fused ladder of *algorithm* at *hidden*."""
    of = {
        "mesh": fly_policy.fused_mesh_st_ladder,
        "ring": fly_policy.fused_ring_st_ladder,
    }[algorithm]
    return of(world_size=tp, link=fly_policy.detect_link(), hidden=hidden)


def _fused_rung_grid(
    rung, ladder: tuple, *, world_size: int, cu_count: int, block: int
) -> int:
    """The persistent grid the fused engine builds *rung* with: the cap of the
    first rung of the ladder with the same ``(super_tile, low_latency, knobs)``
    (``FlyQuickAllReduceRMSNorm._ladder``), clamped to the resident workgroups
    and then to ``WGS_PER_CU`` (``LOW_LATENCY_WGS_PER_CU``) per CU, as
    ``_grid_for`` does."""
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm as Fused

    key = (rung.super_tile, rung.low_latency, rung.knobs)
    cap = next(
        r.grid_cap for r in ladder if (r.super_tile, r.low_latency, r.knobs) == key
    )
    return min(
        clamp_grid_cap(
            cap,
            arch=ARCH,
            world_size=world_size,
            super_tile=rung.super_tile,
            cu_count=cu_count,
            block=block,
        ),
        (Fused.LOW_LATENCY_WGS_PER_CU if rung.low_latency else Fused.WGS_PER_CU)
        * cu_count,
    )


def _fused_threshold_cases(walk: list, algorithm: str, tp: int) -> list[fab.FusedCase]:
    """Cases at both sides of the super-tile fallback of every ST>1 rung.

    A rung falls back to its ST=1 build below the tile count that fills the
    grid and the walk's first and last payload of a rung may both sit on one
    side of it. Each probe is the last payload before and the first at the threshold.
    """
    link = fly_policy.detect_link()
    batched = has_release_fence(resolve_inbox_flags("auto", tp, link)[1])
    cu_count = int(torch.cuda.get_device_properties(0).multi_processor_count)
    have = {(c.hidden, c.tokens) for c in walk}
    # The policy window, as the walk takes it.
    window = fly_policy.resolve_fused_policy(world_size=tp, link=link).window(
        fly_policy.AllReduceAlgorithm(algorithm), quantized=True
    )
    if window is None:
        return []
    lo, hi = window.inclusive_range()
    out = []
    for hidden in sorted({c.hidden for c in walk}):
        ladder = _fused_ladder(algorithm, hidden, tp)
        block, apr, _h_pad = _bare_fused_engine(algorithm, tp)._geom_for(hidden)
        rows = 8 // apr
        ends = [r.min_bytes - 1 for r in ladder[1:]] + [None]
        for rung, end in zip(ladder, ends):
            if rung.super_tile == 1:
                continue
            grid = _fused_rung_grid(
                rung, ladder, world_size=tp, cu_count=cu_count, block=block
            )
            edge = rung.super_tile if batched else grid + 1
            for tiles in (edge - 1, edge):
                tokens = tiles * rows
                nbytes = tokens * hidden * 2
                if (
                    tokens >= 1
                    and nbytes >= rung.min_bytes
                    and (end is None or nbytes <= end)
                    and any(c.hidden == hidden and c.rung == rung for c in walk)
                    and (hidden, tokens) not in have
                    and lo <= nbytes <= hi
                ):
                    have.add((hidden, tokens))
                    out.append(fab.FusedCase(hidden, tokens, rung))
    return out


def _shipped_cases(tp: int, algorithm: str) -> list[tuple]:
    """``(tokens, hidden, gemma_norm, inplace, case)`` of the shipped walk: the
    shapes of ``fab.fused_ladder_cases`` with the epilogue options alternated over
    them. Both are runtime flags rather than instances, so every width sees both
    without a sweep of their own."""
    walk = fab.fused_ladder_cases(algorithm, tp, fly_policy.detect_link())
    walk = walk + _fused_threshold_cases(walk, algorithm, tp)
    return [
        (c.tokens, c.hidden, bool(i % 2), bool(i // 2 % 2), c)
        for i, c in enumerate(walk)
    ]


def _run_ahead_case(tp: int, algorithm: str) -> tuple[int, int] | None:
    """``(tokens, hidden)`` of the fused run-ahead check: the smallest payload the
    shipped walk runs at hidden 4096 (any width if it has none), so the schedule
    runs a kernel that production dispatches; None where it is not dispatched."""
    walk = _shipped_cases(tp, algorithm)
    pick = [w for w in walk if w[1] == 4096] or walk
    return (pick[0][0], pick[0][1]) if pick else None


def _fused_expected_st(
    rung,
    *,
    live_bytes: int,
    block: int,
    world_size: int,
    batched: bool,
    cu_count: int,
    ladder: tuple,
) -> int:
    """Mirror of ``FlyQuickAllReduceRMSNorm._pick_cfg``: the super-tile the
    fused engine runs *live_bytes* on at a width whose geometry gives *block*,
    on the grid ``_fused_rung_grid`` gives the rung of *ladder*.
    """
    want = rung.super_tile
    if want == 1:
        return 1
    num_tiles = _num_tiles(live_bytes, block)
    if batched:
        return want if num_tiles >= want else 1
    grid = _fused_rung_grid(
        rung, ladder, world_size=world_size, cu_count=cu_count, block=block
    )
    return want if num_tiles > grid else 1


def _fused_rung_fails(
    rows: list[dict],
    case: fab.FusedCase,
    *,
    world_size: int,
    batched: bool,
    cu_count: int,
    ladder: tuple,
) -> list[str]:
    """The run took the instance of the rung the shape is meant to reach: its
    low-latency build, its Lamport knobs and handshake, and the super-tile its
    tile count selects. An ST>1 rung falls back to ST=1 below the tile count
    that fills the grid, to the ST=1 build of the same knobs."""
    rung, fails = case.rung, []
    for r in rows:
        if r["knobs"] != str(rung.knobs):
            fails.append(
                f"rank {r['rank']}: ran knobs [{r['knobs']}], the rung has "
                f"[{rung.knobs}]"
            )
        if r["handshake"] != rung.handshake:
            fails.append(
                f"rank {r['rank']}: ran handshake {r['handshake']}, the rung has "
                f"{rung.handshake}"
            )
        if r["low_latency"] != rung.low_latency:
            fails.append(
                f"rank {r['rank']}: low_latency={r['low_latency']}, the rung has "
                f"{rung.low_latency}"
            )
        expect = _fused_expected_st(
            rung,
            live_bytes=r["tokens"] * r["hidden"] * 2,
            block=r["block"],
            world_size=world_size,
            batched=batched,
            cu_count=cu_count,
            ladder=ladder,
        )
        want_st = f"_st{expect}_"
        if want_st not in r["variant"]:
            fails.append(
                f"rank {r['rank']}: ran {r['variant']}, not {want_st} of the rung "
                f"{rung}"
            )
    return fails


@benchmark()
def test_quick_allreduce_rmsnorm_shipped(tp, algorithm):
    """Every shipped instance of the fused mesh or ring, on the shipping engine.

    The shapes come from the ladder file and the dispatch policy.
    """
    walk = _shipped_cases(tp, algorithm)
    if not walk:
        shipped = algorithm in FUSED_SHIPPED_ROUTES.get(
            (ARCH, fly_policy.detect_link(), tp), ()
        )
        _check(
            f"tp={tp} fused {algorithm} shipped walk",
            (
                [f"{ARCH} ships a fused {algorithm} route here, but its walk is empty"]
                if shipped
                else []
            ),
        )
        return {"gfx": ARCH, "skipped": not shipped, "empty_walk": True}
    batch = _fused_batch(
        (tp, "shipped", algorithm),
        [w[:4] for w in walk],
        algorithm=algorithm,
        unfused=True,
        mxfp4=True,
    )
    # The super-tile a payload reaches depends on the host: whether publishes
    # batch (inbox type) and the resident-clamped grid (CU count). The fused
    # engine batches only behind a release fence -- not ``batches_publishes``,
    # whose PCIe-ring clause is the plain engine's alone.
    link = fly_policy.detect_link()
    batched = has_release_fence(resolve_inbox_flags("auto", tp, link)[1])
    cu_count = int(torch.cuda.get_device_properties(0).multi_processor_count)
    fails, rows_all = [], []
    for *case, c in walk:
        rows = batch[tuple(case)]
        rows_all.append(rows[0])
        fails += [
            f"{c.hidden}x{c.tokens}: {m}"
            for m in (
                _fused_sqnr_fails(rows)
                + _fused_disagree_fails(rows)
                + _fused_unfused_fails(rows)
                + _fused_mxfp4_fails(rows)
                + _fused_rung_fails(
                    rows,
                    c,
                    world_size=tp,
                    batched=batched,
                    cu_count=cu_count,
                    ladder=_fused_ladder(algorithm, c.hidden, tp),
                )
            )
        ]
    _check(f"tp{tp} {algorithm}", fails)
    return {
        "gfx": ARCH,
        "cases": len(walk),
        "failed": bool(fails),
        "variants": len({r["variant"] for r in rows_all}),
    }


@benchmark()
def test_quick_allreduce_rmsnorm_low_latency(tp, tokens, hidden, gemma_norm, inplace):
    """The mesh with the low-latency build pinned on every rung, graded like
    ``test_quick_allreduce_rmsnorm_shipped``.

    Production takes it only where a ladder says so, and none does on some
    links, so this is the one place it is checked everywhere.
    """
    cases = [c for c in _FUSED_LOW_LATENCY_CASES if _low_latency_hidden_ok(c[1], tp)]
    batch = _fused_batch(
        (tp, "low-latency", "mesh"),
        cases,
        algorithm="mesh",
        engine_kw={"low_latency": True, "block": _LOW_LATENCY_BLOCK},
        unfused=True,
        mxfp4=True,
    )
    rows = batch[(tokens, hidden, gemma_norm, inplace)]
    fails = (
        _fused_sqnr_fails(rows)
        + _fused_disagree_fails(rows)
        + _fused_unfused_fails(rows)
        + _fused_mxfp4_fails(rows)
    )
    fails += [
        f"rank {r['rank']} ran {r['variant']}, not the low-latency build"
        for r in rows
        if not r["low_latency"]
    ]
    _check(
        f"tp{tp} {tokens}x{hidden} gemma={gemma_norm} inplace={inplace} low-latency",
        fails,
    )
    return _option_summary(rows)


def _wide_row_case(hidden: int, tp: int) -> bool:
    """Whether the ``_LOW_LATENCY_BLOCK`` mesh row at *hidden* spans several
    ranks' reduce-scatter chunks at *tp* -- a geometry only the mesh has."""
    return _low_latency_hidden_ok(hidden, tp) and hidden // 2048 > ATOMS // tp


@benchmark()
def test_quick_allreduce_rmsnorm_wide_rows(tp, tokens, hidden, gemma_norm, inplace):
    """The default mesh build at ``_LOW_LATENCY_BLOCK`` where its row spans
    several ranks' chunks (``wide_rows``), graded like
    ``test_quick_allreduce_rmsnorm_low_latency``: the low-latency build's twin,
    and the geometry the ring cannot build."""
    cases = [c for c in _FUSED_LOW_LATENCY_CASES if _wide_row_case(c[1], tp)]
    batch = _fused_batch(
        (tp, "wide-rows", "mesh"),
        cases,
        algorithm="mesh",
        engine_kw={"block": _LOW_LATENCY_BLOCK},
        unfused=True,
        mxfp4=True,
    )
    rows = batch[(tokens, hidden, gemma_norm, inplace)]
    fails = (
        _fused_sqnr_fails(rows)
        + _fused_disagree_fails(rows)
        + _fused_unfused_fails(rows)
        + _fused_mxfp4_fails(rows)
    )
    _check(
        f"tp{tp} {tokens}x{hidden} gemma={gemma_norm} inplace={inplace} wide rows",
        fails,
    )
    return _option_summary(rows)


@benchmark()
def test_quick_allreduce_rmsnorm_padded_is_bit_exact(
    tp, tokens, hidden, label, algorithm
):
    """A padded width on a lossless wire is bit-exact, same as a native one.

    This is the test that isolates the padded addressing. The kernel runs a
    block covering ``h_pad`` and masks the lanes past the real row; a mask one
    atom too wide folds the next row's first 16 B into this row's norm, and a
    store that is not dropped overwrites the next row's first 16 B. Both move
    bits that an equality sees and that an SQNR floor would not.
    """
    batch = _fused_batch(
        (tp, "pad", algorithm),
        [(t, h) for w, t, h, _ in _FUSED_PAD_EXACT_CASES if w == tp],
        algorithm=algorithm,
        codecs=("fp16", "fp16"),
        solo=True,
    )
    rows = batch[(tokens, hidden)]
    fails = _fused_tail_fails(rows, "a dead row of the partial last tile is not masked")
    fails += _fused_exact_fails(rows, "a pad lane is reaching the real row")
    _check(f"{label}/{algorithm}", fails)
    return _fused_summary(rows)


@benchmark()
def test_quick_allreduce_rmsnorm_padded_sqnr(tp, tokens, hidden, label, algorithm):
    """Padded widths on the shipping INT4 wire, graded like the native ones.

    The bit-exact test above isolates the addressing on a lossless wire; this one
    runs the codec that ships. A padded row puts zero columns into the quantized
    tile, so a pad lane that picks up a non-zero value (or a group scale that
    straddles the row boundary) shows up as lost SQNR on ``out`` and
    ``residual_out``, or as a broken ``out`` vs ``norm(residual_out)``
    self-consistency, not as a bit difference.
    """
    batch = _fused_batch(
        (tp, "pad-sqnr", algorithm),
        [(t, h) for w, t, h, _ in _FUSED_PAD_CASES if w == tp],
        algorithm=algorithm,
    )
    rows = batch[(tokens, hidden)]
    _check(f"{label}/{algorithm}", _fused_sqnr_fails(rows))
    return _fused_summary(rows)


@benchmark()
def test_quick_allreduce_rmsnorm_residual_is_bit_exact(tp, tokens, hidden, algorithm):
    """With a lossless wire and one live rank, ``residual_out`` is exact.

    ``out`` still goes through ``rsqrt``, whose hardware approximation
    legitimately differs from torch's, so only the residual is an equality.
    This is what pins the bf16 round-trip before the residual add: keeping the
    extra fp32 mantissa bits would be *more* accurate and would silently
    diverge from the unfused path it has to match.
    """
    batch = _fused_batch(
        (tp, "exact", algorithm),
        [(tokens, hidden)],
        algorithm=algorithm,
        codecs=("fp16", "fp16"),
        solo=True,
    )
    rows = batch[(tokens, hidden)]
    _check(
        f"tp{tp} {tokens}x{hidden} {algorithm}",
        _fused_exact_fails(rows, "the bf16 round-trip or the residual add has drifted"),
    )
    return _fused_summary(rows)


#: Calls in the run-ahead loop, and how often a call's bits are checked.
_FUSED_RUN_AHEAD_ITERS = 300
_FUSED_RUN_AHEAD_CHECK = 25


def _run_rank_fused_run_ahead(
    rank: int, tp: int, init_method: str, tokens: int, hidden: int, algorithm: str
) -> dict:
    """One rank of the run-ahead and graph check of the fused mesh or ring.

    Calls the engine back to back with no sync, rank 0 delayed every third call
    by a GEMM, so the others run ahead into the next lap of the inbox flags --
    the case a quiescent call never reaches. A lossy wire is deterministic, so
    every call must reproduce call 0's bits. Then the same call is captured in
    a HIP graph, the outputs are poisoned, and every replay must reproduce them
    again.
    """

    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    gloo = _join_world(rank, tp, init_method, device)
    eng = FlyQuickAllReduceRMSNorm(
        group=gloo,
        device=device,
        rank=rank,
        world_size=tp,
        algorithm=algorithm,
    )
    eng.min_bytes = 0
    fails = []
    try:
        inp, residual, weight = _fused_inputs(tokens, hidden, rank, device)
        eng.preload(hidden)
        out = torch.empty_like(inp)
        res_out = torch.empty_like(inp)

        def call():
            eng.allreduce_rmsnorm(
                inp, residual, weight, RMS_EPS, out=out, residual_out=res_out
            )

        call()
        torch.cuda.synchronize()
        first = (out.clone(), res_out.clone())

        def same():
            return torch.equal(out, first[0]) and torch.equal(res_out, first[1])

        drag = torch.randn(4096, 4096, device=device, dtype=torch.float32)
        bad = 0
        for it in range(_FUSED_RUN_AHEAD_ITERS):
            if rank == 0 and it % 3 == 0:
                for _ in range(3):
                    drag = drag @ drag.T * 1e-6
            call()
            if it % _FUSED_RUN_AHEAD_CHECK == 0:
                torch.cuda.synchronize()
                bad += not same()
        torch.cuda.synchronize()
        bad += not same()
        if bad:
            fails.append(f"run-ahead: {bad} calls differ from call 0")

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(4):
                call()
        for replay in range(3):
            out.view(torch.int16).fill_(_GUARD_BITS)
            res_out.view(torch.int16).fill_(_GUARD_BITS)
            graph.replay()
            torch.cuda.synchronize()
            if not same():
                fails.append(f"graph replay {replay} differs from call 0")
    finally:
        eng.close()
        _leave_world()
    return {"rank": rank, "fails": fails}


@benchmark()
def test_quick_allreduce_rmsnorm_run_ahead(tp, tokens, hidden, algorithm):
    """The fused mesh or ring under rank skew and in a HIP graph (see
    ``_run_rank_fused_run_ahead``)."""
    ranks = _spawn_ranks(
        _run_rank_fused_run_ahead,
        tp,
        tokens=tokens,
        hidden=hidden,
        algorithm=algorithm,
    )
    fails = [f"rank {r['rank']}: {m}" for r in ranks for m in r["fails"]]
    _check(f"tp{tp} {tokens}x{hidden} {algorithm}", fails)
    return {"gfx": ARCH, "failed": bool(fails)}


@benchmark()
def test_quick_allreduce_rmsnorm_mesh_pinned_st_is_bit_exact(
    tp, tokens, hidden, super_tile
):
    """A pinned super-tile on a lossless wire with one live rank:
    ``residual_out`` exact.

    The own slot sits at ``self_rank * rank_atoms`` in the tile; an off-by-one
    there moves a whole atom, which only an equality sees. TP4 puts some rank's
    slot in the middle of the tile, and 1536 runs on a padded workgroup -- the
    case where ST>1's reload of the own share must take the per-row route.
    """
    batch = _fused_batch(
        (tp, "st-exact", "mesh", hidden, super_tile),
        [(tokens, hidden)],
        algorithm="mesh",
        codecs=("fp16", "fp16"),
        solo=True,
        engine_kw=_pinned_st_kw(super_tile),
    )
    rows = batch[(tokens, hidden)]
    fails = [
        f"rank {r['rank']} ran {r['variant']}, not st{super_tile}"
        for r in rows
        if f"_st{super_tile}_" not in r["variant"]
    ]
    fails += _fused_exact_fails(rows, "the own slot is misplaced")
    _check(f"tp{tp} {tokens}x{hidden} st{super_tile}", fails)
    return _fused_summary(rows)


# The fused mesh on the Lamport handshake and a fine-grained inbox, which
# re-arms a round late, one row per world size where that ships (gfx950/PCIe
# TP4 and TP8): ``(tp, algorithm, super_tile)`` on a lossless wire, one live
# rank, 4096 rows of 4096, so every block runs many super-tile groups and the
# inbox buffers rotate many times per call.
_FUSED_LAMPORT_FINEGRAINED_CASES = (
    (4, "mesh", 4),
    (8, "mesh", 1),
)
# The default run's share: TP8 only, on ``_ci_rank``'s process group.
_FUSED_LAMPORT_FINEGRAINED_SMOKE_CASES = ((8, "mesh", 1),)


def _fused_lamport_finegrained_job(tp, algorithm, super_tile):
    """``(key, cases, kwargs)`` of one ``_FUSED_LAMPORT_FINEGRAINED_CASES`` row,
    as ``_fused_batch`` and the default run's ``_ci_rank`` take it."""
    tokens = hidden = 4096
    pin = _pinned_st_kw(super_tile) if algorithm == "mesh" else {}
    kwargs = {
        "algorithm": algorithm,
        "codecs": ("fp16", "fp16"),
        "solo": True,
        "engine_kw": {
            "super_tile": super_tile,
            **pin,
            "handshake": "lamport",
            "inbox_memory": "finegrained",
        },
    }
    key = (tp, "lamport-finegrained", algorithm, hidden, super_tile)
    return key, [(tokens, hidden)], kwargs


@benchmark()
def test_quick_allreduce_rmsnorm_lamport_finegrained(tp, algorithm, super_tile):
    """The fused build on the Lamport handshake and a fine-grained inbox
    (``_FUSED_LAMPORT_FINEGRAINED_CASES``): ``residual_out`` exact."""
    tokens = hidden = 4096
    key, cases, kwargs = _fused_lamport_finegrained_job(tp, algorithm, super_tile)
    batch = _fused_batch(key, cases, **kwargs)
    rows = batch[(tokens, hidden)]
    fails = [
        f"rank {r['rank']} ran {r['variant']}, not a st{super_tile} Lamport "
        "build on a fine-grained inbox"
        for r in rows
        if not all(
            t in r["variant"]
            for t in (f"_st{super_tile}_", "_finegrained_", "_lamport")
        )
    ]
    fails += _fused_exact_fails(rows, "the late re-arm lost or reused a packet")
    _check(f"tp{tp} fused {algorithm} lamport finegrained st{super_tile}", fails)
    return _fused_summary(rows)


# The width the fused first-call-in-capture spawn declares up front.
FUSED_CAPTURE_HIDDEN = 4096
FUSED_CAPTURE_EPS = 0.5


def _capture_first_fused_rank(rank: int, tp: int, init_method: str) -> dict:
    """One rank of the fused first-call-in-capture spawn.

    Stands up the production ``QuickAllReduce`` with ``AITER_FLY_AR=1``,
    ``AITER_QUICK_REDUCE_QUANTIZATION=INT4`` and
    ``AITER_FLY_AR_FUSED_HIDDENS=FUSED_CAPTURE_HIDDEN``, and makes no eager
    fused call. The first launch of every rung the quantized fused families
    serve at that width is inside one HIP graph capture, through
    ``CudaCommunicator.fused_allreduce_rmsnorm``.

    It records the served rungs that were not loaded at init, and every FlyDSL
    compile or JIT cache load inside the capture. It then replays the graph
    and checks ``out`` and ``residual_out`` against the fp32 reference at
    ``FUSED_CAPTURE_EPS``.
    """
    import torch.distributed as dist
    from flydsl.compiler import jit_function as jf

    from aiter.dist.parallel_state import graph_capture
    from aiter.ops.flydsl.comm_collectives_host_shared import (
        launcher_loaded,
        payload_probes,
    )

    hidden = FUSED_CAPTURE_HIDDEN
    row_bytes = hidden * 2
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    os.environ["AITER_FLY_AR"] = "1"
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = "INT4"
    os.environ[fly_policy.FUSED_HIDDENS_ENV] = str(hidden)
    set_custom_all_reduce(False)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    tp_group = get_tp_group()
    gloo = tp_group.cpu_group
    group = tp_group.device_group
    comm = tp_group.device_communicator
    qr = comm.qr_comm
    fly = None if qr is None else qr._fly_rms
    built = fly is not None and not fly.disabled
    res = {"built": built, "unloaded": [], "rows": [], "events": []}

    try:
        if built:
            cases = []
            for family, eng in fly._engines.items():
                lo, hi = fly._windows[family].inclusive_range()
                res["unloaded"] += [
                    f"{family} {key}"
                    for key in eng.cfgs_for(hidden, lo, hi)
                    if not launcher_loaded(eng._by_cfg[key][0].launch)
                ]
                # The smallest whole-row payload of every rung the window serves.
                top = min(hi, TOP_PAYLOAD_BYTES)
                tile_bytes = eng._tile_bytes(hidden)
                floors = [r.min_bytes for r in eng._ladder(hidden)[0]]
                first = {}
                for n in payload_probes(floors, lo, top):
                    tokens = -(-n // row_bytes)
                    if tokens * row_bytes > top:
                        tokens = n // row_bytes
                    nbytes = tokens * row_bytes
                    if tokens < 1 or nbytes < lo:
                        continue
                    key = eng._pick_cfg(hidden, nbytes, -(-nbytes // tile_bytes))
                    first.setdefault(key, tokens)
                for key, tokens in sorted(first.items(), key=lambda kv: kv[1]):
                    inp, residual, weight = _fused_inputs(tokens, hidden, rank, device)
                    total = inp.to(torch.float32)
                    dist.all_reduce(total, group=group)
                    ref = fab.fused_reference(
                        total, residual, weight, eps=FUSED_CAPTURE_EPS
                    )
                    if "eps_sqnr_db" not in res:
                        # How far the reference moves between the two epsilons:
                        # a dropped epsilon is only visible if this is below
                        # the floor.
                        other = fab.fused_reference(
                            total, residual, weight, eps=RMS_EPS
                        )
                        res["eps_sqnr_db"] = _sqnr_db(other[0].float(), ref[0].float())
                    cases.append((family, key, tokens, inp, residual, weight, ref))

            ran = []
            for family, eng in fly._engines.items():

                def allreduce_rmsnorm(
                    *args, _run=eng.allreduce_rmsnorm, _f=family, **kw
                ):
                    ran.append(_f)
                    return _run(*args, **kw)

                eng.allreduce_rmsnorm = allreduce_rmsnorm

            events = res["events"]
            # FlyDSL 0.5.0 traces on every JIT call and keys its caches on the traced
            # IR, so a compile is ``MlirCompiler.compile`` (a classmethod) and a cache
            # load is ``JitCacheManager.get``.
            orig_compile = jf.MlirCompiler.__dict__["compile"]
            orig_get = jf.JitCacheManager.get

            def watch(name, orig):
                def wrapped(self, *args, **kwargs):
                    if torch.cuda.is_current_stream_capturing():
                        events.append(name)
                    return orig(self, *args, **kwargs)

                return wrapped

            jf.MlirCompiler.compile = classmethod(
                watch("compile", orig_compile.__func__)
            )
            jf.JitCacheManager.get = watch("cache load", orig_get)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            error = None
            try:
                with graph_capture() as gc, torch.cuda.graph(g, stream=gc.stream):
                    outs = [
                        comm.fused_allreduce_rmsnorm(
                            case[3], case[4], case[5], FUSED_CAPTURE_EPS
                        )
                        for case in cases
                    ]
            except Exception as e:  # noqa: BLE001
                error = f"{type(e).__name__}: {e}"
            finally:
                jf.MlirCompiler.compile = orig_compile
                jf.JitCacheManager.get = orig_get
            res["capture_error"] = error
            res["ran"] = ran
            res["expected"] = [case[0] for case in cases]
            # Replay only if every rank captured: the graph launches peers'
            # kernels that wait for each other.
            vote = torch.tensor([error is None], dtype=torch.int32)
            dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=gloo)
            if vote.item():
                sqnr = [(float("inf"), float("inf"))] * len(cases)
                for _ in range(GRAPH_REPLAYS):
                    torch.cuda.synchronize()
                    dist.barrier(group=gloo)
                    for out, res_out in outs:
                        out.fill_(float("nan"))
                        res_out.fill_(float("nan"))
                    torch.cuda.synchronize()
                    dist.barrier(group=gloo)
                    g.replay()
                    torch.cuda.synchronize()
                    for i, (case, (out, res_out)) in enumerate(zip(cases, outs)):
                        ref_out, ref_res = case[6]
                        sqnr[i] = (
                            min(sqnr[i][0], _sqnr_db(out.float(), ref_out.float())),
                            min(sqnr[i][1], _sqnr_db(res_out.float(), ref_res.float())),
                        )
                res["rows"] = [
                    {
                        "family": family,
                        "cfg": str(key),
                        "tokens": tokens,
                        "out_sqnr_db": s_out,
                        "res_sqnr_db": s_res,
                    }
                    for (family, key, tokens, *_rest), (s_out, s_res) in zip(
                        cases, sqnr
                    )
                ]
    finally:
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        destroy_model_parallel()
        destroy_distributed_environment()
    return res


@benchmark()
def test_quick_allreduce_rmsnorm_first_call_in_capture(tp):
    """Production fused dispatch with ``AITER_FLY_AR_FUSED_HIDDENS`` and no
    eager fused call: every served rung of the declared width is loaded at
    init, the capture that holds the first launch of each one compiles and
    loads nothing, and its replay honours a non-default epsilon within the
    fused floor."""
    ranks = _spawn(_capture_first_fused_rank, tp)
    fails = []
    for rank, r in enumerate(ranks):
        if not r["built"]:
            fails.append(
                f"rank {rank}: the quantized fused backend was not built under "
                "AITER_FLY_AR=1"
            )
            continue
        if not r["rows"] and not r.get("capture_error"):
            fails.append(
                f"rank {rank}: no fused rung serves hidden {FUSED_CAPTURE_HIDDEN}"
            )
        if r["unloaded"]:
            fails.append(
                f"rank {rank}: served rungs not loaded at init: {r['unloaded']}"
            )
        if r["events"]:
            kinds = "/".join(sorted(set(r["events"])))
            fails.append(
                f"rank {rank}: {len(r['events'])} FlyDSL {kinds} event(s) inside "
                "the capture"
            )
        if r["capture_error"]:
            fails.append(f"rank {rank}: capture failed: {r['capture_error']}")
            continue
        if r["ran"] != r["expected"]:
            fails.append(
                f"rank {rank}: captured calls ran {r['ran']}, expected {r['expected']}"
            )
        if not r.get("eps_sqnr_db", 0.0) < FUSED_SQNR_MIN_DB:
            fails.append(
                f"rank {rank}: epsilon {FUSED_CAPTURE_EPS} moves the reference only "
                f"to {r.get('eps_sqnr_db')} dB, so a dropped epsilon would pass"
            )
        for row in r["rows"]:
            for name in ("out", "res"):
                got = row[f"{name}_sqnr_db"]
                if not got >= FUSED_SQNR_MIN_DB:
                    fails.append(
                        f"rank {rank}: {row['family']} {row['cfg']} at "
                        f"{row['tokens']}x{FUSED_CAPTURE_HIDDEN} {name} SQNR "
                        f"{got:.2f} dB below the {FUSED_SQNR_MIN_DB} dB floor"
                    )
    _check(f"tp={tp} fused first call in capture", fails)
    rows0 = ranks[0]["rows"]
    return {
        "gfx": ARCH,
        "rungs": [f"{row['family']} {row['cfg']}" for row in rows0],
        "tokens": [row["tokens"] for row in rows0],
        "unloaded": sum(len(r["unloaded"]) for r in ranks),
        "min_out_sqnr_db": min(
            (row["out_sqnr_db"] for row in rows0), default=float("nan")
        ),
        "eps_sqnr_db": ranks[0].get("eps_sqnr_db"),
    }


def _expect_raises(what: str, pattern: str, fn) -> list[str]:
    try:
        fn()
    except ValueError as exc:
        if re.search(pattern, str(exc)):
            return []
        return [f"{what}: ValueError {str(exc)!r} does not match {pattern!r}"]
    return [f"{what}: did not raise ValueError"]


def _host_rejects_unsupported_hidden() -> list[str]:
    """Widths off the row-sized-block grid raise, naming the constraint.

    A fused block is ``hidden/8`` threads and has to be a multiple of 128 (the
    64 B fabric sector grid) and at most 1024, so 2560 and 640 are off-grid and
    12288 is too wide.
    """
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        quick_reduce_hidden_supported,
        quick_reduce_row_block,
    )

    fails = []
    for hidden in _FUSED_REJECTED_HIDDENS:
        if quick_reduce_hidden_supported(hidden, 8):
            fails.append(f"hidden={hidden}: reported supported")
        fails += _expect_raises(
            f"hidden={hidden}",
            "hidden",
            lambda h=hidden: quick_reduce_row_block(h, 8),
        )
    return fails


def _bare_fused_engine(algorithm: str, tp: int, **knobs):
    """A ``FlyQuickAllReduceRMSNorm`` with just enough state to resolve row
    geometry (``supports_hidden``, ``_geom_for``) without a process group."""
    from aiter.ops.flydsl.quick_allreduce import (
        ALGORITHMS as HOST_ALGORITHMS,
    )
    from aiter.ops.flydsl.quick_allreduce import (
        FlyQuickAllReduceRMSNorm,
        _resolve_codecs,
    )

    algo = HOST_ALGORITHMS[algorithm]
    eng = FlyQuickAllReduceRMSNorm.__new__(FlyQuickAllReduceRMSNorm)
    eng.world_size = tp
    eng.link = fly_policy.detect_link()
    eng.arch = fly_policy.detect_arch()
    eng._algo = algo
    eng.rs_codec, _ag = _resolve_codecs(algo, tp, None, None)
    eng.block = knobs.get("block")
    eng.atoms_per_row = knobs.get("atoms_per_row")
    eng._apr_substituted = set()
    eng._pins = {"low_latency": True} if knobs.get("low_latency") else {}
    return eng


def _host_mesh_wide_rows() -> list[str]:
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        quick_reduce_hidden_supported,
        quick_reduce_row_block_at,
    )

    fails = []
    for hidden, apr in ((2048, 1), (4096, 2), (8192, 4), (16384, 8)):
        got = quick_reduce_row_block_at(hidden, 8, 256, wide_rows=True)
        if got != (256, apr):
            fails.append(f"wide hidden={hidden} block=256: {got}, want (256, {apr})")
        if apr > 1:
            fails += _expect_raises(
                f"chunk-bound hidden={hidden} block=256",
                "legal blocks",
                lambda h=hidden: quick_reduce_row_block_at(h, 8, 256),
            )
    for hidden in (12288, 16384):
        if not quick_reduce_hidden_supported(hidden, 8, wide_rows=True):
            fails.append(f"wide hidden={hidden} tp=8: reported unsupported")
        if quick_reduce_hidden_supported(hidden, 8):
            fails.append(f"chunk-bound hidden={hidden} tp=8: reported supported")

    # The host gate, at TP8.
    for knobs, hidden, want in (
        ({"block": 256}, 8192, (256, 4, 8192)),
        ({"block": 256, "low_latency": True}, 16384, (256, 8, 16384)),
        ({"atoms_per_row": 4}, 8192, (256, 4, 8192)),
        ({"atoms_per_row": 1}, 8192, (1024, 1, 8192)),
    ):
        eng = _bare_fused_engine("mesh", 8, **knobs)
        got = eng._geom_for(hidden) if eng.supports_hidden(hidden) else None
        if got != want:
            fails.append(f"mesh tp=8 {knobs} hidden={hidden}: {got}, want {want}")
    eng = _bare_fused_engine("mesh", 8, atoms_per_row=1)
    if eng.supports_hidden(16384):
        fails.append("mesh tp=8 atoms_per_row=1: took hidden=16384 unasked")
    eng = _bare_fused_engine("ring", 8, block=256)
    if eng.supports_hidden(8192):
        fails.append("ring tp=8 block=256: took hidden=8192, a row wider than a chunk")
    return fails


def _host_supported_hiddens() -> list[str]:
    """Every multiple of 1024 up to 8192 builds at every world size."""
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        quick_reduce_row_block,
    )

    fails = []
    for world_size in SUPPORTED_WORLDS:
        for hidden in range(1024, 8192 + 1, 1024):
            block, atoms_per_row = quick_reduce_row_block(hidden, world_size)
            if not (atoms_per_row == 1 and block == hidden // 8):
                fails.append(
                    f"hidden={hidden} tp={world_size}: block={block} "
                    f"atoms_per_row={atoms_per_row}"
                )
    return fails


def _host_padded_row_block_is_least_wire() -> list[str]:
    """The padded pick is the narrowest legal width at or above hidden dim.

    Guards the selection rule rather than the kernel: padding costs
    ``(h_pad-hidden)/hidden`` extra wire on a bandwidth-bound schedule, so
    taking anything but the least is a silent throughput loss.

    Also pins the half that matters more -- a width with a native geometry must
    resolve to ``h_pad == hidden`` and the same ``(block, atoms_per_row)`` it
    always did, or every shipped shape starts paying for this.
    """
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        quick_reduce_padded_row_block_options,
        quick_reduce_row_block_options,
    )

    fails = []
    for world_size in SUPPORTED_WORLDS:
        for hidden in range(8, 32768 + 1, 8):
            opts = quick_reduce_padded_row_block_options(hidden, world_size)
            if not opts:
                continue
            where = f"hidden={hidden} tp={world_size}"
            block, atoms_per_row, h_pad = opts[0]
            if not (h_pad >= hidden and block * atoms_per_row * 8 == h_pad):
                fails.append(f"{where}: malformed leading option {opts[0]}")
            if h_pad != min(o[2] for o in opts):
                fails.append(f"{where}: leads with h_pad={h_pad}, not the least")
            native = quick_reduce_row_block_options(hidden, world_size)
            if native and (block, atoms_per_row, h_pad) != (*native[0], hidden):
                fails.append(
                    f"{where}: native geometry {native[0]} but the padded list "
                    f"leads with {(block, atoms_per_row, h_pad)}"
                )
    return fails


def _host_padded_hidden_limits() -> list[str]:
    """What padding can and cannot address, per world size.

    The only requirement is a whole number of 16 B atoms (a multiple of 8 bf16).
    The ceiling is the 1024-thread block times the atoms a rank owns of a tile
    (``ATOMS // world_size``: 4, 2, 1), so 32768 / 16384 / 8192 at TP2 / TP4 /
    TP8. Past it, and off the atom grid, the host raises naming the constraint.
    """
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        quick_reduce_padded_row_block_options,
    )

    ceilings = {2: 32768, 4: 16384, 8: 8192}
    fails = []
    for world_size in SUPPORTED_WORLDS:
        ceiling = ceilings[world_size]
        widest = max(
            h
            for h in range(8, 2 * 32768 + 1, 8)
            if quick_reduce_padded_row_block_options(h, world_size)
        )
        if widest != ceiling:
            fails.append(
                f"tp={world_size}: widest padded hidden {widest}, not {ceiling}"
            )
        for hidden in (ceiling + 8, 2 * ceiling):
            fails += _expect_raises(
                f"hidden={hidden} tp={world_size}",
                "no padded fused build",
                lambda h=hidden, w=world_size: _padded_pick(h, w),
            )
        for hidden in (2884, 1001, 2879):
            if quick_reduce_padded_row_block_options(hidden, world_size):
                fails.append(f"hidden={hidden} tp={world_size}: not a multiple of 8")
            fails += _expect_raises(
                f"hidden={hidden} tp={world_size}",
                "multiple of 8",
                lambda h=hidden, w=world_size: _padded_pick(h, w),
            )
    return fails


def _padded_pick(hidden: int, world_size: int):
    from aiter.ops.flydsl.allreduce_policy import BLOCK_ALIGN
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        padded_row_block,
        quick_reduce_atoms_choices,
    )

    return padded_row_block(
        hidden,
        atoms_choices=quick_reduce_atoms_choices(world_size),
        align=BLOCK_ALIGN,
    )


def _host_mesh_fanout_quad_budget_gates_narrow_blocks() -> list[str]:
    """The mesh needs a quad per (peer, sector) of a stripe, and the gate knows.

    The row geometry is necessary but not sufficient: ``hidden=1024`` at TP8
    gives a 128-thread block, which passes every row constraint and then has
    too few quads for the fanout to issue in one pass. Before this predicate
    existed the host advertised that width and the factory raised on it.
    """
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_mesh import (
        make_quick_allreduce_mesh_kernel,
        mesh_fanout_fits,
    )

    fails = []
    if mesh_fanout_fits(128, 8, "int4"):
        fails.append("mesh_fanout_fits(128, 8, 'int4') is True")
    if not mesh_fanout_fits(256, 8, "int4"):
        fails.append("mesh_fanout_fits(256, 8, 'int4') is False")
    # The predicate and the factory must agree, or the gate lies again.
    fails += _expect_raises(
        "hidden=1024 tp=8 factory",
        "quads",
        lambda: make_quick_allreduce_mesh_kernel(
            world_size=8,
            grid=64,
            inbox_memory="uncached",
            codec="int4",
            rank=0,
            fusion="rmsnorm",
            hidden=1024,
        ),
    )
    for world_size in SUPPORTED_WORLDS:
        for block in range(128, 1024 + 1, 128):
            fits = mesh_fanout_fits(block, world_size, "int4")
            try:
                make_quick_allreduce_mesh_kernel(
                    world_size=world_size,
                    grid=64,
                    inbox_memory="uncached",
                    codec="int4",
                    rank=0,
                    fusion="rmsnorm",
                    hidden=block * 8,
                )
                built = True
            except ValueError as exc:
                if "quads" not in str(exc):
                    continue  # LDS or another limit; not what this check is about
                built = False
            if built != fits:
                fails.append(
                    f"tp={world_size} block={block}: predicate says {fits}, "
                    f"factory built={built}"
                )
    return fails


def _host_row_block_is_first_option() -> list[str]:
    """Enumerating the row geometries did not move the pick.

    ``quick_reduce_row_block`` is the widest-block entry of
    ``quick_reduce_row_block_options``, and every existing caller takes it, so
    this is the guard that the refactor is invisible to the shipped kernels.
    """
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        quick_reduce_row_block,
        quick_reduce_row_block_options,
    )

    fails = []
    for world_size in SUPPORTED_WORLDS:
        for hidden in list(range(1024, 16384 + 1, 1024)) + [5120, 7168]:
            where = f"hidden={hidden} tp={world_size}"
            opts = quick_reduce_row_block_options(hidden, world_size)
            # Widest first, and each entry really is block * 8 * atoms.
            if list(opts) != sorted(opts, reverse=True):
                fails.append(f"{where}: options not widest first: {opts}")
            fails += [
                f"{where}: block={block} atoms={atoms} does not cover hidden"
                for block, atoms in opts
                if block * 8 * atoms != hidden
            ]
            if opts:
                if quick_reduce_row_block(hidden, world_size) != opts[0]:
                    fails.append(f"{where}: pick is not the first option {opts[0]}")
            else:
                fails += _expect_raises(
                    where,
                    "no fused build",
                    lambda h=hidden, w=world_size: quick_reduce_row_block(h, w),
                )
    return fails


def _host_fused_one_shot_block_options() -> list[str]:
    """The fused one-shot's whole block axis, and its inverse.

    ``block * atoms * 8 == hidden`` with atoms in ``SUPPORTED_ATOMS`` and the
    block a whole number of waves at most 1024 -- so the axis is short and
    width-dependent, which is the thing a tuner has to be told rather than
    allowed to assume.
    """
    from aiter.ops.flydsl.kernels.comm.one_shot_allreduce_rmsnorm import (
        fused_atoms_for_block,
        fused_block,
        fused_block_options,
    )

    expected = {
        8192: ((1024, 1), (512, 2), (256, 4)),
        # atoms=4 would want 224 threads at 7168, which is not a whole wave.
        7168: ((896, 1), (448, 2)),
        5120: ((640, 1), (320, 2)),
        # atoms=1 would want 2048 threads, over the 1024 limit.
        16384: ((1024, 2), (512, 4)),
        6000: (),
    }
    fails = [
        f"hidden={hidden}: block options {fused_block_options(hidden)}, "
        f"expected {want}"
        for hidden, want in expected.items()
        if fused_block_options(hidden) != want
    ]
    for hidden in (2048, 4096, 5120, 7168, 8192, 16384):
        for block, atoms in fused_block_options(hidden):
            if fused_atoms_for_block(hidden, block) != atoms:
                fails.append(f"hidden={hidden} block={block}: atoms inverse differs")
            if fused_block(hidden, atoms) != block:
                fails.append(f"hidden={hidden} atoms={atoms}: block inverse differs")
    fails += _expect_raises(
        "hidden=7168 block=256", "896, 448", lambda: fused_atoms_for_block(7168, 256)
    )
    return fails


_HOST_CHECKS = {
    "rejects_unsupported_hidden": _host_rejects_unsupported_hidden,
    "supported_hiddens": _host_supported_hiddens,
    "mesh_wide_rows": _host_mesh_wide_rows,
    "padded_row_block_is_least_wire": _host_padded_row_block_is_least_wire,
    "padded_hidden_limits": _host_padded_hidden_limits,
    "mesh_fanout_quad_budget": _host_mesh_fanout_quad_budget_gates_narrow_blocks,
    "row_block_is_first_option": _host_row_block_is_first_option,
    "fused_one_shot_block_options": _host_fused_one_shot_block_options,
}


@benchmark()
def test_quick_allreduce_host_checks(check):
    """Host-side, GPU-free checks of the fused row-geometry helpers."""
    fails = _HOST_CHECKS[check]()
    if len(fails) > 10:
        fails = fails[:10] + [f"... and {len(fails) - 10} more"]
    return {"gfx": ARCH, "passed": _check(f"host-side {check}", fails)}


@benchmark()
def test_quick_allreduce_dispatch_skewed_rank(tp):
    """``AITER_FLY_AR=1`` on every rank but the last: the init returns on every
    rank (the spawn timeout catches a hang) and none builds the FlyDSL backend."""
    ranks = _dispatch_ranks(tp, skewed=True)
    _check(
        f"tp={tp} dispatch with one rank skewed",
        [
            f"rank {rank}: built the FlyDSL backend while the last rank has "
            "AITER_FLY_AR=0"
            for rank, r in enumerate(ranks)
            if r["built"]
        ],
    )
    return {"gfx": ARCH, "built": [r["built"] for r in ranks]}


@benchmark()
def test_quick_allreduce_first_call_in_capture(tp):
    """Production dispatch with ``AITER_FLY_AR=1`` and no eager call: every
    served kernel is loaded at init, and the graph whose capture holds the
    first launch of each one replays within the INT4 floor."""
    ranks = _spawn(_capture_first_rank, tp)
    fails = []
    for rank, r in enumerate(ranks):
        if not r["built"]:
            fails.append(
                f"rank {rank}: the FlyDSL backend was not built under AITER_FLY_AR=1"
            )
            continue
        if r["unloaded"]:
            fails.append(
                f"rank {rank}: served kernels not loaded at init: {r['unloaded']}"
            )
        if r["capture_error"]:
            fails.append(f"rank {rank}: capture failed: {r['capture_error']}")
            continue
        if r["ran"] != r["expected"]:
            fails.append(
                f"rank {rank}: captured calls ran {r['ran']}, expected {r['expected']}"
            )
        for row in r["rows"]:
            if not row["sqnr_db"] >= SQNR_MIN_DB:
                fails.append(
                    f"rank {rank}: {row['algorithm']} {row['cfg']} at "
                    f"{row['nbytes']} B SQNR {row['sqnr_db']:.2f} dB below the "
                    f"{SQNR_MIN_DB} dB floor"
                )
    _check(f"tp={tp} first call in capture", fails)
    rows0 = ranks[0]["rows"]
    return {
        "gfx": ARCH,
        "kernels": [f"{row['algorithm']} {row['cfg']}" for row in rows0],
        "payloads": [row["nbytes"] for row in rows0],
        "unloaded": sum(len(r["unloaded"]) for r in ranks),
        "min_sqnr_db": min((row["sqnr_db"] for row in rows0), default=float("nan")),
    }


ZERO_BYTES_TIMEOUT_S = 300
ZERO_BYTES_HIDDENS = (4096, 2880)
# The plain engine's payload after the empty call.
ZERO_BYTES_PLAIN_SHAPE = (8, 1024)


def _run_rank_zero_bytes(
    rank: int, tp: int, init_method: str, algorithm: str, operation: str
) -> dict:
    """One rank of the zero-byte spawn: an empty payload through the mesh or ring.

    A call before the empty one and another after must give the same bits, so
    the empty call cannot have left the engine in a different state on one rank.
    """

    from aiter.ops.flydsl.quick_allreduce import (
        FlyQuickAllReduce,
        FlyQuickAllReduceRMSNorm,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    gloo = _join_world(rank, tp, init_method, device)
    fused = operation == "ar_rmsnorm"
    engine = FlyQuickAllReduceRMSNorm if fused else FlyQuickAllReduce
    eng = engine(
        group=gloo, device=device, rank=rank, world_size=tp, algorithm=algorithm
    )
    # The floor is a speed policy, not a correctness limit.
    eng.min_bytes = 0
    tokens = ZERO_BYTES_PLAIN_SHAPE[0]

    def normal_call(hidden: int):
        """The tensors of one ordinary call, a new set each time it is called."""
        if fused:
            inp, residual, weight = _fused_inputs(tokens, hidden, rank, device)
            return eng.allreduce_rmsnorm(inp, residual, weight, RMS_EPS)
        inp = _run_ahead_part(0, rank, tokens, hidden, device)
        out = torch.empty_like(inp)
        eng.allreduce(inp, out)
        return (out,)

    rows = []
    try:
        for hidden in ZERO_BYTES_HIDDENS if fused else (ZERO_BYTES_PLAIN_SHAPE[1],):
            if fused:
                eng.preload(hidden)
            before = normal_call(hidden)
            torch.cuda.synchronize()

            empty = torch.empty(0, hidden, dtype=dtypes.bf16, device=device)
            if fused:
                ones = torch.ones(hidden, dtype=dtypes.bf16, device=device)
                got = eng.allreduce_rmsnorm(empty, empty, ones, RMS_EPS)
            else:
                out = torch.empty_like(empty)
                eng.allreduce(empty, out)
                got = (out,)
            torch.cuda.synchronize()

            after = normal_call(hidden)
            torch.cuda.synchronize()
            rows.append(
                {
                    "hidden": hidden,
                    "shapes": [tuple(t.shape) for t in got],
                    "after_differs": not all(
                        torch.equal(b, a) for b, a in zip(before, after)
                    ),
                }
            )
    finally:
        eng.close()
        _leave_world()
    return {"rows": rows}


# The spawn targets that only need an engine, and so may run on shared workers.
# The production-stack and cold-start checks (dispatch, skewed rank, first call
# in capture) are not here: they need a clean process.
_SHARED_TARGETS = (
    _run_rank,
    _run_rank_fused,
    _run_rank_fused_run_ahead,
    _run_rank_zero_bytes,
)


@benchmark()
def test_quick_allreduce_zero_bytes(tp, algorithm, operation):
    """An empty payload through the mesh or ring, plain or fused: no launch, no
    fault, and the engine gives the same bits after it as before. The fused
    spawn covers a native and a padded hidden dim."""
    try:
        ranks = _spawn_ranks(
            _run_rank_zero_bytes,
            tp,
            timeout=ZERO_BYTES_TIMEOUT_S,
            algorithm=algorithm,
            operation=operation,
        )
    except multiprocessing.TimeoutError:
        ranks = None
    fails = []
    if ranks is None:
        fails.append(
            "timed out: a rank most likely faulted on a kernel launched with no "
            "rows (see the memory fault in the log)"
        )
    else:
        for rank, r in enumerate(ranks):
            for row in r["rows"]:
                want = (0, row["hidden"])
                if any(shape != want for shape in row["shapes"]):
                    fails.append(
                        f"rank {rank} hidden={row['hidden']}: an empty call "
                        f"returned shapes {row['shapes']}, not {want}"
                    )
                if row["after_differs"]:
                    fails.append(
                        f"rank {rank} hidden={row['hidden']}: the call after the "
                        "empty one differs from the one before it"
                    )
    _check(f"tp={tp} {algorithm} {operation} zero bytes", fails)
    return {
        "gfx": ARCH,
        "hiddens": [row["hidden"] for row in ranks[0]["rows"]] if ranks else [],
    }


def _summarize(name: str, rows: list[dict]) -> None:
    if rows:
        aiter.logger.info(
            "%s summary (markdown):\n%s",
            name,
            pd.DataFrame(rows).to_markdown(index=False),
        )


def _verify(args, tps, algos, dts, link) -> None:
    # Payloads, and the production window when there is one, per schedule.
    plans = {
        (tp, algorithm): _ship_payloads(tp, algorithm, link)
        for tp, algorithm in itertools.product(tps, algos)
        if _ships(tp, algorithm, link)
    }
    # Engines exactly as production builds them: only these are checked for
    # kernel coverage.
    shipping_engine = (
        args.mnk is None and args.grid_cap == [None] and args.block == [None]
    )

    # Register every row before running any, so rows sharing an engine share
    # a spawn.
    ship = []
    coverage = []
    for (tp, algorithm), (payloads, window) in plans.items():
        if args.mnk is not None:
            shapes = [(int(t), int(h)) for t, h in args.mnk]
        else:
            shapes = [(nbytes // _ROW_BYTES, HIDDEN) for nbytes in payloads]
            if args.full:
                shapes += [
                    s for s in LEGACY_SHAPES_PER_WORLD_SIZE[tp] if s not in shapes
                ]
        for grid_cap, block in itertools.product(args.grid_cap, args.block):
            for tokens, hidden in shapes:
                row = (tokens, hidden, tp, algorithm, grid_cap, block)
                if row not in ship:
                    ship.append(row)
        if window is not None and shipping_engine:
            _WINDOWS[_ship_key(tp, algorithm, None)] = window
            lo, hi = window
            label = f"[{_fmt_bytes(lo)}, {_fmt_bytes(hi)}]"
            coverage.append((tp, algorithm, label))
    # Knob rows with --full, unless --block already sweeps the block over
    # the shipping shapes.
    knobs = []
    if args.full and args.block == [None]:
        knobs = [
            (tokens, hidden, tp, algorithm, None, block)
            for tp, algorithm, tokens, hidden, block in KNOB_CASES
            if (tp, algorithm) in plans
        ]
    if dts:
        for tokens, hidden, tp, algorithm, grid_cap, block in ship + knobs:
            _register(
                _ship_key(tp, algorithm, grid_cap, block),
                (tokens, hidden, "normal", True),
            )
    run_ahead = [
        (tp, algorithm, *_run_ahead_shape(window))
        for (tp, algorithm), (_payloads, window) in plans.items()
    ]
    for tp, algorithm, tokens, hidden in run_ahead:
        _register(_ship_key(tp, algorithm, None), (tokens, hidden, "run_ahead", False))
    edge = [c for c in EDGE_CASES if (c[0], c[1]) in plans]
    for tp, algorithm, tokens, hidden, fill in edge:
        _register(_ship_key(tp, algorithm, None), (tokens, hidden, fill, False))
    # The divisor on the mesh at TP8, on the payloads that reach every mesh
    # kernel: the ST=1 and ST>1 epilogues handle our own chunk differently.
    divisor = []
    if (8, "mesh") in plans:
        divisor = [
            (n // _ROW_BYTES, HIDDEN, 8, fill, div)
            for n in plans[(8, "mesh")][0]
            for fill, div in (
                ("small", DEFAULT_DIVISOR),
                ("outlier", OUTLIER_DIVISOR),
            )
        ]
    for tokens, hidden, tp, fill, div in divisor:
        key = _ship_key(tp, "mesh", None)
        _register(key, (tokens, hidden, fill, False, div))
        if fill == "outlier":
            _register(key, (tokens, hidden, fill, False, DEFAULT_DIVISOR))
    pinned = []
    if args.full:
        pinned = [c for c in PINNED_CODEC_CASES if (c[0], c[1]) in plans]
    for tp, algorithm, tokens, hidden, rs, ag in pinned:
        _register(
            _key(tp, algorithm=algorithm, rs_codec=rs, ag_codec=ag),
            (tokens, hidden, "normal", False),
        )
    # The low-latency mesh knobs where the mesh ships on the Lamport handshake.
    knob_tps = [
        tp
        for tp in tps
        if (tp, "mesh") in plans
        and {r.handshake for r in _ladder("mesh", tp, link)} == {"lamport"}
    ]
    # The fp16 wire through each production schedule's own ladder, on the
    # payloads that reach its kernels, plus one a single block owns.
    transport = [
        (tp, algorithm, *shape, None, None)
        for (tp, algorithm), (payloads, window) in plans.items()
        if window is not None and (args.full or (tp, algorithm) in TRANSPORT_SMOKE)
        for shape in [SUB_TILE_SHAPE] + [(n // _ROW_BYTES, HIDDEN) for n in payloads]
    ]
    if args.full:
        transport += [c for c in TRANSPORT_CASES if c[0] in tps and c[1] in algos]
    for tp, algorithm, tokens, hidden, st, block in transport:
        _register(
            _transport_key(tp, algorithm, st, block),
            (tokens, hidden, "exact", False),
        )
    # Each local all-gather of the hierarchical schedule, where the GPUs
    # split into two groups and production runs the hierarchical schedule.
    hier_local = []
    if "hier" in algos and args.full:
        for tp in tps:
            if not _ships(tp, "hier", link):
                continue
            for ag in HIER_LOCAL_AGS:
                hier_local += [
                    (tokens, hidden, tp, ag, "exact", st, block)
                    for tokens, hidden, st, block in HIER_LOCAL_TRANSPORT
                ]
                hier_local += [
                    (tokens, hidden, tp, ag, "normal", None, None)
                    for tokens, hidden in HIER_LOCAL_SHAPES
                ]
                hier_local.append((*RUN_AHEAD_SHAPE, tp, ag, "run_ahead", None, None))
    for tokens, hidden, tp, ag, check, st, block in hier_local:
        _register(
            _hier_local_key(tp, ag, st, block),
            (tokens, hidden, check, False),
        )
    # Elsewhere, a minimal sweep with the split forced.
    hier_forced = []
    if "hier" in algos:
        hier_forced = [
            case
            for case in (FORCED_HIER_CASES if args.full else FORCED_HIER_SMOKE_CASES)
            if case[0] in tps and not _ships(case[0], "hier", link)
        ]
    for tp, split, check, local, st, block, tokens, hidden, mem in hier_forced:
        _register(
            _forced_hier_key(tp, split, local, st, block, mem),
            _check_case(tokens, hidden, check),
        )
    # The ladder rows are the shipping sweep on a host of that link.
    lamport_fg = [
        c
        for c in (
            LAMPORT_FINEGRAINED_CASES if args.full else LAMPORT_FINEGRAINED_SMOKE_CASES
        )
        if c[0] in tps
        and "mesh" in algos
        and not (c[2] is None and link == LAMPORT_FINEGRAINED_LINK)
    ]
    for tp, check, st, block, tokens, hidden in lamport_fg:
        _register(
            _lamport_finegrained_key(tp, st, block),
            _check_case(tokens, hidden, check),
        )

    def _rows(cases):
        return [
            test_quick_allreduce(
                tokens,
                hidden,
                dtype,
                tp,
                algorithm,
                grid_cap=grid_cap,
                block=block,
            )
            for tokens, hidden, tp, algorithm, grid_cap, block in cases
        ]

    for dtype in dts:
        rows = _rows(ship)
        _summarize("flydsl quick allreduce", rows)
        _summarize(
            "flydsl quick allreduce production kernel coverage",
            [
                test_quick_allreduce_coverage(tp, algorithm, window)
                for tp, algorithm, window in coverage
            ],
        )
        _summarize("flydsl quick allreduce block", _rows(knobs))
        _write_json(args.out, rows)
    _summarize(
        "flydsl quick allreduce run-ahead",
        [
            test_quick_allreduce_run_ahead(tokens, hidden, tp, algorithm)
            for tp, algorithm, tokens, hidden in run_ahead
        ],
    )
    _summarize(
        "flydsl quick allreduce zero bytes",
        [
            test_quick_allreduce_zero_bytes(tp, algorithm, "ar")
            for tp, algorithm in itertools.product(tps, algos)
            if args.full and _ships(tp, algorithm, link)
        ],
    )
    _summarize(
        "flydsl quick allreduce edge inputs",
        [
            test_quick_allreduce_edge_inputs(tokens, hidden, tp, algorithm, fill)
            for tp, algorithm, tokens, hidden, fill in edge
        ],
    )
    _summarize(
        "flydsl quick allreduce divisor",
        [
            test_quick_allreduce_divisor(tokens, hidden, tp, fill, div)
            for tokens, hidden, tp, fill, div in divisor
        ],
    )
    _summarize(
        "flydsl quick allreduce pinned codec",
        [
            test_quick_allreduce_pinned_codec(tokens, hidden, tp, algorithm, rs, ag)
            for tp, algorithm, tokens, hidden, rs, ag in pinned
        ],
    )
    _summarize(
        "flydsl quick allreduce transport (fp16 wire, bit-exact)",
        [
            test_quick_allreduce_transport(tokens, hidden, tp, algorithm, st, block)
            for tp, algorithm, tokens, hidden, st, block in transport
        ],
    )
    _summarize(
        "flydsl quick allreduce lamport mesh low-latency knobs (bit-identical)",
        [
            test_quick_allreduce_low_latency_knobs(tp, block)
            for tp in knob_tps
            for block in LL_RUNGS
        ],
    )
    _summarize(
        "flydsl quick allreduce one_tile host guard",
        [test_quick_allreduce_one_tile_guard(tp) for tp in knob_tps],
    )
    _summarize(
        "flydsl quick allreduce hier local schedules",
        [test_quick_allreduce_hier_local(*case) for case in hier_local],
    )
    _summarize(
        "flydsl quick allreduce hier, split forced by AITER_FLY_AR_GROUPS",
        [test_quick_allreduce_hier_forced(*case) for case in hier_forced],
    )
    _summarize(
        "flydsl quick allreduce lamport on a fine-grained inbox (late re-arm)",
        [test_quick_allreduce_lamport_finegrained(*case) for case in lamport_fg],
    )
    if not args.full:
        return
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = HIP_QR_REGIME
    aiter.qr_max_size()
    _summarize(
        "flydsl quick allreduce production dispatch",
        [test_quick_allreduce_dispatch(tp) for tp in tps],
    )
    _summarize(
        "flydsl quick allreduce dispatch with one rank skewed",
        [test_quick_allreduce_dispatch_skewed_rank(tp) for tp in tps],
    )
    _summarize(
        "flydsl quick allreduce first call in capture",
        [test_quick_allreduce_first_call_in_capture(tp) for tp in tps],
    )


def _verify_fused(tps, algos, full: bool) -> None:
    """The fused (all-reduce + residual add + RMSNorm) verify sweeps. The
    mesh-only rows need the mesh among the requested schedules. The default run
    takes the shipped walk and the host-side checks; the other sweeps start
    their own process groups and run with *full*."""
    algos = [a for a in algos if a in FUSED_ALGORITHMS]
    pad = [c for c in _FUSED_PAD_CASES if c[0] in tps]
    pad_exact = [c for c in _FUSED_PAD_EXACT_CASES if c[0] in tps]
    mesh = "mesh" in algos
    _summarize(
        "flydsl quick allreduce rmsnorm shipped instances",
        [
            test_quick_allreduce_rmsnorm_shipped(tp, algorithm)
            for tp, algorithm in itertools.product(tps, algos)
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm host-side geometry checks",
        [test_quick_allreduce_host_checks(check) for check in _HOST_CHECKS],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm lamport on a fine-grained inbox (late re-arm)",
        [
            test_quick_allreduce_rmsnorm_lamport_finegrained(tp, algorithm, st)
            for tp, algorithm, st in (
                _FUSED_LAMPORT_FINEGRAINED_CASES
                if full
                else _FUSED_LAMPORT_FINEGRAINED_SMOKE_CASES
            )
            if tp in tps and algorithm in algos
        ],
    )
    if not full:
        return
    _summarize(
        "flydsl quick allreduce rmsnorm padded width (fp16 wire, bit-exact)",
        [
            test_quick_allreduce_rmsnorm_padded_is_bit_exact(
                tp, tokens, hidden, label, algorithm
            )
            for (tp, tokens, hidden, label), algorithm in itertools.product(
                pad_exact, algos
            )
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm padded width (INT4 wire, sqnr)",
        [
            test_quick_allreduce_rmsnorm_padded_sqnr(
                tp, tokens, hidden, label, algorithm
            )
            for (tp, tokens, hidden, label), algorithm in itertools.product(pad, algos)
            if full
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm residual (fp16 wire, bit-exact)",
        [
            test_quick_allreduce_rmsnorm_residual_is_bit_exact(
                tp, tokens, hidden, algorithm
            )
            for (tp, tokens, hidden), algorithm in itertools.product(
                [c for c in _FUSED_EXACT_CASES if c[0] in tps], algos
            )
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm run-ahead and graph replay",
        [
            test_quick_allreduce_rmsnorm_run_ahead(tp, *case, algorithm)
            for tp, algorithm in itertools.product(tps, algos)
            if (case := _run_ahead_case(tp, algorithm))
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm mesh pinned super-tile (fp16 wire, bit-exact)",
        [
            test_quick_allreduce_rmsnorm_mesh_pinned_st_is_bit_exact(
                tp, tokens, hidden, super_tile
            )
            for (tp, tokens, hidden), super_tile in itertools.product(
                [c for c in _FUSED_MESH_ST_EXACT_CASES if c[0] in tps and mesh],
                _FUSED_MESH_STS,
            )
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm mesh pinned low-latency build",
        [
            test_quick_allreduce_rmsnorm_low_latency(tp, *case)
            for tp in tps
            if full and mesh
            for case in _FUSED_LOW_LATENCY_CASES
            if _low_latency_hidden_ok(case[1], tp)
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm mesh rows wider than a chunk",
        [
            test_quick_allreduce_rmsnorm_wide_rows(tp, *case)
            for tp in tps
            if full and mesh
            for case in _FUSED_LOW_LATENCY_CASES
            if _wide_row_case(case[1], tp)
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm zero bytes",
        [
            test_quick_allreduce_zero_bytes(tp, algorithm, "ar_rmsnorm")
            for tp, algorithm in itertools.product(tps, algos)
        ],
    )
    _summarize(
        "flydsl quick allreduce rmsnorm first call in capture",
        [test_quick_allreduce_rmsnorm_first_call_in_capture(tp) for tp in tps],
    )


def _fused_applies(algorithm: str, knobs: dict, tp: int, hidden: int) -> bool:
    """Whether a pinned fused mesh/ring builds exactly *knobs* at *hidden*.

    ``atoms_per_row`` resolves to the nearest one a width has, and the column
    would then time another build under this candidate's name; a ``grid_cap``
    above the resident workgroups (one per CU, two for the low-latency build)
    is clamped away. Both leave the cell empty instead, and so does a
    low-latency candidate at a width whose block is not ``BLOCK``.
    """
    from aiter.ops.flydsl.kernels.comm.transport import BLOCK
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm

    low_latency = bool(knobs.get("low_latency"))
    wgs_per_cu = (
        FlyQuickAllReduceRMSNorm.LOW_LATENCY_WGS_PER_CU
        if low_latency
        else FlyQuickAllReduceRMSNorm.WGS_PER_CU
    )
    cap = knobs.get("grid_cap")
    if (
        cap is not None
        and cap > wgs_per_cu * torch.cuda.get_device_properties(0).multi_processor_count
    ):
        return False
    apr = knobs.get("atoms_per_row")
    # A ring row fits a rank's chunk; a mesh row may span the whole tile.
    span = ATOMS if algorithm == "mesh" else ATOMS // tp
    if apr is not None and span % apr:
        return False
    eng = _bare_fused_engine(algorithm, tp, **knobs)
    if not eng.supports_hidden(hidden):
        return False
    block, got_apr, _h_pad = eng._geom_for(hidden)
    if low_latency and block != BLOCK:
        return False
    return apr is None or got_apr == apr


def _hip_fused_runs(qr, nbytes: int, hidden: int) -> bool:
    """Whether the HIP fused kernel can run: ``_hip_runs``, and a row that
    divides its 32 KiB tile (``should_quick_allreduce_rmsnorm``)."""
    row = hidden * 2
    return _hip_runs(qr, nbytes) and 0 < row <= 32768 and 32768 % row == 0


def _fused_bench_thunks(engines, qr, level, outs, x, residual, weight, ar_buf, eps):
    """The ``ar_rmsnorm`` bench thunks, by candidate name, for one case."""
    from aiter import qr_all_reduce_rmsnorm, rmsnorm2d_fwd_with_add

    thunks = {}
    for name, eng in engines.items():

        def _fly(e=eng, o=outs[name]):
            e.allreduce_rmsnorm(x, residual, weight, eps, out=o[0], residual_out=o[1])

        thunks[name] = _fly
    nbytes = x.numel() * 2
    hidden = x.shape[-1]
    if _hip_fused_runs(qr, nbytes, hidden):

        def _hip_fused(o=outs["hip_fused"]):
            # As QuickAllReduce.quick_all_reduce_rmsnorm, into fixed outputs.
            qr_all_reduce_rmsnorm(
                qr._ptr,
                x,
                residual,
                o[1],
                o[0],
                weight,
                eps,
                hidden,
                level.value,
                qr.use_fp16_kernels,
            )

        thunks["hip_fused"] = _hip_fused
    if _hip_runs(qr, nbytes):

        def _hip_norm(o=outs["hip+norm"]):
            qr.qr_quant_level = level
            qr.quick_all_reduce(x, out=ar_buf)
            rmsnorm2d_fwd_with_add(o[0], ar_buf, residual, o[1], weight, eps)

        thunks["hip+norm"] = _hip_norm
    return thunks


def _bench_fused_rank(
    rank: int,
    tp: int,
    init_method: str,
    algorithms: tuple[str, ...],
    engine_kw: dict,
    cases: list[tuple],
    timing: tuple[int, int],
    extra: tuple = (),
    mxfp4: bool = False,
    baselines: str = "all",
) -> list[dict]:
    """One rank of one ``ar_rmsnorm`` bench spawn: every candidate on every case.

    One ``FlyQuickAllReduceRMSNorm`` per schedule in *algorithms*, configured
    as production builds it, the *extra* engines from ``--candidates``,
    ``FUSED_STOCK`` and ``EXACT_STOCK``. Where the fused policy routes a case
    to the one-shot, ``OneShotAllReduceRMSNorm`` as ``oneshot`` too, so every
    row has the FlyDSL kernel production would run. Each schedule with a plain
    ladder also runs unfused, as ``<schedule>+norm`` (see
    ``_unfused_bench_thunks``), and with *mxfp4* (gfx950) each schedule
    quantizes, as ``<schedule>_mxfp4``, and its unfused path too, as
    ``<schedule>+norm+mxfp4``. A case is ``(tokens, hidden)``. Returns, per
    case, whether production would run the HIP fused kernel on it and each
    candidate's per-rank result.

    At *baselines* ``reference`` (``--baselines``) the stock candidates are
    ``FUSED_REFERENCE`` alone, and the unfused paths are not timed;
    ``CustomAllreduce`` and the plain engines only those columns use are then
    not built at all.
    """
    import torch.distributed as dist

    from aiter.dist.device_communicators.quick_all_reduce import QuickReduceRegime
    from aiter.ops.flydsl.kernels.comm.quick_allreduce_fusions import (
        mxfp4_scale_shape,
    )
    from aiter.ops.flydsl.one_shot_allreduce import OneShotAllReduceRMSNorm
    from aiter.ops.flydsl.quick_allreduce import (
        FlyQuickAllReduce,
        FlyQuickAllReduceRMSNorm,
    )

    del engine_kw  # the knobs come per candidate
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    every = baselines == "all"
    # CustomAllreduce only for the exact stock columns.
    tp_group = _init_dist(rank, tp, init_method, hip=True, custom=every)
    gloo = tp_group.cpu_group
    group = tp_group.device_group
    comm = tp_group.device_communicator
    qr = comm.qr_comm
    if qr is not None and qr.disabled:
        qr = None
    ca = comm.ca_comm
    if ca is not None and ca.disabled:
        ca = None
    nccl = comm.pynccl_comm
    if nccl is not None and nccl.disabled:
        nccl = None
    level = QuickReduceRegime[HIP_QR_REGIME]
    link = fly_policy.detect_link()
    # Built in a fixed order: each engine's IPC exchange is a collective, and
    # so is each width's build (``preload`` below).
    specs = [(a, a, {}) for a in algorithms]
    specs += [(name, a, dict(knobs)) for name, a, knobs in extra]
    engines = {}
    for name, algorithm, knobs in specs:
        engines[name] = FlyQuickAllReduceRMSNorm(
            group=gloo,
            device=device,
            rank=rank,
            world_size=tp,
            algorithm=algorithm,
            link=link,
            min_bytes=0,
            **knobs,
        )
    # The all-reduce each schedule's fused kernel replaces, as production
    # builds it, for the unfused columns. A schedule can ship fused only
    # (the ring on gfx950/xGMI); it has no unfused columns.
    plains = {}
    for algorithm in algorithms if every else ():
        if not _ships(tp, algorithm, link):
            continue
        plains[algorithm] = FlyQuickAllReduce(
            group=gloo,
            device=device,
            rank=rank,
            world_size=tp,
            algorithm=algorithm,
            link=link,
            min_bytes=0,
        )
        plains[algorithm].preload()
    mxfp4 = mxfp4 and all(engines[a].supports_mxfp4 for a in algorithms)
    # The payload ceiling is a speed policy, so it is lifted, as in the
    # one-shot's own bench; the policy below decides where it is timed.
    oneshot = OneShotAllReduceRMSNorm(
        group=gloo, device=device, rank=rank, world_size=tp, max_bytes=1 << 30
    )
    policy = fly_policy.resolve_fused_policy(world_size=tp, link=link)
    spec_of = {name: (algorithm, knobs) for name, algorithm, knobs in specs}
    reps, rounds = timing
    eps = fab.RMS_EPS

    # The inputs and every candidate's outputs, for the whole spawn. Refer to
    # flydsl_allreduce_bench for why the addresses must not change.
    names = (
        *engines,
        "oneshot",
        *_unfused_names(algorithms, mxfp4),
        *FUSED_STOCK,
        *EXACT_STOCK,
    )
    max_bytes = max(m * hidden * 2 for m, hidden in cases)
    bufs = {
        name: torch.empty(max_bytes, dtype=torch.uint8, device=device)
        for name in (
            "inp",
            "residual",
            "ar",
            *(f"{n}:{o}" for n in names for o in ("out", "res")),
        )
    }
    if mxfp4:
        bufs["q"] = torch.empty(max_bytes // 4, dtype=torch.uint8, device=device)
        bufs["q_s"] = torch.empty(
            max(math.prod(mxfp4_scale_shape(m, hidden)) for m, hidden in cases),
            dtype=torch.uint8,
            device=device,
        )

    def _view(name, m, hidden):
        return bufs[name][: m * hidden * 2].view(torch.bfloat16).view(m, hidden)

    rows = []
    try:
        for m, hidden in cases:
            inp, residual_src, weight = _fused_inputs(m, hidden, rank, device)
            x = _view("inp", m, hidden)
            x.copy_(inp)
            residual = _view("residual", m, hidden)
            residual.copy_(residual_src)
            total = x.to(torch.float32)
            dist.all_reduce(total, group=group)
            ref_out, ref_res = fab.fused_reference(total, residual, weight, eps)
            nbytes = m * hidden * 2
            outs = {
                n: (_view(f"{n}:out", m, hidden), _view(f"{n}:res", m, hidden))
                for n in names
            }
            # A --candidates engine whose pinned geometry this width does not
            # have is left out: n/a. So is a schedule with no fused build at
            # this width (the ring at TP8 hidden 12288 needs a 1536-thread row).
            live = {
                name: eng
                for name, eng in engines.items()
                if (name in algorithms and eng.supports_hidden(hidden))
                or (
                    name not in algorithms
                    and _fused_applies(*spec_of[name], tp, hidden)
                )
            }
            if _fused_route(policy, nbytes) == "oneshot" and oneshot.supports_hidden(
                hidden
            ):
                live["oneshot"] = oneshot
            for eng in live.values():
                eng.preload(hidden)
            thunks = _fused_bench_thunks(
                live,
                qr,
                level,
                outs,
                x,
                residual,
                weight,
                _view("ar", m, hidden),
                eps,
            )
            if every:
                thunks.update(
                    fab.exact_fused_thunks(
                        ca,
                        nccl,
                        outs,
                        x,
                        residual,
                        weight,
                        _view("ar", m, hidden),
                        eps,
                    )
                )
            else:
                thunks = {
                    n: t
                    for n, t in thunks.items()
                    if n not in FUSED_STOCK or n in FUSED_REFERENCE
                }
            # MXFP4 needs an unpadded row.
            quant = {
                a: (
                    bufs["q"][: nbytes // 4],
                    bufs["q_s"][: math.prod(mxfp4_scale_shape(m, hidden))],
                )
                for a in algorithms
                if mxfp4 and engines[a].pads_hidden(hidden) == hidden
            }
            for a in quant:
                engines[a].preload(hidden, mxfp4=True)
            thunks.update(
                _unfused_bench_thunks(
                    engines,
                    plains,
                    quant,
                    outs,
                    x,
                    residual,
                    weight,
                    _view("ar", m, hidden),
                    eps,
                )
            )
            hip_prod = False
            if "hip_fused" in thunks:
                qr.qr_quant_level = level
                hip_prod = qr._should_hip(x)

            graphs, res = {}, {}
            for name, thunk in thunks.items():
                graphs[name] = fab.capture(thunk)
                out, res_out = fab.graded_replay(graphs[name], outs[name], gloo)
                res[name] = {
                    "sqnr_db": min(
                        _sqnr_db(out.float(), ref_out.float()),
                        _sqnr_db(res_out.float(), ref_res.float()),
                    )
                }
            times = fab.time_graphs(graphs, gloo, reps=reps, rounds=rounds)
            for name, us in times.items():
                res[name]["us"] = us
            for name, eng in live.items():
                res[name]["variant"] = eng.variant(hidden, nbytes)
            for a, plain in plains.items():
                res[f"{a}+norm"]["variant"] = plain.variant(nbytes)
            for a in quant:
                res[f"{a}_mxfp4"]["variant"] = engines[a].variant(
                    hidden, nbytes, mxfp4=True
                )
                if a in plains:
                    res[f"{a}+norm+mxfp4"]["variant"] = plains[a].variant(nbytes)
            wire = "fp16" if qr is not None and qr.use_fp16_kernels else "bf16"
            for name in FUSED_STOCK:
                if name in res:
                    res[name]["variant"] = f"{HIP_QR_REGIME.lower()}/{wire}"
            fab.mark_staged(res, ca)
            rows.append({"hip prod": hip_prod, "candidates": res})
            del graphs
    finally:
        _teardown([*engines.values(), *plains.values(), oneshot], gloo)
    return rows


def _unfused_names(algorithms, mxfp4: bool) -> tuple[str, ...]:
    """The unfused and MXFP4 bench candidates of each schedule."""
    names = tuple(f"{a}+norm" for a in algorithms)
    if mxfp4:
        names += tuple(n for a in algorithms for n in (f"{a}_mxfp4", f"{a}+norm+mxfp4"))
    return names


def _unfused_bench_thunks(
    engines, plains, quant, outs, x, residual, weight, ar_buf, eps
) -> dict:
    """``<schedule>+norm``: ``FlyQuickAllReduce`` then ``rmsnorm2d_fwd_with_add``,
    the unfused path a fused schedule replaces. For each schedule in *quant*,
    which maps it to the MXFP4 outputs, also ``<schedule>_mxfp4`` (the fused
    MXFP4 kernel) and ``<schedule>+norm+mxfp4`` (the unfused path, then
    ``per_1x32_f4_quant_hip``)."""
    from aiter import per_1x32_f4_quant_hip, rmsnorm2d_fwd_with_add

    thunks = {}
    for a, plain in plains.items():

        def _unfused(p=plain, o=outs[f"{a}+norm"]):
            p.allreduce(x, ar_buf)
            rmsnorm2d_fwd_with_add(o[0], ar_buf, residual, o[1], weight, eps)

        thunks[f"{a}+norm"] = _unfused
    for a, (q, q_s) in quant.items():

        def _fused_mxfp4(e=engines[a], o=outs[f"{a}_mxfp4"], q=q, q_s=q_s):
            e.allreduce_rmsnorm_mxfp4(
                x, residual, weight, eps, q, q_s, out=o[0], residual_out=o[1]
            )

        thunks[f"{a}_mxfp4"] = _fused_mxfp4
        if a not in plains:
            continue

        def _unfused_mxfp4(p=plains[a], o=outs[f"{a}+norm+mxfp4"]):
            p.allreduce(x, ar_buf)
            rmsnorm2d_fwd_with_add(o[0], ar_buf, residual, o[1], weight, eps)
            per_1x32_f4_quant_hip(o[0], shuffle=True)

        thunks[f"{a}+norm+mxfp4"] = _unfused_mxfp4
    return thunks


def _fused_route(policy, nbytes: int) -> str:
    """The family the fused policy routes *nbytes* to with
    ``AITER_QUICK_REDUCE_QUANTIZATION=INT4``, or ``fallback``."""
    alg = policy.select(nbytes, quantized=True)
    return "fallback" if alg is None else alg.value


@benchmark()
def bench_quick_allreduce_rmsnorm(
    tokens, hidden, tp, algorithms, route, extra=(), mxfp4=False
):
    """The fused FlyDSL path production routes the payload to against the best
    quantized and the best exact stock fused path, plus each schedule on its
    own and against its unfused path (``<schedule> vs unfused``).

    *route* is the family the fused policy picks for the payload. *extra* are
    the ``--candidates`` engines, timed in the same spawn. *mxfp4* adds each
    schedule's MXFP4-quantizing kernel against its unfused path
    (``<schedule> mxfp4 vs unfused``).
    """
    key = _bench_key(tp, algorithms, None, None, extra, "ar_rmsnorm", mxfp4)
    rows = _result(key, (tokens, hidden))
    pinned = tuple(name for name, _alg, _knobs in extra)
    names = [
        n
        for n in (
            *algorithms,
            "oneshot",
            *pinned,
            *_unfused_names(algorithms, mxfp4),
            *FUSED_STOCK,
            *EXACT_STOCK,
        )
        if n in rows[0]["candidates"]
    ]
    got = {n: fab.collapse([r["candidates"][n] for r in rows]) for n in names}

    fails = []
    for name, c in got.items():
        if name in FUSED_STOCK:
            floor = HIP_SQNR_FLOOR_DB
        elif name in EXACT_STOCK or name == "oneshot":
            floor = EXACT_SQNR_FLOOR_DB
        else:
            floor = FUSED_SQNR_MIN_DB
        if c["SQNR dB"] < floor:
            fails.append(f"{name}: SQNR {c['SQNR dB']:.2f} dB below {floor} dB")
        if c["variant"] is not None and c["variant"].startswith("MIXED"):
            fails.append(f"{name}: ranks ran different kernels: {c['variant']}")
    _check(f"ar_rmsnorm tp={tp} {tokens}x{hidden}", fails)

    fly = got.get(route)
    fly_us = fly["us"] if fly else None
    quant, quant_us = fab.best_candidate(got, FUSED_STOCK, HIP_SQNR_FLOOR_DB)
    exact, exact_us = fab.best_candidate(got, EXACT_STOCK, EXACT_SQNR_FLOOR_DB)
    ret = {
        "gfx": ARCH,
        "operation": "ar_rmsnorm",
        "KiB": tokens * hidden * 2 / 1024,
        "route": route,
        "flydsl us": fly_us,
        "flydsl SQNR dB": fly["SQNR dB"] if fly else None,
        "best quantized": quant,
        "best quantized us": quant_us,
        "best quantized SQNR dB": got[quant]["SQNR dB"] if quant else None,
        "flydsl vs quantized": fab.speedup(quant_us, fly_us),
        "best exact": exact,
        "best exact us": exact_us,
        "best exact SQNR dB": got[exact]["SQNR dB"] if exact else None,
        "flydsl vs exact": fab.speedup(exact_us, fly_us),
        "hip_fused in prod": rows[0]["hip prod"],
    }
    for algorithm in algorithms:
        # A schedule with no fused build at this width has no time: n/a.
        mine = got.get(algorithm)
        mine_us = mine["us"] if mine else None
        ret[f"{algorithm} vs quantized"] = fab.speedup(quant_us, mine_us)
        unfused = got.get(f"{algorithm}+norm")
        ret[f"{algorithm} vs unfused"] = fab.speedup(
            unfused["us"] if unfused else None, mine_us
        )
        if mxfp4:
            fused, unfused = got.get(f"{algorithm}_mxfp4"), got.get(
                f"{algorithm}+norm+mxfp4"
            )
            ret[f"{algorithm} mxfp4 vs unfused"] = (
                fab.speedup(unfused["us"], fused["us"]) if fused and unfused else None
            )
    for name, c in got.items():
        ret.update({f"{name} {field}": v for field, v in c.items()})
    return ret


def _bench_fused(args, tps, algos, link) -> None:
    algos = tuple(a for a in algos if a in FUSED_ALGORITHMS)
    extra = _candidates(args, "ar_rmsnorm", algos)
    mxfp4 = args.mxfp4
    if mxfp4 and ARCH != "gfx950":
        aiter.logger.warning("--mxfp4 needs gfx950, not %s; ignoring it", ARCH)
        mxfp4 = False
    shapes = (
        FUSED_BENCH_SHAPES
        if args.mnk is None
        else [(int(t), int(h)) for t, h in args.mnk]
    )
    rows = []
    for tp in tps:
        # A schedule with no fused ladder at this (arch, link, tp) is never
        # built.
        shipped = tuple(a for a in algos if _ships(tp, a, link, fused=True))
        if not shipped:
            continue
        policy = fly_policy.resolve_fused_policy(world_size=tp, link=link)
        key = _bench_key(tp, shipped, None, None, extra, "ar_rmsnorm", mxfp4)
        for shape in shapes:
            _register(key, shape)
        rows += [
            bench_quick_allreduce_rmsnorm(
                tokens,
                hidden,
                tp,
                shipped,
                route=_fused_route(policy, tokens * hidden * 2),
                extra=extra,
                mxfp4=mxfp4,
            )
            for tokens, hidden in shapes
        ]
    rows = [{k: v for k, v in r.items() if k not in ("extra", "mxfp4")} for r in rows]

    candidates = (
        *algos,
        "oneshot",
        *(name for name, _a, _k in extra),
        *_unfused_names(algos, mxfp4),
        *FUSED_STOCK,
        *EXACT_STOCK,
    )
    schedules = [
        *(f"{n} us" for n in candidates),
        *(f"{a} vs quantized" for a in algos),
        *(f"{a} vs unfused" for a in algos),
        *(f"{a} mxfp4 vs unfused" for a in algos if mxfp4),
        "hip_fused in prod",
    ]
    tables = fab.bench_tables(
        rows,
        candidates=candidates,
        drop=["algorithms"],
        title="flydsl allreduce + rmsnorm vs stock",
        times=(),
        sections=[("every candidate's time", schedules)],
        geomean=("flydsl vs quantized", "flydsl vs exact"),
        geomean_by=("tp", "route"),
    )
    for title, df in tables:
        aiter.logger.info("%s (markdown):\n%s", title, fab.to_markdown(df))
    cast = os.environ.get("AITER_QUICK_REDUCE_CAST_BF16_TO_FP16", "1")
    header = fab.provenance(
        args,
        link,
        [
            (
                f"- hip: QuickAllReduce at {HIP_QR_REGIME}, "
                f"AITER_QUICK_REDUCE_CAST_BF16_TO_FP16={cast}"
            ),
            (
                "- `route`: the family the fused policy picks with "
                "AITER_QUICK_REDUCE_QUANTIZATION=INT4; `flydsl` is that "
                "kernel (`oneshot` is OneShotAllReduceRMSNorm)"
            ),
            (
                "- `best quantized`: the faster of `hip_fused` (HIP quick reduce's "
                "fused kernel; only for rows that divide its 32 KiB tile, so not "
                f"at hidden 7168) and `hip+norm`, at or above {HIP_SQNR_FLOOR_DB:g} dB"
            ),
            (
                "- `best exact`: the fastest of "
                + ", ".join(f"`{n}`" for n in EXACT_STOCK)
                + f" at or above {EXACT_SQNR_FLOOR_DB:g} dB; `cdr*` only where "
                "CustomAllreduce accepts the payload"
            ),
            "- `flydsl vs X` is `X us / flydsl us`: above 1.0 FlyDSL is faster",
            (
                "- `<schedule> vs unfused` is `<schedule>+norm us / <schedule> us`; "
                "`<schedule>+norm` is FlyQuickAllReduce, then "
                "rmsnorm2d_fwd_with_add"
                + (
                    "; `+mxfp4` adds per_1x32_f4_quant_hip after it, against "
                    "the fused `<schedule>_mxfp4`"
                    if mxfp4
                    else ""
                )
            ),
            "- `n/a`: the candidate cannot run that payload, or is not timed there",
            fab.baselines_line(args.baselines, FUSED_REFERENCE),
        ],
    )
    fab.write_outputs(
        args, "FlyDSL quick all-reduce + RMSNorm bench", header, tables, rows
    )
    _write_json(args.out, rows)


def _route(policy, nbytes: int) -> str:
    """The algorithm production dispatch runs *nbytes* on with quantization
    on, or ``fallback`` for ``cross_device_reduce`` and RCCL."""
    alg = policy.select(nbytes, quantized=True)
    return "fallback" if alg is None else alg.value


def _list_candidates(args) -> list:
    """``--list-candidates``: every configuration of the ``-a`` schedules that a
    candidate row can pin for ``--operation``, as
    ``flydsl_allreduce_bench.Candidate`` rows.

    The plain schedules build every ``block`` x ``super_tile`` on a flat
    payload; the engine clamps a grid cap to the resident workgroups. A fused
    row pins ``atoms_per_row`` (the row geometry), ``super_tile`` and
    ``grid_cap``, and on the mesh also the low-latency build
    (``fused_fly_mesh_ll_*``), and is listed only where it builds as named at
    one or more of the run's widths and world sizes (``_fused_applies``).
    """
    from aiter.ops.flydsl.quick_allreduce import ALGORITHMS as HOST_ALGORITHMS
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduceRMSNorm

    algos = [a for a in ALGORITHMS if a in args.algorithm]
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    out = []
    if args.operation != "ar_rmsnorm":
        prefix = {"mesh": "fly_int4", "ring": "fly_int4_ring"}
        for a in algos:
            for b, st in itertools.product(
                SUPPORTED_BLOCKS, HOST_ALGORITHMS[a].super_tiles
            ):
                for g in fab.list_grid_caps(cus):
                    out.append(
                        fab.Candidate(
                            f"{prefix[a]}_b{b}_st{st}_g{g}",
                            "ar",
                            a,
                            {"super_tile": st, "grid_cap": g, "block": b},
                            (),
                        )
                    )
        return out
    tps = args.tp or list(SUPPORTED_WORLDS)
    hiddens = sorted({h for _m, h in (args.mnk or FUSED_BENCH_SHAPES)})

    def _builds(a, knobs):
        return any(_fused_applies(a, knobs, tp, h) for tp in tps for h in hiddens)

    # A ring row fits a rank's chunk, so its widest row is at TP2.
    row_atoms = {"mesh": (1, 2, 4, 8), "ring": (1, 2, 4)}
    for a in algos:
        for apr, st in itertools.product(row_atoms[a], HOST_ALGORITHMS[a].super_tiles):
            for g in fab.list_grid_caps(FlyQuickAllReduceRMSNorm.WGS_PER_CU * cus):
                knobs = {"super_tile": st, "grid_cap": g, "atoms_per_row": apr}
                if _builds(a, knobs):
                    out.append(
                        fab.Candidate(
                            f"fused_fly_{a}_a{apr}_st{st}_g{g}",
                            "ar_rmsnorm",
                            a,
                            knobs,
                            (),
                        )
                    )
        if a != "mesh":
            continue
        # The low-latency build: super-tile 1 only.
        ll_cus = FlyQuickAllReduceRMSNorm.LOW_LATENCY_WGS_PER_CU * cus
        for apr in row_atoms[a]:
            for g in fab.list_grid_caps(ll_cus):
                knobs = {
                    "super_tile": 1,
                    "grid_cap": g,
                    "atoms_per_row": apr,
                    "low_latency": True,
                }
                if _builds(a, knobs):
                    out.append(
                        fab.Candidate(
                            f"fused_fly_mesh_ll_a{apr}_st1_g{g}",
                            "ar_rmsnorm",
                            a,
                            knobs,
                            (),
                        )
                    )
    return out


def _candidates(args, operation: str, algos) -> tuple:
    """``(name, algorithm, knobs)`` of every ``--candidates`` row for *algos*."""
    if args.candidates is None:
        return ()
    return tuple(
        (c.name, c.algorithm, tuple(sorted(c.knobs.items())))
        for c in fab.load_candidates(
            args.candidates,
            operation=operation,
            algorithms=tuple(algos),
            candidate_set=args.candidate_set,
        )
    )


def _bench(args, tps, algos, link) -> None:
    algos = tuple(a for a in ALGORITHMS if a in algos)
    if args.operation == "ar_rmsnorm":
        _bench_fused(args, tps, algos, link)
        return
    extra = _candidates(args, "ar", algos)
    rows = []
    for tp in tps:
        shipped = tuple(a for a in algos if _ships(tp, a, link))
        if not shipped:
            continue
        if args.mnk is not None:
            shapes = [(int(t), int(h)) for t, h in args.mnk]
        else:
            payloads = {n for a in shipped for n in _ship_payloads(tp, a, link)[0]}
            shapes = [(n // _ROW_BYTES, HIDDEN) for n in sorted(payloads)]
        policy = _policy(tp, link)
        for grid_cap, block in itertools.product(args.grid_cap, args.block):
            # Every case of a spawn is registered before its first result.
            for shape in shapes:
                _register(_bench_key(tp, shipped, grid_cap, block, extra), shape)
            rows += [
                bench_quick_allreduce(
                    tokens,
                    hidden,
                    tp,
                    shipped,
                    route=_route(policy, tokens * hidden * 2),
                    grid_cap=grid_cap,
                    block=block,
                    extra=extra,
                )
                for tokens, hidden in shapes
            ]
    rows = [{k: v for k, v in r.items() if k != "extra"} for r in rows]

    drop = ["algorithms"]
    drop += [k for k in ("grid_cap", "block") if getattr(args, k) == [None]]
    tables = fab.bench_tables(
        rows,
        candidates=(*algos, *(name for name, _a, _k in extra), "hip"),
        drop=drop,
        title="flydsl quick allreduce vs hip",
    )
    for title, df in tables:
        aiter.logger.info("%s (markdown):\n%s", title, fab.to_markdown(df))
    cast = os.environ.get("AITER_QUICK_REDUCE_CAST_BF16_TO_FP16", "1")
    header = fab.provenance(
        args,
        link,
        [
            (
                f"- hip: QuickAllReduce at {HIP_QR_REGIME}, "
                f"AITER_QUICK_REDUCE_CAST_BF16_TO_FP16={cast}"
            ),
            "- `X vs hip` is `hip us / X us`: above 1.0 the schedule is faster",
            fab.baselines_line(args.baselines, REFERENCE),
        ],
    )
    fab.write_outputs(args, "FlyDSL quick all-reduce INT4 bench", header, tables, rows)
    _write_json(args.out, rows)


def _write_json(path: str | None, rows: list[dict]) -> None:
    """``-o``: the main table's rows as JSON."""
    if not path or not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(
            {
                "meta": {
                    "gfx": ARCH,
                    "timer": f"CUDA graph of {GRAPH_INNER} calls, "
                    f"{_TIMING[0]} replays per sample, median of {_TIMING[1]} "
                    "rounds",
                },
                "rows": rows,
            },
            fh,
            indent=2,
            default=str,
        )
    aiter.logger.info("wrote %s", path)


def main():
    n_gpu = fab.gpu_count()

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=__doc__,
    )
    # --tp, -d/--dtype (bf16 only) and --full. A world size that is named but
    # cannot run is an error.
    add_multigpu_args(
        parser,
        tp_choices=SUPPORTED_WORLDS,
        dtypes=("bf16",),
        tp_flags=("--tp",),
        dtype_flags=("-d", "--dtype"),
    )
    parser.add_argument(
        "-a",
        "--algorithm",
        nargs="*",
        default=list(ALGORITHMS),
        choices=ALGORITHMS,
        help="Schedules to sweep. Default both.\n    e.g.: -a ring",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="(tokens, hidden) pairs for the shipping sweep, at each TP run.\n"
        "Default: derived from the dispatch policy, one payload per kernel\n"
        "production selects on this host.\n"
        "    e.g.: -s 512,5120 9216,5120",
    )
    parser.add_argument(
        "--grid-cap",
        type=int,
        nargs="*",
        default=[None],
        help="Persistent-launch block caps for the shipping sweep. Default: the\n"
        "engine's own. The engine clamps a cap to the measured resident\n"
        "workgroups per CU.",
    )
    parser.add_argument(
        "--block",
        type=int,
        nargs="*",
        default=[None],
        choices=(*SUPPORTED_BLOCKS, None),
        help="Threads per block for the shipping sweep, on every rung. Default:\n"
        "each rung's own.",
    )
    parser.add_argument(
        "-o",
        "--out",
        default=None,
        help="Optional JSON output path for the shipping-sweep rows, or for\n"
        "the bench rows.",
    )
    parser.add_argument(
        "--operation",
        choices=OPERATIONS,
        default=None,
        help="ar: the plain all-reduce. ar_rmsnorm: all-reduce + residual add +\n"
        "RMSNorm. verify runs both unless one is named; bench runs ar unless\n"
        "ar_rmsnorm is named.",
    )
    parser.add_argument(
        "--mxfp4",
        action="store_true",
        help="bench, ar_rmsnorm on gfx950: also time each schedule's\n"
        "MXFP4-quantizing fused kernel against its unfused path.",
    )
    parser.add_argument(
        "--handshake",
        choices=("lamport",),
        default=None,
        help="verify: run every plain mesh engine on the Lamport handshake,\n"
        "including one whose ladder ships flag. Not the ring: its Lamport\n"
        "build takes an uncached inbox only. The fused and\n"
        "production-dispatch checks keep their ladders' handshakes.\n"
        "    e.g.: --handshake lamport",
    )
    fab.add_bench_args(parser)
    args = parser.parse_args()
    fab.check_bench_args(parser, args)
    if args.mxfp4 and args.baselines != "all":
        # Its columns come with the unfused ones, which only ``all`` builds.
        parser.error("--mxfp4 needs --baselines all")
    if ARCH not in SUPPORTED_ARCHS:
        raise SystemExit(f"FlyQuickAllReduce is unsupported on {ARCH}")
    if args.list_candidates:
        fab.write_candidates(_list_candidates(args))
        return
    global _TIMING, _BASELINES, _HANDSHAKE
    _TIMING = (args.reps, args.rounds)
    _BASELINES = args.baselines
    _HANDSHAKE = args.handshake

    # The default run takes one world size (the largest that fits), --full every
    # supported one that fits, and --tp the ones named.
    tps, dts = resolve_multigpu_args(args, n_gpu=n_gpu)
    tps = fab.select_world_sizes(
        args.tp or tps,
        explicit=bool(args.tp),
        n_gpu=n_gpu,
        supported=SUPPORTED_WORLDS,
    )
    algos = args.algorithm

    if args.mnk is not None:
        for mnk in args.mnk:
            if not isinstance(mnk, tuple) or len(mnk) != 2:
                raise ValueError(f"-s expects tokens,hidden; got {mnk!r}")
    link = fly_policy.detect_link()

    if args.scenario == "bench":
        if dts:
            # quick_all_reduce.py reads this variable at import time, and
            # disables QuickAllReduce for the whole process if it does not
            # name a regime. The spawned ranks inherit it. Build the HIP
            # module here, not in every rank at once.
            os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = HIP_QR_REGIME
            aiter.qr_max_size()
            _bench(args, tps, algos, link)
    else:
        global _CI_SPEC
        if not args.full:
            _CI_SPEC = (tps, algos, args.operation)
        if args.operation in (None, "ar"):
            _verify(args, tps, algos, dts, link)
        if args.operation in (None, "ar_rmsnorm"):
            _verify_fused(tps, algos, args.full)
    _FAILURES.extend(fab.close_rank_servers())

    if _FAILURES:
        raise SystemExit(
            f"{len(_FAILURES)} FlyQuickAllReduce check(s) failed:\n  "
            + "\n  ".join(_FAILURES)
        )


if __name__ == "__main__":
    freeze_support()
    from time import perf_counter

    start = perf_counter()
    main()
    end = perf_counter()
    aiter.logger.info(f"Test execution took {end - start:.2f}s")
