# SPDX-License-Identifier: MIT
"""Flag layout and 16 B load / store helpers of the exact two-stage all-reduce that fused_ar_attn_res_prefill.py
runs: a FlyDSL port of aiter main's cross_device_reduce_2stage (csrc/include/custom_all_reduce.cuh), TP8 bf16.
The fused kernel keeps its start / end sync and its reduce-scatter (rank-order fp32 sums, one bf16 rounding, so the
sum is bit-exact with main) and replaces its all-gather by the AttnRes read.
"""

import flydsl.expr as fx

from aiter.ops.flydsl.kernels import communication_ops_utils as C

WORLD = 8
WAVE = 64
NB = 1024  # signal slots per rank (max workgroups)
START_OFF, END_OFF, CNT_OFF = 0, NB * WORLD, 2 * NB * WORLD
# grid-barrier counters of the fused kernel, one per slot (64)
GBAR_OFF = 2 * NB * WORLD + NB
# The cpq and p2d words below keep the addresses the fused kernel was tuned with, far from the barrier counters and
# from each other: packing them right after the barrier counters measured 1.0-1.6 us slower per call at 1024-2048
# tokens (TP8, MI355X, ABBA).
CHQ_MAX = 16
# cpq (in-kernel chunked copy-in): per-slot call epoch, per-(slot, chunk) local arrival counters, per-(slot, chunk,
# source rank) chunk-ready flags pushed by the source's last copier
CHE_OFF = 869504
CHC_OFF = CHE_OFF + 64
CHF_OFF = CHC_OFF + 64 * CHQ_MAX
# p2d (dynamic phase-2 rows): per-slot (grab counter, done counter), local, zeroed by the last workgroup of a call
P2D_OFF = 1937600
FLAG_WORDS = P2D_OFF + 64 * 2


def _ld16(base_i64, pack):
    """16-byte global load of pack index *pack* (i32) from base."""
    return fx.generic_load(C._ptr_plus(base_i64, pack * fx.Int32(4), 4), count=4)


def _st16(base_i64, pack, vec):
    fx.generic_store(C._ptr_plus(base_i64, pack * fx.Int32(4), 4), vec)
