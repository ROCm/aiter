# SPDX-License-Identifier: MIT
"""Flag-word layout of the fused prefill kernel (fused_ar_attn_res_prefill.py): the start / end flags and the
grid-barrier counters of its two-stage all-reduce, the cpq copy-in flags and the p2d row counters.
"""

from aiter.ops.flydsl.kernels.comm.transport import WORLD

NB = 1024  # signal slots per rank (max workgroups)
START_OFF, END_OFF, CNT_OFF = 0, NB * WORLD, 2 * NB * WORLD
# grid barrier of the fused kernel, per slot (64): arrival counter, generation word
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
