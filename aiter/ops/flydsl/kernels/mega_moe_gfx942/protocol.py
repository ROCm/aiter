# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Layouts of the buffers one kernel writes and another reads (both import them)."""

# EP sizes: powers of two up to 8 (a rank is a lane mask into a peer table; a source id
# keeps 3 bits for its rank).
EP_SIZES = (4, 8)
# (H, I) -> (routed experts, top-k values): DeepSeek-V4-Flash (top-6), MiMo-V2.6-Flash
# (top-8), DeepSeek-V4.1-Flash; any layer of these dimensions and top-k runs.
LAYERS = {
    (4096, 2048): (256, (6, 8)),
    (5120, 2304): (384, (6,)),
    (4096, 4096): (256, (8,)),
}


def layer_takes(model_dim, inter_dim, experts, topk):
    """Whether (H, I, topk) is in LAYERS with its routed experts plus up to half as many
    redundant ones (sglang's ``--ep-num-redundant-experts``)."""
    routed, topks = LAYERS.get((model_dim, inter_dim), (0, ()))
    return 0 < routed <= experts <= routed + routed // 2 and topk in topks


# A buffer the kernels address by row stays below 2 GiB: byte offsets are i32, and a
# masked lane's buffer access goes to offset 0x7FFFFFFF, out of range only below 2 GiB.
BUFFER_BYTES_MAX = 1 << 31


def ws_layout(E_LOCAL, NPES):
    """(E_GLOBAL, CFLAG, FFLAG, ARRIVED): the experts of all ranks and the i32 offsets
    of the workspace regions after the count matrix [NPES][E_GLOBAL]."""
    assert NPES in EP_SIZES, NPES
    E_GLOBAL = NPES * E_LOCAL
    CFLAG = NPES * E_GLOBAL
    return E_GLOBAL, CFLAG, CFLAG + NPES, CFLAG + 2 * NPES


# ---- small path (small_m.py): a rank's symmetric buffer, its control block ----------
SMALL_LINE = 64  # bytes per cross-rank flag / counter (one cache line each)


def small_sym_layout(H, TOPK, TMAX, E_LOCAL, NPES):
    """(byte offset of each region, total bytes) of a rank's symmetric buffer: fixed
    slots of TMAX rows per local expert (``rx`` fp8 rows, ``rs`` scales, ``rw`` route
    weights, ``rid`` source ids), ``run`` (rows taken per expert), ``done`` (each
    source's finished calls, in DONE_UNIT steps), ``cin`` (bf16 rows sent back per
    (token, slot)), ``cflag`` (rank s sent all its rows back: the epoch)."""
    assert NPES in EP_SIZES, NPES
    rows = E_LOCAL * TMAX
    sizes = (
        ("rx", rows * H),
        ("rs", rows * (H // 128) * 4),
        ("rw", rows * 4),
        ("rid", rows * 4),
        ("run", E_LOCAL * SMALL_LINE),
        ("done", NPES * SMALL_LINE),
        ("cin", TMAX * TOPK * H * 2),
        ("cflag", NPES * SMALL_LINE),
    )
    off, pos = {}, 0
    for name, nbytes in sizes:
        off[name] = pos
        pos += -(-nbytes // 256) * 256
    return off, pos


def small_max_tiles(TOPK, TMAX, BM, E_LOCAL):
    """m-tiles a rank can receive (TMAX tokens, <= min(topk, E_LOCAL) routes each)."""
    return TMAX * min(TOPK, E_LOCAL) // BM + E_LOCAL


# control block (local, int32; a 64 B line per counter): [SC_EPOCH] calls completed, the
# combine count (top, then one per block id % 8), the 8 unit slices' counters, then the
# gemm1 units done of each m-tile
SC_EPOCH, SC_TOP = 0, 32
SC_SUB = 48
SC_HEAD = SC_SUB + 8 * 16
SC_TILE = SC_HEAD + 8 * 16
