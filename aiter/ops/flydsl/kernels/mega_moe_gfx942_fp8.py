# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

# ruff: noqa: B023, SIM102
# FlyDSL trace-time code: the lambdas handed to pick() run inside the same loop
# iteration (no late binding), and every `if` on a traced value lowers to its own scf.if
# (not foldable into `and`).
"""FlyDSL device code: the whole EP8 MoE layer as ONE persistent kernel per rank (8 XCD
x 38 blocks x 256 threads), generic over the Qwen3 MoE geometry (hidden H, intermediate
INTER; 128 experts, top-8, 16 experts per rank).

Phases per block b:
  front    b < M: bf16 row -> 1x128 fp8 quant, P2P push of the row (+ scales) to every
           rank owning one of its experts, (ids, weights) meta to every rank, per-token
           epoch flag; block BH publishes this rank's per-expert row counts to every
           rank.
  plan     every block reads the 8 x 16 count matrix of its rank and derives the same
           work list: ceil(R / 128) equal row tiles (multiples of 16) per expert, units
           = GEMM1 (expert, 96-feature gate/up slice, tile) for every tile, then GEMM2
           (expert, 256-feature output slice, tile).
  pool     a block's first unit is static (XCD-major), the rest come from one dynamic
           ticket counter. A GEMM1 unit builds its tile's row list, runs fp8 MFMA
           16x16x32 with 128x128 block scales, SiLU(gate)*up -> fp8 act (one scale per
           (row, 96 features)) and counts the tile ready. A GEMM2 unit waits for its
           tile's GEMM1 slices (device-scope release/acquire), computes its 256 output
           features, pushes int8 + per-16 scale P2P into the token owner's [token][k]
           slot; the tile's last GEMM2 unit publishes the (token, k) flags. Every unit's
           output region and k order are fixed by the counts, so results never depend on
           claim order.
  combine  b < M: waits for its valid (token, k) flags, sums the slots in k order ->
           bf16 out.
Flags are epoch-tagged; pool counters are parity double-buffered and zeroed in-kernel
one call ahead (graph safe).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .act import sigmoid_f32

# aiter's helpers for operations FlyDSL 0.6.0 has no stable API for: hw_xcc_id (s_getreg
# HW_REG_XCC_ID), invalidate_l1 (buffer_inv sc0), memrealtime (s_memrealtime) and qsa's
# hold (an empty side-effecting asm that uses a value; fx has no inline asm and no
# llvm.fake.use).
from .communication_ops_utils import hw_xcc_id, invalidate_l1, memrealtime
from .qsa.sparse_prefill_common import hold

NB = 38
TSN = 16  # timestamp slots per block (eager debug only)
BH = 8 * NB - 1  # block that publishes this rank's per-expert row counts
MAXT = 128
# largest supported hidden (heap / scratch are sized for it, shared by every geometry)
HMAX = 4096
IMAX = 1536  # largest supported intermediate size

# shmem heap layout (byte offsets, identical on every rank)
_SIZES = {
    "recv_x": 2 * 8 * MAXT * HMAX,
    "recv_s": 2 * 8 * MAXT * 32 * 4,
    "ent": 2 * 16 * 8 * MAXT * 8,
    "ewt": 2 * 16 * 8 * MAXT * 4,
    "cntw": 2 * 8 * 16 * 8,
    "comb": 2 * MAXT * 8 * HMAX * 2,
    "cflag": MAXT * 8 * 4,
}
HEAP_OFF = {}
_t = 0
for _k, _v in _SIZES.items():
    HEAP_OFF[_k] = _t
    _t += (_v + 4095) // 4096 * 4096
HEAP_BYTES = _t

# local scratch layout (byte offsets)
_LSIZES = {
    "act": 16 * 1024 * IMAX,
    "acts": 16 * 1024 * 16 * 4,
    "list": 8 * NB * 1024 * 4,
    "lw": 8 * NB * 1024 * 4,
    "sync": 16448 * 4,
    "st": 8 * NB * 4,
}
LOC_OFF = {}
_t = 0
for _k, _v in _LSIZES.items():
    LOC_OFF[_k] = _t
    _t += (_v + 4095) // 4096 * 4096
LOC_BYTES = _t

# LDS layout (bytes)
L_HDR = 0  # 64 ints
L_PEER = 64  # 8 int64 peer heap bases (inside the L_HDR block)
L_SCAN = 256  # 256 ints (list scan) / GEMM2 epilogue: row weights at +512
L_SW1 = 1280  # 24 x 32 fp32 w1 block scales of the expert
L_SW2 = 4352  # 32 x 12 fp32 w2 block scales
L_SW2R = 5888  # 32 x 12 fp32 w2s[i-1] / w2s[i] (1 at i % 12 == 0)
L_WAM = (
    7424  # 4 x 128 fp32 GEMM1 per-wave row max / GEMM2 128 int64 combine slot addresses
)
L_SXS = 9472  # 128 x 33 fp32 x scales (GEMM1) / 128 x 17 act scale ratios (GEMM2)
SXS_LD = 33
SAS_LD = 17
# 2 x 128 x 144 B staged x / act k-slices; GEMM2 epilogue 64 x 528 B bf16 tile
L_STG = 26368
STG_LD = 144
STG_SZ = 128 * 144
OROW = 528
L_PLAN = (
    L_STG + 2 * STG_SZ
)  # 8x16 count matrix (+0), R[16] (+512), tiles[16] (+576), tile prefix[17] (+640),
#                               claimed unit (+720)
LDS_BYTES = L_PLAN + 768

SYS = "one-as"
# buffer intrinsic aux bit 4: sc1 (device-scope load on gfx942: coherent across XCDs)
SC1 = 16
# buffer intrinsic aux bit 31: volatile (gfx942: sc0 sc1 and a wait after the load; an
# unused one is still dropped)
VOL = -2147483648
D1 = 2  # GEMM1 register ring depth (k-blocks of 128)
D2 = 2  # GEMM2 register ring depth (k-steps of 64), divides 6
AGT = fx.rocdl.SyncScope.Agent


@fx.struct
class Smem:
    pool: fx.Array[fx.Int8, LDS_BYTES, 16]


def gp(addr, dt=fx.Int32, al=4):
    return fx.inttoptr(
        fx.PointerType.get(dt.ir_type, fx.AddressSpace.Global, al), fx.Int64(addr)
    )


def sp(addr, dt=fx.Int32, al=4):
    return fx.inttoptr(
        fx.PointerType.get(dt.ir_type, fx.AddressSpace.Shared, al), fx.Int32(addr)
    )


def gld(addr, dt=fx.Int32, n=None, al=None):
    w = dt.width // 8 * (n or 1)
    return fx.generic_load(gp(addr, dt, al or min(w, 16)), count=n)


def gst(addr, v, dt=fx.Int32, n=None, al=None):
    w = dt.width // 8 * (n or 1)
    fx.generic_store(gp(addr, dt, al or min(w, 16)), v)


def sld(addr, dt=fx.Int32, n=None, al=None):
    w = dt.width // 8 * (n or 1)
    return fx.generic_load(sp(addr, dt, al or min(w, 16)), count=n)


def sst(addr, v, dt=fx.Int32, n=None, al=None):
    w = dt.width // 8 * (n or 1)
    fx.generic_store(sp(addr, dt, al or min(w, 16)), v)


def peer(L, i):
    return sld(L + L_PEER + fx.Int32(i) * 8, fx.Int64, None, 8)


def mkrs(addr, nrec=0x7FFFFFFF):
    """Raw buffer resource over a wave-uniform base address (made scalar with
    readfirstlane). nrec may be a runtime (wave-uniform) value: 0 turns every load into
    an out-of-range no-op returning 0."""
    v = fx.Uint64(fx.Int64(addr))
    lo = rfl(fx.Uint32(v), fx.Uint32)
    hi = rfl(fx.Uint32(v >> 32), fx.Uint32)
    u = (fx.Uint64(hi) << 32) | fx.Uint64(lo)
    base = fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Global, 1), fx.Int64(u))
    # Built by hand, not with the stable fx.rocdl.make_buffer_ptr: that one fixes word 3
    # to 0x27000, this uses 0x20000 (DATA_FORMAT 32), which a buffer-load soffset of
    # 0x20000 shares as one SGPR; 0x27000 costs an s_mov and up to two SGPR spills
    # (gfx942 compile-only, every AOT configuration). The BufferDesc address space of
    # the descriptor pointer is only reachable through fx.rocdl.enum, which is not in
    # fx.rocdl.__all__.
    desc = fx.make_ptr(
        fx.PointerType.get(T.i8, rocdl.enum.TargetAddressSpace.BufferDesc, 1),
        [
            base,
            fx.Int16(0).ir_value(),
            fx.Int64(nrec).ir_value(),
            fx.Int32(0x00020000).ir_value(),
        ],
    )
    return rocdl.get_buffer_rsrc(desc)


def bld(rs, voff, n=4, aux=0, soff=0):
    """n dwords at byte voff + soff of the buffer resource rs, with the buffer-intrinsic
    aux bits aux (SC1, VOL, nt).

    The raw ROCDL raw_ptr_buffer_load (not in fx.rocdl.__all__): the stable
    fx.rocdl.BufferCopy atoms copy a layout view of a make_buffer_tensor, whose
    descriptor is make_buffer_ptr's (see mkrs), and these loads are a wave-uniform base
    plus a per-thread voffset, with no layout form.
    """
    ty = T.i32 if n == 1 else T.vec(n, T.i32)
    r = rocdl.raw_ptr_buffer_load(
        ty, rs, fx.Int32(voff).ir_value(), fx.Int32(soff).ir_value(), aux
    )
    return fx.Int32(r) if n == 1 else Vec(r)


# Cross-rank flags (ld_sys / st_sys / ld64_sys / st64_sys, monotonic one-as) carry no
# release / acquire fence. Invariant that makes them sufficient: every cross-rank
# address is in mori's symmetric heap, which mori allocates uncached
# (hipDeviceMallocUncached: its default static heap; the host checks the heap's
# allocation flags), so P2P stores and loads bypass L2 on both ranks. A writer issues
# its payload stores, waits for their completion (rel_xcd: s_waitcnt vmcnt(0)) and then
# stores the flag; the reader spins on the flag, drops its CU's L1 (acq_xcd) and its
# payload loads then read memory, not a stale L2 line. On a cached heap a system-scope
# release / acquire (L2 writeback / invalidate) would be needed around every flag.
def ld_sys(addr):
    return fx.generic_load(
        gp(addr),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=SYS,
    )


def ld_agt(addr):
    return fx.generic_load(
        gp(addr),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=AGT,
    )


def st_sys(addr, v):
    fx.generic_store(
        gp(addr), fx.Int32(v), memory_order=fx.AtomicOrdering.Monotonic, syncscope=SYS
    )


def st_agt(addr, v):
    fx.generic_store(
        gp(addr), fx.Int32(v), memory_order=fx.AtomicOrdering.Monotonic, syncscope=AGT
    )


def cbar():
    """Compiler-only memory barrier: no memory operation moves across it (a singlethread
    fence, no instruction)."""
    fx.memory_fence(ordering=fx.AtomicOrdering.SeqCst, syncscope="singlethread")


# Raw ROCDL operations with no stable wrapper in aiter's pinned FlyDSL 0.6.0:
# fx.rocdl.__all__ exports none of sched_barrier, s_sleep or readfirstlane (its stable
# sched_mfma / sched_vmem / sched_dsrd / sched_dswr are sched_group_barrier, which
# orders one instruction class, not every instruction). Each is used only through the
# helper below.
def sched_fence():
    """Scheduling fence: the compiler moves no instruction across this point
    (sched_barrier, mask 0)."""
    rocdl.sched_barrier(0)


def backoff():
    """One s_sleep 1 (about 64 clocks) between the polls of a spin-wait."""
    rocdl.s_sleep(1)


def rfl(v, dt=fx.Int32):
    """v of lane 0 for the whole wave, in an SGPR (readfirstlane); dt is the DSL type of
    the result."""
    return dt(rocdl.readfirstlane(T.i32, dt(v)))


def sink(vals):
    """Keep pre-touch loads alive: xor them and feed the result to an empty asm
    statement.

    qsa's hold: a register use with side effects, so the loads are waited for here and
    never dropped (an unused buffer load is dropped even when volatile). FlyDSL 0.6.0
    has no stable operation that keeps an unused value.
    """
    x = vals[0]
    for v in vals[1:]:
        x = x ^ v
    hold(fx.Int32(x).bitcast(fx.Float32))


def rel_xcd():
    """HIP xcd_release: every store of this wave has completed (L2 of this XCD / remote
    memory).

    s_waitcnt vmcnt(0) between compiler barriers. Not an agent / system release fence:
    on gfx942 those add a buffer_wbl2 (L2 write-back) that the uncached heap does not
    need (see the cross-rank flag invariant above).
    """
    cbar()
    rocdl.s_waitcnt(vmcnt=0)
    cbar()


def acq_xcd():
    """HIP xcd_acquire: drop this CU's L1 so loads see the XCD's L2 (writers on the same
    XCD).

    invalidate_l1 (buffer_inv sc0, s_waitcnt vmcnt(0)) between compiler barriers. Not an
    agent acquire fence: on gfx942 that is buffer_inv sc1, which also drops the XCD's L2
    (the weights the pre-touch pulled in).
    """
    cbar()
    invalidate_l1()
    cbar()


def ld64_sys(addr):
    return fx.generic_load(
        gp(addr, fx.Int64, 8),
        volatile=True,
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=SYS,
    )


def st64_sys(addr, v):
    fx.generic_store(
        gp(addr, fx.Int64, 8),
        fx.Int64(v),
        memory_order=fx.AtomicOrdering.Monotonic,
        syncscope=SYS,
    )


def tag64(hi, tgt):
    """64-bit word {lo: epoch tag, hi: payload}, stored with one atomic 8-byte store."""
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(tgt) & fx.Int64(0xFFFFFFFF))


def add_agt(addr, v):
    return fx.atomic_add(gp(addr), fx.Int32(v), syncscope=AGT)


@flyc.jit
def spin_sys(addr, tgt):
    cur = ld_sys(addr)
    while (cur - tgt) < fx.Int32(0):
        backoff()
        cur = ld_sys(addr)


@flyc.jit
def spin_agt(addr, tgt):
    cur = ld_agt(addr)
    while (cur - tgt) < fx.Int32(0):
        backoff()
        cur = ld_agt(addr)


def f32(v):
    return fx.Float32(v)


def bf_lo(w):
    return (fx.Int32(w) << fx.Int32(16)).bitcast(fx.Float32)


def bf_hi(w):
    return (fx.Int32(w) & fx.Int32(-65536)).bitcast(fx.Float32)


def f2bf_bits(f):
    u = f.bitcast(fx.Int32)
    u = u + fx.Int32(0x7FFF) + (u.shrui(fx.Int32(16)) & fx.Int32(1))
    return u.shrui(fx.Int32(16))


def pack_bf2(lo, hi):
    return f2bf_bits(lo) | (f2bf_bits(hi) << fx.Int32(16))


def c240(v):
    return v.maximumf(f32(-240.0)).minimumf(f32(240.0))


def pack4_fp8(a, b, c, d):
    """fp8 e4m3fnuz bytes of a, b, c, d (each clamped to +-240), packed low to high in
    one int32."""
    v = Vec.from_elements([c240(a), c240(b), c240(c), c240(d)], fx.Float32)
    return v.to(fx.Float8E4M3FNUZ).bitcast(fx.Int32)[0]


def silu(g):
    """g * sigmoid(g) with the native v_exp_f32 / v_rcp_f32 (HIP __expf-like; the act is
    fp8 afterwards)."""
    return g * sigmoid_f32(g)


def pick(c, f, d):
    """python-static choice outside the kernel's AST rewrite: f() if c else d."""
    return f() if c else d


def aperm(f):
    k = f & fx.Int32(63)
    return (
        (f & fx.Int32(-64))
        | (((k & fx.Int32(31)) >> fx.Int32(3)) << fx.Int32(4))
        | ((k >> fx.Int32(5)) << fx.Int32(3))
        | (k & fx.Int32(7))
    )


def rint_i8(v):
    """round-half-even(v) & 0xff for |v| <= 127 (magic-number add, as rintf)."""
    return ((v + f32(12582912.0)).bitcast(fx.Int32)) & fx.Int32(255)


def i8_to_f(w, i):
    """signed byte i of word w -> fp32 (exact)."""
    sb = (fx.Int32(w) << fx.Int32(24 - 8 * i)) >> fx.Int32(24)
    return (sb + fx.Int32(0x4B400000)).bitcast(fx.Float32) - f32(12582912.0)


def g2_rescale(acc, NG, cp, L, nblk, n6, l16, NKB2):
    """Running rescale of the unscaled GEMM2 accumulators before 32-k chunk c = 12 n6 +
    cp: at a w2 block boundary (c % 4 == 0) by w2s[blk-1]/w2s[blk], at an act-scale
    boundary (c % 3 == 0) by acts[i-1]/acts[i] of the row.
    """
    b4 = cp % 4 == 0
    b3 = cp % 3 == 0
    if not (b4 or b3):
        return acc
    wr = (
        sld(L + L_SW2R + (nblk * NKB2 + n6 * 3 + cp // 4) * 4, fx.Float32)
        if b4
        else None
    )
    out = list(acc)
    for g in range(NG):
        if b3:
            rg = sld(
                L + L_SXS + ((g * 16 + l16) * SAS_LD + n6 * 4 + cp // 3) * 4, fx.Float32
            )
            if b4:
                rg = rg * wr
        else:
            rg = wr
        for t in range(4):
            out[t * NG + g] = out[t * NG + g] * rg
    return out


def mfma(a64, b64, acc):
    """acc + a * b on one 16x16x32 fp8 (e4m3fnuz) MFMA tile: a64 / b64 are this lane's 8
    fp8 bytes of A / B as an int64, acc its 4 fp32 accumulators."""
    atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))
    fa = fx.make_rmem_tensor(8, fx.Float8E4M3FNUZ)
    fb = fx.make_rmem_tensor(8, fx.Float8E4M3FNUZ)
    fc = fx.make_rmem_tensor(4, fx.Float32)
    for frag, v in ((fa, a64), (fb, b64)):
        fx.memref_store_vec(
            Vec.from_elements([fx.Int64(v)], fx.Int64).bitcast(fx.Float8E4M3FNUZ), frag
        )
    fx.memref_store_vec(Vec(acc), fc)
    fx.gemm(atom, fc, fa, fb, fc)
    return Vec(fx.memref_load_vec(fc))


def zero4():
    return Vec.filled(4, 0.0, fx.Float32)


NBLK = 8 * NB
# per-rank pool counters in the local "sync" scratch (int32 words); each call uses
# parity par = ep & 1 and zeroes the other parity (used by the previous call, next used
# by the following call; launches on a stream never overlap) every counter has its own
# 128-byte line (stride 32 ints): counters of different tiles / experts are polled and
# atomically updated from different XCDs, a shared line serializes them
S_RDY = 0  # [2][128] (stride 32) GEMM1 slices done per row tile
S_DONE = 8192  # [2][128] (stride 32) GEMM2 slices done per row tile
S_TK = 16384  # [2] (stride 32) dynamic ticket heads
MAXTILE = 128

_BUILT = {}
PRETOUCH_W1 = {
    (2048, 768): 1,
    (4096, 1536): 1,
}  # idle-CTA w1 pre-touch before the count wait, per geometry
# rank-uniform static path when S <= 128 (every expert <= 128 rows): per-expert CTA
# groups, baseline code / data flow
STATIC = {(2048, 768): True, (4096, 1536): True}


# Qwen3 MoE family at EP8 (128 experts, top-8, 16 local experts): exactly two (hidden,
# inter) geometries
SUPPORTED = {
    (
        2048,
        768,
    ): "Qwen3-30B-A3B family (30B-A3B, 2507, Coder-30B-A3B, VL-30B-A3B, Omni-30B)",
    (4096, 1536): "Qwen3-235B-A22B family (235B-A22B, 2507, VL-235B-A22B)",
}


# max |act| of a (row, slice) below this counts as zero (act scale >= 1e-12)
ACT_MIN = 2.4e-10


def slot_ok(ids, K, E):
    """valid top-k slots of a token: id in [0, E) and not a repeat of an earlier slot's
    id (a repeated expert is computed once, for its first slot); a python-time helper
    over K traced ids"""
    oks = []
    for k in range(K):
        ok = (ids[k] >= fx.Int32(0)) & (ids[k] < fx.Int32(E))
        for j in range(k):
            ok = ok & (ids[j] != ids[k])
        oks.append(ok)
    return oks


def check_geometry(H, INTER):
    if (H, INTER) not in SUPPORTED:
        raise NotImplementedError(
            f"mega_moe_gfx942_fp8: unsupported MoE geometry hidden={H} inter={INTER} "
            f"(supported: {sorted(SUPPORTED)})"
        )


def build(H, INTER):
    """One-launch kernel for the geometry (hidden H, intermediate INTER); cached per
    geometry."""
    key = (H, INTER)
    if key in _BUILT:
        return _BUILT[key]
    check_geometry(H, INTER)
    K1 = H // 128  # GEMM1 k-blocks
    NC1 = (
        INTER // 96
    )  # GEMM1 slices per row tile (96 gate + 96 up features) = act scales per row
    NC2 = H // 256  # GEMM2 slices per row tile (256 output features)
    NKB2 = INTER // 128  # GEMM2 k-blocks of 128 (w2 block scales per output block)
    NN6 = INTER // 384  # GEMM2 groups of 6 k-steps of 64
    NSW1 = 2 * NKB2 * K1  # w1 block scales per expert
    NSW2 = K1 * NKB2  # w2 block scales per expert
    W1C = K1 * 24576  # shuffled w1 bytes per (expert, GEMM1 slice)
    W2C = (INTER // 64) * 16384  # shuffled w2 bytes per (expert, GEMM2 slice)
    HT = H // 16  # threads per token row (16 features each)
    NS = NC1
    NI = (
        NB - 2 * NC1
    )  # CTAs per XCD without a GEMM1 unit under uniform routing (pre-touch)
    PT1 = PRETOUCH_W1[(H, INTER)]
    ST = STATIC[(H, INTER)]
    # pool weight loads: no nt when the pool only serves skewed calls (tiles re-read
    # slices)
    PWA = 0 if ST else 2
    assert (
        NC1 == NC2
    )  # chain mode pairs GEMM1 unit u with GEMM2 unit U1 + u (same expert, slice, tile)

    @flyc.kernel(name=f"mega_moe_fly_{H}_{INTER}", known_block_size=[256, 1, 1])
    def mega_moe_fly(
        a_x: fx.Int64,
        a_ids: fx.Int64,
        a_tw: fx.Int64,
        a_out: fx.Int64,
        a_w1: fx.Int64,
        a_w1s: fx.Int64,
        a_w2: fx.Int64,
        a_w2s: fx.Int64,
        M: fx.Int32,
        rank: fx.Int32,
        a_peers: fx.Int64,
        a_loc: fx.Int64,
        a_ts: fx.Int64,
    ):
        tid = fx.thread_idx.x
        b = fx.block_idx.x
        lane = tid & fx.Int32(63)
        wave = tid >> fx.Int32(6)
        l16 = lane & fx.Int32(15)
        q4 = lane >> fx.Int32(4)
        lds = fx.SharedAllocator().allocate(Smem).peek()
        L = fx.Int32(fx.ptrtoint(lds.pool.ptr))

        my = gld(a_peers + fx.Int64(rank) * 8, fx.Int64)
        a_st = a_loc + LOC_OFF["st"]
        a_sync = a_loc + LOC_OFF["sync"]
        a_list = a_loc + LOC_OFF["list"]
        a_lw = a_loc + LOC_OFF["lw"]
        a_act = a_loc + LOC_OFF["act"]
        a_acts = a_loc + LOC_OFF["acts"]

        if tid == fx.Int32(0):
            sst(L + L_HDR, gld(a_st + fx.Int64(b) * 4))
        if tid < fx.Int32(8):
            sst(
                L + L_PEER + tid * 8,
                gld(a_peers + fx.Int64(tid) * 8, fx.Int64),
                fx.Int64,
                None,
                8,
            )
        fx.barrier()
        ep = sld(L + L_HDR)
        tgt = ep + fx.Int32(1)
        par = ep & fx.Int32(1)
        opar = fx.Int32(1) - par
        fx.barrier()

        if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
            gst(a_ts + fx.Int64(b * TSN + 0) * 8, memrealtime(), fx.Int64)
        # ---------------------------------------------------------------- zero the
        # other parity's pool counters
        if b == fx.Int32(0):
            gst(
                a_sync
                + fx.Int64(
                    (tid >> fx.Int32(7)) * S_DONE
                    + (opar * 128 + (tid & fx.Int32(127))) * 32
                )
                * 4,
                fx.Int32(0),
            )
            if tid == fx.Int32(0):
                gst(a_sync + fx.Int64(S_TK + opar * 32) * 4, fx.Int32(0))
        # ---------------------------------------------------------------- per-expert
        # row counts of this rank -> every rank
        if b == fx.Int32(BH):
            if tid < fx.Int32(128):
                sst(L + L_SCAN + tid * 4, fx.Int32(0))
            fx.barrier()
            for u_h in range_constexpr(4):
                i_h = tid + 256 * u_h
                if i_h < M * fx.Int32(8):
                    id_h = gld(a_ids + fx.Int64(i_h) * 4)
                    t_h = i_h // fx.Int32(8)
                    k_h = i_h - t_h * fx.Int32(8)
                    nd_h = fx.Int32(0) == fx.Int32(
                        0
                    )  # not a repeat of an earlier slot's expert
                    for j_h in range_constexpr(8 - 1):
                        idj_h = gld(a_ids + fx.Int64(t_h * 8 + j_h) * 4)
                        nd_h = nd_h & ((fx.Int32(j_h) >= k_h) | (idj_h != id_h))
                    if (id_h >= fx.Int32(0)) & (id_h < fx.Int32(128)) & nd_h:
                        fx.atomic_add(
                            sp(L + L_SCAN + id_h * 4),
                            fx.Int32(1),
                            syncscope=fx.rocdl.SyncScope.Workgroup,
                        )
            fx.barrier()
            # each count word also carries this source's max count over the
            # destination's 16 experts (<< 16): S = sum over sources of those maxima
            # bounds every expert's rows and is the same in every word of a rank
            c_h = sld(L + L_SCAN + (tid & fx.Int32(127)) * 4)
            mx_h = c_h
            for o_h in range_constexpr(4):
                ot_h = mx_h.shuffle_xor(fx.Int32(1 << o_h), fx.Int32(64))
                mx_h = (ot_h > mx_h).select(ot_h, mx_h)
            if tid < fx.Int32(128):
                pd_h = peer(L, tid >> fx.Int32(4))
                st64_sys(
                    pd_h
                    + HEAP_OFF["cntw"]
                    + fx.Int64((par * 8 + rank) * 16 + (tid & fx.Int32(15))) * 8,
                    tag64(c_h | (mx_h << fx.Int32(16)), tgt),
                )
            if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
                gst(a_ts + fx.Int64(b * TSN + 11) * 8, memrealtime(), fx.Int64)
            fx.barrier()

        # ---------------------------------------------------------------- front
        if b < M:
            iv0_f = gld(a_ids + fx.Int64(b * 8) * 4, fx.Int32, 4)
            iv1_f = gld(a_ids + fx.Int64(b * 8 + 4) * 4, fx.Int32, 4)
            tw0_f = gld(a_tw + fx.Int64(b * 8) * 4, fx.Int32, 4)
            tw1_f = gld(a_tw + fx.Int64(b * 8 + 4) * 4, fx.Int32, 4)
            ids = [iv0_f[i] for i in range(4)] + [iv1_f[i] for i in range(4)]
            tws_f = [tw0_f[i] for i in range(4)] + [tw1_f[i] for i in range(4)]
            hon = tid < fx.Int32(HT)
            tx = hon.select(tid, fx.Int32(0))
            xa = a_x + (fx.Int64(b) * H + fx.Int64(tx) * 16) * 2
            r0 = gld(xa, fx.Int32, 4)
            r1 = gld(xa + 16, fx.Int32, 4)
            tva_p = lane < b
            tvb_p = (lane + fx.Int32(64)) < b
            taa_p = a_ids + fx.Int64(tva_p.select(lane, fx.Int32(0)) * 8) * 4
            tab_p = (
                a_ids + fx.Int64(tvb_p.select(lane + fx.Int32(64), fx.Int32(0)) * 8) * 4
            )
            qa0 = gld(taa_p, fx.Int32, 4)
            qa1 = gld(taa_p + 16, fx.Int32, 4)
            qb0 = gld(tab_p, fx.Int32, 4)
            qb1 = gld(tab_p + 16, fx.Int32, 4)
            oks = slot_ok(ids, 8, 128)
            mask = fx.Int32(0)
            for k in range_constexpr(8):
                mask = mask | oks[k].select(
                    fx.Int32(1) << (ids[k] >> fx.Int32(4)), fx.Int32(0)
                )
            ws = [r0[i] for i in range(4)] + [r1[i] for i in range(4)]
            f = []
            for i in range_constexpr(8):
                f.append(bf_lo(ws[i]))
                f.append(bf_hi(ws[i]))
            am = f32(0.0)
            for i in range_constexpr(16):
                am = am.maximumf(f[i].maximumf(f32(0.0) - f[i]))
            am = am.maximumf(am.shuffle_xor(fx.Int32(1), fx.Int32(64)))
            am = am.maximumf(am.shuffle_xor(fx.Int32(2), fx.Int32(64)))
            am = am.maximumf(am.shuffle_xor(fx.Int32(4), fx.Int32(64)))
            scale = am.maximumf(f32(1e-10)) / f32(240.0)
            inv = f32(1.0) / scale
            qv = Vec.from_elements(
                [
                    pack4_fp8(
                        f[4 * i] * inv,
                        f[4 * i + 1] * inv,
                        f[4 * i + 2] * inv,
                        f[4 * i + 3] * inv,
                    )
                    for i in range(4)
                ],
                dtype=fx.Int32,
            )
            ida_p = [qa0[i] for i in range(4)] + [qa1[i] for i in range(4)]
            idb_p = [qb0[i] for i in range(4)] + [qb1[i] for i in range(4)]
            pk_p = [fx.Int32(0), fx.Int32(0)]
            for k in range_constexpr(8):
                ha_p = ida_p[0] == ids[k]
                hb_p = idb_p[0] == ids[k]
                for jj in range_constexpr(1, 8):
                    ha_p = ha_p | (ida_p[jj] == ids[k])
                    hb_p = hb_p | (idb_p[jj] == ids[k])
                ha_p = ha_p & tva_p & oks[k]
                hb_p = hb_p & tvb_p & oks[k]
                sh_p = fx.Int32(1 << (8 * (k % 4)))
                pk_p[k // 4] = (
                    pk_p[k // 4]
                    + ha_p.select(sh_p, fx.Int32(0))
                    + hb_p.select(sh_p, fx.Int32(0))
                )
            for o in range_constexpr(6):
                pk_p[0] = pk_p[0] + pk_p[0].shuffle_xor(fx.Int32(1 << o), fx.Int32(64))
                pk_p[1] = pk_p[1] + pk_p[1].shuffle_xor(fx.Int32(1 << o), fx.Int32(64))
            okt = fx.Int32(0) != fx.Int32(0)
            idt = fx.Int32(0)
            post = fx.Int32(0)
            wk_f = fx.Int32(0)
            for k in range_constexpr(8):
                pk_k = (pk_p[k // 4] >> fx.Int32(8 * (k % 4))) & fx.Int32(255)
                okt = (tid == fx.Int32(k)).select(oks[k], okt)
                idt = (tid == fx.Int32(k)).select(ids[k], idt)
                post = (tid == fx.Int32(k)).select(pk_k, post)
                wk_f = (tid == fx.Int32(k)).select(tws_f[k], wk_f)
            sink([wk_f])
            segi = ((par * 16 + (idt & fx.Int32(15))) * 8 + rank) * MAXT + post
            pde = peer(L, okt.select(idt >> fx.Int32(4), fx.Int32(0)))
            if okt:
                gst(pde + HEAP_OFF["ewt"] + fx.Int64(segi) * 4, wk_f)
            slot = (par * 8 + rank) * MAXT + b
            for d in range_constexpr(8):
                dd = (fx.Int32(d) + rank + b) & fx.Int32(7)
                if (((mask >> dd) & fx.Int32(1)) != fx.Int32(0)) & hon:
                    pdx = peer(L, dd)
                    gst(
                        pdx
                        + HEAP_OFF["recv_x"]
                        + fx.Int64(slot) * H
                        + fx.Int64(tid) * 16,
                        qv,
                        fx.Int32,
                        4,
                    )
                    if (tid & fx.Int32(7)) == fx.Int32(0):
                        gst(
                            pdx
                            + HEAP_OFF["recv_s"]
                            + (fx.Int64(slot) * 32 + fx.Int64(tid >> fx.Int32(3))) * 4,
                            scale,
                            fx.Float32,
                        )
            if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
                gst(a_ts + fx.Int64(b * TSN + 8) * 8, memrealtime(), fx.Int64)
            rel_xcd()
            fx.barrier()
            if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
                gst(a_ts + fx.Int64(b * TSN + 9) * 8, memrealtime(), fx.Int64)
            if okt:
                st64_sys(
                    pde + HEAP_OFF["ent"] + fx.Int64(segi) * 8,
                    tag64((b << fx.Int32(3)) | tid, tgt),
                )

        if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
            gst(a_ts + fx.Int64(b * TSN + 1) * 8, memrealtime(), fx.Int64)

        # ---------------------------------------------------------------- expert block
        # scales -> LDS (cached per expert: LDS words L_HDR + 20 / + 24 name the expert
        # whose w1 / w2 scales are staged)
        def ld_sw1(e):
            for i_s in range_constexpr((NSW1 + 255) // 256):
                ii_s = tid + 256 * i_s
                if ii_s < fx.Int32(NSW1):
                    sst(
                        L + L_SW1 + ii_s * 4, gld(a_w1s + fx.Int64(e * NSW1 + ii_s) * 4)
                    )

        def ld_sw2(e):
            for i_s in range_constexpr((NSW2 + 255) // 256):
                ii_s = tid + 256 * i_s
                if ii_s < fx.Int32(NSW2):
                    m12_s = ii_s - (ii_s // fx.Int32(NKB2)) * fx.Int32(NKB2)
                    cw_s = gld(a_w2s + fx.Int64(e * NSW2 + ii_s) * 4, fx.Float32)
                    pw_s = gld(
                        a_w2s
                        + fx.Int64(
                            e * NSW2
                            + (m12_s == fx.Int32(0)).select(ii_s, ii_s - fx.Int32(1))
                        )
                        * 4,
                        fx.Float32,
                    )
                    sst(L + L_SW2 + ii_s * 4, cw_s, fx.Float32)
                    sst(
                        L + L_SW2R + ii_s * 4,
                        (m12_s == fx.Int32(0)).select(f32(1.0), pw_s / cw_s),
                        fx.Float32,
                    )

        # speculation while the counts are in flight: under uniform routing (one tile
        # per expert) this CTA's first unit is GEMM1 unit 2 NC1 x + j -> stage that
        # expert's scales and pull the slab's first two w1 k-blocks into L2 (HIP order:
        # scales + w1 ring before the count wait); a wrong guess only costs the loads
        jg = b >> fx.Int32(3)
        ug = (b & fx.Int32(7)) * fx.Int32(2 * NC1) + jg
        eg = (jg < fx.Int32(2 * NC1)).select(ug // fx.Int32(NC1), fx.Int32(-1))

        def l2_touch_w1():
            rpg = mkrs(a_w1 + fx.Int64(ug) * W1C)
            sink(
                [
                    bld(rpg, tid * 128, 1, 0),
                    bld(
                        rpg,
                        (tid < fx.Int32(128)).select(tid + fx.Int32(256), tid) * 128,
                        1,
                        0,
                    ),
                ]
            )

        def st_prefetch_w1():
            okp = eg >= fx.Int32(0)
            rsp = mkrs(
                a_w1 + fx.Int64(okp.select(ug, fx.Int32(0))) * W1C,
                okp.select(fx.Int32(0x7FFFFFFF), fx.Int32(0)),
            )
            vsp = (wave * 6 * 64 + lane) * 16
            return [
                bld(rsp, vsp, 4, 2, d_ * 24576 + i * 1024)
                for d_ in range(2)
                for i in range(6)
            ]

        if eg >= fx.Int32(0):
            ld_sw1(eg)
            ld_sw2(eg)
            pick(not ST, lambda: l2_touch_w1(), None)
        if tid == fx.Int32(0):
            sst(L + L_HDR + 20, eg)
            sst(L + L_HDR + 24, eg)
        # static path: the guessed slice's first two w1 k-blocks go to registers before
        # the count wait (baseline order); out-of-range no-op loads on CTAs without a
        # guess. Consumed only by the static path.
        pw1_s = pick(ST, lambda: st_prefetch_w1(), None)
        # CTAs idle under the uniform guess (j >= 2 NC1) pull the XCD's guessed slabs
        # (experts 2x, 2x + 1) into L2 / MALL while the dispatch is in flight (HIP
        # pre-touch, before any wait): w1 k-blocks [2, 2 + KP) at M >= 64, w2 k-steps
        # [1, 1 + INTER / 192) at M <= 32; volatile dword loads, one per 128 B line,
        # results unused
        if jg >= fx.Int32(2 * NC1):
            h_t = jg - fx.Int32(2 * NC1)
            sl0_t = (b & fx.Int32(7)) * fx.Int32(2 * NC1)
            kp_t = (M >= fx.Int32(128)).select(
                fx.Int32(PT1 * (3 * K1 // 8)),
                (M >= fx.Int32(64)).select(fx.Int32(PT1 * (K1 // 4)), fx.Int32(0)),
            )
            nu_t = kp_t * fx.Int32(2 * NC1 * 3)
            for u0_t in range(h_t * fx.Int32(4) + wave, nu_t, fx.Int32(NI * 4 * 32)):
                snk1 = []
                for i_t in range_constexpr(32):
                    u_t = u0_t + fx.Int32(NI * 4 * i_t)
                    uu_t = (u_t < nu_t).select(u_t, u0_t)
                    q_t = uu_t // fx.Int32(2 * NC1 * 3)
                    r_t = uu_t - q_t * fx.Int32(2 * NC1 * 3)
                    st_t = r_t // fx.Int32(3)
                    th_t = r_t - st_t * fx.Int32(3)
                    rpt = mkrs(a_w1 + fx.Int64(sl0_t + st_t) * W1C)
                    snk1.append(
                        bld(
                            rpt,
                            lane * 128,
                            1,
                            0,
                            (q_t + fx.Int32(2)) * 24576 + th_t * 8192,
                        )
                    )
                sink(snk1)
            nu2_t = (M <= fx.Int32(32)).select(
                fx.Int32((INTER // 192) * 2 * NC1 * 2), fx.Int32(0)
            )
            for v0_t in range(h_t * fx.Int32(4) + wave, nu2_t, fx.Int32(NI * 4 * 32)):
                snk2 = []
                for i_t in range_constexpr(32):
                    v_t = v0_t + fx.Int32(NI * 4 * i_t)
                    vv_t = (v_t < nu2_t).select(v_t, v0_t)
                    q2_t = vv_t // fx.Int32(2 * NC1 * 2)
                    r2_t = vv_t - q2_t * fx.Int32(2 * NC1 * 2)
                    rpt2 = mkrs(a_w2 + fx.Int64(sl0_t + (r2_t >> fx.Int32(1))) * W2C)
                    snk2.append(
                        bld(
                            rpt2,
                            lane * 128,
                            1,
                            0,
                            (q2_t + fx.Int32(1)) * 16384 + (r2_t & fx.Int32(1)) * 8192,
                        )
                    )
                sink(snk2)

        # ---------------------------------------------------------------- work plan
        # from the 8 x 16 count matrix (identical on every CTA, derived from the counts
        # only): row tiles of 128 per expert, tile ti of expert e at [TP[e], TP[e+1]);
        # units = GEMM1 (e, slice, tile) for all tiles, then GEMM2 (e, slice, tile) Fast
        # front (baseline wait): first only the 8 count words of one expert (the uniform
        # guess eg, or the XCD's first expert on an idle CTA). Their maxima give S >=
        # every expert's rows; S <= 128 (rank-uniform) means one tile per expert, so the
        # plan is the identity (tp[i] = i) and only the own expert's counts are needed.
        ew = (eg >= fx.Int32(0)).select(eg, (b & fx.Int32(7)) * fx.Int32(2))
        if tid < fx.Int32(8):
            ca_f = my + HEAP_OFF["cntw"] + fx.Int64((par * 8 + tid) * 16 + ew) * 8
            cv_f = ld64_sys(ca_f)
            while (fx.Int32(cv_f) - tgt) < fx.Int32(0):
                backoff()
                cv_f = ld64_sys(ca_f)
            w_f = fx.Int32(cv_f >> fx.Int64(32))
            sst(L + L_PLAN + (ew * 8 + tid) * 4, w_f & fx.Int32(0xFFFF))
            sst(L + L_SCAN + tid * 4, w_f >> fx.Int32(16))
        if tid < fx.Int32(17):
            sst(L + L_PLAN + 640 + tid * 4, tid)
        fx.barrier()
        sk_f = sld(L + L_SCAN)
        for r in range_constexpr(1, 8):
            sk_f = sk_f + sld(L + L_SCAN + r * 4)
        lst = a_list + fx.Int64(b * 1024) * 4
        lwb = a_lw + fx.Int64(b * 1024) * 4

        # ---------------------------------------------------------------- static path
        # (S <= 128, rank-uniform) Every expert has <= 128 rows: CTA j < 2 NC1 of XCD x
        # runs expert 2x + j // NC1, GEMM1 slice / GEMM2 slice j % NC1 (baseline mapping
        # and code: one list build, GEMM1 with the pre-wait w1 registers, XCD-local
        # join, GEMM2, last CTA publishes the flags). Join / done counters: the pool's
        # parity counters of tile e.
        c8 = tid & fx.Int32(7)
        rq8 = tid >> fx.Int32(3)
        c4 = tid & fx.Int32(3)
        rq4 = tid >> fx.Int32(2)
        lba = l16 * STG_LD + q4 * 16
        ent_b = my + HEAP_OFF["ent"]
        ewt_b = my + HEAP_OFF["ewt"]
        rx_base = my + HEAP_OFF["recv_x"] + fx.Int64(par * 8 * MAXT) * H
        rs_base = my + HEAP_OFF["recv_s"] + fx.Int64(par * 8 * MAXT * 32) * 4

        def s_list_rows(e, i_l, cn=None, lofs=None):
            """row i_l of expert e (segments in source order): wait for its tagged
            entry, -> own list / weights."""
            if cn is None:
                cn = [sld(L + L_SCAN + (r * 16 + e) * 4) for r in range(8)]
            offs = [fx.Int32(0)]
            for r in range_constexpr(8):
                offs.append(offs[r] + cn[r])
            s_l = fx.Int32(0)
            for r in range_constexpr(1, 8):
                s_l = s_l + (i_l >= offs[r]).select(fx.Int32(1), fx.Int32(0))
            ofs_l = fx.Int32(0)
            for r in range_constexpr(1, 8):
                ofs_l = (s_l == fx.Int32(r)).select(offs[r], ofs_l)
            sg_l = ((par * 16 + e) * 8 + s_l) * MAXT + (i_l - ofs_l)
            ea_l = ent_b + fx.Int64(sg_l) * 8
            ev_l = ld64_sys(ea_l)
            while (fx.Int32(ev_l) - tgt) < fx.Int32(0):
                backoff()
                ev_l = ld64_sys(ea_l)
            acq_xcd()
            cd_l = fx.Int32(ev_l >> fx.Int64(32))
            il_l = i_l if lofs is None else i_l + lofs
            gst(lst + fx.Int64(il_l) * 4, (s_l << fx.Int32(16)) | cd_l)
            gst(lwb + fx.Int64(il_l) * 4, ld_sys(ewt_b + fx.Int64(sg_l) * 4))

        def s_gemm1_tile(e, s, pb, R, pw1v, ngs, lofs=None, guard=False, waux=2):
            """GEMM1 + SiLU*up of rows [pb, pb + 128) of expert e, slice s (rows from
            the own list at lst)."""
            w1_base = a_w1 + fx.Int64(e * NC1 + s) * W1C
            vw1 = (wave * 6 * 64 + lane) * 16
            rrx = mkrs(rx_base, 8 * MAXT * H)
            rrs = mkrs(rs_base, 8 * MAXT * 128)
            rw1 = mkrs(w1_base)
            fb = s * 96 + wave * 24
            fq = fb + q4 * 4
            rb0 = fq >> fx.Int32(7)
            rb1 = rb0 + fx.Int32(NKB2)
            f2 = fb + fx.Int32(16) + (q4 & fx.Int32(1)) * 4
            rb2 = (q4 < fx.Int32(2)).select(fx.Int32(0), fx.Int32(NKB2)) + (
                f2 >> fx.Int32(7)
            )
            pq0 = aperm(fq)
            pq2 = aperm(f2)
            lbx = l16 * STG_LD + q4 * 32

            def g1_kb(acc, wsl_d, sb, kb, NG, GC):
                sws = [
                    sld(L + L_SW1 + (rb * K1 + kb) * 4, fx.Float32)
                    for rb in (rb0, rb1, rb2)
                ]
                wa = []
                for t in range_constexpr(3):
                    w0 = wsl_d[2 * t].bitcast(fx.Int64)
                    w1_ = wsl_d[2 * t + 1].bitcast(fx.Int64)
                    wa.append([w0[0], w0[1], w1_[0], w1_[1]])
                out = list(acc)
                for g0 in range_constexpr(0, NG, GC):
                    GCc = min(GC, NG - g0)
                    bb = []
                    scx = []
                    for gi in range_constexpr(GCc):
                        ra = sb + lbx + (g0 + gi) * 16 * STG_LD
                        b0 = Vec(sld(ra, fx.Int32, 4)).bitcast(fx.Int64)
                        b1 = Vec(sld(ra + 16, fx.Int32, 4)).bitcast(fx.Int64)
                        bb.append([b0[0], b0[1], b1[0], b1[1]])
                        scx.append(
                            sld(
                                L + L_SXS + (((g0 + gi) * 16 + l16) * SXS_LD + kb) * 4,
                                fx.Float32,
                            )
                        )
                    tmp = [[zero4() for _ in range(GCc)] for _ in range(3)]
                    for m in range_constexpr(4):
                        for gi in range_constexpr(GCc):
                            for t in range_constexpr(3):
                                tmp[t][gi] = mfma(wa[t][m], bb[gi][m], tmp[t][gi])
                    for gi in range_constexpr(GCc):
                        for t in range_constexpr(3):
                            out[t * NG + g0 + gi] = out[t * NG + g0 + gi] + tmp[t][
                                gi
                            ] * (scx[gi] * sws[t])
                return out

            def g1_epi(acc, NG):
                ev = []
                for g in range_constexpr(NG):
                    gt = acc[g]
                    up = acc[NG + g]
                    t2 = acc[2 * NG + g]
                    a0 = []
                    a2 = []
                    mx = f32(0.0)
                    for r in range_constexpr(4):
                        o2 = t2[r].shuffle_xor(fx.Int32(32), fx.Int32(64))
                        gg2 = (q4 < fx.Int32(2)).select(t2[r], o2)
                        uu2 = (q4 < fx.Int32(2)).select(o2, t2[r])
                        v0 = silu(gt[r]) * up[r]
                        v2 = silu(gg2) * uu2
                        a0.append(v0)
                        a2.append(v2)
                        mx = mx.maximumf(v0.maximumf(f32(0.0) - v0)).maximumf(
                            v2.maximumf(f32(0.0) - v2)
                        )
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(16), fx.Int32(64)))
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(32), fx.Int32(64)))
                    sst(L + L_WAM + (wave * 128 + g * 16 + l16) * 4, mx, fx.Float32)
                    ev.append((a0, a2))
                fx.barrier()
                for g in range_constexpr(NG):
                    lr = g * 16 + l16
                    mxr = sld(L + L_WAM + lr * 4, fx.Float32)
                    for w_ in range_constexpr(1, 4):
                        mxr = mxr.maximumf(
                            sld(L + L_WAM + (w_ * 128 + lr) * 4, fx.Float32)
                        )
                    # rows below ACT_MIN quantize to 0 with scale 1: keeps the GEMM2
                    # act-scale ratios bounded (no fp32 overflow)
                    pos = mxr > f32(ACT_MIN)
                    inv = pos.select(f32(240.0) / mxr, f32(0.0))
                    a0, a2 = ev[g]
                    arow = a_act + fx.Int64(e * 1024 + pb + lr) * INTER
                    # plan tiles are not 128-aligned: rows past the tile belong to the
                    # next tile
                    if guard:
                        if lr < nrow:
                            gst(
                                arow + pq0,
                                pack4_fp8(
                                    a0[0] * inv, a0[1] * inv, a0[2] * inv, a0[3] * inv
                                ),
                            )
                            gst(
                                arow + pq2,
                                pack4_fp8(
                                    a2[0] * inv, a2[1] * inv, a2[2] * inv, a2[3] * inv
                                ),
                            )
                            gst(
                                a_acts
                                + (fx.Int64(e * 1024 + pb + lr) * 16 + fx.Int64(s)) * 4,
                                pos.select(mxr * f32(1.0 / 240.0), f32(1.0)),
                                fx.Float32,
                            )
                    else:
                        gst(
                            arow + pq0,
                            pack4_fp8(
                                a0[0] * inv, a0[1] * inv, a0[2] * inv, a0[3] * inv
                            ),
                        )
                        gst(
                            arow + pq2,
                            pack4_fp8(
                                a2[0] * inv, a2[1] * inv, a2[2] * inv, a2[3] * inv
                            ),
                        )
                        gst(
                            a_acts
                            + (fx.Int64(e * 1024 + pb + lr) * 16 + fx.Int64(s)) * 4,
                            pos.select(mxr * f32(1.0 / 240.0), f32(1.0)),
                            fx.Float32,
                        )

            def g1_ldx(vxi, NLI, kbv):
                return [bld(rrx, vxi[i], 4, 0, kbv * 128) for i in range(NLI)]

            def g1_ldw(kbv):
                return [
                    bld(rw1, vw1, 4, waux, kbv * 24576 + i * 1024) for i in range(6)
                ]

            def g1_sxs(scv):
                for i in range_constexpr(4):
                    for u in range_constexpr(4):
                        sst(
                            L + L_SXS + ((32 * i + rq8) * SXS_LD + c8 * 4 + u) * 4,
                            scv[i][u],
                        )

            def g1_pass(NG, vxi, xlo, scv, pw1v):
                NLI = (NG * 16 + 31) // 32
                GC = 4 if NG == 4 else (NG if NG <= 4 else (4 if NG % 4 == 0 else 3))
                NA = 3 * NG
                SL = NLI + 6

                def g1_steps(acc, xsl, wsl, kbp):
                    for d_ in range_constexpr(D1):
                        kb = kbp + fx.Int32(d_)
                        kn = kb + fx.Int32(D1)
                        sb = L + L_STG + (d_ & 1) * STG_SZ
                        for i in range_constexpr(NLI):
                            sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                        sched_fence()
                        xsl[d_] = g1_ldx(vxi, NLI, kn)
                        sched_fence()
                        fx.barrier()
                        acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                        sched_fence()
                        wsl[d_] = g1_ldw(kn)
                    return acc

                xsl = []
                for d_ in range_constexpr(D1):
                    sched_fence()
                    xsl.append(g1_ldx(vxi, NLI, fx.Int32(d_)))
                sched_fence()
                g1_sxs(scv)
                wsl = [pw1v[6 * d_ : 6 * d_ + 6] for d_ in range(D1)]
                acc = g1_steps([zero4() for _ in range(NA)], xsl, wsl, fx.Int32(0))
                init = list(acc)
                for d_ in range_constexpr(D1):
                    init += xsl[d_] + wsl[d_]
                for kbp_i, state in range(D1, K1 - D1, D1, init=init):
                    kbp = fx.Int32(kbp_i)
                    acc = [Vec(a) for a in state[:NA]]
                    xsl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                        for d_ in range(D1)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                        for d_ in range(D1)
                    ]
                    acc = g1_steps(acc, xsl, wsl, kbp)
                    nst = list(acc)
                    for d_ in range_constexpr(D1):
                        nst += xsl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                xsl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                    for d_ in range(D1)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                    for d_ in range(D1)
                ]
                for d_ in range_constexpr(D1):
                    kb = fx.Int32(K1 - D1 + d_)
                    sb = L + L_STG + (d_ & 1) * STG_SZ
                    for i in range_constexpr(NLI):
                        sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                    sched_fence()
                    fx.barrier()
                    acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                    sched_fence()
                g1_epi(acc, NG)

            def g1_pass_ss(NG, vxi, xlo, scv, pw1v):
                NLI = (NG * 16 + 31) // 32
                GC = NG
                NA = 3 * NG
                SX = 2 * NLI

                def g1_four(acc, xs2, wsl, kbp):
                    for st_ in range_constexpr(2):
                        stg = L + L_STG + st_ * STG_SZ
                        kb0 = kbp + fx.Int32(2 * st_)
                        for i in range_constexpr(NLI):
                            sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                            sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                        sched_fence()
                        xs2 = g1_ldx(vxi, NLI, kb0 + fx.Int32(2)) + g1_ldx(
                            vxi, NLI, kb0 + fx.Int32(3)
                        )
                        sched_fence()
                        fx.barrier()
                        for h in range_constexpr(2):
                            kb = kb0 + fx.Int32(h)
                            acc = g1_kb(acc, wsl[h], stg + h * 64 * STG_LD, kb, NG, GC)
                            sched_fence()
                            wsl[h] = g1_ldw(kb + fx.Int32(2))
                    return acc, xs2

                sched_fence()
                xs2 = g1_ldx(vxi, NLI, fx.Int32(0)) + g1_ldx(vxi, NLI, fx.Int32(1))
                sched_fence()
                g1_sxs(scv)
                wsl = [pw1v[0:6], pw1v[6:12]]
                acc, xs2 = g1_four([zero4() for _ in range(NA)], xs2, wsl, fx.Int32(0))
                init = list(acc) + xs2 + wsl[0] + wsl[1]
                for kbp_i, state in range(4, K1 - 4, 4, init=init):
                    kbp = fx.Int32(kbp_i)
                    acc = [Vec(a) for a in state[:NA]]
                    xs2 = [Vec(a) for a in state[NA : NA + SX]]
                    wsl = [
                        [
                            Vec(a)
                            for a in state[NA + SX + d_ * 6 : NA + SX + (d_ + 1) * 6]
                        ]
                        for d_ in range(2)
                    ]
                    acc, xs2 = g1_four(acc, xs2, wsl, kbp)
                    nst = list(acc) + xs2
                    for d_ in range_constexpr(2):
                        nst += wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                xs2 = [Vec(a) for a in state[NA : NA + SX]]
                wsl = [
                    [Vec(a) for a in state[NA + SX + d_ * 6 : NA + SX + (d_ + 1) * 6]]
                    for d_ in range(2)
                ]
                stg = L + L_STG
                for i in range_constexpr(NLI):
                    sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                    sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                sched_fence()
                xs2 = g1_ldx(vxi, NLI, fx.Int32(K1 - 2)) + g1_ldx(
                    vxi, NLI, fx.Int32(K1 - 1)
                )
                sched_fence()
                fx.barrier()
                for h in range_constexpr(2):
                    acc = g1_kb(
                        acc, wsl[h], stg + h * 64 * STG_LD, fx.Int32(K1 - 4 + h), NG, GC
                    )
                    sched_fence()
                    wsl[h] = g1_ldw(fx.Int32(K1 - 2 + h))
                stg = L + L_STG + STG_SZ
                for i in range_constexpr(NLI):
                    sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                    sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                sched_fence()
                fx.barrier()
                for h in range_constexpr(2):
                    acc = g1_kb(
                        acc, wsl[h], stg + h * 64 * STG_LD, fx.Int32(K1 - 2 + h), NG, GC
                    )
                    sched_fence()
                g1_epi(acc, NG)

            rem_1 = R - pb
            nrow = (rem_1 < fx.Int32(128)).select(rem_1, fx.Int32(128))
            vxi = []
            xlo = []
            scv = []
            for i_1 in range_constexpr(4):
                ri_1 = rq8 + 32 * i_1
                ok_1 = ri_1 < nrow
                ix_1 = ok_1.select(pb + ri_1, pb)
                cd_1 = gld(lst + fx.Int64(ix_1 if lofs is None else ix_1 + lofs) * 4)
                sl_1 = (cd_1 >> fx.Int32(16)) * MAXT + (
                    (cd_1 >> fx.Int32(3)) & fx.Int32(255)
                )
                vxi.append(ok_1.select(sl_1 * H + c8 * 16, fx.Int32(8 * MAXT * H)))
                xlo.append(ri_1 * STG_LD + c8 * 16)
                scv.append(
                    bld(
                        rrs, ok_1.select(sl_1 * 128 + c8 * 16, fx.Int32(8 * MAXT * 128))
                    )
                )
            ng_1 = (nrow + fx.Int32(15)) >> fx.Int32(4)

            def run(ng):
                if ng in (2, 3, 4):
                    g1_pass_ss(ng, vxi, xlo, scv, pw1v)
                else:
                    g1_pass(ng, vxi, xlo, scv, pw1v)

            def s_chain(k):
                if k == len(ngs) - 1:
                    run(ngs[k])
                else:
                    if ng_1 <= fx.Int32(ngs[k]):
                        run(ngs[k])
                    else:
                        s_chain(k + 1)

            s_chain(0)

        def s_gemm2_setup(e, pb2, nrow2, lofs=None):
            """per-pass LDS: act-scale ratios, row weights (x last act scale), combine
            slot addresses."""
            if tid < fx.Int32(128):
                ok_2 = tid < nrow2
                rw_2 = ok_2.select(pb2 + tid, pb2)
                ab_2 = a_acts + fx.Int64(e * 1024 + rw_2) * 64
                sv_2 = []
                for u_2 in range_constexpr(4):
                    vv_2 = gld(ab_2 + 16 * u_2, fx.Float32, 4)
                    sv_2 += [vv_2[i] for i in range(4)]
                sa_2 = L + L_SXS + tid * (SAS_LD * 4)
                sst(sa_2, f32(1.0), fx.Float32)
                for i_2 in range_constexpr(1, NC1):
                    sst(
                        sa_2 + 4 * i_2,
                        ok_2.select(sv_2[i_2 - 1] / sv_2[i_2], f32(1.0)),
                        fx.Float32,
                    )
                sst(sa_2 + 64, ok_2.select(sv_2[NC1 - 1], f32(0.0)), fx.Float32)
                lx_2 = rw_2 if lofs is None else rw_2 + lofs
                cd_2 = gld(lst + fx.Int64(lx_2) * 4)
                sst(
                    L + L_SCAN + 512 + tid * 4,
                    gld(lwb + fx.Int64(lx_2) * 4, fx.Float32) * sv_2[NC1 - 1],
                    fx.Float32,
                )
                pd_2 = peer(L, cd_2 >> fx.Int32(16))
                dst_2 = (
                    pd_2
                    + HEAP_OFF["comb"]
                    + fx.Int64(
                        (par * MAXT + ((cd_2 >> fx.Int32(3)) & fx.Int32(255))) * 8
                        + (cd_2 & fx.Int32(7))
                    )
                    * (H * 2)
                )
                sst(L + L_WAM + tid * 8, dst_2, fx.Int64, None, 8)

        def s_gemm2_tile(e, s, pb2, nrow2, ngs, waux=2):
            nblk = (s * 256 + wave * 64) >> fx.Int32(7)
            rw2 = mkrs(a_w2 + fx.Int64(e * NC2 + s) * W2C)
            vw2 = (wave * 4 * 64 + lane) * 16
            ract = mkrs(a_act + fx.Int64(e * 1024) * INTER)
            esc = sld(L + L_SW2 + (nblk * NKB2 + NKB2 - 1) * 4, fx.Float32)

            def g2_pass(NG):
                NLA = (NG * 16 + 63) // 64
                vai = [(pb2 + rq4 + 64 * i) * INTER + c4 * 16 for i in range(NLA)]
                alo = [(rq4 + 64 * i) * STG_LD + c4 * 16 for i in range(NLA)]

                def lda(ksv):
                    return [bld(ract, vai[i], 4, 0, ksv * 64) for i in range(NLA)]

                def ldw2(ksv):
                    return [
                        bld(rw2, vw2, 4, waux, ksv * 16384 + i * 1024) for i in range(4)
                    ]

                NA = 4 * NG
                SL = NLA + 4
                init = [zero4() for _ in range(NA)]
                for d_ in range_constexpr(D2):
                    sched_fence()
                    init += lda(fx.Int32(d_)) + ldw2(fx.Int32(d_))
                sched_fence()

                def g2_six(acc, asl, wsl, n6, last):
                    for ph in range_constexpr(6):
                        d_ = ph % D2
                        ks = n6 * 6 + fx.Int32(ph)
                        kn = ks + fx.Int32(D2)
                        ld = not (last and ph + D2 >= 6)
                        sb = L + L_STG + (ph & 1) * STG_SZ
                        for i in range_constexpr(NLA):
                            sst(sb + alo[i], asl[d_][i], fx.Int32, 4)
                        sched_fence()
                        asl[d_] = pick(ld, lambda: lda(kn), asl[d_])
                        sched_fence()
                        fx.barrier()
                        bq = [
                            Vec(sld(sb + lba + g * 16 * STG_LD, fx.Int32, 4)).bitcast(
                                fx.Int64
                            )
                            for g in range(NG)
                        ]
                        wv = [wsl[d_][t].bitcast(fx.Int64) for t in range(4)]
                        for hh in range_constexpr(2):
                            cp = 2 * ph + hh
                            acc = g2_rescale(acc, NG, cp, L, nblk, n6, l16, NKB2)
                            for g in range_constexpr(NG):
                                for t in range_constexpr(4):
                                    acc[t * NG + g] = mfma(
                                        wv[t][hh], bq[g][hh], acc[t * NG + g]
                                    )
                        sched_fence()
                        wsl[d_] = pick(ld, lambda: ldw2(kn), wsl[d_])
                    return acc

                for n6_i, state in range(0, NN6 - 1, 1, init=init):
                    n6 = fx.Int32(n6_i)
                    acc = [Vec(a) for a in state[:NA]]
                    asl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                        for d_ in range(D2)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                        for d_ in range(D2)
                    ]
                    acc = g2_six(acc, asl, wsl, n6, False)
                    nst = list(acc)
                    for d_ in range_constexpr(D2):
                        nst += asl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                asl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                    for d_ in range(D2)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                    for d_ in range(D2)
                ]
                acc = g2_six(acc, asl, wsl, fx.Int32(NN6 - 1), True)
                fx.barrier()
                for gh in range_constexpr(0, NG, 4):
                    for gg in range_constexpr(min(4, NG - gh)):
                        g = gh + gg
                        wt = (
                            sld(L + L_SCAN + 512 + (g * 16 + l16) * 4, fx.Float32) * esc
                        )
                        for t in range_constexpr(4):
                            v = acc[t * NG + g]
                            sst(
                                L
                                + L_STG
                                + (gg * 16 + l16) * OROW
                                + (wave * 64 + t * 16 + q4 * 4) * 2,
                                Vec.from_elements(
                                    [
                                        pack_bf2(v[0] * wt, v[1] * wt),
                                        pack_bf2(v[2] * wt, v[3] * wt),
                                    ],
                                    dtype=fx.Int32,
                                ),
                                fx.Int32,
                                2,
                            )
                    fx.barrier()
                    rem_e = nrow2 - fx.Int32(gh * 16)
                    nr = (rem_e < fx.Int32(64)).select(rem_e, fx.Int32(64))
                    rot = (s * nr) >> fx.Int32(4)
                    for ie in range(tid, nr * 16, fx.Int32(256)):
                        r0 = (ie >> fx.Int32(4)) + rot
                        rr = (r0 >= nr).select(r0 - nr, r0)
                        cc = ie & fx.Int32(15)
                        ob = L + L_STG + rr * OROW + cc * 32
                        p0 = Vec(sld(ob, fx.Int32, 4))
                        p1 = Vec(sld(ob + 16, fx.Int32, 4))
                        pw = [p0[i] for i in range(4)] + [p1[i] for i in range(4)]
                        fl = []
                        for i in range_constexpr(8):
                            fl.append(bf_lo(pw[i]))
                            fl.append(bf_hi(pw[i]))
                        am = f32(0.0)
                        for i in range_constexpr(16):
                            am = am.maximumf(fl[i].maximumf(f32(0.0) - fl[i]))
                        inv = (am > f32(0.0)).select(f32(127.0) / am, f32(0.0))
                        qw = []
                        for u in range_constexpr(4):
                            wd = fx.Int32(0)
                            for vv in range_constexpr(4):
                                wd = wd | (
                                    rint_i8(fl[4 * u + vv] * inv) << fx.Int32(8 * vv)
                                )
                            qw.append(wd)
                        dst = sld(L + L_WAM + (gh * 16 + rr) * 8, fx.Int64, None, 8)
                        gst(
                            dst + fx.Int64(s * 256 + cc * 16),
                            Vec.from_elements(qw, dtype=fx.Int32),
                            fx.Int32,
                            4,
                        )
                        gst(
                            dst + fx.Int64(H + (s * 16 + cc) * 4),
                            am * f32(1.0 / 127.0),
                            fx.Float32,
                        )
                    fx.barrier()

            ng_2 = (nrow2 + fx.Int32(15)) >> fx.Int32(4)

            def chain2(k):
                if k == len(ngs) - 1:
                    g2_pass(ngs[k])
                else:
                    if ng_2 <= fx.Int32(ngs[k]):
                        g2_pass(ngs[k])
                    else:
                        chain2(k + 1)

            chain2(0)

        def static_body():
            if sk_f <= fx.Int32(128):
                if eg >= fx.Int32(0):
                    e_s = eg
                    s_s = jg - (jg // fx.Int32(NC1)) * fx.Int32(NC1)
                    cn_s = [rfl(sld(L + L_PLAN + (e_s * 8 + r) * 4)) for r in range(8)]
                    R_s = cn_s[0]
                    for r in range_constexpr(1, 8):
                        R_s = R_s + cn_s[r]
                    if R_s > fx.Int32(0):
                        if tid < R_s:
                            s_list_rows(e_s, tid, cn_s)
                        rel_xcd()
                        fx.barrier()
                        acq_xcd()
                        s_gemm1_tile(
                            e_s, s_s, fx.Int32(0), R_s, pw1_s, (1, 2, 3, 4, 5, 6, 7, 8)
                        )
                        fx.barrier()
                        rel_xcd()
                        fx.barrier()
                        a_r1 = a_sync + fx.Int64(S_RDY + (par * 128 + e_s) * 32) * 4
                        if tid == fx.Int32(0):
                            add_agt(a_r1, 1)
                            spin_agt(a_r1, fx.Int32(NC1))
                        fx.barrier()
                        acq_xcd()
                        s_gemm2_setup(e_s, fx.Int32(0), R_s)
                        s_gemm2_tile(e_s, s_s, fx.Int32(0), R_s, (1, 2, 3, 4, 5, 6, 8))
                        fx.barrier()
                        rel_xcd()
                        fx.barrier()
                        if tid == fx.Int32(0):
                            od_s = add_agt(
                                a_sync + fx.Int64(S_DONE + (par * 128 + e_s) * 32) * 4,
                                1,
                            )
                            sst(
                                L + L_HDR + 8,
                                (od_s + fx.Int32(1) == fx.Int32(NC2)).select(
                                    fx.Int32(1), fx.Int32(0)
                                ),
                            )
                        fx.barrier()
                        if sld(L + L_HDR + 8) != fx.Int32(0):
                            acq_xcd()
                            if tid < R_s:
                                cd_s = gld(lst + fx.Int64(tid) * 4)
                                pd_s = peer(L, cd_s >> fx.Int32(16))
                                st_sys(
                                    pd_s
                                    + HEAP_OFF["cflag"]
                                    + fx.Int64(
                                        ((cd_s >> fx.Int32(3)) & fx.Int32(255)) * 8
                                        + (cd_s & fx.Int32(7))
                                    )
                                    * 4,
                                    tgt,
                                )

        pick(ST, lambda: static_body(), None)

        if sk_f <= fx.Int32(128):
            if tid == fx.Int32(0):
                r_f = sld(L + L_PLAN + (ew * 8) * 4)
                for r in range_constexpr(1, 8):
                    r_f = r_f + sld(L + L_PLAN + (ew * 8 + r) * 4)
                sst(L + L_PLAN + 512 + ew * 4, r_f)
        else:
            if tid < fx.Int32(128):
                ca_p = (
                    my
                    + HEAP_OFF["cntw"]
                    + fx.Int64(
                        (par * 8 + (tid >> fx.Int32(4))) * 16 + (tid & fx.Int32(15))
                    )
                    * 8
                )
                cv_p = ld64_sys(ca_p)
                while (fx.Int32(cv_p) - tgt) < fx.Int32(0):
                    backoff()
                    cv_p = ld64_sys(ca_p)
                sst(
                    L + L_PLAN + ((tid & fx.Int32(15)) * 8 + (tid >> fx.Int32(4))) * 4,
                    fx.Int32(cv_p >> fx.Int64(32)) & fx.Int32(0xFFFF),
                )
            fx.barrier()
            if tid < fx.Int32(16):
                r_p = sld(L + L_PLAN + (tid * 8) * 4)
                for r in range_constexpr(1, 8):
                    r_p = r_p + sld(L + L_PLAN + (tid * 8 + r) * 4)
                sst(L + L_PLAN + 512 + tid * 4, r_p)
                sst(L + L_PLAN + 576 + tid * 4, (r_p + fx.Int32(127)) >> fx.Int32(7))
            fx.barrier()
            if tid == fx.Int32(0):
                acc_p = fx.Int32(0)
                sst(L + L_PLAN + 640, acc_p)
                for e_p in range_constexpr(16):
                    acc_p = acc_p + sld(L + L_PLAN + 576 + e_p * 4)
                    sst(L + L_PLAN + 640 + (e_p + 1) * 4, acc_p)
        fx.barrier()
        if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
            gst(a_ts + fx.Int64(b * TSN + 10) * 8, memrealtime(), fx.Int64)

        class _TP:
            """tile prefix tp[i] read from LDS at each use (holding all 17 in SGPRs
            spills)"""

            def __getitem__(self, i):
                return rfl(sld(L + L_PLAN + 640 + 4 * i))

        tp = _TP()
        NT = tp[16]
        U1 = NT * fx.Int32(NC1)
        UT = U1 + NT * fx.Int32(NC2)
        q1 = (
            (U1 < fx.Int32(NBLK)).select(U1, fx.Int32(NBLK)) + fx.Int32(7)
        ) >> fx.Int32(3)
        q1 = (q1 < fx.Int32(1)).select(fx.Int32(1), q1)
        a_tk = a_sync + fx.Int64(S_TK + par * 32) * 4
        chain = U1 <= fx.Int32(NBLK)
        tkb = chain.select(UT, q1 * fx.Int32(8))

        def build_list(e, pb, nrow):
            """rows [pb, pb + nrow) of expert e's list (source rank, token order =
            deterministic) -> lst / lwb"""
            cn = [rfl(sld(L + L_PLAN + (e * 8 + r) * 4)) for r in range(8)]
            offs = [fx.Int32(0)]
            for r in range_constexpr(8):
                offs.append(offs[r] + cn[r])
            if tid < nrow:
                i_l = pb + tid
                s_l = fx.Int32(0)
                for r in range_constexpr(1, 8):
                    s_l = s_l + (i_l >= offs[r]).select(fx.Int32(1), fx.Int32(0))
                ofs_l = fx.Int32(0)
                for r in range_constexpr(1, 8):
                    ofs_l = (s_l == fx.Int32(r)).select(offs[r], ofs_l)
                sg_l = ((par * 16 + e) * 8 + s_l) * MAXT + (i_l - ofs_l)
                ea_l = my + HEAP_OFF["ent"] + fx.Int64(sg_l) * 8
                ev_l = ld64_sys(ea_l)
                while (fx.Int32(ev_l) - tgt) < fx.Int32(0):
                    backoff()
                    ev_l = ld64_sys(ea_l)
                acq_xcd()
                cd_l = fx.Int32(ev_l >> fx.Int64(32))
                gst(lst + fx.Int64(i_l) * 4, (s_l << fx.Int32(16)) | cd_l)
                gst(
                    lwb + fx.Int64(i_l) * 4,
                    ld_sys(my + HEAP_OFF["ewt"] + fx.Int64(sg_l) * 4),
                )
            rel_xcd()
            fx.barrier()
            acq_xcd()

        def g1_unit(e, s, pb, nrow, ti, xl):
            # HIP: the first two w1 k-blocks go to registers before the list is ready
            w1_base = a_w1 + fx.Int64(e * NC1 + s) * W1C
            vw1 = (wave * 6 * 64 + lane) * 16
            rw1 = mkrs(w1_base)
            pw1v = [
                bld(rw1, vw1, 4, PWA, d_ * 24576 + i * 1024)
                for d_ in range(2)
                for i in range(6)
            ]
            if rfl(sld(L + L_HDR + 20)) != e:
                ld_sw1(e)
            build_list(e, pb, nrow)
            if tid == fx.Int32(0):
                sst(L + L_HDR + 20, e)
            rrx = mkrs(
                my + HEAP_OFF["recv_x"] + fx.Int64(par * 8 * MAXT) * H, 8 * MAXT * H
            )
            rrs = mkrs(
                my + HEAP_OFF["recv_s"] + fx.Int64(par * 8 * MAXT * 32) * 4,
                8 * MAXT * 128,
            )
            fb = s * 96 + wave * 24
            fq = fb + q4 * 4
            rb0 = fq >> fx.Int32(7)
            rb1 = rb0 + fx.Int32(NKB2)
            f2 = fb + fx.Int32(16) + (q4 & fx.Int32(1)) * 4
            rb2 = (q4 < fx.Int32(2)).select(fx.Int32(0), fx.Int32(NKB2)) + (
                f2 >> fx.Int32(7)
            )
            pq0 = aperm(fq)
            pq2 = aperm(f2)
            lbx = l16 * STG_LD + q4 * 32
            c8 = tid & fx.Int32(7)
            rq8 = tid >> fx.Int32(3)

            def g1_kb(acc, wsl_d, sb, kb, NG, GC):
                sws = [
                    sld(L + L_SW1 + (rb * K1 + kb) * 4, fx.Float32)
                    for rb in (rb0, rb1, rb2)
                ]
                wa = []
                for t in range_constexpr(3):
                    w0 = wsl_d[2 * t].bitcast(fx.Int64)
                    w1_ = wsl_d[2 * t + 1].bitcast(fx.Int64)
                    wa.append([w0[0], w0[1], w1_[0], w1_[1]])
                out = list(acc)
                for g0 in range_constexpr(0, NG, GC):
                    GCc = min(GC, NG - g0)
                    bb = []
                    scx = []
                    for gi in range_constexpr(GCc):
                        ra = sb + lbx + (g0 + gi) * 16 * STG_LD
                        b0 = Vec(sld(ra, fx.Int32, 4)).bitcast(fx.Int64)
                        b1 = Vec(sld(ra + 16, fx.Int32, 4)).bitcast(fx.Int64)
                        bb.append([b0[0], b0[1], b1[0], b1[1]])
                        scx.append(
                            sld(
                                L + L_SXS + (((g0 + gi) * 16 + l16) * SXS_LD + kb) * 4,
                                fx.Float32,
                            )
                        )
                    tmp = [[zero4() for _ in range(GCc)] for _ in range(3)]
                    for m in range_constexpr(4):
                        for gi in range_constexpr(GCc):
                            for t in range_constexpr(3):
                                tmp[t][gi] = mfma(wa[t][m], bb[gi][m], tmp[t][gi])
                    for gi in range_constexpr(GCc):
                        for t in range_constexpr(3):
                            out[t * NG + g0 + gi] = out[t * NG + g0 + gi] + tmp[t][
                                gi
                            ] * (scx[gi] * sws[t])
                return out

            def g1_epi(acc, NG):
                ev = []
                for g in range_constexpr(NG):
                    gt = acc[g]
                    up = acc[NG + g]
                    t2 = acc[2 * NG + g]
                    a0 = []
                    a2 = []
                    mx = f32(0.0)
                    for r in range_constexpr(4):
                        o2 = t2[r].shuffle_xor(fx.Int32(32), fx.Int32(64))
                        gg2 = (q4 < fx.Int32(2)).select(t2[r], o2)
                        uu2 = (q4 < fx.Int32(2)).select(o2, t2[r])
                        v0 = silu(gt[r]) * up[r]
                        v2 = silu(gg2) * uu2
                        a0.append(v0)
                        a2.append(v2)
                        mx = mx.maximumf(v0.maximumf(f32(0.0) - v0)).maximumf(
                            v2.maximumf(f32(0.0) - v2)
                        )
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(16), fx.Int32(64)))
                    mx = mx.maximumf(mx.shuffle_xor(fx.Int32(32), fx.Int32(64)))
                    sst(L + L_WAM + (wave * 128 + g * 16 + l16) * 4, mx, fx.Float32)
                    ev.append((a0, a2))
                fx.barrier()
                for g in range_constexpr(NG):
                    lr = g * 16 + l16
                    mxr = sld(L + L_WAM + lr * 4, fx.Float32)
                    for w_ in range_constexpr(1, 4):
                        mxr = mxr.maximumf(
                            sld(L + L_WAM + (w_ * 128 + lr) * 4, fx.Float32)
                        )
                    # rows below ACT_MIN quantize to 0 with scale 1: keeps the GEMM2
                    # act-scale ratios bounded (no fp32 overflow)
                    pos = mxr > f32(ACT_MIN)
                    inv = pos.select(f32(240.0) / mxr, f32(0.0))
                    a0, a2 = ev[g]
                    arow = a_act + fx.Int64(e * 1024 + pb + lr) * INTER
                    av0 = pack4_fp8(a0[0] * inv, a0[1] * inv, a0[2] * inv, a0[3] * inv)
                    av2 = pack4_fp8(a2[0] * inv, a2[1] * inv, a2[2] * inv, a2[3] * inv)
                    asc = pos.select(mxr * f32(1.0 / 240.0), f32(1.0)).bitcast(fx.Int32)
                    aas = a_acts + (fx.Int64(e * 1024 + pb + lr) * 16 + fx.Int64(s)) * 4
                    if (xl & fx.Int32(1)) != fx.Int32(0):
                        # XCD-local tile (chain mode): plain stores, GEMM2 reads them
                        # from this XCD's L2
                        gst(arow + pq0, av0)
                        gst(arow + pq2, av2)
                        gst(aas, asc)
                    else:
                        # device-scope (sc1) stores: GEMM2 units on any XCD read them
                        # with sc1 loads, so the handoff needs no L2 writeback /
                        # invalidate
                        st_agt(arow + pq0, av0)
                        st_agt(arow + pq2, av2)
                        st_agt(aas, asc)

            def g1_ldx(vxi, NLI, kbv):
                return [bld(rrx, vxi[i], 4, 0, kbv * 128) for i in range(NLI)]

            def g1_ldw(kbv):
                return [bld(rw1, vw1, 4, PWA, kbv * 24576 + i * 1024) for i in range(6)]

            def g1_sxs(scv):
                for i in range_constexpr(4):
                    for u in range_constexpr(4):
                        sst(
                            L + L_SXS + ((32 * i + rq8) * SXS_LD + c8 * 4 + u) * 4,
                            scv[i][u],
                        )

            def g1_pass(NG, vxi, xlo, scv):
                NLI = (NG * 16 + 31) // 32
                GC = 4 if NG == 4 else (NG if NG <= 4 else (4 if NG % 4 == 0 else 3))
                NA = 3 * NG
                SL = NLI + 6

                def g1_steps(acc, xsl, wsl, kbp):
                    for d_ in range_constexpr(D1):
                        kb = kbp + fx.Int32(d_)
                        kn = kb + fx.Int32(D1)
                        sb = L + L_STG + (d_ & 1) * STG_SZ
                        for i in range_constexpr(NLI):
                            sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                        sched_fence()
                        xsl[d_] = g1_ldx(vxi, NLI, kn)
                        sched_fence()
                        fx.barrier()
                        acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                        sched_fence()
                        wsl[d_] = g1_ldw(kn)
                    return acc

                xsl = []
                for d_ in range_constexpr(D1):
                    sched_fence()
                    xsl.append(g1_ldx(vxi, NLI, fx.Int32(d_)))
                sched_fence()
                g1_sxs(scv)
                wsl = [pw1v[6 * d_ : 6 * d_ + 6] for d_ in range(D1)]
                acc = g1_steps([zero4() for _ in range(NA)], xsl, wsl, fx.Int32(0))
                init = list(acc)
                for d_ in range_constexpr(D1):
                    init += xsl[d_] + wsl[d_]
                for kbp_i, state in range(D1, K1 - D1, D1, init=init):
                    kbp = fx.Int32(kbp_i)
                    acc = [Vec(a) for a in state[:NA]]
                    xsl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                        for d_ in range(D1)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                        for d_ in range(D1)
                    ]
                    acc = g1_steps(acc, xsl, wsl, kbp)
                    nst = list(acc)
                    for d_ in range_constexpr(D1):
                        nst += xsl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                xsl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLI]]
                    for d_ in range(D1)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLI : NA + (d_ + 1) * SL]]
                    for d_ in range(D1)
                ]
                for d_ in range_constexpr(D1):
                    kb = fx.Int32(K1 - D1 + d_)
                    sb = L + L_STG + (d_ & 1) * STG_SZ
                    for i in range_constexpr(NLI):
                        sst(sb + xlo[i], xsl[d_][i], fx.Int32, 4)
                    sched_fence()
                    fx.barrier()
                    acc = g1_kb(acc, wsl[d_], sb, kb, NG, GC)
                    sched_fence()
                g1_epi(acc, NG)

            def g1_pass_ss(NG, vxi, xlo, scv):
                NLI = (NG * 16 + 31) // 32
                GC = NG
                NA = 3 * NG
                SX = 2 * NLI

                def g1_four(acc, xs2, wsl, kbp):
                    for st_ in range_constexpr(2):
                        stg = L + L_STG + st_ * STG_SZ
                        kb0 = kbp + fx.Int32(2 * st_)
                        for i in range_constexpr(NLI):
                            sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                            sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                        sched_fence()
                        xs2 = g1_ldx(vxi, NLI, kb0 + fx.Int32(2)) + g1_ldx(
                            vxi, NLI, kb0 + fx.Int32(3)
                        )
                        sched_fence()
                        fx.barrier()
                        for h in range_constexpr(2):
                            kb = kb0 + fx.Int32(h)
                            acc = g1_kb(acc, wsl[h], stg + h * 64 * STG_LD, kb, NG, GC)
                            sched_fence()
                            wsl[h] = g1_ldw(kb + fx.Int32(2))
                    return acc, xs2

                sched_fence()
                xs2 = g1_ldx(vxi, NLI, fx.Int32(0)) + g1_ldx(vxi, NLI, fx.Int32(1))
                sched_fence()
                g1_sxs(scv)
                wsl = [pw1v[0:6], pw1v[6:12]]
                acc, xs2 = g1_four([zero4() for _ in range(NA)], xs2, wsl, fx.Int32(0))
                init = list(acc) + xs2 + wsl[0] + wsl[1]
                for kbp_i, state in range(4, K1 - 4, 4, init=init):
                    kbp = fx.Int32(kbp_i)
                    acc = [Vec(a) for a in state[:NA]]
                    xs2 = [Vec(a) for a in state[NA : NA + SX]]
                    wsl = [
                        [
                            Vec(a)
                            for a in state[NA + SX + d_ * 6 : NA + SX + (d_ + 1) * 6]
                        ]
                        for d_ in range(2)
                    ]
                    acc, xs2 = g1_four(acc, xs2, wsl, kbp)
                    nst = list(acc) + xs2
                    for d_ in range_constexpr(2):
                        nst += wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                xs2 = [Vec(a) for a in state[NA : NA + SX]]
                wsl = [
                    [Vec(a) for a in state[NA + SX + d_ * 6 : NA + SX + (d_ + 1) * 6]]
                    for d_ in range(2)
                ]
                stg = L + L_STG
                for i in range_constexpr(NLI):
                    sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                    sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                sched_fence()
                xs2 = g1_ldx(vxi, NLI, fx.Int32(K1 - 2)) + g1_ldx(
                    vxi, NLI, fx.Int32(K1 - 1)
                )
                sched_fence()
                fx.barrier()
                for h in range_constexpr(2):
                    acc = g1_kb(
                        acc, wsl[h], stg + h * 64 * STG_LD, fx.Int32(K1 - 4 + h), NG, GC
                    )
                    sched_fence()
                    wsl[h] = g1_ldw(fx.Int32(K1 - 2 + h))
                stg = L + L_STG + STG_SZ
                for i in range_constexpr(NLI):
                    sst(stg + xlo[i], xs2[i], fx.Int32, 4)
                    sst(stg + 64 * STG_LD + xlo[i], xs2[NLI + i], fx.Int32, 4)
                sched_fence()
                fx.barrier()
                for h in range_constexpr(2):
                    acc = g1_kb(
                        acc, wsl[h], stg + h * 64 * STG_LD, fx.Int32(K1 - 2 + h), NG, GC
                    )
                    sched_fence()
                g1_epi(acc, NG)

            vxi = []
            xlo = []
            scv = []
            for i_1 in range_constexpr(4):
                ri_1 = rq8 + 32 * i_1
                ok_1 = ri_1 < nrow
                cd_1 = gld(lst + fx.Int64(ok_1.select(pb + ri_1, pb)) * 4)
                sl_1 = (cd_1 >> fx.Int32(16)) * MAXT + (
                    (cd_1 >> fx.Int32(3)) & fx.Int32(255)
                )
                vxi.append(ok_1.select(sl_1 * H + c8 * 16, fx.Int32(8 * MAXT * H)))
                xlo.append(ri_1 * STG_LD + c8 * 16)
                scv.append(
                    bld(
                        rrs, ok_1.select(sl_1 * 128 + c8 * 16, fx.Int32(8 * MAXT * 128))
                    )
                )
            ng_1 = (nrow + fx.Int32(15)) >> fx.Int32(4)
            if ng_1 <= fx.Int32(1):
                g1_pass(1, vxi, xlo, scv)
            else:
                if ng_1 <= fx.Int32(2):
                    g1_pass_ss(2, vxi, xlo, scv)
                else:
                    if ng_1 <= fx.Int32(3):
                        g1_pass_ss(3, vxi, xlo, scv)
                    else:
                        if ng_1 <= fx.Int32(4):
                            g1_pass_ss(4, vxi, xlo, scv)
                        else:
                            if ng_1 <= fx.Int32(5):
                                g1_pass(5, vxi, xlo, scv)
                            else:
                                if ng_1 <= fx.Int32(6):
                                    g1_pass(6, vxi, xlo, scv)
                                else:
                                    if ng_1 <= fx.Int32(7):
                                        g1_pass(7, vxi, xlo, scv)
                                    else:
                                        g1_pass(8, vxi, xlo, scv)
            # act + act scales of this (tile, slice) visible device-wide (GEMM2 units
            # may run on any XCD), then count
            rel_xcd()
            fx.barrier()
            if tid == fx.Int32(0):
                add_agt(a_sync + fx.Int64(S_RDY + (par * 128 + ti) * 32) * 4, 1)

        def g2_unit(e, s, pb, nrow, ti, xl):
            if rfl(sld(L + L_HDR + 24)) != e:
                ld_sw2(e)
            nblk = (s * 256 + wave * 64) >> fx.Int32(7)
            rw2 = mkrs(a_w2 + fx.Int64(e * NC2 + s) * W2C)
            vw2 = (wave * 4 * 64 + lane) * 16
            pw2v = [
                bld(rw2, vw2, 4, PWA, d_ * 16384 + i * 1024)
                for d_ in range(D2)
                for i in range(4)
            ]
            if xl < fx.Int32(2):
                # chain mode (xl 2/3): this CTA ran the tile's GEMM1 slice s and its
                # list is already in lst / lwb
                build_list(e, pb, nrow)
            a_rdy = a_sync + fx.Int64(S_RDY + (par * 128 + ti) * 32) * 4
            if (tid == fx.Int32(0)) & (xl < fx.Int32(2)):
                sst(L + L_HDR + 12, ld_agt(a_rdy))
            fx.barrier()
            if tid == fx.Int32(0):
                sst(
                    L + L_HDR + 24, e
                )  # every thread read the cached expert before the barrier above
            if (sld(L + L_HDR + 12) != fx.Int32(NC1)) & (xl < fx.Int32(2)):
                # pool tile whose GEMM1 is still running: pull the rest of this slice's
                # w2 into L2 meanwhile (not in chain mode: there the tile's slices
                # finish together and the pre-touch only delays GEMM2 / competes with
                # the GEMM1 stragglers for HBM)
                for i_t in range_constexpr((W2C - D2 * 16384) // (256 * 128)):
                    snk_t = [bld(rw2, tid * 128, 1, VOL, D2 * 16384 + i_t * 256 * 128)]
                    sink(snk_t)
            # wait for the tile's NC1 GEMM1 slices (count reset every call through the
            # parity scheme)
            if tid == fx.Int32(0):
                spin_agt(a_rdy, fx.Int32(NC1))
            fx.barrier()
            acq_xcd()
            ract = mkrs(a_act + fx.Int64(e * 1024) * INTER)
            esc = sld(L + L_SW2 + (nblk * NKB2 + (NKB2 - 1)) * 4, fx.Float32)
            lba = l16 * STG_LD + q4 * 16
            c4 = tid & fx.Int32(3)
            rq4 = tid >> fx.Int32(2)
            pb2 = pb
            nrow2 = nrow

            def g2_pass(NG, aux):
                NLA = (NG * 16 + 63) // 64
                vai = [(pb2 + rq4 + 64 * i) * INTER + c4 * 16 for i in range(NLA)]
                alo = [(rq4 + 64 * i) * STG_LD + c4 * 16 for i in range(NLA)]

                def lda(ksv):
                    return [bld(ract, vai[i], 4, aux, ksv * 64) for i in range(NLA)]

                def ldw2(ksv):
                    return [
                        bld(rw2, vw2, 4, PWA, ksv * 16384 + i * 1024) for i in range(4)
                    ]

                NA = 4 * NG
                SL = NLA + 4
                init = [zero4() for _ in range(NA)]
                for d_ in range_constexpr(D2):
                    sched_fence()
                    init += lda(fx.Int32(d_)) + pw2v[4 * d_ : 4 * d_ + 4]
                sched_fence()

                def g2_six(acc, asl, wsl, n6, last):
                    for ph in range_constexpr(6):
                        d_ = ph % D2
                        ks = n6 * 6 + fx.Int32(ph)
                        kn = ks + fx.Int32(D2)
                        ld = not (last and ph + D2 >= 6)
                        sb = L + L_STG + (ph & 1) * STG_SZ
                        for i in range_constexpr(NLA):
                            sst(sb + alo[i], asl[d_][i], fx.Int32, 4)
                        sched_fence()
                        asl[d_] = pick(ld, lambda: lda(kn), asl[d_])
                        sched_fence()
                        fx.barrier()
                        bq = [
                            Vec(sld(sb + lba + g * 16 * STG_LD, fx.Int32, 4)).bitcast(
                                fx.Int64
                            )
                            for g in range(NG)
                        ]
                        wv = [wsl[d_][t].bitcast(fx.Int64) for t in range(4)]
                        for hh in range_constexpr(2):
                            cp = 2 * ph + hh
                            acc = g2_rescale(acc, NG, cp, L, nblk, n6, l16, NKB2)
                            for g in range_constexpr(NG):
                                for t in range_constexpr(4):
                                    acc[t * NG + g] = mfma(
                                        wv[t][hh], bq[g][hh], acc[t * NG + g]
                                    )
                        sched_fence()
                        wsl[d_] = pick(ld, lambda: ldw2(kn), wsl[d_])
                    return acc

                for n6_i, state in range(0, NN6 - 1, 1, init=init):
                    n6 = fx.Int32(n6_i)
                    acc = [Vec(a) for a in state[:NA]]
                    asl = [
                        [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                        for d_ in range(D2)
                    ]
                    wsl = [
                        [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                        for d_ in range(D2)
                    ]
                    acc = g2_six(acc, asl, wsl, n6, False)
                    nst = list(acc)
                    for d_ in range_constexpr(D2):
                        nst += asl[d_] + wsl[d_]
                    state = yield nst
                acc = [Vec(a) for a in state[:NA]]
                asl = [
                    [Vec(a) for a in state[NA + d_ * SL : NA + d_ * SL + NLA]]
                    for d_ in range(D2)
                ]
                wsl = [
                    [Vec(a) for a in state[NA + d_ * SL + NLA : NA + (d_ + 1) * SL]]
                    for d_ in range(D2)
                ]
                acc = g2_six(acc, asl, wsl, fx.Int32(NN6 - 1), True)
                fx.barrier()
                for gh in range_constexpr(0, NG, 4):
                    for gg in range_constexpr(min(4, NG - gh)):
                        g = gh + gg
                        wt = (
                            sld(L + L_SCAN + 512 + (g * 16 + l16) * 4, fx.Float32) * esc
                        )
                        for t in range_constexpr(4):
                            v = acc[t * NG + g]
                            sst(
                                L
                                + L_STG
                                + (gg * 16 + l16) * OROW
                                + (wave * 64 + t * 16 + q4 * 4) * 2,
                                Vec.from_elements(
                                    [
                                        pack_bf2(v[0] * wt, v[1] * wt),
                                        pack_bf2(v[2] * wt, v[3] * wt),
                                    ],
                                    dtype=fx.Int32,
                                ),
                                fx.Int32,
                                2,
                            )
                    fx.barrier()
                    rem_e = nrow2 - fx.Int32(gh * 16)
                    nr = (rem_e < fx.Int32(64)).select(rem_e, fx.Int32(64))
                    rot = (s * nr) >> fx.Int32(4)
                    for ie in range(tid, nr * 16, fx.Int32(256)):
                        r0 = (ie >> fx.Int32(4)) + rot
                        rr = (r0 >= nr).select(r0 - nr, r0)
                        cc = ie & fx.Int32(15)
                        ob = L + L_STG + rr * OROW + cc * 32
                        p0 = Vec(sld(ob, fx.Int32, 4))
                        p1 = Vec(sld(ob + 16, fx.Int32, 4))
                        pw = [p0[i] for i in range(4)] + [p1[i] for i in range(4)]
                        fl = []
                        for i in range_constexpr(8):
                            fl.append(bf_lo(pw[i]))
                            fl.append(bf_hi(pw[i]))
                        am = f32(0.0)
                        for i in range_constexpr(16):
                            am = am.maximumf(fl[i].maximumf(f32(0.0) - fl[i]))
                        inv = (am > f32(0.0)).select(f32(127.0) / am, f32(0.0))
                        qw = []
                        for u in range_constexpr(4):
                            wd = fx.Int32(0)
                            for vv in range_constexpr(4):
                                wd = wd | (
                                    rint_i8(fl[4 * u + vv] * inv) << fx.Int32(8 * vv)
                                )
                            qw.append(wd)
                        dst = sld(L + L_WAM + (gh * 16 + rr) * 8, fx.Int64, None, 8)
                        gst(
                            dst + fx.Int64(s * 256 + cc * 16),
                            Vec.from_elements(qw, dtype=fx.Int32),
                            fx.Int32,
                            4,
                        )
                        gst(
                            dst + fx.Int64(H + (s * 16 + cc) * 4),
                            am * f32(1.0 / 127.0),
                            fx.Float32,
                        )
                    fx.barrier()

            def g2_body(aux):
                if tid < fx.Int32(128):
                    ok_2 = tid < nrow2
                    rw_2 = ok_2.select(pb2 + tid, pb2)
                    ras_2 = mkrs(a_acts)
                    sv_2 = []
                    for u_2 in range_constexpr((NS + 3) // 4):
                        vv_2 = bld(ras_2, (e * 1024 + rw_2) * 64 + 16 * u_2, 4, aux)
                        sv_2 += [
                            fx.Int32(vv_2[i]).bitcast(fx.Float32) for i in range(4)
                        ]
                    sa_2 = L + L_SXS + tid * (SAS_LD * 4)
                    sst(sa_2, f32(1.0), fx.Float32)
                    for i_2 in range_constexpr(1, NS):
                        sst(
                            sa_2 + 4 * i_2,
                            ok_2.select(sv_2[i_2 - 1] / sv_2[i_2], f32(1.0)),
                            fx.Float32,
                        )
                    cd_2 = gld(lst + fx.Int64(rw_2) * 4)
                    sst(
                        L + L_SCAN + 512 + tid * 4,
                        gld(lwb + fx.Int64(rw_2) * 4, fx.Float32) * sv_2[NS - 1],
                        fx.Float32,
                    )
                    pd_2 = peer(L, cd_2 >> fx.Int32(16))
                    dst_2 = (
                        pd_2
                        + HEAP_OFF["comb"]
                        + fx.Int64(
                            (par * MAXT + ((cd_2 >> fx.Int32(3)) & fx.Int32(255))) * 8
                            + (cd_2 & fx.Int32(7))
                        )
                        * (H * 2)
                    )
                    sst(L + L_WAM + tid * 8, dst_2, fx.Int64, None, 8)
                ng_2 = (nrow2 + fx.Int32(15)) >> fx.Int32(4)
                if ng_2 <= fx.Int32(1):
                    g2_pass(1, aux)
                else:
                    if ng_2 <= fx.Int32(2):
                        g2_pass(2, aux)
                    else:
                        if ng_2 <= fx.Int32(3):
                            g2_pass(3, aux)
                        else:
                            if ng_2 <= fx.Int32(4):
                                g2_pass(4, aux)
                            else:
                                if ng_2 <= fx.Int32(5):
                                    g2_pass(5, aux)
                                else:
                                    if ng_2 <= fx.Int32(6):
                                        g2_pass(6, aux)
                                    else:
                                        g2_pass(8, aux)

            # act loads: plain (this XCD's L2) for an XCD-local chain tile, device-scope
            # sc1 otherwise. Static geometries: always plain - the tile's act lines were
            # written this call with sc1 (write-through) stores and are first read after
            # the tile's ready count, so no L2 holds a stale copy (the kernel-start
            # acquire invalidates L2); the NC2 slice units of a tile then share the act
            # tile in L2 instead of NC2 HBM reads
            def g2_sel():
                if (xl & fx.Int32(1)) != fx.Int32(0):
                    g2_body(0)
                else:
                    g2_body(SC1)

            pick(ST, lambda: g2_body(0), None)
            pick(not ST, lambda: g2_sel(), None)
            # the tile's last GEMM2 slice publishes its (token, k) combine flags
            rel_xcd()
            fx.barrier()
            if tid == fx.Int32(0):
                old_2 = add_agt(
                    a_sync + fx.Int64(S_DONE + (par * 128 + ti) * 32) * 4, 1
                )
                sst(
                    L + L_HDR + 8,
                    (old_2 + fx.Int32(1) == fx.Int32(NC2)).select(
                        fx.Int32(1), fx.Int32(0)
                    ),
                )
            fx.barrier()
            if sld(L + L_HDR + 8) != fx.Int32(0):
                if tid < nrow:
                    cd_3 = gld(lst + fx.Int64(pb + tid) * 4)
                    src_3 = cd_3 >> fx.Int32(16)
                    tt_3 = (cd_3 >> fx.Int32(3)) & fx.Int32(255)
                    kk_3 = cd_3 & fx.Int32(7)
                    pd_3 = peer(L, src_3)
                    st_sys(
                        pd_3 + HEAP_OFF["cflag"] + fx.Int64(tt_3 * 8 + kk_3) * 4, tgt
                    )

        def decode(u):
            """unit u -> (expert, slice, first row, rows, tile, xl) from the LDS plan
            (pool / slow path only)"""
            g1u = u < U1
            v = g1u.select(u, u - U1)
            ncx = g1u.select(fx.Int32(NC1), fx.Int32(NC2))
            # expert of unit v = #{i in 1..15 : tp[i] * ncx <= v}: lane i tests tp[i],
            # 16-lane shuffle sum
            lv = (lane >= fx.Int32(1)) & (lane < fx.Int32(16))
            tpl = sld(L + L_PLAN + 640 + lv.select(lane, fx.Int32(0)) * 4)
            cnt = (lv & ((tpl * ncx) <= v)).select(fx.Int32(1), fx.Int32(0))
            for o in range_constexpr(4):
                cnt = cnt + cnt.shuffle_xor(fx.Int32(1 << o), fx.Int32(64))
            e = rfl(cnt)
            tpe = rfl(sld(L + L_PLAN + 640 + e * 4))
            tpn = rfl(sld(L + L_PLAN + 644 + e * 4))
            te = tpn - tpe
            r = v - tpe * ncx
            s = r // te
            t = r - s * te
            ti = tpe + t
            re_ = rfl(sld(L + L_PLAN + 512 + e * 4))
            # the expert's te = ceil(R / 128) tiles get equal row counts (multiples of
            # 16, last one shorter): fewer MFMA row groups per unit than 128-row tiles +
            # a short tail (count-derived -> deterministic)
            trow = ((re_ + te - fx.Int32(1)) // te + fx.Int32(15)) & fx.Int32(-16)
            pb = t * trow
            rem = re_ - pb
            nrow = (rem < trow).select(rem, trow)
            # chain mode: GEMM1 unit v runs on XCD v // q1 and its CTA then runs GEMM2
            # unit U1 + v; the tile is XCD-local when its first and last GEMM1 units
            # share an XCD -> XCD-scope handoff (no L2 flush)
            v0 = tpe * fx.Int32(NC1) + t
            v1 = v0 + fx.Int32(NC1 - 1) * te
            xl = chain.select(
                (v0 // q1 == v1 // q1).select(fx.Int32(3), fx.Int32(2)), fx.Int32(0)
            )
            return [e, s, pb, nrow, ti, xl]

        # first unit. Fast plan (identity, one tile per expert) on a CTA of the uniform
        # guess: GEMM1 unit ug = (expert eg, slice jg % NC1, whole expert, XCD-local)
        # without ticket, barrier or decode; its CTA then runs GEMM2 unit U1 + ug of the
        # same tile (chain). Otherwise: XCD-major static first unit, then dynamic
        # tickets (chain mode: tickets start past every unit, so idle CTAs leave at
        # once). (static geometries: S <= 128 ran the static path above -> no pool unit)
        u_c = pick(ST, lambda: UT, ug)
        e_c = pick(ST, lambda: fx.Int32(0), eg)
        s_c = pick(ST, lambda: fx.Int32(0), jg - (jg // fx.Int32(NC1)) * fx.Int32(NC1))
        pb_c = fx.Int32(0)
        nrow_c = pick(ST, lambda: fx.Int32(0), rfl(sld(L + L_PLAN + 512 + ew * 4)))
        ti_c = pick(ST, lambda: fx.Int32(0), eg)
        xl_c = fx.Int32(3)
        go_t = pick(
            ST,
            lambda: sk_f > fx.Int32(128),
            (sk_f > fx.Int32(128)) | (jg >= fx.Int32(2 * NC1)),
        )
        if go_t:
            if tid == fx.Int32(0):
                jb = b >> fx.Int32(3)
                u0 = (b & fx.Int32(7)) * q1 + jb
                if (jb < q1) & (u0 < U1):
                    sst(L + L_PLAN + 720, u0)
                else:
                    sst(L + L_PLAN + 720, add_agt(a_tk, 1) + tkb)
            fx.barrier()
            u_c = rfl(sld(L + L_PLAN + 720))
            d_c = decode(u_c)
            e_c = d_c[0]
            s_c = d_c[1]
            pb_c = d_c[2]
            nrow_c = d_c[3]
            ti_c = d_c[4]
            xl_c = d_c[5]
        while u_c < UT:
            g1u = u_c < U1
            # an expert without rows has a tile only under the fast (identity) plan:
            # nothing to do
            if nrow_c > fx.Int32(0):
                if g1u:
                    g1_unit(e_c, s_c, pb_c, nrow_c, ti_c, xl_c)
                else:
                    g2_unit(e_c, s_c, pb_c, nrow_c, ti_c, xl_c)
            fx.barrier()
            if chain:
                # GEMM2 unit U1 + u of the same (expert, slice, tile): same parameters
                u_c = g1u.select(u_c + U1, UT)
            else:
                if tid == fx.Int32(0):
                    sst(L + L_PLAN + 720, add_agt(a_tk, 1) + tkb)
                fx.barrier()
                u_c = rfl(sld(L + L_PLAN + 720))
                d_n = decode(u_c)
                e_c = d_n[0]
                s_c = d_n[1]
                pb_c = d_n[2]
                nrow_c = d_n[3]
                ti_c = d_n[4]
                xl_c = d_n[5]

        # ---------------------------------------------------------------- combine (int8
        # slots, k order)
        if b < M:
            idt_4 = [gld(a_ids + fx.Int64(b * 8 + k_4) * 4) for k_4 in range(8)]
            okt_4 = slot_ok(idt_4, 8, 128)
            if tid < fx.Int32(8):
                okw = okt_4[0]
                for k_4 in range_constexpr(1, 8):
                    okw = (tid == fx.Int32(k_4)).select(okt_4[k_4], okw)
                if okw:
                    spin_sys(my + HEAP_OFF["cflag"] + fx.Int64(b * 8 + tid) * 4, tgt)
            fx.barrier()
            acq_xcd()
            if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
                gst(a_ts + fx.Int64(b * TSN + 6) * 8, memrealtime(), fx.Int64)
            if tid < fx.Int32(HT):
                acc_4 = [f32(0.0) for _ in range(16)]
                cb_4 = my + HEAP_OFF["comb"] + fx.Int64((par * MAXT + b) * 8) * (H * 2)
                qv_4 = []
                qs_4 = []
                for k_4 in range_constexpr(8):
                    okk_4 = okt_4[k_4]
                    qv_4.append(
                        gld(cb_4 + k_4 * H * 2 + fx.Int64(tid) * 16, fx.Int32, 4)
                    )
                    qs_4.append(
                        okk_4.select(
                            gld(cb_4 + k_4 * H * 2 + H + fx.Int64(tid) * 4, fx.Float32),
                            f32(0.0),
                        )
                    )
                for k_4 in range_constexpr(8):
                    for i_4 in range_constexpr(16):
                        acc_4[i_4] = (
                            acc_4[i_4]
                            + i8_to_f(qv_4[k_4][i_4 >> 2], i_4 & 3) * qs_4[k_4]
                        )
                o_4 = [pack_bf2(acc_4[2 * i_4], acc_4[2 * i_4 + 1]) for i_4 in range(8)]
                oa_4 = a_out + (fx.Int64(b) * H + fx.Int64(tid) * 16) * 2
                gst(oa_4, Vec.from_elements(o_4[:4], dtype=fx.Int32), fx.Int32, 4)
                gst(oa_4 + 16, Vec.from_elements(o_4[4:], dtype=fx.Int32), fx.Int32, 4)

        fx.barrier()
        if tid == fx.Int32(0):
            gst(a_st + fx.Int64(b) * 4, tgt)
        if (a_ts != fx.Int64(0)) & (tid == fx.Int32(0)):
            gst(a_ts + fx.Int64(b * TSN + 7) * 8, memrealtime(), fx.Int64)

    @flyc.jit
    def mega_moe_launch(
        a_x: fx.Int64,
        a_ids: fx.Int64,
        a_tw: fx.Int64,
        a_out: fx.Int64,
        a_w1: fx.Int64,
        a_w1s: fx.Int64,
        a_w2: fx.Int64,
        a_w2s: fx.Int64,
        M: fx.Int32,
        rank: fx.Int32,
        a_peers: fx.Int64,
        a_loc: fx.Int64,
        a_ts: fx.Int64,
        stream: fx.Stream,
    ):
        mega_moe_fly(
            a_x,
            a_ids,
            a_tw,
            a_out,
            a_w1,
            a_w1s,
            a_w2,
            a_w2s,
            M,
            rank,
            a_peers,
            a_loc,
            a_ts,
        ).launch(grid=(NBLK, 1, 1), block=(256, 1, 1), stream=stream)

    # fp contraction (mul+add -> v_fma / v_pk_fma) for the dequant/rescale arithmetic
    mega_moe_launch.compile_hints = {
        **mega_moe_launch.compile_hints,
        "fastmath": "contract",
    }
    _BUILT[key] = mega_moe_launch
    return mega_moe_launch


@flyc.kernel(name="mega_moe_xcc_probe", known_block_size=[64, 1, 1])
def xcc_probe(a_out: fx.Int64):
    """out[b] = XCC (die) index of workgroup b; the host checks the round-robin
    placement the kernel assumes."""
    if fx.thread_idx.x == fx.Int32(0):
        gst(a_out + fx.Int64(fx.block_idx.x) * 4, hw_xcc_id())


@flyc.jit
def xcc_probe_launch(a_out: fx.Int64, n: fx.Int32, stream: fx.Stream):
    xcc_probe(a_out).launch(grid=(n, 1, 1), block=(64, 1, 1), stream=stream)
