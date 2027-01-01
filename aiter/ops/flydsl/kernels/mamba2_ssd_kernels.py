# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL Mamba-2 SSD chunked kernels (RDNA WMMA, wave32).

* ``chunk_cumsum``   -- per-chunk log2 decay cumsum and dt, as ``[b, h, t]``.
* ``fwd_pass_state`` -- serial walk over chunks carrying the state in WMMA
  accumulators; stores each chunk's entry state and the final state. The
  backward reuses it for the reverse state-gradient walk.
* ``bwd_state`` / ``bwd_intra`` -- the per-chunk gradients, one workgroup per
  (chunk, group): the terms of the chunk states and the intra-chunk ones.
* ``compute_out``    -- fuses the carried-state term ``exp2(d_t) * C h^T``, the
  masked intra-chunk term ``(C B^T * L) (dt x)`` and ``D x`` without
  materialising the ``[chunk, chunk]`` matrix.

All matmuls are RDNA ``16x16x16`` bf16 WMMA (wave32, v8 f32 accumulator).
``_WmmaLayout`` holds the per-generation lane contract:

  gfx11 (RDNA3 / RDNA3.5), v16 operands:
    A / B : lane L carries row / column ``L % 16``, K = 0..15
    C / D : lane L, slot si holds ``D[2*si + L // 16][L % 16]``
  gfx120x (RDNA4), v8 operands:
    A / B : lane L carries row / column ``L % 16``, K = 8*(L // 16) .. +7
    C / D : lane L, slot si holds ``D[si + 8*(L // 16)][L % 16]``

Operands are chosen so every load is either contiguous per lane or coalesced
across lanes 0-15. ``compute_out`` builds its P operand from an accumulator of
``B C^T``: on gfx120x each lane already holds its operand, on gfx11 a single
``xor 16`` lane exchange replaces an LDS transpose. Only the strided x tile
(plus decay / dt) is staged in LDS.
"""

from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.kernels_common import LOG2E, pin_i32
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

WAVE = 32
TILE = 16  # WMMA M = N = K
MAX_THREADS = 1024  # per workgroup; compute_out runs one wave per 16 chunk tokens


def fwd_pass_state_lds_bytes(rm, rn, ks, wn=1):
    """LDS of one fwd_pass_state block: transposed x / B slabs, weights, scale."""
    sl = TILE * ks
    return (TILE * rm + TILE * rn * wn) * (sl + 8) * 2 + sl * 4 + 4


def fwd_pass_state_supported(rm, rn, ks, wn):
    """Every thread of the block loads whole 128-bit units of each slab."""
    sl, threads = TILE * ks, WAVE * wn
    return (sl * TILE * rm // 8) % threads == 0 and (
        sl * TILE * rn * wn // 8
    ) % threads == 0


def compute_out_lds_bytes(chunk_size, rp):
    """LDS of one compute_out block: transposed x tile, decay and dt."""
    return TILE * rp * (chunk_size + 8) * 2 + 2 * chunk_size * 4


@dataclass(frozen=True)
class _WmmaLayout:
    """Lane contract of the bf16 ``16x16x16`` WMMA on one RDNA generation."""

    op_k: int  # K elements one lane carries per operand

    @property
    def split_k(self):
        """The two half-waves carry different K halves (gfx120x), not both all 16."""
        return self.op_k < TILE

    def k0(self, hi):
        """First K index of the operand run carried by half-wave ``hi``."""
        return hi * self.op_k if self.split_k else 0

    def acc_row(self, si, hi):
        """Row of accumulator slot ``si`` in half-wave ``hi``."""
        return si + 8 * hi if self.split_k else 2 * si + hi


def wmma_layout(arch):
    if arch.startswith("gfx11"):
        return _WmmaLayout(op_k=16)
    if arch.startswith("gfx120"):
        return _WmmaLayout(op_k=8)
    raise ValueError(f"mamba2 kernels need RDNA3 / RDNA4 WMMA, got {arch}")


def _wmma(a_v, b_v, acc):
    """``acc += A @ B`` through FlyDSL's arch-dispatched bf16 WMMA atom."""
    atom = fx.make_mma_atom(fx.rocdl.WMMA(TILE, TILE, TILE, fx.BFloat16, fx.Float32))
    a_frag = fx.make_rmem_tensor(a_v.numel, fx.BFloat16)
    b_frag = fx.make_rmem_tensor(b_v.numel, fx.BFloat16)
    c_frag = fx.make_rmem_tensor(8, fx.Float32)
    a_frag.store(a_v)
    b_frag.store(b_v)
    c_frag.store(acc)
    fx.gemm(atom, c_frag, a_frag, b_frag, c_frag)
    return Vec(c_frag.load())


def _bf16_vec(vals):
    return Vec.from_elements([fx.Float32(v).to(fx.BFloat16) for v in vals], fx.BFloat16)


def _split_bf16(v):
    """fp32 -> bits of a bf16 high / low pair (in the upper halves of two words)
    whose sum keeps ~16 mantissa bits. Integer rounding: gfx11 has no bf16 convert."""
    top, half = fx.Uint32(0xFFFF0000), fx.Uint32(0x8000)
    hi = (fx.Float32(v).bitcast(fx.Uint32) + half) & top
    lo = (fx.Float32(v) - hi.bitcast(fx.Float32)).bitcast(fx.Uint32) + half
    return hi, lo & top


def _split_bf16_vec(vals):
    """fp32 values -> (high, low) bf16 vectors, see ``_split_bf16``."""
    pairs = [_split_bf16(v) for v in vals]

    def pack(words):
        return Vec.from_elements(
            [(words[k] >> 16) | words[k + 1] for k in range(0, len(words), 2)],
            fx.Uint32,
        ).bitcast(fx.BFloat16)

    return pack([hi for hi, _ in pairs]), pack([lo for _, lo in pairs])


def _k_run(W, own, hi):
    """Accumulator slot values -> this lane's operand K run over the same index."""
    if const_expr(W.split_k):
        return own
    other = [fx.Float32(v).shuffle_xor(16, WAVE) for v in own]
    is_lo = hi == 0
    vals = []
    for si in range_constexpr(8):
        vals.append(is_lo.select(own[si], other[si]))
        vals.append(is_lo.select(other[si], own[si]))
    return vals


def _row_run(W, own, hi):
    """Accumulator slot values -> the 8 contiguous rows from ``8 * hi``."""
    if const_expr(W.split_k):
        return own
    is_lo = hi == 0
    keep = [is_lo.select(own[k], own[k + 4]) for k in range(4)]
    got = [is_lo.select(own[k + 4], own[k]).shuffle_xor(16, WAVE) for k in range(4)]
    vals = []
    for k in range_constexpr(4):
        vals.append(is_lo.select(keep[k], got[k]))
        vals.append(is_lo.select(got[k], keep[k]))
    return vals


def _slot_vals(W, run, hi):
    """Operand K run -> its elements at the accumulator slot rows, as fp32."""
    if const_expr(W.split_k):
        return [fx.Float32(run[si]) for si in range_constexpr(8)]
    is_lo = hi == 0
    return [
        is_lo.select(fx.Float32(run[2 * si]), fx.Float32(run[2 * si + 1]))
        for si in range_constexpr(8)
    ]


def _col_sum(vals):
    """Sum of an accumulator column: its slots, then both half-waves."""
    tot = vals[0]
    for v in vals[1:]:
        tot = tot + v
    return tot + tot.shuffle_xor(16, WAVE)


def _row_sums(own, l16):
    """Sum accumulator rows over lanes 0-15 by recursive halving: lanes ``2 * si``
    and ``2 * si + 1`` end up with the sum of slot ``si``."""
    vals, bit = own, 8
    while len(vals) > 1:
        n = len(vals) // 2
        up = (l16 & bit) != 0
        vals = [
            up.select(vals[k + n], vals[k])
            + up.select(vals[k], vals[k + n]).shuffle_xor(bit, WAVE)
            for k in range(n)
        ]
        bit //= 2
    return vals[0] + vals[0].shuffle_xor(1, WAVE)


def _carried(state):
    """Loop-carried accumulators as a list; a lone loop result comes back bare."""
    return [Vec(v) for v in state] if isinstance(state, (list, tuple)) else [Vec(state)]


def _lds_base(storage_type):
    """Byte-addressed base of one SharedAllocator buffer (a plain pointer value, so
    it can cross scf control flow where the storage handle cannot)."""
    lds = fx.SharedAllocator().allocate(storage_type).peek()
    return fx.recast_iter(fx.Uint8, lds.buf.ptr)


def _lds_ptr(base, byte_off, elem):
    ptr_ty = fx.PointerType.get(elem.ir_type, fx.AddressSpace.Shared, elem.width // 8)
    return fx.recast_iter(ptr_ty, fx.add_offset(base, fx.make_int_tuple(byte_off)))


def _lds_load(base, byte_off, elem, n=1):
    v = Vec(
        fx.ptr_load(_lds_ptr(base, byte_off, elem), result_type=Vec.make_type(n, elem))
    )
    return v[0] if n == 1 else v


def _lds_store(base, byte_off, elem, val):
    if not isinstance(val, Vec):
        val = Vec.from_elements([val], elem)
    fx.ptr_store(val, _lds_ptr(base, byte_off, elem))


def _row_view(t):
    """bf16 buffer view addressed by element offset, read 8 elements (128 bits) at a time."""
    return ptr_buf_tensor(t, fx.BFloat16, unit_elems=8, unit_stride=1)


def _load_op(view, off, n):
    """``n`` (8 or 16) contiguous bf16 at element offset ``off`` (16-byte aligned),
    as 128-bit loads."""
    parts = [
        buf_copy_load(view, off + 8 * k, fx.BFloat16, unit_elems=8)
        for k in range(n // 8)
    ]
    return parts[0] if n == 8 else parts[0].shuffle(parts[1], list(range(16)))


def build_chunk_cumsum(num_heads, chunk_size, block_h):
    """dt[b, t, h] (f32) -> decay[b, h, t] (f32, log2 units) and dt_bht[b, h, t]."""
    H, L, BH = num_heads, chunk_size, block_h

    @flyc.kernel
    def chunk_cumsum_kernel(
        a: fx.Tensor,
        dt: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        num_tokens: Int32,
    ):
        a_r = ptr_buf_tensor(a, fx.Float32)
        dt_r = ptr_buf_tensor(dt, fx.Float32)
        dec_w = ptr_buf_tensor(decay, fx.Float32)
        dtw = ptr_buf_tensor(dt_bht, fx.Float32)

        chunk = fx.block_idx.x
        h = fx.block_idx.y * BH + fx.thread_idx.x
        batch = fx.block_idx.z
        if h < H:
            a_h = fx.Float32(a_r[h])
            t0 = chunk * L
            src = (batch * num_tokens + t0) * H + h
            dst = (batch * H + h) * num_tokens + t0
            acc = fx.Float32(0.0)
            for k in range_constexpr(L):
                dtk = fx.Float32(dt_r[src + k * H])
                acc = acc + a_h * dtk
                dec_w[dst + k] = acc * LOG2E
                dtw[dst + k] = dtk

    @flyc.jit
    def launch(
        a: fx.Tensor,
        dt: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        num_tokens: Int32,
        num_chunks: Int32,
        batch: Int32,
        stream: fx.Stream,
    ):
        chunk_cumsum_kernel(a, dt, decay, dt_bht, num_tokens).launch(
            grid=(fx.Int64(num_chunks), (H + BH - 1) // BH, fx.Int64(batch)),
            block=(BH, 1, 1),
            stream=stream,
        )

    return launch


def chunk_cumsum_staged_lds_bytes(num_heads, chunk_size, block_h):
    """LDS of one staged chunk_cumsum block: decay and dt rows of its heads."""
    return 2 * min(block_h, num_heads) * chunk_size * 4


def chunk_cumsum_staged_supported(num_heads, chunk_size, block_h):
    """The staged variant writes rows in block_h-wide stores."""
    return chunk_size % block_h == 0


def build_chunk_cumsum_staged(num_heads, chunk_size, block_h):
    """``build_chunk_cumsum`` with its outputs staged in LDS.

    Each thread still accumulates its head's cumsum in the same order, so the
    results are bitwise identical. Only the stores change: the direct kernel
    writes 4 bytes per step to ``H`` rows that are ``num_tokens * 4`` bytes
    apart, leaving partial cache lines that L2 evicts and re-reads once the rows
    stop fitting in it. Here the chunk is staged in LDS and every row is then
    written by the whole wave, ``block_h`` consecutive floats per store.
    """
    H, L, BH = num_heads, chunk_size, block_h
    assert chunk_cumsum_staged_supported(H, L, BH)
    ROWS = min(BH, H)  # heads handled per workgroup
    DT_OFF = ROWS * L * 4  # decay rows, then dt rows
    LDS_TOTAL = 2 * ROWS * L * 4
    assert LDS_TOTAL == chunk_cumsum_staged_lds_bytes(H, L, BH)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Uint8, LDS_TOTAL, 16]

    @flyc.kernel
    def chunk_cumsum_staged_kernel(
        a: fx.Tensor,
        dt: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        num_tokens: Int32,
    ):
        a_r = ptr_buf_tensor(a, fx.Float32)
        dt_r = ptr_buf_tensor(dt, fx.Float32)
        dec_w = ptr_buf_tensor(decay, fx.Float32)
        dtw = ptr_buf_tensor(dt_bht, fx.Float32)
        lds = _lds_base(SharedStorage)

        chunk = fx.block_idx.x
        lane = fx.thread_idx.x
        h0 = fx.block_idx.y * BH
        batch = fx.block_idx.z
        t0 = chunk * L

        # 1. One thread per head: the same serial cumsum as the direct kernel.
        h = h0 + lane
        if lane < ROWS:  # noqa: SIM102 (`and` on runtime values does not trace)
            if h < H:
                a_h = fx.Float32(a_r[h])
                src = (batch * num_tokens + t0) * H + h
                acc = fx.Float32(0.0)
                for k in range_constexpr(L):
                    dtk = fx.Float32(dt_r[src + k * H])
                    acc = acc + a_h * dtk
                    _lds_store(lds, (lane * L + k) * 4, fx.Float32, acc * LOG2E)
                    _lds_store(lds, DT_OFF + (lane * L + k) * 4, fx.Float32, dtk)
        gpu.barrier()

        # 2. The whole wave writes each row: BH consecutive floats per store.
        for r in range_constexpr(ROWS):
            if h0 + r < H:
                dst = (batch * H + h0 + r) * num_tokens + t0
                for j in range_constexpr(L // BH):
                    k = j * BH + lane
                    dec_w[dst + k] = _lds_load(lds, (r * L + k) * 4, fx.Float32)
                    dtw[dst + k] = _lds_load(lds, DT_OFF + (r * L + k) * 4, fx.Float32)

    @flyc.jit
    def launch(
        a: fx.Tensor,
        dt: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        num_tokens: Int32,
        num_chunks: Int32,
        batch: Int32,
        stream: fx.Stream,
    ):
        chunk_cumsum_staged_kernel(a, dt, decay, dt_bht, num_tokens).launch(
            grid=(fx.Int64(num_chunks), (H + BH - 1) // BH, fx.Int64(batch)),
            block=(BH, 1, 1),
            stream=stream,
        )

    return launch


def build_fwd_pass_state(
    arch,
    num_heads,
    num_groups,
    head_size,
    state_size,
    chunk_size,
    rm,
    rn,
    ks,
    backward=False,
    state_f32=False,
    wn=1,
    split=False,
):
    """Carry the state across chunks; one wave owns a (16*rm) x (16*rn) state tile
    of one (sequence, head), walking that sequence's chunks (``seq_chunks``).
    A block holds ``wn`` waves side by side along the state columns: they share
    the x slab (x is reread once per column tile, so this divides its traffic by
    ``wn``) and split the loading.

    ``backward`` runs the adjoint recurrence instead: chunks in reverse order,
    with ``x`` <- dout, ``b`` <- c and weights ``w[t] = exp2(d[t])``, giving the
    state gradient leaving each chunk and the initial-state gradient. Chunk
    states are stored in fp32 if ``state_f32``, else bf16; in fp32 mode the
    weighted operand ``B * w`` is fed as a bf16 high / low pair (two WMMAs), so
    the states keep fp32 accuracy instead of that of one bf16 rounding.

    ``split`` (with ``state_f32``) stores each chunk state as bf16 high / low
    pairs, ready to be WMMA operands of the backward kernels: ``hiddens_t`` is
    ``[N][P / 16][high 16, low 16]``, for products over P; the backward walk also
    writes ``hiddens`` as ``[P][N]`` words (high half on top), for products over N.

    The chunk loop is walked in slabs of ``16 * ks`` tokens (the GEMM K loop of
    ``x^T @ (B * w)``). Each slab's x and B tiles are staged into LDS transposed
    (token-contiguous, so a WMMA operand is two 128-bit LDS reads) with its
    weights ``w[t] = dt[t] * exp2(d_last - d[t])``. The next slab's global loads
    are issued into registers before the current slab's WMMAs and written to LDS
    after them -- the register-staged prefetch of FlyDSL's RDNA3 GEMM, standing
    in for load latency hints on this serial loop. ``ks`` trades LDS /
    prefetch registers (occupancy) against barriers per chunk; it is tuned.
    """
    H, G, P, N, L = num_heads, num_groups, head_size, state_size, chunk_size
    HPG = H // G
    W = wmma_layout(arch)
    OK = W.op_k
    SL = TILE * ks  # tokens per slab
    SPC = L // SL  # slabs per chunk
    THREADS = WAVE * wn
    W_PASSES = (SL + THREADS - 1) // THREADS
    BP, BN = TILE * rm, TILE * rn
    BNB = BN * wn  # state columns of the block
    STATE_ELEM = fx.Float32 if state_f32 else fx.BFloat16
    if split:
        STATE_ELEM = fx.Uint32
    assert P % BP == 0 and N % BNB == 0 and L % SL == 0
    assert fwd_pass_state_supported(rm, rn, ks, wn)

    # Transposed slab tiles xT[p][t] and bT[n][t]; rows padded by 8 elements.
    XS = SL + 8
    X_OFF = 0
    B_OFF = X_OFF + BP * XS * 2
    W_OFF = B_OFF + BNB * XS * 2
    SCALE_OFF = W_OFF + SL * 4
    LDS_TOTAL = SCALE_OFF + 4
    assert LDS_TOTAL == fwd_pass_state_lds_bytes(rm, rn, ks, wn)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Uint8, LDS_TOTAL, 16]

    @flyc.kernel
    def fwd_pass_state_kernel(
        x: fx.Tensor,
        b: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        init_state: fx.Tensor,
        hiddens: fx.Tensor,
        hiddens_t: fx.Tensor,
        final_state: fx.Tensor,
        seq_chunks: fx.Tensor,
        num_tokens: Int32,
    ):
        x_rows = _row_view(x)
        b_rows = _row_view(b)
        dec_r = ptr_buf_tensor(decay, fx.Float32)
        dt_r = ptr_buf_tensor(dt_bht, fx.Float32)
        init_r = ptr_buf_tensor(init_state, fx.Float32)
        hid_w = ptr_buf_tensor(hiddens, STATE_ELEM)
        hid_t_w = _row_view(hiddens_t)
        fin_w = ptr_buf_tensor(final_state, fx.Float32)
        seq_r = ptr_buf_tensor(seq_chunks, fx.Int32)
        lds = _lds_base(SharedStorage)

        tid = fx.thread_idx.x
        lane = tid % WAVE
        wave = tid // WAVE
        l16 = lane % 16
        hi = lane // 16
        p0 = fx.block_idx.x * BP
        nb0 = fx.block_idx.y * BNB  # the block's first state column
        n0 = nb0 + wave * BN  # this wave's
        seq = fx.block_idx.z // H
        h = fx.block_idx.z % H
        g = h // HPG
        # Tokens are one flat run of whole chunks; sequence ``seq`` owns chunks
        # seq_chunks[seq] .. seq_chunks[seq + 1] - 1.
        num_chunks = num_tokens // L
        c_first = fx.Int32(seq_r[seq])
        seq_chunk_count = fx.Int32(seq_r[seq + 1]) - c_first

        tok_base = h * num_tokens  # [h, t] row of decay / dt
        x_row = H * P
        b_row = G * N

        def chunk_of(it):
            c = it // SPC
            if const_expr(backward):
                c = seq_chunk_count - 1 - c
            return c_first + c

        def load_slab(it):
            """Global -> registers for slab ``it``: x / B tiles (128-bit), weights,
            and the state decay to apply before it (1 except on a chunk's first slab).
            """
            c, step = chunk_of(it), it % SPC
            # The views are not allocation-bounded: an empty sequence's prologue
            # load would address a chunk past either end. Its values go unused.
            c = (c < num_chunks).select(c, num_chunks - 1)
            c = (c < 0).select(fx.Int32(0), c)
            t0 = c * L + step * SL
            row0 = t0
            xv = []
            for k in range_constexpr(SL * BP // (8 * THREADS)):
                u = tid + k * THREADS
                off = (row0 + u // (BP // 8)) * x_row + h * P + p0 + u % (BP // 8) * 8
                xv.append(buf_copy_load(x_rows, off, fx.BFloat16, unit_elems=8))
            bv = []
            for k in range_constexpr(SL * BNB // (8 * THREADS)):
                u = tid + k * THREADS
                off = (
                    (row0 + u // (BNB // 8)) * b_row + g * N + nb0 + u % (BNB // 8) * 8
                )
                bv.append(buf_copy_load(b_rows, off, fx.BFloat16, unit_elems=8))
            d_last = fx.Float32(dec_r[tok_base + c * L + L - 1])
            w = []
            for k in range_constexpr(W_PASSES):
                t = (
                    tok_base + t0 + (tid + k * THREADS) % SL
                )  # wrapped lanes are not stored
                if const_expr(backward):
                    w.append(fx.Float32(dec_r[t]).exp2())
                else:
                    w.append(
                        fx.Float32(dt_r[t]) * (d_last - fx.Float32(dec_r[t])).exp2()
                    )
            scale = (step == 0).select(d_last.exp2(), fx.Float32(1.0))
            return xv, bv, w, scale

        def store_slab(xv, bv, w, scale):
            """Registers -> LDS, transposing x and B to token-contiguous rows."""
            for k in range_constexpr(len(xv)):
                u = tid + k * THREADS
                s, pc = u // (BP // 8), u % (BP // 8) * 8
                for e in range_constexpr(8):
                    _lds_store(
                        lds, X_OFF + ((pc + e) * XS + s) * 2, fx.BFloat16, xv[k][e]
                    )
            for k in range_constexpr(len(bv)):
                u = tid + k * THREADS
                s, nc = u // (BNB // 8), u % (BNB // 8) * 8
                for e in range_constexpr(8):
                    _lds_store(
                        lds, B_OFF + ((nc + e) * XS + s) * 2, fx.BFloat16, bv[k][e]
                    )
            for k in range_constexpr(W_PASSES):
                if tid + k * THREADS < SL:
                    _lds_store(lds, W_OFF + (tid + k * THREADS) * 4, fx.Float32, w[k])
            if tid == 0:
                _lds_store(lds, SCALE_OFF, fx.Float32, scale)

        # Accumulator element (i, j, si) is state[p0 + 16*i + acc_row(si), n0 + 16*j + l16].
        def state_off(i, j, si):
            return lane_off + const_off(i, j, si)

        # acc_row is linear in (si, hi), so an offset is a per-lane part plus a
        # compile-time constant. Wide tiles pin the per-lane part to a
        # loop-varying value: otherwise all rm * rn * 8 offsets are hoisted out
        # of the chunk loop and spill (64x64: 772 bytes of scratch). Small tiles
        # keep the hoisted offsets, which fit and measured faster.
        def pin(value, dep):
            return pin_i32(value, dep) if const_expr(rm * rn >= 8) else value

        lane_off = (p0 + W.acc_row(0, hi)) * N + n0 + l16

        def const_off(i, j, si):
            return (TILE * i + W.acc_row(si, 0)) * N + TILE * j

        state_base = (seq * H + h) * (P * N)
        accs = []
        for i in range_constexpr(rm):
            for j in range_constexpr(rn):
                accs.append(
                    Vec.from_elements(
                        [
                            fx.Float32(init_r[state_base + state_off(i, j, si)])
                            for si in range_constexpr(8)
                        ],
                        fx.Float32,
                    )
                )

        def store_split(i, j, acc, hid_base, base):
            vals = [fx.Float32(acc[si]) for si in range_constexpr(8)]
            if const_expr(backward):
                for si in range_constexpr(8):
                    v_hi, v_lo = _split_bf16(vals[si])
                    hid_w[base + const_off(i, j, si)] = v_hi | (v_lo >> 16)
            off = (hid_base + (n0 + TILE * j + l16) * P + p0 + TILE * i) * 2 + 8 * hi
            for k, v in enumerate(_split_bf16_vec(_row_run(W, vals, hi))):
                buf_copy_store(hid_t_w, off + TILE * k, v, fx.BFloat16, unit_elems=8)

        num_slabs = seq_chunk_count * SPC
        store_slab(*load_slab(fx.Int32(0)))
        gpu.barrier()

        for it_iv, state in range(0, num_slabs, 1, init=accs):
            it = fx.Int32(it_iv)
            s_accs = _carried(state)
            if it % SPC == 0:
                # State entering the chunk (leaving it, for backward).
                hid_base = (h * num_chunks + chunk_of(it)) * (P * N)
                base = pin(hid_base + lane_off, it)
                for i in range_constexpr(rm):
                    for j in range_constexpr(rn):
                        acc = s_accs[i * rn + j]
                        if const_expr(split):
                            store_split(i, j, acc, hid_base, base)
                            continue
                        for si in range_constexpr(8):
                            hid_w[base + const_off(i, j, si)] = fx.Float32(acc[si]).to(
                                STATE_ELEM
                            )

            # Prefetch the next slab (the last iteration reloads its own, harmlessly).
            nxt = load_slab((it + 1 < num_slabs).select(it + 1, it))

            scale = _lds_load(lds, SCALE_OFF, fx.Float32)
            s_accs = [acc * Vec.filled(8, scale, fx.Float32) for acc in s_accs]
            for kk in range_constexpr(ks):
                t0 = TILE * kk + W.k0(hi)  # this lane's K (token) run
                wv = _lds_load(lds, W_OFF + t0 * 4, fx.Float32, OK)
                a_ops = [
                    _lds_load(
                        lds, X_OFF + ((TILE * i + l16) * XS + t0) * 2, fx.BFloat16, OK
                    )
                    for i in range_constexpr(rm)
                ]
                b_ops = []
                for j in range_constexpr(rn):
                    b_raw = _lds_load(
                        lds,
                        B_OFF + ((wave * BN + TILE * j + l16) * XS + t0) * 2,
                        fx.BFloat16,
                        OK,
                    )
                    bw = [fx.Float32(b_raw[k]) * wv[k] for k in range_constexpr(OK)]
                    b_hi = _bf16_vec(bw)
                    if const_expr(state_f32):
                        # x / dout are exact bf16; split B * w into two bf16
                        # terms so the fp32 state is not limited by its rounding.
                        b_lo = _bf16_vec(
                            [bw[k] - fx.Float32(b_hi[k]) for k in range_constexpr(OK)]
                        )
                        b_ops.append((b_hi, b_lo))
                    else:
                        b_ops.append((b_hi,))
                for i in range_constexpr(rm):
                    for j in range_constexpr(rn):
                        for b_op in b_ops[j]:
                            s_accs[i * rn + j] = _wmma(
                                a_ops[i], b_op, s_accs[i * rn + j]
                            )

            gpu.barrier()
            store_slab(*nxt)
            gpu.barrier()
            results = yield s_accs

        final = _carried(results)
        base = pin(state_base + lane_off, fx.Float32(final[0][0]).bitcast(fx.Int32))
        for i in range_constexpr(rm):
            for j in range_constexpr(rn):
                acc = final[i * rn + j]
                for si in range_constexpr(8):
                    fin_w[base + const_off(i, j, si)] = fx.Float32(acc[si])

    @flyc.jit
    def launch(
        x: fx.Tensor,
        b: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        init_state: fx.Tensor,
        hiddens: fx.Tensor,
        hiddens_t: fx.Tensor,
        final_state: fx.Tensor,
        seq_chunks: fx.Tensor,
        num_tokens: Int32,
        num_seqs: Int32,
        stream: fx.Stream,
    ):
        fwd_pass_state_kernel(
            x,
            b,
            decay,
            dt_bht,
            init_state,
            hiddens,
            hiddens_t,
            final_state,
            seq_chunks,
            num_tokens,
        ).launch(
            grid=(P // BP, N // BNB, fx.Int64(num_seqs * H)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def build_compute_out(
    arch, num_heads, num_groups, head_size, state_size, chunk_size, rp, ku, persistent
):
    """One block per (chunk, p-tile, batch*head); wave w owns token rows 16w..16w+15.

    Only the strided x tile (transposed) and decay / dt are staged in LDS; B, C
    and the state rows are contiguous 128-bit global reads (staging B costs more
    occupancy than it saves). ``persistent`` launches a fixed grid that strides
    over the heads-fastest tiles.
    """
    H, G, P, N, L = num_heads, num_groups, head_size, state_size, chunk_size
    HPG = H // G
    W = wmma_layout(arch)
    OK = W.op_k
    NWAVES = L // TILE
    THREADS = NWAVES * WAVE
    NK = N // TILE
    BP = TILE * rp
    NPT = P // BP  # p tiles per head
    KU = ku  # state tiles per K-loop trip; KU == NK is fully unrolled
    assert P % BP == 0 and N % TILE == 0 and L % TILE == 0 and NK % KU == 0

    # LDS rows are padded by 8 elements (16 bytes) to spread banks while
    # keeping every 16-element operand read 16-byte aligned.
    XS = L + 8
    X_OFF = 0
    DEC_OFF = X_OFF + BP * XS * 2
    DT_OFF = DEC_OFF + L * 4
    LDS_TOTAL = DT_OFF + L * 4
    assert LDS_TOTAL == compute_out_lds_bytes(L, rp)
    assert THREADS <= MAX_THREADS

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Uint8, LDS_TOTAL, 16]

    @flyc.kernel
    def compute_out_kernel(
        x: fx.Tensor,
        b: fx.Tensor,
        c: fx.Tensor,
        d: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        hiddens: fx.Tensor,
        out: fx.Tensor,
        num_tokens: Int32,
        batch_size: Int32,
        num_programs: Int32,
    ):
        x_rows = _row_view(x)
        b_rows = _row_view(b)
        c_rows = _row_view(c)
        hid_rows = _row_view(hiddens)
        d_r = ptr_buf_tensor(d, fx.Float32)
        dec_r = ptr_buf_tensor(decay, fx.Float32)
        dt_r = ptr_buf_tensor(dt_bht, fx.Float32)
        out_w = ptr_buf_tensor(out, fx.BFloat16)
        lds = _lds_base(SharedStorage)

        tid = fx.thread_idx.x
        wave = tid // WAVE
        lane = tid % WAVE
        l16 = lane % 16
        hi = lane // 16
        num_chunks = num_tokens // L

        @flyc.jit
        def process_tile(tile):
            # Heads vary fastest: concurrent tiles are
            # the heads of one (batch, chunk), which share its B / C rows in L2.
            h = tile % H
            rest = tile // H
            p0 = rest % NPT * BP
            rest = rest // NPT
            chunk = rest % num_chunks
            batch = rest // num_chunks
            bh = batch * H + h
            g = h // HPG

            t_chunk = chunk * L
            tok_base = bh * num_tokens + t_chunk  # into decay / dt [b, h, t]
            x_row = H * P
            bc_row = G * N
            bc_chunk = (batch * num_tokens + t_chunk) * bc_row + g * N
            x_chunk = (batch * num_tokens + t_chunk) * x_row + h * P

            # ---- stage the chunk into LDS ----
            for k in range_constexpr(BP // 16):  # x tile, written transposed: xT[p][s]
                u = tid + k * THREADS
                s = u // (BP // 8)
                pc = u % (BP // 8) * 8
                v = buf_copy_load(
                    x_rows, x_chunk + s * x_row + p0 + pc, fx.BFloat16, unit_elems=8
                )
                for j in range_constexpr(8):
                    _lds_store(lds, X_OFF + ((pc + j) * XS + s) * 2, fx.BFloat16, v[j])
            if tid < L:
                _lds_store(
                    lds,
                    DEC_OFF + tid * 4,
                    fx.Float32,
                    fx.Float32(dec_r[tok_base + tid]),
                )
                _lds_store(
                    lds, DT_OFF + tid * 4, fx.Float32, fx.Float32(dt_r[tok_base + tid])
                )
            gpu.barrier()

            k0 = W.k0(hi)  # this lane's K run within a 16-wide tile

            def c_op(kn):
                return _load_op(c_rows, c_base + TILE * kn + k0, OK)

            # A-operand row of this lane: token t_a = 16*wave + l16 of the chunk.
            t_a = TILE * wave + l16
            d_ta = _lds_load(lds, DEC_OFF + t_a * 4, fx.Float32)
            c_base = bc_chunk + t_a * bc_row

            # Carried-state term: (exp2(d_t) * C) @ h^T, h = chunk-entry state [P, N].
            hid_base = (bh * num_chunks + chunk) * (P * N)
            exp_dt = d_ta.exp2()
            # The K loops over state tiles run at runtime, KU tiles per trip:
            # fully unrolling a large state hoists every operand load and
            # spills. KU is tuned.
            accs = [Vec.filled(8, 0.0, fx.Float32) for _ in range_constexpr(rp)]
            for kb, state in range(0, NK // KU, 1, init=accs):
                k_accs = _carried(state)
                for u in range_constexpr(KU):
                    kn = fx.Int32(kb) * KU + u
                    c_kn = c_op(kn)
                    a_op = _bf16_vec(
                        [fx.Float32(c_kn[k]) * exp_dt for k in range_constexpr(OK)]
                    )
                    for i in range_constexpr(rp):
                        h_op = _load_op(
                            hid_rows,
                            hid_base + (p0 + TILE * i + l16) * N + TILE * kn + k0,
                            OK,
                        )
                        k_accs[i] = _wmma(a_op, h_op, k_accs[i])
                k_results = yield k_accs
            accs = _carried(k_results)

            # Intra-chunk term over source tiles s <= t (causal, so tiles 0..wave).
            for st_iv, state in range(0, wave + 1, 1, init=accs):
                s_accs = _carried(state)
                s0 = fx.Int32(st_iv) * TILE
                # S^T[s, t] = B[s] . C[t]: A = B rows (lane row s0 + l16), B = C rows (lane col t_a).
                b_base = bc_chunk + (s0 + l16) * bc_row
                for kb, s_state in range(
                    0, NK // KU, 1, init=[Vec.filled(8, 0.0, fx.Float32)]
                ):
                    sT = _carried(s_state)[0]
                    for u in range_constexpr(KU):
                        kn = fx.Int32(kb) * KU + u
                        b_op = _load_op(b_rows, b_base + TILE * kn + k0, OK)
                        sT = _wmma(b_op, c_op(kn), sT)
                    s_results = yield [sT]
                sT = _carried(s_results)[0]
                # Slot si holds source s = s0 + acc_row(si) for target t_a.
                own = []
                for si in range_constexpr(8):
                    s = s0 + W.acc_row(si, hi)
                    d_s = _lds_load(lds, DEC_OFF + s * 4, fx.Float32)
                    dt_s = _lds_load(lds, DT_OFF + s * 4, fx.Float32)
                    expo = (s <= t_a).select(d_ta - d_s, fx.Float32(float("-inf")))
                    own.append(fx.Float32(sT[si]) * expo.exp2() * dt_s)
                if const_expr(W.split_k):
                    # Slots si are sources s0 + k0 + si: already this lane's A run.
                    p_op = _bf16_vec(own)
                else:
                    # P[t_a, s0 + k]: even k from the hi == 0 half, odd k from hi == 1.
                    other = [v.shuffle_xor(16, WAVE) for v in own]
                    is_lo = hi == 0
                    p_vals = []
                    for si in range_constexpr(8):
                        p_vals.append(is_lo.select(own[si], other[si]))
                        p_vals.append(is_lo.select(other[si], own[si]))
                    p_op = _bf16_vec(p_vals)
                for i in range_constexpr(rp):
                    x_op = _lds_load(
                        lds,
                        X_OFF + ((TILE * i + l16) * XS + s0 + k0) * 2,
                        fx.BFloat16,
                        OK,
                    )
                    s_accs[i] = _wmma(p_op, x_op, s_accs[i])
                results = yield s_accs

            d_h = fx.Float32(d_r[h])
            for i in range_constexpr(rp):
                acc = _carried(results)[i]
                for si in range_constexpr(8):
                    t = TILE * wave + W.acc_row(si, hi)
                    x_t = _lds_load(
                        lds, X_OFF + ((TILE * i + l16) * XS + t) * 2, fx.BFloat16
                    )
                    y = fx.Float32(acc[si]) + d_h * fx.Float32(x_t)
                    out_w[x_chunk + t * x_row + p0 + TILE * i + l16] = y.to(fx.BFloat16)

        if const_expr(persistent):
            num_tiles = batch_size * num_chunks * NPT * H
            for tile in range(fx.block_idx.x, num_tiles, num_programs):
                process_tile(fx.Int32(tile))
                gpu.barrier()  # the next tile restages LDS
        else:
            process_tile(fx.Int32(fx.block_idx.x))

    @flyc.jit
    def launch(
        x: fx.Tensor,
        b: fx.Tensor,
        c: fx.Tensor,
        d: fx.Tensor,
        decay: fx.Tensor,
        dt_bht: fx.Tensor,
        hiddens: fx.Tensor,
        out: fx.Tensor,
        num_tokens: Int32,
        batch: Int32,
        num_programs: Int32,
        stream: fx.Stream,
    ):
        compute_out_kernel(
            x, b, c, d, decay, dt_bht, hiddens, out, num_tokens, batch, num_programs
        ).launch(
            grid=(fx.Int64(num_programs), 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def build_bwd_state(arch, num_heads, num_groups, head_size, state_size, chunk_size):
    """Backward terms of the chunk states, for one (chunk, group, 16 state columns);
    a wave owns 16 tokens and walks the group's heads.

    With h / dh the state and state gradient entering a chunk, per head:
    u = x dh, v = dout h (products over P). Summed over the group's heads in the
    accumulators: ``db = sum u * w_b``, ``dc = sum v * exp2(d)``, where
    ``w_b[s] = dt[s] * exp2(d_last - d[s])``. Per head: ``vc[t] = exp2(d_t) *
    (v . C)_t`` and ``hdot = exp2(d_last) * <h, dh>``, as partial sums over the
    state columns (and waves, for ``hdot``) of this block.
    """
    H, G, P, N, L = num_heads, num_groups, head_size, state_size, chunk_size
    HPG = H // G
    W = wmma_layout(arch)
    OK = W.op_k
    NW, NP = L // TILE, P // TILE
    THREADS = NW * WAVE
    assert P % TILE == 0 and N % TILE == 0 and L % TILE == 0 and THREADS <= MAX_THREADS

    @flyc.kernel
    def bwd_state_kernel(
        x: fx.Tensor,
        dout: fx.Tensor,
        c: fx.Tensor,
        decay: fx.Tensor,
        dt_ht: fx.Tensor,
        hid_t: fx.Tensor,
        dhid_t: fx.Tensor,
        db: fx.Tensor,  # fp32 [T, G, N]
        dc: fx.Tensor,  # fp32 [T, G, N]
        vc: fx.Tensor,  # fp32 [N / 16, H, T]
        hdot: fx.Tensor,  # fp32 [N / 16, NW, H, chunks]
        num_tokens: Int32,
    ):
        x_rows, do_rows, c_rows = _row_view(x), _row_view(dout), _row_view(c)
        hid_rows, dhid_rows = _row_view(hid_t), _row_view(dhid_t)
        dec_r = ptr_buf_tensor(decay, fx.Float32)
        dt_r = ptr_buf_tensor(dt_ht, fx.Float32)
        db_w = ptr_buf_tensor(db, fx.Float32)
        dc_w = ptr_buf_tensor(dc, fx.Float32)
        vc_w = ptr_buf_tensor(vc, fx.Float32)
        hdot_w = ptr_buf_tensor(hdot, fx.Float32)

        tid = fx.thread_idx.x
        wave, lane = tid // WAVE, tid % WAVE
        l16, hi = lane % 16, lane // 16
        k0 = W.k0(hi)
        # Column blocks vary fastest: those of a chunk read the same x / dout rows.
        nblk, g, chunk = fx.block_idx.x, fx.block_idx.y, fx.block_idx.z
        num_chunks = num_tokens // L
        t_chunk = chunk * L
        t = TILE * wave + l16  # this lane's token
        bc_off = ((t_chunk + t) * G + g) * N + TILE * nblk
        c_slot = _slot_vals(W, _load_op(c_rows, bc_off + k0, OK), hi)

        def state_ops(view, base, kp):
            """High / low K runs (over P) of state column 16 * nblk + l16."""
            off = base + ((TILE * nblk + l16) * P + TILE * kp) * 2 + k0
            return _load_op(view, off, OK), _load_op(view, off + TILE, OK)

        zero = Vec.filled(8, 0.0, fx.Float32)
        for hh, state in range(0, HPG, 1, init=[zero, zero]):
            db_acc, dc_acc = _carried(state)
            h = g * HPG + fx.Int32(hh)
            tok_base = h * num_tokens + t_chunk
            hid_base = (h * num_chunks + chunk) * (2 * P * N)
            x_off = ((t_chunk + t) * H + h) * P + k0
            # Loaded here, not at their use: waiting on them there would stall.
            d_last = fx.Float32(dec_r[tok_base + L - 1])
            d_t = fx.Float32(dec_r[tok_base + t])
            dt_t = fx.Float32(dt_r[tok_base + t])

            u, v = zero, zero  # slots: state columns, lanes: tokens
            for kp in range_constexpr(NP):
                x_op = _load_op(x_rows, x_off + TILE * kp, OK)
                for s_op in state_ops(dhid_rows, hid_base, kp):
                    u = _wmma(s_op, x_op, u)
                do_op = _load_op(do_rows, x_off + TILE * kp, OK)
                for s_op in state_ops(hid_rows, hid_base, kp):
                    v = _wmma(s_op, do_op, v)

            w_b = dt_t * (d_last - d_t).exp2()
            e_d = d_t.exp2()
            db_acc = db_acc + u * Vec.filled(8, w_b, fx.Float32)
            dc_acc = dc_acc + v * Vec.filled(8, e_d, fx.Float32)
            vc_t = _col_sum([fx.Float32(v[si]) * c_slot[si] for si in range(8)])
            if hi == 0:
                off = nblk * (H * num_tokens) + tok_base + t
                buf_copy_store(vc_w, off, vc_t * e_d, fx.Float32)

            # <h, dh>: the waves split the P tiles, whose rows they just read.
            dot0 = Vec.filled(1, 0.0, fx.Float32)
            for kp_iv, dot_state in range(wave, NP, NW, init=[dot0]):
                dot = fx.Float32(_carried(dot_state)[0][0])
                h_hi, h_lo = state_ops(hid_rows, hid_base, fx.Int32(kp_iv))
                g_hi, g_lo = state_ops(dhid_rows, hid_base, fx.Int32(kp_iv))
                for k in range_constexpr(OK):
                    h_v = fx.Float32(h_hi[k]) + fx.Float32(h_lo[k])
                    g_v = fx.Float32(g_hi[k]) + fx.Float32(g_lo[k])
                    dot = dot + h_v * g_v
                dots = yield [Vec.from_elements([dot], fx.Float32)]
            dot = fx.Float32(_carried(dots)[0][0])
            # gfx11 half-waves hold the same 16 columns and K runs: sum one of them.
            for bit in (1, 2, 4, 8) + ((16,) if W.split_k else ()):
                dot = dot + dot.shuffle_xor(bit, WAVE)
            if lane == 0:
                off = ((nblk * NW + wave) * H + h) * num_chunks + chunk
                buf_copy_store(hdot_w, off, dot * d_last.exp2(), fx.Float32)
            results = yield [db_acc, dc_acc]

        db_acc, dc_acc = _carried(results)
        for si in range_constexpr(8):
            db_w[bc_off + W.acc_row(si, hi)] = fx.Float32(db_acc[si])
            dc_w[bc_off + W.acc_row(si, hi)] = fx.Float32(dc_acc[si])

    @flyc.jit
    def launch(
        x: fx.Tensor,
        dout: fx.Tensor,
        c: fx.Tensor,
        decay: fx.Tensor,
        dt_ht: fx.Tensor,
        hid_t: fx.Tensor,
        dhid_t: fx.Tensor,
        db: fx.Tensor,
        dc: fx.Tensor,
        vc: fx.Tensor,
        hdot: fx.Tensor,
        num_tokens: Int32,
        num_chunks: Int32,
        stream: fx.Stream,
    ):
        bwd_state_kernel(
            x, dout, c, decay, dt_ht, hid_t, dhid_t, db, dc, vc, hdot, num_tokens
        ).launch(
            grid=(N // TILE, G, fx.Int64(num_chunks)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def bwd_intra_lds_bytes(head_size, chunk_size):
    """LDS of a bwd_intra block: dout^T, the head-summed dcb^T, m's row partials,
    decay and dt."""
    L = chunk_size
    return head_size * (L + 8) * 2 + L * (L + 4) * 4 + (L // TILE) * L * 4 + 2 * L * 4


def build_bwd_intra(arch, num_heads, num_groups, head_size, state_size, chunk_size):
    """Intra-chunk backward of one (chunk, group); a wave owns 16 source tokens s
    and walks the group's heads.

    With cb = C B^T (group-level, an input), hm = dout x^T and seg[t, s] =
    exp2(d_t - d_s) for s <= t, per head:
      y = B dh^T, z_s = sum_t (cb * seg)[t, s] dout_t
      dx_s = D dout_s + dt_s z_s + w_b[s] y_s
      r_s = sum_t (cb * seg * hm)[t, s],  q_s = exp2(d_last - d_s) x_s . y_s
      m_row[t] = sum_s dt_s (cb * seg * hm)[t, s],  diag_t = hm[t, t]
    and, summed over the group's heads, dcb = hm * dt_s * seg.

    Accumulators carry the source token on the lanes, so per-source factors are
    one scalar per lane and the sums over P or t stay within a lane pair.
    """
    H, G, P, N, L = num_heads, num_groups, head_size, state_size, chunk_size
    HPG = H // G
    W = wmma_layout(arch)
    OK = W.op_k
    NW, NP, NN = L // TILE, P // TILE, N // TILE
    THREADS = NW * WAVE
    assert P % TILE == 0 and N % TILE == 0 and L % TILE == 0 and THREADS <= MAX_THREADS

    XS, DS = L + 8, L + 4  # padded LDS rows
    DCB_OFF = P * XS * 2  # after dout^T [P][t]
    ROW_OFF = DCB_OFF + L * DS * 4
    DEC_OFF = ROW_OFF + NW * L * 4
    DT_OFF = DEC_OFF + L * 4
    LDS_TOTAL = DT_OFF + L * 4
    assert LDS_TOTAL == bwd_intra_lds_bytes(P, L)

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Uint8, LDS_TOTAL, 16]

    @flyc.kernel
    def bwd_intra_kernel(
        x: fx.Tensor,
        dout: fx.Tensor,
        b: fx.Tensor,
        d: fx.Tensor,
        cb_t: fx.Tensor,  # fp32 [G, chunks, s, t]
        decay: fx.Tensor,
        dt_ht: fx.Tensor,
        dhid: fx.Tensor,
        dx: fx.Tensor,
        dcb_t: fx.Tensor,  # fp32 [G, chunks, s, t]
        r: fx.Tensor,  # fp32 [H, T], as q, m_row and diag
        q: fx.Tensor,
        m_row: fx.Tensor,
        diag: fx.Tensor,
        num_tokens: Int32,
    ):
        x_rows, do_rows, b_rows = _row_view(x), _row_view(dout), _row_view(b)
        dhid_rows, dx_rows = _row_view(dhid), _row_view(dx)
        d_r = ptr_buf_tensor(d, fx.Float32)
        cb_r = ptr_buf_tensor(cb_t, fx.Float32)
        dec_r = ptr_buf_tensor(decay, fx.Float32)
        dt_r = ptr_buf_tensor(dt_ht, fx.Float32)
        dcb_w = ptr_buf_tensor(dcb_t, fx.Float32)
        r_w = ptr_buf_tensor(r, fx.Float32)
        q_w = ptr_buf_tensor(q, fx.Float32)
        m_w = ptr_buf_tensor(m_row, fx.Float32)
        diag_w = ptr_buf_tensor(diag, fx.Float32)
        lds = _lds_base(SharedStorage)

        tid = fx.thread_idx.x
        wave, lane = tid // WAVE, tid % WAVE
        l16, hi = lane % 16, lane // 16
        k0 = W.k0(hi)
        chunk, g = fx.block_idx.x, fx.block_idx.y
        num_chunks = num_tokens // L
        t_chunk = chunk * L
        s = TILE * wave + l16  # this lane's source token
        b_off = ((t_chunk + s) * G + g) * N + k0
        cc_base = (g * num_chunks + chunk) * (L * L)

        for k in range_constexpr(L * L // THREADS):
            u = tid + k * THREADS
            _lds_store(
                lds,
                DCB_OFF + (u // L * DS + u % L) * 4,
                fx.Float32,
                fx.Float32(0.0),
            )

        for hh in range(0, HPG, 1):
            h = g * HPG + fx.Int32(hh)
            tok_base = h * num_tokens + t_chunk
            x_chunk = (t_chunk * H + h) * P
            for k in range_constexpr(L * P // 8 // THREADS):
                u = tid + k * THREADS
                t, col = u // (P // 8), u % (P // 8) * 8
                v = buf_copy_load(
                    do_rows, x_chunk + t * (H * P) + col, fx.BFloat16, unit_elems=8
                )
                for e in range_constexpr(8):
                    _lds_store(lds, ((col + e) * XS + t) * 2, fx.BFloat16, v[e])
            if tid < L:
                for off, view in ((DEC_OFF, dec_r), (DT_OFF, dt_r)):
                    _lds_store(
                        lds,
                        off + tid * 4,
                        fx.Float32,
                        fx.Float32(view[tok_base + tid]),
                    )
            gpu.barrier()

            d_s = _lds_load(lds, DEC_OFF + s * 4, fx.Float32)
            dt_s = _lds_load(lds, DT_OFF + s * 4, fx.Float32)
            d_last = _lds_load(lds, DEC_OFF + (L - 1) * 4, fx.Float32)
            to_last = (d_last - d_s).exp2()
            x_off = x_chunk + s * (H * P)
            x_ops = [
                _load_op(x_rows, x_off + TILE * i + k0, OK) for i in range_constexpr(NP)
            ]

            # y^T[p, s]: rows p of dh against this lane's B row, over N.
            zero = [Vec.filled(8, 0.0, fx.Float32) for _ in range_constexpr(NP)]
            dh_base = (h * num_chunks + chunk) * (P * N)
            for kn_iv, y_state in range(0, NN, 1, init=zero):
                y = _carried(y_state)
                kn = fx.Int32(kn_iv)
                b_op = _load_op(b_rows, b_off + TILE * kn, OK)
                for i in range_constexpr(NP):
                    off = (dh_base + (TILE * i + l16) * N + TILE * kn + k0) * 2
                    words = [
                        buf_copy_load(dhid_rows, off + 8 * k, fx.BFloat16, unit_elems=8)
                        for k in range_constexpr(OK // 4)
                    ]
                    for part in (1, 0):  # high, low halves
                        half = [
                            words[2 * k].shuffle(
                                words[2 * k + 1], [part + 2 * e for e in range(8)]
                            )
                            for k in range(OK // 8)
                        ]
                        op = (
                            half[0]
                            if OK == 8
                            else half[0].shuffle(half[1], list(range(16)))
                        )
                        y[i] = _wmma(op, b_op, y[i])
                y_results = yield y
            y = _carried(y_results)
            xy = []
            for i in range_constexpr(NP):
                xv = _slot_vals(W, x_ops[i], hi)
                xy += [xv[si] * fx.Float32(y[i][si]) for si in range_constexpr(8)]
            q_s = _col_sum(xy) * to_last
            if hi == 0:
                buf_copy_store(q_w, tok_base + s, q_s, fx.Float32)

            # Target tiles t >= s: hm, cb and dcb with t on the slots.
            init = zero + [Vec.filled(1, 0.0, fx.Float32)]
            for jt, t_state in range(wave, NW, 1, init=init):
                z = _carried(t_state)
                r_s = fx.Float32(z[NP][0])
                t0 = fx.Int32(jt) * TILE
                hm = Vec.filled(8, 0.0, fx.Float32)
                for i in range_constexpr(NP):
                    off = x_chunk + (t0 + l16) * (H * P) + TILE * i + k0
                    hm = _wmma(_load_op(do_rows, off, OK), x_ops[i], hm)
                cbs, ms = [], []
                for si in range_constexpr(8):
                    t = t0 + W.acc_row(si, hi)
                    d_t = _lds_load(lds, DEC_OFF + t * 4, fx.Float32)
                    expo = (t >= s).select(d_t - d_s, fx.Float32(float("-inf")))
                    seg = expo.exp2()
                    hm_v = fx.Float32(hm[si])
                    cb = fx.Float32(cb_r[cc_base + s * L + t]) * seg
                    cbs.append(cb)
                    ms.append(cb * hm_v)
                    off = DCB_OFF + (s * DS + t) * 4
                    acc = _lds_load(lds, off, fx.Float32)
                    _lds_store(lds, off, fx.Float32, acc + hm_v * seg * dt_s)
                    if t == s:
                        buf_copy_store(diag_w, tok_base + t, hm_v, fx.Float32)
                r_s = r_s + _col_sum(ms)
                m_t = _row_sums([m * dt_s for m in ms], l16)
                if l16 % 2 == 0:
                    t = t0 + W.acc_row(l16 // 2, hi)
                    _lds_store(lds, ROW_OFF + (wave * L + t) * 4, fx.Float32, m_t)
                cb_ops = _split_bf16_vec(_k_run(W, cbs, hi))
                for i in range_constexpr(NP):
                    do_op = _lds_load(
                        lds, ((TILE * i + l16) * XS + t0 + k0) * 2, fx.BFloat16, OK
                    )
                    for cb_op in cb_ops:
                        z[i] = _wmma(do_op, cb_op, z[i])
                z[NP] = Vec.from_elements([r_s], fx.Float32)
                t_results = yield z
            z = _carried(t_results)
            if hi == 0:
                buf_copy_store(r_w, tok_base + s, fx.Float32(z[NP][0]), fx.Float32)

            d_h = fx.Float32(d_r[h])
            w_b = dt_s * to_last
            for i in range_constexpr(NP):
                vals = [
                    fx.Float32(z[i][si]) * dt_s + fx.Float32(y[i][si]) * w_b
                    for si in range_constexpr(8)
                ]
                run = _row_run(W, vals, hi)
                off = x_off + TILE * i + 8 * hi
                do_v = buf_copy_load(do_rows, off, fx.BFloat16, unit_elems=8)
                out = [run[k] + d_h * fx.Float32(do_v[k]) for k in range_constexpr(8)]
                buf_copy_store(dx_rows, off, _bf16_vec(out), fx.BFloat16, unit_elems=8)

            gpu.barrier()
            if tid < L:
                tot = _lds_load(lds, ROW_OFF + tid * 4, fx.Float32)
                for w in range_constexpr(1, NW):  # source tiles up to t's own
                    part = _lds_load(lds, ROW_OFF + (w * L + tid) * 4, fx.Float32)
                    tot = tot + (w <= tid // TILE).select(part, fx.Float32(0.0))
                buf_copy_store(m_w, tok_base + tid, tot, fx.Float32)
            gpu.barrier()

        for k in range_constexpr(L * L // THREADS):
            u = tid + k * THREADS
            dcb_w[cc_base + u] = _lds_load(
                lds, DCB_OFF + (u // L * DS + u % L) * 4, fx.Float32
            )

    @flyc.jit
    def launch(
        x: fx.Tensor,
        dout: fx.Tensor,
        b: fx.Tensor,
        d: fx.Tensor,
        cb_t: fx.Tensor,
        decay: fx.Tensor,
        dt_ht: fx.Tensor,
        dhid: fx.Tensor,
        dx: fx.Tensor,
        dcb_t: fx.Tensor,
        r: fx.Tensor,
        q: fx.Tensor,
        m_row: fx.Tensor,
        diag: fx.Tensor,
        num_tokens: Int32,
        num_chunks: Int32,
        stream: fx.Stream,
    ):
        bwd_intra_kernel(
            x,
            dout,
            b,
            d,
            cb_t,
            decay,
            dt_ht,
            dhid,
            dx,
            dcb_t,
            r,
            q,
            m_row,
            diag,
            num_tokens,
        ).launch(
            grid=(fx.Int64(num_chunks), G, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch
