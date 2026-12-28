# SPDX-License-Identifier: MIT
"""The GEMM of the naive MegaMoE kernel (gfx950). naive_mega_moe's GEMM1 and
GEMM2 both call gemm(): one 32- or 64-row M tile of MXFP8 activations times a few
16-row blocks of MXFP4 weight rows per wave, over all of K::

    acc[j][m] = W[block j, :] @ A[a_rows[16m .. 16m + 15], :]^T     (fp32)

Each wave computes four 16-row blocks in small_m's a16w4 layout. GEMM1
pairs gate with up. GEMM2 pairs adjacent blocks of hidden columns.

Three LDS stages hold activation tiles. The prologue loads all activation
scales into the LDS space after the ring, where they stay for the K loop.
The two 128-K steps use separate VGPR slots and share the weight scale dwords.
Both GEMMs interleave W loads with MFMA. GEMM1 prefetches one 128-K
step ahead and GEMM2 prefetches two.

MFMA: v_mfma_scale_f32_16x16x128_f8f6f4 with the weights as operand A (FP4) and
the activations as operand B (FP8), so one instruction is a 16 (weight rows) x
16 (activation rows) block. Lane l, g = l // 16 (check_mfma_layout.py tests
this)::

    weights      row l % 16, K bytes [16g, 16g + 16)                   (32 FP4)
    activations  row l % 16, K bytes [16g, +16) and [64 + 16g, +16)    (32 FP8)
    scales       the E8M0 of 32-element K block g of that row
    acc value i  activation row l % 16, weight row 4g + i
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, ktrace, range_constexpr, rocdl

from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import make_lds_copy_ops
from aiter.ops.flydsl.kernels.mega_moe.gemm_ring import _dma
from aiter.ops.flydsl.kernels.tensor_shim import buf_copy_load, ptr_buf_tensor

WAVE = 64
WAVES = 4
BLOCK = WAVES * WAVE
TILE_M = 64  # logical tile stride, including when only 32 rows are computed
MFMA_K = 128  # K of one MFMA = 4 E8M0 blocks of 32
LDS_STAGES = 3
WAVE_COPY_BYTES = WAVE * 16
W_CACHE = 3  # gfx950 sc0 nt for W1, W2 and the W1 scales


def stage_bytes(tile_k, k):
    """Reserve the full-height A ring and one copy of the scales for all K."""
    return TILE_M * (LDS_STAGES * tile_k + k // 32)


def cat8(lo, hi):
    """Two Vecs of 4 -> one Vec of 8 (lo first)."""
    return fx.Vector(lo).shuffle(fx.Vector(hi), list(range(8)))


@flyc.jit
def gemm(stage, a, a_scale, a_rows, w, w_scale, w_rows, *, k, tile_k, bm, a2_wait=None):
    """One M tile x this wave's weight rows, over all of K.

    stage          LDS byte address of at least stage_bytes(tile_k, k) free bytes
    a, a_scale     FP8 rows [*, k] and their E8M0 bytes [*, k / 32] (i64 addresses)
    a_rows         LDS table of gathered token rows (GEMM1) or contiguous A2 rows (GEMM2)
    w, w_scale     this expert's FP4 weights [N, k / 2] and E8M0 [N, k / 32]
    w_rows         first rows of two gate/up pairs (GEMM1) or four independent blocks (GEMM2)
    bm             compute height selected for this tile
    a2_wait        optional (counter address, target) for the same-XCD GEMM1 handoff

    Returns acc[j][m], 4 fp32 per lane in the layout of the module docstring.
    """
    assert tile_k == 2 * MFMA_K and k > 0 and k % tile_k == 0, f"k={k}, tile_k={tile_k}"
    assert bm in (TILE_M // 2, TILE_M)
    K_TILES = k // tile_k
    K_STEPS = tile_k // MFMA_K
    M_BLOCKS = bm // 16
    gate_up = len(w_rows) == 2  # two paired blocks in GEMM1, four independent blocks in GEMM2
    N_BLOCKS = 2 * len(w_rows) if gate_up else len(w_rows)
    ws_cache = W_CACHE if gate_up else 0
    pair_dwords = K_TILES * WAVE
    STEP_BYTES = bm * MFMA_K
    STAGE_BYTES = K_STEPS * STEP_BYTES
    SC_BASE = LDS_STAGES * STAGE_BYTES
    SC_ROW_BYTES = k // 32
    assert not gate_up or SC_ROW_BYTES % 16 == 0  # gathered rows need whole 16-byte vectors
    AHEAD = 1 if gate_up else min(K_TILES, LDS_STAGES - 1)
    STEADY = K_TILES - AHEAD
    W_AHEAD = 1 if gate_up else 2
    N_SLOTS = W_AHEAD + 1  # current step plus the prefetched W steps

    # As in gemm_ring, keep lane offsets local to this unit to avoid spills
    # when LLVM hoists address calculations out of the persistent loop.
    unit_zero = (w_rows[0] < 0).select(w_rows[0], fx.Int32(0))
    tid = fx.Int32(fx.thread_idx.x) + unit_zero
    lane = tid % WAVE
    wave = tid // WAVE
    row16 = lane % 16
    g = lane // 16
    ld32, _ = make_lds_copy_ops(32)
    ld128, _ = make_lds_copy_ops(128)
    lds = fx.inttoptr(
        fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Shared, 16), fx.Int32(stage)
    )
    a_t = fx.logical_divide(ptr_buf_tensor(a, fx.Int8), fx.make_layout(1, 1))
    as_t = fx.logical_divide(ptr_buf_tensor(a_scale, fx.Int8), fx.make_layout(1, 1))
    a_copy = fx.make_copy_atom(rocdl.cdna4.BufferLoadAsyncLDS128b(), 128)
    w_t = ptr_buf_tensor(w, fx.Int32, unit_elems=4)
    ws_t = ptr_buf_tensor(w_scale)
    # opsel_a selects a byte of [even block0, even block1, odd block0, odd block1].
    atoms = [
        fx.make_mma_atom(
            rocdl.cdna4.MFMA_Scale(16, 16, MFMA_K, fx.Float4E2M1FN, fx.Float8E4M3FN, opsel_a=i, opsel_b=0)
        )
        for i in range_constexpr(4)
    ]
    acc = [[fx.make_rmem_tensor(4, fx.Float32) for _ in range_constexpr(M_BLOCKS)] for _ in range_constexpr(N_BLOCKS)]
    for acc_j in acc:
        for acc_jm in acc_j:
            acc_jm.store(fx.Vector.filled(4, 0.0, fx.Float32))

    def new_slot():
        return (
            [fx.make_rmem_tensor(8, fx.Int32) for _ in range_constexpr(M_BLOCKS)],
            [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(M_BLOCKS)],
            [fx.make_rmem_tensor(4, fx.Int32) for _ in range_constexpr(N_BLOCKS)],
        )

    slots = [new_slot() for _ in range_constexpr(N_SLOTS)]
    # The two steps share a scale pair. Keep the current and next tile's pairs separate.
    w_scale_slots = [
        [fx.make_rmem_tensor(1, fx.Int32) for _ in range_constexpr(N_BLOCKS // 2)]
        for _ in range_constexpr(2)
    ]

    def issue_ascales():
        vectors = bm * SC_ROW_BYTES // 16
        for i in range_constexpr((vectors + BLOCK - 1) // BLOCK):
            vec = i * BLOCK + tid
            if vec < vectors:
                if const_expr(gate_up):
                    row, col = (vec * 16) // SC_ROW_BYTES, (vec * 16) % SC_ROW_BYTES
                    src = a_rows[row] * SC_ROW_BYTES + col
                else:  # A2 rows are contiguous, so a vector may span two rows.
                    src = a_rows[0] * SC_ROW_BYTES + vec * 16
                dst = SC_BASE + (i * WAVES + wave) * WAVE_COPY_BYTES
                _dma(a_copy, as_t, src, lds, dst, 0)

    def issue(kt, lds_slot):
        for ks in range_constexpr(K_STEPS):
            base = lds_slot * STAGE_BYTES + ks * STEP_BYTES
            for chunk, offset in zip(chunks, a_offsets):
                _dma(a_copy, a_t, offset, lds, base + chunk * WAVE_COPY_BYTES, kt * tile_k + ks * MFMA_K)
        rocdl.asyncmark()

    def wait_oldest(newer_tiles):
        rocdl.wait_asyncmark(newer_tiles)
        rocdl.s_waitcnt(lgkmcnt=0)
        fx.barrier()

    def load_b_scale(kt, j, pair):
        s_idx = pair * pair_dwords + kt * WAVE + lane
        dword = buf_copy_load(ws_t, s_idx, cache_modifier=ws_cache)
        w_scale_slots[kt % 2][j].store(fx.Vector.from_elements([dword], fx.Int32))

    def load_b(slot, ks, kt):
        step = kt * K_STEPS + ks
        for j in range_constexpr(N_BLOCKS // 2):
            pair = w_rows[j] // 16 if const_expr(gate_up) else w_rows[2 * j] // 32
            if const_expr(ks == 0):
                load_b_scale(kt, j, pair)
            for side in range_constexpr(2):
                w_idx = (pair * 2 + side) * (k // 2) + step * WAVE + lane
                slot[2][2 * j + side].store(buf_copy_load(w_t, w_idx, unit_elems=4, cache_modifier=W_CACHE))

    def load_a(slot, ks, kt, newer_tiles=None):
        if const_expr(newer_tiles is not None):
            wait_oldest(newer_tiles)
        a_frag, a_scales, _ = slot
        step = kt * K_STEPS + ks
        base = (kt % LDS_STAGES) * STAGE_BYTES + ks * STEP_BYTES
        for m in range_constexpr(M_BLOCKS):
            off = base + 2 * m * WAVE_COPY_BYTES + lane * 16
            a_frag[m].store(cat8(ld128(stage, off), ld128(stage, off + WAVE_COPY_BYTES)))
            row = m * 16 + row16
            a_scales[m].store(ld32(stage, SC_BASE + row * SC_ROW_BYTES + step * 4))

    def scale_of(fragment):
        return (fx.Vector(fragment.load())[0] >> (g * 8)) & 0xFF

    def schedule_b(mfmas_per_load):
        for _ in range_constexpr(N_BLOCKS):
            rocdl.sched_vmem(1)
            rocdl.sched_mfma(mfmas_per_load)
        rocdl.sched_barrier(0)

    def mma_step(slot, ks, kt, interleave):
        a_frag, a_scales, w_frag = slot
        w_scales = w_scale_slots[kt % 2]
        # Each even W step starts a new scale pair. With one-step lookahead in GEMM1
        # and two in GEMM2 this happens on opposite steps of the current tile.
        next_pair = (ks + W_AHEAD) % K_STEPS == 0
        scheduled_m = M_BLOCKS // 2 if next_pair else M_BLOCKS
        for m in range_constexpr(M_BLOCKS):
            for j in range_constexpr(N_BLOCKS // 2):
                sw = fx.Vector(w_scales[j].load())[0]
                for side in range_constexpr(2):
                    # GEMM1 accumulates gate blocks first. GEMM2 keeps adjacent columns together.
                    idx = j + side * len(w_rows) if const_expr(gate_up) else 2 * j + side
                    fx.gemm(
                        atoms[2 * ks + side], acc[idx][m], w_frag[2 * j + side], a_frag[m], acc[idx][m],
                        scale_a=sw, scale_b=scale_of(a_scales[m]),
                    )  # fmt: skip

            if const_expr(interleave and m + 1 == scheduled_m):
                schedule_b(scheduled_m)
        if const_expr(ks == 1):
            rocdl.sched_barrier(0)

    def compute(kt, next_newer):
        """Compute one K tile. next_newer is None when there is no next tile."""
        for ks in range_constexpr(K_STEPS):
            last = ks + 1 == K_STEPS
            step = kt * K_STEPS + ks
            nxt = step + W_AHEAD
            interleave = nxt < K_TILES * K_STEPS
            if const_expr(interleave):
                rocdl.sched_barrier(0)
                load_b(slots[nxt % N_SLOTS], nxt % K_STEPS, nxt // K_STEPS)

            mma_step(slots[step % N_SLOTS], ks, kt, interleave)

            next_slot = slots[(step + 1) % N_SLOTS]
            if const_expr(not last):
                load_a(next_slot, ks + 1, kt)
            elif const_expr(next_newer is not None):
                load_a(next_slot, 0, kt + 1, next_newer)

    # Prologue: AHEAD counts A tiles. GEMM2 always primes both W steps.
    # Example BM32 half schedule per wave, omitting A loads.
    # W = weight buffer_load_dwordx4, S = weight scale buffer_load_dword, M = MFMA, | = s_barrier
    #         Prologue       Even step                Odd step
    # GEMM1   WW SS WW     | W MM W MM W MM W MM      S W M WW M W M S MMMMM
    # GEMM2   WWWW WWWW SS | S W M WW M W M S MMMMM   W MM W MM W MM W MM
    if const_expr(not gate_up):  # GEMM2 can fetch W2 before A2 is ready.
        load_b(slots[0], 0, 0)
        load_b(slots[1], 1, 0)
    if const_expr(a2_wait is not None):
        rocdl.sched_barrier(0)
        count_addr, target = a2_wait
        if tid == 0:
            comm.spin_until_eq_i32(count_addr, fx.Int32(target))
            # Both stages use this XCD's L2. A cross-XCD consumer would need an agent acquire.
            comm.invalidate_l1()
        fx.barrier()
        ktrace.mark("g2_go")

    # A DMA writes one contiguous 1 KiB wave chunk. Each 16-row block has
    # two chunks, one for each 64-K half of the lane's FP8 operand.
    # Read a_rows only after the workgroup barrier publishes wave 0's LDS writes.
    chunks = [wave + WAVES * i for i in range_constexpr(M_BLOCKS * 2 // WAVES)]
    a_offsets = [a_rows[(chunk // 2) * 16 + row16] * k + (chunk % 2) * 64 + g * 16 for chunk in chunks]

    issue_ascales()
    for t in range_constexpr(AHEAD):
        issue(t, t)
    if const_expr(gate_up):  # GEMM1
        load_b(slots[0], 0, 0)
    load_a(slots[0], 0, 0, AHEAD - 1)

    # Steady state: issue one new A tile before computing the current tile.
    for kt in range_constexpr(STEADY):
        nxt = kt + AHEAD
        issue(nxt, nxt % LDS_STAGES)
        compute(kt, AHEAD - 1)

    # Epilogue: drain the remaining A tiles without issuing more DMA.
    for j in range_constexpr(AHEAD):
        newer = AHEAD - 2 - j if j + 1 < AHEAD else None
        compute(STEADY + j, newer)

    fx.barrier()  # the caller will reuse the ring's LDS for the output tile
    return acc
