# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""gfx950 page-size-1 persistent MLA decode stage-1 kernel, FP8 KV, four waves.

The gfx950 counterpart of mla_gfx1250/mla_pagesize1_fp8_fp8.py: same arguments,
work items and split outputs, so the planner metadata and the reduce are shared.
Q is FP8 with a scalar scale, or BF16 (``q_bf16``), which the kernel quantizes
per row with a power-of-two scale (see load_q_bf16).

A work item's query rows are its query positions times the heads, row
``q_pos * num_q_heads + head``. Each compute wave owns 32 rows; up to four waves
cover the 128 rows the planner packs into one work item (12 heads x 8 query
positions take three, with no padded heads). With four compute waves each also
gathers its own token group of every tile; with fewer, the fourth wave gathers
all of them, as HipKittens' loader wave does, and the compute waves issue no
loads in the loop.

KV is streamed in 64-token tiles through a four-stage LDS ring with
buffer->LDS DMA, 16 tokens x 64 contiguous bytes per instruction. A tile's page
indices are DMAed into the gathering wave's own LDS ring two iterations ahead
of its KV. The DMAs are inline assembly with hand-counted vmcnt waits: the
compiler would otherwise drain every in-flight DMA before each LDS read it
cannot prove disjoint from them.

QK computes S^T (tokens x rows) with the 32x32x64 FP8 MFMA, Q as the B operand,
so a lane holds the scores of one row: lanes ``l`` and ``l + 32`` share it. PV
computes O^T = V^T P^T; V^T is read from the same tile with ds_read_b64_tr_b8,
its tokens in the order the P operand packs them. The two GEMMs are software
pipelined across tiles: QK of tile j + 1 runs alongside the exponentials of
tile j, two per MFMA, and PV of tile j alongside the row max of tile j + 1.

The softmax never rescales O (see _max_stepper), which keeps the 256 AGPR
accumulators out of the VALU; the AGPRs left over and the VGPRs hold Q, its
last K-steps sitting in LDS.
"""

import math
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .. import buffer_ops
from ..buffer_ops import _ptr8_to_v4i32
from ..fmha_gfx950.pipeline import _reduction_pair
from ..mla_gfx1250.mla_common import _drain
from ..tensor_shim import buf_load_scalar, ptr_buf_tensor, ptr_rsrc

WAVE_SIZE = 64
NUM_WAVES = 4
BLOCK_THREADS = NUM_WAVES * WAVE_SIZE
ROWS_PER_WAVE = 32
MAX_ROWS = NUM_WAVES * ROWS_PER_WAVE

QK_NOPE_HEAD_DIM = 512
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
V_HEAD_DIM = QK_NOPE_HEAD_DIM
QK_K_STEPS = QK_HEAD_DIM // 64
PV_D_CHUNKS = V_HEAD_DIM // 32
# V operands read ahead of the PV MFMA that consumes them.
PV_PREFETCH = 2
# K-steps of K (and LDS Q) read ahead of the QK MFMAs that consume them.
QK_PREFETCH = 1
# Q lives in AGPRs, which the MFMA reads directly: in VGPRs the register
# allocator spills it to AGPRs anyway and copies it back for every QK step.
Q_REGISTER_CLASS = "a"

KV_TILE_TOKENS = 64
KV_COLS = QK_HEAD_DIM // 16
# A tile is blocks of 16 tokens x 4 columns (1 KB, one DMA instruction each):
# column c of token t sits at
#   TOKEN_GROUP_BYTES * (t // 16) + 1024 * (c // 4) + 64 * (t % 16)
#   + 16 * ((c % 4) ^ ((t % 16) // 4)),
# so a DMA reads 64 contiguous bytes of each of its 16 tokens, and the XOR keeps
# both the K reads and the transposed V reads free of bank conflicts.
TOKEN_GROUP = 16
COLUMN_GROUP = 4
BLOCK_BYTES = TOKEN_GROUP * COLUMN_GROUP * 16
COLUMN_GROUPS = KV_COLS // COLUMN_GROUP
TOKEN_GROUP_BYTES = COLUMN_GROUPS * BLOCK_BYTES
KV_TILE_BYTES = (KV_TILE_TOKENS // TOKEN_GROUP) * TOKEN_GROUP_BYTES
KV_STAGES = 4
# Iteration j runs PV over tile j and QK over tile j + 1, and gathers tile
# j + KV_LOOKAHEAD into the slot tile j - 1 freed, the page indices of the tile
# two iterations further on first.
KV_LOOKAHEAD = KV_STAGES - 1
INDEX_LOOKAHEAD = KV_LOOKAHEAD + 2
# Wave w gathers token group w of every tile: COLUMN_GROUPS DMAs.
assert KV_TILE_TOKENS // TOKEN_GROUP == NUM_WAVES
COLS_PER_WAVE = COLUMN_GROUPS

# Page indices of tile j sit in slot j % INDEX_STAGES of the gathering wave's
# ring: written two iterations before tile j's KV is gathered.
INDEX_STAGES = 4
INDEX_SLOT_BYTES = KV_TILE_TOKENS * 4
INDEX_RING_BASE = KV_STAGES * KV_TILE_BYTES

# The last Q K-steps live in LDS, the rest in VGPRs: all nine would leave the
# 256 AGPR accumulators no room. A compute wave's LDS Q step is four 512-byte
# segments (half h, 16-byte part p) of its 32 rows: [step][h][p][row][16 B].
LDS_CAPACITY = 160 * 1024
Q_SEGMENT_BYTES = ROWS_PER_WAVE * 16
Q_STEP_BYTES = 4 * Q_SEGMENT_BYTES
Q_RING_BASE = INDEX_RING_BASE + NUM_WAVES * INDEX_STAGES * INDEX_SLOT_BYTES

# vmcnt counts at most this many outstanding loads; a wait for more is a
# wait for this many, which only waits longer.
MAX_VMCNT = 63

# The epilogue stages STAGE_COLUMNS output columns of a wave's rows at a time
# in the last KV slot: 32 rows of fp32 plus a 16-byte pad per row.
STAGE_COLUMNS = 64
STAGE_BYTES_PER_WAVE = ROWS_PER_WAVE * (STAGE_COLUMNS * 4 + 16)
assert NUM_WAVES * STAGE_BYTES_PER_WAVE <= KV_TILE_BYTES

WORK_INFO_DWORDS = 8
LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
# P = exp2(s - running max + P_BIAS_LOG2) <= 256 < 448, the FP8 maximum.
P_BIAS_LOG2 = 8.0
# A row's reference sits this far above its first running max, so the PV scale
# 2^(running max - reference - bias) starts at 2^-48 and has room to grow.
REFERENCE_HEADROOM_LOG2 = 40.0
# O stays finite in FP32 below this scale (256 * 448 * 2^17 tokens * 2^90).
MAX_SHIFT_LOG2 = 90.0
UNIT_E8M0_X4 = 0x7F7F7F7F
# Independent max chains in the BF16 Q amax.
AMAX_CHAINS = 8
# Exponent arguments computed ahead of their exponentials.
EXP_ARG_LEAD = 4
_DEFAULT_STREAM = fx.Stream(None)


def wave_layout(num_q_heads, max_seqlen_q):
    rows = num_q_heads * max_seqlen_q
    if rows > MAX_ROWS:
        raise ValueError(
            f"num_q_heads * max_seqlen_q must be at most {MAX_ROWS}, got "
            f"{num_q_heads} * {max_seqlen_q}"
        )
    return -(-rows // ROWS_PER_WAVE)


def q_lds_steps(m_waves):
    return min(QK_K_STEPS, (LDS_CAPACITY - Q_RING_BASE) // (m_waves * Q_STEP_BYTES))


def _asm(text, operands=(), constraints=""):
    llvm.inline_asm(
        None,
        [as_mlir_value(x) for x in operands],
        text,
        constraints,
        has_side_effects=True,
    )


def _pin(vectors, register_class):
    """Pin vectors to a register class ("a" or "v") at this point."""
    raw = [as_mlir_value(v) for v in vectors]
    n = len(raw)
    if n == 1:
        return [
            Vec(
                llvm.inline_asm(
                    raw[0].type, raw, "", f"={register_class},0", has_side_effects=True
                )
            )
        ]
    struct_ty = ir.Type.parse(
        "!llvm.struct<(" + ", ".join(str(r.type) for r in raw) + ")>"
    )
    pinned = llvm.inline_asm(
        struct_ty,
        raw,
        "",
        ",".join([f"={register_class}"] * n + [str(i) for i in range(n)]),
        has_side_effects=True,
    )
    return [Vec(llvm.extractvalue(raw[i].type, pinned, [i])) for i in range(n)]


def _wait_vmcnt_and_barrier(vmcnt):
    _asm(f"s_waitcnt vmcnt({vmcnt})\ns_barrier", (), "~{memory}")


def _wait_vmcnt(vmcnt):
    _asm(f"s_waitcnt vmcnt({vmcnt})", (), "~{memory}")


def _bf16_pair_amax_bits(words):
    """Packed 16-bit max of the sign-cleared BF16 pairs in ``words``: the
    magnitude bits of the largest |value| of each half, in AMAX_CHAINS
    independent chains then a tree."""

    def magnitude(word):
        return Vec.from_elements(
            [fx.Int32(word) & fx.Int32(0x7FFF7FFF)], fx.Int32
        ).bitcast(fx.Int16)

    def pk_max(a, b):
        return Vec(mlir_arith.maxsi(as_mlir_value(a), as_mlir_value(b)))

    chains = [magnitude(word) for word in words[:AMAX_CHAINS]]
    for i in range(AMAX_CHAINS, len(words)):
        chains[i % AMAX_CHAINS] = pk_max(chains[i % AMAX_CHAINS], magnitude(words[i]))
    while len(chains) > 1:
        chains = [pk_max(a, b) for a, b in zip(chains[0::2], chains[1::2])]
    return fx.Int32(chains[0].bitcast(fx.Int32)[0])


def _pack_fp8_word(values):
    """Four f32 values as one dword of FP8 bytes, in order."""
    word = rocdl.cvt_pk_fp8_f32(
        T.i32,
        as_mlir_value(values[0]),
        as_mlir_value(values[1]),
        as_mlir_value(fx.Int32(0)),
        0,
    )
    word = rocdl.cvt_pk_fp8_f32(
        T.i32, as_mlir_value(values[2]), as_mlir_value(values[3]), word, 1
    )
    return fx.Int32(word)


def _pack_fp8(values):
    return Vec.from_elements(
        [_pack_fp8_word(values[4 * w : 4 * w + 4]) for w in range(len(values) // 4)],
        fx.Int32,
    )


# The softmax never rescales O. Weights are exp2(s - reference) for a per-row
# reference fixed at the row's first scores. P is exp2(s - running max +
# P_BIAS_LOG2) with an integer running max, so it fits FP8, and the PV MFMA
# multiplies it back by the exact power of two 2^(running max - reference -
# bias) through its per-lane B scale. Each half is a generator, kept out of the
# kernel body's AST rewrite, so the kernel can interleave it with a GEMM.


def _max_stepper(ctx, scores, running_max, reference, out):
    """Row max of a tile: new running max, reference, P scale and bias."""
    negative_inf = fx.Float32(float("-inf"))
    local_max = fx.Float32(scores[0])
    for group in range(8):
        with fx.fastmath(ctx.fm_fast):
            for i in range(max(1, 4 * group), 4 * group + 4):
                local_max = local_max.maximumf(fx.Float32(scores[i]))
        yield
    lhs, rhs = _reduction_pair(local_max)
    lhs, rhs = _anchor(lhs), _anchor(rhs)
    yield
    row_max = fx.Float32(lhs).maximumf(fx.Float32(rhs))
    new_max = _anchor(running_max.maximumf(fmath.ceil(row_max * ctx.score_scale_log2e)))
    yield
    has_scores = new_max != negative_inf
    new_reference = _anchor(
        (reference == negative_inf).select(
            new_max + fx.Float32(REFERENCE_HEADROOM_LOG2), reference
        )
    )
    yield
    shift = has_scores.select(
        new_max - new_reference - fx.Float32(P_BIAS_LOG2), fx.Float32(0.0)
    )
    shift = shift.maximumf(fx.Float32(-127.0)).minimumf(fx.Float32(MAX_SHIFT_LOG2))
    bias = has_scores.select(fx.Float32(P_BIAS_LOG2) - new_max, fx.Float32(0.0))
    out.extend([new_max, new_reference, shift, bias])


def _anchor(value):
    """``value`` unchanged, pinned at this point of the instruction stream by an
    empty asm with side effects: instruction selection otherwise sinks pure
    VALU work to its first use, out of the GEMM it was interleaved with."""
    raw = as_mlir_value(value)
    pinned = llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=True)
    if isinstance(value, (Vec, fx.Numeric)):
        return type(value)(pinned)
    return pinned


def _scalar_fma(a, b, c):
    """a * b + c as one v_fma_f32. Left to the compiler, pairs become a
    v_pk_fma_f32, and a packed op just after a v_exp stalls ~36 cycles."""
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [as_mlir_value(a), as_mlir_value(b), as_mlir_value(c)],
            "v_fma_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=True,
        )
    )


def _exp_stepper(ctx, scores, shift, bias, running_sum, out):
    """P of a tile, its per-lane MFMA scale, and the running sum.

    Sixteen steps of two exponentials, one per MFMA of the GEMM alongside. An
    exponent argument is computed EXP_ARG_LEAD values ahead of its exponential,
    and a probability is packed to FP8 and summed a step behind it, so nothing
    waits on the transcendental unit; every value is pinned in its step. The
    sum, in two scalar chains, is of P before its FP8 rounding: the LSE has to
    be exact."""
    args = [None] * 32
    probabilities = [None] * 32
    words = []
    chains = []

    def make_arg(i):
        args[i] = _scalar_fma(scores[i], ctx.score_scale_log2e, bias)

    def fold(step):
        pair = probabilities[2 * step : 2 * step + 2]
        with fx.fastmath(ctx.fm_fast):
            for c in range(2):
                if step == 0:
                    chains.append(pair[c])
                else:
                    chains[c] = _anchor(chains[c] + pair[c])
        if step % 2 == 0:
            words.append(
                rocdl.cvt_pk_fp8_f32(
                    T.i32,
                    as_mlir_value(pair[0]),
                    as_mlir_value(pair[1]),
                    as_mlir_value(fx.Int32(0)),
                    0,
                )
            )
        else:
            words[-1] = _anchor(
                fx.Int32(
                    rocdl.cvt_pk_fp8_f32(
                        T.i32,
                        as_mlir_value(pair[0]),
                        as_mlir_value(pair[1]),
                        words[-1],
                        1,
                    )
                )
            )

    for i in range(EXP_ARG_LEAD):
        make_arg(i)
    for step in range(16):
        for i in range(2 * step, 2 * step + 2):
            probabilities[i] = _anchor(
                fx.Float32(rocdl.exp2(T.f32, args[i].ir_value()))
            )
            if i + EXP_ARG_LEAD < 32:
                make_arg(i + EXP_ARG_LEAD)
        if step > 0:
            fold(step - 1)
        yield
    fold(15)
    with fx.fastmath(ctx.fm_fast):
        local_sum = chains[0] + chains[1]
        weight = fx.Float32(rocdl.exp2(T.f32, shift.ir_value()))
        new_sum = running_sum + local_sum * weight
    yield
    out.extend(
        [
            new_sum,
            Vec.from_elements([fx.Int32(w) for w in words], fx.Int32),
            fx.Int32(shift.to(fx.Int32)) + 127,
        ]
    )


@flyc.jit
def launch_mla_pagesize1_fp8_fp8(
    ptr_r: fx.Pointer,
    ptr_lse: fx.Pointer,
    ptr_final: fx.Pointer,
    ptr_final_lse: fx.Pointer,
    ptr_q: fx.Pointer,
    ptr_kv: fx.Pointer,
    kv_page_indices: fx.Pointer,
    work_indptr: fx.Pointer,
    work_info_set: fx.Pointer,
    q_scale: fx.Pointer,
    kv_scale: fx.Pointer,
    softmax_scale: fx.Float32,
    num_pages: fx.Int32,
    num_page_indices: fx.Int32,
    total_q: fx.Int32,
    num_split_rows: fx.Int32,
    num_q_heads: fx.Constexpr[int],
    max_seqlen_q: fx.Constexpr[int],
    causal: fx.Constexpr[int],
    write_final_lse: fx.Constexpr[int],
    q_bf16: fx.Constexpr[int],
    num_cus: fx.Constexpr[int],
    stream: fx.Stream = _DEFAULT_STREAM,
    split_bf16: fx.Constexpr[int] = 0,
):
    m_waves = wave_layout(num_q_heads, max_seqlen_q)
    all_waves_compute = m_waves == NUM_WAVES
    # With a wave to spare it gathers every token group, as HipKittens' loader
    # wave does, and the compute waves issue no loads in the loop. Otherwise
    # each wave gathers its own token group.
    loader_gathers = not all_waves_compute
    gathered_groups = NUM_WAVES if loader_gathers else 1
    # Per iteration the gathering wave issues one page-index DMA, then the KV
    # DMAs. Iteration j needs tile j + 1 and the page indices of tile
    # j + KV_LOOKAHEAD, both issued in iteration j - 2: only iteration j - 1's
    # DMAs may be pending.
    iteration_dmas = 1 + gathered_groups * COLUMN_GROUPS
    vmcnt_after_tile = min(iteration_dmas, MAX_VMCNT)
    q_row_bytes = num_q_heads * QK_HEAD_DIM * (2 if q_bf16 else 1)
    lds_q_steps = q_lds_steps(m_waves)
    reg_q_steps = QK_K_STEPS - lds_q_steps
    lds_bytes = Q_RING_BASE + m_waves * lds_q_steps * Q_STEP_BYTES
    assert lds_bytes <= LDS_CAPACITY

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        ptr_r: fx.Pointer,
        ptr_lse: fx.Pointer,
        ptr_final: fx.Pointer,
        ptr_final_lse: fx.Pointer,
        ptr_q: fx.Pointer,
        ptr_kv: fx.Pointer,
        kv_page_indices: fx.Pointer,
        work_indptr: fx.Pointer,
        work_info_set: fx.Pointer,
        q_scale: fx.Pointer,
        kv_scale: fx.Pointer,
        softmax_scale: fx.Float32,
        num_pages: fx.Int32,
        num_page_indices: fx.Int32,
        total_q: fx.Int32,
        num_split_rows: fx.Int32,
    ):
        """Persistent stage-1 MLA kernel for one-token KV pages, four waves."""
        fm_fast = (
            fx.FastMathFlags.nnan
            | fx.FastMathFlags.nsz
            | fx.FastMathFlags.arcp
            | fx.FastMathFlags.contract
            | fx.FastMathFlags.afn
            | fx.FastMathFlags.reassoc
        )
        kv_descale = ptr_buf_tensor(kv_scale, fx.Float32)[0]
        score_scale_log2e = softmax_scale * kv_descale * fx.Float32(LOG2E)
        if const_expr(not q_bf16):
            score_scale_log2e = (
                score_scale_log2e * ptr_buf_tensor(q_scale, fx.Float32)[0]
            )

        arena = fx.SharedAllocator(static=False)
        arena.allocate(lds_bytes)
        lds_base = arena.base_ptr
        lds_addr0 = fx.Int32(fx.ptrtoint(lds_base))
        lds_bytes_ty = fx.PointerType.get(
            elem_ty=fx.Int8.ir_type,
            address_space=fx.AddressSpace.Shared,
            alignment=16,
        )
        lds_i32_ty = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=fx.AddressSpace.Shared,
            alignment=4,
        )
        v4i32_ty = Vec.make_type(4, fx.Int32)
        v16f32_ty = Vec.make_type(16, fx.Float32)

        def lds_ptr(address):
            return fx.inttoptr(lds_bytes_ty, address)

        def lds_read_b128(address):
            return Vec(fx.ptr_load(lds_ptr(address), result_type=v4i32_ty))

        def lds_read_b32(address):
            return fx.Int32(
                fx.ptr_load(fx.inttoptr(lds_i32_ty, address), result_type=T.i32)
            )

        tid = fx.Int32(fx.thread_idx.x)
        worker = fx.Int32(fx.block_idx.x)
        wave_id = fx.Int32(rocdl.readfirstlane(T.i32, (tid >> 6).ir_value()))
        lane = tid & (WAVE_SIZE - 1)
        half = lane >> 5
        l32 = lane & 31

        kv_rsrc = _ptr8_to_v4i32(
            ptr_rsrc(ptr_kv, num_records_bytes=fx.Int64(num_pages) * QK_HEAD_DIM)
        )
        idx_rsrc = _ptr8_to_v4i32(
            ptr_rsrc(kv_page_indices, num_records_bytes=fx.Int64(num_page_indices) * 4)
        )
        q_rsrc = ptr_rsrc(ptr_q, num_records_bytes=fx.Int64(total_q) * q_row_bytes)
        final_rsrc = ptr_rsrc(
            ptr_final,
            num_records_bytes=fx.Int64(total_q) * (num_q_heads * V_HEAD_DIM * 2),
        )
        final_lse_rsrc = ptr_rsrc(
            ptr_final_lse, num_records_bytes=fx.Int64(total_q) * (num_q_heads * 4)
        )
        split_elem_bytes = 2 if split_bf16 else 4
        split_rsrc = ptr_rsrc(
            ptr_r,
            num_records_bytes=fx.Int64(num_split_rows)
            * (num_q_heads * V_HEAD_DIM * split_elem_bytes),
        )
        split_lse_rsrc = ptr_rsrc(
            ptr_lse, num_records_bytes=fx.Int64(num_split_rows) * (num_q_heads * 4)
        )
        work_info_rsrc = ptr_rsrc(work_info_set)

        # The row this lane's scores and output columns belong to.
        my_row = wave_id * ROWS_PER_WAVE + l32
        my_q_pos = my_row // num_q_heads

        # PV: lane (block b, slot s) of ds_read_b64_tr_b8 r' supplies 8 bytes of
        # token tr_token(r', s // 2) at column 16 * (b % 2) + 8 * (s % 2) of the
        # 32-column chunk; the 16 lanes of the block come back transposed.
        tr_block = lane >> 4
        tr_slot = lane & 15
        tr_r = tr_slot >> 1
        # Read r' covers token group r' and column 2 dc + b % 2; within the
        # group the token is 8 (r // 4) + 4 half + r % 4. The XOR slot depends
        # on dc's parity, so there is one lane offset per parity.
        tr_token_in_group = (tr_r >> 2) * 8 + half * 4 + (tr_r & 3)
        tr_lane_offsets = [
            tr_token_in_group * 64
            + (((dc_parity * 2 + (tr_block & 1)) ^ (tr_token_in_group >> 2)) * 16)
            + (tr_slot & 1) * 8
            for dc_parity in range_constexpr(2)
        ]
        # QK: K-step ws reads columns 4 ws + 2 half + e of token 32 strip + l32.
        k_token_in_group = l32 & (TOKEN_GROUP - 1)
        k_lane_offsets = [
            (l32 >> 4) * TOKEN_GROUP_BYTES
            + k_token_in_group * 64
            + (((half * 2 + e) ^ (k_token_in_group >> 2)) * 16)
            for e in range_constexpr(2)
        ]

        # DMA j of this wave: token group wave, columns 4 j..4 j + 3. Lane i
        # gathers token 16 wave + i // 4 into slot i % 4, which holds column
        # 4 j + ((i % 4) ^ (i // 16)).
        kv_soffsets = [
            fx.Int32(j * COLUMN_GROUP * 16) for j in range_constexpr(COLS_PER_WAVE)
        ]
        kv_lane_column_bytes = ((lane & 3) ^ (lane >> 4)) * 16
        index_ring = (
            lds_addr0 + INDEX_RING_BASE + wave_id * (INDEX_STAGES * INDEX_SLOT_BYTES)
        )

        def kv_slot_address(slot):
            return lds_addr0 + slot * KV_TILE_BYTES

        def issue_page_indices(tile_start, index_slot):
            """DMA the page indices of the 64 tokens from tile_start (0 past the end)."""
            _asm(
                "s_mov_b32 m0, $2\n"
                "s_nop 0\n"
                "buffer_load_dword $0, $1, 0 offen lds",
                (
                    (tile_start + lane) * 4,
                    idx_rsrc,
                    index_ring + index_slot * INDEX_SLOT_BYTES,
                ),
                "v,s,s,~{m0},~{memory}",
            )

        def gathered_token_groups():
            if const_expr(loader_gathers):
                return [fx.Int32(tg) for tg in range_constexpr(NUM_WAVES)]
            return [wave_id]

        def read_page_index(index_slot, token_group):
            return lds_read_b32(
                index_ring
                + index_slot * INDEX_SLOT_BYTES
                + (token_group * TOKEN_GROUP + (lane >> 2)) * 4
            )

        def issue_kv_group(slot, page_index, token_group):
            """One token group of one tile: COLUMN_GROUPS DMAs of 1 KB.

            M0 is reloaded with s_mov_b32 before every DMA: advancing it in
            place with s_add_u32 lands the data in the wrong place."""
            lines = []
            for j in range_constexpr(COLS_PER_WAVE):
                lines.append(f"s_mov_b32 m0, ${2 + COLS_PER_WAVE + j}")
                lines.append("s_nop 0")
                lines.append(f"buffer_load_dwordx4 $0, $1, ${2 + j} offen lds")
            base = kv_slot_address(slot) + token_group * TOKEN_GROUP_BYTES
            _asm(
                "\n".join(lines),
                [page_index * QK_HEAD_DIM + kv_lane_column_bytes, kv_rsrc]
                + kv_soffsets
                + [base + j * BLOCK_BYTES for j in range_constexpr(COLS_PER_WAVE)],
                ",".join(["v", "s"] + ["s"] * (2 * COLS_PER_WAVE)) + ",~{m0},~{memory}",
            )

        def issue_kv_tile(slot, index_slot):
            """The gathered token groups of one tile, page indices from the ring."""
            for token_group in gathered_token_groups():
                issue_kv_group(
                    slot, read_page_index(index_slot, token_group), token_group
                )

        q_rsrc_v4 = _ptr8_to_v4i32(q_rsrc)
        q_lds_wave = lds_addr0 + Q_RING_BASE + wave_id * (lds_q_steps * Q_STEP_BYTES)
        q_lds_lane = q_lds_wave + half * (2 * Q_SEGMENT_BYTES) + l32 * 16

        def issue_q_to_lds(qo_start, row):
            """DMA the LDS Q steps of this wave's rows; lanes 0-31 and 32-63 fill
            the two 16-byte parts of one half per instruction."""
            if const_expr(lds_q_steps > 0):
                row_bytes = (qo_start * num_q_heads + row) * QK_HEAD_DIM + half * 16
                count = 2 * lds_q_steps
                lines = []
                soffsets = []
                destinations = []
                for k in range_constexpr(count):
                    step = reg_q_steps + (2 * k) // 4
                    q_half = ((2 * k) % 4) // 2
                    soffsets.append(fx.Int32(step * 64 + q_half * 32))
                    destinations.append(q_lds_wave + k * 2 * Q_SEGMENT_BYTES)
                    lines.append(f"s_mov_b32 m0, ${2 + count + k}")
                    lines.append("s_nop 0")
                    lines.append(f"buffer_load_dwordx4 $0, $1, ${2 + k} offen lds")
                _asm(
                    "\n".join(lines),
                    [row_bytes, q_rsrc_v4] + soffsets + destinations,
                    ",".join(["v", "s"] + ["s"] * (2 * count)) + ",~{m0},~{memory}",
                )

        def load_q_step_lds(ws):
            address = q_lds_lane + (ws - reg_q_steps) * Q_STEP_BYTES
            lo = lds_read_b128(address)
            hi = lds_read_b128(address + Q_SEGMENT_BYTES)
            return lo.shuffle(hi, list(range(8)))

        def load_q(qo_start, row):
            row_base = (qo_start * num_q_heads + row) * QK_HEAD_DIM + half * 32
            operands = []
            for ws in range_constexpr(reg_q_steps):
                lo = Vec(
                    buffer_ops.buffer_load(
                        q_rsrc, (row_base + ws * 64) >> 2, vec_width=4, dtype=fx.Int32
                    )
                )
                hi = Vec(
                    buffer_ops.buffer_load(
                        q_rsrc,
                        (row_base + ws * 64 + 16) >> 2,
                        vec_width=4,
                        dtype=fx.Int32,
                    )
                )
                operands.append(lo.shuffle(hi, list(range(8))))
            if const_expr(reg_q_steps == 0):
                return operands
            return _pin(operands, Q_REGISTER_CLASS)

        def load_q_bf16(qo_start, row):
            """Quantize this lane's half of a BF16 Q row to FP8 with a per-row
            power-of-two scale: the row's amax (over both lane halves) maps
            into (224, 448]. FP8 keeps the same relative precision there, the
            scale is exact, and v_cvt_scalef32_pk_fp8_bf16 converts and scales
            a BF16 pair in one instruction. Steps in LDS are written there."""
            row_base = (qo_start * num_q_heads + row) * (QK_HEAD_DIM * 2) + half * 64
            words = []
            for ws in range_constexpr(QK_K_STEPS):
                for c in range_constexpr(4):
                    chunk = Vec(
                        buffer_ops.buffer_load(
                            q_rsrc,
                            (row_base + ws * 128 + c * 16) >> 2,
                            vec_width=4,
                            dtype=fx.Int32,
                        )
                    )
                    words.extend([chunk[i] for i in range(4)])

            # |BF16| bit patterns order like the magnitudes: a packed 16-bit max
            # over the sign-cleared words.
            pair = _bf16_pair_amax_bits(words)
            lo_bits = pair & fx.Int32(0xFFFF)
            hi_bits = (pair >> 16) & fx.Int32(0xFFFF)
            amax_bits = (lo_bits > hi_bits).select(lo_bits, hi_bits)
            lhs, rhs = _reduction_pair(amax_bits.bitcast(fx.Float32))
            lhs = fx.Float32(lhs).bitcast(fx.Int32)
            rhs = fx.Float32(rhs).bitcast(fx.Int32)
            amax_bits = (lhs > rhs).select(lhs, rhs)
            # amax = 1.m * 2^(E - 127) (BF16 fields); the smallest e with
            # amax / 2^e <= 448 = 1.75 * 2^8 is E - 135, plus 1 when 1.m > 1.75.
            exponent = (amax_bits >> 7) - fx.Int32(8)
            exponent = exponent + (
                (amax_bits & fx.Int32(0x7F)) > fx.Int32(0x60)
            ).select(fx.Int32(1), fx.Int32(0))
            exponent = (exponent < fx.Int32(1)).select(fx.Int32(1), exponent)
            exponent = (amax_bits == fx.Int32(0)).select(fx.Int32(127), exponent)
            row_scale = (exponent << 23).bitcast(fx.Float32)

            v2i16 = Vec.make_type(2, fx.Int16)
            operands = []
            for ws in range_constexpr(QK_K_STEPS):
                packed_words = []
                for d in range_constexpr(8):
                    dword = as_mlir_value(
                        Vec.from_elements([fx.Int32(0)], fx.Int32).bitcast(fx.Int16)
                    )
                    for sel in range_constexpr(2):
                        source = Vec.from_elements(
                            [fx.Int32(words[ws * 16 + 2 * d + sel])], fx.Int32
                        ).bitcast(fx.BFloat16)
                        dword = rocdl.cvt_scalef32_pk_fp8_bf16(
                            v2i16,
                            dword,
                            as_mlir_value(source),
                            as_mlir_value(row_scale),
                            sel == 1,
                        )
                    packed_words.append(Vec(dword).bitcast(fx.Int32)[0])
                packed = Vec.from_elements(packed_words, fx.Int32)
                if const_expr(ws < reg_q_steps):
                    operands.append(packed)
                else:
                    address = q_lds_lane + (ws - reg_q_steps) * Q_STEP_BYTES
                    fx.ptr_store(packed.shuffle(packed, [0, 1, 2, 3]), lds_ptr(address))
                    fx.ptr_store(
                        packed.shuffle(packed, [4, 5, 6, 7]),
                        lds_ptr(address + Q_SEGMENT_BYTES),
                    )
            if const_expr(reg_q_steps > 0):
                operands = _pin(operands, Q_REGISTER_CLASS)
            return operands, row_scale

        def prepare_q(qo_start, row):
            """Q operands (the register K-steps; the rest goes to LDS) and the
            score scale of this lane's row."""
            if const_expr(q_bf16):
                operands, row_scale = load_q_bf16(qo_start, row)
                return operands, score_scale_log2e * row_scale
            operands = load_q(qo_start, row)
            issue_q_to_lds(qo_start, row)
            return operands, score_scale_log2e

        def mfma(a, b, c, scale_b=None):
            return Vec(
                rocdl.mfma_scale_f32_32x32x64_f8f6f4(
                    v16f32_ty,
                    [
                        as_mlir_value(a),
                        as_mlir_value(b),
                        as_mlir_value(c),
                        0,
                        0,
                        0,
                        as_mlir_value(fx.Int32(UNIT_E8M0_X4)),
                        0,
                        as_mlir_value(
                            fx.Int32(UNIT_E8M0_X4) if scale_b is None else scale_b
                        ),
                    ],
                )
            )

        def load_k_step(base, ws):
            """K of both 32-token strips at K-step ws, then Q if it lives in LDS."""
            operands = []
            for strip in range_constexpr(2):
                offset = ws * BLOCK_BYTES + strip * 2 * TOKEN_GROUP_BYTES
                k_lo = lds_read_b128(base + k_lane_offsets[0] + offset)
                k_hi = lds_read_b128(base + k_lane_offsets[1] + offset)
                operands.append(k_lo.shuffle(k_hi, list(range(8))))
            if const_expr(ws >= reg_q_steps):
                operands.append(load_q_step_lds(ws))
            return operands

        def compute_qk(base, q_operands, interleave=None):
            """S^T of one tile; one step of ``interleave`` after each MFMA."""
            scores = [fx.full(16, 0.0, fx.Float32) for _ in range_constexpr(2)]
            pending = [load_k_step(base, ws) for ws in range_constexpr(QK_PREFETCH)]
            for ws in range_constexpr(QK_K_STEPS):
                current = pending.pop(0)
                if const_expr(ws + QK_PREFETCH < QK_K_STEPS):
                    pending.append(load_k_step(base, ws + QK_PREFETCH))
                q_operand = (
                    current[2] if const_expr(ws >= reg_q_steps) else q_operands[ws]
                )
                for strip in range_constexpr(2):
                    scores[strip] = mfma(current[strip], q_operand, scores[strip])
                    rocdl.sched_barrier(0)
                    if const_expr(interleave is not None):
                        next(interleave, None)
                        rocdl.sched_barrier(0)
            if const_expr(interleave is not None):
                _drain(interleave)
            return [
                scores[s][i] for s in range_constexpr(2) for i in range_constexpr(16)
            ]

        def make_softmax_ctx(score_scale):
            return types.SimpleNamespace(fm_fast=fm_fast, score_scale_log2e=score_scale)

        def mask_scores(scores, limit):
            """-inf for the tokens at or past ``limit`` (tile-relative, less this
            lane's half offset)."""
            negative_inf = fx.Float32(float("-inf"))
            return [
                (fx.Int32(strip * 32 + (i // 4) * 8 + (i % 4)) < limit).select(
                    fx.Float32(scores[strip * 16 + i]), negative_inf
                )
                for strip in range_constexpr(2)
                for i in range_constexpr(16)
            ]

        def load_v_chunk(lane_bases, dc):
            """The V^T operand of chunk dc: four transposed reads, as assembly the
            waitcnt pass does not see. Left to it, every PV MFMA would wait for
            all LDS reads, prefetched chunks included; wait_v_chunk waits for
            exactly the reads the MFMA needs."""
            lines = [
                f"ds_read_b64_tr_b8 ${rp}, $4 offset:"
                f"{rp * TOKEN_GROUP_BYTES + (dc // 2) * BLOCK_BYTES}"
                for rp in range_constexpr(4)
            ]
            pair_ty = T.vec(2, T.i32)
            result = llvm.inline_asm(
                ir.Type.parse(
                    "!llvm.struct<(" + ", ".join(["vector<2xi32>"] * 4) + ")>"
                ),
                [as_mlir_value(lane_bases[dc % 2])],
                "\n".join(lines),
                "=&v,=&v,=&v,=&v,v,~{memory}",
                has_side_effects=True,
            )
            chunks = [
                Vec(llvm.extractvalue(pair_ty, result, [rp]))
                for rp in range_constexpr(4)
            ]
            v01 = chunks[0].shuffle(chunks[1], list(range(4)))
            v23 = chunks[2].shuffle(chunks[3], list(range(4)))
            return v01.shuffle(v23, list(range(8)))

        def wait_v_chunk(operand, reads_after):
            """Wait until at most ``reads_after`` LDS reads issued after this
            operand's are outstanding; the tie orders the MFMA behind it."""
            return Vec(
                llvm.inline_asm(
                    T.vec(8, T.i32),
                    [as_mlir_value(operand)],
                    f"s_waitcnt lgkmcnt({reads_after})",
                    "=v,0",
                    has_side_effects=True,
                )
            )

        def accumulate_pv(base, p_operand, p_scale, outs, interleave=None):
            """O^T += V^T P^T; one step of ``interleave`` after each chunk."""
            updated = []
            lane_bases = [base + tr_lane_offsets[p] for p in range_constexpr(2)]
            pending = [
                load_v_chunk(lane_bases, dc) for dc in range_constexpr(PV_PREFETCH)
            ]
            for dc in range_constexpr(PV_D_CHUNKS):
                current = pending.pop(0)
                if const_expr(dc + PV_PREFETCH < PV_D_CHUNKS):
                    pending.append(load_v_chunk(lane_bases, dc + PV_PREFETCH))
                current = wait_v_chunk(current, 4 * len(pending))
                updated.append(mfma(current, p_operand, outs[dc], p_scale))
                rocdl.sched_barrier(0)
                if const_expr(interleave is not None):
                    next(interleave, None)
                    rocdl.sched_barrier(0)
            if const_expr(interleave is not None):
                _drain(interleave)
            return updated

        def kv_slot_after(slot, step):
            return (slot + step) & (KV_STAGES - 1)

        def gather_next(tile, tile_start, slot):
            """Iteration ``tile``'s DMAs: indices INDEX_LOOKAHEAD tiles ahead, then
            the KV of tile + KV_LOOKAHEAD into the slot tile - 1 freed."""
            _wait_vmcnt_and_barrier(vmcnt_after_tile)
            index_slot = (tile + KV_LOOKAHEAD) & (INDEX_STAGES - 1)
            page_indices = [
                read_page_index(index_slot, tg) for tg in gathered_token_groups()
            ]
            issue_page_indices(
                tile_start + INDEX_LOOKAHEAD * KV_TILE_TOKENS,
                (tile + INDEX_LOOKAHEAD) & (INDEX_STAGES - 1),
            )
            for i, token_group in enumerate(gathered_token_groups()):
                issue_kv_group(
                    kv_slot_after(slot, KV_LOOKAHEAD), page_indices[i], token_group
                )

        def next_tile(tile, tile_start, slot):
            """A compute wave's per-iteration step: gather unless the loader does."""
            if const_expr(loader_gathers):
                _asm("s_barrier", (), "~{memory}")
            else:
                gather_next(tile, tile_start, slot)

        def attend_tiles(
            kv_start, last_tile_start, row_end, mask_from, q_operands, score_scale
        ):
            """Software-pipelined pass over the item's tiles (tile 0 has landed):
            iteration j interleaves QK(j + 1) with the exp of tile j, then PV(j)
            with the row max of tile j + 1."""
            negative_inf = fx.Float32(float("-inf"))
            softmax_ctx = make_softmax_ctx(score_scale)

            def masked_scores(scores, tile_start):
                if tile_start + KV_TILE_TOKENS > mask_from:
                    scores = mask_scores(scores, row_end - tile_start - half * 4)
                return scores

            first = masked_scores(
                compute_qk(kv_slot_address(fx.Int32(0)), q_operands), kv_start
            )
            decided = []
            _drain(
                _max_stepper(softmax_ctx, first, negative_inf, negative_inf, decided)
            )
            new_max, reference, shift, bias = decided
            state = (
                [
                    fx.Int32(0),
                    fx.Int32(0),
                    new_max,
                    reference,
                    fx.Float32(0.0),
                    shift,
                    bias,
                ]
                + first
                + [fx.full(16, 0.0, fx.Float32) for _ in range_constexpr(PV_D_CHUNKS)]
            )
            n_scalar = 7

            def pipeline_step(state, tile_start):
                tile = fx.Int32(state[0])
                slot = fx.Int32(state[1])
                running_max, reference, running_sum, shift, bias = [
                    fx.Float32(state[2 + i]) for i in range_constexpr(5)
                ]
                scores = state[n_scalar : n_scalar + 32]
                outs = [
                    Vec(state[n_scalar + 32 + dc])
                    for dc in range_constexpr(PV_D_CHUNKS)
                ]

                next_tile(tile, tile_start, slot)
                exp_out = []
                next_scores = compute_qk(
                    kv_slot_address(kv_slot_after(slot, 1)),
                    q_operands,
                    _exp_stepper(
                        softmax_ctx, scores, shift, bias, running_sum, exp_out
                    ),
                )
                running_sum, p_operand, p_scale = exp_out
                next_scores = masked_scores(next_scores, tile_start + KV_TILE_TOKENS)
                decided = []
                outs = accumulate_pv(
                    kv_slot_address(slot),
                    p_operand,
                    p_scale,
                    outs,
                    _max_stepper(
                        softmax_ctx, next_scores, running_max, reference, decided
                    ),
                )
                running_max, reference, shift, bias = decided
                return (
                    [tile + 1, kv_slot_after(slot, 1), running_max, reference]
                    + [running_sum, shift, bias]
                    + list(next_scores)
                    + outs
                )

            for tile_start in range(
                kv_start, last_tile_start, fx.Int32(KV_TILE_TOKENS)
            ):
                state = pipeline_step(state, fx.Int32(tile_start))
            exp_out = []
            _drain(
                _exp_stepper(
                    softmax_ctx,
                    state[n_scalar : n_scalar + 32],
                    fx.Float32(state[5]),
                    fx.Float32(state[6]),
                    fx.Float32(state[4]),
                    exp_out,
                )
            )
            running_sum, p_operand, p_scale = exp_out
            outs = accumulate_pv(
                kv_slot_address(fx.Int32(state[1])),
                p_operand,
                p_scale,
                [Vec(state[n_scalar + 32 + dc]) for dc in range_constexpr(PV_D_CHUNKS)],
            )
            return fx.Float32(state[3]), running_sum, outs

        def gather_tiles(kv_start, last_tile_start):
            state = [fx.Int32(0), fx.Int32(0)]
            for tile_start in range(
                kv_start, last_tile_start, fx.Int32(KV_TILE_TOKENS)
            ):
                tile_start = fx.Int32(tile_start)
                tile = fx.Int32(state[0])
                slot = fx.Int32(state[1])
                gather_next(tile, tile_start, slot)
                state = [tile + 1, kv_slot_after(slot, 1)]

        stage_base = (
            lds_addr0 + (KV_STAGES - 1) * KV_TILE_BYTES + wave_id * STAGE_BYTES_PER_WAVE
        )

        def finish_item(
            reference,
            running_sum,
            outs,
            partial_qo_loc,
            qo_start,
            row_valid,
            rows_in_item,
        ):
            """Normalize this lane's row and store it, final (bf16) or split (fp32)."""
            lhs, rhs = _reduction_pair(running_sum)
            with fx.fastmath(fm_fast):
                row_sum = fx.Float32(lhs) + fx.Float32(rhs)
            has_mass = row_sum > fx.Float32(0.0)
            output_scale = (
                has_mass.select(
                    fx.Float32(rocdl.rcp(T.f32, row_sum.ir_value())), fx.Float32(0.0)
                )
                * kv_descale
            )
            lse = has_mass.select(
                (reference + fmath.log2(row_sum)) * fx.Float32(LN2),
                fx.Float32(float("-inf")),
            )

            def store_output(rsrc, row_base, as_bf16):
                """Stage STAGE_COLUMNS columns of the wave's 32 rows in its share
                of KV slot 3 (untouched until the next item's first barrier),
                then store whole row segments: 16 bytes per lane, contiguous
                across lanes."""
                elem_bytes = 2 if as_bf16 else 4
                pitch = STAGE_COLUMNS * elem_bytes + 16
                lanes_per_row = STAGE_COLUMNS * elem_bytes // 16
                rows_per_store = WAVE_SIZE // lanes_per_row
                staging = stage_base + l32 * pitch + half * 4 * elem_bytes
                read_row = lane // lanes_per_row
                read_offset = read_row * pitch + (lane % lanes_per_row) * 16
                first_row = (
                    row_base * num_q_heads + wave_id * ROWS_PER_WAVE
                ) * V_HEAD_DIM
                for chunk in range_constexpr(V_HEAD_DIM // STAGE_COLUMNS):
                    for c in range_constexpr(STAGE_COLUMNS // 32):
                        dc = chunk * (STAGE_COLUMNS // 32) + c
                        for quad in range_constexpr(4):
                            values = Vec.from_elements(
                                [
                                    outs[dc][quad * 4 + i] * output_scale
                                    for i in range_constexpr(4)
                                ],
                                fx.Float32,
                            )
                            if const_expr(as_bf16):
                                values = values.to(fx.BFloat16).bitcast(fx.Int32)
                            else:
                                values = values.bitcast(fx.Int32)
                            fx.ptr_store(
                                values,
                                lds_ptr(staging + (c * 32 + quad * 8) * elem_bytes),
                            )
                    for k in range_constexpr(ROWS_PER_WAVE // rows_per_store):
                        row = k * rows_per_store + read_row
                        data = lds_read_b128(
                            stage_base + read_offset + k * rows_per_store * pitch
                        )
                        buffer_ops.buffer_store(
                            data,
                            rsrc,
                            (first_row + row * V_HEAD_DIM + chunk * STAGE_COLUMNS)
                            * elem_bytes
                            + (lane % lanes_per_row) * 16,
                            mask=wave_id * ROWS_PER_WAVE + row < rows_in_item,
                            offset_is_bytes=True,
                        )
                    rocdl.sched_barrier(0)

            def store_lse(rsrc, row_base):
                if row_valid & (half == fx.Int32(0)):
                    buffer_ops.buffer_store(lse, rsrc, row_base * num_q_heads + my_row)

            if partial_qo_loc >= fx.Int32(0):
                store_output(split_rsrc, partial_qo_loc, bool(split_bf16))
                store_lse(split_lse_rsrc, partial_qo_loc)
            else:
                store_output(final_rsrc, qo_start, True)
                if const_expr(write_final_lse):
                    store_lse(final_lse_rsrc, qo_start)

        def attend_item(
            kv_start, last_tile_start, row_end, mask_from, q_operands, score_scale, item
        ):
            reference, running_sum, outs = attend_tiles(
                kv_start, last_tile_start, row_end, mask_from, q_operands, score_scale
            )
            if const_expr(loader_gathers):
                # Nothing of this wave's is in flight: its vmcnt would only
                # count the previous item's output stores.
                _asm("s_barrier", (), "~{memory}")
            else:
                _wait_vmcnt_and_barrier(0)
            finish_item(reference, running_sum, outs, *item)

        def gather_item(kv_start, last_tile_start):
            gather_tiles(kv_start, last_tile_start)
            _wait_vmcnt_and_barrier(0)

        def gather_prologue(kv_start):
            """What iterations -3..-1 of the loop would have issued (indices of
            tiles 2-4, KV of tiles 0-2) behind the indices of tiles 0 and 1, then
            wait for tile 0 and pass the item's first barrier."""
            assert KV_LOOKAHEAD == 3 and INDEX_LOOKAHEAD == 5
            issue_page_indices(kv_start, fx.Int32(0))
            issue_page_indices(kv_start + KV_TILE_TOKENS, fx.Int32(1))
            _wait_vmcnt(0)
            kv_dmas = gathered_groups * COLUMN_GROUPS
            for tile in range_constexpr(KV_LOOKAHEAD):
                if const_expr(tile == 2):
                    # The indices of tile 2 came before tiles 0 and 1.
                    _wait_vmcnt(min(2 * kv_dmas + 1, MAX_VMCNT))
                index_tile = tile + 2
                issue_page_indices(
                    kv_start + index_tile * KV_TILE_TOKENS,
                    fx.Int32(index_tile % INDEX_STAGES),
                )
                issue_kv_tile(fx.Int32(tile), fx.Int32(tile))
            _wait_vmcnt_and_barrier(min(2 * iteration_dmas, MAX_VMCNT))

        work_start = fx.Int32(rocdl.readfirstlane(T.i32, work_indptr[worker]))
        work_end = fx.Int32(rocdl.readfirstlane(T.i32, work_indptr[worker + 1]))

        for work_idx in range(work_start, work_end, fx.Int32(1)):
            work_row = fx.Int32(work_idx) * WORK_INFO_DWORDS
            info = [
                Vec(buf_load_scalar(work_info_rsrc, work_row + h * 4, dwords=4))
                for h in range_constexpr(2)
            ]
            partial_qo_loc = fx.Int32(info[0][1])
            qo_start = fx.Int32(info[0][2])
            qo_end = fx.Int32(info[0][3])
            kv_start = fx.Int32(info[1][0])
            kv_end = fx.Int32(info[1][1])
            kv_offset = fx.Int32(info[1][2])

            q_len = qo_end - qo_start
            rows = q_len * num_q_heads
            row_valid = my_row < rows
            safe_row = row_valid.select(my_row, rows - 1)
            row_end = kv_end
            # The first token some row of the item may not see.
            mask_from = kv_end
            if const_expr(causal):
                hidden = q_len - 1 - my_q_pos - kv_offset
                hidden = (hidden > fx.Int32(0)).select(hidden, fx.Int32(0))
                row_end = kv_end - hidden
                most_hidden = q_len - 1 - kv_offset
                most_hidden = (most_hidden > fx.Int32(0)).select(
                    most_hidden, fx.Int32(0)
                )
                mask_from = kv_end - most_hidden

            tokens = kv_end - kv_start
            # At least one tile: an empty item attends over a fully masked one.
            tile_count = (tokens > fx.Int32(KV_TILE_TOKENS)).select(
                (tokens + KV_TILE_TOKENS - 1) // KV_TILE_TOKENS, fx.Int32(1)
            )
            last_tile_start = kv_start + (tile_count - 1) * KV_TILE_TOKENS
            item = (partial_qo_loc, qo_start, row_valid, rows)
            attend_args = (kv_start, last_tile_start, row_end, mask_from)

            if const_expr(loader_gathers):
                if wave_id < fx.Int32(m_waves):
                    q_operands, score_scale = prepare_q(qo_start, safe_row)
                    _wait_vmcnt_and_barrier(0)
                    attend_item(*attend_args, q_operands, score_scale, item)
                else:
                    gather_prologue(kv_start)
                    gather_item(kv_start, last_tile_start)
            else:
                q_operands, score_scale = prepare_q(qo_start, safe_row)
                gather_prologue(kv_start)
                attend_item(*attend_args, q_operands, score_scale, item)

    kernel(
        ptr_r,
        ptr_lse,
        ptr_final,
        ptr_final_lse,
        ptr_q,
        ptr_kv,
        kv_page_indices,
        work_indptr,
        work_info_set,
        q_scale,
        kv_scale,
        softmax_scale,
        num_pages,
        num_page_indices,
        total_q,
        num_split_rows,
    ).launch(
        grid=(num_cus, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


launch_mla_pagesize1_fp8_fp8.compile_hints = {
    "waves_per_eu": 1,
}
