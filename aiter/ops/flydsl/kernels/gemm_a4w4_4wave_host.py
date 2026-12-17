# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The 4-wave MXFP4 (A4W4) GEMM as a host for ``GemmHooks`` (``gemm_hooks``), gfx950.

C = A * B^T in BF16 from FP4 E2M1 operands with one E8M0 scale per 32 K values, in the
formats of AITER's ASM A4W4 GEMM (``gemm_a4w4_asm``): A and its scales as
``get_hip_quant(QuantType.per_1x32)(x, shuffle=True)`` returns them (codes ``[M, K / 2]``
row-major, scales in ``shuffle_scale``'s layout); B the codes of the weight's rows in the
host layout (``host_weight_order``), preshuffled by ``shuffle_weight(layout=(16, 16))``,
and its scales shuffled as A's. K is a multiple of 256.

The main loop follows the ASM kernels (``hsa/gfx950/f4gemm``): K256 tiles in LDS, each
128-byte row segment of A moved whole by ``buffer_load_dwordx4 ... lds``, eight rows per
instruction, its 16-byte chunks placed at ``chunk ^ (row & 6)`` as the ASM kernels place
them; ``v_mfma_scale_f32_16x16x128_f8f6f4`` into AGPRs, op_sel picking each operand's
scale byte. Where the ASM kernels stack four waves along N and load the weights straight
into VGPRs, a 2x2 wave grid gives each wave the 128x128 tile ``qk_prep_epilogue`` stores,
and the weights go through LDS too: a preshuffled 16-row group's K half is one 1 KB MFMA
operand, copied as it is. The activations are the MFMA's first operand, so lane ``l`` of
output tile (i, j) holds row ``16 i + 4 (l // 16) + r`` in register ``r``; B tile ``j`` of a
128-row group holds the group's rows ``8 k + j``, so lane ``l`` holds column
``8 (l % 16) + j`` and the eight tiles give it eight adjacent columns. The shared epilogue
(``StoreCRows``: bias, Q/K prep, maxima) then applies as it is, to FP32 accumulators the
scaled MFMA has already scaled (``Fp32Source``).

K loop, as ``gemm_a6w6_4wave``'s with two stages: K tile ``t + 2`` is loaded into tile
``t``'s stage during tile ``t``, and tile ``t + 1``'s operands and scales are read into
VGPRs, each operand after its register's last MFMA of tile ``t``. One barrier per tile:
before it each wave waits for tile ``t + 1``'s loads and for its own reads of tile ``t``'s
stage. Rows past M or N are in the loads' per-lane offsets, which the buffer bound reads
as zero.

``Columns`` (FP32) is ``StoreCRows``' column operand, which holds no column scales here:
with a bias the N biases, then the prep's column vectors (``PrepSpec.pack_columns`` with
no scales).

Modes: one projection (``roles == 1``), plain or with the bias, prep or maxima epilogue,
persistent over ``num_cu`` workgroups (one per block if there are fewer) or one block
per workgroup; or ``roles`` column blocks of one fused weight (Q/K/V), persistent, with
``hooks`` under the ``gemm_hooks`` contract. A workgroup runs its blocks one after
another: a block's prologue starts after the previous block's epilogue.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx

# The LLVM dialect is used only for inline assembly at instructions FlyDSL cannot
# represent through its stable surface: the M0-addressed LDS DMA and the FP4 scaled MFMA
# into AGPRs.
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_cdna4_num_xcds
from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import _lds_load, _readfirstlane

# The host layout is the shared epilogue's, the same for every host.
from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import (  # noqa: F401
    host_weight_order,
)
from aiter.ops.flydsl.kernels.gemm_a8w8_8wave import _xcd_swizzle_any
from aiter.ops.flydsl.kernels.gemm_hooks import (
    GemmHooks,
    make_host_steps,
    name_suffix,
    role_block_coords,
    validate_roles,
)
from aiter.ops.flydsl.kernels.kernels_common import (
    ceildiv,
    format_kernel_name,
    per_device_cache,
    set_slp_vectorize_once_used,
)
from aiter.ops.flydsl.kernels.qk_prep import PrepSpec
from aiter.ops.flydsl.kernels.qk_prep_epilogue import (
    Fp32Source,
    StoreCRows,
    mfma_drain,
)

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 256
N_WAVES = 4
WAVE_ROWS = 128
TILE = 16
WAVE_TILES = WAVE_ROWS // TILE
STAGES = 2
ROW_BYTES = BLOCK_K // 2  # a row's FP4 codes in one K tile
OPERAND_BYTES = BLOCK_M * ROW_BYTES
SCALE_BYTES = BLOCK_M * BLOCK_K // 32
# A stage: the A tile, the B tile, the A scales, the B scales.
B_OFFSET = OPERAND_BYTES
A_SCALES_OFFSET = 2 * OPERAND_BYTES
B_SCALES_OFFSET = A_SCALES_OFFSET + SCALE_BYTES
STAGE_BYTES = 2 * OPERAND_BYTES + 2 * SCALE_BYTES
OPERAND_LOADS = OPERAND_BYTES // (N_WAVES * 1024)  # 1 KB loads per wave and operand
SCALE_LOADS = SCALE_BYTES // (N_WAVES * 256)  # dword loads per wave and scale tile
GROUPS = OPERAND_LOADS // 2  # 16-row weight groups per wave
TILE_VMEM = 2 * OPERAND_LOADS + 2 * SCALE_LOADS
CFG_E2M1 = 4  # cbsz / blgp: FP4 E2M1 for both operands


def _buffer_rsrc(tensor, nbytes):
    view = fx.rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=nbytes)
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(view))


def _stage_m0(stage_ptrs, offset):
    """Each stage's LDS address plus ``offset``, in an SGPR."""
    return [
        fx.Int32(_readfirstlane(fx.Int32(fx.ptrtoint(ptr)) + offset))
        for ptr in stage_ptrs
    ]


def _lds_dma(instruction, m0, voffset, rsrc, soffset, waits):
    # LLVM neither counts these loads in vmcnt, so the K loop waits for them explicitly,
    # nor inserts hazard wait states before inline asm. It writes M0 for the operand,
    # and the load needs one wait state after that write. It may also write an SGPR
    # operand with v_readlane or v_readfirstlane right before the load, and a VMEM read
    # of a VALU-written SGPR needs five. ``waits`` wait states precede the load.
    _llvm.inline_asm(
        res=None,
        operands_=[
            fx.Int32(voffset).ir_value(),
            rsrc,
            fx.Int32(soffset).ir_value(),
            fx.Int32(m0).ir_value(),
        ],
        asm_string=(f"s_nop {waits - 1}\n" if waits else "")
        + f"{instruction} $0, $1, $2 offen lds",
        constraints="v,s,s,{m0}",
        has_side_effects=True,
    )


class LdsDma:
    """One ``buffer_load_* ... lds`` and its M0 value, ``m0()``.

    Called without ``m0`` it computes the value and takes five wait states, which cover
    LLVM's M0 write and any VALU write of an operand before it. Given the value, which
    the MFMA before it took (``_mfma``'s ``m0``), M0 was written an instruction earlier
    and it issues at once, unless ``nop`` gives it the five wait states too.
    """

    def __init__(self, instruction, m0, voffset, rsrc, soffset, nop):
        self.instruction = instruction
        self.m0 = m0
        self.voffset = voffset
        self.rsrc = rsrc
        self.soffset = soffset
        self.nop = nop

    def __call__(self, m0=None):
        waits = 5 if self.nop or m0 is None else 0
        m0 = self.m0() if m0 is None else m0
        _lds_dma(self.instruction, m0, self.voffset, self.rsrc, self.soffset, waits)


class G2SRows:
    """``buffer_load_dwordx4 ... lds`` of a wave's 8 KB share of an A K tile.

    Load ``q`` moves the block's rows ``32 q + 8 wave_id`` to ``+ 7`` whole: lane ``x``
    reads 16-byte chunk ``x % 8 ^ (row & 6)`` of row ``x // 8``, so chunk ``c`` of a row
    lands at ``16 (c ^ (row & 6))`` of the row's 128 LDS bytes. The K tile is the uniform
    offset.
    """

    def __init__(
        self, tensor, nbytes, row_bytes, wave_id, lane_id, stage_ptrs, row0, nop
    ):
        self.rsrc = _buffer_rsrc(tensor, nbytes)
        row = row0 + wave_id * 8 + lane_id // 8
        chunk = (lane_id % 8) ^ ((lane_id // 8) & 6)
        self.voffsets = [
            (row + 32 * q) * row_bytes + chunk * 16 for q in range(OPERAND_LOADS)
        ]
        self.m0 = _stage_m0(stage_ptrs, wave_id * 1024)
        self.nop = nop

    def ops(self, t, stage):
        soffset = fx.Int32(t * ROW_BYTES)
        return [
            LdsDma(
                "buffer_load_dwordx4",
                lambda q=q: self.m0[stage] + q * N_WAVES * 1024,
                self.voffsets[q],
                self.rsrc,
                soffset,
                self.nop,
            )
            for q in range(OPERAND_LOADS)
        ]


class G2SWeights:
    """``buffer_load_dwordx4 ... lds`` of a wave's 8 KB share of a B K tile.

    A preshuffled 16-row group's K tile is 2 KB: one 1 KB MFMA operand per K half, in
    lane order. The wave moves its four groups' operands as they are; the block's group
    ``g`` K half ``h`` lands at ``1024 (2 g + h)``.
    """

    def __init__(
        self, tensor, nbytes, row_bytes, wave_id, lane_id, stage_ptrs, row0, nop
    ):
        self.rsrc = _buffer_rsrc(tensor, nbytes)
        group0 = row0 // 16 + wave_id * GROUPS
        self.voffsets = [
            (group0 + g) * 16 * row_bytes + lane_id * 16 for g in range(GROUPS)
        ]
        self.m0 = _stage_m0(stage_ptrs, B_OFFSET + wave_id * GROUPS * 2048)
        self.nop = nop

    def ops(self, t, stage):
        soffsets = [fx.Int32(t * 2048 + h * 1024) for h in range(2)]
        return [
            LdsDma(
                "buffer_load_dwordx4",
                lambda g=g, h=h: self.m0[stage] + (2 * g + h) * 1024,
                self.voffsets[g],
                self.rsrc,
                soffsets[h],
                self.nop,
            )
            for g in range(GROUPS)
            for h in range(2)
        ]


class G2SScales:
    """``buffer_load_dword ... lds`` of a wave's 512 bytes of one operand's scale tile.

    The shuffled layout keeps a 32-row group's scales of one K tile in 256 bytes, dword
    ``l`` for MFMA lane ``l``: byte ``r + 2 h`` for the group's 16-row half ``r`` and K
    half ``h``. The tile's eight groups are gathered so that lane ``l`` of the wave on row
    half ``w`` finds its four groups' dwords at ``1024 w + 16 l``: LDS dword ``p`` holds
    group ``4 (p // 256) + p % 4``'s dword ``p % 256 // 4``.
    """

    def __init__(
        self, tensor, nbytes, k_tiles, wave_id, lane_id, stage_ptrs, row0, region, nop
    ):
        self.rsrc = _buffer_rsrc(tensor, nbytes)
        self.voffsets = []
        for k in range(SCALE_LOADS):
            p = (wave_id * SCALE_LOADS + k) * 64 + lane_id
            group = row0 // 32 + 4 * (p // 256) + p % 4
            self.voffsets.append(group * (k_tiles * 256) + (p % 256) // 4 * 4)
        self.m0 = _stage_m0(stage_ptrs, region + wave_id * SCALE_LOADS * 256)
        self.nop = nop

    def ops(self, t, stage):
        soffset = fx.Int32(t * 256)
        return [
            LdsDma(
                "buffer_load_dword",
                lambda k=k: self.m0[stage] + k * 256,
                self.voffsets[k],
                self.rsrc,
                soffset,
                self.nop,
            )
            for k in range(SCALE_LOADS)
        ]


def _mfma(a, b, scale_a, scale_b, i, j, h, c, m0=None):
    """``c is None`` starts the accumulation from an inline zero.

    The accumulators are pinned to AGPRs as in the other hosts. Byte ``i % 2 + 2 h`` of
    ``scale_a`` belongs to A row block ``i`` and K half ``h``, byte ``j % 2 + 2 h`` of
    ``scale_b`` to B row block ``j``; op_sel and op_sel_hi hold the byte's low and high
    bit. ``m0``, unused by the MFMA, makes LLVM write M0 before it for the ``LdsDma``
    that follows.
    """
    sel = f"op_sel:[{i % 2},{j % 2},0] op_sel_hi:[{h},{h},0]"
    fmt = f"cbsz:{CFG_E2M1} blgp:{CFG_E2M1}"
    operands = [
        Vec(a).ir_value(),
        Vec(b).ir_value(),
        fx.Int32(scale_a).ir_value(),
        fx.Int32(scale_b).ir_value(),
    ]
    if c is None:
        asm = f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, 0, $3, $4 {sel} {fmt}"
        constraints = "=a,v,v,v,v"
    else:
        asm = f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, $5, $3, $4 {sel} {fmt}"
        constraints = "=a,v,v,v,v,0"
        operands.append(Vec(c).ir_value())
    if m0 is not None:
        constraints += ",{m0}"
        operands.append(fx.Int32(m0).ir_value())
    return _llvm.inline_asm(
        res=fx.Vector.make_type(4, fx.Float32),
        operands_=operands,
        asm_string=asm,
        constraints=constraints,
        has_side_effects=True,
    )


class Schedule:
    """A K tile's MFMA order and the slots of its barrier, reads and VMEM ops.

    The tile's two K halves run one after the other, each in ``gemm_a6w6_4wave``'s order:
    ``mblk_n`` B row blocks at a time swept over the eight A blocks, so B blocks are dead
    after their sweep and A blocks after the half's last sweep. The barrier follows MFMA
    ``bar``; each operand is re-read after its last MFMA and the barrier, the first half's
    during the second half, the second half's as the tile ends. The tile's VMEM ops take
    the slots after the barrier that hold no read: one every ``vmem_gap`` MFMAs from the
    barrier on, or with ``vmem_gap`` 0 spread evenly over the tile.
    """

    def __init__(self, mblk_n=2, bar=8, vmem_gap=0):
        assert mblk_n in (2, 4)
        self.mblk_n = mblk_n
        self.order = [
            (h, j, i)
            for h in range(2)
            for g in range(WAVE_TILES // mblk_n)
            for i in range(WAVE_TILES)
            for j in range(g * mblk_n, (g + 1) * mblk_n)
        ]

        def last(h, operand, block):
            return max(
                k
                for k, cell in enumerate(self.order)
                if cell[0] == h and cell[operand] == block
            )

        self.last_b = {
            (h, j): last(h, 1, j) for h in range(2) for j in range(WAVE_TILES)
        }
        self.last_a = {
            (h, i): last(h, 2, i) for h in range(2) for i in range(WAVE_TILES)
        }
        self.bar = bar
        assert 0 <= bar < min(min(self.last_b.values()), min(self.last_a.values()))
        read_slots = {
            max(s, bar) for s in list(self.last_b.values()) + list(self.last_a.values())
        }
        free = [k for k in range(bar + 1, len(self.order)) if k not in read_slots]
        self.vmem_gap = vmem_gap
        if vmem_gap:
            slots = []
            for k in free:
                if len(slots) < TILE_VMEM and (not slots or k >= slots[-1] + vmem_gap):
                    slots.append(k)
        else:
            slots = [free[k * len(free) // TILE_VMEM] for k in range(TILE_VMEM)]
        assert len(slots) == TILE_VMEM
        self.vmem_slots = slots

    def last_tile_slots(self, n):
        """Slots of ``n`` VMEM ops in a block's last tile, which reads nothing: spread
        evenly after the barrier."""
        free = range(self.bar + 1, len(self.order))
        return [free[k * len(free) // n] for k in range(n)]

    @property
    def tag(self):
        gap = f"g{self.vmem_gap}" if self.vmem_gap else ""
        return f"m8{self.mblk_n}b{self.bar}{gap}"


@per_device_cache
def compile_a4w4_host_4w(
    *,
    K: int,
    xcd_swizzle: int = 8,
    num_cu: int = 0,
    num_xcds: int | None = None,
    mblk_n: int = 2,
    bar: int = 8,
    vmem_gap: int = 0,
    prefetch_next: bool = False,
    load_nop: bool = False,
    bias: bool = False,
    prep: PrepSpec | None = None,
    amax: bool = False,
    roles: int = 1,
    role_cols: int = 0,
    hooks: GemmHooks | None = None,
    col_amax_offset: int | None = None,
):
    """Compile, once per configuration, the launcher of one A4W4 host kernel.

    ``K`` is the contraction dimension, a positive multiple of 256. ``mblk_n``, ``bar``
    and ``vmem_gap`` pick the K tile's ``Schedule``. ``prefetch_next`` (persistent grids)
    loads a block's first two tiles under the previous block of its role's last tile and
    epilogue. ``load_nop`` gives each K-loop operand load the five wait states that a
    VMEM read of a VALU-written SGPR needs, as the loads before the K loop always get.
    A build needs them when SGPR pressure makes LLVM restore a load's operand with
    ``v_readlane`` right before it, which its dumped ISA shows.

    ``prep`` (a ``PrepSpec``, whose ``bias`` replaces ``bias``) applies the Q/K prep in
    the epilogue, from its FP32 tables (``PrepSpec.pack_tables``), and writes FP32
    ``[2, M, N // 128]`` partials: the row-factor op's per-head partials, then per-head
    maxima of the stored output. ``amax`` (without ``prep``) writes the same buffer but
    only its maxima half. N is a multiple of 128, one head per 128 columns.
    ``roles > 1`` needs ``prep``, ``hooks`` and ``num_cu``: the prep applies to every role
    but the last, C is planar ``[roles, M, role_cols]`` and ``aux`` starts with the block
    counters. ``col_amax_offset`` makes the last role also write FP32 per-column maxima of
    its stored output to ``aux`` plus that many bytes, ``[ceil(M / 128), role_cols]``.
    """
    if K % BLOCK_K or K < BLOCK_K:
        raise ValueError(f"K must be a positive multiple of {BLOCK_K}, got {K}")
    if prep is not None and not isinstance(prep, PrepSpec):
        raise TypeError(f"prep must be a PrepSpec or None, got {prep!r}")
    if prep is not None and bias and not prep.bias:
        raise ValueError("bias=True conflicts with a PrepSpec without bias")
    if prep is not None and amax:
        raise ValueError("amax is for an output without a prep, which writes its own")
    if prep is not None:
        bias = prep.bias
    if num_xcds is None:
        num_xcds = get_cdna4_num_xcds() if xcd_swizzle > 0 else 8
    num_xcds = int(num_xcds)
    validate_roles(
        roles=roles,
        role_cols=role_cols,
        block_n=BLOCK_N,
        hooks=hooks,
        prep=prep,
        num_cu=num_cu,
        num_xcds=num_xcds,
        xcd_swizzle=xcd_swizzle,
        col_amax_offset=col_amax_offset,
    )
    persistent = num_cu > 0
    prefetching = persistent and prefetch_next
    if roles > 1:
        after_block, end_role = make_host_steps(hooks)
    sched = Schedule(mblk_n, bar, vmem_gap)
    K_TILES = K // BLOCK_K
    K_BYTES = K // 2
    # Tiles 0 .. LOADING - 1 load the tile two ahead.
    LOADING = K_TILES - STAGES
    TRIPS = max(0, (LOADING - 1) // STAGES)
    STATIC_FROM = 1 + TRIPS * STAGES
    FIRST_TILES = min(STAGES, K_TILES)
    NEXT_SLOTS = sched.last_tile_slots(FIRST_TILES * TILE_VMEM)

    _kname = format_kernel_name(
        f"flydsl_a4w4_host_4w_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_{sched.tag}"
        f"_1x{xcd_swizzle}_k{K}"
        + (f"_p{num_cu}" if persistent else "")
        + ("_pf" if prefetching else "")
        + ("_nop" if load_nop else "")
        + (f"_xcd{num_xcds}" if num_xcds != 8 else "")
        + ("_bias" if bias else "")
        + ("_prep" + prep.suffix if prep is not None else "")
        + ("_amax" if amax else "")
        + name_suffix(
            roles=roles,
            role_cols=role_cols,
            hooks=hooks,
            col_amax_offset=col_amax_offset,
        )
    )

    @fx.struct
    class SharedStorage:
        stage_0: fx.Array[fx.Int8, STAGE_BYTES, 16]
        stage_1: fx.Array[fx.Int8, STAGE_BYTES, 16]

    @flyc.kernel(name=_kname, known_block_size=[N_WAVES * 64, 1, 1])
    def kernel_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        aux: fx.Int64,
        h0: fx.Int64,
        h1: fx.Int64,
        h2: fx.Int64,
        h3: fx.Int64,
        h4: fx.Int64,
        h5: fx.Int64,
    ):
        m_blocks = ceildiv(c_m, BLOCK_M)
        n_blocks = ceildiv(c_n, BLOCK_N)
        hook_args = (h0, h1, h2, h3, h4, h5)
        # The operands' bounds; the shuffled scales have their rows padded to 256.
        a_bytes = fx.Int64(c_m) * K_BYTES
        b_bytes = fx.Int64(c_n) * K_BYTES
        a_scale_bytes = fx.Int64(m_blocks) * (BLOCK_M * K // 32)
        b_scale_bytes = fx.Int64(n_blocks) * (BLOCK_N * K // 32)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        stage_ptrs = [lds.stage_0.ptr, lds.stage_1.ptr]

        lane_id = fx.thread_idx.x % 64
        wave_id = fx.thread_idx.x // 64
        wave_m = wave_id // 2
        wave_n = wave_id % 2

        store_c = StoreCRows(
            Fp32Source(),
            Columns,
            C,
            c_m,
            c_n,
            bias=bias,
            prep=prep,
            tables=Tables,
            partials=Partials,
            amax=amax,
            planar_cols=role_cols if roles > 1 else 0,
        )

        def block_coords(block, role):
            if const_expr(roles > 1):
                return role_block_coords(
                    block,
                    role,
                    m_blocks=m_blocks,
                    role_cols=role_cols,
                    block_n=BLOCK_N,
                    xcd_swizzle=xcd_swizzle,
                    num_xcds=num_xcds,
                )
            if const_expr(xcd_swizzle > 0):
                return _xcd_swizzle_any(
                    m_blocks, n_blocks, xcd_swizzle, block, num_xcds
                )
            return block // n_blocks, block % n_blocks

        def block_rows(block, role):
            """The first A and B rows of ``block``."""
            block_m, block_n = block_coords(block, role)
            return fx.Int32(block_m) * BLOCK_M, fx.Int32(block_n) * BLOCK_N

        def loaders(a_row0, b_row0):
            common = (wave_id, lane_id, stage_ptrs)
            return (
                G2SRows(A, a_bytes, K_BYTES, *common, a_row0, load_nop),
                G2SWeights(B, b_bytes, K_BYTES, *common, b_row0, load_nop),
                G2SScales(
                    A_scale,
                    a_scale_bytes,
                    K_TILES,
                    *common,
                    a_row0,
                    A_SCALES_OFFSET,
                    load_nop,
                ),
                G2SScales(
                    B_scale,
                    b_scale_bytes,
                    K_TILES,
                    *common,
                    b_row0,
                    B_SCALES_OFFSET,
                    load_nop,
                ),
            )

        def first_tiles(g2s):
            """The VMEM ops of a block's tiles 0 and 1 (stages 0 and 1)."""
            return [
                op
                for t in range(FIRST_TILES)
                for loader in g2s
                for op in loader.ops(t, t)
            ]

        def issue(ops):
            for op in ops:
                op()

        def read_scales(stage):
            ptr = stage_ptrs[stage]
            return (
                _lds_load(ptr, A_SCALES_OFFSET + wave_m * 1024 + lane_id * 16, 16),
                _lds_load(ptr, B_SCALES_OFFSET + wave_n * 1024 + lane_id * 16, 16),
            )

        def read_a(stage, h, i):
            row = wave_m * WAVE_ROWS + i * TILE + lane_id % 16
            chunk = (4 * h + lane_id // 16) ^ (lane_id & 6)
            return _lds_load(stage_ptrs[stage], row * ROW_BYTES + chunk * 16, 16)

        def read_b(stage, h, j):
            block = (wave_n * WAVE_TILES + j) * 2 + h
            return _lds_load(
                stage_ptrs[stage], B_OFFSET + block * 1024 + lane_id * 16, 16
            )

        def flat_state(accs, a_ops, b_ops, scales):
            return (
                [accs[i][j] for i in range(WAVE_TILES) for j in range(WAVE_TILES)]
                + [a for half in a_ops for a in half]
                + [b for half in b_ops for b in half]
                + list(scales)
            )

        def unflat_state(values):
            values = list(values)
            accs = [
                [values.pop(0) for _ in range(WAVE_TILES)] for _ in range(WAVE_TILES)
            ]
            a_ops = [[values.pop(0) for _ in range(WAVE_TILES)] for _ in range(2)]
            b_ops = [[values.pop(0) for _ in range(WAVE_TILES)] for _ in range(2)]
            scales = (values.pop(0), values.pop(0))
            return accs, a_ops, b_ops, scales

        # The runtime loops stay in the kernel body, where FlyDSL rewrites them; the
        # helpers below hold none. A non-persistent grid runs one block per workgroup.
        grid = fx.Int32(num_cu) if const_expr(persistent) else fx.Int32(fx.grid_dim.x)
        for role in range_constexpr(roles):
            block0 = fx.Int32(fx.block_idx.x)
            if const_expr(roles > 1):
                block_end = m_blocks * (role_cols // BLOCK_N)
            else:
                block_end = m_blocks * n_blocks
            if const_expr(prefetching):
                # Each later block's first tiles load in its predecessor's last tile.
                first_ops = first_tiles(loaders(*block_rows(block0, role)))
                if block0 < block_end:
                    issue(first_ops)
            for block, bstate in range(block0, block_end, grid, init=[fx.Int32(0)]):
                block = fx.Int32(block)
                a_row0, b_row0 = block_rows(block, role)
                g2s = loaders(a_row0, b_row0)
                next_rows = None
                if const_expr(prefetching):
                    # The role's last block reloads itself, unread.
                    next_block = block + grid
                    next_block = (next_block < block_end).select(next_block, block)
                    next_rows = block_rows(next_block, role)
                # The wave's tile of the block; WaveTile maps its lanes.
                tile = store_c.tile(
                    a_row0 + wave_m * WAVE_ROWS, b_row0 + wave_n * WAVE_ROWS
                )
                # In a roles kernel the last role applies no prep and loads none of its
                # column vectors.
                apply_prep = role < roles - 1 if roles > 1 else None

                def tile_vmem(t, stage, g2s=g2s):
                    return [op for loader in g2s for op in loader.ops(t, stage)]

                def k_tile(
                    accs,
                    a_ops,
                    b_ops,
                    scales,
                    stage,
                    has_next,
                    prefetch,
                    tile_vmem=tile_vmem,
                    next_rows=next_rows,
                ):
                    """One K tile in LDS ``stage``. Before the barrier, tile ``t + 1``'s
                    loads, the last issued, must have landed. The last tile (no
                    ``has_next``) reads nothing; given the next block's ``next_rows``
                    it loads that block's first tiles once every wave has read this
                    block's last operands, else it only runs its MFMAs."""
                    prefetch_block = not has_next and next_rows is not None
                    next_stage = (stage + 1) % STAGES
                    new_a = [[None] * WAVE_TILES for _ in range(2)]
                    new_b = [[None] * WAVE_TILES for _ in range(2)]
                    new_scales = None
                    sa = [Vec(scales[0])[k] for k in range(4)]
                    sb = [Vec(scales[1])[k] for k in range(4)]
                    vmem = [] if prefetch is None else tile_vmem(*prefetch)
                    slots = sched.vmem_slots if has_next else NEXT_SLOTS
                    for idx, (h, j, i) in enumerate(sched.order):
                        # A VMEM slot's MFMA takes the op's M0 value.
                        m0 = None
                        if const_expr(len(vmem) > 0 and idx in slots):
                            m0 = vmem[0].m0()
                        accs[i][j] = _mfma(
                            a_ops[h][i],
                            b_ops[h][j],
                            sa[i // 2],
                            sb[j // 2],
                            i,
                            j,
                            h,
                            accs[i][j],
                            m0,
                        )
                        fx.rocdl.sched_barrier(0)
                        if const_expr(
                            idx < sched.bar or not (has_next or prefetch_block)
                        ):
                            continue
                        if const_expr(idx == sched.bar):
                            if const_expr(has_next):
                                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
                            else:
                                fx.rocdl.s_waitcnt(lgkmcnt=0)
                            fx.rocdl.sched_barrier(0)
                            fx.rocdl.s_barrier()
                            fx.rocdl.sched_barrier(0)
                            if const_expr(has_next):
                                new_scales = read_scales(next_stage)
                            else:
                                vmem = first_tiles(loaders(*next_rows))
                            fx.rocdl.sched_barrier(0)
                        if const_expr(len(vmem) > 0 and idx in slots):
                            vmem.pop(0)(m0)
                            fx.rocdl.sched_barrier(0)
                        if const_expr(not has_next):
                            continue
                        for hh in range_constexpr(2):
                            for jj in range_constexpr(WAVE_TILES):
                                if const_expr(
                                    new_b[hh][jj] is None
                                    and sched.last_b[(hh, jj)] <= idx
                                ):
                                    new_b[hh][jj] = read_b(next_stage, hh, jj)
                                    fx.rocdl.sched_barrier(0)
                            for ii in range_constexpr(WAVE_TILES):
                                if const_expr(
                                    new_a[hh][ii] is None
                                    and sched.last_a[(hh, ii)] <= idx
                                ):
                                    new_a[hh][ii] = read_a(next_stage, hh, ii)
                                    fx.rocdl.sched_barrier(0)
                    # Each VMEM op got one of its slots: a tile with a next tile has
                    # TILE_VMEM, the last tile one per op of the next block's.
                    assert not vmem
                    return accs, new_a, new_b, new_scales

                def static_step(accs, a_ops, b_ops, scales, t, k_tile=k_tile):
                    return k_tile(
                        accs,
                        a_ops,
                        b_ops,
                        scales,
                        t % STAGES,
                        t + 1 < K_TILES,
                        (t + STAGES, t % STAGES) if t < LOADING else None,
                    )

                def epilogue_loads(tile=tile, apply_prep=apply_prep):
                    # The bias and norm-weight loads land under the last tile's MFMAs.
                    values = [op() for op in store_c.load_ops(tile, apply_prep)]
                    fx.rocdl.sched_barrier(0)
                    return values

                # Prologue: tiles 0 and 1 in flight; wait for tile 0 and read it. The
                # ops issued since, if any, are the previous block's stores.
                if const_expr(not prefetching):
                    issue(first_tiles(g2s))
                fx.rocdl.s_waitcnt(vmcnt=TILE_VMEM if K_TILES > 1 else 0)
                fx.rocdl.s_barrier()
                scales = read_scales(0)
                a_ops = [
                    [read_a(0, h, i) for i in range_constexpr(WAVE_TILES)]
                    for h in range_constexpr(2)
                ]
                b_ops = [
                    [read_b(0, h, j) for j in range_constexpr(WAVE_TILES)]
                    for h in range_constexpr(2)
                ]
                accs = [[None] * WAVE_TILES for _ in range(WAVE_TILES)]

                epilogue_values = epilogue_loads() if K_TILES == 1 else []
                accs, a_ops, b_ops, scales = static_step(accs, a_ops, b_ops, scales, 0)
                if const_expr(TRIPS > 0):
                    for trip, state in range(
                        0, TRIPS, 1, init=flat_state(accs, a_ops, b_ops, scales)
                    ):
                        accs, a_ops, b_ops, scales = unflat_state(state)
                        t0 = fx.Int32(trip) * STAGES + 1
                        for u in range_constexpr(STAGES):
                            accs, a_ops, b_ops, scales = k_tile(
                                accs,
                                a_ops,
                                b_ops,
                                scales,
                                (1 + u) % STAGES,
                                True,
                                (t0 + u + STAGES, (1 + u) % STAGES),
                            )
                        results = yield flat_state(accs, a_ops, b_ops, scales)
                    accs, a_ops, b_ops, scales = unflat_state(results)
                for t in range_constexpr(STATIC_FROM, K_TILES):
                    if const_expr(t == K_TILES - 1):
                        epilogue_values = epilogue_loads()
                    accs, a_ops, b_ops, scales = static_step(
                        accs, a_ops, b_ops, scales, t
                    )
                # The epilogue's loads are asm, so LLVM does not wait for them; the
                # next block's, issued after them, may stay in flight.
                fx.rocdl.s_waitcnt(vmcnt=FIRST_TILES * TILE_VMEM if prefetching else 0)
                col_max = None
                if const_expr(col_amax_offset is not None and role == roles - 1):
                    col_max = aux + col_amax_offset
                store_c.store_tiles(
                    mfma_drain(accs), tile, epilogue_values, apply_prep, col_max=col_max
                )
                # Every wave's stores land, and every wave is done with LDS, before the
                # block is counted and the next block's loads refill the stages; when
                # prefetching, the last tile's barrier covers LDS and the next block's
                # prologue waits for its loads.
                if const_expr(roles > 1):
                    after_block(
                        role,
                        aux,
                        hook_args,
                        c_m,
                        tile.row_base,
                        tile.col_base,
                        block,
                        block0,
                    )
                elif const_expr(not prefetching):
                    fx.rocdl.s_waitcnt(vmcnt=0)
                    fx.barrier()
                _ = yield [bstate[0]]
            if const_expr(roles > 1):
                end_role(role, aux, hook_args, c_m)

    value_attrs = {
        "rocdl.waves_per_eu": 1,
        "rocdl.flat_work_group_size": f"{N_WAVES * 64},{N_WAVES * 64}",
    }

    @flyc.jit
    def launch_gemm(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        if const_expr(persistent):
            grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
        zero = fx.Int64(0)
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            zero,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    @flyc.jit
    def launch_gemm_roles(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
        aux: fx.Int64,
        h0: fx.Int64,
        h1: fx.Int64,
        h2: fx.Int64,
        h3: fx.Int64,
        h4: fx.Int64,
        h5: fx.Int64,
        c_m: fx.Int32,
        c_n: fx.Int32,
        stream: fx.Stream,
    ):
        kernel_gemm(
            A,
            B,
            C,
            A_scale,
            B_scale,
            Columns,
            Tables,
            Partials,
            c_m,
            c_n,
            aux,
            h0,
            h1,
            h2,
            h3,
            h4,
            h5,
            value_attrs=value_attrs,
        ).launch(grid=(num_cu, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    launcher = launch_gemm_roles if roles > 1 else launch_gemm
    # LLVM otherwise aligns a loop only when that takes at most 4 bytes of padding, which
    # leaves the K loop's alignment to the code before it.
    llvm_options = launcher.compile_hints.setdefault("llvm_options", {})
    llvm_options["max-bytes-for-alignment"] = 32
    return set_slp_vectorize_once_used(launcher, False)
