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
scale byte, an accumulator's two K halves back to back. Where the ASM kernels stack four
waves along N and load the weights straight into VGPRs, a 2x2 wave grid gives each wave
the 128x128 tile ``qk_prep_epilogue`` stores, and the weights go through LDS too: a
preshuffled 16-row group's K half is one 1 KB MFMA operand, copied as it is. The
activations are the MFMA's first operand, so lane ``l`` of output tile (i, j) holds row
``16 i + 4 (l // 16) + r`` in register ``r``; B tile ``j`` of a 128-row group holds the
group's rows ``8 k + j``, so lane ``l`` holds column ``8 (l % 16) + j`` and the eight
tiles give it eight adjacent columns. The shared epilogue (``StoreCRows``: bias, Q/K
prep, maxima) then applies as it is, to FP32 accumulators the scaled MFMA has already
scaled (``Fp32Source``).

K loop: two stages, and tile ``t + 1``'s operands and scales are read into VGPRs during
tile ``t``, each operand after its register's last MFMA of tile ``t`` (``Schedule``).
Two barriers per tile: the first publishes tile ``t + 1``'s B and scales, the second its
A. A stage's B and scales are free after the first barrier of its tile, its A after the
second, so tile ``t`` loads tile ``t + 2``'s B and scales after its first barrier and
its A after its second: each load has a tile to land, and the loads spread over the
tile. Rows past M or N are in the loads' per-lane offsets, which the buffer bound reads
as zero.

A persistent workgroup loads each block's first two tiles during its previous block's
last two, or with an odd number of K tiles during its last, so that a block starts on
landed loads. A plain projection (no bias, prep or maxima) spreads its epilogue over the
block's last tile (``StagedRows``), as the ASM kernels overlap theirs with their last
MFMAs; persistent, with an even number of K tiles, that tile also reads the next block's
tile 0, which the block loop carries.

``Columns`` (FP32) is ``StoreCRows``' column operand, which holds no column scales here:
with a bias the N biases, then the prep's column vectors (``PrepSpec.pack_columns`` with
no scales).

Modes: one projection (``roles == 1``), plain or with the bias, prep or maxima epilogue,
persistent over ``num_cu`` workgroups (one per block if there are fewer) or one block
per workgroup; or ``roles`` column blocks of one fused weight (Q/K/V), persistent, with
``hooks`` under the ``gemm_hooks`` contract. A workgroup runs its blocks one after
another.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx

# The LLVM dialect is used only for inline assembly at instructions FlyDSL cannot
# represent through its stable surface: the M0-addressed LDS DMA, the FP4 scaled MFMA
# into AGPRs, and an empty asm on an accumulator, as FlyDSL cannot place a value's copy.
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.jit.utils.chip_info import get_cdna4_num_xcds
from aiter.ops.flydsl.kernels import buffer_ops as _buffer_ops
from aiter.ops.flydsl.kernels.gemm_a6w6_4wave import _lds_load, _readfirstlane

# The host layout is the shared epilogue's, the same for every host.
from aiter.ops.flydsl.kernels.gemm_a6w6_4wave_host import (  # noqa: F401
    _slot_args,
    _wait_all_slices,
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
from aiter.ops.flydsl.kernels.mxfp4_a_store import StoreAMxfp4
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
HALF_ROW_BYTES = ROW_BYTES // 2  # and in one K half, a row of a K-half-major plane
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
M0_GROUP = 4  # 1 KB loads per M0 value, at instruction offsets 0 to 3 KB
CFG_E2M1 = 4  # cbsz / blgp: FP4 E2M1 for both operands
# A wave's loads of one K tile, by part: A, B K half 1, B K half 0, both scale tiles.
PART_LOADS = {"a": OPERAND_LOADS, "b1": GROUPS, "b0": GROUPS, "s": 2 * SCALE_LOADS}
# Barrier p of K tile t publishes tile t + 1's parts LOADS[p], which tile t then loads
# of tile t + 2.
LOADS = (("b0", "b1", "s"), ("a",))
TILE_PARTS = LOADS[0] + LOADS[1]
PHASE_VMEM = tuple(sum(PART_LOADS[part] for part in parts) for parts in LOADS)
TILE_VMEM = sum(PHASE_VMEM)
MAX_VMCNT = 63
DMA_DELAY = 2  # MFMAs between a barrier and its phase's first VMEM op
READS_DONE = -1  # a K tile barrier's wait for the wave's LDS reads only
VMEM_SGPR_WAITS = 5  # wait states a VMEM read of a VALU-written SGPR needs


def _buffer_rsrc(tensor, nbytes):
    view = fx.rocdl.make_buffer_tensor(tensor, max_size=False, num_records_bytes=nbytes)
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(view))


def _stage_m0(stage_ptrs, offset):
    """Each stage's LDS address plus a uniform ``offset``, which keeps it in SGPRs: a
    readfirstlane, which LLVM does not hoist, would hold its operand in a VGPR."""
    return [fx.Int32(fx.ptrtoint(ptr)) + offset for ptr in stage_ptrs]


class LdsDma:
    """One ``buffer_load_* ... lds``; M0 is ``m0_base`` (SGPRs) plus ``m0_offset``.

    LLVM neither counts these loads in vmcnt, so the K loop waits for them explicitly,
    nor inserts hazard wait states before inline asm. Under SGPR pressure it restores an
    SGPR operand with v_readlane right before the asm, and a VMEM read of a
    VALU-written SGPR needs five wait states. Called, the load issues in an asm of its
    own after an ``s_nop`` for the five, LLVM writing M0 before the asm; in the K loop
    it issues in its MFMA pairs' asm (``_mfma_pairs``). The instruction ``offset``
    moves both the LDS and the memory address, so loads whose LDS destinations lie
    within 4 KB share an M0 value, their ``voffset`` less the ``offset``.
    """

    def __init__(
        self, instruction, m0_base, m0_offset, voffset, rsrc, soffset, offset=0
    ):
        self.instruction = instruction
        self.m0_base = m0_base
        self.m0_offset = m0_offset
        self.voffset = voffset
        self.rsrc = rsrc
        self.soffset = soffset
        self.offset = offset

    @property
    def m0_key(self):
        """Equal for loads with the same M0 value."""
        return id(self.m0_base), self.m0_offset

    def m0(self):
        if const_expr(self.m0_offset == 0):
            return self.m0_base
        return self.m0_base + self.m0_offset

    def text(self, voffset, rsrc, soffset):
        """The instruction, its operands being asm operands ``voffset``, ``rsrc`` and
        ``soffset``."""
        return (
            f"{self.instruction} ${voffset}, ${rsrc}, ${soffset} offen"
            + (f" offset:{self.offset}" if self.offset else "")
            + " lds"
        )

    def __call__(self):
        _llvm.inline_asm(
            res=None,
            operands_=[
                fx.Int32(self.voffset).ir_value(),
                self.rsrc,
                fx.Int32(self.soffset).ir_value(),
                fx.Int32(self.m0()).ir_value(),
            ],
            asm_string=f"s_nop {VMEM_SGPR_WAITS - 1}\n" + self.text(0, 1, 2),
            constraints="v,s,s,{m0}",
            has_side_effects=True,
        )


class G2SRows:
    """``buffer_load_dwordx4 ... lds`` of a wave's 8 KB share of an A K tile.

    Load ``q`` moves the block's rows ``64 wave_id + 8 q`` to ``+ 7`` whole: lane ``x``
    reads 16-byte chunk ``x % 8 ^ (row & 6)`` of row ``x // 8``, so chunk ``c`` of a row
    lands at ``16 (c ^ (row & 6))`` of the row's 128 LDS bytes. Each four loads of a
    wave share an M0 value. The K tile is the uniform offset.

    With ``plane_bytes`` A is K-half-major (``a_half_major``): each 128-wide K half is a
    plane of its own, ``plane_bytes`` apart, holding the rows' 64 bytes one after another,
    so chunk ``c`` of tile ``t`` comes from plane ``2 t + c // 4``. A load's rows are then
    512 bytes apart in memory but 1 KB apart in LDS: each load takes an M0 value of its
    own and no instruction offset.
    """

    def __init__(
        self,
        tensor,
        nbytes,
        row_bytes,
        wave_id,
        lane_id,
        stage_ptrs,
        row0,
        plane_bytes=None,
    ):
        self.rsrc = _buffer_rsrc(tensor, nbytes)
        self.plane_bytes = plane_bytes
        chunk = (lane_id % 8) ^ ((lane_id // 8) & 6)
        row = row0 + wave_id * 64 + lane_id // 8
        if plane_bytes is None:
            # Load q's row offset covers its instruction offset: 8 q rows are at least
            # 1 KB times q % M0_GROUP.
            self.voffsets = [
                (row + 8 * q) * row_bytes + chunk * 16 - (q % M0_GROUP) * 1024
                for q in range(OPERAND_LOADS)
            ]
        else:
            self.voffsets = [
                (chunk // 4) * plane_bytes
                + (row + 8 * q) * HALF_ROW_BYTES
                + (chunk % 4) * 16
                for q in range(OPERAND_LOADS)
            ]
        self.m0 = _stage_m0(stage_ptrs, wave_id * 8192)

    def ops(self, t, stage):
        if const_expr(self.plane_bytes is None):
            soffset = fx.Int32(t * ROW_BYTES)
            group = M0_GROUP
        else:
            soffset = fx.Int32(t) * (self.plane_bytes * 2)
            group = 1
        return [
            LdsDma(
                "buffer_load_dwordx4",
                self.m0[stage],
                q // group * group * 1024,
                self.voffsets[q],
                self.rsrc,
                soffset,
                (q % group) * 1024,
            )
            for q in range(OPERAND_LOADS)
        ]


def b_operand_offset(wave, g, h):
    """The LDS offset in a stage of wave ``wave``'s 16-row weight group ``g``, K half
    ``h``: the wave's four groups' operands of each K half side by side."""
    return B_OFFSET + wave * GROUPS * 2048 + h * GROUPS * 1024 + g * 1024


class G2SWeights:
    """``buffer_load_dwordx4 ... lds`` of a wave's 8 KB share of a B K tile.

    A preshuffled 16-row group's K tile is 2 KB: one 1 KB MFMA operand per K half, in
    lane order. The wave moves its four groups' operands as they are, to
    ``b_operand_offset``; the four of a K half share an M0 value.
    """

    def __init__(self, tensor, nbytes, row_bytes, wave_id, lane_id, stage_ptrs, row0):
        self.rsrc = _buffer_rsrc(tensor, nbytes)
        group0 = row0 // 16 + wave_id * GROUPS
        # Group g's offset, at least 2 KB times g, covers its instruction offset.
        self.voffsets = [
            (group0 + g) * 16 * row_bytes + lane_id * 16 - g * 1024
            for g in range(GROUPS)
        ]
        self.m0 = _stage_m0(stage_ptrs, b_operand_offset(wave_id, 0, 0))

    def ops(self, t, stage, h):
        """The K half ``h`` of the wave's groups."""
        soffset = fx.Int32(t * 2048 + h * 1024)
        return [
            LdsDma(
                "buffer_load_dwordx4",
                self.m0[stage],
                h * GROUPS * 1024,
                self.voffsets[g],
                self.rsrc,
                soffset,
                g * 1024,
            )
            for g in range(GROUPS)
        ]


class G2SScales:
    """``buffer_load_dword ... lds`` of a wave's 512 bytes of one operand's scale tile.

    The shuffled layout keeps a 32-row group's scales of one K tile in 256 bytes, dword
    ``l`` for MFMA lane ``l``: byte ``r + 2 h`` for the group's 16-row half ``r`` and K
    half ``h``. The tile's eight groups are gathered so that lane ``l`` of the wave on row
    half ``w`` finds its four groups' dwords at ``1024 w + 16 l``: LDS dword ``p`` holds
    group ``4 (p // 256) + p % 4``'s dword ``p % 256 // 4``.

    With ``plane_bytes`` the scales are K-half-major (``a_half_major``): each K half is a
    plane of its own, ``plane_bytes`` apart, holding 256 bytes per pair of 32-row groups,
    dword ``l`` for MFMA lane ``l``: byte ``r + 2 g`` for group ``g`` of the pair and its
    16-row half ``r``. Lane ``l`` of the wave on row half ``w`` then finds at ``1024 w + 16
    l`` the dwords of its two group pairs in K half 0, then in K half 1: LDS dword ``p``
    holds K half ``p % 4 // 2``'s pair ``2 (p // 256) + p % 2``, dword ``p % 256 // 4``.
    """

    def __init__(
        self,
        tensor,
        nbytes,
        k_tiles,
        wave_id,
        lane_id,
        stage_ptrs,
        row0,
        region,
        plane_bytes=None,
    ):
        self.rsrc = _buffer_rsrc(tensor, nbytes)
        self.plane_bytes = plane_bytes
        self.voffsets = []
        for k in range(SCALE_LOADS):
            p = (wave_id * SCALE_LOADS + k) * 64 + lane_id
            if plane_bytes is None:
                group = row0 // 32 + 4 * (p // 256) + p % 4
                self.voffsets.append(group * (k_tiles * 256) + (p % 256) // 4 * 4)
            else:
                pair = row0 // 64 + 2 * (p // 256) + p % 2
                self.voffsets.append(
                    (p % 4 // 2) * plane_bytes + pair * 256 + (p % 256) // 4 * 4
                )
        self.m0 = _stage_m0(stage_ptrs, region + wave_id * SCALE_LOADS * 256)

    def ops(self, t, stage):
        if const_expr(self.plane_bytes is None):
            soffset = fx.Int32(t * 256)
        else:
            soffset = fx.Int32(t) * (self.plane_bytes * 2)
        return [
            LdsDma(
                "buffer_load_dword",
                self.m0[stage],
                k * 256,
                self.voffsets[k],
                self.rsrc,
                soffset,
            )
            for k in range(SCALE_LOADS)
        ]


def _mfma_pairs(
    a_ops, b_ops, scales_a, scales_b, cells, m0_in_asm=True, a_half_major=False
):
    """Each cell ``(h0, j, i, c, load)``'s accumulator ``(i, j)``, ``c``, over both K
    halves, ``h0`` first, as two ``v_mfma_scale_f32_16x16x128_f8f6f4``, all cells in one
    inline asm; the new accumulators. The second MFMA reads the first's result: between
    two asm statements LLVM puts an ``s_nop 0``, since it assumes an inline asm reading
    another's result has gfx950's dst forwarding hazard, which an MFMA's SrcC on the
    previous MFMA's destination doesn't have. ``c is None`` starts the accumulation
    from an inline zero.

    The accumulators are pinned to AGPRs as in the other hosts. Byte ``i % 2 + 2 h`` of
    ``scales_a[i // 2]`` belongs to A row block ``i`` and K half ``h``, byte
    ``j % 2 + 2 h`` of ``scales_b[j // 2]`` to B row block ``j``; op_sel and op_sel_hi
    hold the byte's low and high bit. With ``a_half_major`` (K-half-major A scales,
    ``G2SScales``) A row block ``i``'s scale of K half ``h`` is byte ``i % 2 + 2 ((i // 2)
    % 2)`` of ``scales_a[2 h + i // 4]``.

    A cell's ``load`` (an ``LdsDma``) follows its MFMAs. An SGPR operand that LLVM
    restores right before the asm needs five wait states before the load, which the
    MFMAs ahead of it in the asm count towards; past the first cell no ``s_nop`` is
    left to add. With ``m0_in_asm`` the asm writes M0 where it changes, from
    ``m0_base`` (one SGPR operand per base, as each base's offsets are constants),
    before the cell's MFMAs, which cover the write's one wait state. Without, the asm
    holds at most one load, and LLVM writes its M0 before the asm: after an asm that
    writes M0, LLVM puts an ``s_nop 0`` ahead of an asm right behind it.
    """
    fmt = f"cbsz:{CFG_E2M1} blgp:{CFG_E2M1}"
    vec = fx.Vector.make_type(4, fx.Float32)
    n = len(cells)
    constraints = ["=a"] * n
    operands = []
    numbers = {}

    def number(key, value, constraint):
        """The asm operand number of ``value``, one per ``key``."""
        if key not in numbers:
            numbers[key] = n + len(operands)
            operands.append(value)
            constraints.append(constraint)
        return numbers[key]

    lines = []
    m0 = None
    scc = False
    issued = 0  # wait states since the start of the asm
    for k, (h0, j, i, c, load) in enumerate(cells):
        if c is not None:
            number(("c", k), Vec(c).ir_value(), str(k))
        if load is not None and not m0_in_asm:
            assert m0 is None, "one load per asm without m0_in_asm"
            m0 = load.m0_key
            number(("m0",), fx.Int32(load.m0()).ir_value(), "{m0}")
        elif load is not None and load.m0_key != m0:
            m0 = load.m0_key
            base = fx.Int32(load.m0_base).ir_value()
            base = number(("m0", id(load.m0_base)), base, "s")
            if load.m0_offset:
                lines.append(f"s_add_u32 m0, ${base}, {load.m0_offset}")
                scc = True
            else:
                lines.append(f"s_mov_b32 m0, ${base}")
            issued += 1
        for h in (h0, 1 - h0):
            a = number(("a", h, i), Vec(a_ops[h][i]).ir_value(), "v")
            b = number(("b", h, j), Vec(b_ops[h][j]).ir_value(), "v")
            ka, ha = (2 * h + i // 4, (i // 2) % 2) if a_half_major else (i // 2, h)
            sa = number(("sa", ka), fx.Int32(scales_a[ka]).ir_value(), "v")
            sb = number(("sb", j // 2), fx.Int32(scales_b[j // 2]).ir_value(), "v")
            src_c = "0" if c is None and h == h0 else f"${k}"
            lines.append(
                f"v_mfma_scale_f32_16x16x128_f8f6f4 ${k}, ${a}, ${b}, {src_c},"
                f" ${sa}, ${sb} op_sel:[{i % 2},{j % 2},0] op_sel_hi:[{ha},{h},0] {fmt}"
            )
            issued += 1
        if load is not None:
            if issued < VMEM_SGPR_WAITS:
                lines.append(f"s_nop {VMEM_SGPR_WAITS - issued - 1}")
                issued = VMEM_SGPR_WAITS
            voffset = fx.Int32(load.voffset).ir_value()
            soffset = fx.Int32(load.soffset).ir_value()
            lines.append(
                load.text(
                    number(("voffset", id(load.voffset)), voffset, "v"),
                    number(("rsrc", id(load.rsrc)), load.rsrc, "s"),
                    number(("soffset", id(load.soffset)), soffset, "s"),
                )
            )
            issued += 1
    if m0 is not None and m0_in_asm:
        constraints.append("~{m0}")
    if scc:
        constraints.append("~{scc}")
    res = _llvm.inline_asm(
        res=vec if n == 1 else _llvm.StructType.get_literal([vec] * n),
        operands_=operands,
        asm_string="\n".join(lines),
        constraints=",".join(constraints),
        has_side_effects=True,
    )
    if n == 1:
        return [res]
    return [_llvm.extractvalue(vec, res, [k]) for k in range(n)]


class Schedule:
    """A K tile's MFMA pairs (``_mfma_pairs``) and the slots of its two barriers, reads
    and VMEM ops.

    Each K tile runs ``gemm_a6w6_4wave``'s sweeps: ``mblk_n`` B row blocks at a time over
    the eight A blocks, the B blocks in alternating order. As in the ASM kernels, an
    accumulator's two K halves are consecutive MFMAs, and the halves alternate too, so
    that consecutive pairs share an operand, which saves power. B blocks are dead after
    their sweep, A blocks in the last one. The first barrier follows MFMA ``bar0``,
    before the first B re-read, and publishes B and the scales; the second follows MFMA
    ``bar1``, before the first A re-read, and publishes A. Each operand is re-read after
    its last MFMA and the barrier that publishes it, the scales a pair after the first
    barrier. Phase ``p`` (after barrier ``p``) issues its VMEM ops (``slots``) spread
    evenly over its slots that hold no read, from ``DMA_DELAY`` MFMAs after the barrier:
    the four waves leave a barrier together, and their first loads would otherwise queue
    behind each other. The barriers, reads and VMEM ops go after an odd MFMA, the
    barriers and reads between pairs, and so does a barrier's wait, a pair ahead of it.

    ``rows``, for a block's last tile: one sweep per A block over all eight B blocks, so
    that A block ``i``'s accumulators are done after its 16 MFMAs (``StagedRows``). The
    first sweep descends, so that the last ascends: B blocks 0 and 1, which a next
    block's tile 0 needs first, are re-read first.
    """

    def __init__(self, mblk_n=2, bar0=9, bar1=63, rows=False):
        assert mblk_n in (2, 4)
        assert bar0 % 2 == 1 and bar1 % 2 == 1, (bar0, bar1)
        if rows:
            mblk_n = WAVE_TILES
        self.mblk_n = mblk_n
        groups = [
            list(range(g * mblk_n, (g + 1) * mblk_n))
            for g in range(WAVE_TILES // mblk_n)
        ]
        cells = [
            (j, i)
            for group in groups
            for i in range(WAVE_TILES)
            for j in (group[::-1] if i % 2 != rows else group)
        ]
        self.order = [
            (h if k % 2 == 0 else 1 - h, j, i)
            for k, (j, i) in enumerate(cells)
            for h in range(2)
        ]

        def last(h, operand, block):
            return max(
                k
                for k, cell in enumerate(self.order)
                if cell[0] == h and cell[operand] == block
            )

        last_b = {(h, j): last(h, 1, j) for h in range(2) for j in range(WAVE_TILES)}
        last_a = {(h, i): last(h, 2, i) for h in range(2) for i in range(WAVE_TILES)}
        if not rows:
            assert 2 <= bar0 < bar1 < min(last_a.values()), (bar0, bar1)
            assert bar0 < min(last_b.values()), bar0
        self.bars = (bar0, bar1)
        self.scale_slot = bar0 + 2
        read_a = {key: max(s, bar1) | 1 for key, s in last_a.items()}
        read_b = {key: max(s, bar0) | 1 for key, s in last_b.items()}
        # The reads after each odd MFMA, in order: ("s", k) scale tile k, then
        # ("b" | "a", h, n) B or A block n's K half h.
        self.reads = {}
        for k in range(1, len(self.order), 2):
            due = [("s", 0), ("s", 1)] if k == self.scale_slot else []
            for h in range(2):
                due += [("b", h, n) for n in range(WAVE_TILES) if read_b[(h, n)] == k]
                due += [("a", h, n) for n in range(WAVE_TILES) if read_a[(h, n)] == k]
            self.reads[k] = due
        read_slots = set(read_a.values()) | set(read_b.values()) | {self.scale_slot}
        ends = (bar1, len(self.order))
        self.free = [
            [
                k
                for k in range(self.bars[p] + DMA_DELAY, ends[p])
                if k not in read_slots and k % 2 == 1
            ]
            for p in range(2)
        ]
        # A VMEM op issues in its pair's asm, which a barrier after the pair would follow.
        assert not set(self.bars) & set(self.free[0] + self.free[1])
        for p in range(2):
            self.slots(p, PHASE_VMEM[p])

    def phase(self, idx):
        return 0 if idx < self.bars[1] else 1

    def slots(self, phase, n):
        """The slots of ``n`` VMEM ops in ``phase``, spread evenly over its free slots."""
        free = self.free[phase]
        assert len(free) >= n, (phase, len(free), n)
        return [free[k * len(free) // n] for k in range(n)]

    @property
    def tag(self):
        return f"m8{self.mblk_n}b{self.bars[0]}c{self.bars[1]}"


def _anchor(acc):
    """``acc`` redefined in place by an empty asm, so that LLVM copies it out of its
    AGPRs no earlier than here rather than right after the MFMA asm that defined it."""
    return _llvm.inline_asm(
        res=Vec(acc).ir_value().type,
        operands_=[Vec(acc).ir_value()],
        asm_string="",
        constraints="=a,0",
        has_side_effects=True,
    )


class StagedRows:
    """The plain epilogue (dense C; no bias, prep or maxima) spread over a block's last
    K tile in ``Schedule(rows=True)`` order, where A block ``g``'s accumulators are done
    after MFMA ``16 g + 15``. During the next 16 MFMAs its four rows are converted to
    BF16 and stored, half a row after each pair, the half of its MFMA tiles that its
    sweep finished first leading: only that half's two registers wait for a store.
    ``drain`` does the last A block's rows, which no MFMA follows.

    ``rsrc`` is C's buffer resource. A row's store is one address add: the lane's first
    row, in bytes, plus a uniform offset; a column past N starts past C, and a row past
    M lands past it, so both stores are dropped.
    """

    def __init__(self, rsrc, c_rows, c_cols, tile):
        self.rsrc = rsrc
        self.row_bytes = c_cols * 2
        start = (tile.row(0) * c_cols + tile.column()) * 2
        self.start = tile.col_valid.select(start, c_rows * c_cols * 2)
        self.tiles = {}
        self.halves = {}

    def half(self, accs, g, r, n):
        """Half ``n`` of row ``r`` of A block ``g`` in BF16, the half of its MFMA tiles
        that its sweep finished first leading (even blocks' sweeps descend); after the
        second half, the row's store."""
        q = n if g % 2 else 1 - n
        tiles = self.tiles.setdefault(g, list(accs[g]))
        js = range(4 * q, 4 * q + 4)
        for j in js:
            # Each half's anchor keeps LLVM from copying the next halves out with it.
            tiles[j] = Vec(_anchor(tiles[j]))
        values = [tiles[j][r] for j in js]
        self.halves[q] = Vec(Vec.from_elements(values, fx.Float32).to(fx.BFloat16))
        if const_expr(n == 1):
            halves = [self.halves.pop(k) for k in range(2)]
            row = Vec.from_elements(
                [v[e] for v in halves for e in range(4)], fx.BFloat16
            )
            _buffer_ops.buffer_store(
                row,
                self.rsrc,
                self.start + fx.Int32(g * TILE + r) * self.row_bytes,
                offset_is_bytes=True,
            )
        fx.rocdl.sched_barrier(0)

    def step(self, idx, accs):
        """The work after MFMA ``idx``: half a row of the previous A block after each
        pair."""
        if const_expr(idx >= 16 and idx % 2 == 1):
            p = idx % 16 // 2
            self.half(accs, idx // 16 - 1, p // 2, p % 2)

    def drain(self, accs):
        for p in range_constexpr(8):
            self.half(accs, WAVE_TILES - 1, p // 2, p % 2)


def vmem_waits(k_tiles, next_tiles=0):
    """The prologue's vmcnt and each K tile's two barriers' (None in the last tile).

    VMEM loads complete in issue order, so a wait for one holds until at most the loads
    issued after it are in flight. This replays a block's loads as the kernel issues them:
    the prologue loads tiles 0 and 1; tile ``t`` then loads tile ``t + 2``'s ``LOADS[0]``
    after its first barrier and its ``LOADS[1]`` after its second, and its barrier ``p``
    needs tile ``t + 1``'s ``LOADS[p]``. The next block's first ``next_tiles`` tiles
    load as tiles ``k_tiles`` on would: one when its tile 0 loads a tile early; two when
    the last tile also reads it, which so has barriers too.
    """
    seq = []

    def load(u, parts):
        if u < k_tiles + next_tiles:
            for part in parts:
                seq.extend([(part, u)] * PART_LOADS[part])

    def wait(*tags):
        last = max(k for k, op in enumerate(seq) if op in tags)
        n = len(seq) - 1 - last
        assert n <= MAX_VMCNT, (tags, n)
        return n

    for u in range(STAGES):
        load(u, TILE_PARTS)
    prologue = wait(*[(part, 0) for part in TILE_PARTS])
    waits = []
    for t in range(k_tiles):
        if t + 1 == k_tiles and next_tiles < 2:
            waits.append((None, None))
            continue
        bars = []
        for parts in LOADS:
            bars.append(wait(*[(part, t + 1) for part in parts]))
            load(t + 2, parts)
        waits.append(tuple(bars))
    return prologue, waits


@per_device_cache
def compile_a4w4_host_4w(
    *,
    K: int,
    xcd_swizzle: int = 8,
    num_cu: int = 0,
    num_xcds: int | None = None,
    mblk_n: int = 2,
    bar0: int = 9,
    bar1: int = 63,
    bias: bool = False,
    prep: PrepSpec | None = None,
    amax: bool = False,
    roles: int = 1,
    role_cols: int = 0,
    hooks: GemmHooks | None = None,
    col_amax_offset: int | None = None,
    out_a: bool = False,
    gelu: bool = False,
    out_c: bool = True,
    residual_gate: bool = False,
    gate_ones: bool = False,
    a_half_major: bool = False,
    k_wait: int = 0,
    spin_timeout_iters: int = 0,
):
    """Compile, once per configuration, the launcher of one A4W4 host kernel.

    ``K`` is the contraction dimension, a positive multiple of 256. ``mblk_n``, ``bar0``
    and ``bar1`` (odd) pick the K tile's ``Schedule``.

    ``prep`` (a ``PrepSpec``, whose ``bias`` replaces ``bias``) applies the Q/K prep in
    the epilogue, from its FP32 tables (``PrepSpec.pack_tables``), and writes FP32
    ``[2, M, N // 128]`` partials: the row-factor op's per-head partials, then per-head
    maxima of the stored output. ``amax`` (without ``prep``) writes the same buffer but
    only its maxima half. N is a multiple of 128, one head per 128 columns.
    ``roles > 1`` needs ``prep``, ``hooks`` and ``num_cu``: the prep applies to every role
    but the last, C is planar ``[roles, M, role_cols]`` and ``aux`` starts with the block
    counters. ``col_amax_offset`` makes the last role also write FP32 per-column maxima of
    its stored output to ``aux`` plus that many bytes, ``[ceil(M / 128), role_cols]``.

    ``out_a`` (one projection) also stores the output as the next A4W4 GEMM's MXFP4 A, bit
    for bit ``get_hip_quant(QuantType.per_1x32)(c, shuffle=True)`` of the BF16 output
    (``mxfp4_a_store``): codes ``[c_m, c_n / 2]`` and scales ``[pad256(c_m), pad8(c_n /
    32)]`` bytes (``a_packed``, ``a_scales``), without the scales' padding. ``gelu`` applies
    the tanh-approximate GELU after the bias; ``out_c=False`` skips the BF16 C.

    ``residual_gate`` (one plain projection): ``C = bf16(res + gate * y)``, ``y`` the output
    (bias included) rounded to BF16, ``gate`` an FP32 column vector (``gate``, or ones with
    ``gate_ones``) and ``res`` BF16 [c_m, c_n] (``residual``, which may be ``C``).

    ``a_half_major`` (one projection, ``c_m`` a multiple of 256): A and its scales are
    K-half-major, each 128-wide K half a plane of its own, so that W ranks' K slices of
    whole heads can each arrive as one contiguous copy, where the 256-wide K tiles of the
    plain layout would straddle them. The codes' plane ``H`` holds every row's 64 bytes of
    columns ``[128 H, 128 H + 128)``, ``64 c_m`` bytes; the scales' plane ``H`` holds, per
    pair of 32-row groups, 256 bytes: dword ``l`` for MFMA lane ``l`` (row ``l % 16``, the
    half's 32-column block ``l // 16``), byte ``r + 2 g`` for group ``g`` of the pair and
    its 16-row half ``r``, ``4 c_m`` bytes. The products and their order are the plain
    layout's, so the output is too.

    ``k_wait`` = W > 0 makes the GEMM the consumer of an A that W ranks send (one
    projection, persistent): before its first load, each workgroup waits until every other
    rank's Int32 flag at ``flags + 4 c`` reaches ``target``, as the A6W6 host's consumer
    does (system-scope words, monotonic across calls, compared by their difference, so they
    may wrap). Rank ``me``'s own part, written on the stream before the launch, is not
    waited for. ``spin_timeout_iters`` > 0 (debug) traps after that many polls of a flag.

    With ``out_a``, ``residual_gate`` or ``k_wait`` the launcher takes the kernel's six
    slot arguments: ``launch(A, B, C, A_scale, B_scale, Columns, Tables, Partials,
    *launch.slots(**runtime), c_m, c_n, stream)``, ``runtime`` the arguments named above
    (``a_packed``, ``a_scales``, ``residual``, ``gate``, ``flags``, ``target``, ``me``)
    that the build takes.
    """
    if K % BLOCK_K or K < BLOCK_K:
        raise ValueError(f"K must be a positive multiple of {BLOCK_K}, got {K}")
    if prep is not None and not isinstance(prep, PrepSpec):
        raise TypeError(f"prep must be a PrepSpec or None, got {prep!r}")
    if prep is not None and bias and not prep.bias:
        raise ValueError("bias=True conflicts with a PrepSpec without bias")
    if prep is not None and amax:
        raise ValueError("amax is for an output without a prep, which writes its own")
    if gate_ones and not residual_gate:
        raise ValueError("gate_ones needs residual_gate")
    # The maxima would be of the output before GELU and the residual, not of the stored output.
    if residual_gate and (out_a or roles > 1 or prep is not None or amax):
        raise ValueError("residual_gate is for one plain projection with a BF16 C")
    if (out_a or gelu or not out_c) and (roles > 1 or prep is not None or amax):
        raise ValueError("out_a, gelu and out_c are for one plain projection")
    if not out_c and not out_a:
        raise ValueError("out_c=False needs out_a")
    if a_half_major and (roles > 1 or prep is not None):
        raise ValueError("a_half_major is for one plain projection")
    if k_wait and (roles > 1 or num_cu <= 0):
        raise ValueError("k_wait needs one projection on a persistent grid")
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
    # A persistent workgroup loads each block's first tiles in its previous block.
    prefetching = persistent
    if roles > 1:
        after_block, end_role = make_host_steps(hooks)
    K_TILES = K // BLOCK_K
    K_BYTES = K // 2
    # With an even number of K tiles, a block's next block's tile 0 loads in its
    # second-to-last tile, into the stage it frees, as a tile t + 2 would; the last
    # tile then loads tile 1.
    early_next = prefetching and K_TILES % 2 == 0
    staged = not bias and prep is None and not amax and roles == 1
    staged = staged and col_amax_offset is None
    staged = staged and not (out_a or gelu or residual_gate or not out_c)
    # The runtime arguments each option takes, in the order the docstring names them, and
    # the slot (h0..h5) each goes to, as on the A6W6 host.
    runtime = []
    if k_wait:
        runtime += [("flags", 4), ("target", 5), ("me", 3)]
    if out_a:
        runtime += [("a_packed", 0), ("a_scales", 1)]
    if residual_gate:
        runtime += [("residual", 2)] + ([] if gate_ones else [("gate", 1)])
    slot_of = {}
    for name, slot in runtime:
        taken = [n for n, s in slot_of.items() if s == slot]
        if taken:
            raise ValueError(f"{taken[0]} and {name} need the same slot, h{slot}")
        slot_of[name] = slot
    # The staged last tile reads the next block's tile 0, as any tile reads its next,
    # and the block loop carries those operands: a later block starts with no wait,
    # barrier or reads.
    carry = staged and early_next
    sched = Schedule(mblk_n, bar0, bar1)
    last_sched = Schedule(mblk_n, bar0, bar1, rows=True) if staged else None
    PROLOGUE_WAIT, TILE_WAITS = vmem_waits(K_TILES, early_next + carry)
    # A block's first tiles' loads, which the previous block issues when prefetching.
    PREFETCH_VMEM = min(STAGES, K_TILES) * TILE_VMEM
    # Tiles 1 .. LOOP_END - 1 load in both phases and wait alike; the loop runs them
    # two at a time, the other tiles are static.
    TRIPS = max(0, (K_TILES - 4) // STAGES)
    LOOP_END = 1 + TRIPS * STAGES
    assert all(TILE_WAITS[t] == TILE_WAITS[1] for t in range(1, LOOP_END))

    _kname = format_kernel_name(
        f"flydsl_a4w4_host_4w_{BLOCK_M}x{BLOCK_N}x{BLOCK_K}_{sched.tag}"
        f"_1x{xcd_swizzle}_k{K}"
        + (f"_p{num_cu}" if persistent else "")
        + (f"_xcd{num_xcds}" if num_xcds != 8 else "")
        + ("_bias" if bias else "")
        + ("_prep" + prep.suffix if prep is not None else "")
        + ("_amax" if amax else "")
        + ("_outa" if out_a else "")
        + ("_gelu" if gelu else "")
        + ("_noc" if not out_c else "")
        + ("_resgate" if residual_gate else "")
        + ("_g1" if gate_ones else "")
        + ("_ahm" if a_half_major else "")
        + (f"_kw{k_wait}" if k_wait else "")
        + (f"_to{spin_timeout_iters}" if k_wait and spin_timeout_iters else "")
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

        def slot(name):
            return hook_args[slot_of[name]] if name in slot_of else None

        # The operands' bounds; the shuffled scales have their rows padded to 256.
        a_bytes = fx.Int64(c_m) * K_BYTES
        b_bytes = fx.Int64(c_n) * K_BYTES
        a_scale_bytes = fx.Int64(m_blocks) * (BLOCK_M * K // 32)
        b_scale_bytes = fx.Int64(n_blocks) * (BLOCK_N * K // 32)

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        stage_ptrs = [lds.stage_0.ptr, lds.stage_1.ptr]

        lane_id = fx.thread_idx.x % 64
        # Uniform, so that the loads' M0 bases are SGPR math, not VGPRs held all along.
        wave_id = fx.Int32(_readfirstlane(fx.thread_idx.x // 64))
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
            gelu=gelu,
            a_out=(
                StoreAMxfp4(slot("a_packed"), slot("a_scales"), c_m, c_n, lane_id)
                if out_a
                else None
            ),
            c_out=out_c,
            residual=slot("residual"),
            gate=slot("gate"),
        )
        if const_expr(staged):
            c_rsrc = _buffer_rsrc(C, c_m * c_n * 2)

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

        def loaders(a_row0, b_row0, live=None):
            """The block's loads; with ``live`` (uniform) false their buffers are empty,
            so every load lands past its end and moves nothing, but still writes LDS."""

            def size(nbytes):
                return nbytes if live is None else live.select(nbytes, fx.Int64(0))

            common = (wave_id, lane_id, stage_ptrs)
            # K-half-major A: the planes of the codes and of the scales.
            planes = (
                (fx.Int32(c_m) * HALF_ROW_BYTES, fx.Int32(c_m) * 4)
                if a_half_major
                else (None, None)
            )
            return (
                G2SRows(A, size(a_bytes), K_BYTES, *common, a_row0, planes[0]),
                G2SWeights(B, size(b_bytes), K_BYTES, *common, b_row0),
                G2SScales(
                    A_scale,
                    size(a_scale_bytes),
                    K_TILES,
                    *common,
                    a_row0,
                    A_SCALES_OFFSET,
                    planes[1],
                ),
                G2SScales(
                    B_scale,
                    size(b_scale_bytes),
                    K_TILES,
                    *common,
                    b_row0,
                    B_SCALES_OFFSET,
                ),
            )

        def part_ops(g2s, part, t, stage):
            """Tile ``t``'s loads of ``part`` (``PART_LOADS``) into ``stage``."""
            rows, weights, a_scales, b_scales = g2s
            if const_expr(part == "a"):
                return rows.ops(t, stage)
            if const_expr(part == "s"):
                return a_scales.ops(t, stage) + b_scales.ops(t, stage)
            return weights.ops(t, stage, 1 if part == "b1" else 0)

        def parts_ops(g2s, parts, t, stage):
            return [op for part in parts for op in part_ops(g2s, part, t, stage)]

        def prologue_ops(g2s):
            """Tiles 0 and 1's loads, in the order of ``vmem_waits``."""
            ops = []
            for u in range_constexpr(min(STAGES, K_TILES)):
                ops += parts_ops(g2s, TILE_PARTS, u, u)
            return ops

        def issue(ops):
            for op in ops:
                op()

        def read_scale(stage, k):
            """The wave's A (``k`` 0) or B (``k`` 1) scales of the tile in ``stage``."""
            offset = (A_SCALES_OFFSET, B_SCALES_OFFSET)[k]
            half = (wave_m, wave_n)[k]
            return _lds_load(stage_ptrs[stage], offset + half * 1024 + lane_id * 16, 16)

        def read_scales(stage):
            return read_scale(stage, 0), read_scale(stage, 1)

        def read_a(stage, h, i):
            row = wave_m * WAVE_ROWS + i * TILE + lane_id % 16
            chunk = (4 * h + lane_id // 16) ^ (lane_id & 6)
            return _lds_load(stage_ptrs[stage], row * ROW_BYTES + chunk * 16, 16)

        def read_b(stage, h, j):
            # The wave's group j: its loading wave's group j % GROUPS.
            wave = wave_n * (WAVE_TILES // GROUPS) + j // GROUPS
            offset = b_operand_offset(wave, j % GROUPS, h)
            return _lds_load(stage_ptrs[stage], offset + lane_id * 16, 16)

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

        def read_tile0():
            """A block's tile 0 operands, from stage 0, once its loads have landed, in
            the order its MFMAs first take them: the first starts on six reads rather
            than on all four waves' whole tile."""
            fx.rocdl.s_waitcnt(vmcnt=PROLOGUE_WAIT)
            fx.rocdl.s_barrier()
            scales = read_scales(0)
            ops = {}
            for h, j, i in sched.order:
                for key, read in (((0, h, i), read_a), ((1, h, j), read_b)):
                    if const_expr(key not in ops):
                        ops[key] = read(0, key[1], key[2])
            a_ops, b_ops = (
                [[ops[(k, h, n)] for n in range(WAVE_TILES)] for h in range(2)]
                for k in range(2)
            )
            return a_ops, b_ops, scales

        def flat_ops(a_ops, b_ops, scales):
            return [v for ops in (a_ops, b_ops) for half in ops for v in half] + list(
                scales
            )

        def unflat_ops(values):
            values = list(values)
            a_ops, b_ops = (
                [[values.pop(0) for _ in range(WAVE_TILES)] for _ in range(2)]
                for _ in range(2)
            )
            return a_ops, b_ops, (values.pop(0), values.pop(0))

        # The runtime loops stay in the kernel body, where FlyDSL rewrites them; the
        # helpers below hold none. A non-persistent grid runs one block per workgroup.
        grid = fx.Int32(num_cu) if const_expr(persistent) else fx.Int32(fx.grid_dim.x)
        if const_expr(k_wait > 0):
            # Every peer's part has landed before the workgroup's first load.
            _wait_all_slices(
                k_wait,
                slot("me"),
                slot("flags"),
                slot("target"),
                fx.Int32(wave_id),
                spin_timeout_iters,
            )
        for role in range_constexpr(roles):
            block0 = fx.Int32(fx.block_idx.x)
            if const_expr(roles > 1):
                block_end = m_blocks * (role_cols // BLOCK_N)
            else:
                block_end = m_blocks * n_blocks
            init = [fx.Int32(0)]
            if const_expr(prefetching):
                # Each later block's first tiles load in its predecessor's last tiles,
                # which find its rows for them and pass them on.
                rows0 = block_rows(block0, role)
                first_ops = prologue_ops(loaders(*rows0))
                if block0 < block_end:
                    issue(first_ops)
                init += list(rows0)
            if const_expr(carry):
                # A later block's tile 0 operands are read in its predecessor's last
                # tile; a workgroup without blocks reads and discards stale LDS.
                init += flat_ops(*read_tile0())
            for block, bstate in range(block0, block_end, grid, init=init):
                block = fx.Int32(block)
                carried = list(bstate)
                if const_expr(prefetching):
                    a_row0, b_row0 = fx.Int32(carried[1]), fx.Int32(carried[2])
                else:
                    a_row0, b_row0 = block_rows(block, role)
                g2s = loaders(a_row0, b_row0)
                next_rows = None
                next_live = None
                if const_expr(prefetching):
                    # The role's last block loads a next one's tiles from itself, from
                    # empty buffers (``loaders``), so they move nothing.
                    next_block = block + grid
                    next_live = next_block < block_end
                    next_block = next_live.select(next_block, block)
                    next_rows = block_rows(next_block, role)
                # The wave's tile of the block; WaveTile maps its lanes.
                tile = store_c.tile(
                    a_row0 + wave_m * WAVE_ROWS, b_row0 + wave_n * WAVE_ROWS
                )
                # In a roles kernel the last role applies no prep and loads none of its
                # column vectors.
                apply_prep = role < roles - 1 if roles > 1 else None
                staged_rows = None
                if const_expr(staged):
                    staged_rows = StagedRows(c_rsrc, c_m, c_n, tile)

                def k_tile(
                    accs,
                    a_ops,
                    b_ops,
                    scales,
                    stage,
                    waits,
                    loads,
                    sched=sched,
                    epi=None,
                    merge_loads=True,
                ):
                    """One K tile in LDS ``stage`` in ``sched``'s order. ``waits``: the
                    vmcnt before each barrier; ``READS_DONE`` for a barrier after the
                    wave's LDS reads only, which a last tile that loads the next block
                    needs; None for no barrier. Without vmcnt waits a tile reads
                    nothing: it is a last tile, unless ``carry``. ``loads``: each
                    phase's VMEM ops. ``epi(idx, accs)`` adds work after MFMA ``idx``
                    (``StagedRows.step``). ``merge_loads``: VMEM ops may share an asm,
                    as in the loop tiles. In the static tiles each ends its asm: LLVM
                    computes a next block's load offsets right before their loads, and
                    an asm with several loads would keep all of theirs live, which
                    spills VGPRs in the monokernel."""
                    has_next = waits[0] is not None and waits[0] != READS_DONE
                    next_stage = (stage + 1) % STAGES
                    new_a = [[None] * WAVE_TILES for _ in range(2)]
                    new_b = [[None] * WAVE_TILES for _ in range(2)]
                    new_scales = [None, None]
                    sa = [Vec(scales[0])[k] for k in range(4)]
                    sb = [Vec(scales[1])[k] for k in range(4)]
                    vmem = [list(ops) for ops in loads]
                    slots = [sched.slots(p, len(vmem[p])) for p in range(2)]
                    run = []
                    for pair, (h, j, i) in enumerate(sched.order[::2]):
                        # The work after the pair follows its second MFMA, ``idx``; a
                        # VMEM op there issues in the pair's asm. No barrier has one.
                        # The pairs since the last work share one asm, so that the
                        # MFMAs ahead of a VMEM op in it cover its wait states.
                        # Without ``merge_loads`` a VMEM op ends the asm.
                        idx = 2 * pair + 1
                        phase = sched.phase(idx)
                        slot = len(vmem[phase]) > 0 and idx in slots[phase]
                        load = vmem[phase].pop(0) if slot else None
                        run.append((h, j, i, accs[i][j], load))
                        barrier = (
                            idx in sched.bars
                            and waits[sched.bars.index(idx)] is not None
                        )
                        reads = sched.reads[idx] if has_next else []
                        wait = (
                            idx + 2 in sched.bars
                            and waits[sched.bars.index(idx + 2)] is not None
                        )
                        if const_expr(
                            barrier
                            or len(reads) > 0
                            or wait
                            or epi is not None
                            or idx == len(sched.order) - 1
                            or (load is not None and not merge_loads)
                        ):
                            new = _mfma_pairs(
                                a_ops,
                                b_ops,
                                sa,
                                sb,
                                run,
                                m0_in_asm=merge_loads,
                                a_half_major=a_half_major,
                            )
                            for cell, acc in zip(run, new):
                                accs[cell[2]][cell[1]] = acc
                            run.clear()
                            fx.rocdl.sched_barrier(0)
                        if const_expr(barrier):
                            fx.rocdl.s_barrier()
                            fx.rocdl.sched_barrier(0)
                        for key in reads:
                            if const_expr(key[0] == "s"):
                                new_scales[key[1]] = read_scale(next_stage, key[1])
                            elif const_expr(key[0] == "b"):
                                new_b[key[1]][key[2]] = read_b(
                                    next_stage, key[1], key[2]
                                )
                            else:
                                new_a[key[1]][key[2]] = read_a(
                                    next_stage, key[1], key[2]
                                )
                            fx.rocdl.sched_barrier(0)
                        if const_expr(epi is not None):
                            epi(idx, accs)
                        # A barrier's wait goes a pair ahead of it, after the pair's
                        # loads and reads, so that the barrier's gap holds only itself.
                        # The second barrier frees only A, whose reads the wave's MFMAs
                        # have taken before it, so its wait skips the reads just issued.
                        if const_expr(wait):
                            bar = sched.bars.index(idx + 2)
                            vmcnt = waits[bar]
                            if const_expr(vmcnt == READS_DONE):
                                fx.rocdl.s_waitcnt(lgkmcnt=0)
                            elif const_expr(bar == 1):
                                fx.rocdl.s_waitcnt(vmcnt=vmcnt)
                            else:
                                fx.rocdl.s_waitcnt(vmcnt=vmcnt, lgkmcnt=0)
                            fx.rocdl.sched_barrier(0)
                    # Each VMEM op got one of its phase's slots.
                    assert not vmem[0] and not vmem[1]
                    new_scales = None if new_scales[0] is None else tuple(new_scales)
                    return accs, new_a, new_b, new_scales

                def tile_loads(t, stage, g2s=g2s):
                    """Tile ``t``'s loads by phase: tile ``t + 2``'s ``LOADS`` into its
                    own ``stage``. A dynamic ``t`` is a loop tile, which has both."""
                    if const_expr(isinstance(t, int) and t + 2 >= K_TILES):
                        return [], []
                    second = parts_ops(g2s, LOADS[1], t + 2, stage)
                    return parts_ops(g2s, LOADS[0], t + 2, stage), second

                def static_step(
                    accs,
                    a_ops,
                    b_ops,
                    scales,
                    t,
                    k_tile=k_tile,
                    next_rows=next_rows,
                    next_live=next_live,
                    staged_rows=staged_rows,
                ):
                    stage = t % STAGES
                    waits = TILE_WAITS[t]
                    loads = tile_loads(t, stage)
                    if const_expr(early_next and t >= K_TILES - 2):
                        # The next block's tile u loads into stage u as a tile t + 2
                        # would.
                        u = t - (K_TILES - 2)
                        g2s_next = loaders(*next_rows, next_live)
                        loads = tuple(
                            parts_ops(g2s_next, parts, u, u) for parts in LOADS
                        )
                    if const_expr(
                        t == K_TILES - 1 and next_rows is not None and not carry
                    ):
                        # Once every wave has read the block's last operands, the
                        # next block's tile 0 loads in the first phase, tile 1 in the
                        # second, or with early_next only tile 1.
                        waits = (READS_DONE, None)
                        if const_expr(not early_next):
                            ops = prologue_ops(loaders(*next_rows, next_live))
                            loads = (ops[:TILE_VMEM], ops[TILE_VMEM:])
                    if const_expr(t == K_TILES - 1 and staged_rows is not None):
                        return k_tile(
                            accs,
                            a_ops,
                            b_ops,
                            scales,
                            stage,
                            waits,
                            loads,
                            last_sched,
                            staged_rows.step,
                            merge_loads=False,
                        )
                    return k_tile(
                        accs,
                        a_ops,
                        b_ops,
                        scales,
                        stage,
                        waits,
                        loads,
                        merge_loads=False,
                    )

                def epilogue_loads(tile=tile, apply_prep=apply_prep):
                    # The bias and norm-weight loads land under the last tile's MFMAs.
                    values = [op() for op in store_c.load_ops(tile, apply_prep)]
                    fx.rocdl.sched_barrier(0)
                    return values

                # Prologue: tiles 0 and 1 in flight; wait for tile 0 and read it, or
                # take what the previous block's last tile read. When prefetching, the
                # previous block's stores, issued after them, count in the wait too.
                if const_expr(not prefetching):
                    issue(prologue_ops(g2s))
                if const_expr(carry):
                    a_ops, b_ops, scales = unflat_ops(carried[3:])
                else:
                    a_ops, b_ops, scales = read_tile0()
                accs = [[None] * WAVE_TILES for _ in range(WAVE_TILES)]

                epilogue_values = epilogue_loads() if K_TILES == 1 else []
                accs, a_ops, b_ops, scales = static_step(accs, a_ops, b_ops, scales, 0)
                if const_expr(TRIPS > 0):
                    for trip, state in range(
                        fx.Int32(0),
                        fx.Int32(TRIPS),
                        fx.Int32(1),
                        init=flat_state(accs, a_ops, b_ops, scales),
                    ):
                        accs, a_ops, b_ops, scales = unflat_state(state)
                        t0 = fx.Int32(trip) * STAGES + 1
                        for u in range_constexpr(STAGES):
                            stage = (1 + u) % STAGES
                            accs, a_ops, b_ops, scales = k_tile(
                                accs,
                                a_ops,
                                b_ops,
                                scales,
                                stage,
                                TILE_WAITS[1],
                                tile_loads(t0 + u, stage),
                            )
                        results = yield flat_state(accs, a_ops, b_ops, scales)
                    accs, a_ops, b_ops, scales = unflat_state(results)
                for t in range_constexpr(LOOP_END, K_TILES):
                    if const_expr(t == K_TILES - 1):
                        epilogue_values = epilogue_loads()
                    accs, a_ops, b_ops, scales = static_step(
                        accs, a_ops, b_ops, scales, t
                    )
                if const_expr(staged):
                    staged_rows.drain(accs)
                else:
                    # The epilogue's loads are asm, so LLVM does not wait for them;
                    # the next block's, issued after them, may stay in flight.
                    fx.rocdl.s_waitcnt(vmcnt=PREFETCH_VMEM if prefetching else 0)
                    col_max = None
                    if const_expr(col_amax_offset is not None and role == roles - 1):
                        col_max = aux + col_amax_offset
                    store_c.store_tiles(
                        mfma_drain(accs),
                        tile,
                        epilogue_values,
                        apply_prep,
                        col_max=col_max,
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
                state = [bstate[0]]
                if const_expr(prefetching):
                    state += list(next_rows)
                if const_expr(carry):
                    state += flat_ops(a_ops, b_ops, scales)
                _ = yield state
            if const_expr(prefetching):
                # The role's last block's loads for a next one still write LDS.
                fx.rocdl.s_waitcnt(vmcnt=0)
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

    @flyc.jit
    def launch_gemm_slots(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        A_scale: fx.Tensor,
        B_scale: fx.Tensor,
        Columns: fx.Tensor,
        Tables: fx.Tensor,
        Partials: fx.Tensor,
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
        grid_x = ceildiv(c_m, BLOCK_M) * ceildiv(c_n, BLOCK_N)
        if const_expr(persistent):
            grid_x = (grid_x > num_cu).select(fx.Int32(num_cu), grid_x)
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
            fx.Int64(0),
            h0,
            h1,
            h2,
            h3,
            h4,
            h5,
            value_attrs=value_attrs,
        ).launch(grid=(grid_x, 1, 1), block=(N_WAVES * 64, 1, 1), stream=stream)

    if roles > 1:
        launcher = launch_gemm_roles
    elif runtime:
        launcher = launch_gemm_slots
        launcher.slots = functools.partial(_slot_args, tuple(runtime))
    else:
        launcher = launch_gemm
    # LLVM otherwise aligns a loop only when that takes at most 4 bytes of padding, which
    # leaves the K loop's alignment to the code before it.
    llvm_options = launcher.compile_hints.setdefault("llvm_options", {})
    llvm_options["max-bytes-for-alignment"] = 32
    return set_slp_vectorize_once_used(launcher, False)
