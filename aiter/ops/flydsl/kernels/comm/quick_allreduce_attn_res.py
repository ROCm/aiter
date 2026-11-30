# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Attention-residual (AttnRes) epilogue of the quantized **mesh** all-reduce.

The arithmetic is the one-shot epilogue's -- see
``one_shot_allreduce_attn_res`` for the model and for why each ``fastmath``
context is where it is. What differs is the schedule it hangs off and, because
of that, one design decision:

**the tile's rows are normed one at a time, not all together.** The mesh ends a
tile holding ``rows_per_tile`` whole rows (8 at every world size for the widths
this builds), and the RMSNorm epilogue reduces all of them in one
``rms_rstd`` call -- one barrier instead of eight. AttnRes cannot afford that:
a row's mix needs its ``nvb`` bank rows live *across* the block reduction, so
batching the tile would hold ``rows_per_tile * nvb`` widened bank atoms at once
-- 512 VGPRs at ``rows_per_tile=8, nvb=8``. Row at a time takes that to
``nvb * 8 = 64`` f32. The price is ``rows_per_tile`` block reductions per tile
instead of one; at prefill the epilogue reads ``rows_per_tile * nvb * hidden``
bf16 of bank per tile, so it is bandwidth-bound and the extra barriers are not
the critical path.

Row at a time is necessary but **not sufficient at the wide end**, and that is
the reason ``reread`` exists. The register budget is not a constant, and it is
not continuous in the block either: it is the occupancy staircase
``512 // ceil(block / 256)`` VGPRs, rounded down to the 8-register granule --
block 256/512 get 256 (166-257 used, nothing spills), block **640 and 768 get
168**, block 896 and 1024 get **128**. So even ``nvb * 8`` f32 spills at the
wide end, and the spill grows with ``nvb`` -- 40 / 56 / 64 / 93 / 107 at block
896 and 193 / 376 / **690** at block 1024, against only 8 / 20 / 28 / 43 at
block 640. Reading the bank a second time from HBM for
the mix instead of holding it caps the spill (57-59 at block 896, 133-143 at
block 1024) and past the crossover is cheaper than the scratch traffic it
replaces: at TP8, hidden 7168, nvb=8, T=8192 the epilogue goes
394.2 -> 308.7 us and the fused call goes from 1.02x of a plain all-reduce plus
the Triton aggregation to **1.18x**. Below the crossover it is a 10-13 % loss.
The *amount held* is ``nvb * atoms_per_row * 8`` f32, so the choice is keyed on
the row width ``block * atoms_per_row`` rather than on the block.
See ``_reread_default`` for the measured table and ``reread`` to pin it.

The ring is deliberately **not** built. Its register budget is easier
(``rows_per_chunk = 1`` at TP8), but at TP8 the ring is 3.7-5.3x slower than the
mesh on the all-reduce itself, so a fused ring build would be fusing onto the
wrong schedule.

Prototype-stage limitations, all deliberate and all host-visible:

* ``bank_nb`` is a **build constant** (the bank's row count per token), not a
  kernel argument. That is what lets this reuse the fused mesh launcher's
  existing signature unchanged -- ``q_ptr`` carries the bank, ``q_scale_ptr``
  the ``cw`` row and ``w_bias`` the score epsilon. A production build would add
  the four arguments properly, as the one-shot does.
* No ``low_latency`` build. A **padded** build is supported: ``h_pad`` widens
  the workgroup's row while every HBM operand keeps its ``hidden`` stride, so
  the bank needs a bounded descriptor per row (``_bank_buf``) where the native
  build uses one flat one. The reason to want it is the occupancy step --
  ``block`` falls with ``h_pad / atoms_per_row``, and this epilogue's cost is
  keyed on that step, not on the row width.
* MXFP4 output quantization is not combined with it.
"""

import math

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T

from .one_shot_allreduce_attn_res import (
    _XPOSE_CHUNK,
    MAX_NVB,
    _block_reduce_many,
    _seg_width,
    _wave_reduce_add_xpose,
)
from .one_shot_allreduce_rmsnorm import _LdsWindow
from .quick_allreduce_codec import _atom_bf16_to_f16
from .quick_allreduce_fusions import (
    ATOM_ELEMS,
    ATOM_I32,
    block_reduce_add,
    make_row_io,
    make_wave_partials,
    pack_bf16,
    quick_reduce_row_block_at,
    residual_add,
    resolve_h_pad,
    scale_by_weight,
    wave_reduce_add,
)
from .quick_allreduce_rmsnorm import _atom_f16_to_f32
from .transport import (
    ATOMS,
    WAVE,
    _buffer_load,
    _buffer_ptr,
    _buffer_store,
    _to_sgpr_i64,
    atom_bf16_to_f32,
)

# ``_block_reduce_many`` and ``block_reduce_add`` each index a flat f32 array
# from 0, so the two reductions of one row take disjoint windows of the one
# allocation -- the same split the one-shot build uses, and for the same reason:
# the second's writes must not race a slow wave still reading the first's.


def _reread_default(row_block: int, nvb: int, atoms_per_row: int = 1) -> bool:
    """Should this build re-read the bank for the mix instead of holding it?

    The real rule is "re-read iff the holding build would spill", and that is
    now checkable -- ``vgpr_spill_count`` sits in the compiled artifact's
    ``gpu.binary`` ``kernel_metadata`` -- but only *after* compiling the build
    you are trying to choose. So this is the measured table instead, keyed on
    the **row width in atoms**, ``block * atoms_per_row`` (which is
    ``hidden // ATOM_ELEMS``, the same number at every world size and for every
    legal geometry of a width). It was keyed on ``block`` alone until N27, and
    that is only the same number when ``atoms_per_row == 1``: an
    ``atoms_per_row=2`` build holds twice the bank per thread at the same block,
    so it belongs in the wider row's cell. Measured consequence at TP4, T=8192,
    epilogue, hold vs re-read: hidden 10240 (block 640, apr 2, row 1280) at
    nvb=4 is **224.7 vs 136.6** -- the block key said hold and loses **1.64x**.

    * row 256 and 512 (hidden 2048 and 4096): at ``atoms_per_row=1``
      ``vgpr_count`` is 166-257 and **nothing spills at any nvb up to 8**, so
      the second HBM pass buys nothing and costs 10-13 % (hidden 4096, TP8,
      nvb=8: epilogue 146.7 and 269.3 us holding against 161.4 and 305.0
      re-reading, at T=8192/16384), and at TP2 hidden 4096 nvb=8 holding wins
      by 2.2-3.3x. **At ``atoms_per_row=2`` nvb=8 they cross, exactly as rows
      640-768 do** (N30), which is why this branch no longer stops at 640: the
      apr=2 holding build runs out of VGPRs and the compiler parks 69-80 values
      in the **AGPR** file, which the re-reading build never does. Measured at
      TP4, ``epi_us`` at T=8192, hold vs re-read: hidden 4096 (block 256, apr 2)
      **90.1/119.8 at nvb=5, 103.5/126.6 at nvb=6, 103.9/134.4 at nvb=7 and
      212.0/140.7 at nvb=8** -- holding by 1.22-1.33x up to nvb=7 and re-reading
      by **1.51x** at nvb=8, so the crossover is bracketed on both sides. Hidden
      2048 (block 128, apr 2) nvb=8 is **263.1/159.7, re-reading by 1.65x**,
      reproduced in three sessions to 1 % and at T=4096 as well. Worth 1.047x ->
      **1.244x** on the whole fused call at hidden 4096 nvb=8.
    * row 640 and 768 (hidden 5120 and 6144): at ``atoms_per_row=1`` the budget
      is **168**, one step of the occupancy staircase
      (``512 // ceil(block / 256)``, rounded to the 8-register granule) above
      896's 128, and the holding build spills only 8/20/28/43 (block 640) and
      14/30/34/51 (block 768) at nvb 4/5/6/8. **Through nvb=7 these widths take
      the narrow end's answer at every world size and in both geometries**:
      epilogue at T=8192, hold vs re-read, 118.4/188.4 (nvb=4), 140.3/222.4
      (nvb=5), 162.0/254.9 (nvb=6) at hidden 5120 TP8; 147.7/222.4 and
      167.8/253.5 at hidden 6144 TP8; 92.4/146.4 at TP4 and 72.8/113.7 at TP2
      for hidden 6144 nvb=6; and 85.9/140.9, 105.6/152.9, 142.2/160.6 at nvb
      5/6/7 for the TP4 hidden 6144 **apr=2** build. At nvb=5 that is the
      difference between a fused call of **1.34x** and one of 1.07x, so the
      boundary that matters is 896 and not 512.
      **nvb=8 is where the two geometries part**, and it is the geometry and not
      the world size: at row 768, hold vs re-read at T=8192 is 234.5/329.1 at
      TP8 and 109.4/189.3 at TP2 (both ``apr=1``, holding by ~40 %) but
      **385.4/191.3 at TP4** (``apr=2``, re-reading by 2.1x, reproduced at
      REPS=5). The ``apr=2`` build holds twice the bank per thread, so it alone
      crosses -- hence the ``atoms_per_row > 1`` term. Row 640 at nvb=8 is
      within 3-10 % either way at all three worlds.
    * row 896 (hidden 7168): ``vgpr_count`` is 128 and the holding build spills
      40/56/64/93/107 at nvb 1/2/4/6/8. Crossover measured at **nvb=5**
      (epilogue at T=8192: 184.6 vs 240.6 at nvb=4, 211.5 vs 208.2 at nvb=5,
      394.2 vs 308.7 at nvb=8).
    * row >= 1024 (hidden >= 8192): the holding build spills **193/376/690** at
      nvb 4/6/8 (hidden 16384) against 133/138/143 re-reading, so the crossover
      is at or below nvb=4 -- TP4 hidden 16384 (row 2048) T=4096 nvb=4: 244.0 vs
      **209.6**; TP8 hidden 8192 (row 1024) T=8192 nvb=4: 188.2 vs **168.2**;
      TP4 hidden 10240 (row 1280) T=8192 nvb=4: 224.7 vs **136.6**. At nvb=8 and
      hidden 8192 the two are within 3 % either way, so the rule costs nothing
      where it stops paying.

    Measured at hidden 2048 / 4096 / 5120 / 6144 / 7168 / 8192 / 10240 / 16384,
    at TP8, TP4 and TP2, with both ``atoms_per_row`` geometries at hidden 6144.
    Two known misses, both kept because no world-independent rule covers them:

    * TP4 hidden 5120 nvb=8 (row 640, apr 1) prefers re-reading by 9 % while the
      other two worlds prefer holding.
    * TP4 hidden 12288 nvb=4 (row 1536, apr 2) prefers **holding by 1.30x** on
      the epilogue (151.1 vs 196.5 us at T=8192, 239.8 vs 328.3 at T=16384,
      REPS=5) -- 6 % of the fused call, 1.312x holding against 1.240x
      re-reading. TP2 at the same cell prefers re-reading by 7 %, so the two
      worlds disagree. This is the one cell the ``>= 1024`` branch gets wrong:
      a full nvb=4 sweep of every legal row >= 1024 says re-read at TP2 at all
      five widths (by 8 % to 2.16x) and at TP4 at rows 1280 / 1792 / 2048 (by
      1.72x / 1.20x / 1.25x), with row 1024 a 3 % wash. Do not fit a third axis
      to it: the carrier is neither spill (monotone in width -- 104/112 holding
      and 52/66 re-reading at rows 1280/1536, TP4 -- while the preference
      flips) nor ``atoms_per_row`` (2 at every point of the TP4 sweep).
    """
    if row_block < 896:
        # Rows 256..768: the narrow end's answer through nvb=7 at every world
        # size and in both geometries. At nvb=8 the two geometries disagree
        # and the one-atom-per-row build is the one that wants to hold. This
        # branch used to stop at 640 with a categorical ``return False`` below
        # it; N30 measured rows 256 and 512 and they take the same condition,
        # so the two branches are one.
        return nvb >= 8 and atoms_per_row > 1
    if row_block >= 1024:
        return nvb >= 4
    return nvb >= 5


class MeshAttnResEpilogue:
    """AttnRes aggregation on the mesh's gathered tile (see the module doc)."""

    fusion = "attn_res"
    takes_operands = True
    mxfp4 = False
    low_latency = False

    def __init__(
        self,
        *,
        hidden: int,
        h_pad: int | None,
        block,
        world_size: int,
        nvb: int,
        bank_nb: int | None = None,
        write_bank: bool = True,
        out_norm: bool = True,
        reread: bool | None = None,
        pf_rs: int = 0,
        pf_ag: int = 0,
        stash_rows: int = 0,
        lazy_ag: bool = False,
        fuse_norm: bool = False,
        early_prefix: bool = False,
        xpose_chunk: int = _XPOSE_CHUNK,
        stash_dma: bool = False,
        rs_ahead: bool = False,
        pipe_rows: int = 0,
        pre_ld: bool = False,
        late_pout: bool = False,
        late_out: bool = False,
        helpers: int = 0,
        pf_stash: bool = False,
        help_bal: int = 0,
        helper_pf: bool = False,
        park_ag: bool = False,
        help_pair: int = 0,
        touch_next: bool = False,
        touch_wait: int = 0,
        sched: int = 0,
        sbias: int = -1,
        mclause: int = 0,
        relax: bool = False,
        lopt: int = 0,
        ld_first: bool = False,
    ):
        hidden = int(hidden)
        # A padded build widens the *workgroup*, not the tensor: the wire tile
        # is ``rows_per_tile`` rows of ``h_pad`` while every HBM operand -- the
        # payload, the prefix pair, ``cw``, ``ow`` and the bank -- keeps its
        # true ``hidden`` stride, and the pad columns are bounded away per row
        # (``make_rowbuf_atom_row`` for the payload, ``_bank_buf`` for the
        # bank). Pad lanes then load 0, so they contribute nothing to either
        # block reduction, and their stores are dropped. ``inv_h`` stays
        # ``1 / hidden`` for exactly that reason.
        nvb = int(nvb)
        if not 1 <= nvb <= MAX_NVB:
            raise ValueError(f"nvb must be in [1, {MAX_NVB}], got {nvb}")
        self.hidden = hidden
        self.h_pad = resolve_h_pad(hidden, h_pad)
        self.nvb = nvb
        self.write_bank = bool(write_bank)
        self.out_norm = bool(out_norm)
        # Rows the bank holds per token: the nvb earlier states plus, when the
        # snapshot is on, the slot this call writes the prefix to.
        self.bank_nb = int(nvb + 1 if bank_nb is None else bank_nb)
        if self.bank_nb < nvb + (1 if self.write_bank else 0):
            raise ValueError(
                f"bank_nb={self.bank_nb} is too small for nvb={nvb}"
                f"{' with the snapshot on' if self.write_bank else ''}"
            )
        # ``wide_rows`` (SILOTIGER-1278 round 4c): the epilogue runs once the
        # all-gather has handed the workgroup the whole tile, so -- as for
        # ``MeshRMSNormEpilogue`` -- a row may span several ranks' chunks. That
        # admits block 448 / atoms_per_row 2 at TP8 hidden 7168 (one occupancy
        # step up: 256 VGPRs instead of block 896's 128). The default pick is
        # still the narrowest row (block 896, apr 1), so the default build does
        # not change.
        self.block, self.atoms_per_row = quick_reduce_row_block_at(
            self.h_pad, world_size, block, wide_rows=True
        )
        self.padded = self.h_pad != hidden
        self.reread = (
            _reread_default(self.block * self.atoms_per_row, nvb, self.atoms_per_row)
            if reread is None
            else bool(reread)
        )
        self.rank_atoms = ATOMS // world_size
        self.rows_per_tile = ATOMS // self.atoms_per_row
        self.rows_per_chunk = self.rank_atoms // self.atoms_per_row
        self.n_waves = self.block // WAVE
        self.row_stride_i32 = hidden // 2
        self.hbm_tile_bytes = self.rows_per_tile * self.row_stride_i32 * 4
        # One row at a time, so one row's worth of partials: the 2*(nvb+1) score
        # sums and then the output norm's own sum after them.
        self.n_score_sums = 2 * (nvb + 1)
        self.partial_floats = (
            (self.n_score_sums + 1) * self.n_waves if self.n_waves > 1 else 0
        )
        # Bank-score prefetch (SILOTIGER-1278 round 4, default off). A bank row's
        # score sums do not depend on the all-reduce, only the prefix's do, so
        # the first ``pf_rs`` rows of the tile are scored while the workgroup
        # waits on its peers' reduce-scatter flags and the next ``pf_ag`` while
        # it waits on the all-gather's -- the mesh calls ``overlap_wait``
        # between each publish and its wait. The wave-reduced partials of those
        # 2*nvb sums park in LDS, one ``[sum][wave]`` window per row laid out
        # as ``_block_reduce_many`` lays out its own, and the epilogue adds the
        # prefix's two sums to the window and runs the same cross-wave fold:
        # every sum keeps its reduction tree, so the bits do not move. What
        # moves is the first of the two bank reads, off the post-wait path and
        # out from between the row-at-a-time barriers. 0/0 builds the code it
        # did before the knob existed.
        self.pf_rs = int(pf_rs)
        self.pf_ag = int(pf_ag)
        if self.pf_rs < 0 or self.pf_ag < 0:
            raise ValueError("pf_rs and pf_ag must be >= 0")
        if self.pf_rs + self.pf_ag > self.rows_per_tile:
            raise ValueError(
                f"pf_rs + pf_ag must be <= rows_per_tile={self.rows_per_tile}, "
                f"got {self.pf_rs} + {self.pf_ag}"
            )
        self.n_pf = self.pf_rs + self.pf_ag
        if self.n_pf and self.n_waves < 2:
            raise ValueError("bank-score prefetch needs a multi-wave block")
        self.pf_base = self.partial_floats
        # ``helper_pf`` (default off): a helper WG scores the bank rows of all
        # its rows into their windows while it waits for the all-gather flags
        # (the bank scores do not depend on the all-reduce), so after the flags
        # each of its rows has only the prefix's two sums, the mix and the norm
        # left. One window per row of the tile.
        self.helper_pf = bool(helper_pf)
        # ``park_ag`` (default off): the gathered tile (one f16 atom per row,
        # 32 VGPRs at TP8) is stored into this thread's own out slots right
        # after the all-gather and each row reloads its atom next to its
        # prefix_in load (same round trip); the row's out store overwrites the
        # slot afterwards. Frees those VGPRs across the rows so the bank loads
        # need not be batched. Same bits.
        self.park_ag = bool(park_ag)
        if self.helper_pf and self.n_waves < 2:
            raise ValueError("helper_pf needs a multi-wave block")
        n_win = self.rows_per_tile if self.helper_pf else self.n_pf
        if n_win:
            self.partial_floats += n_win * self.n_score_sums * self.n_waves
        # LDS bank stash (round 4, default 0 = off): the score pass writes bank
        # rows j < stash_rows of the row it scores, as raw bf16 (16 B per thread
        # per atom), into LDS, and the mix reads them back from there instead of
        # from HBM -- ``reread``'s second bank pass without its HBM bytes, and
        # without ``hold``'s VGPRs. Each thread reads only its own slots, so no
        # barrier is involved; same values, same arithmetic, same bits. Rows the
        # gaps prefetched (``pf_*``) still re-read: their score pass ran before
        # the slots were free.
        # Row pipeline (round 4, default off): row r-1's output-norm reduction
        # rides on row r's score reduction -- one barrier for both instead of
        # one each, 9 per tile instead of 16. Two windows alternate by row
        # parity, so a fast wave writing row r's partials never lands on the
        # window a slow wave is still reading row r-1's from. Each sum keeps
        # its own tree (the score sums ``_block_reduce_many``'s, the norm sum
        # ``block_reduce_add``'s sequential cross-wave add), so the bits stay.
        self.fuse_norm = bool(fuse_norm)
        self.fn_base = self.partial_floats
        if self.fuse_norm:
            if not self.out_norm or self.n_waves < 2 or self.n_pf:
                raise ValueError(
                    "fuse_norm is built for out_norm, multi-wave blocks and no pf_*"
                )
            self.partial_floats += 2 * (self.n_score_sums + 1) * self.n_waves
        self.stash_rows = int(stash_rows)
        if not 0 <= self.stash_rows <= nvb:
            raise ValueError(f"stash_rows must be in [0, {nvb}], got {stash_rows}")
        self.stash_base = 0
        if self.stash_rows:
            if self.n_waves < 2:
                raise ValueError("the LDS bank stash is built for multi-wave blocks")
            # 16 B aligned: the partials array is, and each slot is 4 words.
            self.stash_base = -(-self.partial_floats // 4) * 4
            self.partial_floats = self.stash_base + (
                self.stash_rows * self.atoms_per_row * self.block * ATOM_I32
            )
        # Per-row all-gather reads (round 4, default off): the mesh hands
        # ``finish_tile`` a lazy ``gathered`` whose atoms are loaded from the
        # inbox and dequantized at the row that uses them, so the seven peer
        # atoms (28 VGPRs at TP8) are not live across the earlier rows -- the
        # epilogue spills at 128 VGPRs, and a spill reload behind the bank loads
        # waits out their whole latency. Same packets, same dequant, same bits.
        self.lazy_ag = bool(lazy_ag)
        # Prefix pass first (round 4, default off): right after the all-gather
        # every row's prefix is formed and stored to prefix_out, so the gathered
        # tile (32 VGPRs at TP8) dies before the first row instead of after the
        # last; each row then reloads its own prefix from prefix_out (just
        # written by this thread, so an L2 hit) where it loaded prefix_in. One
        # ``vmcnt(0)`` orders the reloads after the stores. Same bits.
        self.early_prefix = bool(early_prefix)
        # Rows per emission chunk of the score sums' wave reduction (round 4;
        # default = the one-shot's 6). Only the emission order moves -- every
        # sum keeps its XOR 32..1 tree -- so the bits stay; it trades swizzles
        # in flight under one wait against live values.
        self.xpose_chunk = int(xpose_chunk)
        if self.xpose_chunk < 1:
            raise ValueError("xpose_chunk must be >= 1")
        if self.early_prefix and fuse_norm:
            raise ValueError("early_prefix is not built with fuse_norm")
        # Bank rows straight into the stash (round 4, default off): with every
        # bank row stashed, the score pass can read them from LDS too, and the
        # HBM read becomes a global->LDS DMA (``buffer_load ... lds``, no VGPRs)
        # issued early -- row 0's while the workgroup waits on the all-gather
        # flags (``overlap_wait``), row r+1's as soon as row r's mix has read
        # the slots, so it overlaps row r's norm reduction, barrier and store.
        # Each lane DMAs into its own slot, so only the issuing wave's vmcnt
        # orders it. Same bytes, same arithmetic, same bits.
        self.stash_dma = bool(stash_dma)
        # Next tile's reduce-scatter ahead of this tile's epilogue (round 4b,
        # default off): the mesh publishes tile i+1's RS packets right after
        # tile i's all-gather, so the xGMI traffic and the peers' flag latency
        # of tile i+1 overlap tile i's bank read. A mesh schedule change, kept
        # here so the facade's epilogue options carry it. Same packets, same
        # bits; the own share is reloaded from the input. Not with lazy_ag (the
        # AG slot must be read out before the next RS publish) nor pf_rs (its
        # windows would be the next tile's while this tile's are still live).
        self.rs_ahead = bool(rs_ahead)
        # Row software pipeline (round 4b, default off): once row r's bank rows
        # are scored, the raw loads of row r+1's first ``pipe_rows`` bank rows
        # are issued and carried in VGPRs (4 per row) across row r's
        # reductions, mix and store, so their HBM latency leaves row r+1's
        # dependency chain. Same loads, same widening, same bits. Rows scored
        # by pf_rs/pf_ag need none; not built for the fuse_norm pipeline or
        # stash_dma (which moves the same latency through LDS).
        self.pipe_rows = int(pipe_rows)
        if not 0 <= self.pipe_rows <= self.nvb:
            raise ValueError(f"pipe_rows must be in [0, nvb={self.nvb}]")
        if self.pipe_rows and (self.fuse_norm or self.stash_dma):
            raise ValueError("pipe_rows is not built with fuse_norm or stash_dma")
        # Per-row VMEM chain (round 4b, default off). In the default ISA each row
        # starts with out-store(r-1) -> prefix_in load(r) -> vmcnt(0), which
        # waits out the store's ack as well as the load, then prefix_out
        # store(r) ahead of the bank loads, whose first wait then covers that
        # store too. ``pre_ld`` loads row r+1's prefix_in once row r's bank
        # rows are scored (4 VGPRs carried), so it is back before row r's out
        # store is issued; ``late_pout`` issues the prefix_out store after the
        # row's score loop instead of before its bank loads. Same values, same
        # addresses (prefix_out is never read back here), same bits.
        self.pre_ld = bool(pre_ld)
        self.late_pout = bool(late_pout)
        # ``late_out``: row r's out store is issued in row r+1 next to
        # ``late_pout``'s store (after r+1's score loop), not right before
        # r+1's prefix_in load, so that load's wait no longer covers the
        # store's ack. 4 VGPRs carried; the tile's last row stores at the end.
        self.late_out = bool(late_out)
        # Helper workgroups (round 4b lever 2, default off): when the host
        # launches two blocks per tile (M <= 1024 at grid 256: 128 tiles, 128
        # idle CUs), the mesh pairs each main WG with a helper WG that takes
        # half the tile's rows (see ``make_quick_allreduce_mesh_kernel``).
        # Rows are independent, so the bits do not move. Only the plain
        # per-row path: no pf/pipe/pre_ld state crossing rows, no lazy_ag,
        # stash_dma, fuse_norm, early_prefix or rs_ahead.
        # ``pf_stash`` (default off): the one prefetched row (n_pf == 1) parks
        # its bank rows in the LDS stash while it is scored in the flag wait,
        # so its mix reads LDS instead of HBM a second time. Same bits.
        self.pf_stash = bool(pf_stash)
        if self.pf_stash and (self.n_pf != 1 or not self.stash_rows):
            raise ValueError(
                "pf_stash needs exactly one prefetched row and stash_rows > 0"
            )
        self.helpers = int(helpers)
        # Balanced helpers (default off): ``help_bal`` = 10*G + S, every main WG
        # hands its last G rows to a helper serving S mains, for launches where
        # num_tiles + ceil(num_tiles / S) fits the grid (1024 < M < 2048 at
        # grid 256). Same per-row restrictions as ``helpers``.
        self.help_bal = int(help_bal)
        if self.park_ag and (self.fuse_norm or self.early_prefix or self.lazy_ag):
            raise ValueError(
                "park_ag is not built with fuse_norm, early_prefix or lazy_ag"
            )
        # Paired helpers over many tiles (default off): ``help_pair`` = G, the
        # host launches 2 * min(num_tiles, grid // 2) blocks and helper b runs
        # the last G rows of every tile of main b (see the mesh).
        self.help_pair = int(help_pair)
        if self.help_pair and (
            not 1 <= self.help_pair < self.rows_per_tile
            or self.helpers
            or self.help_bal
            or self.n_pf
            or self.pipe_rows
            or self.pre_ld
            or self.lazy_ag
            or self.stash_dma
            or self.fuse_norm
            or self.early_prefix
            or self.rs_ahead
            or self.park_ag
        ):
            raise ValueError(
                "help_pair = G in [1, rows) on the plain per-row epilogue only"
            )
        if self.helper_pf and (
            self.n_pf or not (self.helpers or self.help_bal or self.help_pair)
        ):
            raise ValueError("helper_pf needs helpers or help_bal and no pf_rs/pf_ag")
        if self.help_bal and (
            self.helpers
            or self.n_pf
            or self.pipe_rows
            or self.pre_ld
            or self.lazy_ag
            or self.stash_dma
            or self.fuse_norm
            or self.early_prefix
            or self.rs_ahead
        ):
            raise ValueError("help_bal is built for the plain per-row epilogue only")
        if self.helpers not in (0, 1, 3, 7):
            raise ValueError(
                "helpers must be 0, 1, 3 or 7 (helpers + 1 divides 8 rows)"
            )
        if self.helpers and (
            self.n_pf
            or self.pipe_rows
            or self.pre_ld
            or self.lazy_ag
            or self.stash_dma
            or self.fuse_norm
            or self.early_prefix
            or self.rs_ahead
        ):
            raise ValueError("helpers is built for the plain per-row epilogue only")
        if self.late_out and (self.fuse_norm or self.early_prefix):
            raise ValueError("late_out is not built with fuse_norm or early_prefix")
        if (self.pre_ld or self.late_pout) and (self.fuse_norm or self.early_prefix):
            raise ValueError(
                "pre_ld / late_pout are not built with fuse_norm or early_prefix"
            )
        if self.rs_ahead and (self.lazy_ag or self.pf_rs):
            raise ValueError("rs_ahead needs lazy_ag off and pf_rs == 0")
        if self.stash_dma and (
            self.stash_rows != nvb
            or self.padded
            or self.atoms_per_row != 1
            or self.n_pf
            or fuse_norm
            or self.early_prefix
        ):
            raise ValueError(
                "stash_dma needs stash_rows == nvb, a native one-atom row and no "
                "pf_*/fuse_norm/early_prefix"
            )
        # L2 warm-up touches (round 4c, default off). A tile's bank rows for
        # one token are ``nvb`` contiguous rows of ``hidden`` bf16 -- at TP8
        # hidden 7168 nvb 8 that is 896 lines of 128 B, one per thread of the
        # 896-thread block. A touch is a one-dword load of this thread's line
        # whose value only feeds a sink, so the line is in L2 / MALL when the
        # row's real loads (and their 2-3 serial batches) come. ``touch_next``
        # touches row r+1 at the start of row r; ``touch_wait`` = T touches
        # rows 0..T-1 of the tile while the WG waits on its reduce-scatter
        # flags. The sink is xor-folded and written once per tile to a
        # dedicated LDS word nobody reads. Bits of the output do not move.
        self.touch_next = bool(touch_next)
        self.touch_wait = int(touch_wait)
        if not 0 <= self.touch_wait <= self.rows_per_tile:
            raise ValueError(f"touch_wait must be in [0, {self.rows_per_tile}]")
        # LLVM scheduler knobs (round 4c, default off): no code change here,
        # only the tag/spec, which the host facade turns into scoped LLVM
        # cl::opts at compile time -- ``sched`` picks amdgpu-sched-strategy
        # (1 max-ilp, 2 max-memory-clause, 3 iterative-ilp, 4 iterative-minreg,
        # 5 iterative-maxocc), ``sbias`` amdgpu-schedule-metric-bias (>= 0),
        # ``mclause`` amdgpu-max-memory-clause (> 0). Aimed at the 2-3 serial
        # batches of <= 4 bank loads per row the default schedule emits.
        self.sched = int(sched)
        self.sbias = int(sbias)
        self.mclause = int(mclause)
        # ``relax``: amdgpu-schedule-relaxed-occupancy (same scoping).
        self.relax = bool(relax)
        # ``lopt``: bitmask of more scheduler cl::opts (facade ``_LOPT``).
        self.lopt = int(lopt)
        # ``ld_first`` (round 4c, default off): the row's stashed bank rows
        # are loaded (raw, 4 VGPRs each) at the very top of the row, before
        # the prefix_in load, so all of them are in flight at once; the score
        # loop then widens / stashes them as before. ``pipe_rows`` within the
        # row instead of across rows. Same bits.
        self.ld_first = bool(ld_first)
        if self.ld_first and (self.pipe_rows or not self.stash_rows or self.stash_dma):
            raise ValueError(
                "ld_first needs stash_rows > 0 and no pipe_rows / stash_dma"
            )
        if not 0 <= self.sched <= 5:
            raise ValueError("sched must be in [0, 5]")
        self.touch_slot = 0
        if self.touch_next or self.touch_wait:
            if self.padded or self.fuse_norm or self.n_waves < 2:
                raise ValueError(
                    "touch_* is built for the native multi-wave per-row path"
                )
            self.touch_slot = -(-self.partial_floats // 4) * 4
            self.partial_floats = self.touch_slot + 4
        self._partials = (
            make_wave_partials(self.partial_floats) if self.partial_floats else None
        )

    @property
    def tag(self) -> str:
        tag = f"_attnres_h{self.hidden}_v{self.nvb}_nb{self.bank_nb}"
        # h_pad changes the geometry and which loads carry a bound, so a padded
        # build must not share a JIT key with the native one.
        if self.padded:
            tag += f"_p{self.h_pad}"
        if self.write_bank:
            tag += "_wb"
        if not self.out_norm:
            tag += "_nonorm"
        if self.reread:
            tag += "_rr"
        if self.n_pf:
            tag += f"_pf{self.pf_rs}x{self.pf_ag}"
        if self.stash_rows:
            tag += f"_st{self.stash_rows}"
        if self.lazy_ag:
            tag += "_lag"
        if self.fuse_norm:
            tag += "_fn"
        if self.early_prefix:
            tag += "_ep"
        if self.xpose_chunk != _XPOSE_CHUNK:
            tag += f"_xc{self.xpose_chunk}"
        if self.stash_dma:
            tag += "_dma"
        if self.rs_ahead:
            tag += "_rsa"
        if self.pipe_rows:
            tag += f"_pipe{self.pipe_rows}"
        if self.pre_ld:
            tag += "_pld"
        if self.late_pout:
            tag += "_lpo"
        if self.late_out:
            tag += "_lou"
        if self.pf_stash:
            tag += "_pfs"
        if self.help_bal:
            tag += f"_hb{self.help_bal}"
        if self.helper_pf:
            tag += "_hpf"
        if self.park_ag:
            tag += "_pag"
        if self.help_pair:
            tag += f"_hp{self.help_pair}"
        if self.helpers:
            tag += "_hlp" if self.helpers == 1 else f"_hlp{self.helpers}"
        if self.touch_next:
            tag += "_tn"
        if self.touch_wait:
            tag += f"_tw{self.touch_wait}"
        if self.sched:
            tag += f"_s{self.sched}"
        if self.sbias >= 0:
            tag += f"_sb{self.sbias}"
        if self.mclause:
            tag += f"_mc{self.mclause}"
        if self.relax:
            tag += "_rx"
        if self.lopt:
            tag += f"_lo{self.lopt}"
        if self.ld_first:
            tag += "_lf"
        return tag

    def spec(self) -> dict:
        spec = {
            "fusion": self.fusion,
            "hidden": self.hidden,
            "h_pad": self.h_pad,
            "padded": self.padded,
            "mxfp4": False,
            "low_latency": False,
            "atoms_per_row": self.atoms_per_row,
            "rows_per_tile": self.rows_per_tile,
            "nvb": self.nvb,
            "bank_nb": self.bank_nb,
            "write_bank": self.write_bank,
            "out_norm": self.out_norm,
            "reread": self.reread,
        }
        if self.n_pf:
            spec.update(pf_rs=self.pf_rs, pf_ag=self.pf_ag)
        if self.stash_rows:
            spec.update(stash_rows=self.stash_rows)
        if self.lazy_ag:
            spec.update(lazy_ag=True)
        if self.fuse_norm:
            spec.update(fuse_norm=True)
        if self.early_prefix:
            spec.update(early_prefix=True)
        if self.rs_ahead:
            spec.update(rs_ahead=True)
        if self.pipe_rows:
            spec.update(pipe_rows=self.pipe_rows)
        if self.pre_ld:
            spec.update(pre_ld=True)
        if self.late_pout:
            spec.update(late_pout=True)
        if self.late_out:
            spec.update(late_out=True)
        if self.pf_stash:
            spec.update(pf_stash=True)
        if self.help_bal:
            spec.update(help_bal=self.help_bal)
        if self.helper_pf:
            spec.update(helper_pf=True)
        if self.park_ag:
            spec.update(park_ag=True)
        if self.help_pair:
            spec.update(help_pair=self.help_pair)
        if self.helpers:
            spec.update(helpers=self.helpers)
        if self.touch_next:
            spec.update(touch_next=True)
        if self.touch_wait:
            spec.update(touch_wait=self.touch_wait)
        if self.sched:
            spec.update(sched=self.sched)
        if self.sbias >= 0:
            spec.update(sbias=self.sbias)
        if self.mclause:
            spec.update(mclause=self.mclause)
        if self.relax:
            spec.update(relax=True)
        if self.lopt:
            spec.update(lopt=self.lopt)
        if self.ld_first:
            spec.update(ld_first=True)
        return spec

    def bind(self, **kwargs):
        return _BoundMeshAttnRes(self, **kwargs)


class _ParkedAtoms:
    """``park_ag``'s ``gathered``: indexing reloads the atom from the thread's
    out slot. Trace-time only."""

    def __init__(self, io, buf, tile):
        self.io, self.buf, self.tile = io, buf, tile

    def __getitem__(self, j):
        return self.io.load(self.buf, self.tile, j)


class _BoundMeshAttnRes:
    def __init__(
        self,
        epi,
        *,
        tid,
        nbytes,
        num_tiles,
        inp_ptr,
        out_ptr,
        res_in_ptr,
        res_out_ptr,
        w_ptr,
        eps,
        w_bias,
        q_ptr,
        q_scale_ptr,
        allocator,
        **_unused,
    ):
        """The fused mesh launcher's signature, reinterpreted (module doc):
        ``res_in``/``res_out`` are the prefix in and out, ``w``/``eps`` the
        output norm, ``w_bias`` the score epsilon, ``q_ptr`` the bank and
        ``q_scale_ptr`` the ``cw`` row."""
        self.epi = epi
        self.tid = tid
        self.eps = eps
        self.score_eps = w_bias
        io = make_row_io(
            tid=tid,
            nbytes=nbytes,
            num_tiles=num_tiles,
            block=epi.block,
            atoms_per_row=epi.atoms_per_row,
            rows_per_tile=epi.rows_per_tile,
            row_stride_i32=epi.row_stride_i32,
            padded=epi.padded,
            hidden=epi.hidden,
            # A partial last tile has rows past M; on a padded build their
            # per-row descriptors must not reach past the tensor. Unpadded, the
            # whole-payload descriptor already does this and the flag is unread.
            bound_rows=True,
        )
        self.io = io
        self.lds = None
        if epi._partials is not None:
            self.lds = allocator.allocate(epi._partials).peek().wave.ptr
        self.out_buf = io.operand(out_ptr)
        self.in_buf = io.operand(inp_ptr)
        self.prefix_in_buf = io.operand(res_in_ptr)
        self.prefix_out_buf = io.operand(res_out_ptr)

        # This thread's atom columns within one bf16 row, as i32 offsets.
        self.col_i32 = [
            (fx.Int32(a * epi.block) + tid) * fx.Int32(ATOM_I32)
            for a in range_constexpr(epi.atoms_per_row)
        ]
        # The bank is (M, bank_nb, hidden) bf16, outside the payload's window,
        # so it gets its own descriptor. Bounding it by the live row count is
        # what keeps a partial last tile's dead rows from reading or writing
        # past the tensor -- the same job ``nbytes`` does for the payload.
        #
        # A padded build cannot use one flat descriptor: its pad columns run
        # past the end of their own row, and a whole-tensor bound would read
        # the *next* bank row there instead of returning 0. So it bounds a
        # descriptor per row, in ``_bank_buf`` -- the bank's version of what
        # ``make_rowbuf_atom_row`` does for the payload.
        self.bank_ptr = _to_sgpr_i64(q_ptr)
        self.nbytes = nbytes
        self.bank_buf = None
        if const_expr(not epi.padded):
            self.bank_buf = _buffer_ptr(
                self.bank_ptr,
                T.i32,
                16,
                num_records_bytes=nbytes * fx.Int64(epi.bank_nb),
            )
        # cw is one fp32 (hidden,) row shared by every token: read once.
        cw_buf = _buffer_ptr(
            _to_sgpr_i64(q_scale_ptr),
            T.f32,
            16,
            num_records_bytes=fx.Int64(epi.hidden * 4),
        )
        self.cw = []
        for a in range_constexpr(epi.atoms_per_row):
            base = (fx.Int32(a * epi.block) + tid) * fx.Int32(ATOM_ELEMS)
            lo = _buffer_load(cw_buf, base, 4, fx.Float32)
            hi = _buffer_load(cw_buf, base + fx.Int32(4), 4, fx.Float32)
            self.cw.append(
                fx.Vector.from_elements(
                    [lo[e] for e in range_constexpr(4)]
                    + [hi[e] for e in range_constexpr(4)],
                    fx.Float32,
                )
            )

        self.ow_atoms = None
        if const_expr(epi.out_norm):
            w_buf = io.operand(w_ptr, records=fx.Int64(epi.hidden * 2))
            self.ow_atoms = [
                io.load(w_buf, fx.Int32(0), a)
                for a in range_constexpr(epi.atoms_per_row)
            ]

    # -- mesh hooks -----------------------------------------------------------

    def load_atom(self, tile, atom):
        return _atom_bf16_to_f16(self.io.load(self.in_buf, tile, atom))

    def stash_own(self, tile, atom, value):
        """As in the RMSNorm epilogue: park the raw fp16 bits in ``out`` and
        overwrite them below. The all-gather publish between the two drains
        ``vmcnt``, so the reload sees the store."""
        self.io.store(self.out_buf, tile, atom, value)

    def unstash_own(self, tile, atom):
        return self.io.load(self.out_buf, tile, atom)

    def prefetch(self, tile):
        """Not built: the hoist is the ``low_latency`` build's, which this
        prototype does not have."""
        return

    def overlap_wait(self, tile, phase):
        """Work for the gap between a publish and its wait (``pf_rs`` /
        ``pf_ag``, see ``MeshAttnResEpilogue.__init__``): score this tile's
        prefetched rows' bank rows into their LDS windows. *phase* is the
        mesh's phase constant, 0 for reduce-scatter and 1 for all-gather.
        Nothing is emitted when the knob is off. No barrier: the wait's own
        join orders these LDS stores before any read of them."""
        epi = self.epi
        if const_expr(epi.stash_dma and phase == 1):
            self._dma_row(tile, 0)
        if const_expr(epi.touch_wait and phase == 0):
            for r in range_constexpr(epi.touch_wait):
                self._touch(tile, r)
        lo, hi = (0, epi.pf_rs) if phase == 0 else (epi.pf_rs, epi.n_pf)
        for r in range_constexpr(lo, hi):
            self._pf_score(tile, r)

    def _touch(self, tile, r):
        """``touch_*``: one-dword load of this thread's 128 B line of row *r*'s
        ``nvb`` bank rows, folded into the sink (see ``touch_next``)."""
        epi = self.epi
        off = self._bank_row_i32(tile, r, 0) + self.tid * fx.Int32(32)
        lim = fx.Int32(epi.nvb * epi.row_stride_i32)
        # threads past the nvb rows' lines (none at 896 x 128 B = 8 x 14 KB)
        # touch their row's first line again
        off = (self.tid * fx.Int32(32) < lim).select(
            off, self._bank_row_i32(tile, r, 0)
        )
        v = _buffer_load(self.bank_buf, off, 1, fx.Int32)[0]
        if const_expr(getattr(self, "_sink", None) is None):
            self._sink = v
        else:
            self._sink = self._sink ^ v

    def _touch_flush(self):
        """Write the sink to the dedicated LDS word (keeps the touches)."""
        if const_expr(getattr(self, "_sink", None) is not None):
            sink = fx.Vector.from_elements([self._sink], fx.Int32).bitcast(fx.Float32)[
                0
            ]
            _LdsWindow(self.lds, fx.Int32(self.epi.touch_slot))[fx.Int32(0)] = sink
            self._sink = None

    def prefetch_rows(self, tile, rows):
        """``helper_pf``: score *rows*' bank rows into their windows."""
        if const_expr(self.epi.helper_pf):
            for r in rows:
                self._pf_score(tile, r)

    def finish_tile(self, tile, gathered, pre=None, rows=None):
        if const_expr(self.epi.fuse_norm):
            self._finish_tile_fn(tile, gathered)
            return
        if const_expr(self.epi.early_prefix):
            self._prefix_pass(tile, gathered)
            # the reloads in _agg_row must see these stores
            rocdl.s_waitcnt(vmcnt=0)
            gathered = None
        self._pipe = {}
        self._pre = None
        self._out_pend = None
        order = tuple(range(self.epi.rows_per_tile)) if rows is None else tuple(rows)
        self._pf_set = (
            frozenset(pre) if isinstance(pre, (tuple, frozenset)) else frozenset()
        )
        if const_expr(self.epi.park_ag):
            apr = self.epi.atoms_per_row
            for r in order:
                for a in range_constexpr(apr):
                    self.io.store(
                        self.out_buf, tile, r * apr + a, gathered[r * apr + a]
                    )
            # each row's reload must see its store
            rocdl.s_waitcnt(vmcnt=0)
            gathered = _ParkedAtoms(self.io, self.out_buf, tile)
        for i, r in enumerate(order):
            if const_expr(self.epi.touch_next and i + 1 < len(order)):
                self._touch(tile, order[i + 1])
            self._agg_row(tile, r, gathered)
        self._flush_out(tile)
        if const_expr(self.epi.touch_next or self.epi.touch_wait):
            self._touch_flush()

    def _prefix_pass(self, tile, gathered):
        """``early_prefix``: prefix_out = bf16(prefix_in + bf16(all-reduce)) for
        every row of the tile, as ``_agg_row`` computes it."""
        epi = self.epi
        apr = epi.atoms_per_row
        for r in range_constexpr(epi.rows_per_tile):
            idx = [r * apr + a for a in range_constexpr(apr)]
            packed = pack_bf16(
                residual_add(
                    [_atom_f16_to_f32(gathered[j]) for j in idx],
                    [self.io.load(self.prefix_in_buf, tile, j) for j in idx],
                )
            )
            for a in range_constexpr(apr):
                self.io.store(self.prefix_out_buf, tile, idx[a], packed[a])

    # -- row pipeline (fuse_norm) -----------------------------------------------

    def _finish_tile_fn(self, tile, gathered):
        epi = self.epi
        prev = None
        for r in range_constexpr(epi.rows_per_tile):
            pv, rows, sums = self._fn_front(tile, r, gathered)
            totals, tot_prev = self._fn_reduce(
                r, sums, None if prev is None else prev[2]
            )
            if const_expr(prev is not None):
                self._fn_store(tile, prev[0], prev[1], tot_prev)
            mix, local = self._fn_mix(tile, r, pv, rows, totals)
            prev = (r, mix, local)
        lds2 = _LdsWindow(self.lds, fx.Int32(epi.n_score_sums * epi.n_waves))
        total = block_reduce_add([prev[2]], tid=self.tid, block=epi.block, lds=lds2)[0]
        self._fn_store(tile, prev[0], prev[1], total)

    def _fn_front(self, tile, r, gathered):
        """``_agg_row`` up to the score reduction: prefix out, the row's
        ``2*(nvb+1)`` per-thread score sums."""
        epi = self.epi
        apr = epi.atoms_per_row
        idx = [r * apr + a for a in range_constexpr(apr)]
        packed = pack_bf16(
            residual_add(
                [_atom_f16_to_f32(gathered[j]) for j in idx],
                [self.io.load(self.prefix_in_buf, tile, j) for j in idx],
            )
        )
        for a in range_constexpr(apr):
            self.io.store(self.prefix_out_buf, tile, idx[a], packed[a])
        if const_expr(epi.write_bank):
            self._bank_store_row(tile, r, epi.nvb, packed)
        pv = [atom_bf16_to_f32(p) for p in packed]
        rows = (
            None
            if const_expr(epi.reread or epi.stash_rows)
            else self._bank_rows(tile, r)
        )
        dots, sqs = [], []
        for j in range_constexpr(epi.nvb):
            if const_expr(rows is None and j < epi.stash_rows):
                row = self._bank_row_stashed(tile, r, j)
            else:
                row = self._bank_row(tile, r, j) if rows is None else rows[j]
            d, s = self._row_dot_sq(row)
            dots.append(d)
            sqs.append(s)
        d, s = self._row_dot_sq(pv)
        dots.append(d)
        sqs.append(s)
        return pv, rows, dots + sqs

    def _fn_reduce(self, r, sums, local_prev):
        """One barrier for row *r*'s score sums and, when given, the previous
        row's output-norm partial."""
        epi = self.epi
        n = epi.n_score_sums
        nw = epi.n_waves
        lds = _LdsWindow(self.lds, fx.Int32(epi.fn_base + (r % 2) * (n + 1) * nw))
        locals_ = _wave_reduce_add_xpose(sums, _XPOSE_CHUNK)
        wid = self.tid // fx.Int32(WAVE)
        for row in range_constexpr(n):
            lds[fx.Int32(row * nw) + wid] = locals_[row]
        if const_expr(local_prev is not None):
            lds[fx.Int32(n * nw) + wid] = wave_reduce_add([local_prev])[0]
        gpu.barrier()
        totals = _block_reduce_read(n, tid=self.tid, block=epi.block, lds=lds)
        tot_prev = None
        if const_expr(local_prev is not None):
            # ``block_reduce_add``'s read: every thread adds the waves in order.
            for w in range_constexpr(nw):
                v = fx.Float32(lds[fx.Int32(n * nw + w)])
                tot_prev = v if tot_prev is None else tot_prev + v
        return totals, tot_prev

    def _fn_mix(self, tile, r, pv, rows, totals):
        """``_agg_row`` from the scores to the mix and its local norm sum."""
        epi = self.epi
        apr = epi.atoms_per_row
        inv_h = 1.0 / epi.hidden
        n_rows = epi.nvb + 1
        with fx.fastmath("afn"):
            scores = [
                totals[k] * fmath.rsqrt(totals[n_rows + k] * inv_h + self.score_eps)
                for k in range_constexpr(n_rows)
            ]
        m = scores[0]
        for k in range_constexpr(1, n_rows):
            m = (scores[k] > m).select(scores[k], m)
        weights = [fmath.exp(s - m) for s in scores]
        denom = None
        for k in range_constexpr(epi.nvb):
            denom = weights[k] if denom is None else denom + weights[k]
        inv = fx.Float32(1.0) / (denom + weights[epi.nvb])
        accs = [None] * apr
        for k in range_constexpr(epi.nvb):
            if const_expr(rows is None and k < epi.stash_rows):
                row = self._stash_row(k)
            else:
                row = self._bank_row(tile, r, k) if rows is None else rows[k]
            wk = weights[k] * inv
            for a in range_constexpr(apr):
                with fx.fastmath("contract"):
                    term = row[a] * wk
                    accs[a] = term if accs[a] is None else accs[a] + term
        mix = []
        for a in range_constexpr(apr):
            with fx.fastmath("contract"):
                pterm = pv[a] * (weights[epi.nvb] * inv)
                mix.append(pterm if accs[a] is None else pterm + accs[a])
        local = None
        for a in range_constexpr(apr):
            s = fx.Float32(
                (mix[a] * mix[a]).reduce(ReductionOp.ADD, fastmath="reassoc")
            )
            local = s if local is None else local + s
        return mix, local

    def _fn_store(self, tile, r, mix, total):
        epi = self.epi
        inv_h = 1.0 / epi.hidden
        scale = fx.Float32(1.0) / fmath.sqrt(total * inv_h + self.eps)
        out = scale_by_weight(mix, scale, self.ow_atoms)
        for a in range_constexpr(epi.atoms_per_row):
            self.io.store(self.out_buf, tile, r * epi.atoms_per_row + a, out[a])

    # -- the row ---------------------------------------------------------------

    def _bank_row_i32(self, tile, r, j):
        """i32 offset of bank row *j* of the token at row *r* of *tile*."""
        token = tile * fx.Int32(self.epi.rows_per_tile) + fx.Int32(r)
        return (token * fx.Int32(self.epi.bank_nb) + fx.Int32(j)) * fx.Int32(
            self.epi.row_stride_i32
        )

    def _bank_buf(self, tile, r, j):
        """A padded build's descriptor over bank row *j* of row *r* of *tile*.

        Base is the row's first element, ``num_records`` its own ``hidden * 2``
        live bytes -- so this thread's pad columns sit past the end of the
        descriptor and load 0 / drop their stores, with no lane predicate. A
        row whose token is past ``M`` (the last tile is partial) gets 0 records
        instead, which is the row bound ``nbytes`` gives the payload.
        """
        epi = self.epi
        row_bytes = fx.Int64(epi.hidden * 2)
        token = tile * fx.Int32(epi.rows_per_tile) + fx.Int32(r)
        token64 = fx.Int64(token)
        tok_start = token64 * row_bytes
        base = self.bank_ptr + (token64 * fx.Int64(epi.bank_nb) + fx.Int64(j)) * (
            row_bytes
        )
        # ``select``, not ``if``: ``tok_start < nbytes`` is a runtime value.
        records = (tok_start < self.nbytes).select(row_bytes, fx.Int64(0))
        return _buffer_ptr(base, T.i32, 16, num_records_bytes=records)

    def _bank_row(self, tile, r, j):
        """Bank row *j* of row *r* of *tile*, widened to f32, one atom per
        column this thread owns."""
        if const_expr(self.epi.padded):
            buf = self._bank_buf(tile, r, j)
            return [
                atom_bf16_to_f32(_buffer_load(buf, self.col_i32[a], ATOM_I32, fx.Int32))
                for a in range_constexpr(self.epi.atoms_per_row)
            ]
        return [
            atom_bf16_to_f32(
                _buffer_load(
                    self.bank_buf,
                    self._bank_row_i32(tile, r, j) + self.col_i32[a],
                    ATOM_I32,
                    fx.Int32,
                )
            )
            for a in range_constexpr(self.epi.atoms_per_row)
        ]

    def _bank_row_raw(self, tile, r, j):
        """``_bank_row`` before the widening: one raw 16 B bf16 atom per
        column this thread owns."""
        if const_expr(self.epi.padded):
            buf = self._bank_buf(tile, r, j)
            return [
                _buffer_load(buf, self.col_i32[a], ATOM_I32, fx.Int32)
                for a in range_constexpr(self.epi.atoms_per_row)
            ]
        return [
            _buffer_load(
                self.bank_buf,
                self._bank_row_i32(tile, r, j) + self.col_i32[a],
                ATOM_I32,
                fx.Int32,
            )
            for a in range_constexpr(self.epi.atoms_per_row)
        ]

    def _stash_off(self, j, a):
        """f32 index of this thread's LDS stash slot for bank row *j*, atom *a*."""
        epi = self.epi
        slot = fx.Int32((j * epi.atoms_per_row + a) * epi.block) + self.tid
        return fx.Int32(epi.stash_base) + slot * fx.Int32(ATOM_I32)

    def _bank_row_stashed(self, tile, r, j, raws=None):
        """Bank row *j* of row *r* from HBM (or *raws*, its ``pipe_rows``
        loads issued a row earlier), widened, with its raw bits parked in this
        thread's stash slot for the mix (``stash_rows``)."""
        if raws is None:
            raws = self._bank_row_raw(tile, r, j)
        for a in range_constexpr(self.epi.atoms_per_row):
            bits = fx.Vector(raws[a]).bitcast(fx.Float32)
            off = self._stash_off(j, a)
            for e in range_constexpr(ATOM_I32):
                self.lds[off + fx.Int32(e)] = bits[e]
        return [atom_bf16_to_f32(x) for x in raws]

    def _dma_row(self, tile, r):
        """Global->LDS copy of row *r*'s nvb bank rows into this thread's stash
        slots (``stash_dma``). A wave's 64 lanes land 16 B apart from one
        wave-uniform LDS base, which is the stash's ``[j][tid]`` layout."""
        epi = self.epi
        rsrc = rocdl.get_buffer_rsrc(self.bank_buf)
        wave_base = (self.tid // fx.Int32(WAVE)) * fx.Int32(WAVE)
        for j in range_constexpr(epi.nvb):
            byte_off = fx.Int32(
                epi.stash_base * 4 + j * epi.block * ATOM_I32 * 4
            ) + wave_base * fx.Int32(ATOM_I32 * 4)
            byte_off = fx.Int32(rocdl.readfirstlane(T.i32, byte_off.ir_value()))
            lds_ptr = fx.to_llvm_ptr(
                fx.add_offset(
                    fx.recast_iter(fx.Uint8, self.lds), fx.make_int_tuple(byte_off)
                )
            )
            voff = (self._bank_row_i32(tile, r, j) + self.col_i32[0]) * fx.Int32(4)
            rocdl.raw_ptr_buffer_load_lds(
                rsrc,
                lds_ptr,
                fx.Int32(ATOM_I32 * 4),
                voff,
                fx.Int32(0),
                fx.Int32(0),
                fx.Int32(0),
            )

    def _stash_row(self, j):
        """Bank row *j* back out of the stash, widened: the mix's read."""
        out = []
        for a in range_constexpr(self.epi.atoms_per_row):
            off = self._stash_off(j, a)
            bits = fx.Vector.from_elements(
                [
                    fx.Float32(self.lds[off + fx.Int32(e)])
                    for e in range_constexpr(ATOM_I32)
                ],
                fx.Float32,
            )
            out.append(bits.bitcast(fx.BFloat16).to(fx.Float32))
        return out

    def _bank_store_row(self, tile, r, j, packed):
        """Write *packed* into bank row *j* of row *r* of *tile*."""
        if const_expr(self.epi.padded):
            buf = self._bank_buf(tile, r, j)
            for a in range_constexpr(self.epi.atoms_per_row):
                _buffer_store(buf, self.col_i32[a], packed[a])
            return
        off = self._bank_row_i32(tile, r, j)
        for a in range_constexpr(self.epi.atoms_per_row):
            _buffer_store(self.bank_buf, off + self.col_i32[a], packed[a])

    def _bank_rows(self, tile, r):
        return [self._bank_row(tile, r, j) for j in range_constexpr(self.epi.nvb)]

    def _row_dot_sq(self, row):
        """``dot(row, cw)`` and ``sum(row^2)`` over this thread's atoms.

        Reassociated for the reason ``one_shot_allreduce_attn_res._row_dot_sq``
        gives, and -- as there -- deliberately not contracted into a packed-FMA
        chain, which is faster and measurably less accurate.
        """
        dot = None
        sq = None
        for a in range_constexpr(len(row)):
            d = fx.Float32(
                (row[a] * self.cw[a]).reduce(ReductionOp.ADD, fastmath="reassoc")
            )
            s = fx.Float32(
                (row[a] * row[a]).reduce(ReductionOp.ADD, fastmath="reassoc")
            )
            dot = d if dot is None else dot + d
            sq = s if sq is None else sq + s
        return dot, sq

    # -- bank-score prefetch (pf_rs / pf_ag) ------------------------------------

    def _pf_window(self, r):
        """Row *r*'s LDS window of score partials, ``[sum][wave]`` over the
        ``2*(nvb+1)`` sums in ``_agg_row``'s order (dots, prefix dot, squares,
        prefix square)."""
        epi = self.epi
        return _LdsWindow(
            self.lds, fx.Int32(epi.pf_base + r * epi.n_score_sums * epi.n_waves)
        )

    def _pf_score(self, tile, r):
        """Bank rows' score sums of row *r*, wave-reduced into its window.

        The same per-thread ``_row_dot_sq`` and the same per-sum wave tree as
        ``_block_reduce_many`` gives them (``_wave_reduce_add_xpose`` folds each
        sum alone; the chunking only orders the emission), so the window holds
        the bits that function would have stored."""
        epi = self.epi
        n_rows = epi.nvb + 1
        dots, sqs = [], []
        for j in range_constexpr(epi.nvb):
            if const_expr(epi.pf_stash and j < epi.stash_rows):
                row = self._bank_row_stashed(tile, r, j)
            else:
                row = self._bank_row(tile, r, j)
            d, s = self._row_dot_sq(row)
            dots.append(d)
            sqs.append(s)
        locals_ = _wave_reduce_add_xpose(dots + sqs, _XPOSE_CHUNK)
        lds = self._pf_window(r)
        wid = self.tid // fx.Int32(WAVE)
        for k in range_constexpr(epi.nvb):
            lds[fx.Int32(k * epi.n_waves) + wid] = locals_[k]
            lds[fx.Int32((n_rows + k) * epi.n_waves) + wid] = locals_[epi.nvb + k]

    def _pf_totals(self, r, d, s):
        """Row *r*'s ``2*(nvb+1)`` block totals: the prefix's two sums join
        the prefetched bank partials in the window, then the cross-wave fold
        of ``_block_reduce_many`` runs over all of them."""
        epi = self.epi
        n_rows = epi.nvb + 1
        lds = self._pf_window(r)
        locals_ = _wave_reduce_add_xpose([d, s], _XPOSE_CHUNK)
        wid = self.tid // fx.Int32(WAVE)
        lds[fx.Int32(epi.nvb * epi.n_waves) + wid] = locals_[0]
        lds[fx.Int32((2 * n_rows - 1) * epi.n_waves) + wid] = locals_[1]
        gpu.barrier()
        return _block_reduce_read(2 * n_rows, tid=self.tid, block=epi.block, lds=lds)

    def _flush_out(self, tile):
        """``late_out``: issue the previous row's deferred out store."""
        if const_expr(self._out_pend is not None):
            idx, out = self._out_pend
            self._out_pend = None
            for a in range_constexpr(self.epi.atoms_per_row):
                self.io.store(self.out_buf, tile, idx[a], out[a])

    def _row_mid_io(self, tile, r, idx, packed):
        """``late_pout``'s prefix_out store and ``pre_ld``'s load of the next
        row's prefix_in, once this row's bank loads are issued and scored."""
        epi = self.epi
        apr = epi.atoms_per_row
        if const_expr(epi.late_pout):
            for a in range_constexpr(apr):
                self.io.store(self.prefix_out_buf, tile, idx[a], packed[a])
        self._flush_out(tile)
        if const_expr(epi.pre_ld and r + 1 < epi.rows_per_tile):
            self._pre = [
                self.io.load(self.prefix_in_buf, tile, (r + 1) * apr + a)
                for a in range_constexpr(apr)
            ]

    def _agg_row(self, tile, r, gathered):
        epi = self.epi
        apr = epi.atoms_per_row
        idx = [r * apr + a for a in range_constexpr(apr)]
        inv_h = 1.0 / epi.hidden
        # Row scored ahead by ``overlap_wait``: only its prefix's two sums are
        # left to reduce, and its mix reads the bank (nothing to hold).
        pf = r < epi.n_pf or r in self._pf_set
        if const_expr(epi.ld_first and not pf):
            self._pipe = {
                j: self._bank_row_raw(tile, r, j)
                for j in range_constexpr(epi.stash_rows)
            }

        # prefix = bf16(prefix_in + bf16(all-reduce)), rounded before scoring.
        if const_expr(epi.early_prefix):
            packed = [self.io.load(self.prefix_out_buf, tile, j) for j in idx]
        else:
            pin = self._pre
            self._pre = None
            if const_expr(pin is None):
                pin = [self.io.load(self.prefix_in_buf, tile, j) for j in idx]
            packed = pack_bf16(
                residual_add([_atom_f16_to_f32(gathered[j]) for j in idx], pin)
            )
            if const_expr(not epi.late_pout):
                for a in range_constexpr(apr):
                    self.io.store(self.prefix_out_buf, tile, idx[a], packed[a])
        if const_expr(epi.write_bank):
            self._bank_store_row(tile, r, epi.nvb, packed)
        pv = [atom_bf16_to_f32(p) for p in packed]

        # The widened bank rows stay live across the block reduction and feed
        # the mix below; this is the live range the whole design is about.
        # ``reread`` is the ablation of exactly that: score each bank row from a
        # load that dies immediately, then read the bank a second time for the
        # mix. It halves the live f32 and doubles the bank's HBM traffic.
        rows = (
            None
            if const_expr(epi.reread or pf or epi.stash_rows)
            else self._bank_rows(tile, r)
        )
        if const_expr(pf):
            self._row_mid_io(tile, r, idx, packed)
            d, s = self._row_dot_sq(pv)
            totals = self._pf_totals(r, d, s)
        else:
            dots, sqs = [], []
            if const_expr(epi.stash_dma):
                # this row's DMA (and everything issued before it) has landed
                rocdl.s_waitcnt(vmcnt=0)
            for j in range_constexpr(epi.nvb):
                # Emitted inside the loop when re-reading, so each row's load is
                # adjacent to its only two uses instead of spanning all nvb rows.
                piped = (
                    self._pipe.pop(j, None)
                    if const_expr(epi.pipe_rows or epi.ld_first)
                    else None
                )
                if const_expr(epi.stash_dma):
                    row = self._stash_row(j)
                elif const_expr(rows is None and j < epi.stash_rows):
                    row = self._bank_row_stashed(tile, r, j, piped)
                elif const_expr(piped is not None):
                    row = [atom_bf16_to_f32(x) for x in piped]
                else:
                    row = self._bank_row(tile, r, j) if rows is None else rows[j]
                d, s = self._row_dot_sq(row)
                dots.append(d)
                sqs.append(s)
            if const_expr(
                epi.pipe_rows and rows is None and epi.n_pf <= r + 1 < epi.rows_per_tile
            ):
                # row r's bank rows are scored: start row r+1's first loads
                self._pipe = {
                    j: self._bank_row_raw(tile, r + 1, j)
                    for j in range_constexpr(epi.pipe_rows)
                }
            self._row_mid_io(tile, r, idx, packed)
            d, s = self._row_dot_sq(pv)
            dots.append(d)
            sqs.append(s)

            lds = None
            if const_expr(epi.n_waves > 1):
                lds = _LdsWindow(self.lds, fx.Int32(0))
            if const_expr(epi.xpose_chunk == _XPOSE_CHUNK or lds is None):
                totals = _block_reduce_many(
                    dots + sqs, tid=self.tid, block=epi.block, lds=lds
                )
            else:
                # _block_reduce_many with another emission chunk
                vals = dots + sqs
                locals_ = _wave_reduce_add_xpose(vals, epi.xpose_chunk)
                wid = self.tid // fx.Int32(WAVE)
                for row in range_constexpr(len(vals)):
                    lds[fx.Int32(row * epi.n_waves) + wid] = locals_[row]
                gpu.barrier()
                totals = _block_reduce_read(
                    len(vals), tid=self.tid, block=epi.block, lds=lds
                )
        n_rows = epi.nvb + 1
        with fx.fastmath("afn"):
            scores = [
                totals[k] * fmath.rsqrt(totals[n_rows + k] * inv_h + self.score_eps)
                for k in range_constexpr(n_rows)
            ]

        m = scores[0]
        for k in range_constexpr(1, n_rows):
            m = (scores[k] > m).select(scores[k], m)
        weights = [fmath.exp(s - m) for s in scores]
        denom = None
        for k in range_constexpr(epi.nvb):
            denom = weights[k] if denom is None else denom + weights[k]
        inv = fx.Float32(1.0) / (denom + weights[epi.nvb])

        # Under ``reread`` the bank comes back from HBM here, one row at a time,
        # so only the running accumulator and one row are live.
        accs = [None] * apr
        for k in range_constexpr(epi.nvb):
            if const_expr(
                rows is None and (not pf or epi.pf_stash) and k < epi.stash_rows
            ):
                row = self._stash_row(k)
            else:
                row = self._bank_row(tile, r, k) if rows is None else rows[k]
            wk = weights[k] * inv
            for a in range_constexpr(apr):
                with fx.fastmath("contract"):
                    term = row[a] * wk
                    accs[a] = term if accs[a] is None else accs[a] + term
        mix = []
        for a in range_constexpr(apr):
            with fx.fastmath("contract"):
                pterm = pv[a] * (weights[epi.nvb] * inv)
                mix.append(pterm if accs[a] is None else pterm + accs[a])
        if const_expr(epi.stash_dma and r + 1 < epi.rows_per_tile):
            # the mix's stash reads must be back before the DMA overwrites
            rocdl.s_waitcnt(lgkmcnt=0)
            self._dma_row(tile, r + 1)

        if const_expr(epi.out_norm):
            local = None
            for a in range_constexpr(apr):
                s = fx.Float32(
                    (mix[a] * mix[a]).reduce(ReductionOp.ADD, fastmath="reassoc")
                )
                local = s if local is None else local + s
            lds2 = None
            if const_expr(epi.n_waves > 1):
                lds2 = _LdsWindow(self.lds, fx.Int32(epi.n_score_sums * epi.n_waves))
            total = block_reduce_add([local], tid=self.tid, block=epi.block, lds=lds2)[
                0
            ]
            scale = fx.Float32(1.0) / fmath.sqrt(total * inv_h + self.eps)
            out = scale_by_weight(mix, scale, self.ow_atoms)
        else:
            out = pack_bf16(mix)
        if const_expr(epi.late_out):
            self._out_pend = (idx, out)
        else:
            for a in range_constexpr(apr):
                self.io.store(self.out_buf, tile, idx[a], out[a])

        if const_expr(epi.n_waves > 1 and not epi.out_norm):
            # With the output norm on, its own reduction's barrier is what
            # separates this row's reads of the score partials from the next
            # row's writes of them. Without it there is nothing in between.
            gpu.barrier()


def _block_reduce_read(n_rows, *, tid, block: int, lds):
    """The read half of ``_block_reduce_many``: its transposed cross-wave fold
    over ``n_rows`` sums whose per-wave partials are already in *lds*
    (``[row][wave]``) and joined by a barrier. A copy rather than a split of
    that function, so the one-shot build's code does not move."""
    n_waves = block // WAVE
    seg_width = _seg_width(n_waves)
    lane = tid % fx.Int32(WAVE)
    seg = lane // fx.Int32(seg_width)
    w = lane % fx.Int32(seg_width)
    rows_per_pass = WAVE // seg_width
    n_steps = int(math.log2(seg_width))
    n_pass = (n_rows + rows_per_pass - 1) // rows_per_pass

    def _pass_value(p):
        row = fx.Int32(p * rows_per_pass) + seg
        live = (w < fx.Int32(n_waves)).select(row < fx.Int32(n_rows), w < fx.Int32(0))
        idx = live.select(row * fx.Int32(n_waves) + w, fx.Int32(0))
        return live.select(fx.Float32(lds[idx]), fx.Float32(0.0))

    accs = [_pass_value(p) for p in range_constexpr(n_pass)]
    for sh in range_constexpr(n_steps):
        d = seg_width // (2 << sh)
        moved = [a.shuffle_xor(d, WAVE) for a in accs]
        accs = [a + m for a, m in zip(accs, moved)]
    totals = []
    for p in range_constexpr(n_pass):
        for k in range_constexpr(rows_per_pass):
            if const_expr(p * rows_per_pass + k < n_rows):
                totals.append(fx.Float32(rocdl.readlane(T.f32, accs[p], k * seg_width)))
    return totals


__all__ = ["MeshAttnResEpilogue"]
