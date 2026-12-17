# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The parts of a fused all-reduce epilogue that every schedule shares.

The one-shot, mesh and ring kernels all end a tile holding reduced values in
registers. Anything that can be computed from those before they are stored is
free bandwidth: a fused residual-add + RMSNorm turns six HBM passes (all-reduce
writes, norm reads it back) into four, and removes a launch.

Two layers, and the split matters because RMSNorm is not the last fusion this
will carry:

* **Fusion-agnostic** -- ``FUSIONS`` and the factory-argument checks, the
  row-to-workgroup geometry (:func:`row_block`, :func:`row_block_options`,
  :func:`quick_reduce_row_block`), :class:`RowIO` (raw bf16 atoms of an HBM
  row, padded or not), the per-wave LDS partials and :func:`block_reduce_add`.
  Any row-local epilogue needs exactly these.
* **RMSNorm** -- :func:`residual_add`, :func:`rms_rstd`,
  :func:`scale_by_weight`, kept as three steps rather than one call so a caller
  can issue the ``residual_out`` store *before* the reduction's barrier instead
  of behind it.
* **RMSNorm across workgroups** -- the ``xchg_*`` helpers: the HBM slots (one
  fp32 partial per writer) that join a split row's sum of squares over K
  workgroups in the one-shot. The wait loop is a ``@flyc.jit`` helper in
  ``one_shot_allreduce_rmsnorm``, because only rewritten code can branch at
  runtime.

The epilogue objects that put these together live next to their schedules:
``one_shot_allreduce_rmsnorm`` and ``quick_allreduce_rmsnorm``.

Why a whole workgroup per row: RMSNorm reduces over the row, so a row split
across two workgroups needs a cross-workgroup join -- which none of the
schedules has by default, and which a persistent collective kernel cannot
cheaply acquire. Sizing the block to the row instead makes the reduction local,
and for the ring it does something stronger: with one 16 B atom per row, every
chunk the ring receives is a whole number of rows, so the epilogue runs inside
the op that receives it rather than waiting for the tile to be reassembled. The
one-shot's ``split`` build is the exception: at decode sizes one workgroup per
row leaves the machine idle, so it splits the row and pays for one exchange.
"""

import math

import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T

from ...allreduce_policy import (
    BLOCK_ALIGN,
    MAX_BLOCK,
)
from .transport import (
    ATOMS,
    WAVE,
    _buffer_load,
    _buffer_ptr,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
    make_hbm_operand,
)

#: Epilogues a kernel factory may be asked to build. ``"none"`` is the plain
#: all-reduce, and is not a special case anywhere except in the factories'
#: argument validation.
FUSIONS = ("none", "rmsnorm")

#: bf16 values in one 16 B atom, per thread.
ATOM_ELEMS = 8


# -- fusion-agnostic: geometry ------------------------------------------------


def row_block(
    hidden: int,
    *,
    per_thread: int,
    align: int = WAVE,
    max_block: int = MAX_BLOCK,
) -> int:
    """Threads per block when one workgroup must cover one token row.

    *per_thread* is the elements a thread owns of that row (``ATOM_ELEMS *
    atoms_per_row``); *align* is the width the block has to be a multiple of --
    ``WAVE`` where the only constraint is that the shuffles see whole waves, and
    ``BLOCK_ALIGN`` for the quantized schedules, where a rank-tile also has to
    land on the 64 B fabric sector grid.

    Raises ``ValueError`` naming the constraint that failed, because these
    messages reach a user through a host-side hidden gate.
    """
    hidden = int(hidden)
    if hidden <= 0 or hidden % per_thread:
        raise ValueError(
            f"fused hidden must be a positive multiple of {per_thread}, got {hidden}"
        )
    block = hidden // per_thread
    if block % align:
        raise ValueError(
            f"fused hidden={hidden} gives BLOCK={block} threads, not a multiple "
            f"of {align}; needs hidden % {align * per_thread} == 0"
        )
    if block > max_block:
        raise ValueError(
            f"fused hidden={hidden} needs BLOCK={block} threads, over the "
            f"{max_block} limit; widen per-thread coverage or split the row"
        )
    return block


def row_block_supported(hidden: int, **kwargs) -> bool:
    """Whether :func:`row_block` has an answer for *hidden*. For host gates."""
    try:
        row_block(hidden, **kwargs)
    except ValueError:
        return False
    return True


def row_block_options(
    hidden: int,
    *,
    atoms_choices,
    align: int = WAVE,
    max_block: int = MAX_BLOCK,
) -> tuple[tuple[int, int], ...]:
    """Every ``(block, atoms_per_row)`` a fused build can use for hidden dim.

    Widest block first, which is ascending ``atoms_per_row``: the fewer atoms a
    thread owns of the row, the more threads the row spreads over. ``[0]`` is
    therefore the pick every caller made before this enumerated.

    Empty when hidden dim admits no build at all.
    """
    opts = []
    for atoms_per_row in sorted({int(a) for a in atoms_choices}):
        try:
            block = row_block(
                hidden,
                per_thread=ATOM_ELEMS * atoms_per_row,
                align=align,
                max_block=max_block,
            )
        except ValueError:
            continue
        opts.append((block, atoms_per_row))
    return tuple(opts)


# -- fusion-agnostic: geometry with padding -----------------------------------
def padded_row_block_options(
    hidden: int,
    *,
    atoms_choices,
    align: int = WAVE,
    max_block: int = MAX_BLOCK,
) -> tuple[tuple[int, int, int], ...]:
    """Every ``(block, atoms_per_row, h_pad)`` a padded fused build can use.

    Ordered by **ascending h_pad** -- least padding, hence least wire volume,
    first. Ties break on the widest block, which keeps ``[0]``.

    *hidden* must be a whole number of 16 B atoms (``ATOM_ELEMS`` bf16). That is
    what puts the pad boundary on an atom granule, which in turn makes the
    kernel's lane mask a compare against a trace-time constant rather than a
    byte-level predicate. Returns empty otherwise.
    """
    hidden = int(hidden)
    if hidden <= 0 or hidden % ATOM_ELEMS:
        return ()
    opts = []
    for atoms_per_row in sorted({int(a) for a in atoms_choices}):
        per_thread = ATOM_ELEMS * atoms_per_row
        granule = align * per_thread
        for h_pad in range(
            -(-hidden // granule) * granule, max_block * per_thread + 1, granule
        ):
            opts.append((h_pad // per_thread, atoms_per_row, h_pad))
    return tuple(sorted(opts, key=lambda bah: (bah[2], -bah[0])))


def padded_row_block(
    hidden: int,
    *,
    atoms_choices,
    align: int = WAVE,
    max_block: int = MAX_BLOCK,
) -> tuple[int, int, int]:
    """``(block, atoms_per_row, h_pad)`` for a padded build, least padding first.

    Raises ``ValueError`` naming the constraint that failed; these messages
    reach a user through a host-side hidden gate.
    """
    opts = padded_row_block_options(
        hidden, atoms_choices=atoms_choices, align=align, max_block=max_block
    )
    if opts:
        return opts[0]
    hidden = int(hidden)
    if hidden <= 0 or hidden % ATOM_ELEMS:
        raise ValueError(
            f"fused hidden must be a positive multiple of {ATOM_ELEMS} (one 16 B "
            f"atom) even with padding, got {hidden}"
        )
    widest = max(int(a) for a in atoms_choices)
    raise ValueError(
        f"no padded fused build for hidden={hidden}: the widest per-thread "
        f"coverage available here is {widest} atoms, which tops out at "
        f"{max_block * ATOM_ELEMS * widest} elements per row"
    )


#: i32 words in one 16 B atom (``ATOM_ELEMS`` bf16 = 8 halves = 4 i32).
ATOM_I32 = ATOM_ELEMS // 2


def make_rowbuf_atom_row(
    *,
    atoms_per_row: int,
    rows_per_tile: int,
    row_stride_i32: int,
    block: int,
    hidden: int,
    hbm_i32_ptr,
    hbm_row_layout,
    atom_i32: int = ATOM_I32,
    nbytes=None,
):
    """Build a padded build's per-row buffer-tensor view, shared by all schedules.

    Returns ``_rowbuf_atom_row(ptr_i64, tile, atom)`` -- a one-atom-wide row view
    (``hbm_row_layout``) over a buffer descriptor whose base is the start of
    *atom*'s column of *tile*'s row and whose ``num_records`` is the remaining
    live bytes of that row. Pad columns (element index >= hidden) exceed
    ``num_records`` for the descriptor, so a plain ``buffer_load_dwordx4`` returns
    0 and a plain ``buffer_store_dwordx4`` is dropped by the hardware -- no
    exec-mask split, no per-lane predicate arithmetic.

    A fused tile is ``rows_per_tile`` token rows laid end to end, so the atom
    index splits into a row ``r`` and an atom-within-row ``a`` via ``divmod``.
    The row base strides by the *true* width (``row_stride_i32``); the column
    inside it by the *padded* one -- which is the whole of the padding: the
    tensor's rows stay where they are, only the workgroup gets wider. One-shot
    passes ``atoms_per_row == atoms`` and ``rows_per_tile == 1``, so ``r == 0``
    and ``a == atom`` -- the same single-row geometry it had before.

    ``ptr_i64`` is the raw ``Int64`` base of the ``(M, hidden)`` operand;
    ``atom`` is a trace-time constant, so its column offset and the live-byte
    count fold at trace time and the descriptor base is one scalar add.

    *nbytes* is the runtime payload size, and bounds the **rows**. The column
    bound above says nothing about whether the row exists: a multi-row tile
    (mesh, ring) whose last tile is partial has rows past ``M``, and without
    this their descriptors point past the end of the tensor with a full row of
    live records -- loads read whatever follows it, and stores write it, which
    corrupts neighbouring allocations or faults. A dead row gets
    ``num_records = 0``, so its loads return 0 and its stores are dropped, the
    same thing the unpadded whole-payload descriptor does. ``None`` skips the
    check, for a schedule whose tiles never outrun ``M`` (the one-shot's tile is
    a single row).
    """

    def _rowbuf_atom_row(ptr_i64, tile, atom):
        r, a = divmod(atom, atoms_per_row)
        # Trace-time: column byte offset of this atom within one row, and the
        # bytes still live in the descriptor (clamped to 0 for a fully-OOB atom,
        # which least-padding selection never produces but which stays safe).
        atom_col_bytes = a * block * atom_i32 * 4
        live_bytes = max(0, hidden * 2 - atom_col_bytes)
        # Runtime: byte address of this atom's first element in this row. The row
        # index is computed in i32 (small), then widened to i64 for the byte
        # multiply so ``row * row_bytes`` cannot overflow at large M.
        row = tile * fx.Int32(rows_per_tile) + fx.Int32(r)
        row_start = fx.Int64(row) * fx.Int64(row_stride_i32 * 4)
        row_byte_off = row_start + fx.Int64(atom_col_bytes)
        records = fx.Int64(live_bytes)
        if const_expr(nbytes is not None):
            # ``select``, not ``if``: this module is outside the kernel body, so
            # the AST rewriter never sees a Python branch here.
            records = (row_start < nbytes).select(records, fx.Int64(0))
        buf_ptr = rocdl.make_buffer_ptr(
            fx.inttoptr(hbm_i32_ptr, ptr_i64 + row_byte_off),
            num_records_bytes=records,
        )
        return fx.make_view(buf_ptr, hbm_row_layout)

    return _rowbuf_atom_row


class RowIO:
    """Raw 16 B bf16 atoms of ``(M, hidden)`` HBM operands, through a tiled copy.

    Built inside a kernel body by :func:`make_row_io`. ``operand(ptr)`` turns a
    raw ``Int64`` base pointer into the handle ``load``/``store`` address; a
    padded build bounds every row by its own descriptor (see
    :func:`make_rowbuf_atom_row`), an unpadded one slices a whole-tensor buffer
    tensor bounded by the live payload.
    """

    def __init__(
        self, *, operand, atom_row, copy, copy_atom, atoms_per_tile, gain=None
    ):
        self.operand = operand
        self._atom_row = atom_row
        self._copy = copy
        self._copy_atom = copy_atom
        self._atoms_per_tile = atoms_per_tile
        self._gain = gain

    def load_gain(self, buf, ptr_i64, atom):
        """This thread's 16 B of *atom* of the gain row (``hidden`` wide, the
        same for every token). *buf* is ``operand(ptr, records=hidden * 2)``;
        a row-group build reads the raw pointer instead, since its row groups
        all take the same columns."""
        if self._gain is None:
            return self.load(buf, fx.Int32(0), atom)
        return self._gain(ptr_i64, atom)

    def load(self, buf, tile, atom):
        """This thread's 16 B of *atom* of *tile* of *buf*, as raw i32x4."""
        src = self._copy.partition_S(self._atom_row(buf, tile, atom))
        frag = fx.make_fragment_like(src)
        fx.copy(self._copy_atom, src, frag)
        return fx.Vector(frag.load())

    def store(self, buf, tile, atom, value):
        dst = self._copy.partition_D(self._atom_row(buf, tile, atom))
        frag = fx.make_fragment_like(dst)
        frag.store(value)
        fx.copy(self._copy_atom, frag, dst)

    def load_tile(self, buf, tile):
        """Every atom of *tile* of *buf*."""
        return [
            self.load(buf, tile, atom) for atom in range_constexpr(self._atoms_per_tile)
        ]

    def store_tile(self, buf, tile, values):
        for atom in range_constexpr(self._atoms_per_tile):
            self.store(buf, tile, atom, values[atom])


def make_row_io(
    *,
    tid,
    nbytes,
    num_tiles,
    block: int,
    atoms_per_row: int,
    rows_per_tile: int,
    row_stride_i32: int,
    padded: bool,
    hidden: int | None,
    bound_rows: bool,
    row_threads: int | None = None,
):
    """The :class:`RowIO` of one kernel, built in its body.

    A tile is ``rows_per_tile`` rows of ``atoms_per_row`` atoms, rows
    ``row_stride_i32`` apart in HBM. *bound_rows* says whether a padded build's
    tiles can outrun ``M`` (see ``nbytes`` in :func:`make_rowbuf_atom_row`).

    *row_threads* (``T``, a divisor of *block*; default *block*) is how many
    consecutive threads hold a row. Below *block* the tile has ``block / T``
    row groups: atom ``a`` of thread ``i = g T + l`` is row
    ``(a // atoms_per_row) * (block / T) + g``, i32 columns
    ``((a % atoms_per_row) * T + l) * 4 ..+4`` (the lane-split mesh).
    """
    groups = 1 if row_threads is None else block // int(row_threads)
    if groups > 1:
        return _make_grouped_row_io(
            tid=tid,
            nbytes=nbytes,
            num_tiles=num_tiles,
            block=block,
            atoms_per_row=atoms_per_row,
            rows_per_tile=rows_per_tile,
            row_stride_i32=row_stride_i32,
            padded=padded,
            row_threads=int(row_threads),
        )
    atoms_per_tile = rows_per_tile * atoms_per_row
    hbm_i32_ptr = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=16
    )
    hbm_layout = None
    if const_expr(not padded):
        hbm_layout = fx.make_layout(
            (num_tiles, atoms_per_tile, block * ATOM_I32),
            (rows_per_tile * row_stride_i32, block * ATOM_I32, 1),
        )
    hbm_row_layout = fx.make_layout((1, block * ATOM_I32), (block * ATOM_I32, 1))
    copy_atom = fx.make_copy_atom(rocdl.BufferCopy128b(), fx.Int32)
    copy = fx.make_tiled_copy_tv(
        copy_atom,
        fx.make_layout((1, block), (1, 1)),
        fx.make_layout((1, ATOM_I32), (1, 1)),
    ).get_slice(tid)

    if const_expr(padded):
        atom_row = make_rowbuf_atom_row(
            atoms_per_row=atoms_per_row,
            rows_per_tile=rows_per_tile,
            row_stride_i32=row_stride_i32,
            block=block,
            hidden=hidden,
            hbm_i32_ptr=hbm_i32_ptr,
            hbm_row_layout=hbm_row_layout,
            nbytes=nbytes if bound_rows else None,
        )
    else:

        def atom_row(buf, tile, atom):
            return fx.make_view(
                fx.get_iter(fx.slice(buf, (tile, atom, None))), hbm_row_layout
            )

    return RowIO(
        operand=make_hbm_operand(
            padded=padded,
            nbytes=nbytes,
            hbm_i32_ptr=hbm_i32_ptr,
            hbm_layout=hbm_layout,
        ),
        atom_row=atom_row,
        copy=copy,
        copy_atom=copy_atom,
        atoms_per_tile=atoms_per_tile,
    )


def _make_grouped_row_io(
    *,
    tid,
    nbytes,
    num_tiles,
    block: int,
    atoms_per_row: int,
    rows_per_tile: int,
    row_stride_i32: int,
    padded: bool,
    row_threads: int,
):
    """``make_row_io`` with ``block / row_threads`` row groups (see there)."""
    if padded:
        raise ValueError("a row-group build does not pad hidden")
    groups = block // row_threads
    atom_rows = rows_per_tile // groups
    atoms_per_tile = atom_rows * atoms_per_row
    hbm_i32_ptr = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=16
    )
    # (tile, atom row, atom in row, row group, i32 of the group's T lanes).
    hbm_layout = fx.make_layout(
        (num_tiles, atom_rows, atoms_per_row, groups, row_threads * ATOM_I32),
        (
            rows_per_tile * row_stride_i32,
            groups * row_stride_i32,
            row_threads * ATOM_I32,
            row_stride_i32,
            1,
        ),
    )
    group_layout = fx.make_layout(
        (groups, row_threads * ATOM_I32), (row_stride_i32, 1)
    )
    thread_layout = fx.make_layout((groups, row_threads), (row_threads, 1))
    copy_atom = fx.make_copy_atom(rocdl.BufferCopy128b(), fx.Int32)
    copy = fx.make_tiled_copy_tv(
        copy_atom, thread_layout, fx.make_layout((1, ATOM_I32), (1, 1))
    ).get_slice(tid)

    def atom_row(buf, tile, atom):
        r, a = divmod(atom, atoms_per_row)
        return fx.make_view(
            fx.get_iter(
                fx.slice(buf, (tile, fx.Int32(r), fx.Int32(a), None, None))
            ),
            group_layout,
        )

    # The gain's i32 columns of this thread: (atom in row, lane in group, word).
    _g, lane = fx.idx2crd(tid, thread_layout).unpack()
    gain_layout = fx.make_layout(
        (atoms_per_row, row_threads, ATOM_I32), (row_threads * ATOM_I32, ATOM_I32, 1)
    )

    def gain(ptr_i64, atom):
        off = fx.get_scalar(fx.crd2idx((fx.Int32(atom), lane, fx.Int32(0)), gain_layout))
        rsrc = _buffer_ptr(
            ptr_i64, T.i32, 16, fx.Int64(atoms_per_row * row_threads * 16)
        )
        return _buffer_load(rsrc, off, ATOM_I32, fx.Int32)

    return RowIO(
        operand=make_hbm_operand(
            padded=False,
            nbytes=nbytes,
            hbm_i32_ptr=hbm_i32_ptr,
            hbm_layout=hbm_layout,
        ),
        atom_row=atom_row,
        copy=copy,
        copy_atom=copy_atom,
        atoms_per_tile=atoms_per_tile,
        gain=gain,
    )


# -- fusion-agnostic: factory arguments ----------------------------------------


def check_fusion_args(
    fusion: str, hidden: int | None, h_pad: int | None, *, mxfp4: bool = False
) -> None:
    """Reject a ``fusion``/``hidden``/``h_pad``/``mxfp4`` combination no factory
    builds."""
    if fusion not in FUSIONS:
        raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
    if fusion != "none" and hidden is None:
        raise ValueError(f"fusion={fusion!r} requires hidden")
    if fusion == "none" and hidden is not None:
        raise ValueError("hidden is only meaningful for a fused build")
    if fusion == "none" and h_pad is not None:
        raise ValueError("h_pad is only meaningful for a fused build")
    if mxfp4 and fusion != "rmsnorm":
        raise ValueError("mxfp4 needs fusion='rmsnorm'")
    if mxfp4 and h_pad is not None and h_pad != hidden:
        raise ValueError("mxfp4 does not support a padded build")


def resolve_h_pad(hidden: int, h_pad: int | None) -> int:
    """The width a fused *workgroup* covers; ``hidden`` stays the *tensor*'s.

    The block, the tile and the wire follow ``h_pad``; the HBM row stride and
    the RMS denominator follow ``hidden``.
    """
    h_pad = hidden if h_pad is None else int(h_pad)
    if h_pad < hidden:
        raise ValueError(f"h_pad={h_pad} is narrower than hidden={hidden}")
    if h_pad != hidden and hidden % ATOM_ELEMS:
        raise ValueError(
            f"a padded fused build needs hidden to be a whole number of "
            f"{ATOM_ELEMS}-element atoms so the pad boundary lands on an "
            f"atom granule, got hidden={hidden}"
        )
    return h_pad


def quick_reduce_atoms_choices(
    world_size: int, *, wide_rows: bool = False
) -> tuple[int, ...]:
    """``atoms_per_row`` values a quick-reduce row may span.

    A rank owns ``rank_atoms = ATOMS // world_size`` consecutive atoms of a
    tile. The ring normalizes one reduce-scatter chunk at a time, so a row must
    fit inside one: ``atoms_per_row`` has to divide ``rank_atoms``.

    ``wide_rows`` is the mesh's wider set: the mesh normalizes only once the
    all-gather has handed it the whole tile, so a row may span any divisor of
    ``ATOMS``, chunks of several ranks included.
    """
    world_size = int(world_size)
    if world_size <= 0 or ATOMS % world_size:
        raise ValueError(f"ATOMS={ATOMS} is not divisible by world_size={world_size}")
    span = ATOMS if wide_rows else ATOMS // world_size
    return tuple(a for a in range(1, span + 1) if span % a == 0)


def quick_reduce_row_block_options(
    hidden: int, world_size: int, *, wide_rows: bool = False
) -> tuple[tuple[int, int], ...]:
    """Every ``(block, atoms_per_row)`` a fused mesh or ring build can use;
    ``wide_rows`` as in :func:`quick_reduce_atoms_choices`."""
    return row_block_options(
        hidden,
        atoms_choices=quick_reduce_atoms_choices(world_size, wide_rows=wide_rows),
        align=BLOCK_ALIGN,
    )


def quick_reduce_padded_row_block_options(
    hidden: int, world_size: int, *, wide_rows: bool = False
) -> tuple[tuple[int, int, int], ...]:
    """Every ``(block, atoms_per_row, h_pad)`` a padded mesh or ring build can use."""
    return padded_row_block_options(
        hidden,
        atoms_choices=quick_reduce_atoms_choices(world_size, wide_rows=wide_rows),
        align=BLOCK_ALIGN,
    )


def quick_reduce_row_block(
    hidden: int, world_size: int, *, wide_rows: bool = False
) -> tuple[int, int]:
    """``(block, atoms_per_row)`` for a fused mesh or ring build.

    The narrowest row -- the fewest atoms per row, hence the widest block --
    that both :func:`row_block` accepts and the row-span rule allows.

    At ``atoms_per_row == 1`` one atom is one row and this succeeds for every
    multiple of 1024 up to 8192. Wider rows need ``atoms_per_row > 1``, which
    a reduce-scatter chunk cannot carry at TP8, so hidden=16384 is TP2/TP4 only
    -- unless ``wide_rows`` (mesh only) lifts the chunk bound.
    """
    opts = quick_reduce_row_block_options(hidden, world_size, wide_rows=wide_rows)
    if opts:
        return opts[0]
    span = max(quick_reduce_atoms_choices(world_size, wide_rows=wide_rows))
    why = (
        "a tile's atoms"
        if wide_rows
        else "atoms wide (it has to fit inside one reduce-scatter chunk)"
    )
    narrowest = None
    try:
        row_block(hidden, per_thread=ATOM_ELEMS, align=BLOCK_ALIGN)
    except ValueError as exc:
        narrowest = exc
    raise ValueError(
        f"no fused build for hidden={hidden} at world_size={world_size}: a row "
        f"must be 1..{span} {why} and the resulting block a multiple of "
        f"{BLOCK_ALIGN} at most {MAX_BLOCK} threads -- {narrowest}"
    ) from narrowest


def quick_reduce_row_block_at(
    hidden: int,
    world_size: int,
    block: int | None = None,
    *,
    wide_rows: bool = False,
) -> tuple[int, int]:
    """``(block, atoms_per_row)`` for a fused mesh or ring build, block optional.

    ``None`` keeps :func:`quick_reduce_row_block`'s widest pick, which is what
    every caller got before the block was tunable.
    """
    if block is None:
        return quick_reduce_row_block(hidden, world_size, wide_rows=wide_rows)
    block = int(block)
    opts = quick_reduce_row_block_options(hidden, world_size, wide_rows=wide_rows)
    for b, a in opts:
        if b == block:
            return b, a
    legal = ", ".join(str(b) for b, _ in opts) if opts else "none"
    raise ValueError(
        f"no fused build for hidden={hidden} at world_size={world_size} with "
        f"block={block}: one workgroup covers one token row, so the legal "
        f"blocks at this width are {legal}"
    )


def quick_reduce_row_block_for(
    hidden: int,
    world_size: int,
    *,
    block: int | None = None,
    atoms_per_row: int | None = None,
    wide_rows: bool = False,
) -> tuple[int, int]:
    """``(block, atoms_per_row)``, pinned by either knob or the widest default."""
    if block is not None and atoms_per_row is not None:
        raise ValueError("pin block or atoms_per_row, not both")
    if atoms_per_row is None:
        return quick_reduce_row_block_at(hidden, world_size, block, wide_rows=wide_rows)
    opts = quick_reduce_row_block_options(hidden, world_size, wide_rows=wide_rows)
    if not opts:
        # Raises, naming why.
        return quick_reduce_row_block(hidden, world_size, wide_rows=wide_rows)
    want = int(atoms_per_row)
    pick = min(opts, key=lambda ba: (abs(ba[1] - want), ba[1]))
    return pick


def quick_reduce_hidden_supported(
    hidden: int, world_size: int, *, wide_rows: bool = False
) -> bool:
    """Whether a fused mesh/ring build exists for this width. For host gates."""
    try:
        quick_reduce_row_block(hidden, world_size, wide_rows=wide_rows)
    except ValueError:
        return False
    return True


# -- fusion-agnostic: block-wide reduction ------------------------------------


def make_wave_partials(n_floats: int):
    """LDS staging for a block-wide reduction: one f32 per wave per row.

    A factory rather than a struct because the count is
    ``rows * (block // WAVE)`` and both terms are build parameters. Allocate it
    **once** per kernel -- ``SharedAllocator`` is static, so calling this from
    inside a trace-time loop would emit one LDS symbol per iteration.
    """

    @fx.struct
    class WavePartials:
        wave: fx.Array[fx.Float32, max(1, n_floats), 16]

    return WavePartials


def wave_reduce_add(values):
    """Wave-wide sums of *values*, one per row, in every lane of the wave.

    A full-wave ``shuffle_xor`` butterfly: a fixed reduction tree, so every
    lane -- and every wave that reduces the same values -- gets identical bits.
    """
    sums = []
    for v in values:
        acc = v
        for sh in range_constexpr(int(math.log2(WAVE))):
            acc = acc + acc.shuffle_xor(WAVE // (2 << sh), WAVE)
        sums.append(acc)
    return sums


def block_reduce_add(values, *, tid, block: int, lds=None, group_threads=None):
    """Block-wide sums of *values*, one per row, broadcast to every thread.

    Two levels: a full-wave ``shuffle_xor`` butterfly, then the cross-wave
    combine through LDS. What lands in LDS is a per-wave partial -- every thread
    reads all the partials back and finishes the sum itself. That redundancy is
    deliberate: it removes the broadcast, so the whole thing costs one barrier
    no matter how many rows are reduced, which is why this takes a *list*
    rather than being called once per row.

    *lds* may be ``None`` when the block is a single wave, where the butterfly
    already finished and LDS would only add a barrier. Each row gets its own
    slot, so rows within one call never alias; reusing the same *lds* for a
    later call is safe only with an intervening barrier, which every caller here
    has between tiles.

    The partial is stored by **every lane of the wave**, not by a leader. After
    a full butterfly all 64 lanes hold the same sum, so they all write the same
    value to the same address and the hardware's choice of winner does not
    matter. That is deliberate: this module is not inside a ``@flyc.kernel``
    body, so the AST rewriter never sees it and a Python ``if`` on a traced
    predicate would be evaluated as a host-side bool. Predication has to be
    expressed as ``select`` or avoided, and here it is cheaper to avoid it.
    """
    n_waves = block // WAVE
    locals_ = wave_reduce_add(values)

    if const_expr(n_waves == 1):
        return locals_

    wid = tid // fx.Int32(WAVE)
    for row in range_constexpr(len(locals_)):
        lds[fx.Int32(row * n_waves) + wid] = locals_[row]
    gpu.barrier()

    # *group_threads* (a multiple of the wave) splits the block into thread
    # groups that each reduce their own rows: the lane-split mesh holds a row
    # on ``group_threads`` consecutive threads. A thread sums only its group's
    # waves, in wave order.
    group = block if group_threads is None else int(group_threads)
    waves_per_group = group // WAVE
    first = None
    if const_expr(group != block):
        first = (tid // fx.Int32(group)) * fx.Int32(waves_per_group)
    totals = []
    for row in range_constexpr(len(locals_)):
        total = None
        for w in range_constexpr(waves_per_group):
            slot = fx.Int32(row * n_waves + w)
            if const_expr(first is not None):
                slot = slot + first
            v = fx.Float32(lds[slot])
            total = v if total is None else total + v
        totals.append(total)
    return totals


# -- RMSNorm ------------------------------------------------------------------


#: Elements one MXFP4 e8m0 scale covers.
MXFP4_GROUP = 32


def mxfp4_scale_shape(rows: int, hidden: int) -> tuple[int, int]:
    """Shuffled e8m0 scale buffer of ``per_1x32_f4_quant_hip(shuffle=True)``."""
    return (int(rows) + 255) // 256 * 256, (int(hidden) // MXFP4_GROUP + 7) // 8 * 8


def residual_add(ar_f32, res_atoms):
    """``float(bf16(all_reduce)) + float(residual)``, per atom, in fp32.

    The round-trip through bf16 is deliberate and load-bearing: it is exactly
    what the *plain* path of each schedule stores, so a fused result stays
    bit-identical to "plain all-reduce into bf16, then fused_add_rmsnorm" on the
    residual output. Keeping the extra fp32 mantissa bits instead would be more
    accurate and would diverge from the kernel this replaces, compounding one
    ULP per layer.

    *ar_f32* is the reduced value as fp32 vectors -- an fp32 accumulator on the
    one-shot, a widened fp16 one on the quantized schedules. *res_atoms* are raw
    16 B bf16 atoms as loaded from HBM.
    """
    out = []
    for atom in range_constexpr(len(ar_f32)):
        x = ar_f32[atom].to(fx.BFloat16).to(fx.Float32)
        out.append(x + atom_bf16_to_f32(res_atoms[atom]))
    return out


def pack_bf16(values):
    """fp32 vectors back to raw 16 B bf16 atoms, one rounding."""
    return [atom_f32_to_bf16(v) for v in values]


def rms_local_sumsq(rows):
    """This thread's ``sum(x^2)`` per row, on the fp32 values.

    *rows* is a list of lists: the fp32 atoms of each row this thread holds.
    """
    sums = []
    for row in range_constexpr(len(rows)):
        local = None
        for atom in range_constexpr(len(rows[row])):
            sq = rows[row][atom] * rows[row][atom]
            part = fx.Float32(sq.reduce(ReductionOp.ADD))
            local = part if local is None else local + part
        sums.append(local)
    return sums


def rstd_from_total(total, eps, hidden: int):
    """``rsqrt(total / hidden + eps)``: *total* is the row's whole ``sum(x^2)``
    and *hidden* the row's whole width, however many workgroups computed it."""
    return fmath.rsqrt(total * (1.0 / hidden) + eps)


def rms_rstd(rows, eps, hidden: int, *, tid, block: int, lds=None, group_threads=None):
    """``rsqrt(mean(x^2) + eps)`` per row, on the fp32 values.

    *rows* is a list of lists: the fp32 atoms of each row this thread holds. The
    reciprocal square root is taken on the fp32 accumulator rather than on the
    bf16 already stored to ``residual_out``, which is what the reference does.
    """
    totals = block_reduce_add(
        rms_local_sumsq(rows), tid=tid, block=block, lds=lds, group_threads=group_threads
    )
    return [rstd_from_total(t, eps, hidden) for t in totals]


# -- RMSNorm across workgroups: the split-row exchange slots --------------------
#
# A split row spans K workgroups. Each wave of the row (a "writer") stores its
# fp32 partial sum of squares to its own HBM slot:
#
#     slot word = (epoch << 32) | bits(fp32 partial)
#
# Protocol:
#
# * The writer stores the word with one single-copy-atomic 64-bit store. A
#   reader that sees the epoch also sees the partial, so no fence is needed.
# * Each reader waits until all slots of the row hold the current epoch, then
#   sums the partials in writer order.
# * The order is fixed, so all waves on all ranks get the same bits. It is
#   also the order of ``block_reduce_add``. With one atom per thread, a split
#   row therefore gives the same total as the unsplit build.
# * NaN and Inf propagate as in the unsplit build.
# * Each slot has its own cache line. Writers that share a line contend for it.
#
# Epoch and parity:
#
# * The epoch counts the split rows a workgroup has finished. It persists
#   across launches and is never reset.
# * Slots come in two parities, ``epoch & 1``. Two are enough: a writer writes
#   a parity again only after the next row completes, and that row needs a
#   slot from every reader, which each reader writes only after it has read
#   this one.
# * Nothing is re-armed. A slot from an older epoch reads as "not arrived".
# * The buffer starts zeroed, so the first epoch is 1. A u32 epoch wraps after
#   2**32 rows; no slot is that old.

#: Slot sets: one that a row reads, one that the next row writes.
XCHG_PARITIES = 2
#: Size of one slot word: epoch (high 32 bits) and fp32 partial (low 32 bits).
XCHG_SLOT_BYTES = 8
#: Distance between slots: one cache line, so writers never share a line.
XCHG_SLOT_STRIDE = 128
#: Maximum writers per row: the reading wave polls one slot per lane.
XCHG_MAX_WRITERS = WAVE


def xchg_check_writers(n_writers: int) -> None:
    """Raise unless one wave can poll *n_writers* slots (one per lane)."""
    n = int(n_writers)
    if not 0 < n <= XCHG_MAX_WRITERS:
        raise ValueError(
            f"a split-row exchange polls one slot per lane, so it takes "
            f"1..{XCHG_MAX_WRITERS} writers, got {n}"
        )


def xchg_group_bytes(n_writers: int) -> int:
    """Bytes of one row group's slots in one parity: one cache line per writer."""
    xchg_check_writers(n_writers)
    return int(n_writers) * XCHG_SLOT_STRIDE


def xchg_slot_word(partial, epoch):
    """The i64 slot word: *epoch* (i32) in the high half, the bits of
    *partial* (f32) in the low half."""
    bits = fx.Int64(partial.bitcast(fx.Int32)) & fx.Int64(0xFFFFFFFF)
    return (fx.Int64(epoch) << fx.Int64(32)) | bits


def xchg_slot_epoch(word):
    """The epoch of a slot word."""
    return fx.Int32(word >> fx.Int64(32))


def xchg_slot_partial(word):
    """The fp32 partial of a slot word."""
    return fx.Int32(word).bitcast(fx.Float32)


def xchg_sum(partial, n_writers: int):
    """Sum of *partial* over lanes ``0 .. n_writers-1``, in lane order, in
    every lane.

    Sequential, not a butterfly: ``((p0 + p1) + p2) + ...`` is the order of
    ``block_reduce_add``, so a split row can match the unsplit build.
    """
    total = gpu.shuffle_idx(partial, 0, WAVE)
    for j in range_constexpr(1, int(n_writers)):
        total = total + gpu.shuffle_idx(partial, j, WAVE)
    return total


def scale_by_weight(values, rstd, w_atoms, w_bias=None):
    """``bf16(x * rstd * (weight + w_bias))`` per atom, the RMSNorm output.

    *w_bias* is a runtime fp32 scalar: 1.0 for Gemma's ``(1 + w)`` gain, 0.0 (or
    None, which skips the add) for the usual one.
    """
    out = []
    for atom in range_constexpr(len(values)):
        w = atom_bf16_to_f32(w_atoms[atom])
        if w_bias is not None:
            w = w + fx.full(ATOM_ELEMS, w_bias, fx.Float32)
        out.append(atom_f32_to_bf16(values[atom] * rstd * w))
    return out
