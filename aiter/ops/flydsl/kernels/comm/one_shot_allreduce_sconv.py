# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode short-convolution epilogue of the one-shot all-reduce.

Inkling-2 follows two all-reduces in every decoder layer with a short
convolution: a causal, depthwise conv of ``W`` taps along the token axis, with
a per-request conv state of the last ``W - 1`` input rows. At decode each row
is one request, so the conv reads the state for its earlier taps and then
shifts the state by one row. :class:`OneShotSconvEpilogue` does that on the
one-shot's reduced tile instead of in a second kernel:

* ``residual=False`` (the attention site, ``short_convolution``)::

      x   = bf16(sum)                                  # the all-reduce's output
      out = bf16((conv(x) + x) * (W + 1) ** -0.5)

* ``residual=True`` (the MoE site, ``routed_sconv_epilogue`` with
  ``top_k=1``; the wire carries the fp32 expert sums, or bf16 ones)::

      x   = bf16(0 + sum)
      y   = (conv(x) + x) * (W + 1) ** -0.5            # rounded to bf16 on a bf16 wire
      out = bf16((0 + partial) + attention + y)        # partial given
      out = bf16(attention + y)                        # a block boundary

``conv(x)`` sums the taps oldest first, each through one fma: the state rows
``0 .. W-2``, then ``x``. A row's state is used and updated only when
``cache_mask[row]`` is set and ``safe_idx[row] > 0`` (slot 0 is HIP-graph
padding); otherwise its taps read zero and nothing is stored. The update
writes ``state[1:], bf16(x)`` back to the row's slot, and also to
``track_indices[row]`` where ``track_mask[row]``.

The conv is per channel, so nothing here reduces across a row: the epilogue
keeps the plain build's flat tiling, and every atom finds its own row and
columns. An atom never crosses a row because a row is a whole number of atoms
(``hidden * element size % 16 == 0``). Every operand that does not depend on
the peers -- the row's slot metadata, its ``W - 1`` state taps, the weights of
the atom's columns, and ``partial`` / ``attention`` -- is loaded in
``prefetch``, before the push, so it arrives while the kernel polls.

Masking is by address, not by branch: a load or store whose row has no cache
(or no track copy) goes to an offset past the operand's buffer record, which
the hardware turns into a zero load or a dropped store. An absent optional
operand (``partial``, the track tensors) is a zero-record buffer.

Kernel operands (the one-shot's generic epilogue arguments):

=============  ==============================================================
``res_in``     ``partial`` bf16 ``[T, H]``, or 0 (none: a block boundary)
``res_out``    ``attention`` bf16 ``[T, H]`` (``residual`` only)
``w``          ``weight`` bf16 ``[H, W]``, contiguous
``xchg``       ``cache`` bf16 ``[slots, W-1, H]``, unit stride along ``H``
``aux0``       ``safe_idx`` int64 ``[T]``
``aux1``       ``cache_mask`` bool ``[T]``
``aux2``       ``track_mask`` bool ``[T]``, or 0
``aux3``       ``track_indices`` int64 ``[T]``
``aux4``       cache stride between slots, in elements
``aux5``       cache stride between state rows, in elements
``aux6``       cache size in bytes (the buffer record)
=============  ==============================================================

``out`` is bf16 ``[T, H]`` in both modes.
"""

import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from ...allreduce_policy import SUPPORTED_BLOCKS
from .transport import _buffer_load, _buffer_ptr, _buffer_store, _to_sgpr_i64

ATOM_BYTES = 16
WIRES = ("bf16", "f32")
# Element size of a wire.
WIRE_BYTES = {"bf16": 2, "f32": 4}
# An i32 offset past every buffer record this epilogue uses: 4 * this is just
# under 4 GiB, and the host keeps every record below 2 GiB.
_OOB_I32 = 0x3FFFFFF0


def sconv_scale(width: int) -> float:
    """``(W + 1) ** -0.5``, the conv's output scale."""
    return (int(width) + 1) ** -0.5


def sconv_hidden_supported(hidden: int, wire: str) -> bool:
    """Whether a row of *hidden* elements is a whole number of 16 B atoms."""
    return int(hidden) > 0 and int(hidden) * WIRE_BYTES[wire] % ATOM_BYTES == 0


class OneShotSconvEpilogue:
    """Decode short conv (+ residual update) on the one-shot's reduced tile.

    Built by the kernel factory; ``bind`` is called once in the kernel body and
    returns the object the schedule drives (the hooks are documented on the
    plain epilogue in ``one_shot_allreduce``).
    """

    fusion = "sconv"
    padded = False
    xchg_bytes = 0
    lds_bytes = 0

    def __init__(
        self,
        *,
        hidden: int,
        width: int,
        wire: str,
        residual: bool,
        block: int | None,
        atoms: int,
    ):
        if wire not in WIRES:
            raise ValueError(f"wire must be one of {WIRES}, got {wire!r}")
        if block is None:
            raise ValueError("a sconv build requires block")
        block = int(block)
        if block not in SUPPORTED_BLOCKS:
            raise ValueError(f"block must be one of {SUPPORTED_BLOCKS}, got {block!r}")
        hidden = int(hidden)
        width = int(width)
        if width < 2:
            raise ValueError(f"width must be at least 2, got {width}")
        if not sconv_hidden_supported(hidden, wire):
            raise ValueError(
                f"hidden={hidden} is not a whole number of 16 B atoms of {wire}"
            )
        if not residual and wire != "bf16":
            raise ValueError(
                "the attention-site build (residual=False) takes a bf16 wire: "
                "its output and conv input are the all-reduce's bf16 result"
            )
        self.hidden = hidden
        self.width = width
        self.wire = wire
        self.residual = bool(residual)
        self.block = block
        self.atoms = int(atoms)
        # Flat tiling, exactly the plain build's.
        self.row_stride_i32 = block * self.atoms * (ATOM_BYTES // 4)
        self.tile_bytes = block * self.atoms * ATOM_BYTES
        # Elements per atom, and the bf16 operands' i32 per atom.
        self.n = ATOM_BYTES // WIRE_BYTES[wire]
        self.n_i32 = self.n // 2

    @property
    def tag(self) -> str:
        return f"_sconv_h{self.hidden}_w{self.width}" + (
            "_res" if self.residual else ""
        )

    def spec(self) -> dict:
        return {
            "fusion": self.fusion,
            "hidden": self.hidden,
            "h_pad": None,
            "padded": False,
            "split": 1,
            "xchg_bytes": 0,
            "width": self.width,
            "residual": self.residual,
        }

    def bind(
        self,
        *,
        tid,
        io,
        nbytes,
        res_in_ptr,
        res_out_ptr,
        w_ptr,
        xchg_ptr,
        aux,
        out_ptr,
        **_unused,
    ):
        return _BoundSconv(
            self,
            tid=tid,
            nbytes=nbytes,
            partial_ptr=res_in_ptr,
            attention_ptr=res_out_ptr,
            weight_ptr=w_ptr,
            cache_ptr=xchg_ptr,
            aux=aux,
            out_ptr=out_ptr,
        )


class _BoundSconv:
    def __init__(
        self,
        epi,
        *,
        tid,
        nbytes,
        partial_ptr,
        attention_ptr,
        weight_ptr,
        cache_ptr,
        aux,
        out_ptr,
    ):
        self.epi = epi
        self.tid = tid
        hidden, width = epi.hidden, epi.width
        rows = nbytes // fx.Int64(hidden * WIRE_BYTES[epi.wire])
        row_bf16_bytes = rows * fx.Int64(hidden * 2)

        def buf(ptr, ty, align, records):
            return _buffer_ptr(_to_sgpr_i64(ptr), ty, align, num_records_bytes=records)

        safe_idx, cache_mask, track_mask, track_idx = aux[0], aux[1], aux[2], aux[3]
        self.stride_slot = fx.Int32(aux[4])
        self.stride_tap = fx.Int32(aux[5])
        # A zero pointer is an absent operand: a zero-length record reads zero.
        has_track = track_mask != fx.Int64(0)
        has_partial = partial_ptr != fx.Int64(0)
        self.has_partial = has_partial
        self.safe_idx = buf(safe_idx, T.i64, 8, rows * fx.Int64(8))
        self.cache_mask = buf(cache_mask, T.i8, 1, rows)
        self.track_mask = buf(track_mask, T.i8, 1, has_track.select(rows, fx.Int64(0)))
        self.track_idx = buf(
            track_idx, T.i64, 8, has_track.select(rows * fx.Int64(8), fx.Int64(0))
        )
        self.cache = buf(cache_ptr, T.i32, 4, aux[6])
        self.weight = buf(weight_ptr, T.i32, 16, fx.Int64(hidden * width * 2))
        self.out = buf(out_ptr, T.i32, 4, row_bf16_bytes)
        if epi.residual:
            self.attention = buf(attention_ptr, T.i32, 4, row_bf16_bytes)
            self.partial = buf(
                partial_ptr, T.i32, 4, has_partial.select(row_bf16_bytes, fx.Int64(0))
            )

    def _coords(self, tile, atom):
        """``(row, column)`` of this thread's first element of *atom* in *tile*."""
        epi = self.epi
        byte = (
            tile * fx.Int32(epi.tile_bytes)
            + fx.Int32(atom * epi.block * ATOM_BYTES)
            + self.tid * fx.Int32(ATOM_BYTES)
        )
        elem = byte // fx.Int32(WIRE_BYTES[epi.wire])
        row = elem // fx.Int32(epi.hidden)
        return row, elem - row * fx.Int32(epi.hidden)

    def _load_bf16(self, buf, elem_off):
        """``n`` bf16 at a bf16 element offset (even), as i32 words."""
        return _buffer_load(buf, elem_off // fx.Int32(2), self.epi.n_i32, fx.Int32)

    def prefetch(self, tile):
        """Everything the epilogue reads that no peer writes, per atom."""
        epi = self.epi
        out = []
        for atom in range_constexpr(epi.atoms):
            row, col = self._coords(tile, atom)
            slot = _buffer_load(self.safe_idx, row, 1, fx.Int64)[0]
            masked = _buffer_load(self.cache_mask, row, 1, fx.Int8)[0]
            has = (masked != fx.Int8(0)) & (slot > fx.Int64(0))
            tracked = _buffer_load(self.track_mask, row, 1, fx.Int8)[0]
            dest = _buffer_load(self.track_idx, row, 1, fx.Int64)[0]
            copied = has & (tracked != fx.Int8(0))
            # i32 offsets of each state row, or past the record. The offset is
            # complete before the select: adding a row stride to the
            # out-of-range offset would wrap it back into the cache.
            own, copy = [], []
            for k in range_constexpr(epi.width - 1):
                row_off = fx.Int32(k) * self.stride_tap + col
                own.append(
                    has.select(
                        (fx.Int32(slot) * self.stride_slot + row_off) // fx.Int32(2),
                        fx.Int32(_OOB_I32),
                    )
                )
                copy.append(
                    copied.select(
                        (fx.Int32(dest) * self.stride_slot + row_off) // fx.Int32(2),
                        fx.Int32(_OOB_I32),
                    )
                )
            taps = [
                _buffer_load(self.cache, own[k], epi.n_i32, fx.Int32)
                for k in range_constexpr(epi.width - 1)
            ]
            weights = self._load_weights(col)
            if epi.residual:
                partial = self._load_bf16(
                    self.partial, row * fx.Int32(epi.hidden) + col
                )
                attention = self._load_bf16(
                    self.attention, row * fx.Int32(epi.hidden) + col
                )
            else:
                partial = attention = None
            out.append((row, col, own, copy, taps, weights, partial, attention))
        return out

    def _load_weights(self, col):
        """``weight[col + j, tap]`` as ``n * W`` f32, ``[j * W + tap]``."""
        epi = self.epi
        n_bf16 = epi.n * epi.width
        start = col * fx.Int32(epi.width)  # bf16 elements, even since n is even
        words = []
        done = 0
        while done < n_bf16 // 2:
            take = min(4, n_bf16 // 2 - done)
            vec = _buffer_load(
                self.weight, start // fx.Int32(2) + fx.Int32(done), take, fx.Int32
            )
            words.extend(vec[i] for i in range_constexpr(take))
            done += take
        packed = fx.Vector.from_elements(words, fx.Int32)
        return packed.bitcast(fx.BFloat16).to(fx.Float32)

    def init_state(self, color):
        return ()

    def finish(self, tile, color, accs, prefetched, state):
        epi = self.epi
        width, n = epi.width, epi.n
        scale = fx.Float32(sconv_scale(width))
        zero = fx.Vector.filled((n,), 0.0, fx.Float32)
        for atom in range_constexpr(epi.atoms):
            row, col, own, copy, taps, weights, partial, attention = prefetched[atom]
            s = accs[atom]
            # The all-reduce's bf16 result; the routed gather adds it to zero.
            x = s.to(fx.BFloat16).to(fx.Float32)
            if epi.residual:
                x = zero + x
            state_f32 = [fx.Vector(t).bitcast(fx.BFloat16).to(fx.Float32) for t in taps]
            acc = zero
            for tap in range_constexpr(width):
                value = x if tap == width - 1 else state_f32[tap]
                w = fx.Vector.from_elements(
                    [weights[j * width + tap] for j in range_constexpr(n)], fx.Float32
                )
                acc = fx.math.fma(value, w, acc)
            acc = (acc + x) * scale
            out_off = (row * fx.Int32(epi.hidden) + col) // fx.Int32(2)
            if epi.residual:
                y = acc
                if epi.wire == "bf16":
                    y = y.to(fx.BFloat16).to(fx.Float32)
                p = fx.Vector(partial).bitcast(fx.BFloat16).to(fx.Float32)
                a = fx.Vector(attention).bitcast(fx.BFloat16).to(fx.Float32)
                with_partial = ((zero + p) + a) + y
                total = self.has_partial.select(with_partial, a + y)
                _buffer_store(
                    self.out, out_off, total.to(fx.BFloat16).bitcast(fx.Int32)
                )
            else:
                _buffer_store(self.out, out_off, acc.to(fx.BFloat16).bitcast(fx.Int32))
            # The shifted state: rows 1 .. W-2, then this row's input.
            new_rows = [fx.Vector(taps[k]) for k in range_constexpr(1, width - 1)]
            new_rows.append(x.to(fx.BFloat16).bitcast(fx.Int32))
            for k in range_constexpr(width - 1):
                _buffer_store(self.cache, own[k], new_rows[k])
                _buffer_store(self.cache, copy[k], new_rows[k])
        return state

    def persist(self, color, state):
        pass


__all__ = [
    "WIRES",
    "WIRE_BYTES",
    "OneShotSconvEpilogue",
    "sconv_hidden_supported",
    "sconv_scale",
]
