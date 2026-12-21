# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Short-convolution epilogue of the exact all-reduces (one-shot, two-shot).

Inkling-2 follows two all-reduces in every decoder layer with a short
convolution: a causal, depthwise conv of ``W`` taps along the token axis, with
a per-request conv state of the last ``W - 1`` input rows.
:class:`OneShotSconvEpilogue` does it on the all-reduce's reduced tile instead
of in a second kernel, with SGLang's ``_sconv_kernel`` arithmetic:

* ``residual=False`` (the attention site, ``short_convolution``, decode)::

      x   = bf16(sum)                                  # the all-reduce's output
      out = bf16((conv(x) + x) * (W + 1) ** -0.5)

* ``residual=True`` (the MoE site, ``routed_sconv_epilogue`` on the reduced
  rows with ``top_k=0``, as the AITER MoE path calls it)::

      x   = sum             (x_dtype="f32": the fp32 sum, unrounded)
          | bf16(sum)       (x_dtype="bf16": the sum rounded once)
      y   = (conv(x) + x) * (W + 1) ** -0.5, rounded to x_dtype
      out = bf16((0 + partial) + attention + y)        # partial given
      out = bf16(attention + y)                        # a block boundary

``conv(x)`` sums the taps oldest first, each through one fma.

**Decode** (``verify_width=None``): one row per request. The earlier taps are
the state rows ``0 .. W-2`` of the row's slot. A row's state is used and
updated only when ``cache_mask[row]`` is set and ``safe_idx[row] > 0`` (slot 0
is HIP-graph padding); otherwise its taps read zero and nothing is stored. The
update writes ``state[1:], bf16(x)`` back to the row's slot, and also to
``track_indices[row]`` where ``track_mask[row]``. The conv is per channel, so
the epilogue keeps the plain build's flat tiling: every atom finds its own row
and columns.

**Verify** (``verify_width=V``, MoE site): requests of ``V`` consecutive rows,
the slot metadata per request. Row ``p`` of request ``s`` takes tap ``lag``
from row ``p - lag`` of the same request when ``p >= lag``, else from the
cache prefix ``cache[slot, p - lag + W - 1]`` (zero without a cache); the
cache is not updated. Every row of a pooled request saves its conv window,
``window[window_rows[s] (or s), p, W - 2 - lag] = input(lag)`` for
``lag < W - 1``, where the cache prefix is read for every pooled request,
padding slot 0 included. A wave holds ``V`` rows x ``C = 64 / V`` atoms of one
request -- lane ``p * C + c`` -- so a row's earlier inputs are lanes
``-C``, ``-2C``, ... away, and come in by lane shuffles. The epilogue loads the
input itself (``load_tile``) in that layout; the schedule's tiles and wire
slots do not change.

Every operand that does not depend on the peers -- the slot metadata, the
state taps, the weights of the atom's columns, and ``partial`` /
``attention`` -- is loaded in ``prefetch``, before the push, so it arrives
while the kernel polls.

Masking is by address, not by branch: a load or store whose row has no cache
(or no track copy, or no window) goes to an offset past the operand's buffer
record, which the hardware turns into a zero load or a dropped store. An
absent optional operand (``partial``, the track tensors, ``window_rows``) is a
zero-record buffer.

Kernel operands (the generic epilogue arguments of the one-shot):

=============  ==============================================================
``res_in``     ``partial`` bf16 ``[T, H]``, or 0 (none: a block boundary)
``res_out``    ``attention`` bf16 ``[T, H]`` (``residual`` only)
``w``          ``weight`` bf16 ``[H, W]``, contiguous
``xchg``       ``cache`` bf16 ``[slots, W-1, H]``, unit stride along ``H``
``aux0``       ``safe_idx`` int64 ``[T]`` (verify: ``[T / V]``)
``aux1``       ``cache_mask`` bool ``[T]`` (verify: ``[T / V]``)
``aux2``       decode: ``track_mask`` bool ``[T]``, or 0;
               verify: ``window_rows`` int32 ``[T / V]``, or 0
``aux3``       decode: ``track_indices`` int64 ``[T]``;
               verify: ``window`` bf16 ``[>= T / V, >= V, W-1, H]``
``aux4``       cache stride between slots, in elements
``aux5``       cache stride between state rows, in elements
``aux6``       cache size in bytes (the buffer record)
``aux7..9``    verify: window strides between requests, rows and taps, in
               elements (the record is 2 GiB, which the host bounds the
               window's span by)
=============  ==============================================================

``out`` is bf16 ``[T, H]`` in both modes.
"""

import flydsl.expr as fx
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import T

from ...allreduce_policy import SUPPORTED_BLOCKS
from .transport import WAVE, _buffer_load, _buffer_ptr, _buffer_store, _to_sgpr_i64

ATOM_BYTES = 16
WIRES = ("bf16", "f32")
# Element size of a wire.
WIRE_BYTES = {"bf16": 2, "f32": 4}
# What call 2 reads: the fp32 sum as it is, or the sum rounded once to bf16.
X_DTYPES = ("f32", "bf16")
# Rows per verify request: a wave holds whole requests' rows.
VERIFY_WIDTHS = (2, 4, 8)
# An i32 offset past every buffer record this epilogue uses: 4 * this is just
# under 4 GiB, and the host keeps every record below 2 GiB.
_OOB_I32 = 0x3FFFFFF0
# The window's buffer record: the host keeps its span below this.
WINDOW_RECORD_BYTES = 1 << 31


def sconv_scale(width: int) -> float:
    """``(W + 1) ** -0.5``, the conv's output scale."""
    return (int(width) + 1) ** -0.5


def sconv_hidden_supported(
    hidden: int, wire: str, verify_width: int | None = None
) -> bool:
    """Whether a row of *hidden* elements is a whole number of 16 B atoms (and,
    for verify, of a wave's ``64 / V`` atoms)."""
    if int(hidden) <= 0 or int(hidden) * WIRE_BYTES[wire] % ATOM_BYTES:
        return False
    if verify_width is None:
        return True
    atoms = int(hidden) * WIRE_BYTES[wire] // ATOM_BYTES
    return atoms % (WAVE // int(verify_width)) == 0


class OneShotSconvEpilogue:
    """Short conv (+ residual update) on the reduced tile, decode or verify.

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
        x_dtype: str | None = None,
        verify_width: int | None = None,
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
        if x_dtype is None:
            x_dtype = "f32" if residual else "bf16"
        if x_dtype not in X_DTYPES:
            raise ValueError(f"x_dtype must be one of {X_DTYPES}, got {x_dtype!r}")
        if not residual and (wire != "bf16" or x_dtype != "bf16"):
            raise ValueError(
                "the attention-site build (residual=False) takes a bf16 wire and "
                "convolves the all-reduce's bf16 result"
            )
        if verify_width is not None:
            verify_width = int(verify_width)
            if verify_width not in VERIFY_WIDTHS:
                raise ValueError(
                    f"verify_width must be one of {VERIFY_WIDTHS}, got {verify_width}"
                )
            if not residual:
                raise ValueError("verify is built for the MoE site (residual) only")
        if not sconv_hidden_supported(hidden, wire, verify_width):
            raise ValueError(
                f"hidden={hidden} is not a whole number of 16 B atoms of {wire}"
                + ("" if verify_width is None else f" in waves of {verify_width} rows")
            )
        self.hidden = hidden
        self.width = width
        self.wire = wire
        self.x_dtype = x_dtype
        self.residual = bool(residual)
        self.verify_width = verify_width
        self.block = block
        self.atoms = int(atoms)
        # Flat tiling, exactly the plain build's.
        self.row_stride_i32 = block * self.atoms * (ATOM_BYTES // 4)
        self.tile_bytes = block * self.atoms * ATOM_BYTES
        # Elements per atom, and the bf16 operands' i32 per atom.
        self.n = ATOM_BYTES // WIRE_BYTES[wire]
        self.n_i32 = self.n // 2
        # Atoms of a row.
        self.row_atoms = hidden * WIRE_BYTES[wire] // ATOM_BYTES

    @property
    def tag(self) -> str:
        tag = f"_sconv_h{self.hidden}_w{self.width}"
        if self.residual:
            tag += f"_res_x{self.x_dtype}"
        if self.verify_width is not None:
            tag += f"_v{self.verify_width}"
        return tag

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
            "x_dtype": self.x_dtype,
            "verify_width": self.verify_width,
        }

    def bind(
        self,
        *,
        tid,
        io,
        nbytes,
        inp_ptr,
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
            inp_ptr=inp_ptr,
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
        inp_ptr,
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
        verify = epi.verify_width is not None
        # Rows that own slot metadata: every row, or every request.
        meta_rows = rows // fx.Int64(epi.verify_width) if verify else rows

        def buf(ptr, ty, align, records):
            return _buffer_ptr(_to_sgpr_i64(ptr), ty, align, num_records_bytes=records)

        self.stride_slot = fx.Int32(aux[4])
        self.stride_tap = fx.Int32(aux[5])
        self.safe_idx = buf(aux[0], T.i64, 8, meta_rows * fx.Int64(8))
        self.cache_mask = buf(aux[1], T.i8, 1, meta_rows)
        self.cache = buf(cache_ptr, T.i32, 4, aux[6])
        self.weight = buf(weight_ptr, T.i32, 16, fx.Int64(hidden * width * 2))
        self.out = buf(out_ptr, T.i32, 4, row_bf16_bytes)
        # A zero pointer is an absent operand: a zero-length record reads zero.
        if verify:
            self.has_wrows = aux[2] != fx.Int64(0)
            self.window_rows = buf(
                aux[2],
                T.i32,
                4,
                self.has_wrows.select(meta_rows * fx.Int64(4), fx.Int64(0)),
            )
            self.window = buf(aux[3], T.i32, 4, fx.Int64(WINDOW_RECORD_BYTES))
            self.w_strides = [fx.Int32(aux[7]), fx.Int32(aux[8]), fx.Int32(aux[9])]
            self.inp = buf(inp_ptr, T.i32, 16, nbytes)
        else:
            has_track = aux[2] != fx.Int64(0)
            self.track_mask = buf(aux[2], T.i8, 1, has_track.select(rows, fx.Int64(0)))
            self.track_idx = buf(
                aux[3], T.i64, 8, has_track.select(rows * fx.Int64(8), fx.Int64(0))
            )
        has_partial = partial_ptr != fx.Int64(0)
        self.has_partial = has_partial
        if epi.residual:
            self.attention = buf(attention_ptr, T.i32, 4, row_bf16_bytes)
            self.partial = buf(
                partial_ptr, T.i32, 4, has_partial.select(row_bf16_bytes, fx.Int64(0))
            )
        if verify:
            # The epilogue loads the input itself, in the verify layout.
            self.load_tile = self._load_tile

    # -- geometry --------------------------------------------------------------

    def _verify_lane(self):
        """``(lane, p, c)``: this thread's lane, its row in the request and its
        atom in the wave's ``C`` columns."""
        c_atoms = WAVE // self.epi.verify_width
        lane = self.tid % fx.Int32(WAVE)
        p = lane // fx.Int32(c_atoms)
        return lane, p, lane - p * fx.Int32(c_atoms)

    def _coords(self, tile, atom):
        """``(row, column, request, p)`` of this thread's first element of
        *atom* in *tile*; decode leaves the last two ``None``."""
        epi = self.epi
        if epi.verify_width is None:
            byte = (
                tile * fx.Int32(epi.tile_bytes)
                + fx.Int32(atom * epi.block * ATOM_BYTES)
                + self.tid * fx.Int32(ATOM_BYTES)
            )
            elem = byte // fx.Int32(WIRE_BYTES[epi.wire])
            row = elem // fx.Int32(epi.hidden)
            return row, elem - row * fx.Int32(epi.hidden), None, None
        # Verify: unit u (a wave: V rows x C atoms of one request) of the tile.
        c_atoms = WAVE // epi.verify_width
        waves = epi.block // WAVE
        chunks = epi.row_atoms // c_atoms
        _lane, p, c = self._verify_lane()
        unit = (tile * fx.Int32(epi.atoms) + fx.Int32(atom)) * fx.Int32(
            waves
        ) + self.tid // fx.Int32(WAVE)
        request = unit // fx.Int32(chunks)
        chunk = unit - request * fx.Int32(chunks)
        row = request * fx.Int32(epi.verify_width) + p
        col = (chunk * fx.Int32(c_atoms) + c) * fx.Int32(epi.n)
        return row, col, request, p

    def _load_tile(self, tile):
        """This thread's input atoms of *tile*, in the verify layout."""
        epi = self.epi
        out = []
        for atom in range_constexpr(epi.atoms):
            row, col, _req, _p = self._coords(tile, atom)
            elem = row * fx.Int32(epi.hidden) + col
            off = elem // fx.Int32(4 // WIRE_BYTES[epi.wire])
            out.append(_buffer_load(self.inp, off, 4, fx.Int32))
        return out

    def _load_bf16(self, buf, elem_off):
        """``n`` bf16 at a bf16 element offset (even), as i32 words."""
        return _buffer_load(buf, elem_off // fx.Int32(2), self.epi.n_i32, fx.Int32)

    # -- prefetch --------------------------------------------------------------

    def prefetch(self, tile):
        """Everything the epilogue reads that no peer writes, per atom."""
        epi = self.epi
        out = []
        for atom in range_constexpr(epi.atoms):
            row, col, request, p = self._coords(tile, atom)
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
            if epi.verify_width is None:
                state = self._prefetch_decode(row, col)
            else:
                state = self._prefetch_verify(request, p, col)
            out.append((row, col, weights, partial, attention, state))
        return out

    def _state_off(self, slot, tap, col):
        """i32 offset of state row *tap* of *slot* at *col* in the cache."""
        return (
            fx.Int32(slot) * self.stride_slot + tap * self.stride_tap + col
        ) // fx.Int32(2)

    def _prefetch_decode(self, row, col):
        epi = self.epi
        slot = _buffer_load(self.safe_idx, row, 1, fx.Int64)[0]
        masked = _buffer_load(self.cache_mask, row, 1, fx.Int8)[0]
        has = (masked != fx.Int8(0)) & (slot > fx.Int64(0))
        tracked = _buffer_load(self.track_mask, row, 1, fx.Int8)[0]
        dest = _buffer_load(self.track_idx, row, 1, fx.Int64)[0]
        copied = has & (tracked != fx.Int8(0))
        # i32 offsets of each state row, or past the record. The offset is
        # complete before the select: adding a row stride to the out-of-range
        # offset would wrap it back into the cache.
        own, copy = [], []
        for k in range_constexpr(epi.width - 1):
            own.append(
                has.select(self._state_off(slot, fx.Int32(k), col), fx.Int32(_OOB_I32))
            )
            copy.append(
                copied.select(
                    self._state_off(dest, fx.Int32(k), col), fx.Int32(_OOB_I32)
                )
            )
        taps = [
            _buffer_load(self.cache, own[k], epi.n_i32, fx.Int32)
            for k in range_constexpr(epi.width - 1)
        ]
        return own, copy, taps

    def _prefetch_verify(self, request, p, col):
        """The request's metadata, the cache prefix this row's taps read
        (``raw[lag - 1]`` for ``lag`` 1 .. W-1, read for every pooled request
        and zero where the row reads the request's own rows) and the window
        offsets (``W - 1`` of them, or past the record)."""
        epi = self.epi
        width = epi.width
        slot = _buffer_load(self.safe_idx, request, 1, fx.Int64)[0]
        pooled = _buffer_load(self.cache_mask, request, 1, fx.Int8)[0] != fx.Int8(0)
        has = pooled & (slot > fx.Int64(0))
        loaded = _buffer_load(self.window_rows, request, 1, fx.Int32)[0]
        wrow = self.has_wrows.select(loaded, request)
        raw = []
        for lag in range_constexpr(1, width):
            prefix = pooled & (p < fx.Int32(lag))
            off = self._state_off(slot, p - fx.Int32(lag) + fx.Int32(width - 1), col)
            raw.append(
                _buffer_load(
                    self.cache,
                    prefix.select(off, fx.Int32(_OOB_I32)),
                    epi.n_i32,
                    fx.Int32,
                )
            )
        sb, st, sw = self.w_strides
        win = []
        for j in range_constexpr(width - 1):
            off = (wrow * sb + p * st + fx.Int32(j) * sw + col) // fx.Int32(2)
            win.append(pooled.select(off, fx.Int32(_OOB_I32)))
        return has, p, raw, win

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

    # -- finish ----------------------------------------------------------------

    def init_state(self, color):
        return ()

    def _x(self, s):
        """What the conv reads of the sum *s*: as it is, or rounded to bf16."""
        if self.epi.x_dtype == "bf16":
            return s.to(fx.BFloat16).to(fx.Float32)
        return s

    def _conv(self, inputs, x, weights):
        """``(conv(x) + x) * scale``; *inputs* are the taps oldest first, the
        last one *x*."""
        epi = self.epi
        width, n = epi.width, epi.n
        acc = fx.Vector.filled((n,), 0.0, fx.Float32)
        for tap in range_constexpr(width):
            w = fx.Vector.from_elements(
                [weights[j * width + tap] for j in range_constexpr(n)], fx.Float32
            )
            acc = fx.math.fma(inputs[tap], w, acc)
        return (acc + x) * fx.Float32(sconv_scale(width))

    def _store_out(self, row, col, acc, partial, attention):
        epi = self.epi
        out_off = (row * fx.Int32(epi.hidden) + col) // fx.Int32(2)
        if not epi.residual:
            _buffer_store(self.out, out_off, acc.to(fx.BFloat16).bitcast(fx.Int32))
            return
        zero = fx.Vector.filled((epi.n,), 0.0, fx.Float32)
        y = self._x(acc)  # rounded to the dtype call 2 reads
        p = fx.Vector(partial).bitcast(fx.BFloat16).to(fx.Float32)
        a = fx.Vector(attention).bitcast(fx.BFloat16).to(fx.Float32)
        with_partial = ((zero + p) + a) + y
        total = self.has_partial.select(with_partial, a + y)
        _buffer_store(self.out, out_off, total.to(fx.BFloat16).bitcast(fx.Int32))

    def _shuffle_up(self, x, lanes):
        """*x* (n f32) of the lane *lanes* below this one (clamped at 0)."""
        lane, _p, _c = self._verify_lane()
        src = lane - fx.Int32(lanes)
        src = (src < fx.Int32(0)).select(fx.Int32(0), src)
        words = x.bitcast(fx.Int32)
        got = [
            fx.Int32(gpu.shuffle_idx(words[e], src, WAVE))
            for e in range_constexpr(self.epi.n)
        ]
        return fx.Vector.from_elements(got, fx.Int32).bitcast(fx.Float32)

    def finish(self, tile, color, accs, prefetched, state):
        epi = self.epi
        width = epi.width
        zero = fx.Vector.filled((epi.n,), 0.0, fx.Float32)
        for atom in range_constexpr(epi.atoms):
            row, col, weights, partial, attention, st = prefetched[atom]
            x = self._x(accs[atom])
            if epi.verify_width is None:
                own, copy, taps = st
                inputs = [
                    fx.Vector(taps[k]).bitcast(fx.BFloat16).to(fx.Float32)
                    for k in range_constexpr(width - 1)
                ]
                acc = self._conv([*inputs, x], x, weights)
                self._store_out(row, col, acc, partial, attention)
                # The shifted state: rows 1 .. W-2, then this row's input.
                new_rows = [fx.Vector(taps[k]) for k in range_constexpr(1, width - 1)]
                new_rows.append(x.to(fx.BFloat16).bitcast(fx.Int32))
                for k in range_constexpr(width - 1):
                    _buffer_store(self.cache, own[k], new_rows[k])
                    _buffer_store(self.cache, copy[k], new_rows[k])
                continue
            has, p, raw, win = st
            c_atoms = WAVE // epi.verify_width
            # Input lag (1 .. W-1): the request's row p - lag, or the cache
            # prefix (the window's raw value; the conv's only with a cache).
            by_lag = [x]
            conv_by_lag = [x]
            for lag in range_constexpr(1, width):
                mine = p >= fx.Int32(lag)
                up = self._shuffle_up(x, lag * c_atoms)
                prefix = fx.Vector(raw[lag - 1]).bitcast(fx.BFloat16).to(fx.Float32)
                by_lag.append(mine.select(up, prefix))
                conv_by_lag.append(mine.select(up, has.select(prefix, zero)))
            acc = self._conv(
                [conv_by_lag[width - 1 - tap] for tap in range_constexpr(width)],
                x,
                weights,
            )
            self._store_out(row, col, acc, partial, attention)
            for j in range_constexpr(width - 1):
                value = by_lag[width - 2 - j]
                _buffer_store(
                    self.window, win[j], value.to(fx.BFloat16).bitcast(fx.Int32)
                )
        return state

    def persist(self, color, state):
        pass


__all__ = [
    "VERIFY_WIDTHS",
    "WINDOW_RECORD_BYTES",
    "WIRES",
    "WIRE_BYTES",
    "X_DTYPES",
    "OneShotSconvEpilogue",
    "sconv_hidden_supported",
    "sconv_scale",
]
