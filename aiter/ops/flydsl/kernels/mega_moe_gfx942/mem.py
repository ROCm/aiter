# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Device-side memory helpers of the kernels: global / LDS pointers, buffer (V#) loads
and stores, i32 buffer views.

The kernels load and store rows found at run time, a wave-uniform base plus a per-lane
offset, which has no layout form; those accesses go through aiter's ``buffer_ops``
(resource descriptor in SGPRs, 32-bit per-lane byte offset, out-of-range lanes read 0
and drop their stores).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import rocdl
from flydsl.expr.typing import T

from ..buffer_ops import (  # noqa: F401  (re-exported to the kernels)
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
    get_element_ptr,
)
from ..mxfp4_gemm_common import (  # noqa: F401  (re-exported to the kernels)
    _global_base_ptr1,
    _global_i32_at,
    _global_i32_buffer_tiles,
    _global_i32_buffer_view,
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)
from ..tensor_shim import _to_raw as _raw


def _pointer(address, dtype, alignment=16):
    """Global fx.Pointer to ``dtype`` (an fx class) over a raw i64 device address."""
    return fx.inttoptr(
        fx.PointerType.get(dtype.ir_type, fx.AddressSpace.Global, alignment),
        fx.Int64(address),
    )


def _store(ptr, idx, value):
    """ptr[idx] = value (a call: inside a dynamic if, the AST rewriter would take a
    subscript store to a closure variable for an assignment of it)."""
    ptr[idx] = value


@flyc.jit
def _lds_f32_store_masked(lds_f32, idx, val, ok):
    if ok:
        lds_f32[idx] = val


def _rsrc(addr, nbytes=None):
    """Buffer resource over the i64 address ``addr``; ``nbytes``: bound of the hardware range
    check (None: 4 GB)."""
    if nbytes is None:
        return create_buffer_resource_from_addr(_raw(fx.Int64(addr)))
    return create_buffer_resource_from_addr(
        _raw(fx.Int64(addr)), num_records_bytes=_raw(fx.Int64(nbytes))
    )


def _ld(rsrc, idx, width=1, mask=None):
    """i32 (width 1) / i32 x width at i32 element ``idx`` (masked: 0)."""
    return buffer_load(rsrc, idx, vec_width=width, dtype=T.i32, mask=mask)


# Byte-offset buffer accesses (the mega skeleton, its prep / plan, large_M)


def buffer_rsrc_at(addr, num_bytes):
    """Buffer resource for ``num_bytes`` at an i64 address (e.g. a peer's buffer from a
    pointer table)."""
    ptr = fx.inttoptr(
        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16), fx.Int64(addr)
    )
    return fx.rocdl.get_buffer_rsrc(
        fx.rocdl.make_buffer_ptr(ptr, num_records_bytes=num_bytes)
    )


def _rsrc_of(ptr, num_records_bytes):
    """Buffer resource for ``num_records_bytes`` from the fx.Pointer ``ptr``."""
    tensor = fx.rocdl.make_buffer_tensor(
        fx.make_view(ptr, fx.make_layout(1, 1)),
        max_size=False,
        num_records_bytes=num_records_bytes,
    )
    return fx.rocdl.get_buffer_rsrc(fx.get_iter(tensor))


def raw_load(ty, rsrc, voffset, soffset=0):
    """``ty`` at byte offset voffset (per lane) + soffset (wave uniform) of the buffer
    resource ``rsrc``; a lane whose offset is past the resource's range reads 0."""
    # Raw buffer load: FlyDSL 0.5.3's BufferCopy atoms take a run-time offset and a
    # soffset (in elements), but in BufferTensor.load they cost large_M's mega kernel 5
    # more SGPR spills (a8w4: 55 -> 60, gfx942 ISA).
    return fx.rocdl.raw_ptr_buffer_load(
        ty, rsrc, fx.Int32(voffset).ir_value(), fx.Int32(soffset).ir_value(), None
    )


def raw_store(value, rsrc, voffset, soffset=0, aux=0):
    """Store the SSA ``value`` at byte offset voffset (per lane) + soffset (wave
    uniform) of ``rsrc``; a lane whose offset is past the range stores nothing. aux:
    cache bits (sc0 1, nt 2, sc1 16)."""
    # Raw buffer store: FlyDSL 0.5.3's BufferCopy atoms carry these cache bits, but they
    # store a register tensor through a buffer tensor view at element offsets, while
    # these stores take an SSA value at a byte voffset plus a wave-uniform soffset into
    # a resource made from a raw (peer) address (gfx942 compile-only probe).
    rocdl.raw_ptr_buffer_store(
        value,
        rsrc,
        fx.Int32(voffset).ir_value(),
        fx.Int32(soffset).ir_value(),
        aux=ir.IntegerAttr.get(T.i32, aux),
    )


def _load_i32(rsrc, voffset):
    return fx.Int32(raw_load(T.i32, rsrc, voffset))


# --------------------------------------------------------------------------------------
# i32 buffer views (layout API: BufferCopy atoms)
# --------------------------------------------------------------------------------------


def _buffer_i32_scalar_read(tiles1, idx, atom):
    """Read one i32 dword at element ``idx`` from a ``_global_i32_buffer_tiles(..., 1)``
    view via the layout-API BufferCopy atom (buffer_load_dword; OOB-clamped by the
    buffer resource). ``tiles1`` is 1-dword tiles so the tile index == ``idx``.
    """
    r = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
    fx.copy(atom, fx.slice(tiles1, (None, idx)), r)
    return fx.Int32(fx.Vector(fx.memref_load_vec(r))[0])
