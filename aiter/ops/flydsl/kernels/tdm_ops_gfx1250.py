# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""gfx1250 TDM compatibility helpers."""

from __future__ import annotations

import contextlib

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import memref as memref_dialect
from flydsl.expr import rocdl
from flydsl.expr.meta import dsl_loc_tracing
from flydsl.expr.rocdl import tdm_ops as _tdm_ops
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.typing import as_ir_value

TDMDescriptor2D = _tdm_ops.TDMDescriptor2D
tensor_load_2d = _tdm_ops.tensor_load_2d
tensor_wait = _tdm_ops.tensor_wait
update_tensor_descriptor_2d_addr64 = _tdm_ops.update_tensor_descriptor_2d_addr64

compute_padding_encoding = _tdm_ops.compute_padding_encoding
compute_warp_distribution = _tdm_ops.compute_warp_distribution

__all__ = [
    "TDMDescriptor2D",
    "clamp_tensor_descriptor_2d_inner_extent",
    "make_tensor_descriptor_2d",
    "prefetch_l2",
    "tensor_load_2d",
    "tensor_load_3d",
    "tensor_wait",
    "update_tensor_descriptor_2d_addr64",
    "update_tensor_descriptor_2d_lds_addr",
    "update_tensor_descriptor_2d_pred",
    "with_dim2",
]


_PREFETCH_TH_LOAD_NT = 1  # TH_LOAD_NT: non-temporal load hint (avoid GL1 pollution).


def prefetch_l2(addr):
    """Issue a single-address SE-scoped (GL2) non-temporal prefetch for ``addr``."""
    dtype = fx.PointerType.get(fx.Int8.ir_type, fx.AddressSpace.Global, 1)
    ptr = fx.inttoptr(dtype, addr)
    policy = ir.IntegerAttr.get(
        fx.Int32.ir_type, _tdm_ops.PREFETCH_SCOPE_SE | _PREFETCH_TH_LOAD_NT
    )
    # No FlyDSL API issues a single-address global prefetch with a custom cache
    # policy (tdm_ops.l2_prefetch_tile takes a 2D tile and scope only).
    fx.rocdl.global_prefetch(ptr.llvm_ptr, cache_policy=policy)


def _fly_lds_base_index(raw: ir.Value) -> ir.Value:
    """Extract a Fly shared pointer / view as an LDS byte index."""
    ptr = fx.Pointer(raw) if isinstance(raw.type, fx.PointerType) else fx.get_iter(raw)
    return fx.Index(fx.ptrtoint(ptr)).ir_value()


class _FlyAwareMemrefDialect:
    """``memref`` dialect proxy whose pointer extraction also accepts Fly values."""

    def __getattr__(self, name):
        return getattr(memref_dialect, name)

    @staticmethod
    def extract_aligned_pointer_as_index(source):
        raw = as_ir_value(source)
        try:
            ir.MemRefType(raw.type)
        except ValueError:
            return _fly_lds_base_index(raw)
        return memref_dialect.extract_aligned_pointer_as_index(raw)


@contextlib.contextmanager
def _fly_aware_lds_extraction():
    """Let ``tdm_ops`` take a Fly shared view where it expects a memref."""
    saved = _tdm_ops.memref_dialect
    _tdm_ops.memref_dialect = _FlyAwareMemrefDialect()
    try:
        yield
    finally:
        _tdm_ops.memref_dialect = saved


_DIM0_LO_SGPR = 1  # GROUP1 sgpr1[31:16] holds tensor_dim0[15:0]
_DIM0_HI_SGPR = 2  # GROUP1 sgpr2[15:0]  holds tensor_dim0[31:16]
_DIM1_STRIDE_LO_SGPR = 6  # GROUP1 sgpr6[31:16] holds tensor_dim1_stride[15:0]


def _with_unit_dim1_stride(desc: TDMDescriptor2D) -> TDMDescriptor2D:
    """Set a built descriptor's ``tensor_dim1_stride`` to 1, keeping sgpr6[15:0]."""
    g1 = Vec(desc.dgroup1)
    lanes = [fx.Uint32(g1[i]) for i in range(8)]
    word = lanes[_DIM1_STRIDE_LO_SGPR]
    lanes[_DIM1_STRIDE_LO_SGPR] = (word & 0xFFFF) | fx.Uint32(1 << 16)
    return TDMDescriptor2D(
        dgroup0=desc.dgroup0,
        dgroup1=Vec.from_elements(lanes, fx.Uint32).ir_value(),
    )


def _clamp_inner_extent(desc: TDMDescriptor2D, bound) -> TDMDescriptor2D:
    """Rewrite a built descriptor's ``tensor_dim0`` to ``max(0, bound)``."""
    g1 = Vec(desc.dgroup1)
    b = fx.Int32(bound)
    dim0 = (b > 0).select(b, fx.Int32(0))
    dim0 = fx.Uint32(dim0)
    lanes = [fx.Uint32(g1[i]) for i in range(8)]
    lanes[_DIM0_LO_SGPR] = (lanes[_DIM0_LO_SGPR] & 0xFFFF) | ((dim0 & 0xFFFF) << 16)
    lanes[_DIM0_HI_SGPR] = (lanes[_DIM0_HI_SGPR] & fx.Uint32(0xFFFF0000)) | (dim0 >> 16)
    return TDMDescriptor2D(
        dgroup0=desc.dgroup0,
        dgroup1=Vec.from_elements(lanes, fx.Uint32).ir_value(),
    )


def clamp_tensor_descriptor_2d_inner_extent(
    desc: TDMDescriptor2D, bound, predicate=None
) -> TDMDescriptor2D:
    """Limit a 2-D load after advancing its global address along dim0."""
    if predicate is not None:
        g1 = Vec(desc.dgroup1)
        old = (fx.Uint32(g1[_DIM0_LO_SGPR]) >> 16) | (
            (fx.Uint32(g1[_DIM0_HI_SGPR]) & 0xFFFF) << 16
        )
        bound = predicate.select(fx.Int32(bound), fx.Int32(old))
    return _clamp_inner_extent(desc, bound)


def make_tensor_descriptor_2d(
    *args, oob_inner_bound=None, unit_dim1_stride=False, **kwargs
) -> TDMDescriptor2D:
    """``tdm_ops.make_tensor_descriptor_2d`` accepting a Fly ``lds_memref``.

    ``unit_dim1_stride`` sets ``tensor_dim1_stride`` to 1. The 2-D builder leaves
    it zero, and a one-row tensor and tile load with a zero stride hangs the
    data mover.
    """
    with _fly_aware_lds_extraction():
        desc = _tdm_ops.make_tensor_descriptor_2d(*args, **kwargs)
    if unit_dim1_stride:
        desc = _with_unit_dim1_stride(desc)
    if oob_inner_bound is None:
        return desc
    assert (
        kwargs.get("num_warps", 1) == 1
    ), "oob_inner_bound does not subtract a per-warp inner offset"
    assert (
        kwargs.get("global_offset", (0, 0))[1] == 0
    ), "oob_inner_bound is relative to the descriptor start, so inner_off must be 0"
    return _clamp_inner_extent(desc, oob_inner_bound)


@dsl_loc_tracing
def update_tensor_descriptor_2d_lds_addr(
    desc: TDMDescriptor2D,
    new_lds_addr,
) -> TDMDescriptor2D:
    """Return a 2-D descriptor with its LDS address replaced."""
    g0 = Vec(desc.dgroup0)
    return TDMDescriptor2D(
        dgroup0=Vec.from_elements(
            [g0[0], new_lds_addr, g0[2], g0[3]], fx.Int32
        ).ir_value(),
        dgroup1=desc.dgroup1,
    )


@dsl_loc_tracing
def update_tensor_descriptor_2d_pred(desc: TDMDescriptor2D, pred) -> TDMDescriptor2D:
    """Enable one wave's TDM load only when its panel needs refilling."""
    g0 = Vec(desc.dgroup0)
    return TDMDescriptor2D(
        dgroup0=Vec.from_elements([pred, g0[1], g0[2], g0[3]], fx.Int32).ir_value(),
        dgroup1=desc.dgroup1,
    )


_TILE_DIM2_SGPR = 4  # GROUP1 sgpr4[31:16] holds tile_dim2[15:0]
_DIM1_STRIDE_HI_SGPR = 7  # GROUP1 sgpr7[31:0]  holds tensor_dim1_stride[47:16]


@dsl_loc_tracing
def with_dim2(
    desc: TDMDescriptor2D,
    tile_dim2: int,
    dim2_stride,
) -> TDMDescriptor2D:
    """Attach a 3rd dimension (``tile_dim2`` slices separated by ``dim2_stride``
    bytes) to a 2-D descriptor for :func:`tensor_load_3d`."""
    g1 = Vec(desc.dgroup1)
    lanes = [fx.Uint32(g1[i]) for i in range(8)]
    s64 = fx.Uint64(dim2_stride)
    s_lo16 = fx.Uint32(s64 & fx.Uint64(0xFFFF))
    s_hi32 = fx.Uint32((s64 >> fx.Uint64(16)) & fx.Uint64(0xFFFFFFFF))
    lanes[_TILE_DIM2_SGPR] = (lanes[_TILE_DIM2_SGPR] & fx.Uint32(0xFFFF)) | fx.Uint32(
        (tile_dim2 & 0xFFFF) << 16
    )
    lanes[_DIM1_STRIDE_LO_SGPR] = (lanes[_DIM1_STRIDE_LO_SGPR] & fx.Uint32(0xFFFF)) | (
        s_lo16 << 16
    )
    lanes[_DIM1_STRIDE_HI_SGPR] = s_hi32
    return TDMDescriptor2D(
        dgroup0=desc.dgroup0,
        dgroup1=Vec.from_elements(lanes, fx.Uint32).ir_value(),
    )


@dsl_loc_tracing
def tensor_load_3d(
    desc: TDMDescriptor2D,
    tensor_dim2,
    cache_policy: int = 0,
) -> None:
    """Issue a 3-D TDM async load (Global -> LDS); ``tensor_dim2 == 0`` acts as 2-D."""
    z = fx.Int32(0)
    dg2 = Vec.from_elements([fx.Int32(tensor_dim2), z, z, z], fx.Int32).ir_value()
    dg3 = as_ir_value(_tdm_ops._zero_dgroup_v4i32())
    dg4 = as_ir_value(_tdm_ops._zero_dgroup_v8i32())
    rocdl.tensor_load_to_lds(
        as_ir_value(desc.dgroup0),
        as_ir_value(desc.dgroup1),
        dg2,
        dg3,
        dg4,
        cache_policy=_tdm_ops._cache_policy_attr(cache_policy),
    )
