# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Layout-based TDM, WMMA and cluster publication for complete BF16 PS MHC."""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import range_constexpr
from flydsl.expr.rocdl import cluster
from flydsl.expr.typing import T
TILE = 64
SPLIT_K = 320
PAD = 8
RES_ROW_BF16 = SPLIT_K + SPLIT_K // 64 * PAD
FN_STREAM_BF16 = 10 * 1024
FN_BYTES = 4 * FN_STREAM_BF16 * 2
RES_STREAM_BF16 = TILE * RES_ROW_BF16
RES_OFFSET_BF16 = FN_BYTES // 2
TOTALS_BYTE_OFFSET = FN_BYTES + 4 * RES_STREAM_BF16 * 2
PS_LDS_BYTES = TOTALS_BYTE_OFFSET + TILE * 32 * 4

def load_published_ps_partial(partials, offset):
    # LLVM SIDefines.h CPol::SCOPE_SE = 1 << 3 (8); bits [2:0]
    # are temporal hints. CDNA5 ISA 4.1.1: SE scope consumes shared
    # publication directly, as main's buffer_load scope:SCOPE_SE does.
    # BufferCopy is the typed FlyDSL memory API; no ISA text is emitted.
    source = fx.Tensor(fx.make_view(fx.add_offset(fx.get_iter(partials), offset),
                                   fx.make_layout(1, 1)))
    result = fx.make_rmem_tensor(1, fx.Float32)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(cache_modifier=8), fx.Float32)
    fx.copy(atom, source, result)
    return result.load()[0]


def store_ps_workspace_vector(partials, offset, values):
    # Main's four projection stores use SCOPE_SE. CDNA5 ISA 4.1.1
    # acknowledges completion at that scope. Keep the release/join below.
    destination = fx.Tensor(fx.make_view(
        fx.add_offset(fx.get_iter(partials), offset), fx.make_layout(4, 1)))
    source = fx.make_rmem_tensor(4, fx.Float32)
    source.store(values)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_modifier=8), fx.Float32)
    fx.copy(atom, source, destination)


def store_ps_workspace_scalar(partials, offset, value):
    # The native SQC store uses the same SE scope and a four-byte value.
    destination = fx.Tensor(fx.make_view(
        fx.add_offset(fx.get_iter(partials), offset), fx.make_layout(1, 1)))
    source = fx.make_rmem_tensor(1, fx.Float32)
    source.store(fx.Vector.from_elements([value], fx.Float32))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(cache_modifier=8), fx.Float32)
    fx.copy(atom, source, destination)


def store_ps_layer_output(output, offset, words):
    # CDNA5 ISA 4.1.1: SE scope (8) plus TH_STORE_NT_WB (7).
    # Native main uses this policy for the same packed BF16 layer input.
    destination = fx.Tensor(fx.make_view(
        fx.add_offset(fx.get_iter(output), offset), fx.make_layout(4, 1)))
    source = fx.make_rmem_tensor(4, fx.Uint32)
    source.store(words)
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(cache_modifier=15), fx.Uint32)
    fx.copy(atom, source, destination)


def native_publication_join():
    fx.memory_fence(syncscope='cluster', ordering=fx.AtomicOrdering.Release)
    cluster.cluster_barrier()
    # Hardware acquire is supplied by every subsequent workspace
    # load's explicit SE scope; retain compiler ordering at the join.
    fx.memory_fence(syncscope='singlethread', ordering=fx.AtomicOrdering.Acquire)

def _transfer(source, arena, destination_bf16, shape, destination_stride):
    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(fx.rocdl.TensorLoad(cache_modifier=0), source, fx.make_layout(shape, destination_stride), shape, num_warps=1)
    rest = (0,) * (len(shape) - 1) + (None,)
    coordinates = fx.zipped_divide(coordinates, shape)[None, rest]
    destination = fx.Tensor(fx.make_view(fx.add_offset(fx.recast_iter(fx.BFloat16, fx.get_iter(arena)), destination_bf16), fx.make_layout((shape, 1), (destination_stride, shape[0] * destination_stride[0]))))
    local, global_tile = fx.rocdl.cdna5.tdm_partition(atom, fx.Int32(0), fx.make_layout(1, 1), destination, coordinates)
    fx.copy(atom, global_tile[None, 0], local[None, 0])

def issue_actual_ps_fn(packed, arena, split, wave):
    pointer = fx.add_offset(fx.recast_iter(fx.BFloat16, fx.get_iter(packed)), split * 10 * 6144 + wave * 1536)
    # Packed global rows retain all 1536 values; only principal 1024
    # values enter LDS, since the final 512 are cached directly.
    source = fx.Tensor(fx.make_view(pointer, fx.make_layout((10, 1024), (6144, 1))))
    _transfer(source, arena, wave * FN_STREAM_BF16, (10, 1024), (1024, 1))

def prepare_persistent_ps_residual(residual, arena, split, wave):
    pointer = fx.add_offset(fx.get_iter(residual), wave * 5120 + split * SPLIT_K)
    source = fx.Tensor(fx.make_view(pointer, fx.make_layout(
        (3072, SPLIT_K // 64, 64), (20480, 64, 1))))
    shape = (TILE, SPLIT_K // 64, 64)
    stride = (RES_ROW_BF16, 64 + PAD, 1)
    atom, coordinates = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(cache_modifier=0), source,
        fx.make_layout(shape, stride), shape, num_warps=1)
    coordinates = fx.zipped_divide(coordinates, shape)[None, (None, 0, 0)]
    destination = fx.Tensor(fx.make_view(fx.add_offset(
        fx.recast_iter(fx.BFloat16, fx.get_iter(arena)),
        RES_OFFSET_BF16 + wave * RES_STREAM_BF16),
        fx.make_layout((shape, 1), (stride, TILE * RES_ROW_BF16))))
    local, tiles = fx.rocdl.cdna5.tdm_partition(
        atom, fx.Int32(0), fx.make_layout(1, 1), destination, coordinates)
    return atom, local, tiles

def _fragment16(pointer, address, second_offset):
    first = fx.add_offset(pointer, address).load(T.vec(8, T.bf16))
    second = fx.add_offset(pointer, address + second_offset).load(T.vec(8, T.bf16))
    return first.shuffle(second, list(range(16)))

def load_native_ps_b_main(arena, source, lane, k):
    bf16 = fx.recast_iter(fx.BFloat16, fx.get_iter(arena))
    address = source * FN_STREAM_BF16 + k * 1024 + lane * 8
    return (_fragment16(bf16, address, 256),
            _fragment16(bf16, address + 512, 256))

def load_native_ps_b_tail(packed, split, source, lane, k):
    # Two aligned buffer transactions preserve all sixteen packed BF16s.
    address = (split * 61440 + source * 1536 + k * 6144 + lane * 8 + 1024) // 2
    first = fx.add_offset(fx.get_iter(packed), address).load(T.vec(4, T.i32)).bitcast(fx.BFloat16)
    second = fx.add_offset(fx.get_iter(packed), address + 128).load(T.vec(4, T.i32)).bitcast(fx.BFloat16)
    return first.shuffle(second, list(range(16)))

def _wmma(a, b, c):
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    fa = fx.make_rmem_tensor(16, fx.BFloat16)
    fb = fx.make_rmem_tensor(16, fx.BFloat16)
    fc = fx.make_rmem_tensor(8, fx.Float32)
    fa.store(a)
    fb.store(b)
    fc.store(c)
    fx.gemm(atom, fc, fa, fb, fc)
    return fc.load()

def native_ps_three_wmma(a, b_hi, b_lo, b_tail, c_main, c_tail):
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 32, fx.BFloat16, fx.Float32))
    fa = fx.make_rmem_tensor(16, fx.BFloat16)
    fb = fx.make_rmem_tensor(16, fx.BFloat16)
    main = fx.make_rmem_tensor(8, fx.Float32)
    tail = fx.make_rmem_tensor(8, fx.Float32)
    fa.store(a)
    main.store(c_main)
    tail.store(c_tail)
    fb.store(b_hi)
    fx.gemm(atom, main, fa, fb, main)
    # Tail has no dependency on the hi/lo accumulator chain.
    fb.store(b_lo)
    fx.gemm(atom, main, fa, fb, main)
    fb.store(b_tail)
    fx.gemm(atom, tail, fa, fb, tail)
    return (main.load(), tail.load())

def native_ps_tail_merge(c_tail):
    partner = fx.Vector.from_elements([c_tail[e].shuffle_xor(8, 32) for e in range_constexpr(8)], fx.Float32)
    return c_tail + partner

@flyc.jit
def store_native_ps_projection(arena: fx.Tensor, c_main: fx.Vector, c_tail: fx.Vector, wave: fx.Int32, lane: fx.Int32):
    f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
    first_row = wave * 16 + lane // 16 * 8
    column = lane % 16
    for e in range_constexpr(8):
        address = TOTALS_BYTE_OFFSET // 4 + (first_row + e) * 32 + column
        fx.add_offset(f32, address).store(c_main[e])
        if lane & 8 == 0:
            fx.add_offset(f32, address + 16).store(c_tail[e])

@flyc.jit
def store_native_ps_reserved(arena: fx.Tensor, square0: fx.Float32, square1: fx.Float32, wave: fx.Int32, lane: fx.Int32):
    if lane < 16:
        f32 = fx.recast_iter(fx.Float32, fx.get_iter(arena))
        address = TOTALS_BYTE_OFFSET // 4 + (wave * 16 + lane) * 32 + 24
        fx.add_offset(f32, address).store(square0)
        fx.add_offset(f32, address + 1).store(square1)
        for e in range_constexpr(6):
            fx.add_offset(f32, address + 2 + e).store(fx.Float32(0.0))
