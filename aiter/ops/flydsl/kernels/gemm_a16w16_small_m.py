# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Small-M A16W16 GEMM, the FlyDSL hgemm policies ``smw`` and ``smbm``.

    C[m, n] = A[m, k] @ B[n, k]^T,  bf16 in and out, fp32 accumulate, 1 <= m <= 5

A decode GEMM of one to five rows reads its weight exactly once, so the cost is
streaming B. The 16x16x32 MFMA tile kernels of the other policies stage B in LDS
and compute at least 16 rows; these two read B straight from global memory into
registers, compile for the exact M and run on gfx942 and gfx950.

* ``smw`` (wave): one wavefront owns ``block_m`` rows x ``block_n`` columns of C,
  with no LDS and no MFMA. Each of its 64 lanes takes ``block_k`` elements of K
  per step, multiplies them with ``v_dot2_f32_bf16`` (gfx950) or FP32 FMAs
  (gfx942: scalar, or packed with ``_ctp``), and the lanes are summed with DPP
  (or ``ds_bpermute`` with ``_rbp``). ``stages`` is the number of K tiles loaded
  before they are accumulated (0 and 1 build the same kernel).
  Name fields: t<block_m>x<block_n>x<block_k>x<stages>_ks1_w1x1x1_gm0.
* ``smbm`` (block MFMA): a workgroup of ``n_waves`` waves, each owning
  ``block_n`` columns, runs the 4x4x4 BF16 MFMA as a 256-wide K-split dot
  engine: B is loaded ``block_k`` elements per lane, ``k_waves * stages``
  chunks in flight. A is read directly or staged once in LDS (``_lds``); with
  ``_pn`` the grid is capped at ``group_m`` workgroups per CU, which loop over N.
  Name fields: t4x<block_n>x<block_k>x<stages>_ks1_w1x<n_waves>x<k_waves>_gm<group_m>.

``_eu<n>`` sets the waves-per-EU hint (0: none) and ``_bnt`` loads B
non-temporal. A may be a column slice of a wider activation (a row stride of at
least K, unit column stride) and is read in place by a variant compiled with the
row stride a run-time value; B and C are packed row-major.
"""

import functools
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, T

from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_gfx_runtime,
    get_lds_capacity_bytes,
)

from .tensor_shim import _run_compiled

SMALL_M_WAVE_POLICY = "smw"
SMALL_M_BLOCK_MFMA_POLICY = "smbm"
SMALL_M_POLICIES = (SMALL_M_WAVE_POLICY, SMALL_M_BLOCK_MFMA_POLICY)
SMALL_M_ARCHS = ("gfx942", "gfx950")
# The kernels are compiled for an exact M of 1 to SMALL_M_MAX_M.
SMALL_M_MAX_M = 5

WAVE_SIZE = 64
MFMA_K = 4
BF16_BYTES = 2
CACHE_POLICY_NON_TEMPORAL = 0x2
# smw contraction, the name field _ct<code>: "" v_dot2 (gfx950), "s" scalar FP32
# FMA, "p" packed FP32 FMA (gfx942).
CONTRACTION_DOT2 = ""
CONTRACTION_SCALAR = "s"
CONTRACTION_PACKED = "p"
_DEFAULT_STREAM = fx.Stream(None)


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def block_mfma_staged_k(k: int) -> int:
    """Row length of A in LDS: K padded so that the tail MFMA reads zeros."""
    padded = k + (MFMA_K if k % (WAVE_SIZE * MFMA_K) else 0)
    return (padded + 7) // 8 * 8


def block_mfma_persistent_grid(
    n: int, n_waves: int, block_n: int, group_m: int, num_cus: int
) -> tuple[int, int]:
    """Workgroups and N turns of a persistent smbm grid capped at group_m per CU."""
    logical_workgroups = _ceil_div(n, n_waves * block_n)
    grid_workgroups = min(logical_workgroups, num_cus * group_m)
    return grid_workgroups, _ceil_div(logical_workgroups, grid_workgroups)


def small_m_name_error(config: dict, arch: str) -> str | None:
    """Why the hgemm ``config`` is not a small-M kernel on ``arch``, or None.

    Checks the fields alone; :func:`small_m_config_error` adds the shape."""
    if arch not in SMALL_M_ARCHS:
        return f"small-M policies run on gfx942 and gfx950, not {arch}"
    if config.get("split_k", 1) != 1 or config.get("k_stagger", 0):
        return "small-M policies take neither split-K nor K-stagger"
    if config.get("use_half_tile_interleaved"):
        return "small-M policies have no half-tile mode"
    if config.get("m_waves", 1) != 1:
        return "small-M policies take m_waves=1"
    policy = config.get("policy")
    stages = config["stages"]
    waves_per_eu = config.get("waves_per_eu")
    if policy == SMALL_M_WAVE_POLICY:
        if (config["n_waves"], config["k_waves"], config["group_m"]) != (1, 1, 0):
            return "the smw policy is one wave: w1x1x1, gm0"
        if config.get("a_lds") or config.get("persistent_n"):
            return "the smw policy reads A directly and is not persistent"
        contraction = config.get("contraction", CONTRACTION_DOT2)
        if (arch == "gfx950") != (
            contraction == CONTRACTION_DOT2
        ) or contraction not in (
            CONTRACTION_DOT2,
            CONTRACTION_SCALAR,
            CONTRACTION_PACKED,
        ):
            return (
                "smw contracts with v_dot2 on gfx950, scalar or packed FP32 on gfx942"
            )
        if config["block_n"] not in (1, 2, 4):
            return "smw block_n must be 1, 2, or 4"
        if config["block_k"] not in (2, 4, 8):
            return "smw block_k must be 2, 4, or 8"
        if stages not in ((0, 1, 2) if arch == "gfx950" else (0, 1)):
            return "smw stages must be 0 or 1, or 2 on gfx950"
        if waves_per_eu not in (1, 2, 4):
            return "smw waves_per_eu must be 1, 2, or 4"
        return None
    if policy == SMALL_M_BLOCK_MFMA_POLICY:
        if config["block_m"] != MFMA_K:
            return "the smbm policy is t4x...: the M of the 4x4x4 MFMA"
        if config.get("reduction_bpermute") or config.get("contraction", ""):
            return "the smbm policy has no reduction or contraction mode"
        if config["n_waves"] not in (4, 8, 12, 16):
            return "smbm n_waves must be 4, 8, 12, or 16"
        if config["block_n"] not in (1, 2, 4):
            return "smbm block_n must be 1, 2, or 4"
        if config["block_k"] not in (4, 8):
            return "smbm block_k must be 4 or 8"
        if config["k_waves"] not in (1, 2):
            return "smbm k_waves must be 1 or 2"
        if stages not in ((1, 2) if arch == "gfx950" else (1,)):
            return "smbm stages must be 1, or 2 on gfx950"
        if config.get("persistent_n"):
            if not config.get("a_lds"):
                return "a persistent smbm reuses A over N, so it stages A in LDS"
            if config["group_m"] not in (1, 2, 4):
                return "smbm group_m must be 1, 2, or 4"
        elif config["group_m"] != 1:
            return "smbm group_m caps a persistent grid only"
        if waves_per_eu not in (0, 1, 2, 4):
            return "smbm waves_per_eu must be 0, 1, 2, or 4"
        return None
    return f"not a small-M policy: {policy!r}"


def small_m_config_error(m: int, n: int, k: int, arch: str, config: dict) -> str | None:
    """Why ``(M, N, K, config)`` cannot run on the small-M kernels of ``arch``, or None."""
    if not 1 <= m <= SMALL_M_MAX_M:
        return f"small-M policies compile an exact M in [1, {SMALL_M_MAX_M}]"
    if n <= 0 or k <= 0:
        return "N and K must be positive"
    error = small_m_name_error(config, arch)
    if error is not None:
        return error
    if config["policy"] == SMALL_M_WAVE_POLICY:
        if m % config["block_m"]:
            return f"smw block_m={config['block_m']} must divide M={m}"
        if n % config["block_n"]:
            return f"smw block_n={config['block_n']} must divide N={n}"
        if not config.get("reduction_bpermute") and k % config["block_k"]:
            return "the DPP reduction needs K divisible by block_k"
        return None
    if config.get("a_lds"):
        required = m * block_mfma_staged_k(k) * BF16_BYTES
        if required > get_lds_capacity_bytes(arch):
            return f"A in LDS needs {required} bytes, more than {arch} has"
    return None


def small_m_layout_supported(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> bool:
    """Whether the operands' layouts are ones the small-M kernels accept.

    A row-major with a unit column stride (any row stride of at least K), B and
    ``out`` packed, bias contiguous and of A's dtype. A tuned row is chosen
    from shape and dtype alone, so a caller uses this to fall back instead of
    raising on other layouts.
    """
    if a.dim() != 2 or b.dim() != 2:
        return False
    m, k = a.shape
    if a.stride(1) != 1 or (m > 1 and a.stride(0) < k):
        return False
    if b.stride() != (k, 1):
        return False
    if bias is not None and (not bias.is_contiguous() or bias.dtype != a.dtype):
        return False
    return out is None or out.stride() == (b.shape[0], 1)


# Layout, address, and data-movement helpers.
def _unused_tensor_arg(value, placeholder):
    """FlyDSL kernel tensor slots cannot be None; use ``placeholder`` when unused."""
    return placeholder if value is None else value


def _make_buffer_matrix(tensor, rows: int, columns: int, row_stride=None):
    """Buffer-backed ``rows x columns`` view of a row-major tensor.

    ``row_stride`` is the distance between rows in elements, a runtime value for
    an activation that is a slice of a wider tensor. Callers that pass it address
    the view with an explicit row stride; the layout below only fixes the shape.
    """
    if row_stride is None:
        num_records_bytes = rows * columns * BF16_BYTES
    else:
        # Bytes from the first to the last element of the strided matrix.
        num_records_bytes = (
            fx.Int64(fx.Int32(row_stride)) * fx.Int64(rows - 1) + fx.Int64(columns)
        ) * fx.Int64(BF16_BYTES)
    buffer = fx.rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=num_records_bytes
    )
    return fx.make_view(
        fx.get_iter(buffer), fx.make_layout((rows, columns), (columns, 1))
    )


def _make_buffer_vector(tensor, length: int):
    buffer = fx.rocdl.make_buffer_tensor(
        tensor, max_size=False, num_records_bytes=length * BF16_BYTES
    )
    return fx.make_view(fx.get_iter(buffer), fx.make_layout(length, 1))


def _make_vector_view(tensor, row, column, row_stride: int, width: int):
    # FlyDSL 0.3.0 crd2idx normalizes dynamic coordinates. These coordinates
    # are already proven in bounds, so keep the physical offset explicit at
    # this address-generation boundary.
    element = fx.Int32(row) * fx.Int32(row_stride) + fx.Int32(column)
    pointer = fx.add_offset(fx.get_iter(tensor), fx.make_int_tuple(element))
    return fx.make_view(pointer, fx.make_layout(width, 1))


def _buffer_load_cached(tensor, row, column, row_stride: int, width: int, cache):
    # A plain view load cannot carry a cache policy; the buffer copy atom can.
    # The kernels build their tensors with _make_buffer_matrix, so the view is
    # already buffer-backed.
    atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy(width * tensor.dtype.width, cache), tensor.dtype
    )
    registers = fx.make_rmem_tensor(fx.make_layout(width, 1), tensor.dtype)
    fx.copy(atom, _make_vector_view(tensor, row, column, row_stride, width), registers)
    return registers.load()


def _load_vector(tensor, row, column, row_stride: int, width: int, cache: int = 0):
    if cache:
        return _buffer_load_cached(tensor, row, column, row_stride, width, cache)
    return _make_vector_view(tensor, row, column, row_stride, width).load()


def _load_scalar(tensor, row, column, row_stride: int, cache: int = 0):
    if cache:
        return _buffer_load_cached(tensor, row, column, row_stride, 1, cache)[0]
    element = fx.Int32(row) * fx.Int32(row_stride) + fx.Int32(column)
    pointer = fx.add_offset(fx.get_iter(tensor), fx.make_int_tuple(element))
    return fx.make_view(pointer, fx.make_layout(1, 1))[0]


def _wave_lane_coordinates(thread_id, waves: int):
    return fx.idx2crd(
        thread_id, fx.make_layout((waves, WAVE_SIZE), (WAVE_SIZE, 1))
    ).unpack()


def _padded_row_coordinates(slot, rows: int, values_per_row: int):
    """Map a cooperative slot to a padded physical row and row-local value.

    The physical row mode is power-of-two padded so FlyDSL's coordinate
    normalization lowers to a mask instead of integer remainder. The staging
    predicate limits slots to the logical ``rows`` and leaves padded rows
    unreachable.
    """
    return fx.idx2crd(
        slot,
        fx.make_layout(
            (1 << (rows - 1).bit_length(), values_per_row), (values_per_row, 1)
        ),
    ).unpack()


def _k_element(chunk, lane, value, chunks: int, width: int):
    return fx.Int32(
        fx.get_scalar(
            fx.crd2idx(
                (chunk, lane, value),
                fx.make_layout(
                    (chunks, WAVE_SIZE, width), (WAVE_SIZE * width, width, 1)
                ),
            )
        )
    )


def _masked_bf16_vector(
    tensor, row, column_base, width: int, row_size: int, cache: int = 0, row_stride=None
):
    """Load a compile-time BF16 vector with safe N/K tail masking.

    ``row_size`` bounds the columns; ``row_stride`` (default ``row_size``) is the
    distance between rows in elements.
    """
    row_stride = row_size if row_stride is None else row_stride
    zero = fx.BFloat16(0.0)
    values = []
    for offset in range_constexpr(width):
        column = column_base + fx.Int32(offset)
        valid = column < fx.Int32(row_size)
        safe_column = valid.select(column, fx.Int32(0))
        loaded = _load_scalar(tensor, row, safe_column, row_stride, cache)
        values.append(valid.select(loaded, zero))
    return fx.Vector.from_elements(values, fx.BFloat16)


# Numeric, DPP, and MFMA helpers.
def _pack_bf16x2(lo, hi):
    # Element 0 lands in the low half of the i32, matching lo | hi << 16.
    return fx.Vector.from_elements([lo, hi], fx.BFloat16).bitcast(fx.Int32)[0]


def _bf16x2(packed):
    return fx.Vector.from_elements([packed], fx.Int32).bitcast(fx.BFloat16)


def _prepare_pair(packed, contraction: str):
    if contraction == CONTRACTION_DOT2:
        return packed
    # bf16 -> f32 is exact: the bf16 bits become the high half of the f32.
    pair = _bf16x2(packed)
    expanded = pair[0].to(fx.Float32), pair[1].to(fx.Float32)
    if contraction == CONTRACTION_PACKED:
        return fx.Vector.from_elements(list(expanded), fx.Float32)
    return expanded


def _zero_wave_accumulator(contraction: str):
    if contraction == CONTRACTION_PACKED:
        return fx.Vector.filled(2, 0.0, fx.Float32)
    return fx.Float32(0.0)


def _contract_pair(accumulator, a_pair, b_pair, contraction: str):
    if contraction == CONTRACTION_DOT2:
        return fx.Float32(
            fx.rocdl.fdot2_f32_bf16_(
                T.f32,
                _bf16x2(a_pair).ir_value(),
                _bf16x2(b_pair).ir_value(),
                fx.Float32(accumulator).ir_value(),
            )
        )
    if contraction == CONTRACTION_PACKED:
        return fx.fma(fx.Vector(a_pair), fx.Vector(b_pair), fx.Vector(accumulator))
    accumulator = fx.fma(a_pair[0], b_pair[0], fx.Float32(accumulator))
    return fx.fma(a_pair[1], b_pair[1], accumulator)


def _dpp_move_f32(value, control: int):
    value = fx.Float32(value).ir_value()
    return fx.rocdl.update_dpp(T.f32, value, value, control, 0xF, 0xF, True)


# DPP controls: row_shr:n is 0x110 + n, row_bcast:15 is 0x142, row_bcast:31 is 0x143.
DPP_ROW_SHR = 0x110
DPP_ROW_BCAST15 = 0x142
DPP_ROW_BCAST31 = 0x143


def _dpp_add_f32(value, control: int):
    # bound_ctrl makes lanes without a source read zero, so they keep their value.
    # A zero old value (rather than the value itself) measured faster on small
    # K=128 rows; the result is bitwise the same.
    value = fx.Float32(value)
    moved = fx.rocdl.update_dpp(
        T.f32, fx.Float32(0.0).ir_value(), value.ir_value(), control, 0xF, 0xF, True
    )
    return value + fx.Float32(moved)


def _wavefront_reduce_sum_f32(value):
    for shift in (8, 4, 2, 1):
        value = _dpp_add_f32(value, DPP_ROW_SHR + shift)
    value = _dpp_add_f32(value, DPP_ROW_BCAST15)
    return _dpp_add_f32(value, DPP_ROW_BCAST31)


def _bpermute_reduce_sum_f32(value, lane):
    value = fx.Float32(value)
    for stage in range_constexpr(6):
        partner = lane ^ fx.Int32(1 << stage)
        peer_i32 = fx.rocdl.ds_bpermute(
            T.i32, partner * fx.Int32(4), value.bitcast(fx.Int32).ir_value()
        )
        value = value + fx.Int32(peer_i32).bitcast(fx.Float32)
    return value


def _reduce_wave_accumulator(accumulator, lane, contraction: str, bpermute: bool):
    reduce = (
        (lambda value: _bpermute_reduce_sum_f32(value, lane))
        if bpermute
        else _wavefront_reduce_sum_f32
    )
    if contraction != CONTRACTION_PACKED:
        return reduce(accumulator)
    lo = reduce(fx.Vector(accumulator)[0])
    hi = reduce(fx.Vector(accumulator)[1])
    return fx.Float32(lo) + fx.Float32(hi)


def _convert_bf16(value):
    # Round to nearest even. An explicit rounding_mode lowers to
    # constrained.fptrunc, which aborts AMDGPU ISA translation; .to() is RNE.
    return fx.Float32(value).to(fx.BFloat16)


def _mfma_4x4x4_bf16(a_fragment, b_fragment, accumulator):
    # Kept as the rocdl call: FlyDSL's CDNA3 MMA atom has no 4x4 bf16 entry. It
    # sizes operands as M * K / 64, which is zero for 4x4x4, and aborts in MLIR.
    a_i16 = fx.Vector(a_fragment).bitcast(fx.Int16)
    b_i16 = fx.Vector(b_fragment).bitcast(fx.Int16)
    return fx.rocdl.mfma_f32_4x4x4bf16_1k_(
        T.vec(4, T.f32),
        a_i16.ir_value(),
        b_i16.ir_value(),
        fx.Vector(accumulator).ir_value(),
        0,
        0,
        fx.rocdl._blgp_attr(0),
    )


def _bf16x4_slice(fragment, fragment_index: int):
    # fx has no extract_strided_slice; a shuffle with a contiguous mask is the
    # same lane selection.
    vec = fx.Vector(fragment)
    base = fragment_index * MFMA_K
    return vec.shuffle(vec, list(range(base, base + MFMA_K)))


def _reduce_mfma_scalar(accumulator):
    components = [fx.Vector(accumulator)[i] for i in range_constexpr(4)]
    result = fx.Float32(components[0])
    result = result + fx.Float32(_dpp_move_f32(components[1], 0x101))
    result = result + fx.Float32(_dpp_move_f32(components[2], 0x102))
    result = result + fx.Float32(_dpp_move_f32(components[3], 0x103))
    result = result + fx.Float32(_dpp_move_f32(result, 0x104))
    result = result + fx.Float32(_dpp_move_f32(result, 0x108))
    result = _dpp_move_f32(result, 0x11F)
    result = fx.Float32(result) + fx.Float32(_dpp_move_f32(result, 0x142))
    return result + fx.Float32(_dpp_move_f32(result, 0x143))


def _kernel_name(policy, m, n, k, arch, fields, has_bias, strided_a) -> str:
    """The compiled kernel's name and cache tag: the hgemm fields with M, N, K."""
    return (
        f"flydsl_small_m_{policy}_{arch}_m{m}_n{n}_k{k}_{fields}"
        + ("_bias" if has_bias else "")
        + ("_sA" if strided_a else "")
    )


def _make_launcher(launch, has_bias: bool, cache_tag: str):
    def launcher(A, B, C, bias=None, stream=_DEFAULT_STREAM):
        if has_bias != (bias is not None):
            raise ValueError(
                f"this small-M kernel was compiled {'with' if has_bias else 'without'} bias"
            )
        return _run_compiled(
            launch,
            A,
            B,
            C,
            _unused_tensor_arg(bias, B),
            cache_tag,
            stream,
            # A compiled handle is bound to the device it was loaded on.
            specialization_key=A.device,
        )

    return launcher


# smw: one wave per block_m x block_n tile of C.
def _wave_accumulate(
    accumulators, a_vectors, b_vectors, block_m, block_n, block_k, contraction
):
    for pair in range_constexpr(block_k // 2):
        a_pairs = [
            _prepare_pair(
                _pack_bf16x2(vector[2 * pair], vector[2 * pair + 1]), contraction
            )
            for vector in a_vectors
        ]
        b_pairs = [
            _prepare_pair(
                _pack_bf16x2(vector[2 * pair], vector[2 * pair + 1]), contraction
            )
            for vector in b_vectors
        ]
        for row in range_constexpr(block_m):
            for column in range_constexpr(block_n):
                accumulators[row][column] = _contract_pair(
                    accumulators[row][column],
                    a_pairs[row],
                    b_pairs[column],
                    contraction,
                )
    return accumulators


@functools.lru_cache(maxsize=2048)
def compile_small_m_wave(
    m: int,
    n: int,
    k: int,
    arch: str,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    waves_per_eu: int,
    b_non_temporal: bool,
    reduction_bpermute: bool,
    contraction: str,
    has_bias: bool,
    strided_a: bool,
):
    """Launcher of one exact ``(arch, M, N, K)`` smw kernel.

    ``strided_a`` compiles a variant that reads A's row stride at run time. The
    packed variant keeps the stride a compile-time constant.
    """
    fields = (
        f"t{block_m}x{block_n}x{block_k}x{stages}_eu{waves_per_eu}"
        + ("_bnt" if b_non_temporal else "")
        + ("_rbp" if reduction_bpermute else "")
        + (f"_ct{contraction}" if contraction else "")
    )
    kernel_name = _kernel_name(
        SMALL_M_WAVE_POLICY, m, n, k, arch, fields, has_bias, strided_a
    )
    mp, np, kvec = block_m, block_n, block_k
    b_cache = CACHE_POLICY_NON_TEMPORAL if b_non_temporal else 0
    k_tile = WAVE_SIZE * kvec
    full_tiles = k // k_tile
    has_tail = k % k_tile != 0
    # Preserve the proven one-row-wave launch geometry: row groups in X and
    # output columns in Y. Multi-row waves keep columns in X.
    use_column_grid_y = mp == 1
    store_lane = 0 if reduction_bpermute else WAVE_SIZE - 1
    # stages 0 and 1 build the same kernel: load one tile, then accumulate it.
    depth = max(stages, 1)

    @flyc.kernel(name=kernel_name, known_block_size=[WAVE_SIZE, 1, 1])
    def wave_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, BIAS: fx.Tensor):
        _, lane = _wave_lane_coordinates(gpu.thread_idx.x, 1)
        column_block = gpu.block_idx.y if use_column_grid_y else gpu.block_idx.x
        row_block = gpu.block_idx.x if use_column_grid_y else gpu.block_idx.y
        column_owner_layout = fx.make_layout((n // np, np), (np, 1))
        row_owner_layout = fx.make_layout((m // mp, mp), (mp, 1))
        row_base = fx.Int32(
            fx.get_scalar(fx.crd2idx((row_block, fx.Int32(0)), row_owner_layout))
        )
        a_row_stride = fx.Int32(fx.get_scalar(A.stride[0])) if strided_a else k
        a_global = _make_buffer_matrix(A, m, k, a_row_stride if strided_a else None)
        b_global = _make_buffer_matrix(B, n, k)
        c_global = _make_buffer_matrix(C, m, n)
        if const_expr(has_bias):
            bias_global = _make_buffer_vector(BIAS, n)
        columns = [
            fx.Int32(
                fx.get_scalar(
                    fx.crd2idx((column_block, fx.Int32(column)), column_owner_layout)
                )
            )
            for column in range_constexpr(np)
        ]
        accumulators = [
            [_zero_wave_accumulator(contraction) for _ in range_constexpr(np)]
            for _ in range_constexpr(mp)
        ]

        for batch in range_constexpr((full_tiles + depth - 1) // depth):
            batch_tiles = min(depth, full_tiles - batch * depth)
            prefetched_a = []
            prefetched_b = []
            for stage in range_constexpr(batch_tiles):
                tile = batch * depth + stage
                k_base = _k_element(fx.Int32(tile), lane, fx.Int32(0), full_tiles, kvec)
                prefetched_a.append(
                    [
                        _load_vector(
                            a_global,
                            row_base + fx.Int32(row),
                            k_base,
                            a_row_stride,
                            kvec,
                        )
                        for row in range_constexpr(mp)
                    ]
                )
                prefetched_b.append(
                    [
                        _load_vector(
                            b_global, columns[column], k_base, k, kvec, b_cache
                        )
                        for column in range_constexpr(np)
                    ]
                )
            for stage in range_constexpr(batch_tiles):
                accumulators = _wave_accumulate(
                    accumulators,
                    prefetched_a[stage],
                    prefetched_b[stage],
                    mp,
                    np,
                    kvec,
                    contraction,
                )

        if has_tail:
            k_base = fx.Int32(full_tiles * k_tile) + _k_element(
                fx.Int32(0), lane, fx.Int32(0), 1, kvec
            )
            a_vectors = [
                _masked_bf16_vector(
                    a_global,
                    row_base + fx.Int32(row),
                    k_base,
                    kvec,
                    k,
                    row_stride=a_row_stride,
                )
                for row in range_constexpr(mp)
            ]
            b_vectors = [
                _masked_bf16_vector(b_global, columns[column], k_base, kvec, k, b_cache)
                for column in range_constexpr(np)
            ]
            accumulators = _wave_accumulate(
                accumulators, a_vectors, b_vectors, mp, np, kvec, contraction
            )

        reduced = [
            [
                _reduce_wave_accumulator(
                    accumulators[row][column], lane, contraction, reduction_bpermute
                )
                for column in range_constexpr(np)
            ]
            for row in range_constexpr(mp)
        ]
        if lane == fx.Int32(store_lane):
            for row in range_constexpr(mp):
                for column in range_constexpr(np):
                    value = reduced[row][column]
                    if const_expr(has_bias):
                        value = fx.Float32(value) + bias_global[columns[column]].to(
                            fx.Float32
                        )
                    c_global[row_base + fx.Int32(row), columns[column]] = _convert_bf16(
                        value
                    )

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        BIAS: fx.Tensor,
        cache_identity: fx.Constexpr[str],
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        wave_kernel(
            A, B, C, BIAS, value_attrs={"rocdl.waves_per_eu": waves_per_eu}
        ).launch(
            grid=(m // mp, n // np, 1) if use_column_grid_y else (n // np, m // mp, 1),
            block=(WAVE_SIZE, 1, 1),
            stream=stream,
        )

    return _make_launcher(launch, has_bias, kernel_name)


# smbm: a workgroup of n_waves waves, each owning block_n columns, on the 4x4x4 MFMA.
@dataclass(frozen=True)
class _BlockGeometry:
    """Compile-time geometry and schedule of one smbm kernel."""

    m: int
    n: int
    k: int
    columns: int
    b_cache: int
    staged_k: int
    width: int
    full_chunks: int
    tail_tiles: int
    schedule_depth: int
    schedule_batches: int
    use_lds: bool


def _block_accumulate(accumulators, a_vectors, b_vectors, *, m, columns, width):
    for fragment in range_constexpr(width // MFMA_K):
        for column in range_constexpr(columns):
            b_fragment = _bf16x4_slice(b_vectors[column], fragment)
            for row in range_constexpr(m):
                accumulators[row][column] = _mfma_4x4x4_bf16(
                    _bf16x4_slice(a_vectors[row], fragment),
                    b_fragment,
                    accumulators[row][column],
                )
    return accumulators


def _load_tail_a_vectors(*, g: _BlockGeometry, a_global, a_smem, k_base, a_stride):
    if g.use_lds:
        values = []
        for row in range_constexpr(g.m):
            valid = k_base < fx.Int32(g.k)
            safe_k = valid.select(k_base, fx.Int32(g.k))
            values.append(
                _load_vector(a_smem, fx.Int32(row), safe_k, g.staged_k, MFMA_K)
            )
        return values
    return [
        _masked_bf16_vector(
            a_global, fx.Int32(row), k_base, MFMA_K, g.k, row_stride=a_stride
        )
        for row in range_constexpr(g.m)
    ]


def _compute_column_tile(
    *, g: _BlockGeometry, a_global, a_smem, b_global, column_base, lane, a_stride
):
    """Compute one N tile of a wave and return the values for guarded stores."""
    logical_columns = [
        column_base + fx.Int32(column) for column in range_constexpr(g.columns)
    ]
    safe_columns = []
    for column in range_constexpr(g.columns):
        column_coord = logical_columns[column]
        valid = column_coord < fx.Int32(g.n)
        safe_columns.append(valid.select(column_coord, fx.Int32(0)))
    accumulator_zero = fx.Vector.filled(4, 0.0, fx.Float32)
    accumulators = [
        [accumulator_zero for _ in range_constexpr(g.columns)]
        for _ in range_constexpr(g.m)
    ]
    for batch in range_constexpr(g.schedule_batches):
        chunks = min(g.schedule_depth, g.full_chunks - batch * g.schedule_depth)
        prefetched_a = []
        prefetched_b = []
        for stage in range_constexpr(chunks):
            chunk = batch * g.schedule_depth + stage
            k_base = _k_element(
                fx.Int32(chunk), lane, fx.Int32(0), g.full_chunks, g.width
            )
            prefetched_a.append(
                [
                    _load_vector(
                        a_smem if g.use_lds else a_global,
                        fx.Int32(row),
                        k_base,
                        g.staged_k if g.use_lds else a_stride,
                        g.width,
                    )
                    for row in range_constexpr(g.m)
                ]
            )
            prefetched_b.append(
                [
                    _load_vector(
                        b_global, safe_columns[column], k_base, g.k, g.width, g.b_cache
                    )
                    for column in range_constexpr(g.columns)
                ]
            )
        for stage in range_constexpr(chunks):
            accumulators = _block_accumulate(
                accumulators,
                prefetched_a[stage],
                prefetched_b[stage],
                m=g.m,
                columns=g.columns,
                width=g.width,
            )

    for tail in range_constexpr(g.tail_tiles):
        k_base = fx.Int32(g.full_chunks * WAVE_SIZE * g.width) + _k_element(
            fx.Int32(tail), lane, fx.Int32(0), g.tail_tiles, MFMA_K
        )
        a_vectors = _load_tail_a_vectors(
            g=g, a_global=a_global, a_smem=a_smem, k_base=k_base, a_stride=a_stride
        )
        b_vectors = [
            _masked_bf16_vector(
                b_global, safe_columns[column], k_base, MFMA_K, g.k, g.b_cache
            )
            for column in range_constexpr(g.columns)
        ]
        accumulators = _block_accumulate(
            accumulators, a_vectors, b_vectors, m=g.m, columns=g.columns, width=MFMA_K
        )

    reduced = [
        [
            _reduce_mfma_scalar(accumulators[row][column])
            for column in range_constexpr(g.columns)
        ]
        for row in range_constexpr(g.m)
    ]
    return reduced, logical_columns


def _make_block_kernel(
    *,
    g: _BlockGeometry,
    waves: int,
    kernel_name: str,
    persistent_turns: int,
    has_bias: bool,
    strided_a: bool,
):
    m, n, k, columns, staged_k = g.m, g.n, g.k, g.columns, g.staged_k
    block_threads = waves * WAVE_SIZE
    activation_vectors_per_row = k // 8
    activation_vectors = m * activation_vectors_per_row
    vector_prefix = activation_vectors_per_row * 8
    global_tail_per_row = k - vector_prefix
    shared_padding_per_row = staged_k - k
    global_tail_elements = m * global_tail_per_row
    shared_padding_elements = m * shared_padding_per_row
    stage_iterations = _ceil_div(activation_vectors, block_threads)

    @fx.struct
    class SharedStorage:
        activation: fx.Array[fx.BFloat16, m * staged_k, 16]

    @flyc.kernel(name=kernel_name, known_block_size=[block_threads, 1, 1])
    def block_mfma_kernel(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        BIAS: fx.Tensor,
        runtime_grid_workgroups: Int32,
        runtime_persistent_turns: Int32,
    ):
        tid = fx.Int32(gpu.thread_idx.x)
        wave, lane = _wave_lane_coordinates(tid, waves)
        first_column = gpu.block_idx.x * fx.Int32(waves * columns) + wave * fx.Int32(
            columns
        )
        a_row_stride = fx.Int32(fx.get_scalar(A.stride[0])) if strided_a else k
        a_global = _make_buffer_matrix(A, m, k, a_row_stride if strided_a else None)
        b_global = _make_buffer_matrix(B, n, k)
        c_global = _make_buffer_matrix(C, m, n)
        if const_expr(has_bias):
            bias_global = _make_buffer_vector(BIAS, n)
        a_smem = None
        if g.use_lds:
            shared = fx.SharedAllocator().allocate(SharedStorage).peek()
            a_smem = shared.activation.view(
                fx.make_layout((m, staged_k), (staged_k, 1))
            )
            for iteration in range_constexpr(stage_iterations):
                slot = tid + fx.Int32(iteration * block_threads)
                if slot < fx.Int32(activation_vectors):
                    row, row_vector = _padded_row_coordinates(
                        slot, m, activation_vectors_per_row
                    )
                    column = row_vector * fx.Int32(8)
                    staged = _load_vector(a_global, row, column, a_row_stride, 8)
                    _make_vector_view(a_smem, row, column, staged_k, 8).store(staged)
            if global_tail_elements:
                a_global_tail = fx.make_view(
                    fx.add_offset(
                        fx.get_iter(a_global), fx.make_int_tuple(vector_prefix)
                    ),
                    fx.make_layout((m, global_tail_per_row), (k, 1)),
                )
                a_smem_tail = fx.make_view(
                    fx.add_offset(
                        fx.get_iter(a_smem), fx.make_int_tuple(vector_prefix)
                    ),
                    fx.make_layout((m, global_tail_per_row), (staged_k, 1)),
                )
                if tid < fx.Int32(global_tail_elements):
                    row, row_tail = _padded_row_coordinates(tid, m, global_tail_per_row)
                    if const_expr(strided_a):
                        a_smem_tail[row, row_tail] = _load_scalar(
                            a_global,
                            row,
                            fx.Int32(vector_prefix) + row_tail,
                            a_row_stride,
                        )
                    else:
                        a_smem_tail[row, row_tail] = a_global_tail[row, row_tail]
            if shared_padding_elements:
                a_smem_padding = fx.make_view(
                    fx.add_offset(fx.get_iter(a_smem), fx.make_int_tuple(k)),
                    fx.make_layout((m, shared_padding_per_row), (staged_k, 1)),
                )
                if tid < fx.Int32(shared_padding_elements):
                    row, row_padding = _padded_row_coordinates(
                        tid, m, shared_padding_per_row
                    )
                    a_smem_padding[row, row_padding] = fx.BFloat16(0.0)
            gpu.barrier()
        if const_expr(persistent_turns == 1):
            reduced, logical_columns = _compute_column_tile(
                g=g,
                a_global=a_global,
                a_smem=a_smem,
                b_global=b_global,
                column_base=first_column,
                lane=lane,
                a_stride=a_row_stride,
            )
            for row in range_constexpr(m):
                for column in range_constexpr(columns):
                    column_coord = logical_columns[column]
                    if (lane == fx.Int32(WAVE_SIZE - 1)) & (column_coord < fx.Int32(n)):
                        value = reduced[row][column]
                        if const_expr(has_bias):
                            value = fx.Float32(value) + bias_global[column_coord].to(
                                fx.Float32
                            )
                        c_global[row, column_coord] = _convert_bf16(value)
        else:
            column_stride = runtime_grid_workgroups * fx.Int32(waves * columns)
            turn = fx.Int32(0)
            while turn < runtime_persistent_turns:
                column_base = first_column + turn * column_stride
                if column_base < fx.Int32(n):
                    turn_reduced, turn_columns = _compute_column_tile(
                        g=g,
                        a_global=a_global,
                        a_smem=a_smem,
                        b_global=b_global,
                        column_base=column_base,
                        lane=lane,
                        a_stride=a_row_stride,
                    )
                    for row in range_constexpr(m):
                        for column in range_constexpr(columns):
                            column_coord = turn_columns[column]
                            if (lane == fx.Int32(WAVE_SIZE - 1)) & (
                                column_coord < fx.Int32(n)
                            ):
                                value = turn_reduced[row][column]
                                if const_expr(has_bias):
                                    value = fx.Float32(value) + bias_global[
                                        column_coord
                                    ].to(fx.Float32)
                                c_global[row, column_coord] = _convert_bf16(value)
                turn = turn + fx.Int32(1)

    return block_mfma_kernel


@functools.lru_cache(maxsize=2048)
def compile_small_m_block_mfma(
    m: int,
    n: int,
    k: int,
    arch: str,
    block_n: int,
    block_k: int,
    stages: int,
    n_waves: int,
    k_waves: int,
    group_m: int,
    waves_per_eu: int,
    b_non_temporal: bool,
    a_lds: bool,
    persistent_n: bool,
    num_cus: int,
    has_bias: bool,
    strided_a: bool,
):
    """Launcher of one exact ``(arch, M, N, K)`` smbm kernel, persistent over N
    with ``persistent_n`` on ``num_cus`` CUs (otherwise ``num_cus`` is unused).

    ``strided_a`` compiles a variant that reads A's row stride at run time; the
    packed variant keeps it a compile-time constant.
    """
    fields = (
        f"t4x{block_n}x{block_k}x{stages}_w1x{n_waves}x{k_waves}_gm{group_m}"
        f"_eu{waves_per_eu}"
        + ("_bnt" if b_non_temporal else "")
        + ("_lds" if a_lds else "")
        + (f"_pn_cus{num_cus}" if persistent_n else "")
    )
    kernel_name = _kernel_name(
        SMALL_M_BLOCK_MFMA_POLICY, m, n, k, arch, fields, has_bias, strided_a
    )
    if persistent_n:
        grid_workgroups, persistent_turns = block_mfma_persistent_grid(
            n, n_waves, block_n, group_m, num_cus
        )
    else:
        grid_workgroups, persistent_turns = _ceil_div(n, n_waves * block_n), 1
    full_chunks = k // (WAVE_SIZE * block_k)
    schedule_depth = k_waves * stages
    geometry = _BlockGeometry(
        m=m,
        n=n,
        k=k,
        columns=block_n,
        b_cache=CACHE_POLICY_NON_TEMPORAL if b_non_temporal else 0,
        staged_k=block_mfma_staged_k(k),
        width=block_k,
        full_chunks=full_chunks,
        tail_tiles=_ceil_div(k % (WAVE_SIZE * block_k), WAVE_SIZE * MFMA_K),
        schedule_depth=schedule_depth,
        schedule_batches=_ceil_div(full_chunks, schedule_depth),
        use_lds=a_lds,
    )
    kernel = _make_block_kernel(
        g=geometry,
        waves=n_waves,
        kernel_name=kernel_name,
        persistent_turns=persistent_turns,
        has_bias=has_bias,
        strided_a=strided_a,
    )
    kernel_attributes = {"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else {}

    @flyc.jit
    def launch(
        A: fx.Tensor,
        B: fx.Tensor,
        C: fx.Tensor,
        BIAS: fx.Tensor,
        cache_identity: fx.Constexpr[str],
        stream: fx.Stream = _DEFAULT_STREAM,
    ):
        kernel(
            A,
            B,
            C,
            BIAS,
            fx.Int32(grid_workgroups),
            fx.Int32(persistent_turns),
            value_attrs=kernel_attributes,
        ).launch(
            grid=(grid_workgroups, 1, 1),
            block=(n_waves * WAVE_SIZE, 1, 1),
            stream=stream,
        )

    return _make_launcher(launch, has_bias, kernel_name)


# Host side.
def _byte_ranges(tensor: torch.Tensor) -> list[tuple[int, int]]:
    """Byte ranges of an operand: one per row for a strided A, else one."""
    begin = tensor.data_ptr()
    size = tensor.element_size()
    if tensor.dim() == 2 and tensor.shape[0] > 1:
        rows, cols = tensor.shape
        row_stride = tensor.stride(0)
        if tensor.stride(1) == 1 and row_stride > cols:
            return [
                (
                    begin + row * row_stride * size,
                    begin + (row * row_stride + cols) * size,
                )
                for row in range(rows)
            ]
    return [(begin, begin + tensor.numel() * size)]


def _overlaps(lhs: torch.Tensor, rhs: torch.Tensor) -> bool:
    fake = torch._subclasses.FakeTensor
    if (isinstance(lhs, fake) or isinstance(rhs, fake)) and (
        lhs.untyped_storage()._cdata != rhs.untyped_storage()._cdata
    ):
        # The AOT dry run's data_ptr is storage identity plus offset: two
        # storages are not comparable and never alias.
        return False
    return any(
        lhs_begin < rhs_end and rhs_begin < lhs_end
        for lhs_begin, lhs_end in _byte_ranges(lhs)
        for rhs_begin, rhs_end in _byte_ranges(rhs)
    )


def _validate(a, b, c, bias) -> tuple[int, int, int]:
    for name, t in (("A", a), ("B", b), ("C", c)):
        if t.dim() != 2:
            raise ValueError(f"{name} must be rank 2, got rank {t.dim()}")
        if t.dtype != torch.bfloat16:
            raise ValueError(f"{name} must have dtype torch.bfloat16")
    m, k = a.shape
    n, b_k = b.shape
    if b_k != k or tuple(c.shape) != (m, n):
        raise ValueError(
            f"shapes do not match: A {tuple(a.shape)}, B {tuple(b.shape)}, "
            f"C {tuple(c.shape)}"
        )
    if a.device != b.device or a.device != c.device:
        raise ValueError("A, B, and C must be on the same device")
    if bias is not None and (
        bias.shape != (n,) or bias.dtype != a.dtype or bias.device != a.device
    ):
        raise ValueError(f"`bias` must be a ({n},) tensor of A's dtype and device")
    if not small_m_layout_supported(a, b, bias, c):
        raise ValueError(
            "small-M GEMM needs A row-major with a unit column stride and a row "
            "stride of at least K, B and C packed row-major, and a contiguous "
            f"bias; got strides A {tuple(a.stride())}, B {tuple(b.stride())}, "
            f"C {tuple(c.stride())}"
        )
    if _overlaps(c, a) or _overlaps(c, b) or (bias is not None and _overlaps(c, bias)):
        raise ValueError("C must not overlap A, B, or bias")
    return m, n, k


def gemm_a16w16_small_m(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    policy: str,
    block_m: int,
    block_n: int,
    block_k: int,
    stages: int,
    n_waves: int,
    k_waves: int,
    group_m: int,
    waves_per_eu: int,
    b_non_temporal: bool = False,
    reduction_bpermute: bool = False,
    contraction: str = "",
    a_lds: bool = False,
    persistent_n: bool = False,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """out[m, n] = a[m, k] @ b[n, k]^T (+ bias) on the small-M kernel of the
    hgemm fields; bf16 only, exact M of 1 to 5, gfx942 and gfx950."""
    if out is None and a.dim() == 2 and b.dim() == 2:
        out = torch.empty((a.shape[0], b.shape[0]), dtype=a.dtype, device=a.device)
    m, n, k = _validate(a, b, out, bias)
    arch = get_gfx_runtime()
    config = {
        "policy": policy,
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "stages": stages,
        "n_waves": n_waves,
        "k_waves": k_waves,
        "group_m": group_m,
        "waves_per_eu": waves_per_eu,
        "reduction_bpermute": reduction_bpermute,
        "contraction": contraction,
        "a_lds": a_lds,
        "persistent_n": persistent_n,
    }
    error = small_m_config_error(m, n, k, arch, config)
    if error is not None:
        raise ValueError(f"small-M GEMM cannot run M={m}, N={n}, K={k}: {error}")
    if m == 1 and a.stride() != (k, 1):
        # A one-row A has no meaningful row stride; the packed kernel serves it.
        a = a.as_strided((1, k), (k, 1))
    strided_a = a.stride(0) != k
    if policy == SMALL_M_WAVE_POLICY:
        launcher = compile_small_m_wave(
            m,
            n,
            k,
            arch,
            block_m,
            block_n,
            block_k,
            stages,
            waves_per_eu,
            b_non_temporal,
            reduction_bpermute,
            contraction,
            bias is not None,
            strided_a,
        )
    else:
        launcher = compile_small_m_block_mfma(
            m,
            n,
            k,
            arch,
            block_n,
            block_k,
            stages,
            n_waves,
            k_waves,
            group_m,
            waves_per_eu,
            b_non_temporal,
            a_lds,
            persistent_n,
            get_cu_num() if persistent_n else 0,
            bias is not None,
            strided_a,
        )
    launch_stream = torch.cuda.current_stream(a.device) if stream is None else stream
    with torch.cuda.device(a.device):
        launcher(a, b, out, bias=bias, stream=fx.Stream(launch_stream))
    return out
