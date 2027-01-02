# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Shared MXFP4/MXFP8 MoE and heterogeneous MoE kernel builders."""

"""MoE GEMM stage1/stage2 kernel implementations (FlyDSL MFMA FP8/FP16/FP4).

This module contains the **kernel builder code** for:
- `moe_gemm1` (stage1, with silu/swiglu activation)
- `moe_gemm2` (stage2)

It is extracted from `tests/kernels/test_moe_gemm.py` so that:
- `kernels/` holds the implementation
- `tests/` holds correctness/perf harnesses

Mixed-precision support (a_dtype x b_dtype):
- fp8 x fp8, fp8 x fp4 (A8W4 on gfx950), fp4 x fp4,
  fp16 x fp16, int8 x int4, ...

A8W4 path is selected by `a_dtype='fp8', b_dtype='fp4'` plus
`gate_mode=GateMode.INTERLEAVE` + `a_scale_one=True` in stage1.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.runtime.device import get_rocm_arch as get_hip_arch

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.act import (
    SituParams,
    clamp_gate_up,
    gate_up_act,
    silu_clamped_mul_batch,
    silu_mul_batch,
)
from aiter.ops.flydsl.kernels.kernels_common import default_f8_type
from aiter.ops.flydsl.moe_common import GateMode

from .layout_utils import crd2idx, idx2crd
from .mfma_epilogues import c_shuffle_epilog, default_epilog
from .mfma_preshuffle_pipeline import (
    _buffer_load_vec,
    buffer_copy_gmem16_dwordx4,
    lds_store_4b_xor16,
    lds_store_8b_xor16,
    lds_store_16b_xor16,
    make_preshuffle_b_layout,
    make_preshuffle_scale_layout,
    swizzle_xor16,
    tile_chunk_coord_i32,
    xcd_remap_grid,
)
from .tensor_shim import buf_copy_load, ptr_buf_tensor, ptr_rsrc

_VALID_A_DTYPES = frozenset(("fp8", "fp16", "bf16", "int8", "fp4"))
_VALID_B_DTYPES = frozenset(("fp8", "fp16", "int8", "int4", "fp4", "mxfp4"))


def validate_moe_dtypes(a_dtype: str, b_dtype: str) -> None:
    """Validate a_dtype/b_dtype strings for mixed MoE kernels."""
    if a_dtype not in _VALID_A_DTYPES:
        raise ValueError(
            f"a_dtype must be one of {tuple(sorted(_VALID_A_DTYPES))}, got {a_dtype!r}"
        )
    if b_dtype not in _VALID_B_DTYPES:
        raise ValueError(
            f"b_dtype must be one of {tuple(sorted(_VALID_B_DTYPES))}, got {b_dtype!r}"
        )


def _barrier(vmcnt=63, lgkmcnt=63):
    """Emit s_waitcnt + s_barrier via inline asm.

    Bypasses LLVM SIInsertWaitcnts which would insert a conservative
    s_waitcnt vmcnt(0) lgkmcnt(0) before every S_BARRIER MI.
    """
    parts = []
    needs_waitcnt = vmcnt < 63 or lgkmcnt < 63
    if needs_waitcnt:
        wc = []
        if vmcnt < 63:
            wc.append(f"vmcnt({vmcnt})")
        if lgkmcnt < 63:
            wc.append(f"lgkmcnt({lgkmcnt})")
        parts.append("s_waitcnt " + " ".join(wc))
    parts.append("s_barrier")
    llvm.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="\n".join(parts),
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


# HEAD generic path uses `barrier`; a16w4 uses `_barrier`.
barrier = _barrier


def _idx_to_fly_ptr(idx_val, value, alignment):
    """Build a typed global pointer with the access's proven byte alignment."""
    value_type = fx.as_ir_value(value).type
    elem_type = getattr(value_type, "element_type", value_type)
    ptr_ty = fx.PointerType.get(elem_type, fx.AddressSpace.Global, alignment)
    return fx.inttoptr(ptr_ty, fx.Int64(idx_val))


def _expert_w_rsrc(arg_w, expert_idx, per_expert_w_bytes):
    """Buffer resource over one expert's weights, based at its own 64-bit address."""
    return buffer_ops.create_buffer_resource_from_addr(
        (
            fx.Int64(fx.ptrtoint(arg_w)) + fx.Int64(expert_idx * per_expert_w_bytes)
        ).ir_value(),
        num_records_bytes=per_expert_w_bytes,
    )


def _stage1_grid_x(w1_rows, inter_dim_pad, tile_n, gate_mode):
    # Dispatch limits the pad to what the consumer skips. For direct launches
    # retain a partial 128-column stage-2 K step, including its scales.
    skip = inter_dim_pad
    if gate_mode is not GateMode.GATE_ONLY:
        skip = inter_dim_pad // 128 * 128
    # Gate and up occupy two W1 rows per intermediate column. Separated
    # kernels process a tile of each in the same workgroup.
    rows_per_block = tile_n
    if gate_mode not in (GateMode.MOCK_GATE_ONLY, GateMode.INTERLEAVE):
        rows_per_block *= 2
    return (w1_rows - 2 * skip + rows_per_block - 1) // rows_per_block


def _pt_load_k128(buf, offset, stride, cache=0):
    # A lane supplies two 16-byte vectors, one from each K64 cell.
    lo = buf_copy_load(buf, offset, fx.Int32, 4, cache_modifier=cache)
    hi = buf_copy_load(buf, offset + stride, fx.Int32, 4, cache_modifier=cache)
    return fx.Vector.from_elements(
        [lo[i] for i in range(4)] + [hi[i] for i in range(4)], fx.Int32
    )


def _pt_dot_k128(a, b, acc):
    # The MFMA atom does not take packed i32x8 operands with inline E8M0 scales.
    one = fx.Int32(0x7F7F7F7F)
    return fx.Vector(
        rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.f32x4, [a, b, acc, 0, 0, 0, one, 0, one]
        )
    )


def _pt_direct_k128(model_dim, inter_dim, tile_m, tile_n, tile_k):
    return (
        tile_k == 256
        and model_dim % tile_k == 128
        and tile_m % 32 == 0
        and tile_n in (32, 64, 128, 256)
        and inter_dim % tile_n == 0
    )


def compile_mixed_moe_gemm1_common(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage1: bool,
    a_dtype: str = "fp8",
    b_dtype: str = "fp4",
    out_dtype: str = "f16",
    act: str = "silu",
    use_cshuffle_epilog: bool | None = None,
    enable_bias: bool = False,
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    persist_m: int = 1,
    use_async_copy: bool = False,
    waves_per_eu: int = 4,
    k_batch: int = 1,
    b_nt: int = 0,
    gate_mode: GateMode = GateMode.SEPARATED,
    a_scale_one: bool = False,
    xcd_swizzle: int = 0,
    num_xcds: int = 8,
    k_wave: int = 1,
    shared_expert_id: int | None = None,
    clamp_shared: bool = True,
    v2_output_layout: bool = False,
    per_token: bool = False,
    _pt_n16: bool = False,
    _pt_split_tokens: int = 0,
    _pt_k128: bool = False,
    _pt_prefetch: bool = False,
):
    """Compile stage1 kernel: act(X @ W_gate.T, X @ W_up.T) -> [tokens*topk, inter_dim].

    per_token: fp8 X x fp8 W with QuantType.per_Token scales instead of MX block
    scales. arg_scale_x is fp32 [tokens] (one scale a token) and arg_scale_w fp32
    [experts * 2 * inter_dim] (one scale a gate / up channel). The MFMA runs with
    unit block scales and the gate / up sums are scaled before the activation.
    """
    per_token = bool(per_token)
    if per_token:
        if not (a_dtype == "fp8" and b_dtype == "fp8"):
            raise ValueError("per_token stage1 requires a_dtype='fp8', b_dtype='fp8'")
        if (
            k_batch > 1
            or gate_mode is not GateMode.SEPARATED
            or enable_bias
            or shared_expert_id is not None
            or v2_output_layout
            or str(out_dtype).strip().lower() not in ("bf16", "bfloat16", "f16")
        ):
            raise ValueError(
                "per_token stage1 supports separated gate/up weights and bf16 or f16 "
                "output only (no split-K, bias, shared expert or v2 output layout)"
            )
        # The block scale of X is the unit scale: reuse that path.
        a_scale_one = True
    heterogeneous_b = shared_expert_id is not None
    if heterogeneous_b and shared_expert_id != experts - 1:
        raise ValueError(
            "FHMoE stage1 requires shared_expert_id == experts - 1; "
            f"got {shared_expert_id=} and {experts=}"
        )
    if heterogeneous_b and not clamp_shared and act != "silu":
        raise ValueError("clamp_shared=False is supported only with act='silu'")
    gpu_arch = get_hip_arch()

    def _al(x, a):
        return (int(x) + int(a) - 1) // int(a) * int(a)

    if a_dtype not in ("fp8", "fp4"):
        raise ValueError(f"a_dtype must be one of ('fp8','fp4'), got {a_dtype!r}")
    if b_dtype not in ("fp8", "fp4"):
        raise ValueError(f"b_dtype must be one of ('fp8','fp4'), got {b_dtype!r}")
    is_f8_a = a_dtype == "fp8"
    is_f4_a = a_dtype == "fp4"
    is_f4_b = b_dtype == "fp4"
    is_f8_b = b_dtype == "fp8"
    sort_block_m = tile_m
    pt_async = False
    if (
        per_token
        and (_pt_n16 or _pt_k128 or _pt_prefetch)
        and gpu_arch == "gfx950"
        and use_async_copy
    ):
        from aiter.jit.utils.chip_info import get_cu_num

        pt_async = get_cu_num() == 256

    pt_k128 = per_token and _pt_k128
    if pt_k128:
        if not (
            pt_async
            and k_wave == 1
            and not model_dim_pad
            and _pt_direct_k128(model_dim, inter_dim, tile_m, tile_n, tile_k)
        ):
            raise ValueError("Unsupported direct per_token stage1 K128 tail")
        tile_k = 128
        # Leave room for prefetched operands. The four-wave pipeline can
        # hold 128 gate/up accumulators per lane without spilling.
        if 2 * tile_m * tile_n > 4 * 64 * 128:
            tile_n = min(tile_n, 128)
    pt_n16 = pt_async and _pt_n16 and not pt_k128
    pt_lookahead = pt_n16 or pt_k128
    num_waves = tile_n // 16 if pt_n16 else min(4, tile_n // 32)
    # K-wave groups reduce accumulators in LDS before the epilogue.
    num_n_waves = num_waves
    num_waves_total = num_n_waves * k_wave
    # Cooperative-load strides stay within each N-wave group.
    a_load_threads = num_n_waves * 64
    total_threads = num_waves_total * 64
    pack_M = 1 if tile_m < 32 else 2
    n_per_wave = tile_n // num_waves
    pack_N = min(2, n_per_wave // 16)
    pack_K = 1 if pt_k128 else 2
    scale_mn_pack = 2
    elem_bytes = 1
    a_elem_bytes = 1
    b_elem_bytes = 1
    tile_k_bytes = int(tile_k) * int(a_elem_bytes)
    a_elem_vec_pack = 2 if is_f4_a else 1
    cbsz = 0 if is_f8_a else 4
    blgp = 0 if is_f8_b else 4
    b_byte_div = 2 if is_f4_b else 1
    b_cells_per_ku = 2 if is_f8_b else 1

    if (tile_k_bytes % 64) != 0:
        raise ValueError(f"tile_k_bytes must be divisible by 64, got {tile_k_bytes}")

    out_s = str(out_dtype).strip().lower()
    out_is_f32 = out_s in ("f32", "fp32", "float")
    out_is_bf16 = out_s in ("bf16", "bfloat16")

    def x_elem_type():
        if is_f4_b:
            return default_f8_type() if is_f8_a else T.i8
        return default_f8_type()

    def w_elem_type():
        if is_f4_b:
            return T.i8
        return default_f8_type()

    def out_elem():
        return T.f32 if out_is_f32 else (T.bf16 if out_is_bf16 else T.f16)

    def load_bias_scalar(bias_rsrc, offset):
        return buffer_ops.buffer_load(bias_rsrc, offset, vec_width=1, dtype=T.f32)

    mock_gate_only = gate_mode is GateMode.MOCK_GATE_ONLY
    gate_up_interleave = gate_mode is GateMode.INTERLEAVE

    is_splitk = k_batch > 1
    if mock_gate_only and not is_splitk:
        raise ValueError("mock_gate_only requires k_batch > 1 (split-K)")
    if is_splitk:
        k_per_batch = model_dim // k_batch
        assert (
            model_dim % k_batch == 0
        ), f"model_dim={model_dim} not divisible by k_batch={k_batch}"
        assert (
            k_per_batch % tile_k == 0
        ), f"K_per_batch={k_per_batch} not divisible by tile_k={tile_k}"

        out_dtype = "bf16"
    else:
        k_per_batch = model_dim
    k_dim = k_per_batch

    if k_wave > 1:
        if k_dim % k_wave != 0:
            raise ValueError(f"model_dim={k_dim} not divisible by k_wave={k_wave}")
        klen = k_dim // k_wave
        if klen % tile_k != 0:
            raise ValueError(f"K per group={klen} not divisible by tile_k={tile_k}")
    else:
        klen = k_dim

    bytes_x_per_tile = int(tile_m) * int(tile_k) * int(a_elem_bytes)
    # For k_wave=1 this equals total_threads (unchanged behaviour).
    if bytes_x_per_tile % a_load_threads != 0:
        raise ValueError(
            f"tile_m*tile_k*elem_bytes must be divisible by {a_load_threads}"
        )
    bytes_per_thread_x = bytes_x_per_tile // a_load_threads

    lds_stride = tile_k

    _use_cshuffle_epilog = True

    need_fp4 = out_dtype == "fp4"
    need_fp8 = out_dtype == "fp8"
    need_quant = need_fp4 or need_fp8
    need_sort = need_quant

    fp4q_tag = "_fp4q" if need_fp4 else ""
    fp8q_tag = "_fp8q" if need_fp8 else ""
    sort_tag = "_sort" if need_sort else ""
    async_tag = "_async" if use_async_copy else ""
    sk_tag = f"_sk{k_batch}" if is_splitk else ""
    kw_tag = f"_kw{k_wave}" if k_wave > 1 else ""
    go_tag = "_go" if mock_gate_only else ""
    gui_tag = "_gui" if gate_up_interleave else ""
    as1_tag = "_as1" if a_scale_one else ""
    xcd_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ""
    if xcd_swizzle > 0 and num_xcds != 8:
        xcd_tag += f"_nxcd{num_xcds}"
    v2out_tag = "_v2out" if v2_output_layout else ""
    if per_token:
        v2out_tag += "_pt_n16" if pt_n16 else "_pt"
    # Keep the historical name for silu; swiglu/situv2 get distinct symbols so
    # they cannot alias. SiTUv2 beta values are runtime kernel arguments and
    # therefore must not be part of the on-disk symbol/cache identity.
    act_tag = "" if act == "silu" else f"_{act}"
    heterogeneous_tag = f"_shared_fp8_e{shared_expert_id}" if heterogeneous_b else ""
    # Keep the existing MXFP4/FP8 DSV4 cache identity unchanged. The no-clamp
    # tag is HY4-specific; heterogeneous MXFP8 kernels use the v35 revision.
    shared_clamp_tag = "_shared_noclamp" if heterogeneous_b and not clamp_shared else ""
    # ABI v33 adds four runtime SiTUv2 beta scalars. Heterogeneous MXFP4 keeps
    # v34; v35 identifies the MXFP8 routed/shared K-offset implementation.
    kernel_version = (
        35 if heterogeneous_b and is_f8_b else (34 if heterogeneous_b else 33)
    )
    module_name = (
        f"mfma_moe1_silu_mul_a{a_dtype}_w{b_dtype}_{out_s}"
        f"_t{tile_m}x{tile_n}x{tile_k}_pm{persist_m}{fp4q_tag}{fp8q_tag}{sort_tag}{async_tag}{sk_tag}{kw_tag}{go_tag}{gui_tag}{as1_tag}{xcd_tag}{act_tag}{v2out_tag}{heterogeneous_tag}{shared_clamp_tag}_v{kernel_version}"
    ).replace("-", "_")

    cshuffle_elem_bytes = 4 if need_quant else (4 if out_is_f32 else 2)
    single_x_bytes = int(tile_m) * int(lds_stride) * int(a_elem_bytes)
    x_region_bytes = k_wave * single_x_bytes
    lds_out_bytes = (
        cshuffle_elem_bytes * int(tile_m) * int(tile_n) if _use_cshuffle_epilog else 0
    )
    lds_tid_bytes = int(tile_m) * 4
    single_x_bytes if a_elem_bytes == 1 else (single_x_bytes // 2)

    GLOBAL_ALIGN = 1024
    std_pong = max(x_region_bytes, lds_out_bytes) + lds_tid_bytes
    std_ping = x_region_bytes
    std_pong_aligned = _al(std_pong, 128)
    std_total = _al(std_pong_aligned, GLOBAL_ALIGN) + _al(std_ping, 128)
    lds_limit = {"gfx950": 163840, "gfx942": 65536}.get(gpu_arch, 0)

    split_lds_out = (
        k_wave == 1
        and lds_limit > 0
        and lds_out_bytes > 0
        and std_total > lds_limit
        and num_waves >= 2
    )

    if split_lds_out:
        half_out_bytes = cshuffle_elem_bytes * int(tile_m) * (int(tile_n) // 2)
        pong_buffer_bytes = max(single_x_bytes, half_out_bytes)
        ping_buffer_bytes = max(single_x_bytes, half_out_bytes)
    else:
        pong_buffer_bytes = max(x_region_bytes, lds_out_bytes)
        ping_buffer_bytes = x_region_bytes

    def x_lds_elem():
        return default_f8_type()

    lds_pong_offset = 0
    lds_tid_offset_pong = _al(lds_pong_offset + pong_buffer_bytes, 4)
    pong_arena_bytes = lds_tid_offset_pong + lds_tid_bytes

    lds_ping_offset = 0
    ping_arena_bytes = lds_ping_offset + ping_buffer_bytes

    # Reproduce the legacy two-arena occupancy padding exactly so total LDS
    # bytes (and thus waves/EU) are unchanged after the fly-smem migration.
    pong_field_bytes = _al(pong_arena_bytes, 128)
    ping_field_bytes = _al(ping_arena_bytes, 128)
    if waves_per_eu is not None and waves_per_eu >= 1:
        total_cu_lds = 160 * 1024
        min_lds = total_cu_lds // (waves_per_eu + 1) + 1
        cur_lds = pong_field_bytes + ping_field_bytes
        if cur_lds < min_lds:
            ping_field_bytes += min_lds - cur_lds

    pt_split = False
    if pt_n16 and _pt_split_tokens:
        # Keep two N32 panels together. Four gate/up pairs share one copy
        # of X and the sort block, including the last partial DMA round.
        pt_dma_round = 2 * total_threads * 16
        pt_input_bytes = _pt_split_tokens * model_dim
        pt_dma_bytes = _al(pt_input_bytes, pt_dma_round)
        pt_slab = 16 * tile_n
        pt_split = (
            (tile_m, tile_n, tile_k) == (32, 64, 256)
            and k_wave == 1
            and persist_m == 1
            and out_is_bf16
            and act == "silu"
            and not doweight_stage1
            and not model_dim_pad
            and model_dim % tile_k == 0
            and inter_dim % tile_n == 0
            and 0 < _pt_split_tokens <= 16
            and 0 < pt_dma_bytes <= ping_field_bytes
            and 2 * pt_slab * 4 <= lds_tid_offset_pong
            and 0 < 2 * inter_dim * model_dim <= 0xFFFFFFFF
            and 0 < experts * 2 * inter_dim * 4 <= 0xFFFFFFFF
        )
        if pt_split:
            num_waves_total *= 2
            total_threads = num_waves_total * 64
            module_name += f"_pair{_pt_split_tokens}x{model_dim}"

    ptpc_pipeline = False
    if pt_async and _pt_prefetch and not pt_lookahead:
        # With two waves per block, a third resident block can use the
        # registers freed by interleaving the last pair of tiles.
        ptpc_pipeline = (
            out_is_bf16
            and act == "silu"
            and (tile_m, tile_n, tile_k) == (32, 64, 256)
            and k_wave == 1
            and model_dim_pad == 0
            and klen >= 2 * tile_k
            and klen % (2 * tile_k) == 0
            and 3 * (pong_field_bytes + ping_field_bytes) <= lds_limit
        )

    kpack_bytes = 16
    out_elem_bytes = 4 if out_is_f32 else 2
    w_elem_bytes = 1
    w_elem_pack = 2 if is_f4_b else 1
    w_nbytes = (experts * (2 * inter_dim) * model_dim * w_elem_bytes) // w_elem_pack
    shared_w_nbytes = (2 * inter_dim) * model_dim
    bias_nbytes = experts * (2 * inter_dim) * 4

    e_vec_s1 = min(tile_n // 32, 8)
    if need_quant:
        e_vec_s1 = max(2, e_vec_s1)
    num_threads_per_quant_blk_s1 = 32 // e_vec_s1
    shuffle_dists_s1 = []
    sh_val = 1
    while sh_val < num_threads_per_quant_blk_s1:
        shuffle_dists_s1.append(sh_val)
        sh_val *= 2
    num_shuffle_steps_s1 = len(shuffle_dists_s1)

    pipe_m_repeat = tile_m // 16
    pipe_k_unroll = tile_k_bytes // 128
    pipe_k_unroll_packed = pipe_k_unroll // pack_K
    pipe_num_acc_n = n_per_wave // 16

    pipe_a_groups = []
    for mi in range(pipe_m_repeat):
        grp = []
        for k in range(pipe_k_unroll):
            grp.append((k, mi))
            if len(grp) == 2:
                pipe_a_groups.append(grp)
                grp = []
        if grp:
            pipe_a_groups.append(grp)

    pipe_b_loads = []
    for ku in range(pipe_k_unroll):
        for ni in range(pipe_num_acc_n):
            pipe_b_loads.append(("gate", ku, ni))
            if not mock_gate_only and not gate_up_interleave:
                pipe_b_loads.append(("up", ku, ni))

    pipe_num_acc_n_packed = pipe_num_acc_n // pack_N
    pipe_all_mfma = []
    for ku128 in range(pipe_k_unroll_packed):
        for ni_packed in range(pipe_num_acc_n_packed):
            for ikxdl in range(pack_K):
                for inxdl in range(pack_N):
                    k_idx = ku128 * pack_K + ikxdl
                    ni_idx = ni_packed * pack_N + inxdl
                    pipe_all_mfma.append((k_idx, ni_idx, ikxdl, inxdl, ku128))

    pipe_mfma_per_phase = max(1, len(pipe_all_mfma) // 4)
    pipe_n_phases = len(pipe_all_mfma) // pipe_mfma_per_phase

    a_groups_per_phase = (len(pipe_a_groups) + pipe_n_phases - 1) // pipe_n_phases
    pipe_phases = []
    mfma_i = 0
    a_i = 0
    for _p in range(pipe_n_phases):
        a_reads = []
        for _ in range(a_groups_per_phase):
            if a_i < len(pipe_a_groups):
                a_reads.extend(pipe_a_groups[a_i])
                a_i += 1
        phase = {
            "mfma": pipe_all_mfma[mfma_i : mfma_i + pipe_mfma_per_phase],
            "a_reads": a_reads,
            "b_loads": [],
            "has_scale": (_p == 0),
        }
        mfma_i += pipe_mfma_per_phase
        pipe_phases.append(phase)

    bi = 0
    # Unit block scales leave the first phase free to load gate and up.
    for _p in range(0 if pt_lookahead else 1, pipe_n_phases):
        rem_b = len(pipe_b_loads) - bi
        rem_p = pipe_n_phases - _p
        n_b = (rem_b + rem_p - 1) // rem_p if rem_p > 0 else 0
        for _ in range(n_b):
            if bi < len(pipe_b_loads):
                pipe_phases[_p]["b_loads"].append(pipe_b_loads[bi])
                bi += 1

    pp_mfma = [p["mfma"] for p in pipe_phases]
    pp_a_reads = [p["a_reads"] for p in pipe_phases]
    pp_b_loads = [p["b_loads"] for p in pipe_phases]
    pp_has_scale = [p["has_scale"] for p in pipe_phases]

    if ptpc_pipeline:
        # Unit block scales leave phase zero free. Issue one K=128 slice
        # of gate/up weights per phase, then read A as the old operands die.
        half = len(pipe_b_loads) // 2
        pp_b_loads = [pipe_b_loads[:half], pipe_b_loads[half:], [], []]
        pp_a_reads = [[], [], *pipe_a_groups]

    gui_ratio = 1 if gate_up_interleave else 2

    if True:

        def _emit_moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
        ):

            tokens_in = fx.Index(i32_tokens_in)
            k_in = fx.Index(i32_k_in)
            size_expert_ids_in = fx.Index(i32_size_expert_ids_in)
            # Runtime clamp bound for the activation.  Host passes the configured
            # swiglu_limit (7.0 default for swiglu) or +inf to disable clamping.
            # ``-lim`` is precomputed once; ``min(x, lim) == -max(-x, -lim)`` so
            # the kernel uses only the wrapped maximumf/negation ops.
            swiglu_neg_limit = -f32_swiglu_limit

            x_elem = default_f8_type()
            f32 = T.f32
            i32 = T.i32
            i64 = T.i64
            f32_t = fx.Numeric.from_ir_type(f32)
            i32_t = fx.Numeric.from_ir_type(i32)
            i64_t = fx.Numeric.from_ir_type(i64)
            vec4_f32 = T.vec(4, f32)
            vec16_elems = 16 if a_elem_bytes == 1 else 8

            acc_init = fx.full(4, 0.0, fx.Float32).ir_value()

            c_n_total = experts * (2 * inter_dim)
            b_layout = make_preshuffle_b_layout(
                c_n=c_n_total,
                c_k=k_in // b_byte_div,
                kpack_bytes=kpack_bytes,
                elem_bytes=b_elem_bytes,
            )
            layout_b = b_layout.layout_b
            shared_c_n_total = 2 * inter_dim
            shared_b_layout = make_preshuffle_b_layout(
                c_n=shared_c_n_total,
                c_k=k_in,
                kpack_bytes=kpack_bytes,
                elem_bytes=1,
            )
            shared_layout_b = shared_b_layout.layout_b

            sorted_m = size_expert_ids_in * sort_block_m
            layout_a_scale = make_preshuffle_scale_layout(c_mn=sorted_m, c_k=model_dim)
            layout_b_scale = make_preshuffle_scale_layout(c_mn=c_n_total, c_k=model_dim)

            eff_lds_stride = lds_stride
            eff_tile_k_bytes = tile_k_bytes
            if const_expr(use_async_copy and a_elem_vec_pack > 1):
                eff_lds_stride = lds_stride // a_elem_vec_pack
                eff_tile_k_bytes = tile_k_bytes // a_elem_vec_pack

            shape_lds = fx.make_shape(tile_m, eff_lds_stride)
            stride_lds = fx.make_stride(eff_lds_stride, 1)
            layout_lds = fx.make_layout(shape_lds, stride_lds)

            tx = gpu.thread_id("x")
            by = gpu.block_id("x")
            bx_persist = gpu.block_id("y")

            if const_expr(xcd_swizzle > 0):
                bx_persist, by = xcd_remap_grid(
                    fx.Index(bx_persist),
                    fx.Index(by),
                    fx.Index(gpu.grid_dim.y),
                    fx.Index(gpu.grid_dim.x),
                    fx.Index(xcd_swizzle),
                    num_xcds,
                )

            by_n = by * tile_n

            k_base_idx = 0
            if const_expr(is_splitk):
                bz = gpu.block_id("z")
                k_base_idx = bz * k_dim

            k_blocks16 = eff_tile_k_bytes // 16
            layout_tx_wave_lane = fx.make_layout((num_waves_total, 64), stride=(64, 1))
            layout_lane16 = fx.make_layout((4, 16), stride=(16, 1))

            lds_out_elem_type = (
                fx.Float32
                if need_quant
                else (fx.BFloat16 if out_is_bf16 else fx.Float16)
            )

            # Two independent LDS arenas (ping/pong) as separate fly-shared byte
            # fields; sub-buffers are carved by recast_iter at the same byte
            # offsets the legacy allocator used, so the layout is unchanged.
            @fx.struct
            class _MoeGemm1Smem:
                pong: fx.Array[fx.Uint8, pong_field_bytes, 16]
                ping: fx.Array[fx.Uint8, ping_field_bytes, 16]

            _lds = fx.SharedAllocator().allocate(_MoeGemm1Smem).peek()
            lds_x_pong = _lds.pong.ptr
            lds_x_ping = _lds.ping.ptr
            base_ptr_pong = lds_x_pong
            base_ptr_ping = lds_x_ping
            if _use_cshuffle_epilog:
                lds_out = fx.recast_iter(lds_out_elem_type, lds_x_pong)
                lds_out_B = (
                    fx.recast_iter(lds_out_elem_type, lds_x_ping)
                    if split_lds_out
                    else None
                )
            else:
                lds_out = None
                lds_out_B = None
            lds_tid = fx.recast_iter(fx.Int32, lds_x_pong) + fx.Int64(
                lds_tid_offset_pong // 4
            )

            c_a_pack = int(a_elem_vec_pack)
            c_elem_bytes = int(a_elem_bytes)

            x_nbytes_idx = (tokens_in * k_in * c_elem_bytes) // c_a_pack
            x_nbytes_i32 = fx.Int32(x_nbytes_idx)
            x_rsrc = ptr_rsrc(arg_x, x_nbytes_i32)

            shared_w_rsrc = ptr_rsrc(arg_shared_w, shared_w_nbytes)

            numids_rsrc = ptr_rsrc(arg_num_valid_ids, fx.Int32(4))
            num_valid_i32 = buffer_ops.buffer_load(
                numids_rsrc, fx.Int32(0), vec_width=1, dtype=T.i32
            )

            sx_rsrc = 1
            sw_rsrc = 1
            if const_expr(not a_scale_one):
                c32 = 32
                kblk = k_in // c32
                scale_rows = (sorted_m + 31) // 32 * 32
                sx_nbytes_idx = scale_rows * kblk
                sx_nbytes_i32 = fx.Int32(sx_nbytes_idx)
                sx_rsrc = ptr_rsrc(arg_scale_x, sx_nbytes_i32)

            c32 = 32
            kblk_w = k_in // c32
            mn_w = experts * (2 * inter_dim)
            # per_token: fp32 [experts * 2 * inter_dim] and fp32 [tokens].
            sw_nbytes_idx = mn_w * (4 if per_token else kblk_w)
            pt_ax_rsrc = (
                ptr_rsrc(arg_scale_x, fx.Int32(tokens_in * 4)) if per_token else None
            )
            sw_nbytes_i32 = fx.Int32(sw_nbytes_idx)
            sw_rsrc = ptr_rsrc(arg_scale_w, sw_nbytes_i32)
            shared_scale_rows = ((2 * inter_dim + 255) // 256) * 256
            shared_scale_cols = ((model_dim // 32 + 7) // 8) * 8
            shared_sw_nbytes_i32 = fx.Int32(shared_scale_rows * shared_scale_cols)
            shared_sw_rsrc = ptr_rsrc(arg_shared_scale_w, shared_sw_nbytes_i32)

            sorted_nbytes_idx = size_expert_ids_in * (sort_block_m * 4)
            sorted_nbytes_i32 = fx.Int32(sorted_nbytes_idx)
            sorted_rsrc = ptr_rsrc(arg_sorted_token_ids, sorted_nbytes_i32)
            sorted_w_rsrc = ptr_rsrc(arg_sorted_weights, sorted_nbytes_i32)

            eid_nbytes_idx = size_expert_ids_in * 4
            eid_nbytes_i32 = fx.Int32(eid_nbytes_idx)
            expert_rsrc = ptr_rsrc(arg_expert_ids, eid_nbytes_i32)
            bias_rsrc = ptr_rsrc(arg_bias, bias_nbytes) if enable_bias else None

            # #3476: pad group-N (= inter_dim/32) up to a multiple of 8 so it
            sorted_scale_cols = ((inter_dim // 32) + 7) // 8 * 8
            sorted_scale_cols_i32 = fx.Int32(sorted_scale_cols)
            sorted_scale_rsrc = None
            if const_expr(need_sort):
                sort_rows_idx = size_expert_ids_in * sort_block_m
                sort_padded_rows = (sort_rows_idx + 255) // 256 * 256
                sort_padded_cols = ((sorted_scale_cols + 7) // 8) * 8
                sort_scale_nbytes = fx.Int32(sort_padded_rows * sort_padded_cols)
                sorted_scale_rsrc = ptr_rsrc(arg_out_scale_sorted, sort_scale_nbytes)

            PERSIST_M = persist_m
            c_pm = fx.Index(PERSIST_M)
            # Per-iteration state, rebound by _persist_iter each pass so the
            # closures below see the current iteration's values.
            bx = bx_m = bx_m_i32 = blk_valid = None
            expert_i32 = expert_idx = exp_valid = is_shared_expert = None

            if const_expr(pt_split or pt_k128):

                @flyc.jit
                def _pt_copy_sorted_ids():
                    # Direct DMA avoids a register copy before the weight prefetch.
                    # Wave zero covers the entire sort block, even for M > 64.
                    if fx.Int32(tx) < 32:
                        for off in range_constexpr(0, tile_m, 32):
                            rocdl.raw_ptr_buffer_load_lds(
                                sorted_rsrc,
                                fx.to_llvm_ptr(lds_tid + fx.Int32(off)),
                                fx.Int32(4),
                                (fx.Int32(bx_m + tx) + off) * 4,
                                fx.Int32(0),
                                fx.Int32(0),
                                fx.Int32(0),
                            )

            def _pt_stage_input():
                tid = fx.Int32(tx)
                wave = tid // 64
                # Permute 16-byte vectors within each K64 by token. DMA adds
                # the lane offset to the wave's LDS destination implicitly.
                wave_base = rocdl.readfirstlane(T.i32, wave * (64 * 16))
                for off in range_constexpr(0, pt_dma_bytes, pt_dma_round):
                    dst = tid * 16 + off
                    tok = fx.Uint32(dst) // model_dim
                    src = dst ^ fx.Int32((tok & 3) * 16)
                    if const_expr(off + pt_dma_round > pt_input_bytes):
                        src = (src < x_nbytes_i32).select(src, x_nbytes_i32)
                    # A direct buffer-to-LDS copy keeps the finite X bound
                    # and avoids staging the whole token block in registers.
                    rocdl.raw_ptr_buffer_load_lds(
                        x_rsrc,
                        fx.to_llvm_ptr(lds_x_ping + fx.Int32(wave_base) + off),
                        fx.Int32(16),
                        src,
                        fx.Int32(0),
                        fx.Int32(0),
                        fx.Int32(0),
                    )
                _pt_copy_sorted_ids()
                rocdl.sched_barrier(0)

            def _pt_split_body():
                # Each pair of waves computes the same 16 columns. The low
                # wave bit selects the gate or up half of the expert's W1.
                tid = fx.Int32(tx)
                wave, lane = tid // 64, tid % 64
                pair, projection = wave // 2, wave % 2
                group, col16 = lane // 16, lane % 16
                n16 = fx.Int32(by_n) // 16 + pair + projection * (inter_dim // 16)
                expert_bytes = w_nbytes // experts
                # Use a uniform base for the per-expert buffer descriptor.
                expert = fx.Int32(rocdl.readfirstlane(T.i32, expert_i32))
                w = ptr_buf_tensor(
                    fx.Int64(fx.ptrtoint(arg_w)) + fx.Int64(expert) * expert_bytes,
                    unit_elems=4,
                    num_records_bytes=expert_bytes,
                )
                # Shuffled W1 has one 16-byte vector per lane per K64 cell.
                w_base = n16 * model_dim + lane

                def load_w(step):
                    return _pt_load_k128(w, w_base + step * 128, 64, b_nt)

                # Stream one K128 pair per MFMA, four loads per K256. Keep
                # whole pairs in flight without staging a second projection.
                steps = model_dim // 128
                depth = min(8, steps)
                weights = []
                for i in range_constexpr(depth):
                    weights.append(load_w(i))
                    rocdl.sched_barrier(0)
                # Each pair has exactly two younger 16-byte buffer loads.
                barrier(vmcnt=2 * depth, lgkmcnt=0)
                rocdl.sched_barrier(0)

                # Sixteen lanes per sorted row, four consecutive BF16 outputs
                # per lane. The IDs are ready before the projection exchange.
                lanes_per_row = tile_n // 4
                row, col = tid // lanes_per_row, (tid % lanes_per_row) * 4
                fused = fx.Uint32(fx.ptr_load(lds_tid + row).ir_value())
                x_scales = ptr_buf_tensor(
                    arg_scale_x, fx.Float32, num_records_bytes=i32_tokens_in * 4
                )
                w_scales = ptr_buf_tensor(
                    arg_scale_w, fx.Float32, num_records_bytes=mn_w * 4
                )
                channel = expert * (2 * inter_dim) + n16 * 16 + col16
                w_scale = buf_copy_load(w_scales, channel, fx.Float32)
                rows = min(4, _pt_split_tokens)
                scales = [
                    buf_copy_load(x_scales, group * 4 + i, fx.Float32)
                    for i in range_constexpr(rows)
                ]

                # The MFMA's A rows are tokens, independent of the sort
                # order. Unused rows read token zero and cannot be gathered.
                token_a = (col16 < i32_tokens_in).select(col16, fx.Int32(0))
                a_base = token_a * model_dim + (group ^ (token_a & 3)) * 16

                def load_a(step):
                    a_ptr = lds_x_ping + (a_base + step * 128)
                    halves = [
                        fx.Vector(
                            fx.ptr_load(
                                a_ptr + j,
                                result_type=fx.Vector.make_type(16, fx.Uint8),
                            )
                        ).bitcast(fx.Int32)
                        for j in (0, 64)
                    ]
                    return fx.Vector.from_elements(
                        [v[i] for v in halves for i in range_constexpr(4)], fx.Int32
                    )

                acc = acc_init
                a = load_a(0)
                rocdl.sched_barrier(0)
                for i in range_constexpr(steps):
                    if const_expr(i + depth < steps):
                        weights.append(load_w(i + depth))
                        rocdl.sched_barrier(0)
                    if const_expr(i + 1 < steps):
                        ahead = load_a(i + 1)
                        rocdl.sched_barrier(0)
                    acc = _pt_dot_k128(a, weights[i], acc)
                    rocdl.sched_barrier(0)
                    if const_expr(i + 1 < steps):
                        a = ahead

                # Each projection owns a disjoint 16x64 FP32 slab. XOR the
                # N16 index with the group of four rows so all four lane
                # groups write different banks within a wave.
                exchange = fx.recast_iter(fx.Float32, lds_x_pong)
                base = (
                    projection * pt_slab
                    + group * (4 * tile_n)
                    + (pair ^ group) * 16
                    + col16
                )
                for i in range_constexpr(rows):
                    scaled = fx.Vector(acc)[i] * w_scale * scales[i]
                    fx.ptr_store(
                        fx.Vector.from_elements([scaled], fx.Float32),
                        exchange + (base + i * tile_n),
                    )
                gpu.barrier()

                # Repeated tokens can have distinct routing slots.
                token, slot = fused & 0xFFFFFF, fused >> 24
                valid = (
                    (fx.Uint32(bx_m_i32 + row) < fx.Uint32(num_valid_i32))
                    & (token < fx.Uint32(i32_tokens_in))
                    & (slot < fx.Uint32(topk))
                )

                @flyc.jit
                def _store_route():
                    if valid:
                        src_col = col ^ (fx.Int32(token) // 4 * 16)
                        src = fx.Int32(token) * tile_n + src_col
                        gate = fx.ptr_load(exchange + src, result_type=vec4_f32)
                        up = fx.ptr_load(
                            exchange + (src + pt_slab), result_type=vec4_f32
                        )
                        values = silu_clamped_mul_batch(
                            [gate[j] for j in range_constexpr(4)],
                            [up[j] for j in range_constexpr(4)],
                            swiglu_neg_limit,
                        )
                        frag = fx.Vector.from_elements(values, fx.Float32).to(
                            fx.BFloat16
                        )
                        route = fx.Int64(token * topk + slot)
                        elem = route * inter_dim + fx.Int64(by_n) + fx.Int64(col)
                        addr = fx.Int64(fx.ptrtoint(arg_out)) + elem * out_elem_bytes
                        fx.generic_store(
                            _idx_to_fly_ptr(addr, frag, 4 * out_elem_bytes),
                            frag,
                            nontemporal=True,
                        )

                _store_route()

            def moe_gemm1_body(shared_b: bool = False):
                body_k_base_idx = k_base_idx
                body_lds_x_pong = lds_x_pong
                body_lds_x_ping = lds_x_ping
                body_b_has_full_operand = is_f8_b or shared_b
                body_b_load_mult = 2 if body_b_has_full_operand else 1
                # The half-step wait without the async copy (with it, see
                # async_loads_after_copy). Leave only the previous half's B loads
                # in flight. B loads are issued in phases >= 1, behind
                # sched_barrier(0), so they are always younger than the A loads.
                # The scale loads share the A loads' scheduling region and LLVM
                # may place them among the A loads, so counting them in vmcnt can
                # leave an A load in flight.
                body_vmcnt_before_barrier = tile_n // 32 * gui_ratio * body_b_load_mult
                expert_off_idx = expert_idx * (2 * inter_dim)
                if const_expr(shared_b):
                    weight_expert_off_idx = fx.Index(0)
                    weight_scale_rsrc = shared_sw_rsrc
                else:
                    weight_expert_off_idx = expert_off_idx
                    weight_scale_rsrc = sw_rsrc

                def load_w_block_scale(rsrc, offset, **load_kwargs):
                    if const_expr(per_token):
                        # Unit e8m0 block scales (127 = 2^0); the fp32 channel
                        # scales are applied before the activation.
                        return fx.Int32(0x7F7F7F7F)
                    return buffer_ops.buffer_load(rsrc, offset, **load_kwargs)

                def mixed_b_mfma(
                    a128,
                    b128,
                    acc,
                    opsel_a,
                    a_scale_val,
                    opsel_b,
                    b_scale_val,
                ):
                    return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        vec4_f32,
                        [
                            a128,
                            b128,
                            acc,
                            cbsz,
                            0 if shared_b else blgp,
                            opsel_a,
                            a_scale_val,
                            opsel_b,
                            b_scale_val,
                        ],
                    )

                # per-expert 64-bit re-base: 32-bit buffer voffset overflows when w1 > 4GB
                w_rsrc_e = _expert_w_rsrc(arg_w, expert_idx, w_nbytes // experts)

                x_load_bytes = 16
                num_x_loads = bytes_per_thread_x // x_load_bytes
                chunk_i32 = x_load_bytes // 4

                c_k_div4 = ((k_in // c_a_pack) * int(a_elem_bytes)) // 4
                tile_k_dwords = (int(tile_k) * int(a_elem_bytes)) // (
                    4 * int(a_elem_vec_pack)
                )
                layout_x_tile_div4 = fx.make_layout(
                    (tile_m, tile_k_dwords), stride=(tile_k_dwords, 1)
                )
                c_chunk_i32 = chunk_i32
                if const_expr(k_wave > 1):
                    x_load_tid = tx % a_load_threads
                else:
                    x_load_tid = tx
                tx_i32_base = x_load_tid * c_chunk_i32

                topk_i32 = fx.Int32(topk)
                mask24 = fx.Int32(0xFFFFFF)
                tokens_i32 = fx.Int32(tokens_in)

                def x_tile_chunk_coord_i32(i: int):
                    return tile_chunk_coord_i32(
                        tx_i32_base=tx_i32_base,
                        i=i,
                        total_threads=a_load_threads,
                        layout_tile_div4=layout_x_tile_div4,
                        chunk_i32=chunk_i32,
                    )

                def load_x(idx_i32):
                    idx_elem = idx_i32 if a_elem_bytes == 1 else (idx_i32 * 2)
                    return buffer_copy_gmem16_dwordx4(
                        buffer_ops,
                        elem_type=x_elem,
                        idx_i32=idx_elem,
                        rsrc=x_rsrc,
                        vec_elems=vec16_elems,
                    )

                x_row_base_div4 = []
                x_col_local_i32 = []
                x_row_local = []

                for i in range_constexpr(num_x_loads):
                    row_local, col_local_i32 = x_tile_chunk_coord_i32(i)
                    x_row_local.append(row_local)
                    x_col_local_i32.append(col_local_i32)

                    sorted_row_i = bx_m + row_local
                    fused_i = buffer_ops.buffer_load(
                        sorted_rsrc, sorted_row_i, vec_width=1, dtype=T.i32
                    )
                    fused_u = fx.Uint32(fused_i)
                    t_i32 = fused_u & fx.Uint32(mask24)
                    s_i32 = fused_u >> 24
                    t_valid = t_i32 < fx.Uint32(tokens_i32)
                    s_valid = s_i32 < fx.Uint32(topk_i32)
                    ts_valid = t_valid & s_valid
                    t_safe = ts_valid.select(t_i32, fx.Uint32(0))

                    t_idx = fx.Index(t_safe)
                    x_row_base_div4.append(t_idx * c_k_div4)

                def load_x_tile(base_k):
                    base_k_div4 = ((base_k // c_a_pack) * int(a_elem_bytes)) // 4
                    parts = []
                    for i in range_constexpr(num_x_loads):
                        idx_i32 = x_row_base_div4[i] + base_k_div4 + x_col_local_i32[i]
                        x_vec = load_x(idx_i32)
                        parts.append(fx.Vector(x_vec).bitcast(i32_t))
                    return parts

                coord_wl = idx2crd(fx.Int32(tx), layout_tx_wave_lane)
                wave_id = coord_wl[0]
                lane_id = coord_wl[1]
                coord_l16 = idx2crd(fx.Int32(lane_id), layout_lane16)
                lane_div_16 = coord_l16[0]
                lane_mod_16 = coord_l16[1]
                row_a_lds = lane_mod_16
                col_offset_base = lane_div_16 * 16

                if const_expr(k_wave > 1):
                    wave_k_id = wave_id // num_n_waves
                    body_k_base_idx = body_k_base_idx + wave_k_id * klen
                    grp_x_bytes = wave_k_id * single_x_bytes
                    pong_off = lds_pong_offset + grp_x_bytes
                    ping_off = lds_ping_offset + grp_x_bytes
                    body_lds_x_pong = base_ptr_pong + fx.Int64(pong_off)
                    body_lds_x_ping = base_ptr_ping + fx.Int64(ping_off)
                else:
                    wave_k_id = 0

                num_acc_n = n_per_wave // 16
                c_n_per_wave = n_per_wave
                wave_n_id = wave_id % num_waves
                n_tile_base = wave_n_id * c_n_per_wave

                gate_n_intra_list = []
                gate_n_blk_list = []
                up_n_intra_list = []
                up_n_blk_list = []
                col_g_list = []
                c_n0_static = experts * (2 * inter_dim) // 16
                layout_n_blk_intra = fx.make_layout((c_n0_static, 16), stride=(16, 1))
                inter_idx = inter_dim

                for i in range_constexpr(num_acc_n):
                    offset = i * 16
                    c_offset = offset
                    if const_expr(not gate_up_interleave):
                        col_g = by_n + n_tile_base + c_offset + lane_mod_16
                        col_g_list.append(col_g)

                    global_n = by_n + n_tile_base + c_offset + lane_mod_16
                    gate_row_w = global_n
                    gate_coord = idx2crd(fx.Int32(gate_row_w), layout_n_blk_intra)
                    gate_n_blk_list.append(gate_coord[0])
                    gate_n_intra_list.append(gate_coord[1])
                    if const_expr(not mock_gate_only and not gate_up_interleave):
                        up_row_w = gate_row_w + inter_idx
                        up_coord = idx2crd(fx.Int32(up_row_w), layout_n_blk_intra)
                        up_n_blk_list.append(up_coord[0])
                        up_n_intra_list.append(up_coord[1])

                if const_expr(gate_up_interleave):
                    gui_num_acc_n_out = num_acc_n // pack_N
                    for gui_i in range_constexpr(gui_num_acc_n_out):
                        gui_offset = gui_i * 16
                        gui_c_offset = gui_offset
                        gui_col_g = (
                            (by_n + n_tile_base) // 2 + gui_c_offset + lane_mod_16
                        )
                        col_g_list.append(gui_col_g)

                m_repeat = tile_m // 16
                k_unroll = tile_k_bytes // 128
                k_unroll_packed = k_unroll // pack_K
                m_repeat_packed = m_repeat // pack_M
                num_acc_n_packed = num_acc_n // pack_N

                K_per_ku = tile_k // k_unroll
                pad_k_elems = (
                    (model_dim_pad % tile_k)
                    if (not is_splitk and model_dim_pad > 0)
                    else 0
                )
                pad_ku_skip = pad_k_elems // K_per_ku
                tail_ku = k_unroll - pad_ku_skip
                tail_ku_packed = (
                    (tail_ku + pack_K - 1) // pack_K if pad_ku_skip > 0 else None
                )

                def load_b_packs_k64(base_k, ku: int, n_blk, n_intra):
                    c64 = 64
                    c1 = 1
                    k1 = lane_div_16
                    vec_elems = kpack_bytes // int(b_elem_bytes)

                    def load_cell(rsrc, b_layout_arg, elem_type, k0):
                        coord_pack = (
                            fx.Int32(n_blk),
                            fx.Int32(k0),
                            fx.Int32(k1),
                            fx.Int32(n_intra),
                            0,
                        )
                        idx_pack = crd2idx(coord_pack, b_layout_arg)
                        b16 = _buffer_load_vec(
                            buffer_ops,
                            rsrc,
                            idx_pack,
                            elem_type=elem_type,
                            vec_elems=vec_elems,
                            elem_bytes=b_elem_bytes,
                            offset_in_bytes=(b_elem_bytes == 1),
                            cache_modifier=b_nt,
                        )
                        b_i64x2 = fx.Vector(b16).bitcast(i64_t)
                        return (
                            b_i64x2[0],
                            b_i64x2[1],
                        )

                    routed_k0_base = base_k // c64 + (ku * b_cells_per_ku)
                    if const_expr(shared_b):
                        # ``base_k`` is expressed in routed-weight storage
                        # elements. Convert it back to the logical K offset
                        # before indexing the always-FP8 shared weights.
                        shared_k0_base = (base_k * b_byte_div) // c64
                        shared_k0_base += ku * 2
                        s0, s1 = load_cell(
                            shared_w_rsrc,
                            shared_layout_b,
                            default_f8_type(),
                            shared_k0_base,
                        )
                        s2, s3 = load_cell(
                            shared_w_rsrc,
                            shared_layout_b,
                            default_f8_type(),
                            shared_k0_base + c1,
                        )
                        return s0, s1, s2, s3

                    b0, b1 = load_cell(
                        w_rsrc_e, layout_b, w_elem_type(), routed_k0_base
                    )
                    if const_expr(is_f8_b):
                        b2, b3 = load_cell(
                            w_rsrc_e,
                            layout_b,
                            w_elem_type(),
                            routed_k0_base + c1,
                        )
                        return b0, b1, b2, b3
                    return b0, b1

                def load_b_tile(base_k, ku_limit=k_unroll):
                    """Load B tiles -> (gate_b_tile, up_b_tile); up is None for
                    interleave/mock. Tile entry (packs0..3); packs2/3 fp8-B only."""
                    gate_b_tile = []
                    up_b_tile = (
                        [] if (not mock_gate_only and not gate_up_interleave) else None
                    )
                    for ku in range_constexpr(ku_limit):
                        g_packs0, g_packs1, g_packs2, g_packs3 = [], [], [], []
                        u_packs0, u_packs1, u_packs2, u_packs3 = [], [], [], []
                        for ni in range_constexpr(num_acc_n):
                            gb = load_b_packs_k64(
                                base_k, ku, gate_n_blk_list[ni], gate_n_intra_list[ni]
                            )
                            g_packs0.append(gb[0])
                            g_packs1.append(gb[1])
                            if const_expr(body_b_has_full_operand):
                                g_packs2.append(gb[2])
                                g_packs3.append(gb[3])
                            if const_expr(
                                not mock_gate_only and not gate_up_interleave
                            ):
                                ub = load_b_packs_k64(
                                    base_k, ku, up_n_blk_list[ni], up_n_intra_list[ni]
                                )
                                u_packs0.append(ub[0])
                                u_packs1.append(ub[1])
                                if const_expr(body_b_has_full_operand):
                                    u_packs2.append(ub[2])
                                    u_packs3.append(ub[3])
                        gate_b_tile.append((g_packs0, g_packs1, g_packs2, g_packs3))
                        if const_expr(not mock_gate_only and not gate_up_interleave):
                            up_b_tile.append((u_packs0, u_packs1, u_packs2, u_packs3))
                    return gate_b_tile, up_b_tile

                scale_lane_elem = (
                    lane_div_16 * layout_b_scale.stride_klane + lane_mod_16
                )

                gate_scale_bases = []
                up_scale_bases = []
                for ni in range_constexpr(num_acc_n_packed):
                    col_base = by_n + n_tile_base + (ni * 16 * pack_N)
                    gate_mni = (weight_expert_off_idx + col_base) // 32
                    gate_scale_bases.append(
                        gate_mni * layout_b_scale.stride_n0 + scale_lane_elem
                    )
                    if const_expr(not mock_gate_only and not gate_up_interleave):
                        up_mni = (weight_expert_off_idx + inter_idx + col_base) // 32
                        up_scale_bases.append(
                            up_mni * layout_b_scale.stride_n0 + scale_lane_elem
                        )

                if const_expr(not a_scale_one):
                    a_scale_bases = []
                    for mi in range_constexpr(m_repeat_packed):
                        a_mni = mi + bx_m // scale_mn_pack // 16
                        a_scale_bases.append(
                            a_mni * layout_a_scale.stride_n0 + scale_lane_elem
                        )

                c16_idx = 16
                c2_idx = 2
                scale_mask_lo = fx.Int32(0xFF)

                m_half_idx = fx.Int32(0)
                m_half_i32 = fx.Int32(0)
                scale_shift = fx.Int32(0)
                scale_shift_hi = fx.Int32(0)
                n_half_idx = fx.Int32(0)
                n_half_i32 = fx.Int32(0)
                bscale_shift = fx.Int32(0)
                bscale_shift_hi = fx.Int32(0)
                if const_expr(pack_M < scale_mn_pack):
                    m_half_idx = (bx_m // c16_idx) % c2_idx
                    m_half_i32 = fx.Int32(m_half_idx)
                    scale_shift = m_half_i32 * 8
                    scale_shift_hi = scale_shift + 16

                if const_expr(pack_N < scale_mn_pack):
                    n_half_idx = (n_tile_base // c16_idx) % c2_idx
                    n_half_i32 = fx.Int32(n_half_idx)
                    bscale_shift = n_half_i32 * 8
                    bscale_shift_hi = bscale_shift + 16

                def rearrange_a_scale(raw_i32):
                    """Rearrange scale bytes for pack_M=1: extract m_half's k0,k1 bytes."""
                    if const_expr(pack_M >= scale_mn_pack):
                        return raw_i32
                    u = fx.Uint32(raw_i32)
                    b_k0 = (u >> scale_shift) & scale_mask_lo
                    b_k1 = (u >> scale_shift_hi) & scale_mask_lo
                    return (b_k0 | (b_k1 << fx.Uint32(8))).ir_value()

                def rearrange_b_scale(raw_i32):
                    """Rearrange scale bytes for pack_N=1: extract n_half's k0,k1 bytes."""
                    if const_expr(pack_N >= scale_mn_pack or pt_n16):
                        return raw_i32
                    u = fx.Uint32(raw_i32)
                    b_k0 = (u >> bscale_shift) & scale_mask_lo
                    b_k1 = (u >> bscale_shift_hi) & scale_mask_lo
                    return (b_k0 | (b_k1 << fx.Uint32(8))).ir_value()

                if const_expr(a_scale_one):
                    as1_const = fx.Int32(0x7F7F7F7F)
                    as1_vec = fx.Vector.from_elements([as1_const], i32_t)

                def prefetch_ab_scale_tile(base_k, ku_packed_limit=k_unroll_packed):
                    a_scale_tile = []
                    gate_b_scale = []
                    up_b_scale = (
                        [] if (not mock_gate_only and not gate_up_interleave) else None
                    )
                    for ku in range_constexpr(ku_packed_limit):
                        k_off = (ku + base_k) * layout_b_scale.stride_k0
                        for mi in range_constexpr(m_repeat_packed):
                            if const_expr(a_scale_one):
                                a_scale_tile.append(as1_vec)
                            else:
                                s = buffer_ops.buffer_load(
                                    sx_rsrc,
                                    a_scale_bases[mi] + k_off,
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=0,
                                )
                                s = rearrange_a_scale(s)
                                a_scale_tile.append(fx.Vector.from_elements([s], i32_t))
                        for ni in range_constexpr(num_acc_n_packed):
                            gs = load_w_block_scale(
                                weight_scale_rsrc,
                                gate_scale_bases[ni] + k_off,
                                vec_width=1,
                                dtype=T.i32,
                                cache_modifier=0,
                            )
                            gs = rearrange_b_scale(gs)
                            gate_b_scale.append(fx.Vector.from_elements([gs], i32_t))
                            if const_expr(
                                not mock_gate_only and not gate_up_interleave
                            ):
                                us = load_w_block_scale(
                                    weight_scale_rsrc,
                                    up_scale_bases[ni] + k_off,
                                    vec_width=1,
                                    dtype=T.i32,
                                    cache_modifier=0,
                                )
                                us = rearrange_b_scale(us)
                                up_b_scale.append(fx.Vector.from_elements([us], i32_t))
                    return [a_scale_tile, gate_b_scale, up_b_scale]

                lds_base_zero = 0

                def store_x_tile_to_lds(vec_x_in_parts, lds_buffer):
                    for i in range_constexpr(num_x_loads):
                        row_local = x_row_local[i]
                        col_local_i32 = x_col_local_i32[i]
                        if const_expr(x_load_bytes == 16):
                            lds_store_16b_xor16(
                                lds_ptr=lds_buffer,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base_zero,
                                vec_part_i32x4=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )

                if const_expr(use_async_copy):
                    dma_bytes = 16
                    wave_size = 64
                    eff_bytes_per_buffer = (
                        int(tile_m) * int(eff_lds_stride) * int(a_elem_bytes)
                    )
                    # A-LDS buffer with a_load_threads (== total_threads at k_wave=1).
                    num_dma_loads = max(
                        1, eff_bytes_per_buffer // (a_load_threads * dma_bytes)
                    )

                    def dma_x_tile_to_lds(base_k, lds_buffer):
                        c4_idx = 4
                        base_k_div4 = ((base_k // c_a_pack) * int(elem_bytes)) // 4

                        lds_ptr_i64 = None
                        for i in range_constexpr(num_dma_loads):
                            row_local_i = x_row_local[i]
                            col_local_i32_i = x_col_local_i32[i]
                            col_local_sw = swizzle_xor16(
                                row_local_i, col_local_i32_i * c4_idx, k_blocks16
                            )
                            row_k_dw = x_row_base_div4[i] + base_k_div4
                            global_byte_idx = row_k_dw * c4_idx + col_local_sw
                            global_offset = fx.Int32(global_byte_idx)

                            if const_expr(i == 0):
                                lds_addr = fx.ptrtoint(lds_buffer) + wave_n_id * (
                                    wave_size * dma_bytes
                                )
                                lds_ptr_i64 = rocdl.readfirstlane(
                                    T.i64, fx.Int64(lds_addr)
                                )
                            else:
                                lds_ptr_i64 = lds_ptr_i64 + fx.Int64(
                                    a_load_threads * dma_bytes
                                )

                            lds_ptr = fx.to_llvm_ptr(
                                fx.inttoptr(
                                    fx.PointerType.get(T.i8, fx.AddressSpace.Shared),
                                    lds_ptr_i64,
                                )
                            )

                            rocdl.raw_ptr_buffer_load_lds(
                                x_rsrc,
                                lds_ptr,
                                fx.Int32(dma_bytes),
                                global_offset,
                                fx.Int32(0),
                                fx.Int32(0),
                                fx.Int32(0),
                            )

                    def prefetch_x_to_lds(base_k, lds_buffer):
                        dma_x_tile_to_lds(base_k, lds_buffer)

                def lds_load_packs_k64(curr_row_a_lds, col_base, lds_buffer):
                    col_base_swz_bytes = swizzle_xor16(
                        curr_row_a_lds, col_base, k_blocks16
                    )
                    col_base_swz = (
                        col_base_swz_bytes
                        if elem_bytes == 1
                        else (col_base_swz_bytes // 2)
                    )
                    idx_a16 = crd2idx(
                        [fx.Int32(curr_row_a_lds), fx.Int32(col_base_swz)], layout_lds
                    )
                    loaded_u8 = fx.ptr_load(
                        fx.recast_iter(fx.Uint8, lds_buffer) + fx.Int64(idx_a16),
                        result_type=fx.Vector.make_type(16, fx.Uint8),
                    )
                    a_i64x2 = fx.Vector(loaded_u8).bitcast(fx.Int64)
                    a0 = a_i64x2[0]
                    a1 = a_i64x2[1]
                    return a0, a1

                def prefetch_full_a_from_lds(lds_buffer, ku_limit=k_unroll):
                    """Load entire A tile from LDS into registers before compute."""
                    a_regs = []
                    for k_idx in range_constexpr(ku_limit):
                        col_base = col_offset_base + (k_idx * 128) // a_elem_vec_pack
                        for mi_idx in range_constexpr(m_repeat):
                            mi_val = mi_idx * 16
                            curr_row = row_a_lds + mi_val
                            a0, a1 = lds_load_packs_k64(curr_row, col_base, lds_buffer)
                            if const_expr(is_f8_a):
                                a2, a3 = lds_load_packs_k64(
                                    curr_row, col_base + 64, lds_buffer
                                )
                                a_regs.append((a0, a1, a2, a3))
                            else:
                                a_regs.append((a0, a1))
                    return a_regs

                def compute_tile(
                    acc_gate_in,
                    acc_up_in,
                    gate_b_tile_in,
                    up_b_tile_in,
                    a_tile_regs,
                    a_scale=None,
                    gate_b_scale=None,
                    up_b_scale=None,
                    *,
                    prefetch_epilogue=False,
                    ku_count=k_unroll,
                ):
                    gate_list = list(acc_gate_in)
                    single_b = mock_gate_only or gate_up_interleave
                    up_list = None if single_b else list(acc_up_in)
                    epilogue_pf = None
                    bias_pf = None
                    if const_expr(prefetch_epilogue):
                        if const_expr(enable_bias):
                            if const_expr(gate_up_interleave):
                                bias_pf = []
                                for ni in range_constexpr(num_acc_n):
                                    logical_col = (
                                        (by_n + n_tile_base) // 2
                                        + ((ni // 2) * 16)
                                        + lane_mod_16
                                    )
                                    up_off = inter_idx if (ni % 2 == 1) else 0
                                    bias_offset = expert_off_idx + up_off + logical_col
                                    bias_pf.append(
                                        load_bias_scalar(bias_rsrc, bias_offset)
                                    )
                            else:
                                gate_bias_pf = []
                                up_bias_pf = (
                                    [] if const_expr(not mock_gate_only) else None
                                )
                                for ni in range_constexpr(num_acc_n):
                                    global_n = (
                                        by_n + n_tile_base + (ni * 16) + lane_mod_16
                                    )
                                    gate_bias_pf.append(
                                        load_bias_scalar(
                                            bias_rsrc, expert_off_idx + global_n
                                        )
                                    )
                                    if const_expr(not mock_gate_only):
                                        up_bias_pf.append(
                                            load_bias_scalar(
                                                bias_rsrc,
                                                expert_off_idx + inter_idx + global_n,
                                            )
                                        )
                                bias_pf = (gate_bias_pf, up_bias_pf)
                        tw_pf = None
                        if const_expr(doweight_stage1):
                            tw_pf = []
                            lane_div_16_mul4_pf = lane_div_16 * 4
                            ii_idx_list_pf = list(range(4))
                            for mi in range_constexpr(m_repeat):
                                mi_base_pf = mi * 16
                                for ii in range_constexpr(4):
                                    row_off_pf = (
                                        lane_div_16_mul4_pf + ii_idx_list_pf[ii]
                                    )
                                    sorted_row_pf = bx_m + mi_base_pf + row_off_pf
                                    tw_pf.append(
                                        buffer_ops.buffer_load(
                                            sorted_w_rsrc,
                                            sorted_row_pf,
                                            vec_width=1,
                                            dtype=f32,
                                        )
                                    )
                        epilogue_pf = (None, tw_pf, bias_pf)

                    c0_i64 = fx.Int64(0)

                    def pack_i64x4_to_i32x8(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)

                    eff_packed = (ku_count + pack_K - 1) // pack_K
                    for ku128 in range_constexpr(eff_packed):
                        for ni in range_constexpr(num_acc_n_packed):
                            gate_bs_i32 = gate_b_scale[ku128 * num_acc_n_packed + ni]
                            gate_bs_val = fx.Vector(gate_bs_i32)[0]
                            if const_expr(not single_b):
                                up_bs_i32 = up_b_scale[ku128 * num_acc_n_packed + ni]
                                up_bs_val = fx.Vector(up_bs_i32)[0]
                            for ikxdl in range_constexpr(pack_K):
                                k_idx = ku128 * pack_K + ikxdl
                                if const_expr(k_idx < ku_count):
                                    gate_bp = gate_b_tile_in[k_idx]
                                    if const_expr(not single_b):
                                        up_bp = up_b_tile_in[k_idx]
                                    for inxdl in range_constexpr(pack_N):
                                        ni_idx = ni * pack_N + inxdl
                                        if const_expr(body_b_has_full_operand):
                                            gb128 = pack_i64x4_to_i32x8(
                                                gate_bp[0][ni_idx],
                                                gate_bp[1][ni_idx],
                                                gate_bp[2][ni_idx],
                                                gate_bp[3][ni_idx],
                                            )
                                        else:
                                            gb128 = pack_i64x4_to_i32x8(
                                                gate_bp[0][ni_idx],
                                                gate_bp[1][ni_idx],
                                                c0_i64,
                                                c0_i64,
                                            )
                                        if const_expr(not single_b):
                                            if const_expr(body_b_has_full_operand):
                                                ub128 = pack_i64x4_to_i32x8(
                                                    up_bp[0][ni_idx],
                                                    up_bp[1][ni_idx],
                                                    up_bp[2][ni_idx],
                                                    up_bp[3][ni_idx],
                                                )
                                            else:
                                                ub128 = pack_i64x4_to_i32x8(
                                                    up_bp[0][ni_idx],
                                                    up_bp[1][ni_idx],
                                                    c0_i64,
                                                    c0_i64,
                                                )
                                        for mi in range_constexpr(m_repeat_packed):
                                            a_scale_i32 = a_scale[
                                                ku128 * m_repeat_packed + mi
                                            ]
                                            a_scale_val = fx.Vector(a_scale_i32)[0]
                                            for imxdl in range_constexpr(pack_M):
                                                mi_idx = mi * pack_M + imxdl
                                                a_reg_idx = k_idx * m_repeat + mi_idx
                                                if const_expr(is_f8_a):
                                                    a0, a1, a2, a3 = a_tile_regs[
                                                        a_reg_idx
                                                    ]
                                                    a128 = pack_i64x4_to_i32x8(
                                                        a0, a1, a2, a3
                                                    )
                                                else:
                                                    a0, a1 = a_tile_regs[a_reg_idx]
                                                    a128 = pack_i64x4_to_i32x8(
                                                        a0, a1, c0_i64, c0_i64
                                                    )
                                                acc_idx = mi_idx * num_acc_n + ni_idx
                                                gate_list[acc_idx] = mixed_b_mfma(
                                                    a128,
                                                    gb128,
                                                    gate_list[acc_idx],
                                                    ikxdl * pack_M + imxdl,
                                                    a_scale_val,
                                                    ikxdl * pack_N + inxdl,
                                                    gate_bs_val,
                                                )
                                                if const_expr(not single_b):
                                                    up_list[acc_idx] = mixed_b_mfma(
                                                        a128,
                                                        ub128,
                                                        up_list[acc_idx],
                                                        ikxdl * pack_M + imxdl,
                                                        a_scale_val,
                                                        ikxdl * pack_N + inxdl,
                                                        up_bs_val,
                                                    )
                    return gate_list, up_list, epilogue_pf

                def load_a_subtile(k_idx, mi_idx, lds_buffer):
                    """Load a single A sub-tile from LDS (one ds_read)."""
                    col_base = col_offset_base + (k_idx * 128) // a_elem_vec_pack
                    mi_val = mi_idx * 16
                    curr_row = row_a_lds + mi_val
                    a0, a1 = lds_load_packs_k64(curr_row, col_base, lds_buffer)
                    if const_expr(is_f8_a):
                        a2, a3 = lds_load_packs_k64(curr_row, col_base + 64, lds_buffer)
                        return (a0, a1, a2, a3)
                    else:
                        return (a0, a1)

                single_b_pipe = mock_gate_only or gate_up_interleave
                # Count only VMEM issued after the async A copy. All per-token
                # paths use immediate block scales. Counting them as loads can
                # let the barrier pass with the copy still in flight.
                scale_phases = 0 if per_token else sum(pp_has_scale)
                async_loads_after_copy = (
                    scale_phases
                    * k_unroll_packed
                    * (
                        (0 if a_scale_one else m_repeat_packed)
                        + num_acc_n_packed * (1 if single_b_pipe else 2)
                    )
                    + sum(len(loads) for loads in pp_b_loads) * b_cells_per_ku
                )

                def compute_bmajor_mfma_phase(
                    all_a_tiles,
                    gate_b_single,
                    up_b_single,
                    a_scale_vals,
                    gate_bs_val,
                    up_bs_val,
                    gate_list,
                    up_list,
                    k_idx,
                    ni_idx,
                    ikxdl,
                    inxdl,
                ):
                    """B-major MFMA: fix one B (ni), cycle all A tiles (mi).

                    Packs B once and reuses across all mi iterations.
                    A tiles come from LDS (already available, no VMEM wait).

                    all_a_tiles: flat list indexed by [k*m_repeat + mi].
                    gate_b_single/up_b_single: (b0,b1) fp4 or (b0,b1,b2,b3) fp8 for
                      one ni; up is None under _single_b_pipe.
                    a_scale_vals: list of A scale scalars indexed by mi_packed.
                    """
                    c0_i64 = fx.Int64(0)

                    def pack(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)

                    def pack_b(b_single):
                        if const_expr(body_b_has_full_operand):
                            return pack(
                                b_single[0], b_single[1], b_single[2], b_single[3]
                            )
                        return pack(b_single[0], b_single[1], c0_i64, c0_i64)

                    gb128 = pack_b(gate_b_single)
                    if const_expr(not single_b_pipe):
                        ub128 = pack_b(up_b_single)

                    for mi_p in range_constexpr(m_repeat_packed):
                        a_scale_val = a_scale_vals[mi_p]
                        for imxdl in range_constexpr(pack_M):
                            mi_idx = mi_p * pack_M + imxdl
                            a_reg = all_a_tiles[k_idx * m_repeat + mi_idx]

                            if const_expr(is_f8_a):
                                a128 = pack(a_reg[0], a_reg[1], a_reg[2], a_reg[3])
                            else:
                                a128 = pack(a_reg[0], a_reg[1], c0_i64, c0_i64)

                            acc_idx = mi_idx * num_acc_n + ni_idx
                            gate_list[acc_idx] = mixed_b_mfma(
                                a128,
                                gb128,
                                gate_list[acc_idx],
                                ikxdl * pack_M + imxdl,
                                a_scale_val,
                                ikxdl * pack_N + inxdl,
                                gate_bs_val,
                            )
                            if const_expr(not single_b_pipe):
                                up_list[acc_idx] = mixed_b_mfma(
                                    a128,
                                    ub128,
                                    up_list[acc_idx],
                                    ikxdl * pack_M + imxdl,
                                    a_scale_val,
                                    ikxdl * pack_N + inxdl,
                                    up_bs_val,
                                )

                def interleaved_half(
                    lds_read,
                    lds_write,
                    next_k_dma_py,
                    next_k_load,
                    prev_a_tile,
                    prev_gate_w,
                    prev_up_w,
                    prev_a_scale,
                    prev_gate_bs,
                    prev_up_bs,
                    acc_gate,
                    acc_up,
                ):
                    """One flatmm-style interleaved half-iteration (deep pipeline).

                    Generalized for arbitrary m_repeat (block_m=32, 64, ...).
                    DMA targets lds_write (OTHER buffer) while ds_read uses
                    lds_read (already DMA'd in previous half).

                    Interleaving schedule (per half):
                      Phase 0: scale VMEM + 2 ds_read(A) -> 4 MFMA(prev)
                      Phase 1..N: B VMEM(distributed) + 2 ds_read(A, if avail) -> 4 MFMA(prev)
                      Phase N+1..: remaining B VMEM -> 4 MFMA(prev)
                    """
                    abs_k = body_k_base_idx + next_k_load
                    bk = abs_k // b_byte_div
                    sk = abs_k // (pack_K * 128)
                    k_off = sk * layout_b_scale.stride_k0

                    rocdl.sched_barrier(0)
                    if const_expr(heterogeneous_b and use_async_copy):
                        barrier(vmcnt=0)
                    elif const_expr(use_async_copy):
                        # The last half's async copy into lds_read has landed once
                        # at most the loads issued after it are outstanding; the
                        # sched_barrier after the copy keeps them after it.
                        barrier(vmcnt=min(async_loads_after_copy, 63), lgkmcnt=0)
                    else:
                        rocdl.s_waitcnt(body_vmcnt_before_barrier)
                        barrier()
                    rocdl.sched_barrier(0)

                    abs_k_dma = body_k_base_idx + next_k_dma_py
                    if const_expr(use_async_copy and next_k_dma_py < int(klen)):
                        prefetch_x_to_lds(abs_k_dma, lds_write)
                    if const_expr(use_async_copy and not heterogeneous_b):
                        rocdl.sched_barrier(0)
                    if const_expr(not use_async_copy):
                        x_regs = load_x_tile(abs_k_dma)

                    prev_asvs = []
                    for i_as in range_constexpr(len(prev_a_scale)):
                        prev_asvs.append(fx.Vector(prev_a_scale[i_as])[0])
                    prev_gsv_list = []
                    for i_gs in range_constexpr(len(prev_gate_bs)):
                        prev_gsv_list.append(fx.Vector(prev_gate_bs[i_gs])[0])
                    if const_expr(not single_b_pipe):
                        prev_usv_list = []
                        for i_us in range_constexpr(len(prev_up_bs)):
                            prev_usv_list.append(fx.Vector(prev_up_bs[i_us])[0])

                    a_all = {}
                    b_gate_all = {}
                    b_up_all = {}

                    for _p in range_constexpr(pipe_n_phases):
                        if const_expr(pp_has_scale[_p]):
                            new_as_list = []
                            new_gs_list = []
                            new_us_list = [] if const_expr(not single_b_pipe) else None
                            for ku_s in range_constexpr(k_unroll_packed):
                                ku_off = k_off + ku_s * layout_b_scale.stride_k0
                                for mi_p in range_constexpr(m_repeat_packed):
                                    if const_expr(a_scale_one):
                                        new_as_list.append(as1_const)
                                    else:
                                        raw_as = buffer_ops.buffer_load(
                                            sx_rsrc,
                                            a_scale_bases[mi_p] + ku_off,
                                            vec_width=1,
                                            dtype=T.i32,
                                            cache_modifier=0,
                                        )
                                        new_as_list.append(rearrange_a_scale(raw_as))
                                for gs_ni in range_constexpr(num_acc_n_packed):
                                    gs_raw = load_w_block_scale(
                                        weight_scale_rsrc,
                                        gate_scale_bases[gs_ni] + ku_off,
                                        vec_width=1,
                                        dtype=T.i32,
                                        cache_modifier=0,
                                    )
                                    new_gs_list.append(rearrange_b_scale(gs_raw))
                                if const_expr(not single_b_pipe):
                                    for us_ni in range_constexpr(num_acc_n_packed):
                                        us_raw = load_w_block_scale(
                                            weight_scale_rsrc,
                                            up_scale_bases[us_ni] + ku_off,
                                            vec_width=1,
                                            dtype=T.i32,
                                            cache_modifier=0,
                                        )
                                        new_us_list.append(rearrange_b_scale(us_raw))

                        for b_j in range_constexpr(len(pp_b_loads[_p])):
                            b_type, b_ku, b_ni = pp_b_loads[_p][b_j]
                            if const_expr(b_type == "gate"):
                                b_gate_all[(b_ku, b_ni)] = load_b_packs_k64(
                                    bk,
                                    b_ku,
                                    gate_n_blk_list[b_ni],
                                    gate_n_intra_list[b_ni],
                                )
                            else:
                                b_up_all[(b_ku, b_ni)] = load_b_packs_k64(
                                    bk,
                                    b_ku,
                                    up_n_blk_list[b_ni],
                                    up_n_intra_list[b_ni],
                                )

                        rocdl.sched_barrier(0)
                        for a_j in range_constexpr(len(pp_a_reads[_p])):
                            ak, ami = pp_a_reads[_p][a_j]
                            a_all[(ak, ami)] = load_a_subtile(
                                ak,
                                ami,
                                lds_read,
                            )
                        rocdl.sched_barrier(0)

                        rocdl.s_setprio(1)
                        for m_j in range_constexpr(len(pp_mfma[_p])):
                            k_idx, ni_idx, ikxdl, inxdl, ku128 = pp_mfma[_p][m_j]
                            ni_packed_idx = ni_idx // pack_N

                            def mk_single(tile_entry, ni):
                                if const_expr(body_b_has_full_operand):
                                    return (
                                        tile_entry[0][ni],
                                        tile_entry[1][ni],
                                        tile_entry[2][ni],
                                        tile_entry[3][ni],
                                    )
                                return (tile_entry[0][ni], tile_entry[1][ni])

                            up_b_single = (
                                mk_single(prev_up_w[k_idx], ni_idx)
                                if not single_b_pipe
                                else None
                            )
                            as_off = ku128 * m_repeat_packed
                            bs_idx = ku128 * num_acc_n_packed + ni_packed_idx
                            compute_bmajor_mfma_phase(
                                prev_a_tile,
                                mk_single(prev_gate_w[k_idx], ni_idx),
                                up_b_single,
                                prev_asvs[as_off : as_off + m_repeat_packed],
                                prev_gsv_list[bs_idx],
                                (prev_usv_list[bs_idx] if not single_b_pipe else None),
                                acc_gate,
                                acc_up,
                                k_idx,
                                ni_idx,
                                ikxdl,
                                inxdl,
                            )
                        rocdl.s_setprio(0)
                        rocdl.sched_barrier(0)

                    cur_a_tile = []
                    for k in range_constexpr(k_unroll):
                        for mi in range_constexpr(m_repeat):
                            cur_a_tile.append(a_all[(k, mi)])

                    cur_gate_w = []
                    cur_up_w = None if single_b_pipe else []
                    for ku in range_constexpr(k_unroll):
                        g_packs0, g_packs1, g_packs2, g_packs3 = [], [], [], []
                        u_packs0, u_packs1, u_packs2, u_packs3 = [], [], [], []
                        for ni in range_constexpr(num_acc_n):
                            g = b_gate_all[(ku, ni)]
                            g_packs0.append(g[0])
                            g_packs1.append(g[1])
                            if const_expr(body_b_has_full_operand):
                                g_packs2.append(g[2])
                                g_packs3.append(g[3])
                            if const_expr(not single_b_pipe):
                                u = b_up_all[(ku, ni)]
                                u_packs0.append(u[0])
                                u_packs1.append(u[1])
                                if const_expr(body_b_has_full_operand):
                                    u_packs2.append(u[2])
                                    u_packs3.append(u[3])
                        cur_gate_w.append((g_packs0, g_packs1, g_packs2, g_packs3))
                        if const_expr(not single_b_pipe):
                            cur_up_w.append((u_packs0, u_packs1, u_packs2, u_packs3))

                    cur_a_scale = []
                    for i_as in range_constexpr(len(new_as_list)):
                        cur_a_scale.append(
                            fx.Vector.from_elements(
                                [new_as_list[i_as]],
                                i32_t,
                            )
                        )
                    cur_gate_bs = []
                    for i_gs in range_constexpr(len(new_gs_list)):
                        cur_gate_bs.append(
                            fx.Vector.from_elements([new_gs_list[i_gs]], i32_t)
                        )
                    if const_expr(not single_b_pipe):
                        cur_up_bs = []
                        for i_us in range_constexpr(len(new_us_list)):
                            cur_up_bs.append(
                                fx.Vector.from_elements([new_us_list[i_us]], i32_t)
                            )
                    else:
                        cur_up_bs = None

                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs, lds_write)

                    return (
                        cur_a_tile,
                        cur_gate_w,
                        cur_up_w,
                        cur_a_scale,
                        cur_gate_bs,
                        cur_up_bs,
                        acc_gate,
                        acc_up,
                    )

                rocdl.sched_barrier(0)

                k0 = body_k_base_idx
                if const_expr(use_async_copy):
                    prefetch_x_to_lds(k0, body_lds_x_pong)
                else:
                    x_regs0 = load_x_tile(k0)
                    store_x_tile_to_lds(x_regs0, body_lds_x_pong)
                rocdl.sched_barrier(0)
                k0_scale = body_k_base_idx // (pack_K * 128)
                a_scale_pong, gate_bs_pong, up_bs_pong = prefetch_ab_scale_tile(
                    k0_scale
                )
                c_tile_m_idx = tile_m
                tid_in_range = fx.Index(tx) < c_tile_m_idx

                def _tid_then():
                    tid_row = bx_m + tx
                    tid_val = buffer_ops.buffer_load(
                        sorted_rsrc, tid_row, vec_width=1, dtype=T.i32
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements([tid_val], fx.Int32),
                        lds_tid + fx.Int32(tx),
                    )

                @flyc.jit
                def _tid_dispatch():
                    if tid_in_range:
                        _tid_then()

                if const_expr(pt_k128):
                    _pt_copy_sorted_ids()
                else:
                    _tid_dispatch()

                acc_gate = [acc_init] * num_acc_n * m_repeat
                acc_up = (
                    [acc_init] * num_acc_n * m_repeat if not single_b_pipe else None
                )

                k1 = body_k_base_idx + tile_k
                rocdl.sched_barrier(0)
                if const_expr(pt_lookahead):
                    # Keep the weight loads younger than their A copy.
                    # A workgroup barrier alone does not constrain LLVM scheduling.
                    gate_w0, up_w0 = load_b_tile(k0)
                    rocdl.sched_barrier(0)
                    barrier(vmcnt=async_loads_after_copy, lgkmcnt=0)
                    rocdl.sched_barrier(0)
                    if const_expr(klen > tile_k):
                        prefetch_x_to_lds(k1, body_lds_x_ping)
                        rocdl.sched_barrier(0)
                        gate_ahead, up_ahead = load_b_tile(k1)
                else:
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k1, body_lds_x_ping)
                    else:
                        x_regs_prime = load_x_tile(k1)
                        store_x_tile_to_lds(x_regs_prime, body_lds_x_ping)

                    k0_b = body_k_base_idx // b_byte_div
                    gate_w0, up_w0 = load_b_tile(k0_b)
                    if const_expr(use_async_copy):
                        rocdl.s_waitcnt(0)
                    gpu.barrier()
                rocdl.sched_barrier(0)
                a_tile_pong = prefetch_full_a_from_lds(body_lds_x_pong)

                rocdl.sched_barrier(0)
                if const_expr(not pt_lookahead):
                    rocdl.s_waitcnt(6)

                num_k_tiles_py = int(klen) // int(tile_k)
                odd_k_tiles = (num_k_tiles_py % 2) == 1
                tail_tiles = 1 if odd_k_tiles else 2
                k_main2_py = (num_k_tiles_py - tail_tiles) * int(tile_k)
                if const_expr(k_main2_py < 0):
                    k_main2_py = 0

                gate_w_pong = gate_w0
                up_w_pong = up_w0

                rocdl.sched_barrier(0)

                if const_expr(pt_lookahead and num_k_tiles_py > 1):
                    # Compute tile i while reading A[i+1] from LDS and fetching
                    # both operands of tile i+2. All block scales are constant.
                    lds_read, lds_write = body_lds_x_ping, body_lds_x_pong
                    for next_k in range_constexpr(2 * tile_k, int(klen), tile_k):
                        (
                            a_tile_pong,
                            gate_next,
                            up_next,
                            _,
                            _,
                            _,
                            acc_gate,
                            acc_up,
                        ) = interleaved_half(
                            lds_read,
                            lds_write,
                            next_k,
                            next_k,
                            a_tile_pong,
                            gate_w_pong,
                            up_w_pong,
                            a_scale_pong,
                            gate_bs_pong,
                            up_bs_pong,
                            acc_gate,
                            acc_up,
                        )
                        gate_w_pong, gate_ahead = gate_ahead, gate_next
                        up_w_pong, up_ahead = up_ahead, up_next
                        lds_read, lds_write = lds_write, lds_read

                    # The final A tile is already in flight. Read it while the
                    # penultimate tile computes, then use the common epilogue.
                    barrier(vmcnt=async_loads_after_copy, lgkmcnt=0)
                    rocdl.sched_barrier(0)
                    a_last = prefetch_full_a_from_lds(lds_read)
                    acc_gate, acc_up, _ = compute_tile(
                        acc_gate,
                        acc_up,
                        gate_w_pong,
                        up_w_pong,
                        a_tile_pong,
                        a_scale_pong,
                        gate_bs_pong,
                        up_bs_pong,
                    )
                    a_tile_pong = a_last
                    gate_w_pong, up_w_pong = gate_ahead, up_ahead
                elif const_expr(k_main2_py > 0):
                    for k_iv_py in range_constexpr(0, k_main2_py, tile_k * 2):
                        next_k_load_1 = k_iv_py + tile_k
                        next_k_load_2 = k_iv_py + tile_k * 2
                        next_k_dma_1 = k_iv_py + tile_k * 2
                        next_k_dma_2 = k_iv_py + tile_k * 3

                        (
                            a_tile_ping,
                            gate_w_ping,
                            up_w_ping,
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                            acc_gate,
                            acc_up,
                        ) = interleaved_half(
                            body_lds_x_ping,
                            body_lds_x_pong,
                            next_k_dma_1,
                            next_k_load_1,
                            a_tile_pong,
                            gate_w_pong,
                            up_w_pong,
                            a_scale_pong,
                            gate_bs_pong,
                            up_bs_pong,
                            acc_gate,
                            acc_up,
                        )

                        (
                            a_tile_pong,
                            gate_w_pong,
                            up_w_pong,
                            a_scale_pong,
                            gate_bs_pong,
                            up_bs_pong,
                            acc_gate,
                            acc_up,
                        ) = interleaved_half(
                            body_lds_x_pong,
                            body_lds_x_ping,
                            next_k_dma_2,
                            next_k_load_2,
                            a_tile_ping,
                            gate_w_ping,
                            up_w_ping,
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                            acc_gate,
                            acc_up,
                        )

                if const_expr(pt_lookahead or odd_k_tiles):
                    acc_gate, acc_up, epilogue_pf = compute_tile(
                        acc_gate,
                        acc_up,
                        gate_w_pong,
                        up_w_pong,
                        a_tile_pong,
                        a_scale_pong,
                        gate_bs_pong,
                        up_bs_pong,
                        prefetch_epilogue=True,
                        ku_count=tail_ku if pad_ku_skip > 0 else k_unroll,
                    )
                elif const_expr(ptpc_pipeline):
                    # Ping already holds the last A tile. Drain the pipeline
                    # with its LDS reads and B loads, stopping DMA at klen.
                    (
                        a_tile_ping,
                        gate_w_ping,
                        up_w_ping,
                        a_scale_ping,
                        gate_bs_ping,
                        up_bs_ping,
                        acc_gate,
                        acc_up,
                    ) = interleaved_half(
                        body_lds_x_ping,
                        body_lds_x_pong,
                        klen,
                        klen - tile_k,
                        a_tile_pong,
                        gate_w_pong,
                        up_w_pong,
                        a_scale_pong,
                        gate_bs_pong,
                        up_bs_pong,
                        acc_gate,
                        acc_up,
                    )
                else:
                    k_tail_rel = klen - tile_k
                    k_tail1 = body_k_base_idx + k_tail_rel
                    x_regs_ping = []
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k_tail1, body_lds_x_ping)
                    else:
                        x_regs_ping = load_x_tile(k_tail1)
                    if const_expr(pad_ku_skip > 0):
                        gate_w_ping, up_w_ping = load_b_tile(
                            k_tail1 // b_byte_div,
                            ku_limit=tail_ku,
                        )
                        (
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                        ) = prefetch_ab_scale_tile(
                            k_tail1 // (pack_K * 128),
                            ku_packed_limit=tail_ku_packed,
                        )
                    else:
                        gate_w_ping, up_w_ping = load_b_tile(k_tail1 // b_byte_div)
                        (
                            a_scale_ping,
                            gate_bs_ping,
                            up_bs_ping,
                        ) = prefetch_ab_scale_tile(k_tail1 // (pack_K * 128))
                    acc_gate, acc_up, _ = compute_tile(
                        acc_gate,
                        acc_up,
                        gate_w_pong,
                        up_w_pong,
                        a_tile_pong,
                        a_scale_pong,
                        gate_bs_pong,
                        up_bs_pong,
                    )
                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs_ping, body_lds_x_ping)
                    rocdl.s_waitcnt(0)
                    barrier()
                    if const_expr(pad_ku_skip > 0):
                        a_tile_ping = prefetch_full_a_from_lds(
                            body_lds_x_ping, ku_limit=tail_ku
                        )
                    else:
                        a_tile_ping = prefetch_full_a_from_lds(body_lds_x_ping)

                if const_expr(not (pt_lookahead or odd_k_tiles)):
                    acc_gate, acc_up, epilogue_pf = compute_tile(
                        acc_gate,
                        acc_up,
                        gate_w_ping,
                        up_w_ping,
                        a_tile_ping,
                        a_scale_ping,
                        gate_bs_ping,
                        up_bs_ping,
                        prefetch_epilogue=True,
                        ku_count=tail_ku if pad_ku_skip > 0 else k_unroll,
                    )

                bias_pf = None
                if const_expr(epilogue_pf is not None):
                    _, _, bias_pf = epilogue_pf

                activation_params = SituParams(
                    f32_situ_beta,
                    f32_situ_beta_rcp,
                    f32_situ_linear_beta,
                    f32_situ_linear_beta_rcp,
                    swiglu_neg_limit,
                )

                def activate_pair(g, u):
                    if const_expr(act == "silu"):
                        # Some models leave the dense shared expert unclamped.
                        # ``shared_b`` specializes the whole tile, so
                        # disabling the clamp here adds no per-lane divergence.
                        activation_neg_limit = (
                            fx.Float32(float("-inf"))
                            if const_expr(shared_b and not clamp_shared)
                            else swiglu_neg_limit
                        )
                        g, u = clamp_gate_up(g, u, activation_neg_limit)
                        return silu_mul_batch([g], [u])[0]
                    return gate_up_act(act, [g], [u], activation_params)[0]

                def act_vec4(gate_v4, up_v4):
                    """Dispatch activation based on `act` parameter."""
                    if const_expr(shared_b and need_fp8):
                        gate_v4 = gate_v4.to(fx.BFloat16).to(fx.Float32)
                        up_v4 = up_v4.to(fx.BFloat16).to(fx.Float32)
                    result = fx.Vector.from_elements(
                        [
                            activate_pair(fx.Vector(gate_v4)[i], fx.Vector(up_v4)[i])
                            for i in range_constexpr(4)
                        ],
                        f32_t,
                    )
                    if const_expr(shared_b and need_fp8):
                        result = result.to(fx.BFloat16).to(fx.Float32)
                    return result

                def act_elem(g, u):
                    """Scalar activation, byte-identical per-element to _act_vec4.
                    Used by the fused k-split epilogue (operates on summed f32
                    gate/up scalars in the CShuffle read phase)."""
                    if const_expr(shared_b and need_fp8):
                        g = g.to(fx.BFloat16).to(fx.Float32)
                        u = u.to(fx.BFloat16).to(fx.Float32)
                    result = activate_pair(g, u)
                    if const_expr(shared_b and need_fp8):
                        result = result.to(fx.BFloat16).to(fx.Float32)
                    return result

                kwave_fused = const_expr(
                    k_wave > 1
                    and not enable_bias
                    and not is_splitk
                    and not gate_up_interleave
                    and need_quant
                )

                if const_expr(k_wave > 1 and not kwave_fused):
                    has_up = const_expr(acc_up is not None)
                    nm = num_acc_n * m_repeat
                    grp_stride = 64 * nm
                    scr_g = fx.recast_iter(fx.Float32, base_ptr_pong)
                    if const_expr(has_up):
                        scr_u = fx.recast_iter(fx.Float32, base_ptr_ping)
                    c_gs = grp_stride
                    c4 = 4
                    c64 = 64
                    my_base = wave_id * c_gs + lane_id
                    gpu.barrier()
                    for ai in range_constexpr(nm):
                        sidx = (my_base + ai * c64) * c4
                        fx.ptr_store(fx.Vector(acc_gate[ai]), scr_g + fx.Int64(sidx))
                        if const_expr(has_up):
                            fx.ptr_store(fx.Vector(acc_up[ai]), scr_u + fx.Int64(sidx))
                    gpu.barrier()
                    for ai in range_constexpr(nm):
                        ai_off = ai * c64 + lane_id
                        gvs = []
                        uvs = []
                        for g in range_constexpr(k_wave):
                            peer = (g * num_n_waves) + wave_n_id
                            pidx = (peer * c_gs + ai_off) * c4
                            gvs.append(
                                fx.ptr_load(
                                    scr_g + fx.Int64(pidx), result_type=vec4_f32
                                ).ir_value()
                            )
                            if const_expr(has_up):
                                uvs.append(
                                    fx.ptr_load(
                                        scr_u + fx.Int64(pidx), result_type=vec4_f32
                                    ).ir_value()
                                )

                        sg = gvs[0]
                        for g in range_constexpr(1, k_wave):
                            sg = sg + gvs[g]
                        acc_gate[ai] = sg
                        if const_expr(has_up):
                            su = uvs[0]
                            for g in range_constexpr(1, k_wave):
                                su = su + uvs[g]
                            acc_up[ai] = su
                    # No trailing barrier: CShuffle's leading barrier already gates

                if const_expr(per_token):
                    # sum * (channel scale of W) * (scale of the row's token).
                    for mi in range_constexpr(m_repeat):
                        row_scales = []
                        if const_expr(pt_lookahead):
                            # The initial DMA barrier also publishes the sorted IDs.
                            row_base = mi * 16 + lane_div_16 * 4
                            tids = fx.ptr_load(
                                lds_tid + fx.Int32(row_base),
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                        for ii in range_constexpr(4):
                            sorted_row_pt = bx_m + mi * 16 + lane_div_16 * 4 + ii
                            if const_expr(pt_lookahead):
                                tid_pt = tids[ii] & mask24
                            else:
                                tid_pt = buffer_ops.buffer_load(
                                    sorted_rsrc, sorted_row_pt, vec_width=1, dtype=T.i32
                                ) & fx.Int32(0xFFFFFF)
                            # Padding rows carry no token: read token 0 (their
                            # output row is never stored).
                            tok_pt = (fx.Uint32(tid_pt) < fx.Uint32(tokens_i32)).select(
                                tid_pt, fx.Int32(0)
                            )
                            row_sc = buffer_ops.buffer_load(
                                pt_ax_rsrc, tok_pt, vec_width=1, dtype=T.f32
                            )
                            if const_expr(doweight_stage1):
                                # The routed weight scales gate and up BEFORE the
                                # activation (CK / torch_moe_stage1), not its result.
                                if const_expr(
                                    epilogue_pf is not None
                                    and epilogue_pf[1] is not None
                                ):
                                    row_sc = row_sc * epilogue_pf[1][mi * 4 + ii]
                                else:
                                    row_sc = row_sc * buffer_ops.buffer_load(
                                        sorted_w_rsrc,
                                        sorted_row_pt,
                                        vec_width=1,
                                        dtype=f32,
                                    )
                            row_scales.append(row_sc)
                        row_vec = fx.Vector.from_elements(row_scales, f32_t)
                        for ni in range_constexpr(num_acc_n):
                            aidx = mi * num_acc_n + ni
                            bn = by_n + n_tile_base + (ni * 16) + lane_mod_16
                            g_sc = buffer_ops.buffer_load(
                                sw_rsrc, expert_off_idx + bn, vec_width=1, dtype=T.f32
                            )
                            acc_gate[aidx] = (
                                acc_gate[aidx]
                                * fx.Vector.from_elements([g_sc] * 4, f32_t)
                                * row_vec
                            )
                            if const_expr(not mock_gate_only):
                                u_sc = buffer_ops.buffer_load(
                                    sw_rsrc,
                                    expert_off_idx + inter_idx + bn,
                                    vec_width=1,
                                    dtype=T.f32,
                                )
                                acc_up[aidx] = (
                                    acc_up[aidx]
                                    * fx.Vector.from_elements([u_sc] * 4, f32_t)
                                    * row_vec
                                )

                if const_expr(enable_bias and not is_splitk):
                    bias_up_vals = None
                    if const_expr(bias_pf is not None):
                        if const_expr(gate_up_interleave):
                            bias_gate_vals = bias_pf
                        else:
                            bias_gate_vals, bias_up_vals = bias_pf
                    else:
                        bias_gate_vals = []
                        for ni in range_constexpr(num_acc_n):
                            if const_expr(gate_up_interleave):
                                logical_col = (
                                    (by_n + n_tile_base) // 2
                                    + ((ni // 2) * 16)
                                    + lane_mod_16
                                )
                                up_off = inter_idx if (ni % 2 == 1) else 0
                                bias_off = expert_off_idx + up_off + logical_col
                            else:
                                bn = by_n + n_tile_base + (ni * 16) + lane_mod_16
                                bias_off = expert_off_idx + bn
                            bias_gate_vals.append(load_bias_scalar(bias_rsrc, bias_off))
                        if const_expr(not (mock_gate_only or gate_up_interleave)):
                            bias_up_vals = []
                            for ni in range_constexpr(num_acc_n):
                                bn = by_n + n_tile_base + (ni * 16) + lane_mod_16
                                bias_up_vals.append(
                                    load_bias_scalar(
                                        bias_rsrc, expert_off_idx + inter_idx + bn
                                    )
                                )
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(num_acc_n):
                            aidx = mi * num_acc_n + ni
                            bsplat = fx.Vector.from_elements(
                                [bias_gate_vals[ni]] * 4, f32_t
                            )
                            acc_gate[aidx] = acc_gate[aidx] + bsplat

                    if const_expr(not (mock_gate_only or gate_up_interleave)):
                        for mi in range_constexpr(m_repeat):
                            for ni in range_constexpr(num_acc_n):
                                aidx = mi * num_acc_n + ni
                                bsplat = fx.Vector.from_elements(
                                    [bias_up_vals[ni]] * 4, f32_t
                                )
                                acc_up[aidx] = acc_up[aidx] + bsplat

                if const_expr(gate_up_interleave and not is_splitk):
                    gui_out_n = num_acc_n // pack_N
                    acc = [None] * (gui_out_n * m_repeat)
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(gui_out_n):
                            g_idx = mi * num_acc_n + ni * pack_N
                            u_idx = g_idx + 1
                            out_idx = mi * gui_out_n + ni
                            acc[out_idx] = act_vec4(acc_gate[g_idx], acc_gate[u_idx])
                elif const_expr(not is_splitk and not kwave_fused):
                    acc = [None] * (int(num_acc_n) * int(m_repeat))
                    for mi in range_constexpr(m_repeat):
                        for ni in range_constexpr(num_acc_n):
                            aidx = mi * num_acc_n + ni
                            acc[aidx] = act_vec4(acc_gate[aidx], acc_up[aidx])

                tw_pf = None
                bias_pf = None
                if const_expr(epilogue_pf is not None):
                    _, tw_pf, bias_pf = epilogue_pf

                mask24_i32 = fx.Int32(0xFFFFFF)
                topk_i32_v = topk_i32
                tokens_i32_v = tokens_i32

                out_base_i64 = fx.Int64(fx.ptrtoint(arg_out))
                out_base_idx = fx.Index(out_base_i64)

                if const_expr(lds_out is None):
                    raise RuntimeError("CShuffle epilogue requires lds_out")

                # per_token already weighted gate / up before the activation.
                apply_weight = doweight_stage1 and not is_splitk and not per_token

                def write_row_to_lds(
                    *,
                    mi: int,
                    ii: int,
                    row_in_tile,
                    row,
                    row_base_lds,
                    col_base_local,
                    num_acc_n: int,
                    lds_out,
                ):
                    if const_expr(apply_weight):
                        tw_idx = (mi * 4) + ii
                        if const_expr(tw_pf is not None):
                            tw = tw_pf[tw_idx]
                        else:
                            tw = buffer_ops.buffer_load(
                                sorted_w_rsrc, row, vec_width=1, dtype=f32
                            )
                    for ni in range_constexpr(num_acc_n):
                        col_local = col_base_local + (ni * 16)
                        acc_idx = mi * num_acc_n + ni
                        v = fx.Vector(acc[acc_idx])[ii]
                        if const_expr(apply_weight):
                            v = v * tw
                        if const_expr(need_quant):
                            lds_idx = row_base_lds + col_local
                            fx.ptr_store(
                                fx.Vector.from_elements([v], fx.Float32),
                                lds_out + fx.Int32(lds_idx),
                            )
                        else:
                            out_ty = fx.Numeric.from_ir_type(out_elem())
                            v_out = v.to(out_ty)
                            lds_idx = row_base_lds + col_local
                            out_fly_dtype = fx.BFloat16 if out_is_bf16 else fx.Float16
                            fx.ptr_store(
                                fx.Vector.from_elements([v_out], out_fly_dtype),
                                lds_out + fx.Int32(lds_idx),
                            )

                out_row_stride = (
                    inter_dim * 2 * out_elem_bytes
                    if is_splitk
                    else (
                        inter_dim // 2
                        if need_fp4
                        else (inter_dim if need_fp8 else inter_dim * out_elem_bytes)
                    )
                )

                def precompute_row(*, row_local, row):
                    fused2 = fx.ptr_load(lds_tid + fx.Int32(row_local)).ir_value()
                    row_i32 = fx.Int32(row)
                    row_valid0 = fx.Uint32(row_i32) < fx.Uint32(num_valid_i32)
                    t = fused2 & mask24_i32
                    s = fused2 >> 24
                    t_ok = fx.Uint32(t) < fx.Uint32(tokens_i32_v)
                    s_ok = fx.Uint32(s) < fx.Uint32(topk_i32_v)
                    row_valid = row_valid0 & (t_ok & s_ok)
                    t_idx = fx.Index(t)
                    s_idx = fx.Index(s)
                    ts_idx = t_idx * topk + s_idx
                    if const_expr(v2_output_layout):
                        payload_row_idx = row
                    else:
                        payload_row_idx = ts_idx
                    row_byte_base = out_base_idx + payload_row_idx * out_row_stride
                    return ((fused2, row_byte_base), row_valid)

                e_vec = e_vec_s1
                e_vec_sk = 2
                cshuffle_nlane = min(32, tile_n // e_vec)
                cshuffle_nlane_sk = min(32, tile_n // e_vec_sk)

                c0_i32 = fx.Int32(0)
                c1_i32 = fx.Int32(1)
                c2_i32 = fx.Int32(2)
                c3_i32 = fx.Int32(3)
                c4_i32 = fx.Int32(4)
                c5_i32 = fx.Int32(5)
                c15_i32 = fx.Int32(15)
                c22_i32 = fx.Int32(22)
                c23_i32 = fx.Int32(23)
                c28_i32 = fx.Int32(28)
                c31_i32 = fx.Int32(31)
                c32_i32 = fx.Int32(32)
                c64_i32 = fx.Int32(64)
                c254_i32 = fx.Int32(254)
                c256_i32 = fx.Int32(256)
                c0xFF800000_i32 = fx.Int32(0xFF800000)
                c0x400000_i32 = fx.Int32(0x400000)
                c0x7FFFFFFF_i32 = fx.Int32(0x7FFFFFFF)
                c0x80000000_i32 = fx.Int32(0x80000000)
                c0x3F800000_i32 = fx.Int32(0x3F800000)
                c0x40C00000_i32 = fx.Int32(0x40C00000)
                c0x4A800000_i32 = fx.Int32(0x4A800000)
                c0xC11FFFFF_i32 = fx.Int32(0xC11FFFFF)
                c0x7_i32 = fx.Int32(0x7)
                c0_f32 = fx.Float32(0.0)

                fp_headroom = 2 if need_fp4 else (8 if need_fp8 else 0)
                c_headroom_i32 = fx.Int32(fp_headroom)

                def f32_to_e2m1(qx_f32):
                    """Convert a scaled f32 value to fp4 (e2m1) 4-bit integer."""
                    qx = qx_f32.bitcast(fx.Int32)
                    s = qx & c0x80000000_i32
                    qx_abs = qx & c0x7FFFFFFF_i32
                    denormal_mask = fx.Uint32(qx_abs) < fx.Uint32(c0x3F800000_i32)
                    normal_mask = (fx.Uint32(qx_abs) < fx.Uint32(c0x40C00000_i32)) & (
                        fx.Uint32(qx_abs) >= fx.Uint32(c0x3F800000_i32)
                    )

                    denorm_f32 = qx_abs.bitcast(fx.Float32) + c0x4A800000_i32.bitcast(
                        fx.Float32
                    )
                    denormal_x = denorm_f32.bitcast(fx.Int32) - c0x4A800000_i32

                    mant_odd = (qx_abs >> c22_i32) & c1_i32
                    normal_x = qx_abs + c0xC11FFFFF_i32 + mant_odd
                    normal_x = normal_x >> c22_i32

                    e2m1 = normal_mask.select(normal_x, c0x7_i32)
                    e2m1 = denormal_mask.select(denormal_x, e2m1)
                    return (s >> c28_i32) | e2m1

                if const_expr(need_sort):
                    n32_sort = sorted_scale_cols_i32 * c32_i32

                sk_n_offset = [0]

                def store_pair(*, row_local, row, row_ctx, col_pair0, col_g0, frag):
                    _fused, row_byte_base = row_ctx
                    if const_expr(need_quant and not is_splitk):
                        frag_vals = []
                        for i in range_constexpr(e_vec):
                            frag_vals.append(fx.Vector(frag)[i])

                        local_max = c0_f32
                        for i in range_constexpr(e_vec):
                            abs_v = fx.math.absf(frag_vals[i])
                            local_max = fx.maximumf(local_max, abs_v)

                        for si in range_constexpr(num_shuffle_steps_s1):
                            off = fx.Int32(shuffle_dists_s1[si])
                            peer = local_max.shuffle_xor(off, c64_i32)
                            local_max = fx.maximumf(local_max, peer)

                        max_i32 = local_max.bitcast(fx.Uint32)
                        max_rounded = (max_i32 + c0x400000_i32) & fx.Uint32(
                            c0xFF800000_i32
                        )
                        exp_field = max_rounded >> c23_i32
                        e8m0_biased = fx.max(
                            fx.Int32(exp_field) - c_headroom_i32, c0_i32
                        )

                        quant_exp = c254_i32 - e8m0_biased
                        quant_scale = (quant_exp << c23_i32).bitcast(fx.Float32)

                        if const_expr(need_fp4):
                            packed_i32 = c0_i32
                            native_scale = (e8m0_biased << c23_i32).bitcast(fx.Float32)
                            for k in range_constexpr(e_vec // 2):
                                src0 = frag_vals[2 * k]
                                src1 = frag_vals[2 * k + 1]
                                packed_i32 = rocdl.cvt_scalef32_pk_fp4_f32(
                                    T.i32,
                                    fx.as_ir_value(packed_i32),
                                    src0.ir_value(),
                                    src1.ir_value(),
                                    native_scale.ir_value(),
                                    k,
                                )

                            ptr_addr_idx = row_byte_base + col_g0 // 2
                            pack_bytes = e_vec // 2
                            if const_expr(pack_bytes == 1):
                                store_val = fx.Int8(packed_i32)
                                fx.generic_store(
                                    _idx_to_fly_ptr(ptr_addr_idx, store_val, 1),
                                    store_val,
                                    nontemporal=True,
                                )
                            elif const_expr(pack_bytes == 2):
                                store_val = fx.Int16(packed_i32)
                                fx.generic_store(
                                    _idx_to_fly_ptr(ptr_addr_idx, store_val, 2),
                                    store_val,
                                    nontemporal=True,
                                )
                            else:
                                packed_raw = (
                                    packed_i32._value
                                    if hasattr(packed_i32, "_value")
                                    else packed_i32
                                )
                                fx.generic_store(
                                    _idx_to_fly_ptr(ptr_addr_idx, packed_raw, 4),
                                    packed_raw,
                                    nontemporal=True,
                                )

                        elif const_expr(need_fp8):
                            scaled_vals = []
                            for i in range_constexpr(e_vec):
                                scaled_vals.append(frag_vals[i] * quant_scale)

                            ptr_addr_idx = row_byte_base + col_g0
                            if const_expr(e_vec <= 4):
                                packed_i32 = c0_i32
                                for w in range_constexpr(e_vec // 2):
                                    packed_i32 = rocdl.cvt_pk_fp8_f32(
                                        T.i32,
                                        scaled_vals[2 * w],
                                        scaled_vals[2 * w + 1],
                                        packed_i32,
                                        w,
                                    )
                                if const_expr(e_vec == 2):
                                    store_val = fx.Int16(packed_i32)
                                    fx.generic_store(
                                        _idx_to_fly_ptr(ptr_addr_idx, store_val, 2),
                                        store_val,
                                        nontemporal=True,
                                    )
                                else:
                                    packed_raw = (
                                        packed_i32._value
                                        if hasattr(packed_i32, "_value")
                                        else packed_i32
                                    )
                                    fx.generic_store(
                                        _idx_to_fly_ptr(ptr_addr_idx, packed_raw, 4),
                                        packed_raw,
                                        nontemporal=True,
                                    )
                            else:
                                for wg in range_constexpr(e_vec // 4):
                                    b = wg * 4
                                    packed_w = c0_i32
                                    packed_w = rocdl.cvt_pk_fp8_f32(
                                        T.i32,
                                        scaled_vals[b],
                                        scaled_vals[b + 1],
                                        packed_w,
                                        0,
                                    )
                                    packed_w = rocdl.cvt_pk_fp8_f32(
                                        T.i32,
                                        scaled_vals[b + 2],
                                        scaled_vals[b + 3],
                                        packed_w,
                                        1,
                                    )
                                    word_ptr = ptr_addr_idx + (wg * 4)
                                    packed_raw = (
                                        packed_w._value
                                        if hasattr(packed_w, "_value")
                                        else packed_w
                                    )
                                    fx.generic_store(
                                        _idx_to_fly_ptr(word_ptr, packed_raw, 4),
                                        packed_raw,
                                        nontemporal=True,
                                    )

                        if const_expr(need_sort):
                            col_g0_i32 = fx.Int32(col_g0)
                            is_scale_writer = (col_g0_i32 & c31_i32) == c0_i32

                            def _scale_writer_then():
                                row_i32_s = fx.Int32(row)
                                col_s_i32 = col_g0_i32 >> c5_i32
                                d0 = row_i32_s >> c5_i32
                                d1 = (row_i32_s >> c4_i32) & c1_i32
                                d2 = row_i32_s & c15_i32
                                d3 = col_s_i32 >> c3_i32
                                d4 = (col_s_i32 >> c2_i32) & c1_i32
                                d5 = col_s_i32 & c3_i32
                                byte_off = (
                                    d0 * n32_sort
                                    + d3 * c256_i32
                                    + d5 * c64_i32
                                    + d2 * c4_i32
                                    + d4 * c2_i32
                                    + d1
                                )
                                e8m0_i8 = fx.Int8(e8m0_biased)
                                buffer_ops.buffer_store(
                                    e8m0_i8,
                                    sorted_scale_rsrc,
                                    byte_off,
                                    offset_is_bytes=True,
                                )

                            @flyc.jit
                            def _scale_writer_dispatch():
                                if is_scale_writer:
                                    _scale_writer_then()

                            _scale_writer_dispatch()
                    elif const_expr(is_splitk):
                        col_idx = col_g0 + (sk_n_offset[0])
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_vec = fx.Vector(frag)
                        fx.atomic_add(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_vec, e_vec_sk * out_elem_bytes
                            ),
                            frag_vec,
                            syncscope="agent",
                        )
                    else:
                        col_idx = col_g0
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_v = frag._value if hasattr(frag, "_value") else frag
                        fx.generic_store(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_v, e_vec * out_elem_bytes
                            ),
                            frag_v,
                            nontemporal=True,
                        )

                frag_elem = T.f32 if need_quant else (T.bf16 if out_is_bf16 else T.f16)

                if const_expr(kwave_fused):
                    slab_n = tile_m * tile_n
                    gate_slab = fx.recast_iter(fx.Float32, base_ptr_pong)
                    up_slab = fx.recast_iter(fx.Float32, base_ptr_ping)
                    c_tn = tile_n
                    c_slabn = slab_n
                    kg_base = wave_k_id * c_slabn
                    vecev_f32 = T.vec(e_vec, f32)

                    gpu.barrier()

                    def fused_write(mi, ii, row_in_tile, row):
                        rb = row_in_tile * c_tn
                        for ni in range_constexpr(num_acc_n):
                            col = n_tile_base + lane_mod_16 + (ni * 16)
                            aidx = mi * num_acc_n + ni
                            gv = fx.Vector(acc_gate[aidx])[ii]
                            uv = fx.Vector(acc_up[aidx])[ii]
                            idx = kg_base + rb + col
                            fx.ptr_store(
                                fx.Vector.from_elements([gv], fx.Float32),
                                gate_slab + fx.Int32(idx),
                            )
                            fx.ptr_store(
                                fx.Vector.from_elements([uv], fx.Float32),
                                up_slab + fx.Int32(idx),
                            )

                    default_epilog(
                        m_repeat=m_repeat,
                        lane_div_16=lane_div_16,
                        bx_m=bx_m,
                        body_row=fused_write,
                    )
                    gpu.barrier()

                    cn = int(cshuffle_nlane)
                    cm = int(total_threads) // cn
                    mreps = int(tile_m) // cm
                    nreps = int(tile_n) // (cn * int(e_vec))
                    c_cn = cn
                    c_ev = e_vec
                    m_lane = tx // c_cn
                    n_lane = tx % c_cn
                    for mr in range_constexpr(mreps):
                        _row_local = (mr * cm) + m_lane
                        row = bx_m + _row_local
                        # Unpack unconditionally (a Python `if` becomes scf.if and loses the binding).
                        rc, rp = precompute_row(row_local=_row_local, row=row)

                        def fused_read(_row_local=_row_local, row=row, rc=rc):
                            rb = _row_local * c_tn
                            for nr in range_constexpr(nreps):
                                cp0 = (nr * (cn * int(e_vec))) + n_lane * c_ev
                                base = rb + cp0
                                gsum = [None] * int(e_vec)
                                usum = [None] * int(e_vec)
                                for kg in range_constexpr(k_wave):
                                    ko = kg * c_slabn + base
                                    gvv = fx.ptr_load(
                                        gate_slab + fx.Int32(ko), result_type=vecev_f32
                                    ).ir_value()
                                    uvv = fx.ptr_load(
                                        up_slab + fx.Int32(ko), result_type=vecev_f32
                                    ).ir_value()
                                    for e in range_constexpr(int(e_vec)):
                                        ge = fx.Vector(gvv)[e]
                                        ue = fx.Vector(uvv)[e]
                                        if kg == 0:
                                            gsum[e] = ge
                                            usum[e] = ue
                                        else:
                                            gsum[e] = gsum[e] + ge
                                            usum[e] = usum[e] + ue
                                fe = [
                                    act_elem(gsum[e], usum[e])
                                    for e in range_constexpr(int(e_vec))
                                ]
                                frag = fx.Vector.from_elements(fe, f32_t)
                                store_pair(
                                    row_local=_row_local,
                                    row=row,
                                    row_ctx=rc,
                                    col_pair0=cp0,
                                    col_g0=by_n + cp0,
                                    frag=frag,
                                )

                        @flyc.jit
                        def _fused_read_dispatch(fused_read=fused_read, rp=rp):
                            if rp:
                                fused_read()

                        _fused_read_dispatch()
                elif const_expr(gate_up_interleave and not is_splitk):
                    gui_eff_n = gui_out_n
                    gui_tile_n = tile_n // 2
                    gui_cshuffle_nlane = min(32, gui_tile_n // e_vec)
                    gui_by_n = by_n // 2
                    gui_n_tile_base = n_tile_base // 2
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=gui_tile_n,
                        e_vec=e_vec,
                        cshuffle_nlane=gui_cshuffle_nlane,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=gui_eff_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=gui_by_n,
                        n_tile_base=gui_n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                    )
                elif const_expr(mock_gate_only or (gate_up_interleave and is_splitk)):
                    eff_e_vec = e_vec_sk
                    acc = acc_gate
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=eff_e_vec,
                        cshuffle_nlane=cshuffle_nlane_sk,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )
                elif const_expr(is_splitk):
                    eff_e_vec = e_vec_sk

                    acc = acc_gate
                    sk_n_offset[0] = 0
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=eff_e_vec,
                        cshuffle_nlane=cshuffle_nlane_sk,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )

                    gpu.barrier()

                    acc = acc_up
                    sk_n_offset[0] = inter_dim
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=eff_e_vec,
                        cshuffle_nlane=cshuffle_nlane_sk,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )
                else:
                    c_shuffle_epilog(
                        tile_m=tile_m,
                        tile_n=tile_n,
                        e_vec=e_vec,
                        cshuffle_nlane=cshuffle_nlane,
                        block_size=total_threads,
                        m_repeat=m_repeat,
                        num_acc_n=num_acc_n,
                        tx=tx,
                        lane_div_16=lane_div_16,
                        lane_mod_16=lane_mod_16,
                        bx_m=bx_m,
                        by_n=by_n,
                        n_tile_base=n_tile_base,
                        lds_out=lds_out,
                        frag_elem_type=frag_elem,
                        write_row_to_lds=write_row_to_lds,
                        precompute_row=precompute_row,
                        store_pair=store_pair,
                        lds_out_split=lds_out_B,
                    )

            @flyc.jit
            def _gemm1_dispatch():
                if blk_valid and exp_valid:
                    if const_expr(pt_split):
                        _pt_split_body()
                    elif const_expr(heterogeneous_b):
                        if is_shared_expert:
                            moe_gemm1_body(shared_b=True)
                        else:
                            moe_gemm1_body(shared_b=False)
                    else:
                        moe_gemm1_body()

            def _persist_iter(mi_p):
                nonlocal bx, bx_m, bx_m_i32, blk_valid
                nonlocal expert_i32, expert_idx, exp_valid, is_shared_expert
                bx = bx_persist * c_pm + mi_p
                bx_m = bx * sort_block_m
                bx_m_i32 = fx.Int32(bx_m)
                blk_valid = fx.Uint32(bx_m_i32) < fx.Uint32(num_valid_i32)
                expert_i32 = buffer_ops.buffer_load(
                    expert_rsrc, bx, vec_width=1, dtype=T.i32
                )
                if const_expr(pt_split):
                    # Issue both metadata reads before the independent X DMA.
                    rocdl.sched_barrier(0)
                    _pt_stage_input()
                expert_idx = fx.Index(expert_i32)
                exp_valid = fx.Uint32(expert_i32) < fx.Uint32(experts)
                if const_expr(heterogeneous_b):
                    is_shared_expert = fx.Int32(expert_i32) == fx.Int32(
                        shared_expert_id
                    )
                _gemm1_dispatch()
                if const_expr(not pt_split):
                    gpu.barrier()

            c0_p = fx.Index(0)
            c1_p = fx.Index(1)

            @flyc.jit
            def _run_persist():
                # init=[] keeps the index-typed induction variable (scf_range),
                # matching the original scf.ForOp; the plain no-init form would
                # dispatch to an i32 counter.
                for mi_p, _ in range(c0_p, c_pm, c1_p, init=[]):
                    _persist_iter(mi_p)

            _run_persist()

    if heterogeneous_b:

        @flyc.kernel(name=module_name, known_block_size=[total_threads, 1, 1])
        def moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
        ):
            _emit_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )

    else:

        @flyc.kernel(name=module_name, known_block_size=[total_threads, 1, 1])
        def moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
        ):
            _emit_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )

    def _launch_mixed_moe_gemm1(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        arg_scale_x: fx.Pointer,
        arg_scale_w: fx.Pointer,
        arg_shared_w: fx.Pointer,
        arg_shared_scale_w: fx.Pointer,
        arg_sorted_token_ids: fx.Pointer,
        arg_expert_ids: fx.Pointer,
        arg_sorted_weights: fx.Pointer,
        arg_max_token_ids: fx.Pointer,
        arg_bias: fx.Pointer,
        arg_out_scale_sorted: fx.Pointer,
        i32_tokens_in: fx.Int32,
        i32_inter_in: fx.Int32,
        i32_k_in: fx.Int32,
        i32_size_expert_ids_in: fx.Int32,
        f32_situ_beta: fx.Float32,
        f32_situ_beta_rcp: fx.Float32,
        f32_situ_linear_beta: fx.Float32,
        f32_situ_linear_beta_rcp: fx.Float32,
        f32_swiglu_limit: fx.Float32,
        stream: fx.Stream,
    ):
        # LDS bytes are tracked automatically by the fly SharedAllocator; no
        # manual finalize is needed.
        ctx = CompilationContext.get_current()

        gx = _stage1_grid_x(fx.Int64(i32_inter_in), inter_dim_pad, tile_n, gate_mode)

        c_pm_l = persist_m
        gy = (fx.Int64(i32_size_expert_ids_in) + c_pm_l - 1) // c_pm_l

        if const_expr(heterogeneous_b):
            launcher = moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )
        else:
            launcher = moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
            )
        if const_expr(heterogeneous_b and waves_per_eu is not None):
            wpe = int(waves_per_eu)
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = convert_to_mlir_attr(wpe)
        launcher.launch(
            grid=(gx, gy, k_batch), block=(total_threads, 1, 1), stream=stream
        )

    if heterogeneous_b:

        @flyc.jit
        def launch_mixed_moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_max_token_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_inter_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
                stream,
            )

    else:

        @flyc.jit
        def launch_mixed_moe_gemm1(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_max_token_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            arg_out_scale_sorted: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_inter_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            f32_situ_beta: fx.Float32,
            f32_situ_beta_rcp: fx.Float32,
            f32_situ_linear_beta: fx.Float32,
            f32_situ_linear_beta_rcp: fx.Float32,
            f32_swiglu_limit: fx.Float32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm1(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_max_token_ids,
                arg_bias,
                arg_out_scale_sorted,
                i32_tokens_in,
                i32_inter_in,
                i32_k_in,
                i32_size_expert_ids_in,
                f32_situ_beta,
                f32_situ_beta_rcp,
                f32_situ_linear_beta,
                f32_situ_linear_beta_rcp,
                f32_swiglu_limit,
                stream,
            )

    return launch_mixed_moe_gemm1


def _pt_gemm2_reduce_shape(
    tokens, model_dim, inter_dim, experts, topk, tile_m, sort_block_m, tile_k
):
    # One wave per slot, with enough threads to inspect every padded sort
    # row. Even a partial grid should supply a wave per SIMD in aggregate.
    # Both K tiles stream whole K128 pairs from a byte-addressed W2 buffer.
    blocks = tokens * (model_dim // 32)
    return (
        (sort_block_m or tile_m) == tile_m == 32
        and 0 < topk <= 16
        and 0 < tokens * tile_m <= 64
        and model_dim % 32 == 0
        and 2 * blocks >= 256
        and blocks * topk >= 4 * 256
        and tile_k in (128, 256)
        and inter_dim % tile_k == 0
        and 1 <= inter_dim // 128 <= 4
        and 0 < experts * model_dim * inter_dim <= 0xFFFFFFFF
    )


def _compile_pt_gemm2_reduce(
    *,
    name,
    tokens,
    model_dim,
    inter_dim,
    experts,
    topk,
    weighted,
    b_nt,
    xcd_swizzle,
    num_xcds,
):
    """Reduce a token's routes in the workgroup that computes its 32 columns."""
    from .tensor_shim import buf_scalar_load

    stripes = model_dim // 32
    steps = inter_dim // 128
    threads = topk * 64
    per_xcd, extra = divmod(tokens * stripes, num_xcds)

    @fx.struct
    class RouteStorage:
        expert: fx.Array[fx.Int32, topk]
        weight: fx.Array[fx.Float32, topk]
        pairs: fx.Array[fx.Int32, topk * 16]

    @flyc.kernel(name=name, known_block_size=[threads, 1, 1])
    def moe_gemm2_reduce(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        arg_scale_x: fx.Pointer,
        arg_scale_w: fx.Pointer,
        arg_sorted_token_ids: fx.Pointer,
        arg_expert_ids: fx.Pointer,
        arg_sorted_weights: fx.Pointer,
        arg_num_valid_ids: fx.Pointer,
        row_capacity: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        wave = tid >> 6
        lane = tid & 63
        token = fx.Int32(gpu.block_id("y"))
        stripe = fx.Int32(gpu.block_id("x"))
        if const_expr(xcd_swizzle > 0):
            # The M group in xcd_remap_grid is either one token or the
            # entire grid here. Keep its divisor constant, including tails.
            linear = fx.Uint32(token * stripes + stripe)
            xcd = linear % num_xcds
            start = xcd * per_xcd + fx.min(xcd, fx.Uint32(extra))
            block = start + linear // num_xcds
            if const_expr(xcd_swizzle >= tokens):
                token = fx.Int32(block % tokens)
                stripe = fx.Int32(block // tokens)
            else:
                token = fx.Int32(block // stripes)
                stripe = fx.Int32(block % stripes)

        lds = fx.SharedAllocator().allocate(RouteStorage).peek()
        route_expert = lds.expert.ptr
        route_weight = lds.weight.ptr
        pairs = lds.pairs.ptr
        num_ids = ptr_buf_tensor(arg_num_valid_ids, num_records_bytes=4)
        valid = fx.Int32(buf_scalar_load(num_ids, fx.Int32(0)))
        count = fx.max(fx.Int32(0), fx.min(valid, row_capacity))
        if tid < topk:
            route_expert[tid] = fx.Int32(-1)
            route_weight[tid] = fx.Float32(0.0)

        row = token * topk + wave
        a_scale = ptr_buf_tensor(
            arg_scale_x, fx.Float32, num_records_bytes=tokens * topk * 4
        )[row]
        x = ptr_buf_tensor(
            arg_x, unit_elems=4, num_records_bytes=tokens * topk * inter_dim
        )
        # Replicate A2 along M. The route row is independent of the sort.
        a_base = row * (inter_dim // 16) + (lane >> 4)
        a = []
        for step in range_constexpr(steps):
            a.append(_pt_load_k128(x, a_base + step * 8, 4))

        encoded = fx.Int32(-1)
        expert = fx.Int32(-1)
        weight = fx.Float32(1.0)
        if tid < count:
            encoded = ptr_buf_tensor(arg_sorted_token_ids, num_records_bytes=count * 4)[
                tid
            ]
            expert = ptr_buf_tensor(
                arg_expert_ids, num_records_bytes=((count + 31) >> 5) * 4
            )[tid >> 5]
            if const_expr(weighted):
                weight = ptr_buf_tensor(
                    arg_sorted_weights, fx.Float32, num_records_bytes=count * 4
                )[tid]
        gpu.barrier()

        # A valid token/slot occurs once. Multiple slots may share an expert.
        slot = fx.Uint32(encoded) >> 24
        if (
            ((encoded & 0xFFFFFF) == token)
            & (slot < fx.Uint32(topk))
            & (fx.Uint32(expert) < fx.Uint32(experts))
        ):
            route_expert[slot] = expert
            route_weight[slot] = weight
        gpu.barrier()

        w = ptr_buf_tensor(
            arg_w, unit_elems=4, num_records_bytes=experts * model_dim * inter_dim
        )
        channel_scale = ptr_buf_tensor(
            arg_scale_w, fx.Float32, num_records_bytes=experts * model_dim * 4
        )
        expert_id = route_expert[wave]
        present = expert_id >= fx.Int32(0)
        safe_expert = present.select(expert_id, fx.Int32(0))
        channel = safe_expert * model_dim + stripe * 32
        col = lane & 15
        scale0 = channel_scale[channel + col]
        scale1 = channel_scale[channel + col + 16]
        row_scale = route_weight[wave] * a_scale

        # In 16-byte units the shuffled W2 layout is
        # [expert, N/16, K/64, 4, 16], so each wave loads a contiguous cell.
        b_base = channel * (inter_dim // 16) + lane
        acc0 = fx.full(4, 0.0, fx.Float32)
        acc1 = fx.full(4, 0.0, fx.Float32)
        b0 = _pt_load_k128(w, b_base, 64, b_nt)
        b1 = _pt_load_k128(w, b_base + inter_dim, 64, b_nt)
        # Keep both N16 loads of the next step ahead of the current MFMAs.
        # The copy atom alone allows the scheduler to drain VMEM per MFMA.
        rocdl.sched_barrier(0)
        for step in range_constexpr(steps):
            if const_expr(step + 1 < steps):
                next_b = b_base + (step + 1) * 128
                next0 = _pt_load_k128(w, next_b, 64, b_nt)
                next1 = _pt_load_k128(w, next_b + inter_dim, 64, b_nt)
                rocdl.sched_barrier(0)
            acc0 = _pt_dot_k128(a[step], b0, acc0)
            acc1 = _pt_dot_k128(a[step], b1, acc1)
            if const_expr(step + 1 < steps):
                rocdl.sched_barrier(0)
                b0, b1 = next0, next1

        if lane < 16:
            # Row zero contains both N16 results. Round each contribution at
            # the same point as the per-slot BF16 store in the unfused path.
            pair = fx.Vector.from_elements(
                [(acc0[0] * scale0) * row_scale, (acc1[0] * scale1) * row_scale],
                fx.Float32,
            )
            packed = pair.to(fx.BFloat16).bitcast(fx.Int32)[0]
            pairs[wave * 16 + col] = present.select(packed, fx.Int32(0))
        gpu.barrier()

        if tid < 16:
            total = fx.full(2, 0.0, fx.Float32)
            for s in range_constexpr(topk):
                word = fx.Vector.from_elements([pairs[s * 16 + tid]], fx.Int32)
                total = total + word.bitcast(fx.BFloat16).to(fx.Float32)
            result = total.to(fx.BFloat16)
            out = ptr_buf_tensor(
                arg_out, fx.BFloat16, num_records_bytes=tokens * model_dim * 2
            )
            dest = token * model_dim + stripe * 32 + tid
            out[dest] = result[0]
            out[dest + 16] = result[1]

    @flyc.jit
    def launch_mixed_moe_gemm2(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        arg_scale_x: fx.Pointer,
        arg_scale_w: fx.Pointer,
        arg_sorted_token_ids: fx.Pointer,
        arg_expert_ids: fx.Pointer,
        arg_sorted_weights: fx.Pointer,
        arg_num_valid_ids: fx.Pointer,
        arg_bias: fx.Pointer,
        i32_tokens_in: fx.Int32,
        i32_x_rows: fx.Int32,
        i32_n_in: fx.Int32,
        i32_k_in: fx.Int32,
        row_capacity: fx.Int32,
        stream: fx.Stream,
    ):
        moe_gemm2_reduce(
            arg_out,
            arg_x,
            arg_w,
            arg_scale_x,
            arg_scale_w,
            arg_sorted_token_ids,
            arg_expert_ids,
            arg_sorted_weights,
            arg_num_valid_ids,
            row_capacity,
        ).launch(grid=(stripes, tokens, 1), block=(threads, 1, 1), stream=stream)

    return launch_mixed_moe_gemm2


def compile_mixed_moe_gemm2_common(
    *,
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    doweight_stage2: bool,
    a_dtype: str = "fp8",
    b_dtype: str = "fp4",
    out_dtype: str = "f16",
    use_cshuffle_epilog: bool | None = None,
    accumulate: bool = True,
    enable_bias: bool = False,
    model_dim_pad: int = 0,
    inter_dim_pad: int = 0,
    persist_m: int = 4,
    sort_block_m: int = 0,
    waves_per_eu: int | None = None,
    use_async_copy: bool = False,
    cu_num_mul: int = 1,
    b_nt: int = 0,
    xcd_swizzle: int = 0,
    num_xcds: int = 8,
    shared_expert_id: int | None = None,
    use_global_a: bool = True,
    per_token: bool = False,
    _pt_reduce_tokens: int = 0,
):
    """Compile stage2 kernel (moe_gemm2): A2 @ W2.T -> [tokens, model_dim], atomic-add.

    per_token: fp8 A x fp8 W with QuantType.per_Token scales instead of MX block
    scales. arg_scale_x is fp32 [tokens * topk] (one scale a route, in A2's row
    order) and arg_scale_w fp32 [experts * model_dim] (one scale an output
    channel). The MFMA runs with unit block scales and the epilogue multiplies
    each element by its channel scale and its row by the route scale (and by the
    routed weight when doweight_stage2).
    """
    per_token = bool(per_token)
    if per_token and not (a_dtype == "fp8" and b_dtype == "fp8"):
        raise ValueError("per_token stage2 requires a_dtype='fp8' and b_dtype='fp8'")
    if per_token and (enable_bias or shared_expert_id is not None):
        raise ValueError("per_token stage2 supports neither bias nor a shared expert")
    if per_token and str(out_dtype).strip().lower() == "fp8":
        raise ValueError("per_token stage2 has no fp8 output")
    # A row weight is staged in LDS for the routed weight and/or the route scale.
    row_w = bool(doweight_stage2) or per_token
    heterogeneous_b = shared_expert_id is not None
    if heterogeneous_b and shared_expert_id != experts - 1:
        raise ValueError(
            "FHMoE stage2 requires shared_expert_id == experts - 1; "
            f"got {shared_expert_id=} and {experts=}"
        )
    _sort_block_m = tile_m if sort_block_m <= 0 else sort_block_m
    if const_expr(_sort_block_m != tile_m and _sort_block_m % tile_m != 0):
        raise ValueError(
            f"sort_block_m ({_sort_block_m}) must be a multiple of tile_m ({tile_m})"
        )

    r139_xdma_first = bool(
        use_async_copy
        and tile_m == 64
        and tile_n == 128
        and tile_k == 256
        and a_dtype == "fp4"
        and b_dtype == "fp4"
        and bool(accumulate)
    )

    if const_expr(a_dtype not in ("fp8", "fp4")):
        raise ValueError(f"a_dtype must be one of ('fp8','fp4'), got {a_dtype!r}")
    if const_expr(b_dtype not in ("fp8", "fp4")):
        raise ValueError(f"b_dtype must be one of ('fp8','fp4'), got {b_dtype!r}")

    is_f8_a = a_dtype == "fp8"
    is_f4_a = a_dtype == "fp4"
    is_f4_b = b_dtype == "fp4"
    is_f8_b = b_dtype == "fp8"
    serial_shared_n = heterogeneous_b and tile_n == 256

    scale_pack_m = 2
    scale_pack_n = 2
    scale_pack_k = 2
    pack_M = min(scale_pack_m, tile_m // 16)
    pack_N = min(scale_pack_n, tile_n // 64)
    k_unroll_raw = int(tile_k) // 128
    pack_K = min(scale_pack_k, k_unroll_raw)

    elem_bytes = 1

    a_elem_bytes = 1
    b_elem_bytes = 1
    tile_k_bytes = int(tile_k) * int(a_elem_bytes)

    a_elem_vec_pack = 2 if is_f4_a else 1
    cbsz = 0 if is_f8_a else 4
    blgp = 0 if is_f8_b else 4
    b_byte_div = 2 if is_f4_b else 1
    b_cells_per_ku = 2 if is_f8_b else 1

    b_kpack_bytes_s = 16
    b_kpack_elems_s = b_kpack_bytes_s // b_elem_bytes
    b_c_k_s = inter_dim // b_byte_div
    b_c_k0_s = (b_c_k_s * b_elem_bytes) // 64
    b_stride_nlane = b_kpack_elems_s
    b_stride_klane = 16 * b_stride_nlane
    b_stride_k0 = 4 * b_stride_klane
    b_stride_n0 = b_c_k0_s * b_stride_k0
    shared_b_c_k0_s = inter_dim // 64
    shared_b_stride_n0 = shared_b_c_k0_s * b_stride_k0
    assert model_dim % 16 == 0, "model_dim must be divisible by 16"
    expert_b_stride = (model_dim // 16) * b_stride_n0

    if const_expr((tile_k_bytes % 64) != 0):
        raise ValueError(
            f"tile_k_bytes must be divisible by 64, got tile_k_bytes={tile_k_bytes} "
            f"(tile_k={tile_k}, elem_bytes={a_elem_bytes})"
        )

    out_s = str(out_dtype).strip().lower()
    if const_expr(
        out_s
        not in (
            "f16",
            "fp16",
            "half",
            "bf16",
            "bfloat16",
            "f32",
            "fp32",
            "float",
            "fp8",
        )
    ):
        raise ValueError(
            f"out_dtype must be 'f16', 'bf16', 'f32', or 'fp8', got {out_dtype!r}"
        )
    out_is_f32 = out_s in ("f32", "fp32", "float")
    need_fp8_out = out_s == "fp8"
    out_is_bf16 = out_s in ("bf16", "bfloat16") or need_fp8_out
    if const_expr(need_fp8_out and bool(accumulate)):
        raise ValueError(
            "compile_mixed_moe_gemm2 fp8 output requires accumulate=False (reduce path)"
        )
    if const_expr((not bool(accumulate)) and out_is_f32):
        raise ValueError(
            "compile_moe_gemm2(accumulate=False) only supports out_dtype in {'f16','bf16','fp8'}"
        )
    w_elem_bytes = 1
    w_elem_pack = 2 if is_f4_b else 1
    w_nbytes = (experts * model_dim * inter_dim * w_elem_bytes) // w_elem_pack
    # Past 4 GiB a single 32-bit buffer resource over w2 mis-addresses later experts.
    w_per_expert_base = w_nbytes > 0xFFFFFFFF
    shared_w_nbytes = model_dim * inter_dim
    # #3476: host e8m0_shuffle pads scale group-N up to a multiple of 8, i.e.
    # 128- but not 256-aligned (e.g. 384) read OOB scales -> garbage e8m0 -> NaN.
    scale_k_padded = (inter_dim + 255) // 256 * 256
    scale_kblk_padded = scale_k_padded // 32
    bias_nbytes = experts * model_dim * 4

    def x_elem_type():
        if const_expr(is_f4_b):
            return default_f8_type() if is_f8_a else T.i8
        return default_f8_type()

    def w_elem_type():
        if const_expr(is_f4_b):
            return T.i8
        return default_f8_type()

    def scale_elem_type():
        return T.i32

    total_threads = 256
    bytes_x_per_tile = int(tile_m) * int(tile_k) * int(a_elem_bytes)
    if const_expr(bytes_x_per_tile % total_threads != 0):
        raise ValueError(
            "tile_m*tile_k*elem_bytes must be divisible by "
            f"{total_threads}: tile_m={tile_m}, tile_k={tile_k}, elem_bytes={a_elem_bytes}"
        )
    bytes_per_thread_x = bytes_x_per_tile // total_threads

    lds_stride = tile_k

    if const_expr(out_is_f32):
        _use_cshuffle_epilog = bool(use_cshuffle_epilog)
        if const_expr(_use_cshuffle_epilog):
            raise ValueError(
                "out_dtype='f32' does not support CShuffle epilogue (set use_cshuffle_epilog=False)."
            )
    else:
        _use_cshuffle_epilog = True

    def out_elem():
        return T.f32 if out_is_f32 else (T.bf16 if out_is_bf16 else T.f16)

    def load_bias_scalar(bias_rsrc, offset):
        return buffer_ops.buffer_load(bias_rsrc, offset, vec_width=1, dtype=T.f32)

    epilog_tag = "cshuffle"
    persistent = persist_m <= 0
    if const_expr(not isinstance(cu_num_mul, int) or cu_num_mul < 1):
        raise ValueError(f"cu_num_mul must be int >= 1, got {cu_num_mul}")
    if const_expr(persistent):
        from aiter.jit.utils.chip_info import get_cu_num

        cu_num = get_cu_num() * int(cu_num_mul)
    else:
        cu_num = 0
    sbm_tag = "" if _sort_block_m == tile_m else f"_sbm{_sort_block_m}"
    pm_tag = f"_persist_cu{cu_num}" if persistent else f"_pm{persist_m}"
    wpe_tag = f"_w{waves_per_eu}" if waves_per_eu is not None else ""
    if const_expr(waves_per_eu is not None and not (1 <= int(waves_per_eu) <= 10)):
        raise ValueError(f"waves_per_eu must be in [1, 10] or None, got {waves_per_eu}")
    num_k_tiles_per_batch = int(inter_dim) // int(tile_k)
    async_tag = "_async" if use_async_copy else ""
    cumul_tag = f"_cumul{int(cu_num_mul)}" if int(cu_num_mul) != 1 else ""
    acc_tag = "" if accumulate else "_acc0"
    xcd_tag = f"_xcd{xcd_swizzle}" if xcd_swizzle > 0 else ""
    if xcd_swizzle > 0 and num_xcds != 8:
        xcd_tag += f"_nxcd{num_xcds}"
    heterogeneous_tag = f"_shared_fp8_e{shared_expert_id}" if heterogeneous_b else ""
    serial_n_tag = "_serialn128" if serial_shared_n else ""
    if heterogeneous_b and is_f8_b:
        variant_tags = (
            f"_vscale_fix3_fp4opt_v3{pm_tag}{sbm_tag}{wpe_tag}{async_tag}"
            f"{cumul_tag}{acc_tag}{xcd_tag}{heterogeneous_tag}{serial_n_tag}"
        )
    elif heterogeneous_b:
        variant_tags = (
            f"_vscale_fix3_fp4opt_v2{pm_tag}{sbm_tag}{wpe_tag}{async_tag}"
            f"{cumul_tag}{acc_tag}{xcd_tag}{heterogeneous_tag}{serial_n_tag}"
        )
    else:
        variant_tags = (
            f"_vscale_fix3_fp4opt_v1{pm_tag}{sbm_tag}{wpe_tag}{async_tag}"
            f"{cumul_tag}{xcd_tag}{acc_tag}"
        )
    variant_tags += "_aglobal" if use_global_a else "_abuffer"
    if per_token:
        variant_tags += "_pt"
    module_name = (
        f"mfma_moe2_a{a_dtype}_w{b_dtype}_{out_s}_{epilog_tag}"
        f"_t{tile_m}x{tile_n}x{tile_k}{variant_tags}"
    ).replace("-", "_")
    if per_token and _pt_reduce_tokens:
        from aiter.jit.utils.chip_info import get_cu_num

        if not (
            get_hip_arch() == "gfx950"
            and get_cu_num() == 256
            and not accumulate
            and out_is_bf16
            and not (model_dim_pad or inter_dim_pad)
            and _pt_gemm2_reduce_shape(
                _pt_reduce_tokens,
                model_dim,
                inter_dim,
                experts,
                topk,
                tile_m,
                sort_block_m,
                tile_k,
            )
        ):
            raise ValueError("Unsupported fused per_token stage2 reduction")
        return _compile_pt_gemm2_reduce(
            name=f"{module_name}_reduce{topk}_m{_pt_reduce_tokens}",
            tokens=_pt_reduce_tokens,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
            weighted=doweight_stage2,
            b_nt=b_nt,
            xcd_swizzle=xcd_swizzle,
            num_xcds=num_xcds,
        )
    lds_x_bytes = 2 * int(tile_m) * int(lds_stride) * int(a_elem_bytes)
    lds_out_bytes = 2 * int(tile_m) * int(tile_n) if _use_cshuffle_epilog else 0
    lds_tid_bytes = int(tile_m) * 4
    lds_tw_bytes = (int(tile_m) * 4) if row_w else 0
    lds_total_bytes = max(lds_x_bytes, lds_out_bytes) + lds_tid_bytes + lds_tw_bytes
    lds_total_elems = lds_total_bytes if a_elem_bytes == 1 else (lds_total_bytes // 2)

    def x_lds_elem():
        return default_f8_type()

    lds_alloc_bytes = int(lds_total_elems) * int(a_elem_bytes)

    if const_expr(True):

        def _emit_moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):

            tokens_in = fx.Index(i32_tokens_in)
            n_in = fx.Index(i32_n_in)
            k_in = fx.Index(i32_k_in)
            size_expert_ids_in = fx.Index(i32_size_expert_ids_in)
            f32 = T.f32
            i32 = T.i32
            i64 = T.i64
            i32_t = fx.Numeric.from_ir_type(i32)
            i64_t = fx.Numeric.from_ir_type(i64)
            vec4_f32 = T.vec(4, f32)

            acc_init = fx.full(4, 0.0, fx.Float32).ir_value()

            topk_idx = topk
            m_in = tokens_in * topk_idx

            c_n_total = experts * model_dim
            kpack_bytes = 16
            from .layout_utils import _div_pow2, _mod_pow2

            # A&B's scale preshuffle layout.  #3476: host e8m0_shuffle pads the
            c_k_orig = scale_k_padded
            layout_a_scale = make_preshuffle_scale_layout(c_mn=m_in, c_k=c_k_orig)
            layout_b_scale = make_preshuffle_scale_layout(c_mn=c_n_total, c_k=c_k_orig)

            if const_expr(use_async_copy and a_elem_vec_pack > 1):
                eff_lds_stride = lds_stride // a_elem_vec_pack
                eff_tile_k_bytes = tile_k_bytes // a_elem_vec_pack
            else:
                eff_lds_stride = lds_stride
                eff_tile_k_bytes = tile_k_bytes

            shape_lds = fx.make_shape(tile_m, eff_lds_stride)
            stride_lds = fx.make_stride(eff_lds_stride, 1)
            layout_lds = fx.make_layout(shape_lds, stride_lds)

            tx = gpu.thread_id("x")
            by_outer = gpu.block_id("x")
            bx_persist = gpu.block_id("y")

            if const_expr(xcd_swizzle > 0):
                bx_persist, by_outer = xcd_remap_grid(
                    fx.Index(bx_persist),
                    fx.Index(by_outer),
                    fx.Index(gpu.grid_dim.y),
                    fx.Index(gpu.grid_dim.x),
                    fx.Index(xcd_swizzle),
                    num_xcds,
                )

            by = by_outer

            k_blocks16 = eff_tile_k_bytes // 16
            layout_tx_wave_lane = fx.make_layout((4, 64), stride=(64, 1))
            layout_lane16 = fx.make_layout((4, 16), stride=(16, 1))

            # Single LDS slab as a fly-shared byte field; the double-buffered X
            # halves (ping/pong) are addressed by an element `lds_base` offset,
            # and lds_out / lds_tid / lds_tw are carved from the same base by
            # recast_iter at the legacy byte offsets (layout unchanged).
            lds_out_fly_dtype = fx.BFloat16 if out_is_bf16 else fx.Float16
            lds_x_b = 2 * int(tile_m) * int(lds_stride) * int(a_elem_bytes)
            lds_out_b = 2 * int(tile_m) * int(tile_n) if _use_cshuffle_epilog else 0
            lds_tid_off = max(lds_x_b, lds_out_b)
            lds_tw_off = lds_tid_off + int(tile_m) * 4

            @fx.struct
            class _MoeGemm2Smem:
                slab: fx.Array[fx.Uint8, lds_alloc_bytes, 16]

            _lds = fx.SharedAllocator().allocate(_MoeGemm2Smem).peek()
            lds_x = _lds.slab.ptr
            lds_out = (
                fx.recast_iter(lds_out_fly_dtype, lds_x)
                if _use_cshuffle_epilog
                else None
            )
            lds_tid = fx.recast_iter(fx.Int32, lds_x) + fx.Int64(lds_tid_off // 4)
            lds_tw = (
                fx.recast_iter(fx.Float32, lds_x) + fx.Int64(lds_tw_off // 4)
                if row_w
                else None
            )

            c_topk = topk

            c_a_pack = int(a_elem_vec_pack)
            x_elem = default_f8_type()
            vec16_elems = 16 if a_elem_bytes == 1 else 8
            x_rsrc = None
            if const_expr(not use_global_a):
                x_rows = fx.Index(i32_x_rows)
                c_elem_bytes = int(a_elem_bytes)
                x_nbytes_idx = _div_pow2(
                    x_rows * k_in * c_elem_bytes, int(a_elem_vec_pack)
                )
                x_nbytes_i32 = fx.Int32(x_nbytes_idx)
                x_rsrc = ptr_rsrc(arg_x, x_nbytes_i32)

            w_rsrc = ptr_rsrc(arg_w, w_nbytes)
            shared_w_rsrc = ptr_rsrc(arg_shared_w, shared_w_nbytes)

            out_elem_bytes = 1 if need_fp8_out else (4 if out_is_f32 else 2)
            # fp8 route-out row = [N fp8 value bytes | N/8 e8m0 scale bytes].
            scale_bytes_per_row = (int(model_dim) // 8) if need_fp8_out else 0
            out_row_bytes_const = int(model_dim) * int(out_elem_bytes) + int(
                scale_bytes_per_row
            )
            out_nbytes_idx = tokens_in * n_in * out_elem_bytes
            if const_expr(not bool(accumulate)):
                out_nbytes_idx = tokens_in * topk_idx * n_in * out_elem_bytes
            if const_expr(need_fp8_out):
                out_nbytes_idx = tokens_in * topk_idx * out_row_bytes_const
            out_nbytes_i32 = fx.Int32(out_nbytes_idx)
            out_rsrc = ptr_rsrc(arg_out, out_nbytes_i32)

            numids_rsrc = ptr_rsrc(arg_num_valid_ids, fx.Int32(4))
            num_valid_i32 = buffer_ops.buffer_load(
                numids_rsrc, fx.Int32(0), vec_width=1, dtype=T.i32
            )
            num_valid_i32 = rocdl.ReadfirstlaneOp(T.i32, num_valid_i32).res
            num_valid_idx = fx.Index(num_valid_i32)

            if const_expr((is_f4_a or is_f8_a) and not per_token):
                # #3476: use 256-padded K/32 to match host scale padding.
                kblk = scale_kblk_padded
                scale_rows = (num_valid_idx + 31) // 32 * 32
                sx_nbytes_idx = scale_rows * kblk
                sx_nbytes_i32 = fx.Int32(sx_nbytes_idx)
                sx_rsrc = ptr_rsrc(arg_scale_x, sx_nbytes_i32)
            else:
                sx_nbytes_idx = (tokens_in * c_topk) * 4
                sx_nbytes_i32 = fx.Int32(sx_nbytes_idx)
                sx_rsrc = ptr_rsrc(arg_scale_x, sx_nbytes_i32)

            kblk_w = scale_kblk_padded
            mn_w = experts * model_dim
            # per_token: fp32 [experts * model_dim].
            sw_nbytes_idx = mn_w * (4 if per_token else kblk_w)
            sw_nbytes_i32 = fx.Int32(sw_nbytes_idx)
            sw_rsrc = ptr_rsrc(arg_scale_w, sw_nbytes_i32)
            shared_scale_rows = ((model_dim + 255) // 256) * 256
            shared_scale_cols = ((scale_kblk_padded + 7) // 8) * 8
            shared_sw_nbytes_i32 = fx.Int32(shared_scale_rows * shared_scale_cols)
            shared_sw_rsrc = ptr_rsrc(arg_shared_scale_w, shared_sw_nbytes_i32)

            sorted_nbytes_idx = size_expert_ids_in * tile_m * 4
            sorted_nbytes_i32 = fx.Int32(sorted_nbytes_idx)
            sorted_rsrc = ptr_rsrc(arg_sorted_token_ids, sorted_nbytes_i32)
            sorted_w_rsrc = ptr_rsrc(arg_sorted_weights, sorted_nbytes_i32)

            c_sbm = _sort_block_m
            c_tm = tile_m
            c1 = 1
            sort_blocks_ub = _div_pow2(
                size_expert_ids_in * c_tm + c_sbm - c1, _sort_block_m
            )
            eid_nbytes_idx = sort_blocks_ub * 4
            eid_nbytes_i32 = fx.Int32(eid_nbytes_idx)
            expert_rsrc = ptr_rsrc(arg_expert_ids, eid_nbytes_i32)
            bias_rsrc = ptr_rsrc(arg_bias, bias_nbytes) if enable_bias else None

            c0_p = fx.Index(0)
            c1_p = fx.Index(1)

            # Loop-invariant persistent-scheduling bounds, computed once.
            if const_expr(persistent):
                c_cu = cu_num
                c_tm_p = tile_m
                total_m_tiles = (num_valid_idx + c_tm_p - c1_p) // c_tm_p
                tiles_per_block_base = total_m_tiles // c_cu
                tiles_remainder = total_m_tiles - (tiles_per_block_base * c_cu)
                has_extra_tile = fx.Index(bx_persist) < tiles_remainder
                extra_tile = has_extra_tile.select(c1_p, c0_p)
                tiles_per_block = tiles_per_block_base + extra_tile
                start_tail = has_extra_tile.select(bx_persist, tiles_remainder)
                persist_start_tile = bx_persist * tiles_per_block_base + start_tail
                init_active = fx.Boolean(True)
            else:
                c_pm = fx.Index(persist_m)
                init_prev_expert = fx.Int32(0)
                init_prev_b_base = fx.Index(0)

            # Per-iteration state, rebound by _persist_iter each pass so the
            # nested body closures see the current iteration's values.
            bx = bx_m = bx_m_i32 = blk_valid = sort_blk = None
            expert_i32 = expert_idx = exp_valid = is_shared_expert = None
            expert_b_base = first_tok = first_tid = tile_has_tokens = None
            tokens_i32_guard = m_scale_shift_i32 = None

            def moe_gemm2_then_body(
                shared_b: bool = False,
                shared_n_half: int | None = None,
            ):
                body_b_has_full_operand = is_f8_b or shared_b
                body_tile_n = tile_n // 2 if shared_n_half is not None else tile_n
                body_n_offset = (
                    shared_n_half * body_tile_n if shared_n_half is not None else 0
                )
                n_idx = model_dim
                expert_off_idx = expert_idx * n_idx
                if const_expr(shared_b):
                    weight_expert_off_idx = fx.Index(0)
                    weight_scale_rsrc = shared_sw_rsrc
                else:
                    weight_expert_off_idx = expert_off_idx
                    weight_scale_rsrc = sw_rsrc
                if const_expr(w_per_expert_base and not shared_b):
                    routed_w_rsrc = _expert_w_rsrc(
                        arg_w, expert_idx, w_nbytes // experts
                    )
                else:
                    routed_w_rsrc = w_rsrc

                def mixed_b_mfma(
                    a128,
                    b128,
                    acc,
                    opsel_a,
                    a_scale_val,
                    opsel_b,
                    b_scale_val,
                ):
                    return rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        vec4_f32,
                        [
                            a128,
                            b128,
                            acc,
                            cbsz,
                            0 if shared_b else blgp,
                            opsel_a,
                            a_scale_val,
                            opsel_b,
                            b_scale_val,
                        ],
                    )

                if const_expr(bytes_per_thread_x % 16 == 0):
                    x_load_bytes = 16
                elif const_expr(bytes_per_thread_x % 8 == 0):
                    x_load_bytes = 8
                elif const_expr(bytes_per_thread_x % 4 == 0):
                    x_load_bytes = 4
                else:
                    raise ValueError(
                        f"bytes_per_thread_x ({bytes_per_thread_x}) must be divisible by 4 to use the dword-indexed load mapping."
                    )
                num_x_loads = bytes_per_thread_x // x_load_bytes
                chunk_i32 = x_load_bytes // 4

                c_k_div4 = _div_pow2(
                    _div_pow2(k_in, int(a_elem_vec_pack)) * int(a_elem_bytes),
                    4,
                )
                tile_k_dwords = (int(tile_k) * int(a_elem_bytes)) // (
                    4 * int(a_elem_vec_pack)
                )
                layout_x_tile_div4 = fx.make_layout(
                    (tile_m, tile_k_dwords), stride=(tile_k_dwords, 1)
                )
                c_chunk_i32 = chunk_i32
                tx_i32_base = tx * c_chunk_i32

                topk_i32 = fx.Int32(topk)
                mask24 = fx.Int32(0xFFFFFF)
                tokens_i32 = fx.Int32(tokens_in)

                def x_tile_chunk_coord_i32(i: int):
                    return tile_chunk_coord_i32(
                        tx_i32_base=tx_i32_base,
                        i=i,
                        total_threads=total_threads,
                        layout_tile_div4=layout_x_tile_div4,
                        chunk_i32=chunk_i32,
                    )

                x_load_vec_elems = (
                    x_load_bytes if a_elem_bytes == 1 else x_load_bytes // a_elem_bytes
                )

                def load_x(idx_i32):
                    if const_expr(use_global_a):
                        # Gather rows can span more than a 4 GiB buffer resource.
                        # Invalid routes already use row 0; K loads stay within a row.
                        ptr_type = fx.PointerType.get(
                            T.i32, address_space=fx.AddressSpace.Global, alignment=4
                        )
                        return fx.ptr_load(
                            fx.recast_iter(ptr_type, arg_x) + fx.Int64(idx_i32),
                            result_type=fx.Vector.make_type(chunk_i32, fx.Int32),
                        )
                    else:
                        # The 16B path uses element offsets; 8B/4B use bytes.
                        if const_expr(x_load_bytes == 16):
                            idx_elem = idx_i32 if a_elem_bytes == 1 else (idx_i32 * 2)
                            return buffer_copy_gmem16_dwordx4(
                                buffer_ops,
                                elem_type=x_elem,
                                idx_i32=idx_elem,
                                rsrc=x_rsrc,
                                vec_elems=vec16_elems,
                            )
                        idx_bytes = idx_i32 * 4
                        return _buffer_load_vec(
                            buffer_ops,
                            x_rsrc,
                            idx_bytes,
                            elem_type=x_elem,
                            vec_elems=x_load_vec_elems,
                            elem_bytes=a_elem_bytes,
                            offset_in_bytes=True,
                        )

                if const_expr(use_async_copy and a_elem_vec_pack > 1):
                    dma_bytes_pre = 16
                    eff_bytes_pre = (
                        int(tile_m) * int(eff_lds_stride) * int(a_elem_bytes)
                    )
                    num_x_addr_loads = max(
                        1, eff_bytes_pre // (total_threads * dma_bytes_pre)
                    )
                else:
                    num_x_addr_loads = num_x_loads
                x_row_base_div4 = []
                x_col_local_i32 = []
                x_row_local = []
                for i in range_constexpr(num_x_loads):
                    row_local, col_local_i32 = x_tile_chunk_coord_i32(i)
                    x_row_local.append(row_local)
                    x_col_local_i32.append(col_local_i32)

                    if const_expr(i < num_x_addr_loads):
                        sorted_row_i = bx_m + row_local
                        fused_i = buffer_ops.buffer_load(
                            sorted_rsrc, sorted_row_i, vec_width=1, dtype=T.i32
                        )
                        fused_u = fx.Uint32(fused_i)
                        t_i32 = fused_u & fx.Uint32(mask24)
                        s_i32 = fused_u >> 24

                        t_valid = t_i32 < fx.Uint32(tokens_i32)
                        s_valid = s_i32 < fx.Uint32(topk_i32)
                        ts_valid = t_valid & s_valid
                        t_safe = ts_valid.select(t_i32, fx.Uint32(0))
                        s_safe = ts_valid.select(s_i32, fx.Uint32(0))
                        row_ts_i32 = t_safe * fx.Uint32(topk_i32) + s_safe
                        row_ts_idx = fx.Index(row_ts_i32)

                        x_row_base_div4.append(row_ts_idx * c_k_div4)
                    else:
                        x_row_base_div4.append(fx.Index(0))

                def load_x_tile(base_k):
                    base_k_div4 = _div_pow2(
                        _div_pow2(base_k, int(a_elem_vec_pack)) * int(a_elem_bytes),
                        4,
                    )
                    parts = []
                    for i in range_constexpr(num_x_loads):
                        idx_i32 = x_row_base_div4[i] + base_k_div4 + x_col_local_i32[i]
                        x_vec = load_x(idx_i32)
                        parts.append(fx.Vector(x_vec).bitcast(i32_t))
                    return parts

                coord_wl = idx2crd(fx.Int32(tx), layout_tx_wave_lane)
                wave_id = coord_wl[0]
                lane_id = coord_wl[1]
                coord_l16 = idx2crd(fx.Int32(lane_id), layout_lane16)
                lane_div_16 = coord_l16[0]
                lane_mod_16 = coord_l16[1]

                row_a_lds = lane_mod_16

                col_offset_base = lane_div_16 * 16

                num_waves = 4
                body_n_per_wave = body_tile_n // num_waves
                body_num_acc_n = body_n_per_wave // 16
                c_n_per_wave = body_n_per_wave
                wave_mod_4 = _mod_pow2(wave_id, 4)
                n_tile_base = wave_mod_4 * c_n_per_wave

                body_by_n = by * tile_n + body_n_offset

                if const_expr(pack_N < scale_pack_n):
                    global_n_base = expert_off_idx + body_by_n + n_tile_base
                    n_off = _mod_pow2(_div_pow2(global_n_base, 16), scale_pack_n)
                    n_scale_shift_i32 = fx.Int32(n_off * 8)
                else:
                    n_scale_shift_i32 = None
                n_intra_list = [None] * body_num_acc_n
                n_blk_list = [None] * body_num_acc_n
                for i in range_constexpr(body_num_acc_n):
                    offset = i * 16
                    c_offset = offset
                    global_n = body_by_n + n_tile_base + c_offset + lane_mod_16
                    n_blk_list[i] = _div_pow2(global_n, 16)
                    n_intra_list[i] = _mod_pow2(global_n, 16)

                m_repeat = tile_m // 16
                k_unroll = tile_k_bytes // 128

                k_unroll_packed = k_unroll // pack_K
                m_repeat_packed = m_repeat // pack_M
                num_acc_n_packed = body_num_acc_n // pack_N

                def load_b_packs_k64(
                    base_k, ku: int, ni: int, *, n_blk_p=None, n_intra_p=None
                ):
                    """Load one B MFMA k-step.

                    fp4: single 16B load -> 2x i64 (lower MFMA half).
                    fp8: two adjacent k0 cells (32B) -> 4x i64 (full operand).

                    `n_blk_p` / `n_intra_p` allow callers to override the per-N
                    list. When ``None`` we fall back to the body-level defaults
                    (``n_blk_list`` / ``n_intra_list``).
                    """
                    blk = n_blk_p if n_blk_p is not None else n_blk_list
                    intra = n_intra_p if n_intra_p is not None else n_intra_list
                    routed_k0_base = _div_pow2(base_k, 64) + (ku * b_cells_per_ku)
                    k1 = lane_div_16
                    vec_elems = kpack_bytes // int(b_elem_bytes)

                    def load_cell(rsrc, expert_base, stride_n0, elem_type, k0):
                        idx_pack = (
                            expert_base
                            + blk[ni] * stride_n0
                            + k0 * b_stride_k0
                            + k1 * b_stride_klane
                            + intra[ni] * b_stride_nlane
                        )
                        b16 = _buffer_load_vec(
                            buffer_ops,
                            rsrc,
                            idx_pack,
                            elem_type=elem_type,
                            vec_elems=vec_elems,
                            elem_bytes=b_elem_bytes,
                            offset_in_bytes=(b_elem_bytes == 1),
                        )
                        b_i64x2 = fx.Vector(b16).bitcast(i64_t)
                        return (
                            b_i64x2[0],
                            b_i64x2[1],
                        )

                    if const_expr(shared_b):
                        # ``base_k`` uses the routed-weight storage width;
                        # recover the logical K offset for FP8 shared weights.
                        shared_k0_base = _div_pow2(base_k * b_byte_div, 64)
                        shared_k0_base += ku * 2
                        s0, s1 = load_cell(
                            shared_w_rsrc,
                            fx.Index(0),
                            shared_b_stride_n0,
                            default_f8_type(),
                            shared_k0_base,
                        )
                        s2, s3 = load_cell(
                            shared_w_rsrc,
                            fx.Index(0),
                            shared_b_stride_n0,
                            default_f8_type(),
                            shared_k0_base + 1,
                        )
                        return s0, s1, s2, s3

                    routed_b_base = (
                        fx.Index(0) if const_expr(w_per_expert_base) else expert_b_base
                    )
                    b0, b1 = load_cell(
                        routed_w_rsrc,
                        routed_b_base,
                        b_stride_n0,
                        w_elem_type(),
                        routed_k0_base,
                    )
                    if const_expr(is_f8_b):
                        b2, b3 = load_cell(
                            routed_w_rsrc,
                            routed_b_base,
                            b_stride_n0,
                            w_elem_type(),
                            routed_k0_base + 1,
                        )
                        return b0, b1, b2, b3
                    return b0, b1

                def accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p):
                    """Append one ku's (p0..p3) N-packs to b_tile (p2/p3 fp8-B only)."""
                    packs0, packs1, packs2, packs3 = [], [], [], []
                    for ni in range_constexpr(body_num_acc_n):
                        b = load_b_packs_k64(
                            base_k,
                            ku,
                            ni,
                            n_blk_p=n_blk_p,
                            n_intra_p=n_intra_p,
                        )
                        packs0.append(b[0])
                        packs1.append(b[1])
                        if const_expr(body_b_has_full_operand):
                            packs2.append(b[2])
                            packs3.append(b[3])
                    b_tile.append((packs0, packs1, packs2, packs3))

                def load_b_tile(base_k, *, n_blk_p=None, n_intra_p=None):
                    b_tile = []
                    for ku in range_constexpr(k_unroll):
                        accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p)
                    return b_tile

                b_split_enabled = k_unroll >= 2
                is_prefill_shape = (
                    int(tile_m) == 64
                    and int(body_tile_n) == 128
                    and int(tile_k) == 256
                    and bool(use_async_copy)
                    and a_elem_vec_pack > 1
                )
                if const_expr(b_split_enabled and is_prefill_shape and k_unroll >= 4):
                    b_split_ku = k_unroll - 1
                else:
                    b_split_ku = k_unroll // 2 if b_split_enabled else k_unroll

                def load_b_tile_lo(base_k, *, n_blk_p=None, n_intra_p=None):
                    """Load first half of B tile (ku < _b_split_ku)."""
                    b_tile = []
                    for ku in range_constexpr(b_split_ku):
                        accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p)
                    return b_tile

                def load_b_tile_hi(base_k, *, n_blk_p=None, n_intra_p=None):
                    """Load second half of B tile (ku >= _b_split_ku)."""
                    b_tile = []
                    for ku in range_constexpr(b_split_ku, k_unroll):
                        accum_b_ku(b_tile, base_k, ku, n_blk_p, n_intra_p)
                    return b_tile

                def load_scale(arg_scale, rsrc, scale_info, ku, mni):
                    if const_expr(per_token):
                        # Unit e8m0 block scales (127 = 2^0) in every byte: the
                        # fp32 scales are applied in the epilogue.
                        return fx.Vector.from_elements([fx.Int32(0x7F7F7F7F)], i32_t)
                    k_lane = lane_div_16
                    n_lane = lane_mod_16
                    idx_pack = (
                        mni * scale_info.stride_n0
                        + ku * scale_info.stride_k0
                        + k_lane * scale_info.stride_klane
                        + n_lane
                    )
                    s = buffer_ops.buffer_load(rsrc, idx_pack, vec_width=1, dtype=T.i32)
                    return fx.Vector.from_elements([s], i32_t)

                def apply_k_shift(scale_vec, k_shift_bits):
                    if const_expr(k_shift_bits > 0):
                        val = fx.Vector(scale_vec)[0]
                        val = (fx.Uint32(val) >> fx.Uint32(k_shift_bits)).ir_value()
                        return fx.Vector.from_elements([val], i32_t)
                    return scale_vec

                def load_b_scale_tile(base_k, k_shift_bits=0, *, by_n_p=None):
                    """Load B-scale tile.

                    `by_n_p` overrides the body-default `by_n`.
                    """
                    byn = by_n_p if by_n_p is not None else body_by_n
                    b_scale_tile = []
                    for ku in range_constexpr(k_unroll_packed):
                        for ni in range_constexpr(num_acc_n_packed):
                            scale = load_scale(
                                arg_scale_w,
                                weight_scale_rsrc,
                                layout_b_scale,
                                ku + base_k,
                                ni
                                + _div_pow2(
                                    _div_pow2(
                                        weight_expert_off_idx + byn + n_tile_base,
                                        scale_pack_n,
                                    ),
                                    16,
                                ),
                            )
                            scale = apply_k_shift(scale, k_shift_bits)
                            b_scale_tile.append(scale)
                    return b_scale_tile

                def load_a_scale_tile(base_k, k_shift_bits=0):
                    a_scale_tile = []
                    for ku in range_constexpr(k_unroll_packed):
                        for mi in range_constexpr(m_repeat_packed):
                            scale = load_scale(
                                arg_scale_x,
                                sx_rsrc,
                                layout_a_scale,
                                ku + base_k,
                                mi + _div_pow2(_div_pow2(bx_m, scale_pack_m), 16),
                            )
                            scale = apply_k_shift(scale, k_shift_bits)
                            a_scale_tile.append(scale)
                    return a_scale_tile

                def prefetch_ab_scale_tile(base_k, k_shift_bits=0, *, by_n_p=None):
                    return [
                        load_a_scale_tile(base_k, k_shift_bits),
                        load_b_scale_tile(base_k, k_shift_bits, by_n_p=by_n_p),
                    ]

                def store_x_tile_to_lds(vec_x_in_parts, lds_base):
                    for i in range_constexpr(num_x_loads):
                        row_local = x_row_local[i]
                        col_local_i32 = x_col_local_i32[i]
                        if const_expr(x_load_bytes == 16):
                            lds_store_16b_xor16(
                                lds_ptr=lds_x,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base,
                                vec_part_i32x4=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )
                        elif const_expr(x_load_bytes == 8):
                            lds_store_8b_xor16(
                                lds_ptr=lds_x,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base,
                                vec_part_i32x2=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )
                        else:
                            lds_store_4b_xor16(
                                lds_ptr=lds_x,
                                layout_lds=layout_lds,
                                row_local=row_local,
                                col_local_i32=col_local_i32,
                                tx_c4=4,
                                k_blocks16=k_blocks16,
                                lds_base=lds_base,
                                vec_part_i32x1=vec_x_in_parts[i],
                                elem_bytes=elem_bytes,
                            )

                if const_expr(use_async_copy):
                    dma_bytes = 16
                    wave_size = 64
                    eff_bytes_per_buffer = (
                        int(tile_m) * int(eff_lds_stride) * int(a_elem_bytes)
                    )
                    num_dma_loads = max(
                        1, eff_bytes_per_buffer // (total_threads * dma_bytes)
                    )
                    c_a_elem_bytes_dma = int(a_elem_bytes)
                    c_wave_dma_bytes = wave_size * dma_bytes

                    def dma_x_tile_to_lds(base_k, lds_base):
                        c4_idx = 4
                        base_k_div4 = ((base_k // c_a_pack) * int(elem_bytes)) // 4

                        lds_ptr_i64 = None
                        for i in range_constexpr(num_dma_loads):
                            row_local_i = x_row_local[i]
                            col_local_i32_i = x_col_local_i32[i]
                            col_local_sw = swizzle_xor16(
                                row_local_i, col_local_i32_i * c4_idx, k_blocks16
                            )
                            row_k_dw = x_row_base_div4[i] + base_k_div4
                            global_byte_idx = row_k_dw * c4_idx + col_local_sw
                            if const_expr(use_global_a):
                                src = fx.recast_iter(fx.Uint8, arg_x) + fx.Int64(
                                    global_byte_idx
                                )
                                # global_load_lds needs each lane's explicit LDS address.
                                dst = lds_x + fx.Int64(
                                    lds_base * c_a_elem_bytes_dma
                                    + (tx + i * total_threads) * dma_bytes
                                )
                                rocdl.global_load_lds(
                                    fx.to_llvm_ptr(src),
                                    fx.to_llvm_ptr(dst),
                                    dma_bytes,
                                    0,
                                )
                            else:
                                global_offset = fx.Int32(global_byte_idx)

                                if const_expr(i == 0):
                                    lds_addr = (
                                        fx.ptrtoint(lds_x)
                                        + lds_base * c_a_elem_bytes_dma
                                        + wave_id * c_wave_dma_bytes
                                    )
                                    lds_ptr_i64 = rocdl.readfirstlane(
                                        T.i64, fx.Int64(lds_addr)
                                    )
                                else:
                                    lds_ptr_i64 = lds_ptr_i64 + fx.Int64(
                                        total_threads * dma_bytes
                                    )

                                lds_ptr = fx.to_llvm_ptr(
                                    fx.inttoptr(
                                        fx.PointerType.get(
                                            T.i8, fx.AddressSpace.Shared
                                        ),
                                        lds_ptr_i64,
                                    )
                                )

                                rocdl.raw_ptr_buffer_load_lds(
                                    x_rsrc,
                                    lds_ptr,
                                    fx.Int32(dma_bytes),
                                    global_offset,
                                    fx.Int32(0),
                                    fx.Int32(0),
                                    fx.Int32(0),
                                )

                    def prefetch_x_to_lds(base_k, lds_base):
                        dma_x_tile_to_lds(base_k, lds_base)

                def lds_load_packs_k64(curr_row_a_lds, col_base, lds_base):
                    col_base_swz_bytes = swizzle_xor16(
                        curr_row_a_lds, col_base, k_blocks16
                    )
                    col_base_swz = (
                        col_base_swz_bytes
                        if elem_bytes == 1
                        else (col_base_swz_bytes // 2)
                    )
                    idx_a16 = crd2idx(
                        [fx.Int32(curr_row_a_lds), fx.Int32(col_base_swz)], layout_lds
                    )
                    idx_a16 = idx_a16 + lds_base
                    loaded_u8 = fx.ptr_load(
                        fx.recast_iter(fx.Uint8, lds_x) + fx.Int64(idx_a16),
                        result_type=fx.Vector.make_type(16, fx.Uint8),
                    )
                    a_i64x2 = fx.Vector(loaded_u8).bitcast(fx.Int64)
                    a0 = a_i64x2[0]
                    a1 = a_i64x2[1]
                    return a0, a1

                def compute_tile(
                    acc_in,
                    b_tile_in,
                    lds_base,
                    a_scale=None,
                    b_scale=None,
                    *,
                    prefetch_epilogue: bool = False,
                    a0_prefetch=None,
                    a1_prefetch=None,
                    b_hi_loader=None,
                    n_scale_shift_p=None,
                    ku_count=None,
                ):
                    nss = (
                        n_scale_shift_p
                        if n_scale_shift_p is not None
                        else n_scale_shift_i32
                    )
                    # PR3117 stage2 NaN fix: restrict the MFMA K-loop to the valid
                    # to mfma_scale, eliminating 0*NaN propagation into the output.
                    ku_loop = k_unroll if ku_count is None else ku_count
                    if const_expr(b_hi_loader is not None):
                        b_tile_full = [None] * k_unroll
                        for i in range_constexpr(b_split_ku):
                            b_tile_full[i] = b_tile_in[i]
                    else:
                        b_tile_full = b_tile_in
                    acc_list = list(acc_in)
                    epilogue_pf = None
                    bias = None
                    wsc = None
                    if const_expr(prefetch_epilogue):
                        if const_expr(per_token):
                            wsc = []
                            for ni in range_constexpr(body_num_acc_n):
                                global_n = (
                                    body_by_n + n_tile_base + ni * 16 + lane_mod_16
                                )
                                wsc.append(
                                    buffer_ops.buffer_load(
                                        sw_rsrc,
                                        expert_off_idx + global_n,
                                        vec_width=1,
                                        dtype=T.f32,
                                    )
                                )
                        if const_expr(enable_bias):
                            bias = []
                            for ni in range_constexpr(body_num_acc_n):
                                global_n = (
                                    body_by_n + n_tile_base + ni * 16 + lane_mod_16
                                )
                                bias_offset = expert_off_idx + global_n
                                bias.append(load_bias_scalar(bias_rsrc, bias_offset))
                        tw_pf = None
                        if const_expr(row_w):
                            tw_pf = []
                            lane_div_16_mul4_pf = lane_div_16 * 4
                            T.vec(4, f32)
                            if const_expr(lds_tw is not None):
                                for mi in range_constexpr(m_repeat):
                                    mi_base_pf = mi * 16
                                    lds_row_pf = mi_base_pf + lane_div_16_mul4_pf
                                    tw_v4 = fx.ptr_load(
                                        lds_tw + fx.Int32(lds_row_pf),
                                        result_type=fx.Vector.make_type(4, fx.Float32),
                                    ).ir_value()
                                    for ii in range_constexpr(4):
                                        tw_pf.append(fx.Vector(tw_v4)[ii])
                            else:
                                for mi in range_constexpr(m_repeat):
                                    mi_base_pf = mi * 16
                                    base_row_pf = (
                                        bx_m + mi_base_pf + lane_div_16_mul4_pf
                                    )
                                    tw_v4 = buffer_ops.buffer_load(
                                        sorted_w_rsrc,
                                        base_row_pf,
                                        vec_width=4,
                                        dtype=f32,
                                    )
                                    for ii in range_constexpr(4):
                                        tw_pf.append(fx.Vector(tw_v4)[ii])
                        epilogue_pf = (wsc, tw_pf, bias)

                    c0_i64 = fx.Int64(0)

                    def pack_i64x4_to_i32x8(x0, x1, x2, x3):
                        v4 = fx.Vector.from_elements([x0, x1, x2, x3], i64_t)
                        return v4.bitcast(i32_t)

                    pack_K_shift = (pack_K - 1).bit_length()
                    pack_K_mask = pack_K - 1

                    xdl_arb_hint = (
                        int(tile_m) == 64
                        and int(body_tile_n) == 128
                        and int(tile_k) == 256
                        and bool(use_async_copy)
                        and a_elem_vec_pack > 1
                    )
                    if const_expr(xdl_arb_hint):
                        rocdl.disable_xdl_arb_stall()

                    if const_expr(b_hi_loader is not None):
                        b_hi = b_hi_loader()
                        for bhi_i in range_constexpr(len(b_hi)):
                            b_tile_full[b_split_ku + bhi_i] = b_hi[bhi_i]

                    rocdl.s_setprio(1)

                    for k_idx in range_constexpr(ku_loop):
                        ku128 = k_idx >> pack_K_shift
                        ikxdl = k_idx & pack_K_mask

                        b_packs = b_tile_full[k_idx]
                        b_packs0 = b_packs[0]
                        b_packs1 = b_packs[1]
                        if const_expr(body_b_has_full_operand):
                            b_packs2 = b_packs[2]
                            b_packs3 = b_packs[3]

                        col_base = col_offset_base + (k_idx * 128) // a_elem_vec_pack

                        for mi in range_constexpr(m_repeat_packed):
                            a_scale_i32 = a_scale[ku128 * m_repeat_packed + mi]
                            a_scale_val = fx.Vector(a_scale_i32)[0]
                            if const_expr(m_scale_shift_i32 is not None):
                                a_scale_val = (
                                    fx.Uint32(a_scale_val)
                                    >> fx.Uint32(m_scale_shift_i32)
                                ).ir_value()
                            a128_list = [None] * pack_M
                            for imxdl in range_constexpr(pack_M):
                                col_base0 = col_base
                                mi_idx = mi * pack_M + imxdl
                                mi_val = mi_idx * 16
                                curr_row_a_lds = row_a_lds + mi_val

                                if const_expr(
                                    (a0_prefetch is not None)
                                    and (k_idx == 0)
                                    and (mi_idx == 0)
                                ):
                                    a0, a1 = a0_prefetch
                                elif const_expr(
                                    (a1_prefetch is not None)
                                    and (k_idx == 1)
                                    and (mi_idx == 0)
                                ):
                                    a0, a1 = a1_prefetch
                                else:
                                    a0, a1 = lds_load_packs_k64(
                                        curr_row_a_lds, col_base0, lds_base
                                    )

                                if const_expr(is_f8_a):
                                    col_base1 = col_base + 64
                                    a2, a3 = lds_load_packs_k64(
                                        curr_row_a_lds, col_base1, lds_base
                                    )
                                    a128_list[imxdl] = pack_i64x4_to_i32x8(
                                        a0, a1, a2, a3
                                    )
                                else:
                                    a128_list[imxdl] = pack_i64x4_to_i32x8(
                                        a0, a1, c0_i64, c0_i64
                                    )

                            for ni in range_constexpr(num_acc_n_packed):
                                b_scale_i32 = b_scale[ku128 * num_acc_n_packed + ni]
                                b_scale_val = fx.Vector(b_scale_i32)[0]
                                if const_expr(nss is not None):
                                    b_scale_val = (
                                        fx.Uint32(b_scale_val) >> fx.Uint32(nss)
                                    ).ir_value()

                                b128_list = [None] * pack_N
                                for inxdl in range_constexpr(pack_N):
                                    ni_idx = ni * pack_N + inxdl
                                    if const_expr(body_b_has_full_operand):
                                        b128_list[inxdl] = pack_i64x4_to_i32x8(
                                            b_packs0[ni_idx],
                                            b_packs1[ni_idx],
                                            b_packs2[ni_idx],
                                            b_packs3[ni_idx],
                                        )
                                    else:
                                        b128_list[inxdl] = pack_i64x4_to_i32x8(
                                            b_packs0[ni_idx],
                                            b_packs1[ni_idx],
                                            c0_i64,
                                            c0_i64,
                                        )

                                for imxdl in range_constexpr(pack_M):
                                    mi_idx = mi * pack_M + imxdl
                                    a128 = a128_list[imxdl]

                                    for inxdl in range_constexpr(pack_N):
                                        ni_idx = ni * pack_N + inxdl

                                        b128 = b128_list[inxdl]

                                        acc_idx = mi_idx * body_num_acc_n + ni_idx
                                        acc_list[acc_idx] = mixed_b_mfma(
                                            a128,
                                            b128,
                                            acc_list[acc_idx],
                                            ikxdl * scale_pack_m + imxdl,
                                            a_scale_val,
                                            ikxdl * scale_pack_n + inxdl,
                                            b_scale_val,
                                        )

                    return acc_list, epilogue_pf

                lds_tile_elems = tile_m * lds_stride
                lds_base_cur = fx.Index(0)
                lds_base_nxt = lds_tile_elems

                rocdl.sched_barrier(0)

                def hot_loop_scheduler():
                    mfma_group = body_num_acc_n
                    mfma_total = (k_unroll * 2) * m_repeat * mfma_group
                    mfma_per_iter = 2 * mfma_group
                    sche_iters = (
                        0 if mfma_per_iter == 0 else (mfma_total // mfma_per_iter)
                    )

                    rocdl.sched_dsrd(2)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    rocdl.sched_mfma(1)
                    if const_expr(tile_m == 16):
                        rocdl.sched_vmem(1)
                    if const_expr(body_num_acc_n < 4):
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(1)
                        if const_expr(tile_m == 16):
                            rocdl.sched_vmem(1)
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(1)
                        if const_expr(tile_m == 16):
                            rocdl.sched_vmem(1)
                        rocdl.sched_mfma(1)

                    if const_expr(use_async_copy):
                        dswr_tail = 0
                    else:
                        dswr_tail = num_x_loads
                        if const_expr(dswr_tail > sche_iters):
                            dswr_tail = sche_iters
                    dswr_start = sche_iters - dswr_tail

                    for sche_i in range_constexpr(sche_iters):
                        rocdl.sched_vmem(1)
                        rocdl.sched_mfma(mfma_group)
                        rocdl.sched_dsrd(1)
                        rocdl.sched_mfma(mfma_group)
                        if const_expr(dswr_tail > 0 and sche_i >= dswr_start - 1):
                            rocdl.sched_dswr(1)

                    rocdl.sched_barrier(0)

                def k_shift_bits(k_py):
                    if const_expr(pack_K >= scale_pack_k):
                        return 0
                    return ((k_py // 128) % scale_pack_k) * scale_pack_m * 8

                def k_base(k_py):
                    return k_py // scale_pack_k // 128

                row_stride_bytes_pre = int(model_dim) * int(out_elem_bytes)
                use_buf_atomic_pre = bool(accumulate) and (
                    row_stride_bytes_pre <= 16384
                )
                c_tile_m_idx = tile_m
                tid_in_range = fx.Index(tx) < c_tile_m_idx
                r216_defer_tid = bool(
                    r139_xdma_first
                    and use_async_copy
                    and int(tile_m) == 64
                    and int(body_tile_n) == 128
                    and int(tile_k) == 256
                )

                def emit_tid_lds_prologue():
                    def _tid_then():
                        tid_row = bx_m + tx
                        tid_val = buffer_ops.buffer_load(
                            sorted_rsrc, tid_row, vec_width=1, dtype=T.i32
                        )
                        if const_expr(doweight_stage2):
                            tw_val_m = buffer_ops.buffer_load(
                                sorted_w_rsrc, tid_row, vec_width=1, dtype=f32
                            )
                        if const_expr(per_token):
                            # Route scale of A2 row t * topk + s; padded and
                            # dropped rows read row 0 (their output is masked).
                            t_pt = tid_val & fx.Int32(0xFFFFFF)
                            s_pt = fx.Uint32(tid_val) >> 24
                            pt_valid = (
                                fx.Uint32(fx.Int32(tid_row)) < fx.Uint32(num_valid_i32)
                            ) & (
                                (fx.Uint32(t_pt) < fx.Uint32(tokens_i32_guard))
                                & (s_pt < fx.Uint32(topk))
                            )
                            a_row_pt = pt_valid.select(
                                t_pt * fx.Int32(topk) + fx.Int32(s_pt), fx.Int32(0)
                            )
                            a_sc_pt = buffer_ops.buffer_load(
                                sx_rsrc, a_row_pt, vec_width=1, dtype=f32
                            )
                            if const_expr(doweight_stage2):
                                tw_val_m = tw_val_m * a_sc_pt
                            else:
                                tw_val_m = a_sc_pt
                        if const_expr(use_buf_atomic_pre):
                            t_pre = tid_val & fx.Int32(0xFFFFFF)
                            s_pre = fx.Uint32(tid_val) >> 24
                            row_byte_off = t_pre * fx.Int32(row_stride_bytes_pre)
                            global_row_i32 = fx.Int32(tid_row)
                            valid = (
                                (fx.Uint32(global_row_i32) < fx.Uint32(num_valid_i32))
                                & (fx.Uint32(t_pre) < fx.Uint32(tokens_i32_guard))
                                & (s_pre < fx.Uint32(topk))
                            )
                            # OOB under the output < 4 GiB - 1 MiB contract.
                            # Reserve 64 KiB for columns without uint32 wrap.
                            stored_val = valid.select(
                                fx.Int32(row_byte_off), fx.Int32(0xFFFF0000)
                            )
                        else:
                            stored_val = tid_val
                        fx.ptr_store(
                            fx.Vector.from_elements([stored_val], fx.Int32),
                            lds_tid + fx.Int32(tx),
                        )
                        if const_expr(row_w):
                            fx.ptr_store(
                                fx.Vector.from_elements([tw_val_m], fx.Float32),
                                lds_tw + fx.Int32(tx),
                            )

                    @flyc.jit
                    def _tid_dispatch():
                        if tid_in_range:
                            _tid_then()

                    _tid_dispatch()

                if const_expr(not r216_defer_tid):
                    emit_tid_lds_prologue()

                k0 = fx.Index(0)
                k0_bk = k0
                if const_expr(r139_xdma_first):
                    prefetch_x_to_lds(k0, lds_base_cur)
                    rocdl.sched_barrier(0)
                if const_expr(b_split_enabled):
                    b_cur = load_b_tile_lo(k0_bk)
                else:
                    b_cur = load_b_tile(k0_bk)
                a_scale_pong, b_scale_pong = prefetch_ab_scale_tile(
                    k_base(0), k_shift_bits(0)
                )
                rocdl.sched_barrier(0)
                if const_expr(not r139_xdma_first):
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k0, lds_base_cur)
                    else:
                        x_regs0 = load_x_tile(k0)
                        store_x_tile_to_lds(x_regs0, lds_base_cur)
                elif const_expr(not use_async_copy):
                    x_regs0 = load_x_tile(k0)
                    store_x_tile_to_lds(x_regs0, lds_base_cur)
                if const_expr(r216_defer_tid):
                    emit_tid_lds_prologue()
                    rocdl.sched_barrier(0)
                gpu.barrier()

                acc = [acc_init] * body_num_acc_n * m_repeat
                lds_base_pong = lds_base_cur
                lds_base_ping = lds_base_nxt

                a0_prefetch_pong = lds_load_packs_k64(
                    row_a_lds, col_offset_base, lds_base_pong
                )
                a1_col_base = col_offset_base + 128 // a_elem_vec_pack
                a1_prefetch_pong = (
                    lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_pong)
                    if pack_K >= 2
                    else None
                )

                num_k_tiles_py = num_k_tiles_per_batch
                odd_k_tiles = (num_k_tiles_py % 2) == 1
                tail_tiles = 1 if odd_k_tiles else 2
                k_main2_py = (num_k_tiles_py - tail_tiles) * int(tile_k)
                if const_expr(k_main2_py < 0):
                    k_main2_py = 0

                # uninitialized -> feeding them to mfma_scale yields NaN.  Skip
                K_per_ku_s2 = int(tile_k) // int(k_unroll)
                pad_ku_skip_s2 = (
                    min(int(k_unroll), int(inter_dim_pad) // K_per_ku_s2)
                    if inter_dim_pad > 0
                    else 0
                )
                tail_ku_s2 = int(k_unroll) - pad_ku_skip_s2

                c2_tile_k = tile_k * 2
                b_pong = b_cur
                k0_pong_bk = k0_bk

                # would create a region whose internal SSA values cannot be used
                def make_b_hi_loader(base_k):
                    """Create a b_hi_loader callable for a given base_k."""
                    return lambda bk=base_k: load_b_tile_hi(bk)

                if const_expr(k_main2_py > 0):
                    for k_iv_py in range_constexpr(0, k_main2_py, tile_k * 2):
                        k_iv = fx.Index(k_iv_py)
                        next_k1 = k_iv + tile_k
                        next_k1_py = k_iv_py + tile_k
                        next_k1_bk = next_k1 // b_byte_div
                        if const_expr(use_async_copy):
                            prefetch_x_to_lds(next_k1, lds_base_ping)
                        else:
                            x_regs_ping = load_x_tile(next_k1)
                        a_scale_ping, b_scale_ping = prefetch_ab_scale_tile(
                            k_base(next_k1_py), k_shift_bits(next_k1_py)
                        )
                        b_ping_lo = (
                            load_b_tile_lo(next_k1_bk)
                            if b_split_enabled
                            else load_b_tile(next_k1_bk)
                        )

                        acc, _ = compute_tile(
                            acc,
                            b_pong,
                            lds_base_pong,
                            a_scale_pong,
                            b_scale_pong,
                            a0_prefetch=a0_prefetch_pong,
                            a1_prefetch=a1_prefetch_pong,
                            b_hi_loader=(
                                make_b_hi_loader(k0_pong_bk)
                                if b_split_enabled
                                else None
                            ),
                        )
                        if const_expr(not use_async_copy):
                            store_x_tile_to_lds(x_regs_ping, lds_base_ping)
                        gpu.barrier()

                        a0_prefetch_ping = lds_load_packs_k64(
                            row_a_lds, col_offset_base, lds_base_ping
                        )
                        a1_prefetch_ping = (
                            lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_ping)
                            if pack_K >= 2
                            else None
                        )

                        next_k2 = k_iv + c2_tile_k
                        next_k2_py = k_iv_py + tile_k * 2
                        next_k2_bk = next_k2 // b_byte_div
                        if const_expr(use_async_copy):
                            prefetch_x_to_lds(next_k2, lds_base_pong)
                        else:
                            x_regs_pong = load_x_tile(next_k2)
                        a_scale_pong, b_scale_pong = prefetch_ab_scale_tile(
                            k_base(next_k2_py), k_shift_bits(next_k2_py)
                        )
                        b_pong = (
                            load_b_tile_lo(next_k2_bk)
                            if b_split_enabled
                            else load_b_tile(next_k2_bk)
                        )

                        acc, _ = compute_tile(
                            acc,
                            b_ping_lo,
                            lds_base_ping,
                            a_scale_ping,
                            b_scale_ping,
                            a0_prefetch=a0_prefetch_ping,
                            a1_prefetch=a1_prefetch_ping,
                            b_hi_loader=(
                                make_b_hi_loader(next_k1_bk)
                                if b_split_enabled
                                else None
                            ),
                        )
                        k0_pong_bk = next_k2_bk
                        if const_expr(not use_async_copy):
                            store_x_tile_to_lds(x_regs_pong, lds_base_pong)
                        gpu.barrier()

                        a0_prefetch_pong = lds_load_packs_k64(
                            row_a_lds, col_offset_base, lds_base_pong
                        )
                        a1_prefetch_pong = (
                            lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_pong)
                            if pack_K >= 2
                            else None
                        )

                if const_expr(odd_k_tiles):
                    acc, epilogue_pf = compute_tile(
                        acc,
                        b_pong,
                        lds_base_pong,
                        a_scale_pong,
                        b_scale_pong,
                        a0_prefetch=a0_prefetch_pong,
                        a1_prefetch=a1_prefetch_pong,
                        prefetch_epilogue=True,
                        ku_count=tail_ku_s2,
                        b_hi_loader=(
                            make_b_hi_loader(k0_pong_bk) if b_split_enabled else None
                        ),
                    )

                else:
                    k_tail1 = (k_in + tile_k - 1) // tile_k * tile_k - tile_k
                    k_tail1_py = (
                        int(inter_dim) + tile_k - 1
                    ) // tile_k * tile_k - tile_k
                    k_tail1_bk = k_tail1 // b_byte_div
                    if const_expr(use_async_copy):
                        prefetch_x_to_lds(k_tail1, lds_base_ping)
                    else:
                        x_regs_ping = load_x_tile(k_tail1)
                    b_ping_lo = (
                        load_b_tile_lo(k_tail1_bk)
                        if b_split_enabled
                        else load_b_tile(k_tail1_bk)
                    )
                    a_scale_ping, b_scale_ping = prefetch_ab_scale_tile(
                        k_base(k_tail1_py), k_shift_bits(k_tail1_py)
                    )

                    acc, _ = compute_tile(
                        acc,
                        b_pong,
                        lds_base_pong,
                        a_scale_pong,
                        b_scale_pong,
                        a0_prefetch=a0_prefetch_pong,
                        a1_prefetch=a1_prefetch_pong,
                        b_hi_loader=(
                            make_b_hi_loader(k0_pong_bk) if b_split_enabled else None
                        ),
                    )

                    if const_expr(not use_async_copy):
                        store_x_tile_to_lds(x_regs_ping, lds_base_ping)
                    gpu.barrier()

                    a0_prefetch_ping = lds_load_packs_k64(
                        row_a_lds, col_offset_base, lds_base_ping
                    )
                    a1_prefetch_ping = (
                        lds_load_packs_k64(row_a_lds, a1_col_base, lds_base_ping)
                        if pack_K >= 2
                        else None
                    )
                    acc, epilogue_pf = compute_tile(
                        acc,
                        b_ping_lo,
                        lds_base_ping,
                        a_scale_ping,
                        b_scale_ping,
                        a0_prefetch=a0_prefetch_ping,
                        a1_prefetch=a1_prefetch_ping,
                        prefetch_epilogue=True,
                        ku_count=tail_ku_s2,
                        b_hi_loader=(
                            make_b_hi_loader(k_tail1_bk) if b_split_enabled else None
                        ),
                    )

                tw_pf = None
                bias_pf = None
                wsc_pf = None
                if const_expr(epilogue_pf is not None):
                    wsc_pf, tw_pf, bias_pf = epilogue_pf
                if const_expr(per_token and (wsc_pf is None or tw_pf is None)):
                    raise RuntimeError("per_token stage2 needs the epilogue prefetch")

                mask24_i32 = fx.Int32(0xFFFFFF)
                topk_i32_v = topk_i32

                zero_i32 = fx.Int32(0)

                def atomic_add_f16x2(val_f16x2, byte_off_i32):
                    rocdl.raw_ptr_buffer_atomic_fadd(
                        val_f16x2,
                        out_rsrc,
                        byte_off_i32,
                        zero_i32,
                        zero_i32,
                    )

                if const_expr(lds_out is None):
                    raise RuntimeError(
                        "FLIR_MOE_STAGE2_CSHUFFLE=1 but lds_out is not allocated/aliased."
                    )

                out_base_i64 = fx.Int64(fx.ptrtoint(arg_out))
                out_base_idx = fx.Index(out_base_i64)

                def write_row_to_lds(
                    *,
                    mi: int,
                    ii: int,
                    row_in_tile,
                    row,
                    row_base_lds,
                    col_base_local,
                    num_acc_n: int,
                    lds_out,
                ):
                    if const_expr(row_w):
                        tw_idx = (mi * 4) + ii
                        if const_expr(tw_pf is not None):
                            tw = tw_pf[tw_idx]
                        else:
                            tw = buffer_ops.buffer_load(
                                sorted_w_rsrc, row, vec_width=1, dtype=f32
                            )

                    for ni in range_constexpr(num_acc_n):
                        col_local = col_base_local + (ni * 16)
                        acc_idx = mi * num_acc_n + ni
                        v = fx.Vector(acc[acc_idx])[ii]
                        if const_expr(per_token):
                            v = v * wsc_pf[ni]
                        if const_expr(enable_bias):
                            v = v + bias_pf[ni]

                        if const_expr(row_w):
                            v = v * tw
                        out_ty = fx.Numeric.from_ir_type(out_elem())
                        v_out = v.to(out_ty)

                        lds_idx = row_base_lds + col_local
                        out_fly_dtype = fx.BFloat16 if out_is_bf16 else fx.Float16
                        fx.ptr_store(
                            fx.Vector.from_elements([v_out], out_fly_dtype),
                            lds_out + fx.Int32(lds_idx),
                        )

                row_stride_bytes_py = int(model_dim) * int(out_elem_bytes)
                use_buf_atomic = bool(accumulate) and (row_stride_bytes_py <= 16384)
                out_elem_bytes_i32 = (
                    fx.Int32(int(out_elem_bytes)) if use_buf_atomic else None
                )

                def precompute_row(*, row_local, row):
                    if const_expr(use_buf_atomic):
                        row_byte_off_i32 = fx.ptr_load(
                            lds_tid + fx.Int32(row_local)
                        ).ir_value()
                        return (
                            (None, None, row_byte_off_i32),
                            None,
                        )
                    fused2 = fx.ptr_load(lds_tid + fx.Int32(row_local)).ir_value()
                    row_i32 = fx.Int32(row)
                    row_valid0 = fx.Uint32(row_i32) < fx.Uint32(num_valid_i32)
                    t = fused2 & mask24_i32
                    s = fused2 >> 24
                    t_ok = fx.Uint32(t) < fx.Uint32(tokens_i32)
                    s_ok = fx.Uint32(s) < fx.Uint32(topk_i32_v)
                    row_valid = (row_valid0 & (t_ok & s_ok)).ir_value()
                    t_idx = fx.Index(t)
                    s_idx = fx.Index(s)
                    ts_idx = t_idx * topk + s_idx
                    if const_expr(accumulate):
                        row_byte_base = out_base_idx + t_idx * (
                            model_dim * out_elem_bytes
                        )
                    elif const_expr(need_fp8_out):
                        row_byte_base = out_base_idx + ts_idx * out_row_bytes_const
                    else:
                        row_byte_base = out_base_idx + ts_idx * (
                            model_dim * out_elem_bytes
                        )
                    row_byte_off_i32 = None
                    return ((fused2, row_byte_base, row_byte_off_i32), row_valid)

                def store_pair(*, row_local, row, row_ctx, col_pair0, col_g0, frag):
                    _fused, row_byte_base, row_byte_off_i32 = row_ctx
                    if const_expr(need_fp8_out):
                        # frag is vector<e_vec x f32>; e_vec==8 == one opus
                        # 8-col MXFP8 group. Quantize to e4m3 + one e8m0 byte.
                        c0_i32_q = fx.Int32(0)
                        c1_i32_q = fx.Int32(1)
                        c7_i32_q = fx.Int32(7)
                        c23_i32_q = fx.Int32(23)
                        c254_i32_q = fx.Int32(254)
                        c255_i32_q = fx.Int32(0xFF)
                        c0_f32_q = fx.Float32(0.0)
                        frag_vec = fx.Vector(frag)
                        frag_vals = []
                        for i in range_constexpr(e_vec):
                            frag_vals.append(frag_vec[i].to(fx.Float32))
                        local_max = c0_f32_q
                        for i in range_constexpr(e_vec):
                            local_max = fx.max(local_max, abs(frag_vals[i]))
                        # opus: E = bf16/f32 biased exp(amax) - 7, clamp E>=1,
                        # E=0 when amax==0. scale byte = E; dequant = fp8*2^(E-127).
                        amax_bits = local_max.bitcast(fx.Int32)
                        ax_e = (amax_bits >> c23_i32_q) & c255_i32_q
                        E = ax_e - c7_i32_q
                        E = (E > c1_i32_q).select(E, c1_i32_q)
                        E = (amax_bits == c0_i32_q).select(c0_i32_q, E)
                        quant_scale = ((c254_i32_q - E) << c23_i32_q).bitcast(
                            fx.Float32
                        )
                        scaled_vals = []
                        for i in range_constexpr(e_vec):
                            scaled_vals.append(frag_vals[i] * quant_scale)
                        ptr_addr_idx = row_byte_base + col_g0
                        for wg in range_constexpr(e_vec // 4):
                            b = wg * 4
                            packed_w = c0_i32_q
                            packed_w = rocdl.cvt_pk_fp8_f32(
                                T.i32, scaled_vals[b], scaled_vals[b + 1], packed_w, 0
                            )
                            packed_w = rocdl.cvt_pk_fp8_f32(
                                T.i32,
                                scaled_vals[b + 2],
                                scaled_vals[b + 3],
                                packed_w,
                                1,
                            )
                            word_ptr = ptr_addr_idx + (wg * 4)
                            packed_raw = (
                                packed_w._value
                                if hasattr(packed_w, "_value")
                                else packed_w
                            )
                            fx.generic_store(
                                _idx_to_fly_ptr(word_ptr, packed_raw, 4),
                                packed_raw,
                                nontemporal=True,
                            )
                        # e8m0 scale byte at [model_dim + col_g0/8].
                        scale_byte_idx = row_byte_base + model_dim + (col_g0 // 8)
                        e8m0_raw = fx.Int8(E).ir_value()
                        fx.generic_store(
                            _idx_to_fly_ptr(scale_byte_idx, e8m0_raw, 1),
                            e8m0_raw,
                            nontemporal=True,
                        )
                    elif const_expr(not bool(accumulate)):
                        col_idx = col_g0
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_v = frag._value if hasattr(frag, "_value") else frag
                        fx.generic_store(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_v, e_vec * out_elem_bytes
                            ),
                            frag_v,
                            nontemporal=True,
                        )
                    elif const_expr(use_buf_atomic):
                        col_i32 = fx.Int32(col_g0)
                        col_byte_off_i32 = col_i32 * out_elem_bytes_i32
                        byte_off_i32 = row_byte_off_i32 + col_byte_off_i32
                        rocdl.raw_ptr_buffer_atomic_fadd(
                            frag,
                            out_rsrc,
                            byte_off_i32,
                            zero_i32,
                            zero_i32,
                        )
                    else:
                        col_idx = col_g0
                        byte_off_col = col_idx * out_elem_bytes
                        ptr_addr_idx = row_byte_base + byte_off_col
                        frag_vec = fx.Vector(frag)
                        fx.atomic_add(
                            _idx_to_fly_ptr(
                                ptr_addr_idx, frag_vec, e_vec * out_elem_bytes
                            ),
                            frag_vec,
                            syncscope="agent",
                        )

                if const_expr(need_fp8_out):
                    # store_pair writes one e8m0 byte per fragment, so a
                    # fragment must be exactly one 8-column MXFP8 group.
                    e_vec = 8
                    cshuffle_nlane = min(32, body_tile_n // 8)
                else:
                    e_vec = 2 if accumulate else min(body_tile_n // 32, 8)
                    cshuffle_nlane = 32
                rocdl.s_setprio(3)
                c_shuffle_epilog(
                    tile_m=tile_m,
                    tile_n=body_tile_n,
                    e_vec=e_vec,
                    cshuffle_nlane=cshuffle_nlane,
                    m_repeat=m_repeat,
                    num_acc_n=body_num_acc_n,
                    tx=tx,
                    lane_div_16=lane_div_16,
                    lane_mod_16=lane_mod_16,
                    bx_m=bx_m,
                    by_n=body_by_n,
                    n_tile_base=n_tile_base,
                    lds_out=lds_out,
                    frag_elem_type=(T.bf16 if out_is_bf16 else T.f16),
                    write_row_to_lds=write_row_to_lds,
                    precompute_row=precompute_row,
                    store_pair=store_pair,
                )
                rocdl.s_setprio(0)

            def emit_moe_gemm2_body():
                if const_expr(heterogeneous_b):

                    def _fmt_then():
                        if const_expr(serial_shared_n):
                            moe_gemm2_then_body(shared_b=True, shared_n_half=0)
                            rocdl.s_waitcnt(0)
                            barrier(vmcnt=0, lgkmcnt=0)
                            moe_gemm2_then_body(shared_b=True, shared_n_half=1)
                        else:
                            moe_gemm2_then_body(shared_b=True)

                    @flyc.jit
                    def _fmt_dispatch():
                        if fx.Boolean(is_shared_expert):
                            _fmt_then()
                        else:
                            moe_gemm2_then_body(shared_b=False)

                    _fmt_dispatch()
                else:
                    moe_gemm2_then_body()

            def _persist_setup(mi_p, prev_expert_i32=None, prev_expert_b_base=None):
                nonlocal bx, bx_m, bx_m_i32, blk_valid, sort_blk
                nonlocal expert_i32, expert_idx, exp_valid, is_shared_expert
                nonlocal expert_b_base, first_tok, first_tid, tile_has_tokens
                nonlocal tokens_i32_guard, m_scale_shift_i32
                if const_expr(persistent):
                    bx = persist_start_tile + mi_p
                else:
                    bx = bx_persist * persist_m + mi_p
                bx_m = bx * tile_m
                bx_m_i32 = fx.Int32(bx_m)
                blk_valid = fx.Uint32(bx_m_i32) < fx.Uint32(num_valid_i32)
                sort_blk = _div_pow2(bx_m, _sort_block_m)
                expert_i32 = buffer_ops.buffer_load(
                    expert_rsrc, sort_blk, vec_width=1, dtype=T.i32
                )
                expert_idx = fx.Index(expert_i32)
                exp_valid = fx.Uint32(expert_i32) < fx.Uint32(experts)
                if const_expr(heterogeneous_b):
                    is_shared_expert = fx.Int32(expert_i32) == fx.Int32(
                        shared_expert_id
                    )
                if const_expr(persistent):
                    expert_b_base = expert_idx * expert_b_stride
                else:
                    delta_expert = fx.Int32(expert_i32) - fx.Int32(prev_expert_i32)
                    delta_expert_idx = fx.Index(delta_expert)
                    delta_b = delta_expert_idx * expert_b_stride
                    expert_b_base = prev_expert_b_base + delta_b
                first_tok = buffer_ops.buffer_load(
                    sorted_rsrc, bx_m, vec_width=1, dtype=T.i32
                )
                first_tid = fx.Int32(first_tok) & 0xFFFFFF
                tokens_i32_guard = fx.Int32(tokens_in)
                tile_has_tokens = fx.Uint32(first_tid) < fx.Uint32(tokens_i32_guard)
                if const_expr(pack_M < scale_pack_m):
                    m_off = _mod_pow2(_div_pow2(bx_m, 16), scale_pack_m)
                    m_scale_shift_i32 = fx.Int32(m_off * 8)
                else:
                    m_scale_shift_i32 = None

            # The persistent variant carries "still active"; the other carries the
            # previous expert and its B base, to rebase by the expert delta.
            if const_expr(persistent):
                loop_end, loop_init = tiles_per_block, [init_active]
            else:
                loop_end, loop_init = c_pm, [init_prev_expert, init_prev_b_base]

            def _persist_iter(mi_p, state):
                _persist_setup(mi_p, *([] if persistent else [state[0], state[1]]))
                if const_expr(persistent):
                    cur_active = fx.Boolean(state[0]) & blk_valid
                    guard = cur_active & (exp_valid & tile_has_tokens)
                else:
                    guard = blk_valid & (exp_valid & tile_has_tokens)

                @flyc.jit
                def _gemm2_valid_dispatch():
                    if guard:
                        emit_moe_gemm2_body()

                _gemm2_valid_dispatch()
                gpu.barrier()
                return [cur_active] if persistent else [expert_i32, expert_b_base]

            @flyc.jit
            def _run_persist():
                for mi_p, state in range(c0_p, loop_end, c1_p, init=loop_init):
                    yield _persist_iter(mi_p, state)

            _run_persist()

    if heterogeneous_b:

        @flyc.kernel(name=module_name)
        def moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            _emit_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )

    else:

        @flyc.kernel(name=module_name)
        def moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
        ):
            _emit_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )

    def _launch_mixed_moe_gemm2(
        arg_out: fx.Pointer,
        arg_x: fx.Pointer,
        arg_w: fx.Pointer,
        arg_scale_x: fx.Pointer,
        arg_scale_w: fx.Pointer,
        arg_shared_w: fx.Pointer,
        arg_shared_scale_w: fx.Pointer,
        arg_sorted_token_ids: fx.Pointer,
        arg_expert_ids: fx.Pointer,
        arg_sorted_weights: fx.Pointer,
        arg_num_valid_ids: fx.Pointer,
        arg_bias: fx.Pointer,
        i32_tokens_in: fx.Int32,
        i32_x_rows: fx.Int32,
        i32_n_in: fx.Int32,
        i32_k_in: fx.Int32,
        i32_size_expert_ids_in: fx.Int32,
        stream: fx.Stream,
    ):
        # LDS bytes are tracked automatically by the fly SharedAllocator; no
        # manual finalize is needed.
        ctx = CompilationContext.get_current()

        n_in = fx.Int64(i32_n_in)
        tile_n_idx = tile_n
        model_dim_pad_idx = model_dim_pad
        gx = (n_in - model_dim_pad_idx + tile_n_idx - 1) // tile_n_idx
        if const_expr(persistent):
            gy = cu_num
        else:
            c_pm_l = persist_m
            gy = (fx.Int64(i32_size_expert_ids_in) + c_pm_l - 1) // c_pm_l

        if const_expr(heterogeneous_b):
            launcher = moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )
        else:
            launcher = moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
            )
        if const_expr(waves_per_eu is not None):
            wpe = int(waves_per_eu)
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = convert_to_mlir_attr(wpe)
        launcher.launch(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    if heterogeneous_b:

        @flyc.jit
        def launch_mixed_moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_shared_w: fx.Pointer,
            arg_shared_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_shared_w,
                arg_shared_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                stream,
            )

    else:

        @flyc.jit
        def launch_mixed_moe_gemm2(
            arg_out: fx.Pointer,
            arg_x: fx.Pointer,
            arg_w: fx.Pointer,
            arg_scale_x: fx.Pointer,
            arg_scale_w: fx.Pointer,
            arg_sorted_token_ids: fx.Pointer,
            arg_expert_ids: fx.Pointer,
            arg_sorted_weights: fx.Pointer,
            arg_num_valid_ids: fx.Pointer,
            arg_bias: fx.Pointer,
            i32_tokens_in: fx.Int32,
            i32_x_rows: fx.Int32,
            i32_n_in: fx.Int32,
            i32_k_in: fx.Int32,
            i32_size_expert_ids_in: fx.Int32,
            stream: fx.Stream,
        ):
            _launch_mixed_moe_gemm2(
                arg_out,
                arg_x,
                arg_w,
                arg_scale_x,
                arg_scale_w,
                arg_w,
                arg_scale_w,
                arg_sorted_token_ids,
                arg_expert_ids,
                arg_sorted_weights,
                arg_num_valid_ids,
                arg_bias,
                i32_tokens_in,
                i32_x_rows,
                i32_n_in,
                i32_k_in,
                i32_size_expert_ids_in,
                stream,
            )

    return launch_mixed_moe_gemm2
