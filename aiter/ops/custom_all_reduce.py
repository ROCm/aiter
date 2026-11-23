# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch

from ..jit.core import compile_ops

MD_NAME = "module_custom_all_reduce"
GFX1250_MD_NAME = "module_custom_all_reduce_gfx1250"
FUSED_AR_MHC_MD_NAME = "module_fused_ar_mhc"


@compile_ops("module_custom_all_reduce", develop=True)
def init_custom_ar(
    meta_ptr: int,
    rank_data_ptr: int,
    rank_data_sz: int,
    ipc_handle_ptrs: list[int],
    offsets: list[int],
    rank: int,
    fully_connected: bool,
) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    use_new: bool,
    open_fp8_quant: bool,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce_add(
    _fa: int,
    inp: torch.Tensor,
    addend: torch.Tensor,
    out: torch.Tensor,
    use_new: bool,
    open_fp8_quant: bool,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce_residual(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    residual: torch.Tensor,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_reduce_one_shot(
    _fa: int,
    inp: torch.Tensor,
    registered_input: bool,
) -> bool: ...


@compile_ops("module_custom_all_reduce", develop=True)
def reduce_scatter(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    split_dim: int,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_gather_reg(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    dim: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_gather_lastdim_add(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    add_b: torch.Tensor,
    add_c: torch.Tensor | None = None,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_gather_unreg(
    _fa: int,
    inp: torch.Tensor,
    reg_buffer: int,
    out: torch.Tensor,
    reg_bytes: int,
    dim: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def all_gatherv(
    _fa: int,
    inps: list[torch.Tensor],
    outs: list[torch.Tensor],
    sizes: list[int],
    reg_buffer: int,
    reg_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
    num_norm_rows: int = -1,
    skip_residual: bool = False,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_pad(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_quant(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
    bf16_out_ptr: int = 0,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_quant_per_group(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    group_size: int,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    bf16_out_ptr: int = 0,
    transpose_scale: bool = False,
    gemma_norm: bool = False,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_allreduce_rmsnorm_mxfp4_quant(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    bf16_out_ptr: int = 0,
    gemma_norm: bool = False,
    hadamard_rotate: bool = False,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_qknorm_allreduce(
    _fa: int,
    qkv_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def fused_qknorm_allreduce_rope(
    _fa: int,
    qkv_in: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def dispose(_fa: int) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def meta_size() -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def lamportBufferSize(world_size: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def initLamport(
    _fa: int,
    self_ptr: int,
    ipc_handle_ptrs: list[int],
    offsets: list[int],
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def lamportKernel(_fa: int, numel: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def lamportAllReduce(
    _fa: int, inp: torch.Tensor, out: torch.Tensor, kernel: int
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def lamportAllReduceAdd(
    _fa: int, inp: torch.Tensor, other: torch.Tensor, out: torch.Tensor, kernel: int
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def register_input_buffer(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def register_output_buffer(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def get_graph_buffer_count(_fa: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def get_graph_buffer_ipc_meta(_fa: int, handle_out: int, offset_out: int) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def register_graph_buffers(
    _fa: int, handle_ptrs: list[int], offset_ptrs: list[int]
) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def allocate_meta_buffer(size: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def allocate_data_buffer(size: int) -> int: ...


@compile_ops("module_custom_all_reduce", develop=True)
def free_meta_buffer(ptr: int) -> None: ...


@compile_ops("module_custom_all_reduce", develop=True)
def get_meta_buffer_ipc_handle(inp_ptr: int, out_handle_ptr: int) -> None: ...


# ---- gfx1250 (MI450) dedicated module ----


@compile_ops(GFX1250_MD_NAME, fc_name="init_custom_ar", develop=True)
def init_custom_ar_gfx1250(
    meta_ptr: int,
    rank_data_ptr: int,
    rank_data_sz: int,
    all_meta_ptrs: list[int],
    rank: int,
    fully_connected: bool,
) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_reduce", develop=True)
def all_reduce_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    use_new: bool,
    open_fp8_quant: bool,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="reduce_scatter", develop=True)
def reduce_scatter_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    split_dim: int,
    reg_ptr: int,
    reg_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="all_gather", develop=True)
def all_gather_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    dim: int,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="fused_allreduce_rmsnorm", develop=True)
def fused_allreduce_rmsnorm_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="fused_allreduce_rmsnorm_quant", develop=True)
def fused_allreduce_rmsnorm_quant_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    reg_ptr: int,
    reg_bytes: int,
    use_1stage: bool,
    gemma_norm: bool = False,
    bf16_out_ptr: int = 0,
) -> None: ...


# Lamport one-shot fused allreduce + residual + RMSNorm. Every rank allocates a
# buffer of lamport_ar_rms_buffer_size_gfx1250 bytes, maps all of them, calls
# init_lamport_ar_rms_gfx1250 once and then barriers across ranks before the
# first call. max_bytes is the largest input a call takes.


@compile_ops(GFX1250_MD_NAME, fc_name="lamport_ar_rms_buffer_size", develop=True)
def lamport_ar_rms_buffer_size_gfx1250(world_size: int, max_bytes: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="init_lamport_ar_rms", develop=True)
def init_lamport_ar_rms_gfx1250(
    _fa: int, all_ptrs: list[int], max_bytes: int
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="fused_allreduce_rmsnorm_lamport", develop=True)
def fused_allreduce_rmsnorm_lamport_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    gemma_norm: bool = False,
) -> None: ...


# The same with the per-token FP8 quant of fused_allreduce_rmsnorm_quant_gfx1250:
# out FP8, one fp32 scale a row, and the bf16/fp16 output at bf16_out_ptr unless 0.
# An E8M0 scale_out (rows x hidden / 32) asks for MXFP8 instead (bf16_out_ptr 0).
@compile_ops(
    GFX1250_MD_NAME, fc_name="fused_allreduce_rmsnorm_quant_lamport", develop=True
)
def fused_allreduce_rmsnorm_quant_lamport_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    res_inp: torch.Tensor,
    res_out: torch.Tensor,
    out: torch.Tensor,
    scale_out: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    gemma_norm: bool = False,
    bf16_out_ptr: int = 0,
) -> None: ...


# Lamport one-shot all-reduce of inp + other, on the same inbox as the fused
# AR + RMSNorm above (init_lamport_ar_rms_gfx1250).
@compile_ops(GFX1250_MD_NAME, fc_name="allreduce_add_lamport", develop=True)
def allreduce_add_lamport_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    other: torch.Tensor,
    out: torch.Tensor,
) -> None: ...


# Lamport all-reduce of inp, on the same inbox as the fused AR + RMSNorm above:
# one-shot (fp16/bf16), or with two_shot a reduce-scatter and an all-gather
# (fp16/bf16/fp32), one lane a pack, or with split in wave groups a step.
@compile_ops(GFX1250_MD_NAME, fc_name="allreduce_lamport", develop=True)
def allreduce_lamport_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    two_shot: bool,
    split: bool = False,
) -> None: ...


# Lamport one-shot all-gather, on the same inbox as the fused AR + RMSNorm
# above. An input the kernel cannot read in place (unaligned, or overlapping out)
# is copied into the registered buffer at reg_inp_ptr first. Bit for bit, except
# that a 0xffff half-word of an fp16/bf16 input comes out 0x7fff (both NaN).
@compile_ops(GFX1250_MD_NAME, fc_name="all_gather_lamport", develop=True)
def all_gather_lamport_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    dim: int,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="p2p_bw_test", develop=True)
def p2p_bw_test_gfx1250(
    _fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    unroll: int,
    threads: int,
    blocks: int,
    reg_inp_ptr: int,
    reg_inp_bytes: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="dispose", develop=True)
def dispose_gfx1250(_fa: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="meta_size", develop=True)
def meta_size_gfx1250(world_size: int = 8) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="ll_ar_max_bytes", develop=True)
def ll_ar_max_bytes_gfx1250(world_size: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="dcp_merge_max_rows", develop=True)
def dcp_merge_max_rows_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="dcp_merge", develop=True)
def dcp_merge_gfx1250(
    _fa: int,
    o: torch.Tensor,
    lse: torch.Tensor,
    owned_ptr: int,
    out: torch.Tensor,
    out_lse_ptr: int,
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_input_buffer", develop=True)
def register_input_buffer_gfx1250(
    _fa: int, self_ptr: int, all_ptrs: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_output_buffer", develop=True)
def register_output_buffer_gfx1250(
    _fa: int, self_ptr: int, all_ptrs: list[int]
) -> None: ...


# ---- gfx1250 IPC transport (ROCm >= 7.15) ----
# Same signatures as the old-arch IPC ops (handles + offsets), so the Python
# IPC init/register path is shared; only the C++ symbol (gfx1250 kernel) differs.


@compile_ops(GFX1250_MD_NAME, fc_name="init_custom_ar_ipc", develop=True)
def init_custom_ar_gfx1250_ipc(
    meta_ptr: int,
    rank_data_ptr: int,
    rank_data_sz: int,
    ipc_handle_ptrs: list[int],
    offsets: list[int],
    rank: int,
    fully_connected: bool,
) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_input_buffer_ipc", develop=True)
def register_input_buffer_gfx1250_ipc(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_output_buffer_ipc", develop=True)
def register_output_buffer_gfx1250_ipc(
    _fa: int, self_ptr: int, ipc_handle_ptrs: list[int], offsets: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="get_graph_buffer_count", develop=True)
def get_graph_buffer_count_gfx1250(_fa: int) -> int: ...


@compile_ops(GFX1250_MD_NAME, fc_name="get_graph_buffer_ptrs", develop=True)
def get_graph_buffer_ptrs_gfx1250(_fa: int, ptrs_out: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_graph_buffers", develop=True)
def register_graph_buffers_gfx1250(_fa: int, ptrs_per_rank: list[int]) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="get_graph_buffer_ipc_meta", develop=True)
def get_graph_buffer_ipc_meta_gfx1250(
    _fa: int, handle_out: int, offset_out: int
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="register_graph_buffers_ipc", develop=True)
def register_graph_buffers_gfx1250_ipc(
    _fa: int, handle_ptrs: list[int], offset_ptrs: list[int]
) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="start_sync_latency", develop=True)
def start_sync_latency_gfx1250(_fa: int, blocks: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="end_sync_latency", develop=True)
def end_sync_latency_gfx1250(_fa: int, blocks: int) -> None: ...


@compile_ops(GFX1250_MD_NAME, fc_name="two_sync_latency", develop=True)
def two_sync_latency_gfx1250(_fa: int, blocks: int) -> None: ...


@compile_ops(FUSED_AR_MHC_MD_NAME, develop=True)
def fused_allreduce_mhc_post_only(
    _fa: int,
    inp: torch.Tensor,
    next_residual: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> None: ...


@compile_ops(FUSED_AR_MHC_MD_NAME, develop=True)
def fused_allreduce_mhc_post_one_stage(
    _fa: int,
    inp: torch.Tensor,
    next_residual: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> None: ...


@compile_ops(FUSED_AR_MHC_MD_NAME, develop=True)
def fused_allreduce_mhc_post_split(
    _fa: int,
    inp: torch.Tensor,
    next_residual: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> None: ...


def _launch_fused_allreduce_mhc_post(
    _fa: int,
    inp: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    next_residual: torch.Tensor | None = None,
    split_path: bool = False,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> torch.Tensor:
    if post_layer_mix.ndim == 3:
        post_layer_mix = post_layer_mix.squeeze(-1)
    if next_residual is None:
        next_residual = torch.empty_like(residual_in)
    launch_fn = (
        fused_allreduce_mhc_post_split if split_path else fused_allreduce_mhc_post_only
    )
    launch_fn(
        _fa,
        inp,
        next_residual,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        use_new,
        open_fp8_quant,
        reg_ptr,
        reg_bytes,
    )
    return next_residual


def launch_fused_allreduce_mhc_post_only(
    _fa: int,
    inp: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> torch.Tensor:
    """Launch fused custom AllReduce + MHC post (no pre / RMSNorm)."""
    return _launch_fused_allreduce_mhc_post(
        _fa,
        inp,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        split_path=False,
        use_new=use_new,
        open_fp8_quant=open_fp8_quant,
        reg_ptr=reg_ptr,
        reg_bytes=reg_bytes,
    )


def launch_fused_allreduce_mhc_post_split(
    _fa: int,
    inp: torch.Tensor,
    residual_in: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    *,
    next_residual: torch.Tensor | None = None,
    use_new: bool = True,
    open_fp8_quant: bool = False,
    reg_ptr: int = 0,
    reg_bytes: int = 0,
) -> torch.Tensor:
    """Launch 2-stage split AR + MHC post (large-M optimized path)."""
    return _launch_fused_allreduce_mhc_post(
        _fa,
        inp,
        residual_in,
        post_layer_mix,
        comb_res_mix,
        next_residual=next_residual,
        split_path=True,
        use_new=use_new,
        open_fp8_quant=open_fp8_quant,
        reg_ptr=reg_ptr,
        reg_bytes=reg_bytes,
    )


# ---- gfx1250 pushed two-shot all-reduce + residual add + RMSNorm (prefill sizes) ----
# Every rank allocates ar2s_rms_buffer_size_gfx1250 data bytes and
# ar2s_rms_flags_size_gfx1250 flag bytes (cached, IPC), maps every rank's
# buffers, calls init_ar2s_rms_gfx1250 once and barriers before the first call.
AR2S_MD_NAME = "module_ar_2shot_rms_gfx1250"


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms_buffer_size", develop=True)
def ar2s_rms_buffer_size_gfx1250(world_size: int, max_bytes: int) -> int: ...


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms_flags_size", develop=True)
def ar2s_rms_flags_size_gfx1250() -> int: ...


@compile_ops(AR2S_MD_NAME, fc_name="init_ar2s_rms", develop=True)
def init_ar2s_rms_gfx1250(
    rank: int, data_ptrs: list[int], flag_ptrs: list[int], max_bytes: int, grid: int
) -> int: ...


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms_max_rows", develop=True)
def ar2s_rms_max_rows_gfx1250(ctx: int, hidden: int) -> int: ...


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms_set_kernel", develop=True)
def ar2s_rms_set_kernel_gfx1250(
    ctx: int, kernel: int, ts: int = 0, step: int = -1, stagger: int = -1, pf: int = -1
) -> None: ...


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms_errors", develop=True)
def ar2s_rms_errors_gfx1250(ctx: int) -> int: ...


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms", develop=True)
def ar2s_rms_gfx1250(
    ctx: int,
    inp: int,
    res_inp: int,
    w: int,
    out: int,
    res_out: int,
    rows: int,
    hidden: int,
    eps: float,
    gemma_norm: bool,
) -> None: ...


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms_moe", develop=True)
def ar2s_rms_moe_gfx1250(
    ctx: int,
    inp: int,
    res_inp: int,
    w: int,
    out_own: int,
    res_out: int,
    q8: int,
    s8: int,
    q4: int,
    s4: int,
    rows: int,
    hidden: int,
    eps: float,
    gemma_norm: bool,
    grid: int = 0,
) -> None: ...


@compile_ops(AR2S_MD_NAME, fc_name="ar2s_rms_ex", develop=True)
def ar2s_rms_ex_gfx1250(
    ctx: int,
    inp: int,
    res_inp: int,
    w: int,
    out: int,
    res_out: int,
    out_q: int,
    out_s: int,
    rows: int,
    hidden: int,
    eps: float,
    gemma_norm: bool,
    fp8_out: bool,
    sp_residual: bool,
    aux_residual: bool,
    grid: int = 0,
) -> None: ...


# ---- gfx1250 TP4 one-shot all-reduce + residual add + RMSNorm (+ MXFP8), decode sizes ----
# Every rank allocates k5_ar_buffer_size_gfx1250 inbox bytes (cached, IPC), maps every rank's
# inbox, calls init_k5_ar_gfx1250 once (it arms its own inbox) and barriers before the first call.
K5_AR_MD_NAME = "module_ar_k5_gfx1250"


@compile_ops(K5_AR_MD_NAME, fc_name="k5_ar_buffer_size", develop=True)
def k5_ar_buffer_size_gfx1250(world_size: int, max_rows: int, hidden: int) -> int: ...


@compile_ops(K5_AR_MD_NAME, fc_name="init_k5_ar", develop=True)
def init_k5_ar_gfx1250(rank: int, inbox_ptrs: list[int], max_rows: int, hidden: int) -> int: ...


@compile_ops(K5_AR_MD_NAME, fc_name="k5_ar_rms", develop=True)
def k5_ar_rms_gfx1250(
    ctx: int,
    inp: int,
    res_inp: int,
    w: int,
    out: int,
    res_out: int,
    scale: int,
    rows: int,
    hidden: int,
    eps: float,
    gemma_norm: bool,
    lamport_order: bool,
    fp8_out: bool,
    maxit: int,
) -> None: ...


@compile_ops(K5_AR_MD_NAME, fc_name="k5_ar_rms_tail", develop=True)
def k5_ar_rms_tail_gfx1250(
    ctx: int,
    res_inp: int,
    w: int,
    out: int,
    res_out: int,
    scale: int,
    rows: int,
    hidden: int,
    eps: float,
    gemma_norm: bool,
    lamport_order: bool,
    fp8_out: bool,
    maxit: int,
    tail_rows: int,
    tail_w: int,
    tail_g: int,
    tail_add: int,
    tail_scale: float,
) -> None: ...


@compile_ops(K5_AR_MD_NAME, fc_name="k5_ar_errors", develop=True)
def k5_ar_errors_gfx1250(ctx: int) -> int: ...
