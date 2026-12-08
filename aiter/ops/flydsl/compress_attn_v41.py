# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1 (CSA2) compressor boundary + ring update on gfx1250 (FlyDSL).

Drop-in for ATOM's Triton ``fused_compress_attn`` (``v4_kernels/fused_compress.py``)
and ``update_compressor_states`` (``v4_kernels/state_writes.py``) as V4.1's
``compress_batch`` calls them: no overlap, ratio 1 or 2, a bf16 paged cache
(``quant_mode="none"``), the pre-RoPE latent echo and, optionally, the ring
update in the same launch. The kernel is in
``kernels/fused_compress_attn_v41_gfx1250.py``.

``compress_attn_v41_enabled()`` is the switch a caller consults: True on
gfx1250 when ``AITER_FLYDSL_COMPRESS_ATTN_V41=1`` (off by default).
``compress_attn_v41_supported(...)`` says whether a call's configuration is one
the kernel handles; anything else stays on the Triton path.
"""

import os

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.fused_compress_attn_v41_gfx1250 import build_compress_attn_v41_gfx1250
from .kernels.tensor_shim import _run_compiled

ENV_SWITCH = "AITER_FLYDSL_COMPRESS_ATTN_V41"


def compress_attn_v41_enabled() -> bool:
    """The FlyDSL path is opted into and the device is gfx1250."""
    return os.environ.get(ENV_SWITCH, "0") == "1" and get_gfx_runtime() in (
        "gfx1250",
        "gfx1250-strict",
    )


def compress_attn_v41_supported(
    *,
    ratio: int,
    overlap: bool,
    head_dim: int,
    rope_head_dim: int,
    quant_mode: str | None = "none",
    kv_in_dtype: torch.dtype = torch.float32,
) -> bool:
    """Whether a ``fused_compress_attn`` call is one this kernel implements."""
    return (
        not overlap
        and ratio in (1, 2)
        and head_dim % 128 == 0
        and 0 < rope_head_dim <= head_dim
        and rope_head_dim % 4 == 0
        and quant_mode in (None, "none")
        and (
            kv_in_dtype == torch.float32
            or (kv_in_dtype == torch.bfloat16 and ratio == 1)
        )
    )


def _geometry(tasks: int, in_bf16: bool, head_dim: int) -> tuple[int, int]:
    """(rows, parts): tasks a block and waves a task, measured on MI455X.

    Four waves a row (four channels a lane) at decode; two rows a block once
    the grid fills the GPU; the bf16 ratio-1 prefill streams half the bytes a
    row and does best with eight channels a lane. ``parts`` must divide
    ``head_dim / 128``."""
    rows, parts = 1, 4
    if tasks >= 1024:
        rows, parts = 2, (2 if in_bf16 and tasks >= 4096 else 4)
    while (head_dim // 128) % parts:
        parts //= 2
    return rows, parts


def _check_row(name, t, width):
    if t.dim() != 2 or t.shape[1] != width or t.stride(1) != 1:
        raise ValueError(
            f"{name} must be [*, {width}] with unit inner stride, got {tuple(t.shape)}"
        )


def _launch(
    *,
    kv_in,
    score_in,
    kv_state,
    score_state,
    plan,
    write_plan,
    state_slot_mapping,
    ape,
    ratio,
    head_dim,
    rope_head_dim=64,
    rms_weight=None,
    rms_eps=0.0,
    cos_cache=None,
    sin_cache=None,
    latent_out=None,
    kv_cache=None,
    block_tables=None,
    k_per_block=None,
    geometry=None,
):
    D = head_dim
    _check_row("kv_in", kv_in, D)
    _check_row("score_in", score_in, D)
    if score_in.dtype != kv_in.dtype:
        raise TypeError("kv_in and score_in must share a dtype")
    in_bf16 = kv_in.dtype == torch.bfloat16
    if kv_in.dtype not in (torch.float32, torch.bfloat16) or (in_bf16 and ratio != 1):
        raise TypeError(
            f"kv_in {kv_in.dtype} at ratio {ratio}: fp32, or bf16 at ratio 1"
        )
    state_size = kv_state.shape[1]
    for name, st in (("kv_state", kv_state), ("score_state", score_state)):
        if st.dim() != 3 or st.shape[1:] != kv_state.shape[1:] or st.shape[2] != D:
            raise ValueError(
                f"{name} must be [slots, ring, {D}], got {tuple(st.shape)}"
            )
        if st.dtype != torch.float32 or st.stride(2) != 1:
            raise ValueError(f"{name} must be fp32 with unit inner stride")
    if state_size < ratio:
        raise ValueError(
            f"the ring ({state_size}) is narrower than the window ({ratio})"
        )
    if ape.shape != (ratio, D) or ape.dtype != torch.float32 or not ape.is_contiguous():
        raise ValueError(f"ape must be contiguous fp32 [{ratio}, {D}]")
    if (
        state_slot_mapping.dim() != 1
        or state_slot_mapping.dtype != torch.int32
        or not state_slot_mapping.is_contiguous()
    ):
        raise ValueError("state_slot_mapping must be contiguous 1D int32")
    for name, p in (("plan", plan), ("write_plan", write_plan)):
        if p is not None and (
            p.dim() != 2
            or p.shape[1] != 4
            or p.dtype != torch.int32
            or not p.is_contiguous()
        ):
            raise ValueError(f"{name} must be contiguous int32 [*, 4]")
    ccap = 0 if plan is None else plan.shape[0]
    wcap = 0 if write_plan is None else write_plan.shape[0]
    if ccap + wcap == 0 or kv_in.shape[0] == 0 or state_slot_mapping.numel() == 0:
        return  # no row of this forward: every plan row is a sentinel

    dummy = state_slot_mapping
    if ccap:
        if rms_weight.shape != (D,) or rms_weight.dtype not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError(f"rms_weight must be fp32 / bf16 [{D}]")
        if not rms_weight.is_contiguous():
            raise ValueError("rms_weight must be contiguous")
        half = rope_head_dim // 2
        cos_2d = cos_cache.view(-1, cos_cache.shape[-1])
        sin_2d = sin_cache.view(-1, sin_cache.shape[-1])
        if cos_2d.shape[-1] != half or sin_2d.shape != cos_2d.shape:
            raise ValueError(f"cos / sin must end in rope_head_dim / 2 = {half}")
        if (
            cos_2d.dtype not in (torch.bfloat16, torch.float32)
            or sin_2d.dtype != cos_2d.dtype
        ):
            raise ValueError("cos / sin must be bf16 or fp32, alike")
        if (
            cos_2d.stride(1) != 1
            or sin_2d.stride(1) != 1
            or sin_2d.stride(0) != cos_2d.stride(0)
        ):
            raise ValueError("cos / sin rows must be unit-stride and alike")
        if latent_out is not None and (
            latent_out.dtype != torch.bfloat16
            or latent_out.dim() != 2
            or latent_out.shape[0] < ccap
            or latent_out.shape[1] != D
            or latent_out.stride(1) != 1
        ):
            raise ValueError(
                f"latent_out must be bf16 [>= {ccap}, {D}], unit inner stride"
            )
        if (block_tables is None) != (kv_cache is None):
            raise ValueError("kv_cache and block_tables come together, or neither")
        has_bt = block_tables is not None
        if has_bt:
            if k_per_block is not None and k_per_block != kv_cache.shape[1]:
                raise ValueError(
                    f"k_per_block {k_per_block} != kv_cache.shape[1] {kv_cache.shape[1]}"
                )
            if (
                kv_cache.dtype != torch.bfloat16
                or kv_cache.dim() != 3
                or kv_cache.shape[2] != D
            ):
                raise ValueError(f"kv_cache must be bf16 [pages, k_per_block, {D}]")
            if kv_cache.stride(2) != 1:
                raise ValueError("kv_cache must have unit inner stride")
            if block_tables.dim() != 2 or block_tables.dtype != torch.int32:
                raise ValueError("block_tables must be 2D int32")
            if block_tables.stride(1) != 1:
                raise ValueError("block_tables must have unit inner stride")
    else:
        rms_weight, cos_2d, sin_2d, latent_out, has_bt = (
            dummy,
            dummy,
            dummy,
            None,
            False,
        )

    score_is_kv = score_in.data_ptr() == kv_in.data_ptr() and score_in.stride(
        0
    ) == kv_in.stride(0)
    tasks = ccap + wcap
    rows, parts = geometry if geometry is not None else _geometry(tasks, in_bf16, D)
    launcher = build_compress_attn_v41_gfx1250(
        head_dim=D,
        rope_head_dim=rope_head_dim,
        ratio=ratio,
        state_size=state_size,
        in_bf16=in_bf16,
        score_is_kv=score_is_kv,
        rms_weight_bf16=rms_weight.dtype == torch.bfloat16,
        cos_bf16=cos_2d.dtype == torch.bfloat16,
        has_block_table=has_bt,
        latent=latent_out is not None,
        rows=rows,
        parts=parts,
    )
    strides = (
        kv_in.stride(0),
        score_in.stride(0),
        kv_state.stride(0),
        kv_state.stride(1),
        score_state.stride(0),
        score_state.stride(1),
        latent_out.stride(0) if latent_out is not None else 0,
        kv_cache.stride(0) if has_bt else 0,
        kv_cache.stride(1) if has_bt else 0,
        block_tables.stride(0) if has_bt else 0,
    )
    if max(strides) >= 1 << 31:
        # the kernel takes element strides as int32 (offsets are 64-bit)
        raise ValueError(f"an element stride does not fit int32: {strides}")
    _run_compiled(
        launcher,
        kv_in.data_ptr(),
        kv_in.stride(0),
        score_in.data_ptr(),
        score_in.stride(0),
        plan.data_ptr() if ccap else dummy.data_ptr(),
        ccap,
        write_plan.data_ptr() if wcap else dummy.data_ptr(),
        wcap,
        state_slot_mapping.data_ptr(),
        kv_state.data_ptr(),
        kv_state.stride(0),
        kv_state.stride(1),
        score_state.data_ptr(),
        score_state.stride(0),
        score_state.stride(1),
        ape.data_ptr(),
        rms_weight.data_ptr(),
        cos_2d.data_ptr(),
        sin_2d.data_ptr(),
        cos_2d.stride(0) if ccap else 0,
        latent_out.data_ptr() if latent_out is not None else dummy.data_ptr(),
        latent_out.stride(0) if latent_out is not None else 0,
        kv_cache.data_ptr() if has_bt else dummy.data_ptr(),
        kv_cache.stride(0) if has_bt else 0,
        kv_cache.stride(1) if has_bt else 0,
        block_tables.data_ptr() if has_bt else dummy.data_ptr(),
        block_tables.stride(0) if has_bt else 0,
        kv_cache.shape[1] if has_bt else 1,
        float(rms_eps),
        (tasks + rows - 1) // rows,
        fx.Stream(torch.cuda.current_stream()),
    )


def flydsl_compress_attn_v41(
    *,
    kv_in: torch.Tensor,  # [T, D] fp32 (ratio 1: bf16 too), row-strided
    score_in: torch.Tensor,  # like kv_in; ratio 1 passes kv_in itself
    kv_state: torch.Tensor,  # [slots, ring, D] fp32, strided slots
    score_state: torch.Tensor,  # like kv_state; holds the gate plus ape
    plan_gpu: torch.Tensor,  # [P, 4] int32 (ragged, batch, position, window_len)
    state_slot_mapping: torch.Tensor,  # [bs] int32
    ape: torch.Tensor,  # [ratio, D] fp32
    rms_weight: torch.Tensor,  # [D] fp32 / bf16
    rms_eps: float,
    cos_cache: torch.Tensor,  # [max_pos, ..., rope_head_dim / 2] bf16 / fp32
    sin_cache: torch.Tensor,
    kv_cache: torch.Tensor | None,  # bf16 [pages, k_per_block, D]; None: no scatter
    block_tables: torch.Tensor | None,  # [bs, max_blocks] int32
    ratio: int,
    head_dim: int,
    rope_head_dim: int,
    k_per_block: int | None = None,  # if given, must be kv_cache.shape[1]
    latent_out: (
        torch.Tensor | None
    ) = None,  # bf16 [>= P, D]: pre-RoPE latent a plan row
    write_plan: (
        torch.Tensor | None
    ) = None,  # [W, 4] int32: the ring update, same launch
    geometry: tuple[int, int] | None = None,  # (rows, parts) override, for tuning
) -> None:
    """ATOM ``fused_compress_attn(overlap=False, quant_mode="none", ...)`` for V4.1.

    One program (wave) a plan row: the softmax pool of its ``ratio`` sources,
    RMSNorm, the latent echo into ``latent_out[row]``, RoPE of the last
    ``rope_head_dim`` channels at ``(position // ratio) * ratio`` and the bf16
    row into ``kv_cache`` at compressed row ``position // ratio``. With
    ``write_plan`` the launch also runs ``update_compressor_states``' rows; the
    caller then vouches that no ring slot written is one a boundary reads.
    Sentinel rows (position < 0) write nothing.
    """
    _launch(
        kv_in=kv_in,
        score_in=score_in,
        kv_state=kv_state,
        score_state=score_state,
        plan=plan_gpu,
        write_plan=write_plan,
        state_slot_mapping=state_slot_mapping,
        ape=ape,
        ratio=ratio,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
        rms_weight=rms_weight,
        rms_eps=rms_eps,
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        latent_out=latent_out,
        kv_cache=kv_cache,
        block_tables=block_tables,
        k_per_block=k_per_block,
        geometry=geometry,
    )


def flydsl_update_compressor_states_v41(
    kv: torch.Tensor,
    score: torch.Tensor,
    ape: torch.Tensor,
    kv_state: torch.Tensor,
    score_state: torch.Tensor,
    *,
    write_plan: torch.Tensor,
    state_slot_mapping: torch.Tensor,
    ratio: int,
    geometry: tuple[int, int] | None = None,
) -> None:
    """ATOM ``update_compressor_states(overlap=False, ...)`` for V4.1: each live
    write-plan row ``[ragged, batch, position, -]`` stores ``kv[ragged]`` (fp32)
    and ``score[ragged] + ape[position % ratio]`` into ring slot
    ``position % ring`` of ``state_slot_mapping[batch]``."""
    _launch(
        kv_in=kv,
        score_in=score,
        kv_state=kv_state,
        score_state=score_state,
        plan=None,
        write_plan=write_plan,
        state_slot_mapping=state_slot_mapping,
        ape=ape,
        ratio=ratio,
        head_dim=kv.shape[1],
        geometry=geometry,
    )
