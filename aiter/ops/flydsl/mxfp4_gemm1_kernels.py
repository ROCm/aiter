# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import functools

import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_num_xcds
from aiter.ops.flydsl import moe_kernels as _moe_kernels
from aiter.ops.flydsl.mxfp4_kname import MXFP4_G1_VARIANTS


@aot_factory("mxfp4_moe_gemm1")
@functools.cache
def _get_compiled_mxfp4_gemm1_port(
    BM,
    use_nt,
    inline_quant,
    prefetch_hidden,
    D_HIDDEN,
    D_INTER,
    NE,
    BN,
    BK,
    interleave=False,
    xcd_swizzle=0,
    a_dtype="fp4",
    out_dtype="fp4",
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=7.0,
    enable_bias=False,
    native_scale_layout=False,
    num_waves=4,
    k_wave=1,
    bf16_act_quant=False,
    num_xcds=8,
    unsorted_topk=0,
    iod_rotation=-1,
    iod_skip_n=0,
    iod_panel_k=0,
    iod_scale=False,
    iod_strip=0,
):
    from .kernels.mxfp4_gemm1 import compile_gemm1_a4w4_port

    return compile_gemm1_a4w4_port(
        BM,
        use_nt,
        inline_quant,
        prefetch_hidden=prefetch_hidden,
        D_HIDDEN=D_HIDDEN,
        D_INTER=D_INTER,
        NE=NE,
        BN=BN,
        BK=BK,
        interleave=interleave,
        xcd_swizzle=xcd_swizzle,
        a_dtype=a_dtype,
        out_dtype=out_dtype,
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        swiglu_limit=swiglu_limit,
        enable_bias=enable_bias,
        native_scale_layout=native_scale_layout,
        num_waves=num_waves,
        k_wave=k_wave,
        bf16_act_quant=bf16_act_quant,
        num_xcds=num_xcds,
        unsorted_topk=unsorted_topk,
        iod_rotation=iod_rotation,
        iod_skip_n=iod_skip_n,
        iod_panel_k=iod_panel_k,
        iod_scale=iod_scale,
        iod_strip=iod_strip,
    )


def _assert_supported(
    *,
    D_HIDDEN,
    D_INTER,
    BM,
    use_nt,
    inline_quant,
    prefetch_hidden=False,
    BN=256,
    BK=256,
    a_dtype="fp4",
    out_dtype="fp4",
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=7.0,
    num_waves=4,
    native_scale_layout=False,
    k_wave=1,
):
    if a_dtype not in MXFP4_G1_VARIANTS:
        raise NotImplementedError(
            f"flydsl mxfp4 gemm1 requires a_dtype in {tuple(MXFP4_G1_VARIANTS)}, "
            f"got {a_dtype!r}"
        )
    if out_dtype not in ("fp4", "fp8"):
        raise NotImplementedError(
            f"flydsl mxfp4 gemm1 requires out_dtype in ('fp4', 'fp8'), got {out_dtype!r}"
        )
    if act not in ("silu", "swiglu", "situv2"):
        raise NotImplementedError(
            "flydsl mxfp4 gemm1 requires act in "
            f"('silu', 'swiglu', 'situv2'), got {act!r}"
        )
    if act == "situv2":
        if situ_beta <= 0.0:
            raise NotImplementedError(
                f"flydsl mxfp4 gemm1 requires situ_beta > 0, got {situ_beta!r}"
            )
        if situ_linear_beta <= 0.0:
            raise NotImplementedError(
                "flydsl mxfp4 gemm1 requires situ_linear_beta > 0, "
                f"got {situ_linear_beta!r}"
            )
    if act == "swiglu" and swiglu_limit <= 0.0:
        raise NotImplementedError(
            f"flydsl mxfp4 gemm1 requires swiglu_limit > 0, got {swiglu_limit!r}"
        )
    if prefetch_hidden and not inline_quant:
        raise NotImplementedError(
            "flydsl mxfp4 GEMM1 hidden prefetch requires inline quantization"
        )
    if BK != 256:
        raise NotImplementedError(f"flydsl mxfp4 GEMM1 requires BK==256, got BK={BK}")
    if D_HIDDEN % BK != 0:
        raise NotImplementedError(
            f"flydsl mxfp4 gemm1 requires D_HIDDEN (K) % {BK} == 0, got H={D_HIDDEN}"
        )
    if D_HIDDEN // BK > 32:
        # issue_b_scale_load picks between exactly two scale bases, the second
        # offset by 16 K tiles, so the computed address only equals
        # base + K_C * stride while K_C < 32. From K_C = 32 it aliases back onto
        # tile K_C - 16 -- inside the buffer, so it is silently wrong rather than
        # a fault. Reject until the base formula is generalized.
        raise NotImplementedError(
            "flydsl mxfp4 gemm1 B-scale addressing covers at most 32 K tiles, "
            f"got D_HIDDEN/BK={D_HIDDEN // BK} (H={D_HIDDEN}, BK={BK})"
        )
    if (2 * D_INTER) % BN != 0:
        raise NotImplementedError(
            f"flydsl mxfp4 gemm1 requires 2*D_INTER (N_OUT) % {BN} == 0, "
            f"got D_INTER={D_INTER}"
        )
    if BN not in (64, 128, 256):
        raise NotImplementedError(
            f"flydsl mxfp4 gemm1 requires BN in (64, 128, 256), got {BN}"
        )
    if BN == 64 and not (
        (BM == 32 and a_dtype == "fp4" and out_dtype == "fp4" and not inline_quant)
        or (BM == 16 and inline_quant)
    ):
        raise NotImplementedError(
            "flydsl mxfp4 GEMM1 BN64 requires BM32 A4W4 non-inline or BM16 inline"
        )
    if num_waves not in (2, 4):
        raise NotImplementedError(
            f"flydsl mxfp4 GEMM1 requires num_waves in (2, 4), got {num_waves}"
        )
    if num_waves == 2 and BN != 64:
        raise NotImplementedError(
            "flydsl mxfp4 GEMM1 two-wave specialization requires effective BN64"
        )
    if native_scale_layout and BM != 16:
        raise NotImplementedError(
            "flydsl mxfp4 GEMM1 native scale layout requires BM16 output"
        )
    if k_wave not in (1, 2, 4):
        raise NotImplementedError(
            f"flydsl mxfp4 GEMM1 requires k_wave in (1, 2, 4), got {k_wave}"
        )
    if k_wave > 1:
        if BM == 32 and not inline_quant:
            max_waves = 8
        elif BM == 16 and inline_quant:
            max_waves = 16
        else:
            raise NotImplementedError(
                "k_wave > 1 requires BM32 without inline quantization or BM16 inline"
            )
        if num_waves * k_wave > max_waves:
            raise NotImplementedError(
                f"k_wave creates too many waves: {num_waves} * {k_wave} > {max_waves}"
            )
        k_tiles = D_HIDDEN // BK
        if k_tiles % k_wave != 0:
            raise NotImplementedError(
                f"D_HIDDEN/BK={k_tiles} must be divisible by k_wave={k_wave}"
            )
    if D_HIDDEN // BK // k_wave < 2:
        raise NotImplementedError(
            "flydsl mxfp4 GEMM1 requires at least 2 K tiles per wave, "
            f"got D_HIDDEN/BK/k_wave={D_HIDDEN // BK // k_wave}"
        )
    # FP8 BM16 inline quant may also load B cached (no NT); kept out of
    # MXFP4_G1_VARIANTS so the tuner's search space is unchanged.
    variant = (BM, use_nt, inline_quant)
    inline_cached = a_dtype == "fp8" and variant == (16, False, True)
    if variant not in MXFP4_G1_VARIANTS[a_dtype] and not inline_cached:
        raise NotImplementedError(
            f"flydsl mxfp4 gemm1 unsupported variant "
            f"(a_dtype={a_dtype}, BM={BM}, use_nt={use_nt}, "
            f"inline_quant={inline_quant})"
        )
    if inline_quant and not use_nt and out_dtype != "fp8":
        raise NotImplementedError(
            "flydsl mxfp4 GEMM1 cached inline quantization requires FP8 output"
        )


def flydsl_mxfp4_gemm1(
    *,
    a_quant,
    a_scale_sorted_shuffled,
    w1_u8,
    w1_scale_u8,
    sorted_expert_ids,
    cumsum_tensor,
    m_indices,
    inter_sorted_quant,
    inter_sorted_shuffled_scale,
    hidden_states,
    n_tokens,
    BM,
    use_nt,
    inline_quant,
    prefetch_hidden=False,
    NE,
    D_HIDDEN,
    D_INTER,
    topk,
    hidden_row_stride_bytes=None,
    BN=256,
    BK=256,
    interleave=False,
    xcd_swizzle=0,
    native_scale_layout=False,
    a_dtype="fp4",
    out_dtype="fp4",
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=7.0,
    bias=None,
    num_xcds=None,
    stream=None,
    num_waves=4,
    k_wave=1,
    bf16_act_quant=False,
    topk_weights=None,
    sorted_token_ids=None,
    sorted_weights=None,
    moe_buf=None,
):
    """Launch GEMM1; v2 output keeps payload rows in expert-sorted order.

    With ``topk_weights`` the routes are not sorted: ``sorted_expert_ids`` is
    topk_ids, and GEMM1 writes ``sorted_token_ids``, ``sorted_weights`` and
    ``cumsum_tensor`` (one BM block per route) and zeroes ``moe_buf``.
    """
    unsorted = topk_weights is not None
    _assert_supported(
        D_HIDDEN=D_HIDDEN,
        D_INTER=D_INTER,
        BM=BM,
        use_nt=use_nt,
        inline_quant=inline_quant,
        prefetch_hidden=prefetch_hidden,
        BN=BN,
        BK=BK,
        a_dtype=a_dtype,
        out_dtype=out_dtype,
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        swiglu_limit=swiglu_limit,
        num_waves=num_waves,
        native_scale_layout=native_scale_layout,
        k_wave=k_wave,
    )
    from .kernels.mxfp4_gemm1 import gemm1_grid
    from .moe_iod import PlacedMoEWeight

    iod_rotation = -1
    iod_map = None
    iod_skip_n = 0
    if isinstance(w1_u8, PlacedMoEWeight):
        # The sort and V2 output layouts depend on BM, not BN. Keep the
        # physical N tiling even when the tuned plain row uses BN256.
        BN = w1_u8.tile_n
        if (
            not interleave
            or BN != 128
            or D_HIDDEN % 512
            or num_waves != 4
            or num_xcds not in (None, 8)
            or k_wave != 1
            or w1_u8.shape != (NE, 2 * D_INTER, D_HIDDEN // 2)
        ):
            raise ValueError(
                "IOD MXMOE requires interleaved BN128 A8W4 with four N waves"
            )
        iod_rotation = w1_u8.rotation
        iod_options = w1_u8.stage1_options(w1_scale_u8)
        # Skip whole gate/up tiles only when the caller explicitly declared
        # padding. V2 GEMM2 consumes the full K, so initialize both tails.
        if w1_u8.intermediate_pad and not unsorted and out_dtype == "fp8":
            iod_skip_n = 2 * w1_u8.intermediate_pad // BN
            inter_sorted_quant.view(torch.uint8)[
                :, D_INTER - w1_u8.intermediate_pad :
            ].zero_()
            inter_sorted_shuffled_scale.view(torch.uint8).zero_()
        w1_u8, iod_map = w1_u8.unpack_args(
            1, "interleave", a_dtype, "fp4", bias, a_quant.device, D_HIDDEN, BN
        )
        xcd_swizzle = 0

    if hidden_row_stride_bytes is None:
        hidden_row_stride_bytes = hidden_states.stride(0) * hidden_states.element_size()

    if num_xcds is None:
        num_xcds = get_num_xcds(device_index=a_quant.device.index)
    launch = _get_compiled_mxfp4_gemm1_port(
        BM,
        use_nt,
        inline_quant,
        prefetch_hidden,
        D_HIDDEN,
        D_INTER,
        NE,
        BN,
        BK,
        interleave,
        xcd_swizzle,
        a_dtype,
        out_dtype,
        act,
        situ_beta,
        situ_linear_beta,
        swiglu_limit,
        bias is not None,
        native_scale_layout,
        num_waves,
        k_wave,
        bf16_act_quant,
        num_xcds,
        topk if unsorted else 0,
        **(
            {"iod_rotation": iod_rotation, "iod_skip_n": iod_skip_n, **iod_options}
            if iod_map is not None
            else {}
        ),
    )
    grid = gemm1_grid(n_tokens, BM, NE=NE, TOPK=topk, INTER=D_INTER, BN=BN)
    _moe_kernels._run_compiled(
        launch,
        (
            a_quant.data_ptr(),
            a_scale_sorted_shuffled.data_ptr(),
            w1_u8.data_ptr(),
            w1_scale_u8.data_ptr(),
            sorted_expert_ids.data_ptr(),
            cumsum_tensor.data_ptr(),
            m_indices.data_ptr(),
            n_tokens,
            grid,
            inter_sorted_quant.data_ptr(),
            inter_sorted_shuffled_scale.data_ptr(),
            hidden_states.data_ptr(),
            int(hidden_row_stride_bytes),
            (
                iod_map.data_ptr()
                if iod_map is not None
                else (0 if bias is None else bias.data_ptr())
            ),
            *(
                t.data_ptr() if unsorted else 0
                for t in (topk_weights, sorted_token_ids, sorted_weights, moe_buf)
            ),
            torch.cuda.current_stream() if stream is None else stream,
        ),
    )
