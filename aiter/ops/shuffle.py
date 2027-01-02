# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
import torch.nn.functional as F

from aiter.jit.utils.build_targets import is_gfx1250_family
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.moe_nvfp4_common import scale_gs


def _moe_tile_shuffle(
    src: torch.Tensor, tile_minor: int, tile_major: int
) -> torch.Tensor:
    """Row-major ``[M, N]`` -> tiled layout: the buffer is split into ``[M/tile_minor, N/tile_major]``
    tiles laid out tile-row-major, and within each tile the ``tile_minor`` (M/row)
    index is outer and the ``tile_major`` (N/col) index is inner.

    This is the single permutation shared by the gfx1250 mxfp8fp4 A / B / scale
    preshuffles; only the tile sizes differ.
    """
    M, N = src.shape
    assert M % tile_minor == 0, f"rows={M} must be divisible by {tile_minor}"
    assert N % tile_major == 0, f"cols={N} must be divisible by {tile_major}"
    out = src.view(M // tile_minor, tile_minor, N // tile_major, tile_major)
    out = out.permute(0, 2, 1, 3).contiguous()
    return out.view(M, N)


def shuffle_mxfp8fp4_a(src: torch.Tensor) -> torch.Tensor:
    """gfx1250 mxfp8fp4 GEMM activation (A) preshuffle (a_preshuffle=1).

    A is mxfp8 (e4m3, 1 byte/elem), row-major ``[M, K]``.
    """
    x_type = src.dtype
    s = src.view(torch.uint8)
    out = _moe_tile_shuffle(s, tile_minor=2, tile_major=128)
    return out.view(x_type)


def shuffle_mxfp8fp4_b(src: torch.Tensor) -> torch.Tensor:
    """gfx1250 mxfp8fp4 GEMM weight (B) preshuffle (always applied).

    Plain 16x16 tile transpose on the packed byte buffer.
    """
    x_type = src.dtype
    if hasattr(torch, "float4_e2m1fn_x2") and x_type == torch.float4_e2m1fn_x2:
        s = src.view(torch.uint8)
    else:
        s = src.view(torch.uint8)
    out = _moe_tile_shuffle(s, tile_minor=16, tile_major=16)
    return out.view(x_type)


def shuffle_mxfp8fp4_scale(src: torch.Tensor) -> torch.Tensor:
    """gfx1250 mxfp8fp4 GEMM e8m0 block-scale preshuffle.

    Scale buffer is row-major ``[rows, K/32]`` (e8m0, one byte per 32-K block).
    """
    x_type = src.dtype
    s = src.view(torch.uint8)

    pad = (-s.shape[0]) % 32
    if pad:
        s = F.pad(s, (0, 0, 0, pad), value=0x7F)
    out = _moe_tile_shuffle(s, tile_minor=32, tile_major=4)
    return out.view(x_type)


def shuffle_mxfp8_bpreshuffle_scale(w_scale: torch.Tensor) -> torch.Tensor:
    """1x32 e8m0 weight scale ``[N, K/32]`` as this arch's mxfp8 bpreshuffle GEMM reads it.

    The w_scale of ``gemm_a8w8_mxfp8_bpreshuffle`` (and of group32
    ``gemm_a8w8_blockscale(isBpreshuffled=True)``): 32x4 shuffled on the gfx1250
    family (``shuffle_mxfp8fp4_scale`` bytes, same shape and dtype). On every
    other arch (e.g. gfx950) it is row-major and the input is returned unchanged.
    The arch is the running GPU's (``get_gfx_runtime()``), as in the GEMM dispatch.
    """
    if not is_gfx1250_family(get_gfx_runtime()):
        return w_scale
    if w_scale.dim() != 2 or w_scale.shape[0] % 32 or w_scale.shape[1] % 4:
        raise ValueError(
            "gfx1250 1x32 w_scale must be [N, K/32] with N % 32 == 0 and "
            f"K % 128 == 0, got {tuple(w_scale.shape)}"
        )
    return shuffle_mxfp8fp4_scale(w_scale.contiguous())


def shuffle_blockscale_to_mxfp8_scale(scale: torch.Tensor, n: int) -> torch.Tensor:
    """128x128 e8m0 block scale [ceil(n/128), K/128] -> shuffled 1x32 [pad32(n), K/32].

    Lossless (each 1x32 block repeats its 128x128 block's exponent): the n32k4
    B-scale of the 1x32 MXFP8 GEMM, built once at weight load.
    """
    s = scale.view(torch.uint8).repeat_interleave(128, dim=0)[:n]
    return shuffle_mxfp8fp4_scale(s.repeat_interleave(4, dim=1).contiguous()).view(
        scale.dtype
    )


def shuffle_weight_gfx1250(w: torch.Tensor) -> torch.Tensor:
    """
    Preshuffle weights for gfx1250 WMMA.

    For 2D input (N, K): view as (N//16, 16, K//32, 2, 16) ->
        permute(0, 2, 3, 1, 4) -> reshape (N//16, K*16).
    For 3D input (E, N, K) or (E, K, N): transpose to (E, N, K) first,
        then apply the same pattern per-expert.

    The result is reshaped to (N//16, K*16) for TDM-optimal loading.
    """
    x_type = w.dtype
    if hasattr(torch, "float4_e2m1fn_x2") and x_type == torch.float4_e2m1fn_x2:
        w = w.view(torch.uint8)

    if w.ndim == 2:
        N, K = w.shape
        assert N % 16 == 0, f"N={N} must be divisible by 16"
        assert K % 32 == 0, f"K={K} must be divisible by 32"
        w = w.view(N // 16, 16, K // 32, 2, 16)
        w = w.permute(0, 2, 3, 1, 4).contiguous()
        w = w.view(N // 16, K * 16)
    elif w.ndim == 3:
        E, K, N = w.shape
        assert K % 32 == 0, f"K={K} must be divisible by 32"
        assert N % 16 == 0, f"N={N} must be divisible by 16"
        w = w.transpose(-1, -2)  # (E, N, K)
        w = w.view(E, N // 16, 16, K // 32, 2, 16)
        w = w.permute(0, 1, 3, 4, 2, 5).contiguous()
        w = w.view(E, N // 16, K * 16)
        w = w.transpose(-1, -2)  # (E, K*16, N//16)
    else:
        raise ValueError(f"Expected 2D or 3D tensor, got {w.ndim}D")

    w = w.view(x_type)
    return w


def interleave_gate_up_rows(w: torch.Tensor) -> torch.Tensor:
    """``(E, 2*I, ...)`` GGUU ``[g..,u..]`` -> GUGU ``[g0,u0,g1,u1,...]`` (rows)."""
    inter = w.shape[1] // 2
    return torch.stack([w[:, :inter], w[:, inter:]], dim=2).flatten(1, 2).contiguous()


def _materialize(view: torch.Tensor, alloc=None) -> torch.Tensor:
    """``view.contiguous()``, into ``alloc(shape, dtype, device)`` storage when
    given (one copy either way)."""
    if alloc is None:
        return view.contiguous()
    out = alloc(view.shape, view.dtype, view.device)
    out.copy_(view)
    return out


def moe_shuffle_weight(
    src: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
    layout=(16, 16),
    alloc=None,
) -> torch.Tensor:
    """Arch-aware MoE stage weight (B) shuffle.

    GGUU (``is_guinterleave=False``) keeps the ``[gate.., up..]`` row order;
    GUGU (``is_guinterleave=True``) interleaves gate/up rows
    ``[g0, u0, g1, u1, ...]`` first. gfx1250 does the gate/up interleave
    at the row level then the WMMA 16x16 tile shuffle; other archs (e.g. MI355)
    use ``shuffle_weight``'s lane-level interleave. Mirror of ``moe_shuffle_scale``.
    ``is_guinterleave`` is ignored unless ``gate_up=True`` (stage2 has no gate/up).
    ``alloc`` (gfx1250) allocates the shuffled output, as in ``shuffle_weight``.
    """
    # Match IOD placement and grouped GEMM, not the first GPU_ARCHS target.
    if is_gfx1250_family(get_gfx_runtime()):
        if is_guinterleave and gate_up:
            src = interleave_gate_up_rows(src)
        return shuffle_weight(src, layout=layout, alloc=alloc)
    return shuffle_weight(
        src, layout=layout, is_guinterleave=is_guinterleave, gate_up=gate_up
    )


def shuffle_weight(
    x: torch.Tensor,
    layout=(16, 16),
    use_int4=False,
    is_guinterleave=False,
    gate_up: bool = False,
    pad_k_to: int = 0,
    allow_unaligned_k: bool = False,
    alloc=None,
) -> torch.Tensor:
    """``alloc(shape, dtype, device)``, when given, allocates the 16x16-tile
    shuffled output (not the ``is_guinterleave`` one)."""
    # With allow_unaligned_k, the CK 2-stage FP8 MoE kernels can use a weight whose K is
    # not a multiple of BK. Other kernels may not support these layouts, so by default
    # the weight's K must still be a multiple of BK.
    x_type = x.dtype
    is_packed_fp4 = (
        hasattr(torch, "float4_e2m1fn_x2") and x_type == torch.float4_e2m1fn_x2
    )
    if is_packed_fp4:
        x = x.view(torch.uint8)

    original_k = x.shape[-1]
    if pad_k_to:
        if pad_k_to < 0:
            raise ValueError(f"pad_k_to must be non-negative, got {pad_k_to}")
        if use_int4:
            raise NotImplementedError("pad_k_to is not supported with use_int4=True")
        if is_guinterleave:
            raise NotImplementedError(
                "pad_k_to is not supported with is_guinterleave=True"
            )
        padded_k = ((original_k + pad_k_to - 1) // pad_k_to) * pad_k_to
        if padded_k != original_k:
            x = F.pad(x.contiguous(), (0, padded_k - original_k), value=0)

    if is_guinterleave:
        if alloc is not None:
            raise NotImplementedError("alloc is not supported with is_guinterleave")
        experts_cnt, N, K_pk = x.shape
        if gate_up:
            N = N // 2
        NLane, KPack = layout
        KLane = 64 // NLane
        N0 = N // NLane
        K0 = K_pk // (KLane * KPack)
        if gate_up:
            x_ = x.view(experts_cnt, 2, N0, NLane, K0, KLane, KPack)
            x_ = x_.permute(0, 2, 1, 4, 5, 3, 6).contiguous()
        else:
            x_ = x.view(experts_cnt, N0, NLane, K0, KLane, KPack)
            x_ = x_.permute(0, 1, 3, 4, 2, 5).contiguous()
        x_ = x_.view(*x.shape).contiguous().view(x_type)
        x_.is_shuffled = True
        x_.aiter_shuffle_layout = tuple(layout)
        x_.aiter_shuffle_is_guinterleave = True
        x_.gate_up_interleave = gate_up
        return x_

    IN, IK = layout
    # A packed FP4 byte already contains two logical K values. Its 16x16
    # preshuffle tile is therefore IK bytes wide, not IK*2 bytes. Grouping two
    # adjacent tiles was layout-equivalent for widths divisible by 32 bytes, but
    # unnecessarily rejected valid 16-byte-aligned widths such as K=160
    # (80 packed bytes), used by the FLAT 16x160 MoE kernel.
    BK = IK if is_packed_fp4 else IK * 2
    K = 16 // x.element_size() if not use_int4 else 32
    BN = IN
    if allow_unaligned_k and x.shape[-1] % BK != 0 and x.shape[-1] % K == 0:
        # BK does not change the layout, so a K that is a multiple of the K vector can use
        # one vector as BK.
        BK = K
    elif (
        allow_unaligned_k
        and x.shape[-1] % K != 0
        and x.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
        and x.shape[-1] % (K // 2) == 0
    ):
        # An FP8 K that is a multiple of half a K vector is laid out in half-width vectors.
        # Only the KVec8 FP8 MoE kernels read this layout.
        K //= 2
        BK = K
    assert x.shape[-2] % BN == 0, f"{x.shape[-2]} % {BN} == {x.shape[-2] % BN }"
    assert x.shape[-1] % BK == 0, f"{x.shape[-1]} % {BK} == {x.shape[-1] % BK }"

    x_ = x
    x_ = x_.view(-1, x.shape[-2] // BN, BN, x.shape[-1] // BK, BK // K, K)
    x_ = x_.permute(0, 1, 3, 4, 2, 5)
    x_ = _materialize(x_, alloc)
    x_ = x_.view(*x.shape)
    x_ = x_.view(x_type)
    x_.is_shuffled = True
    x_.aiter_shuffle_layout = tuple(layout)
    x_.aiter_shuffle_is_guinterleave = False
    if pad_k_to:
        x_.aiter_original_k = original_k
        x_.aiter_padded_k = x.shape[-1]
    return x_


def shuffle_weight_a16w4(src: torch.Tensor, NLane: int, gate_up: bool) -> torch.Tensor:
    """Backward-compatible wrapper around `shuffle_weight(..., is_guinterleave=True)`."""
    return shuffle_weight(
        src, layout=(NLane, 16), is_guinterleave=True, gate_up=gate_up
    )


def shuffle_weight_NK(
    x: torch.Tensor, inst_N: int, inst_K: int, use_int4=False
) -> torch.Tensor:
    kPerLane = inst_K // (64 // inst_N)
    if use_int4:
        kPerLane *= 2
    assert (
        x.shape[-2] % inst_N == 0
    ), f"{x.shape[-2]} % {inst_N} == {x.shape[-2] % inst_N }"
    assert (
        x.shape[-1] % inst_K == 0
    ), f"{x.shape[-1]} % {inst_K} == {x.shape[-1] % inst_K }"

    x_ = x
    x_ = x_.view(
        -1, x.shape[-2] // inst_N, inst_N, x.shape[-1] // inst_K, 64 // inst_N, kPerLane
    )
    x_ = x_.permute(0, 1, 3, 4, 2, 5).contiguous()
    return x_.view(*x.shape)


def shuffle_scale_n32k4(
    src: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
    alloc=None,
) -> torch.Tensor:
    """Shuffle a raw per-expert e8m0 weight (B) scale into the n32k4 layout.

    Input: ``(E, N, K//32)`` (3D) or ``(E*N, K//32)`` (2D, needs ``experts_cnt``).
    Output: ``(E, N//32, ceil(K/128)*128)`` uint8 (a K % 128 == 64 tail pads
    its last k128 with e8m0 1.0).

    Within a 32-row super-row the column is ``remain_k*128 + row32*4 + r`` so each
    lane reads its full WMMA scaleB operand (4 e8m0 of one WMMA-K=128 step) with
    one contiguous ds_load_b32.  Consumed by the gfx1250 grouped MoE GEMM
    (see flydsl/batched_gemm_mxfp4.py).

    ``is_guinterleave`` selects the stage1 gate/up packing (``N == 2*inter_dim``):

    * ``False`` (GGUU / ``GateMode.SEPARATED``): rows are ``[g0..g_{I-1},
      u0..u_{I-1}]``; the n32k4 super-rows are taken as-is.
    * ``True`` (GUGU / ``GateMode.INTERLEAVE``): the raw GGUU rows are first
      interleaved to ``[g0,u0,g1,u1,...]`` (matching the INTERLEAVE stage1
      weight layout produced for the fused gemm1) and then folded into n32k4.

    Only the fused stage1 gate_up scale interleaves: gated on ``gate_up=True``.
    ``alloc(shape, dtype, device)``, when given, allocates the output.
    """
    s = src.view(torch.uint8).contiguous()
    if s.ndim == 2:
        if experts_cnt is None:
            raise ValueError("experts_cnt is required for a 2D n32k4 scale")
        s = s.view(experts_cnt, -1, s.shape[-1])
    elif s.ndim != 3:
        raise ValueError(f"n32k4 scale must be 2D or 3D, got {s.ndim}D")
    E, N, k_scale = s.shape
    if is_guinterleave and gate_up:
        # GUGU: interleave gate/up rows [g..,u..] -> [g0,u0,g1,u1,...] so the
        # n32k4 super-rows line up with the INTERLEAVE stage1 weight layout.
        if N % 2 != 0:
            raise ValueError(
                f"GUGU n32k4 scale needs N=2*inter_dim (even rows), got N={N}"
            )
        # (E, [g..,u..], k) -> (E, 2, N/2, k) -> (E, N/2, 2, k) -> (E, N, k)
        s = s.view(E, 2, N // 2, k_scale).permute(0, 2, 1, 3).reshape(E, N, k_scale)
    if N % 32 != 0:
        raise ValueError(f"B-scale rows must be divisible by 32, got {N}")
    if k_scale % 2 != 0:
        raise ValueError(f"B-scale K//32 must be even (K%64==0), got {k_scale}")
    if k_scale % 4 != 0:
        # K % 128 == 64: the weights keep their half-k128 tail unpadded, and only
        # the scales round up to a whole k128 with a finite e8m0 (1.0) that the
        # GEMM multiplies against zero-filled operand bytes.
        s = F.pad(s, (0, 4 - k_scale % 4), value=0x7F)
        k_scale = s.shape[-1]
    g = s.view(E, N // 32, 32, k_scale // 4, 4).permute(0, 1, 3, 2, 4)
    return _materialize(g, alloc).view(E, N // 32, k_scale * 32)


def shuffle_scale_f4(
    src: torch.Tensor,
    intype: int = 7,
) -> torch.Tensor:
    """gfx1250 F4GEMM scale preshuffle.

    Tiles the [M, N] scale buffer with (majorInN=True):
      NVFP4 (intype=8): tileSizeMajor=8, tileSizeMinor=32
      MXFP4 (intype=7): tileSizeMajor=4, tileSizeMinor=32
    Each destination tile is ordered [tileM, tileN, m, k] (m, the M/row dir,
    outer; k, the N/col dir, inner).
    """
    tile_major = 8 if intype == 8 else 4
    tile_minor = 32
    x_type = src.dtype
    s = src.view(torch.uint8)

    row_pad = (-s.shape[0]) % tile_minor
    col_pad = (-s.shape[1]) % tile_major

    if col_pad:
        s = F.pad(s, (0, col_pad, 0, 0), value=0)
    if row_pad:
        s = F.pad(s, (0, 0, 0, row_pad), value=0x7F)
    out = _moe_tile_shuffle(s, tile_minor=tile_minor, tile_major=tile_major)
    return out.view(x_type)


def shuffle_weight_f4(src: torch.Tensor) -> torch.Tensor:
    """gfx1250 F4GEMM weight (A/B) preshuffle.

    Input is packed fp4 ``[rows, K/2]`` (uint8, two nibbles per byte). Applies a
    plain 16x16 tile transpose on the packed byte buffer (tileSizeMajor=16 over
    the K dir, tileSizeMinor=16 over the row dir). Same layout for MXFP4/NVFP4.
    """
    x_type = src.dtype
    if hasattr(torch, "float4_e2m1fn_x2") and x_type == torch.float4_e2m1fn_x2:
        src = src.view(torch.uint8)
    rows, kp = src.shape  # kp = K/2 packed bytes
    assert rows % 16 == 0, f"rows={rows} must be divisible by 16"
    assert kp % 16 == 0, f"packed K dim={kp} must be divisible by 16"
    # src[tileM*16 + m, tileK*16 + k] -> [tileM, m, tileK, k]
    out = src.view(rows // 16, 16, kp // 16, 16)
    # -> [tileM, tileK, m, k] (tilePtr[m*16 + k]) per moe_shuffle_one
    out = out.permute(0, 2, 1, 3).contiguous()
    return out.view(rows, kp).view(x_type)


def shuffle_scale(
    src: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
) -> torch.Tensor:
    if src is None:
        return src
    if src.dtype == torch.float32:
        return src
    assert src.ndim == 2, "scale must be a 2D tensor"

    if not is_guinterleave:
        m, n = src.shape
        scale_padded = torch.empty(
            (m + 255) // 256 * 256,
            (n + 7) // 8 * 8,
            dtype=src.dtype,
            device=src.device,
        )
        # Initialise the pad. torch.empty leaves it undefined, and kernels that
        # read whole 8-group tiles then consume garbage (E8M0 0xFF is NaN), so
        # the result depends on stale device memory. 0x7F is E8M0 1.0, matching
        # the is_guinterleave branch below.
        if scale_padded.element_size() == 1:
            scale_padded.view(torch.uint8).fill_(0x7F)
        else:
            scale_padded.fill_(1.0)
        scale_padded[:m, :n] = src
        scale = scale_padded
        sm, sn = scale.shape
        scale = scale.view(sm // 32, 2, 16, sn // 8, 2, 4)
        scale = scale.permute(0, 3, 5, 2, 4, 1).contiguous()
        return scale.view(sm, sn)

    if experts_cnt is None:
        raise ValueError("experts_cnt is required when is_guinterleave=True")

    n_experts, k_ = src.shape
    if k_ % 8 != 0:
        k_padded = (k_ + 7) // 8 * 8
        scale_padded = torch.empty(
            n_experts, k_padded, dtype=src.dtype, device=src.device
        )
        if scale_padded.element_size() == 1:
            scale_padded.view(torch.uint8).fill_(0x7F)
        else:
            scale_padded.fill_(1)
        scale_padded[:, :k_] = src
        src = scale_padded
        k_ = k_padded
    n_ = n_experts // experts_cnt
    # MXFP4 constants.  The scale layout packs two 4-scale dwords per tile-K
    # group, so shapes with K//32 not divisible by 8 are padded above.
    K_Pack = 2
    N_Pack = 2
    N_Lane = 16
    K_Lane = 64 // N_Lane  # 4

    # Basic dimensions
    K1 = k_ // K_Pack // K_Lane
    N1 = n_ // N_Lane // N_Pack  # n_ // 32
    real_k = 32 * k_ * K_Pack * K_Lane  # 1x32 quant
    assert real_k >= 256, f"K {real_k} must be larger than Tile_K(256)"
    # print("src shape", src.shape)
    # Reshape based on moe_kind
    if gate_up:
        # Reshape to: [E, N_Pack, N1, N_Lane, K1, K_Pack, K_Lane]
        shfl_scale = src.view(experts_cnt, N_Pack, N1, N_Lane, K1, K_Pack, K_Lane)
        # Permute to: [E, N1, K1, K_Lane, N_Lane, K_Pack, N_Pack]
        shfl_scale = shfl_scale.permute(0, 2, 4, 6, 3, 5, 1).contiguous()
    else:
        # Reshape to: [E, K1, K_Pack, K_Lane, N1, N_Pack, N_Lane]
        shfl_scale = src.view(experts_cnt, N1, N_Pack, N_Lane, K1, K_Pack, K_Lane)
        # Permute to: [E, N1, K1, K_Lane, N_Lane, K_Pack, N_Pack]
        shfl_scale = shfl_scale.permute(0, 1, 4, 6, 3, 5, 2).contiguous()
    # print("shf_scale shape:", shfl_scale.shape)
    out = shfl_scale.view(*src.shape).contiguous()
    # Same tag as shuffle_weight, so a consumer can check the gate/up order of the scale.
    out.gate_up_interleave = gate_up
    return out


def moe_shuffle_scale(
    src: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
    alloc=None,
) -> torch.Tensor:
    """Arch-aware MoE weight (B) scale shuffle; ``alloc`` (gfx1250) allocates
    the shuffled output, as in ``shuffle_scale_n32k4``."""

    if is_gfx1250_family(get_gfx_runtime()):
        # n32k4 grouped-MoE B-scale. GGUU (is_guinterleave=False) folds rows
        # as-is; GUGU (is_guinterleave=True) interleaves gate/up rows first.
        return shuffle_scale_n32k4(
            src,
            experts_cnt,
            is_guinterleave=is_guinterleave,
            gate_up=gate_up,
            alloc=alloc,
        )
    return shuffle_scale(
        src, experts_cnt=experts_cnt, is_guinterleave=is_guinterleave, gate_up=gate_up
    )


def moe_shuffle_weight_iod(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    experts_cnt: int | None = None,
    gate_up: bool = False,
):
    """Re-lay a shuffled MoE weight and its scale IOD-placed, in place
    (``AITER_MOE_LOC`` set on gfx1250).

    Call once per layer and stage at weight-load time, after
    ``moe_shuffle_weight`` / ``moe_shuffle_scale`` with the same ``gate_up``
    (the stage1 gate/up weight, or the stage2 down weight) and outside CUDA
    graph capture. It probes the IOD home of their pages and re-lays the
    weight and its scale in their own storage, no memory added, so that each
    workgroup of that GEMM reads its own IOD's memory. From then on only the
    gfx1250 MegaMoE GEMMs that read the placed layout (``mega_iod_locality.lookup``)
    may read them. Returns whether they were placed: False, leaving them
    untouched, also when a storage is not 64 KiB aligned; a no-op returning
    False unless ``AITER_MOE_LOC`` is set on gfx1250.
    """
    from aiter.ops.flydsl import mega_iod_locality

    if not mega_iod_locality.mode():
        return False
    place = mega_iod_locality.place_w13 if gate_up else mega_iod_locality.place_w2
    return place(weight, weight_scale, experts_cnt)


def moe_shuffle_weight_scale(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    experts_cnt: int | None = None,
    is_guinterleave: bool = False,
    gate_up: bool = False,
    allow_relayout: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``moe_shuffle_weight`` and ``moe_shuffle_scale`` of one MoE stage's raw
    weight and scale (same arguments): returns both, shuffled.

    On gfx1250 it packs the pair (the GUGU stage1 weight, or the stage2 down
    weight) IOD-placed instead (``aiter.ops.flydsl.iod_locality.place``), so
    that each workgroup of that GEMM reads its own IOD's memory; from then on
    only the gfx1250 grouped MoE GEMMs read them in place. A pair it cannot
    place gets the shuffled layout. ``allow_relayout=False`` always does, for a
    caller that also reads the weights another way (other kernels' views). Expert
    migration reads and writes placed experts in the shuffled layout with
    ``iod_locality.read_experts`` / ``write_experts``. Call at weight-load
    time, outside CUDA graph capture.
    """
    if allow_relayout and (is_guinterleave or not gate_up):
        from aiter.ops.flydsl import iod_locality

        if iod_locality.is_packed_weight(weight, experts_cnt) and iod_locality.mode():
            placed = iod_locality.place(
                weight, weight_scale, experts_cnt, interleave=gate_up
            )
            if placed is not None:
                return placed
    weight = moe_shuffle_weight(
        weight, experts_cnt, is_guinterleave=is_guinterleave, gate_up=gate_up
    )
    weight_scale = moe_shuffle_scale(
        weight_scale, experts_cnt, is_guinterleave=is_guinterleave, gate_up=gate_up
    )
    return weight, weight_scale


def shuffle_scale_a16w4(
    src: torch.Tensor, experts_cnt: int, gate_up: bool
) -> torch.Tensor:
    """Backward-compatible wrapper around `shuffle_scale(..., is_guinterleave=True)`."""
    return shuffle_scale(
        src, experts_cnt=experts_cnt, is_guinterleave=True, gate_up=gate_up
    )


def shuffle_scale_nvfp4_moe(src: torch.Tensor) -> torch.Tensor:
    """gfx950 NVFP4 MoE (aiter.ops.moe_nvfp4) E4M3 block-scale preshuffle.

    [E, N, K/16] -> [E][N/16][K/128/GS][64][GS/2][4] bytes, GS =
    scale_gs(K / 128): per 16-row N tile and K-tile pair the 64 lanes x
    4 bytes of one scale load, GS/2 pairs per group. An odd K-tile count gets zero
    scales for the missing K-tile.
    """
    x_type = src.dtype
    s = src.view(torch.uint8)
    if s.shape[2] % 16:
        s = F.pad(s, (0, 16 - s.shape[2] % 16))
    E, N, KS = s.shape
    s = s.view(E, N // 16, 16, KS // 16, 2, 4, 2).permute(0, 1, 3, 5, 2, 4, 6)
    gps = scale_gs(KS // 8) // 2
    s = s.reshape(E, N // 16, -1, gps, 64, 4).permute(0, 1, 2, 4, 3, 5)
    return s.contiguous().view(x_type)


def pack_int8_to_packed_int4(x_shuf_i8: torch.Tensor) -> torch.Tensor:
    """Pack a preshuffled int8 tensor (values in [-8, 7]) into packed int4 bytes.

    Each contiguous 8-value block [v0..v7] -> 4 bytes:
      b0=(v4<<4)|v0, b1=(v5<<4)|v1, b2=(v6<<4)|v2, b3=(v7<<4)|v3.

    This matches the 7-op in-kernel unpack sequence used by FlyDSL int4_bf16.
    """
    flat = x_shuf_i8.contiguous().view(-1).to(torch.int16)
    assert flat.numel() % 8 == 0
    u = (flat & 0xF).to(torch.uint8).view(-1, 8)
    out = torch.empty((u.shape[0], 4), device=u.device, dtype=torch.uint8)
    out[:, 0] = u[:, 0] | (u[:, 4] << 4)
    out[:, 1] = u[:, 1] | (u[:, 5] << 4)
    out[:, 2] = u[:, 2] | (u[:, 6] << 4)
    out[:, 3] = u[:, 3] | (u[:, 7] << 4)
    return out.view(-1).to(torch.int8)


def shuffle_scale_for_int4(scale: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Prepare groupwise scale tensor for W4A16 int4 kernel.

    Input: scale tensor of shape ``[E, num_groups, N]``.

    For **f32** scales the kernel uses ``(E, G, N)`` layout directly.

    For **bf16** scales the kernel uses ``(E, G//2, N, 2)`` layout -- two
    adjacent groups for the same N position are packed into one dword.

    Only group_size=32 is supported due to int4 preshuffle layout constraints.
    """
    if group_size != 32:
        raise ValueError(
            f"shuffle_scale_for_int4 only supports group_size=32, got {group_size}. "
            f"This is due to int4 preshuffle layout constraints."
        )

    if scale.dtype == torch.bfloat16:
        E, G, N = scale.shape
        return scale.view(E, G // 2, 2, N).permute(0, 1, 3, 2).contiguous()

    return scale.contiguous()


def shuffle_weight_a16wi4_gfx11(
    w_qt: torch.Tensor, w_scale: torch.Tensor, gate_up: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack symmetric int4 MoE weights for ``fused_moe`` on gfx11.

    ``fused_moe`` runs ``dtypes.i4x2`` weights with ``QuantType.per_1x32`` or
    ``per_1x128`` on gfx11 on the RDNA FlyDSL MoE
    (``aiter.ops.flydsl.moe_w4a16_rdna``), which reads this layout instead of
    the CDNA a16wi4 preshuffle.

    Args:
        w_qt: ``[E, N, K]`` int4 values in -8..7, one per int8 element (or
            that int8 tensor viewed as ``dtypes.i4x2``), as
            ``per_1x32_i4_quant`` returns them.
        w_scale: ``[E, K // group, N]`` float scales, group 32 or 128 to match
            the quant type. ``16 * scale`` is stored as float16.
        gate_up: ``w_qt`` is ``w1``, rows gate then up
            (``GateMode.SEPARATED``); ``False`` for ``w2``.

    Returns:
        ``(w, scale)`` for ``w1`` / ``w1_scale`` or ``w2`` / ``w2_scale``:
        ``w`` an ``[E, N, K // 2]`` ``dtypes.i4x2`` view whose bytes are the
        kernel's padded tile layout, ``scale`` float16 coefficients. ``w``
        covers fewer bytes than the layout, so it refuses in-place writes:
        copying into it (``load_state_dict``) raises; pack again instead.
        Both carry ``a16wi4_gfx11_layout = (group, gate_up)``, which
        ``fused_moe`` checks against the quant type and operand; like
        ``is_shuffled`` it is a Python attribute that views, copies and
        ``nn.Parameter`` wrapping drop, so a caller that wraps the result must
        set it on the final tensors again.
    """
    from aiter.ops.flydsl.kernels.moe_w4a16_rdna import (
        A16WI4_GFX11_LAYOUT,
        gate_up_tile_order,
        pack_w4a16_weights,
        pad_expert_stride,
    )
    from aiter.utility import dtypes

    q = w_qt.view(torch.int8) if w_qt.dtype == dtypes.i4x2 else w_qt
    if q.dtype != torch.int8 or q.dim() != 3:
        raise ValueError("w_qt must be [E, N, K] int8 (or i4x2-viewed int8)")
    E, N, K = q.shape
    if w_scale.dim() != 3 or w_scale.shape[0] != E or w_scale.shape[2] != N:
        raise ValueError(f"w_scale must be [E, K // group, N], got {w_scale.shape}")
    # The kernels take unsigned nibbles with zero point 8.
    q = q + 8
    scale = w_scale.transpose(1, 2)
    if gate_up:
        order = gate_up_tile_order(N, q.device)
        q, scale = q[:, order], scale[:, order]
    w, coef = (
        pad_expert_stride(t) for t in pack_w4a16_weights(q, scale.contiguous(), None)
    )
    # The kernels use only the data pointer and expert stride of w4. No N x K/2
    # view covers the padded tiles, so a copy into one would leave part of the
    # weights stale; the zero row stride makes torch refuse in-place writes.
    w4 = torch.empty(0, dtype=dtypes.i4x2, device=w.device).set_(
        w.untyped_storage(),
        w.storage_offset() * 4,
        (E, N, K // 2),
        (w.stride(0) * 4, 0, 1),
    )
    for t in (w4, coef):
        setattr(t, A16WI4_GFX11_LAYOUT, (K // w_scale.shape[1], gate_up))
    return w4, coef


def _mark_a8w4_gfx942(out_u8, src):
    """`out_u8` viewed as `src` (dtype, shape), tagged ``a8w4_gfx942_layout = True``.

    The relayout keeps shape and dtype, so the tag is the only way to tell it from the
    a16w4 preshuffle; fused_moe checks it against the stage-1 kernel (check_a8w4_gfx942_inputs). Like
    ``is_shuffled`` (carried over from `src`) it is a Python attribute of this tensor
    object: views, copies and ``nn.Parameter`` wrapping drop it, so a caller that wraps
    the result must set it on the final tensor again.
    """
    out = out_u8.view(src.dtype).view(src.shape)
    out.a8w4_gfx942_layout = True
    out.is_shuffled = getattr(src, "is_shuffled", False)
    return out


def shuffle_weight_a8w4_gfx942(w_a16w4_u8):
    """Relayout a16w4-preshuffled MXFP4 W (``shuffle_weight_a16w4(w, 16, False)``).

    In each 1 KB chunk (16 N rows x 128 K) the a16w4 order is [klane j][nlane][dword g]
    (klane j = MX block j, dword g = its K [g*8, +8)). This writes [g][nlane][j], so a
    lane of group g loads part g of all four blocks with the same dwordx4 address.

    Raises ``ValueError`` if ``w_a16w4_u8`` carries ``gate_up_interleave=True``
    (GUGU layout): the kernel reads GGUU (separated gate/up) and a GUGU input would
    place half the bytes in the wrong position without raising at runtime.
    """
    if getattr(w_a16w4_u8, "gate_up_interleave", False):
        raise ValueError(
            "shuffle_weight_a8w4_gfx942 requires GGUU (separated gate/up) layout "
            "(shuffle_weight_a16w4(w, 16, False)), but the input has "
            "gate_up_interleave=True (GUGU). Pass the GGUU-preshuffled weight."
        )
    w = w_a16w4_u8.view(torch.uint8)
    assert w.numel() % 1024 == 0, "W bytes must be a multiple of 1 KB"
    out = w.reshape(-1, 4, 16, 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return _mark_a8w4_gfx942(out, w_a16w4_u8)


def shuffle_scale_a8w4_gfx942(s_a16w4_u8):
    """Relayout a16w4-preshuffled E8M0 W scales (``shuffle_scale_a16w4(s, E, False)``).

    Per 256 B chunk (32 N x 256 K) a16w4 holds dwords [klane 4][nlane 16] with bytes
    [kpack_sub 2][npack 2]; this writes dwords [kpack_sub][npack][nlane] with bytes
    [klane], i.e. one dword = the 4 block scales of one column and one 128-wide K group.

    Raises ``ValueError`` if ``s_a16w4_u8`` carries ``gate_up_interleave=True``:
    the scale layout mirrors the weight layout and the same GGUU requirement applies.
    """
    if getattr(s_a16w4_u8, "gate_up_interleave", False):
        raise ValueError(
            "shuffle_scale_a8w4_gfx942 requires GGUU (separated gate/up) layout "
            "(shuffle_scale_a16w4(s, E, False)), but the input has "
            "gate_up_interleave=True (GUGU)."
        )
    s = s_a16w4_u8.view(torch.uint8)
    assert s.numel() % 256 == 0, "scale bytes must be a multiple of 256"
    out = s.reshape(-1, 4, 16, 2, 2).permute(0, 3, 4, 2, 1).contiguous()
    return _mark_a8w4_gfx942(out, s_a16w4_u8)
