# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host entry for gfx1250 FlyDSL implicit-GEMM conv3d.

Pre-pads (all padding_modes), converts to NDHWC, pads C/groups to 32, packs
weights, picks a tile (tuned table or heuristic), and launches
``compile_conv3d_implicit_gfx1250``.
"""

from __future__ import annotations

import functools
import os
import weakref

import torch
from flydsl.utils import env

from aiter.ops.flydsl.kernels.conv.conv3d_fold_gfx1250 import (
    compile_fold_hw_gfx1250,
    fold_extent_gfx1250,
    fold_fits_gfx1250,
)
from aiter.ops.flydsl.kernels.conv.conv3d_gfx950_utils import _as_stream
from aiter.ops.flydsl.kernels.conv.conv3d_gfx1250_utils import (
    BF16_BYTES,
    CGP_ALIGN,
    DEFAULT_BLOCK_ROWS,
    DEFAULT_TILE,
    MAX_WAVES,
    TILE_K,
    out_extent,
    patch_unsupported_gfx1250,
    tile_k_unsupported_gfx1250,
)
from aiter.ops.flydsl.kernels.conv.conv3d_implicit_gfx1250 import (
    compile_conv3d_implicit_gfx1250,
    make_conv3d_implicit_param_gfx1250,
)
from aiter.ops.flydsl.kernels.tensor_shim import _current_device

# Heuristic ladder (tile_m, tile_n, m_warp, n_warp, block_rows).
_TILE_LADDER = (
    (128, 128, 2, 4, 8),
    (128, 128, 2, 2, 8),
    (128, 64, 2, 2, 8),
    (64, 64, 2, 2, 4),
    (64, 32, 2, 1, 4),
    (32, 32, 1, 1, 2),
)

AITER_CONV3D_DYN_HW = os.environ.get("AITER_CONV3D_DYN_HW", "1") not in (
    "0",
    "false",
    "False",
)


def _pad_cgp(c_per_group: int) -> int:
    return (c_per_group + CGP_ALIGN - 1) // CGP_ALIGN * CGP_ALIGN


def _as_tuple3(v, name):
    if isinstance(v, int):
        return (v, v, v)
    t = tuple(v)
    if len(t) == 1:
        return t * 3
    assert len(t) == 3, f"{name} must be int or length-3, got {v}"
    return t


def _shape_ncdhw(x, ndhwc):
    if ndhwc:
        n, d, h, w, c = x.shape
    else:
        n, c, d, h, w = x.shape
    return n, c, d, h, w


def _to_ndhwc(x, in_ndhwc, stream=None):
    if in_ndhwc:
        return x.contiguous()
    # Tiled FlyDSL transpose; it falls back to torch where C % 8 != 0.
    from aiter.ops.flydsl.conv_kernels import _ncdhw_to_ndhwc

    return _ncdhw_to_ndhwc(x, stream)


def _host_pad_ndhwc(x_ndhwc, pad_lo, pad_hi, mode):
    """Pad NDHWC on D/H/W. ``mode`` is torch pad mode (constant/reflect/replicate/circular)."""
    pt, ph, pw = pad_lo
    pt2, ph2, pw2 = pad_hi
    if not (pt or ph or pw or pt2 or ph2 or pw2):
        return x_ndhwc
    pads = (0, 0, pw, pw2, ph, ph2, pt, pt2)
    if mode == "zeros":
        return torch.nn.functional.pad(x_ndhwc, pads, mode="constant", value=0)
    x = x_ndhwc.permute(0, 4, 1, 2, 3)
    x = torch.nn.functional.pad(x, (pw, pw2, ph, ph2, pt, pt2), mode=mode)
    return x.permute(0, 2, 3, 4, 1).contiguous()


def _pad_channels_ndhwc(x_ndhwc, groups, cgp):
    n, d, h, w, c = x_ndhwc.shape
    cg = c // groups
    if cgp == cg:
        return x_ndhwc
    x = x_ndhwc.reshape(n, d, h, w, groups, cg)
    x = torch.nn.functional.pad(x, (0, cgp - cg))
    return x.reshape(n, d, h, w, groups * cgp).contiguous()


def fold_hw_gfx1250(c, groups, kh, kw, sh, sw, dh, dw):
    """True when the kH x kW window fits one padded channel tile (e.g. C=3 3x3).

    The host then folds it into the channels -- channel (r * kW + s) * C + c of
    output pixel (h, w) is input (h + r, w + s, c) -- and the kernel runs a
    kT x 1 x 1 conv over CGP_ALIGN channels: K = kT * 32 instead of
    kT * kH * kW * 32. It replaces the channel pad's copy with one of the same
    size, and it needs unit H/W stride and dilation.
    """
    return (
        groups == 1
        and kh * kw > 1
        and kh * kw * c <= CGP_ALIGN
        and (sh, sw, dh, dw) == (1, 1, 1, 1)
    )


def _fold_hw_ndhwc(x_ndhwc, kh, kw):
    """(N, D, H, W, C) zeros-padded -> (N, D, H-kH+1, W-kW+1, CGP_ALIGN)."""
    n, d, h, w, c = x_ndhwc.shape
    ho, wo = h - kh + 1, w - kw + 1
    sn, sd, s_h, s_w, sc = x_ndhwc.stride()
    window = x_ndhwc.as_strided(
        (n, d, ho, wo, kh, kw, c), (sn, sd, s_h, s_w, s_h, s_w, sc)
    )
    out = x_ndhwc.new_empty((n, d, ho, wo, CGP_ALIGN))
    used = kh * kw * c
    out[..., :used].view(n, d, ho, wo, kh, kw, c).copy_(window)
    out[..., used:].zero_()
    return out


def _fold_hw_ncdhw(x, kh, kw, ph, pw, stream):
    """NCDHW -> zero-padded, folded NDHWC in one FlyDSL pass; None where it cannot run."""
    n, c, d, h, w = x.shape
    if not (
        x.is_contiguous()
        and x.dtype == torch.bfloat16
        and fold_fits_gfx1250(n, c, d, h, w, kh, kw, ph, pw)
    ):
        return None
    ho, wo = fold_extent_gfx1250(h, w, kh, kw, ph, pw)
    out = torch.empty((n, d, ho, wo, CGP_ALIGN), device=x.device, dtype=x.dtype)
    exe = compile_fold_hw_gfx1250(n, c, d, h, w, kh, kw, ph, pw)
    _dispatch(
        exe, out, x, stream=torch.cuda.current_stream() if stream is None else stream
    )
    return out


def _fold_hw_weight(w):
    """(K, C, kT, kH, kW) -> (K, CGP_ALIGN, kT, 1, 1), channels (kh, kw, c)."""
    k, c, kt, kh, kw = w.shape
    wf = w.permute(0, 3, 4, 1, 2).reshape(k, kh * kw * c, kt)
    wf = torch.nn.functional.pad(wf, (0, 0, 0, CGP_ALIGN - kh * kw * c))
    return wf.reshape(k, CGP_ALIGN, kt, 1, 1).contiguous()


_WEIGHT_CACHE = {}


def _evict_weight(key, _ref):
    ent = _WEIGHT_CACHE.get(key)
    if ent is not None and ent[0]() is None:
        del _WEIGHT_CACHE[key]


def _prep_weight(w, k, kt, kh, kw, wc, cgp, fold_hw=False):
    """Pack (K, C, T, R, S) → (K, T*R*S*cgp), memoized.

    With ``fold_hw`` the R x S window is folded into the channels first
    (``_fold_hw_weight``) and the result is (K, T*CGP_ALIGN).
    """
    anchor = w._base if w._base is not None else w
    key = (w.data_ptr(), cgp, fold_hw)
    stamp = (w._version, tuple(w.shape), w.stride(), w.dtype, cgp, fold_hw)
    ent = _WEIGHT_CACHE.get(key)
    if ent is not None and ent[0]() is anchor and ent[2] == stamp:
        return ent[1]
    if fold_hw:
        wsrc, kh, kw, cgp = _fold_hw_weight(w), 1, 1, CGP_ALIGN
    elif cgp != wc:
        wsrc = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, 0, 0, cgp - wc))
    else:
        wsrc = w
    wk = wsrc.permute(0, 2, 3, 4, 1).contiguous().reshape(k, kt * kh * kw * cgp)
    _WEIGHT_CACHE[key] = (
        weakref.ref(anchor, functools.partial(_evict_weight, key)),
        wk,
        stamp,
    )
    return wk


def prepare_operands_gfx1250(x_ndhwc, weight, padding, groups, *, stride, dilation):
    """Do run_conv3d_gfx1250's zeros pad, channel pad and weight pack up front.

    Returns ``(x, weight, packed_weight)``. Calling run_conv3d_gfx1250 on them
    with ``padding=0``, NDHWC input and ``packed_weight=packed_weight`` builds
    the same kernel param as the unprepared call, minus the per-call prep.
    Where ``fold_hw_gfx1250`` applies, x and weight come back folded (C=32,
    kH=kW=1), which the run then takes as is.
    """
    pad = _as_tuple3(padding, "padding")
    x = _host_pad_ndhwc(x_ndhwc.contiguous(), pad, pad, "zeros")
    k, wc, kt, kh, kw = weight.shape
    _, sh, sw = _as_tuple3(stride, "stride")
    _, dh, dw = _as_tuple3(dilation, "dilation")
    if fold_hw_gfx1250(x.shape[-1], groups, kh, kw, sh, sw, dh, dw):
        x = _fold_hw_ndhwc(x, kh, kw)
        weight = _fold_hw_weight(weight)
        return x, weight, _prep_weight(weight, k, kt, 1, 1, CGP_ALIGN, CGP_ALIGN)
    cgp = _pad_cgp(x.shape[-1] // groups)
    x = _pad_channels_ndhwc(x, groups, cgp)
    if cgp != wc:
        weight = torch.nn.functional.pad(weight, (0, 0, 0, 0, 0, 0, 0, cgp - wc))
    weight = weight.contiguous()
    return x, weight, _prep_weight(weight, k, kt, kh, kw, cgp, cgp)


def _pick_tile(npq, k, groups, device, ho, wo):
    """Pick (tile, block_rows) that fills the device and fits Wo."""
    kg = k // groups
    try:
        from aiter.jit.utils.chip_info import get_cu_num

        num_cu = int(get_cu_num()) or 256
    except Exception:  # noqa: BLE001 -- no rocminfo (CPU-only host)
        num_cu = 256

    for tile_m, tile_n, wm, wn, br in _TILE_LADDER:
        cols = tile_m // br
        if cols > wo > 0:
            continue
        blocks = ((npq + tile_m - 1) // tile_m) * groups * ((kg + tile_n - 1) // tile_n)
        waves = blocks * wm * wn
        if waves >= 2 * num_cu or (tile_m, tile_n) == _TILE_LADDER[-1][:2]:
            return (tile_m, tile_n, wm, wn), br
    return DEFAULT_TILE, DEFAULT_BLOCK_ROWS


_DROPPED_TILES = set()


def _warn_dropped_tile(tile):
    """Warn once per tile that a tuned row was ignored for exceeding MAX_WAVES."""
    if tile in _DROPPED_TILES:
        return
    _DROPPED_TILES.add(tile)
    from aiter import logger

    logger.warning(
        f"conv3d_gfx1250: tuned tile {tile} exceeds MAX_WAVES={MAX_WAVES}; "
        "using the heuristic tile instead. Re-tune this shape."
    )


def _clamp_num_buffers(
    num_buffers, tiles_per_split, tile, block_rows, tile_k=32, patch=None
):
    """Drop to a legal B that fits LDS and leaves a nonempty prologue.

    ``patch`` is ``(kh, kw, dh, dw)`` on the kH x kW patch path, whose B ring
    must prefetch less than one group's taps ahead.
    """
    from aiter.jit.utils.chip_info import get_lds_capacity_bytes
    from aiter.ops.flydsl.conv3d_policy_gfx1250 import lds_bytes_patch, lds_bytes_tap

    def lds_bytes(b):
        if patch is None:
            return lds_bytes_tap(tile[0], tile[1], num_buffers=b, tile_k=tile_k)
        return lds_bytes_patch(
            tile[0],
            tile[1],
            block_rows,
            *patch,
            num_buffers=b,
            num_warps=tile[2] * tile[3],
            tile_k=tile_k,
        )

    b = max(2, min(8, int(num_buffers)))
    if patch is not None:
        b = min(b, patch[0] * patch[1])
    lds_cap = get_lds_capacity_bytes()
    while b > 2 and (tiles_per_split < b - 1 or lds_bytes(b) > lds_cap):
        b -= 1
    if tiles_per_split < b - 1:
        b = max(2, tiles_per_split + 1)
    return b


def _resolve_splitk_gfx1250(
    splitk,
    npq,
    crs,
    k,
    device,
    tile,
    groups,
    block_rows,
    ho,
    wo,
    *,
    explicit=False,
    num_cu=None,
):
    """Final split-K shared by runtime, tuner and AOT.

    Only a caller's explicit request rejects incompatible tails; an automatic
    choice or a tuned CSV value falls back to the non-split kernel.
    """
    from aiter.ops.flydsl.conv_kernels import _resolve_splitk

    sk = _resolve_splitk(splitk, npq, crs, k, device, tile, groups, num_cu=num_cu)
    rows, cols = block_rows, tile[0] // block_rows
    row_chk = ho % rows != 0 or wo % cols != 0
    n_tail = (k // groups) % tile[1] != 0
    big_out = npq * k * BF16_BYTES > 0x7FFFFFFF
    if sk > 1 and (row_chk or n_tail or big_out):
        if explicit and splitk is not None and int(splitk) > 1:
            raise AssertionError(
                f"explicit splitk={splitk} incompatible with tails/BIG_OUT "
                f"(row_chk={row_chk}, n_tail={n_tail}, big_out={big_out})"
            )
        return 1
    return sk


def _dyn_hw_ok_gfx1250(n, c_padded, d, h, w, k, npq, tile, block_rows, ho, wo, groups):
    """Variable-resolution path: env on, no BIG_IN/OUT, no tile tails."""
    if not AITER_CONV3D_DYN_HW:
        return False
    if npq >= (1 << 31):
        return False
    x_bytes = n * c_padded * d * h * w * BF16_BYTES
    y_bytes = npq * k * BF16_BYTES
    if x_bytes > 0x7FFFFFFF or y_bytes > 0x7FFFFFFF:
        return False
    rows = block_rows
    cols = tile[0] // rows
    if ho % rows or wo % cols:
        return False
    return (k // groups) % tile[1] == 0


def _dispatch(exe, *args, stream=None):
    # This builder returns a host adapter, not a JitFunction; retain its compile
    # hook while matching tensor_shim._run_compiled's compile-only-first gate.
    if env.compile.compile_only:
        exe.compile(*args, stream=stream)
        return
    # The output's GPU need not be the current one, and a JIT's function launches
    # only on the GPU it was built on.
    with torch.cuda.device(args[0].device):
        device = _current_device()
        kept = exe.__dict__.setdefault("_cf_by_device", {})
        cf = kept.get(device)
        if cf is None:
            kept[device] = exe.compile(*args, stream=stream)
            return
        cf(*args, *getattr(exe, "extra_args", ()), _as_stream(stream))


def run_conv3d_gfx1250(
    x,
    weight,
    bias=None,
    stride=1,
    padding=0,
    dilation=1,
    groups=1,
    padding_mode="zeros",
    stream=None,
    tile=None,
    block_rows=None,
    input_layout="NCDHW",
    output_layout="NCDHW",
    patch_reuse=None,
    splitk=None,
    wgm=None,  # accepted for API parity; unused on gfx1250
    num_buffers=None,
    variant="bandwidth_bound",
    main_loop_unroll=None,
    tile_k=None,
    b_prefetch=None,
    packed_weight=None,  # (K, kT*kH*kW*cgp) from prepare_operands_gfx1250
    out=None,  # contiguous bf16 result in output_layout, written in place
    **_ignored,
):
    """Run gfx1250 FlyDSL conv3d (TDM+WMMA; optional split-K / dyn_hw / tuned tile).

    ``num_buffers`` / ``main_loop_unroll`` / ``tile_k`` / ``patch_reuse`` /
    ``b_prefetch`` left at None take the tuned row's columns (``patch`` for
    ``patch_reuse``), else 2 buffers, no unroll, 32 channels per K tile, no
    patch and no B prefetch. A ``tile_k`` that
    cannot run here (``tile_k_unsupported_gfx1250``) falls back to 32; the patch
    path is dropped where it cannot run (``patch_unsupported_gfx1250``).
    """
    del _ignored
    in_ndhwc = input_layout == "NDHWC"
    out_ndhwc = output_layout == "NDHWC"
    n, c, d, h, w = _shape_ncdhw(x, in_ndhwc)
    k, wc, kt, kh, kw = weight.shape
    groups = int(groups)
    assert c % groups == 0 and k % groups == 0 and wc == c // groups
    st, sh, sw = _as_tuple3(stride, "stride")
    dt, dh, dw = _as_tuple3(dilation, "dilation")

    if isinstance(padding, str):
        if padding == "valid":
            pad_lo = pad_hi = (0, 0, 0)
        elif padding == "same":
            assert st == sh == sw == 1, "padding='same' requires unit stride"
            total = (dt * (kt - 1), dh * (kh - 1), dw * (kw - 1))
            pad_lo = tuple(t // 2 for t in total)
            pad_hi = tuple(t - t // 2 for t in total)
        else:
            raise ValueError(f"bad padding string {padding!r}")
    else:
        p = _as_tuple3(padding, "padding")
        pad_lo = pad_hi = p

    torch_pad_mode = {
        "zeros": "zeros",
        "reflect": "reflect",
        "replicate": "replicate",
        "circular": "circular",
    }[padding_mode]

    fold_hw = packed_weight is None and fold_hw_gfx1250(
        c, groups, kh, kw, sh, sw, dh, dw
    )
    x_ndhwc = None
    if (
        fold_hw
        and not in_ndhwc
        and torch_pad_mode == "zeros"
        and pad_lo[0] == pad_hi[0] == 0
        and pad_lo[1:] == pad_hi[1:]
    ):
        x_ndhwc = _fold_hw_ncdhw(x, kh, kw, pad_lo[1], pad_lo[2], stream)
    if x_ndhwc is None:
        x_ndhwc = _to_ndhwc(x, in_ndhwc, stream)
        x_ndhwc = _host_pad_ndhwc(x_ndhwc, pad_lo, pad_hi, torch_pad_mode)
        if fold_hw:
            x_ndhwc = _fold_hw_ndhwc(x_ndhwc, kh, kw)
    n, d, h, w, c = x_ndhwc.shape  # NDHWC
    if fold_hw:
        # The tuned lookup below keys on the caller's kH x kW.
        tuned_kh, tuned_kw = kh, kw
        kh = kw = 1
    else:
        tuned_kh, tuned_kw = kh, kw
    cgp = _pad_cgp(c // groups)
    x_ndhwc = _pad_channels_ndhwc(x_ndhwc, groups, cgp)
    c_padded = groups * cgp

    do = out_extent(d, 0, dt, kt, st)
    ho = out_extent(h, 0, dh, kh, sh)
    wo = out_extent(w, 0, dw, kw, sw)
    assert min(do, ho, wo) >= 1
    npq = n * do * ho * wo
    out_shape = (n, do, ho, wo, k) if out_ndhwc else (n, k, do, ho, wo)
    if out is not None:
        assert (
            tuple(out.shape) == out_shape
            and out.dtype == torch.bfloat16
            and out.device == x.device
            and out.is_contiguous()
        ), (
            f"out must be a contiguous bf16 {out_shape} tensor on {x.device}, "
            f"got {tuple(out.shape)} {out.dtype} on {out.device}"
        )

    if n == 0:
        if out is not None:
            return out
        return torch.empty(out_shape, device=x.device, dtype=torch.bfloat16)

    if packed_weight is None:
        w_packed = _prep_weight(
            weight, k, kt, tuned_kh, tuned_kw, weight.shape[1], cgp, fold_hw=fold_hw
        )
    else:
        assert tuple(packed_weight.shape) == (k, kt * kh * kw * cgp), (
            f"packed_weight must be ({k}, {kt * kh * kw * cgp}), "
            f"got {tuple(packed_weight.shape)}"
        )
        w_packed = packed_weight
    has_bias = bias is not None
    bias_arg = (
        bias.to(torch.float32).contiguous()
        if has_bias
        else torch.empty(1, device=x.device, dtype=torch.float32)
    )

    # Tuned table lookup (gfx key separates gfx950 / gfx1250 rows).
    tuned_splitk = None
    tuned_br = None
    tuned_pipe = {}
    if tile is not None:
        chosen_tile = tuple(tile)
        chosen_br = (
            max(1, int(block_rows)) if block_rows is not None else DEFAULT_BLOCK_ROWS
        )
        if chosen_tile[0] % chosen_br or (chosen_tile[0] // chosen_br) % 16:
            for br in (8, 4, 2, 1):
                if chosen_tile[0] % br == 0 and (chosen_tile[0] // br) % 16 == 0:
                    chosen_br = br
                    break
    else:
        # Tuned CSV keys are the caller's extents (before host pad).
        n0, c0, d0, h0, w0 = _shape_ncdhw(x, in_ndhwc)
        pt, ph, pw = pad_lo
        tuned_key = (
            n0,
            c0,
            d0,
            h0,
            w0,
            k,
            kt,
            tuned_kh,
            tuned_kw,
            st,
            sh,
            sw,
            pt,
            ph,
            pw,
            dt,
            dh,
            dw,
            groups,
            has_bias,
        )
        try:
            from aiter.ops.flydsl.conv_kernels import _lookup_tuned_tile

            hit = _lookup_tuned_tile(tuned_key, x.device)
        except Exception:  # noqa: BLE001 -- bad config table must not break a conv
            hit = None
        if hit is not None and hit[0][2] * hit[0][3] > MAX_WAVES:
            _warn_dropped_tile(hit[0])
            hit = None

        if hit is not None:
            chosen_tile = hit[0]
            tuned_splitk = hit[2]
            tuned_br = hit[3] if len(hit) > 3 else None
            tuned_pipe = hit[4] if len(hit) > 4 and hit[4] else {}
            chosen_br = (
                max(1, int(block_rows))
                if block_rows is not None
                else (
                    max(1, int(tuned_br))
                    if tuned_br is not None
                    else DEFAULT_BLOCK_ROWS
                )
            )
            if chosen_tile[0] % chosen_br or (chosen_tile[0] // chosen_br) % 16:
                for br in (8, 4, 2, 1):
                    if chosen_tile[0] % br == 0 and (chosen_tile[0] // br) % 16 == 0:
                        chosen_br = br
                        break
        else:
            chosen_tile, chosen_br = _pick_tile(npq, k, groups, x.device, ho, wo)
            if block_rows is not None:
                chosen_br = max(1, int(block_rows))

    crs = cgp * kt * kh * kw
    sk_arg = splitk if splitk is not None else tuned_splitk
    sk = _resolve_splitk_gfx1250(
        sk_arg,
        npq,
        crs,
        k,
        x.device,
        chosen_tile,
        groups,
        chosen_br,
        ho,
        wo,
        explicit=splitk is not None,
    )

    dyn_hw = _dyn_hw_ok_gfx1250(
        n, c_padded, d, h, w, k, npq, chosen_tile, chosen_br, ho, wo, groups
    )

    if num_buffers is None:
        num_buffers = tuned_pipe.get("num_buffers", 2)
    if main_loop_unroll is None:
        main_loop_unroll = tuned_pipe.get("main_loop_unroll", False)
    if tile_k is None:
        tile_k = tuned_pipe.get("tile_k", TILE_K)
    if tile_k_unsupported_gfx1250(int(tile_k), cgp, sk) is not None:
        tile_k = TILE_K
    if patch_reuse is None:
        patch_reuse = tuned_pipe.get("patch", False)
    if b_prefetch is None:
        b_prefetch = tuned_pipe.get("b_prefetch", False)
    use_patch = bool(patch_reuse) and (
        patch_unsupported_gfx1250(kh, kw, sh, sw, sk, min(int(num_buffers), kh * kw))
        is None
    )

    # Match GEMM: B-1 K-tiles must fill the prologue; clamp against LDS too.
    k_tiles = crs // tile_k
    tiles_per_split = k_tiles // max(1, sk)
    nb = _clamp_num_buffers(
        num_buffers,
        tiles_per_split,
        chosen_tile,
        chosen_br,
        tile_k=tile_k,
        patch=(kh, kw, dh, dw) if use_patch else None,
    )

    if sk > 1:
        y = torch.zeros((npq, k), device=x.device, dtype=torch.float32)
        kernel_bias = False
        bias_kernel = torch.empty(1, device=x.device, dtype=torch.float32)
    else:
        y = (
            out
            if out is not None
            else torch.empty(out_shape, device=x.device, dtype=torch.bfloat16)
        )
        kernel_bias = has_bias
        bias_kernel = bias_arg

    param = make_conv3d_implicit_param_gfx1250(
        n,
        c_padded,
        d,
        h,
        w,
        k,
        kt,
        kh,
        kw,
        st,
        sh,
        sw,
        dt,
        dh,
        dw,
        kernel_bias,
        chosen_tile,
        groups,
        out_ndhwc,
        chosen_br,
        num_buffers=nb,
        splitk=sk,
        dyn_hw=dyn_hw,
        variant=variant,
        main_loop_unroll=main_loop_unroll and not use_patch,
        tile_k=tile_k,
        patch=use_patch,
        b_prefetch=b_prefetch,
    )
    exe = compile_conv3d_implicit_gfx1250(param)
    launch_stream = torch.cuda.current_stream(x.device) if stream is None else stream
    _dispatch(exe, y, x_ndhwc, w_packed, bias_kernel, stream=launch_stream)

    if sk > 1:
        if has_bias:
            y = y + bias_arg.view(1, k)
        y = y.view(n, do, ho, wo, k)
        if out is None and out_ndhwc:
            return y.to(torch.bfloat16)
        if out is None:
            out = torch.empty(out_shape, device=x.device, dtype=torch.bfloat16)
        out.copy_(y if out_ndhwc else y.permute(0, 4, 1, 2, 3))
        return out
    return y
