# SPDX-License-Identifier: MIT
"""Local MXFP4 MoE with per-row FNUZ activations on gfx942.

The two FP8 MFMA specializations build on MHYangAMD's ROCm/aiter#7153.
Here the weights own the metadata, including exact zeros and K32 exponents.
"""

import math
from bisect import bisect_left
from functools import cache, lru_cache
from typing import NamedTuple

import torch

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.aot.flydsl.call_warm_up import HOST_CONTEXT, replayed_entry
from aiter.jit.utils.chip_info import get_gfx_runtime, get_num_xcds
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
)
from aiter.ops.flydsl.moe_common import (
    MXFP4Projection as Projection,
)
from aiter.ops.quant import dynamic_per_token_scaled_quant


class MXFP4MoE(NamedTuple):
    """Pass these two projections as w1 and w2 to fused_moe on gfx942."""

    w13: Projection
    w2: Projection


def _prepare(
    w: torch.Tensor, s: torch.Tensor, standard: bool, interleaved: bool = False
) -> Projection:
    from .kernels.moe_mxfp4_pack import build_exponents, build_mxfp4_pack
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    e, n, k2 = w.shape
    g = k2 // 16
    if s.data_ptr() % 8:
        s = s.clone()
    base = s.new_empty((e, n // 16, (g + 7) // 8, 16, 4))
    ref = s.new_empty((e, n))
    spans = torch.empty_like(ref)
    _run_compiled(
        build_exponents.lazy(g, standard, n // 32 if interleaved else 0),
        s.data_ptr(),
        base.data_ptr(),
        ref.data_ptr(),
        spans.data_ptr(),
        e * n,
        torch.cuda.current_stream(),
    )
    span = spans.amax().item()
    if span > 14:
        raise ValueError("need finite E8M0 and a per-row span <= 14")
    # The pack kernel uses 128-bit loads even on contiguous sliced input.
    if w.data_ptr() % 16:
        w = w.clone()
    clean = torch.empty_like(w)
    _run_compiled(
        build_mxfp4_pack.lazy(n, g, standard, interleaved),
        ptr_arg(w),
        ptr_arg(clean),
        e,
        torch.cuda.current_stream(),
    )
    return Projection(clean, base, ref, span > 11)


def prepare_mxfp4_moe(
    w13: torch.Tensor,
    scale13: torch.Tensor,
    w2: torch.Tensor,
    scale2: torch.Tensor,
    *,
    preshuffled: bool = False,
    gate_up_interleave: bool = False,
) -> MXFP4MoE:
    """Prepare private uint8 tensors before capture. Keep the result alive.

    Input is logical [E, N, K/2] packed low nibble first with [E, N, K/32]
    E8M0 bytes. H must be a multiple of 256. Logical I can be any
    multiple of 32. The loader zero-pads I to a multiple of 128,
    which is required on entry for A16W4 preshuffled weights.
    Gate rows precede up rows. With preshuffled=True use
    shuffle_weight_a16w4(w, 16, gu) and shuffle_scale_a16w4(s.flatten(0, 1), E, gu).
    For W13 set gate_up_interleave to the same gu, for W2 gu must be False.
    The prepared layout is always separated, even for A16W4 GUGU input.
    Tensor views can lose layout tags. Pass both flags to match the actual layout.
    Requires finite E8M0 with max - min <= 14 in every output row. These
    tensors are a snapshot. Prepare again after updating weights or scales,
    and recapture graphs that reference the previous buffers.
    """
    if not w13.is_cuda or get_gfx_runtime() != "gfx942":
        raise NotImplementedError("FP8 MXFP4 MoE requires gfx942")
    if w13.device.index != torch.cuda.current_device():
        raise ValueError("make the weight device current before packing")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare MXFP4 weights before graph capture")
    if not isinstance(preshuffled, bool):
        raise TypeError("preshuffled must be a bool")
    if not isinstance(gate_up_interleave, bool):
        raise TypeError("gate_up_interleave must be a bool")
    if gate_up_interleave and not preshuffled:
        raise ValueError("A16W4 GUGU requires preshuffled=True")
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("expected rank-three packed weights")
    e, h, i2 = w2.shape
    if (
        not e
        or not h
        or not i2
        or h % 256
        or i2 % 16
        or w13.shape != (e, 4 * i2, h // 2)
    ):
        raise ValueError("require paired MXFP4 weights with H % 256 = I % 32 = 0")
    pad = -(2 * i2) % 128
    if pad and preshuffled:
        raise ValueError("A16W4 preshuffled weights require I % 128 = 0")
    padded = 2 * i2 + pad
    if max(h * padded, e * h * padded // 16) >= (1 << 31):
        raise ValueError("per-expert weights or scale array exceeds signed offsets")
    for w, s, gu in ((w13, scale13, gate_up_interleave), (w2, scale2, False)):
        if any(
            t.device != w13.device or not t.is_contiguous() or t.dtype != torch.uint8
            for t in (w, s)
        ):
            raise ValueError(
                "expected contiguous uint8 weights and scales on one device"
            )
        if any(getattr(t, "gate_up_interleave", gu) != gu for t in (w, s)):
            raise ValueError("A16W4 GUGU flag disagrees with the weight or scale")
        if not preshuffled and (
            getattr(w, "is_shuffled", False) or hasattr(s, "gate_up_interleave")
        ):
            raise ValueError("pass preshuffled=True for A16W4 preshuffled inputs")
        if preshuffled and getattr(w, "aiter_shuffle_layout", (16, 16)) != (16, 16):
            raise ValueError("expected the N16 A16W4 preshuffle")
        groups = w.shape[2] // 16
        if preshuffled:
            groups = (groups + 7) // 8 * 8
        shape = (e, w.shape[1], groups)
        if s.shape != shape and not (
            preshuffled and s.shape == (e * shape[1], shape[2])
        ):
            raise ValueError("incompatible K32 scales")
    if pad:
        # Pad the two projections separately. A zero gate keeps the
        # extra activations zero for all three supported nonlinearities.
        from torch.nn.functional import pad as extend

        def pad_up(t, fill):
            gu = t.view(e, 2, 2 * i2, t.shape[-1])
            return extend(gu, (0, 0, 0, pad), value=fill).flatten(1, 2)

        w13 = pad_up(w13, 0)
        scale13 = pad_up(scale13, 127)
        w2 = extend(w2, (0, pad // 2))
        # Repeat a real exponent in each W2 row to preserve its range.
        tail = scale2[..., :1].expand(-1, -1, pad // 32)
        scale2 = torch.cat((scale2, tail), dim=-1)
    return MXFP4MoE(
        _prepare(w13, scale13, preshuffled, gate_up_interleave),
        _prepare(w2, scale2, preshuffled),
    )


def _quantize_routed(x, count, ids, tokens, q, scale, stream):
    """Padding rows are masked by the W2 epilogue and need no input."""
    from .kernels.moe_mxfp4_qrow import build_quant_rows
    from .kernels.tensor_shim import _run_compiled

    n, k = x.shape
    _run_compiled(
        build_quant_rows.lazy(k),
        x.data_ptr(),
        q.data_ptr(),
        scale.data_ptr(),
        ids.data_ptr(),
        count.data_ptr(),
        tokens,
        n // 2,
        stream,
    )


def _single_sum(m, h, i, k):
    # This W2 variant keeps the complete set of six slots in LDS.
    return m == 1 and (h, i, k) == (5120, 2304, 6)


def _use_compact(m, h, i, ne, k, target):
    """Keep the scan and its scratch buffers within build_front's bounds."""
    if target:
        return m <= 1536
    if not (1024 <= h <= 8192 and h % 512 == 0 and i <= 4096 and ne <= 896 and k <= 16):
        return False
    if m <= 32 or (m <= 128 and k <= 12):
        return True
    # For larger batches and fan-outs bound the per-thread route state.
    # Switch to the regular sort once there are enough rows per expert.
    routes = m * k
    # With a short hidden dimension the single sort block dominates sooner.
    limit = 704 if h == 1024 else 1024
    return m <= limit and routes <= 8192 and routes < 24 * ne and i <= h


def _compact_block(m, ne, h, i):
    # The workspace and both projections share this padding unit.
    # Large expert counts and narrow projections need more M tiles.
    narrow = i == 256 and h >= 3072 and ne >= 256
    if m <= 32 or (m <= 128 and (ne > 384 or narrow)):
        return 16
    return 32 if m <= 704 or i <= 1024 else 64


@lru_cache(maxsize=128)
def _decode_layout(m, experts, deterministic, h, i, k, ne):
    """Byte offsets only. All storage belongs to the current call and stream."""
    bm = _compact_block(m, ne, h, i)
    routes = k * m
    blocks = (routes + min(experts, routes) * (bm - 1)) // bm
    size = 0

    def reserve(nbytes):
        nonlocal size
        offset = size
        size += (nbytes + 255) // 256 * 256
        return offset

    # W13 finishes reading Q1 before Q2 starts. For up to four tokens
    # W2 instead quantizes each live BF16 row in LDS.
    q = reserve(m * h if m <= 4 else max(m * h, (routes + bm) * i))
    scale = reserve(4 * (m if m <= 4 else routes + bm))
    ids = reserve(4 * blocks * bm)
    weights = reserve(4 * blocks * bm)
    codes = reserve(4 * blocks)
    counts = reserve(3 * 4)
    slots = deterministic and not _single_sum(m, h, i, k)
    # A separate Q2 kernel consumes BF16 z before W2 writes its slots.
    z = reserve(routes * (max(h, i) if slots and m > 4 else i) * 2)
    target = reserve(routes * h * 2) if slots and m <= 4 else z
    return size, blocks, q, scale, ids, weights, codes, counts, z, target


def _wide_experts(h, i, e):
    return i >= 2 * h and i % 256 == 0 and e <= 32


def _sorted_block(routes, ne, h, i, e):
    """Choose one block height for sorting and both projections."""
    if routes < 12 * ne:
        return 16
    # Amortize padding over more rows per expert. Retain BM32 for
    # narrow output tiles and for 4096-aligned hidden dimensions.
    if 512 <= i <= h and h >= 1024 and h % 4096:
        if e >= 128 and i in (2048, 3072) and routes >= 64 * ne:
            return 64
        if routes >= 128 * ne:
            if e >= 128 and i < 2048:
                return 64
            if e >= 16 and i in (2048, 2304, 3072):
                return 64
    if routes >= 256 * ne and h >= 1024 and _wide_experts(h, i, e):
        return 64
    return 32


def _general_tiles(block, deterministic, local_experts, rows, hidden, intermediate):
    """Tiles for the sorted path. Rows is the average over global experts."""
    if block == 64:
        # For wide experts limit the number of live gate/up operands.
        # Otherwise use a deeper K tile and spread W13 across XCDs.
        wide = intermediate > hidden
        return (
            {
                "tile_n": 128,
                "tile_k": 128 if wide else 256,
                "b_nt": 0,
                "xcd_swizzle": 0 if wide else 1,
            },
            {"tile_n": 128, "tile_k": 128, "b_nt": 0, "xcd_swizzle": 8},
        )
    if not deterministic and _wide_experts(hidden, intermediate, local_experts):
        # Many output tiles with few experts. Split W13 across waves when
        # it is sparse and keep adjacent W2 groups on the same XCD.
        if rows < 24:
            return (
                {
                    "tile_n": 32 if block == 16 else 64,
                    "tile_k": 128,
                    "k_wave": 2,
                    "b_nt": 2,
                },
                {"tile_n": 128, "tile_k": 256, "b_nt": 2},
            )
        if rows >= 128:
            return (
                {"tile_n": 128, "tile_k": 256, "b_nt": 0},
                {"tile_n": 256, "tile_k": 128, "b_nt": 0, "xcd_swizzle": 8},
            )
    aligned = 2048 <= intermediate <= hidden and intermediate % 1024 == 0
    if aligned and local_experts >= 256 and 1 < rows < 24:
        # Enough experts to fill the grid with wider N tiles. Keep
        # adjacent blocks together on workloads with hot experts.
        return (
            {"tile_n": 128, "tile_k": 256, "b_nt": 2},
            {"tile_n": 128, "tile_k": 256, "b_nt": 2},
        )
    if block == 16:
        # With at most one route per expert on average, use more N
        # tiles. A fixed accumulation order cannot change the K split.
        split = rows <= 1 and not deterministic
        return (
            {
                "tile_n": 32 if split else 64,
                "tile_k": 128 if split else 256,
                "k_wave": 2 if split else 1,
                "prefetch": 2 if split else 1,
                "b_nt": 2,
                "xcd_swizzle": 1,
            },
            {"tile_n": 128, "tile_k": 128, "b_nt": 2},
        )
    if rows < 24:
        # A partial BM32 tile benefits from more N tiles and streaming
        # weight loads before reuse across several blocks becomes likely.
        return (
            {
                "tile_n": 64,
                "tile_k": 256,
                "b_nt": 2,
                "prefetch": 2,
                "xcd_swizzle": 1,
            },
            {"tile_n": 128, "tile_k": 128, "b_nt": 2},
        )
    if intermediate > hidden:
        # Wide experts already provide many output column tiles.
        return (
            {"tile_n": 128, "tile_k": 128, "b_nt": 0},
            {"tile_n": 128, "tile_k": 128, "b_nt": 0},
        )
    # For multiple full BM32 blocks with aligned expert strides, keep
    # neighboring W13 tiles together and distribute W2 across XCDs.
    if rows >= 64 and aligned:
        return (
            {"tile_n": 128, "tile_k": 128, "b_nt": 0},
            {"tile_n": 256, "tile_k": 128, "b_nt": 0, "xcd_swizzle": 8},
        )
    return (
        {"tile_n": 128, "tile_k": 256, "b_nt": 0, "xcd_swizzle": 1},
        {"tile_n": 256, "tile_k": 128, "b_nt": 0},
    )


def _launch_options(
    block,
    m,
    tuned,
    deterministic,
    local_experts,
    *,
    rows=0,
    hidden=0,
    intermediate=0,
    compact=False,
):
    """Return W13 and W2 launch options for one local list of blocks."""
    if not tuned:
        return _general_tiles(
            block, deterministic, local_experts, rows, hidden, intermediate
        )
    if block == 16:
        # Use a fixed K accumulation order across batch sizes when requested.
        tiny = m == 1 and not deterministic
        waves = 1 if deterministic else (4 if tiny else 2)
        first = {
            "tile_n": 64 // waves,
            "tile_k": 128 if tiny else 256,
            "k_wave": waves,
            "b_nt": 2,
            "waves_per_eu": 2,
            "xcd_swizzle": 1,
            "prefetch": 2 if m > 4 and deterministic else 1,
        }
        small = m <= 4
        second = {
            "tile_n": 64 if small and local_experts < 384 else 128,
            "tile_k": 128 if small and local_experts == 384 else 256,
            "b_nt": 2,
            "xcd_swizzle": 0,
            "waves_per_eu": 3 if small else None,
        }
    elif block == 32:
        first = {
            "tile_n": 64,
            "tile_k": 256,
            "b_nt": 2,
            "waves_per_eu": 3,
            "xcd_swizzle": 1,
        }
        second = {
            "tile_n": 128,
            "tile_k": 256 if m <= 128 else 128,
            "b_nt": 2,
            "xcd_swizzle": int(m > 128),
            "waves_per_eu": 4 if m > 128 else None,
        }
    else:
        # Compact BM64 batches have few live tiles on each local shard.
        # Give them more column tiles and stream W13 on a partial block.
        first = {
            "tile_n": 64 if compact and local_experts < 384 else 128,
            "tile_k": 256,
            "b_nt": 0,
            "stream_tail": m <= 3072,
            "waves_per_eu": 3,
            "xcd_swizzle": 1,
            "prefetch": 2,
        }
        # For 96 or more resident experts the compact grid is large
        # enough for wider W2 tiles. Only the short tails bypass cache.
        full_grid = compact and local_experts >= 96
        size = 128 if compact and not full_grid else 256
        second = {
            "tile_n": size,
            "tile_k": size,
            "b_nt": 0,
            "xcd_swizzle": 1 if full_grid else 8,
            "waves_per_eu": 4,
        }
    return first, second


def _decode_tiles(xcds, e, stop, masked, sub13, sub2, deterministic, h, i, ne, k, act):
    bm = _compact_block(stop, ne, h, i)
    first, second = _launch_options(bm, stop, True, deterministic, e, compact=True)
    mode = "compact1" if stop == 1 else "compact4" if stop <= 4 else "compact"

    def opts(tile, sub):
        return {
            "BM": bm,
            "NE": e,
            "D_INTER": i,
            "TILE_N": tile["tile_n"],
            "TILE_K": tile["tile_k"],
            "b_cache_mod": tile["b_nt"],
            "xcd_swizzle": tile["xcd_swizzle"],
            "num_xcds": xcds,
            "waves_per_eu": tile["waves_per_eu"],
            "rocm_arch": "gfx942",
            "a_dtype": "fp8",
            "fp8_subnormals": sub,
            "row_mode": mode,
        }

    one = opts(first, sub13)
    one.update(
        D_HIDDEN=h,
        TOPK=k,
        act="silu_clamped" if act == "silu" else act,
        k_wave=first.get("k_wave", 1),
        prefetch=first.get("prefetch", 1),
        stream_tail=first.get("stream_tail", False),
    )
    if deterministic and _single_sum(stop, h, i, k):
        one.update(TILE_N=32, TILE_K=256, k_wave=2, row_mode="compact1_pair")
    two = opts(second, sub2)
    if bm == 64 and second["tile_n"] == 256:
        two["stream_tail"] = True
    if i % 256:
        two["TILE_K"] = 128
    two.update(N_OUT=h, topk=k, epilog="reduce" if deterministic else "atomic")
    if deterministic and _single_sum(stop, h, i, k):
        two.update(
            TILE_N=32,
            TILE_K=256,
            waves_per_eu=None,
            row_mode="single_sum",
            epilog="slot_sum",
            prefetch=3,
        )
    return one, two


@aot_factory("moe_mxfp4_decode")
@cache
def _build_decode(xcds, e, stop, masked, sub13, sub2, deterministic, h, i, ne, k, act):
    """One compiled host launch for all decode stages, preserving stream order."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from .kernels.moe_2stage_a16wmix.gemm1 import compile_gemm1_a16w4_port
    from .kernels.moe_2stage_a16wmix.gemm2 import (
        compile_gemm2_a16w4_port,
        compile_single_sum,
    )
    from .kernels.moe_mxfp4_front import build_front
    from .kernels.moe_mxfp4_qrow import build_quant_rows
    from .kernels.moe_reduce import compile_moe_reduction

    first, second = _decode_tiles(
        xcds, e, stop, masked, sub13, sub2, deterministic, h, i, ne, k, act
    )
    fuse = second["epilog"] == "slot_sum"
    reduce_slots = (
        compile_moe_reduction(
            topk=k,
            model_dim=h,
            dtype_str="bf16",
            use_mask=masked,
            num_experts=ne if masked else 0,
            streaming_loads=True,
        )
        if deterministic and not fuse
        else None
    )
    inline = stop <= 4
    threads = max(384, (ne + 63) // 64 * 64)
    parts = (stop * k + threads - 1) // threads
    front = build_front(masked, first["BM"], parts, inline, h, ne, k)
    qrow = None if inline else build_quant_rows(i, True)
    g1 = compile_gemm1_a16w4_port(**first)
    g2 = compile_single_sum(e, sub2) if fuse else compile_gemm2_a16w4_port(**second)
    n1, n2 = i // first["TILE_N"], h // second["TILE_N"]

    @flyc.jit
    def launch(
        x: fx.Int64,
        q: fx.Int64,
        xs: fx.Int64,
        ids: fx.Int64,
        w: fx.Int64,
        mask: fx.Int64,
        a: fx.Int64,
        b: fx.Int64,
        c: fx.Int64,
        d: fx.Int64,
        y: fx.Int64,
        m: fx.Int32,
        blocks: fx.Int32,
        limit: fx.Float32,
        beta: fx.Float32,
        beta_rcp: fx.Float32,
        linear_beta: fx.Float32,
        linear_beta_rcp: fx.Float32,
        w1: fx.Int64,
        s1: fx.Int64,
        r1: fx.Int64,
        z: fx.Int64,
        w2: fx.Int64,
        s2: fx.Int64,
        r2: fx.Int64,
        zq: fx.Int64,
        zs: fx.Int64,
        target: fx.Int64,
        stream: fx.Stream,
    ):
        front(x, q, xs, ids, w, mask, a, b, c, d, y, m, stream)
        g1(
            q,
            w1,
            s1,
            c,
            d,
            a,
            m,
            blocks * n1,
            beta,
            beta_rcp,
            linear_beta,
            linear_beta_rcp,
            limit,
            xs,
            r1,
            z,
            stream,
        )
        if fx.const_expr(not inline):
            qrow(z, zq, zs, a, d, m, (m * k + 1) // 2, stream)
        if fx.const_expr(fuse):
            g2(zq, w2, s2, r2, c, d, a, b, y, stream)
        else:
            g2(zq, w2, s2, c, d, a, b, m, blocks, blocks * n2, zs, r2, target, stream)
        if fx.const_expr(deterministic and not fuse):
            ptr = fx.PointerType.get(
                fx.Int8.ir_type, address_space=fx.AddressSpace.Global, alignment=1
            )
            reduce_slots(
                fx.inttoptr(ptr, target),
                fx.inttoptr(ptr, y),
                fx.inttoptr(ptr, mask),
                fx.inttoptr(ptr, ids),
                fx.inttoptr(ptr, w),
                m,
                stream,
            )

    launch.compile_hints.update(g1.compile_hints)
    return launch


_DECODE_EDGES = (1, 4, 32, 128, 256, 512, 704, 1024, 1536)


def _decode(
    x,
    ids,
    w,
    mask,
    w13,
    w2,
    m,
    experts,
    stream,
    xcds,
    limit,
    deterministic,
    out,
    h,
    i,
    ne,
    k,
    act,
    beta,
    linear_beta,
):
    from .kernels.tensor_shim import _run_compiled

    stop = _DECODE_EDGES[bisect_left(_DECODE_EDGES, m)]
    exe = _build_decode.lazy(
        xcds,
        experts,
        stop,
        mask is not None,
        w13.subnormals,
        w2.subnormals,
        deterministic,
        h,
        i,
        ne,
        k,
        act,
    )
    size, blocks, q, scale, a, b, c, d, z, target = _decode_layout(
        m, experts, deterministic, h, i, k, ne
    )
    scratch = x.new_empty(size, dtype=torch.uint8)
    base = scratch.data_ptr()
    dst = out.data_ptr()
    _run_compiled(
        exe,
        x.data_ptr(),
        base + q,
        base + scale,
        ids.data_ptr(),
        w.data_ptr(),
        (ids if mask is None else mask).data_ptr(),
        base + a,
        base + b,
        base + c,
        base + d,
        dst,
        m,
        blocks,
        limit,
        beta,
        1.0 / beta,
        linear_beta,
        1.0 / linear_beta,
        w13.weight.data_ptr(),
        w13.base.data_ptr(),
        w13.ref.data_ptr(),
        base + z,
        w2.weight.data_ptr(),
        w2.base.data_ptr(),
        w2.ref.data_ptr(),
        base + (z if m <= 4 else q),
        0 if m <= 4 else base + scale,
        base + target if deterministic and not _single_sum(m, h, i, k) else dst,
        stream,
    )


def _tile_edges(signature, arch, cu_num):
    edges = (1, 2) + _DECODE_EDGES[1:] + (3072,)
    args = dict(signature.args)
    k = args["topk_ids"].shape[1]
    mask = getattr(args.get("expert_mask"), "shape", ())
    ne = mask[0] if mask else args["down_weight"].shape[0]
    return (
        edges
        + (ne // k, 8192 // k)
        + tuple((n * ne - 1) // k for n in (12, 24, 64, 128, 256))
    )


def flydsl_mxfp4_moe(
    x: torch.Tensor,
    weights: MXFP4MoE,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    act: str = "silu",
    situ_beta: float = DEFAULT_SITUV2_BETA,
    situ_linear_beta: float = DEFAULT_SITUV2_LINEAR_BETA,
    expert_mask: torch.Tensor | None = None,
    deterministic: bool = False,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute a BF16 local routed sum. Use prepare_mxfp4_moe before capture.

    topk_ids is int32 [M, k], topk_weights is float32 [M, k] and x is
    BF16 [M, H]. Route IDs lie in [0, global_experts) and are distinct
    within each token. A global int32 mask
    must contain exactly E ones and zeros elsewhere, in global order. The
    E prepared experts must occur in the same order. Keep all inputs contiguous
    and the prepared weights alive until the last graph replay completes.
    A caller-provided output must not overlap any input or prepared tensor.

    With act="silu", "swiglu" or "situv2", pass the actual positive clamp
    limit (+inf disables it). The default is clamped SiLU with limit 10.
    The default uses BF16 atomics. For batch-invariant results, set
    deterministic=True to fix the K accumulation order and sum contributions
    in slot order. The [M, topk, H] BF16 slots reuse the intermediate
    storage after quantization. Compact calls with up to four tokens
    need separate slots because W2 reads BF16 activations directly.
    For H5120, I2304 and topk=6, M=1 reduces in LDS instead.
    """
    if not isinstance(weights, MXFP4MoE):
        raise TypeError("pass the result of prepare_mxfp4_moe")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a bool")
    provided = output is not None
    if not provided:
        output = torch.empty_like(x)
    _flydsl_mxfp4_moe(
        x,
        *weights.w13,
        *weights.w2,
        topk_ids,
        topk_weights,
        output,
        output_provided=provided,
        swiglu_limit=swiglu_limit,
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        expert_mask=expert_mask,
        deterministic=deterministic,
    )
    return output


@torch_compile_guard(
    mutates_args=["output"], gen_fake=lambda *args, **kwargs: None, direct_eager=True
)
@replayed_entry(
    "flydsl_mxfp4_moe",
    tokens=("x", "topk_ids", "topk_weights", "output"),
    context=HOST_CONTEXT,
    edges=f"{__name__}:_tile_edges",
    archs=("gfx942",),
)
def _flydsl_mxfp4_moe(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    up_base: torch.Tensor,
    up_ref: torch.Tensor,
    up_subnormals: bool,
    down_weight: torch.Tensor,
    down_base: torch.Tensor,
    down_ref: torch.Tensor,
    down_subnormals: bool,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    output_provided: bool = True,
    swiglu_limit: float = 10.0,
    act: str = "silu",
    situ_beta: float = DEFAULT_SITUV2_BETA,
    situ_linear_beta: float = DEFAULT_SITUV2_LINEAR_BETA,
    expert_mask: torch.Tensor | None = None,
    deterministic: bool = False,
) -> None:
    """Write the BF16 local expert sum. Routing IDs refer to global experts."""
    from .kernels.tensor_shim import current_stream_arg

    w1 = Projection(up_weight, up_base, up_ref, up_subnormals)
    w2 = Projection(down_weight, down_base, down_ref, down_subnormals)
    if not x.is_cuda or get_gfx_runtime() != "gfx942":
        raise NotImplementedError("FP8 MXFP4 MoE requires gfx942")
    if x.device.index != torch.cuda.current_device():
        raise ValueError("make the input device current before launching")
    if act not in ("silu", "swiglu", "situv2"):
        raise ValueError("expected silu, swiglu or situv2")
    if act == "situv2" and any(
        not (v > 0 and math.isfinite(v)) for v in (situ_beta, situ_linear_beta)
    ):
        raise ValueError("SiTUv2 beta and linear_beta must be finite and positive")
    if w2.weight.ndim != 3:
        raise ValueError("invalid packed W2")
    e, h, i2 = w2.weight.shape
    if not e or not h or not i2 or h % 256 or i2 % 64:
        raise ValueError("invalid packed projection dimensions")
    for proj, n, k in ((w1, 4 * i2, h), (w2, h, 2 * i2)):
        if (
            proj.weight.shape != (e, n, k // 2)
            or proj.ref.shape != (e, n)
            or proj.base.shape != (e, n // 16, (k + 255) // 256, 16, 4)
            or proj.weight.dtype != torch.uint8
            or proj.base.dtype != torch.uint8
            or proj.ref.dtype != torch.uint8
            or not isinstance(proj.subnormals, bool)
        ):
            raise ValueError("incompatible prepared weight or scale metadata")
    i = 2 * i2
    if (
        x.ndim != 2
        or x.shape[1] != h
        or x.dtype != torch.bfloat16
        or not swiglu_limit > 0
    ):
        raise ValueError("expected BF16 hidden states and a positive SwiGLU limit")
    m = x.shape[0]
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != m
        or topk_ids.dtype != torch.int32
        or topk_weights.shape != topk_ids.shape
        or topk_weights.dtype != torch.float32
    ):
        raise ValueError("expected int32 IDs and float32 weights of shape [M, topk]")
    k = topk_ids.shape[1]
    ne = e if expert_mask is None else expert_mask.numel()
    if expert_mask is not None and (
        expert_mask.shape != (ne,) or expert_mask.dtype != torch.int32 or ne < e
    ):
        raise ValueError("expected an int32 vector of global expert flags")
    if not 0 < k <= min(255, ne) or not 0 < m < 2**24:
        raise ValueError("invalid M or top-k")
    device = x.device
    inputs = (x, topk_ids, topk_weights, expert_mask, *w1[:3], *w2[:3])
    for t in inputs:
        if t is not None and (t.device != device or not t.is_contiguous()):
            raise ValueError("all buffers must be contiguous and on the input device")
    if output_provided:
        from aiter.moev2.execute.output import _validate_output_buffer_metadata
        from aiter.presorted_moe import bytes_overlap

        _validate_output_buffer_metadata(output, x.shape, x.dtype, device)
        if any(bytes_overlap(output, t) for t in inputs if t is not None):
            raise RuntimeError("output overlaps a W4A8 MoE input")
    # Sorting zeroes output with vector stores. Preserve the public contract
    # for a contiguous but unaligned slice via a private aligned buffer.
    out = output if output.data_ptr() % 16 == 0 else torch.empty_like(x)
    # Use the caller's current stream for this invocation only.
    stream = current_stream_arg(device)
    num_xcds = get_num_xcds(device_index=device.index)
    target = act == "silu" and (h, i, ne, k) == (5120, 2304, 384, 6)
    if _use_compact(m, h, i, ne, k, target):
        _decode(
            x,
            topk_ids,
            topk_weights,
            expert_mask,
            w1,
            w2,
            m,
            e,
            stream,
            num_xcds,
            swiglu_limit,
            deterministic,
            out,
            h,
            i,
            ne,
            k,
            act,
            situ_beta if act == "situv2" else 1.0,
            situ_linear_beta if act == "situv2" else 1.0,
        )
        if out is not output:
            output.copy_(out)
        return

    from aiter.fused_moe import moe_sorting

    from .kernels.moe_2stage_a16wmix import flydsl_a16w4_gemm1, flydsl_a16w4_gemm2

    bm = 64 if target else _sorted_block(m * k, ne, h, i, e)
    # Each touched local expert needs at most bm - 1 padding rows.
    routes = m * k
    if deterministic and routes * h * 2 >= 2**32:
        raise ValueError("per-slot buffer exceeds 32-bit offsets")
    max_blocks = (routes + min(e, routes) * (bm - 1)) // bm
    max_rows = max_blocks * bm
    if max(m * h * 2, max_rows * i * 2) >= 2**32:
        raise ValueError("activation or intermediate exceeds 32-bit buffer offsets")
    a, b, c, d, sorted_out = moe_sorting(
        topk_ids,
        topk_weights,
        ne,
        h,
        x.dtype,
        bm,
        expert_mask=expert_mask,
        accumulate=not deterministic,
        output=out if not deterministic else None,
    )
    if not deterministic:
        out = sorted_out
    # Bound the grid and scratch without reading back the device count.
    if c.numel() > max_blocks:
        c = c[:max_blocks]
    sorted_size = c.numel() * bm
    # The two quantizations never overlap on the invocation stream. The
    # BF16 intermediate is dead after Q2, before any slot is written.
    q = x.new_empty(max(m * h, sorted_size * i), dtype=torch.float8_e4m3fnuz)
    scales = x.new_empty((max(m, sorted_size), 1), dtype=torch.float32)
    xq, xs = q[: m * h].view(m, h), scales[:m]
    if target and e <= 96 and expert_mask is not None:
        # Skip Q1 rows that cannot reach a local expert on this shard.
        from .kernels.moe_mxfp4_qrow import build_quant_rows
        from .kernels.tensor_shim import _run_compiled

        _run_compiled(
            build_quant_rows.lazy(h, False, (ne, k)),
            x.data_ptr(),
            xq.data_ptr(),
            xs.data_ptr(),
            topk_ids.data_ptr(),
            expert_mask.data_ptr(),
            m,
            m,
            stream,
        )
    else:
        dynamic_per_token_scaled_quant(xq, x, xs)
    scratch = x.new_empty(max(sorted_size * i, routes * h if deterministic else 0))
    z = scratch[: sorted_size * i].view(sorted_size, i)
    first, second = _launch_options(
        bm,
        m,
        target,
        deterministic,
        e,
        rows=routes / ne,
        hidden=h,
        intermediate=i,
    )
    common = {
        "sorted_expert_ids": c,
        "cumsum_tensor": d,
        "NE": e,
        "D_HIDDEN": h,
        "D_INTER": i,
        "topk": k,
        "tile_m": bm,
        "num_xcds": num_xcds,
        "stream": stream,
        "a_dtype": "fp8",
        "row_mode": "sorted",
    }
    flydsl_a16w4_gemm1(
        a_bf16=xq,
        a_scale=xs,
        w1_u8=w1.weight,
        w1_scale_u8=w1.base,
        w1_sref=w1.ref,
        fp8_subnormals=w1.subnormals,
        inter_sorted_bf16=z,
        m_indices=a,
        n_tokens=m,
        act="silu_clamped" if act == "silu" else act,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        **first,
        **common,
    )
    zq, zs = q[: sorted_size * i].view(sorted_size, i), scales[:sorted_size]
    if i == 2304:
        _quantize_routed(z, d, a, m, zq, zs, stream)
    else:
        dynamic_per_token_scaled_quant(zq, z, zs, num_rows=d)
    slots = scratch[: routes * h].view(routes, h) if deterministic else out
    flydsl_a16w4_gemm2(
        inter_sorted_bf16=zq,
        a_scale=zs,
        w2_u8=w2.weight,
        w2_scale_u8=w2.base,
        w2_sref=w2.ref,
        fp8_subnormals=w2.subnormals,
        sorted_token_ids=a,
        sorted_weights=b,
        flat_out=slots,
        epilog="reduce" if deterministic else "atomic",
        M_logical=m,
        max_sorted=sorted_size,
        **second,
        **common,
    )
    if deterministic:
        from .moe_kernels import _run_moe_reduction

        _run_moe_reduction(
            slots,
            out,
            m,
            k,
            h,
            expert_mask,
            topk_ids,
            stream=stream,
            streaming_loads=True,
        )
    if out is not output:
        output.copy_(out)
