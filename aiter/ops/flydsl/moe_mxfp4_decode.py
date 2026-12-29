# SPDX-License-Identifier: MIT
"""Compact W4A8 MoE workspace and multi-kernel launch for gfx942."""

from functools import cache, lru_cache

import torch

from aiter.aot.flydsl.aot_launch import aot_factory

from .moe_mxfp4_config import _compact_block, _decode_tiles, _single_sum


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


@aot_factory("moe_mxfp4_decode")
@cache
def _build_decode(xcds, e, stop, masked, sub13, sub2, deterministic, h, i, ne, k, act):
    """One compiled host launch for all decode stages, preserving stream order."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from .kernels.moe_2stage_a16wmix.gemm1 import compile_gemm1_a16w4_port
    from .kernels.moe_2stage_a16wmix.gemm2 import compile_gemm2_a16w4_port
    from .kernels.moe_2stage_a16wmix.single_sum import compile_single_sum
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


def _decode(
    stop,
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
