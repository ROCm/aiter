"""Experimental Kimi TP4 Gluon MXFP4 routed experts (v2 dispatch: BM=16 decode / BM=64 prefill, fused FP4 router)."""

import torch
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view
from .routing_gluon import routing_sigmoid
from .variant_ops import moe_gemm_a4w4 as gemm
from .pack import pack


def kimi_block_m(n_tokens: int) -> int:
    """Empirical MI455X Kimi TP4 block_m policy: BM=16 decode (<=512), BM=64 prefill (>512).
    Avoids BM=32 (+83..101 us slower at 1707/1754 & intermittent W2 mismatches) and BM=128 (+137..224 us slower).
    """
    return 16 if n_tokens <= 512 else 64


def weight_views(t):
    a, b, c, d = t
    assert a.shape == (896, 1536, 1792) and b.shape == (896, 3584, 384)
    return dict(
        w13=moe_weight_decode_view(a),
        w2=moe_weight_decode_view(b),
        w13_scale=c.view(torch.uint8).transpose(-1, -2),
        w2_scale=d.view(torch.uint8).transpose(-1, -2),
    )


def w13(
    qs,
    w,
    route,
    mode=5,
    compact=True,
    pad=False,
    narrow=False,
    tile_mode=0,
    xcd_swizzle=None,
    allow_unsafe_pad=False,
    w_cache="",
):
    rd, gi, _ = route
    return gemm(
        qs[0],
        w["w13"],
        qs[1],
        w["w13_scale"],
        routing_data=rd,
        gather_indx=gi,
        swizzle_mx_scale="GFX1250_SCALE",
        preshuffle_weights=True,
        backend="gluon",
        out_dtype=torch.float32 if mode == 3 else torch.bfloat16,
        out_mx_quant=mode != 3,
        kimi_epilogue=mode,
        kimi_compact=compact,
        kimi_pad=pad,
        narrow_lane=narrow,
        kimi_tile_mode=tile_mode,
        xcd_swizzle_override=xcd_swizzle,
        allow_unsafe_kimi_pad=allow_unsafe_pad,
        w_cache=w_cache,
    )


def w2(qs, w, route, compact=True, tile_mode=0, buffer_store=False, xcd_swizzle=None):
    rd, _, si = route
    return gemm(
        qs[0],
        w["w2"],
        qs[1],
        w["w2_scale"],
        routing_data=rd,
        scatter_indx=si,
        gammas=rd.gate_scal,
        swizzle_mx_scale="GFX1250_SCALE",
        preshuffle_weights=True,
        backend="gluon",
        out_dtype=torch.bfloat16,
        kimi_compact=compact,
        kimi_tile_mode=tile_mode,
        w2_buffer_store=buffer_store,
        xcd_swizzle_override=xcd_swizzle,
    )


def route_from(logits, bias, hidden=None, block_m=None):
    bm = kimi_block_m(logits.shape[0]) if block_m is None else block_m
    if hidden is not None:
        return routing_sigmoid(
            logits,
            16,
            bias=bias,
            low_id_ties=True,
            block_m=bm,
            hidden=hidden,
            quant_format="fp4",
        )
    return routing_sigmoid(logits, 16, bias=bias, low_id_ties=True, block_m=bm)


def forward(
    x,
    logits,
    bias,
    w,
    mode=5,
    compact=True,
    tile_mode=0,
    buffer_store=False,
    block_m=None,
):
    bm = kimi_block_m(logits.shape[0]) if block_m is None else block_m
    tm = tile_mode
    if mode == 3:
        route = route_from(logits, bias, block_m=bm)
        qs = pack(x)
        y = pack(
            w13(qs, w, route, 3, compact=compact, tile_mode=tm), situ=True, native=False
        )
        return w2(y, w, route, compact=compact, tile_mode=tm, buffer_store=buffer_store)
    r = route_from(logits, bias, hidden=x, block_m=bm)
    y = w13(r[3:], w, r[:3], mode, compact=compact, tile_mode=tm)
    return w2(y, w, r[:3], compact=compact, tile_mode=tm, buffer_store=buffer_store)
