# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaNet prefill front end for gfx942: in_proj qkvz rows -> varlen causal
conv (width 4) + SiLU -> q/k/v split -> q/k L2 norm, in one pass.

Grid (2H + HV, rows). A workgroup runs 16 tokens of 8 neighbouring heads, so its reads
and writes are whole 2 KiB pieces of consecutive rows. (One head per workgroup reads a
256-byte column of 128 rows: the same bytes at about 2/3 of the bandwidth on MI308X.)
Grid x walks the (2H + HV) / 8 head groups of 16 tokens, then the next 16 tokens; a grid
row is one 128-token chunk of a sequence, the chunks flattened as in
CausalConvPrefillMetadata (sequence_ids / chunk_ids). Workgroups past the end of their
sequence exit.
Each thread owns 8 channels (one 16-byte vector) of the 16 tokens and keeps the 3-token
causal halo in registers. The 16 lanes of a token sit in one DPP row, so the per-token L2
norm is a DPP all-reduce without LDS.

Numerics: fp32 fused multiply-add over the 4 taps (the products are not rounded), SiLU,
then for q and k y * rsqrt(sum(y^2) + eps) (v_rsq_f32), rounded once to bf16 (nearest,
ties away from zero). The first workgroups of a sequence (token 0) read the initial conv
state (when has_initial_state) and write the final conv state (the raw inputs of the last
3 tokens); no other workgroup reads the state, and each thread writes the channels it
read, so the in-place update needs no barrier. Read and write slots may differ so a
prefix checkpoint can remain shared and read-only.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects.rocdl import rsq as _rocdl_rsq
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.dpp_utils import row16_sum_f32
from aiter.ops.flydsl.kernels.kernels_common import LOG2E
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
    sload_i32,
)

_D = 128
_OCT = 8  # channels per thread: one 16-byte vector
_LANES_PER_TOK = _D // _OCT  # 16, one DPP row
_HEADS = 8  # neighbouring heads per workgroup
_NT = _HEADS * _LANES_PER_TOK
_HALO = 3  # conv width - 1
_AHEAD = 4  # tokens between the load of a row and its first use
_TG = 16  # tokens per workgroup
CHUNK_TOKENS = 128  # tokens per grid row


def _pack8(vals, round_bias=0):
    """The high halves of 8 f32 values -> 4 x i32 of bf16, one v_perm_b32 per pair.
    ``round_bias=0x8000`` rounds to nearest (ties away from zero); without it the
    values must be bf16-exact."""
    b = fx.Vector.from_elements([vals[c] for c in range(_OCT)], fx.Float32)
    b = b.bitcast(fx.Int32)
    if const_expr(round_bias):
        b = b + fx.Int32(round_bias)
    words = [
        fx.Int32(fx.rocdl.perm_b32(b[c + 1], b[c], fx.Int32(0x07060302)))
        for c in range(0, _OCT, 2)
    ]
    return fx.Vector.from_elements(words, fx.Int32)


def _load8(view, unit_idx):
    """8 bf16 values at a 16-byte unit index, raw."""
    return fx.Vector(buf_copy_load(view, unit_idx, fx.BFloat16, _OCT))


def _silu8(x):
    """x / (1 + exp(-x)) on 8 f32 values.

    v_exp_f32 and v_rcp_f32 take about 4 times as long as other VALU ops, so 4 values
    share one reciprocal: 1/d0 = d1 * d2 * d3 / (d0 * d1 * d2 * d3). To keep the product
    in range, the exponential is scaled by 2^-31 and saturates at 1 (output clamp): below
    x = -21.5 the result is x * 2^-31 instead of x * exp(x). The q/k L2 norm divides by
    at least sqrt(eps) = 1e-3, so in a head whose norm is near 0 such a value comes out
    as up to x * 2^-31 * 1000 instead of about 0 (-4.7e-5 at x = -100)."""
    e = fx.exp2(
        fx.math.fma(
            x,
            fx.Vector.filled(_OCT, -LOG2E, fx.Float32),
            fx.Vector.filled(_OCT, -31.0, fx.Float32),
        ),
        fastmath="afn",
    )
    zero, one = fx.Float32(0.0), fx.Float32(1.0)
    e = [fx.math.clampf(e[c], zero, one) for c in range(_OCT)]
    d = fx.Vector.from_elements(e, fx.Float32) + fx.Float32(2.0**-31)
    out = []
    for q in range(0, _OCT, 4):
        lo, hi = d.shuffle(d, [q, q + 1]), d.shuffle(d, [q + 2, q + 3])
        # element-wise pairs (d0 d2, d1 d3): no lane swap, so no register moves
        p = lo * hi
        r = fx.Float32(fx.rocdl.rcp(T.f32, _raw(p[0] * p[1]))) * fx.Float32(2.0**-31)
        inv = fx.Vector.from_elements([p[1] * r, p[0] * r], fx.Float32)
        for i, other in enumerate((hi, lo)):
            xs = x.shuffle(x, [q + 2 * i, q + 2 * i + 1])
            ys = xs * other * inv
            out += [ys[0], ys[1]]
    return fx.Vector.from_elements(out, fx.Float32)


def create_gdn_prefill_front_kernel(
    num_k_heads: int, num_v_heads: int, l2_eps: float = 1e-6, flag_bytes: bool = False
):
    """``flag_bytes``: has_initial_state holds one byte per sequence (bool or uint8)
    instead of an int32, so callers pass a bool tensor without a conversion launch."""
    H, HV, D = num_k_heads, num_v_heads, _D
    if H % _HEADS or HV % _HEADS:
        raise ValueError(f"head counts must be multiples of {_HEADS}, got {H}/{HV}")
    NG = 2 * H + HV
    name = f"gdn_prefill_front_h{H}x{HV}_d{D}" + ("_b8" if flag_bytes else "")

    @flyc.kernel(name=name, known_block_size=[_NT, 1, 1])
    def kernel(
        x_mem: fx.Tensor,  # qkvz [T, >= (2H + HV)*D] bf16, rows 16-byte aligned
        conv_w_mem: fx.Tensor,  # [conv_dim, 4] bf16, contiguous
        conv_state_mem: fx.Tensor,  # [slots, conv_dim, 3] bf16, slot rows contiguous
        cache_idx_mem: fx.Tensor,  # int32 [N]: destination slots
        cache_idx_in_mem: fx.Tensor,  # int32 [N]: source slots (-1 = padding)
        has_init_mem: fx.Tensor,  # int32 [N], or bool/uint8 [N] with flag_bytes
        cu_mem: fx.Tensor,  # int32 [N + 1]
        seq_ids_mem: fx.Tensor,  # int32 [total_chunks]: sequence of each chunk
        chunk_ids_mem: fx.Tensor,  # int32 [total_chunks]: chunk index in its sequence
        q_mem: fx.Tensor,  # bf16 [T, H, D]
        k_mem: fx.Tensor,  # bf16 [T, H, D]
        v_mem: fx.Tensor,  # bf16 [T, HV, D]
        x_row_units: fx.Int32,  # qkvz row stride in 16-byte units
        conv_slot_bytes: fx.Int64,  # conv state slot stride in bytes
    ):
        # 16-byte views: one unit = 8 bf16 = 4 i32
        x = ptr_buf_tensor(x_mem, fx.BFloat16, unit_elems=_OCT)
        conv_w = ptr_buf_tensor(conv_w_mem, fx.BFloat16, unit_elems=_OCT)

        tid = fx.thread_idx.x
        oct_ = tid % fx.Int32(_LANES_PER_TOK)
        # grid x: the head groups of one 16-token group, then the next token group
        head0 = fx.block_idx.x % fx.Int32(NG // _HEADS) * fx.Int32(_HEADS)
        sub = fx.block_idx.x // fx.Int32(NG // _HEADS)
        head = head0 + tid // fx.Int32(_LANES_PER_TOK)
        seq = sload_i32(seq_ids_mem, fx.block_idx.y)
        chunk = sload_i32(chunk_ids_mem, fx.block_idx.y)
        start = sload_i32(cu_mem, seq)
        seqlen = sload_i32(cu_mem, seq + fx.Int32(1)) - start
        slot_out = sload_i32(cache_idx_mem, seq)
        slot_in = sload_i32(cache_idx_in_mem, seq)
        if fx.const_expr(flag_bytes):
            flags = ptr_buf_tensor(has_init_mem, fx.Uint8)
            has_init = fx.Uint8(flags[seq]).to(fx.Int32) != fx.Int32(0)
        else:
            has_init = sload_i32(has_init_mem, seq) != fx.Int32(0)
        tok0 = chunk * fx.Int32(CHUNK_TOKENS) + sub * fx.Int32(_TG)

        is_q = head0 < fx.Int32(H)
        is_qk = head0 < fx.Int32(2 * H)
        # the output this workgroup writes, its row stride and my unit in a row
        out = ptr_buf_tensor(
            is_q.select(
                buf_base_i64(q_mem),
                is_qk.select(buf_base_i64(k_mem), buf_base_i64(v_mem)),
            ),
            fx.Int32,
            unit_elems=4,
        )
        out_row = is_qk.select(fx.Int32(H * D // _OCT), fx.Int32(HV * D // _OCT))
        first_head = is_q.select(
            fx.Int32(0), is_qk.select(fx.Int32(H), fx.Int32(2 * H))
        )
        out_u = (head - first_head) * fx.Int32(D // _OCT) + oct_
        ch_u = head * fx.Int32(D // _OCT) + oct_  # my 8 channels, in 16-byte units

        if (tok0 < seqlen) & (slot_in >= fx.Int32(0)):
            # conv taps of my 8 channels, w[c*4 + j] in 4 units, by tap
            wv = []
            for i in range_constexpr(4):
                u = _load8(conv_w, ch_u * fx.Int32(4) + fx.Int32(i))
                wv += [u[c] for c in range(_OCT)]
            taps = [
                fx.Vector.from_elements(wv[j::4], fx.BFloat16).to(fx.Float32)
                for j in range(4)
            ]

            def init_rows():
                """The 3 rows before the sequence, s[c*3 + k] in 3 units: the source
                slot, or zeros without an initial state."""
                cs = ptr_buf_tensor(
                    buf_base_i64(conv_state_mem) + fx.Int64(slot_in) * conv_slot_bytes,
                    fx.BFloat16,
                    unit_elems=_OCT,
                )
                sv = []
                for i in range_constexpr(_HALO):
                    u = _load8(cs, ch_u * fx.Int32(3) + fx.Int32(i)).to(fx.Float32)
                    sv += [has_init.select(u[c], fx.Float32(0.0)) for c in range(_OCT)]
                return [sv[k::3] for k in range(_HALO)]

            seq_row = start * x_row_units  # the sequence's first row
            last_row = seq_row + (seqlen - fx.Int32(1)) * x_row_units

            row0 = seq_row + (tok0 - fx.Int32(_HALO)) * x_row_units

            def load_row(r):
                # rows past the sequence are read clamped and never stored
                row = fx.min(row0 + fx.Int32(r) * x_row_units, last_row)
                if const_expr(r < _HALO):
                    row = fx.max(row, seq_row)
                return _load8(x, row + ch_u)

            # rolling window: a wave holds a few raw rows instead of all _TG + 3
            rows = [load_row(r) for r in range(_HALO + _AHEAD)]
            h0, h1, h2 = (rows[r].to(fx.Float32) for r in range(_HALO))
            if tok0 == fx.Int32(0):
                i0, i1, i2 = init_rows()
                h0 = fx.Vector.from_elements(i0, fx.Float32)
                h1 = fx.Vector.from_elements(i1, fx.Float32)
                h2 = fx.Vector.from_elements(i2, fx.Float32)
            win = [h0, h1, h2]
            for t in range_constexpr(_TG):
                if const_expr(t + _AHEAD < _TG):
                    rows.append(load_row(t + _AHEAD + _HALO))
                win.append(rows[t + _HALO].to(fx.Float32))
                y = win[t] * taps[0]
                for j in range_constexpr(1, 4):
                    y = fx.math.fma(win[t + j], taps[j], y)
                y = _silu8(y)
                if is_qk:
                    pairs = [y.shuffle(y, [c, c + 1]) for c in range(0, _OCT, 2)]
                    ss = pairs[0] * pairs[0]
                    for p in pairs[1:]:
                        ss = fx.math.fma(p, p, ss)
                    ss = row16_sum_f32(ss[0] + ss[1]) + fx.Float32(l2_eps)
                    y = y * fx.Float32(_rocdl_rsq(T.f32, _raw(ss)))
                ovec = _pack8(y, 0x8000)
                tok = tok0 + fx.Int32(t)
                if tok < seqlen:
                    out_unit = (start + tok) * out_row + out_u
                    buf_copy_store(out, out_unit, ovec, fx.Int32, 4)

            # Final conv state, by the workgroups of the sequence's first token group.
            # Only they read the initial state above, so the in-place update needs no
            # barrier.
            if (tok0 == fx.Int32(0)) & (slot_out >= fx.Int32(0)):
                news = []
                tail = []
                init = init_rows()
                for k3 in range_constexpr(3):
                    ri = seqlen - fx.Int32(3 - k3)
                    rc = (ri < fx.Int32(0)).select(fx.Int32(0), ri)
                    vals = _load8(x, seq_row + rc * x_row_units + ch_u).to(fx.Float32)
                    tail.append((ri, vals))
                for c in range_constexpr(_OCT):
                    for k3 in range_constexpr(3):
                        ri, vals = tail[k3]
                        # a sequence shorter than 3 tokens keeps part of its state
                        old = (ri == fx.Int32(-3)).select(
                            init[0][c],
                            (ri == fx.Int32(-2)).select(init[1][c], init[2][c]),
                        )
                        news.append((ri < fx.Int32(0)).select(old, vals[c]))
                cs_out = ptr_buf_tensor(
                    buf_base_i64(conv_state_mem) + fx.Int64(slot_out) * conv_slot_bytes,
                    fx.Int32,
                    unit_elems=4,
                )
                for i in range_constexpr(3):
                    buf_copy_store(
                        cs_out,
                        ch_u * fx.Int32(3) + fx.Int32(i),
                        _pack8(news[i * _OCT : (i + 1) * _OCT]),
                        fx.Int32,
                        4,
                    )

    @flyc.jit
    def launch(
        x_mem: fx.Tensor,
        conv_w_mem: fx.Tensor,
        conv_state_mem: fx.Tensor,
        cache_idx_mem: fx.Tensor,
        cache_idx_in_mem: fx.Tensor,
        has_init_mem: fx.Tensor,
        cu_mem: fx.Tensor,
        seq_ids_mem: fx.Tensor,
        chunk_ids_mem: fx.Tensor,
        q_mem: fx.Tensor,
        k_mem: fx.Tensor,
        v_mem: fx.Tensor,
        x_row_units: fx.Int32,
        conv_slot_bytes: fx.Int64,
        total_chunks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            x_mem,
            conv_w_mem,
            conv_state_mem,
            cache_idx_mem,
            cache_idx_in_mem,
            has_init_mem,
            cu_mem,
            seq_ids_mem,
            chunk_ids_mem,
            q_mem,
            k_mem,
            v_mem,
            x_row_units,
            conv_slot_bytes,
        ).launch(grid=(NG, total_chunks, 1), block=(_NT, 1, 1), stream=stream)

    launch.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": True,
            "amdgpu-kernarg-preload-count": 16,
        }
    }
    return launch


__all__ = ["CHUNK_TOKENS", "create_gdn_prefill_front_kernel"]
