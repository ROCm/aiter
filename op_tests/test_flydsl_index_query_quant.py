# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused index-query RoPE + FP8 quant + head-weight fold (FlyDSL, gfx1250).

Checks ``aiter.ops.flydsl.index_query_quant`` against a torch reference and
against the three launches the DeepSeek-V4.1 indexer runs today
(``rope_cached_positions_fwd_inplace`` + ``dynamic_per_token_scaled_quant`` +
ATOM's triton ``scale_indexer_weights``), bit for bit, and times both.

ATOM is optional: with it importable (``PYTHONPATH`` holding an ATOM checkout),
the baseline folds the weights with its triton kernel; without it, with torch
(correctness only, that candidate's time then includes torch launches).
"""

import argparse
import itertools

import aiter
import pandas as pd
import torch
from aiter import dtypes, rope_cached_positions_fwd_inplace
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.quant import dynamic_per_token_scaled_quant
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
MAX_POS = 65536

try:  # ATOM's triton fold (the original third launch); optional.
    from atom.model_ops.v4_kernels.indexer_weights import scale_indexer_weights
except Exception:  # noqa: BLE001
    scale_indexer_weights = None


def make_inputs(tokens, heads, head_dim, rope_dim, w_dtype, pos_dtype, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    query = torch.randn(tokens, heads, head_dim, generator=gen) * 2.0
    # a few large rows, so the amax and the clamp see outliers
    query[::7, ::5, 3] *= 40.0
    query = query.to(dtypes.bf16)
    weights = torch.randn(tokens, heads, generator=gen).to(w_dtype)
    angles = torch.outer(
        torch.arange(MAX_POS, dtype=torch.float32),
        1.0 / (10000.0 ** (torch.arange(0, rope_dim, 2) / rope_dim)),
    )
    cos = angles.cos().to(dtypes.bf16)
    sin = angles.sin().to(dtypes.bf16)
    positions = torch.randint(0, MAX_POS, (tokens,), generator=gen).to(pos_dtype)
    return query, weights, cos, sin, positions


def run_torch(query, weights, cos, sin, positions, weights_scale):
    """Reference: fp32 GPT-J RoPE rounded to bf16, per-row e4m3 quant, fold."""
    rope_dim = cos.shape[-1] * 2
    x = query.float()
    tail = x[..., -rope_dim:].unflatten(-1, (-1, 2))
    c = cos[positions.long()].float()[:, None, :]
    s = sin[positions.long()].float()[:, None, :]
    x0, x1 = tail[..., 0], tail[..., 1]
    rot = torch.stack((x0 * c - x1 * s, x1 * c + x0 * s), -1).flatten(-2)
    x[..., -rope_dim:] = rot.to(dtypes.bf16).float()
    amax = x.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    scale = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    q8 = (x * (1.0 / scale)).clamp(-448.0, 448.0).to(dtypes.fp8)
    w = weights.float() * scale[..., 0] * weights_scale
    return q8, w, scale


def run_aiter_3launch(query, weights, cos, sin, positions, weights_scale):
    """The indexer's FP8 query path today: in-place RoPE, quant, triton fold."""
    tokens, heads, head_dim = query.shape
    rope_dim = cos.shape[-1] * 2
    rope_cached_positions_fwd_inplace(
        query[..., -rope_dim:].view(1, tokens, heads, rope_dim),
        cos[:, None, None, :],
        sin[:, None, None, :],
        positions.to(torch.int64).view(1, -1),
        1,  # GPT-J
        reuse_freqs_front_part=True,
        nope_first=False,
    )
    rows = query.view(-1, head_dim)
    q8 = torch.empty_like(rows, dtype=dtypes.fp8)
    scale = torch.empty(rows.shape[0], 1, dtype=torch.float32)
    dynamic_per_token_scaled_quant(q8, rows, scale)
    scale = scale.view(tokens, heads, 1)
    if scale_indexer_weights is not None:
        w = scale_indexer_weights(weights.contiguous(), scale, weights_scale)
    else:
        w = weights.float() * scale[..., 0] * weights_scale
    return q8.view_as(query), w, scale


def run_flydsl(query, weights, cos, sin, positions, weights_scale):
    from aiter.ops.flydsl.index_query_quant import index_query_quant

    return index_query_quant(query, weights, cos, sin, positions, weights_scale)


def _bits_mismatch(a, b):
    return (a.view(torch.uint8) != b.view(torch.uint8)).float().mean().item()


@benchmark()
def test_index_query_quant(tokens, heads, head_dim, rope_dim, w_dtype, pos_dtype):
    weights_scale = head_dim**-0.5 * heads**-0.5
    query, weights, cos, sin, positions = make_inputs(
        tokens, heads, head_dim, rope_dim, w_dtype, pos_dtype
    )
    args = (weights, cos, sin, positions, weights_scale)
    ref_q8, ref_w, ref_s = run_torch(query, *args)

    candidates = {
        "aiter_3launch": lambda: run_aiter_3launch(query.clone(), *args),
        "flydsl": lambda: run_flydsl(query, *args),
    }
    query_in = query.clone()
    nbytes = tokens * heads * (head_dim * 3 + weights.element_size() + 8)
    # RoPE (3 per rotated dim), amax + scale + clamp (4 per dim), weight fold (2)
    flops = tokens * heads * (3 * rope_dim + 4 * head_dim + 2)

    ret = {"gfx": get_gfx_runtime(), "atom_fold": scale_indexer_weights is not None}
    for name, fn in candidates.items():
        q8, w, s = fn()
        q_err = _bits_mismatch(q8, ref_q8)
        checkAllclose(
            ref_q8.float(), q8.float(), rtol=0, atol=0, msg=f"{name}: q_fp8"
        )
        checkAllclose(ref_s, s.view_as(ref_s), rtol=0, atol=0, msg=f"{name}: scale")
        checkAllclose(ref_w, w, rtol=0, atol=0, msg=f"{name}: weights")
        assert q_err == 0, f"{name}: {q_err:.3%} of fp8 bytes differ"
        assert torch.equal(s.view_as(ref_s), ref_s), f"{name}: scale mismatch"
        assert torch.equal(w, ref_w), f"{name}: weights mismatch"
        if name == "flydsl":
            assert torch.equal(query, query_in), "flydsl must not modify query"

        # Time the launches only: the baseline rotates in place, on a copy made
        # once (re-rotating does not change its cost).
        if name == "aiter_3launch":
            q_work = query.clone()
            _, us = run_perftest(run_aiter_3launch, q_work, *args)
        else:
            _, us = run_perftest(run_flydsl, query, *args)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = q_err
    return ret


def test_edge_cases():
    """T = 0, a head count not a multiple of the block's heads, strided query."""
    from aiter.ops.flydsl.index_query_quant import index_query_quant

    q, w, c, s, p = make_inputs(0, 32, 128, 64, dtypes.bf16, torch.int64)
    q8, wo, so = index_query_quant(q, w, c, s, p, 0.5)
    assert q8.shape == (0, 32, 128) and wo.shape == (0, 32) and so.shape == (0, 32, 1)

    # Partial head blocks, into caller buffers one token longer filled with a
    # sentinel: a write past the last head of the last token would land there.
    tokens = 37
    for heads in (8, 20, 33):
        q, w, c, s, p = make_inputs(tokens, heads, 128, 64, dtypes.fp32, torch.int32, 1)
        ref = run_torch(q, w, c, s, p, 0.25)
        q8_buf = torch.full((tokens + 1, heads, 128), 0x5A, dtype=torch.uint8)
        w_buf = torch.full((tokens + 1, heads), 7.0)
        s_buf = torch.full((tokens + 1, heads, 1), 7.0)
        out = index_query_quant(
            q,
            w,
            c,
            s,
            p,
            0.25,
            q_out=q8_buf[:tokens].view(dtypes.fp8),
            weights_out=w_buf[:tokens],
            scale_out=s_buf[:tokens],
        )
        assert _bits_mismatch(out[0], ref[0]) == 0, f"heads={heads}: q_fp8"
        assert torch.equal(out[1], ref[1]), f"heads={heads}: weights"
        assert torch.equal(out[2], ref[2]), f"heads={heads}: scale"
        assert (q8_buf[tokens] == 0x5A).all(), f"heads={heads}: q_fp8 overrun"
        assert (w_buf[tokens] == 7.0).all() and (s_buf[tokens] == 7.0).all(), (
            f"heads={heads}: weights/scale overrun"
        )

    # query a [T, H, D] slice of a wider [T, H, D + 64] tensor's token rows
    q, w, c, s, p = make_inputs(129, 32, 128, 64, dtypes.bf16, torch.int64, 2)
    wide = torch.zeros(129, 33, 128, dtype=dtypes.bf16)
    wide[:, :32] = q
    w_wide = torch.zeros(129, 40, dtype=dtypes.bf16)
    w_wide[:, :32] = w
    ref = run_torch(q, w, c, s, p, 0.125)
    out = index_query_quant(wide[:, :32], w_wide[:, :32], c, s, p, 0.125)
    assert _bits_mismatch(out[0], ref[0]) == 0, "strided: q_fp8"
    assert torch.equal(out[1], ref[1]) and torch.equal(out[2], ref[2]), "strided"
    aiter.logger.info("index_query_quant edge cases passed")


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "index_query_quant unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused index-query RoPE + FP8 quant + weight fold",
    )
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        # DeepSeek-V4.1 EP4 on MI455X: decode 1..512, prefill chunks up to 16384
        default=[1, 8, 64, 512, 2048, 8192, 16384],
    )
    parser.add_argument("--heads", type=int, nargs="*", default=[32])
    parser.add_argument("--head_dim", type=int, nargs="*", default=[128])
    parser.add_argument("--rope_dim", type=int, nargs="*", default=[64])
    parser.add_argument(
        "-w", "--w_dtype", type=dtypes.str2Dtype, nargs="*", default=[dtypes.bf16]
    )
    parser.add_argument(
        "-p",
        "--pos_dtype",
        type=lambda s: getattr(torch, s),
        nargs="*",
        default=[torch.int64],
    )
    args = parser.parse_args()

    test_edge_cases()
    df = []
    for w_dtype, pos_dtype, heads, head_dim, rope_dim, tokens in itertools.product(
        args.w_dtype,
        args.pos_dtype,
        args.heads,
        args.head_dim,
        args.rope_dim,
        args.tokens,
    ):
        df.append(
            test_index_query_quant(
                tokens, heads, head_dim, rope_dim, w_dtype, pos_dtype
            )
        )
    df = pd.DataFrame(df)
    aiter.logger.info(
        "index_query_quant summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
