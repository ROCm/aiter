# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Run on gfx1250:

python op_tests/test_mla_nvfp4_prefill_update_cache.py
python op_tests/test_mla_nvfp4_prefill_update_cache.py -s 12288,12 -p 200001

mla_nvfp4_prefill_update_cache against a numpy reference of the NVFP4 MLA
page64 cache write (E4M3 block scales over the gain 89.6, E2M1 codes, the N16
AUX layout, and the flush-to-zero of the HIP producers), byte for byte.

The sweep is DeepSeek-R1 MLPerf prefill steps as ATOM issues them: up to 12288
tokens per rank in 100..1650-token requests, a contiguous k_nope and a k_rope
sliced out of the [N, 576] latent, a gather that repeats each tile's last token
past its valid rows, and pages anywhere in a pool of up to 200001 pages per
layer (byte offsets past 2**31). The cache planes start as random bytes, so an
unwritten byte fails the check. A second table runs the edge cases.
"""

import argparse
import itertools

import numpy as np
import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.mla_nvfp4 import mla_nvfp4_prefill_update_cache
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx1250"]
NOPE, ROPE, TILE, DIM = 512, 64, 16, 576
NOPE_PAGE_BYTES, AUX_PAGE_BYTES = 16384, 8192
GAIN = np.float32(89.6)
F4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
F4S = np.concatenate((F4, -F4))
TINY = np.float32(2.0**-126)


def _e4(c):
    c = np.asarray(c, np.uint8)
    e, m = (c >> 3).astype(np.int32), (c & 7).astype(np.float32)
    return np.where(e == 0, m / 512, (1 + m / 8) * np.exp2(e - 7)).astype(np.float32)


S8 = _e4(np.arange(127))


def _nearest(x, table):
    hi = np.searchsorted(table, x).clip(0, len(table) - 1)
    lo = (hi - 1).clip(0)
    a, b = x - table[lo], table[hi] - x
    return np.where((a < b) | ((a == b) & ((lo & 1) == 0)), lo, hi).astype(np.uint8)


def _ftz(x):
    """Subnormals to a zero of the same sign, as the producers' build does."""
    return np.where(np.abs(x) < TINY, np.copysign(np.float32(0), x), x).astype(
        np.float32
    )


def _quant(x, ideal):
    """Blocks of 16 along the last axis of flushed fp32 ``x``: E2M1 codes and
    the E4M3 scale code. ``ideal`` codes over amax / 6 (a divisor that flushes
    to 0 gives the producer's codes for Inf, 6, and NaN, 8), else over the
    rounded scale."""
    am = np.abs(x).max(axis=-1)
    div = np.where(am == 0, np.float32(1), _ftz(am / np.float32(6)))
    sf = _nearest(np.clip(GAIN * div, 1 / 512, 448).astype(np.float32), S8)
    if not ideal:
        div = S8[sf] / GAIN
    sign = np.signbit(x).astype(np.uint8) << 3
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.abs(x) / div[..., None]
    code = _nearest(np.where(np.isfinite(q), q, 0), F4) | sign
    zero = (div == 0)[..., None]
    code = np.where(zero, np.where(np.abs(x) > 0, 6 | sign, 8), code)
    return code.astype(np.uint8), sf


def _pack4(c):
    return c[..., ::2] | (c[..., 1::2] << 4)


def _bricks(b):
    """[T, 16 rows, 16 * k bytes] -> [T, k bricks, 16 rows, 16 bytes]."""
    t, rows, n = b.shape
    return b.reshape(t, rows, n // 16, 16).transpose(0, 2, 1, 3)


def run_reference(latent, gather, valid):
    """The bytes of each tile: NoPE ``[T, 4096]`` and AUX ``[T, 2048]``, from
    fp32 ``latent [N, 576]``, ``gather [T * 16]`` and ``valid [T]`` (numpy)."""
    t = valid.shape[0]
    live = np.arange(TILE)[None, :] < valid[:, None]
    rows = gather.reshape(t, TILE)
    # A row whose index is outside the latent is not read, as one past valid.
    live &= (rows >= 0) & (rows < latent.shape[0])
    rows = np.where(live, rows, 0)
    x = _ftz(np.where(live[..., None], latent[rows], 0))
    # NoPE: one scale per 16 rows x 16 channels.
    blocks = x[..., :NOPE].reshape(t, TILE, NOPE // 16, 16).transpose(0, 2, 1, 3)
    codes, sf = _quant(blocks.reshape(t, NOPE // 16, 256), True)
    codes = codes.reshape(t, NOPE // 16, TILE, 16).transpose(0, 2, 1, 3)
    codes = np.where(live[..., None, None], codes, 0).reshape(t, TILE, NOPE)
    nope = _bricks(_pack4(codes)).reshape(t, 4096)
    nope_sf = np.where(live[..., None], sf[:, None, :], 127).astype(np.uint8)
    # RoPE: per row, a base and a residual, each with block16 scales.
    rope = x[..., NOPE:].reshape(t, TILE, ROPE // 16, 16)
    bc, bs = _quant(rope, False)
    res = _ftz(rope - F4S[bc] * S8[bs][..., None] / GAIN)
    ec, es = _quant(res, False)
    bc = np.where(live[..., None, None], bc, 0).reshape(t, TILE, ROPE)
    ec = np.where(live[..., None, None], ec, 0).reshape(t, TILE, ROPE)
    rope_sf = np.concatenate((bs, es), axis=-1)
    rope_sf = np.where(live[..., None], rope_sf, 127).astype(np.uint8)
    aux = np.full((t, 8, TILE, 16), 127, np.uint8)
    aux[:, 0:2] = _bricks(_pack4(bc))
    aux[:, 2:4] = _bricks(_pack4(ec))
    aux[:, 4:6] = _bricks(nope_sf)
    aux[:, 6, :, :8] = rope_sf
    return nope, aux.reshape(t, 2048)


def make_step(lengths, pages, gather_dtype=torch.int64, seed=0):
    """A prefill step as ATOM plans it: requests of ``lengths`` tokens back to
    back, each paged by its own random pages of a ``pages``-page pool, a gather
    that repeats each tile's last token past its valid rows, and random cache
    bytes. Returns the op's arguments."""
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    total = int(sum(lengths))
    # Heavy-tailed channels, zeros and negative zeros, as in a real latent.
    scale = torch.exp(
        torch.randn(DIM, dtype=torch.float32, device="cuda", generator=gen) * 2
    )
    latent = (
        torch.randn((total, DIM), dtype=torch.float32, device="cuda", generator=gen)
        * scale
    )
    latent = latent.to(torch.bfloat16)
    latent[:, :NOPE:37] = 0
    latent[:, NOPE + 5 :: 17] = -0.0
    free = rng.permutation(pages)
    gather, page_ids, tile_ids, valid = [], [], [], []
    t0 = used = 0
    for n in lengths:
        n = int(n)
        table = free[used : used + -(-n // 64)]
        used += table.size
        offs = np.arange(0, n, TILE)
        idx = t0 + offs[:, None] + np.arange(TILE)[None, :]
        gather.append(np.minimum(idx, t0 + n - 1).reshape(-1))
        page_ids.append(table[offs // 64])
        tile_ids.append((offs % 64) // TILE)
        valid.append(np.minimum(TILE, n - offs))
        t0 += n

    def dev(parts, dtype):
        return torch.from_numpy(np.concatenate(parts)).to("cuda", dtype)

    return {
        # ATOM passes the normalized NoPE as its own tensor and the roped RoPE
        # as a slice of the [N, 576] latent.
        "k_nope": latent[:, :NOPE].contiguous(),
        "k_rope": latent[:, NOPE:],
        "gather": dev(gather, gather_dtype),
        "page_ids": dev(page_ids, torch.int32),
        "tile_ids": dev(tile_ids, torch.int32),
        "valid_tokens": dev(valid, torch.int32),
        "kv_nope": torch.randint(
            0,
            256,
            (pages, NOPE_PAGE_BYTES),
            dtype=torch.uint8,
            generator=gen,
            device="cuda",
        ),
        "kv_aux": torch.randint(
            0,
            256,
            (pages, AUX_PAGE_BYTES),
            dtype=torch.uint8,
            generator=gen,
            device="cuda",
        ),
    }


def _call(a):
    mla_nvfp4_prefill_update_cache(
        a["k_nope"],
        a["k_rope"],
        a["gather"],
        a["page_ids"],
        a["tile_ids"],
        a["valid_tokens"],
        a["kv_nope"],
        a["kv_aux"],
    )


def _expected(a):
    """The cache planes after the op: the input bytes, with each written tile
    replaced by the reference's bytes."""
    latent = torch.cat((a["k_nope"], a["k_rope"]), dim=-1).float().cpu().numpy()
    ok = (a["page_ids"] >= 0) & (a["page_ids"] < a["kv_nope"].shape[0])
    tiles = ok.nonzero().reshape(-1)
    gather = a["gather"].view(-1, TILE)[tiles].reshape(-1).long().cpu().numpy()
    nope, aux = run_reference(latent, gather, a["valid_tokens"][tiles].cpu().numpy())
    exp_nope, exp_aux = a["kv_nope"].clone(), a["kv_aux"].clone()
    page = a["page_ids"][tiles].long()
    tile = a["tile_ids"][tiles].long()
    exp_nope.view(-1, 4, 4096)[page, tile] = torch.from_numpy(nope).cuda()
    exp_aux.view(-1, 4, 2048)[page, tile] = torch.from_numpy(aux).cuda()
    return exp_nope, exp_aux, page, tile


def _check(a, expected, name):
    """Every byte of both planes, and checkAllclose on the written tiles."""
    exp_nope, exp_aux, page, tile = expected
    written = torch.cat(
        (
            a["kv_nope"].view(-1, 4, 4096)[page, tile],
            a["kv_aux"].view(-1, 4, 2048)[page, tile],
        ),
        dim=-1,
    )
    want = torch.cat(
        (exp_nope.view(-1, 4, 4096)[page, tile], exp_aux.view(-1, 4, 2048)[page, tile]),
        dim=-1,
    )
    err = (
        checkAllclose(
            want.to(dtypes.fp32), written.to(dtypes.fp32), rtol=0, atol=0, msg=name
        )
        if want.numel()
        else 0
    )
    assert err == 0, f"{name}: {err:.2%} of the written bytes differ"
    bad = int((a["kv_nope"] != exp_nope).sum()) + int((a["kv_aux"] != exp_aux).sum())
    assert bad == 0, f"{name}: {bad} cache bytes differ (written or untouched)"
    return err


def _requests(tokens, requests, seed):
    """``requests`` lengths of 100..1650 tokens (MLPerf DSR1 prompts) summing
    to ``tokens``, or one request when it is shorter."""
    if requests == 1:
        return [tokens]
    rng = np.random.default_rng(seed)
    n = rng.integers(100, 1651, requests).astype(np.float64)
    n = np.maximum(1, (n * tokens / n.sum()).astype(int))
    n[-1] += tokens - n.sum()
    return n.tolist()


@benchmark()
def test_prefill_update_cache(tokens, requests, pages, gather):
    a = make_step(
        _requests(tokens, requests, tokens + requests),
        pages,
        getattr(torch, gather),
        seed=tokens + pages,
    )
    expected = _expected(a)
    candidates = {"hip": lambda: _call(a)}
    t = a["page_ids"].numel()
    # Each written element: one scale division and one rounding; RoPE twice.
    flops = 2 * t * TILE * (NOPE + 2 * ROPE)
    nbytes = tokens * DIM * a["k_nope"].element_size() + t * (4096 + 2048)
    ret = {"gfx": get_gfx_runtime(), "tiles": t}
    for name, fn in candidates.items():
        _, us = run_perftest(fn)
        err = _check(a, expected, f"{name}: tokens={tokens} pages={pages}")
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def _edge_inputs(case):
    tiny = torch.tensor(
        [0.0, 2.0**-126, -(2.0**-126), 2.0**-130, 2.0**-133, -(2.0**-127)],
        dtype=torch.float32,
        device="cuda",
    ).to(torch.bfloat16)
    if case == "tiny_blocks":
        a = make_step([48], 8, seed=8)
        a["k_nope"][:16, :16] = 0
        a["k_nope"][3, 5] = tiny[1]
        a["k_nope"][:16, 16:32] = tiny[torch.arange(256, device="cuda") % 6].view(
            16, 16
        )
        a["k_nope"][16:32, 32:48] = tiny[3]
        a["k_nope"][32:48, 64:80] = tiny[1] * 3
        a["k_rope"][:8] = tiny[torch.arange(8 * ROPE, device="cuda") % 6].view(8, ROPE)
        a["k_rope"][8:12] = tiny[3]
    elif case == "tiny_partial_tiles":
        a = make_step([5, 21], 8, seed=9)
        a["k_nope"][:5, :16] = 0
        a["k_nope"][2, 7] = 2.0**-126
        a["k_nope"][21:26, 32:64] = -(2.0**-126)
    elif case == "empty_and_skipped_tiles":
        a = make_step([16, 5, 40], 8, seed=3)
        a["valid_tokens"][1] = 0
        a["page_ids"][2] = -1
    elif case == "nan_past_valid":
        a = make_step([7, 33], 8, seed=4)
        nan = torch.full((1, DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
        latent = torch.cat((torch.cat((a["k_nope"], a["k_rope"]), dim=-1), nan))
        a["k_nope"], a["k_rope"] = latent[:, :NOPE], latent[:, NOPE:]
        past = torch.arange(TILE, device="cuda")[None, :] >= a["valid_tokens"][:, None]
        a["gather"].view(-1, TILE)[past] = latent.shape[0] - 1
    elif case == "int32_gather":
        a = make_step([130, 1, 257], 16, gather_dtype=torch.int32, seed=5)
    elif case == "gather_out_of_range":
        # Tiles: [16] | [16, 4] | [16, 16, 1] valid rows.
        a = make_step([16, 20, 33], 8, seed=13)
        n = a["k_nope"].shape[0]
        g = a["gather"].view(-1, TILE)
        # Valid rows outside the latent: not read, written as rows past valid.
        g[0, 3] = n
        g[3, 0] = -1
        g[4, 15] = n + 7
        # Rows past valid are not read whatever their index.
        g[2, 10] = n + 100
        g[5, 7] = -5
    elif case == "empty_plan":
        a = make_step([5], 4, seed=6)
        for k in ("gather", "page_ids", "tile_ids", "valid_tokens"):
            a[k] = a[k][:0]
    else:
        raise ValueError(case)
    return a


@benchmark()
def test_edge_case(case):
    a = _edge_inputs(case)
    expected = _expected(a)
    _, us = run_perftest(lambda: _call(a))
    err = _check(a, expected, case)
    return {"gfx": get_gfx_runtime(), "hip us": us, "hip err": err}


@benchmark()
def test_graph_replay(tokens):
    a = make_step(_requests(tokens, 4, tokens), 512, seed=11)
    _call(a)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(a)
    fresh = make_step(_requests(tokens, 4, tokens), 512, seed=12)
    a["k_nope"].copy_(fresh["k_nope"])
    a["k_rope"].copy_(fresh["k_rope"])
    expected = _expected(a)
    graph.replay()
    err = _check(a, expected, f"graph replay tokens={tokens}")
    return {"gfx": get_gfx_runtime(), "hip err": err}


def _bad_inputs():
    """Inputs the op must refuse: dtype, shape, stride, plan length, device."""
    return {
        "fp32 k_nope": lambda d: d.update(k_nope=d["k_nope"].float()),
        "narrow k_rope": lambda d: d.update(k_rope=d["k_rope"][:, :32]),
        "row mismatch": lambda d: d.update(k_nope=d["k_nope"][:-1]),
        "column-major k_nope": lambda d: d.update(
            k_nope=d["k_nope"].t().contiguous().t()
        ),
        "short gather": lambda d: d.update(gather=d["gather"][:-1]),
        "2-D gather": lambda d: d.update(gather=d["gather"].view(-1, TILE)),
        "int64 page_ids": lambda d: d.update(page_ids=d["page_ids"].long()),
        "short tile_ids": lambda d: d.update(tile_ids=d["tile_ids"][:-1]),
        "strided valid": lambda d: d.update(
            valid_tokens=d["valid_tokens"].repeat_interleave(2)[::2]
        ),
        "narrow kv_aux": lambda d: d.update(kv_aux=d["kv_aux"][:, :4096]),
        "int8 kv_nope": lambda d: d.update(kv_nope=d["kv_nope"].view(torch.int8)),
        "cpu k_nope": lambda d: d.update(k_nope=d["k_nope"].cpu()),
    }


def check_contracts():
    for name, change in _bad_inputs().items():
        a = make_step([20], 4, seed=7)
        change(a)
        try:
            _call(a)
        except (RuntimeError, ValueError):
            continue
        raise AssertionError(f"the op accepted {name}")


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "mla_nvfp4_prefill_update_cache unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="NVFP4 MLA prefill cache write",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(12288, 12), (8192, 8), (4096, 4), (1024, 1), (256, 1), (16, 1)],
        help="prefill step: tokens,requests (DSR1 MLPerf: up to 12288 tokens "
        "per rank in 100..1650-token requests)\n  e.g.: -s 12288,12",
    )
    parser.add_argument(
        "-p",
        "--pages",
        type=int,
        nargs="*",
        default=[4096, 200001],
        help="pages per layer in the pool (200001: DSR1 on one MI455X, byte "
        "offsets past 2**31)",
    )
    parser.add_argument(
        "-g",
        "--gather",
        type=str,
        nargs="*",
        default=["int64"],
        choices=["int64", "int32"],
        help="gather index dtype (ATOM passes int64)",
    )
    args = parser.parse_args()

    rows = [
        test_prefill_update_cache(tokens, requests, pages, gather)
        for (tokens, requests), pages, gather in itertools.product(
            args.shape, args.pages, args.gather
        )
    ]
    aiter.logger.info(
        "mla_nvfp4_prefill_update_cache summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )
    cases = [
        "tiny_blocks",
        "tiny_partial_tiles",
        "empty_and_skipped_tiles",
        "nan_past_valid",
        "int32_gather",
        "gather_out_of_range",
        "empty_plan",
    ]
    rows = [test_edge_case(case) for case in cases]
    aiter.logger.info(
        "mla_nvfp4_prefill_update_cache edge cases (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )
    rows = [test_graph_replay(tokens) for tokens in (1024, 12288)]
    aiter.logger.info(
        "mla_nvfp4_prefill_update_cache graph replay (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )
    check_contracts()
    aiter.logger.info("mla_nvfp4_prefill_update_cache: every bad input refused")


if __name__ == "__main__":
    main()
