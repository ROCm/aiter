# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Run on gfx1250:

python op_tests/test_mla_nvfp4_prefill_update_cache.py --tokens 1024 16384
python -m pytest op_tests/test_mla_nvfp4_prefill_update_cache.py -q

mla_nvfp4_prefill_update_cache against mla_nvfp4_update_cache on the gathered
BF16 tiles, byte for byte, over prefill plans of several shapes.
"""

import pytest
import torch

from aiter.ops.mla_nvfp4 import mla_nvfp4_prefill_update_cache
from aiter.test_common import benchmark

NOPE, ROPE, TILE = 512, 64, 16
NOPE_PAGE_BYTES, AUX_PAGE_BYTES = 16384, 8192
DIM = NOPE + ROPE


@pytest.fixture(scope="module", autouse=True)
def require_gpu():
    import aiter
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if not torch.cuda.is_available() or get_gfx_runtime() != "gfx1250":
        pytest.skip("requires gfx1250")
    if not aiter.is_gfx1250_asm_supported():
        pytest.skip("the reference, mla_nvfp4_update_cache, requires gfx1250 B0+")


def generate_inputs(lengths, seed=0, gather_dtype=torch.int64, views=True):
    """A prefill step of requests of ``lengths`` tokens: the latent, the plan
    of the step's tiles and a cache of random bytes. The tiles of a request go
    to its own pages in a random order. With ``views``, k_nope and k_rope are
    views of one ``(N, 576)`` latent. Plan rows past a tile's valid tokens
    point at the last token, which is NaN."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    total = sum(lengths)
    # Heavy-tailed channels, zeros and negative zeros, as in a real latent.
    scale = torch.exp(
        torch.randn(DIM, dtype=torch.float32, device="cuda", generator=gen) * 2
    )
    kv = (
        torch.randn((total + 1, DIM), dtype=torch.float32, device="cuda", generator=gen)
        * scale
    )
    kv = kv.to(torch.bfloat16)
    kv[:, :NOPE:37] = 0
    kv[:, NOPE + 5 :: 17] = -0.0
    kv[total] = float("nan")
    if views:
        k_nope, k_rope = kv[:, :NOPE], kv[:, NOPE:]
    else:
        k_nope, k_rope = kv[:, :NOPE].contiguous(), kv[:, NOPE:].contiguous()

    gather, valid, tile_ids, page_ids = [], [], [], []
    start, next_page = 0, 0
    for length in lengths:
        tiles = -(-length // TILE)
        pages = -(-tiles // 4)
        order = torch.randperm(pages, device="cuda", generator=gen) + next_page
        for t in range(tiles):
            n = min(TILE, length - t * TILE)
            first = start + t * TILE
            gather += list(range(first, first + n)) + [total] * (TILE - n)
            valid.append(n)
            tile_ids.append(t % 4)
            page_ids.append(int(order[t // 4]))
        start += length
        next_page += pages
    pages = max(next_page, 1)
    plan = {
        "gather": torch.tensor(gather, dtype=gather_dtype, device="cuda"),
        "page_ids": torch.tensor(page_ids, dtype=torch.int32, device="cuda"),
        "tile_ids": torch.tensor(tile_ids, dtype=torch.int32, device="cuda"),
        "valid_tokens": torch.tensor(valid, dtype=torch.int32, device="cuda"),
    }
    kv_nope = torch.randint(
        0,
        256,
        (pages, NOPE_PAGE_BYTES),
        dtype=torch.uint8,
        device="cuda",
        generator=gen,
    )
    kv_aux = torch.randint(
        0, 256, (pages, AUX_PAGE_BYTES), dtype=torch.uint8, device="cuda", generator=gen
    )
    return {
        "k_nope": k_nope,
        "k_rope": k_rope,
        **plan,
        "kv_nope": kv_nope,
        "kv_aux": kv_aux,
    }


def _call(inputs):
    mla_nvfp4_prefill_update_cache(
        inputs["k_nope"],
        inputs["k_rope"],
        inputs["gather"],
        inputs["page_ids"],
        inputs["tile_ids"],
        inputs["valid_tokens"],
        inputs["kv_nope"],
        inputs["kv_aux"],
    )


def _reference(inputs, keep=None):
    """mla_nvfp4_update_cache on the gathered BF16 tiles, into copies of the
    cache. ``keep`` selects the tiles that it writes."""
    from aiter.ops.mla_nvfp4 import mla_nvfp4_update_cache

    kv_nope, kv_aux = inputs["kv_nope"].clone(), inputs["kv_aux"].clone()
    latent = torch.cat((inputs["k_nope"], inputs["k_rope"]), dim=-1)
    tiles = latent[inputs["gather"].long()].view(-1, TILE, DIM)
    plan = [inputs[k] for k in ("page_ids", "tile_ids", "valid_tokens")]
    if keep is not None:
        tiles, plan = tiles[keep], [p[keep] for p in plan]
    if tiles.shape[0]:
        mla_nvfp4_update_cache(tiles.contiguous(), *plan, kv_nope, kv_aux)
    return kv_nope, kv_aux


def _assert_same_bytes(inputs, ref_nope, ref_aux):
    torch.cuda.synchronize()
    for name, out, ref in (
        ("kv_nope", inputs["kv_nope"], ref_nope),
        ("kv_aux", inputs["kv_aux"], ref_aux),
    ):
        bad = (out != ref).nonzero()
        assert bad.numel() == 0, f"{name} differs at {bad[:8].tolist()}"


@pytest.mark.parametrize(
    "lengths",
    [
        [1],
        [16],
        [17, 2, 33],
        [1, 7, 15, 16, 3, 11, 64, 65],
        [1000],
        [130, 1, 257, 48],
    ],
)
@pytest.mark.parametrize("gather_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("views", [True, False])
def test_matches_update_cache_on_gathered_tiles(lengths, gather_dtype, views):
    inputs = generate_inputs(
        lengths, seed=len(lengths), gather_dtype=gather_dtype, views=views
    )
    ref_nope, ref_aux = _reference(inputs)
    _call(inputs)
    _assert_same_bytes(inputs, ref_nope, ref_aux)


def test_tiny_blocks_match_update_cache():
    """Blocks that the producer's flush-to-zero build changes: zeros beside
    2**-126, subnormal values, blocks of subnormals only, and an amax / 6
    that flushes to 0."""
    inputs = generate_inputs([48], seed=8, views=False)
    k_nope, k_rope = inputs["k_nope"], inputs["k_rope"]
    tiny = torch.tensor(
        [0.0, 2.0**-126, -(2.0**-126), 2.0**-130, 2.0**-133, -(2.0**-127)],
        dtype=torch.float32,
        device="cuda",
    ).to(torch.bfloat16)
    k_nope[:16, :16] = 0
    k_nope[3, 5] = tiny[1]
    k_nope[:16, 16:32] = tiny[torch.arange(256, device="cuda") % 6].view(16, 16)
    k_nope[16:32, 32:48] = tiny[3]
    k_nope[16:32, 48:64] = tiny[4] * (torch.arange(16, device="cuda")[:, None] % 3)
    k_nope[32:48, 64:80] = tiny[1] * 3
    k_rope[:8] = tiny[torch.arange(8 * ROPE, device="cuda") % 6].view(8, ROPE)
    k_rope[8:12] = tiny[3]
    ref_nope, ref_aux = _reference(inputs)
    _call(inputs)
    _assert_same_bytes(inputs, ref_nope, ref_aux)


def test_tiny_partial_tiles_match_update_cache():
    """Partial tiles whose NoPE amax / 6 flushes to 0: the rows past the valid
    tokens keep zero codes."""
    inputs = generate_inputs([5, 21], seed=9, views=False)
    k_nope = inputs["k_nope"]
    k_nope[:5, :16] = 0
    k_nope[2, 7] = 2.0**-126
    k_nope[21:26, 32:64] = -(2.0**-126)
    ref_nope, ref_aux = _reference(inputs)
    _call(inputs)
    _assert_same_bytes(inputs, ref_nope, ref_aux)


def test_empty_tiles_and_skipped_pages():
    """A tile of 0 valid tokens gets the bytes of an empty tile, and a tile of
    page -1 writes nothing."""
    inputs = generate_inputs([16, 5, 40], seed=3)
    inputs["valid_tokens"][1] = 0
    ref_nope, ref_aux = _reference(inputs, keep=torch.arange(5, device="cuda") != 2)
    inputs["page_ids"][2] = -1
    _call(inputs)
    _assert_same_bytes(inputs, ref_nope, ref_aux)


def test_empty_plan_writes_nothing():
    inputs = generate_inputs([5], seed=4)
    for name in ("gather", "page_ids", "tile_ids", "valid_tokens"):
        inputs[name] = inputs[name][:0]
    before = inputs["kv_nope"].clone(), inputs["kv_aux"].clone()
    _call(inputs)
    _assert_same_bytes(inputs, *before)


def test_graph_replay_matches_update_cache():
    inputs = generate_inputs([40, 9], seed=5)
    _call(inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _call(inputs)
    fresh = generate_inputs([40, 9], seed=6)
    inputs["k_nope"].copy_(fresh["k_nope"])
    inputs["k_rope"].copy_(fresh["k_rope"])
    ref_nope, ref_aux = _reference(inputs)
    graph.replay()
    _assert_same_bytes(inputs, ref_nope, ref_aux)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(k_nope=d["k_nope"].float()),
        lambda d: d.update(k_rope=d["k_rope"][:, :32]),
        lambda d: d.update(k_nope=d["k_nope"][:-1]),
        lambda d: d.update(k_nope=d["k_nope"].t().contiguous().t()),
        lambda d: d.update(gather=d["gather"][:-1]),
        lambda d: d.update(gather=d["gather"].view(-1, 16)),
        lambda d: d.update(tile_ids=d["tile_ids"][:-1]),
        lambda d: d.update(valid_tokens=d["valid_tokens"][:1]),
        lambda d: d.update(page_ids=d["page_ids"].long()),
        lambda d: d.update(valid_tokens=d["valid_tokens"].repeat_interleave(2)[::2]),
        lambda d: d.update(kv_aux=d["kv_aux"][:, :4096]),
        lambda d: d.update(kv_nope=d["kv_nope"].view(torch.int8)),
        lambda d: d.update(k_nope=d["k_nope"].cpu()),
    ],
)
def test_rejects_bad_inputs(change):
    inputs = generate_inputs([20], seed=7)
    change(inputs)
    with pytest.raises((RuntimeError, ValueError)):
        _call(inputs)


@benchmark()
def bench_prefill_update_cache(tokens, req_len):
    from aiter.test_common import run_perftest

    lengths = [req_len] * (tokens // req_len) + (
        [tokens % req_len] if tokens % req_len else []
    )
    inputs = generate_inputs(lengths)
    ref_nope, ref_aux = _reference(inputs)
    _, us = run_perftest(_call, inputs)
    _assert_same_bytes(inputs, ref_nope, ref_aux)
    tiles = inputs["page_ids"].numel()
    # Latent reads and the tiles' 4096 NoPE + 2048 AUX bytes written.
    nbytes = tokens * DIM * 2 + tiles * (4096 + 2048)
    return {"tiles": tiles, "us": us, "TB/s": nbytes / us / 1e6}


# Keep imports and GPU initialization inside main for collection on other hosts.
def main():
    import argparse

    import pandas as pd

    import aiter
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx1250":
        aiter.logger.warning(
            "prefill_update_cache unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    if not aiter.is_gfx1250_asm_supported():
        # The benchmark checks against mla_nvfp4_update_cache, which needs it.
        aiter.logger.warning("gfx1250 without ASM support (A0); skipping")
        return
    parser = argparse.ArgumentParser(description="NVFP4 MLA prefill cache write")
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="+",
        default=[16, 256, 1024, 4096, 8192, 16384, 32768],
    )
    parser.add_argument("--req-len", type=int, default=1024)
    args = parser.parse_args()
    if args.req_len <= 0:
        parser.error("--req-len must be positive")
    rows = [bench_prefill_update_cache(t, args.req_len) for t in args.tokens]
    aiter.logger.info(
        "prefill_update_cache summary:\n%s", pd.DataFrame(rows).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
