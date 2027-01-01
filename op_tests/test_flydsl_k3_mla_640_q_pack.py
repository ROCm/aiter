# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL pack of bf16 queries into fp8_k3_mla_640 records, against a torch reference
and, for all bit patterns, against the Triton kernel."""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import k3_mla_640_q_pack_gfx1250 as flydsl_pack
from aiter.ops.triton.quant.fused_mxfp8_quant import k3_mla_640_q_pack as triton_pack
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.triton_tests.attention.test_sparse_mla_k3_640 import (
    GROUP,
    NOPE,
    REC,
    ROPE,
    rand_rows,
    ref_pack,
)

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx1250"]
# The query comes out of a wider tensor: the RoPE parts are this far apart.
ROPE_PITCH = 192


def split(x):
    """(q_nope, q_pe) as the model passes them: q_pe is a slice of a wider tensor."""
    wide = x.new_zeros(*x.shape[:-1], ROPE_PITCH)
    wide[..., -ROPE:] = x[..., NOPE:]
    return x[..., :NOPE].contiguous(), wide[..., -ROPE:]


def sentinel(*shape):
    return torch.full(shape, 0xA5, dtype=torch.uint8)


@benchmark()
def test_q_pack(rows, heads):
    x = rand_rows(rows, heads, seed=rows * heads)
    q_nope, q_pe = split(x)
    ref = ref_pack(x)
    assert flydsl_pack.takes_k3_mla_640_q_pack(q_nope, q_pe)
    candidates = {
        "triton": triton_pack,
        "flydsl": flydsl_pack.k3_mla_640_q_pack,
    }
    nbytes = q_nope.nbytes + q_pe.nbytes + ref.nbytes
    ret = {"gfx": get_gfx_runtime()}
    for name, pack in candidates.items():
        out = sentinel(rows, heads, REC)
        _, us = run_perftest(pack, q_nope, q_pe, out)
        err = checkAllclose(
            ref.to(dtypes.fp32), out.to(dtypes.fp32), rtol=0, atol=0, msg=name
        )
        assert err == 0, f"{name}: {err:.2%} of the bytes are wrong"
        ret[f"{name} us"] = us
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def test_graph(rows=90, heads=24):
    """After the preload the first launch can be inside of a graph capture, and replays
    pack what the inputs hold then. Has to be the first test of a process."""
    flydsl_pack.preload_k3_mla_640_q_pack()
    q_nope, q_pe = split(rand_rows(rows, heads, seed=0))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = flydsl_pack.k3_mla_640_q_pack(q_nope, q_pe)
    for seed in (1, 2):
        x = rand_rows(rows, heads, seed=seed)
        for old, new in zip((q_nope, q_pe), split(x)):
            old.copy_(new)
        out.fill_(0xA5)
        graph.replay()
        assert torch.equal(out, ref_pack(x))


def test_gate(rows=8):
    """What the kernel must not get goes to the Triton function, and an odd layout of
    q_pe that it can take after a copy gives the same bytes."""
    takes = flydsl_pack.takes_k3_mla_640_q_pack
    x = rand_rows(rows, seed=0)
    q_nope, q_pe = split(x)
    out = sentinel(rows, REC)
    assert takes(q_nope, q_pe) and takes(q_nope, q_pe, out)
    odd_out = sentinel(rows * REC + 1)[1:].view(rows, REC)
    odd_nope = torch.empty(q_nope.numel() + 1, dtype=q_nope.dtype)[1:].view_as(q_nope)
    inside = q_nope.view(torch.uint8).flatten()[: rows * REC].view(rows, REC)
    assert not takes(q_nope, q_pe, odd_out)
    assert not takes(odd_nope, q_pe)
    assert not takes(q_nope, q_pe, inside)
    assert not takes(q_nope.float(), q_pe) and not takes(q_nope, q_pe.half())
    assert not takes(q_nope, q_pe[1:]) and not takes(q_nope[:0], q_pe[:0])
    assert not takes(q_nope.cpu(), q_pe.cpu())
    if torch.cuda.device_count() > 1:
        there = [t.to("cuda:1") for t in (q_nope, q_pe)]
        assert not takes(*there) and not takes(q_nope, there[1])
    none = flydsl_pack.k3_mla_640_q_pack(q_nope[:0], q_pe[:0])
    assert none.shape == (0, REC) and none.dtype == torch.uint8
    # Rows of 65 values: neither the first one nor the pitch is a multiple of 4 bytes.
    wide = torch.empty(rows, ROPE + 1, dtype=q_pe.dtype)
    for part in (wide[:, 1:], wide.new_empty(rows * ROPE + 1)[1:].view(rows, ROPE)):
        part.copy_(q_pe)
        assert takes(q_nope, part, out)
        out.fill_(0xA5)
        assert torch.equal(
            flydsl_pack.k3_mla_640_q_pack(q_nope, part, out), ref_pack(x)
        )


def test_every_pattern():
    """Every bf16 bit pattern, NaN and inf included, as the largest value of a group and
    among zeros: the bytes of the Triton kernel."""
    top = torch.arange(1 << 16, dtype=torch.int32)
    mag = (top & 0x7FFF)[:, None]
    groups = (NOPE + ROPE) // GROUP
    noise = torch.rand(len(top), groups * GROUP)
    below = torch.minimum((noise * (mag + 1)).int(), mag)
    below |= torch.randint_like(below, 2) << 15
    alone = torch.zeros_like(below)
    for x in (below, alone):
        for group in range(groups):
            x[:, group * GROUP + 7 * group] = top.roll(group)
        x = (x - ((x & 0x8000) << 1)).short().view(torch.bfloat16)
        q_nope, q_pe = split(x)
        out = sentinel(len(top), REC)
        flydsl_pack.k3_mla_640_q_pack(q_nope, q_pe, out)
        assert torch.equal(out, triton_pack(q_nope, q_pe))


def test_ends():
    """Any number of records: every one is written, and nothing behind them."""
    for rows in (1, 2, 3, 4, 5, 127, 1023):
        x = rand_rows(rows, seed=rows)
        out = sentinel(rows + 8, REC)
        flydsl_pack.k3_mla_640_q_pack(*split(x), out[4 : rows + 4])
        assert torch.equal(out[4 : rows + 4], ref_pack(x))
        assert (out[:4] == 0xA5).all() and (out[rows + 4 :] == 0xA5).all()


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "k3_mla_640_q_pack: no FlyDSL kernel for %s", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-r",
        "--rows",
        type=int,
        nargs="*",
        default=[1, 90, 240, 1000, 1754, 7770],
        help="query rows",
    )
    parser.add_argument(
        "--heads", type=int, nargs="*", default=[24, 96], help="heads on the GPU"
    )
    args = parser.parse_args()
    test_graph()
    test_gate()
    test_every_pattern()
    test_ends()
    df = [test_q_pack(r, h) for r, h in itertools.product(args.rows, args.heads)]
    aiter.logger.info(
        "k3_mla_640_q_pack summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
