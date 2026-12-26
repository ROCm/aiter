# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import functools
import itertools
from unittest import mock

import torch

import aiter.fused_moe as fm
import aiter.moev2.segments.sort as sorting
from aiter import ActivationType, QuantType, dtypes, get_hip_quant
from aiter.fused_moe import moe_sorting
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.moev2 import api as moev2_api
from aiter.moev2.dispatch import tuned
from aiter.ops.asm import fused_decode_sort_quant_1x128 as asm

DIM = 4096
SHAPES = ((288, 8, True), (288, 8, False), (60, 5, True))


def _routes(gen, m, E, topk, kind="holes"):
    ids = torch.rand((m, E), generator=gen, device="cuda").topk(topk, dim=1).indices
    ids = ids.to(dtypes.i32).contiguous()
    if kind == "holes":
        ids[0, 0], ids[0, 1] = -1, E + 5
        ids[m // 2, 3] = ids[m // 2, 2]
    elif kind == "zeros":
        ids.zero_()
    else:
        ids[:] = ids[0].clone()
    return ids, torch.rand((m, topk), generator=gen, device="cuda")


def _mask(E, masked):
    return (torch.arange(E, device="cuda") % 4 - 1).to(dtypes.i32) if masked else None


def test_route_bounds():
    route = sorting.fused_decode_fp8_route
    for gfx in ("gfx942", "gfx950"):
        with mock.patch.object(sorting, "get_gfx_runtime", return_value=gfx):
            for m, unit in itertools.product((1, 16), (16, 32)):
                for E, topk in ((288, 8), (1024, 1), (1, 1)):
                    assert route(E, topk, DIM, unit, tokens=m) == (gfx == "gfx942")
            for args, m in (
                ((288, 8, DIM, 16), 17),
                ((288, 8, DIM, 64), 1),
                ((288, 9, DIM, 16), 1),
                ((1025, 8, DIM, 16), 1),
                ((288, 8, 2 * DIM, 16), 1),
            ):
                assert not route(*args, tokens=m), (gfx, args, m)


def test_sort_quant():
    gen = torch.Generator(device="cuda").manual_seed(0)
    kinds = ("same experts", "zeros", "holes")
    for (E, topk, masked), unit, m, kind in itertools.product(
        SHAPES, (16, 32), (1, 2, 7, 16), kinds
    ):
        where = f"M={m}, E={E}, topk={topk}, unit={unit}, masked={masked}, {kind}"
        x = torch.randn((m, DIM), generator=gen, device="cuda").to(dtypes.bf16)
        (ids, w), mask = _routes(gen, m, E, topk, kind), _mask(E, masked)
        dst = torch.ones_like(x) if m % 2 else None
        fused = functools.partial(
            sorting._fused_decode_sort_quant_fp8,
            model_dim=DIM,
            global_experts=E,
            block_m=unit,
            moebuf_dtype=dtypes.bf16,
            accumulate=True,
            expert_mask=mask,
        )
        ref = moe_sorting(ids, w, E, DIM, dtypes.bf16, unit, mask)
        out = fused(x, ids, w, output=dst)
        n = int(ref[3][0])
        assert torch.equal(out[3], ref[3]), f"num_valid_ids at {where}"
        assert torch.equal(out[2][: n // unit], ref[2][: n // unit]), where
        token, slot = out[0][:n] & 0xFFFFFF, out[0][:n] >> 24
        assert torch.equal(token, ref[0][:n] & 0xFFFFFF), f"tokens at {where}"
        live = token < m
        token, slot = token[live], slot[live]
        expert = ids[token, slot].long()
        local = torch.arange(E, device="cuda")
        if mask is not None:
            local = mask.cumsum(0) - mask
            assert mask[expert].all(), f"masked experts at {where}"
        block = out[2][: n // unit].repeat_interleave(unit)[live]
        assert torch.equal(block, local[expert].to(dtypes.i32)), where
        assert torch.equal(out[1][:n][live], w[token, slot]), f"weights at {where}"
        assert not out[1][:n][~live].any() and not out[4].any(), where
        assert dst is None or out[4] is dst, where
        a1, scale = get_hip_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)
        assert torch.equal(out[5].view(torch.uint8), a1.view(torch.uint8)), where
        assert torch.equal(out[6].view(dtypes.i32), scale.view(dtypes.i32)), where

    half = fused(x, ids, w, moebuf_dtype=dtypes.fp16)[4]
    assert half.dtype == dtypes.fp16 and not half.any()
    gate = functools.partial(sorting.fused_decode_fp8_inputs, topk_weights=w)
    odd = torch.zeros(x.numel() + 1, dtype=x.dtype, device="cuda")[1:].view(x.shape)
    assert gate(x, ids) and gate(x, ids, expert_mask=mask)
    assert not gate(x, ids.long()) and not gate(odd, ids)
    assert not gate(x, ids, expert_mask=mask.long())
    assert not gate(x, ids, expert_mask=mask.repeat_interleave(2)[::2])


@contextlib.contextmanager
def _ksplit(split):
    try:
        with (
            mock.patch.dict("os.environ", AITER_KSPLIT=split),
            mock.patch.object(fm, "get_2stage_cfgs", fm.get_2stage_cfgs.__wrapped__),
        ):
            tuned.clear_cache()
            yield
    finally:
        tuned.clear_cache()


def _check_in_fused_moe(E, topk, masked):
    gen, inter = torch.Generator(device="cuda").manual_seed(0), 128
    rand = functools.partial(torch.rand, generator=gen, device="cuda")
    mask = (torch.arange(E, device="cuda") < E // 4).to(dtypes.i32) if masked else None
    local = E // 4 if masked else E
    w1, w2 = (
        torch.randint(-60, 61, shape, dtype=torch.int8, generator=gen, device="cuda")
        for shape in ((local, 2 * inter, DIM), (local, DIM, inter))
    )
    w1, w2 = w1.view(dtypes.fp8), w2.view(dtypes.fp8)
    w1.is_shuffled = w2.is_shuffled = True
    s1 = rand((local, 2 * inter // 128, DIM // 128)) / 64
    s2 = rand((local, DIM // 128, inter // 128)) / 64

    def run(x, ids, w, on=True, fused_moe=fm.fused_moe, **kwargs):
        with (
            mock.patch.object(asm, "ENABLED", on),
            mock.patch.object(
                asm,
                "moe_sort_quant_fp8",
                autospec=True,
                side_effect=asm.moe_sort_quant_fp8,
            ) as kernel,
        ):
            try:
                out = fused_moe(
                    x,
                    w1,
                    w2,
                    w,
                    ids,
                    w1_scale=s1,
                    w2_scale=s2,
                    quant_type=QuantType.per_128x128,
                    activation=ActivationType.Silu,
                    **{"expert_mask": mask, **kwargs},
                )
            except ValueError:
                out = None
        return out, kernel.call_count

    def check(split, m):
        where = f"E={E}, masked={masked}, M={m}, AITER_KSPLIT={split}"
        x = torch.randn((m, DIM), generator=gen, device="cuda").to(dtypes.bf16)
        ids, w = _routes(gen, m, E, topk)
        want, seen = int(m <= 16), False
        assert run(x, ids, w)[1] == want, where
        # CK stage 2 adds a token's routes in any order: compare one at a time.
        for slot in range(topk):
            one = torch.full_like(ids, -1)
            one[:, slot] = ids[:, slot] % (E // 4) if masked else ids[:, slot]
            (new, _), (old, ran) = run(x, one, w), run(x, one, w, on=False)
            assert ran == 0 and torch.equal(new, old), f"{where}, slot={slot}"
            v2, ran = run(x, one, w, fused_moe=moev2_api.fused_moe)
            assert ran == want, f"moev2, {where}, slot={slot}: {ran} launches"
            assert torch.equal(v2, old), f"moev2, {where}, slot={slot}"
            seen |= bool(old.any())
        assert seen, where
        return x

    for split in ("0", "4"):
        with _ksplit(split):
            for m in (1, 2, 7, 16, 17):
                x = check(split, m)

    m = 16
    x, (ids, w) = x[:m].contiguous(), _routes(gen, m, E, topk)
    a1_scale = torch.ones((m, DIM // 128), device="cuda")
    tokens = torch.tensor([m], dtype=dtypes.i32, device="cuda")
    for kwargs, want in (
        ({"moe_sorting_dispatch_policy": 2}, 1),
        ({"block_size_M": 32}, 1),
        ({"output": torch.zeros_like(x)}, 1),
        ({"moe_sorting_dispatch_policy": 1}, 0),
        ({"num_local_tokens": tokens}, 0),
        ({"a1_scale": a1_scale}, 0),
    ):
        for fused_moe in (fm.fused_moe, moev2_api.fused_moe):
            out, ran = run(x, ids, w, fused_moe=fused_moe, **kwargs)
            assert ran == want, f"{ran}, expected {want}, with {list(kwargs)}"
            assert (out is None) == ("a1_scale" in kwargs)
    for flag in ("_USE_CK_MOE_SORTING", "_USE_FLYDSL_MOE_SORTING"):
        with mock.patch.object(sorting, flag, True):
            assert run(x, ids, w)[1] == 0, flag


def test_in_fused_moe():
    for shape in SHAPES:
        _check_in_fused_moe(*shape)


def test_first_call_in_a_graph():
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn((4, DIM), generator=gen, device="cuda").to(dtypes.bf16)
    ids = torch.rand((4, 288), generator=gen, device="cuda").topk(8, dim=1).indices
    ids, w = ids.to(dtypes.i32).contiguous(), torch.rand((4, 8), device="cuda")
    kw = {"model_dim": DIM, "global_experts": 288, "block_m": 16}
    kw |= {"moebuf_dtype": dtypes.bf16, "accumulate": True}
    want = sorting._fused_decode_sort_quant_fp8(x, ids, w, **kw)
    graph = torch.cuda.CUDAGraph()
    with mock.patch.dict(asm._ALL_EXPERTS, clear=True):
        with torch.cuda.graph(graph):
            out = sorting._fused_decode_sort_quant_fp8(x, ids, w, **kw)
        assert not asm._ALL_EXPERTS
    for _ in range(2):
        graph.replay()
        n = int(out[3][0])
        assert n and torch.equal(out[3], want[3])
        assert torch.equal(out[0][:n], want[0][:n])
        assert torch.equal(out[1][:n], want[1][:n])


if __name__ == "__main__":
    test_route_bounds()
    if get_gfx_runtime() == "gfx942":
        test_sort_quant()
        test_in_fused_moe()
        test_first_call_in_a_graph()
        print("PASSED")
    else:
        print("SKIPPED the kernel's tests: they need gfx942")
