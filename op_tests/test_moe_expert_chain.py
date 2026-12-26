# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import itertools
from unittest import mock

import torch

import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm import moe_expert_chain, moe_sort_quant


def test_moe_expert_chain_needs_gfx942_304():
    cfg = moe_expert_chain._cfgs()[0]
    for gfx, cus in (("gfx942", 304), ("gfx942", 80), ("gfx950", 304)):
        with (
            mock.patch.object(moe_expert_chain, "get_gfx_runtime", return_value=gfx),
            mock.patch.object(moe_expert_chain, "get_cu_num", return_value=cus),
        ):
            moe_expert_chain._shapes.cache_clear()
            try:
                found = moe_expert_chain.has_row(cfg["E"], cfg["m"])
            finally:
                moe_expert_chain._shapes.cache_clear()
        assert found == ((gfx, cus) == ("gfx942", 304)), (gfx, cus)


KINDS = ("distinct", "holes", "zeros", "same experts")


def _routes(gen, m, E, topk, kind):
    ids = torch.rand((m, E), generator=gen, device="cuda").topk(topk, dim=1).indices
    ids = ids.to(dtypes.i32).contiguous()
    if kind == "holes":
        ids[0, 0], ids[0, 1] = -1, E + 5
        ids[m - 1, 3] = ids[m - 1, 2]
    elif kind == "zeros":
        ids.zero_()
    elif kind == "same experts":
        ids[:] = ids[0].clone()
    return ids, torch.rand((m, topk), generator=gen, device="cuda")


def test_moe_expert_chain_in_fused_moe():
    if get_gfx_runtime() != "gfx942" or get_cu_num() != 304:
        print("SKIPPED test_moe_expert_chain_in_fused_moe: needs gfx942 with 304 CUs")
        return
    gen = torch.Generator(device="cuda").manual_seed(0)
    rand = functools.partial(torch.rand, generator=gen, device="cuda")
    randn = functools.partial(torch.randn, generator=gen, device="cuda")
    cfg = moe_expert_chain._cfgs()[0]
    E, topk, dim, inter = (cfg[c] for c in ("E", "topk", "hidden", "inter"))
    w1, w2 = (
        torch.randint(-60, 61, shape, dtype=torch.int8, generator=gen, device="cuda")
        for shape in ((E, 2 * inter, dim), (E, dim, inter))
    )
    w1, w2 = w1.view(dtypes.fp8), w2.view(dtypes.fp8)
    w1.is_shuffled = w2.is_shuffled = True
    s1 = rand((E, 2 * inter // 128, dim // 128)) / 64
    s2 = rand((E, dim // 128, inter // 128)) / 64
    splits = []

    def run(x, ids, w, on=True, **kwargs):
        spy = functools.partial(mock.patch.object, autospec=True)
        sort, first, second = (
            spy(mod, name, side_effect=getattr(mod, name))
            for mod, name in (
                (moe_sort_quant, "moe_sort_quant_fp8"),
                (moe_expert_chain, "stage1"),
                (moe_expert_chain, "stage2"),
            )
        )
        with (
            mock.patch.object(moe_sort_quant, "ENABLED", on),
            mock.patch.object(moe_expert_chain, "ENABLED", on),
            sort as a,
            first as b,
            second as c,
        ):
            try:
                out = fm.fused_moe(
                    x,
                    w1,
                    w2,
                    w,
                    ids,
                    w1_scale=s1,
                    w2_scale=s2,
                    quant_type=QuantType.per_128x128,
                    activation=ActivationType.Silu,
                    **kwargs,
                )
            except ValueError:
                out = None
        splits.extend(call.args[6] for call in b.call_args_list)
        return out, (a.call_count, b.call_count, c.call_count)

    for split in ("0", "2", "4", "8"):
        with (
            mock.patch.dict("os.environ", AITER_KSPLIT=split),
            mock.patch.object(fm, "get_ksplit", fm.get_ksplit.__wrapped__),
            mock.patch.object(fm, "get_2stage_cfgs", fm.get_2stage_cfgs.__wrapped__),
        ):
            for m, kind in itertools.product(range(1, 10), KINDS):
                where = f"M={m}, AITER_KSPLIT={split}, {kind}"
                x = randn((m, dim)).to(dtypes.bf16)
                ids, w = _routes(gen, m, E, topk, kind)
                out, ran = run(x, ids, w)
                assert ran == (int(m <= 8),) * 3, (ran, where)
                if m > 8:
                    continue
                assert split == "0" or splits[-1] == int(split), (splits[-1], where)
                # reference: the current path, one route at a time, added in slot order
                once = ids.clone()
                for slot in range(1, topk):
                    seen = (ids[:, :slot] == ids[:, slot, None]).any(1)
                    once[seen, slot] = -1
                want = torch.zeros((m, dim), device="cuda")
                for slot in range(topk):
                    one = torch.zeros_like(w)
                    one[:, slot] = w[:, slot]
                    part, ran = run(x, once, one, on=False)
                    assert ran == (0, 0, 0), where
                    want = (want + part.float()).to(dtypes.bf16).float()
                assert want.any() and torch.equal(out.float(), want), where

    m = 2
    x, (ids, w) = x[:m].contiguous(), _routes(gen, m, E, topk, "holes")
    a1_scale = torch.ones((m, dim // 128), device="cuda")
    a2_scale = torch.ones((m, topk, 1), device="cuda")
    mask = torch.ones(E, dtype=dtypes.i32, device="cuda")
    tokens = torch.tensor([m], dtype=dtypes.i32, device="cuda")
    plain, ran = run(x, ids, w)
    assert ran == (1, 1, 1), ran
    for kwargs, chain in (
        ({"moe_sorting_dispatch_policy": 2}, 1),
        ({"output": torch.zeros_like(x)}, 1),
        ({"moe_sorting_dispatch_policy": 1}, 1),
        ({"block_size_M": 32}, 0),
        ({"swiglu_limit": 7.0}, 0),
        ({"intermediate_pad": 128}, 0),
        ({"a1_scale": a1_scale}, 0),
        ({"a2_scale": a2_scale}, 0),
        ({"expert_mask": mask}, 0),
        ({"num_local_tokens": tokens}, 0),
    ):
        out, ran = run(x, ids, w, **kwargs)
        assert ran[1:] == (chain, chain), f"{ran}, with {list(kwargs)}"
        assert (out is None) == ("a1_scale" in kwargs or "a2_scale" in kwargs)
        if chain:
            assert torch.equal(kwargs.get("output", out), plain), list(kwargs)


if __name__ == "__main__":
    test_moe_expert_chain_needs_gfx942_304()
    test_moe_expert_chain_in_fused_moe()
    print("PASSED")
