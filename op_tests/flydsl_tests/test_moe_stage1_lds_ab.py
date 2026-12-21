# SPDX-License-Identifier: MIT
"""DSv4.1 TP4 stage 1: compare partial tiles, B prefetch and LDS A+B."""

import argparse
import itertools
import os
from functools import partial
from unittest.mock import patch

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.shuffle import shuffle_scale, shuffle_scale_a16w4, shuffle_weight_a16w4
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32


def run_torch(a, a_scale, w, w_scale, groups):
    x = a.float() * e8m0_to_f32(a_scale).repeat_interleave(32, -1)
    outputs = []
    for expert, tokens in groups:
        weight = mxfp4_to_f32(w[expert]) * e8m0_to_f32(
            w_scale[expert]
        ).repeat_interleave(32, -1)
        gate, up = (x[tokens] @ weight.T).chunk(2, dim=-1)
        y = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
        outputs.append(y[:, :576].bfloat16().float())
    return torch.cat(outputs)


@benchmark()
def bench_stage1(tail, tokens_in=1024):
    from aiter.ops.flydsl.moe_kernels import flydsl_moe_stage1

    # One TP4 shard: six routes and shared expert 384. Split the first
    # route between two experts to exercise padded tiles at both sort strides.
    torch.manual_seed(42)
    bm = 32 if tokens_in == 128 else 64
    tokens = torch.randperm(tokens_in, device="cuda")
    groups = [(0, tokens[:tail]), (1, tokens[tail:])]
    groups += [(e, tokens) for e in (2, 3, 4, 5, 6, 384)]
    ids, experts = [], []
    for i, (expert, rows) in enumerate(groups):
        ids.append(
            torch.nn.functional.pad(
                rows.int() | (max(0, i - 1) << 24),
                (0, -len(rows) % bm),
                value=tokens_in,
            )
        )
        experts.extend([expert] * (len(ids[-1]) // bm))
    ids = torch.cat(ids)
    index = ids & 0xFFFFFF
    valid = index < tokens_in
    a = torch.randn(tokens_in, 5120, device="cuda").to(dtypes.fp8)
    a_scale = torch.randint(
        121, 125, (tokens_in, 160), device="cuda", dtype=torch.uint8
    )
    # Populate only active experts; random E8M0 scales distinguish even
    # and odd K128 steps. Both padded gate/up tails are zero.
    w = torch.empty(385, 1280, 2560, device="cuda", dtype=torch.uint8)
    w_scale = torch.empty(385, 1280, 160, device="cuda", dtype=torch.uint8)
    for e, _ in groups:
        w[e].random_(256)
        w[e].view(2, 640, -1)[:, 576:].zero_()
        w_scale[e].random_(121, 125)
    ref = run_torch(a, a_scale, w, w_scale, groups)
    out = torch.empty(len(ids), 640, device="cuda", dtype=dtypes.fp8)
    launch = partial(
        flydsl_moe_stage1,
        a=a,
        w1=shuffle_weight_a16w4(w.view(dtypes.fp4x2), 16, True),
        a1_scale=shuffle_scale(a_scale[index.clamp_max(tokens_in - 1)]),
        w1_scale=shuffle_scale_a16w4(w_scale.flatten(0, 1), 385, True),
        sorted_token_ids=ids,
        sorted_expert_ids=torch.tensor(experts, dtype=torch.int32, device="cuda"),
        num_valid_ids=torch.tensor(
            [len(ids), tokens_in], dtype=torch.int32, device="cuda"
        ),
        topk=7,
        tile_m=bm,
        gate_mode="interleave",
        use_async_copy=True,
        xcd_swizzle=4 if bm == 32 else 1,
        b_nt=2 if bm == 32 else 0,
        out_dtype="fp8",
        out=out,
        v2_output_layout=True,
        stage2_skips_inter_pad=True,
        inter_dim_pad=64,
        swiglu_limit=10.0,
    )
    register_b = partial(launch, tile_n=128, tile_k=256, skip_m_tail=bm == 64)
    candidates = {"full": ("0", "3,3", register_b)}
    if bm == 64:
        for full, short in itertools.combinations_with_replacement((2, 3, 4), 2):
            candidates[f"pf{short}{full}"] = ("1", f"{short},{full}", register_b)
        candidates["lds_ab"] = ("1", "2,2", partial(launch, tile_n=256, tile_k=128))
    ret = {"gfx": get_gfx_runtime()}
    flops = 2 * tokens_in * 7 * 1152 * 5120
    nbytes = len(groups) * 1152 * 5120 * 17 // 32 + tokens_in * (5120 + 7 * (160 + 594))
    for name, (partial_m, depths, fn) in candidates.items():
        out.view(torch.uint8).fill_(255)
        with patch.dict(
            os.environ,
            AITER_MOE_PREFILL_S1_B_PF=depths,
            AITER_MOE_PREFILL_S1_PARTIAL_M=partial_m,
        ):
            (y, scales), us = run_perftest(fn)
        payload = y.view(torch.uint8)[valid, :576]
        scale = scales.view(torch.uint8).view(-1, 3, 4, 16, 2, 2)
        scale = scale.permute(0, 5, 3, 1, 4, 2).reshape(-1, 24)[: len(ids)][valid, :18]
        if name == "full":
            baseline = payload, scale
        else:
            assert torch.equal(payload, baseline[0]) and torch.equal(scale, baseline[1])
        assert (y.view(torch.uint8)[:, 576:] == 255).all()
        actual = payload.view(dtypes.fp8).float() * e8m0_to_f32(
            scale
        ).repeat_interleave(32, -1)
        err = checkAllclose(ref, actual, rtol=0.07, atol=0.001, msg=name)
        assert err < 0.001 and torch.isfinite(actual).all()
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@pytest.mark.skipif(get_gfx_runtime() != "gfx950", reason="CDNA4 scaled MFMA")
@pytest.mark.parametrize(
    "tokens_in,tail", [(128, 16), (128, 17), (1024, 32), (1024, 33)]
)
def test_stage1(tokens_in, tail):
    pytest.importorskip("flydsl")
    with patch.dict(
        os.environ,
        AITER_DEVB_S1FP8_EXACT="1",
        AITER_DEVB_S1FP8_EXACT_KEYS="32/3/4,64/3/1",
    ):
        bench_stage1(tail, tokens_in)


def main():
    if get_gfx_runtime() != "gfx950":
        aiter.logger.warning("LDS A+B stage 1 requires gfx950")
        return
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens", nargs="+", type=int, choices=(128, 1024), default=[128, 1024]
    )
    parser.add_argument("--tail", nargs="+", type=int, choices=range(1, 65))
    args = parser.parse_args()
    with patch.dict(
        os.environ,
        AITER_DEVB_S1FP8_EXACT="1",
        AITER_DEVB_S1FP8_EXACT_KEYS="32/3/4,64/3/1",
    ):
        for n in args.tokens:
            tails = args.tail or ([16, 17] if n == 128 else [32, 33])
            df = pd.DataFrame(bench_stage1(t, n) for (t,) in itertools.product(tails))
            aiter.logger.info(
                "MoE S1 summary (markdown):\n%s", df.to_markdown(index=False)
            )


if __name__ == "__main__":
    main()
