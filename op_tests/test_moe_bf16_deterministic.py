# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fused_moe(deterministic=True) for BF16 (QuantType.No) MoE on gfx942.

A token's output must be bitwise the same whatever the batch it is in and from
run to run, including across the token counts where the deterministic tile
height grows (where the experts average 16 and 32 rows) and where the default
switches kernels, and it must be as accurate as the default. The
default adds the top-k partials with atomics (CK, or the FlyDSL a16w16 kernels
when a SiLU clamp is set), so the same checks fail with deterministic=False.
SiLU with and without a clamp, and SwiGLU, are covered.

Run (the checks, then a latency sweep of the default and the deterministic
path that ends in a markdown table):
    python3 op_tests/test_moe_bf16_deterministic.py
    python3 op_tests/test_moe_bf16_deterministic.py -t 1 256 -s 2048,768,128,8 -l 0 7
    pytest op_tests/test_moe_bf16_deterministic.py -q
"""

import argparse
import itertools
import statistics
import sys

import pandas as pd
import pytest
import torch
import torch.nn.functional as F

import aiter
import aiter.fused_moe as fused_moe_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    _flydsl_stage1_wrapper,
    ck_moe_stage1,
    fused_moe,
    fused_topk,
    get_2stage_cfgs,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, run_perftest

SUPPORTED_GFX = ["gfx942"]

_SKIP = pytest.mark.skipif(
    get_gfx_runtime() not in SUPPORTED_GFX,
    reason="fused_moe(deterministic=True) with bf16 weights requires gfx942",
)

# Main test shape: hidden, intermediate, experts, topk.
_SHAPE = (2048, 768, 128, 8)
# Token counts on both sides of where the deterministic tile height grows (16 to
# 32 at 256 tokens, 32 to 64 at 512 for the main shape; 128 and 256 for the
# small one), and of the default's switches: CK's tile height, the untuned
# a16w16 tile height (2,048), and the gfx942 whole-graph configs a tuned row can
# pick (batch-1 at 2, split-K decode tiles to 16, BLOCK_K 64 to 256).
_PREFIXES = (
    1, 2, 3, 16, 17, 31, 64, 127, 128, 255, 256, 257, 511, 512, 513, 1024, 2047,
    2048, 2049,
)  # fmt: skip
_M = 2304
# Largest |out - ref| over largest |ref|, as the a16w16 server-shape clamp test
# in test_moe_a16w16_default_dispatch.py allows.
_MAX_ERR = 2e-2


def _cos_diff(x, y):
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum()
    return float(1 - 2 * (x * y).sum() / denom)


def _problem(M, model_dim, inter_dim, E, topk, seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    inp = torch.randn((M, model_dim), dtype=dtypes.bf16, device="cuda")
    # Gate/up projections of about 4 standard deviations, so clamps at 7 and 10
    # bind on a few percent of the elements.
    w1 = (
        torch.randn((E, inter_dim * 2, model_dim), device="cuda")
        * (4.0 / model_dim**0.5)
    ).to(dtypes.bf16)
    w2 = (torch.randn((E, model_dim, inter_dim), device="cuda") / inter_dim**0.5).to(
        dtypes.bf16
    )
    score = torch.randn((M, E), dtype=dtypes.bf16, device="cuda")
    topk_weights, topk_ids = fused_topk(inp, score, topk, True)
    return {
        "inp": inp,
        "w1_raw": w1,
        "w2_raw": w2,
        "w1": shuffle_weight(w1),
        "w2": shuffle_weight(w2),
        "topk_weights": topk_weights,
        "topk_ids": topk_ids,
    }


def _run(p, rows, deterministic, activation=ActivationType.Silu, **kwargs):
    return fused_moe(
        p["inp"][rows],
        p["w1"],
        p["w2"],
        p["topk_weights"][rows],
        p["topk_ids"][rows],
        activation=activation,
        quant_type=QuantType.No,
        deterministic=deterministic,
        **kwargs,
    )


def _act_limit(activation, limit):
    """The clamp a call asks for: None for an unclamped SiLU."""
    if activation == ActivationType.Swiglu:
        return 7.0 if not limit else (None if limit == float("inf") else limit)
    return None if not limit or limit == float("inf") else limit


def _reference(p, activation, limit):
    """fp32 MoE over every token and expert, with the clamp the call asks for."""
    limit = _act_limit(activation, limit)
    inp, w1, w2 = p["inp"], p["w1_raw"], p["w2_raw"]
    ids, weights = p["topk_ids"], p["topk_weights"]
    out = torch.zeros(inp.shape, device=inp.device, dtype=torch.float32)
    for expert in range(w1.shape[0]):
        rows, slots = torch.where(ids == expert)
        if rows.numel() == 0:
            continue
        gate, up = F.linear(inp[rows].float(), w1[expert].float()).chunk(2, dim=-1)
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        if activation == ActivationType.Swiglu:
            hidden = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
        else:
            hidden = F.silu(gate) * up
        y = F.linear(hidden, w2[expert].float())
        out.index_add_(0, rows, y * weights[rows, slots, None].float())
    return out


def _max_err(ref, out):
    return (out.float() - ref).abs().max().item() / ref.abs().max().item()


def _check_batch_invariant(p, out, deterministic, alone=1000, **kwargs):
    for _ in range(2):
        assert torch.equal(
            _run(p, slice(None), deterministic, **kwargs), out
        ), "differs from run to run"
    for k in _PREFIXES:
        assert torch.equal(
            _run(p, slice(0, k), deterministic, **kwargs), out[:k]
        ), f"first {k} tokens differ from the same tokens in the full batch"
    assert torch.equal(
        _run(p, slice(alone, alone + 1), deterministic, **kwargs),
        out[alone : alone + 1],
    ), "a token alone differs from the same token in the full batch"


def _check_accuracy(p, out, activation, limit):
    """As accurate as the default, and the clamp is applied."""
    ref = _reference(p, activation, limit)
    default = _run(p, slice(None), False, activation=activation, swiglu_limit=limit)
    err = _max_err(ref, out)
    assert err <= _MAX_ERR, f"max error {err:.3e} of the largest reference value"
    ld = _cos_diff(ref, out.float())
    ld_default = _cos_diff(ref, default.float())
    assert (
        ld <= ld_default * 1.05 + 1e-7
    ), f"cos/logits_diff vs the fp32 reference {ld:.3e}, default {ld_default:.3e}"
    if _act_limit(activation, limit) is not None:
        unclamped = _reference(p, activation, float("inf"))
        err_u = _max_err(unclamped, out)
        assert err_u > 4 * err, (
            f"clamp not applied: error {err:.3e} vs the clamped reference, "
            f"{err_u:.3e} vs the unclamped one"
        )


@_SKIP
@pytest.mark.parametrize(
    "model_dim,inter_dim,E,topk",
    [_SHAPE, (4096, 512, 128, 8), (1024, 256, 32, 4)],
)
@pytest.mark.parametrize("limit", [None, 7.0, 10.0])
def test_deterministic_silu(model_dim, inter_dim, E, topk, limit):
    """SiLU without a clamp and with two clamps: the main shape, the a16w16
    server shape and a small one."""
    p = _problem(_M, model_dim, inter_dim, E, topk)
    kw = {"swiglu_limit": limit}
    out = _run(p, slice(None), True, **kw)
    assert not out.isnan().any().item(), "deterministic output contains NaN"
    _check_accuracy(p, out, ActivationType.Silu, limit)
    _check_batch_invariant(p, out, True, **kw)


@_SKIP
@pytest.mark.parametrize("limit", [None, 7.0])
def test_deterministic_swiglu(limit):
    """SwiGLU: None clamps at its default, 7.0."""
    p = _problem(_M, *_SHAPE)
    kw = {"activation": ActivationType.Swiglu, "swiglu_limit": limit}
    out = _run(p, slice(None), True, **kw)
    assert not out.isnan().any().item(), "deterministic output contains NaN"
    _check_accuracy(p, out, ActivationType.Swiglu, limit)
    _check_batch_invariant(p, out, True, **kw)


@_SKIP
def test_deterministic_silu_sentinels_do_not_clamp():
    """None, 0 and inf are the same unclamped SiLU, bitwise."""
    p = _problem(64, *_SHAPE)
    out = _run(p, slice(None), True)
    for limit in (0.0, float("inf")):
        assert torch.equal(_run(p, slice(None), True, swiglu_limit=limit), out)
    assert not torch.equal(_run(p, slice(None), True, swiglu_limit=7.0), out)


@_SKIP
@pytest.mark.parametrize("limit", [None, 7.0])
def test_default_is_not_batch_invariant(limit):
    """Negative control: the same check fails with deterministic=False, on CK
    (no clamp) and on the a16w16 FlyDSL kernels (clamp)."""
    p = _problem(_M, *_SHAPE)
    kw = {"swiglu_limit": limit}
    out = _run(p, slice(None), False, **kw)
    with pytest.raises(AssertionError):
        _check_batch_invariant(p, out, False, **kw)


@_SKIP
@pytest.mark.parametrize("M,tile_m", [(64, 16), (384, 32), (2304, 64)])
def test_deterministic_repeatable_at_each_tile(M, tile_m):
    """Ten identical calls at each tile height give the same bits: a kernel can
    vary from run to run at one tile only."""
    _, _, E, topk = _SHAPE
    assert fused_moe_module._deterministic_bf16_block_m(M, topk, E) == tile_m
    p = _problem(M, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    for i in range(9):
        assert torch.equal(_run(p, slice(None), True, **kw), out), f"call {i + 2}"


@_SKIP
def test_deterministic_across_16384_tokens():
    """A large batch, across 4,096 and 16,384 tokens (where the untuned default's
    tile height grows from 32 to 64)."""
    M = 16400
    p = _problem(M, *_SHAPE)
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    assert not out.isnan().any().item(), "deterministic output contains NaN"
    assert torch.equal(_run(p, slice(None), True, **kw), out), "differs run to run"
    for k in (4096, 16383, 16384, 16385):
        assert torch.equal(
            _run(p, slice(0, k), True, **kw), out[:k]
        ), f"first {k} tokens differ from the same tokens in the full batch"
    for i in (0, 16390):
        assert torch.equal(
            _run(p, slice(i, i + 1), True, **kw), out[i : i + 1]
        ), f"token {i} alone differs from the same token in the full batch"


@_SKIP
@pytest.mark.parametrize("M", [1, 8, 64, 300])
def test_deterministic_zero_routing_weights(M):
    """Routes with zero weight must not change a token's result: half the tokens
    keep only their first route. Accuracy as with nonzero weights, and a token
    alone matches the same token in the batch. Dropped routes (topk_ids -1)
    give the same result as zero-weight ones, also when the token's kept route
    is expert 0."""
    p = _problem(M, *_SHAPE)
    E = _SHAPE[2]
    # Every token's first route goes to expert 0; the shift keeps a token's
    # experts distinct.
    p["topk_ids"] = (p["topk_ids"] - p["topk_ids"][:, :1]) % E
    p["topk_weights"][::2, 1:] = 0
    kw = {"swiglu_limit": 7.0}
    out = _run(p, slice(None), True, **kw)
    ref = _reference(p, ActivationType.Silu, 7.0)
    err = _max_err(ref, out)
    assert err <= _MAX_ERR, f"max error {err:.3e} with zero routing weights, M={M}"
    for i in range(min(M, 4)):
        alone = _run(p, slice(i, i + 1), True, **kw)
        assert torch.equal(alone, out[i : i + 1]), f"token {i} alone differs"
    p["topk_ids"][::2, 1:] = -1
    for _ in range(2):
        dropped = _run(p, slice(None), True, **kw)
        assert torch.equal(
            dropped, out
        ), "dropped routes differ from zero-weight routes"


@_SKIP
@pytest.mark.parametrize("capacity,local", [(2, 1), (8, 3), (300, 129)])
def test_deterministic_num_local_tokens(capacity, local):
    """With num_local_tokens below the batch capacity, the local tokens match the
    same tokens run alone."""
    p = _problem(capacity, *_SHAPE)
    n_local = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    out = _run(p, slice(None), True, num_local_tokens=n_local)
    alone = _run(p, slice(0, local), True)
    assert torch.equal(out[:local], alone), "local tokens differ"


@_SKIP
def test_deterministic_rejects_unsupported(monkeypatch):
    """Configurations the deterministic path cannot run raise instead of running a
    path whose results would depend on the batch."""
    E, model_dim, inter_dim = 4, 256, 128
    p = _problem(8, model_dim, inter_dim, E, 2)

    def call(w1=None, w2=None, inp=None, **kw):
        args = {"deterministic": True, "quant_type": QuantType.No}
        args.update(kw)
        return fused_moe(
            p["inp"] if inp is None else inp,
            p["w1"] if w1 is None else w1,
            p["w2"] if w2 is None else w2,
            p["topk_weights"],
            p["topk_ids"],
            **args,
        )

    def rejects(match, **kw):
        with pytest.raises(NotImplementedError, match=match):
            call(**kw)

    fp16 = {
        "inp": p["inp"].half(),
        "w1": shuffle_weight(p["w1_raw"].half()),
        "w2": shuffle_weight(p["w2_raw"].half()),
    }
    rejects(r"weights torch.float16 \(bf16 only\)", **fp16)
    rejects(r"output dtype torch.float16", dtype=dtypes.fp16)
    rejects(r"activation dtype .* \(bf16 only\)", quant_dtype_a=dtypes.fp8)
    rejects(r"stage-2 activation dtype", quant_dtype_a2=dtypes.fp8)
    rejects("SwiGLU or SiLU only", activation=ActivationType.Gelu)
    rejects("separated only", gate_mode=GateMode.INTERLEAVE.value)
    rejects("not both preshuffled", w2=p["w2_raw"])
    rejects("non-g1u1", w1=shuffle_weight(p["w1_raw"][:, :inter_dim].contiguous()))
    rejects("doweight_stage1", doweight_stage1=True)
    rejects(
        "expert-parallel masking",
        expert_mask=torch.ones(E, dtype=dtypes.i32, device="cuda"),
    )
    rejects(
        "prequantized activations",
        a1_scale=torch.ones(1, dtype=torch.float32, device="cuda"),
    )
    rejects(r"block_size_M=32 \(uses 16\)", block_size_M=32)
    rejects("padding", hidden_pad=128)
    rejects(
        "per-expert bias",
        bias1=torch.zeros((E, 2 * inter_dim), dtype=torch.float32, device="cuda"),
    )
    q = _problem(8, 192, inter_dim, E, 2)
    rejects("hidden size 192", inp=q["inp"], w1=q["w1"], w2=q["w2"])
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx950")
    rejects("gfx942 only")


def test_reduce_names_registered_but_not_searched():
    """The a16w16 reduce names deterministic mode pins are registered; the list
    the tuner and moev2 search stays atomic-only."""
    from aiter.ops.flydsl.moe_kernels import (
        get_flydsl_kernel_params,
        get_flydsl_stage2_kernels_a16w16,
    )

    for tile_m in (16, 32, 64):
        params = get_flydsl_kernel_params(
            f"flydsl_moe2_abf16_wbf16_bf16_t{tile_m}x128x128_reduce"
        )
        assert params is not None and params["mode"] == "reduce"
    for name in ("t128x128x128_reduce", "t32x128x256_reduce"):
        assert get_flydsl_kernel_params(f"flydsl_moe2_abf16_wbf16_bf16_{name}") is None
    searched = get_flydsl_stage2_kernels_a16w16("bf16")
    assert searched and all(k["mode"] == "atomic" for k in searched.values())


@pytest.mark.parametrize("limit,stage1", [(None, ck_moe_stage1), (7.0, None)])
def test_default_dispatch_unchanged(monkeypatch, limit, stage1):
    """deterministic=False still selects CK without a clamp and the atomic a16w16
    kernels with one, for the main shape."""
    monkeypatch.setenv("AITER_BYPASS_TUNE_CONFIG", "1")
    monkeypatch.setattr(fused_moe_module, "get_gfx", lambda: "gfx942")
    monkeypatch.setattr(fused_moe_module, "get_gfx_runtime", lambda: "gfx942")
    get_2stage_cfgs.cache_clear()
    model_dim, inter_dim, E, topk = _SHAPE
    try:
        for token, tile_m in ((4, 16), (2048, 32), (16384, 64)):
            md = get_2stage_cfgs(
                token=token,
                model_dim=model_dim,
                inter_dim=inter_dim,
                expert=E,
                topk=topk,
                dtype=dtypes.bf16,
                q_dtype_a=dtypes.bf16,
                q_dtype_w=dtypes.bf16,
                q_type=QuantType.No,
                use_g1u1=True,
                activation=ActivationType.Silu,
                doweight_stage1=False,
                hidden_pad=0,
                intermediate_pad=0,
                is_shuffled=True,
                opus_weights_shuffled=True,
                swiglu_limit=limit,
            )
            func = getattr(md.stage1, "func", md.stage1)
            if stage1 is not None:
                assert func is stage1
                continue
            assert func is _flydsl_stage1_wrapper
            assert md.block_m == tile_m
            assert md.stage2.keywords["kernelName"] == (
                f"flydsl_moe2_abf16_wbf16_bf16_t{tile_m}x128x128_atomic"
            )
    finally:
        get_2stage_cfgs.cache_clear()


@benchmark()
def test_fused_moe_bf16(token, model_dim, inter_dim, E, topk, limit, repeat):
    """Latency of the default and the deterministic path (SiLU), each checked
    against the fp32 reference. The median of ``repeat`` measurements, each the
    mean of run_perftest's iterations, and their spread."""
    p = _problem(token, model_dim, inter_dim, E, topk)
    kw = {"swiglu_limit": limit}
    ref = _reference(p, ActivationType.Silu, limit)

    # gate/up and down projections; bf16 weights of the experts the tokens use,
    # bf16 activations in and out.
    flops = 2 * token * topk * 3 * model_dim * inter_dim
    used = p["topk_ids"].unique().numel()
    nbytes = used * 3 * model_dim * inter_dim * 2 + 2 * (2 * token * model_dim)

    ret = {"gfx": get_gfx_runtime()}
    for name, deterministic in (("default", False), ("deterministic", True)):
        times = []
        for _ in range(repeat):
            # One copy of the arguments: rotating copies of every expert's
            # weights would not fit, and the weights exceed the caches anyway.
            out, us = run_perftest(
                _run, p, slice(None), deterministic, num_rotate_args=1, **kw
            )
            times.append(us)
        us = statistics.median(times)
        ret[f"{name} us"] = us
        ret[f"{name} spread %"] = 100 * (max(times) - min(times)) / us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        err = _max_err(ref, out)
        assert err <= _MAX_ERR, f"{name}, token={token}: max error {err:.3e}"
        ret[f"{name} err"] = err
    ret["deterministic / default"] = ret["deterministic us"] / ret["default us"]
    return ret


test_fused_moe_bf16.__test__ = False


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fused_moe(deterministic=True) with bf16 weights unsupported on %s; "
            "skipping",
            get_gfx_runtime(),
        )
        return 0

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="fused_moe(deterministic=True) for BF16 MoE: checks and latency",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=[1, 8, 32, 128, 256, 1024, 4096, 16384],
        help="""Tokens.
    e.g.: -t 1 256""",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[_SHAPE],
        help="""model_dim, inter_dim, experts, topk.
    e.g.: -s 2048,768,128,8""",
    )
    parser.add_argument(
        "-l",
        "--limit",
        type=float,
        nargs="*",
        default=[0.0, 7.0],
        help="""SiLU swiglu_limit; 0 is unset (the default runs CK), a finite value
    runs the default on the FlyDSL a16w16 kernels.
    e.g.: -l 0 7""",
    )
    parser.add_argument(
        "-r",
        "--repeat",
        type=int,
        default=3,
        help="Latency measurements per point; the table has their median.",
    )
    parser.add_argument(
        "--skip-checks", action="store_true", help="Run only the latency sweep."
    )
    args = parser.parse_args()

    if not args.skip_checks:
        aiter.logger.info("fused_moe deterministic bf16: running correctness checks...")
        status = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
        if status != pytest.ExitCode.OK:
            aiter.logger.error(
                "fused_moe deterministic bf16: checks failed (pytest exit %s); "
                "skipping perf sweep",
                int(status),
            )
            return 1

    df = []
    for (model_dim, inter_dim, E, topk), limit, token in itertools.product(
        args.shape, args.limit, args.token
    ):
        df.append(
            test_fused_moe_bf16(
                token, model_dim, inter_dim, E, topk, limit, args.repeat
            )
        )
    df = pd.DataFrame(df)
    aiter.logger.info(
        "fused_moe deterministic bf16 summary (markdown):\n%s",
        df.to_markdown(index=False),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
