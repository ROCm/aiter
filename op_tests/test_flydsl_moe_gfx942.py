# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Regression tests for the gfx942 FlyDSL whole-MoE backend.

Its tuned rows use cu_num=80 (MI308X), so test_moe_2stage.py skips them on
runners with another CU count. This test runs every shipped config through the
registered backend on any gfx942 device, checks the compact Down task table
for both MI308X and MI300X CU counts, and checks the padded sorted reduction.
"""

import argparse
import dataclasses
import functools
import itertools
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

import aiter
import aiter.fused_moe as fused_moe_module
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    AUX_SORT_OPUS,
    fused_moe,
    fused_moe_prepare_stage2,
    fused_moe_run_stage2,
    fused_topk,
    get_2stage_cfgs,
    moe_sorting,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.fused_moe_registry import (
    FusedMoeRequest,
    make_fused_moe_impl_kernel_name,
    resolve_fused_moe_impl,
)
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num, get_gfx
from aiter.moev2.dispatch import tuned
from aiter.moev2.dispatch.resolver import select_row
from aiter.moev2.problem import MoeProblem
from aiter.moev2.segments.whole_graph import WholeGraph
from aiter.ops.flydsl import fused_moe_gfx942
from aiter.ops.flydsl.fused_moe_gfx942 import (
    Config,
    _gateup_output,
    _Problem,
    _quant_per_tensor,
    get_tune_space,
)
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import (
    gemm2_8x1_compact as compact,
)
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8 import sorted_sum
from aiter.ops.flydsl.kernels.moe_gemm_2stage.gfx9_fp8.common import _ptr
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

IMPL = "flydsl_gfx942"
QUANTS = {
    "no": QuantType.No,
    "per_tensor": QuantType.per_Tensor,
    "ptpc": QuantType.per_Token,
    # int8 weights and activations, one scale per expert and per activation tensor.
    "int8": QuantType.per_Tensor,
}
ACTIVATIONS = {
    "silu": ActivationType.Silu,
    "swiglu": ActivationType.Swiglu,
    "gelu": ActivationType.Gelu,
}
# MI300X then MI308X, the order in which a cached launcher meets a smaller device.
CU_COUNTS = (304, 80)
GUARD, CANARY = 64, -123
# FP8 rounding moves an element by at most 0.28 token RMS from the torch reference.
ELEMENT_ERR_LIMIT = 1.0
# FP8 rounding reaches 0.076 per token; one misrouted route gives about 0.67.
TOKEN_ERR_LIMIT = 0.2
LOGITS_DIFF_LIMIT = 1e-3
# Prefill paths of one case share Gate/Up and quantization and agree to BF16 rounding.
PATH_DIFF_LIMIT = 0.1


def guarded_task_buffers(sorted_expert_ids, experts, cu_count):
    """allocate_task_buffers with canaries before and after every buffer."""
    full, tail = compact.task_capacities(sorted_expert_ids.numel(), experts, cu_count)
    storages, buffers = [], []
    for shape in ((full, 2), (tail, 2), (2,)):
        storage = torch.full(
            (torch.Size(shape).numel() + 2 * GUARD,),
            CANARY,
            dtype=torch.int32,
            device=sorted_expert_ids.device,
        )
        storages.append(storage)
        buffers.append(storage[GUARD:-GUARD].view(shape))
    return storages, buffers


def check_guards(storages):
    for storage in storages:
        assert bool((storage[:GUARD] == CANARY).all()), "write before a buffer"
        assert bool((storage[-GUARD:] == CANARY).all()), "write after a buffer"


def check_tasks(blocks, experts, cu_count, full_tasks, tail_tasks, counts):
    """Check the split policy and that each block is covered once by its expert."""
    sizes = [0] * experts
    for expert in blocks:
        sizes[expert] += 1
    full = sum(size // 4 for size in sizes)
    tail = sum(size % 4 for size in sizes)
    remainder = full % cu_count
    split = 0
    if remainder and remainder * compact._SPLIT_DEN < cu_count * compact._SPLIT_NUM:
        split = remainder
    # The kernel caps the split at the free tail capacity.
    split = min(split, (tail_tasks.shape[0] - tail) // 4)
    expected = [(full - split) * 256, (tail + 4 * split) * 64]
    assert counts.tolist() == expected, f"counts {counts.tolist()} != {expected}"
    coverage = [0] * len(blocks)
    for tasks, rows, count in (
        (full_tasks, 256, full - split),
        (tail_tasks, 64, tail + 4 * split),
    ):
        assert count <= tasks.shape[0], "task count exceeds its buffer"
        for start, expert in tasks[:count].tolist():
            assert start % 64 == 0 and 0 <= start and start + rows <= 64 * len(blocks)
            for block in range(start // 64, (start + rows) // 64):
                assert blocks[block] == expert, "task routed to another expert"
                coverage[block] += 1
    assert coverage == [1] * len(blocks), "blocks not covered exactly once"
    return full - split, tail + 4 * split


def task_scenarios(cu_count):
    """Map a scenario to (experts, [(expert, M64 blocks)]) in metadata order."""
    # Largest remainder of the final full-task CU round that is still split.
    split = (cu_count * compact._SPLIT_NUM - 1) // compact._SPLIT_DEN
    return {
        "empty": (4, []),
        "tails_only": (8, [(1, 1), (3, 2), (6, 3)]),
        "single_expert": (1, [(0, 8)]),
        "full_round": (2, [(1, 4 * cu_count)]),
        "split_limit": (2, [(0, 4 * (cu_count + split)), (1, 3)]),
        "no_split": (2, [(0, 4 * (cu_count + split + 1)), (1, 3)]),
        # Every expert has one full task and three tails, filling the tail capacity.
        "tail_capacity": (split, [(expert, 7) for expert in range(split)]),
        # 60 full tasks split into tails with 304 CUs but not with 80.
        "cu_dependent": (1, [(0, 240)]),
        "experts_2048": (2048, [(expert, 1 + expert % 7) for expert in range(2048)]),
    }


# One launcher per expert count serves every CU count, like the cached builder.
build_task_table = functools.cache(compact.build_task_table)


@benchmark()
def test_task_table(scenario, cu_count, buffer_cu_count):
    experts, runs = task_scenarios(cu_count)[scenario]
    blocks = [expert for expert, size in runs for _ in range(size)]
    # Padding names a real expert, so reading past the valid blocks breaks a run.
    metadata = torch.tensor(blocks + [0] * 4, dtype=torch.int32)
    valid_rows = torch.tensor([64 * len(blocks)], dtype=torch.int32)
    storages, (full_tasks, tail_tasks, counts) = guarded_task_buffers(
        metadata, experts, buffer_cu_count
    )
    launcher = build_task_table(experts)
    pointers = [_ptr(t) for t in (metadata, valid_rows, full_tasks, tail_tasks, counts)]

    def build():
        _run_compiled(
            launcher,
            *pointers,
            cu_count,
            tail_tasks.shape[0],
            torch.cuda.current_stream(),
        )
        return counts

    _, us = run_perftest(build)
    full, tail = check_tasks(blocks, experts, cu_count, full_tasks, tail_tasks, counts)
    check_guards(storages)
    if scenario == "tail_capacity" and buffer_cu_count == cu_count:
        assert tail == tail_tasks.shape[0], "tail capacity is not tight"
    nbytes = metadata.nbytes + valid_rows.nbytes + 8 * (full + tail) + counts.nbytes
    return {
        "blocks": len(blocks),
        "full tasks": full,
        "full capacity": full_tasks.shape[0],
        "tail tasks": tail,
        "tail capacity": tail_tasks.shape[0],
        "us": us,
        "TB/s": nbytes / us / 1e6,
    }


@benchmark()
def test_sorted_sum(token, model_dim, topk, padding):
    dtype = dtypes.bf16
    experts = max(4, topk)
    ids = (torch.arange(token * topk).reshape(token, topk) % experts).to(torch.int32)
    # Sorting keeps one route of a repeated expert ID and gives the others -1.
    ids[-1] = 0
    weights = torch.ones((token, topk), dtype=torch.float32)
    storage = torch.full((token * model_dim + 2 * GUARD,), CANARY, dtype=dtype)
    _, _, sorted_experts, _, output, _, loc_ids = moe_sorting(
        ids,
        weights,
        experts,
        model_dim,
        dtype,
        64,
        output=storage[GUARD:-GUARD].view(token, model_dim),
        output_aux=AUX_SORT_OPUS,
    )
    valid = loc_ids.view(token, topk) >= 0
    assert int((~valid).sum()) == topk - 1, "repeated expert IDs kept extra routes"
    # Specialized Down rows carry padding that holds canaries the sum must skip.
    down_output = torch.full(
        (sorted_experts.numel() * 64, model_dim + padding // 2), CANARY, dtype=dtype
    )
    routes = torch.randn((token, topk, model_dim)).to(dtype)
    down_output[loc_ids.view(token, topk)[valid].long(), :model_dim] = routes[valid]
    reference = torch.zeros((token, model_dim))
    for route in range(topk):
        reference = reference + routes[:, route].float() * valid[:, route, None]
    reduce = sorted_sum(topk, model_dim, padding)

    def run():
        reduce(loc_ids, down_output, output, token)
        return output

    actual, us = run_perftest(run)
    err = checkAllclose(
        reference.to(dtype).float(),
        actual.float(),
        rtol=0,
        atol=0,
        msg=f"sorted_sum padding={padding}",
    )
    assert err == 0, "padded sorted reduction is not exact"
    check_guards([storage])
    flops = token * model_dim * (topk - 1)
    nbytes = token * model_dim * (topk + 1) * output.element_size() + loc_ids.nbytes
    return {
        "us": us,
        "TFLOPS": flops / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
    }


def test_config_strings():
    for encoded in get_tune_space():
        assert Config.from_string(encoded).to_string() == encoded
    # Rows tuned before the Down suffix existed keep loading as the default Down.
    for legacy in ("16_16_16_False", "64_128_128_True", "64_256_128_True"):
        assert Config.from_string(legacy) == Config.from_string(f"{legacy}:default:0")
    # Tiles without the direct-decoding flag keep their meaning.
    assert Config.from_string("16_16_16_False_False:default:0") == Config.from_string(
        "16_16_16_False:default:0"
    )
    for invalid in (
        "64_256_128_True:default",
        "64_256_128_True:default:0:0",
        "64_256_128_Maybe",
        "64_256_True",
        "64_256_128_True:default:128",
        "64_256_128_True:8x2:128",
        "16_16_16_False:8x1_compact:128",
        "16_16_16_False_Maybe:default:0",
        "16_16_16_False_True_False:default:0",
        "16_16_16_True_True:default:0",
        "16_16_16_False_True:1x4_64x256:128",
        "64_128_64_False_True:default:0",
        "64_128_128_True:1x4_ktiled:128",
        "16_128_64_False:1x4_ktiled:0",
    ):
        try:
            Config.from_string(invalid)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid config {invalid!r}")
    # BF16 inter_dim 640 overflows the Down LDS at M64 and fits at M32.
    wide = _Problem(2048, 513, 1280, 2560, 2560, 640, 11, "no")
    assert Config.from_string("64_128_128_True").unsupported_reason(wide)
    assert Config.from_string("32_128_128_True").unsupported_reason(wide) is None
    # The FP8 Down tile of an M32 config holds whole 256-thread copies only when
    # inter_dim is a multiple of 128; "" is the tuner's shape-only probe.
    for quant in ("", "ptpc", "per_tensor"):
        m32 = Config.from_string("32_128_128_True")
        assert m32.unsupported_reason(
            _Problem(2048, 513, 640, 2560, 2560, 320, 11, quant)
        )
        assert not m32.unsupported_reason(
            _Problem(2048, 513, 768, 2560, 2560, 384, 11, quant)
        )
    # The K-tiled Down path has no inter_dim limit and takes per-tensor weights.
    ktiled = Config.from_string("64_128_128_True:1x4_ktiled:0")
    wide = _Problem(512, 8, 8192, 6144, 6144, 4096, 2, "per_tensor")
    assert ktiled.unsupported_reason(wide) is None
    assert ktiled.unsupported_reason(dataclasses.replace(wide, quant_type="ptpc"))
    assert ktiled.unsupported_reason(_Problem(512, 8, 640, 2560, 2560, 320, 2, ""))
    # int8 weights run on no other path.
    int8 = dataclasses.replace(wide, int8_weights=True)
    assert ktiled.unsupported_reason(int8) is None
    for config in (
        "16_16_16_False",
        "16_16_16_False_True",
        "16_128_64_False",
        "64_128_128_True:default:0",
        "64_128_128_True:1x4_64x256:128",
        "64_128_128_True:8x1_compact:128",
    ):
        for batch in (1, 2, 512):
            reason = Config.from_string(config).unsupported_reason(
                dataclasses.replace(int8, batch=batch)
            )
            assert reason and "int8" in reason, (config, batch)
    batch1 = _Problem(1, 8, 256, 512, 512, 128, 2, "no")
    assert Config.from_string("16_16_16_False").unsupported_reason(batch1) is None
    for tile in ("32_16_16_False", "16_16_32_False", "16_128_64_False"):
        assert Config.from_string(tile).unsupported_reason(batch1), tile


def test_num_local_tokens_dispatch():
    """A FlyDSL row of the batch-1, direct or 16-row decoding kernels keeps a
    call with num_local_tokens; a per-token FP8 row of a sorted 32-row or
    64-row tile keeps it only with a clamped SiLU, as before. A clamped SiLU
    whose inter_dim CK cannot clamp (not a multiple of 128) and no FlyDSL row
    in use takes the FlyDSL default for its token count."""
    configs = Path(aiter.__file__).parent / "configs/model_configs"
    qwen_csv = configs / "qwen3_5_35b_fp8_ptpc_tuned_fmoe.csv"
    qwen, v41 = (2048, 512, 257, 9), (5120, 576, 385, 7)
    qwen128 = (2048, 128, 257, 9)

    def kernel(shape, token, limit, has_num_local_tokens, is_ep=False, bypass="0"):
        env = {"AITER_CONFIG_FMOE": str(qwen_csv), "AITER_BYPASS_TUNE_CONFIG": bypass}
        with patch.dict(os.environ, env), patch(
            "aiter.fused_moe.cfg_2stages", None
        ), patch("aiter.fused_moe.get_cu_num", return_value=80), patch(
            # Returns the chosen kernel name in place of its implementation.
            "aiter.fused_moe.resolve_fused_moe_impl",
            lambda name: name if name.startswith("impl__") else None,
        ):
            AITER_CONFIGS.get_config_file.cache_clear()
            get_2stage_cfgs.cache_clear()
            try:
                return get_2stage_cfgs(
                    token, *shape, dtypes.bf16, dtypes.fp8, dtypes.fp8,
                    QuantType.per_Token, True, ActivationType.Silu, False, 0, 0,
                    is_ep=is_ep, swiglu_limit=limit,
                    has_num_local_tokens=has_num_local_tokens,
                ).full_impl  # fmt: skip
            finally:
                get_2stage_cfgs.cache_clear()
                AITER_CONFIGS.get_config_file.cache_clear()

    def flydsl(config):
        return make_fused_moe_impl_kernel_name(IMPL, config)

    # The row differs from the default, so keeping it and falling back differ.
    row = flydsl("64_256_128_True:default:0")
    assert kernel(qwen, 1024, None, False) == row
    assert kernel(qwen, 1024, None, True) is None
    assert kernel(qwen, 1024, 10.0, True) == row
    for token, config in (
        (1, "16_16_16_False:default:0"),
        (4, "16_16_16_False_True:default:0"),
        (32, "16_16_16_False:default:0"),
        (128, "16_128_64_False:default:0"),
    ):
        assert kernel(qwen128, token, None, True) == flydsl(config), token
    assert kernel(qwen128, 1024, None, False) == flydsl(
        "64_128_256_True:1x4_64x256:128"
    )
    assert kernel(qwen128, 1024, None, True) is None
    # Against the untuned CK default a sorted tile keeps the count: SwiGLU.
    with patch("aiter.fused_moe.cfg_2stages", None), patch(
        "aiter.fused_moe.get_cu_num", return_value=80
    ):
        get_2stage_cfgs.cache_clear()
        try:
            swiglu = get_2stage_cfgs(
                1024, 6144, 384, 128, 4, dtypes.bf16, dtypes.fp8, dtypes.fp8,
                QuantType.per_Token, True, ActivationType.Swiglu, False, 0, 0,
                has_num_local_tokens=True,
            )  # fmt: skip
            assert swiglu.full_impl is not None
        finally:
            get_2stage_cfgs.cache_clear()
    for token, config in (
        (1, "16_16_16_False:default:0"),
        (2, "16_16_16_False_True:default:0"),
        (32, "16_128_64_False:default:0"),
        (512, "64_128_128_True:default:0"),
    ):
        assert kernel(v41, token, 10.0, True) == flydsl(config), token
    # inter_dim 512 is a multiple of 128, so bypass uses the CK runtime-limit
    # stage-1. The whole-graph default would clamp BF16 activations.
    assert kernel(qwen, 1024, 10.0, True, bypass="1") is None
    # inter_dim 576 is not. Bypass still takes the FlyDSL default.
    assert kernel(v41, 1024, 10.0, True, bypass="1") == flydsl(
        "64_128_128_True:default:0"
    )
    # Not under EP, nor without an active clamp (vLLM sends 0.0 for none).
    assert kernel(qwen, 1, 10.0, True, is_ep=True) is None
    for limit in (None, 0.0):
        assert kernel(v41, 1, limit, True) is None


def test_gelu_doweight_dispatch():
    """A FlyDSL row keeps a doweight_stage1 call, with or without
    num_local_tokens, and a GELU call only when it is tuned for GELU: a SiLU
    row found through the act_type-agnostic table keeps the default heuristics.
    aiter.moev2 makes the same choices."""
    configs = Path(aiter.__file__).parent / "configs/model_configs"
    rows = pd.read_csv(configs / "hunyuan3_fp8_per_tensor_tuned_fmoe.csv")
    rows = rows[rows["token"].isin((1, 2, 4))].copy()
    # Token 1 stays a SiLU row; 2 becomes a GELU row and 4 a doweight_stage1 row.
    rows.loc[rows["token"] == 2, "act_type"] = "ActivationType.Gelu"
    rows.loc[rows["token"] == 4, "doweight_stage1"] = 1
    shape = (4096, 192, 192, 8)

    def kernel(token, activation, doweight_stage1, has_num_local_tokens=False):
        args = (
            token, *shape, dtypes.bf16, dtypes.fp8, dtypes.fp8,
            QuantType.per_Tensor, True, activation, doweight_stage1, 0, 0,
        )  # fmt: skip
        kwargs = {"has_num_local_tokens": has_num_local_tokens}
        legacy = get_2stage_cfgs(*args, **kwargs).full_impl
        problem = MoeProblem.from_legacy_key(*args, **kwargs, arch="gfx942", cu_num=80)
        row = tuned.lookup(problem)
        name = str(row["kernelName1"])
        kept = WholeGraph().check_row(problem, row, name) is None
        assert kept == (legacy is not None), (token, activation, doweight_stage1)
        return legacy

    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "tuned_fmoe.csv"
        rows.to_csv(csv, index=False)
        with patch.dict(os.environ, {"AITER_CONFIG_FMOE": str(csv)}), patch(
            "aiter.fused_moe.cfg_2stages", None
        ), patch("aiter.fused_moe.get_cu_num", return_value=80), patch(
            # Returns the chosen kernel name in place of its implementation.
            "aiter.fused_moe.resolve_fused_moe_impl",
            lambda name: name if name.startswith("impl__") else None,
        ):
            AITER_CONFIGS.get_config_file.cache_clear()
            get_2stage_cfgs.cache_clear()
            try:
                batch1 = make_fused_moe_impl_kernel_name(
                    IMPL, "16_16_16_False:default:0"
                )
                direct = make_fused_moe_impl_kernel_name(
                    IMPL, "16_16_16_False_True:default:0"
                )
                assert kernel(1, ActivationType.Silu, False) == batch1
                assert kernel(1, ActivationType.Gelu, False) is None
                assert kernel(2, ActivationType.Gelu, False) == direct
                assert kernel(4, ActivationType.Silu, True) == direct
                assert kernel(4, ActivationType.Silu, True, True) == direct
                assert kernel(1, ActivationType.Gelu, False, True) is None
            finally:
                get_2stage_cfgs.cache_clear()
                AITER_CONFIGS.get_config_file.cache_clear()


def test_dp_shared_expert_replaced_rows():
    """aiter.fused_moe_dp_shared_expert reads the shipped tuned_fmoe.csv itself and
    launches CK / ASM stage kernels only: it must load the table on every arch,
    resolve the key of a moved row to the row that the FlyDSL row replaced
    (_tag flydsl_fallback), and never hand a whole-MoE implementation name to a
    stage kernel."""
    import aiter.fused_moe_dp_shared_expert as dp_moe

    tune_file = os.path.join(dp_moe.AITER_ROOT_DIR, "aiter/configs/tuned_fmoe.csv")
    df = tuned.ensure_gfx_column(pd.read_csv(tune_file))
    keys = tuned.index_columns(False)
    tags = df["_tag"].fillna("").astype(str).str.strip()
    replaced = df[tags == "flydsl_fallback"].set_index(keys)
    live = df[tags == ""].set_index(keys)
    whole = live[live["kernelName1"].astype(str).str.startswith("impl__")]

    def torch_dtype(name):
        return getattr(torch, name.split(".")[-1])

    def resolve(row_key):
        (_, _, token, model_dim, inter_dim, expert, topk, act, dtype, q_dtype_a,
         q_dtype_w, q_type, use_g1u1, doweight) = row_key  # fmt: skip
        return dp_moe.get_2stage_cfgs(
            int(token), int(model_dim), int(inter_dim), int(expert), int(topk),
            torch_dtype(dtype), torch_dtype(q_dtype_a), torch_dtype(q_dtype_w),
            getattr(QuantType, q_type.split(".")[-1]), bool(use_g1u1),
            getattr(ActivationType, act.split(".")[-1]), bool(doweight),
        )  # fmt: skip

    for gfx, cu_num in (("gfx942", 80), ("gfx950", 256)):
        with patch.object(dp_moe, "cfg_2stages", None), patch.object(
            dp_moe, "get_cu_num", return_value=cu_num
        ), patch.object(dp_moe, "get_gfx_runtime", return_value=gfx):
            dp_moe.get_2stage_cfgs.cache_clear()
            try:
                # A key the table does not have: the table itself must load.
                missing = dp_moe.get_2stage_cfgs(
                    3, 4096, 2048, 64, 6, dtypes.bf16, dtypes.bf16, dtypes.bf16,
                    QuantType.No, True, ActivationType.Silu, False,
                )  # fmt: skip
                assert missing.stage1 is not None, gfx
                assert not any(
                    str(row["kernelName1"]).startswith("impl__")
                    for row in dp_moe.cfg_2stages.values()
                ), gfx
                for row_key, row in replaced.iterrows():
                    if row_key[:2] != (gfx, cu_num):
                        continue
                    names = stage_names(resolve(row_key))[:2]
                    assert names == (row["kernelName1"], row["kernelName2"]), row_key
                # A whole-MoE row that replaced nothing is not a row of this path.
                for row_key in whole.index.difference(replaced.index):
                    if row_key[:2] == (gfx, cu_num):
                        assert row_key not in dp_moe.cfg_2stages, row_key
            finally:
                dp_moe.get_2stage_cfgs.cache_clear()
    assert len(replaced) == 0 or (replaced.index.isin(whole.index)).all()


def test_largest_tier_dispatch():
    """A token count above a shape's largest tuned tier takes that tier's row:
    (2560, 640, 513, 11) BF16 at 65536 and 131072 tokens runs the 32768 row,
    the 32-row sorted tile (EDGE_CASES run it at 65536 tokens)."""
    row = make_fused_moe_impl_kernel_name(IMPL, "32_128_128_True:default:0")
    with patch("aiter.fused_moe.cfg_2stages", None), patch(
        "aiter.fused_moe.get_cu_num", return_value=80
    ), patch(
        # Returns the chosen kernel name in place of its implementation.
        "aiter.fused_moe.resolve_fused_moe_impl",
        lambda name: name if name.startswith("impl__") else None,
    ):
        get_2stage_cfgs.cache_clear()
        try:
            for token in (4096, 32768, 65536, 131072):
                chosen = get_2stage_cfgs(
                    token, 2560, 640, 513, 11, dtypes.bf16, dtypes.bf16, dtypes.bf16,
                    QuantType.No, True, ActivationType.Silu, False, 0, 0,
                ).full_impl  # fmt: skip
                assert chosen == row, (token, chosen)
        finally:
            get_2stage_cfgs.cache_clear()


def stage_names(metadata):
    """(stage-1 kernel name, stage-2 kernel name, block_m) of a two-stage config."""
    return tuple(
        getattr(stage, "keywords", {}).get("kernelName")
        for stage in (metadata.stage1, metadata.stage2)
    ) + (int(metadata.block_m),)


def test_replaced_row_dispatch():
    """Every shipped gfx942 FlyDSL row that replaced a tuned CK / ASM row keeps
    that row next to it (_tag flydsl_fallback). A call the FlyDSL row cannot run
    (expert_mask, per-expert bias, a caller block_size_M, a staged call, a BF16
    row count on a sorted tile below 256 routes per expert) runs that row's
    kernels, not the default heuristics; a call it can run keeps the FlyDSL
    row. aiter.moev2 selects the same row."""
    df = tuned.ensure_gfx_column(pd.read_csv(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE))
    df = df[df["cu_num"] == 80].reset_index(drop=True)
    keys = tuned.index_columns(False)
    tags = df["_tag"].fillna("").astype(str).str.strip()
    replaced = df[tags == "flydsl_fallback"].set_index(keys)
    live = df[tags == ""].set_index(keys)
    live = live[live["kernelName1"].astype(str).str.startswith(f"impl__{IMPL}__")]
    pairs = live.join(replaced, rsuffix="_replaced", how="inner")
    # 245 BF16, 165 per-tensor FP8 rows and the per-tensor int8 row are moved.
    assert len(pairs) >= 411, len(pairs)
    # A FlyDSL row that replaced nothing: its calls keep the default heuristics.
    alone = live[~live.index.isin(replaced.index)]
    assert len(alone), "no gfx942 FlyDSL row without a replaced row"

    def resolve(row_key, staged=False, **kwargs):
        (_, _, token, model_dim, inter_dim, expert, topk, act, dtype, q_dtype_a,
         q_dtype_w, q_type, use_g1u1, doweight) = row_key  # fmt: skip
        dt = {str(d): d for d in (dtypes.bf16, dtypes.fp8, dtypes.i8)}
        args = (
            int(token), int(model_dim), int(inter_dim), int(expert), int(topk),
            dt[dtype], dt[q_dtype_a], dt[q_dtype_w],
            getattr(QuantType, q_type.split(".")[-1]), bool(use_g1u1),
            getattr(ActivationType, act.split(".")[-1]), bool(doweight), 0, 0,
        )  # fmt: skip
        resolver = fused_moe_module._staged_2stage_cfgs if staged else get_2stage_cfgs
        metadata = resolver(*args, **kwargs)
        if not staged:
            # aiter.moev2 never sees a staged call.
            problem = MoeProblem.from_legacy_key(
                *args, **kwargs, arch="gfx942", cu_num=80
            )
            selected = select_row(problem, [])
            name = str(selected["kernelName1"]) if selected is not None else ""
            moved = name != tuned.lookup(problem)["kernelName1"]
            kept = (
                not moved
                and not problem.is_ep
                and WholeGraph().check_row(problem, selected, name) is None
            )
            assert kept == (metadata.full_impl is not None), (row_key, kwargs)
            if moved and selected is not None:
                assert stage_names(metadata)[0] == name, (row_key, kwargs)
        return metadata

    with patch("aiter.fused_moe.cfg_2stages", None), patch(
        "aiter.fused_moe.get_cu_num", return_value=80
    ):
        get_2stage_cfgs.cache_clear()
        try:
            for row_key, row in pairs.iterrows():
                previous = (
                    row["kernelName1_replaced"],
                    row["kernelName2_replaced"],
                    int(row["block_m_replaced"]),
                )
                flydsl_block_m = int(row["block_m"])
                per_tensor = "per_Tensor" in row_key[11]
                msg = (row_key, row["kernelName1"])
                assert resolve(row_key).full_impl is not None, msg
                for call in (
                    {"is_ep": True},
                    {"has_stage1_bias": True},
                    {"has_stage2_bias": True},
                    {"has_stage2_scatter": True},
                    {"block_size_M": 2 * flydsl_block_m},
                    {"is_ep": True, "has_num_local_tokens": True},
                ):
                    assert stage_names(resolve(row_key, **call)) == previous, (
                        msg,
                        call,
                    )
                assert stage_names(resolve(row_key, staged=True)) == previous, msg
                own_block = resolve(row_key, block_size_M=flydsl_block_m)
                assert own_block.full_impl is not None, msg
                # A row count: every per-tensor row (the CK path cannot run it)
                # and every BF16 row but a sorted tile with few rows per expert.
                counted = resolve(row_key, has_num_local_tokens=True)
                token, expert, topk = int(row_key[2]), int(row_key[5]), int(row_key[6])
                config = row["kernelName1"].split("__")[2]
                sorted_tile = Config.from_string(config).use_prefill
                if per_tensor or not sorted_tile or token * topk >= 256 * expert:
                    assert counted.full_impl is not None, msg
                else:
                    assert stage_names(counted) == previous, msg
            for row_key, row in alone.iterrows():
                assert resolve(row_key).full_impl is not None, row_key
                for call in ({"is_ep": True}, {"has_stage1_bias": True}):
                    untuned = resolve(row_key, **call)
                    assert untuned.full_impl is None, (row_key, call)
                    assert not stage_names(untuned)[0], (row_key, call)
        finally:
            get_2stage_cfgs.cache_clear()


def test_int8_dispatch():
    """The tuned int8 per_Tensor row resolves to the FlyDSL backend, also with
    a row count (the ASM / CK path cannot run that call) and with its own
    block_size_M, and aiter.moev2 accepts it. A call the backend cannot run
    gets the ASM stage 1 and CK stage 2 the row replaced, as on main."""
    name = make_fused_moe_impl_kernel_name(IMPL, "64_256_256_True:1x4_ktiled:0")
    replaced = (
        "_ZN5aiter49fmoe_stage1_bf16_pertokenInt8_g1u1_64x128_2tg_pf3E",
        (
            "moe_ck2stages_gemm2_256x64x128x256_1x4_MulABScaleExpertWeight_v3"
            "_Nswizzle0_Quant1_MulRoutedWeight1_I8_I8_B16"
        ),
        64,
    )
    args = (
        512, 6144, 4096, 8, 2, dtypes.bf16, dtypes.i8, dtypes.i8,
        QuantType.per_Tensor, True, ActivationType.Silu, False, 0, 0,
    )  # fmt: skip
    with patch("aiter.fused_moe.cfg_2stages", None), patch(
        "aiter.fused_moe.get_cu_num", return_value=80
    ), patch(
        # Returns the chosen kernel name in place of its implementation.
        "aiter.fused_moe.resolve_fused_moe_impl",
        lambda name: name if name.startswith("impl__") else None,
    ):
        get_2stage_cfgs.cache_clear()
        try:
            for call in (
                {},
                {"has_num_local_tokens": True},
                {"block_size_M": 64},
            ):
                assert get_2stage_cfgs(*args, **call).full_impl == name, call
            for call in (
                {"is_ep": True},
                {"block_size_M": 128},
                {"has_activation_scales": True},
                {"has_stage2_scatter": True},
                {"has_stage1_bias": True},
                {"input_dtype": dtypes.fp8},
            ):
                metadata = get_2stage_cfgs(*args, **call)
                assert stage_names(metadata) == replaced, call
            staged = fused_moe_module._staged_2stage_cfgs(*args)
            assert stage_names(staged) == replaced
            # The row serves 257 to 512 tokens only: the tier fallback is for
            # token counts above 32768, so a larger call has no tuned row.
            for token in (1024, 32768, 131072):
                larger = get_2stage_cfgs(token, *args[1:])
                assert larger.full_impl is None, token
                assert stage_names(larger)[:2] != replaced[:2], token
            # A clamped SiLU is the replaced row's call, which no int8 kernel
            # clamps: it raises as on main.
            try:
                get_2stage_cfgs(*args, swiglu_limit=10.0)
            except NotImplementedError:
                pass
            else:
                raise AssertionError("an int8 row took a clamped SiLU")
        finally:
            get_2stage_cfgs.cache_clear()
    problem = MoeProblem.from_legacy_key(*args, arch="gfx942", cu_num=80)
    row = tuned.lookup(problem)
    assert str(row["kernelName1"]) == name
    segment = WholeGraph()
    assert segment.accepts(problem) and segment.check_row(problem, row, name) is None


def test_quant_per_tensor():
    """The per-tensor quantization of the prefill path against torch: the scale
    bit for bit, and codes that dequantize to the input within one step, for
    one workgroup and many, with and without a row count. int8 codes truncate
    toward zero as torch's do."""
    torch.manual_seed(0)
    for dtype, (rows, cols, magnitude) in itertools.product(
        (dtypes.fp8, dtypes.i8),
        (
            (1, 2048, 1.0),
            (7, 4096, 30.0),
            (513, 320, 1e-3),
            (2048, 7168, 2.0),
            (5, 8, 0.0),
        ),
    ):
        fmax = 127 if dtype == dtypes.i8 else torch.finfo(dtype).max
        x = (torch.randn(rows, cols) * magnitude).to(dtypes.bf16)
        for num_rows in (None, torch.tensor([max(1, rows // 2)], dtype=torch.int32)):
            valid = x if num_rows is None else x[: int(num_rows)]
            expected = valid.float().abs().amax().reshape(1) / fmax
            codes, scale = _quant_per_tensor(x, quant_dtype=dtype, num_rows=num_rows)
            assert torch.equal(scale, expected), (dtype, rows, cols, magnitude)
            codes = codes[: valid.shape[0]]
            error = (codes.float() * scale - valid.float()).abs()
            assert bool((error <= valid.float().abs() / 16 + scale).all())
            if dtype == dtypes.i8 and magnitude:
                # The reciprocal scale can move a value across an integer.
                torch_codes = (valid.float() / scale).to(dtypes.i8)
                assert int((codes.int() - torch_codes.int()).abs().max()) <= 1
                assert float((codes != torch_codes).float().mean()) < 1e-3


def route(hidden, experts, topk, routing):
    token = hidden.shape[0]
    # "local_tokens" routes every row; num_local_tokens drops the tail.
    if routing in ("random", "padding", "pad_rows", "local_tokens"):
        weights, ids = fused_topk(
            hidden, torch.randn((token, experts), dtype=hidden.dtype), topk, True
        )
        if routing == "padding":
            # HIP padding rows: zero weights and expert 0 repeated, which sorting merges.
            weights[-65:] = 0
            ids[-65:, :-1] = 0
        if routing == "pad_rows":
            # Rows past num_valid_rows: -1 ids, zero weights; the last column stays.
            pad = min(65, (token + 1) // 2)
            weights[-pad:, :-1] = 0
            ids[-pad:, :-1] = -1
        return weights, ids
    # "hot": every token picks the same highest experts and the others stay empty.
    ids = torch.arange(experts - topk, experts, dtype=torch.int32)
    weights = torch.rand((token, topk), dtype=torch.float32)
    return (
        weights / weights.sum(dim=-1, keepdim=True),
        ids.expand(token, topk).contiguous(),
    )


def behind_nan_expert(tensor):
    """The tensor stored after a NaN expert (the largest code for int8), so
    reading expert -1 shows up."""
    if tensor is None:
        return None
    storage = torch.empty((tensor.shape[0] + 1, *tensor.shape[1:]), dtype=tensor.dtype)
    storage[0].fill_(float("nan") if tensor.is_floating_point() else 127)
    view = storage[1:].copy_(tensor)
    if hasattr(tensor, "is_shuffled"):
        view.is_shuffled = tensor.is_shuffled
    return view


def stale_gateup_output(hidden_states, problem):
    """Gate/Up output that starts as inf, like reused memory."""
    return _gateup_output(hidden_states, problem).fill_(float("inf"))


@functools.lru_cache(maxsize=1)
def make_case(
    token,
    model_dim,
    inter_dim,
    experts,
    topk,
    quant,
    activation,
    routing,
    quantize_activations,
    swiglu_limit=None,
    doweight_stage1=False,
):
    """Inputs and torch reference as test_moe_2stage.py builds them."""
    torch.manual_seed(0)
    q_type, act_type = QUANTS[quant], ACTIVATIONS[activation]
    q_dtype = None if q_type == QuantType.No else dtypes.fp8
    if quant == "int8":
        q_dtype = dtypes.i8
    torch_quant = aiter.get_torch_quant(q_type)

    def quantize_activation(x):
        # Decode and batch-1 kernels read BF16 activations even with FP8 weights.
        if quantize_activations:
            return torch_quant(x, quant_dtype=q_dtype)
        return x, torch.ones(1, dtype=torch.float32)

    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16)
    w1 = torch.randn((experts, 2 * inter_dim, model_dim), dtype=dtypes.bf16)
    w2 = torch.randn((experts, model_dim, inter_dim), dtype=dtypes.bf16)
    topk_weights, topk_ids = route(hidden, experts, topk, routing)
    if q_type == QuantType.per_Tensor:
        w1_q, w1_scale = aiter.pertoken_quant(w1.view(experts, -1), quant_dtype=q_dtype)
        w2_q, w2_scale = aiter.pertoken_quant(w2.view(experts, -1), quant_dtype=q_dtype)
        w1_q, w2_q = w1_q.view(w1.shape), w2_q.view(w2.shape)
    else:
        w1_q, w1_scale = torch_quant(w1, quant_dtype=q_dtype)
        w2_q, w2_scale = torch_quant(w2, quant_dtype=q_dtype)
    # Rows at and past num_local_tokens (CUDA-graph padding) run no route: the
    # reference sees zeros there, so its activation scales come from the rest.
    local = token - min(65, (token + 1) // 2) if routing == "local_tokens" else token
    a1, a1_scale = quantize_activation(torch.cat((hidden[:local], hidden[local:] * 0)))

    def torch_reference(limit):
        stage1 = torch_moe_stage1(
            a1,
            w1_q,
            w2_q,
            topk_weights,
            topk_ids,
            dtype=dtypes.bf16,
            activation=act_type,
            quant_type=q_type,
            a1_scale=a1_scale,
            w1_scale=w1_scale,
            swiglu_limit=limit,
            doweight=doweight_stage1,
        )
        a2, a2_scale = quantize_activation(stage1)
        return torch_moe_stage2(
            a2.view(token, topk, -1),
            w1_q,
            w2_q,
            topk_weights,
            topk_ids,
            dtype=dtypes.bf16,
            quant_type=q_type,
            w2_scale=w2_scale,
            a2_scale=a2_scale,
            doweight=not doweight_stage1,
        )

    reference = torch_reference(swiglu_limit)
    if swiglu_limit:
        # The clamp must move the result, or a kernel that drops it would pass.
        assert token_error(torch_reference(None), reference) > 2 * TOKEN_ERR_LIMIT
    num_local_tokens = None
    if routing == "local_tokens":
        num_local_tokens = torch.tensor([local], dtype=torch.int32)
        # A captured graph's padding rows hold stale routes and activations:
        # keep their real expert ids and make them large, so running one, or a
        # per-tensor scale over them, shows up.
        hidden = hidden.clone()
        hidden[local:] = 1e4
    request = FusedMoeRequest(
        hidden_states=hidden,
        w1=behind_nan_expert(shuffle_weight(w1_q, layout=(16, 16))),
        w2=behind_nan_expert(shuffle_weight(w2_q, layout=(16, 16))),
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        activation=act_type,
        quant_type=q_type,
        w1_scale=behind_nan_expert(w1_scale),
        w2_scale=behind_nan_expert(w2_scale),
        num_local_tokens=num_local_tokens,
        swiglu_limit=swiglu_limit,
        doweight_stage1=doweight_stage1,
    )
    # Holds the first FlyDSL output of the case for the cross-path check.
    return request, reference, {}


class GuardedTaskBuffers:
    """Replaces allocate_task_buffers and keeps the last allocation for checks."""

    def __call__(self, sorted_expert_ids, experts, cu_count):
        self.metadata, self.cu_count = sorted_expert_ids, cu_count
        self.storages, self.buffers = guarded_task_buffers(
            sorted_expert_ids, experts, cu_count
        )
        return self.buffers


def token_rms(x):
    return x.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)


def token_error(expected, actual):
    """Largest per-token relative L2 error."""
    x, y = expected.double(), actual.double()
    return float(((x - y).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-6)).max())


def check_output(reference, output, msg):
    """Assert every accuracy check; returns the checkAllclose mismatch ratio."""
    assert bool(torch.isfinite(output).all()), f"{msg}: non-finite output"
    # Errors in units of each token's reference RMS, so one tolerance fits all shapes.
    rms = token_rms(reference)
    err = checkAllclose(
        reference.float() / rms,
        output.float() / rms,
        rtol=0,
        atol=ELEMENT_ERR_LIMIT,
        msg=msg,
    )
    x, y = reference.double(), output.double()
    logits_diff = float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())
    token_err = token_error(reference, output)
    assert err == 0, f"{msg}: {err:.3%} of elements beyond {ELEMENT_ERR_LIMIT} RMS"
    assert logits_diff < LOGITS_DIFF_LIMIT, f"{msg}: logits_diff={logits_diff}"
    assert token_err < TOKEN_ERR_LIMIT, f"{msg}: worst token error {token_err}"
    return err


def run_compact(impl, request, experts, cu_count):
    """Run with guarded task buffers and check the task table built for cu_count."""
    buffers = GuardedTaskBuffers()
    with patch.object(compact, "allocate_task_buffers", buffers):
        output = impl(request)
    assert buffers.cu_count == cu_count
    ids = request.topk_ids
    if request.num_local_tokens is not None:
        ids = ids[: int(request.num_local_tokens)]
    sizes = torch.bincount(ids.flatten().long(), minlength=experts)
    blocks = buffers.metadata[: int(((sizes + 63) // 64).sum())].tolist()
    full, tail = check_tasks(blocks, experts, cu_count, *buffers.buffers)
    check_guards(buffers.storages)
    return output, f"{full}/{tail}"


def rms_error(expected, actual, rms):
    """Largest elementwise difference in units of the token's reference RMS."""
    return float(((actual.float() - expected.float()).abs() / rms).max())


def check_moe(
    token,
    model_dim,
    inter_dim,
    experts,
    topk,
    quant,
    activation,
    routing,
    config,
    swiglu_limit=None,
    doweight_stage1=False,
):
    """Run one config through the registered backend and assert its accuracy."""
    parsed = Config.from_string(config)
    request, reference, first_output = make_case(
        token,
        model_dim,
        inter_dim,
        experts,
        topk,
        quant,
        activation,
        routing,
        parsed.use_prefill,
        swiglu_limit,
        doweight_stage1,
    )
    impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
    # Rows at and past num_local_tokens run no route; their output is unspecified.
    rows = token
    if request.num_local_tokens is not None:
        rows = int(request.num_local_tokens)
    reference = reference[:rows]
    rms = token_rms(reference)
    tasks = "-"
    with patch("aiter.ops.flydsl.fused_moe_gfx942._gateup_output", stale_gateup_output):
        if parsed.down_path == "8x1_compact":
            device_cu = get_cu_num()
            full_output, tasks = run_compact(impl, request, experts, device_cu)
            # The cached launcher must stay in bounds and correct for the other CU count.
            for cu_count in CU_COUNTS:
                if cu_count != device_cu:
                    with patch(
                        "aiter.ops.flydsl.fused_moe_gfx942.get_cu_num",
                        return_value=cu_count,
                    ):
                        other, _ = run_compact(impl, request, experts, cu_count)
                    diff = rms_error(full_output[:rows], other[:rows], rms)
                    assert (
                        diff < PATH_DIFF_LIMIT
                    ), f"{config} at {cu_count} CUs: {diff=}"
        else:
            full_output = impl(request)
    # Batch-1 and prefill write zeros past the count; decode leaves those rows.
    if rows < token and (parsed.use_prefill or parsed.use_batch1_algorithm):
        assert bool((full_output[rows:] == 0).all()), f"{config}: a padding row ran"
    output = full_output[:rows]
    if rows < token and parsed.use_prefill:
        # Prefill is deterministic: the padding rows must not move the others.
        alone = dataclasses.replace(
            request,
            hidden_states=request.hidden_states[:rows],
            topk_weight=request.topk_weight[:rows],
            topk_ids=request.topk_ids[:rows],
            num_local_tokens=None,
        )
        assert torch.equal(impl(alone), output), f"{config}: padding moved the result"
    err = check_output(reference, output, config)
    # Decode kernels accumulate routes with atomics, so only prefill paths are compared.
    if parsed.use_prefill:
        first = first_output.setdefault("output", output.clone())
        path_diff = rms_error(first, output, rms)
        assert (
            path_diff < PATH_DIFF_LIMIT
        ), f"{config}: {path_diff=} from the first path"
    return impl, request, tasks, err


@benchmark()
def test_moe(
    token,
    model_dim,
    inter_dim,
    experts,
    topk,
    quant,
    activation,
    config,
    doweight_stage1=False,
):
    impl, request, tasks, err = check_moe(
        token, model_dim, inter_dim, experts, topk, quant, activation, "random", config,
        None, doweight_stage1,
    )  # fmt: skip
    _, us = run_perftest(impl, request, num_iters=10, num_warmup=2)
    flops = 6 * token * topk * model_dim * inter_dim
    # Input and output activations plus both weight tensors.
    nbytes = 2 * request.hidden_states.nbytes + request.w1.nbytes + request.w2.nbytes
    return {
        "full/tail tasks": tasks,
        "us": us,
        "TFLOPS": flops / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
    }


def shipped_rows():
    """Every shipped FlyDSL row as test_moe arguments, grouped by shape."""
    df = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE)
    df = df[df["kernelName1"].astype(str).str.startswith(f"impl__{IMPL}__")]
    if "_tag" in df:
        df = df[df["_tag"].fillna("").astype(str).str.strip() == ""]
    quants = {"No": "no", "per_Tensor": "per_tensor", "per_Token": "ptpc"}
    rows = set()
    for _, row in df.iterrows():
        quant = quants[str(row["q_type"]).split(".")[-1]]
        if str(row["q_dtype_w"]) == "torch.int8":
            assert quant == "per_tensor"
            quant = "int8"
        shape = (
            int(row["model_dim"]),
            int(row["inter_dim"]),
            int(row["expert"]),
            int(row["topk"]),
            quant,
            str(row["act_type"]).split(".")[-1].lower(),
        )
        config = str(row["kernelName1"]).split("__", 2)[2]
        rows.add((shape, int(row["token"]), config, bool(int(row["doweight_stage1"]))))
    return [
        (token, *shape, config, doweight)
        for shape, token, config, doweight in sorted(rows)
    ]


def cross_config_cases(rows):
    """All shipped prefill configs of a shape on the same inputs, so outputs compare."""
    configs = {}
    for _, *shape, config, doweight in rows:
        if Config.from_string(config).use_prefill:
            configs.setdefault((*shape, doweight), set()).add(config)
    return [
        (16384, *shape, "random", config, None, doweight)
        for (*shape, doweight), shape_configs in sorted(configs.items())
        if len(shape_configs) > 1
        for config in sorted(shape_configs)
    ]


# Functional checks only, not timed:
# (token, model_dim, inter_dim, experts, topk, quant, activation, routing, config)
# and optionally swiglu_limit and doweight_stage1.
EDGE_CASES = [
    # The 2048-expert limit of the compact task table, with all or 8 experts active.
    *(
        (
            4096,
            512,
            256,
            2048,
            8,
            "ptpc",
            "silu",
            routing,
            f"64_256_128_True:{path}:128",
        )
        for routing in ("random", "hot")
        for path in ("8x1_compact", "1x4_64x256")
    ),
    # One expert with 64 full tasks: kept on 80 CUs, split into tails on 304.
    *(
        (16384, 1024, 384, 1, 1, "per_tensor", "silu", "hot", config)
        for config in (
            "64_256_128_True:8x1_compact:128",
            "64_256_128_True:1x4_64x256:128",
            "64_256_128_True:default:0",
        )
    ),
    # Every row padding of the specialized Down paths, reduced with the same stride.
    *(
        (
            16384,
            2048,
            512,
            257,
            9,
            "ptpc",
            "silu",
            "random",
            f"64_256_128_True:{path}:{padding}",
        )
        for path in ("8x1_compact", "1x4_64x256")
        for padding in (0, 32, 64)
    ),
    # Padding rows whose merged routes reach the reduction as -1.
    *(
        (2048, 2560, 320, 513, 11, quant, "silu", "padding", config)
        for quant, config in (
            ("no", "64_128_128_True:default:0"),
            ("ptpc", "64_128_256_True:1x4_64x256:128"),
        )
    ),
    # The 32-row BF16 prefill tile: inter_dim 640 (no M64 config fits its Down
    # LDS), with padding rows, and experts that fill less than one tile.
    (2048, 2560, 640, 513, 11, "no", "silu", "padding", "32_128_128_True:default:0"),
    (512, 2560, 320, 513, 11, "no", "silu", "random", "32_128_128_True:default:0"),
    # Gate/Up skips -1 pad rows, but the per-tensor absmax reads every row.
    (
        2048,
        2560,
        320,
        513,
        11,
        "per_tensor",
        "silu",
        "pad_rows",
        "64_128_256_True:1x4_64x256:128",
    ),
    # Direct decoding reads -1 pad rows from topk_ids without sorting.
    (2, 2560, 320, 513, 11, "ptpc", "silu", "pad_rows", "16_16_16_False_True"),
    # num_local_tokens on the batch-1, decode and both prefill Down paths.
    *(
        (token, 2560, 320, 513, 11, "ptpc", "silu", "local_tokens", config)
        for token, config in (
            (2, "16_16_16_False_True"),
            (16, "16_16_16_False"),
            (200, "16_128_64_False"),
            (2048, "64_128_256_True:1x4_64x256:128"),
        )
    ),
    # The per-tensor activation scale skips the stale padding rows.
    (
        2048,
        2560,
        320,
        513,
        11,
        "per_tensor",
        "silu",
        "local_tokens",
        "64_128_256_True:1x4_64x256:128",
    ),
    (
        4096,
        512,
        256,
        2048,
        8,
        "ptpc",
        "silu",
        "local_tokens",
        "64_256_128_True:8x1_compact:128",
    ),
    # V4.1-Flash TP4's MoE, clamped with a row count, on the batch-1, decode and
    # default prefill paths; experts from 365 need 64-bit weight offsets.
    *(
        (token, 5120, 576, 385, 7, "ptpc", "silu", "local_tokens", config, 10.0)
        for token, config in (
            (2, "16_16_16_False_True"),
            (16, "16_16_16_False"),
            (200, "16_128_64_False"),
            (2048, "64_128_128_True"),
        )
    ),
    # GELU, and the routing weight applied by Gate/Up (doweight_stage1), on the
    # batch-1, direct, decode and every prefill Down path.
    *(
        (
            token,
            2560,
            inter,
            513,
            11,
            quant,
            activation,
            routing,
            config,
            None,
            doweight,
        )
        for activation, doweight in (("gelu", False), ("silu", True), ("gelu", True))
        for token, inter, quant, routing, config in (
            (1, 320, "no", "random", "16_16_16_False"),
            (2, 320, "no", "random", "16_16_16_False_True"),
            (16, 320, "no", "random", "16_16_16_False"),
            (200, 320, "no", "random", "16_128_64_False"),
            (2048, 320, "no", "padding", "64_128_128_True:default:0"),
            (2048, 320, "no", "random", "32_128_128_True:default:0"),
            (1, 320, "per_tensor", "random", "16_16_16_False"),
            (2, 320, "per_tensor", "random", "16_16_16_False_True"),
            (16, 320, "per_tensor", "random", "16_16_16_False"),
            (200, 320, "per_tensor", "random", "16_128_64_False"),
            (2048, 320, "per_tensor", "padding", "64_128_128_True:default:0"),
            (2048, 320, "per_tensor", "random", "64_128_256_True:1x4_64x256:128"),
            (2048, 384, "per_tensor", "random", "64_128_128_True:8x1_compact:128"),
            (200, 320, "ptpc", "random", "16_128_64_False"),
            (2048, 320, "ptpc", "random", "64_128_256_True:1x4_64x256:128"),
        )
    ),
    # The 32-row sorted tile above 2048 tokens, on the shape whose shipped rows
    # use it at 4096 to 32768 tokens (inter_dim 640 fits no 64-row BF16 tile):
    # the largest tier, and 65536 tokens, which the tier fallback sends to that
    # row (test_largest_tier_dispatch), with uniform routing, with every token on
    # the same experts, with -1 pad rows and with a row count.
    *(
        (token, 2560, 640, 513, 11, "no", "silu", routing, "32_128_128_True:default:0")
        for token, routing in (
            (8192, "pad_rows"),
            (32768, "random"),
            (32768, "local_tokens"),
            (65536, "random"),
            (65536, "hot"),
        )
    ),
    # int8 weights and activations: the tuned row's shape at the ends of its
    # token bucket, then -1 pad rows, merged padding routes and a row count.
    *(
        (token, 6144, 4096, 8, 2, "int8", "silu", "random", config)
        for token in (257, 511)
        for config in ("64_256_256_True:1x4_ktiled:0",)
    ),
    *(
        (2048, 2560, 512, 513, 11, "int8", "silu", routing, config)
        for routing in ("pad_rows", "padding", "local_tokens")
        for config in ("64_128_128_True:1x4_ktiled:0",)
    ),
    # int8 with GELU, the routing weight applied by Gate/Up and a 32-row tile.
    (
        2048,
        2560,
        512,
        513,
        11,
        "int8",
        "gelu",
        "random",
        "32_128_256_True:1x4_ktiled:0",
        None,
        True,
    ),
    # The K-tiled path above the row's token counts, which no tuned row reaches:
    # the row's shape with -1 pad rows, and a row count at 16384 tokens.
    (
        4096,
        6144,
        4096,
        8,
        2,
        "int8",
        "silu",
        "pad_rows",
        "64_256_256_True:1x4_ktiled:0",
    ),
    (
        16384,
        2560,
        512,
        513,
        11,
        "int8",
        "silu",
        "local_tokens",
        "64_128_128_True:1x4_ktiled:0",
    ),
    # int8 with SwiGLU, which a call reaches through the act_type-agnostic table.
    (
        2048,
        2560,
        512,
        513,
        11,
        "int8",
        "swiglu",
        "random",
        "64_128_128_True:1x4_ktiled:0",
    ),
    # FP8 per-tensor weights on the K-tiled Down path, against the default one.
    *(
        (2048, 2560, 512, 513, 11, "per_tensor", "silu", "random", config)
        for config in ("64_128_128_True:1x4_ktiled:0", "64_128_128_True:default:0")
    ),
    # doweight_stage1 with -1 pad rows and with num_local_tokens: the batch-1
    # Gate/Up reads the routing weights and the row count from separate arguments.
    *(
        (token, 2560, 320, 513, 11, quant, "silu", routing, config, None, True)
        for quant in ("no", "per_tensor")
        for token, routing, config in (
            (2, "pad_rows", "16_16_16_False_True"),
            (2, "local_tokens", "16_16_16_False_True"),
            (200, "local_tokens", "16_128_64_False"),
            (2048, "local_tokens", "64_128_128_True:default:0"),
        )
    ),
]


def summarize(name, rows):
    aiter.logger.info(
        "%s summary (markdown):\n%s", name, pd.DataFrame(rows).to_markdown(index=False)
    )


def test_doweight_first_use_in_graph_capture():
    """doweight_stage1 whose first call is captured in a CUDA graph: eager calls
    before and after the replay, and the replay itself, match the reference."""
    for config, token in (
        ("16_128_64_False:default:0", 4),
        ("64_128_128_True:default:0", 512),
    ):
        use_prefill = Config.from_string(config).use_prefill
        request, reference, _ = make_case(
            token, 1024, 256, 16, 4, "ptpc", "silu", "random", use_prefill, None, True
        )
        impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
        # As in a process whose first call of this size is the captured one.
        fused_moe_gfx942._ones.cache_clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = impl(request)
        check_output(reference, impl(request), f"{config} eager before replay")
        graph.replay()
        check_output(reference, graph_output, f"{config} graph replay")
        check_output(reference, impl(request), f"{config} eager after replay")


def test_replaced_row_calls():
    """fused_moe on the shape of a shipped BF16 row that replaced a CK row
    (4096x192, 128 experts, 512 tokens on 80 CUs): a staged call, a call with
    its own block_size_M and an expert_mask call run the kernels of the
    replaced row and agree with the plain call, which runs the FlyDSL row."""
    torch.manual_seed(0)
    token, model_dim, inter_dim, experts, topk = 512, 4096, 192, 128, 8
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16)
    w1 = torch.randn((experts, 2 * inter_dim, model_dim), dtype=dtypes.bf16)
    w2 = torch.randn((experts, model_dim, inter_dim), dtype=dtypes.bf16)
    w1, w2 = shuffle_weight(w1, layout=(16, 16)), shuffle_weight(w2, layout=(16, 16))
    options = {"activation": ActivationType.Silu, "quant_type": QuantType.No}

    def call(ids, weights, **kwargs):
        return fused_moe(hidden, w1, w2, weights, ids, **options, **kwargs)

    score = torch.randn((token, experts), dtype=dtypes.bf16)
    weights, ids = fused_topk(hidden, score, topk, True)
    plain = call(ids, weights)
    staged = fused_moe_run_stage2(
        fused_moe_prepare_stage2(hidden, w1, w2, weights, ids, **options)
    )
    assert token_error(plain, staged) < PATH_DIFF_LIMIT
    assert token_error(plain, call(ids, weights, block_size_M=32)) < PATH_DIFF_LIMIT
    # EP: twice the experts, the upper half on this rank. The same routes as a
    # call without a mask whose other routes carry no weight.
    score = torch.randn((token, 2 * experts), dtype=dtypes.bf16)
    weights, ids = fused_topk(hidden, score, topk, True)
    expert_mask = torch.zeros(2 * experts + 1, dtype=torch.int32)
    expert_mask[experts : 2 * experts] = 1
    local = ids >= experts
    plain = call(torch.where(local, ids - experts, 0), weights * local)
    masked = call(ids, weights, expert_mask=expert_mask)
    # Not compared: a token without a route on this rank, and one routed to
    # this rank's expert 0, whose route the sort merges with the weightless ones.
    routed = local.any(dim=1) & ~(ids == experts).any(dim=1)
    assert token_error(plain[routed], masked[routed]) < PATH_DIFF_LIMIT


def test_id_and_weight_dtypes():
    """int64 expert ids and FP64 routing weights, as torch.topk and a softmax
    in double return them, give the result of int32 ids and FP32 weights."""
    for config, token in (
        ("16_16_16_False:default:0", 1),
        ("16_16_16_False_True:default:0", 4),
        ("16_128_64_False:default:0", 16),
        ("64_128_128_True:default:0", 512),
    ):
        use_prefill = Config.from_string(config).use_prefill
        request, reference, _ = make_case(
            token, 1024, 256, 16, 4, "no", "silu", "random", use_prefill
        )
        impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
        wide = dataclasses.replace(
            request,
            topk_ids=request.topk_ids.to(torch.int64),
            topk_weight=request.topk_weight.to(torch.float64),
        )
        check_output(reference, impl(wide), f"{config} int64 ids, FP64 weights")


def test_int8_graph_replay():
    """int8 weights captured in a CUDA graph: the replay matches the reference
    and the eager call bit for bit, and follows inputs changed in place, so
    both activation scales are computed inside the graph."""
    config = "64_128_128_True:1x4_ktiled:0"
    request, reference, _ = make_case(
        300, 1024, 512, 16, 4, "int8", "silu", "random", True
    )
    impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = impl(request)
    graph.replay()
    check_output(reference, graph_output, f"{config} int8 graph replay")
    assert torch.equal(impl(request), graph_output)
    first, hidden = graph_output.clone(), request.hidden_states.clone()
    try:
        request.hidden_states.copy_(hidden.flip(0) * 3)
        graph.replay()
        assert not torch.equal(graph_output, first)
        assert torch.equal(impl(request), graph_output)
    finally:
        request.hidden_states.copy_(hidden)


def test_int8_unsupported_paths():
    """int8 weights are refused, not miscomputed, by the batch-1, decode and
    other prefill Down paths, and with a quantization other than per_Tensor."""
    request, _, _ = make_case(16, 1024, 512, 16, 4, "int8", "silu", "random", True)

    def refused(request, config, reason):
        impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
        try:
            impl(request)
        except RuntimeError as error:
            assert reason in str(error), (config, error)
            return
        raise AssertionError(f"{config} ran int8 weights")

    for config in (
        "16_16_16_False",
        "16_16_16_False_True",
        "16_128_64_False",
        "64_128_128_True:default:0",
        "64_128_128_True:1x4_64x256:128",
        "64_128_128_True:8x1_compact:128",
    ):
        for token in (1, 16):
            rows = dataclasses.replace(
                request,
                hidden_states=request.hidden_states[:token],
                topk_weight=request.topk_weight[:token],
                topk_ids=request.topk_ids[:token],
            )
            refused(rows, config, "int8 weights require")
    per_token = dataclasses.replace(request, quant_type=QuantType.per_Token)
    refused(per_token, "64_128_128_True:1x4_ktiled:0", "Unsupported input")


def main():
    if get_gfx() != "gfx942":
        aiter.logger.warning(
            "gfx942 FlyDSL whole-MoE backend unsupported on %s; skipping", get_gfx()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=__doc__,
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=None,
        help="Only time the shipped rows with these token counts (default: every row).",
    )
    args = parser.parse_args()

    test_config_strings()
    test_num_local_tokens_dispatch()
    test_gelu_doweight_dispatch()
    test_largest_tier_dispatch()
    test_replaced_row_dispatch()
    test_dp_shared_expert_replaced_rows()
    test_int8_dispatch()
    test_quant_per_tensor()
    test_doweight_first_use_in_graph_capture()
    test_replaced_row_calls()
    test_id_and_weight_dtypes()
    test_int8_graph_replay()
    test_int8_unsupported_paths()
    summarize(
        "Compact task table",
        [
            test_task_table(scenario, cu_count, cu_count)
            for cu_count in CU_COUNTS
            for scenario in task_scenarios(cu_count)
        ]
        # Buffers sized for 80 CUs under a 304-CU split: the device guard caps it.
        + [test_task_table("cu_dependent", *CU_COUNTS)],
    )
    summarize(
        "Padded sorted reduction",
        [
            test_sorted_sum(token, model_dim, topk, padding)
            for token, (model_dim, topk), padding in itertools.product(
                (65, 2048),
                ((2048, 9), (2560, 11), (4096, 8), (6144, 4)),
                (0, 32, 64, 128),
            )
        ],
    )
    rows = shipped_rows()
    for case in cross_config_cases(rows) + EDGE_CASES:
        check_moe(*case)
    timed = [row for row in rows if not args.batch or row[0] in args.batch]
    summarize("Whole MoE", [test_moe(*row) for row in timed])


if __name__ == "__main__":
    main()
