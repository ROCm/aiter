# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Regression tests for the gfx942 FlyDSL whole-MoE backend.

Its tuned rows use cu_num=80 (MI308X), so test_moe_2stage.py skips them on
runners with another CU count. This test runs every shipped config through the
registered backend on any gfx942 device, checks the compact Down task table
for both MI308X and MI300X CU counts, and checks the padded sorted reduction.
"""

import argparse
import contextlib
import dataclasses
import functools
import inspect
import itertools
import os
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.fused_moe import (
    _FLYDSL_BLOCKSCALE_KERNEL_PREFIX,
    AUX_SORT_OPUS,
    _staged_2stage_cfgs,
    flydsl_fallback_tag,
    fused_moe,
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
from aiter.jit.core import AITER_CONFIGS, model_config_files
from aiter.jit.utils.chip_info import get_cu_num, get_gfx
from aiter.moev2.dispatch import tuned, tuned_table
from aiter.moev2.problem import MoeProblem
from aiter.moev2.segments.whole_graph import WholeGraph
from aiter.ops.flydsl import fused_moe_gfx942
from aiter.ops.flydsl.fused_moe_gfx942 import (
    Config,
    _fused_gateup_output,
    _gateup_output,
    _Problem,
    _quant_per_tensor,
    get_tune_space,
    intermediate_pad_reason,
    intermediate_pad_skipped,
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
    "per_1x128": QuantType.per_1x128,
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
def test_sorted_sum(token, model_dim, topk, padding, parts=1, count=None):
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
    reduce = sorted_sum(topk, model_dim, padding, parts, count is not None)
    num_rows = None
    if count is not None:
        # Rows at and past a device row count get zeros, whatever their routes.
        num_rows = torch.tensor([count], dtype=torch.int32)
        reference[count:] = 0

    def run():
        reduce(loc_ids, down_output, output, token, count=num_rows)
        return output

    actual, us = run_perftest(run)
    err = checkAllclose(
        reference.to(dtype).float(),
        actual.float(),
        rtol=0,
        atol=0,
        msg=f"sorted_sum padding={padding} parts={parts} count={count}",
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
    # Every config named by a tuned row is spelled canonically.
    tuned_names = 0
    for path in (Path(aiter.__file__).parent / "configs").rglob("*.csv"):
        for name in re.findall(rf"impl__{IMPL}__([^,\s\"]+)", path.read_text()):
            Config.from_string(name)
            tuned_names += 1
    assert tuned_names, "no tuned row names this backend"
    # One spelling per config: option order, empty fields, leading zeros and
    # an explicit direct-decoding False are rejected, not normalized.
    for noncanonical in (
        "16_16_16_False_False:default:0",
        "16_256_256_True:atomic:0:s4-nt",
        "16_16_16_False:default:0:sk-nt",
        "64_256_128_True:default:0:",
        "16_256_256_True:atomic:0:s04",
        "16_256_256_True:atomic:0:nt-s08",
        "64_256_128_True:atomic:0:al-nt",
        "064_256_128_True:default:0",
        "64_256_128_True:default:00",
        "64_256_128_True:default:0:nt:",
    ):
        try:
            Config.from_string(noncanonical)
        except ValueError:
            continue
        raise AssertionError(f"accepted non-canonical config {noncanonical!r}")
    for invalid in (
        # nt is honored by the default and atomic Down only.
        "64_256_128_True:1x4_64x256:128:nt",
        "64_256_128_True:8x1_compact:128:nt",
        "64_128_256_True:1x4_64x256:0:nt",
        "64_256_128_True:default:0:0",
        "64_256_128_True:default:0:nt-nt",
        "64_256_128_True:default:0:s3",
        "64_256_128_True:default:0:s4",
        "16_16_16_False:default:0:s4",
        "64_256_128_True:default:0:sk",
        "64_256_128_True:atomic:0:sk",
        "16_16_16_False:default:0:sk-sk",
        "16_16_16_False:default:0:nt-sk-nt",
        "16_256_256_True:atomic:0:s0",
        "16_256_256_True:1x4_64x256:128:s4",
        "64_256_128_Maybe",
        "64_256_128_True:default:128",
        "64_256_128_True:8x2:128",
        "16_16_16_False:8x1_compact:128",
        "16_16_16_False_Maybe:default:0",
        "16_16_16_False_True_False:default:0",
        "16_16_16_True_True:default:0",
        "16_16_16_False_True:1x4_64x256:128",
        "64_128_64_False_True:default:0",
        "64_256_128_True:atomic:128",
        "16_16_16_False:atomic:0",
        # al: the atomic Down of the 32-row and 64-row tiles only.
        "16_256_256_True:atomic:0:al",
        "64_256_128_True:default:0:al",
        "64_256_128_True:atomic:0:al-al",
    ):
        try:
            Config.from_string(invalid)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid config {invalid!r}")
    # A malformed string names the config, not an unpacking error.
    for malformed in (
        "64_256_True",
        "64_256_128_True_True_False",
        "64_256_128_True:default:0:nt:x",
        "64_256_128_True:default",
        "x_256_128_True",
        "64_256_128_True:default:-1",
        "",
        "6²_256_128_True",
        "16_256_256_True:atomic:0:nt-s²",
        "64_256_128_Yes",
        "64_256_128_True:bogus:0",
    ):
        try:
            Config.from_string(malformed)
        except ValueError as error:
            assert "config" in str(error).lower(), (malformed, error)
            continue
        raise AssertionError(f"accepted malformed config {malformed!r}")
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
    # The FP8 Down holds BLOCK_M rows of the whole inter_dim: at M64 up to 1024.
    for quant in ("", "ptpc", "per_tensor", "per_1x128"):
        m64 = Config.from_string("64_128_128_True")
        assert m64.unsupported_reason(
            _Problem(512, 256, 4096, 7168, 7168, 2048, 8, quant)
        )
        assert not m64.unsupported_reason(
            _Problem(512, 256, 2048, 7168, 7168, 1024, 8, quant)
        )
    # The 16-row block-scale tile loops K (`k_outer`) only where K is a multiple of
    # 512 and its Down parts are narrow: at inter_dim 4352 it holds the whole K.
    m16 = Config.from_string("16_256_256_True")
    assert m16.unsupported_reason(
        _Problem(512, 256, 8704, 7168, 7168, 4352, 8, "per_1x128")
    )
    assert not m16.unsupported_reason(
        _Problem(512, 256, 8192, 7168, 7168, 4096, 8, "per_1x128")
    )
    batch1 = _Problem(1, 8, 256, 512, 512, 128, 2, "no")
    assert Config.from_string("16_16_16_False").unsupported_reason(batch1) is None
    for tile in ("32_16_16_False", "16_16_32_False", "16_128_64_False"):
        assert Config.from_string(tile).unsupported_reason(batch1), tile
    # The 16-row prefill tile: FP8 weights, BLOCK_N=256, BLOCK_K=256 only.
    fp8 = _Problem(128, 256, 512, 7168, 7168, 256, 8, "ptpc")
    assert Config.from_string("16_256_256_True").unsupported_reason(fp8) is None
    for tile in ("16_128_256_True", "16_256_128_True", "48_256_256_True"):
        assert Config.from_string(tile).unsupported_reason(fp8), tile
    odd = dataclasses.replace(fp8, gateup_dim=768, inter_dim=384)
    assert Config.from_string("16_256_256_True").unsupported_reason(odd)
    bf16 = dataclasses.replace(fp8, quant_type="no")
    assert Config.from_string("16_256_256_True").unsupported_reason(bf16)
    # Block scales: the Gate/Up tiles whose scale tables fit the LDS, only.
    scaled = dataclasses.replace(fp8, quant_type="per_1x128")
    for tile in ("16_256_256_True", "32_256_128_True", "128_256_128_True"):
        assert Config.from_string(tile).unsupported_reason(scaled) is None, tile
    for tile in ("96_256_128_True", "256_256_128_True", "64_256_256_True"):
        assert Config.from_string(tile).unsupported_reason(scaled), tile
    wide = dataclasses.replace(scaled, hidden_dim=8192, model_dim=8192)
    assert Config.from_string("128_256_128_True").unsupported_reason(wide)
    assert Config.from_string("64_256_128_True").unsupported_reason(wide) is None
    # The atomic-output Down serves the block-scale rows only.
    atomic = Config.from_string("16_256_256_True:atomic:0")
    assert atomic.unsupported_reason(fp8)
    block_scale = dataclasses.replace(fp8, quant_type="per_1x128")
    assert atomic.unsupported_reason(block_scale) is None
    # nt, s<n> and sk (and the atomic Down) were measured with block scales
    # only: per-token, per-tensor and BF16 problems reject them.
    for quant in ("ptpc", "per_tensor", "no", ""):
        other = dataclasses.replace(fp8, quant_type=quant)
        for encoded in (
            "16_256_256_True:default:0:nt",
            "16_256_256_True:default:0:s4",
            "16_256_256_True:default:0:nt-s8",
            "64_256_128_True:default:0:nt",
            "32_128_128_True:default:0:nt",
            "16_16_16_False:default:0:nt",
            "16_16_16_False:default:0:sk",
            "64_256_128_True:atomic:0:al",
        ):
            assert Config.from_string(encoded).unsupported_reason(other), (
                quant,
                encoded,
            )
    # The atomic Down composes with the nt and s<n> options, and on the 32-row
    # and 64-row tiles with al; the batch-1 / direct configs take nt and sk
    # (split-K Down) on block-scale rows only.
    for encoded in (
        "64_256_128_True:atomic:0:nt",
        "64_128_128_True:atomic:0:al",
        "64_256_128_True:atomic:0:nt-al",
        "32_256_128_True:atomic:0:al",
        "16_256_256_True:atomic:0:nt-s8",
        "16_256_256_True:atomic:0:s4",
        "16_16_16_False:default:0:nt",
        "16_16_16_False:default:0:sk",
        "16_16_16_False:default:0:nt-sk",
        "16_16_16_False_True:default:0:nt-sk",
    ):
        config = Config.from_string(encoded)
        assert config.to_string() == encoded, encoded
    for encoded in (
        "16_256_256_True:atomic:0:nt-s8",
        "64_256_128_True:atomic:0:nt",
        "64_256_128_True:atomic:0:al",
    ):
        assert Config.from_string(encoded).unsupported_reason(block_scale) is None
    # al orders the atomics of the 32-row and 64-row atomic Down; the 16-row one
    # always issues them after the next loads.
    assert fused_moe_gfx942._atomic_after_loads(
        Config.from_string("16_256_256_True:atomic:0")
    )
    assert fused_moe_gfx942._atomic_after_loads(
        Config.from_string("64_128_128_True:atomic:0:al")
    )
    assert not fused_moe_gfx942._atomic_after_loads(
        Config.from_string("64_128_128_True:atomic:0")
    )
    # 7168 has 112 Down tiles: 16 parts of 7 are not even.
    assert Config.from_string("16_256_256_True:atomic:0:nt-s16").unsupported_reason(
        block_scale
    )
    b1_block_scale = _Problem(1, 128, 1536, 2048, 2048, 768, 8, "per_1x128")
    for encoded in ("16_16_16_False:default:0:nt", "16_16_16_False:default:0:nt-sk"):
        config = Config.from_string(encoded)
        assert config.unsupported_reason(b1_block_scale) is None, encoded
        assert config.unsupported_reason(batch1), encoded
    # The split-K batch-1 Down needs inter_dim divisible by 256.
    b1_384 = _Problem(1, 128, 768, 2048, 2048, 384, 8, "per_1x128")
    sk = Config.from_string("16_16_16_False:default:0:sk")
    assert sk.unsupported_reason(b1_384)
    assert Config.from_string("16_16_16_False").unsupported_reason(b1_384) is None


@contextlib.contextmanager
def tuned_dispatch(cu_num=80, **env):
    """get_2stage_cfgs over the tuned tables at ``cu_num`` CUs, with ``env``
    set (None unsets a variable) and every cached table and decision dropped.
    A resolved whole-MoE row returns its kernel name in place of its
    implementation."""
    environ = {k: v for k, v in os.environ.items() if k not in env}
    environ.update((k, v) for k, v in env.items() if v is not None)
    with patch.dict(os.environ, environ, clear=True), patch(
        "aiter.fused_moe.cfg_2stages", None
    ), patch.dict("aiter.fused_moe.cfg_2stages_by_limit_tag", {}, clear=True), patch(
        "aiter.fused_moe.get_cu_num", return_value=cu_num
    ), patch(
        "aiter.fused_moe.resolve_fused_moe_impl",
        lambda name: name if name.startswith("impl__") else None,
    ):
        AITER_CONFIGS.get_config_file.cache_clear()
        get_2stage_cfgs.cache_clear()
        _staged_2stage_cfgs.cache_clear()
        try:
            yield
        finally:
            get_2stage_cfgs.cache_clear()
            _staged_2stage_cfgs.cache_clear()
            AITER_CONFIGS.get_config_file.cache_clear()


def resolved(metadata):
    """The FlyDSL config string of a whole-MoE row, or (stage-1 kernel,
    stage-2 kernel, block_m)."""
    if metadata.full_impl is not None:
        return metadata.full_impl.rpartition("__")[2]
    # A 1-stage kernel has no stage 2.
    return (
        *(
            getattr(stage, "keywords", {}).get("kernelName")
            for stage in (metadata.stage1, metadata.stage2)
        ),
        metadata.block_m,
    )


def test_num_local_tokens_dispatch():
    """A FlyDSL row keeps a call with num_local_tokens. A clamped SiLU whose
    inter_dim CK cannot clamp (not a multiple of 128) and no FlyDSL row in use
    takes the FlyDSL default for its token count."""
    configs = Path(aiter.__file__).parent / "configs/model_configs"
    qwen_csv = configs / "qwen3_5_35b_fp8_ptpc_tuned_fmoe.csv"
    qwen, v41 = (2048, 512, 257, 9), (5120, 576, 385, 7)

    def kernel(shape, token, limit, has_num_local_tokens, is_ep=False, bypass="0"):
        with tuned_dispatch(
            AITER_CONFIG_FMOE=str(qwen_csv), AITER_BYPASS_TUNE_CONFIG=bypass
        ):
            return get_2stage_cfgs(
                token, *shape, dtypes.bf16, dtypes.fp8, dtypes.fp8,
                QuantType.per_Token, True, ActivationType.Silu, False, 0, 0,
                is_ep=is_ep, swiglu_limit=limit,
                has_num_local_tokens=has_num_local_tokens,
            ).full_impl  # fmt: skip

    def flydsl(config):
        return make_fused_moe_impl_kernel_name(IMPL, config)

    # The row differs from the default, so keeping it and falling back differ.
    row = flydsl("64_256_128_True:default:0")
    assert kernel(qwen, 1024, None, False) == row
    assert kernel(qwen, 1024, None, True) == row
    assert kernel(qwen, 1024, 10.0, True) == row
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


def block_scale_dispatch(
    token, shape, activation, doweight_stage1, cu_num=80, **options
):
    """What get_2stage_cfgs resolves for a per_1x128 call of the shipped tuned
    tables at ``cu_num`` CUs (80 by default), as ``resolved`` reads it."""
    # "staged": the lookup of fused_moe_prepare_stage2 on a whole-MoE row.
    resolve = _staged_2stage_cfgs if options.pop("staged", False) else get_2stage_cfgs
    with tuned_dispatch(cu_num, AITER_CONFIG_FMOE=None):
        metadata = resolve(
            token, *shape, dtypes.bf16, dtypes.fp8, dtypes.fp8,
            QuantType.per_1x128, True, activation, doweight_stage1, 0, 0,
            **options,
        )  # fmt: skip
    return resolved(metadata)


def ck_block_scale_pair(block_m, activation, doweight_stage1):
    """The CK block-scale kernels the per_1x128 rows were tuned to before."""
    tile = {16: "256x16x128x256_1x4", 64: "256x64x128x128_1x4"}[block_m]
    version = {16: "v1", 64: "v3"}[block_m]
    stem = f"{tile}_MulABScaleExpertWeightA8W8blkscale_{version}_Nswizzle0_Quant4"
    weight = int(doweight_stage1)
    return (
        f"moe_ck2stages_gemm1_{stem}_MulRoutedWeight{weight}_{activation}_F8_F8_B16",
        f"moe_ck2stages_gemm2_{stem}_MulRoutedWeight{1 - weight}_F8_F8_B16",
        block_m,
    )


def test_block_scale_dispatch():
    """A per_1x128 call that its tuned FlyDSL row cannot run resolves to the CK
    block-scale pair those rows were tuned to (its row block, not the untuned
    default's), and every other call keeps the FlyDSL row."""
    wide, wider, narrow = (7168, 256, 256, 8), (7168, 512, 256, 8), (4096, 384, 128, 8)
    silu, gelu = ActivationType.Silu, ActivationType.Gelu
    for token, shape, act, doweight in (
        # Tuned token counts (callers round the batch up to one).
        (1, wide, silu, True),
        (512, wide, silu, True),
        (2048, wide, gelu, False),
        (256, wider, gelu, True),
        (1024, narrow, silu, True),
    ):
        row = block_scale_dispatch(token, shape, act, doweight)
        assert isinstance(row, str), (token, shape, row)
        ck = ck_block_scale_pair(
            64 if shape == narrow else 16, "silu" if act == silu else "gelu", doweight
        )
        # expert_mask (EP), a staged call (fused_moe_prepare_stage2), and
        # every option the whole-graph checks of get_2stage_cfgs refuse.
        for options in (
            {"is_ep": True},
            {"staged": True},
            {"has_stage1_bias": True},
            {"has_stage2_bias": True},
            {"has_activation_scales": True},
            {"has_stage2_scatter": True},
            {"input_dtype": dtypes.fp8},
            {"is_shuffled": False},
            {"gate_mode": "interleave"},
        ):
            got = block_scale_dispatch(token, shape, act, doweight, **options)
            assert got == ck, (token, shape, options, got)
    # A row of another activation, found through the act_type-agnostic table
    # (this shape has GELU rows without the stage-1 weight and no SiLU one),
    # serves no call: the CK rows these rows replace were not in that table,
    # so the call keeps the default heuristics, its route with no tuned table.
    for token in (1, 16, 64, 1024):
        assert isinstance(block_scale_dispatch(token, narrow, gelu, False), str)
        for options in (
            {},
            {"has_num_local_tokens": True},
            {"is_ep": True},
            {"staged": True},
            {"has_stage2_bias": True},
        ):
            got = block_scale_dispatch(token, narrow, silu, False, **options)
            with patch.dict(os.environ, {"AITER_BYPASS_TUNE_CONFIG": "1"}):
                default = block_scale_dispatch(token, narrow, silu, False, **options)
            assert not isinstance(default, str), (token, options, default)
            assert got == default, (token, options, got, default)
    # A clamped SiLU (swiglu_limit): the prefill pipelines and the batch-1 /
    # direct kernels clamp and keep their row, with or without a row count.
    # GELU ignores the limit.
    prefill16 = block_scale_dispatch(512, wide, silu, True)
    assert Config.from_string(prefill16).use_prefill
    for options in ({}, {"has_num_local_tokens": True}):
        assert (
            block_scale_dispatch(512, wide, silu, True, swiglu_limit=7.0, **options)
            == prefill16
        )
    small = ((1, wide, 16), (2, wide, 16), (2, narrow, 64), (4, narrow, 64))
    for token, shape, block_m in small:
        direct = block_scale_dispatch(token, shape, silu, True)
        assert not Config.from_string(direct).use_prefill, (token, direct)
        for options in ({}, {"has_num_local_tokens": True}):
            got = block_scale_dispatch(
                token, shape, silu, True, swiglu_limit=7.0, **options
            )
            assert got == direct, (token, shape, options, got)
        assert (
            block_scale_dispatch(token, shape, silu, True, swiglu_limit=0.0) == direct
        )
    direct = block_scale_dispatch(1, wider, gelu, True)
    assert block_scale_dispatch(1, wider, gelu, True, swiglu_limit=7.0) == direct
    # No row is tuned for SwiGLU, so it keeps the default heuristics as well.
    swiglu = ActivationType.Swiglu
    for token, shape, _ in (*small, (512, wide, 16)):
        got = block_scale_dispatch(token, shape, swiglu, True)
        with patch.dict(os.environ, {"AITER_BYPASS_TUNE_CONFIG": "1"}):
            default = block_scale_dispatch(token, shape, swiglu, True)
        assert not isinstance(default, str), (token, default)
        assert got == default, (token, got, default)
    # num_local_tokens alone keeps a block-scale row (see
    # test_num_local_tokens_dispatch for the other families). Where the row
    # block is wider than the 16 rows of the CK pair, the call runs the 16-row
    # pipeline: the live rows may be far fewer than the row's token count,
    # where a wider block loses to CK.
    for token, shape, kept in (
        (1, wide, True),  # batch-1
        (256, wide, True),  # 16-row tile, CK pair 16
        (1024, wide, False),  # 32-row tile, CK pair 16
        (8192, wide, False),  # 64-row tile, CK pair 16
        (1024, wider, False),
        (1024, narrow, True),  # 32-row tile, CK pair 64
        (32768, narrow, True),  # 64-row tile, CK pair 64
    ):
        row = block_scale_dispatch(token, shape, silu, True)
        got = block_scale_dispatch(token, shape, silu, True, has_num_local_tokens=True)
        expected = row if kept else "16_256_256_True:default:0"
        assert isinstance(row, str) and got == expected, (token, shape, got)
        assert kept or Config.from_string(row).BLOCK_M > 16, (token, shape, row)


def shipped_304_rows():
    """(FlyDSL row, the CK row it replaced, swiglu_limit) of every gfx942
    per_1x128 row of cu_num 304 that names this backend in the shipped tables;
    the replaced row follows it under flydsl_fallback_tag."""
    configs = Path(aiter.__file__).parent / "configs/model_configs"
    rows = []
    for name in (
        "a8w8_blockscale_tuned_fmoe_mistral_large4_gfx942.csv",
        "a8w8_blockscale_tuned_swiglu_limit_fmoe_gfx942.csv",
    ):
        table = pd.read_csv(configs / name, dtype=str, keep_default_na=False)
        table = table[
            (table["cu_num"] == "304") & (table["q_type"] == "QuantType.per_1x128")
        ]
        for _, row in table[
            table["kernelName1"].str.startswith(f"impl__{IMPL}__")
        ].iterrows():
            tag = row["_tag"]
            replaced = table[
                (table["token"] == row["token"])
                & (table["model_dim"] == row["model_dim"])
                & (table["_tag"] == flydsl_fallback_tag(tag))
            ]
            assert len(replaced) == 1, (name, row["token"], tag)
            limit = float(tag.split("=")[1]) if tag else None
            rows.append((row, replaced.iloc[0], limit))
    return rows


def test_replaced_row_dispatch_304():
    """At 304 CUs every FlyDSL row keeps the CK row it replaced next to it
    (_tag flydsl_fallback, or swiglu_limit=N;flydsl_fallback in the swiglu_limit
    table): a call the FlyDSL row cannot run gets that row's kernels and row
    block, which the table reads never return otherwise. The plain call and a
    call with a row count keep the FlyDSL row."""
    rows = shipped_304_rows()
    assert len(rows) == 20, len(rows)
    for row, replaced, limit in rows:
        token = int(row["token"])
        shape = tuple(int(row[c]) for c in ("model_dim", "inter_dim", "expert", "topk"))
        config = row["kernelName1"].rpartition("__")[2]
        ck = (
            replaced["kernelName1"],
            replaced["kernelName2"],
            int(replaced["block_m"]),
        )
        assert ck[0].startswith("moe_ck2stages_gemm1_"), ck

        resolve = functools.partial(
            block_scale_dispatch,
            token,
            shape,
            ActivationType.Silu,
            False,
            cu_num=304,
            swiglu_limit=limit,
        )

        assert resolve() == config, (token, shape, limit)
        assert resolve(has_num_local_tokens=True) == config, (token, shape, limit)
        for options in (
            {"is_ep": True},
            {"staged": True},
            {"has_stage2_bias": True},
            {"has_activation_scales": True},
            {"has_stage2_scatter": True},
            {"is_shuffled": False},
        ):
            got = resolve(**options)
            assert got == ck, (token, shape, limit, options, got)


def test_fp8_blockscale_row_staged_dispatch():
    """The FP8 block-scale backend (impl__flydsl_gfx942_fp8_blockscale__ rows)
    has no separate stage 2 either: on every shipped row of it, a staged call
    (fused_moe_prepare_stage2), with or without EP, takes the CK block-scale
    pair, as on the flydsl_gfx942 rows (no table keeps a CK row these rows
    replaced), and the plain call keeps the row."""
    tables = [Path(aiter.__file__).parent / "configs/tuned_fmoe.csv"]
    tables += model_config_files("tuned_fmoe")
    rows = pd.concat(
        table[table["kernelName1"].str.startswith(_FLYDSL_BLOCKSCALE_KERNEL_PREFIX)]
        for table in (
            pd.read_csv(path, dtype=str, keep_default_na=False) for path in tables
        )
        if "kernelName1" in table
    )
    assert len(rows), "no shipped FP8 block-scale rows"
    for cu_num, group in rows.groupby("cu_num"):
        with tuned_dispatch(int(cu_num), AITER_CONFIG_FMOE=None):
            for _, row in group.iterrows():
                token, model_dim, inter_dim, expert, topk = (
                    int(row[c])
                    for c in ("token", "model_dim", "inter_dim", "expert", "topk")
                )
                args = (
                    token, model_dim, inter_dim, expert, topk, dtypes.bf16,
                    dtypes.fp8, dtypes.fp8, QuantType.per_1x128, True,
                    ActivationType.Silu, False, 0, 0,
                )  # fmt: skip
                config = row["kernelName1"].rpartition("__")[2]
                ck = ck_block_scale_pair(
                    16 if model_dim % 256 == inter_dim % 256 == 0 else 64,
                    "silu",
                    False,
                )
                for is_ep in (False, True):
                    where = (cu_num, args[:5], is_ep)
                    got = resolved(get_2stage_cfgs(*args, is_ep=is_ep))
                    assert got == config, (where, got)
                    got = resolved(_staged_2stage_cfgs(*args, is_ep=is_ep))
                    assert got == ck, (where, got)


def limit_table_dispatch(token, limit, rows):
    """What get_2stage_cfgs resolves at 304 CUs for a per_1x128 SiLU call of
    2048x768, 128 experts, topk 8 with swiglu_limit=limit, when the swiglu_limit
    table holds ``rows`` ({token: (kernelName1, kernelName2, block_m)})."""
    configs = Path(aiter.__file__).parent / "configs/model_configs"
    table = pd.read_csv(configs / "a8w8_blockscale_tuned_swiglu_limit_fmoe_gfx942.csv")
    table = table[
        (table["model_dim"] == 2048) & (table["_tag"] == f"swiglu_limit={int(limit)}")
    ].copy()
    # A column of FlyDSL rows only (no stage 2 names) reads as float NaN.
    for column in ("kernelName1", "kernelName2"):
        table[column] = table[column].fillna("").astype(object)
    for row_token, (name1, name2, block_m) in rows.items():
        hit = table["token"] == row_token
        assert hit.sum() == 1, row_token
        table.loc[hit, ["kernelName1", "kernelName2", "block_m"]] = [
            name1,
            name2,
            block_m,
        ]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "limit_rows_tuned_swiglu_limit_fmoe.csv")
        table.to_csv(path, index=False)
        with tuned_dispatch(
            304, AITER_CONFIG_FMOE=None, AITER_CONFIG_FMOE_SWIGLU_LIMIT=path
        ):
            metadata = get_2stage_cfgs(
                token, 2048, 768, 128, 8, dtypes.bf16, dtypes.fp8, dtypes.fp8,
                QuantType.per_1x128, True, ActivationType.Silu, False, 0, 0,
                swiglu_limit=limit,
            )  # fmt: skip
    return resolved(metadata)


# The CK block-scale pair the swiglu_limit table named for 2048x768 before its
# rows moved to FlyDSL.
LIMIT_CK_PAIR = ck_block_scale_pair(16, "silu", False)


def test_limit_table_dispatch():
    """A swiglu_limit table row may name a gfx942 FlyDSL config whose pipeline
    clamps (every block-scale config: the prefill pipelines, with the atomic
    Down and the nt / s<n> options, and the batch-1 / direct kernels, with sk):
    the call runs it. A row whose kernels do not clamp (a CK stage 1 without
    the SiLU) is rejected, and a CK row of the table keeps its pair."""
    for limit in (5.0, 7.0):
        for token, config, block_m in (
            (1024, "64_256_128_True:default:0", 64),
            (1024, "64_256_128_True:atomic:0:nt", 64),
            (32, "16_256_256_True:atomic:0:nt-s8", 16),
            (1, "16_16_16_False:default:0", 16),
            (1, "16_16_16_False:default:0:nt-sk", 16),
        ):
            name = make_fused_moe_impl_kernel_name(IMPL, config)
            rows = {token: (name, "", block_m)}
            assert limit_table_dispatch(token, limit, rows) == config, config
        # A CK row of the table keeps its pair next to a FlyDSL row.
        prefill = make_fused_moe_impl_kernel_name(IMPL, "64_256_128_True:default:0")
        ck = limit_table_dispatch(
            32, limit, {1024: (prefill, "", 64), 32: LIMIT_CK_PAIR}
        )
        assert ck == LIMIT_CK_PAIR, ck
        unclamped = (ck[0].replace("_silu_", "_gelu_"), ck[1], ck[2])
        try:
            limit_table_dispatch(32, limit, {32: unclamped})
        except ValueError as error:
            assert "do not apply swiglu_limit" in str(error), error
        else:
            raise AssertionError("a limit row that does not clamp must be rejected")


def _moev2_keeps(problem, csv):
    """Whether aiter.moev2 keeps `problem`'s FlyDSL row, reading `csv` as its own tuned
    table (v2 does not read AITER_CONFIG_FMOE)."""
    env = {k: v for k, v in os.environ.items() if k != "AITER_CONFIG_FMOE"}
    env |= {"AITER_MOEV2_TUNED_TABLE": str(csv)}
    env |= {"AITER_MOEV2_TUNED_TABLE_MODE": "replace"}
    with patch.dict(os.environ, env, clear=True):
        tuned.clear_cache()
        try:
            found = tuned_table.lookup(problem)
            name = str(found.cells["kernelName1"])
            rejection = WholeGraph().check_row(
                problem, found.cells, name, exact=found.exact
            )
            return rejection is None
        finally:
            tuned.clear_cache()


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
        kept = _moev2_keeps(problem, csv)
        assert kept == (legacy is not None), (token, activation, doweight_stage1)
        return legacy

    with tempfile.TemporaryDirectory() as tmp:
        csv = Path(tmp) / "tuned_fmoe.csv"
        rows.to_csv(csv, index=False)
        with tuned_dispatch(AITER_CONFIG_FMOE=str(csv)):
            batch1 = make_fused_moe_impl_kernel_name(IMPL, "16_16_16_False:default:0")
            direct = make_fused_moe_impl_kernel_name(
                IMPL, "16_16_16_False_True:default:0"
            )
            assert kernel(1, ActivationType.Silu, False) == batch1
            assert kernel(1, ActivationType.Gelu, False) is None
            assert kernel(2, ActivationType.Gelu, False) == direct
            assert kernel(4, ActivationType.Silu, True) == direct
            assert kernel(4, ActivationType.Silu, True, True) == direct
            assert kernel(1, ActivationType.Gelu, False, True) is None


def test_block_scale_block_size_m():
    """A caller's block_size_M (the block_m a per_1x128 row had on CK) is not
    an error on the block-scale pipelines and does not change their output;
    the other quant types still reject a row block that is not the tile's."""
    for token, inter_dim, config in (
        (300, 512, "16_256_256_True:default:0"),
        (600, 384, "32_256_128_True:default:0"),
        (600, 384, "64_256_128_True:default:0"),
    ):
        request, reference, _ = make_case(
            token, 2560, inter_dim, 257, 9, "per_1x128", "silu", "random", True
        )
        impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
        expected = impl(request)
        check_output(reference, expected, config)
        for block_size_m in (16, 32, 64):
            output = impl(dataclasses.replace(request, block_size_m=block_size_m))
            assert torch.equal(output, expected), (config, block_size_m)
    request, _, _ = make_case(600, 2560, 384, 257, 9, "ptpc", "silu", "random", True)
    impl = resolve_fused_moe_impl(
        make_fused_moe_impl_kernel_name(IMPL, "64_128_128_True:default:0")
    )
    try:
        impl(dataclasses.replace(request, block_size_m=16))
    except NotImplementedError:
        pass
    else:
        raise AssertionError("a per-token row accepted another row block")


def test_block_scale_tiny_groups():
    """Activation groups with a tiny nonzero absmax keep their own scale. The
    activations are scaled by 2**-34 and the Gate/Up weight scales by 2**34,
    both exact, so the result must not move: every 128-wide group then has an
    absmax near 2e-10 and a scale below 1e-12, which a floor at 1e-12 in the
    block-scaled Gate/Up would raise (by up to 2.4x at the quantizer's own
    floor, absmax 1e-10)."""
    shift = 2.0**-34
    for token, config in (
        (1, "16_16_16_False"),
        (4, "16_16_16_False_True"),
        (64, "16_256_256_True"),
        (64, "16_256_256_True:atomic:0:nt"),
        (300, "32_256_128_True"),
        (300, "64_256_128_True"),
    ):
        impl, request, _, _ = check_moe(
            token, 2560, 512, 257, 9, "per_1x128", "silu", "random", config
        )
        expected = impl(request).clone()
        tiny = dataclasses.replace(
            request,
            hidden_states=request.hidden_states * shift,
            w1_scale=request.w1_scale / shift,
        )
        scales = tiny.hidden_states.float().abs().view(token, -1, 128).amax(-1) / 240
        assert float(scales.median()) < 1e-12 and float(scales.min()) > 4e-13, config
        diff = rms_error(expected, impl(tiny), token_rms(expected))
        assert diff < PATH_DIFF_LIMIT, f"{config}: tiny groups moved the result {diff}"


def test_block_scale_row_count():
    """num_local_tokens far below the batch, zero, and as an int64 tensor on
    the block-scale pipelines: the rows below the count are the call of those
    rows alone, the others are zero, whatever the dropped rows hold."""
    for token, inter_dim, config in (
        (1024, 512, "16_256_256_True:default:0"),
        (1024, 384, "32_256_128_True:default:0"),
        (8, 256, "16_16_16_False_True:default:0"),
    ):
        parsed = Config.from_string(config)
        request, _, _ = make_case(
            token, 2560, inter_dim, 257, 9, "per_1x128", "silu", "local_tokens",
            parsed.use_prefill,
        )  # fmt: skip
        impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
        # Direct decoding takes 2 tokens or more, also for the rows alone.
        few = 1 if parsed.use_prefill else 2
        for count, dtype in ((0, torch.int32), (few, torch.int32), (3, torch.int64)):
            counted = dataclasses.replace(
                request, num_local_tokens=torch.tensor([count], dtype=dtype)
            )
            with patch(
                "aiter.ops.flydsl.fused_moe_gfx942._gateup_output", stale_gateup_output
            ), patch(
                "aiter.ops.flydsl.fused_moe_gfx942._fused_gateup_output",
                stale_fused_gateup_output,
            ):
                output = impl(counted)
            assert bool((output[count:] == 0).all()), (config, count)
            if count == 0:
                continue
            alone = dataclasses.replace(
                request,
                hidden_states=request.hidden_states[:count].contiguous(),
                topk_weight=request.topk_weight[:count].contiguous(),
                topk_ids=request.topk_ids[:count].contiguous(),
                num_local_tokens=None,
            )
            expected = impl(alone)
            assert bool(torch.isfinite(output).all()), (config, count)
            if parsed.use_prefill:
                assert torch.equal(output[:count], expected), (config, count)
            else:
                # The direct kernels sum a token's routes in launch order.
                diff = rms_error(expected, output[:count], token_rms(expected))
                assert diff < PATH_DIFF_LIMIT, (config, count, diff)


def test_quant_per_tensor():
    """The per-tensor quantization of the prefill path against torch: the scale
    bit for bit, and codes that dequantize to the input within one FP8 step,
    for one workgroup and many, with and without a row count."""
    dtype = dtypes.fp8
    fmax = torch.finfo(dtype).max
    torch.manual_seed(0)
    for rows, cols, magnitude in (
        (1, 2048, 1.0),
        (7, 4096, 30.0),
        (513, 320, 1e-3),
        (2048, 7168, 2.0),
        (5, 8, 0.0),
    ):
        x = (torch.randn(rows, cols) * magnitude).to(dtypes.bf16)
        for num_rows in (None, torch.tensor([max(1, rows // 2)], dtype=torch.int32)):
            valid = x if num_rows is None else x[: int(num_rows)]
            expected = valid.float().abs().amax().reshape(1) / fmax
            codes, scale = _quant_per_tensor(x, quant_dtype=dtype, num_rows=num_rows)
            assert torch.equal(scale, expected), (rows, cols, magnitude)
            error = (codes[: valid.shape[0]].float() * scale - valid.float()).abs()
            assert bool((error <= valid.float().abs() / 16 + scale).all())


def test_intermediate_pad_dispatch(tmp_dir):
    """FlyDSL rows take intermediate padding where the kernels skip it, and
    compute a tail under 64 columns that they cannot skip."""
    shape = (2560, 192, 513, 11)
    for config, pad, skipped, ok in (
        ("16_16_16_False", 32, True, True),
        ("16_128_64_False", 64, True, True),
        ("16_16_16_False", 16, False, True),
        ("64_128_128_True", 32, False, True),
        ("64_128_128_True", 64, False, False),
        ("16_16_16_False", 192, False, False),
    ):
        assert intermediate_pad_skipped(config, 192, pad, True) == skipped
        reason = intermediate_pad_reason(config, 192, pad, True)
        assert (reason is None) == ok, (config, pad, reason)
        problem = _Problem(8, 513, 384, 2560, 2560, 192, 11, "no", pad)
        assert (Config.from_string(config).unsupported_reason(problem) is None) == ok
    assert not intermediate_pad_skipped("16_16_16_False", 192, 32, False)
    assert intermediate_pad_reason("16_16_16_False", 192, 64, False)
    # 160 stored columns: 128 valid fit two 128-wide Gate/Up blocks, while the
    # unpadded width needs a third that runs past the weight rows.
    assert intermediate_pad_skipped("16_128_64_False", 160, 32, True)
    for config, pad, ok in (
        ("16_16_16_False", 0, True),
        ("16_16_16_False_True", 0, True),
        ("16_128_64_False", 0, False),
        ("16_128_64_False", 32, True),
    ):
        problem = _Problem(8, 513, 320, 2560, 2560, 160, 11, "no", pad)
        reason = Config.from_string(config).unsupported_reason(problem)
        assert (reason is None) == ok, (config, pad, reason)
    # Stored widths that are not a multiple of 32, and negative pads, are
    # rejected before the kernel build.
    for config, inter_dim, pad in (
        ("16_16_16_False", 176, 16),
        ("16_16_16_False", 208, 80),
        ("16_16_16_False_True", 176, 0),
        ("16_16_16_False", 192, -32),
    ):
        assert not intermediate_pad_skipped(config, inter_dim, pad, True)
        if not 0 <= pad < 64:
            assert intermediate_pad_reason(config, inter_dim, pad, True)
        problem = _Problem(8, 513, 2 * inter_dim, 2560, 2560, inter_dim, 11, "no", pad)
        assert Config.from_string(config).unsupported_reason(problem), (config, pad)
    # FP8 weights keep a multiple of 64.
    fp8 = _Problem(8, 513, 320, 2560, 2560, 160, 11, "ptpc")
    assert Config.from_string("16_16_16_False").unsupported_reason(fp8)

    # (token, intermediate_pad) -> config; a nonzero pad only matches that pad.
    rows = {
        (1, 0): "16_16_16_False:default:0",
        (16, 0): "16_128_64_False:default:0",
        (16, 32): "16_16_16_False:default:0",
        (64, 0): "16_128_64_False:default:0",
        (64, 32): "16_16_16_False:default:0",
        (128, 0): "16_128_64_False:default:0",
        (1024, 0): "64_128_128_True:default:0",
    }
    csv = Path(tmp_dir) / "fmoe_pad.csv"
    table = pd.DataFrame(
        {
            "gfx": "gfx942",
            "cu_num": 304,
            "token": [token for token, _ in rows],
            "model_dim": shape[0],
            "inter_dim": shape[1],
            "expert": shape[2],
            "topk": shape[3],
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.bfloat16",
            "q_dtype_w": "torch.bfloat16",
            "q_type": "QuantType.No",
            "use_g1u1": 1,
            "doweight_stage1": 0,
            "block_m": 16,
            "ksplit": 0,
            "kernelName1": [
                make_fused_moe_impl_kernel_name(IMPL, c) for c in rows.values()
            ],
            "kernelName2": "",
            "run_1stage": 0,
            "intermediate_pad": [pad for _, pad in rows],
            "_tag": "",
        }
    )
    # A second padded row for one shape, kept apart by its tag.
    retune = table[(table.token == 16) & (table.intermediate_pad == 32)].assign(
        kernelName1=make_fused_moe_impl_kernel_name(IMPL, "16_128_64_False:default:0"),
        _tag="retune",
    )
    # Gelu rows: at 64 tokens without a pad, at 128 with it.
    gelu = table[(table.token == 64) & (table.intermediate_pad == 0)]
    gelu = pd.concat([gelu, gelu.assign(token=128, intermediate_pad=32)])
    gelu = gelu.assign(act_type="ActivationType.Gelu")
    pd.concat([table, retune, gelu]).to_csv(csv, index=False)

    def kernel(token, pad, activation=ActivationType.Silu):
        with patch.dict(os.environ, {"AITER_CONFIG_FMOE": str(csv)}), patch(
            "aiter.fused_moe.cfg_2stages", None
        ), patch("aiter.fused_moe.get_cu_num", return_value=304), patch(
            "aiter.fused_moe.get_gfx_runtime", return_value="gfx942"
        ), patch(
            "aiter.fused_moe.resolve_fused_moe_impl",
            lambda name: name if name.startswith("impl__") else None,
        ):
            AITER_CONFIGS.get_config_file.cache_clear()
            get_2stage_cfgs.cache_clear()
            try:
                return get_2stage_cfgs(
                    token, *shape, dtypes.bf16, dtypes.bf16, dtypes.bf16,
                    QuantType.No, True, activation, False, 0, pad,
                ).full_impl  # fmt: skip
            finally:
                get_2stage_cfgs.cache_clear()
                AITER_CONFIGS.get_config_file.cache_clear()

    def flydsl(token, pad):
        return make_fused_moe_impl_kernel_name(IMPL, rows[(token, pad)])

    assert kernel(1, 0) == flydsl(1, 0)
    assert kernel(1, 32) == flydsl(1, 0)
    assert kernel(16, 0) == flydsl(16, 0)
    # The first of the duplicate padded rows.
    assert kernel(16, 32) == flydsl(16, 32)
    # Like the unpadded rows, padded Silu rows serve other activations.
    assert kernel(16, 0, ActivationType.Swiglu) == flydsl(16, 0)
    assert kernel(16, 32, ActivationType.Swiglu) == flydsl(16, 32)
    # Another pad does not match the padded row.
    assert kernel(16, 64) == flydsl(16, 0)
    # A tail under 64 columns that the row cannot skip keeps the row.
    assert kernel(1, 16) == flydsl(1, 0)
    assert kernel(1024, 32) == flydsl(1024, 0)
    # A wider one falls back to the default heuristics instead of raising.
    assert kernel(1024, 64) is None
    # A Gelu call runs a row tuned for Gelu only, and a Gelu row under the other
    # kind of key (with or without the pad) does not vouch for a Silu row.
    # aiter.moev2 makes the same choices.
    for token, pad, runs in (
        (64, 0, True),
        (64, 32, False),
        (128, 32, True),
        (128, 0, False),
    ):
        legacy = kernel(token, pad, ActivationType.Gelu)
        assert (legacy is not None) == runs, (token, pad, legacy)
        problem = MoeProblem.from_legacy_key(
            token, *shape, dtypes.bf16, dtypes.bf16, dtypes.bf16,
            QuantType.No, True, ActivationType.Gelu, False, 0, pad,
            arch="gfx942", cu_num=304,
        )  # fmt: skip
        assert _moev2_keeps(problem, csv) == runs, (token, pad)

    def logged_key(token, pad):
        lines = []
        with patch(
            "aiter.fused_moe.logger.info",
            side_effect=lambda m, *a, **k: lines.append(m),
        ):
            kernel(token, pad)
        return next(line for line in lines if line.startswith("[fused_moe] using"))

    # The logged key carries the pad only when the padded row matched.
    assert logged_key(16, 32).endswith(", True, False, 32)")
    assert logged_key(16, 64).endswith(", True, False)")


def test_intermediate_pad_param_space():
    """The moev2 tuner lists the BF16 decode configs a 160-wide layer runs, with
    its intermediate_pad."""

    def decode_configs(pad):
        problem = MoeProblem.from_legacy_key(
            8, 2560, 160, 513, 11, dtypes.bf16, dtypes.bf16, dtypes.bf16,
            QuantType.No, True, ActivationType.Silu, False, 0, pad,
            arch="gfx942", cu_num=304,
        )  # fmt: skip
        return {
            p["kernel"].rpartition("__")[2] for p in WholeGraph().param_space(problem)
        }

    narrow = {"16_16_16_False:default:0", "16_16_16_False_True:default:0"}
    assert decode_configs(0) == narrow
    # Its 128-wide Gate/Up blocks fit the 128 valid columns only.
    assert decode_configs(32) == narrow | {"16_128_64_False:default:0"}


def test_shipped_intermediate_pad_rows():
    """The shipped Qwen3.8-Flash-Next TP4 rows for 1-256 tokens apply with its
    32-column pad and skip it, and calls of 1-8 tokens run FlyDSL without it too.
    Each size has a pad-32 row, so the AOT build compiles the kernels that pad
    runs."""
    shape = (2560, 192, 513, 11)
    pad_rows = pd.read_csv(
        Path(aiter.__file__).parent
        / "configs/model_configs/qwen38_flash_next_bf16_inter_pad_tuned_fmoe.csv"
    )
    assert sorted(pad_rows.token) == [1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert (pad_rows.intermediate_pad == 32).all()

    def lookup(token, pad):
        return get_2stage_cfgs(
            token, *shape, dtypes.bf16, dtypes.bf16, dtypes.bf16,
            QuantType.No, True, ActivationType.Silu, False, 0, pad,
        ).full_impl  # fmt: skip

    env = {k: v for k, v in os.environ.items() if k != "AITER_CONFIG_FMOE"}
    with patch.dict(os.environ, env, clear=True), patch(
        "aiter.fused_moe.cfg_2stages", None
    ), patch("aiter.fused_moe.get_cu_num", return_value=304), patch(
        "aiter.fused_moe.get_gfx_runtime", return_value="gfx942"
    ), patch(
        "aiter.fused_moe.resolve_fused_moe_impl",
        lambda name: name if name.startswith("impl__") else None,
    ):
        AITER_CONFIGS.get_config_file.cache_clear()
        get_2stage_cfgs.cache_clear()
        try:
            for token, name in zip(pad_rows.token, pad_rows.kernelName1):
                assert lookup(token, 32) == name, token
                config = name.removeprefix(f"impl__{IMPL}__")
                assert intermediate_pad_skipped(config, shape[1], 32, True), token
            for token in (1, 2, 4, 8):
                assert lookup(token, 0).startswith(f"impl__{IMPL}__"), token
        finally:
            get_2stage_cfgs.cache_clear()
            AITER_CONFIGS.get_config_file.cache_clear()


def check_intermediate_pad(
    token, config, tail=float("nan"), inter_valid=160, inter_dim=192
):
    """A padded Down K and Gate/Up halves give the unpadded result. With a NaN
    weight tail, neither that tail nor the Gate/Up output tail reaches the
    result; a last Gate/Up block or a K prefetch may still read into them."""
    torch.manual_seed(0)
    model_dim, experts, topk = 2560, 513, 11
    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16)
    w1 = torch.randn((experts, 2 * inter_valid, model_dim), dtype=dtypes.bf16)
    w2 = torch.randn((experts, model_dim, inter_valid), dtype=dtypes.bf16)
    topk_weights, topk_ids = route(hidden, experts, topk, "random")
    stage1 = torch_moe_stage1(
        hidden, w1, w2, topk_weights, topk_ids, dtype=dtypes.bf16,
        activation=ActivationType.Silu, quant_type=QuantType.No,
    )  # fmt: skip
    reference = torch_moe_stage2(
        stage1.view(token, topk, -1), w1, w2, topk_weights, topk_ids,
        dtype=dtypes.bf16, quant_type=QuantType.No,
    )  # fmt: skip

    pad = inter_dim - inter_valid
    w1_padded = torch.full((experts, 2, inter_dim, model_dim), tail, dtype=dtypes.bf16)
    w1_padded[:, :, :inter_valid] = w1.view(experts, 2, inter_valid, model_dim)
    w2_padded = torch.full((experts, model_dim, inter_dim), tail, dtype=dtypes.bf16)
    w2_padded[..., :inter_valid] = w2
    request = FusedMoeRequest(
        hidden_states=hidden,
        w1=shuffle_weight(w1_padded.view(experts, 2 * inter_dim, model_dim), (16, 16)),
        w2=shuffle_weight(w2_padded, layout=(16, 16)),
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        activation=ActivationType.Silu,
        quant_type=QuantType.No,
        intermediate_pad=pad,
    )
    impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
    with patch("aiter.ops.flydsl.fused_moe_gfx942._gateup_output", stale_gateup_output):
        output = impl(request)
    check_output(reference, output, f"{config} padded {inter_valid}/{inter_dim}")


def route(hidden, experts, topk, routing):
    token = hidden.shape[0]
    # "local_tokens" routes every row; num_local_tokens drops the tail.
    if routing in (
        "random",
        "padding",
        "pad_rows",
        "local_tokens",
        "oor_ids",
        "ids_i64",
        "w_bf16",
    ):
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
    """The tensor stored after a NaN expert, so reading expert -1 shows up."""
    if tensor is None:
        return None
    storage = torch.empty((tensor.shape[0] + 1, *tensor.shape[1:]), dtype=tensor.dtype)
    storage[0].fill_(float("nan"))
    view = storage[1:].copy_(tensor)
    if hasattr(tensor, "is_shuffled"):
        view.is_shuffled = tensor.is_shuffled
    return view


def stale_gateup_output(hidden_states, problem):
    """Gate/Up output that starts as inf, like reused memory."""
    return _gateup_output(hidden_states, problem).fill_(float("inf"))


def stale_fused_gateup_output(hidden_states, problem):
    """The same for a Gate/Up that quantizes for the Down: NaN in the FP8
    values and in the scales of every row no route writes."""
    return _fused_gateup_output(hidden_states, problem).fill_(float("nan"))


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
    torch_quant = aiter.get_torch_quant(q_type)

    def quantize_activation(x):
        # Decode and batch-1 kernels read BF16 activations even with FP8 weights.
        if quantize_activations:
            if q_type == QuantType.per_1x128:
                # The 1x128 torch quant takes rows; routes keep their own scales.
                x = x.reshape(-1, x.shape[-1])
            return torch_quant(x, quant_dtype=q_dtype)
        if q_type == QuantType.per_1x128:
            # One scale per row and 128 columns, as the block-scaled batch-1
            # kernels round their BF16 activations.
            groups = x.reshape(-1, x.shape[-1] // 128, 128)
            xq, xs = aiter.pertoken_quant(groups, quant_dtype=q_dtype)
            return xq.view_as(x), xs.view(*x.shape[:-1], -1)
        return x, torch.ones(1, dtype=torch.float32)

    def quantize_blocks(w):
        # One scale per 128x128 weight block, [E, N/128 * K/128] row-major.
        e, n, k = w.shape
        blocks = w.view(e, n // 128, 128, k // 128, 128).permute(0, 1, 3, 2, 4)
        w_q, scale = aiter.pertoken_quant(
            blocks.reshape(e, n // 128, k // 128, 128 * 128), quant_dtype=q_dtype
        )
        w_q = w_q.view(e, n // 128, k // 128, 128, 128).permute(0, 1, 3, 2, 4)
        return w_q.reshape(e, n, k).contiguous(), scale.view(e, -1).contiguous()

    hidden = torch.randn((token, model_dim), dtype=dtypes.bf16)
    if routing == "zero_blocks":
        # Activation blocks with a zero scale: whole rows, a first block, a last
        # block and one in between.
        hidden[1::7] = 0
        hidden[2::7, :128] = 0
        hidden[3::7, -128:] = 0
        hidden[4::7, 256:384] = 0
        routing = "random"
    w1 = torch.randn((experts, 2 * inter_dim, model_dim), dtype=dtypes.bf16)
    w2 = torch.randn((experts, model_dim, inter_dim), dtype=dtypes.bf16)
    topk_weights, topk_ids = route(hidden, experts, topk, routing)
    request_weights, request_ids = topk_weights, topk_ids
    if routing == "oor_ids":
        # The last route of every token names an expert past the last one and
        # keeps its weight: it must run nothing, as moe_sorting drops it. The
        # reference sees a pad route (-1, weight 0) in its place.
        request_ids = topk_ids.clone()
        request_ids[:, -1] = experts
        topk_weights, topk_ids = topk_weights.clone(), topk_ids.clone()
        topk_weights[:, -1] = 0
        topk_ids[:, -1] = -1
    if routing == "ids_i64":
        # Expert ids as torch.topk returns them.
        request_ids = topk_ids.to(torch.int64)
    if routing == "w_bf16":
        # Routing weights in the activation dtype; the reference sees the
        # values the caller passed.
        request_weights = topk_weights.to(torch.bfloat16)
        topk_weights = request_weights.float()
    if q_type == QuantType.per_Tensor:
        w1_q, w1_scale = aiter.pertoken_quant(w1.view(experts, -1), quant_dtype=q_dtype)
        w2_q, w2_scale = aiter.pertoken_quant(w2.view(experts, -1), quant_dtype=q_dtype)
        w1_q, w2_q = w1_q.view(w1.shape), w2_q.view(w2.shape)
    elif q_type == QuantType.per_1x128:
        w1_q, w1_scale = quantize_blocks(w1)
        w2_q, w2_scale = quantize_blocks(w2)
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
        topk_weight=request_weights,
        topk_ids=request_ids,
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
    with patch(
        "aiter.ops.flydsl.fused_moe_gfx942._gateup_output", stale_gateup_output
    ), patch(
        "aiter.ops.flydsl.fused_moe_gfx942._fused_gateup_output",
        stale_fused_gateup_output,
    ):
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
            if rows < token:
                # An output buffer the call does not clear reuses these bytes.
                stale = torch.full_like(request.hidden_states, 7.0)
                del stale
            full_output = impl(request)
    # Batch-1 and prefill (the atomic Down too) write zeros past the count;
    # decode leaves those rows.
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
        if parsed.down_path == "atomic":
            # The atomic Down adds a token's routes in BF16 in whatever order
            # they land (as CK stage 2 does), so a run matches another only to
            # BF16 rounding; padding rows must still add nothing.
            diff = rms_error(impl(alone), output, token_rms(reference))
            assert diff < PATH_DIFF_LIMIT, f"{config}: padding moved the result"
        else:
            assert torch.equal(
                impl(alone), output
            ), f"{config}: padding moved the result"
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
    # Padded rows run with their pad in check_intermediate_pad.
    if "intermediate_pad" in df:
        df = df[pd.to_numeric(df["intermediate_pad"], errors="coerce").fillna(0) == 0]
    quants = {
        "No": "no",
        "per_Tensor": "per_tensor",
        "per_Token": "ptpc",
        "per_1x128": "per_1x128",
    }
    rows = set()
    for _, row in df.iterrows():
        shape = (
            int(row["model_dim"]),
            int(row["inter_dim"]),
            int(row["expert"]),
            int(row["topk"]),
            quants[str(row["q_type"]).split(".")[-1]],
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
    # 128x128 weight block scales on the batch-1 kernels: two activation groups
    # per Down row, and Gate/Up scale rows that differ between gate and up.
    (1, 512, 256, 8, 4, "per_1x128", "silu", "random", "16_16_16_False:default:0"),
    # Their GELU epilogue, at one token and with direct decoding.
    (1, 512, 256, 8, 4, "per_1x128", "gelu", "random", "16_16_16_False:default:0"),
    (5, 512, 256, 8, 4, "per_1x128", "gelu", "random", "16_16_16_False_True"),
    # Direct decoding at its last token count.
    (8, 512, 256, 8, 4, "per_1x128", "silu", "random", "16_16_16_False_True"),
    # An expert id at or past the expert count runs no route on the
    # block-scaled batch-1 kernels (they read topk_ids without a sort that
    # would drop it), with and without the routing weight in Gate/Up; the
    # sorted 16-row pipeline for comparison.
    *(
        (token, 512, 256, 8, 4, "per_1x128", act, "oor_ids", config, None, doweight)
        for token, act, config, doweight in (
            (1, "silu", "16_16_16_False:default:0", False),
            (1, "gelu", "16_16_16_False:default:0", True),
            (2, "gelu", "16_16_16_False_True:default:0", False),
            (7, "silu", "16_16_16_False_True:default:0", True),
            (8, "gelu", "16_16_16_False_True:default:0", False),
        )
    ),
    (300, 2560, 512, 257, 9, "per_1x128", "silu", "oor_ids", "16_256_256_True"),
    # The tuned width on routes that share experts: direct decoding, and the
    # 16-row pipeline at the few tokens its tuned rows start from.
    (8, 7168, 256, 256, 8, "per_1x128", "gelu", "hot", "16_16_16_False_True"),
    (4, 7168, 256, 256, 8, "per_1x128", "silu", "hot", "16_256_256_True"),
    (16, 7168, 256, 256, 8, "per_1x128", "gelu", "random", "16_256_256_True"),
    # int64 expert ids and BF16 routing weights (the sort of the CK pair takes
    # int32 and FP32 only) on the batch-1 and direct kernels and on the 16-row
    # pipeline.
    *(
        (token, 7168, 256, 256, 8, "per_1x128", "silu", routing, config)
        for token, config in (
            (1, "16_16_16_False:default:0"),
            (8, "16_16_16_False_True"),
            (2, "16_256_256_True"),
            (24, "16_256_256_True"),
        )
        for routing in ("ids_i64", "w_bf16")
    ),
    # The clamped SiLU (swiglu_limit) on the block-scaled batch-1 and direct
    # kernels, at the shape of the tuned clamped rows: pad rows, a row count
    # and out-of-range ids skip their routes in the atomic split-K Down, with
    # and without the routing weight in Gate/Up.
    *(
        (token, 2048, 768, 128, 8, "per_1x128", "silu", routing, config, limit, dw)
        for token, routing, config, limit, dw in (
            (1, "random", "16_16_16_False:default:0", 5.0, False),
            (1, "oor_ids", "16_16_16_False:default:0", 7.0, True),
            (2, "pad_rows", "16_16_16_False_True:default:0", 7.0, False),
            (7, "local_tokens", "16_16_16_False_True:default:0", 5.0, False),
            (8, "random", "16_16_16_False_True:default:0", 5.0, False),
        )
    ),
    # ... with the split-K batch-1 Down (sk) and streamed weights (nt): the
    # Gate/Up clears the output the routes are added into (or the output starts
    # zeroed with the routing weight in Gate/Up).
    *(
        (token, model_dim, 768, 128, topk, "per_1x128", "silu", routing, cfg, limit, dw)
        for token, model_dim, topk, routing, cfg, limit, dw in (
            (1, 2048, 8, "random", "16_16_16_False:default:0:sk", 5.0, False),
            (1, 2048, 8, "oor_ids", "16_16_16_False:default:0:nt-sk", 7.0, True),
            (1, 2048, 8, "random", "16_16_16_False:default:0:nt", 5.0, False),
            (1, 6144, 4, "random", "16_16_16_False:default:0:nt-sk", None, False),
            (2, 2048, 8, "pad_rows", "16_16_16_False_True:default:0:nt-sk", 7.0, False),
            (7, 2048, 8, "local_tokens", "16_16_16_False_True:default:0:sk", 5.0, True),
            (8, 2048, 8, "random", "16_16_16_False_True:default:0:nt-sk", None, False),
        )
    ),
    # The atomic Down with streamed weights (nt) and a set Down split (s<n>):
    # the unrolled 16-row Down (inter 768), the K-outer one fetching two K
    # blocks ahead (inter 1024) and the wider tiles, with the clamp, pad
    # rows, out-of-range ids and a row count.
    *(
        (
            token,
            model_dim,
            inter,
            experts,
            topk,
            "per_1x128",
            "silu",
            routing,
            cfg,
            limit,
            dw,
        )
        for token, model_dim, inter, experts, topk, routing, cfg, limit, dw in (
            (
                32,
                2048,
                768,
                128,
                8,
                "random",
                "16_256_256_True:atomic:0:nt-s8",
                5.0,
                False,
            ),
            (
                32,
                2048,
                768,
                128,
                8,
                "local_tokens",
                "16_256_256_True:atomic:0:nt-s4",
                7.0,
                True,
            ),
            (
                64,
                6144,
                768,
                128,
                4,
                "pad_rows",
                "16_256_256_True:atomic:0:nt",
                None,
                False,
            ),
            (
                300,
                2560,
                1024,
                257,
                9,
                "padding",
                "16_256_256_True:atomic:0:nt",
                5.0,
                False,
            ),
            (
                32,
                2560,
                1024,
                257,
                9,
                "oor_ids",
                "16_256_256_True:atomic:0:nt-s4",
                None,
                False,
            ),
            (
                40,
                2560,
                1024,
                257,
                9,
                "local_tokens",
                "16_256_256_True:atomic:0:nt-s2",
                7.0,
                False,
            ),
            (
                1024,
                2048,
                768,
                128,
                8,
                "padding",
                "64_256_128_True:atomic:0:nt",
                5.0,
                False,
            ),
            (
                1024,
                2048,
                768,
                128,
                8,
                "zero_blocks",
                "32_256_128_True:atomic:0:nt",
                None,
                False,
            ),
            (
                300,
                2560,
                1024,
                257,
                9,
                "local_tokens",
                "64_128_128_True:atomic:0:nt",
                7.0,
                True,
            ),
            (
                300,
                2560,
                1024,
                257,
                9,
                "oor_ids",
                "32_128_128_True:atomic:0:nt",
                None,
                False,
            ),
            # al: the atomics after the next tile's loads on the wider tiles.
            (
                300,
                2560,
                1024,
                257,
                9,
                "local_tokens",
                "64_128_128_True:atomic:0:al",
                7.0,
                False,
            ),
            (
                1024,
                2048,
                768,
                128,
                8,
                "padding",
                "64_256_128_True:atomic:0:nt-al",
                5.0,
                False,
            ),
            (
                300,
                2560,
                1024,
                257,
                9,
                "oor_ids",
                "32_256_128_True:atomic:0:al",
                None,
                True,
            ),
            (
                1024,
                2048,
                768,
                128,
                8,
                "zero_blocks",
                "32_128_128_True:atomic:0:nt-al",
                None,
                False,
            ),
        )
    ),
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
    # The 16-row prefill tile on both FP8 scale modes, sparse and full tiles.
    *(
        (token, 2560, 512, 257, 9, quant, "silu", routing, "16_256_256_True:default:0")
        for token, quant, routing in (
            (40, "ptpc", "random"),
            (600, "ptpc", "padding"),
            (600, "per_tensor", "pad_rows"),
            (2048, "ptpc", "local_tokens"),
        )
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
    # per_1x128 block scales on the default prefill path: both Gate/Up tiles,
    # padding routes, zero-scale activation blocks, a row count, and a K block
    # count (18) that the Gate/Up scale tables pad.
    *(
        (2048, 2560, 384, 257, 9, "per_1x128", "silu", routing, config)
        for routing, config in (
            ("random", "64_256_128_True:default:0"),
            ("random", "64_128_128_True:default:0"),
            ("padding", "64_256_128_True:default:0"),
            ("zero_blocks", "64_256_128_True:default:0"),
            ("local_tokens", "64_256_128_True:default:0"),
        )
    ),
    (1024, 2304, 256, 64, 4, "per_1x128", "silu", "random", "64_256_128_True"),
    # per_1x128 variants: GELU and the routing weight applied in Gate/Up
    # (doweight_stage1), with padding routes and a row count.
    *(
        (2048, 2560, 384, 257, 9, "per_1x128", act, routing, cfg, None, doweight)
        for cfg in ("64_256_128_True:default:0",)
        for act, routing, doweight in (
            ("gelu", "random", False),
            ("gelu", "padding", True),
            ("silu", "random", True),
            ("silu", "local_tokens", True),
            ("gelu", "zero_blocks", True),
        )
    ),
    # per_1x128 on the 16-row prefill tile, whose pipeline stage spans two
    # scale blocks of K (20 blocks here, padded in the scale tables).
    *(
        (300, 2560, 512, 257, 9, "per_1x128", "silu", routing, "16_256_256_True")
        for routing in ("random", "padding", "zero_blocks", "local_tokens")
    ),
    # ... with GELU and the routing weight applied in Gate/Up; the Down runs
    # its output columns in 4 workgroups per block here.
    *(
        (300, 2560, 512, 257, 9, "per_1x128", act, routing, cfg, None, doweight)
        for cfg in ("16_256_256_True:default:0",)
        for act, routing, doweight in (
            ("gelu", "random", False),
            ("gelu", "padding", True),
            ("silu", "local_tokens", True),
            ("gelu", "zero_blocks", True),
        )
    ),
    # ... and at the 9 to 32 tokens of the smallest tuned rows it serves,
    # where most expert blocks hold one or two rows.
    *(
        (token, 2560, 512, 257, 9, "per_1x128", act, "random", cfg, None, doweight)
        for cfg in ("16_256_256_True:default:0",)
        for token, act, doweight in (
            (9, "silu", False),
            (17, "gelu", True),
            (32, "silu", True),
        )
    ),
    # ... and the clamped SiLU (swiglu_limit) on both block-scaled prefill
    # pipelines, the second with the routing weight applied in Gate/Up.
    (300, 2560, 512, 257, 9, "per_1x128", "silu", "random", "16_256_256_True", 3.0),
    (
        300,
        2560,
        512,
        257,
        9,
        "per_1x128",
        "silu",
        "padding",
        "16_256_256_True:default:0",
        3.0,
        True,
    ),
    (
        2048,
        2560,
        384,
        257,
        9,
        "per_1x128",
        "silu",
        "local_tokens",
        "64_256_128_True:default:0",
        3.0,
    ),
    # SwiGLU on both block-scaled prefill pipelines (no CK block-scale instance
    # runs it; the batch-1 kernels leave it to the default heuristics).
    (300, 2560, 512, 257, 9, "per_1x128", "swiglu", "padding", "16_256_256_True"),
    (
        2048,
        2560,
        384,
        257,
        9,
        "per_1x128",
        "swiglu",
        "random",
        "32_256_128_True:default:0",
    ),
    # The 16-row block-scale Down with K as its outer loop (inter_dim > 512, a
    # multiple of 512; the host splits the columns into 128-wide parts):
    # padding routes, zero-scale blocks, a row count, GELU with the routing
    # weight in Gate/Up, at a small model_dim and at the shipped shape.
    *(
        (300, 2560, 1024, 257, 9, "per_1x128", act, routing, cfg, None, doweight)
        for cfg in ("16_256_256_True:default:0",)
        for act, routing, doweight in (
            ("silu", "random", False),
            ("silu", "padding", False),
            ("silu", "zero_blocks", False),
            ("silu", "local_tokens", False),
            ("gelu", "padding", True),
            ("gelu", "zero_blocks", True),
        )
    ),
    *(
        (token, 7168, 2048, 33, 10, "per_1x128", act, routing, cfg, limit, doweight)
        for cfg in ("16_256_256_True:default:0",)
        for token, act, routing, limit, doweight in (
            (300, "silu", "padding", None, False),
            (300, "gelu", "zero_blocks", None, True),
            (300, "silu", "local_tokens", None, False),
            (40, "silu", "local_tokens", 3.0, False),
        )
    ),
    # Streamed weights (nt): non-temporal weight loads, the first Gate/Up
    # weight tile issued early, and the K-outer Down fetching two K blocks
    # ahead (20 column parts at model_dim 2560, 56 at 7168); s4 and s8 run
    # the unrolled Down.
    *(
        (token, 2560, 1024, 257, 9, "per_1x128", act, routing, cfg, limit, doweight)
        for token, act, routing, cfg, limit, doweight in (
            (300, "silu", "padding", "16_256_256_True:default:0:nt", None, False),
            (300, "silu", "zero_blocks", "16_256_256_True:default:0:nt", None, False),
            (300, "gelu", "local_tokens", "16_256_256_True:default:0:nt", None, True),
            (32, "silu", "random", "16_256_256_True:default:0:nt", 3.0, False),
            (300, "silu", "padding", "16_256_256_True:default:0:nt-s4", None, False),
            (9, "silu", "random", "16_256_256_True:default:0:nt-s4", 3.0, False),
        )
    ),
    *(
        (token, 7168, 2048, 33, 10, "per_1x128", "silu", routing, cfg)
        for token, routing, cfg in (
            (300, "padding", "16_256_256_True:default:0:nt"),
            (40, "local_tokens", "16_256_256_True:default:0:nt-s8"),
        )
    ),
    *(
        (2048, 2560, 384, 257, 9, "per_1x128", "silu", routing, cfg, limit)
        for routing, cfg, limit in (
            ("padding", "64_256_128_True:default:0:nt", None),
            ("local_tokens", "64_128_128_True:default:0:nt", 3.0),
        )
    ),
    # ... its unrolled form with two column parts: a long K that is not a
    # multiple of 512 on per_1x128, and any long K on the other FP8 scale modes.
    *(
        (300, 2560, inter, 257, 9, quant, act, routing, cfg, None, doweight)
        for cfg in ("16_256_256_True:default:0",)
        for inter, quant, act, routing, doweight in (
            (768, "per_1x128", "silu", "padding", False),
            (1536, "per_1x128", "gelu", "zero_blocks", True),
            (1024, "ptpc", "silu", "padding", False),
            (1024, "ptpc", "silu", "local_tokens", False),
            (1024, "per_tensor", "silu", "pad_rows", False),
        )
    ),
    # per_1x128 on the 32-row prefill tile (Gate/Up fills its scale table in 8
    # parts), which most of the shipped block-scale prefill rows use.
    *(
        (2048, 2560, 384, 257, 9, "per_1x128", act, routing, cfg, limit, doweight)
        for cfg in ("32_256_128_True:default:0",)
        for act, routing, limit, doweight in (
            ("silu", "random", None, False),
            ("silu", "padding", None, False),
            ("silu", "zero_blocks", None, False),
            ("silu", "local_tokens", None, False),
            ("gelu", "padding", None, True),
            ("silu", "local_tokens", 3.0, False),
        )
    ),
    (
        2048,
        7168,
        512,
        257,
        8,
        "per_1x128",
        "gelu",
        "zero_blocks",
        "32_256_128_True:default:0",
        None,
        True,
    ),
    # The atomic-output Down (per_1x128): every block-scale tile adds its
    # routes into the output the sort zeroed, with padding routes, -1 pad rows,
    # out-of-range ids, zero-scale blocks and a row count (whose tail rows
    # must stay zero), GELU and the routing weight in Gate/Up, the clamp, the
    # K-outer 16-row Down and the 7168-wide rows.
    *(
        (token, 2560, inter, 257, 9, "per_1x128", act, routing, cfg, limit, dw)
        for token, inter, cfg in (
            (300, 512, "16_256_256_True:atomic:0"),
            (300, 1024, "16_256_256_True:atomic:0"),
            (2048, 384, "32_256_128_True:atomic:0"),
            (2048, 384, "64_256_128_True:atomic:0"),
            (2048, 384, "64_128_128_True:atomic:0"),
        )
        for act, routing, limit, dw in (
            ("silu", "random", None, False),
            ("silu", "padding", None, False),
            ("silu", "pad_rows", None, False),
            ("silu", "oor_ids", None, False),
            ("silu", "zero_blocks", None, False),
            ("silu", "local_tokens", None, False),
            ("gelu", "local_tokens", None, True),
            ("silu", "padding", 3.0, True),
        )
    ),
    (
        2048,
        2560,
        384,
        257,
        9,
        "per_1x128",
        "silu",
        "random",
        "32_128_128_True:atomic:0",
    ),
    (
        300,
        7168,
        2048,
        33,
        10,
        "per_1x128",
        "silu",
        "local_tokens",
        "16_256_256_True:atomic:0",
    ),
    (
        2048,
        7168,
        512,
        257,
        8,
        "per_1x128",
        "gelu",
        "zero_blocks",
        "32_256_128_True:atomic:0",
        None,
        True,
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


def test_batch1_gateup_tile():
    """The batch-1 Gate/Up takes 64 output channels a workgroup where 32 would
    launch three or more workgroups per CU, and 32 elsewhere. The tile only
    partitions the channels: the Gate/Up output is the same bits either way."""
    rule = fused_moe_gfx942._batch1_gateup_block_n

    def tile(batch, inter_dim, topk, cu_count):
        problem = _Problem(
            batch, 385, 2 * inter_dim, 5120, 5120, inter_dim, topk, "ptpc"
        )
        with patch(
            "aiter.ops.flydsl.fused_moe_gfx942.get_cu_num", return_value=cu_count
        ):
            return rule(problem)

    # DeepSeek-V4.1-Flash TP4 decode: 36 tiles of 32 channels x 7 routes.
    assert tile(1, 576, 7, 80) == 64
    assert tile(1, 576, 7, 304) == 32
    # Its draft (top-3) widens from four tokens on.
    assert tile(1, 576, 3, 80) == 32
    assert tile(4, 576, 3, 80) == 64
    # A Gate/Up width that 64 does not divide keeps 32.
    assert tile(8, 48, 8, 1) == 32

    request, _, _ = make_case(1, 2048, 512, 33, 8, "ptpc", "silu", "random", False)
    impl = resolve_fused_moe_impl(
        make_fused_moe_impl_kernel_name(IMPL, "16_16_16_False:default:0")
    )
    gateup = {}
    for block_n in (32, 64):
        seen = []
        with patch(
            "aiter.ops.flydsl.fused_moe_gfx942._batch1_gateup_block_n",
            return_value=block_n,
        ), patch(
            "aiter.ops.flydsl.fused_moe_gfx942._gateup_output",
            side_effect=lambda *args, seen=seen: seen.append(_gateup_output(*args))
            or seen[-1],
        ):
            impl(request)
        torch.cuda.synchronize()
        assert len(seen) == 1, block_n
        gateup[block_n] = seen[0]
    assert torch.equal(gateup[32], gateup[64])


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


def test_zero_tokens():
    """A call with no tokens (an idle data-parallel rank's dummy step) on a
    shape whose 1-token row is a FlyDSL row returns an empty output: the lookup
    rounds 0 up to that row, whose kernels need at least one token."""
    # The GLM-5.3 per_1x128 rows (a batch-1 row at 1 token) on 304 CUs.
    request, _, _ = make_case(
        1, 6144, 256, 257, 9, "per_1x128", "silu", "random", False
    )
    names = inspect.signature(inspect.unwrap(fused_moe)).parameters
    kwargs = {
        f.name: getattr(request, f.name)
        for f in dataclasses.fields(request)
        if f.name in names and getattr(request, f.name) is not None
    }
    for name in ("hidden_states", "topk_weight", "topk_ids"):
        kwargs[name] = kwargs[name][:0]
    assert isinstance(
        block_scale_dispatch(
            1, (6144, 256, 257, 9), ActivationType.Silu, False, cu_num=304
        ),
        str,
    )
    import aiter.fused_moe as fused_moe_module

    resolved = []
    real_resolve = fused_moe_module.resolve_fused_moe_impl

    def resolve(name):
        resolved.append(name)
        return real_resolve(name)

    # The shipped tables only, as block_scale_dispatch reads them.
    env = {k: v for k, v in os.environ.items() if k != "AITER_CONFIG_FMOE"}
    with patch.dict(os.environ, env, clear=True), patch(
        "aiter.fused_moe.cfg_2stages", None
    ), patch.dict("aiter.fused_moe.cfg_2stages_by_limit_tag", {}, clear=True), patch(
        "aiter.fused_moe.get_cu_num", return_value=304
    ), patch(
        "aiter.fused_moe.resolve_fused_moe_impl", resolve
    ):
        AITER_CONFIGS.get_config_file.cache_clear()
        get_2stage_cfgs.cache_clear()
        try:
            out = fused_moe(**kwargs)
        finally:
            AITER_CONFIGS.get_config_file.cache_clear()
            get_2stage_cfgs.cache_clear()
    assert out.shape == (0, 6144), out.shape
    assert any(IMPL in name for name in resolved), resolved


def test_no_limit_values_share_a_kernel():
    """SiLU swiglu_limit 0 (vLLM's "no limit"), inf and None run the same
    kernels: only a finite positive bound clamps, and AOT prebuilds the
    unclamped ones. SwiGLU keeps inf (its only way to turn the clamp off)."""
    config = "16_256_256_True:atomic:0:nt"
    request, reference, _ = make_case(
        64, 6144, 256, 257, 9, "per_1x128", "silu", "random", True
    )
    impl = resolve_fused_moe_impl(make_fused_moe_impl_kernel_name(IMPL, config))
    impl(request)
    compiled = fused_moe_gfx942._get_compiled_kernel.cache_info().currsize
    for limit in (0.0, float("inf")):
        output = impl(dataclasses.replace(request, swiglu_limit=limit))
        check_output(reference, output, f"{config} swiglu_limit={limit}")
    assert fused_moe_gfx942._get_compiled_kernel.cache_info().currsize == compiled
    # SwiGLU clamps at 7 unless the limit is inf: only 0 folds into None.
    key = fused_moe_gfx942._kernel_swiglu_limit
    assert key("swiglu", float("inf")) == float("inf")
    assert key("swiglu", 0.0) is None and key("swiglu", 5.0) == 5.0
    assert key("silu", float("inf")) is None and key("silu", 5.0) == 5.0
    assert key("gelu", 5.0) is None


def test_block_scale_shape_limits():
    """The block-scaled batch-1 Down runs one wave per route (at most 16), and
    the 16-row pipeline needs inter_dim divisible by 256: config_runs says no
    instead of a launch failure or a plan error at call time."""
    from aiter.ops.flydsl.fused_moe_gfx942 import BLOCK_SCALE_SORTED_CONFIG, config_runs

    per_1x128 = QuantType.per_1x128
    batch1 = "16_16_16_False:default:0"
    assert config_runs(batch1, 1, 4096, 128, 64, 16, per_1x128)
    assert not config_runs(batch1, 1, 4096, 128, 64, 17, per_1x128)
    assert config_runs(BLOCK_SCALE_SORTED_CONFIG, 1024, 7168, 256, 256, 8, per_1x128)
    assert not config_runs(
        BLOCK_SCALE_SORTED_CONFIG, 1024, 7168, 384, 256, 8, per_1x128
    )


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
    test_block_scale_dispatch()
    test_replaced_row_dispatch_304()
    test_limit_table_dispatch()
    test_block_scale_block_size_m()
    test_block_scale_row_count()
    test_block_scale_tiny_groups()
    test_quant_per_tensor()
    test_doweight_first_use_in_graph_capture()
    test_batch1_gateup_tile()
    test_zero_tokens()
    test_no_limit_values_share_a_kernel()
    test_block_scale_shape_limits()
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_intermediate_pad_dispatch(tmp_dir)
    test_intermediate_pad_param_space()
    test_shipped_intermediate_pad_rows()
    # Qwen3.8-Flash-Next TP4: 160 intermediate columns stored as 192, on the
    # batch-1, direct-decoding and both split-K decode tiles, which skip the
    # tail; the prefill tile computes its zero tail.
    for token, config in (
        (1, "16_16_16_False"),
        (4, "16_16_16_False_True"),
        (32, "16_16_16_False"),
        (200, "16_128_64_False"),
    ):
        check_intermediate_pad(token, config)
    check_intermediate_pad(1024, "64_128_128_True", tail=0.0)
    # 128 valid of 160 stored: Down's K is not a multiple of 64.
    for token, config in ((4, "16_16_16_False_True"), (200, "16_128_64_False")):
        check_intermediate_pad(token, config, inter_valid=128, inter_dim=160)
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
        ]
        # A token's columns split over workgroups, as the block-scale rows
        # launch it.
        + [
            test_sorted_sum(token, model_dim, topk, 0, parts)
            for token, (model_dim, topk, parts) in itertools.product(
                (5, 65, 512, 1024), ((7168, 8, 14), (7168, 10, 7), (4096, 8, 8))
            )
        ]
        # With a row count (num_local_tokens): zero rows from the count on.
        + [
            test_sorted_sum(token, model_dim, topk, 0, parts, count)
            for token, count in ((65, 1), (1024, 100), (1024, 1024), (2048, 0))
            for model_dim, topk, parts in ((7168, 8, 1), (7168, 8, 14), (4096, 8, 8))
        ],
    )
    rows = shipped_rows()
    for case in cross_config_cases(rows) + EDGE_CASES:
        check_moe(*case)
    # The cu_num=304 rows (tagged, so not in shipped_rows()) at their own token
    # counts and limits.
    for row, _, limit in shipped_304_rows():
        check_moe(
            int(row["token"]),
            *(int(row[c]) for c in ("model_dim", "inter_dim", "expert", "topk")),
            "per_1x128",
            "silu",
            "random",
            row["kernelName1"].rpartition("__")[2],
            limit,
        )
    # The atomic Down's 64-bit output offsets (an output of 2^31 elements or
    # more), forced on small rows: the 16-row Down unrolled and K-outer, and
    # the wider tiles, with pad rows, out-of-range ids and a row count.
    with patch("aiter.ops.flydsl.fused_moe_gfx942._WIDE_OUTPUT_ELEMENTS", 0):
        for token, model_dim, inter, experts, topk, routing, config, limit in (
            (64, 6144, 768, 128, 4, "pad_rows", "16_256_256_True:atomic:0:nt-s2", None),
            (
                40,
                2560,
                1024,
                257,
                9,
                "local_tokens",
                "16_256_256_True:atomic:0:nt-s2",
                7.0,
            ),
            (1024, 2048, 768, 128, 8, "padding", "64_256_128_True:atomic:0", 5.0),
            (300, 2560, 1024, 257, 9, "oor_ids", "32_128_128_True:atomic:0:nt", None),
            (300, 2560, 1024, 257, 9, "local_tokens", "64_128_128_True:atomic:0", 7.0),
            (1024, 2048, 768, 128, 8, "pad_rows", "64_128_128_True:atomic:0:al", 5.0),
        ):
            check_moe(
                token,
                model_dim,
                inter,
                experts,
                topk,
                "per_1x128",
                "silu",
                routing,
                config,
                limit,
            )
    # doweight_stage1 on the block-scaled batch-1 kernels: Gate/Up applies the
    # routing weight before the activation and Down adds the routes unweighted.
    for token, activation, config in (
        (1, "silu", "16_16_16_False:default:0"),
        (5, "gelu", "16_16_16_False_True:default:0"),
        (8, "silu", "16_16_16_False_True:default:0"),
    ):
        check_moe(
            token,
            512,
            256,
            8,
            4,
            "per_1x128",
            activation,
            "random",
            config,
            doweight_stage1=True,
        )
    timed = [row for row in rows if not args.batch or row[0] in args.batch]
    summarize("Whole MoE", [test_moe(*row) for row in timed])


if __name__ == "__main__":
    main()
