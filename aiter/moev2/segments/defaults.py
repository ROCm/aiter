# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Default kernel parameters used when no tuned row applies, and the problems and
block_m values the tuner tries.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
This module moved here from aiter/fused_moe.py and is shared with the legacy MoE path:
aiter.fused_moe re-exports it and legacy MoE calls run it. Changes must keep legacy
behavior (`python tests/moe_dispatch/snapshot.py --check`) and should loop in the moev2
owners (@qli88). See aiter/moev2/README.md.
"""

import functools
import os

from aiter import QuantType, dtypes
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime, is_mi308x

from .base import Params

BLOCK_SIZE_M = 32
# The block_m values the tuner tries.
TUNE_BLOCK_MS = (16, 32, 64, 128)


def tunable(p) -> bool:
    """The problems the tuner lists candidates for, as legacy `FmoeTuner.tune()`: g1u1
    only, per-1x32 only on gfx950 and for gfx942 a8w4 (fp8 activations into MXFP4
    weights), which only FlyDSL lists (the `_g942` stage 1)."""
    return p.is_g1u1 and (
        p.quant_type != QuantType.per_1x32
        or p.arch == "gfx950"
        or (
            p.arch == "gfx942"
            and p.act_in.dtype == dtypes.fp8
            and p.w1.dtype == dtypes.fp4x2
        )
    )


@functools.lru_cache(maxsize=2048)
def get_block_size_M(token, topk, expert, inter_dim):
    cu_num = get_cu_num()
    tileN = 128
    tgN = (inter_dim + tileN - 1) // tileN
    support_list = [32, 64, 128]

    tmp = []
    for el in support_list:
        max_num_tokens = token * topk + expert * el - topk
        tg_num = tgN * (max_num_tokens + el - 1) // el
        rnd = (tg_num + cu_num - 1) // cu_num
        empty = cu_num - tg_num % cu_num
        tmp.append((rnd, empty, el))
    return min(tmp, key=lambda x: x[:2])[-1]


@functools.lru_cache(maxsize=2048)
def use_nt(token, topk, e):
    use_nt = int(os.environ.get("AITER_USE_NT", "-1"))
    if use_nt != -1:
        return bool(use_nt)
    return (token * topk // e) < 64


def default_block_m(quant_type, token, topk, expert, inter_dim, model_dim):
    """The 2-stage `block_m` of the legacy default branch."""
    if quant_type == QuantType.per_1x128:
        # block_m=16 CK stage1 uses KPerBlock=256 (K=model_dim)
        return 64 if token > 32 else 16 if model_dim % 256 == 0 else 32
    if (
        quant_type == QuantType.No
        and expert >= 128
        and inter_dim <= 1024
        and is_mi308x()
    ):
        # MI308X: 128-row tiles are mostly padding; 64 pays off from ~40 rows/expert
        return 32 if token * topk < 40 * expert else 64
    return get_block_size_M(token, topk, expert, inter_dim)


def default_ksplit(quant_type, token, topk, expert, inter_dim, model_dim):
    """The 2-stage split-K of the legacy default branch."""
    if quant_type in (QuantType.per_1x128, QuantType.per_1x32):
        return get_ksplit(token, topk, expert, inter_dim, model_dim, quant_type)
    return 0


def default_nt(p) -> bool:
    s = p.shape
    return use_nt(s.m, s.topk, s.experts)


def default_stage1_params(p):
    """The legacy default 2-stage branch (CK, ASM stage 1): the launcher's heuristic
    kernel (an empty name), `default_block_m`, `default_ksplit` and `use_nt`."""
    s = p.shape
    dims = (p.quant_type, s.m, s.topk, s.experts, s.inter_dim, s.model_dim)
    return Params(
        kernel="",
        block_m=default_block_m(*dims),
        ksplit=default_ksplit(*dims),
        nt=default_nt(p),
    )


@functools.lru_cache(maxsize=2048)
def get_ksplit(token, topk, expert, inter_dim, model_dim, quant_type=None):
    aiter_ksplit = int(os.environ.get("AITER_KSPLIT", "0"))
    if aiter_ksplit != 0:
        return aiter_ksplit
    # only for moe_blk gemm1 a8w8 decode scenario
    if token * topk > expert:
        return 0
    cu_num = get_cu_num()
    tileN = 128

    tgM = token * topk  # decode tile num
    tgN = (inter_dim + tileN - 1) // tileN

    tg_num = tgN * tgM
    # if all cu already active
    if tg_num >= cu_num:
        return 0
    tilek = 256
    split_max = (cu_num + tg_num - 1) // tg_num
    # at least split = 2
    for i in reversed(range(2, split_max + 1)):
        if (model_dim % i == 0) and ((model_dim // i) % tilek == 0):
            # gfx942 (304 CU) per_1x128, model_dim <= 4096: from two padded tokens,
            # a split of 2-4 is slower than the fused non-split kernel (workspace
            # memset and a separate silu_and_mul). Larger splits, which shapes with
            # few N tiles get (small inter_dim, e.g. TP8 shards), are kept: split 8
            # still won there. At model_dim 7168 split 4 still won, so larger
            # model_dim keeps the heuristic. Measured on 304 CUs only, so other CU
            # counts keep it too.
            if (
                i <= 4
                and model_dim <= 4096
                and quant_type == QuantType.per_1x128
                and token >= 2
                and cu_num == 304
                and get_gfx_runtime() == "gfx942"
            ):
                return 0
            return i
    return 0
