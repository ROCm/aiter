# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Shuffled-V ownership layouts for the Muse fp8_extend kernel.

Adapted from aiter/ops/flydsl/kernels/fmha_gfx950/operand_layouts.py (MIT,
Copyright (C) 2026 Advanced Micro Devices, Inc.) so this kernel does not import
the D128 package. The rank-5 Muse V cache stores each 16-token group as
[head_dim, 16]; the PV MFMA consumes four such groups as the 64-key,
[head_dim, (16, 4)] tile below.
"""

import flydsl.expr as fx


def muse_wide_fp8_mma(shuffled=False):
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(32, 32, 64, fx.Float8E4M3FN))
    permutation = None
    if shuffled:
        # 16-token vectors stay intact; exchange the two outer K modes.
        permutation = fx.make_tile(None, None, fx.make_layout((16, 2, 2), (1, 32, 16)))
    return fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (0, 0, 0)), permutation)


def muse_shuffled_v_copy(lane):
    atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float8E4M3FN)
    return atom, fx.make_tiled_copy_A(atom, muse_wide_fp8_mma(shuffled=True)).get_slice(
        fx.Int32(lane)
    )


def muse_shuffled_v_layout(head_dim):
    # [head_dim, 4 groups x 16 tokens], each 16-token group contiguous in a row.
    return fx.make_layout((head_dim, (16, 4)), (16, (1, head_dim * 16)))


def muse_shuffled_v_tokens():
    mma = muse_wide_fp8_mma(shuffled=True)
    # Drop the head dimension: each dword covers 4 contiguous tokens.
    tokens = fx.make_layout((32, 64), (0, 1))
    return fx.composition(tokens, mma.tv_layout_A_tiled)
