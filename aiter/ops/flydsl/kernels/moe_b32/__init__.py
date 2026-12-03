# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""FP8 MoE with 32x32-block weight scales (gfx950).

The weight format is an fp8 (E4M3) checkpoint whose 128x128 weight-scale blocks
were refined to 32x32 by ``refine_fp8_moe_block_shape`` because a TP shard does
not hold whole checkpoint blocks (Qwen3.8-Flash-Next FP8 at TP4: 160
intermediate rows a rank), with the weights kept row-major ``[E, N, K]``. vLLM
serves that layer with its Triton ``fused_moe``; the FlyDSL two-stage
``moe_2stage_a16wmix`` pipeline reads it natively through
``compile_moe_fp8_b32``.

Vendored from FlyDSL PR #1532 (head ``6205b9df``, ``kernels/moe/moe_2stage_a16wmix``
at ``6205b9df9c7ba86d09679032531658b4dcc6b8cb``); that commit is not in
ROCm/FlyDSL yet. The copy keeps the Apache-2.0 headers: the four vendored files
were 2,955 lines as vendored (``fp8_b32.py`` 331, ``gemm1.py`` 804, ``gemm2.py``
689 and ``utils.py`` 1,131), plus this ``__init__.py``. The source tree's four
files are 2,723 lines (282/746/656/1,039), so the copy is +232: +226 from the
import rewrite and black formatting at aiter's line width, +6 from one
stream-current guard in the launcher; the kernel math is unchanged (the
model-dim gate is block_m-dependent, line-neutral). Re-sync by diffing.

``decode_fp8_b32.py`` is aiter's own, with no source-tree counterpart: the
decode kernels ``fp8_b32.py`` launches at ``block_m`` 16 and ``inter_dim <=
256`` for small batches (``DECODE_MAX_TOKENS``, ``DECODE_MAX_ROUTES_PER_EXPERT``).
That dispatch (+65 lines) is ``fp8_b32.py``'s only other difference from the
source; keep both when re-syncing.

Only the fp8 32x32-block path is reachable from
``aiter.ops.flydsl.moe_b32.moe_b32_forward``; the other ``w_dtype`` builder
branches stay alongside it because both stages share one builder pipeline (they
compile out through ``const_expr``). gfx950 only (bf16 MFMA after the in-kernel
fp8 upconvert, and bf16 buffer atomics).
"""

from .fp8_b32 import compile_moe_fp8_b32

__all__ = ["compile_moe_fp8_b32"]
