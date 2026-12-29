# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL kernels for Qwen sparse attention (QSA).

  ``sparse_decode_attn.py``    one CTA per (row, kv head, KV split), reading the
                               selected KV straight from the token pool
  ``sparse_decode_reduce.py``  merges the KV-split partials
  ``sparse_prefill_*.py``      gfx942/gfx950 D256 sparse prefill/extend attention over
                               BF16 K/V, or FP8 (E4M3FNUZ) K/V on gfx942; on gfx950
                               E4M3FN K/V first become a BF16 copy

The public entry points are ``aiter.ops.flydsl.qsa_sparse_decode`` (gfx950) and
``aiter.ops.flydsl.qsa_sparse_prefill`` (gfx942, gfx950).
"""
