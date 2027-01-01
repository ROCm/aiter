# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""GPU differential of one migration path against the legacy MoE code.

Each case runs on the same inputs with AITER_MOEV2=off and AITER_MOEV2=<path>: the path
must run the call (not decline it), launch the same kernels on equal inputs (exact, but
floating-point tensors within 1 ulp or legacy's own spread), give the same output up to
the GEMM2 atomics, and log the same dispatch lines on a first call (see
`differential.run_differential`). Besides plain calls, the cases cover inputs `claims`
accepts (`_VARIANTS`: all of them for a8w8_pt, `_GENERIC_VARIANTS` for the fp8 per-token,
blockscale and `per_1x32` paths, `_MX_VARIANTS` for the fp8 and fp4 ones). Where legacy
raises, v2 must raise the same error, either running the call or declining it to
legacy (the outcome is printed); for the variants `_RAISES` lists for a path both must
raise the listed error, and v2 must run the call. These
cases (`RAIS`) are counted at the end. A case with the option "legacy" is a call the
path leaves to legacy: the path must not claim it, for the reason given, and both runs
must log the same lines and raise the same error or none. A case with "declined" is a
call the path claims and declines (`known_declines`); legacy runs it. A case with
"reference" is one legacy is not the oracle for (`intended_differences`): the path must
run it, and its output must be within a quarter of the distance between the torch
reference at the call's clamp and at the clamp legacy's kernels would apply (none for
SiLU, Swiglu's 7.0) of the former. A JIT build that fails is a problem unless its module
is in `_KNOWN_BUILD_FAILS` (legacy modules that never build).

Kernels legacy does not repeat are listed in `differential._unrepeatable_stage1`: the
integer tensors quantized from their output are compared within legacy's own spread
instead of bitwise. A sort that orders the rows inside an expert differently on each run
is compared independently of that order (`differential._sort_view`). A case failing on
legacy noise (`differential.may_be_legacy_noise`: such a stage 1, or two legacy runs
too far apart) runs up to `_RERUNS` more times: some of those kernels also write a few
garbage values now and then (ASM stage 1, todo 5.128), and v2 runs the same kernels. A
case that passes on a rerun is printed as `FLKY` and listed at the end as a warning
with its first failure; it fails the run only if every run fails. Other failures are
not rerun: a v2 race must not pass on a lucky run. A case where two legacy runs always
differ beyond `differential._NOISE_ULPS` fails ("legacy output not repeatable"): v2
cannot be validated there.

    python tests/moe_dispatch/gpu_differential.py --path a8w8_pt
    python tests/moe_dispatch/gpu_differential.py --path a16w16 --synth-table

`--path comm_fused` runs the TP8 tests/moe_dispatch/comm_fused_differential.py instead;
`--path grouped_gfx1250` the GPU test of tests/test_moev2_grouped_gfx1250.py (gfx1250);
`--path mega_moe_gfx1250` has none yet (multi-GPU gfx1250) and fails;
`--path mega_moe_v2` the EP8 tests/moe_dispatch/mega_moe_v2_differential.py;
`--path mega_moe_tp` the TP4 tests/moe_dispatch/mega_moe_tp_differential.py.

Shipped tables have per-tensor rows for gfx942 only (and bf16 rows for gfx942 and a few
gfx950 shapes). `--synth-table` adds the path's gfx942 CK rows, copied to the running
arch, to the arch's own rows in a temporary table, which legacy reads instead of the
default table (`arch_sim.use_legacy_tables`) and v2 instead of its shipped tables (with
the FHMoE table, `AITER_MOEV2_TUNED_TABLE` mode replace), so the tuned CK branch runs
on a gfx950 too. ASM and FlyDSL rows are not copied: their gfx942 configs give garbage on
gfx950 (legacy and v2 alike). For a8w8_blockscale, whose shipped ASM stage-1 rows are
gfx942 only, the arch's own CK rows are also added with stage 1 swapped for the arch's
ASM kernel of the same tile M (when it ships one), so that branch runs too, but not on
gfx950, where legacy's ASM 1x128 stage 1 does not repeat itself (todo 5.128); for
a8w8_pt, the gfx942 int8 rows whose ASM kernel the arch ships are copied as well; for
a8w8_ptok, 1-stage rows are added for the formats only a tuned row runs on the arch
(`asm.FMOE_1STAGE_TUNED_KEYS`); for the per-1x32 paths but a16w4 and a16wi4, the arch's
own rows with a token-major FlyDSL stage 1 and a token-major FlyDSL, Opus or CK stage 2
are copied with `doweight_stage1` (no shipped row has it). Copied rows the path does not
claim (a format it does not take yet, e.g. per-token Swiglu before step 5.1l) are
dropped, and listed, before the cases are counted.

`--model-key <key>` runs the path's cases of that model's overlay (`_MODEL_CASES`)
instead, with `AITER_CONFIGS.set_model_key` naming it, so that legacy and v2 both read
the overlay's rows.

    python tests/moe_dispatch/gpu_differential.py --path a4w4 --model-key muse_spark_open

A case that does not fit in the free GPU memory is reported as skipped and fails the run
(it was not compared).

The path runs each case twice, the second time from the call cache, under
AITER_MOEV2_CALL_CACHE=check unless the caller sets it.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from unittest import mock

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]

# (token, model_dim, inter_dim, experts, topk, activation, doweight_stage1, out dtype,
# ep) and optionally the weight format ("fp8" when absent, "i8", "i4": int4 in uint32,
# "fp4"/"fp4u": MXFP4, preshuffled or not, "wi4": `torch.int4` in 1x32 groups, or
# "mxfp8": fp8 in 1x32 groups) and a dict of call options: "q_a" (the `quant_dtype_a`:
# "fp4", "fp8", "bf16"), "bias" (fp32 per-expert bias1 and bias2), "swiglu_limit",
# "g1u0" (gate-only w1), "interleave" (gate/up interleaved w1, a16w4, a8w4 and mxfp8;
# for a4w4 the gate mode only), "std_shuffle" (a16w4/a8w4 "fp4" and "mxfp8" weights
# shuffled as a4w4's, untagged), "env" (environment variables set for the legacy and the
# v2 runs), "variant" (one of `_VARIANTS`, an input `claims` accepts beyond the plain
# call), "legacy" (the start of the `why_not` reason the path leaves the call to legacy
# for), "declined" (the path claims and declines it), "reference" (checked against the
# torch reference, not legacy), "scale" (hidden states multiplied by it, so that a
# Swiglu gate reaches its 7.0 clamp), "deterministic" (`deterministic=True`).
_SWIGLU_0 = {"variant": "swiglu_limit_0"}
# The `quant_dtype_a` legacy picks for 8-bit (and int4) weights, named; for any other
# one, the 8-bit and 16-bit paths leave the call to legacy (`known_call_gaps`).
_Q_FP8 = {"q_a": "fp8"}
_OTHER_Q = {"legacy": "quant_dtype_a"}
_REF = {"reference": True}
_REF_CLAMP = {"swiglu_limit": 0.5, "reference": True}
_REF_SWIGLU_7 = {"swiglu_limit": 7.0, "reference": True, "scale": 10.0}
_REF_SWIGLU_INF = {"swiglu_limit": float("inf"), "reference": True, "scale": 10.0}
# Gate-only Relu2 (#9185): CK on gfx950 for fp8 weights; legacy raises for int8 (which
# the path leaves to it) or on another arch.
_RELU2 = {"g1u0": True}
_RELU2_LEGACY = {"g1u0": True, "legacy": "Relu2 off gfx950"}
_SWIGLU_GELUTANH = ("Swiglu", "GeluTanh")
_A8W8_PT_DEFAULT = (
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False) for m in (1, 16, 64, 256, 1024, 4096)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False) for m in (1, 32, 512)),
    *((m, 4096, 512, 64, 4, "Silu", True, "bf16", False) for m in (8, 300)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False) for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True) for m in (16, 512)),
    *((m, 4096, 512, 64, 8, "Silu", False, "bf16", ep, "fp8", {"variant": v})
      for m, ep in ((16, False), (512, True))
      for v in ("num_local_tokens", "num_local_tokens_fp8_input")),
    *((m, 4096, 512, 64, 8, "Silu", False, "bf16", False, "fp8", {"variant": v})
      for v in ("a1_scale", "a1_a2_scales", "fp8_input", "output", "noncontiguous",
                "block_m_32", "block_m_128", "swiglu_limit_0", "swiglu_limit_inf",
                "pads", "situ_params")
      for m in (16, 512)),
    # The activation dtype legacy picks, named; another one, which legacy raises for.
    (64, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", _Q_FP8),
    (64, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8",
     {"q_a": "bf16", **_OTHER_Q}),
    # A limit Gelu ignores, Swiglu at CK's fixed clamp, and a SiLU clamp CK applies
    # (also against the torch reference).
    (32, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "fp8", {"swiglu_limit": 3.0}),
    (64, 7168, 256, 256, 8, "Swiglu", False, "bf16", False, "fp8", {"swiglu_limit": 7.0}),
    (64, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"swiglu_limit": 0.5}),
    (64, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", _REF_CLAMP),
    # Mixtral-8x7B (TP1) as vLLM calls it: swiglu_limit=0.0 on every call.
    *((m, 4096, 14336, 8, 2, "Silu", False, "bf16", False, "fp8", _SWIGLU_0) for m in (4, 256)),
    # vLLM passes swiglu_limit=0.0 with Gelu too; legacy leaves it unnormalized there.
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "fp8", _SWIGLU_0) for m in (32, 512)),
    # A clamped SiLU: CK stage 1 gets the limit at launch, as in legacy.
    (64, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"swiglu_limit": 0.5}),
    # int8 (ASM stage 1 + CK stage 2), and the shape of the gfx942 cu80 int8 row.
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "i8") for m in (1, 64, 1024)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "i8") for m in (32,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False, "i8") for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True, "i8") for m in (512,)),
    *((m, 6144, 4096, 8, 2, "Silu", False, "bf16", False, "i8") for m in (512,)),
    # int4 weights with one scale per expert, fp8 activations (CK 2-stage), as `-q 3`
    # builds them per token.
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "i4") for m in (1, 16, 256)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "i4") for m in (8, 512)),
    *((m, 4096, 512, 64, 4, "Silu", True, "bf16", False, "i4") for m in (8, 300)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False, "i4") for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True, "i4") for m in (16,)),
    *((m, 4096, 384, 128, 8, "Silu", False, "bf16", False, "i4", _Q_FP8) for m in (16,)),
    # Swiglu and GeluTanh: CK stage 1 (ASM for int8), the CK module of the activation.
    *((m, 7168, 256, 256, 8, a, False, "bf16", False) for a in _SWIGLU_GELUTANH for m in (1, 64, 1024)),
    *((m, 2048, 256, 64, 6, "Swiglu", True, "fp16", False) for m in (200,)),
    *((m, 4096, 384, 128, 8, a, False, "bf16", False, "i8") for a in _SWIGLU_GELUTANH for m in (16, 512)),
    *((m, 4096, 384, 128, 8, a, False, "bf16", False, "i4")
      for a in _SWIGLU_GELUTANH for m in (8, 512)),
    # NemotronH-120B-A12B-FP8's shape, fewer experts.
    *((m, 1024, 2688, 64, 22, "Relu2", False, "bf16", False, "fp8", _RELU2) for m in (1, 64, 512)),
    (64, 1024, 2688, 64, 22, "Relu2", False, "bf16", False, "fp8",
     {**_RELU2, "variant": "a1_a2_scales"}),
    (64, 1024, 2688, 64, 22, "Relu2", False, "bf16", False, "i8", _RELU2_LEGACY),
)  # fmt: skip

_A8W8_PT_GFX942_CU80 = (
    # A shipped gfx942-cu80 row selects a gfx942 FlyDSL pipeline (legacy's whole graph).
    (1, 4096, 192, 192, 8, "Silu", False, "bf16", False),
)  # fmt: skip

_A16W16_DEFAULT = (
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False) for m in (1, 16, 64, 256, 1024, 4096)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False) for m in (1, 32, 512)),
    *((m, 4096, 512, 64, 4, "Silu", True, "bf16", False) for m in (8, 300)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False) for m in (5, 200)),
    *((m, 2048, 256, 64, 6, "Gelu", True, "fp16", False) for m in (40,)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True) for m in (16, 512)),
    # Shapes with shipped gfx950 cu256 rows (tuned CK there, default elsewhere).
    *((m, 6144, 512, 192, 8, "Silu", False, "bf16", False) for m in (1, 512, 2048)),
    *((m, 4096, 384, 128, 8, "Silu", False, "bf16", False) for m in (64, 1024)),
    *((m, 7168, 256, 256, 8, a, False, "bf16", False) for a in _SWIGLU_GELUTANH for m in (1, 64, 1024)),
    *((m, 2048, 256, 64, 6, a, False, "fp16", False) for a in _SWIGLU_GELUTANH for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Swiglu", True, "bf16", True) for m in (16,)),
    (16, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"variant": "pads"}),
    (16, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8",
     {"variant": "situ_params"}),
    # The activation dtype legacy picks, named; another one, which legacy ignores.
    (64, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"q_a": "bf16"}),
    (64, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {**_Q_FP8, **_OTHER_Q}),
    (32, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "fp8", {"swiglu_limit": 3.0}),
    # A clamp CK does not apply (SiLU, Swiglu other than 7.0): the untuned FlyDSL kernels
    # at each token tier (also over the gfx950 cu256 CK row of 4096x384), against the
    # torch reference; Swiglu at 7.0 on CK, which legacy reroutes to FlyDSL when the
    # caller passes 7.0. Off the untuned kernels (fp16) a SiLU clamp is declined.
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", _REF_CLAMP)
      for m in (16, 4096, 16384)),
    *((m, 4096, 384, 128, 8, a, False, "bf16", False, "fp8", ref)
      for a, ref in (("Silu", _REF_CLAMP), ("Swiglu", _REF_CLAMP), ("Swiglu", _REF_SWIGLU_7),
                     ("Swiglu", _REF_SWIGLU_INF))
      for m in (64, 2048)),
    (300, 4096, 512, 64, 4, "Swiglu", True, "bf16", False, "fp8", {"swiglu_limit": 7.0}),
    (200, 2048, 256, 64, 6, "Silu", False, "fp16", False, "fp8",
     {"swiglu_limit": 3.0, "declined": True}),
)  # fmt: skip

# Variants that do not depend on the quant format (no static per-tensor scales).
_GENERIC_VARIANTS = ("output", "noncontiguous", "swiglu_limit_0", "swiglu_limit_inf")
# The per-1x32 paths: num_local_tokens (`_NLT`, the rows past it left out), and for fp8
# or fp4 activations, activations already quantized with their scales. The caller
# scales no per-1x32 kernel reads (`_MX_IGNORED`: an a2_scale, the a1_scale of bf16
# activations) are ignored, as legacy ignores them; the a1_scale of fp8 activations
# not in the GEMM1 format, which legacy drops (`_MX_DROPPED`), stays with legacy (todo
# 5.103).
_NLT = {"variant": "num_local_tokens"}
_MX_VARIANTS = ("num_local_tokens", "mx_input")
_MX_IGNORED = {v: {"variant": v} for v in ("a1_scale", "a1_a2_scales")}
_MX_DROPPED = {"variant": "fp8_input", "legacy": "a1_scale with"}

# The shipped gfx950-cu256 rows of this shape name a FlyDSL bf16 stage 1 and stage 2.
_A16W16_GFX950_CU256 = (
    *((m, 2048, 512, 257, 9, "Silu", False, "bf16", False) for m in (1, 8, 64, 512)),
    *((m, 2048, 512, 257, 9, "Silu", False, "bf16", False, "fp8", {"variant": v})
      for v in _GENERIC_VARIANTS for m in (8,)),
    # A clamp runs on the FlyDSL row, whose kernels apply it.
    *((m, 2048, 512, 257, 9, a, False, "bf16", False, "fp8", {"swiglu_limit": 3.0})
      for a in ("Silu", "Swiglu") for m in (8,)),
    # Both raise: a block size other than the selected kernel's tile.
    (1, 2048, 512, 257, 9, "Silu", False, "bf16", False, "fp8", {"variant": "block_m_32"}),
)  # fmt: skip

# gfx1201 runs CK for these paths, as legacy does: the rows tuned there (#4815, Qwen3.6
# 35B-A3B), and the untuned defaults for any other key (every other case of these
# paths there). For a bf16 clamp CK raises at launch (SiLU) or applies Swiglu's 7.0
# whatever the limit.
_A16W16_GFX1201_CU32 = (
    *((m, 2048, i, 256, 8, "Silu", False, "bf16", False)
      for m in (32, 512) for i in (128, 256)),
    (4096, 2048, 128, 256, 8, "Silu", False, "bf16", False),
    *((64, 2048, 128, 256, 8, a, False, "bf16", False, "fp8", {"swiglu_limit": 3.0})
      for a in ("Silu", "Swiglu")),
)  # fmt: skip
_A8W8_BLOCKSCALE_GFX1201_CU32 = (
    *((m, 2048, i, 256, 8, "Silu", False, "bf16", False)
      for m in (1, 16, 256) for i in (128, 256)),
    (4096, 2048, 128, 256, 8, "Silu", False, "bf16", False),
    # The untuned split-K stage 1 (ksplit 2).
    (1, 2048, 384, 256, 8, "Silu", False, "bf16", False),
)  # fmt: skip

# gfx950's default 1-stage ASM region is `token > 16 or inter_dim % 128` (bf16 output,
# Silu or Gelu, Silu only with doweight_stage1); most cases are outside it.
_A8W8_PTOK_DEFAULT = (
    # Default 1-stage ASM `fmoe` (`fmoe_g1u1`, `fmoe_g1u1_tkw1` with doweight_stage1).
    *((m, 4096, 384, 128, 8, "Silu", False, "bf16", False) for m in (64,)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False) for m in (512,)),
    *((m, 4096, 512, 64, 4, "Silu", True, "bf16", False) for m in (300,)),
    *((m, 4096, 320, 64, 4, "Silu", False, "bf16", False) for m in (8,)),
    *((m, 2048, 256, 64, 8, "Silu", False, "bf16", True) for m in (256,)),
    # Shipped gfx950 cu256 1-stage rows (`fmoe_g1u1`, `fmoe_g1u1_tkw1`).
    *((m, 5120, 1536, 40, 8, "Silu", False, "bf16", False) for m in (4, 8)),
    *((m, 5120, 1024, 128, 1, "Silu", True, "bf16", False) for m in (1, 16)),
    # fp16 shapes stay small: larger ones overflow, and where the infinities land
    # differs between two legacy runs (GEMM2 atomics).
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False) for m in (1, 16)),
    *((m, 2048, 256, 128, 8, "Gelu", False, "fp16", False) for m in (32, 512)),
    *((m, 4096, 512, 64, 4, "Gelu", True, "bf16", False) for m in (8, 300)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False) for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True) for m in (16,)),
    *((m, 2048, 256, 64, 8, "Silu", False, "fp16", True) for m in (512,)),
    # Shapes with shipped gfx950 cu256 rows (ASM stage 1 + CK stage 2, and CK).
    *((m, 5120, 1536, 40, 8, "Silu", False, "bf16", False) for m in (1, 2, 256, 1024, 4096)),
    *((m, 5120, 1536, 41, 10, "Silu", False, "bf16", False) for m in (3, 8, 64)),
    *((m, 5120, 384, 161, 9, "Silu", False, "bf16", False) for m in (4, 2048)),
    *((m, 6144, 512, 257, 9, "Silu", False, "bf16", False) for m in (16, 1024)),
    # int8 (ASM stage 1 + CK stage 2; gfx942's 1-stage region is `token > 32`).
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "i8") for m in (1, 16, 32)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "i8") for m in (8, 512)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False, "i8") for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True, "i8") for m in (16,)),
    # int4 weights, fp8 activations (CK 2-stage), as `-q 3`.
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "i4") for m in (1, 16, 256)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "i4") for m in (8, 512)),
    *((m, 4096, 512, 64, 4, "Silu", True, "bf16", False, "i4") for m in (8, 300)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False, "i4") for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True, "i4") for m in (16,)),
    *((16, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"variant": v})
      for v in _GENERIC_VARIANTS + ("situ_params",)),
    (300, 4096, 512, 64, 4, "Gelu", True, "bf16", False, "fp8", _SWIGLU_0),
    # The activation dtype legacy picks, named (fp8 for int4 weights too).
    *((m, 4096, 384, 128, 8, "Silu", False, "bf16", False, w, _Q_FP8)
      for w in ("fp8", "i4") for m in (16, 512)),
    # Padding, on the 2-stage branch and on 1-stage ASM (which reads intermediate_pad).
    *((m, 4096, 384, 128, 8, "Silu", False, "bf16", False, "fp8", {"variant": "pads"})
      for m in (16, 64)),
    (512, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "fp8", {"swiglu_limit": 3.0}),
    # A SiLU clamp: CK stage 1 applies it, also where the default is 1-stage ASM (against
    # the torch reference: legacy keeps that heuristic's block_m). At an inter_dim CK
    # cannot clamp, both raise (v2 declines).
    (8, 4096, 384, 128, 8, "Silu", False, "bf16", False, "fp8", {"swiglu_limit": 0.5}),
    (8, 4096, 384, 128, 8, "Silu", False, "bf16", False, "fp8", _REF_CLAMP),
    (512, 4096, 384, 128, 8, "Silu", False, "bf16", False, "fp8", _REF_CLAMP),
    (8, 4096, 320, 64, 4, "Silu", False, "bf16", False, "fp8", {"swiglu_limit": 0.5}),
    # Swiglu and GeluTanh: no 1-stage kernel, so CK stage 1 (ASM for int8) at every
    # token count; and the shape of the gfx942 cu80 MiniMax-M3 rows.
    *((m, 4096, 384, 128, 8, a, False, "bf16", False) for a in _SWIGLU_GELUTANH for m in (1, 64, 512)),
    *((m, 6144, 384, 128, 4, "Swiglu", False, "bf16", False) for m in (16, 256)),
    *((m, 4096, 512, 64, 4, "Swiglu", True, "bf16", False) for m in (8, 300)),
    *((m, 7168, 256, 64, 8, "GeluTanh", False, "bf16", True) for m in (16,)),
    *((m, 7168, 256, 256, 8, a, False, "bf16", False, "i8") for a in _SWIGLU_GELUTANH for m in (16, 64)),
    *((m, 4096, 384, 128, 8, a, False, "bf16", False, "i4") for a in _SWIGLU_GELUTANH for m in (8, 512)),
)  # fmt: skip

# gfx950's default 1-stage ASM region is `token > 32` (bf16 output, no doweight_stage1,
# `inter_dim % 128 == 0`, a kernel for the shape); token <= 32 runs CK with split-K.
_XBF16 = {"env": {"AITER_XBFLOAT16": "1"}}
# Shipped gfx942 rows name the gfx942 FlyDSL per_1x128 pipelines (unverified on gfx942).
_A8W8_BLOCKSCALE_GFX942_CU80 = (
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False) for m in (1, 64)),
    (16, 4096, 384, 128, 8, "Gelu", True, "bf16", False),
    # EP: legacy runs the CK block-scale pair instead.
    (16, 7168, 256, 256, 8, "Silu", False, "bf16", True),
    # The Silu row, found through the activation-agnostic table: the default plan.
    (16, 7168, 2048, 33, 10, "Gelu", False, "bf16", False),
    # The gfx942 FP8 block-scale pipeline's atomic row, also under EP.
    *((256, 7168, 2048, 33, 10, "Silu", False, "bf16", ep) for ep in (False, True)),
)  # fmt: skip
# These rows keep the CK pair they replaced (`_tag` flydsl_fallback).
_A8W8_BLOCKSCALE_GFX942_CU304 = (
    (8, 6144, 768, 128, 4, "Silu", False, "bf16", False),
    (64, 6144, 768, 128, 4, "Silu", False, "bf16", True),
    # The gfx942 FP8 block-scale pipeline: a single-store row and an atomic one (EP).
    (8192, 6144, 2048, 32, 8, "Silu", False, "bf16", False),
    (1024, 6144, 768, 128, 4, "Silu", False, "bf16", True),
)  # fmt: skip

_A8W8_BLOCKSCALE_DEFAULT = (
    # Default 1-stage ASM `fmoe_fp8_blockscale_g1u1`, also its xbf16 variant.
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False) for m in (512,)),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False) for m in (256,)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True) for m in (512,)),
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", _XBF16) for m in (512,)),
    # Shipped gfx950 cu256 1-stage rows, fp8 and xbf16 (`blockscaleBf16`) kernels.
    *((m, 6144, 256, 257, 9, "Silu", False, "bf16", False) for m in (16,)),
    *((m, 6144, 256, 257, 9, "Silu", False, "bf16", True) for m in (16,)),
    *((m, 4096, 384, 128, 8, "Silu", False, "bf16", False) for m in (64,)),
    *((m, 4096, 1024, 288, 8, "Silu", False, "bf16", False) for m in (2,)),
    *((m, 2048, 128, 513, 11, "Silu", False, "bf16", False) for m in (512,)),
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False) for m in (1, 16, 32)),
    # The shape's shipped gfx950 1-stage Silu rows (4 to 128 tokens) serve Gelu too.
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False) for m in (1, 2)),
    # A shipped Silu row whose Gelu twin gfx950 does not ship: v2 declines it (legacy
    # raises at launch).
    (128, 4096, 1024, 288, 8, "Gelu", False, "bf16", False, "fp8", {"declined": True}),
    *((m, 4096, 512, 64, 4, "Silu", True, "bf16", False) for m in (8, 300)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False) for m in (5, 200)),
    *((m, 7168, 256, 64, 8, "Silu", False, "bf16", True) for m in (16,)),
    *((m, 7168, 256, 64, 8, "Silu", True, "bf16", True) for m in (512,)),
    # Shapes with shipped gfx950 cu256 rows (CK, some with split-K).
    *((m, 4096, 384, 128, 8, "Silu", False, "bf16", False) for m in (1, 256, 4096)),
    *((m, 4096, 384, 128, 8, "Silu", True, "bf16", False) for m in (8, 512)),
    *((m, 7168, 512, 257, 9, "Silu", False, "bf16", False) for m in (1, 128)),
    *((m, 4096, 1536, 16, 8, "Silu", False, "bf16", False) for m in (16, 512)),
    *((16, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"variant": v})
      for v in _GENERIC_VARIANTS + ("situ_params",)),
    (2, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "fp8", _SWIGLU_0),
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", _Q_FP8)
      for m in (16, 512)),
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"variant": "pads"})
      for m in (16, 512)),
    (256, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "fp8", {"swiglu_limit": 3.0}),
    # A SiLU clamp: CK stage 1 without split-K, also where the default is 1-stage ASM
    # (op_tests' test_blockscale_swiglu_limit shape at m=1).
    (1, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"swiglu_limit": 1.0}),
    (16, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", {"swiglu_limit": 0.5}),
    (256, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp8", _REF_CLAMP),
    # FLAT 1-stage rows (unsorted topk, in-kernel routing). Not with expert_mask, which
    # the FLAT kernels ignore (todo 5.25).
    *((m, 4096, 1024, 288, 8, "Silu", False, "bf16", False) for m in (4,)),
    *((m, 2048, 512, 512, 10, "Silu", False, "bf16", False) for m in (1,)),
    # Swiglu and GeluTanh: no 1-stage kernel; the Swiglu module fails to build. At 1
    # token CK split-K (ksplit 14), whose post-activation takes neither (both raise);
    # at 16 the tiles fill the CUs (ksplit 0).
    *((m, 7168, 256, 256, 8, a, False, "bf16", False) for a in _SWIGLU_GELUTANH for m in (1, 16, 512)),
    *((m, 4096, 384, 128, 8, "Swiglu", True, "bf16", False) for m in (64,)),
)  # fmt: skip

# gfx950: shapes of each shipped cu256 row family, untuned shapes (the FlyDSL heuristic on
# preshuffled weights, CK otherwise), expert-parallel (MXMOE rows fall back to the
# heuristic), doweight_stage1 (CK) and the generic variants.
_FP4_A = {"q_a": "fp4"}
_BIAS = {"bias": True}
_LIMIT = {"swiglu_limit": 7.0}
_FP4_A_BIAS = {**_FP4_A, **_BIAS}
_NO_FLYDSL = {"env": {"AITER_FLYDSL_FORCE": "0"}}
_INTERLEAVE = {"interleave": True}
_FP4_A_INTERLEAVE = {**_FP4_A, **_INTERLEAVE}
_A4W4 = (
    # FlyDSL stage 1 + layout-v2 stage 2.
    *((m, 3072, 384, 256, 8, "Silu", False, "bf16", False, "fp4") for m in (1, 64, 1024)),
    *((64, 3072, 384, 256, 8, "Silu", False, "bf16", False, "fp4", {"variant": v})
      for v in _GENERIC_VARIANTS + _MX_VARIANTS),
    *((m, 4096, 512, 512, 10, "Silu", False, "bf16", False, "fp4") for m in (16,)),
    # MXMOE stage 1 + layout-v2 stage 2; inline sort keeps strided hidden_states.
    *((m, 5120, 640, 128, 3, "Silu", False, "bf16", False, "fp4") for m in (8, 64, 256)),
    (64, 5120, 640, 128, 3, "Silu", False, "bf16", False, "fp4", _NLT),
    (8, 5120, 640, 128, 3, "Silu", False, "bf16", False, "fp4", {"variant": "noncontiguous"}),
    *((m, 6144, 512, 257, 9, "Silu", False, "bf16", False, "fp4") for m in (2, 16)),
    # `_unsorted` MXMOE rows: stage 1 routes the call itself, no sort; with strided
    # routing tensors or expert_mask, the row runs after the sort.
    *((m, 5120, 640, 384, 6, "Silu", False, "bf16", False, "fp4") for m in (1, 2, 4)),
    (4, 5120, 640, 384, 6, "Silu", False, "bf16", False, "fp4", _NLT),
    *((2, 5120, 640, 384, 6, "Silu", False, "bf16", False, "fp4", {"variant": v})
      for v in ("output", "strided_routes")),
    (2, 5120, 640, 384, 6, "Silu", False, "bf16", True, "fp4"),
    # MXMOE rows on interleaved gate/up (only MXMOE stage 1 reads the mode), with fp4
    # activations asked for (legacy picks bf16 for interleaved gate/up); inline-sort
    # rows are left to legacy, which may only find out after logging that it cannot
    # use them and falls back to kernels without a gate mode.
    (16384, 7168, 256, 257, 9, "Silu", False, "bf16", False, "fp4", _FP4_A_INTERLEAVE),
    (16384, 6144, 768, 129, 5, "Swiglu", False, "bf16", False, "fp4", _FP4_A_INTERLEAVE),
    # FlyDSL stage 1 + FlyDSL stage 2, and + CK stage 2.
    *((m, 4096, 1536, 16, 7, "Silu", False, "bf16", False, "fp4") for m in (16, 256)),
    *((m, 5120, 2304, 32, 2, "Silu", False, "bf16", False, "fp4") for m in (8,)),
    *((m, 3072, 768, 256, 8, "Silu", False, "bf16", False, "fp4") for m in (1, 2)),
    *((m, 7168, 256, 256, 8, "Silu", False, "bf16", False, "fp4") for m in (64,)),
    # Untuned.
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4") for m in (5, 200)),
    *((m, 2048, 256, 64, 6, "Silu", False, "fp16", False, "fp4") for m in (40,)),
    *((200, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4", _MX_IGNORED[v])
      for v in _MX_IGNORED),
    *((m, 4096, 384, 128, 8, "Gelu", False, "bf16", False, "fp4") for m in (32,)),
    # doweight_stage1 outside CK-Tile split-K (`token * topk > experts`): CK. With a
    # split-K above 1, CK-Tile faults on legacy and v2 alike (todo 5.5).
    *((m, 4096, 512, 64, 4, "Silu", True, "bf16", False, "fp4") for m in (300, 1024)),
    (300, 4096, 512, 64, 4, "Silu", True, "bf16", False, "fp4", _NLT),
    # CK-Tile split-K (bf16 activations) without the FlyDSL heuristic; with bias, which
    # its stage 1 rejects.
    *((m, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4", _NO_FLYDSL) for m in (4,)),
    (4, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4", {**_NO_FLYDSL, **_NLT}),
    *((m, 3072, 512, 128, 4, "Silu", False, "bf16", False, "fp4", _NO_FLYDSL) for m in (1,)),
    *((m, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4", {**_NO_FLYDSL, **_BIAS}) for m in (4,)),
    *((m, 3072, 384, 128, 8, "Silu", False, "bf16", True, "fp4") for m in (16, 512)),
    *((m, 5120, 640, 64, 3, "Silu", False, "bf16", True, "fp4") for m in (64,)),
    # Not preshuffled: CK, which launches for 256-multiple dims only (legacy raises
    # elsewhere), also in place of the tuned FlyDSL row legacy runs (todo 5.158),
    # against the torch reference. Legacy itself discards an MXMOE inline-sort row.
    *((m, 3072, 384, 256, 8, "Silu", False, "bf16", False, "fp4u", {"declined": True})
      for m in (16, 256)),
    *((m, 4096, 2048, 37, 10, "Silu", False, "bf16", False, "fp4u", _REF) for m in (2,)),
    *((m, 4096, 256, 288, 8, "Silu", False, "bf16", False, "fp4u") for m in (8,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4u") for m in (5,)),
    # Bias on Silu: legacy and v2 ignore it.
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4", _BIAS) for m in (64,)),
    # Silu with swiglu_limit: FlyDSL clamps. CK and CK-Tile have no fp4 SiLU clamp
    # (legacy raises): v2 runs the FlyDSL default on preshuffled weights, against the
    # torch reference, and declines on unshuffled ones, also in place of the tuned
    # FlyDSL row legacy runs there (todo 5.158).
    *((m, 3072, 384, 256, 8, "Silu", False, "bf16", False, "fp4", _LIMIT) for m in (64,)),
    *((m, 3072, 384, 256, 8, "Silu", False, "bf16", False, "fp4u",
       {**_LIMIT, "declined": True}) for m in (16,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4u", {"swiglu_limit": 0.5})
      for m in (5,)),
    *((m, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4", {**_NO_FLYDSL, **_REF_CLAMP})
      for m in (4,)),
    # Swiglu: fp4 activations from 256 tokens (below, with quant_dtype_a). Tuned FlyDSL
    # + layout-v2 and MXMOE rows; untuned, the FlyDSL heuristic (with the bias it adds
    # for Swiglu), with bias tensors and swiglu_limit.
    *((m, 3072, 512, 128, 4, "Swiglu", False, "bf16", False, "fp4") for m in (256, 4096)),
    *((m, 6144, 768, 129, 5, "Swiglu", False, "bf16", False, "fp4", _FP4_A) for m in (8,)),
    *((m, 6144, 1536, 129, 5, "Swiglu", False, "bf16", False, "fp4", _FP4_A) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4") for m in (512,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _BIAS) for m in (512,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _LIMIT) for m in (512,)),
    # Not preshuffled: CK-Tile, which has no fp4-activation instance (todo 5.11).
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4u") for m in (512,)),
    *((m, 3072, 512, 128, 4, "Swiglu", False, "bf16", False, "fp4u", _FP4_A) for m in (64,)),
    # SiTUv2 with fp4 activations (quant_dtype_a): tuned FlyDSL + layout-v2 and MXMOE
    # rows; untuned, the MXMOE heuristic (a shape the MXMOE sort supports), or the
    # FlyDSL one (with expert_mask, another shape, with bias).
    *((m, 3584, 3072, 56, 16, "Situv2", False, "bf16", False, "fp4", _FP4_A) for m in (128,)),
    *((m, 3584, 384, 896, 16, "Situv2", False, "bf16", False, "fp4", _FP4_A) for m in (16,)),
    *((m, 7168, 256, 256, 8, "Situv2", False, "bf16", False, "fp4", _FP4_A) for m in (1024,)),
    *((m, 7168, 256, 256, 8, "Situv2", False, "bf16", True, "fp4", _FP4_A) for m in (1024,)),
    *((m, 4096, 512, 128, 8, "Situv2", False, "bf16", False, "fp4", _FP4_A) for m in (64,)),
    *((m, 4096, 512, 128, 8, "Situv2", False, "bf16", False, "fp4", _FP4_A_BIAS) for m in (64,)),
    # FLAT 1-stage rows (unsorted topk, in-kernel routing). Not with expert_mask, which
    # the FLAT kernels ignore (todo 5.25).
    *((m, 8192, 256, 512, 10, "Silu", False, "bf16", False, "fp4") for m in (1,)),
    *((m, 4096, 512, 256, 1, "Silu", False, "bf16", False, "fp4") for m in (8,)),
    *((m, 4096, 512, 513, 11, "Silu", False, "bf16", False, "fp4") for m in (4,)),
    # Gelu on SiLU FLAT and EMSORT rows: the Gelu twins legacy retargets them to,
    # also against the torch reference; a twin gfx950 does not ship goes back to
    # legacy (it raises at launch).
    *((m, 4096, 512, 256, 1, "Gelu", False, "bf16", False, "fp4") for m in (8, 64)),
    *((m, 4096, 512, 513, 11, "Gelu", False, "bf16", False, "fp4") for m in (4,)),
    *((m, 2560, 320, 512, 10, "Gelu", False, "bf16", False, "fp4") for m in (32,)),
    (8, 4096, 512, 256, 1, "Gelu", False, "bf16", False, "fp4", _REF),
    (1, 2560, 160, 512, 10, "Gelu", False, "bf16", False, "fp4", {"declined": True}),
    # Post-reduction 1-stage rows (flat 3): sorted into no buffer, the kernel's
    # reduction writing the output (the caller's one too); with expert_mask.
    *((8192, 4096, 256, 513, 11, "Silu", False, "bf16", ep, "fp4", _FP4_A)
      for ep in (False, True)),
    (8192, 4096, 256, 513, 11, "Silu", False, "bf16", False, "fp4",
     {**_FP4_A, "variant": "output"}),
    (16384, 3584, 384, 896, 16, "Situv2", False, "bf16", False, "fp4", _FP4_A),
)  # fmt: skip

_G1U0 = {"g1u0": True}
_BF16_A = {"q_a": "bf16"}

# gfx950, bf16 activations into MXFP4 weights: Swiglu below 256 tokens, SiTUv2, Relu2,
# GELU.
_A16W4 = (
    # Tuned: the `swiglu_mxfp4_bf16_cktile` rows (CK-Tile split-K with the row's ksplit),
    # FlyDSL Swiglu and SiTUv2 rows; a 1-stage SwiGLU OAI row legacy discards for bias.
    *((m, 3072, 512, 128, 4, "Swiglu", False, "bf16", False, "fp4") for m in (1, 16, 128)),
    *((m, 6144, 768, 129, 5, "Swiglu", False, "bf16", False, "fp4") for m in (64,)),
    *((m, 6144, 768, 129, 5, "Swiglu", False, "bf16", False, "fp4", _BIAS) for m in (8,)),
    *((m, 3584, 512, 896, 16, "Situv2", False, "bf16", False, "fp4") for m in (16,)),
    # Keys with tuned FLAT SiTUv2 1-stage rows (flat 1 and 2), which legacy discards on
    # preshuffled weights; with expert_mask, legacy and v2 both raise (the a16w4 SiTUv2
    # guard).
    *((m, 3584, 384, 896, 16, "Situv2", False, "bf16", False, "fp4") for m in (1, 16)),
    *((m, 3584, 384, 896, 16, "Situv2", False, "bf16", True, "fp4") for m in (16,)),
    # Untuned Swiglu: CK-Tile split-K; FlyDSL where CK-Tile's stage 2 is unsafe
    # (`inter_dim % 256`); not preshuffled, CK-Tile with split-K 2 (ROCM-25478); bias.
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4") for m in (5, 128)),
    *((128, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", {"variant": v})
      for v in _GENERIC_VARIANTS if v != "swiglu_limit_inf"),
    (128, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _NLT),
    *((128, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _MX_IGNORED[v])
      for v in _MX_IGNORED),
    (128, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _MX_DROPPED),
    # No clamp (inf), which CK-Tile does not run: FlyDSL, also over a tuned CK-Tile row,
    # against the torch reference.
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _REF_SWIGLU_INF)
      for m in (5, 128)),
    (16, 3072, 512, 128, 4, "Swiglu", False, "bf16", False, "fp4", _REF_SWIGLU_INF),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", True, "fp4") for m in (64,)),
    *((m, 4096, 384, 128, 8, "Swiglu", False, "bf16", False, "fp4") for m in (32,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4u") for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _BIAS) for m in (64,)),
    # Gate and up interleaved: the CK-Tile gate-up kernel (split-K 1).
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _INTERLEAVE) for m in (16, 128)),
    # Untuned SiTUv2: FlyDSL. With expert_mask, bias or routed weights in stage 1,
    # legacy and v2 both raise (the a16w4 SiTUv2 guard ahead of the kernels).
    *((m, 4096, 512, 128, 8, "Situv2", False, "bf16", False, "fp4") for m in (64, 1024)),
    (64, 4096, 512, 128, 8, "Situv2", False, "bf16", False, "fp4", _NLT),
    *((m, 4096, 512, 128, 8, "Situv2", False, "bf16", True, "fp4") for m in (64,)),
    *((m, 4096, 512, 128, 8, "Situv2", False, "bf16", False, "fp4", _BIAS) for m in (64,)),
    *((m, 2048, 512, 64, 6, "Situv2", True, "bf16", False, "fp4") for m in (4,)),
    # Relu2 with a gate-only w1: CK-Tile.
    *((m, 7168, 256, 256, 8, "Relu2", False, "bf16", False, "fp4", _G1U0) for m in (1, 64, 512)),
    # GELU (quant_dtype_a bf16): CK on the activations legacy quantizes to MXFP4, also
    # with expert_mask and with doweight_stage1; with a split-K (one token), CK-Tile,
    # and both raise.
    (1, 7168, 256, 256, 8, "Gelu", False, "bf16", False, "fp4", _BF16_A),
    (16, 7168, 256, 256, 8, "Gelu", False, "bf16", False, "fp4", _BF16_A),
    (300, 4096, 512, 64, 4, "Gelu", False, "bf16", True, "fp4", _BF16_A),
    (16, 7168, 256, 256, 8, "Gelu", True, "bf16", False, "fp4", _BF16_A),
    (300, 4096, 512, 64, 4, "Gelu", True, "bf16", True, "fp4", _BF16_A),
    # SiLU (quant_dtype_a bf16, #9336): the FlyDSL a16w4 kernels, gate and up separated
    # or interleaved, but CK-Tile split-K at the smallest interleaved batches of
    # inter_dim 512 and 768 (also with expert_mask, and FlyDSL for a clamp); also
    # against the torch reference. With expert_mask, separated: CK on the activations
    # legacy quantizes to MXFP4, and at one token CK-Tile split-K, where both raise; CK
    # with doweight_stage1; a bias, which both reject before the dispatch.
    *((m, 2048, i, 128, 8, "Silu", False, "bf16", False, "fp4", {**_BF16_A, **lay})
      for i in (384, 512, 768) for lay in ({}, _INTERLEAVE) for m in (1, 64, 300)),
    *((m, 2048, i, 128, 8, "Silu", False, "bf16", False, "fp4",
       {**_BF16_A, **lay, **_REF})
      for i in (384, 768) for lay in ({}, _INTERLEAVE) for m in (1, 64)),
    (1, 2048, 512, 128, 8, "Silu", False, "bf16", False, "fp4",
     {**_BF16_A, **_INTERLEAVE, "swiglu_limit": 3.0}),
    (1, 2048, 512, 64, 8, "Silu", False, "bf16", True, "fp4", {**_BF16_A, **_INTERLEAVE}),
    *((m, 2048, 512, 64, 8, "Silu", False, "bf16", True, "fp4", _BF16_A)
      for m in (1, 64)),
    (64, 2048, 512, 128, 8, "Silu", True, "bf16", False, "fp4", _BF16_A),
    (64, 2048, 384, 128, 8, "Silu", False, "bf16", False, "fp4", {**_BF16_A, **_BIAS}),
)  # fmt: skip

# gfx950 and gfx942, bf16 activations into int4 weights ("wi4"): the tuned rows (gfx950:
# Kimi-K2, Silu; gfx942: Kimi-K3, SiTUv2) and the untuned fallback.
_A16WI4 = (
    *((m, 7168, 256, 384, 8, "Silu", False, "bf16", False, "wi4") for m in (1, 16, 128)),
    *((m, 3584, 3072, 112, 15, "Situv2", False, "bf16", False, "wi4") for m in (4,)),
    *((m, 2048, 768, 128, 8, "Silu", False, "bf16", False, "wi4") for m in (5, 300, 2048)),
    *((300, 2048, 768, 128, 8, "Silu", False, "bf16", False, "wi4", {"variant": v})
      for v in _GENERIC_VARIANTS),
    *((m, 2048, 768, 128, 8, "Silu", False, "bf16", False, "wi4", _NLT)
      for m in (5, 300)),
    *((300, 2048, 768, 128, 8, "Silu", False, "bf16", False, "wi4", _MX_IGNORED[v])
      for v in _MX_IGNORED),
    (300, 2048, 768, 128, 8, "Silu", False, "bf16", False, "wi4", _MX_DROPPED),
    *((m, 2048, 768, 128, 8, "Situv2", False, "bf16", False, "wi4") for m in (64,)),
    # Fails on purpose: legacy's FlyDSL wint4 stages give a different output on every
    # run of this case (gfx950: up to 1.6 at a peak of 1.9), so v2 cannot be validated
    # on it ("legacy output not repeatable", todo 5.128). Kept to show the legacy bug.
    *((m, 2048, 768, 128, 8, "Silu", False, "fp16", False, "wi4") for m in (40,)),
    *((m, 2048, 768, 128, 8, "Silu", False, "bf16", True, "wi4") for m in (64,)),
    *((m, 2048, 768, 128, 8, "Silu", False, "bf16", False, "wi4", _BIAS) for m in (64,)),
    # Routed weights in stage 1: the untuned fallback never applies them (todo 5.70).
    *((m, 2048, 768, 128, 8, a, True, "bf16", False, "wi4", {"declined": True})
      for a in ("Silu", "Situv2") for m in (64,)),
)  # fmt: skip

_FP8_A = {"q_a": "fp8"}
_FP8_A_BIAS = {**_FP8_A, **_BIAS}
_FP8_A_INTERLEAVE = {**_FP8_A, **_INTERLEAVE}
_FP8_A_STD = {**_FP8_A, "std_shuffle": True}
# Deterministic mode, which runs gate and up interleaved only.
_DETERMINISTIC = {**_FP8_A_INTERLEAVE, "deterministic": True}

# gfx950, mxfp8 activations into MXFP4 weights (quant_dtype_a=fp8).
_A8W4 = (
    # Tuned FlyDSL rows: stage 1 quantizing to fp8 into a layout GEMM2 (Silu, Swiglu,
    # SiTUv2) or a FlyDSL stage 2, a plain stage 1 into a FlyDSL stage 2, a stage 1
    # quantizing to fp8 into a CK-Tile stage 2; MXMOE stage 1 into a layout GEMM2 (the
    # first shapes); with expert_mask, where legacy discards the MXMOE row.
    *((m, 4096, 256, 256, 6, "Silu", False, "bf16", False, "fp4", _FP8_A) for m in (8, 128)),
    *((128, 4096, 256, 256, 6, "Silu", False, "bf16", False, "fp4", {**_FP8_A, "variant": v})
      for v in _GENERIC_VARIANTS + ("num_local_tokens",)),
    *((m, 3072, 3072, 128, 4, "Swiglu", False, "bf16", False, "fp4", _FP8_A) for m in (16,)),
    *((m, 3584, 384, 896, 16, "Situv2", False, "bf16", False, "fp4", _FP8_A) for m in (4,)),
    *((m, 7168, 3072, 24, 6, "Silu", False, "bf16", False, "fp4", _FP8_A) for m in (64,)),
    *((m, 5120, 640, 128, 3, "Silu", False, "bf16", False, "fp4", _FP8_A) for m in (32, 256)),
    *((m, 3072, 3072, 128, 4, "Swiglu", False, "bf16", False, "fp4", _FP8_A) for m in (128,)),
    *((m, 4096, 256, 256, 6, "Silu", False, "bf16", True, "fp4", _FP8_A) for m in (128,)),
    # Tuned Opus rows: Opus stage 1 into a layout GEMM2 or an Opus stage 2 (atomic,
    # fp8), and FlyDSL stage 1 (quantizing or not) into an Opus stage 2 or an Opus layout
    # one. Legacy discards them with expert_mask or weights not preshuffled.
    *((m, 7168, 384, 385, 7, "Silu", False, "bf16", False, "fp4", _FP8_A_STD) for m in (2048,)),
    *((m, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4", _FP8_A) for m in (1, 2, 512, 2048)),
    *((m, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4", _FP8_A) for m in (64,)),
    (64, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4", {**_FP8_A, **_NLT}),
    *((m, 7168, 384, 385, 7, "Silu", False, "bf16", False, "fp4", _FP8_A) for m in (16,)),
    *((m, 3584, 384, 896, 16, "Situv2", False, "bf16", False, "fp4", _FP8_A) for m in (512, 2048)),
    *((m, 7168, 384, 384, 6, "Silu", False, "bf16", True, "fp4", _FP8_A) for m in (2,)),
    *((m, 7168, 384, 384, 6, "Silu", False, "bf16", False, "fp4u", _FP8_A) for m in (2,)),
    # Untuned, gate and up separated: the FlyDSL heuristic on weights tagged with
    # `gate_up_interleave=False` (as -q 7 builds them; Swiglu with its bias); untagged,
    # CK (Silu, SiTUv2, with expert_mask), CK-Tile split-K, and CK-Tile for Swiglu
    # (with bias, not preshuffled).
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4", _FP8_A) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Situv2", False, "bf16", False, "fp4", _FP8_A) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4", _FP8_A_STD) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Situv2", False, "bf16", False, "fp4", _FP8_A_STD) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", True, "fp4", _FP8_A_STD) for m in (64,)),
    *((m, 2048, 768, 128, 8, "Silu", False, "bf16", False, "fp4", _FP8_A_STD) for m in (2,)),
    *((m, 4096, 384, 128, 8, "Situv2", False, "bf16", False, "fp4", _FP8_A_STD) for m in (4,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _FP8_A) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _FP8_A_BIAS) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _FP8_A_STD) for m in (64, 512)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", {**_FP8_A_STD, **_BIAS}) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4u", _FP8_A) for m in (64,)),
    # Gate and up interleaved: the FlyDSL heuristic (Silu, SiTUv2), the CK-Tile gate-up
    # kernel (Swiglu).
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4", _FP8_A_INTERLEAVE) for m in (16, 1024)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4",
       {**_FP8_A_INTERLEAVE, "variant": v})
      for v in _MX_VARIANTS for m in (16, 1024)),
    *((16, 2048, 256, 64, 6, "Silu", False, "bf16", False, "fp4",
       {**_FP8_A_INTERLEAVE, **_MX_IGNORED[v]})
      for v in _MX_IGNORED),
    *((m, 2048, 256, 64, 6, "Situv2", False, "bf16", False, "fp4", _FP8_A_INTERLEAVE) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4", _FP8_A_INTERLEAVE) for m in (64,)),
    (64, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "fp4",
     {**_FP8_A_INTERLEAVE, **_NLT}),
    # Deterministic mode: its fixed FlyDSL pipeline, 64-row tiles up to 2048 tokens
    # and 128 above, with bias, a SiLU clamp and the generic variants; legacy raises
    # for fp4 activations and any tile the caller pins, its own too.
    *((m, 2048, 512, 64, 6, a, False, "bf16", False, "fp4", _DETERMINISTIC)
      for a in ("Silu", "Swiglu") for m in (5, 300, 2100)),
    (64, 2048, 512, 64, 6, "Swiglu", False, "bf16", False, "fp4",
     {**_DETERMINISTIC, **_BIAS}),
    (64, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4",
     {**_DETERMINISTIC, "swiglu_limit": 3.0}),
    *((64, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4",
       {**_DETERMINISTIC, "variant": v})
      for v in _GENERIC_VARIANTS + ("num_local_tokens",)),
    (2100, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4",
     {**_DETERMINISTIC, "variant": "block_m_128",
      "legacy": "deterministic=True, which legacy"}),
    *((m, 2048, 512, 64, 6, "Swiglu", False, "bf16", False, "fp4",
       {**_DETERMINISTIC, "variant": v})
      for v in ("zero_route_weights", "dropped_routes") for m in (5, 300)),
    *((64, 2048, 512, 64, 6, "Silu", False, "bf16", False, "fp4",
       {**_DETERMINISTIC, **refused, "legacy": "deterministic=True, which legacy"})
      for refused in ({"q_a": "fp4"}, {"variant": "block_m_32"})),
)  # fmt: skip

_STD = {"std_shuffle": True}

# gfx950, mxfp8 activations and weights ("mxfp8", as -q 9 builds them).
_MXFP8 = (
    # Tuned FlyDSL rows (GLM5, MiniMax-M3): stage 1 quantizing to fp8 or not into a
    # layout GEMM2, stage 1 quantizing to fp8 into a FlyDSL stage 2 (Swiglu: the tuned
    # rule adds no bias with fp8 weights); with expert_mask.
    *((m, 6144, 512, 257, 9, "Silu", False, "bf16", False, "mxfp8") for m in (1, 128, 4096)),
    *((128, 6144, 512, 257, 9, "Silu", False, "bf16", False, "mxfp8", {"variant": v})
      for v in _GENERIC_VARIANTS + ("num_local_tokens",)),
    *((m, 6144, 256, 257, 9, "Silu", False, "bf16", False, "mxfp8", _FP8_A) for m in (8,)),
    *((m, 6144, 768, 129, 5, "Swiglu", False, "bf16", False, "mxfp8") for m in (2, 1024)),
    *((m, 6144, 384, 129, 5, "Swiglu", False, "bf16", False, "mxfp8") for m in (4, 2048)),
    *((m, 6144, 384, 129, 5, "Swiglu", False, "bf16", False, "mxfp8", _BIAS) for m in (4,)),
    *((m, 6144, 512, 257, 9, "Silu", False, "bf16", True, "mxfp8") for m in (16,)),
    # Untuned: the FlyDSL heuristic (gate and up interleaved, or separated with w1
    # tagged `gate_up_interleave=False`; Swiglu with its bias); untagged, CK (Silu,
    # Swiglu, `doweight_stage1`, expert_mask).
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "mxfp8", _INTERLEAVE) for m in (16, 1024)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "mxfp8",
       {**_INTERLEAVE, "variant": v})
      for v in _MX_VARIANTS for m in (16, 1024)),
    *((16, 2048, 256, 64, 6, "Silu", False, "bf16", False, "mxfp8",
       {**_INTERLEAVE, **_MX_IGNORED[v]})
      for v in _MX_IGNORED),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "mxfp8", _INTERLEAVE) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "mxfp8", {**_INTERLEAVE, **_BIAS}) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "mxfp8") for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "mxfp8", _BIAS) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", False, "mxfp8", _STD) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Swiglu", False, "bf16", False, "mxfp8", _STD) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Silu", True, "bf16", False, "mxfp8", _STD) for m in (64,)),
    *((m, 2048, 256, 64, 6, "Silu", False, "bf16", True, "mxfp8", _STD) for m in (64,)),
)  # fmt: skip

# gfx950, FHMoE (calls with the shared expert, as op_tests/test_fhmoe.py builds them;
# `E` counts the shared row, `topk` does not): options "interleave" (default True),
# "clamp_shared", "block_size_M", "variant" (`_VARIANTS`, "mx_input" in the format
# `fhmoe_` picks).
_SEPARATED = {"interleave": False}
_UNCLAMPED = {"clamp_shared": False}
_FHMOE = (
    # MXFP4 routed weights, the main table: fp8 activations into interleaved gate/up,
    # fp4 into separated; the FlyDSL heuristic.
    *((m, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4") for m in (4, 64)),
    *((m, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4", _SEPARATED) for m in (4, 64)),
    # DSV4 I384, the dedicated table: tuned token counts; beyond its last row, both raise.
    *((m, 7168, 384, 385, 6, "Silu", False, "bf16", False, "fp4") for m in (1, 128, 2048, 4096)),
    # MXFP8 routed weights: HY4 in the dedicated table (shared expert unclamped or
    # clamped), another geometry on the main table.
    *((m, 6144, 256, 257, 8, "Silu", False, "bf16", False, "mxfp8", _UNCLAMPED) for m in (4, 512)),
    *((m, 6144, 256, 257, 8, "Silu", False, "bf16", False, "mxfp8") for m in (16,)),
    *((m, 2048, 256, 65, 4, "Silu", False, "bf16", False, "mxfp8") for m in (8,)),
    # num_local_tokens, and activations passed quantized to the gate layout's format
    # with their a1_scale (`mx_input`): the heuristic, the DSV4 table, MXFP8 routed
    # weights (num_local_tokens only: `fused_moe` refuses their activation scales,
    # which only a direct `fhmoe_` call passes). The scales no kernel reads are
    # ignored, as in legacy (todo 5.103), on either gate layout.
    *((m, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4", {"variant": v})
      for v in _MX_VARIANTS for m in (4, 64)),
    *((64, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4",
       {**_SEPARATED, "variant": v})
      for v in _MX_VARIANTS),
    *((128, 7168, 384, 385, 6, "Silu", False, "bf16", False, "fp4", {"variant": v})
      for v in _MX_VARIANTS),
    (8, 2048, 256, 65, 4, "Silu", False, "bf16", False, "mxfp8", _NLT),
    *((4, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4", _MX_IGNORED[v])
      for v in _MX_IGNORED),
    *((64, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4",
       {**_SEPARATED, **_MX_IGNORED[v]})
      for v in _MX_IGNORED),
    # Both raise: a block size other than the selected kernel's, an unclamped shared
    # expert with MXFP4 routed weights.
    (4, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4", {"block_size_M": 64}),
    (4, 256, 128, 9, 2, "Silu", False, "bf16", False, "fp4", _UNCLAMPED),
)  # fmt: skip

# gfx950, NVFP4 weights ("nvfp4", as op_tests/test_moe_nvfp4.py builds them: E2M1
# values, E4M3 block scales, per-expert global scales), SwiGLU: the MiniMax-M3 shapes
# (E 128, topk 4; 2048 tokens take the fallback sort), and more experts than the main
# sort takes. "quant_type": the call's (legacy runs NVFP4 whatever it is; per_1x32
# keys bf16 activations below 256 tokens and fp4 above).
_NVFP4_PER_1X32 = {"quant_type": "per_1x32"}
_NVFP4 = (
    *((m, 6144, i, 128, 4, "Swiglu", False, out, False, "nvfp4")
      for i in (384, 768) for out in ("bf16", "fp16") for m in (1, 64, 300, 2048)),
    *((m, 2048, 256, 640, 8, "Swiglu", False, "bf16", False, "nvfp4") for m in (16,)),
    *((m, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4", _NVFP4_PER_1X32)
      for m in (16, 512)),
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4",
     {"quant_type": "per_Tensor"}),
    # quant_dtype_a and SiTUv2's parameters, which legacy's NVFP4 branch ignores.
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4", _Q_FP8),
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4",
     {"variant": "situ_params"}),
    *((m, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4", {"variant": v})
      for v in ("output", "noncontiguous", "strided_routes", "block_m_128")
      for m in (16, 512)),
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4",
     {"swiglu_limit": 7.0}),
    # Both raise: legacy's NVFP4 MoE takes no EP, prequantized activations,
    # num_local_tokens, clamp but 7.0 (a limit of 0 included), or other output dtype;
    # v2 declines them.
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", True, "nvfp4"),
    *((16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4", {"variant": v})
      for v in ("a1_scale", "num_local_tokens", "swiglu_limit_0", "swiglu_limit_inf")),
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4",
     {"swiglu_limit": 3.0}),
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4",
     {"variant": "fp16_output"}),
    # Left to legacy, which raises: another activation, bias, padding.
    (16, 2048, 256, 32, 8, "Silu", False, "bf16", False, "nvfp4",
     {"legacy": "activation"}),
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4",
     {"bias": True, "legacy": "bias1"}),
    (16, 2048, 256, 32, 8, "Swiglu", False, "bf16", False, "nvfp4",
     {"variant": "pads", "legacy": "hidden_pad"}),
)  # fmt: skip

_CASES = {
    "a8w8_pt": _A8W8_PT_DEFAULT,
    "a16w16": _A16W16_DEFAULT,
    "a8w8_ptok": _A8W8_PTOK_DEFAULT,
    "a8w8_blockscale": _A8W8_BLOCKSCALE_DEFAULT,
    "a4w4": _A4W4,
    "a16w4": _A16W4,
    "a16wi4": _A16WI4,
    "a8w4": _A8W4,
    "mxfp8": _MXFP8,
    "nvfp4": _NVFP4,
    "fhmoe": _FHMOE,
}
# Cases for one (gfx, cu_num) only: the shipped rows they select exist only there.
_ARCH_CASES = {
    ("a8w8_pt", "gfx942", 80): _A8W8_PT_GFX942_CU80,
    ("a8w8_blockscale", "gfx942", 80): _A8W8_BLOCKSCALE_GFX942_CU80,
    ("a8w8_blockscale", "gfx942", 304): _A8W8_BLOCKSCALE_GFX942_CU304,
    ("a16w16", "gfx950", 256): _A16W16_GFX950_CU256,
    ("a16w16", "gfx1201", 32): _A16W16_GFX1201_CU32,
    ("a8w8_blockscale", "gfx1201", 32): _A8W8_BLOCKSCALE_GFX1201_CU32,
}
# The cases of a model's overlay (`--model-key`), by path: calls of keys its rows tune
# (at a tuned token count, and between two: a smaller tier's row) on its arch.
_MODEL_CASES = {
    "muse_spark_open": {
        "a4w4": (
            *((m, 4096, 4096, 64, 1, "Silu", False, "bf16", False, "fp4")
              for m in (8, 128, 2048)),
            *((m, 4096, 4096, 64, 8, "Silu", False, "bf16", False, "fp4")
              for m in (16, 300, 4096)),
        ),
        "a16w16": tuple(
            (m, 4096, 4096, 64, 1, "Silu", False, "bf16", False) for m in (1, 1024, 16384)
        ),
    },
}  # fmt: skip
# The dispatch key's quant type and weight dtype of each path's tuned rows.
_ROWS = {
    "a8w8_pt": ("QuantType.per_Tensor", "float8"),
    "a16w16": ("QuantType.No", "16"),
    "a8w8_ptok": ("QuantType.per_Token", "float8"),
    "a8w8_blockscale": ("QuantType.per_1x128", "float8"),
    "a4w4": ("QuantType.per_1x32", "float4"),
    "a16w4": ("QuantType.per_1x32", "float4"),
    "a16wi4": ("QuantType.per_1x32", "int4"),
    "a8w4": ("QuantType.per_1x32", "float4"),
    "mxfp8": ("QuantType.per_1x32", "float8"),
}


def _per_128x128_quant(weight, quant_dtype):
    """op_tests/test_moe_2stage.py `weight_per_128x128_quant`."""
    import aiter

    E, dim1, dim2 = weight.shape
    blocks = weight.view(E, dim1 // 128, 128, dim2 // 128, 128)
    blocks = blocks.permute(0, 1, 3, 2, 4).contiguous().view(E, -1, 128 * 128)
    qt, scale = aiter.pertoken_quant(blocks, quant_dtype=quant_dtype)
    qt = qt.view(E, dim1 // 128, dim2 // 128, 128, 128)
    qt = qt.permute(0, 1, 3, 2, 4).contiguous().view(E, dim1, dim2)
    return qt, scale.view(E, dim1 // 128, dim2 // 128)


# The weights of a "reference" case before the shuffle, dequantized:
# {True: w1, False: w2}.
_REFERENCE_WEIGHTS = {}


def _dequantized(qt, scale, quant_type):
    from aiter import QuantType

    w = qt.float()
    if scale is None:
        return w
    if quant_type == QuantType.per_Tensor:
        return (w.view(w.shape[0], -1) * scale.view(-1, 1)).view(w.shape)
    if quant_type == QuantType.per_Token:
        return w * scale.view(*w.shape[:2], 1)
    return w * scale.repeat_interleave(128, 1).repeat_interleave(128, 2)


def _dequantized_mxfp4(qt, scale, shape):
    from aiter.utility import fp4_utils

    w = fp4_utils.mxfp4_to_f32(qt.view(-1, shape[-1] // 2))
    s = fp4_utils.e8m0_to_f32(scale.view(w.shape[0], -1))
    return (w.view(w.shape[0], -1, 32) * s.view(w.shape[0], -1, 1)).view(shape)


def _reference(call, clamp):
    """The torch reference output of `call` at activation clamp `clamp` (fp32)."""
    import torch

    from aiter.moev2.reference.torch_moe import torch_moe_stage1, torch_moe_stage2
    from aiter.ops.moe_limits import caller_swiglu_limit

    w1, w2 = _REFERENCE_WEIGHTS[True], _REFERENCE_WEIGHTS[False]
    activation, doweight = call["activation"], call["doweight_stage1"]
    routes = call["topk_weight"].float(), call["topk_ids"]
    inter = torch_moe_stage1(
        call["hidden_states"],
        w1,
        w2,
        *routes,
        dtype=torch.float32,
        activation=activation,
        w1_bias=call.get("bias1"),
        doweight=doweight,
        swiglu_limit=caller_swiglu_limit(activation, clamp),
    )
    return torch_moe_stage2(
        inter,
        w1,
        w2,
        *routes,
        dtype=torch.float32,
        w2_bias=call.get("bias2"),
        doweight=not doweight,
    )


def _reference_bound(q_dtype_a):
    """The relative error from the torch reference (of the dequantized weights) that
    quantizing the activations to `q_dtype_a` allows: the runs measure about 0.005 for
    bf16, 0.06 for fp8 and 0.27 for MXFP4."""
    from aiter import dtypes

    if q_dtype_a == dtypes.fp4x2:
        return 0.4
    if q_dtype_a in (dtypes.bf16, dtypes.fp16):
        return 0.02
    return 0.15


def _reference_mismatch(out, want, away, q_dtype_a, clamp, other):
    """Why `out` fails the torch reference `want` at clamp `clamp`, or None: its error
    must be within `_reference_bound` and, where legacy's kernels would apply another
    clamp `other`, well below the distance to `away`, the reference at it."""
    norm = want.norm()
    error = ((out - want).norm() / norm).item()
    bound = _reference_bound(q_dtype_a)
    print(f"     reference: error {error:.4f} (bound {bound} for {q_dtype_a})")
    if not error < bound:
        return (
            f"{error=:.4f} from the torch reference at clamp {clamp}, above "
            f"{bound} for {q_dtype_a} activations"
        )
    if away is None:
        return None
    apart = ((away - want).norm() / norm).item()
    print(f"     clamp {other} is {apart:.4f} away")
    if not error < apart / 4:
        return (
            f"{error=:.4f} from the torch reference at clamp {clamp}, "
            f"which is {apart=:.4f} from the one at clamp {other}"
        )
    return None


def _reference_case(path_name, case, call):
    """Problem string or None for a "reference" case: the path runs it, and its output
    matches the torch reference at the call's clamp (`_reference_mismatch`)."""
    import aiter.fused_moe as fm
    from aiter import ActivationType
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.moev2.policy import resolve_activation_dtype
    from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT, activation_clamp
    from moe_dispatch.differential import moev2_mode

    _clear_dispatch_caches()
    outcome = _v2_outcome(path_name, call)
    if outcome != "ran":
        return f"{case}: expected {path_name} to run it; it {outcome}"
    _clear_dispatch_caches()
    with moev2_mode(path_name):
        out = fm.fused_moe(**call).float()
    activation = call["activation"]
    clamp = activation_clamp(activation, call.get("swiglu_limit"))
    other = None
    if activation == ActivationType.Swiglu and clamp != SWIGLU_DEFAULT_LIMIT:
        other = SWIGLU_DEFAULT_LIMIT
    hidden, w1 = call["hidden_states"], call["w1"]
    q_dtype_a = call.get("quant_dtype_a") or resolve_activation_dtype(
        call["quant_type"],
        w1.dtype,
        activation=activation,
        gate_mode=call.get("gate_mode", "separated"),
        M=hidden.shape[0],
        hidden_dtype=hidden.dtype,
        has_a1_scale=call.get("a1_scale") is not None,
        gfx=get_gfx_runtime(),
        gate_up_interleave=getattr(w1, "gate_up_interleave", None),
    )
    want = _reference(call, clamp)
    away = None if other == clamp else _reference(call, other)
    mismatch = _reference_mismatch(out, want, away, q_dtype_a, clamp, other)
    return None if mismatch is None else f"{case}: {mismatch}"


def _make_call(path_name, case):
    """Inputs as op_tests/test_moe_2stage.py builds them for `-q 1` (per-tensor fp8,
    path a8w8_pt), `-q 0` (unquantized, path a16w16), `-q 2` (per-token fp8, path
    a8w8_ptok), `-q 3` (per-token int4 weights, path a8w8_ptok), `-q 5` (128x128 fp8
    blocks, path a8w8_blockscale), `-q 4` (MXFP4, path a4w4; `--preshuffle` for "fp4")
    `-q 6` (bf16 into MXFP4, path a16w4), `-q 7` (mxfp8 into MXFP4, path a8w4) or
    `-q 8` (bf16 into int4, path a16wi4) or `-q 9` (mxfp8, path mxfp8); int8
    weights as `-q 1`/`-q 2` with int8, int4 weights of path a8w8_pt as `-q 3` with
    one scale per expert. Unlike op_tests, the weights are scaled by
    1/sqrt(K) (see `weight`); then the case's options and variant are applied."""
    import torch

    import aiter
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_topk
    from aiter.int4_utils import convert_int8_to_uint32_int4, rearrange_4bit_elements
    from aiter.ops.quant import per_1x32_f8_scale_f8_quant, per_1x32_i4_quant
    from aiter.ops.shuffle import (
        pack_int8_to_packed_int4,
        shuffle_scale_a16w4,
        shuffle_scale_for_int4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )
    from aiter.utility import fp4_utils

    if path_name == "fhmoe":
        return _make_fhmoe_call(case)
    if path_name == "nvfp4":
        return _make_nvfp4_call(case)
    token, model_dim, inter_dim, E, topk, act, doweight, out, ep, *rest = case
    weights = rest[0] if rest else "fp8"
    q_dtype = dtypes.i8 if weights in ("i8", "i4") else dtypes.fp8
    options = rest[1] if len(rest) > 1 else {}
    variant = options.get("variant")
    torch.manual_seed(token * 7919 + model_dim + inter_dim + E + topk)
    dtype = {"bf16": dtypes.bf16, "fp16": dtypes.fp16}[out]
    device = "cuda"
    hidden = torch.randn((token, model_dim), dtype=dtype, device=device)
    if "scale" in options:
        hidden *= options["scale"]
    quant_type = {
        "a8w8_pt": QuantType.per_Tensor,
        "a8w8_ptok": QuantType.per_Token,
        "a8w8_blockscale": QuantType.per_128x128,
        "a4w4": QuantType.per_1x32,
        "a16w4": QuantType.per_1x32,
        "a16wi4": QuantType.per_1x32,
        "a8w4": QuantType.per_1x32,
        "mxfp8": QuantType.per_1x32,
    }.get(path_name, QuantType.No)

    def weight(shape, first):
        # Quantized one at a time, the bf16 copy freed: the GPU may be shared.
        # Scaled by 1/sqrt(K) so each GEMM keeps values near 1: unscaled, the fp16
        # outputs reach the fp16 limit, and whether a sum overflows then depends on
        # the order of the GEMM2 atomics.
        w = torch.randn(shape, dtype=dtype, device=device) / shape[-1] ** 0.5
        if weights == "mxfp8":
            qt, scale = per_1x32_f8_scale_f8_quant(
                w, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
            )
            qt = qt.view(shape)
            del w
            if options.get("std_shuffle"):
                return shuffle_weight(qt, layout=(16, 16)), fp4_utils.e8m0_shuffle(
                    scale
                )
            # as -q 9 builds them (tagging w1.gate_up_interleave), with gate and up
            # interleaved for "interleave"
            if not first:
                return shuffle_weight_a16w4(qt, 16, False), fp4_utils.e8m0_shuffle(
                    scale
                )
            gate_up = options.get("interleave", False)
            return shuffle_weight_a16w4(qt, 16, gate_up), shuffle_scale_a16w4(
                scale, E, gate_up
            )
        if weights == "i4":
            per_tensor = quant_type == QuantType.per_Tensor
            qt, scale = aiter.pertoken_quant(
                w.view(E, -1) if per_tensor else w, quant_dtype=dtypes.i8, dtypeMax=7
            )
            qt = qt.view(shape)
            del w
            packed = shuffle_weight(qt, (16, 16), use_int4=True)
            return rearrange_4bit_elements(convert_int8_to_uint32_int4(packed)), scale
        if weights == "wi4":
            # -q 8: int4 in [-7, 7] per 32, packed two to a byte after the shuffle.
            qt, scale = per_1x32_i4_quant(w)
            del w
            packed = pack_int8_to_packed_int4(
                shuffle_weight(qt.view(dtypes.i8), (16, 16))
            )
            qt = packed.view(shape[0], shape[1], shape[2] // 2).view(dtypes.i4x2)
            return (
                qt,
                shuffle_scale_for_int4(scale, group_size=32).view(-1).contiguous(),
            )
        if weights in ("fp4", "fp4u"):
            qt, scale = aiter.get_torch_quant(quant_type)(w, quant_dtype=dtypes.fp4x2)
            qt = qt.view(*shape[:-1], shape[-1] // 2)
            del w
            if options.get("reference"):
                _REFERENCE_WEIGHTS[first] = _dequantized_mxfp4(qt, scale, shape)
            if (
                weights == "fp4"
                and path_name in ("a16w4", "a8w4")
                and not options.get("std_shuffle")
            ):
                # as -q 6 and -q 7 build them (tagging w1.gate_up_interleave); gate and
                # up interleaved for w1 with "interleave"
                gate_up = options.get("interleave", False) and first
                return shuffle_weight_a16w4(qt, 16, gate_up), shuffle_scale_a16w4(
                    scale, E, gate_up
                )
            if weights == "fp4":
                qt = shuffle_weight(qt, layout=(16, 16))
            return qt, fp4_utils.e8m0_shuffle(scale)
        if quant_type == QuantType.per_Tensor:
            qt, scale = aiter.pertoken_quant(w.view(E, -1), quant_dtype=q_dtype)
        elif quant_type == QuantType.per_Token:
            qt, scale = aiter.pertoken_quant(w, quant_dtype=q_dtype)
        elif quant_type == QuantType.per_128x128:
            qt, scale = _per_128x128_quant(w, dtypes.fp8)
        else:
            qt, scale = w, None
        qt = qt.view(shape)
        del w
        if options.get("reference"):
            _REFERENCE_WEIGHTS[first] = _dequantized(qt, scale, quant_type)
        return shuffle_weight(qt, layout=(16, 16)), scale

    w1_qt, w1_scale = weight(
        (E, inter_dim * (1 if options.get("g1u0") else 2), model_dim), True
    )
    w2_qt, w2_scale = weight((E, model_dim, inter_dim), False)
    global_E = 2 * E if ep else E
    score = torch.randn((token, global_E), dtype=dtype, device=device)
    topk_weight, topk_ids = fused_topk(hidden, score, topk, True)
    expert_mask = None
    if ep:
        expert_mask = torch.zeros(global_E, dtype=dtypes.i32, device=device)
        expert_mask[:E] = 1
    call = {
        "hidden_states": hidden,
        "w1": w1_qt,
        "w2": w2_qt,
        "topk_weight": topk_weight,
        "topk_ids": topk_ids,
        "expert_mask": expert_mask,
        "activation": ActivationType.__members__[act],
        "quant_type": quant_type,
        "doweight_stage1": doweight,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
    }
    if options.get("q_a") in ("fp4", "fp8", "bf16"):
        call["quant_dtype_a"] = {
            "fp4": dtypes.fp4x2,
            "fp8": dtypes.fp8,
            "bf16": dtypes.bf16,
        }[options["q_a"]]
    if options.get("bias"):
        # op_tests/test_moe_2stage.py: in [-1, 1], passed as fp32.
        call["bias1"] = torch.randn((E, inter_dim * 2), device=device).clamp(-1, 1)
        call["bias2"] = torch.randn((E, model_dim), device=device).clamp(-1, 1)
    if "swiglu_limit" in options:
        call["swiglu_limit"] = options["swiglu_limit"]
    if options.get("deterministic"):
        call["deterministic"] = True
    if options.get("interleave"):
        call["gate_mode"] = "interleave"
    if variant is not None:
        _VARIANTS[variant](call)
    return call


def _a1_scale(call):
    import aiter
    from aiter import QuantType, dtypes

    quant = aiter.get_torch_quant(QuantType.per_Tensor)
    return quant(call["hidden_states"], quant_dtype=dtypes.fp8)


def _set_a1_scale(call):
    call["a1_scale"] = _a1_scale(call)[1]


def _set_a1_a2_scales(call):
    import torch

    _set_a1_scale(call)
    # The GEMM1 outputs stay near 1 (the weights are scaled by 1/sqrt(K)); a fixed
    # scale that keeps them inside the fp8 range.
    call["a2_scale"] = torch.full((1,), 8 / 224, dtype=torch.float32, device="cuda")


def _set_fp8_input(call):
    hidden = call["hidden_states"]
    call["dtype"] = hidden.dtype
    call["hidden_states"], call["a1_scale"] = _a1_scale(call)


def _set_num_local_tokens(call):
    import torch

    token = call["hidden_states"].shape[0]
    call["num_local_tokens"] = torch.tensor(
        [token - token // 4], dtype=torch.int32, device="cuda"
    )


def _set_output(call):
    import torch

    call["output"] = torch.empty_like(call["hidden_states"])


def _set_zero_route_weights(call):
    """Every other token keeps its first route only: the others weigh 0."""
    call["topk_weight"][::2, 1:] = 0


def _set_dropped_routes(call):
    """Every other token keeps its first route only: the others are dropped (-1)."""
    call["topk_ids"][::2, 1:] = -1


def _set_fp16_output(call):
    """An fp16 output of bf16 activations."""
    from aiter import dtypes

    call["dtype"] = dtypes.fp16


def _set_noncontiguous(call):
    import torch

    hidden = call["hidden_states"]
    wide = torch.zeros(
        (hidden.shape[0], 2 * hidden.shape[1]), dtype=hidden.dtype, device="cuda"
    )
    wide[:, : hidden.shape[1]] = hidden
    call["hidden_states"] = wide[:, : hidden.shape[1]]


def _set_strided_routes(call):
    import torch

    for name in ("topk_ids", "topk_weight"):
        t = call[name]
        wide = torch.zeros((t.shape[0], 2 * t.shape[1]), dtype=t.dtype, device="cuda")
        wide[:, : t.shape[1]] = t
        call[name] = wide[:, : t.shape[1]]


def _set_num_local_tokens_fp8_input(call):
    _set_fp8_input(call)
    _set_num_local_tokens(call)


def _set_mx_input(call):
    """The activations quantized to the call's per-1x32 format (fp8 for fp8
    `quant_dtype_a` or weights, else fp4) with their e8m0 scales as `a1_scale`, as a
    quantizing dispatch emits them."""
    from aiter import dtypes

    _quantize_input(call, dtypes.fp8 in (call.get("quant_dtype_a"), call["w1"].dtype))


def _set_fhmoe_mx_input(call):
    """`_set_mx_input` for FHMoE: the format `fhmoe_` picks from the gate layout (fp8
    interleaved, fp4 separated)."""
    from aiter.ops.flydsl.moe_common import GateMode

    _quantize_input(call, GateMode(call["gate_mode"]) == GateMode.INTERLEAVE)


def _quantize_input(call, fp8):
    from aiter import dtypes
    from aiter.ops.quant import per_1x32_mx_quant_hip

    hidden = call["hidden_states"]
    call["dtype"] = hidden.dtype
    if fp8:
        quantized = per_1x32_mx_quant_hip(
            hidden, quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
        )
    else:
        quantized = per_1x32_mx_quant_hip(hidden, quant_dtype=dtypes.fp4x2)
    call["hidden_states"], call["a1_scale"] = quantized


def _make_nvfp4_call(case):
    """NVFP4 inputs as op_tests/test_moe_nvfp4.py builds them (`_weights`, `_fused_args`:
    random E2M1 bytes, E4M3 scales of 1.875 to 448, global scales near 2e-4), routed
    as `_make_call` routes; then the case's options and variant."""
    import torch

    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_topk
    from aiter.ops.shuffle import shuffle_scale_nvfp4_moe, shuffle_weight

    token, model_dim, inter_dim, E, topk, act, doweight, out, ep, _, options = (
        case + ({},) if len(case) == 10 else case
    )
    variant = options.get("variant")
    seed = token * 7919 + model_dim + inter_dim + E + topk
    torch.manual_seed(seed)
    dtype = {"bf16": dtypes.bf16, "fp16": dtypes.fp16}[out]
    device = "cuda"
    g = torch.Generator(device=device).manual_seed(seed)

    def u8(lo, hi, *shape):
        t = torch.randint(lo, hi, shape, generator=g, device=device, dtype=torch.int32)
        return t.to(torch.uint8)

    def weight(n, k):
        values, scales = u8(0, 256, E, n, k // 2), u8(0x3F, 0x7F, E, n, k // 16)
        return (
            shuffle_weight(values.view(dtypes.fp4x2), (16, 32)),
            shuffle_scale_nvfp4_moe(scales.view(torch.float8_e4m3fn)),
        )

    w1, w1_scale = weight(2 * inter_dim, model_dim)
    w2, w2_scale = weight(model_dim, inter_dim)
    global_scales = [
        (torch.rand(*shape, generator=g, device=device) * 0.5 + 0.5) * 2e-4
        for shape in ((E, 2), (E,))
    ]
    hidden = torch.randn((token, model_dim), dtype=dtype, device=device)
    global_E = 2 * E if ep else E
    score = torch.randn((token, global_E), dtype=dtype, device=device)
    topk_weight, topk_ids = fused_topk(hidden, score, topk, True)
    expert_mask = None
    if ep:
        expert_mask = torch.zeros(global_E, dtype=dtypes.i32, device=device)
        expert_mask[:E] = 1
    call = {
        "hidden_states": hidden,
        "w1": w1,
        "w2": w2,
        "topk_weight": topk_weight,
        "topk_ids": topk_ids,
        "expert_mask": expert_mask,
        "activation": ActivationType.__members__[act],
        "quant_type": QuantType.__members__[options.get("quant_type", "No")],
        "doweight_stage1": doweight,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "w1_global_scale": global_scales[0],
        "w2_global_scale": global_scales[1],
    }
    if options.get("q_a") == "fp8":
        call["quant_dtype_a"] = dtypes.fp8
    if options.get("bias"):
        call["bias1"] = torch.randn((E, inter_dim * 2), device=device).clamp(-1, 1)
        call["bias2"] = torch.randn((E, model_dim), device=device).clamp(-1, 1)
    if "swiglu_limit" in options:
        call["swiglu_limit"] = options["swiglu_limit"]
    if variant is not None:
        _VARIANTS[variant](call)
    return call


_VARIANTS = {
    "a1_scale": _set_a1_scale,
    "a1_a2_scales": _set_a1_a2_scales,
    "fp8_input": _set_fp8_input,
    "num_local_tokens": _set_num_local_tokens,
    "num_local_tokens_fp8_input": _set_num_local_tokens_fp8_input,
    "mx_input": _set_mx_input,
    "output": _set_output,
    "noncontiguous": _set_noncontiguous,
    "strided_routes": _set_strided_routes,
    "zero_route_weights": _set_zero_route_weights,
    "dropped_routes": _set_dropped_routes,
    "block_m_32": lambda call: call.update(block_size_M=32),
    "block_m_128": lambda call: call.update(block_size_M=128),
    "swiglu_limit_0": lambda call: call.update(swiglu_limit=0.0),
    "swiglu_limit_inf": lambda call: call.update(swiglu_limit=float("inf")),
    "pads": lambda call: call.update(hidden_pad=128, intermediate_pad=128),
    # SiTUv2's parameters, which every other activation ignores.
    "situ_params": lambda call: call.update(beta=2.0, linear_beta=0.5),
    "fp16_output": _set_fp16_output,
}
# Variants legacy raises on, per path: v2 must run them and raise the same error. The
# per-tensor 2-stage path quantizes before GEMM2 (and before GEMM1 from bf16) with
# `per_tensor_quant_hip`, which takes no row count.
_RAISES = {
    (
        "a8w8_pt",
        "num_local_tokens",
    ): "num_rows is not supported for per_tensor_quant_hip",
    ("a8w8_pt", "num_local_tokens_fp8_input"): (
        "num_rows is not supported for per_tensor_quant_hip"
    ),
}
# Legacy modules that never build: CK 2-stage MX fp8 x fp8/fp4 per_1x32 (todo 5.20) and
# 1x128 Swiglu (5.62). A case that raises after any other failed build is a problem: a
# broken toolchain would otherwise make both sides raise the same error and pass every
# case.
_KNOWN_BUILD_FAILS = re.compile(
    r"module_moe_ck2stages_(abi\d+_)?f8_(f8|fp4x2)_preshuffle_on_b16_"
    r"(\w+_per_1x32|swiglu_per_1x128)_"
)


_FHMOE_WEIGHTS = {}


def _make_fhmoe_call(case):
    """Inputs as op_tests/test_fhmoe.py builds them: routed MXFP4 ("fp4") or MXFP8
    ("mxfp8") weights and the FP8 shared expert as the last of the `E` rows, `topk`
    routed experts per token plus the shared one, `swiglu_limit` 10."""
    import torch

    from aiter.ops.flydsl.moe_common import GateMode

    sys.path.insert(0, str(_REPO / "op_tests"))
    import test_fhmoe

    token, model_dim, inter_dim, E, topk, act, doweight, out, ep, weights, *rest = case
    options = rest[0] if rest else {}
    assert (act, doweight, out, ep) == ("Silu", False, "bf16", False), case
    profile = test_fhmoe._Profile(model_dim, inter_dim, inter_dim, E, topk)
    interleave = options.get("interleave", True)
    built = (profile, interleave, weights)
    if built not in _FHMOE_WEIGHTS:
        _FHMOE_WEIGHTS.clear()  # one set at a time: the GPU may be shared
        torch.cuda.empty_cache()
        _FHMOE_WEIGHTS[built] = test_fhmoe._build_weights(
            profile, interleave, routed_mxfp8=weights == "mxfp8"
        )
    w = _FHMOE_WEIGHTS[built]
    hidden, _, _, all_weight, all_ids = test_fhmoe._route_inputs(
        profile, token, w.routed_w1.device, w.routed_expert_ids
    )
    gate_mode = GateMode.INTERLEAVE if interleave else GateMode.SEPARATED
    call = {
        "hidden_states": hidden,
        "w1": w.routed_w1,
        "w2": w.routed_w2,
        "topk_weight": all_weight,
        "topk_ids": all_ids,
        **test_fhmoe._common_kwargs(profile, w.routed_s1, w.routed_s2, gate_mode),
        "shared_w1": w.shared_w1,
        "shared_w2": w.shared_w2,
        "shared_w1_scale": w.shared_s1,
        "shared_w2_scale": w.shared_s2,
        "shared_expert_id": profile.shared_id,
    }
    for name in ("clamp_shared", "block_size_M"):
        if name in options:
            call[name] = options[name]
    variant = options.get("variant")
    if variant is not None:
        {**_VARIANTS, "mx_input": _set_fhmoe_mx_input}[variant](call)
    return call


def _synth_rows(path_name, table_file, gfx, cu_num, limit):
    """The table: (gfx, cu_num)'s own rows plus `path_name`'s gfx942 CK rows rewritten
    for it (own rows win on a shared key); the case tuples of a sample of the latter."""
    import pandas as pd

    from aiter.moev2.dispatch import kernel_names

    q_type, w_dtype = _ROWS[path_name]
    df = pd.read_csv(table_file)
    src = df[
        (df["gfx"] == "gfx942")
        & (df["cu_num"] == 80)
        & (df["q_type"] == q_type)
        & (df["q_dtype_w"].str.contains(w_dtype))
        & (df["run_1stage"] == 0)
        & (df["use_g1u1"] == 1)
    ].copy()

    def portable(name):
        parsed = kernel_names.try_parse(name)
        return parsed is None or parsed.family == kernel_names.CK2STAGES

    keep = src["kernelName1"].map(portable).astype(bool)
    src = src[keep & src["kernelName2"].map(portable).astype(bool)]
    src["gfx"], src["cu_num"] = gfx, cu_num
    if w_dtype == "float8":
        fp8 = "torch.float8_e4m3fn" if gfx == "gfx950" else "torch.float8_e4m3fnuz"
        src["q_dtype_a"] = src["q_dtype_w"] = fp8
    # Spread the sample over kernel families, block_m, ksplit and token counts.
    src = src.sort_values(["kernelName1", "block_m", "ksplit", "token"])
    step = max(1, len(src) // limit)
    sample = src.iloc[::step].head(limit)
    own = df[(df["gfx"] == gfx) & (df["cu_num"] == cu_num)]
    extra = df.iloc[:0]
    if path_name == "a8w8_blockscale":
        extra = _asm_blockscale_rows(df, gfx, cu_num)
    elif path_name == "a8w8_pt":
        extra = _asm_int8_rows(df, gfx, cu_num)
    elif path_name == "a8w8_ptok":
        extra = _asm_1stage_rows(df, gfx, cu_num)
    elif path_name in _FLYDSL_DOWEIGHT and path_name not in _A16W_MIX:
        extra = _flydsl_doweight_rows(own, path_name)
    sample = pd.concat([extra, sample])
    table = pd.concat([extra, own, src]).drop_duplicates(_KEY_COLUMNS)
    cases = []
    for r in sample.itertuples():
        act = str(r.act_type).split(".")[-1]
        out = "bf16" if "bfloat16" in str(r.dtype) else "fp16"
        case = (
            int(r.token), int(r.model_dim), int(r.inter_dim), int(r.expert),
            int(r.topk), act, bool(r.doweight_stage1), out, False, _weights(r),
        )  # fmt: skip
        if path_name in _FLYDSL_DOWEIGHT and str(r.kernelName1).startswith("flydsl_"):
            case = (*case[:9], *_FLYDSL_DOWEIGHT[path_name][2:])
        cases.append(case)
    return table, cases


def _weights(row):
    """The case weight format of a tuned row."""
    w = str(row.q_dtype_w)
    return "i8" if "int8" in w else "i4" if "uint32" in w or "int4" in w else "fp8"


# Per path: the rows' q_dtype_a and q_dtype_w, and the case's weight format and options.
_FLYDSL_DOWEIGHT = {
    "a4w4": ("float4", "float4", "fp4", {"q_a": "fp4"}),
    "a16w4": ("bfloat16", "float4", "fp4", {"q_a": "bf16"}),
    "a16wi4": ("bfloat16", "int4", "wi4", {}),
    "a8w4": ("float8", "float4", "fp4", {"q_a": "fp8"}),
    "mxfp8": ("float8", "float8", "mxfp8", {}),
}


# The a16w-mix stages give garbage with doweight on legacy (todo 5.70): copies of their
# rows do not repeat (a16wi4) or fault the device (a16w4), on legacy and v2 alike.
_A16W_MIX = ("a16w4", "a16wi4")


def _flydsl_doweight_rows(own, path_name):
    """`own`'s 2-stage rows of the path with a token-major FlyDSL stage 1 (fused quant or
    not) and a token-major FlyDSL, an Opus or a CK stage 2, copied with
    `doweight_stage1`: per activation, stage 1 kind and stage 2 family, the rows at the
    fewest and the median tokens. v2 declines the layout FlyDSL stage 2s with it, and
    CK-Tile stage 2 faults when stage 1 applies the weights (todo 5.5)."""
    q_a, q_w = _FLYDSL_DOWEIGHT[path_name][:2]
    rows = own[
        (own["q_type"] == "QuantType.per_1x32")
        & own["q_dtype_a"].str.contains(q_a)
        & own["q_dtype_w"].str.contains(q_w)
        & (own["run_1stage"] == 0)
        & (own["use_g1u1"] == 1)
        & (own["doweight_stage1"] == 0)
        & own["kernelName1"].str.startswith("flydsl_moe1_")
        & own["kernelName2"].str.startswith(
            ("flydsl_moe2_", "opus_moe2", "moe_ck2stages_gemm2_")
        )
        & ~own["kernelName2"].str.startswith("flydsl_moe2_layout_")
    ].copy()
    rows["doweight_stage1"] = 1
    fused = rows["kernelName1"].str.split("_t").str[-1].str.extract(r"(_fp[48])")[0]
    family = rows["kernelName2"].str.extract(
        r"^(moe_ck2stages|[a-z]+_moe2(?:_layout)?)"
    )[0]
    picked = []
    for _, group in rows.groupby([rows["act_type"], fused.fillna(""), family]):
        group = group.sort_values("token")
        picked += sorted({group.index[0], group.index[len(group) // 2]})
    return rows.loc[picked]


_KEY_COLUMNS = [
    "gfx", "cu_num", "token", "model_dim", "inter_dim", "expert", "topk", "act_type",
    "dtype", "q_dtype_a", "q_dtype_w", "q_type", "use_g1u1", "doweight_stage1",
]  # fmt: skip


def _asm_blockscale_rows(df, gfx, cu_num):
    """The arch's own 1x128 CK rows with stage 1 swapped for its ASM kernel of the same
    tile M: shipped ASM rows for this format exist for gfx942 only."""
    import pandas as pd

    if gfx == "gfx950":
        # Not on gfx950: there legacy's ASM 1x128 stage 1 does not repeat itself (fp8
        # rows and scales differ on every run, the output by up to ~0.2 at a peak of
        # 1.4), so no case could validate v2 on it, and no shipped gfx950 row or default
        # plan runs it (todo 5.128).
        return df.iloc[:0]
    listing = (
        _REPO / "hsa" / gfx / "fmoe_2stages"
        / "fmoe_stage1_bf16_pertokenFp8_blockscale_g1u1.csv"
    )  # fmt: skip
    if not listing.exists():
        return df.iloc[:0]
    kernels = pd.read_csv(listing)
    kernels = kernels[kernels["tile_n"] == 128]  # every 1x128 inter_dim fits
    by_tile_m = {m: min(g["knl_name"]) for m, g in kernels.groupby("tile_m")}
    own = df[
        (df["gfx"] == gfx)
        & (df["cu_num"] == cu_num)
        & (df["q_type"] == "QuantType.per_1x128")
        & (df["run_1stage"] == 0)
        & (df["use_g1u1"] == 1)
        & (df["doweight_stage1"] == 0)
        & (df["ksplit"] == 0)
        & df["kernelName1"].str.startswith("moe_ck2stages_gemm1_")
        & df["block_m"].isin(list(by_tile_m))
    ].copy()
    own["kernelName1"] = own["block_m"].map(by_tile_m)
    return own


def _asm_int8_rows(df, gfx, cu_num):
    """The gfx942 per-tensor int8 rows (ASM stage 1 + CK stage 2) whose ASM kernel the
    arch also ships, copied to it."""
    import pandas as pd

    listing = (
        _REPO / "hsa" / gfx / "fmoe_2stages" / "fmoe_stage1_bf16_pertokenInt8_g1u1.csv"
    )
    if not listing.exists():
        return df.iloc[:0]
    shipped = set(pd.read_csv(listing)["knl_name"])
    rows = df[
        (df["gfx"] == "gfx942")
        & (df["q_type"] == "QuantType.per_Tensor")
        & (df["q_dtype_w"] == "torch.int8")
        & (df["run_1stage"] == 0)
        & df["kernelName1"].isin(shipped)
    ].copy()
    rows["gfx"], rows["cu_num"] = gfx, cu_num
    return rows


def case_variant(case):
    """The `_VARIANTS` name a case applies, or None."""
    return case[10].get("variant") if len(case) > 10 else None


_1STAGE_SHAPES = ((32, 4096, 512, 64, 8), (256, 7168, 256, 256, 8))


def _asm_1stage_rows(df, gfx, cu_num):
    """Per-token 1-stage rows for the formats only a tuned row runs on the arch
    (`asm.FMOE_1STAGE_TUNED_KEYS`; no shipped table has them): a persistent kernel of
    the format's table at each of `_1STAGE_SHAPES`, the smallest `subGU_n` at the first,
    the largest at the second (the non-persistent 32x128 fp8 kernels give wrong results,
    todo 5.54)."""
    import pandas as pd
    import torch

    from aiter import QuantType
    from aiter.moev2.segments import asm

    fp8 = "torch.float8_e4m3fn" if gfx == "gfx950" else "torch.float8_e4m3fnuz"
    rows = []
    for key in sorted(asm.FMOE_1STAGE_TUNED_KEYS.get(gfx, ()), key=str):
        act, q_type, _out, q_a, _q_w, _g1u1, doweight = key
        if q_type != QuantType.per_Token:
            continue
        int8 = q_a == torch.int8
        name = act.name.lower()
        table = (
            _REPO / "hsa" / gfx / "fmoe" / name
            / f"fmoe_bf16_pertoken{'Int8' if int8 else 'Fp8'}_g1u1_{name}"
            f"{'_tkw1' if doweight else ''}.csv"
        )  # fmt: skip
        kernels = pd.read_csv(table)
        kernels = kernels[(kernels["ps"] == 1) & (kernels["smf"] == 0)]
        for i, (token, model_dim, inter_dim, expert, topk) in enumerate(_1STAGE_SHAPES):
            fits = kernels[inter_dim % kernels["subGU_n"] == 0].sort_values("subGU_n")
            row = dict.fromkeys(df.columns)
            row.update(
                gfx=gfx, cu_num=cu_num, token=token, model_dim=model_dim,
                inter_dim=inter_dim, expert=expert, topk=topk,
                act_type=f"ActivationType.{act.name}", dtype="torch.bfloat16",
                q_dtype_a="torch.int8" if int8 else fp8,
                q_dtype_w="torch.int8" if int8 else fp8,
                q_type="QuantType.per_Token", use_g1u1=1,
                doweight_stage1=int(doweight), block_m=32, ksplit=0,
                kernelName1=fits["knl_name"].iloc[0 if i == 0 else -1], kernelName2="Null",
                run_1stage=1, xbf16=0, flat=0, nt=0,
            )  # fmt: skip
            rows.append({k: v for k, v in row.items() if k in df.columns})
    return pd.DataFrame(rows, columns=df.columns)


def cases(path_name, synth_cases=(), gfx=None, cu_num=None, model=None):
    if model is not None:
        selected = _MODEL_CASES.get(model, {}).get(path_name)
        if not selected:
            raise SystemExit(f"no GPU cases of model {model} for path {path_name}")
        return list(selected)
    if path_name not in _CASES:
        raise SystemExit(f"no GPU cases for path {path_name}")
    selected = list(_CASES[path_name])
    selected += _ARCH_CASES.get((path_name, gfx, cu_num), ())
    return selected + list(synth_cases)


def _clear_dispatch_caches():
    import aiter.fhmoe as legacy_fhmoe
    import aiter.fused_moe as fm
    from aiter.moev2.migration import (
        a4w4,
        a8w4,
        a8w8_blockscale,
        a8w8_pt,
        a8w8_ptok,
        a16w4,
        a16w16,
        a16wi4,
        fhmoe,
        mxfp8,
        nvfp4,
    )
    from moe_dispatch.differential import forget_untuned_reports

    fm.get_2stage_cfgs.cache_clear()
    paths = (
        a8w8_pt,
        a16w16,
        a8w8_ptok,
        a8w8_blockscale,
        a4w4,
        a16w4,
        a16wi4,
        a8w4,
        mxfp8,
        nvfp4,
        fhmoe,
    )
    for path in paths:
        for cache in (path.LOCAL.dispatch, path.LOCAL.resolve, path.LOCAL.relookup):
            cache.cache_clear()
    # The FHMoE capability checks resolve and log their token buckets once.
    for module in (legacy_fhmoe, fhmoe):
        module._supports_dsv4_i384_fhmoe_config.cache_clear()
        module._supports_mxfp8_fhmoe_config.cache_clear()
    forget_untuned_reports()
    # The NVFP4 MoE logs a key without a tuned row once per process.
    moe_nvfp4 = sys.modules.get("aiter.ops.moe_nvfp4")
    if moe_nvfp4 is not None:
        moe_nvfp4._WARNED.clear()


def _raised(fn):
    import torch

    try:
        fn()
    except torch.OutOfMemoryError:
        raise  # the case is skipped, not compared
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def _v2_outcome(path_name, call):
    """What the path did with `call`: "not claimed", "declined", "raised" or "ran"."""
    import dataclasses

    import aiter.fused_moe as fm
    from aiter.moev2 import paths
    from moe_dispatch.differential import moev2_mode

    path = paths.registered()[path_name]
    outcome = ["not claimed"]

    def run(c):
        outcome[0] = "raised"
        out = path.run(c)
        outcome[0] = "declined" if out is paths.DECLINED else "ran"
        return out

    paths._REGISTRY[path_name] = dataclasses.replace(path, run=run)
    try:
        with moev2_mode(path_name):
            _raised(lambda: fm.fused_moe(**call))
    finally:
        paths._REGISTRY[path_name] = path
        paths.reload()
    return outcome[0]


# Cases where legacy and v2 raised the same error: only the errors were compared.
_BOTH_RAISE = []

# More runs of a failing case before it counts as failed (see the module docstring).
_RERUNS = 2


def _why_not(path_name, case):
    """Why `path_name` does not claim `case`, or None if it does."""
    from aiter.moev2 import paths
    from moe_dispatch.differential import entry_call

    path = paths.registered()[path_name]
    call = entry_call(path, _make_call(path_name, case))
    if path.claims(call):
        return None
    return (path.why_not(call) if path.why_not else None) or "not claimed"


def run_case(path_name, case):
    """Return a problem string, or None when legacy and v2 agree."""
    env = case[10].get("env", {}) if len(case) > 10 else {}
    with mock.patch.dict(os.environ, env):
        return _run_case(path_name, case)


def run_staged_case(path_name, case, config_shape=None, per_slot=False):
    """`run_case` for the call of `case` through the public two-stage API, with
    `config_shape` (`differential.run_staged_differential`, which `per_slot` takes):
    a problem string, or None when legacy and v2 log the same lines and agree, or
    raise the same error."""
    env = case[10].get("env", {}) if len(case) > 10 else {}
    with mock.patch.dict(os.environ, env):
        return _run_staged_case(path_name, case, config_shape, per_slot)


def _run_staged_case(path_name, case, config_shape, per_slot):
    import torch

    import aiter.fused_moe as fm
    from moe_dispatch.differential import (
        _as_v2_logs,
        captured_logs,
        moev2_mode,
        run_staged_differential,
        staged_args,
    )

    call = _make_call(path_name, case)
    prepare = staged_args(call, config_shape)
    if prepare is None:
        return f"{case}: fused_moe_prepare_stage2 does not take the call"

    def staged():
        fm.fused_moe_run_stage2(fm.fused_moe_prepare_stage2(**prepare))

    def clear():
        _clear_dispatch_caches()
        fm._staged_2stage_cfgs.cache_clear()

    clear()
    with moev2_mode("off"), captured_logs():
        _raised(staged)  # warm-up: JIT logs here
    torch.cuda.synchronize()
    clear()
    with moev2_mode("off"), captured_logs() as legacy_logs:
        legacy_error = _raised(staged)
    clear()
    with moev2_mode(path_name), captured_logs() as v2_logs:
        v2_error = _raised(staged)
    if _without_build_output(_as_v2_logs(legacy_logs)) != _without_build_output(
        v2_logs
    ):
        return (
            f"{case}: log lines differ\n    legacy: {legacy_logs}\n"
            f"    v2:     {v2_logs}"
        )
    if legacy_error or v2_error:
        if legacy_error != v2_error:
            return f"{case}: legacy raises {legacy_error}; v2 raises {v2_error}"
        print(f"     both raise: {legacy_error[:160]}")
        return None
    clear()
    try:
        run_staged_differential(path_name, call, config_shape, per_slot)
    except AssertionError as exc:
        return f"{case}: {exc}"
    return None


def _without_build_output(logs):
    """A JIT build that fails is retried on every call, so its log is in both runs, not
    only in the warm-up: compared by module, not by its time or compiler output (in
    the order ninja ran the jobs)."""
    stable = []
    for level, msg in logs:
        failed = re.search(r"failed jit build \[\w+\]", msg)
        stable.append(
            (level, failed.group(0) if failed else re.sub(r"cost [\d.]+s", "", msg))
        )
    return stable


# What `tuned.read_table` logs on reading a legacy tuned table.
_TABLE_READ = re.compile(r"^\[fused_moe\] duplicate tuned rows ")


def _comparable(logs):
    """`_without_build_output` of `logs` without the lines a tuned-table read logs:
    legacy reads its table once per process, v2 again after every
    `tuned.clear_cache()`, which `get_2stage_cfgs.cache_clear()` (each
    `_clear_dispatch_caches`) runs, so only v2's read falls in the compared run."""
    return [
        line for line in _without_build_output(logs) if not _TABLE_READ.match(line[1])
    ]


def _run_case(path_name, case):
    import torch

    import aiter.fused_moe as fm
    from moe_dispatch.differential import (
        _as_v2_logs,
        captured_logs,
        moev2_mode,
        run_differential,
    )

    call = _make_call(path_name, case)
    options = case[10] if len(case) > 10 else {}
    if options.get("reference"):
        return _reference_case(path_name, case, call)
    if options.get("declined"):
        _clear_dispatch_caches()
        outcome = _v2_outcome(path_name, call)
        return (
            None if outcome == "declined" else f"{case}: expected a decline; {outcome}"
        )
    _clear_dispatch_caches()
    with moev2_mode("off"), captured_logs():
        legacy_error = _raised(lambda: fm.fused_moe(**call))  # warm-up: JIT logs here
    torch.cuda.synchronize()
    _clear_dispatch_caches()
    with moev2_mode("off"), captured_logs() as legacy_logs:
        legacy_error = _raised(lambda: fm.fused_moe(**call))
    _clear_dispatch_caches()
    with moev2_mode(path_name), captured_logs() as v2_logs:
        v2_error = _raised(lambda: fm.fused_moe(**call))
    if _comparable(_as_v2_logs(legacy_logs)) != _comparable(v2_logs):
        return f"{case}: log lines differ\n    legacy: {legacy_logs}\n    v2:     {v2_logs}"
    left = case[10].get("legacy") if len(case) > 10 else None
    if left is not None:
        why = _why_not(path_name, case)
        if why is None or not why.startswith(left):
            return f"{case}: expected {path_name} to leave it to legacy ({left}...), got {why}"
        if legacy_error != v2_error:
            return f"{case}: legacy raises {legacy_error}; v2 raises {v2_error}"
        print(f"     left to legacy ({why}): {legacy_error or 'runs'}"[:200])
        return None
    expected = _RAISES.get((path_name, case_variant(case)))
    if expected is not None and not (v2_error and expected in v2_error):
        return (
            f"{case}: expected both to raise {expected!r}; "
            f"legacy raises {legacy_error}; v2 raises {v2_error}"
        )
    if legacy_error or v2_error:
        if legacy_error != v2_error:
            return f"{case}: legacy raises {legacy_error}; v2 raises {v2_error}"
        _clear_dispatch_caches()
        outcome = _v2_outcome(path_name, call)
        allowed = ("raised",) if expected is not None else ("raised", "declined")
        if outcome not in allowed:
            return f"{case}: both raise {legacy_error}, but v2 {outcome}"
        builds = {
            m.group(1)
            for _, msg in legacy_logs + v2_logs
            if (m := re.search(r"failed jit build \[(\w+)\]", msg))
        }
        unknown = sorted(b for b in builds if not _KNOWN_BUILD_FAILS.match(b))
        if unknown:
            return f"{case}: both raise after a failed JIT build of {unknown}"
        _BOTH_RAISE.append((case, bool(builds)))
        print(f"     both raise (v2 {outcome}): {legacy_error[:160]}")
        return None
    try:
        run_differential(path_name, call)
    except torch.OutOfMemoryError:
        raise
    except AssertionError as exc:
        return f"{case}: {exc}"
    except Exception as exc:  # noqa: BLE001
        return f"{case}: the comparison raised {type(exc).__name__}: {exc}"
    return None


def _child(args):
    import torch

    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
    from moe_dispatch.differential import may_be_legacy_noise

    synth_table = os.environ.get("_MOEV2_SYNTH_TABLE")
    if synth_table:
        from aiter.jit.core import AITER_CONFIGS
        from moe_dispatch import arch_sim

        fhmoe = AITER_CONFIGS.AITER_CONFIG_FHMOE_FILE
        arch_sim.use_legacy_tables({"fmoe": synth_table})
        os.environ["AITER_MOEV2_TUNED_TABLE"] = os.pathsep.join((synth_table, fhmoe))
        os.environ["AITER_MOEV2_TUNED_TABLE_MODE"] = "replace"
    synth_cases = [
        tuple(c) for c in json.loads(os.environ.get("_MOEV2_SYNTH_CASES", "[]"))
    ]
    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    whys = [_why_not(args.path, case) for case in synth_cases]
    unclaimed = [(case, why) for case, why in zip(synth_cases, whys) if why]
    if unclaimed:
        print(f"dropped {len(unclaimed)} synthesized cases {args.path} does not claim:")
        for case, why in unclaimed:
            print(f"  {case}: {why}")
    synth_cases = [case for case, why in zip(synth_cases, whys) if not why]
    if args.model_key:
        from aiter.jit.core import AITER_CONFIGS

        AITER_CONFIGS.set_model_key(args.model_key)
        print(f"model key {args.model_key}")
    todo = cases(args.path, synth_cases, gfx=gfx, cu_num=cu_num, model=args.model_key)
    print(f"{gfx} cu{cu_num} torch {torch.__version__}: {len(todo)} cases")
    problems, skipped, flaky = [], [], []
    for case in todo:
        failures, oom = [], False
        try:
            problem = run_case(args.path, case)
            while problem and may_be_legacy_noise(problem) and len(failures) < _RERUNS:
                failures.append(problem)
                torch.cuda.empty_cache()
                problem = run_case(args.path, case)
        except torch.OutOfMemoryError:
            if failures:
                problem = failures.pop()
            else:
                # The GPU may be shared; a case that does not fit is reported, not
                # compared.
                problem, oom = None, True
                skipped.append(case)
        torch.cuda.empty_cache()
        if failures and not problem and not oom:
            flaky.append((case, len(failures), failures[0]))
        raised = bool(_BOTH_RAISE) and _BOTH_RAISE[-1][0] is case
        status = (
            "SKIP"
            if oom
            else (
                "FAIL"
                if problem
                else "FLKY" if failures else "RAIS" if raised else "ok  "
            )
        )
        print(f"{status} {case}", flush=True)
        if problem:
            problems.append(f"{problem} (failed all {len(failures) + 1} runs)")
    for line in problems:
        print("  " + line)
    if skipped:
        print(f"{len(skipped)} cases not compared (out of GPU memory): rerun them")
    if flaky:
        print(
            f"WARNING: {len(flaky)} cases failed, then passed on a rerun (legacy kernels "
            "that are not repeatable, todo 5.128; v2 runs the same kernels):"
        )
        for case, n, first in flaky:
            print(f"  {case}: {n} failed run(s), the first: {first}")
    if _BOTH_RAISE:
        builds = [case for case, build_failed in _BOTH_RAISE if build_failed]
        print(
            f"{len(_BOTH_RAISE)} of {len(todo)} cases raise the same error on both "
            f"(errors compared, outputs not), {len(builds)} after a known failed JIT "
            "build (_KNOWN_BUILD_FAILS)"
        )
    print(f"{len(problems)} problems")
    return 1 if problems or skipped else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", required=True)
    parser.add_argument("--synth-table", action="store_true")
    parser.add_argument("--synth-limit", type=int, default=48)
    parser.add_argument(
        "--model-key",
        help="run the path's cases of this model's overlay, its key set for both",
    )
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.model_key and args.synth_table:
        parser.error(
            "--model-key reads the shipped tables; --synth-table replaces them"
        )
    # `tests` so `moe_dispatch` imports, and the repository root so `aiter` is
    # this checkout rather than an installed copy, even one earlier on the path.
    front = [str(_HERE.parent), str(_HERE.parents[1])]
    sys.path[:] = front + [p for p in sys.path if p not in front]
    os.environ.setdefault("AITER_MOEV2_CALL_CACHE", "check")
    if args.path == "comm_fused":
        from moe_dispatch import comm_fused_differential

        return comm_fused_differential.main()
    if args.path == "mega_moe_gfx1250":
        print(
            "mega_moe_gfx1250: no multi-GPU gfx1250 differential yet; the CPU gate is "
            "tests/test_moev2_mega_moe_gfx1250.py"
        )
        return 1
    if args.path == "mega_moe_v2":
        sys.path.insert(0, str(_HERE.parent))
        from moe_dispatch import mega_moe_v2_differential

        return mega_moe_v2_differential.main()
    if args.path == "mega_moe_tp":
        sys.path.insert(0, str(_HERE.parent))
        from moe_dispatch import mega_moe_tp_differential

        return mega_moe_tp_differential.main()
    if args.path == "grouped_gfx1250":
        test = _HERE.parent / "test_moev2_grouped_gfx1250.py"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            f"{test}::test_gpu_outputs_match_legacy",
        ]
        return subprocess.run(cmd, cwd=_REPO, check=False).returncode
    if args.child or not args.synth_table:
        return _child(args)

    from aiter.jit.core import AITER_CONFIGS
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

    gfx, cu_num = get_gfx_runtime(), get_cu_num()
    rows, synth = _synth_rows(
        args.path, AITER_CONFIGS.AITER_CONFIG_FMOE_FILE, gfx, cu_num, args.synth_limit
    )
    table = pathlib.Path(tempfile.mkdtemp(prefix="moev2_gpu_")) / "tuned_fmoe.csv"
    rows.to_csv(table, index=False)
    print(f"synthesized {len(rows)} {args.path} rows for {gfx} cu{cu_num} in {table}")
    env = dict(
        os.environ, _MOEV2_SYNTH_TABLE=str(table), _MOEV2_SYNTH_CASES=json.dumps(synth)
    )
    cmd = [sys.executable, __file__, "--path", args.path, "--child"]
    return subprocess.run(cmd, env=env, cwd=_REPO, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
