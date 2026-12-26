# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Combined gfx1250 asm-kernel perf bench.

Imports the top-level @benchmark sweep fns from the aiter op_tests (which the
aiter-op-test skill keeps importable for exactly this kind of combination
testing) and runs each over its own shape axes.

Output discipline: combo-owned summaries and AITER child-UT summaries are
printed as human-readable tables by default. Pass ``--json`` to print
record-oriented JSON instead. Child JSON remains the validated transport format
between subprocess UTs and this driver; the driver renders it in the selected
output format. MORI EP keeps its external tool output. All the underlying noise
(per-config "calling ..." logs, JIT build output, aiter import banners,
pandas/torch/ROCTracer warnings, including C-level fd writes) is silenced via
os-level fd redirection while the kernels run.

Run from the aiter repo root so `op_tests/` siblings import cleanly:

    cd /app/aiter
    # Hardware-oriented single-op performance (no model-specific shape contract).
    python op_tests/bench_gfx1250_combo.py --perf                 # all perf ops
    python op_tests/bench_gfx1250_combo.py --perf --ops mha       # MHA
    python op_tests/bench_gfx1250_combo.py --perf --ops moe       # grouped MoE FC1/FC2 (a4w4 + a8w4)
    python op_tests/bench_gfx1250_combo.py --perf --ops gemm      # F4GEMM
    python op_tests/bench_gfx1250_combo.py --perf --ops f8gemm    # F8GEMM
    python op_tests/bench_gfx1250_combo.py --perf --ops mla_v4_decode  # MLA v4 decode
    python op_tests/bench_gfx1250_combo.py --perf --json          # machine-readable output

    # DeepSeek-V4 operators at the model shapes used by the DSv4 workload.
    python op_tests/bench_gfx1250_combo.py --dsv4                 # all DSv4 ops
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops moe       # grouped MoE FC1/FC2 (DSv4 a8w4)
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops a8w8_blockscale  # DSv4 FP8 linears
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops a16w16    # DSv4 BF16 linears
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops mla_v4_decode   # sparse MLA v4 decode
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops inverse_rope  # inverse RoPE + group quant
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops mla_v4_prefill  # MLA v4 prefill
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops mhc       # mHC fused RMSNorm
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops qk_norm   # QK norm + RoPE
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops score_qk  # FP8 paged MQA logits
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops score_qk_fp4  # MXFP4 paged MQA logits (OPUS)
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops mori_ep   # MORI EPv2 dispatch/combine
    python op_tests/bench_gfx1250_combo.py --dsv4 --ops mega_moe  # base + Mega, 4 GPUs

    # DeepSeek-V4.1-Flash operators, one rank of its DEP4 recipe (EP4 + DP attention).
    python op_tests/bench_gfx1250_combo.py --dsv41                # all DSv4.1 ops
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops moe      # grouped MoE FC1/FC2 (96 experts, a4w4)
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops mega_moe # Mega MoE, default and recipe env, 4 GPUs
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops mla_v4_decode   # sparse MLA, H64 bf16 + v41_fp4, DSpark draft
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops mla_v4_prefill  # same, prefill
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops score_qk_fp4  # MXFP4 paged MQA logits (OPUS):
                                                                  # ratio-2 full layers + candidate layers
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops topk     # indexer top-512, stable, indices only
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops a8w8_blockscale  # MXFP8 linears (32x32 e8m0)
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops a8w8_bmm # attention wo_a, grouped MXFP8
    python op_tests/bench_gfx1250_combo.py --dsv41 --ops a16w16   # BF16 GEMMs: router, indexer,
                                                                  # compressor, lm_heads

    # DeepSeek-R1 MLPerf operators, one rank of TP4 + DP attention + EP4.
    python op_tests/bench_gfx1250_combo.py --dsr1                 # all DSR1 ops
    python op_tests/bench_gfx1250_combo.py --dsr1 --ops moe       # MoE FC1/FC2 (a4w4, shared expert fused)
    python op_tests/bench_gfx1250_combo.py --dsr1 --ops mla_decode   # MLA decode (QH128 page64 kv-shuffled fp8)
    python op_tests/bench_gfx1250_combo.py --dsr1 --ops mla_prefill  # MLA prefill (varlen FMHA D192x128)

Environment
-----------

One variable, applied to every op that sweeps a token count:

    AITER_BENCH_TOKENS=1,128,512 python op_tests/bench_gfx1250_combo.py --dsv4

Leave it unset and every op runs the default in this file, which is the tested
configuration -- the shapes below are what the suites are expected to pass on.
Set it and it wins everywhere, with no second-guessing: an explicit request is
the caller's to make, including for shapes an op is known to fail.

The defaults are not one list, because a single token count does not mean the
same thing to every op:

    mla_v4_decode   1..1024. Decode carries one token per sequence, so the
                    axis is really the batch, and 65536 is not a shape the
                    model runs.
    inverse_rope    1..16384. The axis is -s at fixed TP1/TP4 shapes
                    -b 128,16 32,4, and 65536 faults -- in the triton reference
                    the UT compares against, not in the kernel under test.
    mega_moe        1..2048 plus 16384 and 65536. The 65536 tier is expected to
                    expose the current cco symmetric-arena limit; see
                    _MEGA_MOE_TOKENS.
    a8w8_blockscale 256..65536. M=256/512 cover DSv4 decode batches;
                    smaller M stays out because of a UT bug; see DSV4_OPS.
    mla_v4_prefill  1024..16384, the DSv4 prefill chunk. 65536 faults; see
                    _MLA_PREFILL_TOKENS.
    score_qk_fp4    decode: a few batch tiers a suite at 16K / 64K / 128K
                    contexts; prefill: 16384 rows as a batch of 1..8 sequences
                    at 16K..128K contexts, which does not follow the variable.
                    See _SCORE_QK_FP4_SUITES.
    --dsv41 GEMMs,  tokens/rank: decode steps of 1, 8, 16, 32, 64, 96, 112,
    moe, mega_moe   128, 256 and 512 sequences x 6 DSpark rows plus a lone
                    token (1, 6, 48 .. 3072), and prefill 4096/8192/16384. The
                    LM heads take those sequences instead and ignore the
                    variable. See _DSV41_DECODE_SEQS, _DSV41_STEP_TOKENS,
                    _DSV41_A16W16.
    --dsv41         decode: the decode steps above, at every KV pool
    mla_v4_*        (512..65536 rows) for 8 / 112 / 512 sequences and at
                    4K/16K/64K rows for the rest; see _DSV41_MLA_DECODE_FULL.
                    Prefill: powers of 2 up to 16384 plus 384/768/1536 at every
                    pool. See _DSV41_TOKENS, _DSV41_MLA_POOLS.
                    The DSpark draft decode case takes ATOM's capture ladder
                    (1..8, 16..512) x 5 rows instead and runs in-process; see
                    _DSV41_DRAFT_SEQS.
    --dsv41 topk,   decode: the decode sequences above (rows = seqs x 6);
    score_qk_fp4    prefill as for mla_v4_prefill / score_qk_fp4.
    --dsr1 moe,     per-GPU decode batch up to 16384, plus 1536, the recipe's
    mla_decode      max_num_seqs; MoE starts at 4, MLA decode at 1. See
                    _DSR1_MOE_BATCH and _DSR1_BATCH.
    mla_prefill     1024..16384 tokens per step; see _DSR1_MLA_PREFILL_TOKENS.
                    The per-sequence length sweep is fixed in the source.

With the variable unset, the child-UT ops (score_qk, a8w8_blockscale) pass no
shape flag at all, so each UT sweeps the range its owner maintains. The
in-process ops (moe, a16w16, mha, mla_v4_prefill) iterate shapes here and take
their default from the module.

Other variables:

    ENABLE_CK=0                        set before importing aiter; the module
                                       already setdefault()s it.
    GPU_ARCHS / CU_NUM                 detected once here and exported to every
                                       child, so no child runs rocminfo. Four
                                       ranks starting at once contend for
                                       rocminfo's rocm_smi mutex and a rank can
                                       lose it outright -- see _pin_arch. Set
                                       either yourself and yours wins.

Optional GPU telemetry replays each already-prepared benchmark case in its own
sampling window, after its normal latency measurement:

    python op_tests/bench_gfx1250_combo.py --dsv4 \
      --smi-monitor --smi-device 0 --smi-interval 0.05 --smi-duration 1.0

Input initialization, compilation, correctness and warmup are outside the SMI
window. The monitor privately loads ROCm's unpackaged ``amdsmi`` binding from
``/opt/rocm/share/amd_smi`` when needed, without changing combo's environment,
and prints a case-tagged min/mean/median/max table for clocks, power,
temperature, activity and VRAM.
``mega_moe`` has every rank monitor its local GPU around synchronized graph
replays, then gathers the four summaries to rank 0. ``mori_ep`` instead wraps
each complete torchrun invocation with one outer-process monitor: it adds no
replay, but its samples intentionally include setup, warmup and the timed sweep.

Supported operator inputs can be overridden consistently with:

    --data-init zero|constant|uniform|norm [more ...]
    --scale-init zero|constant|uniform|norm|auto|pow2_binomial [more ...]
    --seed N

Operators whose underlying UT has no configurable initializer print an explicit
notice when these flags are supplied; the setting is never silently claimed.
The current passthrough matrix is:

    DATA + SCALE + seed   moe, gemm, f8gemm, a8w8_blockscale
    DATA + seed           a16w16, mega_moe, mori_ep, mhc, qk_norm,
                          inverse_rope, score_qk, mla_v4_decode, mla_v4_prefill
    DATA mapping only     mha (norm -> randn, constant -> const0.25)
    none                  score_qk_fp4 (its UT draws its own inputs)

``--scale-init`` is reported as not applicable for operators without a scale
operand.

mega_moe at tokens/rank=65536 has previously failed in setup(), asking 7.5 GB
for cco's VMM arena against a 4 GiB default. MORI_SHMEM_HEAP_SIZE does not reach
that arena (see run_mega_moe), so exporting it changes nothing -- and exporting
it sweep-wide takes the machine down, because that heap is preallocated per
rank for every case. The tier is included to expose the limit; fixing it means
passing per_rank_vmm at Communicator.init().

Failures do not stop the sweep: a case that aborts is recorded and the run
moves to the next one, with a "N failed, M ops selected" list at the end and a
non-zero exit code. A GPU fault inside this process is the exception -- it
takes the interpreter down and no handler runs, which is why the child-UT ops
are the ones that survive their own crashes.

``--ops`` accepts any op, including one held out of a suite's defaults because
it is broken on the current arch, so it can be re-checked on a newer image.

The ``mori_ep`` op runs the EPv2 benchmark script from
``${MORI:-/app/mori}``, but imports the installed Mori package. The source tree
therefore only supplies tests and never shadows the wheel's compiled extensions.
Environment variables select backend, token tiers, eager/graph modes, EP size,
dispatch dtype, and correctness checking:

    TOKENS=512 MODES=graph \
      python op_tests/bench_gfx1250_combo.py --dsv4 --ops mori_ep

It sweeps two dispatch wires by default, bf16 and fp4, one child process each
(bench_ep.py reads $DISP at import). fp4 is the wire DSv4 serves on; bf16 is
the reference. $DISP overrides, comma-separated -- DISP=fp8 or DISP=bf16,fp8,fp4.
Note that mori disables its own correctness check on fp4, so those rows are
unchecked rather than verified; the table label says so.

The ``mhc`` op runs:

    python3 op_tests/test_mhc.py -n 7168 -m 512 --fuse_rmsnorm \
      --res_shuffle --w_preshuffle_bf16

The ``qk_norm`` op runs both DSv4 phases:

    python3 op_tests/test_flydsl_qk_norm_rope_quant.py \
      -T 16384 --H 128 --D 512 --RD 64 --no-quant --qweight

    python3 op_tests/test_flydsl_qk_norm_rope_quant.py \
      -T 1 2 4 8 16 32 64 --H 128 --D 512 --RD 64 --no-quant --qweight

The ``score_qk`` op runs two decode KV lengths at batch 512:

    python3 op_tests/op_benchmarks/triton/bench_deepgemm_attention.py \
      --batch 512 --heads 64 --index_dim 128 -kv_length 384 -mtp 0 \
      --kv_preshuffle --blocksize 64

    python3 op_tests/op_benchmarks/triton/bench_deepgemm_attention.py \
      --batch 512 --heads 64 --index_dim 128 -kv_length 10240 -mtp 0 \
      --kv_preshuffle --blocksize 64

score-QK is a decode op, so its KV length is the average context one decode
step scans -- input + output/2 -- after CSA's 4x KV compression:

    1K in / 1K out   -> (1024  + 512)  / 4 =   384
    16K in / 4K out  -> (16384 + 2048) / 4 =  4608
    32K in / 16K out -> (32768 + 8192) / 4 = 10240

The DSv4 ``mla_v4_decode`` entry runs both serving paths without requiring a
separate EP/TP selector. The EP result uses ``test_mla_sparse_prefill.py`` at
H=128 and N=512 for the CSA/HCA KV pools. The TP result keeps the
``test_mla_v4_kargpreld.py`` asm-vs-Triton decode sweep. TP currently retains
the shipped H=128 kernel coverage; the model-local H=32 path is not enabled by
the kargpreld test/dispatcher yet.

An additional H=64 ``v41_fp4`` ASM run uses the same EP batch, CSA/HCA pools,
topk budgets and SWA window. Its results are reported separately from H=128.

The DSv4 ``mla_v4_prefill`` op runs eighteen performance cases at H=128 and
D=512: compressed prefix-pool rows 4096/16384, crossed with topk 0/512/1024,
crossed with v4_fp8/v41_fp8/bf16. The current chunk remains uncompressed:

    python3 op_tests/test_mla_sparse_prefill.py \
      -n <token sweep> --h_q 128 -d 512 \
      --total_pages 4096 16384 --window 128 \
      --prec v4_fp8 v41_fp8 bf16 --topk 0 512 1024 --no-verify

The UT compares the backends it has for each precision -- opus and asm on
v4_fp8, opus on v41_fp8, opus and triton on bf16 -- so one run covers all
precisions and all three backends. --topk is the prefix rows each token draws;
0 takes the whole pool.

The same prefill sweep also runs ``v41_fp4`` ASM at H=64: six cases per token
count, with the same pools, topk budgets and window. All sparse-prefill calls
use ``--num_kv_splits auto`` so each host selects its default split count.

The ``inverse_rope`` op runs the TP1 and TP4 attention-output shapes (-b is
(n_local_heads, n_local_groups); 128,16 and 32,4 are V4-Pro at TP1 and TP4):

    python3 op_tests/test_inverse_rope_group_quant.py \
      -b 128,16 32,4 -s <token sweep> -l n32k4 --group-size 32

The ``a8w8_blockscale`` op runs:

    python3 op_tests/test_gemm_a8w8_blockscale.py \
      -m 256 512 1024 2048 4096 8192 16384 65536 \
      -nk 2048,7168 7168,16384 6144,7168 \
          7168,3072 65536,1536 8192,1536 \
      --ck_preshuffle True --flydsl

The ``a16w16`` op uses the global tuned GEMM dispatcher with batch=1, K=7168,
the token sweep as M and N=64,384,1024,2048,32320,129280.

The ``mega_moe`` op runs both sides of the comparison in one process and emits
only their combined summary (the summary retains the base/fused timings,
speedup and stage-2 overlap rate):

    MORI_V2_KERNEL_BACKEND=hip MEGA_DISPATCH=mori \
    torchrun --standalone --nproc_per_node=4 \
      op_tests/multigpu_tests/bench_mega_moe.py \
      -e 384 -k 6 -hd 7168 -id 3072 \
      --layers 61 -tpr 512 --combine both \
      --acc_verify 0 --profile_table 0

Token sweeps come from one variable, AITER_BENCH_TOKENS (see Environment
above). Unset, each op runs its own default -- the ops do not share a supported
range, so those defaults differ and each says why at its constant. Set, it
applies to every op that sweeps tokens, and the file does not argue with it.

The ``--dsr1`` suite takes its shapes from the DeepSeek-R1 MLPerf Offline
recipe (TP4 + DP attention + EP4, MegaMoE fp4 dispatch, ATOM_MLA_KV_SHUFFLED=1)
and reports one rank:

    moe          65 experts (64 routed + the fused shared expert), top-9,
                 hidden 7168, inter 2048, a4w4. Every token routes to the
                 shared expert; the other 8 follow the UT's routing.
    mla_decode   test_mla_decode_pagesize64.test_mla at -n 128,1: Q fp8
                 [batch, 128, 576], page64 kv-shuffled fp8 KV, 256..24K context.
    mla_prefill  test_fmha_fwd_with_sink_varlen_asm's perf case: causal,
                 128 heads, qk 192 / v 128, bf16. "packed" rows sweep the step
                 size over 1024-token sequences; "seq_len" rows sweep the
                 per-sequence length 256..64K at a ~16K-token step.

``a16w16`` is not one of them: it uses the DSv4 shape grid below and lets the
global tuned GEMM table select the backend for every shape. A missing row uses
the dispatcher's normal fallback instead of forcing a backend here.

gfx1250's bundled CK does not compile, so the asm JIT modules must be built with
ENABLE_CK=0. The script sets it (before importing aiter) so a plain run just
works; an explicit env override still wins.
"""

import os

# Must be set BEFORE `import aiter` so the JIT build picks it up. setdefault =>
# an explicitly-exported ENABLE_CK from the caller is respected.
os.environ.setdefault("ENABLE_CK", "0")

# FlyDSL MoE env vars — must be set before importing aiter / moe test module.
os.environ.setdefault("AITER_USE_GROUPED_GEMM", "1")
os.environ.setdefault("AITER_GROUPED_DEBUG", "0")
# Needed at import for the log format the kernel-table parser reads; in-process
# cases turn it off while they time (see _ut_timing).
_LOG_MORE_FROM_CALLER = "AITER_LOG_MORE" in os.environ
os.environ.setdefault("AITER_LOG_MORE", "1")
# Kernel names are recovered from the INFO-level profiler tables printed by
# child UTs.  Pin the default before importing pytest-aware test packages,
# which may otherwise lower the inherited child-process log level to WARNING.
os.environ.setdefault("AITER_LOG_LEVEL", "INFO")
os.environ.setdefault("AITER_MOE_EXPERT_BALANCE", "true")
os.environ.setdefault("AITER_FLYDSL_MOE_EXPERT_SCHEDULING_MODE", "1")
os.environ.setdefault("AITER_FORCE_GFX1250", "1")

import argparse
import contextlib
import inspect
import itertools
import json
import re
import subprocess
import sys
import tempfile
import time
import types
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


@contextlib.contextmanager
def _silence():
    """Discard everything written to stdout/stderr — including native (C/C++)
    fd writes (ROCTracer, hipcc, aiter logger) — for the duration of the block.
    Redirects at the OS fd level so it catches more than sys.stdout swapping."""
    devnull = os.open(os.devnull, os.O_WRONLY)
    # Flush any buffered Python-level output to the REAL fds BEFORE redirecting.
    # stdout is block-buffered when piped/redirected, so an earlier _print_table()
    # can still be sitting in the buffer; without this flush it would drain to
    # devnull once fd 1 is redirected here and the printed table would be lost.
    sys.stdout.flush()
    sys.stderr.flush()
    old1, old2 = os.dup(1), os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        # Flush again BEFORE restoring so anything printed inside the block goes
        # to devnull (not the real stdout after we restore it).
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(old1, 1)
        os.dup2(old2, 2)
        os.close(devnull)
        os.close(old1)
        os.close(old2)


# Import aiter + the op-test modules quietly (import-time banners suppressed).
with _silence():
    import pandas as pd
    import test_f4gemm as gemm_mod
    import test_fmha_fwd_with_sink_asm as mha_mod  # has __main__ guard
    import test_mxfp8fp4gemm as f8gemm_mod
    import torch
    from flydsl_tests import test_flydsl_grouped_gemm as moe_mod
    from triton_tests.attention import test_mla_v4_triton as mla_v4_triton_mod

    import aiter.tuned_gemm as tuned_gemm_mod
    from aiter.benchmark_data_init import (
        DATA_DISTS,
        E8M0_SCALE_DISTS,
        fill,
        make_generator,
    )
    from aiter.benchmark_reporting import print_json_table
    from aiter.jit.utils.chip_info import get_cu_num, get_gfx
    from aiter.smi_monitor import SMI_RESULT_PREFIX, GpuMonitor
    from aiter.test_common import (
        checkAllclose,
        run_perftest,
    )

SUPPORTED_GFX = ["gfx1250"]
_SMI_ROWS = []
_JSON_OUTPUT = False


@contextlib.contextmanager
def _smi_case(label):
    """Set the fallback label for calls without @benchmark context."""
    old = os.environ.get("AITER_SMI_LABEL")
    if os.environ.get("AITER_SMI_MONITOR") == "1":
        os.environ["AITER_SMI_LABEL"] = label
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("AITER_SMI_LABEL", None)
        else:
            os.environ["AITER_SMI_LABEL"] = old


def _without_smi(env):
    """Return a child environment with single-GPU telemetry disabled."""
    clean = env.copy()
    for key in tuple(clean):
        if key.startswith("AITER_SMI_"):
            clean.pop(key)
    return clean


# a16w16 N shapes at K=7168: attention/router projections, then lm_head twice
# (129280 is the DeepSeek vocab, 32320 is that sharded over TP4).
_A16W16_NS = (64, 384, 1024, 2048, 32320, 129280)
# lm_head cap. A shape judgement, not a kernel limit: lm_head runs one row per
# sequence, so M past this is not something the model produces, and M*N alone
# is 16 GB of bf16 output at (65536, 129280).
_A16W16_WIDE_N = 2048
_A16W16_WIDE_N_MAX_M = 2048
# A wrong a16w16 answer is otherwise silent. Measured on gfx1250 / 20260827,
# every shape that computed correctly came back 0 or ~1e-5, while M=65536 came
# back 0.96-0.99 on all four of its N -- an unrelated result, not a tolerance miss.
# Anything above this is reported as a failed op rather than printed as data.
_A16W16_MAX_ERR = 1e-2


def _tokens(default=None):
    """Token sweep from AITER_BENCH_TOKENS, else the op's own default.

    One variable for the whole bench. Ops whose axis is not a token count, or
    whose usable range is fixed, ignore it and pin their sweep in the source
    instead -- see _MLA_DECODE_TOKENS and _INVERSE_ROPE_TOKENS.

    Returns None when the variable is unset and the op has no default of its
    own: the op then passes no shape flag at all and the UT sweeps its own
    default, which is the range its owner keeps working.
    """
    raw = os.environ.get("AITER_BENCH_TOKENS")
    if raw:
        return tuple(int(t) for t in raw.replace(",", " ").split())
    return tuple(default) if default is not None else None


def _init_pairs(args, *, defaults):
    """Broadcast combo DATA/SCALE lists using the child-UT pairing contract."""

    data = (
        list(args.data_init)
        if args.data_init is not None
        else [pair[0] for pair in defaults]
    )
    scale = (
        list(args.scale_init)
        if args.scale_init is not None
        else [pair[1] for pair in defaults]
    )
    if len(data) == 1:
        data *= len(scale)
    if len(scale) == 1:
        scale *= len(data)
    if len(data) != len(scale):
        raise ValueError(
            "--data-init and --scale-init must have equal length "
            "(a length-1 side broadcasts)"
        )
    return tuple(zip(data, scale))


def _unsupported_init(args, op):
    """Make unsupported explicit init requests visible without blocking a sweep."""

    requested = []
    if args.data_init is not None:
        requested.append("--data-init")
    if args.scale_init is not None:
        requested.append("--scale-init")
    if requested:
        print(
            f"[data init] {op}: underlying UT does not support "
            f"{', '.join(requested)}; using its native initializer",
            flush=True,
        )


def _unused_scale_init(args, op):
    """Report a scale initializer passed to an op without a scale operand."""

    if args.scale_init is not None:
        print(
            f"[data init] {op}: --scale-init is not applicable; "
            "the operator has no scale input",
            flush=True,
        )


# The in-process ops call their UT per shape, so they need a sweep to iterate;
# keep one here. The ops that shell out pass no shape flag unless asked, letting
# each UT sweep the range its owner maintains.
_TOKENS = _tokens((1, 16, 32, 64, 128, 256, 512, 1024, 2048, 65536))
# a16w16's M is the token count, and the global sweep jumps 2048 -> 65536, so
# the prefill chunk sizes never got measured on the BF16 linears. Add them to
# this op's default; AITER_BENCH_TOKENS still overrides the whole thing.
_A16W16_MS = _tokens(tuple(sorted({*_TOKENS, 4096, 8192, 16384})))
# This axis is -s (sequence length) at a fixed -b 128,16, not the token count
# the other ops sweep, so the default is its own rather than _TOKENS. 65536 is
# left off it: that value faults, and in the triton reference the UT compares
# against rather than in the kernel under test. AITER_BENCH_TOKENS still wins if
# set -- what an explicit request sweeps is the caller's business.
_INVERSE_ROPE_TOKENS = _tokens((1, 16, 32, 64, 128, 256, 512, 1024, 2048, 16384))
# Score-QK runs once per decode step. With MTP disabled, this axis is both the
# number of concurrent sequences and the number of query tokens in the launch.
_SCORE_QK_TOKENS = _tokens((1, 16, 32, 64, 128, 256, 512, 1024))
# score_qk is decode, so its KV length is the average context a decode step
# scans: input + output/2, then CSA's 4x compression.
#   1K in / 1K out  -> (1024  + 512)  / 4 =   384
#   16K in / 4K out -> (16384 + 2048) / 4 =  4608
#   32K in / 16K out-> (32768 + 8192) / 4 = 10240
_SCORE_QK_KV_LENGTHS = (
    ("1K/1K average", "384"),
    ("16K/4K average", "4608"),
    ("32K/16K average", "10240"),
)


# DeepSeek-V4.1-Flash decode (DEP4, DSpark).
# Decode sequences a rank: points of the CUDA graph capture ladder the main
# model runs at (ATOM's default, see _DSV41_DRAFT_SEQS) up to max-num-seqs 512,
# with the PD c2560 decode trace's 96 / 112. A decode step's target forward
# verifies 1 + 5 DSpark tokens a sequence, so its tokens per rank are seqs x 6.
_DSV41_DECODE_SEQS = (1, 8, 16, 32, 64, 96, 112, 128, 256, 512)
_DSV41_VERIFY_ROWS = 6

# score_qk_fp4 is the MXFP4 OPUS kernel for the same op, timed through its public
# API as the model calls it (op_tests/test_pa_mqa_logits_mxfp4_opus.py: the op
# picks its kernel; V4 decode passes one schedule a forward, built outside the
# timing; prefill and V4.1 pass none). --dsv4 runs V4 (64 heads, CSA ratio 4);
# --dsv41 runs V4.1's ratio-2 full layers (2, 8, 14) and its candidate layers
# (24, 28, 32, 36), which score each row against its own 2048 picked 8-row pages.
# Two tables a suite, prefill and decode, each holding every model's rows. The
# indexer serves long contexts, so every case is 16K to 128K tokens (raw tokens;
# the UT compresses them by the layer's ratio):
#   prefill  16384 rows a call, the batched-token budget, as a batch of 1..8
#            sequences each scoring its chunk of 16384 / batch rows that ends at
#            the context.
#   decode   each sequence scores its last MTP rows, 1 and 4 for V4, 1 and 6 for
#            V4.1 (DSpark's verify depth), at a few batch tiers (V4.1: its
#            decode sequences, _DSV41_DECODE_SEQS).
# A candidate row reads only the pages picked for it, and at MTP 6 and in prefill
# a request's rows pick largely the same pages and re-read them from L2. The UT's
# TB/s counts each row's reads, so for those candidate-layer rows it is no HBM
# bandwidth: they print TFLOPS only (see _score_qk_fp4_table).
_SCORE_QK_FP4_PREFILL_CTX = ("16384", "32768", "65536", "98304", "131072")
_SCORE_QK_FP4_DECODE_CTX = ("16384", "65536", "131072")
# Per suite: the models the UT runs, the prefill batches (sequences sharing the
# 16384 rows), and the decode MTP depths and batch tiers.
_SCORE_QK_FP4_SUITES = {
    "dsv4": (("v4",), (1, 2, 4, 8), ("1", "4"), _tokens((16, 64, 256, 1024))),
    "dsv41": (
        ("v41-full", "v41-cand"),
        (1, 2),
        ("1", "6"),
        _tokens(_DSV41_DECODE_SEQS),
    ),
}
# Was unset, which let the UT sweep its own 27-value default down to M=1. Two
# reasons to set it. First, M here is the token count of one step, so the small
# end of that default is decode batch and the large end is prefill chunk. This
# list retains the model-real decode points M=256/512, then covers the prefill side
# up to the 65536 the other DSv4 ops sweep and past the UT default's own ceiling
# of 10240. Second, the tiny M are what walk into
# the UT bug described at "a8w8_blockscale" below: get_CKGEMM_config retries the
# lookup as M -> get_padded_m(gl=0) -> nextPow2, so anything in [1, 16] or
# [33, 64] can land on one of #4773's M=16/M=64 gluon rows (gemm_common.cu:13).
# Starting at 256 clears both ranges by a wide margin.
#
# Two things remain outside coverage, both worth remembering: decode-side M
# below 256, and the 11 tuned rows that are the only shapes dispatching to
# gluon. This is a way around the UT bug, not a fix for it.
_A8W8_BLOCKSCALE_TOKENS = _tokens((256, 512, 1024, 2048, 4096, 8192, 16384, 65536))
# Decode carries one token per sequence, so this axis is the batch, not a token
# count; past 1024 it stops being a shape the model runs, hence its own default
# rather than _TOKENS. AITER_BENCH_TOKENS overrides it like everywhere else.
_MLA_DECODE_TOKENS = _tokens((1, 16, 32, 64, 128, 256, 512, 1024))
# Up to 16384, the DSv4 prefill chunk. Re-measured on the #5084 UT (20260901,
# b45-2), one process per tier, all with the --no-verify below:
#   1024 .. 16384  clean, no coredump   (4096/8192/16384 faulted on the old UT)
#   65536          Memory access fault, and an 89 GB coredump with it
# 65536 stays out: it is past the chunk size the model prefills, and one fault
# costs a third of the host's free disk. Its fault also looks unrelated to the
# others -- address 0x7f2ddbec0000, a mapped high address, where the old UT's
# faults were low wild pointers like 0xc00000.
#
# "Clean" here means the kernel did not fault, NOT that it computed correctly.
# Correctness cannot be checked on gfx1250 at all right now: drop --no-verify
# and even n=1024 dies at the first case (fp8/dense, fault at 0x43000), so the
# reference or the comparison is what breaks, not the kernel under test. Until
# that is fixed these are timings from an unverified kernel -- the same footing
# as a16w16's M=65536 rows before _A16W16_MAX_ERR caught them.
_MLA_PREFILL_TOKENS = _tokens((1024, 2048, 4096, 8192, 16384))
# tokens/rank=65536 has previously died in pipe.setup() while building the
# symmetric arena: cco sizes it from Communicator.DEFAULT_PER_RANK_VMM (4 GiB)
# and asks for 7.5 GB. That is a per_rank_vmm the UT never passes, not something
# MORI_SHMEM_HEAP_SIZE reaches. Keep the tier in the sweep so the limitation is
# visible in the structured failure output rather than silently unmeasured.
_MEGA_MOE_TOKENS = _tokens((1, 16, 32, 64, 128, 256, 512, 1024, 2048, 16384, 65536))
# Seconds before one mega_moe case is stopped, JIT build included.
_MEGA_MOE_TIMEOUT_S = 1200
# What dispatch puts on the wire; combine is always bf16, so anything but bf16
# is an asymmetric pair. fp4 is the wire DSv4 actually serves on -- the receiver
# hands the payload straight to the expert GEMM as its A operand, and that GEMM
# is a4w4 (ATOM's serve script pins MEGA_WIRE=fp4, AITER_FORCE_A8W4=0) -- so
# measuring only bf16 measures a leg the model does not run. $DISP overrides,
# comma-separated, and is passed through unvalidated: mori owns the value set.
_MORI_EP_DISP = tuple(
    d.strip() for d in os.environ.get("DISP", "bf16,fp4").split(",") if d.strip()
)
# bench_ep.py forces its own correctness check off on fp4 ("fp4 combine is too
# lossy to compare"), so a passing fp4 row is unchecked, not verified. Labelled
# in the table rather than left for the reader to know that from mori's source.
_MORI_EP_UNCHECKED = ("fp4",)


def _int_quad(s):
    """Parse 'a,b,c,d' -> (int, int, int, int) — MLA v4 kargpreld shape tuples."""
    a, b, c, d = s.split(",")
    return int(a), int(b), int(c), int(d)


# Per-op column whitelists: keep shape identifiers + perf, drop the constant
# config/correctness columns @benchmark echoes (gfx/dtype/err/cos_diff/...).
_MHA_KEEP = [
    "dtype",
    "head_dim",
    "hq",
    "hk",
    "sq",
    "sk",
    "batch",
    "is_causal",
    "init",
    "asm us",
    "asm TFLOPS",
    "asm TB/s",
    "kernel",
]
# Curated (head_dim, seqlen, is_causal) grid — hq=64, hk=8(d64)/4(d128), batch=1.
_MHA_SHAPES = [
    (head_dim, tokens, causal)
    for head_dim in (64, 128)
    for tokens in _TOKENS
    for causal in (True, False)
]
_MOE_KEEP = [
    "data_format",
    "data_init",
    "scale_init",
    "seed",
    "act",
    "token",
    "model_dim",
    "inter_dim",
    "E",
    "topk",
    "shared",
    "active_E",
    "pass",
    "gemm1_us",
    "gemm1 TFLOPS",
    "gemm1 GB/s",
    "gemm2_us",
    "gemm2 TFLOPS",
    "gemm2 GB/s",
    "kernel",
]
# Fixed kernel-bench config (mirrors flydsl_tests/test_flydsl_grouped_gemm.py --scenario kernel).
_MOE_DATA_FORMATS = ["a4w4", "a8w4"]
_MOE_CONFIG = {
    "experts": 96,
    "tokens": _TOKENS,
    "topk": 6,
    "model_dim": 7168,
    "inter_dim": 3072,
    "activation": "silu",  # ActivationType.Silu
    "use_bias": False,
}
# DeepSeek-V4.1-Flash on its DEP4 recipe (serve_dep4.sh: -tp 4 with expert
# parallel and DP attention, 16384-token prefill chunks, DSpark verifying 6
# tokens a sequence). The prefill-only sweeps (mla_v4_prefill, prefill topk)
# take tokens per rank as powers of 2 up to the chunk, plus 384/768/1536.
_DSV41_TOKENS = _tokens(tuple(sorted({*(1 << i for i in range(15)), 384, 768, 1536})))
# The main model's token axis: decode steps (seqs x 6, plus a lone token) and
# prefill chunks. GEMM M, MoE / Mega MoE tokens a rank and the MLA decode batch.
_DSV41_DECODE_TOKENS = _tokens(
    (1, *(_DSV41_VERIFY_ROWS * s for s in _DSV41_DECODE_SEQS))
)
_DSV41_STEP_TOKENS = _tokens(
    (1, *(_DSV41_VERIFY_ROWS * s for s in _DSV41_DECODE_SEQS), 4096, 8192, 16384)
)
# 384 routed experts over EP4; the recipe keeps the shared expert out of the MoE.
_DSV41_MOE_CONFIG = {
    "experts": 96,
    "tokens": _DSV41_STEP_TOKENS,
    "topk": 6,
    "model_dim": 5120,
    "inter_dim": 2304,
    "activation": "silu",
    "use_bias": False,
}
# What the recipe (serve_dep4.sh, prefill and decode alike) adds on top of
# bench_mega_moe.py's defaults. No AITER_S1F_MAX_RECV: aiter main bounds the
# stage-1 fused receive itself (s1f_ctl.s1f_max_recv, uncapped at EP4 top-6),
# so every tier runs S1F as the servers do. Aiter main no longer reads the
# S1F_BLOCK_RUNS / ANY_TILE / TDM_COMPACT_ROUTE_* values (they are its built-in
# defaults now), and has no AITER_MOE_LOC (IOD-local expert weights) at all:
# that one is kept to mirror the recipe but does nothing here, so these rows
# run without the recipe's IOD-local weights.
_DSV41_MEGA_RECIPE_ENV = {
    "MEGA_DISPATCH_WIRE": "fp4",
    "AITER_MEGA_S1F": "1",
    "AITER_S1F_BLOCK_RUNS": "4,2,8,8",
    "AITER_S1F_ANY_TILE": "1",
    "AITER_TDM_COMPACT_ROUTE_UPTO": "1024",
    "AITER_TDM_COMPACT_ROUTE_SPEC": "384,16",
    "AITER_MOE_LOC": "1",
}
# Indexer top-k as ATOM calls it: k=512, stable, indices only. Decode rows are
# sequences x 6 (DSpark) over a candidate layer's 2048 x 8 = 16384 columns and a
# full layer's 40960-token context at ratio 2 (20480; score_qk's 32K/16K average).
_DSV41_TOPK_K = 512
_DSV41_TOPK_NEXT_N = _DSV41_VERIFY_ROWS
_DSV41_TOPK_BATCH = _tokens(_DSV41_DECODE_SEQS)
_DSV41_TOPK_WIDTHS = (16384, 20480)
# V4.1-Flash keeps all 64 heads on each rank; its MLA runs bf16 or fp4 KV.
_DSV41_MLA_CASES = (
    ("bf16", ("opus", "triton")),
    ("v41_fp4", ("asm",)),
)
# MLA KV: the compressed history (1K..64K tokens at ratio 2 or 1, so 512..64K
# rows), index top-512 of it, plus the 128-token window.
_DSV41_MLA_POOLS = tuple(
    sorted({ctx // r for ctx in (1 << i for i in range(10, 17)) for r in (2, 1)})
)
# Decode sweeps every pool at 8 / 112 / 512 sequences (the smallest batch, the
# c2560 trace's and max-num-seqs), and only these at its other batches.
_DSV41_MLA_DECODE_FULL = (48, 672, 3072)
_DSV41_MLA_DECODE_POOLS = (4096, 16384, 65536)
_DSV41_MLA_TOPK = ("512",)
# V4.1's dense GEMMs, at the shapes and through the entry points ATOM (950cbf58,
# atom/models/deepseek_v41) runs them on one DEP4 rank. DP attention keeps all
# 64 heads and the whole shared expert on every rank, so nothing here is
# TP-sharded. M is the rank's token count, _DSV41_STEP_TOKENS.
# MXFP8 linears: FP8 e4m3 weights with 32x32 e8m0 block scales, activations
# quantized per 1x32. ATOM calls aiter.gemm_a8w8_blockscale(isBpreshuffled=True)
# on the (16, 16)-shuffled weight (atom/model_ops/blockscale.py
# native_quant_linear), the path test_gemm_a8w8_blockscale.py times with
# --w-scale-block 32x32. Its tuned table is
# aiter/configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv,
# which holds these (N, K) and the TP4 recipe's.
_DSV41_A8W8_NK = (
    (1792, 5120),  # attention wqkv_a: [wq_a 1280; wkv 512], every layer
    (32768, 1280),  # attention wq_b: 64 heads x 512, every layer
    (5120, 8192),  # attention wo_b: 8 groups x o_lora 1024, every layer
    (4096, 1280),  # indexer wq_b: 32 heads x 128, the 8 index-source layers
    (4608, 5120),  # shared expert gate_up (2 x 2304), every layer
    (5120, 2304),  # shared expert w2, every layer
    (5120, 15360),  # DSpark main_proj: 3 target layers' hidden, draft stage 0
)
# Attention wo_a: the grouped LoRA, 8 groups of 64 x 512 / 8 = 4096 -> 1024,
# FP8 with 32x32 e8m0 scales. ATOM's _project_out runs
# batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant where
# ..._fused_quant_supported says so (it does on gfx1250), else the bf16 entry.
_DSV41_WO_A = (8, 1024, 4096)  # (groups, N, K)
# BF16 GEMMs, through tgemm.mm (aiter.tuned_gemm), whose tuned table is
# dsv41_bf16_tuned_gemm.csv: (name, N, K, out dtype, M). The router and the
# per-token projections run at the token count. The two LM heads run at decode,
# so their M is the number of sequences: the target head is DP-vocab-sharded
# (ATOM_DP_LM_HEAD_MODE=allgather gathers all 4 ranks' 6 rows a sequence and
# projects onto 129280 / 4 = 32320 columns); DSpark's draft head reads the full
# vocab for 5 rows a sequence.
_DSV41_HEAD_SEQS = _DSV41_DECODE_SEQS
_DSV41_A16W16 = (
    # The router's GEMM. At M <= 16 ATOM runs its own fixed-order router GEMV
    # (atom/model_ops/deepseek_v41/router.py) instead, so those M stay out.
    ("gate", 384, 5120, "bf16", tuple(m for m in _DSV41_STEP_TOKENS if m > 16)),
    ("indexer weights_proj", 32, 5120, "bf16", _DSV41_STEP_TOKENS),
    # The ratio-2 compressor's fused [wkv; wgate], FP32 out (layers 2, 8, 14),
    # and the ratio-1 compressor's wkv (layer 20).
    ("compressor wkv_gate", 1024, 5120, "fp32", _DSV41_STEP_TOKENS),
    ("compressor wkv", 512, 5120, "bf16", _DSV41_STEP_TOKENS),
    # The index key from the compressed latent: its M is the compressed rows
    # of the step, which the token count only bounds.
    ("indexer wk", 128, 512, "bf16", _DSV41_STEP_TOKENS),
    (
        "lm_head (DP-sharded)",
        32320,
        5120,
        "bf16",
        tuple(24 * s for s in _DSV41_HEAD_SEQS),
    ),
    (
        "DSpark draft lm_head",
        129280,
        5120,
        "bf16",
        tuple(5 * s for s in _DSV41_HEAD_SEQS),
    ),
)
# DeepSeek-R1 MLPerf decode batch per GPU. 1536 is the recipe's max_num_seqs
# and largest captured graph, where steady-state decode sits.
_DSR1_BATCH = _tokens(
    (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192, 16384)
)
# The DSR1 MoE sweep leaves out bs 1 and 2.
_DSR1_MOE_BATCH = _tokens(
    (4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192, 16384)
)
# 256 routed experts over EP4, plus the shared expert ATOM fuses in as one more
# expert (ATOM_FUSE_SHARED_EXPERT=1) that every token selects.
_DSR1_MOE_CONFIG = {
    "experts": 65,
    "shared_experts": 1,
    "tokens": _DSR1_MOE_BATCH,
    "topk": 9,
    "model_dim": 7168,
    "inter_dim": 2048,
    "activation": "silu",
    "use_bias": False,
}
# DSR1 MLA is dense (no index top-k, no sliding window), so a decode step reads
# each sequence's whole context. Over the MLPerf dataset with max_tokens=20000,
# decode-step context is p1 320, p50 3482, p99 18741, max 21526.
_DSR1_MLA_DECODE_CTX = (256, 512, 1024, 2048, 4096, 8192, 16384, 24576)
# Cases past this many KV tokens are skipped. The UT holds about 6 KB per KV
# token (bf16 staging, fp8 cache and reference, fp32 reference copy), ~200 GB
# here; twice that no longer fits one GPU.
_DSR1_MLA_DECODE_MAX_KV_TOKENS = 32 * 1024 * 1024
# Two prefill sweeps. "packed": one step of T tokens, up to the recipe's
# max_num_batched_tokens (12288) and one tier past it, as 1024-token sequences
# (MLPerf ISL mean 804). "seq_len": the per-sequence length L, which sets causal
# attention's work (sum of L^2) at a fixed ~16K-token step; 3072 is about the
# longest MLPerf prompt, 32K/64K are single long sequences past the workload.
_DSR1_MLA_PREFILL_TOKENS = _tokens((1024, 2048, 4096, 8192, 12288, 16384))
_DSR1_MLA_PREFILL_SEQ_LEN = 1024
_DSR1_MLA_PREFILL_SEQ_LENS = (
    256,
    512,
    1024,
    2048,
    3072,
    4096,
    8192,
    16384,
    32768,
    65536,
)
_DSR1_MLA_PREFILL_STEP = 16384


def _dsr1_prefill_cases():
    """(scenario, seq_len, seqlens) for both prefill sweeps, duplicates dropped."""
    cases, seen = [], set()
    seq = _DSR1_MLA_PREFILL_SEQ_LEN
    for tokens in _DSR1_MLA_PREFILL_TOKENS:
        seqlens = [seq] * (tokens // seq) + ([tokens % seq] if tokens % seq else [])
        cases.append(("packed", seq, seqlens))
        seen.add(tuple(seqlens))
    for seq_len in _DSR1_MLA_PREFILL_SEQ_LENS:
        seqlens = [seq_len] * max(1, _DSR1_MLA_PREFILL_STEP // seq_len)
        if tuple(seqlens) not in seen:
            cases.append(("seq_len", seq_len, seqlens))
            seen.add(tuple(seqlens))
    return cases


_MLA_DECODE_KEEP = [
    "batch",
    "ctx_len",
    "nhead",
    "kv_layout",
    "init",
    "asm us",
    "asm TFLOPS",
    "asm TB/s",
    "asm err",
    "kernel",
]
_MLA_PREFILL_KEEP = [
    "scenario",
    "seq_len",
    "num_seqs",
    "tokens",
    "hdim_q",
    "hdim_v",
    "hq",
    "hk",
    "is_causal",
    "init",
    "asm us",
    "asm TFLOPS",
    "asm TB/s",
    "public us",
    "public TFLOPS",
    "public TB/s",
    "asm kernel",
    "public kernel",
    "kernel_trace_error",
]
_GEMM_KEEP = [
    "workload",
    "intype",
    "M",
    "N",
    "K",
    "apre",
    "outtype",
    "data_init",
    "scale_init",
    "seed",
    "knl_name",
    "asm us",
    "asm TFLOPS",
    "asm TB/s",
    "asm err",
    "asm result",
    "kernel",
]
# gemm_a4w4 throughput square.
_GEMM_A4W4_SHAPES = [(tokens, 16384, 16384) for tokens in _TOKENS]

# The million-wide memory-bound case is defined at M=2 by the UT; expanding it
# over _TOKENS would make the M=65536 fp32 reference alone require 256 GiB.
_F8GEMM_PERF_SHAPES = {
    "a8w8": [(tokens, 16384, 8192) for tokens in _TOKENS] + [(2, 1048576, 16384)],
    "a8w4": [(tokens, 16384, 16384) for tokens in _TOKENS] + [(2, 1048576, 16384)],
}
# Curated (gqa_ratio, batch, kv_seq_lens, num_kv_splits) grid for MLA v4 nm
# kernarg-preload perf (mirrors op_tests/test_mla_v4_kargpreld.py sweep subset).
_MLA_V4_KARGPRELD_SHAPES = [
    (64, 64, 256, 1),
    (64, 64, 256, 2),
    (64, 64, 256, 4),
    (64, 64, 512, 1),
    (64, 64, 512, 2),
    (64, 64, 512, 4),
    (64, 64, 1024, 1),
    (64, 64, 1024, 2),
    (64, 64, 1024, 4),
    (128, 64, 256, 1),
    (128, 64, 256, 2),
    (128, 64, 256, 4),
    (128, 64, 512, 1),
    (128, 64, 512, 2),
    (128, 64, 512, 4),
    (128, 64, 1024, 1),
    (128, 64, 1024, 2),
    (128, 64, 1024, 4),
] + [
    (gqa, tokens, kv_seq_lens, num_kv_splits)
    for gqa in (64, 128)
    for tokens in _MLA_DECODE_TOKENS
    if tokens != 64
    for kv_seq_lens in (256, 512, 1024)
    for num_kv_splits in (1, 2, 4)
]
_MLA_V4_DSV4_SHAPES = [
    (128, 512, kv_seq_lens, num_kv_splits)
    for kv_seq_lens in (140, 256, 384, 512, 1024, 1152)
    for num_kv_splits in (1, 2, 4)
] + [
    (128, tokens, kv_seq_lens, num_kv_splits)
    for tokens in _MLA_DECODE_TOKENS
    if tokens != 512
    for kv_seq_lens in (140, 256, 384, 512, 1024, 1152)
    for num_kv_splits in (1, 2, 4)
]
# EP uses the sparse-prefill test path at the model's unsharded H=128. These
# are the CSA/HCA KV pools from the decode workload; the group label remains in
# the result even where a KV length overlaps the TP kargpreld sweep. The last
# field is the pool's --topk.
_MLA_V4_EP_HEADS = 128
_MLA_V41_ASM_HEADS = 64
_MLA_V4_EP_BATCH = 512
_MLA_V4_EP_KV_GROUPS = (
    ("CSA", (384, 448, 512, 583, 640, 1024), (512, 1024)),
    ("HCA", (136, 138, 140, 142, 144), (0,)),
)
_MLA_V4_SWA_WINDOW = 128
# DSpark's three draft layers (ATOM 950cbf58: deepseek_v41 DraftAttention ->
# draft_attention -> sparse_attn_v4_paged_2src -> pa_sparse_prefill_opus, bf16
# on gfx1250). Each sequence runs a block of 5 rows (dspark_block_size); every
# row reads the last 128 target rows (sliding_window) of the sequence's
# gathered ring, 128 + 5 speculative slots, plus all 5 block rows. No
# compressed history and no top-k. The draft runs at DraftGraph's running_bs,
# the DP-max batch padded up the capture ladder, pads repeating the last
# sequence, so these are exactly the batches it can run at: ATOM's default
# ladder with no --cudagraph-capture-sizes (config.capture_sizes: 1..8, then
# steps of 16 up to cuda_graph_sizes 512, which is also the default
# max-num-seqs). Seqs a rank = the sequences decoding on it (at most
# concurrency / D DP ranks, capped by max-num-seqs; requests still in prefill or
# KV transfer do not count), rounded up the ladder over the DP max: c2560 on
# D16 allows 160 a rank, the trace's ranks held 93-101 and ran at 112.
_DSV41_DRAFT_SEQS = (*range(1, 9), *range(16, 513, 16))
_DSV41_DRAFT_WIDTH = 5
_DSV41_DRAFT_RING = _MLA_V4_SWA_WINDOW + _DSV41_DRAFT_WIDTH

_MLA_V4_COMPARE_KEEP = [
    "scenario",
    "kv_group",
    "dtype",
    "data_init",
    "seed",
    "gqa_ratio",
    "batch",
    "kv_seq_lens",
    "num_kv_splits",
    "asm us",
    "asm TFLOPS",
    "asm TB/s",
    "asm err",
    "asm o16 us",
    "asm o16 TFLOPS",
    "asm o16 TB/s",
    "asm o16 err",
    "triton us",
    "triton TFLOPS",
    "triton TB/s",
    "triton/asm",
    "triton/asm o16",
    "kernel",
]


@contextlib.contextmanager
def _capture():
    """Like _silence, but hand the block's fd-level output back to the caller.

    Yields a one-element list that holds the captured text once the block ends.
    Backed by a temp file rather than a pipe: an op that emits more than the
    pipe buffer (64K) would otherwise deadlock with nobody draining it.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    old1, old2 = os.dup(1), os.dup(2)
    box = []
    with tempfile.TemporaryFile(mode="w+") as tmp:
        try:
            os.dup2(tmp.fileno(), 1)
            os.dup2(tmp.fileno(), 2)
            yield box
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(old1, 1)
            os.dup2(old2, 2)
            os.close(old1)
            os.close(old2)
            tmp.seek(0)
            box.append(tmp.read())
            _collect_smi_rows(box[0].splitlines())


def _collect_smi_rows(lines):
    """Collect structured per-case SMI records emitted by this or a child UT."""
    for line in lines:
        marker = line.find(SMI_RESULT_PREFIX)
        if marker < 0:
            continue
        try:
            record = json.loads(line[marker + len(SMI_RESULT_PREFIX) :])
        except json.JSONDecodeError:
            continue
        base = {
            "case": record.get("label"),
            "rank": record.get("rank"),
            "device": record.get("device"),
            "duration_s": round(record.get("duration_s", 0.0), 3),
            "launches": record.get("launches"),
            "samples": record.get("samples"),
            "sample_status": record.get("sample_status"),
        }
        metrics = record.get("metrics", {})
        if not metrics:
            _SMI_ROWS.append({**base, "metric": "(no metrics)"})
        for metric, stats in metrics.items():
            _SMI_ROWS.append({**base, "metric": metric, **stats})


def _print_table(name, rows, keep=None):
    """Print one named result table in the requested presentation format."""
    if _JSON_OUTPUT:
        print_json_table(name, rows, keep=keep)
        return

    if isinstance(rows, pd.DataFrame):
        df = rows.copy()
    else:
        df = pd.DataFrame([row for row in rows if row is not None])
    if not df.empty:
        df = df.replace("", pd.NA).dropna(axis=1, how="all")
        if keep is not None:
            columns = [column for column in keep if column in df.columns]
            columns += [
                column
                for column in df.columns
                if "err_msg" in column and column not in columns
            ]
            df = df[columns]

    print(f"\n===== {name} =====", flush=True)
    if df.empty:
        print("(no rows)", flush=True)
    else:
        print(df.to_string(index=False, max_colwidth=None), flush=True)


# Compiler / logger / IR-dump chatter the child UTs interleave with results.
_NOISE = (
    "[flydsl.compile]",
    "[aiter INFO]",
    "[aiter WARNING]",
    "import [module_",
    "In file included from",
    "torch/distributed/run.py",
    "Building extension",
    "Emitting ninja",
    "hipcc",
    "warning:",
    "UserWarning",
    "_warn_once",
)


def _quiet(line):
    """Any non-empty line that is not compiler/logger noise."""
    return bool(line.strip()) and not any(n in line for n in _NOISE)


def _json_table(line):
    """A validated one-line JSON table, or None for ordinary log output."""
    try:
        table = json.loads(line)
    except json.JSONDecodeError:
        return None
    if (
        isinstance(table, dict)
        and isinstance(table.get("name"), str)
        and isinstance(table.get("rows"), list)
    ):
        return table
    return None


def _json_tables(lines):
    """Validated one-line JSON tables emitted by child UTs."""
    return [json.dumps(table) for line in lines if (table := _json_table(line))]


def _lines(pred):
    """Adapt a per-line predicate into a block extractor."""
    return lambda lines: [ln for ln in lines if pred(ln)]


def _isnum(field):
    """Does this field parse as a number (thousands separators allowed)?"""
    try:
        float(field.replace(",", ""))
    except ValueError:
        return False
    return True


def _gpu_trace_rows(lines):
    """(kernel, calls, device_us) for every GPU row in a profiler fragment.

    Rows look like '<idx> <kernel> <cnt> <host_us> <device_us> <avg_us> CUDA <id>';
    the kernel name carries spaces, the trailing column count does not. host_us
    is 0 on GPU rows, so the time to report is device_us.
    """
    for line in lines:
        fields = line.rsplit(maxsplit=6)
        if len(fields) != 7 or fields[-2] != "CUDA":
            continue
        _, cnt, _host, device_us, _avg, _, _ = fields
        if not (_isnum(cnt) and _isnum(device_us)):
            continue
        head = fields[0].split(None, 1)
        name = head[1].strip() if len(head) == 2 and head[0].isdigit() else fields[0]
        if name:
            yield name, float(cnt.replace(",", "")), float(device_us.replace(",", ""))


def _kernel_names(lines):
    """Distinct GPU kernel names in the order they first appear."""
    names = []
    for name, _, _ in _gpu_trace_rows(lines):
        if name not in names:
            names.append(name)
    return names


def _profile_kernel_blocks(lines):
    """CUDA kernel names from each ``get_trace_perf`` DataFrame in order."""
    profiles = []
    current = None

    def finish_profile():
        nonlocal current
        if current is None:
            return
        names = _kernel_names(current)
        if names:
            profiles.append(names)
        current = None

    for line in lines:
        if "[aiter INFO]" in line and line.rstrip().endswith(" - get_trace_perf"):
            finish_profile()
            current = []
            continue
        if current is not None:
            current.append(line)

    finish_profile()
    return profiles


def _case_kernel_blocks(lines):
    """GPU kernels grouped by the ``@benchmark`` call that produced one row."""
    cases = []
    current = None

    def finish_case():
        nonlocal current
        if current is None:
            return
        cases.append(_kernel_names(current))
        current = None

    for line in lines:
        if line.lstrip().startswith("calling "):
            finish_case()
            current = []
            continue
        if current is not None:
            current.append(line)

    finish_case()
    return cases


def _profiled_json_tables(lines):
    """JSON tables paired with profiler blocks emitted since the prior table.

    Child UTs append result rows in the same order as their ``run_perftest``
    calls, then print the accumulated JSON table. Keep those profile blocks
    private and hand each batch to the next JSON table. Unrelated INFO,
    compiler output and warnings are never forwarded.
    """
    tables = []
    segment_start = 0
    for index, line in enumerate(lines):
        table = _json_table(line)
        if table is None:
            continue
        segment = lines[segment_start:index]
        # @benchmark logs one ``calling ...`` block for each result row. Use
        # that row boundary first, so a case may own any number of perftest
        # profiles without per-op rules or equal-size assumptions.
        profiles = _case_kernel_blocks(segment)
        if len(profiles) != len(table["rows"]):
            profiles = _profile_kernel_blocks(segment)
        # A few standalone benches do not use @benchmark. Their combo runner
        # invokes one result case per child, so all GPU rows in the segment are
        # unambiguous. Never apply this fallback to a multi-row table.
        if not profiles and len(table["rows"]) == 1:
            names = _kernel_names(segment)
            if names:
                profiles = [names]
        tables.append((table, profiles))
        segment_start = index + 1
    return tables


def _attach_kernel_profiles(table, profiles):
    """Attach ordered profiler kernels to the corresponding result rows.

    Some rows benchmark more than one backend. When every row owns the same
    number of profiler blocks, combine that row's blocks in execution order.
    Refuse to guess if the counts do not divide evenly.
    """
    rows = table["rows"]
    if not rows:
        return
    if not profiles:
        for row in rows:
            if isinstance(row, dict):
                row.setdefault("kernel", None)
        return
    if len(profiles) % len(rows):
        reason = f"{len(profiles)} profiler blocks for {len(rows)} result rows"
        for row in rows:
            if isinstance(row, dict):
                row.setdefault("kernel", None)
                row.setdefault("kernel_trace_error", reason)
        return

    profiles_per_row = len(profiles) // len(rows)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        names = []
        start = index * profiles_per_row
        for profile in profiles[start : start + profiles_per_row]:
            for name in profile:
                if name not in names:
                    names.append(name)
        row.setdefault("kernel", " + ".join(names) or None)


_FAILURES = []


def _note_failure(label, why):
    """Record a dead case and let the sweep continue past it."""
    _FAILURES.append((label, why))
    if not _JSON_OUTPUT:
        print(f"--- {label}: FAILED ({why}), continuing ---", flush=True)


@contextlib.contextmanager
def _keep_going(label):
    """Op-level net for whatever _run_child cannot catch.

    A child UT that aborts is already handled inside _run_child; this catches
    the in-process ops raising Python exceptions. A GPU fault in this process
    is not recoverable -- it takes the interpreter with it, and no handler runs.
    """
    try:
        yield
    except Exception as exc:  # noqa: BLE001 - a sweep must outlive one bad op
        _note_failure(label, f"{type(exc).__name__}: {exc}")
    finally:
        # A half-finished op can leave allocations behind; the next one should
        # not inherit them.
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001, S110 - cleanup must not mask the failure
            pass


def _pin_arch(env):
    """Hand the child the arch we already know, so it never runs rocminfo.

    chip_info shells out to rocminfo twice -- once for the arch, once for the
    CU count -- and rocminfo takes a per-device rocm_smi mutex on the way in.
    One process is fine. A torchrun op starts four ranks at once, and they
    contend for that mutex: on 20260901/b45-1 a rank lost it and aborted
    ("init_mutex /rocm_smi_renderD128: unlock timed lock", surfacing as
    "Allgather operation failed" once the dead rank took the collective with
    it), and on b45-2 four rocminfo processes sat in it for minutes, one of
    them wedged in D state. Both cost a whole op; the nine single-GPU ops
    never noticed, because one process has nobody to contend with.

    GPU_ARCHS covers get_gfx_list, CU_NUM covers get_cu_num -- both are read
    from the environment before either shells out. Detected once here, in this
    process, where the call is serial. Not forced: an explicit setting from
    the caller wins.
    """
    if "GPU_ARCHS" not in env:
        env["GPU_ARCHS"] = get_gfx()
    if "CU_NUM" not in env:
        env["CU_NUM"] = str(get_cu_num())
    return env


# _ut_timing for a child UT: argv is [-c, this, ut.py, ut args...]. The patch
# goes in once the UT itself imports aiter.test_common, so whatever the UT sets
# before importing aiter still applies.
_UT_TIMING_CHILD = r"""
import importlib.abc
import importlib.util
import os
import runpy
import sys


class _UtTiming(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "aiter.test_common":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            orig = module.get_trace_perf

            def get_trace_perf(*args, **kwargs):
                os.environ["AITER_LOG_MORE"] = "1"
                try:
                    return orig(*args, **kwargs)
                finally:
                    os.environ["AITER_LOG_MORE"] = "0"

            module.get_trace_perf = get_trace_perf
            os.environ["AITER_LOG_MORE"] = "0"

        spec.loader.exec_module = exec_and_patch
        return spec


sys.meta_path.insert(0, _UtTiming())
script = sys.argv[1]
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(os.path.abspath(script))
runpy.run_path(script, run_name="__main__")
"""


def _run_child(
    name,
    cmd,
    cwd,
    env=None,
    extract=None,
    timeout=None,
    tail=30,
    kernels=True,
    smi=True,
    outer_smi=False,
    structured=False,
    ut_timing=False,
):
    """Run a child UT with its output captured and surface only its results.

    Child UTs print their own progress, aiter INFO lines and compiler output,
    which buries the numbers. Capture all of it, echo what `extract` pulls
    out, and fall back to the tail of the output when the child fails or emits
    nothing recognisable.

    ut_timing runs a `python ut.py ...` command under _UT_TIMING_CHILD.
    """
    if ut_timing and not _LOG_MORE_FROM_CALLER:
        cmd = [cmd[0], "-c", _UT_TIMING_CHILD, *cmd[1:]]
    extract = extract or _json_tables
    # Give calls without @benchmark context a combo-owned fallback label.
    # Decorated UT calls derive their per-case label from their actual args.
    if smi and os.environ.get("AITER_SMI_MONITOR") == "1":
        env = os.environ.copy() if env is None else env.copy()
        env["AITER_SMI_LABEL"] = name
        old_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{cwd}{os.pathsep}{old_pythonpath}" if old_pythonpath else str(cwd)
        )
    # env=None means "inherit ours", which already carries these two.
    if env is not None:
        _pin_arch(env)
    # HIP init in this process exports ROCPROFILER_REGISTER_LIBRARY at the C
    # level; a child that inherits it records no GPU events, so every
    # run_perftest in it reports 0 us. Always pass an explicit env without it.
    env = (os.environ if env is None else env).copy()
    env.pop("ROCPROFILER_REGISTER_LIBRARY", None)
    monitor = None
    monitor_start = None
    if outer_smi and os.environ.get("AITER_SMI_MONITOR") == "1":
        device = int(os.environ.get("AITER_SMI_DEVICE", "0"))
        interval_s = float(os.environ.get("AITER_SMI_INTERVAL", "0.05"))
        monitor = GpuMonitor(device_index=device, interval_s=interval_s)
        monitor.start()
        monitor_start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            check=False,
            text=True,
            timeout=timeout,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except subprocess.TimeoutExpired as exc:
        captured = exc.output or ""
        if structured:
            _print_table(
                name,
                [
                    {
                        "err_msg": f"timed out after {timeout}s",
                        "output_tail": "\n".join(captured.splitlines()[-tail:]),
                    }
                ],
            )
            _note_failure(name, f"timed out after {timeout}s")
            return
        print(f"\n===== {name} =====", flush=True)
        print(f"--- timed out after {timeout}s, last {tail} lines ---")
        print("\n".join(captured.splitlines()[-tail:]), flush=True)
        _note_failure(name, f"timed out after {timeout}s")
        return
    finally:
        if monitor is not None:
            monitor.stop()
            elapsed_s = time.perf_counter() - monitor_start
            expected_samples = max(1, int(elapsed_s / interval_s))
            record = {
                "label": f"{name} [outer process]",
                "device": device,
                "interval_s": interval_s,
                "duration_s": elapsed_s,
                "launches": None,
                "samples": len(monitor.samples),
                "sample_status": (
                    "ok"
                    if len(monitor.samples) >= max(2, expected_samples // 2)
                    else "insufficient"
                ),
                "metrics": monitor.summary(),
            }
            _collect_smi_rows([SMI_RESULT_PREFIX + json.dumps(record, sort_keys=True)])
    lines = proc.stdout.splitlines()
    _collect_smi_rows(lines)
    # `results` decides whether the op reported anything; profiler kernels are
    # annotations and must not stand in for a result table, or an extractor that
    # stops matching turns into a silent hole instead of a failure.
    results = extract(lines)
    if structured:
        tables = [json.loads(result) for result in results]
        if kernels:
            profiled = _profiled_json_tables(lines)
            for index, table in enumerate(tables):
                profiles = []
                if index < len(profiled):
                    profiled_table, candidate_profiles = profiled[index]
                    if table["name"] == profiled_table["name"] and len(
                        table["rows"]
                    ) == len(profiled_table["rows"]):
                        profiles = candidate_profiles
                _attach_kernel_profiles(table, profiles)
        for table in tables:
            _print_table(table["name"], table["rows"])
        if proc.returncode != 0 or not results:
            reason = (
                f"child exited {proc.returncode}"
                if proc.returncode != 0
                else "no JSON result tables recognised"
            )
            _print_table(
                name,
                [
                    {
                        "exit_code": proc.returncode,
                        "err_msg": reason,
                        "output_tail": "\n".join(lines[-tail:]),
                    }
                ],
            )
        if proc.returncode != 0:
            _note_failure(name, f"child exited {proc.returncode}")
        elif not results:
            _note_failure(name, "no JSON result tables recognised")
        return
    rows = list(results)
    print(f"\n===== {name} =====", flush=True)
    print("\n".join(rows) if rows else "(no result rows recognised)", flush=True)
    if proc.returncode != 0 or not results:
        print(f"--- {name}: exit={proc.returncode}, last {tail} lines ---")
        print("\n".join(lines[-tail:]), flush=True)
    # Recorded, not raised: one dead shape used to take the rest of the sweep
    # with it -- a mega_moe case aborting at tokens/rank=65536 meant the seven
    # ops queued behind it never ran at all.
    if proc.returncode != 0:
        _note_failure(name, f"child exited {proc.returncode}")
    elif not results:
        _note_failure(name, "no result rows")


# --- per-op runners: sweep axes silently, then print one table ---


def run_mha(args):
    # perf-only fn (no torch ref): sq==sk, hq=64, hk=8(d64)/4(d128), batch=1.
    _unused_scale_init(args, "mha")
    if args.data_init is None:
        inits = args.mha_init
    else:
        init_map = {"norm": "randn", "constant": "const0.25"}
        unsupported = [dist for dist in args.data_init if dist not in init_map]
        if unsupported:
            raise ValueError(
                "mha only exposes randn and const0.25 initialization; "
                f"cannot map --data-init {' '.join(unsupported)}"
            )
        inits = [init_map[dist] for dist in args.data_init]
    rows = []
    with _silence():
        for init in inits:
            for head_dim, seqlen, causal in _MHA_SHAPES:
                with _smi_case(
                    f"mha/batch=1/hq=64/hk={8 if head_dim == 64 else 4}/"
                    f"sq={seqlen}/sk={seqlen}/d={head_dim}/causal={int(causal)}/"
                    f"data={init}"
                ), _capture() as box:
                    hk = 8 if head_dim == 64 else 4
                    row = mha_mod.test_fmha_fwd_with_sink_asm_perf(
                        head_dim, 64, hk, seqlen, seqlen, 1, causal, init
                    )
                if row is not None:
                    _attach_kernel_profiles(
                        {"rows": [row]}, _profile_kernel_blocks(box[0].splitlines())
                    )
                rows.append(row)
    for row in rows:
        if row is not None:
            row["dtype"] = "bf16"
    _print_table("mha (bf16)", rows, keep=_MHA_KEEP)


@contextlib.contextmanager
def _pinned_shared_experts(shared, active):
    """Route every token to the last ``shared`` experts, as a fused shared
    expert is, and the rest of its top-k over the routed experts the way the
    UT would. The number of experts that receive rows lands in ``active[0]``."""
    make_score = moe_mod._make_routing_score

    def score(tokens, experts, topk):
        routed = make_score(tokens, experts - shared, topk - shared)
        pinned = routed.new_full((tokens, shared), float(routed.max()) + 1.0)
        full = torch.cat([routed, pinned], dim=1)
        active[0] = full.topk(topk, dim=1).indices.unique().numel()
        return full

    moe_mod._make_routing_score = score
    try:
        yield
    finally:
        moe_mod._make_routing_score = make_score


def run_moe(args):
    cfg = {"dsr1": _DSR1_MOE_CONFIG, "dsv41": _DSV41_MOE_CONFIG}.get(
        args.suite, _MOE_CONFIG
    )
    shared = cfg.get("shared_experts", 0)
    activation = moe_mod.ActivationType.Silu
    rows = []
    data_formats = {"dsv4": ["a8w4"], "dsv41": ["a4w4"], "dsr1": ["a4w4"]}.get(
        args.suite, _MOE_DATA_FORMATS
    )
    init_pairs = _init_pairs(args, defaults=(("uniform", "auto"),))
    # A UT that takes shared_experts routes them itself and counts their bytes;
    # older ones get the shared expert pinned into the routing here.
    native_shared = "shared_experts" in inspect.signature(moe_mod.run_moe).parameters
    shared_kwargs = {"shared_experts": shared} if shared and native_shared else {}
    for tokens, fmt, (data_init, scale_init) in itertools.product(
        cfg["tokens"], data_formats, init_pairs
    ):
        label = (
            f"moe/fmt={fmt}/tokens={tokens}/experts={cfg['experts']}/"
            f"topk={cfg['topk']}/shared={shared}/hd={cfg['model_dim']}/"
            f"id={cfg['inter_dim']}/data={data_init}/scale={scale_init}/"
            f"seed={args.seed}"
        )
        active = [None]
        routing = (
            _pinned_shared_experts(shared, active)
            if shared and not native_shared
            else contextlib.nullcontext()
        )
        with _smi_case(label), _capture() as box, routing, _ut_timing():
            moe_mod.set_data_format(fmt)
            metrics = moe_mod.run_moe(
                fmt,
                experts=cfg["experts"],
                tokens=tokens,
                topk=cfg["topk"],
                model_dim=cfg["model_dim"],
                inter_dim=cfg["inter_dim"],
                activation=activation,
                use_bias=cfg["use_bias"],
                kernel_bench=True,
                seed=args.seed,
                data_init=data_init,
                scale_init=scale_init,
                check_aot_cache=False,
                raise_on_fail=False,
                **shared_kwargs,
            )
        us1, us2 = metrics.get("gemm1_us"), metrics.get("gemm2_us")
        rows.append(
            {
                "data_format": fmt,
                "act": cfg["activation"],
                "token": tokens,
                "model_dim": cfg["model_dim"],
                "inter_dim": cfg["inter_dim"],
                "E": cfg["experts"],
                "topk": cfg["topk"],
                "shared": shared or None,
                "active_E": active[0],
                "data_init": data_init,
                "scale_init": scale_init,
                "seed": args.seed,
                "pass": metrics["passed"],
                "gemm1_us": us1,
                "gemm1 TFLOPS": metrics.get("gemm1_tflops"),
                "gemm1 GB/s": metrics.get("gemm1_bandwidth_gbs"),
                "gemm2_us": us2,
                "gemm2 TFLOPS": metrics.get("gemm2_tflops"),
                "gemm2 GB/s": metrics.get("gemm2_bandwidth_gbs"),
                "kernel": " + ".join(_kernel_names(box[0].splitlines())) or None,
            }
        )
    _print_table("flydsl_grouped_gemm (kernel, silu)", rows, keep=_MOE_KEEP)


def run_gemm(args):
    # Hardware throughput sweep only. Functional/UT mode belongs in the source
    # op test and is intentionally not exposed by this performance driver.
    init_pairs = _init_pairs(
        args, defaults=(("constant", "constant"), ("uniform", "auto"))
    )
    rows = []
    with _silence():
        for (M, N, K), (di, si), intype, outtype in itertools.product(
            _GEMM_A4W4_SHAPES,
            init_pairs,
            ["mxfp4", "nvfp4"],
            ["bf16", "fp8"],
        ):
            with _smi_case(
                f"gemm_a4w4/intype={intype}/out={outtype}/M={M}/N={N}/K={K}/"
                f"data={di}/scale={si}/seed={args.seed}"
            ), _capture() as box:
                row = gemm_mod.test_gemm(
                    intype,
                    M,
                    N,
                    K,
                    1,
                    outtype,
                    di,
                    si,
                    seed=args.seed,
                    mode="perf",
                )
            if row is not None:
                _attach_kernel_profiles(
                    {"rows": [row]}, _profile_kernel_blocks(box[0].splitlines())
                )
            rows.append(row)
    _print_table("gemm_a4w4 (perf)", rows, keep=_GEMM_KEEP)


def run_f8gemm(args):
    # Generic MXFP8 hardware sweep. DSv4's projection path uses the separate
    # a8w8_blockscale runner below, not this F8GEMM kernel family.
    rows = []
    with _silence():
        cases = [
            ("hardware", intype, M, N, K, di, si)
            for (di, si), intype in itertools.product(
                _init_pairs(
                    args,
                    defaults=(("constant", "constant"), ("uniform", "auto")),
                ),
                ["a8w8", "a8w4"],
            )
            for M, N, K in _F8GEMM_PERF_SHAPES[intype]
        ]
        for workload, intype, M, N, K, di, si in cases:
            with _smi_case(
                f"mxfp8fp4gemm/intype={intype}/M={M}/N={N}/K={K}/"
                f"data={di}/scale={si}/seed={args.seed}"
            ), _capture() as box:
                row = f8gemm_mod.test_gemm(
                    intype,
                    M,
                    N,
                    K,
                    1,
                    data_init=di,
                    scale_init=si,
                    seed=args.seed,
                    mode="perf",
                )
            if row is not None:
                row["workload"] = workload
                _attach_kernel_profiles(
                    {"rows": [row]}, _profile_kernel_blocks(box[0].splitlines())
                )
            rows.append(row)
    _print_table(f"mxfp8fp4gemm ({args.suite})", rows, keep=_GEMM_KEEP)


def run_a8w8_blockscale(args):
    """Run DSv4 FP8 blockscale linear projections across decode/prefill M;
    --dsv41 runs V4.1's MXFP8 (32x32 e8m0) linears instead."""
    if args.suite == "dsv41":
        _run_child(
            "gemm_a8w8_blockscale (V4.1, 32x32 e8m0)",
            [
                sys.executable,
                "op_tests/test_gemm_a8w8_blockscale.py",
                "-m",
                *map(str, _DSV41_STEP_TOKENS),
                "-nk",
                *(f"{n},{k}" for n, k in _DSV41_A8W8_NK),
                "--ck_preshuffle",
                "True",
                "--w-scale-block",
                "32x32",
                *(["--data-init", *args.data_init] if args.data_init else []),
                *(["--scale-init", *args.scale_init] if args.scale_init else []),
                "--seed",
                str(args.seed),
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            extract=_json_tables,
            structured=True,
            ut_timing=True,
        )
        return
    env = os.environ.copy()
    nk_shapes = (
        (2048, 7168),
        (7168, 16384),
        (6144, 7168),
        (7168, 3072),
        (65536, 1536),
        (8192, 1536),
    )

    def run_case(tokens, shapes, init_pairs, label):
        _run_child(
            label,
            [
                sys.executable,
                "op_tests/test_gemm_a8w8_blockscale.py",
                "-m",
                *map(str, tokens),
                "-nk",
                *(f"{n},{k}" for n, k in shapes),
                "--ck_preshuffle",
                "True",
                "--flydsl",
                "--data-init",
                *(data for data, _ in init_pairs),
                "--scale-init",
                *(scale for _, scale in init_pairs),
                "--seed",
                str(args.seed),
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=env,
            extract=_json_tables,
            structured=True,
        )

    init_pairs = _init_pairs(
        args, defaults=(("constant", "constant"), ("uniform", "auto"))
    )
    run_case(
        _A8W8_BLOCKSCALE_TOKENS,
        nk_shapes,
        init_pairs,
        "gemm_a8w8_blockscale (DSv4)",
    )


def _run_a16w16_dsv41(args):
    """V4.1's BF16 GEMMs (_DSV41_A16W16) as ATOM calls them: tgemm.mm on a
    2-D activation, with the layer's output dtype."""
    _unused_scale_init(args, "a16w16")
    otypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    out_bytes = {"bf16": 2, "fp32": 4}
    rows = []
    for data_init in args.data_init or ["norm"]:
        gen = make_generator(args.seed)
        for layer, n, K, otype, ms in _DSV41_A16W16:
            B = fill((n, K), data_init, gen, dtype=torch.bfloat16, device="cuda")
            for M in ms:
                row = {"layer": layer, "data_init": data_init, "M": M, "N": n}
                row.update({"K": K, "out": otype})
                try:
                    A = fill(
                        (M, K), data_init, gen, dtype=torch.bfloat16, device="cuda"
                    )
                    ref = A.float() @ B.float().t()
                    with _smi_case(
                        f"a16w16/{layer}/M={M}/N={n}/K={K}/data={data_init}"
                    ), _capture() as box, _ut_timing():
                        Y, us = run_perftest(
                            tuned_gemm_mod.tgemm.mm,
                            A,
                            B,
                            None,
                            otypes[otype],
                            num_rotate_args=0,
                        )
                        err = checkAllclose(
                            Y.float(),
                            ref,
                            msg=f"a16w16 {layer} m={M} n={n} k={K}",
                            rtol=0.1,
                            atol=0.5,
                        )
                except Exception as exc:  # noqa: BLE001
                    # One shape must not end the sweep.
                    row["err_msg"] = f"{type(exc).__name__}: {exc}"
                    rows.append(row)
                    continue
                # No torch.cuda.empty_cache() between cases: on gfx1250
                # (20261208, aiter 26f7ca3bd) it makes the next fp32 reference
                # GEMM (hipBLASLt) fault, at the draft lm_head's M=320..560.
                row.update({"us": float(us), "TFLOPS": 2.0 * M * n * K / us / 1e6})
                # Bytes moved: bf16 A and W once each, plus the output in its
                # dtype (fp32 for the compressor's wkv_gate).
                nbytes = (M * K + n * K) * 2 + M * n * out_bytes[otype]
                row["TB/s"] = nbytes / us / 1e6
                row["err"] = err
                if err is not None and float(err) > _A16W16_MAX_ERR:
                    row["err_msg"] = f"WRONG RESULT: err={float(err):g}"
                    _note_failure(f"a16w16 {layer} M={M}", row["err_msg"])
                row["kernel"] = " + ".join(_kernel_names(box[0].splitlines())) or None
                rows.append(row)
    _print_table(
        "gemm_a16w16_tuned (V4.1)",
        rows,
        keep=["layer", "data_init", "M", "N", "K", "out", "us", "TFLOPS", "TB/s"]
        + ["kernel", "err"],
    )


def run_a16w16(args):
    """Run the DSv4 BF16 linear shapes through the tuned GEMM dispatcher;
    --dsv41 runs V4.1's (see _run_a16w16_dsv41)."""
    if args.suite == "dsv41":
        _run_a16w16_dsv41(args)
        return
    batch, K = 1, 7168
    rows = []
    _unused_scale_init(args, "a16w16")
    data_inits = args.data_init or ["norm"]
    generators = {dist: make_generator(args.seed) for dist in data_inits}
    for data_init, M, n in itertools.product(data_inits, _A16W16_MS, _A16W16_NS):
        # N=32320/129280 is lm_head (the DeepSeek vocab, whole and TP4-sharded).
        # See _A16W16_WIDE_N: this is the one shape rule left here, and it is
        # about what DSv4 runs, not about what the kernel can do.
        if n > _A16W16_WIDE_N and M > _A16W16_WIDE_N_MAX_M:
            rows.append(
                {
                    "data_init": data_init,
                    "seed": args.seed,
                    "batch": batch,
                    "M": M,
                    "N": n,
                    "K": K,
                    "err_msg": f"skipped: N>{_A16W16_WIDE_N} is lm_head, "
                    f"capped at M<={_A16W16_WIDE_N_MAX_M}",
                }
            )
            continue
        # Exercise the same backend selected by the global tuned CSV rather than
        # forcing every shape through the Opus-only regression helper.
        try:
            A = fill(
                (batch, M, K),
                data_init,
                generators[data_init],
                dtype=torch.bfloat16,
                device="cuda",
            )
            B = fill(
                (n, K),
                data_init,
                generators[data_init],
                dtype=torch.bfloat16,
                device="cuda",
            )
            ref = torch.einsum("bmk,nk->bmn", A.float(), B.float()).to(torch.bfloat16)
            with _smi_case(
                f"a16w16/batch={batch}/M={M}/N={n}/K={K}/"
                f"data={data_init}/seed={args.seed}"
            ), _capture() as box:
                Y, us = run_perftest(
                    tuned_gemm_mod.gemm_a16w16,
                    A,
                    B,
                    None,
                    torch.bfloat16,
                    num_iters=101,
                    num_warmup=2,
                    num_rotate_args=0,
                )
                err = checkAllclose(
                    Y,
                    ref,
                    msg=f"a16w16 b={batch} m={M} n={n} k={K}",
                    rtol=0.1,
                    atol=0.5,
                )
        except Exception as exc:  # noqa: BLE001 - one shape must not end the sweep
            rows.append(
                {
                    "data_init": data_init,
                    "seed": args.seed,
                    "batch": batch,
                    "M": M,
                    "N": n,
                    "K": K,
                    "err_msg": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        captured = box[0].splitlines()
        row = {
            "data_init": data_init,
            "seed": args.seed,
            "batch": batch,
            "M": M,
            "N": n,
            "K": K,
            "us": float(us),
            "TFLOPS": 2.0 * batch * M * n * K / float(us) / 1e6,
            "err": err,
        }
        # float(): checkAllclose returns a bare 0 for a clean compare but a
        # numpy/torch scalar for a mismatch, and only one of those formats.
        if err is not None and float(err) > _A16W16_MAX_ERR:
            row["err_msg"] = (
                f"WRONG RESULT: err={float(err):g} " f"> {_A16W16_MAX_ERR:g}"
            )
            _note_failure(f"a16w16 M={M} N={n} K={K}", row["err_msg"])
        # Which kernel served this shape: the selected backend alone does not
        # identify the concrete kernel that reached the GPU.
        row["kernel"] = " + ".join(_kernel_names(captured)) or None
        rows.append(row)
    _print_table(
        "gemm_a16w16_tuned (DSv4)",
        rows,
        keep=[
            "data_init",
            "seed",
            "batch",
            "M",
            "N",
            "K",
            "us",
            "TFLOPS",
            "kernel",
            "err",
        ],
    )


def run_a8w8_bmm(args):
    """V4.1 attention wo_a (_DSV41_WO_A): the grouped MXFP8 GEMM ATOM's
    _project_out runs, through both aiter entries. ``fused_quant`` is the one
    ATOM takes when aiter supports it: it writes the (e4m3, e8m0) pair wo_b
    reads. ``bf16`` is the unfused entry, the reference the fused codes are
    checked against."""
    from aiter.benchmark_data_init import fill_fp8, fill_scale_e8m0
    from aiter.ops.batched_gemm_op_a8w8 import (
        batched_gemm_a8w8_mxscale_bpreshuffle,
        batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant,
        batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported,
    )
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_to_f32

    groups, n, k = _DSV41_WO_A
    e8m0 = torch.float8_e8m0fnu
    rows = []
    for data_init, scale_init in _init_pairs(args, defaults=(("uniform", "auto"),)):
        gen = make_generator(args.seed)
        w = fill_fp8((groups * n, k), data_init, gen)
        w_scale = fill_scale_e8m0((groups, n // 32, k // 32), scale_init, gen)
        w_scale = w_scale.view(e8m0)
        w_ref = w.float().view(groups, n, k) * e8m0_to_f32(w_scale).repeat_interleave(
            32, 1
        ).repeat_interleave(32, 2)
        w_shuffled = shuffle_weight(w, layout=(16, 16)).view(groups, n, k)
        fused = batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant_supported(
            tuple(w_scale.shape), n, k
        )
        for m in _DSV41_STEP_TOKENS:
            row = {"data_init": data_init, "scale_init": scale_init, "M": m}
            row.update({"batch": groups, "N": n, "K": k})
            flops = 2.0 * m * groups * n * k
            # Bytes moved per entry: A as fp8 codes + e8m0 1x32 scales, B as
            # fp8 codes + e8m0 32x32 scales, and the output: bf16 for the bf16
            # entry, fp8 codes + e8m0 1x32 scales for fused_quant.
            in_bytes = m * groups * k * (1 + 1 / 32) + groups * n * k * (1 + 1 / 1024)
            out_bytes = {
                "bf16": m * groups * n * 2,
                "fused_quant": m * groups * n * (1 + 1 / 32),
            }
            try:
                x = fill_fp8((m, groups, k), data_init, gen)
                x_scale = fill_scale_e8m0((m, groups, k // 32), scale_init, gen)
                x_scale = x_scale.view(e8m0)
                x_ref = x.float() * e8m0_to_f32(x_scale).repeat_interleave(32, 2)
                ref = torch.einsum("mgk,gnk->mgn", x_ref, w_ref)
                del x_ref
                with _smi_case(
                    f"a8w8_bmm/M={m}/B={groups}/N={n}/K={k}/data={data_init}"
                ), _capture() as box, _ut_timing():
                    y, us = run_perftest(
                        batched_gemm_a8w8_mxscale_bpreshuffle,
                        x,
                        w_shuffled,
                        x_scale,
                        w_scale,
                    )
                    row["bf16 us"] = float(us)
                    row["bf16 TFLOPS"] = flops / us / 1e6
                    row["bf16 TB/s"] = (in_bytes + out_bytes["bf16"]) / us / 1e6
                    row["bf16 err"] = checkAllclose(
                        y.float(), ref, msg=f"a8w8_bmm bf16 m={m}"
                    )
                    if fused:
                        (y8, y_scale), us = run_perftest(
                            batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant,
                            x,
                            w_shuffled,
                            x_scale,
                            w_scale,
                        )
                        row["fused_quant us"] = float(us)
                        row["fused_quant TFLOPS"] = flops / us / 1e6
                        row["fused_quant TB/s"] = (
                            (in_bytes + out_bytes["fused_quant"]) / us / 1e6
                        )
                        # The codes must be quantize_fp8 of the bf16 output:
                        # within e4m3's half ulp, or its subnormal step.
                        scale = e8m0_to_f32(y_scale).view(m, -1, 1)
                        got = y8.float().view(m, -1, 32) * scale
                        want = y.float().view(m, -1, 32)
                        bad = (got - want).abs() > want.abs() / 12 + scale / 512
                        row["fused_quant err"] = bad.float().mean().item()
            except Exception as exc:  # noqa: BLE001
                # One shape must not end the sweep.
                row["err_msg"] = f"{type(exc).__name__}: {_first_line(exc)}"
                rows.append(row)
                continue
            for name in ("bf16", "fused_quant"):
                err = row.get(f"{name} err")
                if err is not None and float(err) > 0.05:
                    row["err_msg"] = f"WRONG RESULT: {name} err={float(err):g}"
                    _note_failure(f"a8w8_bmm {name} M={m}", row["err_msg"])
            profiles = _profile_kernel_blocks(box[0].splitlines())
            for name, kernels in zip(("bf16", "fused_quant"), profiles):
                row[f"{name} kernel"] = " + ".join(kernels)
            rows.append(row)
    _print_table(
        "bmm_a8w8_mx32 wo_a (V4.1)",
        rows,
        keep=[
            "data_init",
            "scale_init",
            "M",
            "batch",
            "N",
            "K",
            "fused_quant us",
            "fused_quant TFLOPS",
            "fused_quant TB/s",
            "fused_quant kernel",
            "fused_quant err",
            "bf16 us",
            "bf16 TFLOPS",
            "bf16 TB/s",
            "bf16 kernel",
            "bf16 err",
        ],
    )


def run_mega_moe(args):
    """Run the four-rank DSv4 Mega MoE path vs its base combine, a4w4 and a8w4."""
    # The child ranks need GPU 0 as well. Release any cached allocations held by
    # this orchestration process before torchrun starts the four workers.
    torch.cuda.empty_cache()
    env = os.environ.copy()
    # No MORI_SHMEM_HEAP_SIZE default here, for two independent reasons.
    #
    # Raising it sweep-wide took the machine down: the heap is preallocated per
    # rank for every case, not sized per case, so 16 GB became 64 GB reserved on
    # every one of them and b45-2 hard-rebooted at tokens/rank=512 -- long
    # before the case it was meant to help.
    #
    # And it would not have helped anyway. The 7.5 GB request at 65536 goes to
    # cco's VMM arena, not the shmem heap: "ccoMemAlloc: slot exhausted ... in
    # perRankSize=4294967296. Increase perRankVmmSize at ccoCommCreate". That
    # size is a ccoCommCreate argument with no environment variable behind it
    # (Communicator.DEFAULT_PER_RANK_VMM, 4 GiB), and
    # bench_mega_moe.py calls Communicator.init() without passing it.
    # MORI_SHMEM_HEAP_SIZE is read only in mori/src/shmem/init.cpp and feeds a
    # different allocator. The same error also prints "Hint: Increase via
    # MORI_SHMEM_HEAP_SIZE" -- that hint is what points the wrong way.
    env.update({"MORI_V2_KERNEL_BACKEND": "hip", "MEGA_DISPATCH": "mori"})
    # AITER_FORCE_A8W4 selects the grouped kernel's ACTIVATION dtype (0 -> fp4,
    # 1 -> fp8); the weights are mxfp4 either way and -q only picks their layout,
    # so the env var and the quant key have to move together.
    # base+Mega: stage2_fused=both runs the plain fused_moe + mori combine and the
    # gemm2-fused Mega combine. The V4.1 recipe also fuses stage 1 (S1F) on an
    # fp4 dispatch wire.
    base_mega = ("base+Mega", ("--stage2_fused", "both"), {})
    if args.suite == "dsv41":
        shape = ("5120", "2304", "40")
        tokens_list = _DSV41_STEP_TOKENS
        quants = (("a4w4_mxfp4", "0"),)
        configs = (
            # base_mega (stage 1 unfused) is disabled for --dsv41 for now.
            # Stage 1 unfused needs mori main: 47df0dad (1111 image) hangs here.
            # base_mega,
            (
                "recipe S1F+Mega fp4 wire",
                (
                    "--stage1_fused",
                    "true",
                    "--stage2_fused",
                    "true",
                    "--dispatch_wire",
                    "fp4",
                ),
                _DSV41_MEGA_RECIPE_ENV,
            ),
        )
    else:
        shape = ("7168", "3072", "61")
        tokens_list = _MEGA_MOE_TOKENS
        quants = (("a4w4_mxfp4", "0"), ("a8w4_mxfp4", "1"))
        configs = (base_mega,)
    base_cmd = [
        # A hung case would stall the suite. SIGTERM lets torchrun stop its four
        # ranks; a kill of torchrun alone would leave them spinning on the GPUs.
        "timeout",
        "--kill-after=60",
        str(_MEGA_MOE_TIMEOUT_S),
        "torchrun",
        "--standalone",
        "--nproc_per_node=4",
        "op_tests/multigpu_tests/bench_mega_moe.py",
        "-e",
        "384",
        "-k",
        "6",
        "-hd",
        shape[0],
        "-id",
        shape[1],
        "--layers",
        shape[2],
        "--acc_verify",
        "0",
        "--profile_table",
        "0",
    ]
    data_inits = args.data_init or [None]
    _unused_scale_init(args, "mega_moe")
    for (
        tokens,
        (quant, force_a8w4),
        (label, flags, config_env),
        data_init,
    ) in itertools.product(tokens_list, quants, configs, data_inits):
        init_label = data_init or "native-default"
        case_env = {**env, "AITER_FORCE_A8W4": force_a8w4, **config_env}
        _run_child(
            f"mega_moe (tokens/rank={tokens}, {quant}, {label}, "
            f"init={init_label}, seed={args.seed})",
            [
                *base_cmd,
                "-tpr",
                str(tokens),
                "-q",
                quant,
                *flags,
                *(["--data-init", data_init] if data_init else []),
                "--seed",
                str(args.seed),
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            env=case_env,
            extract=_json_tables,
            kernels=False,
            structured=True,
        )


def run_mhc(args):
    """Run the DSv4 mHC fused-RMSNorm benchmark at M=512, N=7168."""
    _unused_scale_init(args, "mhc")

    def run_case(tokens, data_inits, label):
        _run_child(
            label,
            [
                sys.executable,
                "op_tests/test_mhc.py",
                "-n",
                "7168",
                "-m",
                *map(str, tokens),
                "--fuse_rmsnorm",
                "--res_shuffle",
                "--w_preshuffle_bf16",
                "--data-init",
                *data_inits,
                "--seed",
                str(args.seed),
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            extract=_json_tables,
            structured=True,
        )

    data_inits = args.data_init or ["norm"]
    run_case(_TOKENS, data_inits, "mhc (DSv4, fused RMSNorm)")


def run_qk_norm(args):
    """Run DSv4 QK norm + RoPE for prefill and decode token counts."""
    base_cmd = [
        sys.executable,
        "op_tests/test_flydsl_qk_norm_rope_quant.py",
        "--H",
        "128",
        "--D",
        "512",
        "--RD",
        "64",
        "--no-quant",
        "--qweight",
    ]
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _unused_scale_init(args, "qk_norm")
    data_inits = args.data_init or [None]

    def run_case(tokens, data_init):
        _run_child(
            f"qk_norm/T={','.join(map(str, tokens))}/H=128/D=512/RD=64/"
            f"qweight=both/swa=direct,paged/init={data_init or 'native-default'}/"
            f"seed={args.seed}",
            [
                *base_cmd,
                "-T",
                *map(str, tokens),
                *(["--data-init", data_init] if data_init else []),
                "--seed",
                str(args.seed),
            ],
            cwd=repo_root,
            extract=_json_tables,
            structured=True,
        )

    for data_init in data_inits:
        run_case(_TOKENS, data_init)


def run_score_qk(args):
    """Run DSv4 decode score-QK at batch 512 for short and long CSA KV."""
    _unused_scale_init(args, "score_qk")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_cmd = [
        sys.executable,
        "op_tests/op_benchmarks/triton/bench_deepgemm_attention.py",
        "--heads",
        "64",
        "--index_dim",
        "128",
        "-mtp",
        "0",
        "--kv_preshuffle",
        "--blocksize",
        "64",
    ]
    for tokens, (label, kv_length), data_init in itertools.product(
        _SCORE_QK_TOKENS,
        _SCORE_QK_KV_LENGTHS,
        args.data_init or ["norm"],
    ):
        _run_child(
            f"score_qk (decode, B={tokens}, {label} "
            f"CSA KV={kv_length}, init={data_init}, seed={args.seed})",
            [
                *base_cmd,
                "--batch",
                str(tokens),
                "-kv_length",
                kv_length,
                "--data-init",
                data_init,
                "--seed",
                str(args.seed),
            ],
            cwd=repo_root,
            extract=_json_tables,
            structured=True,
        )


def _score_qk_fp4_table(mode):
    """The child's tables (one a model) as one ``score_qk_fp4 <mode>`` table, a
    ``model`` column telling the rows apart. Profiler kernels are attached first,
    while each table's name still matches (as _mla_v4_ep_tables does)."""

    def extract(lines):
        rows = []
        for table, profiles in _profiled_json_tables(lines):
            _attach_kernel_profiles(table, profiles)
            rows += table["rows"]
        for row in rows:
            # A request's candidate rows re-read the same pages from L2 (prefill,
            # MTP > 1): TB/s would count every re-read, so only TFLOPS stays.
            if row.get("model") == "v41-cand" and (
                mode == "prefill" or int(row.get("mtp", 1)) > 1
            ):
                row.pop("TB/s", None)
        return (
            [json.dumps({"name": f"score_qk_fp4 {mode}", "rows": rows})] if rows else []
        )

    return extract


def run_score_qk_fp4(args):
    """Run MXFP4 paged MQA logits (OPUS) for the suite's model: a prefill and a
    decode table.

    --dsv4 runs V4; --dsv41 runs V4.1's ratio-2 full layers and its candidate
    layers (--ops score_qk_fp4 elsewhere runs V4). Perf tables only, no
    semantics sweep; see _SCORE_QK_FP4_SUITES.
    """
    _unsupported_init(args, "score_qk_fp4")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    suite = args.suite if args.suite in _SCORE_QK_FP4_SUITES else "dsv4"
    models, prefill_batches, mtps, batches = _SCORE_QK_FP4_SUITES[suite]
    base_cmd = [
        sys.executable,
        "op_tests/test_pa_mqa_logits_mxfp4_opus.py",
        "-m",
        *models,
        # Only V4.1's full layers take a ratio; V4 is CSA 4, the candidate layers 1.
        *(("--ratio", "2") if "v41-full" in models else ()),
    ]
    for mode, shape in (
        (
            "prefill",
            [
                # The UT's -q is a sequence's chunk; its prefill is 16384 rows a call.
                "-q",
                *(str(16384 // b) for b in prefill_batches),
                "-c",
                *_SCORE_QK_FP4_PREFILL_CTX,
            ],
        ),
        (
            "decode",
            [
                "--mtp",
                *mtps,
                "-b",
                *map(str, batches),
                "-c",
                *_SCORE_QK_FP4_DECODE_CTX,
            ],
        ),
    ):
        _run_child(
            f"score_qk_fp4 {mode} ({', '.join(models)})",
            [*base_cmd, "--modes", mode, *shape],
            cwd=repo_root,
            extract=_score_qk_fp4_table(mode),
            structured=True,
            ut_timing=args.suite == "dsv41",
        )


def _load_ut_head(path, stop):
    """A UT module whose sweep runs at import, loaded only up to `stop`."""
    src = Path(path).read_text()
    if stop not in src:
        raise RuntimeError(f"{path}: {stop!r} not found")
    mod = types.ModuleType(Path(path).stem)
    mod.__file__ = str(path)
    # The UT's sweep runs at import; load only its definitions.
    exec(compile(src.split(stop, 1)[0], str(path), "exec"), mod.__dict__)  # noqa: S102
    return mod


def run_topk(args):
    """DSv4.1 indexer top-k through op_tests/test_topk_per_row.py's tests."""
    _unsupported_init(args, "topk")
    path = Path(__file__).with_name("test_topk_per_row.py")
    with _silence():
        # Everything above its argument parser: the test functions.
        mod = _load_ut_head(path, "\ndef build_parser(")
    k, next_n = _DSV41_TOPK_K, _DSV41_TOPK_NEXT_N
    cases = [("prefill", m, None) for m in _DSV41_TOKENS] + [
        ("decode", b, w) for w in _DSV41_TOPK_WIDTHS for b in _DSV41_TOPK_BATCH
    ]
    tables = {"prefill": [], "decode": []}
    # No torch.device context here: the UT sets its own default device.
    with _ut_timing():
        for mode, size, width in cases:
            row = {"rows": size if mode == "prefill" else size * next_n, "top_k": k}
            if width:
                row.update({"batch": size, "next_n": next_n, "width": width})
            box = []
            try:
                with _capture() as box:
                    if mode == "prefill":
                        ret = mod.test_top_k_per_row_prefill(
                            size, 0, k, stable=True, write_values=False
                        )
                    else:
                        ret = mod.test_top_k_per_row_decode(
                            size, width, k, next_n, stable=True, write_values=False
                        )
                row.update(
                    {
                        key: ret.get(key)
                        for key in ("us", "all_close")
                        if isinstance(ret, dict)
                    }
                )
            except (RuntimeError, AssertionError, ValueError) as exc:
                row["err_msg"] = _first_line(exc)
            if box:
                _attach_kernel_profiles(
                    {"rows": [row]}, _profile_kernel_blocks(box[0].splitlines())
                )
            tables[mode].append(row)
            torch.cuda.empty_cache()
    for mode, rows in tables.items():
        _print_table(f"topk {mode} (V4.1 indexer, k={k}, stable, indices only)", rows)


def run_mori_ep(args):
    """Run MORI EPv2 dispatch/combine at the DSv4 MoE shape."""
    _unused_scale_init(args, "mori_ep")
    # The checkout supplies the benchmark script, while imports intentionally
    # resolve to the installed wheel. Adding mori/python to PYTHONPATH would
    # shadow that wheel with an unbuilt source tree and lose mori.cco.cco.
    mori = os.environ.get("MORI", "/app/mori")
    env = _without_smi(os.environ)
    env["MORI_SOCKET_IFNAME"] = "lo"
    env["GLOO_SOCKET_IFNAME"] = "lo"
    env["PYTHONUNBUFFERED"] = "1"
    backend = env.get("BACKEND", "hip")
    env.update(
        {
            "BACKENDS": backend,
            "MORI_V2_KERNEL_BACKEND": backend,
            "HIDDEN": env.get("HIDDEN", "7168"),
            "TOPK": env.get("TOPK", "6"),
            "EPR": env.get("EPR", "96"),
            "SWEEP": env.get("TOKENS", "64,128,256,512,1024,2048,4096,8192,16384"),
            "ITERS": env.get("ITERS", "200"),
            "WARMUP": "10",
            "MODES": env.get("MODES", "eager,graph"),
            "COMBINE_IN": env.get("COMBINE_IN", "inplace"),
            "CHECK": env.get("CHECK", "1"),
            "SEED": str(args.seed),
            "DBN": "",
            "DWPB": "",
            "CBN": "",
            "CWPB": "",
        }
    )
    # bench_ep.py reads DATA_INIT and DISP at import and builds the transport
    # for that pair, so neither axis can share a child process.
    for data_init, disp in itertools.product(
        args.data_init or ("norm",), _MORI_EP_DISP
    ):
        env["DATA_INIT"] = data_init
        env["DISP"] = disp
        note = " UNCHECKED" if disp in _MORI_EP_UNCHECKED else ""
        _run_child(
            f"mori_ep (DSv4 dispatch/combine, init={data_init}, disp={disp}, "
            f"combine=bf16{note})",
            [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={env.get('EP', '4')}",
                "tests/python/ops/dispatch_combine_v2/bench_ep.py",
            ],
            cwd=mori,
            env=env,
            extract=_lines(_quiet),
            timeout=3600,
            smi=False,
            outer_smi=True,
        )


def _perf_ratio(num, den):
    """triton/asm speed ratio as '1.03x'; 'nanx' when undefined."""
    if num is None or den is None or den == 0:
        return "nanx"
    return f"{num / den:.2f}x"


_MLA_V4_TP_CHILD_CODE = r"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "op_tests"))
import bench_gfx1250_combo as combo

args = argparse.Namespace(**json.loads(sys.argv[1]))
combo._JSON_OUTPUT = True
combo._run_mla_v4_decode_tp(args)
raise SystemExit(1 if combo._FAILURES else 0)
"""


def _mla_v4_ep_tables(lines, name, group):
    """Label the sparse-prefill child rows as the MLA decode EP result."""
    tables = []
    for table, profiles in _profiled_json_tables(lines):
        # Match profiler blocks while the table still has the child test's
        # original name.  The generic structured-child path cannot associate
        # them after this extractor relabels the table as MLA decode [EP].
        _attach_kernel_profiles(table, profiles)
        table["name"] = name
        rows = []
        for row in table["rows"]:
            mapped = {}
            for key, value in row.items():
                if key == "n":
                    mapped["batch"] = value
                elif key == "total_pages":
                    mapped["kv_seq_lens"] = value
                else:
                    mapped[key] = value
            rows.append({"scenario": "EP", "kv_group": group, **mapped})
        table["rows"] = rows
        tables.append(json.dumps(table))
    return tables


def _draft_mla_inputs(seqs, data_init, gen):
    """The draft attention's inputs as ATOM's _draft_src_kernel lays them out.

    Each sequence owns a contiguous run of _DSV41_DRAFT_RING window rows; its
    rows read the 128 valid slots in ring order, then the whole block. The
    index tensors keep DraftSrcBuffers' padded sizes (rows x ring, rows x
    width), which is the nnz the host's split choice reads.
    """
    heads, dim, width = _MLA_V41_ASM_HEADS, 512, _DSV41_DRAFT_WIDTH
    ring = _DSV41_DRAFT_RING
    rows = seqs * width
    dev = "cuda"

    def bf16(*shape, scale=0.5):
        out = fill(shape, data_init, gen, dtype=torch.float32, device=dev)
        return (out * scale).to(torch.bfloat16)

    # Anchors well past the window, each at a different ring phase.
    anchors = 4096 + torch.arange(seqs, device=dev)
    slot = torch.arange(ring, device=dev)
    context = anchors[:, None] - (anchors[:, None] - slot) % ring
    valid = context > anchors[:, None] - _MLA_V4_SWA_WINDOW
    seq = torch.arange(seqs, device=dev)
    per_seq = (seq[:, None] * ring + slot)[valid].view(seqs, -1)
    window = per_seq[:, None].expand(seqs, width, -1).reshape(-1)
    prefix = torch.full((rows * ring,), -1, dtype=torch.int32, device=dev)
    prefix[: window.numel()] = window.to(torch.int32)
    block = (seq[:, None, None] * width + torch.arange(width, device=dev)).expand(
        seqs, width, width
    )
    ramp = torch.arange(rows + 1, device=dev, dtype=torch.int32)
    return {
        "q": bf16(rows, heads, dim),
        "unified_kv": bf16(seqs * ring, dim),
        "kv_indices_prefix": prefix,
        "kv_indptr_prefix": ramp * _MLA_V4_SWA_WINDOW,
        "kv": bf16(rows, dim),
        "kv_indices_extend": block.reshape(-1).to(torch.int32),
        "kv_indptr_extend": ramp * width,
        "attn_sink": fill((heads,), data_init, gen, dtype=torch.float32, device=dev)
        * 0.25,
    }


def _draft_mla_ref(inp, softmax_scale):
    """fp32 softmax over each row's window + block keys, sink in the denominator."""
    q = inp["q"].float()
    rows = q.shape[0]
    window = inp["kv_indices_prefix"][: rows * _MLA_V4_SWA_WINDOW].long()
    keys = torch.cat(
        (
            inp["unified_kv"][window].view(rows, -1, q.shape[-1]),
            inp["kv"][inp["kv_indices_extend"].long()].view(rows, -1, q.shape[-1]),
        ),
        dim=1,
    ).float()
    scores = torch.einsum("rhd,rkd->rhk", q, keys) * softmax_scale
    sink = inp["attn_sink"].float().view(1, -1, 1).expand(rows, -1, 1)
    probs = torch.cat((scores, sink), dim=-1).softmax(-1)[..., :-1]
    return torch.einsum("rhk,rkd->rhd", probs, keys)


def _run_dsv41_draft_mla(args):
    """The DSpark draft layers' attention through ATOM's entry point, in-process.

    In-process so run_perftest rotates real copies of the inputs, as for the
    GEMMs: the UT child passes its inputs through a closure, so every timed
    call re-read the same tensors from cache, 30% under the decode trace.
    """
    from aiter.ops.pa_sparse_prefill_opus import pa_sparse_prefill_opus

    heads, dim, width = _MLA_V41_ASM_HEADS, 512, _DSV41_DRAFT_WIDTH
    keys = _MLA_V4_SWA_WINDOW + width
    softmax_scale = dim**-0.5
    rows = []
    for data_init in args.data_init or ["norm"]:
        gen = make_generator(args.seed)
        for seqs in _DSV41_DRAFT_SEQS:
            row = {"data_init": data_init, "seqs": seqs, "batch": seqs * width}
            row.update({"h": heads, "keys": keys})
            flops = 4.0 * seqs * width * heads * keys * dim
            try:
                inp = _draft_mla_inputs(seqs, data_init, gen)
                with _smi_case(
                    f"mla_v4_decode/DSpark draft/seqs={seqs}"
                ), _capture() as box, _ut_timing():
                    out, us = run_perftest(
                        pa_sparse_prefill_opus, **inp, softmax_scale=softmax_scale
                    )
                row["opus us"] = float(us)
                row["opus TFLOPS"] = flops / us / 1e6
                row["opus err"] = checkAllclose(
                    out.float(),
                    _draft_mla_ref(inp, softmax_scale),
                    rtol=1e-2,
                    atol=1e-2,
                    msg=f"DSpark draft mla seqs={seqs}",
                )
            except Exception as exc:  # noqa: BLE001
                # One shape must not end the sweep.
                row["err_msg"] = f"{type(exc).__name__}: {_first_line(exc)}"
                rows.append(row)
                continue
            if float(row["opus err"]) > 0.01:
                row["err_msg"] = f"WRONG RESULT: opus err={float(row['opus err']):g}"
                _note_failure(f"DSpark draft mla seqs={seqs}", row["err_msg"])
            profiles = _profile_kernel_blocks(box[0].splitlines())
            row["kernel"] = " + ".join(profiles[0]) if profiles else None
            rows.append(row)
    _print_table(
        "mla_v4 decode (V4.1 DSpark draft, H64, bf16 opus, window 128 + block 5, "
        "batch = seqs x 5)",
        rows,
    )


def run_mla_v4_decode(args):
    """Run the existing EP and TP tests serially in separate child processes;
    the --dsv41 DSpark draft table runs in-process."""
    _unused_scale_init(args, "mla_v4_decode")
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def run_ep_case(
        group,
        kv_seq_lens,
        topks,
        heads,
        precs,
        backends,
        name,
        batches=(_MLA_V4_EP_BATCH,),
    ):
        _run_child(
            name,
            [
                sys.executable,
                "op_tests/test_mla_sparse_prefill.py",
                "-n",
                *map(str, batches),
                "--h_q",
                str(heads),
                "-d",
                "512",
                "--total_pages",
                *map(str, kv_seq_lens),
                "--topk",
                *map(str, topks),
                "--window",
                str(_MLA_V4_SWA_WINDOW),
                "--prec",
                *precs,
                "--backend",
                *backends,
                "--num_kv_splits",
                "auto",
                "--no-verify",
                "--seed",
                str(args.seed),
                "--data-init",
                *(args.data_init or ["norm"]),
            ],
            cwd=repo_root,
            extract=lambda lines, name=name, group=group: _mla_v4_ep_tables(
                lines, name, group
            ),
            kernels=False,
            structured=True,
            ut_timing=args.suite == "dsv41",
        )

    if args.suite == "dsv41":
        full = [n for n in _DSV41_DECODE_TOKENS if n in _DSV41_MLA_DECODE_FULL]
        few = [n for n in _DSV41_DECODE_TOKENS if n not in full]
        for prec, backends in _DSV41_MLA_CASES:
            # One child per pool set; the report merges the two same-name tables.
            for batches, pools in (
                (full, _DSV41_MLA_POOLS),
                (few, _DSV41_MLA_DECODE_POOLS),
            ):
                if not batches:
                    continue
                run_ep_case(
                    "V4.1",
                    pools,
                    _DSV41_MLA_TOPK,
                    _MLA_V41_ASM_HEADS,
                    (prec,),
                    backends,
                    f"mla_v4 decode (V4.1, H64, {prec}, top-512 + window 128)",
                    batches=batches,
                )
        with _keep_going("mla_v4_decode [DSpark draft]"):
            _run_dsv41_draft_mla(args)
        return

    for group, kv_seq_lens, topks in _MLA_V4_EP_KV_GROUPS:
        run_ep_case(
            group,
            kv_seq_lens,
            topks,
            _MLA_V4_EP_HEADS,
            ("v4_fp8", "v41_fp8"),
            ("opus", "asm"),
            f"mla_v4 decode [EP] {group} (fp8 sparse prefill, opus vs asm)",
        )
        run_ep_case(
            group,
            kv_seq_lens,
            topks,
            _MLA_V41_ASM_HEADS,
            ("v41_fp4",),
            ("asm",),
            f"mla_v4 decode [EP] {group} (H64, v41_fp4, asm)",
        )

    tp_args = json.dumps(
        {
            "suite": args.suite,
            "data_init": args.data_init,
            "seed": args.seed,
            "mla_v4_kargpreld_shapes": args.mla_v4_kargpreld_shapes,
            "mla_v4_kargpreld_iters": args.mla_v4_kargpreld_iters,
            "mla_v4_kargpreld_warmup": args.mla_v4_kargpreld_warmup,
        }
    )
    _run_child(
        "mla_v4 decode [TP] (bf16, asm vs triton)",
        [sys.executable, "-c", _MLA_V4_TP_CHILD_CODE, tp_args],
        cwd=repo_root,
        extract=_json_tables,
        kernels=False,
        structured=True,
    )


def _run_mla_v4_decode_tp(args):
    """Run the existing kargpreld asm/Triton MLA decode comparison."""
    try:
        # This test sets torch's process-wide default device to CUDA at import.
        with _silence():
            import test_mla_v4_kargpreld as mla_v4_kargpreld_mod
    except Exception as exc:  # noqa: BLE001 - report a TP-local import failure
        reason = f"{type(exc).__name__}: {exc}"
        _print_table(
            "mla_v4 decode [TP] (bf16, asm vs triton)",
            [{"scenario": "TP", "err_msg": reason}],
        )
        _note_failure("mla_v4_decode [TP]", reason)
        return

    for mod in (mla_v4_kargpreld_mod, mla_v4_triton_mod):
        mod._PERF["num_iters"] = args.mla_v4_kargpreld_iters
        mod._PERF["num_warmup"] = args.mla_v4_kargpreld_warmup
    default_shapes = (
        _MLA_V4_DSV4_SHAPES if args.suite == "dsv4" else _MLA_V4_KARGPRELD_SHAPES
    )
    shapes = args.mla_v4_kargpreld_shapes or default_shapes
    group = "custom" if args.mla_v4_kargpreld_shapes else "default"

    # TODO: the model-local TP head count is 32, but the current gfx1250
    # test_mla_v4_kargpreld.py test and dispatcher do not enable qh32-q1.
    # Keep the existing supported head values until that kernel path is wired up.
    _run_mla_v4_decode_tp_block(args, shapes, group, mla_v4_kargpreld_mod)


def _run_mla_v4_decode_tp_block(args, shapes, group, mla_v4_kargpreld_mod):
    """Run the TP asm/Triton comparison and emit its table and SMI labels."""
    data_inits = args.data_init or ["norm"]
    rows = []
    with _silence():
        for (gqa, batch, ctx, split_kv), data_init in itertools.product(
            shapes, data_inits
        ):
            box = []
            row = {
                "scenario": "TP",
                "kv_group": group,
                "data_init": data_init,
                "seed": args.seed,
                "gqa_ratio": gqa,
                "batch": batch,
                "kv_seq_lens": ctx,
                "num_kv_splits": split_kv,
            }
            try:
                with _smi_case(
                    f"mla_v4_decode/scenario=TP/group={group}/gqa={gqa}/"
                    f"batch={batch}/ctx={ctx}/"
                    f"split={split_kv}/data={data_init}/seed={args.seed}"
                ), _capture() as box:
                    asm = mla_v4_kargpreld_mod.test_mla_v4_nm(
                        batch=batch,
                        kv_seq_lens=ctx,
                        q_seq_logical=1,
                        num_kv_splits=split_kv,
                        gqa_ratio=gqa,
                        attn_sink=True,
                        data_init=data_init,
                        seed=args.seed,
                    )
                    tri = mla_v4_triton_mod.bench_mla_v4_triton_perf(
                        gqa_ratio=gqa,
                        batch=batch,
                        kv_seq_lens=ctx,
                        num_kv_splits=split_kv,
                        data_init=data_init,
                        seed=args.seed,
                    )
                # Keep each UT's measured metrics together; no extra perf pass.
                for candidate, prefix in (
                    ("v4_nm", "asm"),
                    ("v4_nm_o16", "asm o16"),
                ):
                    for metric in ("us", "TFLOPS", "TB/s", "err"):
                        key = f"{candidate} {metric}"
                        if key in asm:
                            row[f"{prefix} {metric}"] = asm[key]
                for metric in ("us", "TFLOPS", "TB/s"):
                    row[f"triton {metric}"] = tri[metric]
                row["triton/asm"] = _perf_ratio(row["triton us"], row["asm us"])
                if "asm o16 us" in row:
                    row["triton/asm o16"] = _perf_ratio(
                        row["triton us"], row["asm o16 us"]
                    )
            except (RuntimeError, AssertionError, ValueError) as exc:
                msg = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
                row["err_msg"] = msg
            if box:
                _attach_kernel_profiles(
                    {"rows": [row]}, _profile_kernel_blocks(box[0].splitlines())
                )
            rows.append(row)
    for row in rows:
        row["dtype"] = "bf16"
    _print_table(
        "mla_v4 decode [TP] (bf16, asm vs triton)",
        rows,
        keep=_MLA_V4_COMPARE_KEEP,
    )


def run_inverse_rope(args):
    """Run DSv4 inverse RoPE + group quant at TP1/TP4 attention shapes."""
    _unused_scale_init(args, "inverse_rope")

    # -b is (n_local_heads, n_local_groups); 128,16 and 32,4 are V4-Pro at TP1
    # and TP4. The UT defaults to the two smallest configs instead, which never
    # reach these model shapes, so name them explicitly.
    def run_case(tokens, data_inits, label):
        _run_child(
            label,
            [
                sys.executable,
                "op_tests/test_inverse_rope_group_quant.py",
                "-b",
                "128,16",
                "32,4",
                "-s",
                *map(str, tokens),
                "-l",
                "n32k4",
                "--group-size",
                "32",
                "--data-init",
                *data_inits,
                "--seed",
                str(args.seed),
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            extract=_json_tables,
            structured=True,
        )

    data_inits = args.data_init or ["norm"]
    run_case(
        _INVERSE_ROPE_TOKENS,
        data_inits,
        "inverse_rope_group_quant (DSv4, TP1/TP4)",
    )


def run_mla_v4_prefill(args):
    """Run DSv4 H128 prefill and H64 V4.1 ASM over the same pools and budgets."""
    _unused_scale_init(args, "mla_v4_prefill")
    data_inits = args.data_init or ["norm"]

    def named(label):
        # The UT names every table "mla_sparse_prefill summary".
        return lambda lines: [
            json.dumps({**json.loads(t), "name": label}) for t in _json_tables(lines)
        ]

    def run_case(tokens, heads, pages, precs, topks, backends, init_values, label):
        _run_child(
            label,
            [
                sys.executable,
                "op_tests/test_mla_sparse_prefill.py",
                "-n",
                *map(str, tokens),
                "--h_q",
                str(heads),
                "-d",
                "512",
                "--total_pages",
                *map(str, pages),
                "--prec",
                *precs,
                # The shared UT selects supported backends for each precision
                # and head count; bf16 compares opus against triton.
                "--topk",
                *topks,
                "--window",
                str(_MLA_V4_SWA_WINDOW),
                "--backend",
                *backends,
                "--num_kv_splits",
                "auto",
                "--no-verify",
                "--seed",
                str(args.seed),
                "--data-init",
                *init_values,
            ],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            extract=named(label) if args.suite == "dsv41" else _json_tables,
            structured=True,
            ut_timing=args.suite == "dsv41",
        )

    if args.suite == "dsv41":
        for prec, backends in _DSV41_MLA_CASES:
            run_case(
                _DSV41_TOKENS,
                _MLA_V41_ASM_HEADS,
                _DSV41_MLA_POOLS,
                (prec,),
                _DSV41_MLA_TOPK,
                backends,
                data_inits,
                f"mla_v4 prefill (V4.1, H64, {prec}, top-512 + window 128)",
            )
        return

    for tokens in _MLA_PREFILL_TOKENS:
        run_case(
            (tokens,),
            _MLA_V4_EP_HEADS,
            (4096, 16384),
            ("v4_fp8", "v41_fp8", "bf16"),
            # 0 takes the whole pool; 512/1024 are DSv4 index_topk on V4-Flash
            # and V4-Pro.
            ("0", "512", "1024"),
            ("opus", "asm", "triton"),
            data_inits,
            f"mla_v4 prefill (M={tokens}, prec=v4_fp8/v41_fp8/bf16, "
            "pages=4096/16384)",
        )
        run_case(
            (tokens,),
            _MLA_V41_ASM_HEADS,
            (4096, 16384),
            ("v41_fp4",),
            ("0", "512", "1024"),
            ("asm",),
            data_inits,
            f"mla_v4 prefill (M={tokens}, H64, prec=v41_fp4, pages=4096/16384)",
        )


def _randn_or_const_inits(args, op):
    """Map --data-init onto the randn/const0.25 initializers attention UTs take."""
    _unused_scale_init(args, op)
    if args.data_init is None:
        return ["randn"]
    init_map = {"norm": "randn", "constant": "const0.25"}
    unsupported = [dist for dist in args.data_init if dist not in init_map]
    if unsupported:
        raise ValueError(
            f"{op} only exposes randn and const0.25 initialization; "
            f"cannot map --data-init {' '.join(unsupported)}"
        )
    return [init_map[dist] for dist in args.data_init]


def _import_quietly(op, table, module):
    """Import a UT module, or report the op as failed and return None."""
    try:
        with _silence():
            return __import__(module)
    except Exception as exc:  # noqa: BLE001 - report an op-local import failure
        reason = f"{type(exc).__name__}: {exc}"
        _print_table(table, [{"err_msg": reason}])
        _note_failure(op, reason)
        return None


def _first_line(exc):
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__


def _short_kernel(name):
    """Drop a templated kernel's argument list, keeping the functor it wraps."""
    name = name.removeprefix("void ")
    if "<" not in name:
        return name
    inner = re.search(r"::(\w+_kernel_cuda)\b", name)
    return f"{name.split('<', 1)[0]}<{inner.group(1) if inner else '...'}>"


def _attach_backend_kernels(row, backends, profiles):
    """One kernel column per timed backend, in the order the UT timed them.

    The UT runs one profiled perftest per backend it reports, so the profiler
    blocks map onto its "<backend> us" columns one to one.
    """
    timed = [name for name in backends if f"{name} us" in row]
    if len(profiles) != len(timed):
        row["kernel_trace_error"] = (
            f"{len(profiles)} profiler blocks for {len(timed)} timed backends"
        )
        return
    for name, kernels in zip(timed, profiles):
        row[f"{name} kernel"] = " + ".join(_short_kernel(k) for k in kernels)


@contextlib.contextmanager
def _ut_timing():
    """Time a case as the UT does on its own.

    With AITER_LOG_MORE=1, perftest also runs num_iters cuda.Event iterations
    before the profiled ones. Keep it on only inside get_trace_perf, which
    prints the kernel table after timing. A value the caller set is kept.
    """
    if _LOG_MORE_FROM_CALLER:
        yield
        return
    from aiter import test_common

    orig = test_common.get_trace_perf

    def get_trace_perf(*args, **kwargs):
        os.environ["AITER_LOG_MORE"] = "1"
        try:
            return orig(*args, **kwargs)
        finally:
            os.environ["AITER_LOG_MORE"] = "0"

    test_common.get_trace_perf = get_trace_perf
    os.environ["AITER_LOG_MORE"] = "0"
    try:
        yield
    finally:
        test_common.get_trace_perf = orig
        os.environ["AITER_LOG_MORE"] = "1"


@contextlib.contextmanager
def _fp32_kv_once(mod):
    """Upcast the reference KV once per case instead of once per sequence.

    _ref_mla_mi400 calls kv_buffer_ref.float() inside its per-sequence loop, a
    copy of the whole cache each time, which at the large batches never ends.
    .float() on an fp32 tensor returns it as is, so the result is unchanged.
    """
    ref = mod._ref_mla_mi400

    def once(case, q_ref, kv_buffer_ref, *args, **kwargs):
        return ref(case, q_ref, kv_buffer_ref.float(), *args, **kwargs)

    mod._ref_mla_mi400 = once
    try:
        yield
    finally:
        mod._ref_mla_mi400 = ref


def run_mla_decode(args):
    """DSR1 MLA decode: the QH128 page64 kv-shuffled fp8 asm kernel that
    mla_decode_fwd runs for ATOM_MLA_KV_SHUFFLED=1, one query per sequence."""
    table = "mla decode (DSR1, QH128 page64 kv-shuffled, fp8)"
    inits = _randn_or_const_inits(args, "mla_decode")
    mod = _import_quietly("mla_decode", table, "test_mla_decode_pagesize64")
    if mod is None:
        return
    fp8 = mod.dtypes.fp8
    rows = []
    with _silence(), torch.device("cuda"), _fp32_kv_once(mod), _ut_timing():
        for batch, ctx, init in itertools.product(
            _DSR1_BATCH, _DSR1_MLA_DECODE_CTX, inits
        ):
            if batch * ctx > _DSR1_MLA_DECODE_MAX_KV_TOKENS:
                continue
            row = {"batch": batch, "ctx_len": ctx, "nhead": 128, "init": init}
            box = []
            try:
                with _smi_case(
                    f"mla_decode/batch={batch}/ctx={ctx}/nhead=128/init={init}"
                ), _capture() as box:
                    row.update(
                        mod.test_mla(
                            batch, ctx, 128, 1, 1, 1, fp8, fp8, init, "kv_shuffled"
                        )
                    )
            except (RuntimeError, AssertionError, ValueError) as exc:
                row["err_msg"] = _first_line(exc)
            # The UT labels its one candidate by arch ("mi400"); it is the asm kernel.
            for key in [k for k in row if k.startswith("mi400 ")]:
                row["asm " + key.removeprefix("mi400 ")] = row.pop(key)
            if box:
                _attach_kernel_profiles(
                    {"rows": [row]}, _profile_kernel_blocks(box[0].splitlines())
                )
            rows.append(row)
            torch.cuda.empty_cache()
    _print_table(table, rows, keep=_MLA_DECODE_KEEP)


@contextlib.contextmanager
def _without_flydsl_fmha(mod):
    """Keep the varlen FMHA UT from adding its direct FlyDSL candidate."""
    saved = getattr(mod, "flydsl_flash_attn_varlen_fwd", None)
    mod.flydsl_flash_attn_varlen_fwd = None
    try:
        yield
    finally:
        mod.flydsl_flash_attn_varlen_fwd = saved


def run_mla_prefill(args):
    """DSR1 MLA prefill: causal varlen FMHA, 128 heads, qk 192 / v 128, timed
    as the ASM kernel and the public flash_attn_varlen_func route ATOM calls.
    DSR1 never reaches FlyDSL here (causal D192x128 stays on the ASM kernel
    unless AITER_ENABLE_EXPERIMENTAL is set), so its candidate is left out."""
    table = "mla prefill (DSR1, varlen FMHA D192x128, bf16, causal)"
    inits = _randn_or_const_inits(args, "mla_prefill")
    mod = _import_quietly("mla_prefill", table, "test_fmha_fwd_with_sink_varlen_asm")
    if mod is None:
        return
    rows = []
    with _silence(), torch.device("cuda"), _without_flydsl_fmha(mod), _ut_timing():
        for (scenario, seq, seqlens), init in itertools.product(
            _dsr1_prefill_cases(), inits
        ):
            tokens = sum(seqlens)
            row = {
                "scenario": scenario,
                "seq_len": seq,
                "num_seqs": len(seqlens),
                "tokens": tokens,
            }
            box = []
            try:
                with _smi_case(
                    f"mla_prefill/{scenario}/tokens={tokens}/seq={seq}/init={init}"
                ), _capture() as box:
                    row.update(
                        mod.test_fmha_fwd_with_sink_varlen_asm_perf(
                            192, 128, 128, 128, seqlens, True, init
                        )
                    )
            except (RuntimeError, AssertionError, ValueError) as exc:
                row["err_msg"] = _first_line(exc)
            if box:
                _attach_backend_kernels(
                    row,
                    ("asm", "public"),
                    _profile_kernel_blocks(box[0].splitlines()),
                )
            rows.append(row)
            torch.cuda.empty_cache()
    _print_table(table, rows, keep=_MLA_PREFILL_KEEP)


OPS = {
    "mha": run_mha,
    "moe": run_moe,
    "gemm": run_gemm,
    "f8gemm": run_f8gemm,
    "a8w8_blockscale": run_a8w8_blockscale,
    "a16w16": run_a16w16,
    "a8w8_bmm": run_a8w8_bmm,
    "mla_v4_decode": run_mla_v4_decode,
    "inverse_rope": run_inverse_rope,
    "mla_v4_prefill": run_mla_v4_prefill,
    "mhc": run_mhc,
    "qk_norm": run_qk_norm,
    "score_qk": run_score_qk,
    "score_qk_fp4": run_score_qk_fp4,
    "topk": run_topk,
    "mori_ep": run_mori_ep,
    "mega_moe": run_mega_moe,
    "mla_decode": run_mla_decode,
    "mla_prefill": run_mla_prefill,
}
# "gemm" (f4gemm a4w4) stays out: two back-to-back cases differing only in
# outtype (bf16 -> fp8) abort with HSA_STATUS_ERROR_MEMORY_FAULT, while each
# passes in a fresh process -- state leaking across cases, not a kernel bug.
#
# f8gemm has been seen reporting "0 us" / "inf TFLOPS" on part of its sweep.
# run_perftest times through the torch profiler, so a row like that means the
# profiler recorded no GPU work, not that the kernel was fast -- read it
# alongside the row's kernel column, which says whether anything reached the GPU.
PERF_OPS = ["mha", "moe", "f8gemm", "mla_v4_decode"]
DSV4_OPS = [
    "mega_moe",
    # mori's own EPv2 bench, not an aiter kernel, but it is the dispatch and
    # combine either MoE path pays for -- the sweep is incomplete without the
    # two all2all legs beside the GEMMs. Reads the benchmark from MORI=/app/mori
    # while exercising the installed package and its compiled extensions.
    "mori_ep",
    "moe",
    # "a8w8_blockscale" stays out of the default sweep, but NOT because the op is
    # dead on gfx1250 -- an earlier note here said that and it was wrong. The op
    # runs: 20260827, the six DSv4 (n,k) at -m 512 give err=0 at 1210-3564
    # TFLOPS, over ck / asm / flydsl.
    #
    # What kills it is one line of the UT. An earlier note here blamed #4773's
    # gluon tuning rows; that was wrong, and re-tuning would not have helped.
    # test_gemm_a8w8_blockscale.py:120 runs an extra "ck strided x_scale" check
    # on x_scale.transpose(0,1).contiguous().transpose(0,1) -- the same bytes
    # the measured call gets, but stride (1, M) instead of contiguous. #4406
    # added it to cover its own "honor strided x_scale" fix and gated it on
    # `if ck_preshuffle:` alone.
    #
    # Too wide a gate. The fp32 blockscale path does probe stride(0) != 1 to
    # learn the layout, so strided coverage means something there. The mxfp8_128
    # path this op runs (--flydsl --ck_preshuffle) does not: it declares the
    # layout with is_x_scale_transposed=True and never reads the stride
    # (gemm_op_a8w8.py:978-985 states the contract -- x_scale bytes are
    # column-major (K//128, M) inside a contiguous (M, K//128) tensor). So the
    # strided tensor exercises nothing real here; it only hands triton a
    # stride != 1 specialization that dies in make_llir.
    #
    # A/B 20260828, that line the only variable. The matrix is 162 cases: the
    # UT's 27-value default -m, times this op's six (n,k), M outer. As written
    # the sweep dies on case 2 (M=2, padded onto the M=16 row); with
    # .view(*x_scale.shape) it reaches case 160 -- so every M through 8192,
    # M=16 and M=64 among them. Those are exactly the M #4773's rows cover, so
    # the gluon kernel compiles and runs once the layout is right. (Case count
    # is derived from where the fault lands, not from a per-case log: _run_child
    # keeps only the last 30 lines, and a GPU fault is fatal, so reaching M's
    # 27th value is itself the proof the first 26 completed.)
    #
    # The patched sweep still ends in a GPU fault at its last M, but that is a
    # separate, older story: m=10240 n=7168 k=3072 run alone passes at err=0,
    # 1220 TFLOPS, split-K checks included. Same shape as a fresh process, so
    # state carried across cases -- see the f4gemm note above.
    #
    # The fix is upstream's call: that gate wants to be `ck_preshuffle and not
    # use_flydsl_fp8_scale`, matching how the asm/triton block below already
    # excludes this path. Narrowing the gate is the right shape of fix, not
    # rewriting the line as .view() -- the two calls differ only in stride, so
    # .view() would collapse them and drop coverage of the is_x_scale_tranposed
    # == False branch that #4406 added the line for. Evidence either way:
    # -m 16 -nk 2048,7168 --ck_preshuffle True passes the strided check with
    # the line untouched, and only adding --flydsl makes it crash.
    #
    # Back in the sweep because _A8W8_BLOCKSCALE_TOKENS now starts at 256,
    # which keeps every shape clear of the problematic tiny-M ranges while
    # retaining real DSv4 decode batches. M=512 was verified above across all
    # six (n,k); M=256 is also included in the workload sweep. The previous
    # 1024..65536 sweep was verified on 20260828,
    # rocm/fw-bringup:gfx1250-atom--20260827-ubench: 36/36 cases, err=0 on all,
    # 2207-7003 TFLOPS. That run also clears M=10240, the shape the earlier
    # sweep faulted on -- more evidence that fault was cross-case state and not
    # the shape.
    "a8w8_blockscale",
    "a16w16",
    "mla_v4_decode",
    "inverse_rope",
    "mla_v4_prefill",
    "mhc",
    "qk_norm",
    "score_qk",
    "score_qk_fp4",
]
DSV41_OPS = [
    "moe",
    "mega_moe",
    "mla_v4_decode",
    "mla_v4_prefill",
    "score_qk_fp4",
    "topk",
    # V4.1's dense GEMMs: MXFP8 linears, the grouped wo_a, the BF16 GEMMs.
    "a8w8_blockscale",
    "a8w8_bmm",
    "a16w16",
]
DSR1_OPS = ["moe", "mla_decode", "mla_prefill"]


def main():
    global _JSON_OUTPUT

    # get_gfx() lazily imports module_aiter_core and logs that import at INFO.
    # Silence only this probe; benchmark captures still need INFO profiler rows
    # so kernel names can be extracted from them.
    with _silence():
        gfx = get_gfx()
        _pin_arch(os.environ)
    if gfx not in SUPPORTED_GFX:
        print(f"combo bench targets {SUPPORTED_GFX} only; current {gfx} — skipping")
        return
    # Already pinned inside the silenced probe above. Children that inherit our
    # environ (env=None) get these too, not just ones handed an explicit env.

    p = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="combined gfx1250 asm-kernel perf bench (prints only summaries)",
    )
    suite = p.add_mutually_exclusive_group(required=True)
    suite.add_argument(
        "--perf",
        action="store_true",
        help=f"run hardware-oriented benchmarks (default ops: {', '.join(PERF_OPS)})",
    )
    suite.add_argument(
        "--dsv4",
        action="store_true",
        help=(
            "run the DeepSeek-V4 fixed-shape suite "
            f"(default ops: {', '.join(DSV4_OPS)})"
        ),
    )
    suite.add_argument(
        "--dsv41",
        action="store_true",
        help=(
            "run the DeepSeek-V4.1 fixed-shape suite "
            f"(default ops: {', '.join(DSV41_OPS)})"
        ),
    )
    suite.add_argument(
        "--dsr1",
        action="store_true",
        help=(
            "run the DeepSeek-R1 MLPerf fixed-shape suite "
            f"(default ops: {', '.join(DSR1_OPS)})"
        ),
    )
    p.add_argument(
        "--ops",
        nargs="*",
        choices=list(OPS),
        default=None,
        help=(
            "run these ops instead of the suite defaults. Any op is allowed, "
            "including ones held out of the defaults because they are broken "
            "on this arch (default: suite defaults)"
        ),
    )
    p.add_argument(
        "--data-init",
        nargs="+",
        choices=list(DATA_DISTS),
        default=None,
        help="override DATA initialization for supported ops",
    )
    p.add_argument(
        "--scale-init",
        nargs="+",
        choices=list(E8M0_SCALE_DISTS),
        default=None,
        help="override SCALE initialization for supported quantized ops",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed forwarded to supported ops (default: 0)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print record-oriented JSON instead of human-readable tables",
    )
    p.add_argument(
        "--smi-monitor",
        action="store_true",
        help=(
            "replay and sample each timed benchmark case; mori_ep instead "
            "samples each complete torchrun invocation"
        ),
    )
    p.add_argument(
        "--smi-device",
        type=int,
        default=0,
        help="HIP device ordinal sampled by amdsmi (default: 0)",
    )
    p.add_argument(
        "--smi-interval",
        type=float,
        default=0.05,
        help="amdsmi sampling interval in seconds (default: 0.05)",
    )
    p.add_argument(
        "--smi-duration",
        type=float,
        default=1.0,
        help="minimum replay window in seconds for each benchmark case (default: 1.0)",
    )
    # mha (SWA fwd asm) — fixed 4-shape grid; init sweep only
    p.add_argument(
        "--mha-init",
        type=str,
        nargs="*",
        default=["randn", "const0.25"],
        choices=["randn", "const0.25"],
    )
    # flydsl moe — fixed kernel-bench config (see _MOE_CONFIG)
    # mla_v4 (v4 nm kernarg-preload decode) axes
    p.add_argument(
        "--mla-v4-kargpreld-shapes",
        type=_int_quad,
        nargs="*",
        default=None,
        metavar="GQA,BATCH,CTX,SPLIT",
        help="Override the TP kargpreld grid as gqa,batch,ctx,split tuples; "
        "the DSv4 EP CSA/HCA grid remains fixed",
    )
    p.add_argument(
        "--mla-v4-kargpreld-iters",
        type=int,
        default=50,
        help="mla_v4_kargpreld timed iterations (default: 50)",
    )
    p.add_argument(
        "--mla-v4-kargpreld-warmup",
        type=int,
        default=2,
        help="mla_v4_kargpreld warmup iterations (default: 2)",
    )
    args = p.parse_args()
    _JSON_OUTPUT = args.json
    if args.smi_device < 0:
        p.error("--smi-device must be non-negative")
    if args.smi_interval <= 0:
        p.error("--smi-interval must be positive")
    if args.smi_duration <= 0:
        p.error("--smi-duration must be positive")

    if args.smi_monitor:
        with tempfile.NamedTemporaryFile(
            prefix="aiter_smi_", suffix=".jsonl", delete=False
        ) as smi_output:
            smi_output_path = smi_output.name
        os.environ.update(
            {
                "AITER_SMI_MONITOR": "1",
                "AITER_SMI_DEVICE": str(args.smi_device),
                "AITER_SMI_INTERVAL": str(args.smi_interval),
                "AITER_SMI_DURATION": str(args.smi_duration),
                "AITER_SMI_OUTPUT_PATH": smi_output_path,
                # Reference implementations timed by a few legacy UTs are not
                # hardware candidates and must not produce telemetry rows.
                "AITER_SMI_SKIP_FUNCTIONS": "run_torch,run_torch2",
            }
        )
    else:
        smi_output_path = None
        os.environ.pop("AITER_SMI_MONITOR", None)

    args.suite = (
        "dsv4"
        if args.dsv4
        else "dsv41" if args.dsv41 else "dsr1" if args.dsr1 else "perf"
    )
    default_ops = {"dsv4": DSV4_OPS, "dsv41": DSV41_OPS, "dsr1": DSR1_OPS}.get(
        args.suite, PERF_OPS
    )
    # --ops selects from every op, not just the suite's defaults: an op pulled
    # out of the defaults because it is broken on this arch still has to be
    # runnable by name to check whether a newer image fixed it. argparse already
    # rejects names outside OPS.
    selected_ops = args.ops or default_ops
    for name in selected_ops:
        with _keep_going(name):
            OPS[name](args)

    if args.smi_monitor:
        try:
            with open(smi_output_path, encoding="utf-8") as output:
                _collect_smi_rows(output)
        finally:
            os.unlink(smi_output_path)
        _print_table(
            f"amdsmi per benchmark case (device={args.smi_device}, "
            f"interval={args.smi_interval}s, min_duration={args.smi_duration}s)",
            _SMI_ROWS,
            keep=[
                "case",
                "rank",
                "device",
                "duration_s",
                "launches",
                "samples",
                "sample_status",
                "metric",
                "min",
                "mean",
                "median",
                "max",
                "n",
            ],
        )

    if _FAILURES:
        if _JSON_OUTPUT:
            _print_table(
                "combo failures",
                [{"op": label, "err_msg": why} for label, why in _FAILURES],
            )
        else:
            print(
                f"\n===== {len(_FAILURES)} failed, "
                f"{len(selected_ops)} ops selected =====",
                flush=True,
            )
            for label, why in _FAILURES:
                print(f"  {label}: {why}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
