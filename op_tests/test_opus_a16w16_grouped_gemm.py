# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""BF16 grouped GEMMs of a MoE grouped linear layer (OPUS gfx950 4-wave grouped kids), DeepGEMM interfaces.

Per expert g of one rank (rows of g = the tokens routed to it, M_e of them):
    fwd    Y_g  = X_g W[g]^T     m_grouped_bf16_gemm_nt_contiguous   W [G, N, K]
    dgrad  dX_g = dY_g W[g]      m_grouped_bf16_gemm_nn_contiguous   W [G, N, K] read as [G, K', N']
    wgrad  dW[g] += dY_g^T X_g   k_grouped_bf16_gemm_tn_contiguous   fp32 main_grad [G, N, K]
The padded contiguous layout: every group padded to get_mk_alignment_for_contiguous_layout() rows,
padding rows hold NaN (never read into a valid result). masked: inference decode, a [G, max_m, K].

Shapes (-c / --config): per-rank G and tokens ΣM of the training runs
    glm-*  GLM-5.3 (#37): 256 experts top-8, EP8 -> G = 32, ΣM = S
           fc1 (gate+up) fwd N x K = 4096 x 6144, fc2 6144 x 2048
    k3-*   Kimi-K3 LatentMoE (#35): 896 experts top-16 in the 3584 latent; EP8 -> G = 112, ΣM = 2S;
           single GPU G = 896, ΣM = 16S. fc1 (w1+w3) 6144 x 3584, fc2 (w2) 3584 x 3072
dgrad swaps N and K of fwd; wgrad's output is fwd's W [G, N, K] with K = M_e.
Token distributions (-t / --dist), mean M_e = ΣM / G:
    balanced   every group the mean
    deepgemm   mean x U(0.7, 1.3), every fourth group empty
    zipf       Zipf over a shuffled group order, max ~4x the mean, 10% of the groups empty
    one_group  every token in one group
    tiny       M_e uniform in [1, 63]
Edge cases (-p edge) cover packed M-grouped rows, shapes off the tile grid (N not a multiple of 8 /
of a tile, M-grouped K not a multiple of 64, odd, under one K tile), operands that end a device
allocation, more than 64 and more than 1024 groups, K-grouped bf16 / fp32 / fp32 += / fp32 = c +
with and without a split, layout checks, traps on unchecked layouts outside the contract, launcher
rejections, and FakeTensor / meta tracing. Repeated launches (-p repeat) run the same call --launches times, back
to back in bursts (nothing waits between the launches of a burst), every output bit-equal to the
first, checked one
(the plan kernels: a stale read gives a group the wrong rows).
Baselines: triton gmm / ptgmm / nptgmm (compact layout, no padding), SonicMoE grouped_gemm (#6483,
its default triton backend; wgrad: fp32 written, no accumulation), hipBLASLt hipb_grouped_mm /
hipb_multistream_mm (wgrad: bf16 written; whichever runs bf16 on the installed hipBLASLt), and
hipblaslt_dense: the dense hipBLASLt GEMM (torch.mm) of the same FLOPs (M = ΣM; wgrad K = ΣM), the
upper reference.
"TFLOPS" counts the real rows, "pad TFLOPS" (opus) the padded ones.
"""

import argparse
import functools
import itertools
import random
import subprocess
import sys

import pandas as pd
import torch
import triton

import aiter
import aiter.ops.opus.gemm_op_a16w16_grouped as grouped_mod
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.gradlib import hipb_grouped_mm, hipb_multistream_mm
from aiter.ops.opus import (
    get_mk_alignment_for_contiguous_layout,
    grouped_bf16_gemm_nn,
    grouped_bf16_gemm_nt,
    grouped_bf16_gemm_tn,
    k_grouped_bf16_gemm_tn_contiguous,
    m_grouped_bf16_gemm_nn_contiguous,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nt_masked,
)
from aiter.ops.sonicmoe import grouped_gemm as sonicmoe_grouped_gemm
from aiter.ops.triton.gemm.grouped.gmm import gmm, nptgmm, ptgmm
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]

# name: (G, ΣM per rank, {gemm: fwd (N, K)})
_GLM = {"fc1": (4096, 6144), "fc2": (6144, 2048)}
_K3 = {"fc1": (6144, 3584), "fc2": (3584, 3072)}
CONFIGS = {
    "glm-S2048": (32, 2048, _GLM),
    "glm-S8192": (32, 8192, _GLM),
    "glm-S69632": (32, 69632, _GLM),
    "k3-S8192-ep8": (112, 2 * 8192, _K3),
    "k3-S32768-ep8": (112, 2 * 32768, _K3),
    "k3-S8192-1gpu": (896, 16 * 8192, _K3),
}


def group_rows(num_groups, total, dist):
    """Rows per group (M_e) of one token distribution with total ΣM ~ total."""
    mean = total / num_groups
    if dist == "balanced":
        return [total // num_groups] * num_groups
    if dist == "deepgemm":
        return [
            0 if g % 4 == 3 else max(1, int(mean * random.uniform(0.7, 1.3)))
            for g in range(num_groups)
        ]
    if dist == "zipf":
        # weights rank^-s over the 90% non-empty groups, s set so that the largest is 4x the mean
        live = num_groups - num_groups // 10
        lo, hi = 0.0, 4.0
        for _ in range(50):
            s = (lo + hi) / 2
            w = [r**-s for r in range(1, live + 1)]
            lo, hi = (s, hi) if num_groups * w[0] / sum(w) < 4 else (lo, s)
        rows = [int(total * x / sum(w)) for x in w] + [0] * (num_groups - live)
        random.shuffle(rows)
        return rows
    if dist == "one_group":
        rows = [0] * num_groups
        rows[random.randrange(num_groups)] = total
        return rows
    if dist == "tiny":
        return [random.randint(1, 63) for _ in range(num_groups)]
    raise ValueError(dist)


def padded_layout(rows):
    """Padded contiguous layout: (start of each group, total rows, grouped_layout)."""
    align = get_mk_alignment_for_contiguous_layout()
    starts, total = [], 0
    for m in rows:
        starts.append(total)
        total += (m + align - 1) // align * align
    grouped_layout = torch.full((total,), -1, dtype=dtypes.i32)
    for g, (s, m) in enumerate(zip(starts, rows)):
        grouped_layout[s : s + m] = g
    return starts, total, grouped_layout


def to_padded(x, rows, starts, total):
    """The compact rows x [ΣM, D] in the padded layout, padding rows NaN."""
    out = torch.full((total, x.shape[1]), float("nan"), dtype=x.dtype)
    c = 0
    for s, m in zip(starts, rows):
        out[s : s + m] = x[c : c + m]
        c += m
    return out


@functools.cache
def hipb_backends():
    """The hipBLASLt grouped GEMMs that run bf16 here, name -> fn(a, b, cu_seqlens, out,
    a_is_transposed): hipb_grouped_mm (one grouped launch; needs a hipBLASLt with
    GroupedGemm::setMaxWorkspaceBytes and a bf16 grouped algorithm) and hipb_multistream_mm (one
    dense GEMM per group over several streams)."""
    found = {}
    for name, fn in (
        ("hipb_grouped_mm", hipb_grouped_mm),
        ("hipb_multistream_mm", hipb_multistream_mm),
    ):
        try:
            a = torch.zeros(1, 64, dtype=dtypes.bf16)
            fn(a, torch.zeros(1, 64, 64, dtype=dtypes.bf16), offsets([1]), a)
            found[name] = fn
        except (
            RuntimeError,
            ImportError,
        ) as e:  # build failed (here or in a concurrent process), or no bf16 algorithm
            aiter.logger.warning("%s unavailable, skipping it: %s", name, str(e)[:200])
    return found


@functools.cache
def sonicmoe_available():
    """The SonicMoE triton kernel does not compile with every triton release."""
    try:
        a = torch.zeros(1, 64, dtype=dtypes.bf16)
        sonicmoe_grouped_gemm(
            a, torch.zeros(1, 64, 64, dtype=dtypes.bf16), offsets([1]), out=a.clone()
        )
        return True
    except triton.CompilationError as e:
        aiter.logger.warning(
            "sonicmoe grouped_gemm unavailable, skipping it: %s", str(e)[:200]
        )
        return False


def mixed_rows(m):
    """M rows executed by the small-expert tile or the 256 / 192 / 128 mixed tiling."""
    if m <= 64:
        return 64 if m > 0 else 0
    best = None
    for a2 in range(2):
        for a1 in range(4):
            a0 = max(0, -(-(m - 192 * a1 - 128 * a2) // 256))
            cost = 100 * a0 + 91 * a1 + 65 * a2
            if best is None or cost < best[0]:
                best = (cost, 256 * a0 + 192 * a1 + 128 * a2)
    return best[1]


def offsets(rows):
    return torch.tensor([0, *itertools.accumulate(rows)], dtype=torch.int64)


def run_torch(a, b, layout, dtype=dtypes.fp32):
    """Reference of one group, computed in dtype: nt a @ b^T, nn a @ b, tn a^T @ b."""
    a, b = a.to(dtype), b.to(dtype)
    if layout == "nt":
        return a @ b.t()
    return a @ b if layout == "nn" else a.t() @ b


def check_groups(name, out_of, refs):
    """checkAllclose over every group (the reference one group at a time, with its tolerance);
    the worst mismatch fraction and the largest absolute error."""
    err, max_abs = 0.0, 0.0
    for g, ref, tol in refs():
        ref, out = ref.to(dtypes.fp32), out_of(g).to(dtypes.fp32)
        e = checkAllclose(
            ref, out, rtol=tol, atol=tol, msg=f"{name}: group {g} ", printLog=False
        )
        assert e == 0, f"{name}: group {g}: {e:.2%} of elements outside rtol/atol"
        err = max(err, e)
        if ref.numel():
            max_abs = max(max_abs, (out - ref).abs().max().item())
    return err, max_abs


def record(ret, name, us, flops, nbytes, err):
    ret[f"{name} us"] = us
    ret[f"{name} TFLOPS"] = flops / us / 1e6
    ret[f"{name} TB/s"] = nbytes / us / 1e6
    ret[f"{name} err"] = err


@benchmark()
def test_m_grouped(config, gemm, pass_, dist):
    """Time fwd (NT) and dgrad (NN) with already permuted padded and packed rows."""
    G, total, gemms = CONFIGS[config]
    N, K = gemms[gemm]
    layout = "nt" if pass_ == "fwd" else "nn"
    if layout == "nn":  # dgrad: dX [ΣM, K_in] = dY [ΣM, N_out] W[g] [N_out, K_in]
        N, K = K, N
    rows = group_rows(G, total, dist)
    starts, m_pad, grouped_layout = padded_layout(rows)
    m_sum = sum(rows)
    a_compact = torch.randn(m_sum, K, dtype=dtypes.bf16)
    a = to_padded(a_compact, rows, starts, m_pad)
    # W [G, N_out, K_in] of fwd; dgrad reads it as b [G, K, N]
    b = torch.randn((G, N, K) if layout == "nt" else (G, K, N), dtype=dtypes.bf16)
    b *= K**-0.5
    d = torch.empty(m_pad, N, dtype=dtypes.bf16)
    d_compact = torch.empty(m_sum, N, dtype=dtypes.bf16)
    valid = grouped_layout >= 0
    packed_layout = grouped_layout[valid]

    def refs():
        c = 0
        for g, m in enumerate(rows):
            yield g, run_torch(a_compact[c : c + m], b[g], layout), 1e-2
            c += m

    compact_rows = list(itertools.accumulate([0, *rows]))
    opus = (
        m_grouped_bf16_gemm_nt_contiguous
        if layout == "nt"
        else m_grouped_bf16_gemm_nn_contiguous
    )
    # name: (output buffer, launch, group g of the output)
    candidates = {
        # the DeepGEMM call: grouped_layout only, the plan kernel counts the rows of each group
        "opus": (
            d,
            lambda: opus(a, b, d, grouped_layout),
            lambda g: d[starts[g] : starts[g] + rows[g]],
        ),
        "opus_packed": (
            d_compact,
            lambda: opus(a_compact, b, d_compact, packed_layout),
            lambda g: d_compact[compact_rows[g] : compact_rows[g + 1]],
        ),
        # gmm's rhs is [G, K, N]: nt passes W as a transposed view
        "triton_gmm": (
            d_compact,
            lambda: gmm(
                a_compact,
                b.transpose(1, 2) if layout == "nt" else b,
                torch.tensor(rows, dtype=dtypes.i32),
                existing_out=d_compact,
            ),
            lambda g: d_compact[compact_rows[g] : compact_rows[g + 1]],
        ),
    }
    cu_seqlens = offsets(rows)
    # SonicMoE takes b [G, K, N]: fwd passes W as a transposed view
    b_sonic = b.transpose(1, 2) if layout == "nt" else b
    if sonicmoe_available():
        candidates["sonicmoe"] = (
            d_compact,
            lambda: sonicmoe_grouped_gemm(
                a_compact, b_sonic, cu_seqlens, out=d_compact
            ),
            lambda g: d_compact[compact_rows[g] : compact_rows[g + 1]],
        )
    hipb_calls = {}
    if "hipb_grouped_mm" in hipb_backends():
        # takes b [G, N, K]: dgrad needs a transposed copy of W (made outside the timing)
        b_hipb = b if layout == "nt" else b.transpose(1, 2).contiguous()
        hipb_calls["hipb_grouped_mm"] = lambda: hipb_grouped_mm(
            a_compact, b_hipb, cu_seqlens, d_compact
        )
    if "hipb_multistream_mm" in hipb_backends():
        # takes b [G, K, N], or [G, N, K] with b_is_transposed: no copy either way
        hipb_calls["hipb_multistream_mm"] = lambda: hipb_multistream_mm(
            a_compact, b, cu_seqlens, d_compact, False, None, layout == "nt"
        )
    for name, call in hipb_calls.items():
        candidates[name] = (
            d_compact,
            call,
            lambda g: d_compact[compact_rows[g] : compact_rows[g + 1]],
        )

    flops = 2 * m_sum * N * K
    nbytes = (m_sum * K + G * N * K + m_sum * N) * a.element_size()
    ret = {
        "gfx": get_gfx_runtime(),
        "G": G,
        "ΣM": m_sum,
        "M pad": m_pad,
        "N": N,
        "K": K,
    }
    for name, (out, fn, out_of) in candidates.items():
        _, us = run_perftest(fn)
        out.fill_(float("nan"))  # an unwritten valid row fails the comparison
        fn()
        err, _ = check_groups(name, out_of, refs)
        record(ret, name, us, flops, nbytes, err)
        if name == "opus":
            # the rows the kernel runs: each group's mixed-height tiles
            run_rows = sum(mixed_rows(m) for m in rows)
            ret["opus pad TFLOPS"] = 2 * run_rows * N * K / us / 1e6
            assert not torch.isnan(d[valid]).any()

    # the dense hipBLASLt GEMM of the same FLOPs (M = ΣM, the first group's B)
    w = b[0] if layout == "nt" else b[0].t()  # [N, K] (nn: an N-contiguous view)
    y = torch.empty(m_sum, N, dtype=dtypes.bf16)
    _, us = run_perftest(lambda: torch.mm(a_compact, w.t(), out=y))
    y.fill_(float("nan"))
    torch.mm(a_compact, w.t(), out=y)
    err = checkAllclose(
        run_torch(a_compact, w, "nt"),
        y.to(dtypes.fp32),
        msg="hipblaslt_dense",
        printLog=False,
    )
    assert err == 0, f"hipblaslt_dense: {err:.2%} of elements outside rtol/atol"
    record(ret, "hipblaslt_dense", us, flops, (m_sum * K + N * K + m_sum * N) * 2, err)
    return ret


@benchmark()
def test_k_grouped(config, gemm, dist):
    """wgrad: dW[g] (+)= dY_g^T X_g, dY [ΣM, N], X [ΣM, K], dW [G, N, K] (W of fwd)."""
    G, total, gemms = CONFIGS[config]
    N, K = gemms[gemm]
    rows = group_rows(G, total, dist)
    starts, m_pad, _ = padded_layout(rows)
    m_sum = sum(rows)
    # scaled so the sums are O(1) at the mean M_e
    scale = max(m_sum / G, 1) ** -0.25
    dy_compact = (torch.randn(m_sum, N) * scale).to(dtypes.bf16)
    x_compact = (torch.randn(m_sum, K) * scale).to(dtypes.bf16)
    dy = to_padded(dy_compact, rows, starts, m_pad)  # padding rows NaN: never read
    x = to_padded(x_compact, rows, starts, m_pad)
    ks = torch.tensor(rows, dtype=dtypes.i32)
    compact_rows = list(itertools.accumulate([0, *rows]))

    # the initial main_grad: distinct per element and group, computed (a copy would double the memory)
    pattern = torch.arange(N * K, dtype=dtypes.fp32).view(N, K)

    def init(g):
        return torch.sin(pattern * (1e-3 * (g + 1)))

    def init_all():
        for g in range(G):
            main_grad[g] = init(g)

    # fp32 dW sums K_g = M_e products in fp32: against an fp64 reference the largest error grows
    # ~1e-8 K_g at these magnitudes (one sequential fp32 sum; measured 1.5e-4 at K_g = 16384, and the
    # torch fp32 matmul is twice that, too coarse a reference), two accumulations double it.
    def refs(accumulate=False, f32=False):
        for g in range(G):
            c0, c1 = compact_rows[g], compact_rows[g + 1]
            ref = run_torch(dy_compact[c0:c1], x_compact[c0:c1], "tn", torch.float64)
            if accumulate:  # fp32 main_grad: init + 2 ref
                yield g, init(g) + 2 * ref, 1e-4 + 4e-8 * rows[g]
            elif f32:  # fp32 dW written once
                yield g, ref, 1e-4 + 2e-8 * rows[g]
            else:  # bf16 dW
                yield g, ref, 1e-2

    main_grad = torch.empty(G, N, K, dtype=dtypes.fp32)  # fp32 outputs share one buffer
    dw = torch.empty(G, N, K, dtype=dtypes.bf16)  # bf16 outputs
    # name: (setup before the checked run, launch, output, refs)
    # opus: main_grad += dY^T X (Megatron's fused gradient accumulation), checked over two runs
    # from a non-constant main_grad: init + 2 ref; empty groups must keep init.
    candidates = {
        "opus": (
            init_all,
            lambda: k_grouped_bf16_gemm_tn_contiguous(
                dy, x, main_grad, ks, c=main_grad
            ),
            main_grad,
            lambda: refs(True),
        ),
        # fp32 dW written, no accumulation (the SonicMoE semantics)
        "opus_f32": (
            lambda: main_grad.fill_(float("nan")),
            lambda: k_grouped_bf16_gemm_tn_contiguous(dy, x, main_grad, ks),
            main_grad,
            lambda: refs(f32=True),
        ),
        # bf16 dW written (empty groups: 0)
        "opus_bf16": (
            lambda: dw.fill_(float("nan")),
            lambda: k_grouped_bf16_gemm_tn_contiguous(dy, x, dw, ks),
            dw,
            refs,
        ),
        # same accumulate semantics as opus
        "triton_ptgmm": (
            init_all,
            lambda: ptgmm(
                dy_compact, x_compact, ks, None, dtypes.fp32, main_grad, True
            ),
            main_grad,
            lambda: refs(True),
        ),
        "triton_nptgmm": (
            init_all,
            lambda: nptgmm(
                dy_compact, x_compact, ks, None, dtypes.fp32, main_grad, True
            ),
            main_grad,
            lambda: refs(True),
        ),
    }

    # SonicMoE wgrad: fp32 dW written (no accumulation into a main_grad)
    if sonicmoe_available():
        candidates["sonicmoe"] = (
            lambda: main_grad.fill_(float("nan")),
            lambda: sonicmoe_grouped_gemm(
                dy_compact,
                x_compact,
                offsets(rows),
                out=main_grad,
                A_is_transposed=True,
                out_dtype=dtypes.fp32,
            ),
            main_grad,
            lambda: refs(f32=True),
        )
    cu_seqlens = offsets(rows)
    for name, hipb in hipb_backends().items():  # bf16 dW written
        candidates[name] = (
            lambda: dw.fill_(float("nan")),
            lambda hipb=hipb: hipb(dy_compact, x_compact, cu_seqlens, dw, True),
            dw,
            refs,
        )

    flops = 2 * m_sum * N * K
    in_bytes = m_sum * (N + K) * 2
    ret = {
        "gfx": get_gfx_runtime(),
        "G": G,
        "ΣM": m_sum,
        "M pad": m_pad,
        "N": N,
        "K": K,
    }
    for name, (setup, fn, out, refs_of) in candidates.items():
        _, us = run_perftest(fn)
        accumulates = name in ("opus", "triton_ptgmm", "triton_nptgmm")
        setup()
        fn()
        if accumulates:  # the second accumulation
            fn()
        err, max_abs = check_groups(name, out.__getitem__, refs_of)
        # read-modify-write of fp32 main_grad, one fp32 write, or one bf16 write
        out_bytes = G * N * K * (8 if accumulates else out.element_size())
        record(ret, name, us, flops, in_bytes + out_bytes, err)
        ret[f"{name} max_abs"] = max_abs
        if name == "opus":
            # the rows the kernel runs: each group's rounded up to 64-row K tiles, at least 2
            k_rows = sum(64 * max(2, -(-m // 64)) for m in rows if m)
            ret["opus pad TFLOPS"] = 2 * k_rows * N * K / us / 1e6
    candidates = main_grad = None  # free the fp32 buffer for the dense run

    # the dense hipBLASLt TN GEMM of the same FLOPs (K = ΣM, down to a multiple of 64): bf16
    # C = dY^T X (a transposed view of the compact rows)
    kd = m_sum // 64 * 64
    if kd >= 128:
        dyt, xt = dy_compact[:kd].t(), x_compact[:kd]
        _, us = run_perftest(lambda: torch.mm(dyt, xt, out=dw[0]))
        dw[0].fill_(float("nan"))
        torch.mm(dyt, xt, out=dw[0])
        err = checkAllclose(
            run_torch(dy_compact[:kd], x_compact[:kd], "tn"),
            dw[0].to(dtypes.fp32),
            msg="hipblaslt_dense",
            printLog=False,
        )
        assert err == 0, f"hipblaslt_dense: {err:.2%} of elements outside rtol/atol"
        record(
            ret,
            "hipblaslt_dense",
            us,
            2 * kd * N * K,
            kd * (N + K) * 2 + N * K * 2,
            err,
        )
    return ret


@benchmark()
def test_grouped_linear(config, gemm, dist):
    """fwd + dgrad + wgrad chained as an autograd Function vs torch group by group (M3 parity)."""
    G, total, gemms = CONFIGS[config]
    N, K = gemms[gemm]
    rows = group_rows(G, total, dist)
    starts, m_pad, grouped_layout = padded_layout(rows)
    ks = torch.tensor(rows, dtype=dtypes.i32)
    x_compact = torch.randn(sum(rows), K, dtype=dtypes.bf16)
    w_ref = (torch.randn(G, N, K) * K**-0.5).to(dtypes.bf16)
    dy_compact = torch.randn(sum(rows), N, dtype=dtypes.bf16)

    # opus: padded rows, fp32 main_grad accumulated in place
    x = to_padded(x_compact, rows, starts, m_pad).requires_grad_()
    w = w_ref.clone().requires_grad_()
    main_grad = torch.zeros(G, N, K, dtype=dtypes.fp32)

    dy = to_padded(dy_compact, rows, starts, m_pad)

    def step():
        y = GroupedLinear.apply(x, w, grouped_layout, ks, main_grad)
        y.backward(dy)
        return y

    _, us = run_perftest(step, num_iters=11, num_warmup=1)
    main_grad.zero_()
    x.grad = None
    y = step()

    # torch, group by group: Y = X W^T and dX = dY W in fp32 (bf16 outputs), dW = dY^T X in fp64
    # (fp32 main_grad: tolerance as in test_k_grouped, inputs here unscaled, ~10x the error)
    compact_rows = list(itertools.accumulate([0, *rows]))
    ret = {"gfx": get_gfx_runtime(), "G": G, "ΣM": sum(rows), "N": N, "K": K}
    for name, out_of, refs in (
        (
            "Y",
            lambda g: y.detach()[starts[g] : starts[g] + rows[g]],
            lambda: (
                (g, run_torch(x_compact[c0:c1], w_ref[g], "nt"), 1e-2)
                for g, (c0, c1) in enumerate(itertools.pairwise(compact_rows))
            ),
        ),
        (
            "dX",
            lambda g: x.grad[starts[g] : starts[g] + rows[g]],
            lambda: (
                (g, run_torch(dy_compact[c0:c1], w_ref[g], "nn"), 1e-2)
                for g, (c0, c1) in enumerate(itertools.pairwise(compact_rows))
            ),
        ),
        (
            "dW",
            main_grad.__getitem__,
            lambda: (
                (
                    g,
                    run_torch(dy_compact[c0:c1], x_compact[c0:c1], "tn", torch.float64),
                    1e-3 + 2e-7 * (c1 - c0),
                )
                for g, (c0, c1) in enumerate(itertools.pairwise(compact_rows))
            ),
        ),
    ):
        ret[f"{name} err"], ret[f"{name} max_abs"] = check_groups(name, out_of, refs)
    ret["fwd+bwd us"] = us
    ret["TFLOPS"] = 3 * 2 * sum(rows) * N * K / us / 1e6
    return ret


class GroupedLinear(torch.autograd.Function):
    """A grouped linear layer on the padded contiguous layout, the three OPUS grouped GEMMs:
    Y = X W[g]^T, dX = dY W[g], main_grad[g] += dY_g^T X_g (fp32, Megatron's fused
    gradient accumulation; the weight's grad is then None)."""

    @staticmethod
    def forward(ctx, x, w, grouped_layout, ks, main_grad):
        y = torch.empty(x.shape[0], w.shape[1], dtype=x.dtype)
        m_grouped_bf16_gemm_nt_contiguous(x, w, y, grouped_layout)
        ctx.save_for_backward(x, w, grouped_layout, ks, main_grad)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w, grouped_layout, ks, main_grad = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(x)
        # W [G, N, K] is the [G, K', N'] b of nn: no transpose
        m_grouped_bf16_gemm_nn_contiguous(dy, w, dx, grouped_layout)
        k_grouped_bf16_gemm_tn_contiguous(dy, x, main_grad, ks, c=main_grad)
        return dx, None, None, None, None


@benchmark()
def test_masked(num_groups, max_m, expected_m, n, k):
    ms = [
        min(max_m, m)
        for m in group_rows(num_groups, num_groups * expected_m, "deepgemm")
    ]
    a = torch.randn(num_groups, max_m, k, dtype=dtypes.bf16)
    b = torch.randn(num_groups, n, k, dtype=dtypes.bf16) * k**-0.5
    masked_m = torch.tensor(ms, dtype=dtypes.i32)
    valid = torch.arange(max_m)[None, :] < masked_m[:, None]
    ref = torch.cat([run_torch(a[g, :m], b[g], "nt") for g, m in enumerate(ms)])
    a_compact = a[valid]
    group_sizes = masked_m.clone()

    d = torch.full((num_groups, max_m, n), float("nan"), dtype=dtypes.bf16)
    d_compact = torch.full((sum(ms), n), float("nan"), dtype=dtypes.bf16)
    candidates = {
        "opus": (
            lambda: m_grouped_bf16_gemm_nt_masked(a, b, d, masked_m, expected_m),
            lambda: d[valid],
        ),
        # The compact rows of the same groups.
        "triton_gmm": (
            lambda: gmm(
                a_compact, b.transpose(1, 2), group_sizes, existing_out=d_compact
            ),
            lambda: d_compact,
        ),
    }

    flops = 2 * sum(ms) * n * k
    nbytes = (sum(ms) * k + num_groups * n * k + sum(ms) * n) * a.element_size()
    ret = {"gfx": get_gfx_runtime()}
    for name, (fn, result) in candidates.items():
        _, us = run_perftest(fn)
        err = checkAllclose(
            ref, result().to(dtypes.fp32), rtol=1e-2, atol=1e-2, msg=f"{name}: masked"
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
        record(ret, name, us, flops, nbytes, err)
    return ret


def k_tolerance(mode, m):
    """Tolerance of one K-grouped group of m rows (see test_k_grouped)."""
    return {
        "bf16": 1e-2,
        "f32": 1e-4 + 2e-8 * m,
        "f32_src": 1e-4 + 2e-8 * m,
        "f32_acc": 1e-4 + 4e-8 * m,
    }[mode]


def m_grouped_case(layout, G, N, K, rows):
    """Inputs of one contiguous M-grouped call: (launch(out = output), output, valid rows, group g
    of an output, refs)."""
    starts, m_pad, grouped_layout = padded_layout(rows)
    a_compact = torch.randn(sum(rows), K, dtype=dtypes.bf16)
    a = to_padded(a_compact, rows, starts, m_pad)
    b = torch.randn((G, N, K) if layout == "nt" else (G, K, N), dtype=dtypes.bf16)
    b *= K**-0.5
    d = torch.empty(m_pad, N, dtype=dtypes.bf16)
    opus = (
        m_grouped_bf16_gemm_nt_contiguous
        if layout == "nt"
        else m_grouped_bf16_gemm_nn_contiguous
    )
    compact_rows = list(itertools.accumulate([0, *rows]))

    def refs():
        for g, (c0, c1) in enumerate(itertools.pairwise(compact_rows)):
            yield g, run_torch(a_compact[c0:c1], b[g], layout), 1e-2

    return (
        lambda out=d: opus(a, b, out, grouped_layout),
        d,
        grouped_layout >= 0,
        lambda g, out=d: out[starts[g] : starts[g] + rows[g]],
        refs,
    )


def k_grouped_case(G, N, K, rows, mode, seg_len, check_layout=False):
    """Inputs of one K-grouped call: (setup, launch(out = output), output, refs). mode: bf16 / f32 /
    f32_acc (main_grad += over two launches from a non-constant main_grad) / f32_src (output = a
    separate c + the product)."""
    starts, m_pad, _ = padded_layout(rows)
    m_sum = sum(rows)
    scale = max(m_sum / G, 1) ** -0.25
    dy_compact = (torch.randn(m_sum, N) * scale).to(dtypes.bf16)
    x_compact = (torch.randn(m_sum, K) * scale).to(dtypes.bf16)
    dy = to_padded(dy_compact, rows, starts, m_pad)
    x = to_padded(x_compact, rows, starts, m_pad)
    ks = torch.tensor(rows, dtype=dtypes.i32)
    out = torch.empty(G, N, K, dtype=dtypes.bf16 if mode == "bf16" else dtypes.fp32)
    src = torch.empty_like(out) if mode == "f32_src" else None
    pattern = torch.arange(N * K, dtype=dtypes.fp32).view(N, K)
    compact_rows = list(itertools.accumulate([0, *rows]))

    def init(g):
        return torch.sin(pattern * (1e-3 * (g + 1)))

    def setup():
        if mode == "f32_acc":
            for g in range(G):
                out[g] = init(g)
            return
        out.fill_(float("nan"))
        if mode == "f32_src":
            for g in range(G):
                src[g] = init(g)

    def refs():
        for g, (c0, c1) in enumerate(itertools.pairwise(compact_rows)):
            ref = run_torch(dy_compact[c0:c1], x_compact[c0:c1], "tn", torch.float64)
            if mode == "f32_acc":
                ref = init(g) + 2 * ref
            elif mode == "f32_src":
                ref = init(g) + ref
            yield g, ref, k_tolerance(mode, rows[g])

    def launch(out=out):
        k_grouped_bf16_gemm_tn_contiguous(
            dy,
            x,
            out,
            ks,
            c=out if mode == "f32_acc" else src,
            seg_len=seg_len,
            check_layout=check_layout,
        )

    return setup, launch, out, refs


@benchmark()
def test_m_grouped_edge(layout, G, N, K, dist, mean):
    """Contiguous nt / nn off the tile grid: a ragged last N tile (nt: N not a multiple of 8),
    more than 64 groups (the group prefix sums cross waves)."""
    rows = group_rows(G, G * mean, dist)
    launch, d, valid, out_of, refs = m_grouped_case(layout, G, N, K, rows)
    d.fill_(float("nan"))  # an unwritten valid row fails the comparison
    launch()
    err, max_abs = check_groups(f"m_grouped {layout}", out_of, refs)
    assert not torch.isnan(d[valid]).any()
    return {"gfx": get_gfx_runtime(), "ΣM": sum(rows), "err": err, "max_abs": max_abs}


_BOUNDARY_ROWS = (
    0,
    1,
    2,
    3,
    7,
    15,
    16,
    17,
    31,
    32,
    33,
    63,
    64,
    65,
    127,
    128,
    129,
    191,
    192,
    255,
    256,
    257,
    513,
)


def test_m_grouped_heterogeneous():
    """One launch per interface covers empty experts and both sides of M tile boundaries."""
    rows = _BOUNDARY_ROWS
    sentinel = -512  # A stray write of NaN to an inactive row must fail too.
    G, M, K, max_m = len(rows), sum(rows), 128, max(rows)
    counts = torch.tensor(rows, dtype=dtypes.i32)
    group = torch.repeat_interleave(
        torch.arange(G, dtype=dtypes.i32), counts, output_size=M
    )
    a = torch.randn(M, K, dtype=dtypes.bf16)
    starts, capacity, padded_group = padded_layout(rows)
    a_pad = to_padded(a, rows, starts, capacity)
    valid = torch.arange(max_m)[None, :] < counts[:, None]
    a_masked = torch.full((G, max_m, K), float("nan"), dtype=a.dtype)
    a_masked[valid] = a
    ranges = list(itertools.pairwise(itertools.accumulate([0, *rows])))
    for N in (129, 257):
        b_nt = torch.randn(G, N, K, dtype=dtypes.bf16) * K**-0.5
        refs = [
            run_torch(a[s:e], b_nt[g], "nt").to(a.dtype)
            for g, (s, e) in enumerate(ranges)
        ]
        # NN weights [G, K, N] with a row pitch padded to 8 elements (the compact odd pitch is in
        # test_fallback_dispatch).
        b_nn = torch.zeros(G, K, (N + 7) // 8 * 8, dtype=dtypes.bf16)[:, :, :N]
        b_nn.copy_(b_nt.transpose(1, 2))
        for launch, b in (
            (m_grouped_bf16_gemm_nt_contiguous, b_nt),
            (m_grouped_bf16_gemm_nn_contiguous, b_nn),
        ):
            # the same call takes packed rows and rows padded with -1 (NaN in a_pad): -1 rows stay untouched
            for x, ids in ((a, group), (a_pad, padded_group)):
                # caller-owned guards: a row after d and 3 columns after every row of d
                buf = torch.full((x.size(0) + 1, N + 3), sentinel, dtype=a.dtype)
                d = buf[:-1, :N]
                launch(x, b, d, ids)
                assert grouped_mod.last_dispatch == (grouped_mod.PATH_OPUS, None)
                for g, ref in enumerate(refs):
                    torch.testing.assert_close(d[ids == g], ref, rtol=1e-2, atol=1e-2)
                assert (d[ids < 0] == sentinel).all()
                assert (buf[-1] == sentinel).all() and (buf[:, N:] == sentinel).all()
        buf = torch.full((G, max_m, N + 3), sentinel, dtype=a.dtype)
        d = buf[..., :N]
        m_grouped_bf16_gemm_nt_masked(a_masked, b_nt, d, counts, M // G)
        assert grouped_mod.last_dispatch == (grouped_mod.PATH_OPUS, None)
        for g, ref in enumerate(refs):
            torch.testing.assert_close(d[g, : rows[g]], ref, rtol=1e-2, atol=1e-2)
        assert (d[~valid] == sentinel).all() and (buf[..., N:] == sentinel).all()
    aiter.logger.info("m_grouped heterogeneous packed, padded and masked: passed")


def test_k_grouped_strided():
    """Exercise odd TN widths, unaligned views, split accumulation and destination guards, on
    padded rows (pad=True) and on packed rows (pad=False)."""
    cases = (
        (7, 1, 0, (0, 1, 129, 257)),
        (16, 17, 0, (0, 0)),
        (129, 257, 0, _BOUNDARY_ROWS),
        (
            129,
            257,
            -1,
            _BOUNDARY_ROWS,
        ),  # compact, the buffer ends right after the last row
        (257, 129, 2, (0, 1, 129, 257)),
        (257, 257, 7, (0, 1, 129, 257)),
        (16, 24, 1, (0, 1, 129, 257)),
    )
    for (M, N, extra, rows), pad in itertools.product(cases, (True, False)):
        # packed: group g right after group g - 1
        starts = (
            padded_layout(rows)[0]
            if pad
            else list(itertools.accumulate([0, *rows[:-1]]))
        )
        R = starts[-1] + rows[-1]  # The final input row has no following pad rows.
        counts = torch.tensor(rows, dtype=dtypes.i32)
        offset = int(extra > 0)
        # extra 0: compact rows and one spare element after the last one (the kernel's last load of
        # an odd width reads it); -1: no spare element, native as well (the 2 bytes after the last
        # row are in its page; the end of a device allocation: test_grouped_allocation_end).
        tight, extra = extra < 0, max(extra, 0)

        def operand(
            width,
            R=R,
            extra=extra,
            offset=offset,
            starts=starts,
            rows=rows,
            tight=tight,
        ):
            pitch = width + extra
            buf = torch.full(
                (R * pitch + (not tight),), float("nan"), dtype=dtypes.bf16
            )
            buf = buf[: R * pitch].view(R, pitch)
            x = buf[:, offset : offset + width]
            for start, count in zip(starts, rows):
                x[start : start + count] = torch.randint(-1, 2, (count, width)).to(
                    x.dtype
                )
            return x

        a, b = operand(M), operand(N)
        products = torch.stack(
            [run_torch(a[s : s + n], b[s : s + n], "tn") for s, n in zip(starts, rows)]
        )
        for mode, seg in (
            ("bf16", 0),
            ("f32", None),
            ("f32_src", 128),
            ("f32_acc", 128),
        ):
            dtype = dtypes.bf16 if mode == "bf16" else dtypes.fp32
            buf = torch.full((len(rows), M, N + extra), -999, dtype=dtype)
            d = buf[..., offset : offset + N]
            c = None
            if mode == "f32_acc":
                c = d
            elif mode == "f32_src":
                c = torch.empty_like(buf)[..., offset : offset + N]
            if c is not None:
                c.copy_(torch.randint(-5, 6, d.shape))
            expected = products if c is None else products + c
            k_grouped_bf16_gemm_tn_contiguous(
                a, b, d, counts, c=c, seg_len=seg, pad=pad
            )
            assert grouped_mod.last_dispatch == (grouped_mod.PATH_OPUS, None), (
                M,
                N,
                extra,
                grouped_mod.last_dispatch,
            )
            torch.testing.assert_close(d, expected.to(dtype), rtol=0, atol=0)
            assert (buf[..., :offset] == -999).all() and (
                buf[..., offset + N :] == -999
            ).all()
    aiter.logger.info("k_grouped odd and unaligned TN, padded and packed rows: passed")


@benchmark()
def test_k_grouped_edge(G, N, K, dist, mean, mode, seg_len):
    """K-grouped off the tile grid, bf16 / fp32 / fp32 += / fp32 = c + output; seg_len: None the
    default plan, 0 no split, > 0 groups longer than it split into segments that add in order.
    """
    rows = group_rows(G, G * mean, dist)
    setup, launch, out, refs = k_grouped_case(G, N, K, rows, mode, seg_len)
    setup()
    launch()
    if mode == "f32_acc":  # the second accumulation
        launch()
    err, max_abs = check_groups(f"k_grouped {mode}", out.__getitem__, refs)
    return {
        "gfx": get_gfx_runtime(),
        "ΣM": sum(rows),
        "max M_e": max(rows),
        "segments": sum(-(-m // seg_len) for m in rows) if seg_len else len(rows),
        "err": err,
        "max_abs": max_abs,
    }


REPEAT_BURST = (
    8  # launches of test_repeat queued back to back before any output is read
)


@benchmark()
def test_repeat(kind, G, N, K, dist, mean, seg_len, launches):
    """The same call `launches` times, REPEAT_BURST of them back to back into separate outputs
    (nothing waits between them: the plan kernel of one launch runs right behind the main kernel
    of the one before). Every output must be bit-equal to the first one, which is checked against
    torch. Both plan kernels run once per launch; a group given the wrong rows (or none) by a
    stale read shows as a mismatched launch."""
    rows = group_rows(G, G * mean, dist)
    if kind in ("m_nt", "m_nn"):
        launch, out, valid, out_of, refs = m_grouped_case(kind[2:], G, N, K, rows)
        result = lambda o: o[valid]
        name = f"m_grouped {kind[2:]}"
    else:
        # check_layout=False: the layout check reads grouped_layout, which waits for the device
        _, launch, out, refs = k_grouped_case(
            G, N, K, rows, kind[2:], seg_len, check_layout=False
        )
        out_of, result, name = out.__getitem__, lambda o: o, f"k_grouped {kind[2:]}"
    out.fill_(float("nan"))
    launch()
    err, _ = check_groups(name, out_of, refs)
    first = result(out).clone()
    outs = [out] + [torch.empty_like(out) for _ in range(REPEAT_BURST - 1)]
    mismatched = 0
    for done in range(0, launches, REPEAT_BURST):
        burst = outs[: launches - done]
        for o in burst:
            o.fill_(float("nan"))
        for o in burst:
            launch(o)
        mismatched += sum(not torch.equal(result(o), first) for o in burst)
    assert mismatched == 0, f"{name}: {mismatched} of {launches} launches differ"
    return {
        "gfx": get_gfx_runtime(),
        "ΣM": sum(rows),
        "err": err,
        "mismatched launches": mismatched,
    }


def test_m_grouped_layout_check():
    """The M-grouped layout check: every group one run of rows, starting anywhere."""
    N, K = 256, 192
    align = get_mk_alignment_for_contiguous_layout()

    def call(layout, G):
        layout = torch.tensor(layout, dtype=dtypes.i32)
        a = torch.randn(len(layout), K, dtype=dtypes.bf16)
        b = torch.randn(G, N, K, dtype=dtypes.bf16)
        d = torch.full((len(layout), N), float("nan"), dtype=dtypes.bf16)
        m_grouped_bf16_gemm_nt_contiguous(a, b, d, layout, check_layout=True)
        return a, b, d, layout

    padding = [-1] * (align - 100)
    # accepted: padded or packed groups, in any order, an empty group, rows of no group
    for layout, G in (
        ([0] * 100 + padding + [1] * align, 2),
        ([2] * 100 + padding + [0] * 100 + padding, 3),
        ([0] * 100 + [1] * 100 + [-1] * (2 * align - 200), 2),
        ([1], 3),
        ([0] + [1] * 127, 2),
        ([2] * 3 + [0] * 5 + [-1], 3),
    ):
        a, b, d, layout = call(layout, G)
        for g in range(G):
            rows = layout == g
            if rows.any():
                ref = run_torch(a[rows], b[g], "nt")
                err = checkAllclose(
                    ref, d[rows].float(), rtol=1e-2, atol=1e-2, msg=f"group {g} "
                )
                assert err == 0, f"m_grouped layout: group {g}: {err:.2%} outside"
        assert torch.isnan(d[layout < 0]).all(), "a -1 row was written"
    # rejected: a group in two runs, interleaved rows, an id >= G
    for layout, G, want in (
        ([0] * 50 + padding + [0] * 50 + [1] * align, 2, "one run"),
        ([0] * align + [1] * align + [0] * align, 2, "one run"),
        ([0, 1] * align, 2, "one run"),
        ([0, 1, 0], 2, "one run"),
        ([0] * 100 + [7] * (align - 100), 1, "must be < G"),
    ):
        try:
            call(layout, G)
        except ValueError as e:
            assert want in str(e), e
        else:
            raise AssertionError(
                "an M-grouped layout breaking the contract was accepted"
            )
    aiter.logger.info("m_grouped layout check: passed")


def test_k_grouped_layout_check():
    """The K-grouped layout check: groups start at multiples of 128 rows, the last one unpadded
    (pad=True), or one right after the other (pad=False)."""
    N, K = 128, 192
    align = get_mk_alignment_for_contiguous_layout()

    def call(rows, total, **kwargs):
        dy = torch.randn(total, N, dtype=dtypes.bf16)
        x = torch.randn(total, K, dtype=dtypes.bf16)
        dw = torch.full((len(rows), N, K), float("nan"), dtype=dtypes.fp32)
        ks = torch.tensor(rows, dtype=dtypes.i32)
        k_grouped_bf16_gemm_tn_contiguous(dy, x, dw, ks, **kwargs)
        return dy, x, dw

    # accepted: the last group unpadded (one group; two groups, the second at row 128); packed rows
    for rows, total, pad in (
        ([100], 100, True),
        ([100, 100], align + 100, True),
        ([0, 100], 100, True),
        ([100, 100], 200, False),
        ([0, 37, 50, 129], 216, False),
    ):
        dy, x, dw = call(rows, total, check_layout=True, pad=pad)
        start = 0
        for g, m in enumerate(rows):
            ref = run_torch(dy[start : start + m], x[start : start + m], "tn")
            err = checkAllclose(
                ref, dw[g], rtol=1e-3, atol=1e-3, msg=f"layout {rows}: group {g} "
            )
            assert err == 0, f"layout {rows}: group {g}: {err:.2%} outside rtol/atol"
            start += -(-m // align) * align if pad else m
    # rejected: packed groups (group 1 would be read from row 128, past the 200 rows)
    for rows, total in (([100, 100], 200), ([100, 100], align + 99), ([129], 128)):
        try:
            call(rows, total, check_layout=True)
        except ValueError as e:
            assert "multiple of 128" in str(e), e
        else:
            raise AssertionError(f"layout {rows} in {total} rows was not rejected")
    # rejected: packed groups past the rows of a / b
    try:
        call([100, 100], 199, check_layout=True, pad=False)
    except ValueError as e:
        assert "ends at row 200 of 199" in str(e), e
    else:
        raise AssertionError("packed groups past the rows were not rejected")
    # backup: an unsplit group over the 32-bit byte offsets of a (row pitch 2^22: 191 rows). Only
    # with more rows than that is the layout read to choose; the same rows in two groups are native.
    pitch, rows = 1 << 22, 448
    wide = torch.zeros((rows - 1) * pitch + N, dtype=dtypes.bf16).as_strided(
        (rows, N), (pitch, 1)
    )
    wide.copy_(torch.randint(-1, 2, (rows, N)))
    x = torch.randint(-1, 2, (rows, K)).to(dtypes.bf16)
    for sizes, path in (
        ([rows], (grouped_mod.PATH_PER_GROUP, "bounds")),
        ([128, 128, 128, 64], (grouped_mod.PATH_OPUS, None)),
    ):
        dw = torch.empty(len(sizes), N, K, dtype=dtypes.bf16)
        k_grouped_bf16_gemm_tn_contiguous(
            wide, x, dw, torch.tensor(sizes, dtype=dtypes.i32), check_layout=True
        )
        assert grouped_mod.last_dispatch == path, (sizes, grouped_mod.last_dispatch)
        start = 0
        for g, m in enumerate(sizes):
            ref = run_torch(wide[start : start + m], x[start : start + m], "tn")
            torch.testing.assert_close(dw[g], ref.to(dw.dtype), rtol=0, atol=0)
            start += m
    del wide
    # backup: a group of 32767 full segments is past the launcher's bounds (nseg << 16 would
    # overflow): nothing is launched
    call([32767 * align], 32767 * align, seg_len=align, check_layout=False)
    assert grouped_mod.last_dispatch == (grouped_mod.PATH_PER_GROUP, "bounds")
    aiter.logger.info("k_grouped layout check: passed")


# A layout outside the contract traps in the plan kernel, which fails the process: every case runs
# in a child process. argv[1]: ("k", rows per group, R, seg_len[, pad]) or ("m", layout, G).
_BAD_LAYOUT_CHILD = """
import sys
import torch
from aiter import dtypes
from aiter.ops.opus import (
    k_grouped_bf16_gemm_tn_contiguous,
    m_grouped_bf16_gemm_nt_contiguous,
)

case = eval(sys.argv[1])
torch.set_default_device("cuda")
if case[0] == "k":
    _, rows, total, seg, *rest = case
    dy = torch.randn(total, 128, dtype=dtypes.bf16)
    x = torch.randn(total, 192, dtype=dtypes.bf16)
    dw = torch.zeros(len(rows), 128, 192, dtype=dtypes.fp32)
    ks = torch.tensor(rows, dtype=dtypes.i32)
    k_grouped_bf16_gemm_tn_contiguous(
        dy, x, dw, ks, seg_len=seg, pad=rest[0] if rest else True
    )
else:
    _, layout, G = case
    a = torch.randn(len(layout), 192, dtype=dtypes.bf16)
    b = torch.randn(G, 128, 192, dtype=dtypes.bf16)
    d = torch.zeros(len(layout), 128, dtype=dtypes.bf16)
    m_grouped_bf16_gemm_nt_contiguous(
        a, b, d, torch.tensor(layout, dtype=dtypes.i32)
    )
torch.cuda.synchronize()
print("FINISHED")
"""


def test_bad_layout_traps():
    """A layout outside the contract, unchecked (check_layout=False): the plan kernel traps and
    the process fails. K-grouped: a group past the rows of a / b, with and without a split (with a
    split such a layout has more full segments than R / seg_len). M-grouped: a group in two runs, an id >= G.
    Each launch runs in a child process. Layouts inside the contract (M-grouped: padded or packed
    groups, starting anywhere) finish."""
    padding = [-1] * 28
    # (case, traps)
    for case, traps in (
        (("k", [256, 128], 384, 128), False),
        (("k", [129], 128, 128), True),  # one row past R
        (("k", [129], 128, None), True),
        (("k", [256, 200], 256, 128), True),  # group 1 starts at row 256 = R
        # group 1: its only full segment has 44 rows left
        (("k", [256, 128], 300, 128), True),
        # group 1: one of its two full segments fits
        (("k", [128, 300], 300, 128), True),
        (("k", [100, 100], 200, None), True),  # packed groups, pad=True
        (("k", [100, 100], 200, None, False), False),  # packed groups, pad=False
        (("k", [300, 100], 400, 128, False), False),  # packed, group 0 split
        (("k", [100, 100], 199, None, False), True),  # packed, one row past R
        (("m", [0] * 100 + padding + [1] * 128, 2), False),
        (("m", [0] + [1] * 127, 2), False),  # group 1 starts at row 1
        (("m", [0] * 100 + [1] * 100 + [-1] * 56, 2), False),  # packed groups
        (("m", [0, 1, 1], 2), False),
        (("m", [0] * 128 + [1] * 128 + [0] * 128, 2), True),  # group 0 in two runs
        (("m", [0, 1, 0], 2), True),
        (("m", [0] * 100 + [7] * 28, 1), True),  # id >= G
    ):
        child = subprocess.run(
            [sys.executable, "-c", _BAD_LAYOUT_CHILD, repr(case)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        finished = child.returncode == 0 and "FINISHED" in child.stdout
        trapped = (
            "HSA_STATUS_ERROR_EXCEPTION" in child.stderr
            or "launch failure" in child.stderr
        )
        msg = f"{case}: exit {child.returncode}\n{child.stderr[-2000:]}"
        assert finished != traps and trapped == traps, msg
    aiter.logger.info("layouts outside the contract trap: passed")


def test_launcher_checks():
    """An invalid M-grouped request is rejected: a masked d whose groups overlap. A valid one past
    the kernel's 32-bit byte offsets (a d / a whose 256-row tile passes them) launches nothing and
    runs on the backup."""
    G, max_m, N, K = 2, 128, 128, 128
    a = torch.randn(G, max_m, K, dtype=dtypes.bf16)
    b = torch.randn(G, N, K, dtype=dtypes.bf16) * K**-0.5
    masked_m = torch.tensor([max_m] * G, dtype=dtypes.i32)
    pitch = 1 << 22  # 256 rows x 2^22 bf16 = 2^31 bytes
    wide = torch.zeros(pitch + N, dtype=dtypes.bf16)
    overlap = torch.empty(1, max_m, N, dtype=dtypes.bf16).expand(G, -1, -1)
    try:
        m_grouped_bf16_gemm_nt_masked(a, b, overlap, masked_m.clamp(max=2), 2)
    except RuntimeError as e:
        assert "overlap" in str(e), e
    else:
        raise AssertionError("masked launch (overlap) was not rejected")
    for x, d in (
        (a[:1, :2], wide.as_strided((1, 2, N), (2 * pitch, pitch, 1))),
        (wide.as_strided((1, 2, K), (2 * pitch, pitch, 1)), a[:1, :2].clone()),
    ):
        m_grouped_bf16_gemm_nt_masked(x, b[:1], d, masked_m[:1].clamp(max=2), 2)
        assert grouped_mod.last_dispatch == (grouped_mod.PATH_PER_GROUP, "bounds")
        ref = run_torch(x[0], b[0], "nt").to(d.dtype)
        torch.testing.assert_close(d[0], ref, rtol=1e-2, atol=1e-2)
    aiter.logger.info("m_grouped launcher checks: passed")


def test_launcher_int32_limits():
    """The launcher's bounds on the plan kernels' int arithmetic, as the status of the raw
    launchers (4: bounds, nothing launched; the public interfaces then run the backup). An expanded
    tensor (stride 0) has the rows without the memory: past the bound the launcher returns bounds,
    one step under it the launch reaches the next check (the strides). The layouts and the
    K-grouped d / workspace of 2^29 groups are real (18 GiB): skipped on a device with less free
    memory."""
    bounds, layout_status = 4, 3
    assert grouped_mod._UNSUPPORTED[bounds] == "bounds"
    assert grouped_mod._UNSUPPORTED[layout_status] == "layout"
    k_launch = grouped_mod._opus_gemm_a16w16_k_grouped_launch_raw
    m_launch = grouped_mod._opus_gemm_a16w16_grouped_launch_raw
    k_kid = grouped_mod._k_kid_for(8, 8)
    m_kid = grouped_mod._M_KID_OF_B_N[128]

    align = get_mk_alignment_for_contiguous_layout()
    bf16, i32 = dtypes.bf16, dtypes.i32
    # K-grouped: R < 2^31 - 128 (an unsplit launch has no full segment; rows + 127 fits an int)
    limit = 2**31 - align
    d = torch.empty(1, 8, 8, dtype=bf16)
    ks = torch.tensor([align], dtype=i32)
    ws = torch.empty(4, dtype=i32)
    for rows, want in ((limit, bounds), (limit - align, layout_status)):
        a = torch.empty(1, 8, dtype=bf16).expand(rows, 8)
        assert k_launch(a, a, d, ks, None, ws, k_kid, 0, True) == want, rows
    if torch.cuda.mem_get_info()[0] < 24 << 30:
        aiter.logger.warning(
            "launcher int32 limits: under 24 GiB free, the rest skipped"
        )
        return
    # M-grouped contiguous: M <= INT_MAX - 4 x 1024 (the plan kernel's scan step)
    limit = 2**31 - 4096
    layout = torch.empty(limit, dtype=i32)
    b = torch.empty(1, 128, 128, dtype=bf16)
    ws = torch.empty(2, dtype=i32)
    a = torch.empty(1, 128, dtype=bf16).expand(limit, 128)
    assert m_launch(a, b, a, layout, ws, m_kid, False) == bounds
    # one step under the bound the launch reaches the next check: the rows of the expanded d overlap
    m = limit - align
    try:
        m_launch(a[:m], b, a[:m], layout[:m], ws, m_kid, False)
    except RuntimeError as e:
        assert "overlap" in str(e), e
    else:
        raise AssertionError("an expanded d was not rejected")
    del layout
    # K-grouped: 4 x (full segments + G) fits an int (the plan table index)
    G = 2**29
    a = torch.empty(align, 8, dtype=bf16)
    d = torch.empty(G, 1, 8, dtype=bf16)
    ks = torch.empty(G, dtype=i32)
    ws = torch.empty(4 * G, dtype=i32)
    assert k_launch(a[:, :1], a, d, ks, None, ws, k_kid, 0, True) == bounds
    del d, ks, ws
    torch.cuda.empty_cache()
    aiter.logger.info("launcher int32 limits: passed")


def _native_or(reason):
    """The dispatch of a request the native kernels take on gfx950 (reason None), or do not."""
    if get_gfx_runtime() not in SUPPORTED_GFX:
        return (grouped_mod.PATH_PER_GROUP, "device")
    if reason is None:
        return (grouped_mod.PATH_OPUS, None)
    return (grouped_mod.PATH_PER_GROUP, reason)


def _guarded(shape, dtype, sentinel=-512, col_pad=3, offset=0):
    """(buffer, view): a view of shape in a sentinel buffer, with a guard row after it, col_pad
    guard columns after every row and offset guard elements before it."""
    *lead, rows, cols = shape
    numel = 1
    for n in (*lead, rows + 1, cols + col_pad):
        numel *= n
    flat = torch.full((offset + numel,), sentinel, dtype=dtype)
    full = flat[offset:].view(*lead, rows + 1, cols + col_pad)
    view = full[..., :rows, :cols]
    guard = torch.ones_like(flat, dtype=torch.bool)
    guard[offset:].view(*lead, rows + 1, cols + col_pad)[..., :rows, :cols] = False
    return (flat, guard), view


def _guards_intact(buf, sentinel=-512):
    flat, guard = buf
    return bool((flat[guard] == sentinel).all())


def test_fallback_dispatch():
    """The path of valid requests at the edges of the native contract, chosen before any launch.
    M-grouped K tails, odd pitches and unaligned inputs and K-grouped odd compact inputs are native;
    a d off its alignment, K = 0, more groups than the plan kernel keeps, a column-major K-grouped
    input and CPU tensors run on the per-group backup. Every group is compared with its reference,
    padding rows and the caller's guards around d stay intact, and an invalid layout is still
    rejected. Runs on any GPU (off gfx950 every request takes the backup).
    """
    bf16 = dtypes.bf16
    rows = (1, 0, 127, 129, 257)
    G, M = len(rows), sum(rows)
    counts = torch.tensor(rows, dtype=dtypes.i32)
    ids = torch.repeat_interleave(torch.arange(G, dtype=dtypes.i32), counts)
    # two padding rows between the groups 2 and 3
    cut = sum(rows[:3])
    padded_ids = torch.cat([ids[:cut], ids.new_full((2,), -1), ids[cut:]])
    ranges = list(itertools.pairwise(itertools.accumulate([0, *rows])))

    def m_case(name, K, N, reason, nn=False, a_offset=0, b_pitch=None, d_offset=0):
        def rows_at_offset(n):  # [n, K], a_offset elements into its buffer
            flat = torch.full((a_offset + n * K,), float("nan"), dtype=bf16)
            return flat[a_offset:].view(n, K)

        a, a_pad = rows_at_offset(M), rows_at_offset(M + 2)
        a.copy_(torch.randn(M, K, dtype=bf16))
        a_pad[padded_ids >= 0] = a
        b_nt = torch.randn(G, N, K, dtype=bf16) * K**-0.5
        refs = [
            run_torch(a[s:e], b_nt[g], "nt").to(bf16) for g, (s, e) in enumerate(ranges)
        ]
        if nn:  # [G, K, N], compact (pitch N) or with the pitch given
            pitch = b_pitch or N
            b = torch.zeros(G, K, pitch, dtype=bf16)[:, :, :N]
            b.copy_(b_nt.transpose(1, 2))
            launch = m_grouped_bf16_gemm_nn_contiguous
        else:
            b, launch = b_nt, m_grouped_bf16_gemm_nt_contiguous
        for x, layout in ((a, ids), (a_pad, padded_ids)):
            buf, d = _guarded((x.shape[0], N), bf16, offset=d_offset)
            launch(x, b, d, layout)
            assert grouped_mod.last_dispatch == _native_or(reason), (
                name,
                grouped_mod.last_dispatch,
            )
            for g, ref in enumerate(refs):
                torch.testing.assert_close(d[layout == g], ref, rtol=1e-2, atol=1e-2)
            assert (d[layout < 0] == -512).all() and _guards_intact(buf), name
        if nn:
            return
        max_m = max(rows)
        a_masked = rows_at_offset(G * max_m).view(G, max_m, K)
        valid = torch.arange(max_m)[None, :] < counts[:, None]
        a_masked[valid] = a
        buf, d = _guarded((G, max_m, N), bf16, offset=d_offset)
        m_grouped_bf16_gemm_nt_masked(a_masked, b, d, counts, M // G)
        assert grouped_mod.last_dispatch == _native_or(reason), name
        for g, ref in enumerate(refs):
            torch.testing.assert_close(d[g, : rows[g]], ref, rtol=1e-2, atol=1e-2)
        assert (d[~valid] == -512).all() and _guards_intact(buf), name

    # native: K tails, K under two tiles, odd pitches and unaligned inputs are read as stored
    m_case("K tail", 100, 129, None)
    m_case("K under two tiles", 64, 257, None)
    m_case("K tail, NN", 200, 17, None, nn=True)
    m_case("compact odd NN weight pitch", 128, 129, None, nn=True)
    m_case("NN weight pitch of 8", 128, 129, None, nn=True, b_pitch=136)
    m_case("a off the 16-byte alignment", 128, 129, None, a_offset=1)
    # native: K on both sides of one and of two K tiles (64), odd K, K under one tile
    for K in (1, 2, 37, 63, 65, 127, 129, 191):
        m_case(f"K = {K}", K, 129, None)
        m_case(f"K = {K}, NN", K, 17, None, nn=True)
    # backup: d off the 16-byte alignment (C is stored in 16-byte vectors)
    m_case("d off the 16-byte alignment", 128, 129, "layout", d_offset=1)
    m_case("K tail, d off the 16-byte alignment", 100, 129, "layout", d_offset=1)
    m_case("NN, d off the 16-byte alignment", 200, 17, "layout", nn=True, d_offset=1)
    # backup: K = 0 (the one shape the launcher declines), every row of a group is zeros
    for nn in (False, True):
        b = torch.empty((G, 0, 17) if nn else (G, 17, 0), dtype=bf16)
        launch = (
            m_grouped_bf16_gemm_nn_contiguous
            if nn
            else m_grouped_bf16_gemm_nt_contiguous
        )
        buf, d = _guarded((M + 2, 17), bf16)
        launch(torch.empty(M + 2, 0, dtype=bf16), b, d, padded_ids)
        assert grouped_mod.last_dispatch == _native_or("shape"), (
            nn,
            grouped_mod.last_dispatch,
        )
        assert (d[padded_ids >= 0] == 0).all() and (d[padded_ids < 0] == -512).all()
        assert _guards_intact(buf), nn
    # backup: one group more than the contiguous plan kernel keeps (4096), one row per group
    many = 4097
    a = torch.randn(many, 64, dtype=bf16)
    b = torch.randn(many, 16, 64, dtype=bf16) * 0.125
    buf, d = _guarded((many, 16), bf16)
    m_grouped_bf16_gemm_nt_contiguous(a, b, d, torch.arange(many, dtype=dtypes.i32))
    assert grouped_mod.last_dispatch == _native_or("bounds"), grouped_mod.last_dispatch
    ref = torch.einsum("gk,gnk->gn", a.float(), b.float()).to(bf16)
    torch.testing.assert_close(d, ref, rtol=1e-2, atol=1e-2)
    assert _guards_intact(buf)
    # backup: CPU tensors, on any machine
    a = torch.randn(M, 64, dtype=bf16, device="cpu")
    b = torch.randn(G, 16, 64, dtype=bf16, device="cpu") * 0.125
    d = torch.empty(M, 16, dtype=bf16, device="cpu")
    m_grouped_bf16_gemm_nt_contiguous(a, b, d, ids.cpu())
    assert grouped_mod.last_dispatch == (grouped_mod.PATH_PER_GROUP, "device")
    for g, (s, e) in enumerate(ranges):
        ref = run_torch(a[s:e], b[g], "nt").to(bf16)
        torch.testing.assert_close(d[s:e], ref, rtol=1e-2, atol=1e-2)

    # K-grouped: odd compact inputs are native (the end of a device allocation is tested in
    # test_grouped_allocation_end); a transposed (column-major) input runs on the backup.
    k_rows = (0, 1, 129, 257)
    R = sum(k_rows)
    k_counts = torch.tensor(k_rows, dtype=dtypes.i32)
    k_ranges = list(itertools.pairwise(itertools.accumulate([0, *k_rows])))
    for name, Mw, Nw, spare, transposed, reason in (
        ("odd compact", 129, 257, 0, False, None),
        ("odd compact, one spare element", 129, 257, 1, False, None),
        ("odd M alone", 7, 16, 0, False, None),
        ("even compact", 128, 256, 0, False, None),
        ("column-major a", 16, 24, 1, True, "layout"),
    ):

        def operand(width, R=R, spare=spare):
            flat = torch.zeros(R * width + spare, dtype=bf16)
            x = flat[: R * width].view(R, width)
            x.copy_(torch.randint(-1, 2, (R, width)))
            return x

        a, b = operand(Mw), operand(Nw)
        if transposed:
            a = a.t().contiguous().t()
        refs = [run_torch(a[s:e], b[s:e], "tn") for s, e in k_ranges]
        for dtype in (bf16, dtypes.fp32):
            buf, d = _guarded((len(k_rows), Mw, Nw), dtype)
            k_grouped_bf16_gemm_tn_contiguous(a, b, d, k_counts, pad=False)
            assert grouped_mod.last_dispatch == _native_or(reason), (
                name,
                grouped_mod.last_dispatch,
            )
            for g, ref in enumerate(refs):
                torch.testing.assert_close(d[g], ref.to(dtype), rtol=0, atol=0)
            assert _guards_intact(buf), name

    # Invalid metadata is rejected on the backup as well (it reads the layout on the host).
    K, N = 100, 16
    a = torch.randn(4, K, dtype=bf16)
    b = torch.randn(2, N, K, dtype=bf16)
    # d off the 16-byte alignment: the request runs on the backup
    d = torch.empty(4 * N + 1, dtype=bf16)[1:].view(4, N)
    for bad in ([0, 1, 0, 1], [0, 0, 2, 2]):  # a group in two runs, an id >= G
        try:
            m_grouped_bf16_gemm_nt_contiguous(
                a, b, d, torch.tensor(bad, dtype=dtypes.i32)
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"layout {bad} was not rejected")
    # masked_m over max_m counts as max_m on both paths (the kernel clamps it): both rows of
    # group 0, one row of group 1; its other row and the guards stay untouched
    masked_a = a.view(2, 2, K)
    refs = [run_torch(masked_a[g], b[g], "nt").to(bf16) for g in range(2)]
    for offset, reason in ((0, None), (1, "layout")):  # 1: d off the 16-byte alignment
        buf, d = _guarded((2, 2, N), bf16, offset=offset)
        m_grouped_bf16_gemm_nt_masked(
            masked_a, b, d, torch.tensor([3, 1], dtype=dtypes.i32), 2
        )
        assert grouped_mod.last_dispatch == _native_or(reason), (
            offset,
            grouped_mod.last_dispatch,
        )
        torch.testing.assert_close(d[0], refs[0], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(d[1, :1], refs[1][:1], rtol=1e-2, atol=1e-2)
        assert (d[1, 1:] == -512).all() and _guards_intact(buf), offset
    # column-major a / b: the request runs on the backup
    x = torch.zeros(7, 4, dtype=bf16).t()
    try:  # packed groups past the rows of a / b
        k_grouped_bf16_gemm_tn_contiguous(
            x,
            x,
            torch.empty(2, 7, 7, dtype=bf16),
            torch.tensor([3, 2], dtype=dtypes.i32),
            pad=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("a K-grouped layout past the rows was not rejected")
    aiter.logger.info(
        "dispatch at the native edges (K tails, pitches, alignment, group count, device): passed"
    )


def test_grouped_allocation_end():
    """An operand with an odd number of contiguous elements per row (M-grouped: K, or N of an NN
    weight; K-grouped: the width of a / b) that ends its device allocation on a page boundary:
    the kernel's last 4-byte load would take 2 bytes of the next page, so the launcher declines
    the request (layout) and the backup computes it. One element before the end, or with an even
    length, it is native.
    """
    bf16 = dtypes.bf16
    rows = (7, 0, 40)
    G, M, max_m = len(rows), sum(rows), max(rows)
    counts = torch.tensor(rows, dtype=dtypes.i32)
    ids = torch.repeat_interleave(
        torch.arange(G, dtype=dtypes.i32), counts, output_size=M
    )
    ranges = list(itertools.pairwise(itertools.accumulate([0, *rows])))

    def tail_of_new_allocation(shape, short):
        """(view, ends): a view of shape on the last elements of a new device allocation (short:
        it stops one element before them), and whether it ends that allocation on a page
        boundary."""
        torch.cuda.empty_cache()
        cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        # More than every cached block, in the allocator's 2 MiB steps of a large request: it
        # has to make a new allocation of exactly this size.
        nbytes = (max(cached, 16 << 20) // (2 << 20) + 1) * (2 << 20)
        buf = torch.zeros(nbytes // 2, dtype=bf16)
        stop = buf.numel() - short
        view = buf[stop - torch.Size(shape).numel() : stop].view(shape)
        end = buf.data_ptr() + 2 * stop
        ends = end % 4096 == 0 and any(
            seg["address"] + seg["total_size"] == end
            for seg in torch.cuda.memory_snapshot()
        )
        return view, ends

    def case(name, kind, K, N, operand, short=0):
        # K-grouped (tn): a [R, K], b [R, N], the rows of the groups packed
        b = torch.randn((M, N) if kind == "tn" else (G, N, K), dtype=bf16) * K**-0.5
        if kind == "tn":
            a = torch.randn(M, K, dtype=bf16)
            refs = [run_torch(a[s:e], b[s:e], "tn").to(bf16) for s, e in ranges]
        elif kind == "masked":
            a = torch.randn(G, max_m, K, dtype=bf16)
            refs = [
                run_torch(a[g, :m], b[g], "nt").to(bf16) for g, m in enumerate(rows)
            ]
        else:
            a = torch.randn(M, K, dtype=bf16)
            refs = [
                run_torch(a[s:e], b[g], "nt").to(bf16)
                for g, (s, e) in enumerate(ranges)
            ]
        if kind == "nn":
            b = b.transpose(1, 2).contiguous()  # [G, K, N]
        src = a if operand == "a" else b
        view, ends = tail_of_new_allocation(src.shape, short)
        view.copy_(src)
        a, b = (view, b) if operand == "a" else (a, view)
        assert ends == (short == 0), f"{name}: the view does not end a new allocation"
        declined = ends and src.shape[-1] % 2 == 1
        if kind == "masked":
            buf, d = _guarded((G, max_m, N), bf16)
            m_grouped_bf16_gemm_nt_masked(a, b, d, counts, M // G)
            out = [d[g, :m] for g, m in enumerate(rows)]
            assert all((d[g, m:] == -512).all() for g, m in enumerate(rows)), name
        elif kind == "tn":
            buf, d = _guarded((G, K, N), bf16)
            k_grouped_bf16_gemm_tn_contiguous(a, b, d, counts, pad=False)
            out = list(d)
        else:
            buf, d = _guarded((M, N), bf16)
            launch = (
                m_grouped_bf16_gemm_nn_contiguous
                if kind == "nn"
                else m_grouped_bf16_gemm_nt_contiguous
            )
            launch(a, b, d, ids)
            out = [d[s:e] for s, e in ranges]
        expected = (
            (grouped_mod.PATH_PER_GROUP, "layout")
            if declined
            else (grouped_mod.PATH_OPUS, None)
        )
        assert grouped_mod.last_dispatch == expected, (name, grouped_mod.last_dispatch)
        for o, ref in zip(out, refs):
            torch.testing.assert_close(o, ref, rtol=1e-2, atol=1e-2)
        assert _guards_intact(buf), name

    case("a [M, K], odd K", "nt", 101, 129, "a")
    case("a [M, K], odd K, one element before the end", "nt", 101, 129, "a", short=1)
    case("a [M, K], even K", "nt", 100, 129, "a")
    case("a [G, max_m, K], odd K", "masked", 101, 129, "a")
    case("b [G, N, K], odd K", "nt", 101, 129, "b")
    case("b [G, K, N], odd N", "nn", 100, 129, "b")
    case("b [G, K, N], even N", "nn", 101, 128, "b")
    case("K-grouped a [R, M], odd M", "tn", 101, 130, "a")
    case("K-grouped a, odd M, one element before the end", "tn", 101, 130, "a", short=1)
    case("K-grouped b [R, N], odd N", "tn", 100, 129, "b")
    case("K-grouped b [R, N], even N", "tn", 101, 128, "b")
    aiter.logger.info("operands that end a device allocation: passed")


def test_grouped_views():
    """The per-group views: groups with their own (M_g, N_g) are one call. Every request runs on
    the backup, mixed shapes and groups of one N packed in one buffer alike; every group is
    compared with its reference, and the guards around every d[g] stay intact."""
    bf16 = dtypes.bf16
    shapes = ((1, 129), (127, 257), (257, 17))  # (M_g, N_g)
    K = 128
    a = [torch.randn(m, K, dtype=bf16) for m, _ in shapes]
    b = [torch.randn(n, K, dtype=bf16) * K**-0.5 for _, n in shapes]
    for nn in (False, True):
        guarded = [_guarded(shape, bf16) for shape in shapes]
        d = [view for _, view in guarded]
        if nn:
            grouped_bf16_gemm_nn(a, [w.t().contiguous() for w in b], d)
        else:
            grouped_bf16_gemm_nt(a, b, d)
        assert grouped_mod.last_dispatch == (grouped_mod.PATH_PER_GROUP, "shape")
        for g, (x, w) in enumerate(zip(a, b)):
            ref = run_torch(x, w, "nt").to(bf16)
            torch.testing.assert_close(d[g], ref, rtol=1e-2, atol=1e-2)
            assert _guards_intact(guarded[g][0]), g
    # weight gradient: a[g] [R_g, M_g], b[g] [R_g, N_g]
    k_rows = (5, 0, 300)
    x = [torch.randint(-1, 2, (r, m)).to(bf16) for r, (m, _) in zip(k_rows, shapes)]
    w = [torch.randint(-1, 2, (r, n)).to(bf16) for r, (_, n) in zip(k_rows, shapes)]
    for dtype in (bf16, dtypes.fp32):
        guarded = [_guarded(shape, dtype) for shape in shapes]
        d = [view for _, view in guarded]
        grouped_bf16_gemm_tn(x, w, d)
        assert grouped_mod.last_dispatch == (grouped_mod.PATH_PER_GROUP, "shape")
        for g in range(len(shapes)):
            ref = run_torch(x[g], w[g], "tn").to(dtype)
            torch.testing.assert_close(d[g], ref, rtol=0, atol=0)
            assert _guards_intact(guarded[g][0]), g

    # One N, packed rows in one buffer: the views run one GEMM per group as well.
    rows, N = (1, 127, 0, 257, 129), 129
    M, G = sum(rows), len(rows)
    ranges = list(itertools.pairwise(itertools.accumulate([0, *rows])))
    a_full = torch.randn(M, K, dtype=bf16)
    b_full = torch.randn(G, N, K, dtype=bf16) * K**-0.5
    buf, d_full = _guarded((M, N), bf16)
    grouped_bf16_gemm_nt(
        [a_full[s:e] for s, e in ranges],
        list(b_full),
        [d_full[s:e] for s, e in ranges],
    )
    assert grouped_mod.last_dispatch == (grouped_mod.PATH_PER_GROUP, "layout")
    for g, (s, e) in enumerate(ranges):
        ref = run_torch(a_full[s:e], b_full[g], "nt").to(bf16)
        torch.testing.assert_close(d_full[s:e], ref, rtol=1e-2, atol=1e-2)
    assert _guards_intact(buf)
    R = sum(rows)
    xs = torch.randint(-1, 2, (R, 128)).to(bf16)
    ws = torch.randint(-1, 2, (R, 256)).to(bf16)
    buf, d_full = _guarded((G, 128, 256), dtypes.fp32)
    grouped_bf16_gemm_tn(
        [xs[s:e] for s, e in ranges], [ws[s:e] for s, e in ranges], list(d_full)
    )
    assert grouped_mod.last_dispatch == (grouped_mod.PATH_PER_GROUP, "layout")
    for g, (s, e) in enumerate(ranges):
        ref = run_torch(xs[s:e], ws[s:e], "tn")
        torch.testing.assert_close(d_full[g], ref, rtol=0, atol=0)
    assert _guards_intact(buf)
    # views that do not match are rejected
    try:
        grouped_bf16_gemm_nt(a, b, [d[0], d[0], d[0]])
    except ValueError:
        pass
    else:
        raise AssertionError("views of the wrong shape were not rejected")
    aiter.logger.info("per-group views, mixed (M_g, N_g) and packed: passed")


def test_traced():
    """FakeTensor (torch.compile's tracing) and meta tensors go through every API: no device is
    queried or selected, nothing is launched."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    G, M, N, K = 2, 256, 128, 192

    def call_all(dev):
        def t(*shape, dtype=dtypes.bf16):
            return torch.empty(*shape, dtype=dtype, device=dev)

        layout = t(M, dtype=dtypes.i32)
        m_grouped_bf16_gemm_nt_contiguous(t(M, K), t(G, N, K), t(M, N), layout)
        m_grouped_bf16_gemm_nn_contiguous(t(M, K), t(G, K, N), t(M, N), layout)
        m_grouped_bf16_gemm_nt_contiguous(
            t(3, K), t(G, N, K), t(3, N), t(3, dtype=dtypes.i32)
        )
        m_grouped_bf16_gemm_nt_masked(
            t(G, M, K), t(G, N, K), t(G, M, N), t(G, dtype=dtypes.i32), M
        )
        for dtype in (dtypes.bf16, dtypes.fp32):
            k_grouped_bf16_gemm_tn_contiguous(
                t(M, N), t(M, K), t(G, N, K, dtype=dtype), t(G, dtype=dtypes.i32)
            )

    with FakeTensorMode():
        call_all("cuda")
    call_all("meta")
    aiter.logger.info("grouped APIs under FakeTensor / meta tracing: passed")


def summarize(name, rows):
    if rows:
        aiter.logger.info(
            "%s summary (markdown):\n%s",
            name,
            pd.DataFrame(rows).to_markdown(index=False),
        )


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "opus grouped GEMM kernels unsupported on %s; the backup alone is tested",
            get_gfx_runtime(),
        )
        test_fallback_dispatch()
        test_grouped_views()
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        nargs="*",
        choices=list(CONFIGS),
        # k3-S8192-ep8: G B / fp32 dW of fc1 pass 2^31 elements (64-bit group offsets)
        default=["glm-S8192", "k3-S8192-ep8"],
        help="per-rank training config (G, ΣM), see the module docstring",
    )
    parser.add_argument(
        "-g",
        "--gemm",
        type=str,
        nargs="*",
        choices=["fc1", "fc2"],
        default=["fc1", "fc2"],
    )
    parser.add_argument(
        "-p",
        "--pass",
        dest="passes",
        type=str,
        nargs="*",
        choices=["edge", "repeat", "fwd", "dgrad", "wgrad", "linear"],
        default=["edge", "repeat", "fwd", "dgrad", "wgrad", "linear"],
        help="linear: the three chained in an autograd Function vs torch\n"
        "edge: shapes off the tile grid, > 64 groups, split / no split, the layout check,\n"
        "  launcher rejections, FakeTensor / meta tracing\n"
        "repeat: --launches back-to-back launches, every output bit-equal to the first",
    )
    parser.add_argument(
        "--launches",
        type=int,
        default=1000,
        help="launches of each -p repeat case",
    )
    parser.add_argument(
        "-t",
        "--dist",
        type=str,
        nargs="*",
        choices=["balanced", "deepgemm", "zipf", "one_group", "tiny"],
        default=["balanced", "deepgemm", "zipf", "one_group", "tiny"],
    )
    parser.add_argument(
        "-m",
        "--masked",
        type=dtypes.str2tuple,
        nargs="*",
        # DeepGEMM's masked sets (max_m 4096)
        default=[(32, 4096, 192), (6, 4096, 1024), (32, 4096, 20), (6, 4096, 20)],
        help="masked (num_groups, max_m, expected_m), e.g.: -m 32,4096,192",
    )
    parser.add_argument(
        "-s",
        "--nk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(6144, 7168), (4096, 2048)],
        help="masked (N, K) pairs, e.g.: -s 4096,7168",
    )
    args = parser.parse_args()

    def sweep(fn, *axes):
        rows = []
        for case in itertools.product(*axes):
            random.seed(0)
            torch.manual_seed(0)
            rows.append(fn(*case))
            torch.cuda.empty_cache()
        return rows

    def run_cases(fn, cases):
        rows = []
        for case in cases:
            random.seed(0)
            torch.manual_seed(0)
            rows.append(fn(*case))
        return rows

    if "edge" in args.passes:
        # These NN cases use contiguous weights with an 8-element row pitch alignment.
        summarize(
            "grouped fwd / dgrad edge",
            run_cases(
                test_m_grouped_edge,
                [
                    ("nt", 3, 100, 128, "deepgemm", 150),
                    ("nt", 70, 257, 192, "tiny", 32),
                    ("nt", 130, 250, 128, "zipf", 200),
                    ("nt", 5, 385, 320, "one_group", 300),
                    ("nn", 70, 200, 192, "tiny", 32),
                    ("nn", 130, 328, 128, "zipf", 200),
                    ("nn", 1, 128, 128, "balanced", 1),
                ],
            ),
        )
        # (G, N, K, dist, mean M_e, mode, seg_len)
        summarize(
            "grouped wgrad edge",
            run_cases(
                test_k_grouped_edge,
                [
                    (G, N, K, dist, mean, mode, seg_len)
                    for G, N, K, dist, mean in (
                        (3, 200, 328, "deepgemm", 700),
                        (70, 136, 72, "tiny", 32),
                        (130, 264, 128, "zipf", 300),
                        (1100, 128, 128, "deepgemm", 40),
                    )
                    for mode, seg_len in (
                        ("bf16", None),
                        ("f32", None),
                        ("f32", 0),
                        ("f32", 128),
                        ("f32_acc", 0),
                        ("f32_acc", 256),
                        ("f32_src", 0),
                        ("f32_src", 128),
                    )
                ],
            ),
        )
        test_m_grouped_heterogeneous()
        test_k_grouped_strided()
        test_m_grouped_layout_check()
        test_k_grouped_layout_check()
        test_bad_layout_traps()
        test_fallback_dispatch()
        test_grouped_allocation_end()
        test_grouped_views()
        test_launcher_checks()
        test_launcher_int32_limits()
        test_traced()
    if "repeat" in args.passes:
        # (kind, G, N, K, dist, mean M_e, seg_len); k3 EP8 has 112 groups per rank (fc1 6144 x 3584:
        # the M-grouped plan kernel without its lgkmcnt waits loses a group in ~2% of these launches);
        # 1100 groups: the K-grouped plan carries its prefix sums over a second chunk of 1024 groups
        summarize(
            "grouped repeated launches",
            run_cases(
                test_repeat,
                [
                    (*case, args.launches)
                    for case in (
                        ("m_nt", 112, 6144, 3584, "tiny", 32, None),
                        ("m_nn", 112, 3584, 6144, "tiny", 32, None),
                        ("k_bf16", 112, 1024, 1024, "tiny", 32, None),
                        ("k_f32", 112, 1024, 1024, "tiny", 32, 0),
                        ("k_f32", 112, 1024, 1024, "deepgemm", 300, 128),
                        ("k_f32", 1100, 256, 256, "deepgemm", 150, 128),
                        ("k_bf16", 1100, 256, 256, "tiny", 32, None),
                    )
                ],
            ),
        )

    m_passes = [p for p in args.passes if p in ("fwd", "dgrad")]
    summarize(
        "grouped fwd / dgrad",
        sweep(test_m_grouped, args.config, args.gemm, m_passes, args.dist),
    )
    if "wgrad" in args.passes:
        summarize(
            "grouped wgrad", sweep(test_k_grouped, args.config, args.gemm, args.dist)
        )
    if "linear" in args.passes:
        summarize(
            "grouped linear",
            sweep(test_grouped_linear, args.config, args.gemm, args.dist),
        )
    random.seed(0)
    torch.manual_seed(0)
    summarize(
        "grouped masked",
        [
            test_masked(g, max_m, em, n, k)
            for (g, max_m, em), (n, k) in itertools.product(args.masked, args.nk)
        ],
    )


if __name__ == "__main__":
    main()
