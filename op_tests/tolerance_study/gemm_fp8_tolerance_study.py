# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Compare GEMM tolerance rules on the fp8 per-token GEMM kernels.

Each kernel runs once per configuration and the same output is scored under
every rule, so false failures and false passes come from identical data.

Rules (a rule *fails* a result when its verdict is a test failure):

  fixed     what test_gemm_a8w8 uses today: checkAllclose(rtol=atol=1e-2,
            catastrophic_check=True), failing above tol_err_ratio=0.05.
  fixed0    the same tolerance with no element allowed outside it.
  k_aware   CK Tile's GEMM rule: calculate_rtol_atol(K, kbatch, max|ref|)
            then check_err, no element allowed outside.
  k_aligned the same without its fp8 input-rounding term.
  k_sqrt    simple K-aware baseline: one output rounding per side plus
            sqrt(K) * eps_fp32 * max|x| * max|w| (PyTorch's fp32 GEMM test,
            rocRoller), no element allowed outside.
  k_sqrt_bias  k_sqrt plus the aggregate bias check, with k_sqrt as the spread.
  derived   check_error_bound(gemm_error_bound(...)) from
            aiter/utility/error_bound.py: per element, then aggregate bias.
  derived_elem  the per-element half of derived alone.
  fixed0_bias  fixed0 plus the aggregate bias check of derived.
  derived_mfma derived plus the in-instruction alignment of gfx950 fp8 MFMA
            (mfma_group_term), in both the per-element and the common part.

Suites:

  clean     known-good kernels over shapes x input distributions x seeds;
            every failure is a false failure.
  defects   controlled error injection (kernel run on corrupted operands,
            corrupted outputs, or emulated defective arithmetic); every pass
            is a false pass.
  live      only the real hipb_mm bpreshuffle defect (aiter#8523, gfx942),
            optionally one --shapes MxNxK per process: it can fault the GPU.
  summarize JSONL files from the two suites -> markdown tables (totals,
            subtle vs gross defects, magnitude control, K, per defect, cost).

Examples:

  python op_tests/tolerance_study/gemm_fp8_tolerance_study.py clean --reference fp64 --out clean.jsonl
  python op_tests/tolerance_study/gemm_fp8_tolerance_study.py defects --reference fp64 --out defects.jsonl
  python op_tests/tolerance_study/gemm_fp8_tolerance_study.py summarize clean.jsonl defects.jsonl
  python op_tests/tolerance_study/gemm_fp8_tolerance_study.py summarize --exclude-tuned ck/splitK=3 ...
  python op_tests/tolerance_study/gemm_fp8_tolerance_study.py clean --device cpu --shapes smoke

--device cpu replaces the kernels by torch emulations (fp32 matmul in a
different summation order, and the gfx950 group alignment), for checking the
harness without a GPU. error_bound.py is imported from aiter, or loaded from
next to this file.
"""

import argparse
import collections
import json
import logging
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

try:
    from aiter.utility import error_bound as eb
except ImportError:
    # No aiter, or an aiter build without error_bound.py: load the module by
    # path, from next to this file or from this checkout.
    import importlib.util

    _here = os.path.dirname(os.path.abspath(__file__))
    for _p in (
        os.path.join(_here, "error_bound.py"),
        os.path.join(_here, "..", "..", "aiter", "utility", "error_bound.py"),
    ):
        if os.path.exists(_p):
            _spec = importlib.util.spec_from_file_location("error_bound", _p)
            eb = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(eb)
            break
    else:
        raise

RULES = (
    "fixed",
    "fixed0",
    "k_aware",
    "k_aligned",
    "k_sqrt",
    "k_sqrt_bias",
    "derived",
    "derived_elem",
    "fixed0_bias",
    "derived_mfma",
)

# gfx950 fp8 MFMA, measured with exact fp8 operands (one product of 1.0 next to
# small ones): K splits into aligned groups of 8; inside a group each product is
# aligned to the group's largest and truncated toward zero to 13 fractional
# bits, so products below 2^-13 of the group maximum vanish. gfx942 keeps them.
_MFMA_GROUP = 8
_MFMA_FRAC_BITS = 13

# test_gemm_a8w8 default sweep, reduced to four M per (N, K).
SHAPES_CI = [
    (m, n, k)
    for n, k in ((1280, 8192), (8192, 1024), (3072, 768), (7424, 8192))
    for m in (1, 32, 256, 4096)
]
# Most GPU time among fp8 GEMMs in vLLM/SGLang serving traces (MI355X, 2026).
PROD_NK = [
    (34816, 5120),
    (5120, 17408),
    (7168, 5120),
    (24576, 4096),
    (5120, 5120),
    (4096, 12288),
    (6144, 4096),
    (4096, 4096),
    (4096, 2048),
    (1024, 4096),
    (768, 4096),
    (4096, 512),
    (1536, 4096),
    (2048, 7168),
]
SHAPES_PROD = [(m, n, k) for n, k in PROD_NK for m in (1, 64, 1024, 4096)]
SHAPES_K = [(256, 1024, k) for k in (128, 512, 2048, 8192, 32768, 65536)]
SHAPES = {
    "ci": SHAPES_CI,
    "prod": SHAPES_PROD,
    "k": SHAPES_K,
    "smoke": [(8, 64, 256), (32, 48, 1024)],
    # Small enough for the CPU group-alignment emulation.
    "emu": [(m, 256, k) for m in (1, 16) for k in (128, 512, 768, 1024, 4096, 8192)],
}
DEFECT_SHAPES = [
    (1, 1280, 8192),
    (256, 1280, 8192),
    (64, 7168, 5120),
    (1024, 5120, 5120),
    (256, 1024, 32768),
    (32, 3072, 768),
]

DISTS = ("randn", "llm", "llm_small", "silu", "heavy", "positive")


# --------------------------------------------------------------------------- inputs


def make_operands(dist, m, n, k, seed, device):
    """Activations x (M, K) and weights w (N, K) in fp32.

    randn     N(0, 1) both, as test_gemm_a8w8.
    llm       activations with log-normal channel scales and 4 outlier channels
              at 20x; weights N(0, 0.02).
    llm_small llm with activations x 2^-4: the same fp8 codes, every scale and
              output exactly 2^-4 smaller (max|ref| ~0.6-1, as in small
              models' body layers). Only a rule's dependence on magnitude
              changes its verdicts.
    silu      SiLU(2 N(0,1)) activations (down-projection input); weights N(0, 0.02).
    heavy     Student-t (4 dof) activations and weights (x0.02).
    positive  |N(0,1)| both: no cancellation, so any accumulation bias adds up.
    """
    family = "llm" if dist == "llm_small" else dist
    g = torch.Generator(device=device).manual_seed(
        (seed * 1_000_003 + m * 7919 + n * 31 + k * 17 + DISTS.index(family)) % 2**62
    )

    def randn(*s):
        return torch.randn(*s, device=device, generator=g)

    def student_t(*s, dof=4):
        chi2 = sum(randn(*s) ** 2 for _ in range(dof))
        return randn(*s) / (chi2 / dof).sqrt()

    if dist == "randn":
        return randn(m, k), randn(n, k)
    if dist in ("llm", "llm_small"):
        x = randn(m, k) * torch.exp(0.5 * randn(1, k))
        if dist == "llm_small":
            x *= 2.0**-4
        x[:, torch.randperm(k, device=device, generator=g)[:4]] *= 20.0
        return x, 0.02 * randn(n, k)
    if dist == "silu":
        return F.silu(2.0 * randn(m, k)), 0.02 * randn(n, k)
    if dist == "heavy":
        return student_t(m, k), 0.02 * student_t(n, k)
    if dist == "positive":
        return randn(m, k).abs(), randn(n, k).abs()
    raise ValueError(dist)


class Backend:
    """fp8 quantization and the GEMM kernels, real (aiter) or emulated (torch)."""

    def __init__(self, device):
        self.device = device
        if device == "cpu":
            self.fp8 = torch.float8_e4m3fnuz
            self.gfx, self.cu = "cpu", 0
            return
        import aiter
        from aiter import dtypes, hipb_create_extension

        hipb_create_extension()
        self.aiter = aiter
        self.fp8 = dtypes.fp8
        self.gfx = aiter.jit.utils.chip_info.get_gfx()
        self.cu = aiter.jit.utils.chip_info.get_cu_num()

    def quant(self, t, dtype):
        t = t.to(dtype)
        if self.device == "cpu":
            amax = t.float().abs().amax(dim=1, keepdim=True)
            s = torch.where(amax == 0, 1.0, amax / torch.finfo(self.fp8).max)
            return (t.float() / s).to(self.fp8), s
        return self.aiter.pertoken_quant(t, quant_dtype=self.fp8)

    def kernels(self, dtype):
        if self.device == "cpu":

            def emulated(xq, xs, wq, ws):
                # Same products, other summation order: two halves of K, then add.
                xd, wd = xq.float() * xs, wq.float() * ws
                h = xd.shape[1] // 2
                return (xd[:, :h] @ wd[:, :h].t() + xd[:, h:] @ wd[:, h:].t()).to(dtype)

            def mfma8(xq, xs, wq, ws):
                acc = mfma_group_emulation(xq.float(), wq.float())
                return (acc * xs * ws.t()).to(dtype)

            return {"emulated": emulated, "mfma8 (gfx950 emulation)": mfma8}

        from aiter import hipb_mm
        from aiter.ops.shuffle import shuffle_weight

        a = self.aiter

        def shuf(wq):
            return shuffle_weight(wq, layout=(16, 16))

        ks = {
            "ck": lambda xq, xs, wq, ws: a.gemm_a8w8_CK(xq, wq, xs, ws, None, dtype),
            "ck bpreshuffle": lambda xq, xs, wq, ws: a.gemm_a8w8_bpreshuffle(
                xq, shuf(wq), xs, ws, None, dtype
            ),
        }
        if dtype == torch.bfloat16:
            ks["hipmm"] = lambda xq, xs, wq, ws: hipb_mm(
                xq,
                wq.t(),
                solution_index=-1,
                bias=None,
                out_dtype=dtype,
                scaleA=xs,
                scaleB=ws.t(),
                scaleOut=None,
                bpreshuffle=False,
            )
            if self.gfx == "gfx942":
                ks["hipmm bpreshuffle"] = lambda xq, xs, wq, ws: hipb_mm(
                    xq,
                    shuf(wq).t(),
                    solution_index=-1,
                    bias=None,
                    out_dtype=dtype,
                    scaleA=xs,
                    scaleB=ws.t(),
                    scaleOut=None,
                    bpreshuffle=True,
                )
        return ks

    def tuned_shapes(self, limit=48):
        """fp8 shapes with a tuned a8w8 config for this GPU's CU count, evenly sampled."""
        if self.device == "cpu":
            return []
        import pandas as pd

        from aiter.jit.core import AITER_CONFIGS

        shapes = set()
        for f in (
            AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE,
            AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE,
        ):
            df = pd.read_csv(f)
            df = df[df["cu_num"] == self.cu]
            if "q_dtype_w" in df:
                df = df[df["q_dtype_w"].astype(str).str.contains("float8")]
            shapes |= {(int(m), int(n), int(k)) for m, n, k in zip(df.M, df.N, df.K)}
        shapes = sorted(shapes)
        return shapes[:: max(1, len(shapes) // limit)][:limit]

    def tuned(self, kernel, m, n, k):
        """The tuned config the kernel's dispatcher would pick, or None."""
        if self.device == "cpu" or not kernel.startswith("ck"):
            return None
        try:
            from aiter.jit.core import AITER_CONFIGS
            from aiter.ops.gemm_op_a8w8 import get_GEMM_config_with_quant_type

            f = (
                AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE
                if kernel == "ck bpreshuffle"
                else AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_FILE
            )
            cfg = get_GEMM_config_with_quant_type(m, n, k, self.fp8, f)
        except Exception:  # noqa: BLE001
            return "unknown"
        return (
            None
            if cfg is None
            else f"{cfg.get('libtype', 'ck')}/splitK={cfg.get('splitK')}"
        )


# --------------------------------------------------------------------------- rules


def _group_max(t):
    m, k = t.shape
    t = F.pad(t.abs().float(), (0, -k % _MFMA_GROUP))
    return t.view(m, -1, _MFMA_GROUP).amax(-1)


def mfma_group_term(xd, wd):
    """Largest |error| the gfx950 group alignment adds to each output element.

    Per group, at most 7 products lose less than 2^-13 of the group's largest
    product, which is at most max|x| * max|w| over the group. The errors lean
    toward zero, so the term is also common (may share one sign everywhere).
    """
    g = _group_max(xd) @ _group_max(wd).t()
    return (_MFMA_GROUP - 1) * 2.0**-_MFMA_FRAC_BITS * g


def mfma_group_emulation(a, b, rows=8):
    """a @ b.T with the gfx950 group alignment, on exact fp8 codes (CPU check)."""
    k = a.shape[1]
    a, b = F.pad(a, (0, -k % _MFMA_GROUP)), F.pad(b, (0, -k % _MFMA_GROUP))
    out = []
    for i in range(0, a.shape[0], rows):
        p = (a[i : i + rows, None, :] * b[None]).double()
        p = p.view(*p.shape[:2], -1, _MFMA_GROUP)
        mx = p.abs().amax(-1, keepdim=True)
        q = torch.exp2(torch.floor(torch.log2(mx.clamp_min(1e-300))) - _MFMA_FRAC_BITS)
        out.append(((p / q).trunc() * q).sum(-1).sum(-1).float())
    return torch.cat(out)


def _mant_bits(dtype):
    return {torch.float32: 23, torch.float16: 10, torch.bfloat16: 7}.get(dtype, 3)


def ck_tile_rtol_atol(k, max_acc, out_dtype, kbatch=1, input_term=True):
    """CK Tile calculate_rtol_atol for fp8 inputs, fp32 accumulation, out_dtype output.

    From ck_tile/host/check_err.hpp and example/ck_tile/03_gemm/run_gemm_example.inc:
    get_relative_threshold<Compute, Out, Acc>(n) = max(2^-mant(Acc) / 2 * n,
    2^-mant(Compute) / 2, 2^-mant(Out) / 2); get_absolute_threshold(max, n) uses
    e = floor(log2|max|) and max(2^(e-mant(Acc)) / 2 * n, 2^(e-mant(Compute)) / 2,
    2^(e-mant(Out))). max is the signed maximum of the reference. The split-K
    term repeats both in the output type with n = kbatch; the larger wins.
    input_term=False drops the fp8 compute-type term, which charges input
    rounding that a reference consuming the same fp8 codes does not have.
    """

    def rel(compute, out, acc, n):
        return max(2.0**-acc / 2 * n, 2.0**-compute / 2, 2.0**-out / 2)

    def abs_(mx, compute, out, acc, n):
        if mx == 0:
            return 0.0
        e = math.floor(math.log2(abs(mx)))
        return max(2.0 ** (e - acc) / 2 * n, 2.0 ** (e - compute) / 2, 2.0 ** (e - out))

    c, o, a = (3 if input_term else 23), _mant_bits(out_dtype), 23
    n = -(-k // kbatch)
    rtol = max(rel(c, o, a, n), rel(o, o, o, kbatch))
    atol = max(abs_(max_acc / kbatch, c, o, a, n), abs_(max_acc, o, o, o, kbatch))
    return rtol, atol


def _fixed_ratio(ref, out):
    """checkAllclose(ref, out, rtol=atol=1e-2, catastrophic_check=True) return value."""
    try:
        from aiter.test_common import checkAllclose

        return checkAllclose(
            ref, out, rtol=1e-2, atol=1e-2, printLog=False, catastrophic_check=True
        )
    except ImportError:
        close = torch.isclose(ref, out, rtol=1e-2, atol=1e-2)
        if close.all():
            return 0.0
        ratio = 1.0 - close.float().mean().item()
        if ratio >= 0.05:
            return ratio
        if not (torch.isfinite(ref).all() and torch.isfinite(out).all()):
            return 1.0
        delta = (ref.float() - out.float()).abs().max().item()
        return 1.0 if delta > 0.5 * out.float().abs().max().item() else ratio


def _derived(ref, out, same, err, bound):
    """Per-element and aggregate-bias utilization of an ErrorBound."""
    el = (err / bound.total).nan_to_num_(nan=math.inf).max().item()
    signed = (out.float() - ref.float()).masked_fill_(same, 0)
    drift = (signed.double() * ref.double().sign()).sum().item()
    limit = math.sqrt(
        2 * math.log(2 / eb._BIAS_DELTA) * (bound.total.double() ** 2).sum().item()
    )
    limit += bound.common.double().sum().item()
    bias = abs(drift) / limit if limit > 0 else 0.0
    if not math.isfinite(drift):
        bias = math.inf
    return el, bias


def score(c, out):
    """Verdict and utilization (1.0 = at the threshold) of every rule."""
    ref, bound, k = c.ref, c.bound, c.meta["k"]
    same = out == ref
    err = (
        (out.float() - ref.float())
        .abs()
        .masked_fill_(same, 0)
        .nan_to_num_(nan=math.inf)
    )
    reff, outf = ref.float().abs(), out.float().abs()
    r = {}

    ratio, r["t_fixed"] = _timed(c.device, lambda: _fixed_ratio(ref, out))
    r["fixed_ratio"] = ratio
    r["fixed_fail"] = ratio > 0.05
    elem = (err / (1e-2 + 1e-2 * outf)).nan_to_num_(nan=math.inf).max().item()
    r["fixed_util"] = elem
    r["fixed0_fail"] = elem > 1

    max_acc = reff.max().item()
    finite = torch.isfinite(ref)
    r["ref_nonfinite"] = int((~finite).sum())
    signed_max = ref.float()[finite].max().item() if bool(finite.any()) else 0.0
    for rule, input_term in (("k_aware", True), ("k_aligned", False)):
        rtol, atol = ck_tile_rtol_atol(k, signed_max, ref.dtype, input_term=input_term)
        util = (err / (atol + rtol * reff)).nan_to_num_(nan=math.inf).max().item()
        r.update(
            {
                f"{rule}_util": util,
                f"{rule}_fail": util > 1,
                f"{rule}_rtol": rtol,
                f"{rule}_atol": atol,
            }
        )

    el, bias = _derived(ref, out, same, err, bound)
    # Share of the accumulation part of the bound used, once output rounding is spent.
    out_round = eb.output_rounding(ref)
    r["derived_acc_util"] = (
        ((err - out_round).clamp_min_(0) / (bound.total - out_round))
        .nan_to_num_(nan=math.inf)
        .max()
        .item()
    )
    r.update(
        derived_elem_util=el,
        derived_bias_util=bias,
        derived_util=max(el, bias),
        derived_fail=el > 1 or bias > 1,
    )
    r["derived_elem_fail"] = el > 1
    r["fixed0_bias_util"] = max(elem, bias)
    r["fixed0_bias_fail"] = r["fixed0_fail"] or bias > 1
    el_s, bias_s = _derived(ref, out, same, err, c.bound_sqrt)
    r.update(
        k_sqrt_util=el_s,
        k_sqrt_fail=el_s > 1,
        k_sqrt_bias_util=max(el_s, bias_s),
        k_sqrt_bias_fail=el_s > 1 or bias_s > 1,
    )
    el_m, bias_m = _derived(ref, out, same, err, c.bound_mfma)
    r.update(
        derived_mfma_elem_util=el_m,
        derived_mfma_bias_util=bias_m,
        derived_mfma_util=max(el_m, bias_m),
        derived_mfma_fail=el_m > 1 or bias_m > 1,
    )
    lib, r["t_check"] = _timed(c.device, lambda: _library_verdict(ref, out, bound))
    r.update(c.timing)
    assert (
        lib == r["derived_fail"]
    ), f"study and check_error_bound disagree: {lib} {el} {bias}"

    diff = (out.double() - ref.double()).nan_to_num(nan=math.inf)
    r["rel_fro"] = (diff.norm() / ref.double().norm().clamp_min(1e-300)).item()
    r["frac_changed"] = 1.0 - same.float().mean().item()
    r["max_ref"] = max_acc
    r["max_err"] = err.max().item()
    r["bound_med"] = bound.total.median().item()
    return r


def _library_verdict(ref, out, bound):
    log = logging.getLogger("aiter")
    level = log.level
    log.setLevel(logging.CRITICAL)
    try:
        eb.check_error_bound(ref, out, bound)
        return False
    except AssertionError:
        return True
    finally:
        log.setLevel(level)


# --------------------------------------------------------------------------- suites


class Case:
    """One (shape, distribution, seed, dtype): quantized operands, reference, bound."""

    # "fp32": the test's reference (fp32 GEMM on the device); "fp64": the same
    # dequantized operands multiplied in fp64, for telling reference error apart.
    reference = "fp32"

    def __init__(self, be, dist, m, n, k, seed, dtype):
        self.device = dev = be.device
        x, w = make_operands(dist, m, n, k, seed, dev)
        self.xq, self.xs = be.quant(x, dtype)
        self.wq, self.ws = be.quant(w, dtype)
        self.xd, self.wd = self.xq.float() * self.xs, self.wq.float() * self.ws
        ref32, t32 = _timed(dev, lambda: F.linear(self.xd, self.wd))
        ref64, t64 = _timed(dev, lambda: F.linear(self.xd.double(), self.wd.double()))
        self.ref32 = ref64 if self.reference == "fp64" else ref32
        del ref32, ref64
        self.ref = self.ref32.to(dtype)
        self.bound, t_bound = _timed(
            dev, lambda: eb.gemm_error_bound(self.xd, self.wd, self.ref)
        )
        self.timing = {"t_ref32": t32, "t_ref64": t64, "t_bound": t_bound}
        g = mfma_group_term(self.xd, self.wd)
        self.bound_mfma = eb.ErrorBound(self.bound.total + g, self.bound.common + g)
        # Simple K-aware baseline (PyTorch's fp32 GEMM test, rocRoller): one
        # output rounding on each side plus sqrt(K) * eps_fp32 * max|x| * max|w|.
        acc = math.sqrt(k) * torch.finfo(torch.float32).eps
        acc *= self.xd.abs().max().item() * self.wd.abs().max().item()
        out_round = eb.output_rounding(self.ref)
        self.bound_sqrt = eb.ErrorBound(out_round + acc, torch.zeros_like(out_round))
        self.meta = {
            "reference": self.reference,
            "dist": dist,
            "m": m,
            "n": n,
            "k": k,
            "seed": seed,
            "dtype": str(dtype).replace("torch.", ""),
        }


def _sync(device):
    if device != "cpu":
        torch.cuda.synchronize()


def _timed(device, f):
    """f() and its wall time in seconds, synchronized on the GPU."""
    _sync(device)
    t = time.perf_counter()
    r = f()
    _sync(device)
    return r, time.perf_counter() - t


def run_clean(be, shapes, dists, seeds, dtypes, emit):
    for dtype in dtypes:
        for m, n, k in shapes:
            for dist in dists:
                for seed in seeds:
                    c = Case(be, dist, m, n, k, seed, dtype)
                    for name, fn in be.kernels(dtype).items():
                        row = dict(
                            suite="clean",
                            gfx=be.gfx,
                            cu=be.cu,
                            kernel=name,
                            tuned=be.tuned(name, m, n, k),
                            **c.meta,
                        )
                        try:
                            out = fn(c.xq, c.xs, c.wq, c.ws)
                            _sync(be.device)
                        except Exception as e:  # noqa: BLE001
                            emit(dict(row, error=str(e)[:160]))
                            continue
                        # Second call: the first may include JIT loading.
                        _, t_kernel = _timed(
                            be.device, lambda fn=fn, c=c: fn(c.xq, c.xs, c.wq, c.ws)
                        )
                        emit(dict(row, t_kernel=t_kernel, **score(c, out)))
                    del c


def _trunc_bf16(t):
    return (
        (t.float().contiguous().view(torch.int32) & -65536)
        .view(torch.float32)
        .to(torch.bfloat16)
    )


def _bf16_accumulate(c, chunk=128):
    acc = torch.zeros_like(c.ref32, dtype=torch.bfloat16)
    for lo in range(0, c.xd.shape[1], chunk):
        acc = (
            acc.float() + c.xd[:, lo : lo + chunk] @ c.wd[:, lo : lo + chunk].t()
        ).to(torch.bfloat16)
    return acc


def _stale_tile(o):
    o = o.clone()
    if o.shape[0] >= 32:
        o[16:32, 0:16] = o[0:16, 0:16]
    else:
        o[:, 16:32] = o[:, 0:16]
    return o


def _stale_tiles(frac):
    """A race leaving `frac` of the outputs stale: random 16x16 tiles (or 16-wide
    row segments when M < 16) hold a neighbouring tile's values."""

    def g(o):
        o = o.clone()
        th = 16 if o.shape[0] >= 32 else 1
        rows, cols = o.shape[0] // th, o.shape[1] // 16 - 1
        n = max(1, round(frac * o.numel() / (th * 16)))
        gen = torch.Generator(device=o.device).manual_seed(o.numel())
        idx = torch.randperm(rows * cols, device=o.device, generator=gen)[:n].tolist()
        for t in idx:
            r, c = (t // cols) * th, (t % cols) * 16
            o[r : r + th, c : c + 16] = o[r : r + th, c + 16 : c + 32]
        return o

    return g


def _scale_elem(f):
    def g(o):
        o = o.clone()
        i = o.numel() // 2 + 7
        o.view(-1)[i] = o.view(-1)[i] * f
        return o

    return g


def _nan_elem(o):
    o = o.clone()
    o.view(-1)[o.numel() // 3] = float("nan")
    return o


def defects_on_operands(c):
    """Defects reproduced by running the real kernel on corrupted operands.

    name -> (xq, xs, wq, ws) for the kernel, or None if not applicable.
    """
    k = c.xq.shape[1]

    def zero_k(lo, hi):
        z = c.xq.clone()
        z[:, lo:hi] = 0
        return z

    d = {}
    for p in (4, 6, 8, 10, 12):
        d[f"w scale x(1+2^-{p})"] = (c.xq, c.xs, c.wq, c.ws * (1 + 2.0**-p))
    d["w scale x2 (fp8 format mix-up)"] = (c.xq, c.xs, c.wq, c.ws * 2)
    d["scales stored in bf16"] = (
        c.xq,
        c.xs.to(torch.bfloat16).float(),
        c.wq,
        c.ws.to(torch.bfloat16).float(),
    )
    xs1 = c.xs.clone()
    xs1[xs1.shape[0] // 2] *= 1 + 2.0**-6
    d["one row scale x(1+2^-6)"] = (c.xq, xs1, c.wq, c.ws)
    d["x scale off by one row"] = (
        (c.xq, c.xs.roll(1, 0), c.wq, c.ws) if c.xs.shape[0] > 1 else None
    )
    d["drop K tail (last 16)"] = (zero_k(k - 16, k), c.xs, c.wq, c.ws)
    d["drop K tail (last 64)"] = (zero_k(k - 64, k), c.xs, c.wq, c.ws)
    d["drop one 32-wide K block"] = (zero_k(k // 2, k // 2 + 32), c.xs, c.wq, c.ws)
    d["drop one K element"] = (zero_k(k // 3, k // 3 + 1), c.xs, c.wq, c.ws)
    return d


def run_defects(be, shapes, dists, seeds, emit):
    dtype = torch.bfloat16
    for m, n, k in shapes:
        for dist in dists:
            for seed in seeds:
                c = Case(be, dist, m, n, k, seed, dtype)
                base = dict(suite="defects", gfx=be.gfx, cu=be.cu, **c.meta)
                # Kernel-independent emulations of defective arithmetic.
                emulated = {
                    "bf16 output truncation (RZ, emulated)": _trunc_bf16(c.ref32),
                    "bf16 accumulator per 128 K (emulated)": _bf16_accumulate(c),
                }
                for d, out in emulated.items():
                    emit(
                        dict(
                            base,
                            kernel="emulated",
                            defect=d,
                            kind="emulated",
                            **score(c, out),
                        )
                    )
                ops = defects_on_operands(c)
                for name, fn in be.kernels(dtype).items():
                    row = dict(base, kernel=name, tuned=be.tuned(name, m, n, k))
                    try:
                        clean = fn(c.xq, c.xs, c.wq, c.ws)
                        _sync(be.device)
                    except Exception as e:  # noqa: BLE001
                        emit(dict(row, defect="none", error=str(e)[:160]))
                        continue
                    emit(
                        dict(
                            row,
                            defect="none",
                            kind="control",
                            **score(c, clean),
                        )
                    )
                    for d, args in ops.items():
                        if args is None:
                            continue
                        out = fn(*args)
                        _sync(be.device)
                        emit(
                            dict(
                                row,
                                defect=d,
                                kind="operand",
                                **score(c, out),
                            )
                        )
                    for kb in (2, 4, 8):
                        if k % (kb * 128):
                            continue
                        w = k // kb
                        parts = [
                            fn(
                                c.xq[:, i * w : (i + 1) * w].contiguous(),
                                c.xs,
                                c.wq[:, i * w : (i + 1) * w].contiguous(),
                                c.ws,
                            )
                            for i in range(kb)
                        ]
                        out = parts[0]
                        for p in parts[1:]:
                            out = (
                                out + p
                            )  # bf16 + bf16: one output-dtype rounding per add
                        _sync(be.device)
                        emit(
                            dict(
                                row,
                                defect=f"split-K={kb}, partials summed in bf16",
                                kind="operand",
                                **score(c, out),
                            )
                        )
                    post = {
                        "stale 16x16 tile": _stale_tile,
                        "stale tiles, 0.1% of outputs": _stale_tiles(0.001),
                        "stale tiles, 1% of outputs": _stale_tiles(0.01),
                        "stale tiles, 4.5% of outputs": _stale_tiles(0.045),
                        "one element x(1+2^-4)": _scale_elem(1 + 2.0**-4),
                        "one element x(1+2^-6)": _scale_elem(1 + 2.0**-6),
                        "one NaN element": _nan_elem,
                    }
                    for d, f in post.items():
                        emit(
                            dict(
                                row,
                                defect=d,
                                kind="output",
                                **score(c, f(clean)),
                            )
                        )
                del c
    run_live(be, dists, seeds, emit)


# Open at the time of writing: hipb_mm bpreshuffle fp8 on gfx942 is wrong (NaN or
# up to 1.67 relative error) when K % 64 == 32 (ROCm/aiter#8523).
LIVE_SHAPES = [
    (m, n, k)
    for k in (544, 1056, 4128, 7200, 576, 1088, 4096, 7168)
    for n in (512, 4096)
    for m in (1, 16, 128)
]


def run_live(be, dists, seeds, emit, shapes=LIVE_SHAPES):
    """A real kernel defect, scored as found: hipmm bpreshuffle at K % 64 == 32,
    with K % 64 == 0 shapes as controls. The defect can also fault the GPU, which
    ends the process; the `live` suite with one MxNxK per process isolates that."""
    if be.gfx != "gfx942":
        return
    dtype = torch.bfloat16
    fn = be.kernels(dtype)["hipmm bpreshuffle"]
    for m, n, k in shapes:
        for dist in dists:
            for seed in seeds:
                c = Case(be, dist, m, n, k, seed, dtype)
                defect = (
                    "hipmm bpreshuffle, K % 64 == 32 (aiter#8523)" if k % 64 else "none"
                )
                row = dict(
                    suite="defects",
                    gfx=be.gfx,
                    cu=be.cu,
                    kernel="hipmm bpreshuffle",
                    defect=defect,
                    kind="live" if k % 64 else "live control",
                    **c.meta,
                )
                try:
                    out = fn(c.xq, c.xs, c.wq, c.ws)
                    _sync(be.device)
                except Exception as e:  # noqa: BLE001
                    emit(dict(row, error=str(e)[:160]))
                    continue
                emit(dict(row, **score(c, out)))
                del c


# --------------------------------------------------------------------------- summary


def _load(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def _pct(a, b):
    return f"{a}/{b}" if b else "-"


def _fails(rows, rule):
    return sum(bool(r.get(f"{rule}_fail", False)) for r in rows)


def _util(r, rule):
    return r.get("fixed_util" if rule == "fixed0" else f"{rule}_util", 0.0)


def _row(label, rows):
    return (
        f"| {label} | {len(rows)} | "
        + " | ".join(str(_fails(rows, x)) for x in RULES)
        + " |"
    )


def _header(first, second="outputs"):
    return [
        f"| {first} | {second} | " + " | ".join(RULES) + " |",
        "| --- | --- |" + " --- |" * len(RULES),
    ]


def _cost(clean):
    """Seconds per suite: reference, bound, checks, kernel (one row per Case)."""
    keys = ("t_ref32", "t_ref64", "t_bound", "t_check", "t_fixed", "t_kernel")
    cases = collections.defaultdict(list)
    for r in clean:
        if all(k in r for k in keys):
            cases[(r["m"], r["n"], r["k"], r["dist"], r["seed"], r["dtype"])].append(r)
    if not cases:
        return []

    def per_case(g):
        # Reference and bound are per case; checks and kernel are per kernel.
        v = [g[0][k] for k in keys[:3]]
        return v + [sum(r[k] for r in g) / len(g) for k in keys[3:]]

    vals = [sum(c) for c in zip(*map(per_case, cases.values()))]
    big = max(cases, key=lambda c: c[0] * c[1] * c[2])
    bigv = per_case(cases[big])
    cols = (
        "fp32 ref",
        "fp64 ref",
        "bound (sum|x||w| GEMM)",
        "check_error_bound",
        "checkAllclose",
        "kernel",
    )
    return [
        "### Cost (seconds, GPU-synchronized; one test case = shape x input x seed x dtype)\n",
        "| | " + " | ".join(cols) + " |",
        "| --- |" + " --- |" * len(cols),
        f"| all {len(cases)} cases | " + " | ".join(f"{v:.2f}" for v in vals) + " |",
        f"| largest ({big[0]}x{big[1]}x{big[2]}) | "
        + " | ".join(f"{v:.4f}" for v in bigv)
        + " |",
        "",
    ]


def summarize(paths, exclude_tuned=()):
    """Markdown tables. Outputs from tuned configs in exclude_tuned are left out
    of every table and counted separately."""
    loaded = _load(paths)
    errors = [r for r in loaded if "error" in r]
    rows = [r for r in loaded if "error" not in r]
    excluded = [r for r in rows if r.get("tuned") in exclude_tuned]
    rows = [r for r in rows if r.get("tuned") not in exclude_tuned]
    out = []
    clean = [r for r in rows if r["suite"] == "clean"]
    defects = [r for r in rows if r["suite"] == "defects"]
    real = [r for r in defects if r["defect"] != "none"]
    controls = [r for r in defects if r["defect"] == "none"]

    gfx = sorted({f"{r['gfx']} ({r['cu']} CUs)" for r in rows})
    refs = sorted({r.get("reference", "fp32") for r in rows})
    out.append(f"## {', '.join(gfx)}; reference {', '.join(refs)}\n")
    out.append("Cells: failures of known-good outputs, or defective outputs caught.\n")
    out.extend(_header("set"))
    if clean:
        tuned = [r for r in clean if r.get("tuned")]
        out.append(
            _row(
                "known-good, untuned kernels", [r for r in clean if not r.get("tuned")]
            )
        )
        cfg = ", ".join(sorted({r["tuned"] for r in tuned}))
        out.append(_row(f"known-good, tuned kernels ({cfg or 'none'})", tuned))
    if controls:
        out.append(_row("known-good, defect-suite controls", controls))
    if real:
        rel = collections.defaultdict(list)
        for r in real:
            rel[r["defect"]].append(r["rel_fro"])
        med = {d: sorted(v)[len(v) // 2] for d, v in rel.items()}
        subtle = [r for r in real if med[r["defect"]] < 1e-2]
        gross = [r for r in real if med[r["defect"]] >= 1e-2]
        out.append(_row("subtle defects (median rel. error < 1%), caught", subtle))
        out.append(_row("gross defects (median rel. error >= 1%), caught", gross))
        tuned_d = [r for r in real if r.get("tuned")]
        if tuned_d:
            out.append(_row("defects on tuned kernels, caught", tuned_d))
        live = [r for r in real if r.get("kind") == "live"]
        if live:
            out.append(_row("live defect (aiter#8523), caught", live))
    if excluded:
        out.append(
            f"\nLeft out: {len(excluded)} outputs from {sorted(set(exclude_tuned))}:\n"
        )
        out.extend(_header("set"))
        out.append(
            _row(
                "known-good (clean + controls)",
                [
                    r
                    for r in excluded
                    if r["suite"] == "clean" or r.get("defect") == "none"
                ],
            )
        )
    out.append("")

    if clean:
        acc = max(r.get("derived_acc_util", 0.0) for r in clean)
        el = max(r.get("derived_elem_util", 0.0) for r in clean)
        bias = max(r.get("derived_bias_util", 0.0) for r in clean)
        out.append(
            f"derived on known-good outputs: worst element {el:.3g} of its bound, "
            f"worst bias {bias:.3g}; at most {acc:.2g} of the accumulation term "
            "(lam*sqrt(K)*u*mass) used once output rounding is spent.\n"
        )
        ks = sorted({r["k"] for r in clean if (r["m"], r["n"]) == (256, 1024)})
        if len(ks) > 2:
            out.append("### Worst utilization against K (M=256, N=1024, untuned)\n")
            out.append("| K | " + " | ".join(RULES) + " |")
            out.append("| --- |" + " --- |" * len(RULES))
            for k in ks:
                g = [
                    r
                    for r in clean
                    if (r["m"], r["n"], r["k"]) == (256, 1024, k) and not r.get("tuned")
                ]
                out.append(
                    f"| {k} | "
                    + " | ".join(f"{max(_util(r, x) for r in g):.2g}" for x in RULES)
                    + " |"
                )
            out.append("")
        out.extend(_cost(clean))

    if real:
        a = [r for r in real if r["dist"] == "llm"]
        b = [r for r in real if r["dist"] == "llm_small"]
        if a and b:
            out.append(
                "### Magnitude control: same fp8 codes, outputs x2^-4 "
                "(llm -> llm_small), caught\n"
            )
            out.append("| | " + " | ".join(RULES) + " |")
            out.append("| --- |" + " --- |" * len(RULES))
            out.append(
                "| all defects | "
                + " | ".join(f"{_fails(a, x)} -> {_fails(b, x)}" for x in RULES)
                + " |\n"
            )
        out.append("### Per defect, caught / outputs\n")
        out.extend(_header("defect", "rel. error"))
        for d in dict.fromkeys(r["defect"] for r in real):
            g = [r for r in real if r["defect"] == d]
            rel = sorted(r["rel_fro"] for r in g)[len(g) // 2]
            out.append(
                f"| {d} | {rel:.1e} | "
                + " | ".join(_pct(_fails(g, x), len(g)) for x in RULES)
                + " |"
            )
        out.append("")
    if errors:
        out.append(
            f"{len(errors)} kernel calls raised (unsupported shape or kernel); "
            f"first: {errors[0].get('kernel')} {errors[0].get('m')}x{errors[0].get('n')}"
            f"x{errors[0].get('k')}: {errors[0]['error'][:100]}"
        )
    print("\n".join(out))


# --------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("suite", choices=["clean", "defects", "live", "summarize"])
    p.add_argument("files", nargs="*", help="JSONL files (summarize)")
    p.add_argument("--out", help="JSONL output (clean, defects)")
    p.add_argument(
        "--shapes",
        default="ci,prod,k,tuned",
        help=f"comma list of {sorted(SHAPES)}, tuned (configs for this GPU) and MxNxK",
    )
    p.add_argument("--dists", default=",".join(DISTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--dtypes", default="bf16,fp16")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument(
        "--reference",
        default="fp32",
        choices=["fp32", "fp64"],
        help="precision of the reference GEMM on the dequantized operands",
    )
    p.add_argument(
        "--exclude-tuned",
        action="append",
        default=[],
        help="summarize: leave out outputs of this tuned config (e.g. ck/splitK=3)",
    )
    a = p.parse_args()
    if a.suite == "summarize":
        summarize(a.files, tuple(a.exclude_tuned))
        return
    if a.out:
        with open(a.out, "w") as f:
            run(a, f)
    else:
        run(a, sys.stdout)


def run(a, f):
    Case.reference = a.reference
    be = Backend(a.device)
    dists = a.dists.split(",")
    t0, n = time.time(), [0]

    def emit(row):
        f.write(json.dumps(row) + "\n")
        f.flush()
        n[0] += 1
        if n[0] % 200 == 0:
            print(f"{n[0]} rows, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)

    if a.suite == "clean":
        shapes = [
            s
            for name in a.shapes.split(",")
            for s in (
                be.tuned_shapes()
                if name == "tuned"
                else (
                    [tuple(map(int, name.split("x")))]
                    if name not in SHAPES
                    else SHAPES[name]
                )
            )
        ]
        print(f"{len(shapes)} shapes", file=sys.stderr)
        dtypes = [
            {"bf16": torch.bfloat16, "fp16": torch.float16}[d]
            for d in a.dtypes.split(",")
        ]
        run_clean(be, shapes, dists, a.seeds, dtypes, emit)
    elif a.suite == "live":
        custom = a.shapes.split(",") != ["ci", "prod", "k", "tuned"]
        shapes = (
            [tuple(map(int, s.split("x"))) for s in a.shapes.split(",")]
            if custom
            else LIVE_SHAPES
        )
        run_live(be, dists, a.seeds, emit, shapes)
    else:
        shapes = SHAPES["smoke"] if a.device == "cpu" else DEFECT_SHAPES
        run_defects(be, shapes, dists, a.seeds, emit)
    print(f"DONE {n[0]} rows in {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
