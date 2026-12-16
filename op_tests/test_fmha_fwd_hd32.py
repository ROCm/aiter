# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Correctness + performance test for the native HIP head-dim-32 bf16 FMHA forward (gfx942).

Op under test: aiter.fmha_fwd_hd32 / aiter.fmha_hd32_rope_k  (aiter/ops/mha_hd32.py, csrc/kernels/fmha_fwd_hd32).
Shapes are the SAM 3.1 video tracker's: q 5184 tokens, 8 heads, head dim 32, kv up to 36544 (batch 7 = multiplex buckets,
batch 1 for up to 16 objects), plus ragged / tiny shapes for the tails.

Reference: fp32 einsum attention. Candidates in the perf table: aiter.flash_attn_func (which routes eligible shapes to the kernel),
CK through aiter.flash_attn_func with the kernel switched off (head dim 32 native CK tile), and torch SDPA.
"""

import argparse
import math
import sys
from unittest import mock

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942"]
D = 32
# P is truncated to bf16, which biases the output low: about -2.9e-3 (rms 3.3e-3) of the output on positive V,
# while torch's CK SDPA shows -5.4e-3 (rms 5.6e-3). Pinned with headroom so the bias cannot regress unnoticed.
_MAX_ABS_BIAS = 4e-3
_MAX_REL_RMS = 4.5e-3

# (batch, sq, sk, heads)
_CORRECTNESS_SHAPES = [
    (1, 1, 1, 8),
    (1, 5, 63, 8),
    (1, 127, 64, 8),
    (2, 257, 129, 8),
    (2, 300, 36545, 8),  # ragged kv
    (1, 5184, 36544, 8),
    (7, 5184, 5184, 8),
]
# q = 5184 unless stated. Batch 1-7: tracker with 1-16 (batch 1) up to ~128 (batch 7) objects.
_PERF_SHAPES = (
    [(b, 5184, 36544, 8) for b in range(1, 8)]  # memory cross-attention, batch sweep
    + [(b, 5184, 5184, 8) for b in range(1, 8)]  # self-attention, batch sweep
    + [
        (b, 5184, kv, 8) for b in (1, 7) for kv in (10416, 20816, 31360)
    ]  # kv grows with the memory bank
    + [(b, 5184, 36545, 8) for b in (1, 7)]  # ragged kv
    + [(b, q, 5184, 8) for b in (1, 7, 16) for q in (1, 2, 4, 8)]  # small q
    + [(8, 5184, 4568, 8)]  # the chunk shape that split_kv feeds CK
)
_ITERS = 101
_WARMUP = 10
_HEAD_MAJOR = False


def ref_attention(q, k, v, scale):
    """fp32 reference, one batch element at a time (the score matrix is large for long kv)."""
    outs = []
    for i in range(q.size(0)):
        s = torch.einsum("shd,khd->hsk", q[i].float(), k[i].float()) * scale
        p = torch.softmax(s, dim=-1)
        outs.append(torch.einsum("hsk,khd->shd", p, v[i].float()))
    return torch.stack(outs)


def ref_rope(x, tab, n_rope):
    """sam3 apply_rotary_enc semantics: fp32 complex multiply on adjacent pairs, bf16 result; token t uses row t % L."""
    B, L, H, _ = x.shape
    xc = torch.view_as_complex(x.float().reshape(B, L, H, D // 2, 2))
    rows = torch.arange(L, device=x.device) % tab.size(0)
    f = torch.complex(tab[rows, :, 0], tab[rows, :, 1]).reshape(1, L, 1, D // 2)
    rot = torch.view_as_real(xc * f).reshape(B, L, H, D).to(x.dtype)
    out = x.clone()
    out[:, :n_rope] = rot[:, :n_rope]
    return out


def make_freqs(length=5184, device="cuda"):
    pos = torch.arange(length, device=device, dtype=torch.float32)
    inv = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=device).float() / D))
    return torch.polar(torch.ones(length, D // 2, device=device), torch.outer(pos, inv))


def check_correctness():
    fails = 0
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(0)
    for b, sq, sk, h in _CORRECTNESS_SHAPES:
        q = torch.randn(b, sq, h, D, dtype=dtypes.bf16)
        k = torch.randn(b, sk, h, D, dtype=dtypes.bf16)
        v = torch.randn(b, sk, h, D, dtype=dtypes.bf16)
        ref = ref_attention(q, k, v, scale)
        o = aiter.fmha_fwd_hd32(q, k, v)
        err = checkAllclose(
            ref,
            o.float(),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=0.0,
            msg=f"hd32 b{b} sq{sq} sk{sk} h{h}",
        )
        fails += int(err > 0)
    # token-major K/V (the SAM3 layout: q head-major view, K/V [B, L, H, D] contiguous) and a custom scale
    q = torch.randn(2, 1000, 8, D, dtype=dtypes.bf16)
    k = torch.randn(2, 3000, 8, D, dtype=dtypes.bf16)
    v = torch.randn(2, 3000, 8, D, dtype=dtypes.bf16)
    qh = q.transpose(1, 2).contiguous().transpose(1, 2)  # head-major storage, BSHD view
    o = aiter.fmha_fwd_hd32(qh, k, v, softmax_scale=0.3)
    fails += int(
        checkAllclose(
            ref_attention(q, k, v, 0.3),
            o.float(),
            rtol=2e-2,
            atol=2e-2,
            tol_err_ratio=0.0,
            msg="hd32 head-major q / token-major kv / scale 0.3",
        )
        > 0
    )
    # static softmax reference (the default) must agree with the online max on adversarial inputs, including the
    # per-wave fallback to the online max when the Cauchy-Schwarz bound is far looser than the true max
    import aiter.ops.mha_hd32 as hd32_module

    def adversarial(tag, q, k, v, scale_=scale):
        nonlocal fails
        ref_ = ref_attention(q, k, v, scale_)
        try:
            for static_max in (True, False):
                hd32_module._STATIC_MAX = static_max
                o_ = aiter.fmha_fwd_hd32(q, k, v, softmax_scale=scale_)
                ok = torch.isfinite(o_.float()).all().item()
                fails += int(not ok)
                fails += int(
                    checkAllclose(
                        ref_,
                        o_.float(),
                        rtol=2e-2,
                        atol=2e-2,
                        tol_err_ratio=0.0,
                        msg=f"hd32 {tag} static_max={int(static_max)}",
                    )
                    > 0
                )
        finally:
            hd32_module._STATIC_MAX = True

    qa = torch.randn(1, 700, 8, D, dtype=dtypes.bf16)
    ka = torch.randn(1, 3000, 8, D, dtype=dtypes.bf16)
    va = torch.randn(1, 3000, 8, D, dtype=dtypes.bf16)
    adversarial("large logits (q, k x6)", qa * 6, ka * 6, va)
    k_outlier = ka.clone()
    k_outlier[
        :, 1234
    ] *= 400.0  # one huge key: bound ~100x looser than the true max for most rows -> fallback path
    adversarial("outlier key (loose bound)", qa, k_outlier, va)
    adversarial("zero queries", torch.zeros_like(qa), ka, va)
    q_peak = (
        ka[:, 17 : 17 + 1].expand(1, 700, 8, D).contiguous() * 3
    )  # every query is aligned with key 17: very peaked
    adversarial("peaked (queries aligned with one key)", q_peak, ka, va)
    # |q|^2 underflows to 0 (q below 2^-75) while |k|^2 overflows to inf (k above 2^64), so the static bound
    # is 0 * inf = NaN and the first-tile check must fail and fall back to the online max, not propagate NaN
    adversarial("tiny q, huge k (NaN bound)", qa * 2.0**-80, ka * 2.0**86, va)
    adversarial(
        "ragged kv, large logits",
        (qa[:, :130] * 5).contiguous(),
        (ka[:, :77] * 5).contiguous(),
        va[:, :77].contiguous(),
    )
    # RoPE: q fused, K standalone pass, K fused
    tab_c = make_freqs()
    tab = torch.view_as_real(tab_c).contiguous()
    q = torch.randn(2, 5184, 8, D, dtype=dtypes.bf16)
    k = torch.randn(2, 5184 * 2 + 256, 8, D, dtype=dtypes.bf16)
    v = torch.randn(2, 5184 * 2 + 256, 8, D, dtype=dtypes.bf16)
    n_rope = 5184 * 2
    q_rot, k_rot = ref_rope(q, tab, 5184), ref_rope(k, tab, n_rope)
    ref = ref_attention(q_rot, k_rot, v, scale)
    k_got = aiter.fmha_hd32_rope_k(k, tab_c, n_rope)
    fails += int(
        checkAllclose(
            k_rot.float(),
            k_got.float(),
            rtol=1e-2,
            atol=2e-2,
            tol_err_ratio=0.0,
            msg="hd32 standalone K rope vs fp32 complex multiply",
        )
        > 0
    )
    for tag, o in (
        ("q fused + standalone K", aiter.fmha_fwd_hd32(q, k_got, v, rope_freqs=tab_c)),
        (
            "q and K fused",
            aiter.fmha_fwd_hd32(q, k, v, rope_freqs=tab_c, rope_k=n_rope),
        ),
    ):
        fails += int(
            checkAllclose(
                ref,
                o.float(),
                rtol=2e-2,
                atol=2e-2,
                tol_err_ratio=0.0,
                msg=f"hd32 rope: {tag}",
            )
            > 0
        )
    fails += check_bias()
    fails += check_op_schema()
    fails += check_invalid_inputs()
    return fails


def check_bias():
    """Mean relative error and rms of the output on positive V (V in [1, 2], so nothing averages out).

    A constant bias passes an allclose tolerance, so the truncation bias of P gets its own bound.
    """
    fails = 0
    for sk in (5184, 36544):
        torch.manual_seed(1)
        q = torch.randn(2, 5184, 8, D, dtype=dtypes.bf16)
        k = torch.randn(2, sk, 8, D, dtype=dtypes.bf16)
        v = (torch.rand(2, sk, 8, D) + 1.0).to(dtypes.bf16)
        ref = ref_attention(q, k, v, 1 / math.sqrt(D))
        d = aiter.fmha_fwd_hd32(q, k, v).float() - ref
        bias = (d.sum() / ref.sum()).item()
        rms = (d.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        ok = abs(bias) < _MAX_ABS_BIAS and rms < _MAX_REL_RMS
        print(
            f"hd32 positive-V bias, kv {sk}: bias {bias:+.2e} (limit {_MAX_ABS_BIAS:.0e}), "
            f"rms {rms:.2e} (limit {_MAX_REL_RMS:.1e}) {'ok' if ok else 'FAIL'}"
        )
        fails += int(not ok)
    return fails


def check_op_schema():
    """The op must register with its real signature (no injected `dummy` argument)."""
    schema = str(torch.ops.aiter.fmha_fwd_hd32_op.default._schema)
    if "dummy" in schema:
        print(f"hd32 op schema has an injected argument: {schema}")
        return 1
    return 0


def check_invalid_inputs():
    """Inputs the kernel cannot handle must raise, not crash the process or return NaN / garbage."""
    fails = 0
    q = torch.randn(1, 300, 4, D, dtype=dtypes.bf16)
    k = torch.randn(1, 500, 4, D, dtype=dtypes.bf16)
    v = torch.randn(1, 500, 4, D, dtype=dtypes.bf16)
    bad = {
        "empty kv": lambda: aiter.fmha_fwd_hd32(q, k[:, :0], v[:, :0]),
        "negative scale": lambda: aiter.fmha_fwd_hd32(q, k, v, softmax_scale=-0.5),
        "zero scale": lambda: aiter.fmha_fwd_hd32(q, k, v, softmax_scale=0.0),
        "nan scale": lambda: aiter.fmha_fwd_hd32(q, k, v, softmax_scale=float("nan")),
        "rope_k without table": lambda: aiter.fmha_fwd_hd32(q, k, v, rope_k=32),
        "negative rope_k": lambda: aiter.fmha_fwd_hd32(
            q, k, v, rope_freqs=make_freqs(), rope_k=-1
        ),
        "fp16 input": lambda: aiter.fmha_fwd_hd32(q.half(), k.half(), v.half()),
        "gqa heads": lambda: aiter.fmha_fwd_hd32(q, k[:, :, :2], v[:, :, :2]),
        "k/v shape mismatch": lambda: aiter.fmha_fwd_hd32(q, k, v[:, :100]),
        "head dim 64": lambda: aiter.fmha_fwd_hd32(
            q.new_empty(1, 300, 4, 64),
            q.new_empty(1, 500, 4, 64),
            q.new_empty(1, 500, 4, 64),
        ),
        "unaligned base pointer": lambda: aiter.fmha_fwd_hd32(
            q, torch.empty(500 * 4 * D + 1, dtype=dtypes.bf16)[1:].view(1, 500, 4, D), v
        ),
        "rope table shorter than Sq": lambda: aiter.fmha_fwd_hd32(
            q, k, v, rope_freqs=make_freqs(100)
        ),
        "rope_k > kv length": lambda: aiter.fmha_fwd_hd32(
            q, k, v, rope_freqs=make_freqs(), rope_k=501
        ),
        "rope table wrong shape": lambda: aiter.fmha_fwd_hd32(
            q, k, v, rope_freqs=torch.ones(400, 8, 2)
        ),
        "rope_k pass: fp16 k": lambda: aiter.fmha_hd32_rope_k(
            k.half(), make_freqs(), 10
        ),
        "rope_k pass: negative n_rope": lambda: aiter.fmha_hd32_rope_k(
            k, make_freqs(), -1
        ),
        "rope_k pass: n_rope > kv length": lambda: aiter.fmha_hd32_rope_k(
            k, make_freqs(), 501
        ),
    }
    if torch.cuda.device_count() > 1:
        q1, k1, v1 = q.to("cuda:1"), k.to("cuda:1"), v.to("cuda:1")
        bad["q and k on different devices"] = lambda: aiter.fmha_fwd_hd32(q, k1, v1)
    for name, fn in bad.items():
        try:
            fn()
        except (RuntimeError, ValueError, AssertionError):
            continue
        print(f"hd32 invalid input '{name}' was accepted")
        fails += 1
    # an empty query is valid and returns an empty output
    o = aiter.fmha_fwd_hd32(q[:, :0], k, v)
    fails += int(o.shape != (1, 0, 4, D))
    # inputs on a non-current device are served on that device (device guard)
    if torch.cuda.device_count() > 1:
        o1 = aiter.fmha_fwd_hd32(q1, k1, v1)  # current device is still 0
        with torch.cuda.device(1):
            err = (o1.float() - ref_attention(q1, k1, v1, 1 / math.sqrt(D))).abs().max()
        fails += int(o1.device.index != 1 or err.item() > 2e-2)
    return fails


def _ck_flash_attn_func(q, k, v, scale):
    """flash_attn_func with the head-dim-32 kernel switched off, i.e. CK."""
    import aiter.ops.mha as mha_module

    with mock.patch.object(mha_module, "can_use_fmha_hd32", return_value=False):
        return aiter.flash_attn_func(q, k, v, softmax_scale=scale, causal=False)


def check_dispatch():
    """aiter.flash_attn_func reaches the kernel for eligible calls and falls back to CK otherwise."""
    import aiter.ops.mha as mha_module

    base = {
        "dtype": dtypes.bf16,
        "hq": 8,
        "hk": 8,
        "d": 32,
        "sq": 1024,
        "sk": 5184,
        "causal": False,
    }
    cases = [  # (name, the kernel is expected, overrides of base; "kw" goes to flash_attn_func)
        ("eligible", True, {}),
        ("at the thresholds", True, {"sq": 512, "sk": 4096}),
        ("sq below the threshold", False, {"sq": 511}),
        ("sk below the threshold", False, {"sk": 4095}),
        ("causal", False, {"causal": True}),
        ("return_lse", False, {"kw": {"return_lse": True}}),
        ("window", False, {"kw": {"window_size": (64, 64, 0)}}),
        ("GQA", False, {"hk": 4}),
        ("fp16", False, {"dtype": dtypes.fp16}),
        ("head dim 64", False, {"d": 64}),
    ]
    fails = 0
    torch.manual_seed(0)
    for name, expect, over in cases:
        c = {**base, **over}
        q = torch.randn(2, c["sq"], c["hq"], c["d"], dtype=c["dtype"])
        k = torch.randn(2, c["sk"], c["hk"], c["d"], dtype=c["dtype"])
        v = torch.randn_like(k)
        with mock.patch.object(
            mha_module, "fmha_fwd_hd32", wraps=mha_module.fmha_fwd_hd32
        ) as spy:
            out = aiter.flash_attn_func(q, k, v, causal=c["causal"], **c.get("kw", {}))
        out = out[0] if isinstance(out, (tuple, list)) else out
        if spy.called != expect:
            print(
                f"dispatch FAIL [{name}]: kernel used={spy.called}, expected {expect}"
            )
            fails += 1
        if expect:  # the output of a routed call against the fp32 reference
            err = checkAllclose(
                ref_attention(q, k, v, c["d"] ** -0.5),
                out.float(),
                rtol=2e-2,
                atol=2e-2,
                tol_err_ratio=0.0,
                msg=f"dispatch [{name}] output",
            )
            fails += int(err > 0)
    # a kernel that fails to build or launch is replaced by CK, once and for good
    q = torch.randn(2, 1024, 8, 32, dtype=dtypes.bf16)
    k = torch.randn(2, 5184, 8, 32, dtype=dtypes.bf16)
    v = torch.randn_like(k)
    ref = ref_attention(q, k, v, 32**-0.5)
    mha_module._hd32_kernel_usable.cache_clear()
    try:
        with mock.patch.object(
            mha_module, "fmha_fwd_hd32", side_effect=RuntimeError("build failed")
        ) as broken:
            outs = [aiter.flash_attn_func(q, k, v) for _ in range(2)]
        if broken.call_count != 1:
            print(f"dispatch FAIL [kernel failure]: tried {broken.call_count} times")
            fails += 1
        for i, out in enumerate(outs):
            err = checkAllclose(
                ref, out.float(), rtol=2e-2, atol=2e-2, tol_err_ratio=0.0,
                msg=f"dispatch [kernel failure, call {i + 1}] output",
            )  # fmt: skip
            fails += int(err > 0)
    finally:
        mha_module._hd32_kernel_usable.cache_clear()
    return fails


@benchmark()
def test_perf(batch, sq, sk, heads):
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(D)
    if (
        _HEAD_MAJOR
    ):  # same logical [B, S, H, D] tensors, strided views of [B, H, S, D] storage
        q = torch.randn(batch, heads, sq, D, dtype=dtypes.bf16).transpose(1, 2)
        k = torch.randn(batch, heads, sk, D, dtype=dtypes.bf16).transpose(1, 2)
        v = torch.randn(batch, heads, sk, D, dtype=dtypes.bf16).transpose(1, 2)
    else:
        q = torch.randn(batch, sq, heads, D, dtype=dtypes.bf16)
        k = torch.randn(batch, sk, heads, D, dtype=dtypes.bf16)
        v = torch.randn(batch, sk, heads, D, dtype=dtypes.bf16)
    flops = 4.0 * batch * heads * sq * sk * D
    cands = {
        "flash_attn_func": lambda: aiter.flash_attn_func(
            q, k, v, softmax_scale=scale, causal=False
        ),
        "ck_flash_attn_func": lambda: _ck_flash_attn_func(q, k, v, scale),
        "torch_sdpa": lambda: F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ).transpose(1, 2),
    }
    ref = ref_attention(q, k, v, scale)
    ret = {}
    for name, fn in cands.items():
        out, us = run_perftest(fn, num_iters=_ITERS, num_warmup=_WARMUP)
        o = out[0] if isinstance(out, (tuple, list)) else out
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} err"] = (o.float() - ref).abs().max().item()
    ret["vs ck"] = ret["ck_flash_attn_func us"] / ret["flash_attn_func us"]
    ret["vs sdpa"] = ret["torch_sdpa us"] / ret["flash_attn_func us"]
    return ret


def main():
    global _ITERS, _WARMUP, _HEAD_MAJOR
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--no-perf", action="store_true", help="correctness only")
    parser.add_argument("--no-correctness", action="store_true", help="perf table only")
    parser.add_argument(
        "--iters", type=int, default=_ITERS, help="timed calls per candidate"
    )
    parser.add_argument(
        "--warmup", type=int, default=_WARMUP, help="warm-up calls per candidate"
    )
    parser.add_argument(
        "--head-major",
        action="store_true",
        help="perf inputs are views of [B, H, S, D] storage",
    )
    parser.add_argument(
        "--shapes",
        type=str,
        default=None,
        help='perf shapes "batch,sq,sk;batch,sq,sk;..." (8 heads); default: the built-in list',
    )
    args = parser.parse_args()
    _ITERS, _WARMUP, _HEAD_MAJOR = args.iters, args.warmup, args.head_major
    perf_shapes = _PERF_SHAPES
    if args.shapes:
        perf_shapes = [(*map(int, t.split(",")), 8) for t in args.shapes.split(";")]
    if get_gfx_runtime() not in SUPPORTED_GFX:
        print(f"skip: fmha_fwd_hd32 needs {SUPPORTED_GFX}, got {get_gfx_runtime()}")
        return 0
    fails = 0 if args.no_correctness else check_correctness() + check_dispatch()
    if not args.no_perf:
        df = pd.DataFrame([test_perf(*s) for s in perf_shapes])
        print(df.to_markdown(index=False))
    if fails:
        print(f"FAILED: {fails} checks")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
