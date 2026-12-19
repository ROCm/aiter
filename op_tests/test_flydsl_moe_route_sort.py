# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MoE decode routing + expert sort (E 256, H 8192, top 8, sigmoid + bias) against a torch reference.

The sort and the MXFP8 rows must match the reference bit for bit. The top-8 ids and weights are checked against a
reference that follows the kernel's summation order (K slices of ``CONFIG``, each fp32 partial with its lowest
mantissa bit cleared, summed in slice order in fp32): ids wherever the 8th and 9th choice of a row are further apart
than the bound on the remaining logit error, weights within the bound that error and the fp32 sigmoid /
normalization roundings give (see ``weight_bound``). Where the amd_kernels router this op was ported from is
installed, every output must also equal its routing launch bit for bit. A second call on the same inputs and a graph
replay must give the same bits. In the "ties" inputs, pairs of experts with equal gate rows and biases must follow the
lower-id rule exactly, and all-zero rows must pick exactly the reference's experts and weights.

Before the sweep (and on any GPU), every rejected input and the device check (gfx950 only, any CU count, with the
arch and CU count stubbed) are checked without a launch. On gfx950 the op then runs on a stream whose CU mask leaves
about 15 CUs, fewer than the workgroups any row tier launches: it must finish and give the bits of the full device
(a waiter past ``SPIN_CAP`` polls computes what it waits for itself). The kernel compiled with ``spin_cap=0`` runs
that path on every call: every tier must give the default kernel's bits, directly and under graph replay.
"""

import argparse
import ctypes
import itertools

import pandas as pd
import torch

import aiter
from aiter import test_common

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
E, H, TOPK, NE = 256, 8192, 8, 32
LOG2E = 1.44269504088896340736
U = 2.0**-24  # fp32 unit roundoff
# the 9-row steps of a TP8 + EP8 decode with 3 draft tokens up to 288 rows, plus tier edges
DEFAULT_ROWS = [1, 9, 16, 17, 27, 63, 72, 144, 216, 256, 257, 270, 288]


def _gfx():
    """The current device's arch (gfx950, ...)."""
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).gcnArchName.split(":")[0]


def logits_torch(x, w):
    """(logits fp32, bound on |kernel logit - these|) [M, 256] in the kernel's order for M rows.

    The kernel splits K into ``KS`` contiguous slices (``config``), accumulates each slice in fp32 with bf16 MFMAs
    (2 * NBK steps of 32 exact bf16 products), stores the partial with its lowest mantissa bit replaced by the call's
    parity (read back with the bit cleared) and sums the KS partials in slice order in fp32. Here each slice is
    summed exactly (fp64; 8192 bf16 products fit), rounded to fp32, its lowest bit cleared, and the slices are summed
    in the same order in fp32. What is left is the rounding inside the slice: assuming at most one fp32 rounding per
    MFMA step (u * the step's magnitude), plus one ulp for the cleared bit and one rounding per slice add on both
    sides, |error| <= u * (2 * NBK + 2 + 2 * KS) * sum_k |x_k w_k| (the standard recursive-summation bound,
    worst case; the observed error is a few ulp of the logit)."""
    from aiter.ops.flydsl.kernels.moe_route_sort_decode import config

    ks, _, _, nbk = config((x.shape[0] + 15) // 16)
    xs = x.double().view(x.shape[0], ks, H // ks)
    ws = w.double().view(E, ks, H // ks)
    parts = torch.einsum("msk,esk->sme", xs, ws).float()
    parts = (parts.view(torch.int32) & -2).view(torch.float32)
    logits = parts[0].clone()
    for s in range(1, ks):
        logits = logits + parts[s]
    mag = x.double().abs() @ w.double().abs().t()
    return logits, U * (2 * nbk + 2 + 2 * ks) * mag


def weight_bound(sig, ids, dlogit):
    """Relative bound on |kernel weight - reference weight| per [row, slot]: w_k = s_k * (scale / sum_j s_j).

    d s / s = (1 - s) d logit, plus the fp32 sigmoid's own roundings (scale by log2 e, exp2, add, reciprocal: 4 u
    each side). The 8-term sum moves by at most the largest relative change of its terms plus 7 u of its adds; the
    division and the final product add 2 u. Every term is a worst case, so the bound holds for any order inside an
    MFMA step that rounds at most once; it is loose (1e-4 to 1e-3 at these inputs) next to the bitwise check against the stock router.
    """
    ds = (1.0 - sig.gather(1, ids).double()) * dlogit.gather(1, ids) + 8 * U
    return ds + ds.max(-1, keepdim=True)[0] + 9 * U


def run_torch(x, w, bias, routed_scaling_factor, expert_offset, block_m):
    """(topk_weights, topk_ids, margin, codes, scales, weight bound, choice bound) from the kernel-order logits;
    the sort is checked on the op's own top-8."""
    logits, dlogit = logits_torch(x, w)
    sig = 1.0 / (1.0 + torch.exp2((logits.double() * -LOG2E).float()))
    choice = sig + bias
    bits = choice.view(torch.int32).long()
    key = (
        bits ^ ((bits >> 31) & 0x7FFFFFFF)
    ) + 2**31  # order-preserving: equal choices by lower id
    ids = torch.topk(key * E + (E - 1 - torch.arange(E)), TOPK, dim=-1)[1]
    picked = sig.gather(1, ids)
    total = picked[:, 0].clone()
    for k in range(1, TOPK):
        total = total + picked[:, k]
    weights = (
        picked
        * (torch.tensor(routed_scaling_factor, dtype=torch.float32) / total)[:, None]
    )
    v = torch.topk(choice, TOPK + 1, dim=-1)[0]
    codes, scales = quantize_mxfp8(x)
    # a choice s + bias moves by at most s (1 - s) d logit plus the sigmoid's and the add's roundings
    dchoice = sig.double() * (1.0 - sig.double()) * dlogit + 8 * U * (
        sig.double() + choice.double().abs()
    )
    return (
        weights,
        ids.int(),
        v[:, TOPK - 1] - v[:, TOPK],
        codes,
        scales,
        weight_bound(sig, ids, dlogit),
        dchoice.max(-1)[0],
    )


def quantize_mxfp8(x):
    """bf16 [M, K] -> e4m3 codes (uint8) and e8m0 per 32 columns (exponent of ceil_pow2(amax / 448), at least 1)."""
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    u = (blocks.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    e = (u >> 23) & 255
    e = torch.where(((u & 0x7FFFFF) != 0) & (e < 255), e + 1, e).clamp_min(1)
    codes = (
        (blocks * torch.exp2(127.0 - e.float()).unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .reshape(m, k)
    )
    return codes.to(torch.float8_e4m3fn).view(torch.uint8), e.to(torch.uint8)


def sort_torch(topk_ids, topk_weights, block_m, expert_offset):
    """(sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids): the routes of local expert
    id - expert_offset in [0, 32) in route order, each expert padded to whole blocks (token n, weight 0).
    """
    n = topk_ids.shape[0]
    flat = topk_ids.reshape(-1).long() - expert_offset
    key = torch.where((flat >= 0) & (flat < NE), flat, torch.full_like(flat, NE))
    order = torch.argsort(key, stable=True)
    sorted_key = key[order]
    counts = torch.zeros(NE + 1, dtype=torch.long).scatter_add_(
        0, key, torch.ones_like(key)
    )
    padded = (counts[:NE] + block_m - 1) // block_m * block_m
    nb = (n * TOPK) // block_m + min(NE, n * TOPK)
    rows = nb * block_m
    local = sorted_key < NE
    expert = sorted_key.clamp(max=NE - 1)
    rank = torch.arange(flat.numel()) - (torch.cumsum(counts, 0) - counts)[sorted_key]
    row = torch.where(
        local,
        (torch.cumsum(padded, 0) - padded)[expert] + rank,
        torch.full_like(rank, rows),
    )
    ids = torch.full((rows + 1,), n, dtype=torch.int32)
    wts = torch.zeros(rows + 1, dtype=torch.float32)
    ids.scatter_(0, row, ((order // TOPK) | ((order % TOPK) << 24)).int())
    wts.scatter_(0, row, topk_weights.reshape(-1).float()[order])
    blocks = torch.cumsum(padded // block_m, 0)
    eids = (
        torch.searchsorted(blocks, torch.arange(nb), right=True).clamp(max=NE - 1).int()
    )
    return ids[:rows], wts[:rows], eids, padded.sum().view(1).int()


def ties_exact(x, topk_ids, topk_weights, ref_ids, ref_w):
    """The "ties" inputs give experts 2j and 2j + 1 equal gate rows and biases, so equal choices: 2j + 1 may be picked
    only with 2j, in a later slot (lower id first). All-zero rows have every logit exactly 0 in the kernel and the
    reference, so the choice is the bias and the id rule alone: their ids and weights (sigmoid 0.5, sum 4) are exact.
    """
    zero = (x == 0).all(-1)
    if not (
        torch.equal(topk_ids[zero], ref_ids[zero])
        and torch.equal(topk_weights[zero], ref_w[zero])
    ):
        return False
    ids = topk_ids.long()
    slot_even = torch.full_like(
        ids, TOPK
    )  # slot of each route's even partner (TOPK: not picked)
    for k in range(TOPK):
        slot_even[ids[:, k : k + 1] == ids - 1] = k
    odd = ids % 2 == 1
    return bool((~odd | (slot_even < torch.arange(TOPK, device=ids.device))).all())


def aiter_ops(x, w, bias, scale, expert_offset, block_m):
    """The same work from aiter's existing ops, four launches, for the timing column "aiter ops us": the gate GEMM
    (``gemm_a16w16``, fp32 logits where the backend gives them), ``biased_grouped_topk`` (one group, renormalized,
    scaled), ``moe_sorting`` of the rank's 32 experts (``expert_mask``) and the MXFP8 quant (e8m0 scales). Returns
    the call, or None with the reason logged where one of them is not available."""
    from aiter.fused_moe import moe_sorting
    from aiter.ops.quant import QuantType, get_hip_quant
    from aiter.tuned_gemm import gemm_a16w16

    m = x.shape[0]
    mask = torch.zeros(E, dtype=torch.int32)
    mask[expert_offset : expert_offset + NE] = 1
    tw = torch.empty(m, TOPK, dtype=torch.float32)
    ti = torch.empty(m, TOPK, dtype=torch.int32)
    quant = get_hip_quant(QuantType.per_1x32)
    for otype in (torch.float32, None):

        def run(otype=otype):
            logits = gemm_a16w16(x, w, otype=otype)
            aiter.biased_grouped_topk(logits, bias, tw, ti, 1, 1, True, scale)
            moe_sorting(
                ti,
                tw,
                E,
                H,
                torch.bfloat16,
                block_m,
                expert_mask=mask,
                accumulate=False,
            )
            return quant(
                x, quant_dtype=torch.float8_e4m3fn, scale_type=torch.float8_e8m0fnu
            )

        try:
            run()
            return run
        # a timing column only; no check depends on it
        except (RuntimeError, TypeError, ValueError, NotImplementedError) as e:
            reason = f"{type(e).__name__}: {e}"
    aiter.logger.warning("aiter ops comparison not run: %s", reason)
    return None


def _outputs(r):
    """The outputs the op defines: the top-8, the sort's first ``num_valid_ids`` rows and their blocks (rows past
    them are not written; the experts read only these), the MXFP8 rows."""
    nv = int(r.num_valid_ids.item())
    return [r.topk_weights, r.topk_ids, r.sorted_ids[:nv], r.sorted_weights[:nv],
            r.sorted_expert_ids[: nv // r.block_m], r.num_valid_ids, r.codes, r.scales]  # fmt: skip


def _bits_equal(a, b):
    return all(
        torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a, b)
    )


def stock_outputs(x, w, bias, scale, expert_offset):
    """The same outputs from the amd_kernels routing launch this op was ported from (same gate layout, same
    summation order: they must agree bit for bit), or None where amd_kernels is not installed.
    """
    try:
        from amd_kernels.moe import prepare_expert_routing
    except ImportError:
        return None
    h = prepare_expert_routing(w, bias, TOPK, scale, expert_offset=expert_offset)
    if isinstance(h, str):  # the reason no package serves this shape
        return None
    r = h(x)
    nv = int(r.num_valid.item())
    bm = getattr(r, "block_m", None)
    return bm, [r.topk_weights, r.topk_ids, r.ids[:nv], r.weights[:nv],
                r.block_experts[: nv // (bm or 1)], r.num_valid, r.codes, r.scales]  # fmt: skip


@test_common.benchmark()
def test_moe_route_sort(m, expert_offset, mode):
    from aiter.ops.flydsl.moe_route_sort import (
        make_outputs,
        moe_route_sort_decode,
        shuffle_gate,
        warm_up,
    )

    g = torch.Generator(device="cuda").manual_seed(m * 1000 + expert_offset)
    w = (torch.randn(E, H, generator=g) * 0.02).bfloat16()
    bias = torch.randn(E, generator=g) * 0.05
    x = torch.randn(m, H, generator=g).bfloat16()
    if mode == "ties":
        # duplicated gate rows: equal choices, the lower id must win; zero rows: every logit 0
        w[1::2] = w[0::2]
        bias[1::2] = bias[0::2]
        x[: max(1, m // 4)] = 0
    elif mode == "local":
        # route every token to this rank's experts (the sort's fullest case)
        bias[:] = -4.0
        bias[expert_offset : expert_offset + NE] = 4.0
    gate = shuffle_gate(w)
    scale = 2.8284271247461903

    out = make_outputs(m, x.device)
    warm_up(gate, bias, rows=[m])
    _, us = test_common.run_perftest(
        moe_route_sort_decode,
        x,
        gate,
        bias,
        scale,
        expert_offset=expert_offset,
        out=out,
    )
    composed = aiter_ops(x, w, bias, scale, expert_offset, out.block_m)
    aiter_us = test_common.run_perftest(composed)[1] if composed else None
    first = [t.clone() for t in _outputs(out)]
    moe_route_sort_decode(x, gate, bias, scale, expert_offset=expert_offset, out=out)
    repeat_ok = _bits_equal(first, _outputs(out))

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        moe_route_sort_decode(
            x, gate, bias, scale, expert_offset=expert_offset, out=out
        )
    for t in (out.topk_weights, out.topk_ids, out.sorted_ids, out.sorted_weights):
        t.fill_(-1)
    for t in (out.sorted_expert_ids, out.codes, out.scales):
        t.zero_()
    graph.replay()
    torch.cuda.synchronize()
    graph_ok = _bits_equal(first, _outputs(out))

    ref_w, ref_ids, margin, ref_codes, ref_scales, w_bound, dchoice = run_torch(
        x, w, bias, scale, expert_offset, out.block_m
    )
    # ids may differ only where the reference's 8th / 9th gap is within the error both choices can carry
    safe = margin.double() > 2 * dchoice
    tie_ok = mode != "ties" or ties_exact(
        x, out.topk_ids, out.topk_weights, ref_ids, ref_w
    )
    ids_err = (
        (out.topk_ids != ref_ids)[safe].any(-1).float().mean().item()
        if safe.any()
        else 0.0
    )
    rel = (out.topk_weights.double() - ref_w.double()).abs() / ref_w.double().abs()
    w_ratio = (rel / w_bound)[safe]
    w_err = (w_ratio > 1).float().mean().item() if safe.any() else 0.0
    w_worst = w_ratio.max().item() if safe.any() else 0.0
    stock = stock_outputs(x, w, bias, scale, expert_offset)
    stock_ok = None
    if stock is not None:
        bm, ref = stock
        stock_ok = (bm is None or bm == out.block_m) and _bits_equal(ref, _outputs(out))
    ids, wts, eids, nv = sort_torch(
        out.topk_ids, out.topk_weights, out.block_m, expert_offset
    )
    v = int(nv.item())
    sort_ok = _bits_equal(
        [ids[:v], wts[:v], eids[: v // out.block_m], nv], _outputs(out)[2:6]
    )
    quant_ok = _bits_equal([ref_codes, ref_scales], [out.codes, out.scales])
    nbytes = E * H * 2 + m * H * 3 + m * TOPK * 8 + out.sorted_ids.numel() * 8
    flops = 2 * m * H * E

    assert (
        repeat_ok and graph_ok
    ), f"m={m}: a second call or a graph replay changed the outputs"
    assert (
        ids_err == 0
    ), f"m={m}: {ids_err:.2%} of rows with a clear top 8 pick other experts"
    assert w_err == 0, (
        f"m={m}: {w_err:.2%} of the weights outside the summation-order bound "
        f"(worst {w_worst:.3g} x the bound)"
    )
    assert tie_ok, f"m={m}: equal choices did not follow the lower-id rule exactly"
    assert stock_ok is not False, f"m={m}: differs from the amd_kernels router's bits"
    assert sort_ok, f"m={m}: the sort differs from the reference sort of its own top 8"
    assert quant_ok, f"m={m}: the MXFP8 rows differ from the reference"
    return {
        "gfx": _gfx(),
        "block_m": out.block_m,
        "flydsl us": us,
        "aiter ops us": aiter_us if aiter_us else "n/a",
        "flydsl TFLOPS": flops / us / 1e6,
        "flydsl TB/s": nbytes / us / 1e6,
        "flydsl err": max(ids_err, w_err),
        "weight err / bound": w_worst,
        "bitwise vs amd_kernels": "n/a" if stock_ok is None else stock_ok,
        "sort bitwise": sort_ok,
        "mxfp8 bitwise": quant_ok,
        "graph replay bitwise": graph_ok,
        "ties exact": tie_ok if mode == "ties" else "n/a",
    }


def check_rejects_bad_inputs(device="cuda"):
    """Every bad input and ``out`` buffer is refused with a ValueError before anything is launched."""
    from aiter.ops.flydsl.moe_route_sort import make_outputs, moe_route_sort_decode

    bf16, f32 = torch.bfloat16, torch.float32
    x = torch.zeros(9, H, dtype=bf16, device=device)
    gate = torch.zeros(E, H, dtype=bf16, device=device)
    bias = torch.zeros(E, dtype=f32, device=device)

    def out_with(**bad):
        o = make_outputs(9, device)
        for name, t in bad.items():
            setattr(o, name, t)
        return o

    cases = {
        "x fp16": ((x.half(), gate, bias), {}),
        "x 1-d": ((x[0], gate, bias), {}),
        "x hidden 4096": ((x[:, :4096].contiguous(), gate, bias), {}),
        "x not contiguous": (
            (torch.zeros(H, 9, dtype=bf16, device=device).t(), gate, bias),
            {},
        ),
        "n = 0": ((x[:0], gate, bias), {}),
        "n = 289": ((torch.zeros(289, H, dtype=bf16, device=device), gate, bias), {}),
        "gate [128, 8192]": ((x, gate[:128], bias), {}),
        "gate fp32": ((x, gate.float(), bias), {}),
        "bias bf16": ((x, gate, bias.to(bf16)), {}),
        "bias [128]": ((x, gate, bias[:128]), {}),
        "expert_offset -1": ((x, gate, bias), {"expert_offset": -1}),
        "expert_offset 225": ((x, gate, bias), {"expert_offset": 225}),
        "x on the CPU": ((x.cpu(), gate.cpu(), bias.cpu()), {}),
        "out for 10 rows": ((x, gate, bias), {"out": make_outputs(10, device)}),
        "out.block_m 8": ((x, gate, bias), {"out": out_with(block_m=8)}),
        "out.topk_weights bf16": (
            (x, gate, bias),
            {
                "out": out_with(
                    topk_weights=torch.zeros(9, TOPK, dtype=bf16, device=device)
                )
            },
        ),
        "out.sorted_weights short": (
            (x, gate, bias),
            {"out": out_with(sorted_weights=torch.zeros(16, dtype=f32, device=device))},
        ),
        "out.sorted_expert_ids int64": (
            (x, gate, bias),
            {
                "out": out_with(
                    sorted_expert_ids=make_outputs(9, device).sorted_expert_ids.long()
                )
            },
        ),
        "out.num_valid_ids [2]": (
            (x, gate, bias),
            {
                "out": out_with(
                    num_valid_ids=torch.zeros(2, dtype=torch.int32, device=device)
                )
            },
        ),
        "out.codes not contiguous": (
            (x, gate, bias),
            {
                "out": out_with(
                    codes=torch.zeros(H, 9, dtype=torch.uint8, device=device).t()
                )
            },
        ),
        "out.scales on the CPU": (
            (x, gate, bias),
            {
                # device= explicitly: this file sets the default device to cuda
                "out": out_with(
                    scales=torch.zeros(9, H // 32, dtype=torch.uint8, device="cpu")
                )
            },
        ),
    }
    if torch.device(device).type == "cuda":
        cases["gate on the CPU"] = ((x, gate.cpu(), bias), {})
    for name, (args, kw) in cases.items():
        try:
            moe_route_sort_decode(*args, 2.5, **kw)
        except ValueError:
            continue
        raise AssertionError(f"moe_route_sort_decode accepted {name}")
    return len(cases)


def check_device_gate(device="cuda"):
    """The device check: gfx950 only, at any CU count (no workgroup needs another to be resident with it). With the
    arch and CU count stubbed, a refused call raises RuntimeError and launches nothing.
    """
    from aiter.ops.flydsl import moe_route_sort as op

    real = op._device_limits
    cases = [
        ("gfx950", 256, 288, True),
        ("gfx950", 64, 17, True),
        ("gfx950", 32, 288, True),
        ("gfx950", 1, 1, True),
        ("gfx942", 304, 1, False),
        ("gfx1250", 256, 288, False),
    ]
    on_gpu = torch.device(device).type == "cuda"
    try:
        for arch, cus, n, ok in cases:
            op._device_limits = lambda index, a=arch, c=cus: (a, c)
            got = op.moe_route_sort_supported(n, torch.device("cuda", 0))
            assert got == ok, f"{arch} {cus} CUs, {n} rows: supported {got}"
            if ok or not on_gpu:
                continue
            x = torch.zeros(n, H, dtype=torch.bfloat16, device=device)
            gate = torch.zeros(E, H, dtype=torch.bfloat16, device=device)
            bias = torch.zeros(E, dtype=torch.float32, device=device)
            out = op.make_outputs(n, device)
            out.topk_ids.fill_(-7)
            try:
                op.moe_route_sort_decode(x, gate, bias, 2.5, out=out)
            except RuntimeError:
                torch.cuda.synchronize()
                assert (out.topk_ids == -7).all(), "a refused call launched"
                continue
            raise AssertionError(f"{arch} {cus} CUs, {n} rows: launched")
    finally:
        op._device_limits = real
    if on_gpu and _gfx() not in SUPPORTED_GFX:
        x = torch.zeros(1, H, dtype=torch.bfloat16, device=device)
        w = torch.zeros(E, H, dtype=torch.bfloat16, device=device)
        try:
            op.moe_route_sort_decode(x, w, torch.zeros(E, device=device), 2.5)
        except RuntimeError:
            return len(cases) + 1
        raise AssertionError(f"launched on {_gfx()}")
    return len(cases)


def _hip_runtime():
    """The HIP runtime library torch has loaded (by path; the file may carry only a versioned soname)."""
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.split()[-1]
                if "libamdhip64.so" in path.rsplit("/", 1)[-1]:
                    return ctypes.CDLL(path)
    except OSError:
        pass
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise OSError("libamdhip64 not found")


def _cu_masked_stream():
    """A stream of the current device whose CU mask keeps the 8 lowest CUs and every 32nd (at least one CU of every
    XCD under either bit order), or (None, why) where HIP does not give one."""
    cus = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count
    words = (cus + 31) // 32
    bits = sorted(set(range(8)) | set(range(0, cus, 32)))
    mask = (ctypes.c_uint32 * words)()
    for b in bits:
        mask[b // 32] |= 1 << (b % 32)
    try:
        hip = _hip_runtime()
        stream = ctypes.c_void_p()
        err = hip.hipExtStreamCreateWithCUMask(
            ctypes.byref(stream), ctypes.c_uint32(words), mask
        )
    except (OSError, AttributeError) as e:
        return None, f"{type(e).__name__}: {e}"
    if err:
        return None, f"hipExtStreamCreateWithCUMask returned {err}"
    return torch.cuda.ExternalStream(stream.value), len(bits)


def check_few_cus(rows=(1, 16, 17, 144, 216, 257, 288), calls=3):
    """On a stream with about 15 CUs (fewer than any tier's workgroups, so they cannot all be resident), every call
    finishes and gives the bits of the same call on the full device."""
    from aiter.ops.flydsl.moe_route_sort import (
        make_outputs,
        moe_route_sort_decode,
        shuffle_gate,
        warm_up,
    )

    stream, kept = _cu_masked_stream()
    if stream is None:
        aiter.logger.warning("few-CU check not run: %s", kept)
        return 0
    g = torch.Generator(device="cuda").manual_seed(11)
    w = (torch.randn(E, H, generator=g) * 0.02).bfloat16()
    bias = torch.randn(E, generator=g) * 0.05
    gate = shuffle_gate(w)
    warm_up(gate, bias, rows=rows)
    for m in rows:
        x = torch.randn(m, H, generator=g).bfloat16()
        full = make_outputs(m, x.device)
        moe_route_sort_decode(x, gate, bias, 2.5, expert_offset=32, out=full)
        ref = [t.clone() for t in _outputs(full)]
        out = make_outputs(m, x.device)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            for _ in range(calls):
                out.topk_ids.fill_(-1)
                moe_route_sort_decode(x, gate, bias, 2.5, expert_offset=32, out=out)
            stream.synchronize()
            ok = _bits_equal(ref, _outputs(out))
        assert ok, f"m={m}: on {kept} CUs the outputs differ from the full device's"
    aiter.logger.info(
        "moe_route_sort_decode: %d row counts x %d calls on a %d-CU stream, bitwise",
        len(rows),
        calls,
        kept,
    )
    return len(rows)


def check_fallback(rows=(1, 9, 16, 17, 33, 144, 216, 257, 288), calls=4):
    """With ``spin_cap=0`` every top-8 wave computes the partials it finds missing at its first poll, and the sort
    workgroup the top 8 of the tokens whose routes it finds missing: the outputs must be the default kernel's bits.
    """
    import aiter.ops.flydsl.moe_route_sort as op
    from aiter.ops.flydsl.kernels import moe_route_sort_decode as K

    g = torch.Generator(device="cuda").manual_seed(13)
    w = (torch.randn(E, H, generator=g) * 0.02).bfloat16()
    bias = torch.randn(E, generator=g) * 0.05
    gate = op.shuffle_gate(w)
    op.warm_up(gate, bias, rows=rows)
    default = op.compile_route_sort_decode
    for m in rows:
        x = torch.randn(m, H, generator=g).bfloat16()
        ref = [
            t.clone() for t in _outputs(op.moe_route_sort_decode(x, gate, bias, 2.5))
        ]
        op.compile_route_sort_decode = lambda mt, bm: K.compile_route_sort_decode(
            mt, bm, spin_cap=0
        )
        try:
            out = op.make_outputs(m, x.device)
            for _ in range(calls):
                out.topk_ids.fill_(-1)
                out.sorted_ids.fill_(-1)
                op.moe_route_sort_decode(x, gate, bias, 2.5, out=out)
                assert _bits_equal(
                    ref, _outputs(out)
                ), f"m={m}: spin_cap=0 differs from the default kernel"
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                op.moe_route_sort_decode(x, gate, bias, 2.5, out=out)
            for _ in range(calls):
                out.topk_ids.fill_(-1)
                out.sorted_ids.fill_(-1)
                graph.replay()
                assert _bits_equal(
                    ref, _outputs(out)
                ), f"m={m}: spin_cap=0 graph replay differs from the default kernel"
        finally:
            op.compile_route_sort_decode = default
    torch.cuda.synchronize()
    aiter.logger.info(
        "moe_route_sort_decode: spin_cap=0 (forward-progress path) bitwise at %d row counts",
        len(rows),
    )
    return len(rows)


def main():
    n_bad = check_rejects_bad_inputs()
    n_dev = check_device_gate()
    aiter.logger.info(
        "moe_route_sort_decode: %d bad inputs rejected, %d device-check cases pass",
        n_bad,
        n_dev,
    )
    if _gfx() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "moe_route_sort_decode unsupported on %s; skipping", _gfx()
        )
        return
    check_few_cus()
    check_fallback()
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL MoE decode routing + expert sort",
    )
    parser.add_argument(
        "-m", "--rows", type=int, nargs="*", default=DEFAULT_ROWS, help="rows (1..288)"
    )
    parser.add_argument(
        "--expert_offset",
        type=int,
        nargs="*",
        default=[0, 32, 100, 224],
        help="first expert of the rank",
    )
    parser.add_argument(
        "--mode",
        type=str,
        nargs="*",
        default=["random", "ties", "local"],
        help="input shape",
    )
    args = parser.parse_args()
    df = [
        test_moe_route_sort(m, off, mode)
        for mode, off, m in itertools.product(args.mode, args.expert_offset, args.rows)
    ]
    df = pd.DataFrame(df)
    aiter.logger.info(
        "moe_route_sort_decode summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
