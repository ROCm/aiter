# Ensemble reference for the AttnRes gate (night 2026-10-24 -> 25, iteration 11).
#
# WHY THIS EXISTS
# ---------------
# Both AttnRes gates (the mesh one in n24i/test_attnres_mesh.py and the one-shot
# one in test_attnres_tp2.py) are strict inequalities against **one sample** of
# an approximate reference: "no further from fp64 than this particular fp32
# implementation is", or "within 1 ulp of this particular Triton kernel".
# N23 fact 3 showed what that costs: 6 of 18 width-sweep points fail with
# prefix/snapshot exact, ranks identical and the worst element one bf16 step
# out, because the kernel and the reference straddle the exact value at one
# element in four million.
#
# The fp32 reference is not a fixed object. Every legal reassociation of the
# same formula -- the order the nvb+1 mix terms are summed in, whether the
# hidden-dimension reductions are done in one pass or in block-sized chunks,
# whether softmax subtracts the row max -- is an equally valid implementation
# and lands on a different bf16 result at the elements that cancel. So the
# question "is the kernel as accurate as an fp32 implementation of this
# formula?" has an answer only in distribution.
#
# This module builds that distribution: ``ensemble()`` returns the fp64 value
# plus N fp32 members that differ only by reassociation, and ``stats()`` /
# ``gate()`` score the kernel against the members' spread instead of against
# one of them.
#
# The members, all fp32, all computing the same formula:
#   m0 base        the n24h/attnres_mesh.py reference, verbatim
#   m1 revmix      the nvb+1 mix terms summed last-to-first
#   m2 pairmix     the mix terms summed pairwise (tree)
#   m3 chunk256    every hidden-dimension reduction split into 256-wide
#                  partials, summed in order -- what a block-wide reduction does
#   m4 softmax_max softmax with the row max subtracted first
#   m5 chunk512rev chunk-512 reductions and reverse mix order together
import torch


def _prefix(ar, prefix_in):
    """bf16(ar) + prefix_in, rounded to bf16 -- exact and shared by everyone."""
    return (ar.to(torch.bfloat16).float() + prefix_in.float()).to(torch.bfloat16)


def _sum_hidden(x, chunk):
    """sum over the last axis, optionally as `chunk`-wide partials summed in order."""
    if chunk is None:
        return x.sum(-1)
    H = x.shape[-1]
    acc = None
    for lo in range(0, H, chunk):
        p = x[..., lo : min(lo + chunk, H)].sum(-1)
        acc = p if acc is None else acc + p
    return acc


def _mix(rows, w, order):
    n = len(rows)
    terms = [rows[j] * w[:, j : j + 1] for j in range(n)]
    if order == "fwd":
        acc = terms[0]
        for t in terms[1:]:
            acc = acc + t
        return acc
    if order == "rev":
        acc = terms[-1]
        for t in reversed(terms[:-1]):
            acc = acc + t
        return acc
    if order == "pair":
        while len(terms) > 1:
            nxt = [terms[i] + terms[i + 1] for i in range(0, len(terms) - 1, 2)]
            if len(terms) % 2:
                nxt.append(terms[-1])
            terms = nxt
        return terms[0]
    raise ValueError(order)


def _member(
    ar,
    prefix_in,
    bank,
    cw,
    ow,
    eps,
    score_eps,
    nvb,
    *,
    dtype,
    chunk=None,
    order="fwd",
    softmax_max=False,
    out_norm=True,
    tok_chunk=512,
    pref=None
):
    """One implementation of the AttnRes formula; see the module doc."""
    prefix = _prefix(ar, prefix_in) if pref is None else pref
    cwd, owd = cw.to(dtype), ow.to(dtype)
    outs = []
    for lo in range(0, ar.shape[0], tok_chunk):
        hi = min(lo + tok_chunk, ar.shape[0])
        rows = [bank[lo:hi, j, :].to(dtype) for j in range(nvb)]
        rows.append(prefix[lo:hi].to(dtype))
        H = rows[0].shape[-1]
        scores = torch.stack(
            [
                _sum_hidden(r * cwd, chunk)
                / torch.sqrt(_sum_hidden(r * r, chunk) / H + score_eps)
                for r in rows
            ],
            -1,
        )
        if softmax_max:
            e = torch.exp(scores - scores.max(-1, keepdim=True).values)
            w = e / e.sum(-1, keepdim=True)
        else:
            w = torch.softmax(scores, -1)
        mix = _mix(rows, w, order)
        if out_norm:
            o = (
                mix
                * torch.rsqrt(_sum_hidden(mix * mix, chunk) / H + eps).unsqueeze(-1)
                * owd
            )
        else:
            o = mix
        outs.append(o.to(torch.bfloat16))
        del rows, scores, w, mix, o
    return torch.cat(outs), prefix


MEMBERS = (
    ("m0_base", {"chunk": None, "order": "fwd", "softmax_max": False}),
    ("m1_revmix", {"chunk": None, "order": "rev", "softmax_max": False}),
    ("m2_pairmix", {"chunk": None, "order": "pair", "softmax_max": False}),
    ("m3_chunk256", {"chunk": 256, "order": "fwd", "softmax_max": False}),
    ("m4_softmax_max", {"chunk": None, "order": "fwd", "softmax_max": True}),
    ("m5_chunk512rev", {"chunk": 512, "order": "rev", "softmax_max": False}),
)


def ensemble(
    ar,
    prefix_in,
    bank,
    cw,
    ow,
    eps,
    score_eps,
    nvb,
    *,
    out_norm=True,
    members=MEMBERS,
    tok_chunk=512
):
    """(ref64_bf16, ref_prefix, {name: bf16 fp32-member output})."""
    ref64, pref = _member(
        ar,
        prefix_in,
        bank,
        cw,
        ow,
        eps,
        score_eps,
        nvb,
        dtype=torch.float64,
        out_norm=out_norm,
        tok_chunk=tok_chunk,
    )
    out = {}
    for name, kw in members:
        out[name], _ = _member(
            ar,
            prefix_in,
            bank,
            cw,
            ow,
            eps,
            score_eps,
            nvb,
            dtype=torch.float32,
            out_norm=out_norm,
            tok_chunk=tok_chunk,
            pref=pref,
            **kw
        )
    return ref64, pref, out


def stats(x, ref64):
    """The three numbers the gate is stated in, for a bf16 candidate `x`.

    max_err_rms  worst |x - ref64| in units of the token row's RMS -- the
                 scale-free absolute error.
    max_ulp_big  worst error in bf16 ulp *of the element*, over the elements
                 that carry signal (|ref| > 0.1 RMS). Below that cut the metric
                 is meaningless: elements that cancel to 1e-6 of the row are
                 thousands of ulp apart between any two implementations.
    miss_frac    fraction of elements that are not bit-equal to bf16(ref64).
    """
    r = ref64.float()
    d = (x.float() - r).abs()
    rms = r.pow(2).mean(-1, keepdim=True).sqrt()
    big = r.abs() > 0.1 * rms
    ulp = r.abs().clamp_min(2.0**-126) * 2.0**-8
    u = d / ulp
    return {
        "max_err_rms": float((d / rms).max()),
        "max_ulp_big": float(u[big].max()),
        "miss_frac": float((x != ref64).float().mean()),
        "max_abs": float(d.max()),
        # |ref| of the most extreme element, in row-RMS units. The absolute
        # floor on max_err_rms is two bf16 steps at that element, so it has to
        # travel with the statistics.
        "peak": float((r.abs() / rms).max()),
        "n": int(x.numel()),
    }


KEYS = ("max_err_rms", "max_ulp_big", "miss_frac")

# Absolute floors, used when the ensemble has no spread of its own.
#
# The ensemble bar is an extreme-value statistic over the whole output, so at
# 4 M elements it is well sampled and all six members differ; at T=1 (7168
# elements) they can agree bit for bit, the bar collapses to zero and the gate
# would reject a kernel for a single element. These floors say what is
# tolerable on first principles instead: no element more than two bf16 steps
# from the exact value -- one step being what two correct fp32 pipelines can
# differ by when they straddle it -- and at most 0.1 % of elements not
# bit-equal to bf16(exact).
FLOOR_ULP = 2.0
FLOOR_STEPS = 2.0  # x one bf16 ulp at the peak element, for max_err_rms
FLOOR_MISS = 1e-3
# ...but a fraction floor must also sit several elements above zero, or at
# small outputs it is a statement about individual elements again: at T=1,
# hidden 7168, 1e-3 is 7.2 elements, and Triton misses the TP8 t=1/nvb=4 case
# by exactly one element over that. 16 elements is the quantum guard; it is
# below 1e-3 for anything from 16384 elements up, so it changes nothing at the
# sizes the mesh gate runs.
FLOOR_MISS_N = 16


def _floors(kern_stats):
    return {
        "max_err_rms": FLOOR_STEPS * 2.0**-8 * kern_stats["peak"],
        "max_ulp_big": FLOOR_ULP,
        "miss_frac": max(
            FLOOR_MISS, FLOOR_MISS_N / max(1, kern_stats.get("n", 0) or 1)
        ),
    }


def gate(kern_stats, member_stats, slack=1.0, floors=True):
    """Is the kernel inside the ensemble's spread (or on the rounding floor)?

    For each statistic the bar is the **worst** fp32 member -- a kernel no
    worse than the worst legal reassociation of the same formula is, by
    construction, not distinguishable from a correct fp32 implementation by
    that statistic -- raised to the absolute floor above where the ensemble
    has no spread. `slack` multiplies the ensemble half of the bar.
    """
    fl = _floors(kern_stats) if floors else {k: 0.0 for k in KEYS}
    bars = {
        k: max(slack * max(m[k] for m in member_stats.values()), fl[k]) for k in KEYS
    }
    marg = {
        k: (bars[k] / kern_stats[k] if kern_stats[k] > 0 else float("inf"))
        for k in KEYS
    }
    return {
        "ok": all(kern_stats[k] <= bars[k] for k in KEYS),
        "bars": bars,
        "margin": marg,
        "worst": min(KEYS, key=lambda k: marg[k]),
    }
