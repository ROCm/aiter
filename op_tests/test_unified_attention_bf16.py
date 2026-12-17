# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Public unified-attention routing: FlyDSL BF16 MiMo route and its fallbacks."""

import os
from pathlib import Path

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

pytest.importorskip("flydsl")

import aiter.ops.flydsl.kernels.pa_decode_pingpong as pingpong
import aiter.ops.triton.attention.unified_attention as triton_ua
from aiter.ops.flydsl import unified_attention_bf16 as flydsl_ua
from aiter.ops.flydsl import unified_attention_varlen
from aiter.ops.flydsl.kernels.pa_decode_pingpong import compile_pa_decode_pingpong
from aiter.ops.flydsl.kernels.pa_decode_plan import (
    build_query_block_map,
    compile_query_block_map,
)
from aiter.ops.unified_attention import release_flydsl_resources, unified_attention

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="the FlyDSL unified-attention route requires gfx950",
)

QLEN, HQ, HKV, D, DV = 8, 16, 1, 192, 128
SKEWED = (54000, 8, 9, 63, 64, 65, 127, 128, 129, 255, 257, 2049, 4097, 8191, 16383)
WINDOW = (127, 0)


def _inputs(lengths, page, *, qlen=QLEN, hkv=HKV, shared_page=False, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    batch = len(lengths)
    pages_per_seq = max(1, -(-max(lengths) // page))
    num_pages = batch * pages_per_seq + 1
    k = torch.randn(num_pages, page, hkv, D, device=dev).bfloat16()
    v = torch.randn(num_pages, page, hkv, DV, device=dev).bfloat16()
    # Permuted physical pages; page 0 is never referenced by a live token.
    table = (1 + torch.randperm(num_pages - 1, device=dev, dtype=torch.int32)).reshape(
        batch, pages_per_seq
    )
    if shared_page and batch > 1:
        # Two sequences read the same physical first page (prefix sharing).
        table[1, 0] = table[0, 0]
    q = torch.randn(batch * qlen, HQ * hkv, D, device=dev).bfloat16()
    seqused_k = torch.tensor(lengths, dtype=torch.int32, device=dev)
    cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=dev) * qlen
    out = torch.full(
        (batch * qlen, q.shape[1], DV), float("nan"), device=dev, dtype=torch.bfloat16
    )
    return q, k, v, out, cu_seqlens_q, seqused_k, table


def _call(
    q,
    k,
    v,
    out,
    cu,
    seqused_k,
    table,
    *,
    qlen=QLEN,
    max_k=None,
    backend=None,
    **kw,
):
    options = {
        "softmax_scale": D**-0.5,
        "causal": True,
        "window_size": (-1, -1),
        "softmax_scale": D**-0.5,
        "softcap": 0,
        "q_descale": None,
        "k_descale": None,
        "v_descale": None,
    }
    options.update(kw)
    return unified_attention(
        q,
        k,
        v,
        out,
        cu,
        qlen,
        seqused_k,
        int(seqused_k.max().item()) if max_k is None else max_k,
        options.pop("softmax_scale"),
        options.pop("causal"),
        options.pop("window_size"),
        table,
        options.pop("softcap"),
        options.pop("q_descale"),
        options.pop("k_descale"),
        options.pop("v_descale"),
        backend=backend,
        **options,
    )


def _fake_inputs():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        q = torch.empty((QLEN, HQ, D), device="cuda", dtype=torch.bfloat16)
        k = torch.empty((6, 64, HKV, D), device="cuda", dtype=torch.bfloat16)
        v = torch.empty((6, 64, HKV, DV), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((QLEN, HQ, DV), device="cuda", dtype=torch.bfloat16)
        cu = torch.empty((2,), device="cuda", dtype=torch.int32)
        used = torch.empty((1,), device="cuda", dtype=torch.int32)
        table = torch.empty((1, 5), device="cuda", dtype=torch.int32)
    return q, k, v, out, cu, used, table


def _ragged_inputs(query_lengths, lengths, page, *, hkv=HKV, seed=0):
    """Sequences of varying query lengths; table and caches as in ``_inputs``."""
    q, k, v, _, _, seqused_k, table = _inputs(lengths, page, qlen=1, hkv=hkv, seed=seed)
    cu = torch.tensor(query_lengths, dtype=torch.int32).cumsum(0)
    cu_seqlens_q = torch.cat((torch.zeros(1, dtype=torch.int32), cu.int())).cuda()
    tokens = int(cu[-1])
    q = torch.randn(tokens, HQ * hkv, D, device="cuda").bfloat16()
    out = torch.full((tokens, HQ * hkv, DV), float("nan"), device="cuda").bfloat16()
    return q, k, v, out, cu_seqlens_q, seqused_k, table


def _reference(
    q, k, v, seqused_k, table, qlen=QLEN, cu_seqlens_q=None, window=0, sinks=None
):
    """FP32 attention; ``window`` keys per query including its own (0: all), and
    ``sinks`` one extra logit per query head that only joins the denominator."""
    page, hkv = k.shape[1], k.shape[2]
    group = q.shape[1] // hkv
    out = torch.zeros(q.shape[0], q.shape[1], DV, device=q.device)
    if cu_seqlens_q is None:
        cu_seqlens_q = torch.arange(seqused_k.numel() + 1) * qlen
    starts = cu_seqlens_q.tolist()
    for b, ctx in enumerate(seqused_k.tolist()):
        first, last = starts[b], starts[b + 1]
        if first == last:
            continue
        tokens = torch.arange(ctx, device=q.device)
        phys = table[b, tokens // page].long()
        keys = k[phys, tokens % page].float().repeat_interleave(group, 1)
        values = v[phys, tokens % page].float().repeat_interleave(group, 1)
        # Query chunks bound the [heads, queries, ctx] scores of long prefills.
        for lo in range(first, last, 1024):
            hi = min(lo + 1024, last)
            rows = q[lo:hi].float()
            pos = (
                ctx
                - (last - first)
                + (lo - first)
                + torch.arange(hi - lo, device=q.device)
            )
            scores = torch.einsum("qhd,khd->hqk", rows, keys) * D**-0.5
            mask = tokens[None] > pos[:, None]
            if window:
                mask |= tokens[None] <= pos[:, None] - window
            scores = scores.masked_fill(mask, float("-inf"))
            if sinks is not None:
                sink = sinks.float()[:, None, None].expand(-1, hi - lo, 1)
                scores = torch.cat((scores, sink), -1)
            prob = torch.softmax(scores, dim=-1).nan_to_num(0.0)
            if sinks is not None:
                prob = prob[..., :-1]
            out[lo:hi] = torch.einsum("hqk,khd->qhd", prob, values)
    return out


def _check(out, ref, atol=1e-2, rtol=1e-2, seqused_k=None, cu_seqlens_q=None):
    """With ``seqused_k`` and ``cu_seqlens_q``, rows that see 8192+ keys get
    atol 2e-3: their outputs are small, and one omitted 256-key partition
    shifts them by about 7e-3, inside the default tolerance."""
    if seqused_k is None:
        torch.testing.assert_close(out.float(), ref, atol=atol, rtol=rtol)
        return
    cu = cu_seqlens_q.to(seqused_k.device).long()
    counts = cu.diff()
    row = torch.arange(out.shape[0], device=cu.device)
    # Causal bottom-right: row i of a sequence sees ctx - queries + i + 1 keys.
    keys = (
        torch.repeat_interleave(
            seqused_k - counts - cu[:-1], counts, output_size=row.numel()
        )
        + row
        + 1
    )
    long = keys >= 8192
    torch.testing.assert_close(out[~long].float(), ref[~long], atol=atol, rtol=rtol)
    torch.testing.assert_close(out[long].float(), ref[long], atol=2e-3, rtol=rtol)


@pytest.fixture(autouse=True)
def _native_fp8_off_by_default(monkeypatch):
    """Native FP8 PV is experimental and off in serving, so it is off here too.

    Several tests read a default-FP8 answer and would quietly measure the
    native one instead if whoever ran them had the flag set. Tests that want
    it set it themselves, after this.
    """
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", "0")


@pytest.fixture
def route_spy(monkeypatch):
    """Record which FlyDSL route or the Triton op ran; ``uniform_varlen`` is a
    uniform batch sent to the varlen launch."""
    calls = []
    for module, name, tag in (
        (flydsl_ua, "_unified_attention_varlen", "varlen"),
        (flydsl_ua, "_unified_attention_uniform", "uniform"),
        (flydsl_ua, "_unified_attention_window", "window"),
        (flydsl_ua, "_unified_attention_varlen_optimized", "optimized"),
        (triton_ua, "unified_attention", "triton"),
    ):
        original = getattr(module, name)

        def spy(*a, _original=original, _tag=tag, **kw):
            calls.append("uniform_varlen" if kw.get("uniform") else _tag)
            return _original(*a, **kw)

        monkeypatch.setattr(module, name, spy)
    return calls


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize(
    "lengths",
    [
        pytest.param((4096,), id="b1-4k"),
        pytest.param((16384,) * 8, id="b8-16k"),
        pytest.param((54000,) * 16, id="b16-54k"),
        pytest.param(SKEWED, id="b15-skewed"),
        pytest.param(SKEWED + (16384,), id="b16-skewed"),
    ],
)
def test_flydsl_mimo_matches_reference(page, lengths, route_spy):
    q, k, v, out, cu, used, table = _inputs(lengths, page, shared_page=True)
    result = _call(q, k, v, out, cu, used, table, backend="flydsl")
    assert result is out and route_spy == ["uniform"]
    ref = _reference(q, k, v, used, table)
    if min(lengths) >= 54000:
        # One omitted partition differs by about 9e-3 here; the kernel's
        # measured error is below 2e-3.
        _check(out, ref, atol=2e-3, rtol=2e-3)
    else:
        _check(out, ref, seqused_k=used, cu_seqlens_q=cu)


@pytest.mark.parametrize("page", [64, 128])
def test_auto_selects_flydsl_and_matches_triton(page, route_spy):
    q, k, v, out, cu, used, table = _inputs(SKEWED[:8], page)
    _call(q, k, v, out, cu, used, table)
    assert route_spy == ["uniform"]
    triton_out = torch.full_like(out, float("nan"))
    _call(q, k, v, triton_out, cu, used, table, backend="triton")
    assert route_spy == ["uniform", "triton"]
    ref = _reference(q, k, v, used, table)
    _check(out, ref)
    _check(triton_out, ref)


@pytest.mark.parametrize(
    "hkv, max_k, auto_route",
    [(2, 3072, "uniform"), (2, 3071, "triton"), (1, 3072, "triton")],
)
def test_auto_leaves_small_uniform_decode_to_triton(hkv, max_k, auto_route, route_spy):
    # 8 query tokens x 2 KV heads x 3072 is the cutoff.
    assert flydsl_ua._MIN_AUTO_UNIFORM_WORK == 8 * 2 * 3072
    q, k, v, out, cu, used, table = _inputs((3071, 129), 64, qlen=4, hkv=hkv)
    _call(q, k, v, out, cu, used, table, qlen=4, max_k=max_k)
    assert route_spy == [auto_route]
    ref = _reference(q, k, v, used, table, 4)
    _check(out, ref)
    out.fill_(float("nan"))
    _call(q, k, v, out, cu, used, table, qlen=4, max_k=max_k, backend="flydsl")
    assert route_spy == [auto_route, "uniform"]
    _check(out, ref)


@pytest.mark.parametrize("qlen", [1, 2, 3, 4])
def test_flydsl_shorter_query_lengths(qlen, route_spy):
    q, k, v, out, cu, used, table = _inputs((4097, 129, 64), 128, qlen=qlen)
    _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl")
    assert route_spy == ["uniform"]
    _check(out, _reference(q, k, v, used, table, qlen))


@pytest.mark.parametrize("qlen", [1, 2, 8])
def test_flydsl_two_kv_heads(qlen, route_spy):
    q, k, v, out, cu, used, table = _inputs((4097, 129, 300, 64), 64, qlen=qlen, hkv=2)
    _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl")
    assert route_spy == ["uniform"]
    _check(out, _reference(q, k, v, used, table, qlen))


@pytest.mark.parametrize("qlen", [1, 8])
def test_flydsl_decode_batches_above_512(qlen, route_spy):
    lengths = tuple(
        int(x)
        for x in torch.randint(
            1, 700, (600,), generator=torch.Generator().manual_seed(1)
        )
    )
    q, k, v, out, cu, used, table = _inputs(lengths, 64, qlen=qlen)
    _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl")
    assert route_spy == ["uniform_varlen"]
    _check(out, _reference(q, k, v, used, table, qlen))


def test_shrinking_batch_reuses_workspace(monkeypatch, route_spy):
    """A planned uniform batch, then a smaller one that reuses its workspace."""
    # On 128 CUs the first batch would take the varlen launch instead.
    monkeypatch.setattr(flydsl_ua, "_num_cu", lambda _device: 256)
    release_flydsl_resources()
    for batch in (300, 64):
        lengths = (4097, 129, 64) * (batch // 3) + (300,) * (batch % 3)
        q, k, v, out, cu, used, table = _inputs(lengths, 128, qlen=1)
        _call(q, k, v, out, cu, used, table, qlen=1, backend="flydsl")
        _check(out, _reference(q, k, v, used, table, 1))
    assert route_spy == ["uniform", "uniform"]


# One unified-attention call per KV dtype and route, with nothing else in the
# process. Run as a child twice: once to populate a cache, once under
# FLYDSL_RUNTIME_RUN_ONLY=1, where a miss raises instead of compiling.
_AOT_REUSE_CHILD = """
import os
import sys
import torch
from aiter.ops.flydsl import unified_attention_bf16 as fly

D, DV, GQA = 192, 128, 16
seqs, ctx, page = 8, 1024, 128
dev = "cuda"

# Whether a uniform decode launch fused task pairs into one CTA. The two are
# separate executables, chosen on the live task count, so a cache built from
# short contexts alone holds only one of them. The varlen launches share this
# compiler but not the choice.
from aiter.ops.flydsl.kernels.pa_decode_pingpong import compile_pa_decode_pingpong

paired = []
_lazy = compile_pa_decode_pingpong.lazy


def _spy(**kw):
    if "pair_ctas" in kw:
        paired.append(kw["pair_ctas"])
    return _lazy(**kw)


compile_pa_decode_pingpong.lazy = _spy


def optimized(kv, native):
    # One chunked prefill whose capacity estimate lands in the band the
    # specialization takes, the shape test_varlen_optimized_covers_one_task_per_cu
    # uses for its bottom edge.
    qlen, length, opages = 4096, 8000, -(-8000 // page)
    dt = torch.float8_e4m3fn if kv == "fp8" else torch.bfloat16
    descale = torch.ones(1, dtype=torch.float32, device=dev) if kv == "fp8" else None
    os.environ["AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA"] = "1" if native else "0"
    return fly.unified_attention_flydsl(
        torch.randn(qlen, GQA, D, device=dev, dtype=torch.bfloat16),
        torch.zeros(opages + 1, page, 1, D, device=dev, dtype=dt),
        torch.zeros(opages + 1, page, 1, DV, device=dev, dtype=dt),
        torch.empty(qlen, GQA, DV, device=dev, dtype=torch.bfloat16),
        torch.tensor([0, qlen], dtype=torch.int32, device=dev),
        qlen,
        torch.full((1,), length, dtype=torch.int32, device=dev),
        length,
        D**-0.5,
        True,
        (-1, -1),
        torch.arange(opages, dtype=torch.int32, device=dev).reshape(1, opages) + 1,
        0,
        None,
        descale,
        descale,
        sinks=None,
    )


def packed(kv, window, qlen, length=ctx):
    # A decode (qlen 1) or two-query (qlen 2) batch. Both sit under the auto
    # threshold, so they are asked for explicitly: left to the heuristic they
    # would be declined and nothing would be launched or cached.
    dt = torch.float8_e4m3fn if kv == "fp8" else torch.bfloat16
    descale = torch.ones(1, dtype=torch.float32, device=dev) if kv == "fp8" else None
    tokens, pages = seqs * qlen, -(-length // page)
    paired.clear()
    return fly.unified_attention_flydsl(
        torch.randn(tokens, GQA, D, device=dev, dtype=torch.bfloat16),
        torch.zeros(seqs * pages + 1, page, 1, D, device=dev, dtype=dt),
        torch.zeros(seqs * pages + 1, page, 1, DV, device=dev, dtype=dt),
        torch.empty(tokens, GQA, DV, device=dev, dtype=torch.bfloat16),
        torch.arange(seqs + 1, dtype=torch.int32, device=dev) * qlen,
        qlen,
        torch.full((seqs,), length, dtype=torch.int32, device=dev),
        length,
        D**-0.5,
        True,
        (window, 0) if window else (-1, -1),
        torch.arange(seqs * pages, dtype=torch.int32, device=dev).reshape(seqs, pages)
        + 1,
        0,
        None,
        descale,
        descale,
        sinks=None,
        explicit=True,
    )


def direct(kv):
    # Page 64 never takes the optimized route, so this is the varlen kernel
    # writing its output straight out, without the tail reducer.
    dt = torch.float8_e4m3fn if kv == "fp8" else torch.bfloat16
    descale = torch.ones(1, dtype=torch.float32, device=dev) if kv == "fp8" else None
    qlen, dpage = 8192, 64
    dpages = -(-qlen // dpage)
    return fly.unified_attention_flydsl(
        torch.randn(qlen, GQA, D, device=dev, dtype=torch.bfloat16),
        torch.zeros(dpages + 1, dpage, 1, D, device=dev, dtype=dt),
        torch.zeros(dpages + 1, dpage, 1, DV, device=dev, dtype=dt),
        torch.empty(qlen, GQA, DV, device=dev, dtype=torch.bfloat16),
        torch.tensor([0, qlen], dtype=torch.int32, device=dev),
        qlen,
        torch.full((1,), qlen, dtype=torch.int32, device=dev),
        qlen,
        D**-0.5,
        True,
        (-1, -1),
        torch.arange(dpages, dtype=torch.int32, device=dev).reshape(1, dpages) + 1,
        0,
        None,
        descale,
        descale,
        sinks=None,
        explicit=True,
    )


for kv in ("bf16", "fp8"):
    for window in (0, 127):
        for qlen in (1, 2):
            assert packed(kv, window, qlen) is not None, f"declined {kv} {window}"
            assert not any(paired), f"{kv} {window} q{qlen} fused pairs"
            print(f"ok {kv} {window} q{qlen}", flush=True)
    # Live tasks per KV head grow with the context, so this is the same batch
    # over a long enough cache to cross the one-CTA-per-CU threshold and
    # compile the fused variant instead.
    assert packed(kv, 0, 1, length=16384) is not None, f"declined long {kv}"
    assert all(paired) and paired, f"{kv} did not fuse pairs: {paired}"
    print(f"ok {kv} paired", flush=True)
    assert direct(kv) is not None, f"declined direct {kv}"
    print(f"ok direct {kv}", flush=True)

# The optimized route needs the whole machine, so it only runs where the file's
# other optimized tests do.
if torch.cuda.get_device_properties(0).multi_processor_count == 256:
    for kv, native in (("bf16", False), ("fp8", False), ("fp8", True)):
        assert optimized(kv, native) is not None, f"declined optimized {kv} {native}"
        print(f"ok optimized {kv} {int(native)}", flush=True)
"""


def _aot_expected_labels(num_cu):
    """The child's labels, in the order it prints them.

    The optimized route is the only part of it that needs the whole machine,
    so a smaller gfx950 configuration prints the rest and nothing more. This
    restates the child's cases rather than deriving them, so that adding one
    there has to be stated here too; a count would accept the wrong set.
    """
    labels = []
    for kv in ("bf16", "fp8"):
        labels += [f"ok {kv} {w} q{q}" for w in (0, 127) for q in (1, 2)]
        labels += [f"ok {kv} paired", f"ok direct {kv}"]
    if num_cu == 256:
        labels += [
            f"ok optimized {kv} {int(native)}"
            for kv, native in (("bf16", False), ("fp8", False), ("fp8", True))
        ]
    return labels


def _aot_labels(completed):
    return [line for line in completed.stdout.splitlines() if line.startswith("ok ")]


def _aot_child(home, run_only):
    """The child above in its own process, with ``home`` as its FlyDSL cache."""
    import subprocess
    import sys

    # Every root, not just HOME. The package points the runtime cache at a copy
    # bundled in the checkout when there is one, and the AOT root and mode are
    # read from the environment at each call: an inherited root would answer
    # for the cache this is meant to be testing, and an inherited mode of 0
    # would mean there was no such cache to begin with.
    env = dict(
        os.environ,
        HOME=str(home),
        FLYDSL_RUNTIME_CACHE_DIR=str(home / "runtime"),
        AITER_FLYDSL_AOT_CACHE_DIR=str(home / "runtime" / "aot"),
        AITER_FLYDSL_AOT_CACHE="1",
    )
    if run_only:
        # Refuse to compile, so finishing is proof that nothing had to be.
        env["FLYDSL_RUNTIME_RUN_ONLY"] = "1"
        env["AITER_FLYDSL_AOT_RUNTIME_BUILD"] = "0"
    else:
        env.pop("FLYDSL_RUNTIME_RUN_ONLY", None)
        env.pop("AITER_FLYDSL_AOT_RUNTIME_BUILD", None)
    return subprocess.run(
        [sys.executable, "-c", _AOT_REUSE_CHILD],
        capture_output=True,
        text=True,
        env=env,
        timeout=900,
        check=False,
    )


def test_aot_cache_is_reused_by_a_fresh_process(tmp_path):
    """A second process launches these kernels without compiling any of them.

    The other AOT tests assert labels and factory-cache sizes, which a JIT
    build satisfies equally well, and every test after the first
    ``release_flydsl_resources`` in this file runs on the JIT path for the rest
    of the process. This asserts the thing itself, out of process: populate a
    cache, then run under ``FLYDSL_RUNTIME_RUN_ONLY=1``, where a miss raises.
    """
    built = _aot_child(tmp_path / "warm", run_only=False)
    assert built.returncode == 0, built.stderr[-3000:]
    reused = _aot_child(tmp_path / "warm", run_only=True)
    assert reused.returncode == 0, reused.stderr[-3000:]
    # The same launches as the populating run, not a subset: a kernel the
    # second process skipped would never be asked for from the cache.
    expected = _aot_expected_labels(
        torch.cuda.get_device_properties(0).multi_processor_count
    )
    assert _aot_labels(built) == expected
    assert _aot_labels(reused) == expected

    # The same run against a cache that was never populated has to fail, or
    # the assertion above would hold for a process that compiled everything.
    cold = _aot_child(tmp_path / "cold", run_only=True)
    assert cold.returncode != 0 and "no usable AOT cache" in cold.stderr


def test_aot_child_transcript_is_gated_only_on_the_optimized_route():
    """A smaller gfx950 part runs every case but the optimized ones, and that
    is a successful run, not a short one. The module gates on the architecture
    rather than the CU count, so both configurations reach these tests, and a
    minimum label count would read a correct 128-CU transcript as a failure."""
    small, full = _aot_expected_labels(128), _aot_expected_labels(256)
    assert full[: len(small)] == small
    assert not any("optimized" in label for label in small)
    assert all("optimized" in label for label in full[len(small) :])
    assert len(set(full)) == len(full)


def test_aot_exported_objects_alone_serve_a_fresh_process(tmp_path):
    """What a deployment ships is the exported package, so that is what has to
    answer. The test above leaves a whole populated cache in place, and a JIT
    artifact sitting beside the exported objects would serve the second process
    just as well. Here everything but the exported objects is thrown away
    before the run-only process starts."""
    import shutil

    built = _aot_child(tmp_path / "warm", run_only=False)
    assert built.returncode == 0, built.stderr[-3000:]
    exported = tmp_path / "warm" / "runtime" / "aot"
    assert list(exported.rglob("*.o")), "the populating run exported nothing"

    shipped = tmp_path / "shipped"
    (shipped / "runtime").mkdir(parents=True)
    shutil.copytree(exported, shipped / "runtime" / "aot")
    reused = _aot_child(shipped, run_only=True)
    assert reused.returncode == 0, reused.stderr[-3000:]
    assert _aot_labels(reused) == _aot_expected_labels(
        torch.cuda.get_device_properties(0).multi_processor_count
    )


def test_release_frees_workspaces_and_kernels(route_spy):
    q, k, v, out, cu, used, table = _inputs((4097, 129, 300), 64, qlen=1)
    release_flydsl_resources()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    _call(q, k, v, out, cu, used, table, qlen=1, backend="flydsl")
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() > baseline
    # Launch handles: an AOT cache hit never calls the factory itself.
    assert compile_pa_decode_pingpong.lazy.cache_info().currsize > 0
    release_flydsl_resources()
    assert torch.cuda.memory_allocated() == baseline
    assert flydsl_ua._WORKSPACES == {}
    assert compile_pa_decode_pingpong.lazy.cache_info().currsize == 0
    assert compile_pa_decode_pingpong.cache_info().currsize == 0
    assert compile_query_block_map.lazy.cache_info().currsize == 0
    out.zero_()
    _call(q, k, v, out, cu, used, table, qlen=1, backend="flydsl")
    _check(out, _reference(q, k, v, used, table, 1))
    assert route_spy == ["uniform", "uniform"]


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize(
    "sinks",
    [None, torch.float32, torch.bfloat16, torch.float16],
    ids=["no-sinks", "sinks-fp32", "sinks-bf16", "sinks-fp16"],
)
@pytest.mark.parametrize(
    "query_lengths,lengths",
    [
        pytest.param((1,) * 4, (300, 129, 4097, 64), id="uniform-q1"),
        pytest.param((8,) * 4, (300, 129, 4097, 64), id="uniform-q8"),
        pytest.param((40, 1, 300, 7), (16384, 4097, 300, 2048), id="ragged"),
        # Empty query blocks on q's only row.
        pytest.param((1, 0), (300, 129), id="one-token"),
    ],
)
def test_sliding_window_matches_reference(
    page, sinks, query_lengths, lengths, route_spy
):
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, page)
    sink = None if sinks is None else (torch.randn(HQ, device="cuda") * 2).to(sinks)
    _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=max(query_lengths),
        backend="flydsl",
        window_size=WINDOW,
        sinks=sink,
    )
    assert route_spy == ["window"]
    ref = _reference(
        q, k, v, used, table, cu_seqlens_q=cu.cpu(), window=WINDOW[0] + 1, sinks=sink
    )
    _check(out, ref)


@pytest.mark.parametrize(
    "qlen,batch", [(8, 64), (4, 128), (3, 128)], ids=["q8", "q4", "q3"]
)
def test_sliding_window_shares_ctas_across_queries(qlen, batch, monkeypatch, route_spy):
    # More sequences x queries than CUs: each CTA takes several of a sequence's
    # queries, padding its row block at qlen 3.
    ctas = []
    compile_launch = pingpong.compile_pa_decode_pingpong

    def spy(**kw):
        ctas.append(kw["query_length"])
        return compile_launch.lazy(**kw)

    spy.lazy = spy
    monkeypatch.setattr(pingpong, "compile_pa_decode_pingpong", spy)
    lengths = (300, 129, 4097, 64) * (batch // 4)
    q, k, v, out, cu, used, table = _inputs(lengths, 64, qlen=qlen)
    _call(
        q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl", window_size=WINDOW
    )
    assert route_spy == ["window"] and len(ctas) == 1 and ctas[0] > 1
    _check(out, _reference(q, k, v, used, table, qlen, window=WINDOW[0] + 1))


@pytest.mark.parametrize(
    "sinks",
    [torch.float32, torch.bfloat16, torch.float16],
    ids=["fp32", "bf16", "fp16"],
)
@pytest.mark.parametrize("hkv", [1, 4])
@pytest.mark.parametrize("qlen", [1, 8])
@pytest.mark.parametrize(
    "lengths",
    [
        pytest.param((523, 37, 2011), id="three-seqs"),
        pytest.param((300, 129, 4097, 64) * 16, id="partitioned"),
    ],
)
def test_full_attention_sinks_matches_reference(sinks, hkv, qlen, lengths, route_spy):
    q, k, v, out, cu, used, table = _ragged_inputs(
        (qlen,) * len(lengths), lengths, 64, hkv=hkv
    )
    sink = (torch.randn(HQ * hkv, device="cuda") * 2).to(sinks)
    _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl", sinks=sink)
    assert route_spy == ["uniform"]
    _check(out, _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu(), sinks=sink))


def test_sliding_window_two_kv_heads(route_spy):
    query_lengths, lengths = (40, 1, 300, 7), (16384, 4097, 300, 2048)
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, 64, hkv=2)
    _call(q, k, v, out, cu, used, table, qlen=300, backend="flydsl", window_size=WINDOW)
    assert route_spy == ["window"]
    _check(
        out,
        _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu(), window=WINDOW[0] + 1),
    )


def _unsupported_cases():
    def page16(args):
        q, k, v, out, cu, used, table = args
        split = k.shape[1] // 16
        k = k.reshape(-1, 16, *k.shape[2:])
        v = v.reshape(-1, 16, *v.shape[2:])
        table = (
            table[:, :, None] * split + torch.arange(split, device=table.device)
        ).reshape(table.shape[0], -1)
        return (q, k, v, out, cu, used, table.int().contiguous()), {}, "page size"

    def window(args):
        return args, {"window_size": (127, 5)}, "causal left window"

    def softcap(args):
        return args, {"softcap": 30.0}, "softcap"

    def zero_scale(args):
        return args, {"softmax_scale": 0.0}, "softmax_scale"

    def negative_scale(args):
        return args, {"softmax_scale": -(D**-0.5)}, "positive softmax_scale"

    def ragged_sinks(args):
        q, k, v, out, cu, used, table = args
        sinks = torch.zeros(q.shape[1], device=q.device)
        return (q[:-1], k, v, out[:-1], cu, used, table), {"sinks": sinks}, "sinks"

    def cu_seqlens_int64(args):
        q, k, v, out, cu, used, table = args
        return (q, k, v, out, cu.long(), used, table), {}, "cu_seqlens_q"

    def float16(args):
        return tuple(t.half() for t in args[:4]) + args[4:], {}, "bfloat16"

    def descales(args):
        scale = torch.ones(1, device=args[0].device)
        return args, {"k_descale": scale, "v_descale": scale}, "descales"

    def not_causal(args):
        return args, {"causal": False}, "requires causal attention"

    def gqa(args):
        q, k, v, out, cu, used, table = args
        q, out = q.repeat(1, 2, 1), out.repeat(1, 2, 1)
        return (q, k, v, out, cu, used, table), {}, "query heads per KV head"

    def strided_kv(args):
        q, k, v, out, cu, used, table = args
        k = k.transpose(0, 1).contiguous().transpose(0, 1)
        return (q, k, v, out, cu, used, table), {}, "k, v and out must be contiguous"

    def too_many_seqs(args):
        return _inputs((1,) * 4097, 64, qlen=1), {"qlen": 1}, r"1\.\.4096 sequences"

    def past_block_table(args):
        page, blocks = args[1].shape[1], args[6].shape[1]
        return args, {"max_k": page * blocks + 1}, "block-table capacity"

    return [
        page16,
        window,
        softcap,
        zero_scale,
        negative_scale,
        ragged_sinks,
        cu_seqlens_int64,
        float16,
        descales,
        not_causal,
        gqa,
        strided_kv,
        too_many_seqs,
        past_block_table,
    ]


@pytest.mark.parametrize("mutate", _unsupported_cases(), ids=lambda f: f.__name__)
def test_unsupported_falls_back_or_raises(mutate, route_spy):
    args = _inputs((300, 129, 64), 64)
    args, kw, match = mutate(args)
    with pytest.raises(RuntimeError, match=match):
        _call(*args, backend="flydsl", **kw)
    assert route_spy == []
    if match not in ("page size", "softcap", "softmax_scale"):
        # The other inputs are invalid for the call itself or need arguments
        # this test does not give Triton; only the decline is checked.
        return
    _call(*args, **kw)
    assert route_spy == ["triton"]


def test_sliding_window_disabled_by_environment(monkeypatch, route_spy):
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_SWA", "0")
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    with pytest.raises(RuntimeError, match="AITER_UNIFIED_ATTN_FLYDSL_SWA=0"):
        _call(q, k, v, out, cu, used, table, backend="flydsl", window_size=WINDOW)
    _call(q, k, v, out, cu, used, table, window_size=WINDOW)
    assert route_spy == ["triton"]


def test_varlen_declines_past_planner_capacity(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    # 650000 tokens need 40625 query blocks, past the planner's 40000.
    tokens = 650000
    with FakeTensorMode():
        q = torch.empty((tokens, HQ, D), device="cuda", dtype=torch.bfloat16)
        k = torch.empty((6, 64, HKV, D), device="cuda", dtype=torch.bfloat16)
        v = torch.empty((6, 64, HKV, DV), device="cuda", dtype=torch.bfloat16)
        out = torch.empty((tokens, HQ, DV), device="cuda", dtype=torch.bfloat16)
        cu = torch.empty((2,), device="cuda", dtype=torch.int32)
        used = torch.empty((1,), device="cuda", dtype=torch.int32)
        table = torch.empty((1, 5), device="cuda", dtype=torch.int32)
    monkeypatch.setenv("COMPILE_ONLY", "1")
    common = (D**-0.5, True, (-1, -1), table, 0, None, None, None)
    reason = flydsl_ua.flydsl_decline_reason(
        q, k, v, out, cu, tokens, used, 300, *common
    )
    assert reason is not None and "exceed the varlen planner" in reason


def test_uniform_route_requires_cu_seqlens_q():
    q, k, v, out, _, used, table = _inputs((300, 129, 64), 64)
    common = (8, used, 300, D**-0.5, True)
    tail = (table, 0, None, None, None)
    for window in ((-1, -1), WINDOW):
        reason = flydsl_ua.flydsl_decline_reason(
            q, k, v, out, None, *common, window, *tail
        )
        assert reason is not None and "cu_seqlens_q" in reason


@pytest.mark.parametrize("window", [(-1, -1), WINDOW], ids=["full", "window"])
@pytest.mark.parametrize("sinks", [False, True], ids=["no-sinks", "sinks"])
@pytest.mark.parametrize(
    "query_lengths,lengths",
    [
        pytest.param((1, 2), (300, 129), id="short-first"),
        pytest.param((3, 1, 4, 2), (300, 129, 4097, 64), id="ragged"),
        pytest.param((2, 1, 0), (300, 129, 0), id="trailing-empty"),
        # 64 sequences of up to 8 queries split each window over CTAs.
        pytest.param((8, 5, 7, 1) * 16, (300, 129, 4097, 64) * 16, id="split"),
    ],
)
def test_padded_uniform_shape_follows_cu_seqlens_q(
    window, sinks, query_lengths, lengths, route_spy
):
    # q padded to num_seqs * max_seqlen_q rows looks uniform to the router.
    q, k, v, _, cu, used, table = _ragged_inputs(query_lengths, lengths, 64)
    qlen = max(query_lengths)
    rows = len(query_lengths) * qlen
    pad = torch.randn(rows - q.shape[0], *q.shape[1:], device="cuda").bfloat16()
    padded = torch.cat((q, pad))
    out = torch.full((rows, HQ, DV), float("nan"), device="cuda").bfloat16()
    sink = torch.randn(HQ, device="cuda") * 2 if sinks else None
    _call(
        padded,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=qlen,
        backend="flydsl",
        window_size=window,
        sinks=sink,
    )
    assert route_spy == ["uniform" if window == (-1, -1) else "window"]
    ref = _reference(
        q,
        k,
        v,
        used,
        table,
        cu_seqlens_q=cu.cpu(),
        window=0 if window == (-1, -1) else window[0] + 1,
        sinks=sink,
    )
    _check(out[: q.shape[0]], ref)


# (query lengths, KV lengths): prefill chunks on prefixes, MTP-style queries
# that are not uniform, queries longer than 8 mixed with decodes, an empty
# sequence, and a fresh prompt that is not a multiple of 8.
RAGGED = {
    "prefill-chunks": ((700, 1300), (2000, 1300)),
    "mixed-decode": ((1, 517, 1, 3, 64), (54000, 4000, 9, 129, 64)),
    "ragged-mtp": ((1, 8, 3, 5, 2), (300, 8191, 64, 65, 2049)),
    "empty-seq": ((0, 9, 1), (100, 9, 1)),
    "fresh-odd": ((1999,), (1999,)),
}


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("case", list(RAGGED), ids=list(RAGGED))
def test_flydsl_ragged_matches_reference(page, case, route_spy):
    query_lengths, lengths = RAGGED[case]
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, page)
    result = _call(
        q, k, v, out, cu, used, table, qlen=max(query_lengths), backend="flydsl"
    )
    assert result is out and route_spy == ["varlen"]
    _check(out, _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu()))


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "window", [pytest.param((-1, -1), id="full"), pytest.param(WINDOW, id="swa")]
)
@pytest.mark.parametrize("num_seqs", [1, 4])
def test_flydsl_packed_batch_of_empty_sequences(kv, window, num_seqs, route_spy):
    """Every sequence empty, so Q and out have no rows at all. The routes size
    their grids from the sequence count and the captured query bound, so a CTA
    would load a row zero this buffer does not have; only the stores are
    guarded. ``RAGGED['empty-seq']`` covers an empty sequence beside live ones,
    which still has to run."""
    dev = "cuda"
    _, k, v, _, _, used, table = _inputs((4096,) * num_seqs, 64, qlen=1)
    descale = None
    if kv == "fp8":
        k, v, descale, _, _, _ = _fp8_kv(k, v)
    q = torch.randn(0, HQ * HKV, D, device=dev).bfloat16()
    out = torch.full((0, HQ * HKV, DV), float("nan"), device=dev).bfloat16()
    cu = torch.zeros(num_seqs + 1, dtype=torch.int32, device=dev)
    result = _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=8,
        backend="flydsl",
        window_size=window,
        k_descale=descale,
        v_descale=descale,
    )
    torch.cuda.synchronize()
    assert result is out and out.shape == (0, HQ * HKV, DV)
    # Answered from the contract, so no route ran.
    assert route_spy == []


@pytest.mark.parametrize(
    "page,query_lengths",
    # A slot per 16-query block, so each writes out directly: page 64 is never
    # optimized, and page 128 contexts below 4096 are not either.
    [(64, (8192,)), (128, (1024,) * 8)],
    ids=["p64-prefill-8k", "p128-8x1k"],
)
def test_flydsl_varlen_direct_output_matches_reference(page, query_lengths, route_spy):
    release_flydsl_resources()
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, query_lengths, page)
    _call(q, k, v, out, cu, used, table, qlen=max(query_lengths), backend="flydsl")
    assert route_spy == ["varlen"]
    assert [key[2] for key in flydsl_ua._WORKSPACES] == ["varlen_direct"]
    _check(
        out,
        _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu()),
        seqused_k=used,
        cu_seqlens_q=cu,
    )


def test_tuning_file_rounds_reducer_partitions(tmp_path, monkeypatch, route_spy):
    import json

    from aiter.ops.flydsl import pa_decode

    path = (
        Path(flydsl_ua.__file__).parent
        / "configs/unified_attention/bf16_gfx950_pow2.json"
    )
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_TUNING", str(path))
    partitions = []
    launch_reduce = pa_decode.launch_pa_decode_ps_reduce

    def spy(*a, **kw):
        partitions.append(kw["max_partitions"])
        return launch_reduce(*a, **kw)

    monkeypatch.setattr(pa_decode, "launch_pa_decode_ps_reduce", spy)
    # max_seqlen_k 4097 bounds both reducers at 17 partitions: rung 32.
    assert 32 in json.loads(path.read_text())["reduce_partitions"]
    q, k, v, out, cu, used, table = _inputs((4097, 129, 300), 64, qlen=2)
    _call(q, k, v, out, cu, used, table, qlen=2, backend="flydsl")
    _check(out, _reference(q, k, v, used, table, 2))
    q, k, v, out, cu, used, table = _ragged_inputs((40, 1, 7), (4097, 300, 2048), 64)
    _call(q, k, v, out, cu, used, table, qlen=40, backend="flydsl")
    _check(out, _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu()))
    assert route_spy == ["uniform", "varlen"] and partitions == [32, 32]

    # min_uniform_work 0 sends even the smallest uniform decode to FlyDSL.
    work = tmp_path / "work.json"
    work.write_text(json.dumps({"min_uniform_work": 0}))
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_TUNING", str(work))
    q, k, v, out, cu, used, table = _inputs((300, 129), 64, qlen=1)
    _call(q, k, v, out, cu, used, table, qlen=1)
    assert route_spy[-1] == "uniform"

    for bad in ({"reduce_partitions": []}, {"min_uniform_work": -1}, {"rungs": [1]}):
        work.write_text(json.dumps(bad))
        flydsl_ua._tuning.cache_clear()
        with pytest.raises(ValueError):
            flydsl_ua._tuning(str(work))
    flydsl_ua._tuning.cache_clear()


def test_ragged_disabled_by_environment(monkeypatch, route_spy):
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_VARLEN", "0")
    q, k, v, out, cu, used, table = _ragged_inputs((1, 30), (300, 129), 64)
    _call(q, k, v, out, cu, used, table, qlen=30)
    assert route_spy == ["triton"]


def _query_map_reference(
    cu_seqlens_q, seqused_k, num_tokens, capacity, query_block, longest_first
):
    """(query_map, contexts) of build_query_block_map, in torch."""
    dev = cu_seqlens_q.device
    query_lengths = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).long()
    rows_in_q = cu_seqlens_q.long().clamp(max=num_tokens).diff()
    blocks = (rows_in_q + (query_block - 1)) // query_block
    block_ends = torch.cumsum(blocks, 0)
    pseudo = torch.arange(capacity, device=dev)
    seq = torch.searchsorted(block_ends, pseudo, right=True)
    live = seq < blocks.numel()
    seq = seq.clamp_(max=blocks.numel() - 1)
    first = (pseudo - (block_ends[seq] - blocks[seq])) * query_block
    row = cu_seqlens_q[seq].long() + first
    valid = torch.minimum(query_lengths[seq] - first, num_tokens - row)
    valid = torch.where(live, valid.clamp(0, query_block), 0)
    context = torch.where(
        live, seqused_k[seq].long() - query_lengths[seq] + first + valid, 0
    ).clamp_(min=0)
    rows = torch.stack(
        (row.clamp(0, max(num_tokens - 1, 0)), seq, valid, torch.zeros_like(seq)), 1
    )
    if longest_first:
        order = torch.argsort(context, descending=True, stable=True)
        rows, context = rows[order], context[order]
    return rows.int(), context.int()


@pytest.mark.parametrize("truncated", [False, True], ids=["full", "truncated"])
@pytest.mark.parametrize("longest_first", [True, False], ids=["sorted", "in-order"])
@pytest.mark.parametrize(
    "batch,max_query,query_block",
    [
        (1, 9000, 16),
        (64, 1, 1),
        (600, 1, 1),
        (1024, 8, 8),
        (300, 200, 16),
        (4096, 40, 16),
    ],
)
def test_query_block_map_matches_torch(
    batch, max_query, query_block, longest_first, truncated
):
    gen = torch.Generator().manual_seed(batch)
    query_lengths = torch.randint(0, max_query + 1, (batch,), generator=gen)
    query_lengths[0] = max_query
    contexts = query_lengths + torch.randint(0, 5000, (batch,), generator=gen)
    cu = (
        torch.cat((torch.zeros(1, dtype=torch.long), query_lengths.cumsum(0)))
        .int()
        .cuda()
    )
    used = contexts.int().cuda()
    # q may hold fewer rows than cu_seqlens_q describes: rows past it get no blocks.
    tokens = int(cu[-1]) * 2 // 3 + 1 if truncated else int(cu[-1])
    capacity = -(-tokens // query_block) + batch
    query_map = torch.full((capacity, 4), -7, dtype=torch.int32, device="cuda")
    ctx = torch.full((capacity,), -7, dtype=torch.int32, device="cuda")
    build_query_block_map(cu, used, tokens, query_block, query_map, ctx, longest_first)
    ref_map, ref_ctx = _query_map_reference(
        cu, used, tokens, capacity, query_block, longest_first
    )
    torch.testing.assert_close(query_map, ref_map, rtol=0, atol=0)
    torch.testing.assert_close(ctx, ref_ctx, rtol=0, atol=0)


def test_varlen_optimized_route_is_narrow(monkeypatch):
    q = torch.empty((8192, HQ, D), dtype=torch.bfloat16)
    k = torch.empty((1, 128, 1, D), dtype=torch.bfloat16)
    out = torch.empty((8192, HQ, DV), dtype=torch.bfloat16)
    eligible = flydsl_ua._varlen_optimized_spec

    assert eligible(q, k, out, 1, 8192, 256)
    assert eligible(q, k.to(torch.float8_e4m3fn), out, 1, 8192, 256)
    assert not eligible(q, k.view(torch.int16), out, 1, 8192, 256)
    assert not eligible(q, k[:, :64], out, 1, 8192, 256)
    assert not eligible(q, k.expand(1, 128, 2, D), out, 1, 8192, 256)
    assert not eligible(q, k, out, 1, 4095, 256)
    assert not eligible(q[:16], k, out[:16], 1, 8192, 256)
    assert not eligible(q, k, out, 1, 8192, 255)

    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED", "0")
    assert not eligible(q, k, out, 1, 8192, 256)


def test_varlen_optimized_workspace_covers_tail_plan():
    spec = unified_attention_varlen.workspace_requirements(8192, 1, 256)
    assert spec is not None
    need, pseudo, capacity, tail_lo = spec
    assert capacity > pseudo
    assert 0 <= tail_lo < pseudo
    assert need["ticket"] == (1, torch.int32)
    assert need["work_info"] == (capacity * 4, torch.int32)
    assert need["reduce_info"] == (pseudo * 2, torch.int32)
    assert need["tail_max_logits"][1] == torch.float32
    assert need["tail_exp_sums"][1] == torch.float32
    assert need["tail_output"][1] == torch.float32


def test_varlen_optimized_dispatch_cu_count_and_kill_switch(monkeypatch):
    qlen = 8192
    args = _inputs((qlen,), 128, qlen=qlen)
    calls = []

    def optimized(*call_args, **kwargs):
        calls.append("optimized")
        return call_args[3]

    def baseline(*call_args, **kwargs):
        calls.append("baseline")
        return call_args[3]

    monkeypatch.setattr(flydsl_ua, "_unified_attention_varlen_optimized", optimized)
    monkeypatch.setattr(flydsl_ua, "_unified_attention_varlen", baseline)
    monkeypatch.setattr(flydsl_ua, "_num_cu", lambda _device: 256)
    _call(*args, qlen=qlen, backend="flydsl")
    assert calls == ["optimized"]

    calls.clear()
    monkeypatch.setattr(flydsl_ua, "_num_cu", lambda _device: 128)
    _call(*args, qlen=qlen, backend="flydsl")
    assert calls == ["baseline"]

    calls.clear()
    # Back to the CU count that selects the optimized route, so the switch is
    # the only thing sending this call to the baseline.
    monkeypatch.setattr(flydsl_ua, "_num_cu", lambda _device: 256)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED", "0")
    _call(*args, qlen=qlen, backend="flydsl")
    assert calls == ["baseline"]


@pytest.mark.parametrize("ambient", ["0", "1"])
def test_fp8_mfma_flag_selects_the_tile_kernel_variant(ambient, monkeypatch):
    """The opt-in is a compile-time argument, which no route spy can see.

    Both modes take the optimized route and are recorded as ``optimized``, so
    the only evidence of which kernel ran is the factory key: ``fp8_mfma`` and
    the kernel name it builds. The ambient setting is pinned both ways because
    a job has to clear an inherited flag as much as it has to set one.
    """
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    qlen = 8192
    q, k, v, out, cu, used, table = _inputs((qlen,), 128, qlen=qlen)
    k8, v8, k_descale, v_descale, _, _ = _fp8_kv(k, v)
    del k, v
    keys = []
    compile_tile = unified_attention_varlen.compile_tile_kernel

    def spy(*a, **kw):
        keys.append(kw.get("fp8_mfma"))
        return compile_tile.lazy(*a, **kw)

    spy.lazy = spy
    monkeypatch.setattr(unified_attention_varlen, "compile_tile_kernel", spy)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", ambient)
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=qlen,
        backend="flydsl",
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert keys == [ambient == "1"]
    # A BF16 cache has no E4M3 MFMA variant to select, whatever the flag says.
    keys.clear()
    q, k, v, out, cu, used, table = _inputs((qlen,), 128, qlen=qlen)
    _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl")
    assert keys == [False]


@pytest.mark.parametrize(
    "query_lengths,lengths",
    [
        pytest.param((8192,), (8192,), id="prefill-8k"),
        # Prefill chunks on 2k prefixes beside decodes: the shortest blocks split.
        pytest.param((2048,) * 8 + (1,) * 56, (4096,) * 8 + (6000,) * 56, id="mixed"),
    ],
)
def test_varlen_optimized_matches_reference(query_lengths, lengths, route_spy):
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, 128)
    _call(q, k, v, out, cu, used, table, qlen=max(query_lengths), backend="flydsl")
    assert route_spy == ["optimized"]
    _check(out, _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu()))


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "query_lengths,lengths",
    [
        # A capacity estimate between one and two times the CU count, the band
        # the specialization takes: a chunked prefill beside MTP decodes, and
        # the band's two edges.
        pytest.param((8,) * 4 + (7918,), (8000,) * 5, id="chunk-with-decodes"),
        pytest.param((4096,), (8000,), id="bottom-edge"),
        pytest.param((8160,), (16000,), id="top-edge"),
    ],
)
def test_varlen_optimized_covers_one_task_per_cu(query_lengths, lengths, kv, route_spy):
    num_cu = torch.cuda.get_device_properties(0).multi_processor_count
    if num_cu != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    pseudo = -(-sum(query_lengths) // 16) + len(query_lengths)
    assert num_cu <= pseudo < 2 * num_cu
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, 128)
    scales = {}
    if kv == "fp8":
        k, v, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
        scales = {"k_descale": k_descale, "v_descale": v_descale}
    _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=max(query_lengths),
        backend="flydsl",
        **scales,
    )
    assert route_spy == ["optimized"]
    if kv == "fp8":
        k, v = k_ref, v_ref
    _check(
        out,
        _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu()),
        seqused_k=used,
        cu_seqlens_q=cu,
    )


def test_varlen_optimized_task_budget_is_one_per_cu():
    """Below one query block per CU the generic kernel's block splitting wins."""
    # One sequence of n blocks is a capacity estimate of n + 1.
    assert unified_attention_varlen.workspace_requirements(16 * 254, 1, 256) is None
    assert unified_attention_varlen.workspace_requirements(16 * 255, 1, 256)


def test_varlen_optimized_capacity_estimate_counts_padding_rows():
    """The budget is spent against an upper bound on query blocks, so empty rows
    of sequence metadata carry a batch over it on fewer live blocks than the
    budget names. Pinned because it is a known looseness of the heuristic, not
    because it is wanted: tightening it would have to read lengths off the
    device, and on batches whose rows are all live the estimate is what tracks
    the measured crossover."""
    # 240 rows holding 249 query tokens between them: 16 live blocks, estimate 256.
    assert unified_attention_varlen.workspace_requirements(249, 240, 256)
    # The same work in one row is declined.
    assert unified_attention_varlen.workspace_requirements(249, 1, 256) is None


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
def test_varlen_optimized_dispatch_at_the_capacity_boundary(kv, monkeypatch):
    """Dispatch turns where the spec does, on both sides and in both KV dtypes.
    The GPU cases above all sit above the boundary; this one straddles it."""
    calls = []

    def optimized(*call_args, **kwargs):
        calls.append("optimized")
        return call_args[3]

    def baseline(*call_args, **kwargs):
        calls.append("baseline")
        return call_args[3]

    monkeypatch.setattr(flydsl_ua, "_unified_attention_varlen_optimized", optimized)
    monkeypatch.setattr(flydsl_ua, "_unified_attention_varlen", baseline)
    monkeypatch.setattr(flydsl_ua, "_num_cu", lambda _device: 256)
    # One sequence of n blocks estimates n + 1, so 255 blocks is the first taken.
    for blocks, expected in ((254, "baseline"), (255, "optimized")):
        q, k, v, out, cu, used, table = _ragged_inputs((16 * blocks,), (8000,), 128)
        scales = {}
        if kv == "fp8":
            k, v, k_descale, v_descale, _, _ = _fp8_kv(k, v)
            scales = {"k_descale": k_descale, "v_descale": v_descale}
        calls.clear()
        _call(
            q,
            k,
            v,
            out,
            cu,
            used,
            table,
            qlen=16 * blocks,
            backend="flydsl",
            **scales,
        )
        assert calls == [expected], f"{blocks} blocks took {calls}"


_LOG2E = 1.4426950408889634
# Every value the sentinel fixtures store is exact in E4M3 once divided by
# this descale, so their FP8 arms test the softmax and not the cast.
_SENTINEL_DESCALE = 0.5


def _sentinel_inputs(kv, tokens, ctx, head_keys, page=128):
    """A prefill whose logits come from a single Q/K channel.

    That channel is 1 in Q, and in K it is -1 over the first ``head_keys``
    cached keys and -1.5 after, so every row's maximum comes from the head
    region and the scale alone decides where that maximum lands. V is 1 in the
    head region and 0 after, so every row averages to 1 and a row that loses
    the head region reads 0.
    """
    dev = "cuda"
    pages = ctx // page
    q = torch.zeros(tokens, HQ * HKV, D, device=dev, dtype=torch.bfloat16)
    q[:, :, 0] = 1.0
    k = torch.zeros(pages + 1, page, HKV, D, device=dev)
    v = torch.zeros(pages + 1, page, HKV, DV, device=dev)
    k[..., 0] = -1.5
    # The table starts at page 1, so logical key 0 is physical row ``page``.
    k.view(-1, HKV, D)[page : page + head_keys, :, 0] = -1.0
    v.view(-1, HKV, DV)[page : page + head_keys] = 1.0
    return _sentinel_pack(kv, q, k, v, tokens, ctx, page)


def _sentinel_pack(kv, q, k, v, tokens, ctx, page):
    """Cast a float32 K/V pair for ``kv`` and build the rest of one prefill."""
    dev = q.device
    descale = None
    if kv == "bf16":
        k, v = k.bfloat16(), v.bfloat16()
    else:
        descale = torch.full((1, 1), _SENTINEL_DESCALE, device=dev)
        k, v = (t.div(_SENTINEL_DESCALE).to(torch.float8_e4m3fn) for t in (k, v))
    out = torch.full((tokens, HQ * HKV, DV), float("nan"), device=dev).bfloat16()
    table = torch.arange(1, ctx // page + 1, dtype=torch.int32, device=dev).view(1, -1)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=dev)
    used = torch.tensor([ctx], dtype=torch.int32, device=dev)
    return q, k, v, out, cu, used, table, descale


# Keys per step of the climbing row's logit in the paired fixture, and the
# raw logit it gains per step.
_SENTINEL_TILE = 64
_SENTINEL_STEP = 16.0


def _paired_sentinel_inputs(kv, tokens, ctx, page=128):
    """A prefill pairing a row of constant logits with a row of climbing ones.

    Even rows weigh channel 0 alone, where Q is 64 against a K of -64: a raw
    logit of -4096 for every key, so their reference never has to move. Odd
    rows weigh the channels after it, which hold the bits of a key's tile
    index against Q place values, so their raw logit is 16 per tile and rises
    on every one. A wave rescales all of its rows whenever any of them needs
    it, so the pairing puts the constant row through a rescale per tile.

    V is 1 over the first half of the cache and 0 over the second, so a
    constant row's answer is a ratio of counts. A factor applied once per
    rescale cancels out of a constant-V fixture but not out of this one.

    K and V hold only 0, 1 and -64, which the FP8 arms store exactly.
    """
    dev = "cuda"
    bits = (ctx // _SENTINEL_TILE - 1).bit_length()
    assert 1 + bits <= D, f"{bits} tile bits do not fit beside channel 0"
    q = torch.zeros(tokens, HQ * HKV, D, device=dev, dtype=torch.bfloat16)
    q[0::2, :, 0] = 64.0
    k = torch.zeros(ctx // page + 1, page, HKV, D, device=dev)
    k[..., 0] = -64.0
    # The table starts at page 1, so logical key 0 is physical row ``page``.
    keys = k.view(-1, HKV, D)[page:]
    tile = torch.arange(ctx, device=dev) // _SENTINEL_TILE
    for b in range(bits):
        q[1::2, :, 1 + b] = _SENTINEL_STEP * (1 << b)
        keys[:, :, 1 + b] = ((tile >> b) & 1).float()[:, None]
    v = torch.zeros(ctx // page + 1, page, HKV, DV, device=dev)
    v.view(-1, HKV, DV)[page : page + ctx // 2] = 1.0
    return _sentinel_pack(kv, q, k, v, tokens, ctx, page)


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_mfma"])
@pytest.mark.parametrize(
    "log2_max",
    [
        pytest.param(unified_attention_varlen.NREF_UNSET, id="on-the-marker"),
        pytest.param(5120.0, id="below-the-marker"),
    ],
)
def test_varlen_optimized_logits_at_the_softmax_sentinel(
    log2_max, kv, monkeypatch, route_spy
):
    """Softmax is shift invariant, so a row attends the same way wherever its
    maximum sits against the NREF_UNSET marker. On the marker is where the
    reference a row derives from its own scores collides with the marker and
    has to be moved off it; below the marker the scores underflow exp2 instead
    of overflowing it. Neither case reaches the tile-sum test."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    tokens, ctx = 4096, 8192
    q, k, v, out, cu, used, table, descale = _sentinel_inputs(kv, tokens, ctx, ctx)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", str(int(kv == "fp8_mfma")))
    release_flydsl_resources()
    # q . k is -1, so the row maximum is -log2_max in log2 units.
    _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=tokens,
        max_k=ctx,
        backend="flydsl",
        softmax_scale=log2_max / _LOG2E,
        k_descale=descale,
        v_descale=descale,
    )
    assert route_spy == ["optimized"]
    _check(out, torch.ones_like(out, dtype=torch.float32))


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_mfma"])
@pytest.mark.parametrize(
    "log2_max",
    [
        pytest.param(unified_attention_varlen.NREF_UNSET, id="on-the-marker"),
        pytest.param(5120.0, id="below-the-marker"),
    ],
)
def test_varlen_optimized_split_partition_on_the_softmax_sentinel(
    log2_max, kv, monkeypatch, route_spy
):
    """One partition of a split block holds the row maximum while the rest sit
    2048 log2 units under it. The reducer has to take that partition; reading
    it as empty loses the whole row.

    Each partition starts with no reference, so this is also where a reference
    derived in one partition has to survive the reducer's comparison with the
    others."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    # The shortest blocks of this prefill split several ways, over at least
    # 8192 keys each, so the head region falls wholly in their first partition.
    tokens, ctx, head = 8192, 16384, 1024
    q, k, v, out, cu, used, table, descale = _sentinel_inputs(kv, tokens, ctx, head)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", str(int(kv == "fp8_mfma")))
    release_flydsl_resources()
    _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=tokens,
        max_k=ctx,
        backend="flydsl",
        softmax_scale=log2_max / _LOG2E,
        k_descale=descale,
        v_descale=descale,
    )
    assert route_spy == ["optimized"]
    (workspace,) = [
        state["current"]
        for key, state in flydsl_ua._WORKSPACES.items()
        if key[2] == "varlen_optimized"
    ]
    blocks = tokens // unified_attention_varlen._QUERY_BLOCK
    counts = workspace["reduce_info"][: 2 * blocks].view(blocks, 2)[:, 1].tolist()
    assert max(counts) > 1, f"nothing split, so nothing is reduced: {set(counts)}"
    _check(out, torch.ones_like(out, dtype=torch.float32))


@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_mfma"])
@pytest.mark.parametrize(
    "log2_max",
    [
        pytest.param(unified_attention_varlen.NREF_UNSET, id="on-the-marker"),
        pytest.param(unified_attention_varlen.NREF_UNSET + 1.0, id="beside-the-marker"),
    ],
)
def test_varlen_optimized_rescaling_a_row_whose_reference_stays(
    log2_max, kv, monkeypatch, route_spy
):
    """A row rescaled over and over while its own maximum never moves must come
    out of every rescale with l and O weighted exactly as they went in. A row
    sitting on the marker is the case where the stored reference can repeat,
    and weighting the accumulators against the unresolved maximum instead would
    shrink them a little on each of hundreds of tiles."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    tokens, ctx = 4096, 32768
    q, k, v, out, cu, used, table, descale = _paired_sentinel_inputs(kv, tokens, ctx)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", str(int(kv == "fp8_mfma")))
    release_flydsl_resources()
    # The constant rows' raw logit is -4096, so this puts them at -log2_max.
    _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=tokens,
        max_k=ctx,
        backend="flydsl",
        softmax_scale=(log2_max / 4096.0) / _LOG2E,
        k_descale=descale,
        v_descale=descale,
    )
    assert route_spy == ["optimized"]
    # A constant row attends uniformly, so it averages the V it can see. Every
    # one of them sees the whole V=1 half, and causal masking decides the rest.
    seen = ctx - (tokens - 1 - torch.arange(0, tokens, 2, device=out.device))
    want = (ctx // 2) / seen.float()
    got = out[0::2].float()
    err = (got - want[:, None, None]).abs() / want[:, None, None]
    # Wide enough for bf16 to round the answer. A single mis-weighted rescale
    # falls under this bound; what it catches is their accumulation over the
    # cache's tiles, which is the only way the error becomes visible.
    assert err.max() < 1e-2, f"relative error {err.max():.3%}"


@pytest.mark.parametrize(
    "prefix,parts",
    # One 8192-query prefill: its shortest blocks (the tail) see prefix + 16..2048
    # keys, which is 24..31 plan tiles (3 tasks each) or 33..40 (4, the cap).
    [pytest.param(23 * 256, 3, id="3-way"), pytest.param(32 * 256, 4, id="4-way")],
)
@pytest.mark.parametrize("kv", ["bf16", "fp8", "fp8_mfma"])
def test_varlen_optimized_tail_reduction_matches_reference(
    prefix, parts, kv, monkeypatch, route_spy
):
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    qlen = 8192
    q, k, v, out, cu, used, table = _ragged_inputs((qlen,), (prefix + qlen,), 128)
    scales = {}
    if kv != "bf16":
        k, v, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
        k8, v8 = k, v
        scales = {"k_descale": k_descale, "v_descale": v_descale}
    # The opt-in variant reduces the same split blocks from an E4M3 numerator,
    # so it has to meet the plan the other two do and only its accuracy differs.
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", str(int(kv == "fp8_mfma")))
    release_flydsl_resources()
    _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl", **scales)
    assert route_spy == ["optimized"]
    if kv != "bf16":
        k, v = k_ref, v_ref

    # The plan's per-block task counts, longest block first.
    (workspace,) = [
        state["current"]
        for key, state in flydsl_ua._WORKSPACES.items()
        if key[2] == "varlen_optimized"
    ]
    blocks = qlen // unified_attention_varlen._QUERY_BLOCK
    counts = workspace["reduce_info"][: 2 * blocks].view(blocks, 2)[:, 1].tolist()
    uav = unified_attention_varlen
    tail = uav.TAIL_ROWS
    keys = [prefix + uav._QUERY_BLOCK * (i + 1) for i in range(blocks)]
    tiles = sorted((-(-n // 256) for n in keys), reverse=True)
    expected = [1] * (blocks - tail) + [
        max(1, min(t // uav.TAIL_MIN_PIECE, uav.TAIL_SPLIT)) for t in tiles[-tail:]
    ]
    assert counts == expected
    assert set(counts[-tail:]) == {parts}
    ref = _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu())
    if kv == "fp8_mfma":
        # E4M3 P bounds this variant by relative RMS, as elsewhere. The same
        # plan run with the flag off has to give a different answer, or an
        # ignored flag would satisfy the bound by never leaving the default.
        monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", "0")
        default = torch.empty_like(out)
        _call(
            q, k8, v8, default, cu, used, table, qlen=qlen, backend="flydsl", **scales
        )
        assert not torch.equal(out, default), "the E4M3 MFMA variant did not run"
        err = out.float() - ref
        assert err.norm() / ref.norm() < 6e-2 and err.abs().max() < 0.25
    else:
        # Every row here sees 8192 keys or more, which is exactly where an
        # omitted partition hides inside the default tolerance.
        _check(out, ref, seqused_k=used, cu_seqlens_q=cu)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
@pytest.mark.parametrize("set_current", [True, False], ids=["current", "cuda0-current"])
def test_routes_run_on_each_device_in_turn(set_current, route_spy):
    # The same geometries on cuda:0 then cuda:1 reuse each launcher, whether or
    # not the caller made the tensors' device current.
    cases = [
        ("uniform", lambda: _inputs((300, 4097), 64), {}),
        ("window", lambda: _inputs((300, 4097), 64), {"window_size": WINDOW}),
        ("varlen", lambda: _ragged_inputs((40, 1, 7), (16384, 4097, 2048), 64), {}),
    ]
    if all(
        torch.cuda.get_device_properties(i).multi_processor_count == 256
        for i in range(2)
    ):
        cases.append(("optimized", lambda: _ragged_inputs((8192,), (8192,), 128), {}))
    torch.cuda.set_device(0)
    for device in range(2):
        for route, make, kw in cases:
            route_spy.clear()
            with torch.cuda.device(device):
                q, k, v, out, cu, used, table = make()
            qlen = int((cu[1:] - cu[:-1]).max())
            with torch.cuda.device(device if set_current else 0):
                _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl", **kw)
            torch.cuda.synchronize(device)
            assert route_spy == [route]
            window = WINDOW[0] + 1 if "window_size" in kw else 0
            with torch.cuda.device(device):
                ref = _reference(
                    q, k, v, used, table, cu_seqlens_q=cu.cpu(), window=window
                )
            _check(out, ref)


def test_triton_only_arguments_route_to_triton(route_spy):
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    _call(q, k, v, out, cu, used, table, force_fp8_pv_on_fp4_kv_cache=True)
    assert route_spy == ["triton"]
    _check(out, _reference(q, k, v, used, table))
    with pytest.raises(RuntimeError, match="force_fp8_pv_on_fp4_kv_cache"):
        _call(
            q,
            k,
            v,
            out,
            cu,
            used,
            table,
            backend="flydsl",
            force_fp8_pv_on_fp4_kv_cache=True,
        )


def test_fake_tensors_decline_execution_but_remain_available_to_aot(
    monkeypatch,
):
    args = _fake_inputs()
    fallback_calls = []

    def fallback(*call_args, **_kwargs):
        fallback_calls.append(call_args)
        return call_args[3]

    monkeypatch.setattr(triton_ua, "unified_attention", fallback)
    assert _call(*args, max_k=300) is args[3]
    assert len(fallback_calls) == 1
    with pytest.raises(RuntimeError, match="FakeTensor.*AOT compile-only"):
        _call(*args, max_k=300, backend="flydsl")

    monkeypatch.setenv("COMPILE_ONLY", "1")
    assert (
        flydsl_ua.flydsl_decline_reason(
            *args[:5],
            QLEN,
            args[5],
            300,
            D**-0.5,
            True,
            (-1, -1),
            args[6],
            0,
            None,
            None,
            None,
        )
        is None
    )


@pytest.mark.parametrize("cu_num", [32, 128, 256])
def test_aot_contexts_cover_each_reducer_variant(cu_num):
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    # The launcher compiles exact counts up to 64, then powers of two up to the CUs.
    rounded = [*range(1, min(cu_num, 64) + 1), *(p for p in (128, 256) if p <= cu_num)]
    first = {128: 65, 256: 129}
    assert aot._partition_contexts(cu_num) == (
        *(256 * first.get(p, p) for p in rounded),
        4095,
        262144,
    )


def test_aot_jobs_keep_cu_specific_route_inputs():
    import argparse

    from aiter.aot.flydsl import unified_attention_bf16 as aot

    jobs = [
        job
        for cu in (64, 256)
        for job in aot.jobs_for_shape(128, 1, 127, "f32", D**-0.5, 32, cu_num=cu)
    ]
    assert {job["cu_num"] for job in jobs} == {64, 256}
    for job in jobs:
        assert f"_cu{job['cu_num']}_" in job["kernel_name"]
    parser = argparse.ArgumentParser()
    aot.configure(parser)
    assert parser.parse_args(["--cu-num", "32"]).cu_num == [32]
    with pytest.raises(SystemExit):
        parser.parse_args(["--cu-num", "0"])


@pytest.mark.parametrize("max_tokens", [32, 2048, 32768])
@pytest.mark.parametrize("window", [0, 127], ids=["full", "window"])
def test_aot_every_batch_size_is_reachable_under_a_narrow_token_budget(
    window, max_tokens
):
    """A serving engine hands over its whole metadata buffer even when it has
    fewer query tokens than rows; the surplus rows are empty. The query-block
    map is compiled per row count, so a batch size that produced no point at
    all would leave that kernel missing from the cache for every batch of that
    size, whatever the deployment's token budget.

    Full attention and sliding window build their varlen job lists by
    different routes, so this reads the jobs each one publishes rather than
    the point generator they share.
    """
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    jobs = aot.jobs_for_shape(128, 1, window, None, D**-0.5, max_tokens, cu_num=256)
    varlen = [job for job in jobs if job["route"] == "varlen"]
    points = [point for job in varlen for point in aot._job_points(job)]
    assert {p[0] for p in points} == set(aot._batches(1, dense=False, cu_num=256))
    # Rows beyond the budget are empty, which still leaves one query each.
    assert all(1 <= p[2] <= p[1] for p in points)


def test_aot_fp8_kv_shapes_get_their_own_jobs():
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    assert aot.parse_shape("128:1:127:f32:fp8") == (128, 1, 127, "f32", "fp8")
    assert aot.parse_shape("64:1") == (64, 1, 0, None, "bf16")
    with pytest.raises(ValueError):
        aot.parse_shape("64:1:0:none:int8")
    bf16 = aot.jobs_for_shape(128, 1, 0, None, D**-0.5, 32)
    fp8 = aot.jobs_for_shape(128, 1, 0, None, D**-0.5, 32, kv="fp8")
    assert len(fp8) == len(bf16)
    assert all(job["kv"] == "fp8" and "_kvfp8_" in job["kernel_name"] for job in fp8)
    names = {job["kernel_name"] for job in bf16}
    assert names.isdisjoint(job["kernel_name"] for job in fp8)
    kv_dtypes = {shape[4] for shape in aot.DEFAULT_SHAPES["mimo_v2"]}
    assert kv_dtypes == {"bf16", "fp8"}


def test_aot_fp8_mfma_is_requestable_but_not_prebuilt():
    """The E4M3-MFMA kernel is a distinct build, so it needs its own jobs; it
    stays out of DEFAULT_SHAPES because the variant is opt-in at run time."""
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    assert aot.parse_shape("128:1:0:none:fp8_mfma") == (128, 1, 0, None, "fp8_mfma")
    assert "fp8_mfma" not in {s[4] for s in aot.DEFAULT_SHAPES["mimo_v2"]}
    # The native-MFMA kernel exists only on the optimized varlen route, and
    # that route needs a batch big enough to fill the machine, so a token
    # budget has to be realistic or these jobs cover the opt-in name without
    # ever building the kernel it is for.
    budget = aot.DEFAULT_MAX_TOKENS
    fp8 = aot.jobs_for_shape(128, 1, 0, None, D**-0.5, budget, cu_num=256, kv="fp8")
    mfma = aot.jobs_for_shape(
        128, 1, 0, None, D**-0.5, budget, cu_num=256, kv="fp8_mfma"
    )
    assert len(mfma) == len(fp8)
    assert {j["kernel_name"] for j in mfma}.isdisjoint(j["kernel_name"] for j in fp8)
    assert all(j["kv"] == "fp8_mfma" for j in mfma)
    varlen = [j["tokens"] for j in mfma if j["route"] == "varlen"]
    assert max(varlen) >= 256 * unified_attention_varlen._QUERY_BLOCK


def test_aot_shape_models_the_compute_mode_apart_from_the_cache_dtype():
    """``fp8_mfma`` is the FP8 cache plus a compute mode, not a third cache
    dtype: the replay picks its tensors from the dtype and the flag from the
    mode."""
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    assert aot._KV_MODES["bf16"] == ("bf16", False)
    assert aot._KV_MODES["fp8"] == ("fp8", False)
    assert aot._KV_MODES["fp8_mfma"] == ("fp8", True)
    # Both FP8 spellings build from the same cache dtype.
    assert aot._KV_MODES["fp8_mfma"][0] == aot._KV_MODES["fp8"][0]


def test_aot_shape_declines_surplus_fields_and_unreachable_modes():
    """A shape string that cannot mean what it says is refused rather than
    trimmed: the mode only reaches a kernel through the optimized varlen route,
    so asking for it on a page or geometry that cannot select that route would
    build the ordinary kernel under an opt-in name."""
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    with pytest.raises(ValueError, match="fields"):
        aot.parse_shape("128:1:0:none:fp8:extra")
    with pytest.raises(ValueError, match="optimized varlen route"):
        aot.parse_shape("64:1:0:none:fp8_mfma")
    with pytest.raises(ValueError, match="optimized varlen route"):
        aot.parse_shape("128:2:0:none:fp8_mfma")
    with pytest.raises(ValueError, match="optimized varlen route"):
        aot.parse_shape("128:1:127:f32:fp8_mfma")
    # Full attention with a sink builds no varlen jobs at all, so it cannot
    # reach the route either, geometry notwithstanding.
    with pytest.raises(ValueError, match="optimized varlen route"):
        aot.parse_shape("128:1:0:f32:fp8_mfma")
    # The reachable one still parses, and page 64 is fine without the mode.
    assert aot.parse_shape("128:1:0:none:fp8_mfma")[4] == "fp8_mfma"
    assert aot.parse_shape("64:1:0:none:fp8")[4] == "fp8"


def test_aot_native_fp8_shape_needs_a_cu_count_that_takes_the_route():
    """The geometry is only half of what selects the route: a CU count it is
    not taken on would build the ordinary kernel under the opt-in name, and the
    build would report success having shipped no native executable."""
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    native = aot.parse_shape("128:1:0:none:fp8_mfma")
    default = aot.parse_shape("128:1:0:none:fp8")
    with pytest.raises(ValueError, match="only on 256 CUs"):
        aot._check_native_cu_nums([native], (128,))
    aot._check_native_cu_nums([native], (128, 256))
    # Nothing to refuse when no shape asks for the mode.
    aot._check_native_cu_nums([default], (128,))


@pytest.mark.parametrize("ambient", [None, "0", "1"])
def test_aot_pins_the_fp8_mfma_flag_to_each_job(monkeypatch, ambient):
    """A replay runs at its job's precision whatever the process inherited, and
    leaves the environment as it found it: worker processes run jobs of mixed
    ``kv`` in one interpreter, and a prebuild may be started with the flag set."""
    from aiter.aot.flydsl import unified_attention_bf16 as aot

    if ambient is None:
        monkeypatch.delenv(aot._FP8_MFMA_ENV, raising=False)
    else:
        monkeypatch.setenv(aot._FP8_MFMA_ENV, ambient)
    for enabled in (False, True, False):
        with aot._fp8_mfma_env(enabled):
            assert flydsl_ua._fp8_mfma_enabled() is enabled
    assert os.environ.get(aot._FP8_MFMA_ENV) == ambient


# Compares a varlen FP8 job's launch identities with and without the native
# flag exported. Run as a child: a dry run leaves a simulated CU count and
# fake-tensor workspaces behind, which the rest of this file would then read.
_AOT_IDENTITY_CHILD = """
import os
from aiter.aot.flydsl import unified_attention_bf16 as aot
from aiter.aot.flydsl.dry_run import dry_run
from aiter.aot.flydsl.replay import identified_kernels

D = 192


def varlen_job(kv):
    jobs = aot.jobs_for_shape(128, 1, 0, None, D**-0.5, 8192, cu_num=256, kv=kv)
    jobs = [job for job in jobs if job["kernel_name"].endswith("_varlen")]
    # The largest token count, the one that reaches the specialization.
    return max(jobs, key=lambda job: aot._job_points(job)[job["m"]][1])


def identities(job, ambient):
    os.environ.pop(aot._FP8_MFMA_ENV, None)
    if ambient is not None:
        os.environ[aot._FP8_MFMA_ENV] = ambient
    with dry_run("gfx950", 256, python_ops=True), identified_kernels() as seen:
        aot.replay(job)
    return frozenset(seen)


fp8 = varlen_job("fp8")
default, inherited = identities(fp8, None), identities(fp8, "1")
opt_in = identities(varlen_job("fp8_mfma"), None)
print("built", bool(default), flush=True)
print("native_differs", default != opt_in, flush=True)
print("ambient_ignored", inherited == default, flush=True)
"""


def test_aot_fp8_job_builds_the_default_kernel_under_an_exported_flag(tmp_path):
    """The varlen job's launch identities are the job's own. With the flag
    exported they would otherwise be the E4M3-MFMA ones, and a prebuild would
    ship no default optimized executable for a worker that runs without it."""
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, "-c", _AOT_IDENTITY_CHILD],
        capture_output=True,
        text=True,
        env=dict(
            os.environ,
            HOME=str(tmp_path),
            FLYDSL_RUNTIME_CACHE_DIR=str(tmp_path / "runtime"),
            # A prebuild runs on hosts without one, and so does this.
            HIP_VISIBLE_DEVICES="",
            CUDA_VISIBLE_DEVICES="",
        ),
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    verdicts = dict(
        line.split() for line in done.stdout.splitlines() if line.count(" ") == 1
    )
    assert verdicts == {
        "built": "True",
        "native_differs": "True",
        "ambient_ignored": "True",
    }, done.stdout


def test_fp8_mfma_flag_is_confined_to_the_optimized_route(monkeypatch, route_spy):
    """The flag reaches only the optimized varlen specialization, so a shape
    that takes another route keeps the exact widening whatever it is set to."""
    q, k, v, out, cu, used, table = _inputs((300, 129, 4097, 64), 64)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    scales = {"k_descale": k_descale, "v_descale": v_descale}
    exact = torch.empty_like(out)
    _call(q, k8, v8, exact, cu, used, table, backend="flydsl", **scales)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", "1")
    _call(q, k8, v8, out, cu, used, table, backend="flydsl", **scales)
    assert route_spy == ["uniform", "uniform"]
    assert torch.equal(out, exact)
    _check(out, _reference(q, k_ref, v_ref, used, table))


def test_disabled_by_environment(monkeypatch, route_spy):
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL", "0")
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    _call(q, k, v, out, cu, used, table)
    assert route_spy == ["triton"]


@pytest.mark.parametrize("page", [64, 128])
def test_graph_replay_follows_new_lengths(page):
    capacity = (16384, 4097, 129, 8)
    q, k, v, out, cu, used, table = _inputs(capacity, page)
    max_k = max(capacity)
    stream = torch.cuda.Stream()

    def call():
        _call(q, k, v, out, cu, used, table, max_k=max_k, backend="flydsl")

    with torch.cuda.stream(stream):
        call()  # Uncaptured warmup allocates the workspace on this stream.
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    for lengths in ((16384, 4097, 129, 8), (8, 16384, 300, 2048), (12000,) * 4):
        used.copy_(torch.tensor(lengths, dtype=torch.int32))
        q.normal_()
        out.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        _check(out, _reference(q, k, v, used, table), seqused_k=used, cu_seqlens_q=cu)


@pytest.mark.parametrize(
    "hkv,qlen,lengths",
    [
        # 512 slots and up to 512 live tasks: twice the CUs.
        pytest.param(1, 4, (16384, 4097, 129, 8) * 16, id="hkv1"),
        # 171 slots per KV head: the last CTA's second slot is past the plan.
        pytest.param(3, 2, (8192, 300, 4097, 64, 2049) * 8, id="hkv3-odd"),
    ],
)
def test_paired_graph_replay_follows_new_lengths(
    hkv, qlen, lengths, monkeypatch, route_spy
):
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the task estimate is sized for 256 CUs")
    capacity = flydsl_ua._plan_capacity(len(lengths), hkv, 256)
    assert capacity % 2 == (hkv == 3)
    paired = []
    compile_launch = pingpong.compile_pa_decode_pingpong

    def spy(**kw):
        paired.append(kw.get("pair_ctas", False))
        return compile_launch.lazy(**kw)

    spy.lazy = spy

    monkeypatch.setattr(pingpong, "compile_pa_decode_pingpong", spy)
    q, k, v, out, cu, used, table = _inputs(lengths, 128, qlen=qlen, hkv=hkv)
    max_k = max(lengths)
    stream = torch.cuda.Stream()

    def call():
        _call(q, k, v, out, cu, used, table, qlen=qlen, max_k=max_k, backend="flydsl")

    with torch.cuda.stream(stream):
        call()
    stream.synchronize()
    _check(out, _reference(q, k, v, used, table, qlen))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    assert route_spy == ["uniform", "uniform"] and paired == [True, True]
    # Mixed slots, then every adjacent pair fused, then none.
    for replay in (lengths[::-1], (max_k,) * len(lengths), (8,) * len(lengths)):
        used.copy_(torch.tensor(replay, dtype=torch.int32))
        q.normal_()
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check(out, _reference(q, k, v, used, table, qlen))


def test_cold_capture_raises_for_explicit_flydsl():
    release_flydsl_resources()
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with (
        pytest.raises(RuntimeError, match="uncaptured warmup"),
        torch.cuda.graph(graph, stream=stream),
    ):
        _call(q, k, v, out, cu, used, table, max_k=300, backend="flydsl")


@pytest.mark.parametrize("route", ["uniform", "window", "varlen"])
def test_cold_auto_capture_falls_back_to_warmed_triton(route, route_spy):
    release_flydsl_resources()
    # The uniform window route has no workspace, so it captures cold.
    query_lengths = (QLEN, QLEN) if route == "uniform" else (40, 1)
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, (4097, 300), 64)
    kw = {"qlen": max(query_lengths), "max_k": 4097}
    if route == "window":
        kw["window_size"] = WINDOW
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Warm only the fallback: FlyDSL must decline allocation in capture.
        _call(q, k, v, out, cu, used, table, backend="triton", **kw)
        out.fill_(float("nan"))
    stream.synchronize()
    route_spy.clear()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call(q, k, v, out, cu, used, table, **kw)
    assert route_spy == [route, "triton"]
    graph.replay()
    torch.cuda.synchronize()
    window = WINDOW[0] + 1 if route == "window" else 0
    ref = _reference(q, k, v, used, table, cu_seqlens_q=cu.cpu(), window=window)
    _check(out, ref)


def test_workspace_growth_pins_earlier_graph_buffers():
    release_flydsl_resources()
    small = _inputs((4097, 300, 129), 64, qlen=1)
    large = _inputs((4097, 300, 129, 64) * 16, 64, qlen=1)
    stream = torch.cuda.Stream()

    with torch.cuda.stream(stream):
        _call(*small, qlen=1, max_k=4097, backend="flydsl")
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _call(*small, qlen=1, max_k=4097, backend="flydsl")
    with torch.cuda.stream(stream):
        _call(*large, qlen=1, max_k=4097, backend="flydsl")
    stream.synchronize()

    (state,) = [
        state for key, state in flydsl_ua._WORKSPACES.items() if key[2] == "uniform_1"
    ]
    assert len(state["pinned"]) == 1
    small[3].fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    _check(small[3], _reference(small[0], small[1], small[2], small[5], small[6], 1))


@pytest.mark.parametrize("page", [64, 128])
def test_ragged_graph_replay_follows_new_offsets(page):
    query_lengths, lengths = (40, 1, 300, 7), (16384, 4097, 300, 2048)
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, page)
    max_k = max(lengths)
    stream = torch.cuda.Stream()

    def call():
        _call(q, k, v, out, cu, used, table, qlen=300, max_k=max_k, backend="flydsl")

    with torch.cuda.stream(stream):
        call()  # Uncaptured warmup allocates the workspace on this stream.
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    # Same token count, new split and lengths; each length covers its queries.
    for split, kv in (
        ((40, 1, 300, 7), (16384, 4097, 300, 2048)),
        ((1, 1, 1, 345), (8, 16384, 300, 2048)),
        ((100, 100, 100, 48), (12000, 100, 5000, 48)),
    ):
        offsets = torch.tensor((0, *split), dtype=torch.int32).cumsum(0)
        cu.copy_(offsets.int())
        used.copy_(torch.tensor(kv, dtype=torch.int32))
        q.normal_()
        out.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        _check(
            out,
            _reference(q, k, v, used, table, cu_seqlens_q=offsets),
            seqused_k=used,
            cu_seqlens_q=offsets,
        )


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
def test_varlen_optimized_graph_replay_follows_new_lengths(kv, route_spy):
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    qlen = 8192
    # The block table holds 2 * qlen tokens.
    q, k, v, out, cu, used, table = _inputs((2 * qlen,), 128, qlen=qlen)
    k_cache, v_cache, scales = k, v, {}
    if kv == "fp8":
        k_cache, v_cache, k_descale, v_descale, k, v = _fp8_kv(k, v)
        scales = {"k_descale": k_descale, "v_descale": v_descale}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def call():
        _call(
            q,
            k_cache,
            v_cache,
            out,
            cu,
            used,
            table,
            qlen=qlen,
            max_k=2 * qlen,
            backend="flydsl",
            **scales,
        )

    with torch.cuda.stream(stream):
        call()  # An 8192-key prefix: every tail block splits four ways.
    stream.synchronize()
    _check(out, _reference(q, k, v, used, table, qlen))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    assert route_spy == ["optimized", "optimized"]
    for context in (2 * qlen, qlen, qlen + 4000):
        used.fill_(context)
        q.normal_()
        out.fill_(float("nan"))
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        _check(out, _reference(q, k, v, used, table, qlen))


# --- FP8 (e4m3) KV cache --------------------------------------------------------

FP8_K_SCALE, FP8_V_SCALE = 0.37, 1.9


def _fp8_code(value, scale):
    """The E4M3 byte ``_fp8_kv`` stores for ``value`` quantized at ``scale``."""
    quantized = torch.tensor([value / scale]).to(torch.float8_e4m3fn)
    return int(quantized.view(torch.uint8).item())


def _fp8_kv(k, v, k_scale=FP8_K_SCALE, v_scale=FP8_V_SCALE):
    """(k8, v8, k_descale, v_descale, k_ref, v_ref): the cache quantized with
    per-tensor scales, vLLM-style [1] descales, and the FP32 cache it encodes."""
    k8 = (k.float() / k_scale).to(torch.float8_e4m3fn)
    v8 = (v.float() / v_scale).to(torch.float8_e4m3fn)
    k_descale = torch.tensor([k_scale], device=k.device)
    v_descale = torch.tensor([v_scale], device=v.device)
    return k8, v8, k_descale, v_descale, k8.float() * k_scale, v8.float() * v_scale


# (query lengths, KV lengths, route): the routes an FP8 cache takes.
FP8_CASES = {
    "uniform-q8-b16-54k": ((8,) * 16, (54000,) * 16, "uniform"),
    "uniform-q1-skewed": ((1,) * 15, SKEWED, "uniform"),
    "uniform-q2": ((2,) * 8, (300, 129, 4097, 64) * 2, "uniform"),
    "uniform-q4": ((4,) * 8, (300, 129, 4097, 64) * 2, "uniform"),
    "uniform-q8-above-512": ((8,) * 600, (300, 129, 700, 64) * 150, "uniform_varlen"),
    "mixed-decode": RAGGED["mixed-decode"] + ("varlen",),
    "ragged-mtp": RAGGED["ragged-mtp"] + ("varlen",),
    # Page 128 takes the optimized varlen kernel (on 256 CUs).
    "prefill-8k": ((8192,), (8192,), {64: "varlen", 128: "optimized"}),
    "mixed-prefill": (
        (2048,) * 8 + (1,) * 56,
        (4096,) * 8 + (6000,) * 56,
        {64: "varlen", 128: "optimized"},
    ),
}


def _q_outlier_inputs(outlier, small=2.0**-13, tokens=4096, ctx=8192, page=128):
    """A cache whose keys alternate sign by token with matching values, read by
    queries of one large channel and 191 small ones. The large channel meets a
    zero key channel, so it carries no signal and only sets Q's row scale; every
    row's exact answer is ``tanh(191 * small * 448 / sqrt(D))``, near 0.637."""
    dev = "cuda"
    pages = ctx // page
    q = torch.full((tokens, HQ * HKV, D), small, device=dev, dtype=torch.bfloat16)
    q[:, :, 0] = outlier
    sign = torch.where(torch.arange(pages * page, device=dev) % 2 == 0, 1.0, -1.0)
    sign = sign.view(pages, page, 1, 1)
    k = torch.full((pages, page, HKV, D), 448.0, device=dev) * sign
    k[:, :, :, 0] = 0.0
    v = torch.ones(pages, page, HKV, DV, device=dev) * sign
    # Page 0 is never referenced by a live token.
    k = torch.cat([torch.zeros_like(k[:1]), k])
    v = torch.cat([torch.zeros_like(v[:1]), v])
    table = torch.arange(1, pages + 1, dtype=torch.int32, device=dev).view(1, pages)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=dev)
    used = torch.tensor([ctx], dtype=torch.int32, device=dev)
    return q, k, v, table, cu, used


@pytest.mark.parametrize(
    "exponent,optimized_is_exact",
    [pytest.param(12, True, id="in-range"), pytest.param(19, False, id="out-of-range")],
)
def test_optimized_fp8_qk_is_bounded_by_q_dynamic_range(
    exponent, optimized_is_exact, monkeypatch, route_spy
):
    """The optimized route quantizes Q to two E4M3 terms, which add mantissa and
    not exponent range: a row's components below about ``absmax * 2**-18`` reach
    neither term. At a per-row dynamic range of 2**12 that costs nothing, and
    past 2**19 every logit collapses to the same value. The widening routes read
    the same cache with Q in BF16, so they are accurate at both ends. This pins
    the contract the module documents; a kernel that widened K, or scaled the
    residual separately, would make the out-of-range case pass and should update
    that text."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    small = 2.0**-13
    q, k, v, table, cu, used = _q_outlier_inputs(small * 2.0**exponent, small=small)
    descale = torch.ones(1, device="cuda")
    k8, v8 = (t.to(torch.float8_e4m3fn) for t in (k, v))
    ref = _reference(
        q, k8.float(), v8.float(), used, table, qlen=q.shape[0], cu_seqlens_q=cu.cpu()
    )
    scale = ref.pow(2).mean().sqrt()

    def rel_rms(enabled):
        out = torch.full_like(ref, float("nan")).bfloat16()
        monkeypatch.setenv(
            "AITER_UNIFIED_ATTN_FLYDSL_VARLEN_OPTIMIZED", "1" if enabled else "0"
        )
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            qlen=q.shape[0],
            backend="flydsl",
            k_descale=descale,
            v_descale=descale,
        )
        return ((out.float() - ref).pow(2).mean().sqrt() / scale).item()

    optimized, widened = rel_rms(True), rel_rms(False)
    assert route_spy == ["optimized", "varlen"]
    assert widened < 0.01
    assert (optimized < 0.01) is optimized_is_exact
    if not optimized_is_exact:
        # Every logit collapses to the same value, so the signed values cancel.
        assert optimized > 0.9


def test_native_fp8_pv_drops_a_sharp_row_s_tail(monkeypatch, route_spy):
    """``fp8_mfma`` casts P to E4M3 with no per-row scale, so a probability
    below about 2**-10 of its row's peak reaches the numerator as zero while
    the FP32 denominator keeps it. Here the peak's value is zero and every
    other value is one, so all the mass is in a tail 8 nats down: the flag
    returns an empty row and the default FP8 route does not. This pins the
    limitation the module documents, and should be updated by a kernel that
    lifts P into E4M3's range."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    tokens, ctx, page = 4096, 8192, 128
    pages = ctx // page
    dev = "cuda"
    q = torch.zeros(tokens, HQ * HKV, D, device=dev, dtype=torch.bfloat16)
    q[:, :, 0] = 1.0
    k = torch.zeros(pages, page, HKV, D, device=dev)
    v = torch.ones(pages, page, HKV, DV, device=dev)
    # 112 / sqrt(192) is 8.08 nats, and 112 is exact in E4M3.
    k[0, 0, :, 0] = 112.0
    v[0, 0] = 0.0
    k = torch.cat([torch.zeros_like(k[:1]), k])
    v = torch.cat([torch.zeros_like(v[:1]), v])
    table = torch.arange(1, pages + 1, dtype=torch.int32, device=dev).view(1, pages)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device=dev)
    used = torch.tensor([ctx], dtype=torch.int32, device=dev)
    descale = torch.ones(1, device=dev)
    k8, v8 = (t.to(torch.float8_e4m3fn) for t in (k, v))
    ref = _reference(
        q, k8.float(), v8.float(), used, table, qlen=tokens, cu_seqlens_q=cu.cpu()
    )
    scale = ref.pow(2).mean().sqrt()

    def rel_rms(mfma):
        out = torch.full_like(ref, float("nan")).bfloat16()
        monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", "1" if mfma else "0")
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            qlen=tokens,
            backend="flydsl",
            k_descale=descale,
            v_descale=descale,
        )
        return ((out.float() - ref).pow(2).mean().sqrt() / scale).item()

    assert rel_rms(False) < 0.01
    assert rel_rms(True) > 0.5
    assert route_spy == ["optimized", "optimized"]


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("case", list(FP8_CASES), ids=list(FP8_CASES))
def test_fp8_kv_matches_reference(page, case, route_spy):
    query_lengths, lengths, route = FP8_CASES[case]
    if isinstance(route, dict):
        route = route[page]
        cus = torch.cuda.get_device_properties(0).multi_processor_count
        if route == "optimized" and cus != 256:
            route = "varlen"
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, page)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    del k, v
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=max(query_lengths),
        backend="flydsl",
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == [route]
    ref = _reference(q, k_ref, v_ref, used, table, cu_seqlens_q=cu.cpu())
    _check(out, ref, seqused_k=used, cu_seqlens_q=cu)


@pytest.mark.parametrize("page", [64, 128])
def test_fp8_kv_last_partition_carries_a_distinct_value(page, route_spy):
    """A deterministic cell: the answer is one exact number and a dropped
    partition is not near it.

    The random long-context cases bound error against an FP32 reference, which
    an omitted final partition can slip under. Here every key is identical, so
    the weights are uniform, and only the final 256 keys hold a different
    value: the exact answer is ``1 + 256/ctx``, and losing that partition gives
    exactly 1. Both scales are powers of two and every value is an E4M3
    integer, so the quantization is exact and the number is the kernel's alone.
    """
    ctx, batch, part = 16384, 4, 256
    dev = "cuda"
    pages_per_seq = ctx // page
    num_pages = batch * pages_per_seq + 1
    k = torch.zeros(num_pages, page, HKV, D, device=dev)
    k[:, :, :, 0] = 8.0
    v = torch.ones(num_pages, page, HKV, DV, device=dev)
    table = (1 + torch.arange(num_pages - 1, device=dev, dtype=torch.int32)).reshape(
        batch, pages_per_seq
    )
    # The last ``part`` keys of every sequence, in the pages its table ends on.
    tail = table[:, -(part // page) :].reshape(-1).long()
    v[tail] = 2.0
    q = torch.zeros(batch, HQ * HKV, D, device=dev).bfloat16()
    q[:, :, 0] = 1.0
    out = torch.full((batch, HQ * HKV, DV), float("nan"), device=dev).bfloat16()
    cu = torch.arange(batch + 1, dtype=torch.int32, device=dev)
    used = torch.full((batch,), ctx, dtype=torch.int32, device=dev)
    k8, v8, k_descale, v_descale, _, _ = _fp8_kv(k, v, 0.5, 0.25)
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=1,
        backend="flydsl",
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == ["uniform"]
    exact = 1.0 + part / ctx
    torch.testing.assert_close(
        out.float(), torch.full_like(out, exact, dtype=torch.float32), atol=2e-3, rtol=0
    )


def test_fp8_kv_graph_replay_follows_new_descales(route_spy):
    """Descales are device tensors, so a replay has to read the current values.

    A capture that folded them into the launch as host scalars would replay the
    captured pair; both scales here are non-unit and differ between the two
    runs, so neither a frozen scale nor a dropped one lands on the reference.
    """
    lengths = (16384, 4097, 300, 2048)
    q, k, v, out, cu, used, table = _inputs(lengths, 64, qlen=1)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    max_k = max(lengths)
    stream = torch.cuda.Stream()

    def call():
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            qlen=1,
            max_k=max_k,
            backend="flydsl",
            k_descale=k_descale,
            v_descale=v_descale,
        )

    # The inputs were filled on the current stream; the warmup has to wait for
    # them or it can capture a launch over buffers that are not written yet.
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()  # Uncaptured warmup, as the other replay tests do.
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    assert route_spy == ["uniform", "uniform"]

    for k_scale, v_scale in ((FP8_K_SCALE, FP8_V_SCALE), (2.3, 0.11)):
        # Requantize in place: the graph holds these exact buffers.
        new_k8, new_v8, nk, nv, k_ref, v_ref = _fp8_kv(k, v, k_scale, v_scale)
        k8.copy_(new_k8)
        v8.copy_(new_v8)
        k_descale.copy_(nk)
        v_descale.copy_(nv)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        _check(
            out,
            _reference(q, k_ref, v_ref, used, table, 1),
            seqused_k=used,
            cu_seqlens_q=cu,
        )


def test_fp8_kv_alternating_window_layers_keep_their_own_scales(route_spy):
    """A MiMo-style stack: full and sliding-window layers in turn, each with its
    own cache and its own descale pair.

    The per-layer tests each run one call into a fresh process state. Here the
    layers run back to back as a model would, so a descale or workspace carried
    from the previous layer would show up as the wrong layer's answer rather
    than as a crash. Layer 0's scales are deliberately the ones layer 2 does
    not use, so a stale pair cannot coincide with the right one.
    """
    lengths = (4097, 129, 300, 64)
    q, k, v, out, cu, used, table = _inputs(lengths, 64, qlen=1)
    layers = [
        ((-1, -1), 0.37, 1.9),
        (WINDOW, 2.3, 0.11),
        ((-1, -1), 0.9, 0.5),
        (WINDOW, 0.37, 1.9),
    ]
    for window, k_scale, v_scale in layers:
        k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v, k_scale, v_scale)
        out.fill_(float("nan"))
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            qlen=1,
            backend="flydsl",
            window_size=window,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        _check(
            out,
            _reference(
                q,
                k_ref,
                v_ref,
                used,
                table,
                1,
                window=WINDOW[0] + 1 if window != (-1, -1) else 0,
            ),
        )
    assert route_spy == ["uniform", "window", "uniform", "window"]


def test_fp8_kv_accepts_the_strides_a_framework_passes(route_spy):
    """Q arrives as a slice of a fused QKV projection, not as its own tensor.

    Every other case here builds Q contiguous, so its row stride happens to be
    ``heads * D``. In a server it is the projection's row, wider than Q by the
    K and V heads beside it, and the cache is the one tensor that is genuinely
    contiguous. The strides are asserted rather than assumed so this keeps
    testing the layout it is named for if the helpers change.
    """
    lengths = (4097, 129, 300, 64)
    q, k, v, out, cu, used, table = _inputs(lengths, 64, qlen=1)
    heads = q.shape[1]
    qkv = torch.randn(q.shape[0], heads + 2 * HKV, D, device=q.device).bfloat16()
    qkv[:, :heads] = q
    q = qkv[:, :heads]
    assert q.stride() == ((heads + 2 * HKV) * D, D, 1) and not q.is_contiguous()
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    assert k8.is_contiguous() and k8.stride() == (64 * HKV * D, HKV * D, D, 1)
    assert cu.dtype == torch.int32 and used.dtype == torch.int32
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=1,
        backend="flydsl",
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == ["uniform"]
    _check(out, _reference(q, k_ref, v_ref, used, table, 1))


def test_fp8_kv_reaches_flydsl_through_the_public_auto_path(route_spy):
    """What a framework actually calls: no ``backend``, so the dispatcher picks.

    The FP8 correctness cases all pass ``backend="flydsl"``, which proves the
    kernel is right but not that production reaches it. The descale pair is the
    part at risk, since a BF16 cache with descales is declined outright.
    """
    q, k, v, out, cu, used, table = _inputs((4097, 129, 300, 64), 64)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    del k, v
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == ["uniform"]
    _check(out, _reference(q, k_ref, v_ref, used, table))


def test_fp8_kv_declined_by_page_size_falls_back_on_the_auto_path(route_spy):
    """A decline has to reach Triton with the cache and descales intact.

    Page 16 is unsupported for either cache dtype, so FlyDSL refuses and the
    dispatcher hands the FP8 tensors and their descales to Triton. A fallback
    that dropped the descales would answer with the quantized cache read as if
    it were already dequantized, which the reference below rules out.
    """
    q, k, v, out, cu, used, table = _inputs((300, 129, 64), 64)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    del k, v
    split = k8.shape[1] // 16
    k16 = k8.reshape(-1, 16, *k8.shape[2:])
    v16 = v8.reshape(-1, 16, *v8.shape[2:])
    table16 = (
        table[:, :, None] * split + torch.arange(split, device=table.device)
    ).reshape(table.shape[0], -1)
    table16 = table16.int().contiguous()
    scales = {"k_descale": k_descale, "v_descale": v_descale}
    with pytest.raises(RuntimeError, match="page size"):
        _call(q, k16, v16, out, cu, used, table16, backend="flydsl", **scales)
    assert route_spy == []
    _call(q, k16, v16, out, cu, used, table16, **scales)
    assert route_spy == ["triton"]
    _check(out, _reference(q, k_ref, v_ref, used, table))


@pytest.mark.parametrize(
    "window", [pytest.param((-1, -1), id="full"), pytest.param(WINDOW, id="window")]
)
def test_fp8_kv_two_kv_heads_reads_each_head_s_own_cache(window, route_spy):
    """An FP8 row is half a BF16 one, so a head's offset into a page is too.

    The other two-KV-head tests read a BF16 cache, where the head stride is the
    one the generic routes were written against. The check below is only worth
    anything if it can tell the heads apart, so it also evaluates the reference
    with the two KV heads exchanged and requires that it fails: a kernel that
    halved the wrong term would land there rather than nowhere in particular.
    """
    query_lengths, lengths = (40, 1, 300, 7), (16384, 4097, 300, 2048)
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, 64, hkv=2)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    del k, v
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=max(query_lengths),
        backend="flydsl",
        window_size=window,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == ["window" if window != (-1, -1) else "varlen"]
    ref_kw = {
        "cu_seqlens_q": cu.cpu(),
        "window": WINDOW[0] + 1 if window != (-1, -1) else 0,
    }
    # Full attention reaches rows that see 8192+ keys, where the default
    # tolerance would absorb an omitted partition; a window never does.
    long_rows = {"seqused_k": used, "cu_seqlens_q": cu} if window == (-1, -1) else {}
    _check(out, _reference(q, k_ref, v_ref, used, table, **ref_kw), **long_rows)
    swapped = _reference(q, k_ref.flip(2), v_ref.flip(2), used, table, **ref_kw)
    with pytest.raises(AssertionError):
        _check(out, swapped)


@pytest.mark.parametrize(
    "query_lengths,lengths",
    [
        pytest.param((8192,), (8192,), id="prefill-8k"),
        # The mixed prefill shape is not repeated here: the default FP8 route
        # already covers it in FP8_CASES, and what this test adds over that is
        # the opt-in variant, which the two cells below exercise where the
        # route is newest rather than on a third random shape.
        # A capacity estimate inside the band the specialization takes rather
        # than above it, as in test_varlen_optimized_covers_one_task_per_cu:
        # the opt-in variant has to be right where the route is newest.
        pytest.param((8,) * 4 + (7918,), (8000,) * 5, id="band-chunk-with-decodes"),
    ],
)
def test_varlen_optimized_fp8_mfma_matches_reference(
    query_lengths, lengths, monkeypatch, route_spy
):
    """The opt-in E4M3 MFMA variant: Q and P in E4M3 put its error outside an
    elementwise bound, so compare it to the FP32 reference by relative RMS and
    max absolute error instead."""
    if torch.cuda.get_device_properties(0).multi_processor_count != 256:
        pytest.skip("the optimized varlen kernel runs on 256-CU parts")
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, 128)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    del k, v
    args = (q, k8, v8)
    kwargs = {
        "qlen": max(query_lengths),
        "backend": "flydsl",
        "k_descale": k_descale,
        "v_descale": v_descale,
    }
    exact = torch.empty_like(out)
    _call(*args, exact, cu, used, table, **kwargs)
    monkeypatch.setenv("AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA", "1")
    _call(*args, out, cu, used, table, **kwargs)
    assert route_spy == ["optimized", "optimized"]
    ref = _reference(q, k_ref, v_ref, used, table, cu_seqlens_q=cu.cpu())
    err = out.float() - ref
    assert not torch.equal(out, exact), "the E4M3 MFMA variant did not run"
    assert err.norm() / ref.norm() < 6e-2
    assert err.abs().max() < 0.25


# The window route compiles on page size and sink dtype, so those axes earn a
# cell each; the query shape only changes masking. Crossing all three repeated
# the same kernel on different data, and left the sink dtypes the BF16-cache
# window test covers (fp32, bf16, fp16) untested against an FP8 cache.
@pytest.mark.parametrize(
    "page,sinks,query_lengths,lengths",
    [
        pytest.param(
            64, None, (8,) * 16, (54000,) * 16, id="p64-no-sinks-uniform-q8-b16-54k"
        ),
        pytest.param(
            128,
            torch.float32,
            (8,) * 16,
            (54000,) * 16,
            id="p128-fp32-uniform-q8-b16-54k",
        ),
        pytest.param(
            64, torch.float32, (1,) * 4, (300, 129, 4097, 64), id="p64-fp32-uniform-q1"
        ),
        pytest.param(
            128,
            None,
            (40, 1, 300, 7),
            (16384, 4097, 300, 2048),
            id="p128-no-sinks-ragged",
        ),
        pytest.param(
            64,
            torch.bfloat16,
            (40, 1, 300, 7),
            (16384, 4097, 300, 2048),
            id="p64-bf16-ragged",
        ),
        pytest.param(
            128,
            torch.float16,
            (1,) * 4,
            (300, 129, 4097, 64),
            id="p128-fp16-uniform-q1",
        ),
    ],
)
def test_fp8_kv_sliding_window_matches_reference(
    page, sinks, query_lengths, lengths, route_spy
):
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, page)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    sink = None if sinks is None else (torch.randn(HQ, device="cuda") * 2).to(sinks)
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=max(query_lengths),
        backend="flydsl",
        window_size=WINDOW,
        sinks=sink,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == ["window"]
    ref = _reference(
        q,
        k_ref,
        v_ref,
        used,
        table,
        cu_seqlens_q=cu.cpu(),
        window=WINDOW[0] + 1,
        sinks=sink,
    )
    _check(out, ref)


@pytest.mark.parametrize("query_length", [3, 4, 5, 6, 7, 8])
def test_fp8_kv_sliding_window_covers_every_mtp_length(
    query_length, monkeypatch, route_spy
):
    """A window layout must divide a tile's K for an FP8 cache, not just BF16.

    An FP8 K row is half a BF16 one's 16-byte chunks, so a slot count that
    gives each of eight waves a whole share in BF16 can leave them a
    fractional one in FP8, which does not compile. Which query lengths divide
    depends on the batch, so cover the whole MTP range and not just the 1 and
    8 the other window tests use.
    """
    # Enough sequences x queries that a CTA takes several of a sequence's
    # queries, as in test_sliding_window_shares_ctas_across_queries. With
    # fewer, the short lengths fall back to a CTA per query and compile
    # query_length 1, whose layout divides for either cache dtype.
    lengths = (300, 129, 4097, 64) * 32
    q, k, v, out, cu, used, table = _inputs(lengths, 64, qlen=query_length)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    compiled = []
    compile_launch = pingpong.compile_pa_decode_pingpong

    def spy(**kw):
        compiled.append(kw["query_length"])
        return compile_launch.lazy(**kw)

    spy.lazy = spy
    monkeypatch.setattr(pingpong, "compile_pa_decode_pingpong", spy)
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=query_length,
        backend="flydsl",
        window_size=WINDOW,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    # An MTP length has to reach the kernel: at query_length 1 the layout
    # divides whatever the cache dtype is, so a route that collapsed to it
    # would pass without testing anything.
    assert route_spy == ["window"] and compiled and compiled[0] > 1
    _check(
        out,
        _reference(q, k_ref, v_ref, used, table, query_length, window=WINDOW[0] + 1),
    )


@pytest.mark.parametrize("qlen", [1, 8])
def test_fp8_kv_full_attention_sinks_matches_reference(qlen, route_spy):
    lengths = (300, 129, 4097, 64) * 16
    q, k, v, out, cu, used, table = _ragged_inputs((qlen,) * len(lengths), lengths, 64)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    sink = torch.randn(HQ, device="cuda") * 2
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        qlen=qlen,
        backend="flydsl",
        sinks=sink,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == ["uniform"]
    ref = _reference(q, k_ref, v_ref, used, table, cu_seqlens_q=cu.cpu(), sinks=sink)
    _check(out, ref)


def test_fp8_kv_descales_default_to_one_and_read_first_element(route_spy):
    q, k, v, out, cu, used, table = _inputs((300, 129, 4097, 64), 64)
    k8, v8, _, _, k_ref, v_ref = _fp8_kv(k, v, 1.0, 1.0)
    _call(q, k8, v8, out, cu, used, table, backend="flydsl")
    _check(out, _reference(q, k_ref, v_ref, used, table))
    # vLLM's expanded [num_seqs, kv_heads] views of one scalar.
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    out.fill_(float("nan"))
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        backend="flydsl",
        k_descale=k_descale.expand(4, HKV),
        v_descale=v_descale.expand(4, HKV),
    )
    assert route_spy == ["uniform", "uniform"]
    _check(out, _reference(q, k_ref, v_ref, used, table))


def test_fp8_kv_matches_triton(route_spy):
    q, k, v, out, cu, used, table = _inputs(SKEWED[:8], 64)
    k8, v8, k_descale, v_descale, _, _ = _fp8_kv(k, v)
    scales = {"k_descale": k_descale, "v_descale": v_descale}
    _call(q, k8, v8, out, cu, used, table, backend="flydsl", **scales)
    expected = torch.empty_like(out)
    _call(q, k8, v8, expected, cu, used, table, backend="triton", **scales)
    assert route_spy == ["uniform", "triton"]
    _check(out, expected.float())


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda k, v: (k, v.bfloat16()), "float8_e4m3fn k/v"),
        (lambda k, v: (k.view(torch.uint8), v.view(torch.uint8)), "float8_e4m3fn"),
    ],
    ids=["mixed-dtypes", "uint8"],
)
def test_fp8_kv_declines_bad_dtypes(mutate, match, route_spy):
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    k8, v8 = mutate(*_fp8_kv(k, v)[:2])
    with pytest.raises(RuntimeError, match=match):
        _call(q, k8, v8, out, cu, used, table, backend="flydsl")
    assert route_spy == []


def test_fp8_kv_declines_bad_descales_and_q_descale(route_spy):
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    k8, v8, k_descale, v_descale, _, _ = _fp8_kv(k, v)
    with pytest.raises(RuntimeError, match="k_descale must be a float32"):
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            backend="flydsl",
            k_descale=k_descale.half(),
            v_descale=v_descale,
        )
    with pytest.raises(RuntimeError, match="q_descale"):
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            backend="flydsl",
            q_descale=k_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
    assert route_spy == []


def test_fp8_kv_declines_scales_that_are_not_per_tensor(route_spy):
    """Element 0 is the whole scale, so a dense per-head or per-sequence tensor
    would be read as a global one. A broadcast view of a single element, which
    is how vLLM passes its scales, stays acceptable."""
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    heads = torch.full((HQ * HKV,), FP8_K_SCALE, device=k.device)
    with pytest.raises(RuntimeError, match="k_descale is per-tensor"):
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            backend="flydsl",
            k_descale=heads,
            v_descale=v_descale,
        )
    with pytest.raises(RuntimeError, match="v_descale is per-tensor"):
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            backend="flydsl",
            k_descale=k_descale,
            v_descale=heads,
        )
    assert route_spy == []
    # A zero-stride view of one element is still per-tensor.
    out.fill_(float("nan"))
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        backend="flydsl",
        k_descale=k_descale.expand(4, HKV),
        v_descale=v_descale.expand(4, HKV),
    )
    assert route_spy == ["uniform"]
    _check(out, _reference(q, k_ref, v_ref, used, table))


def test_fp8_kv_declines_one_descale_without_the_other(route_spy):
    """The Triton fallback reads its descales only when both are given, so one
    alone would mean different math on either side of the fallback."""
    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    k8, v8, k_descale, v_descale, _, _ = _fp8_kv(k, v)
    for scales in ({"k_descale": k_descale}, {"v_descale": v_descale}):
        with pytest.raises(RuntimeError, match="given together or not at all"):
            _call(q, k8, v8, out, cu, used, table, backend="flydsl", **scales)
    assert route_spy == []


def test_fp8_kv_declines_fake_descales(route_spy):
    """``ptr_arg`` turns a FakeTensor into a null pointer, so a fake scale must
    not reach a launch beside real Q/K/V."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    q, k, v, out, cu, used, table = _inputs((300, 129), 64)
    k8, v8, _, v_descale, _, _ = _fp8_kv(k, v)
    with FakeTensorMode():
        fake = torch.empty((1,), device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="FakeTensor"):
        _call(
            q,
            k8,
            v8,
            out,
            cu,
            used,
            table,
            backend="flydsl",
            k_descale=fake,
            v_descale=v_descale,
        )
    assert route_spy == []


def test_fp8_kv_zero_queries_with_a_positive_k_descale(route_spy):
    """Every logit is then the same, so attention is uniform over the visible
    keys. The kernels owe a finite positive ``softmax_scale * k_descale``, but
    they owe nothing about Q."""
    q, k, v, out, cu, used, table = _inputs((300, 129, 4097, 64), 64)
    q.zero_()
    k8, v8, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
    _call(
        q,
        k8,
        v8,
        out,
        cu,
        used,
        table,
        backend="flydsl",
        k_descale=k_descale,
        v_descale=v_descale,
    )
    assert route_spy == ["uniform"]
    _check(out, _reference(q, k_ref, v_ref, used, table))


def _dead_cache_rows(k, seqused_k, table):
    """Boolean [pages, page] of the cache rows no live token addresses.

    Sequences may share a page, so the live set is a union rather than a
    partition: a row is dead only if nothing reaches it."""
    page = k.shape[1]
    live = torch.zeros(k.shape[0], page, dtype=torch.bool, device=k.device)
    for b, ctx in enumerate(seqused_k.tolist()):
        if ctx == 0:
            continue
        tokens = torch.arange(ctx, device=k.device)
        live[table[b, tokens // page].long(), tokens % page] = True
    return ~live


def _poison_dead_rows(k, v, seqused_k, table):
    """Write NaN over every cache row no live token addresses, in place.

    E4M3 holds NaN as 0xFF, so an FP8 cache is poisoned through a uint8 view;
    a BF16 cache takes the float. Both caches keep their live rows."""
    dead = _dead_cache_rows(k, seqused_k, table)
    for cache in (k, v):
        if cache.dtype == torch.float8_e4m3fn:
            cache.view(torch.uint8)[dead] = 0xFF
        else:
            cache[dead] = float("nan")


# (page, query lengths, KV lengths, window, route) per route that reads the
# cache. Every context ends mid-page, so each sequence's last page carries
# unread rows next to the ones it needs.
PADDING_CASES = {
    "uniform": (64, (1,) * 15, SKEWED, (-1, -1), "uniform"),
    "window": (64, (8,) * 4, (54000, 4097, 129, 300), WINDOW, "window"),
    "varlen": (64,) + RAGGED["mixed-decode"] + ((-1, -1), "varlen"),
    # 8191, not 8192: a context that is a whole number of tiles has no row
    # past it in its last tile, so it cannot see the tail being read.
    "optimized": (128, (8191,), (8191,), (-1, -1), "optimized"),
}


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize("case", list(PADDING_CASES), ids=list(PADDING_CASES))
def test_cache_rows_no_token_addresses_are_never_read(kv, case, route_spy):
    """NaN in every unread cache row must not reach the output.

    The kernels read whole tiles, so the last tile of a context runs past it,
    and the block table hands out whole pages whether or not a sequence fills
    them. Nothing masks V after the fact: a masked key contributes probability
    zero, and zero times a NaN value is NaN, so the tail has to be excluded by
    the load itself. Both kernels do that by bounding the tile's buffer
    descriptor at the context, which makes the rows past it read as zero. This
    pins that: the whole dead set of the cache -- the tail of each last page,
    the pages a short sequence never reaches and the physical page the table
    never hands out -- is NaN, and the answer is still the reference."""
    page, query_lengths, lengths, window, route = PADDING_CASES[case]
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    if route == "optimized" and cus != 256:
        route = "varlen"
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, page)
    descales = {}
    if kv == "fp8":
        k, v, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
        descales = {"k_descale": k_descale, "v_descale": v_descale}
    else:
        k_ref, v_ref = k, v
    # The reference reads live rows only, and takes its copy before the poison.
    ref = _reference(
        q,
        k_ref,
        v_ref,
        used,
        table,
        cu_seqlens_q=cu.cpu(),
        window=0 if window == (-1, -1) else window[0] + 1,
    )
    _poison_dead_rows(k, v, used, table)
    _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=max(query_lengths),
        backend="flydsl",
        window_size=window,
        **descales,
    )
    assert route_spy == [route]
    assert not out.isnan().any(), "a dead cache row reached the output"
    _check(out, ref, seqused_k=used, cu_seqlens_q=cu)


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
@pytest.mark.parametrize(
    "window", [pytest.param((-1, -1), id="full"), pytest.param(WINDOW, id="swa")]
)
def test_sequence_with_no_keys_beside_live_ones(kv, window, route_spy):
    """A sequence can own query rows and no keys at all.

    Its softmax then has no terms, so the denominator is zero and the row's
    output is a 0/0 away from NaN. The kernels own those rows -- unlike the
    wholly empty batch, which the router answers from the contract -- so they
    must store zeros for them and leave the live sequences beside them alone.
    """
    query_lengths, lengths = (3, 5, 2), (0, 4096, 7)
    q, k, v, out, cu, used, table = _ragged_inputs(query_lengths, lengths, 64)
    descales = {}
    if kv == "fp8":
        k, v, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k, v)
        descales = {"k_descale": k_descale, "v_descale": v_descale}
    else:
        k_ref, v_ref = k, v
    _call(
        q,
        k,
        v,
        out,
        cu,
        used,
        table,
        qlen=max(query_lengths),
        backend="flydsl",
        window_size=window,
        **descales,
    )
    assert route_spy == ["window" if window != (-1, -1) else "varlen"]
    ref = _reference(
        q,
        k_ref,
        v_ref,
        used,
        table,
        cu_seqlens_q=cu.cpu(),
        window=0 if window == (-1, -1) else window[0] + 1,
    )
    assert not out.isnan().any(), "a row with no keys divided by its empty sum"
    empty = out[: query_lengths[0]]
    assert (empty == 0).all(), "a row with no keys kept something in its output"
    _check(out, ref)


@pytest.mark.parametrize("kv", ["bf16", "fp8"])
def test_pages_past_the_4gib_mark(kv, route_spy):
    """A page base is 64-bit, so a cache over 4 GiB reaches its far pages.

    An FP8 cache holds twice the tokens of a BF16 one for the same bytes, which
    is the point of this feature, so a per-layer pool crossing 4 GiB is the
    ordinary case rather than a corner. A page base truncated to 32 bits would
    wrap into the near end of the cache and read real but wrong keys, which no
    other case here can see: every other cache in this file is small enough
    that the two agree.

    Every page below the live ones carries a decoy, so the test does not rely
    on whatever the allocator left there and does not depend on where a
    truncated base lands: K zero makes attention uniform and V constant makes
    a wrapped answer exactly 4.0, against live rows near zero. K and V wrap to
    different offsets, since their rows are different widths.
    """
    dev, page, ctx = "cuda", 128, 8192
    dtype = torch.float8_e4m3fn if kv == "fp8" else torch.bfloat16
    elem = 1 if kv == "fp8" else 2
    live_pages = ctx // page
    # The first live page starts past 4 GiB of the narrower V cache, so every
    # page base this call forms -- K's and V's -- needs more than 32 bits.
    first_live = -(-(2**32) // (page * HKV * DV * elem))
    pages = first_live + live_pages
    need = pages * page * HKV * (D + DV) * elem
    # Against free device memory, not the allocator's pool, so the reserve this
    # test returns at the end is counted.
    release_flydsl_resources()
    torch.cuda.empty_cache()
    free = torch.cuda.mem_get_info(torch.cuda.current_device())[0]
    if free < need + (2 << 30):
        pytest.skip(f"needs {need / 2**30:.1f} GiB of cache, {free / 2**30:.1f} free")

    torch.manual_seed(0)
    k_live = torch.randn(live_pages, page, HKV, D, device=dev).bfloat16()
    v_live = torch.randn(live_pages, page, HKV, DV, device=dev).bfloat16()
    descales = {}
    if kv == "fp8":
        k_live, v_live, k_descale, v_descale, k_ref, v_ref = _fp8_kv(k_live, v_live)
        descales = {"k_descale": k_descale, "v_descale": v_descale}
    else:
        k_ref, v_ref = k_live, v_live
    k = torch.empty(pages, page, HKV, D, device=dev, dtype=dtype)
    v = torch.empty(pages, page, HKV, DV, device=dev, dtype=dtype)
    if kv == "fp8":
        k.view(torch.uint8)[:first_live] = _fp8_code(0.0, FP8_K_SCALE)
        v.view(torch.uint8)[:first_live] = _fp8_code(4.0, FP8_V_SCALE)
    else:
        k[:first_live] = 0.0
        v[:first_live] = 4.0
    k[first_live:] = k_live
    v[first_live:] = v_live
    for cache in (k, v):
        assert cache.numel() * cache.element_size() > 2**32
    table = (
        first_live + torch.arange(live_pages, device=dev, dtype=torch.int32)
    ).reshape(1, live_pages)
    # The reference indexes the live pages alone, so it never builds a cache
    # this size in FP32.
    near_table = torch.arange(live_pages, device=dev, dtype=torch.int32).reshape(1, -1)
    used = torch.tensor([ctx], dtype=torch.int32, device=dev)

    cus = torch.cuda.get_device_properties(0).multi_processor_count
    expected = ["uniform", "optimized" if cus == 256 else "varlen"]
    for qlen, route in zip((1, ctx), expected):
        q = torch.randn(qlen, HQ * HKV, D, device=dev).bfloat16()
        out = torch.full((qlen, HQ * HKV, DV), float("nan"), device=dev).bfloat16()
        cu = torch.tensor([0, qlen], dtype=torch.int32, device=dev)
        _call(q, k, v, out, cu, used, table, qlen=qlen, backend="flydsl", **descales)
        assert route_spy[-1] == route
        ref = _reference(q, k_ref, v_ref, used, near_table, qlen=qlen)
        _check(out, ref, seqused_k=used, cu_seqlens_q=cu)
    # Hand the caches back rather than leaving 11 GiB in the allocator's pool
    # for whatever runs next in this process.
    del k, v
    torch.cuda.empty_cache()
