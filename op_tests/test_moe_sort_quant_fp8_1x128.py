# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 fp8 per-1x128 decode sort + quant (`fp8_1x128_moe_sort_quant_fwd`).

1. The kernel against `moe_sorting` + `get_hip_quant(per_1x128)`: every output must be
   bit-identical (routing, weights, expert ids, num_valid_ids, zeroed moe_buf rows, fp8
   activations and fp32 scales), including padded rows (`num_local_tokens` < M) and an
   all-zero 128-column group, and tokens that name one expert more than once.
2. `fused_moe` (fp8 per-1x128 CK 2-stage, E512 top-10, model_dim 2560) with the fused
   path against the generic sort + quant (`_fused_decode_sort_quant_disabled`): the
   enabled run launches the fused op once and the disabled run never, and the two
   differ by no more than the run-to-run spread of either path or two bf16 steps at
   the output's peak (stage 2 adds atomically). A caller `output` is the fused path's
   moe_buf; one the kernel cannot zero in place is copied into.
3. The kernel's input checks (`num_local_tokens`, buffer alignment and overlap),
   `fused_moe_2stages`' refusal of per-1x128 `prequantized_a1` off the CK stage 1, and
   an fp8 per_Token call of this shape on the same plan keeping the generic path.
4. Latency of the fused launch against `moe_sorting` + quant (`--perf`), outputs
   allocated outside the timed call, and of the whole `fused_moe` (`--perf-moe`).
"""

import argparse
import sys

import pytest
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter import fused_moe as fused_moe_mod
from aiter.fused_moe import fused_moe, get_quant, moe_sorting
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

E, TOPK, HIDDEN, INTER, BLOCK_M = 512, 10, 2560, 640, 16

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="gfx950 only",
)


def _routes(m, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, HIDDEN, device="cuda", generator=g).to(torch.bfloat16) * 3
    x[0, :128] = 0  # an all-zero group: exercises the amax floor
    ids = (
        torch.rand(m, E, device="cuda", generator=g)
        .argsort(-1)[:, :TOPK]
        .int()
        .contiguous()
    )
    w = torch.softmax(torch.randn(m, TOPK, device="cuda", generator=g), -1).contiguous()
    return x, ids, w


def _outputs(m, rc, buf_fill=None):
    """The fused op's output buffers; `buf_fill` makes the zeroing of moe_buf visible."""
    max_sorted = (rc + min(E, rc) * (BLOCK_M - 1) + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    return {
        "ids": torch.empty(max_sorted, dtype=dtypes.i32, device="cuda"),
        "w": torch.empty(max_sorted, dtype=dtypes.fp32, device="cuda"),
        "e": torch.empty(max_sorted // BLOCK_M, dtype=dtypes.i32, device="cuda"),
        "nv": torch.empty(2, dtype=dtypes.i32, device="cuda"),
        "buf": (
            torch.empty((m, HIDDEN), dtype=torch.bfloat16, device="cuda")
            if buf_fill is None
            else torch.full((m, HIDDEN), buf_fill, dtype=torch.bfloat16, device="cuda")
        ),
        "a1": torch.empty(m, HIDDEN, dtype=dtypes.fp8, device="cuda"),
        "sc": torch.empty(m, HIDDEN // 128, dtype=dtypes.fp32, device="cuda"),
    }


def _fused(x, ids, w, nloc, **replace):
    out = {**_outputs(x.shape[0], ids.numel(), buf_fill=1.0), **replace}
    _launch(x, ids, w, nloc, out)
    return out


def _launch(x, ids, w, nloc, out):
    aiter.fp8_1x128_moe_sort_quant_fwd(
        x,
        ids,
        w,
        out["ids"],
        out["w"],
        out["e"],
        out["nv"],
        out["buf"],
        out["a1"],
        out["sc"],
        E,
        BLOCK_M,
        nloc,
    )


@pytest.mark.parametrize(
    "m,local",
    [
        (1, 1),
        (2, 2),
        (4, 4),
        (8, 8),
        (16, 16),
        (32, 4),
        (64, 64),
        (100, 77),
        (128, 128),
        (136, 136),
        (160, 136),
        (200, 200),
        (256, 256),
        (320, 320),
        (320, 300),
        (320, 319),
    ],
)
def test_bit_identical(m, local):
    x, ids, w = _routes(m, seed=m * 1000 + local)
    nloc = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    s_ids, s_w, s_e, s_nv, _ = moe_sorting(
        ids, w, E, HIDDEN, torch.bfloat16, BLOCK_M, None, nloc
    )[:5]
    r_a1, r_sc = get_quant(QuantType.per_1x128)(
        x, quant_dtype=dtypes.fp8, num_rows=nloc
    )
    got = _fused(x, ids, w, nloc)
    torch.cuda.synchronize()
    n = int(s_nv[0])
    assert got["nv"].tolist() == s_nv.tolist()
    assert torch.equal(got["ids"][:n], s_ids[:n])
    assert torch.equal(got["w"][:n], s_w[:n])
    assert torch.equal(got["e"][: n // BLOCK_M], s_e[: n // BLOCK_M])
    assert bool((got["buf"][:local] == 0).all())
    assert torch.equal(
        got["a1"][:local].view(torch.uint8), r_a1[:local].view(torch.uint8)
    )
    assert torch.equal(got["sc"][:local], r_sc.view(m, -1)[:local])


@pytest.mark.parametrize("m,local", [(8, 8), (64, 64), (320, 320), (320, 300)])
def test_repeated_experts(m, local):
    """A token that names one expert more than once keeps one route, as
    `moe_sorting` does (op_tests/test_moe_sorting.py,
    test_moe_sorting_opus_repeated_experts). Which repeated slot is kept is not fixed
    (the first to set the token's bit, as in the Opus sort), so the checks hold for
    any choice: the token stream, the expert ids and num_valid_ids equal those of
    `moe_sorting` of the raw ids and of the ids with the later repeats set to -1, and
    every routed entry names a slot of its token that routes to its block's expert,
    with that slot's weight (one slot's id never pairs with another slot's weight).
    The repeats cross wave boundaries (token 6, slots 0 and 9: pairs 60 and 69), and
    the last local row names expert 0 in every slot, as bucket padding does."""
    x, ids, w = _routes(m, seed=m * 7 + local)
    ids[6, 9] = ids[6, 0]
    ids[3::13, 4] = ids[3::13, 2]
    ids[5::29, 7] = ids[5::29, 1]
    ids[5::29, 8] = ids[5::29, 1]
    ids[local - 1] = 0
    ids = ids.contiguous()
    first = torch.ones_like(ids, dtype=torch.bool)
    for k in range(1, TOPK):
        first[:, k] = (ids[:, :k] != ids[:, k : k + 1]).all(dim=1)
    assert not bool(first.all())
    nloc = torch.tensor([local], dtype=dtypes.i32, device="cuda")
    d_ids, d_w, d_e, d_nv, _ = moe_sorting(
        torch.where(first, ids, -1).contiguous(),
        w,
        E,
        HIDDEN,
        torch.bfloat16,
        BLOCK_M,
        None,
        nloc,
    )[:5]
    r_ids, _, r_e, r_nv, _ = moe_sorting(
        ids, w, E, HIDDEN, torch.bfloat16, BLOCK_M, None, nloc
    )[:5]
    n = int(d_nv[0])
    is_pad = d_ids[:n] == (TOPK << 24 | m)
    for _ in range(5):
        got = _fused(x, ids, w, nloc)
        torch.cuda.synchronize()
        s_ids, s_w = got["ids"][:n], got["w"][:n]
        assert got["nv"].tolist() == d_nv.tolist() == r_nv.tolist()
        assert torch.equal(s_ids & 0x00FFFFFF, d_ids[:n] & 0x00FFFFFF)
        assert torch.equal(s_ids & 0x00FFFFFF, r_ids[:n] & 0x00FFFFFF)
        assert torch.equal(got["e"][: n // BLOCK_M], d_e[: n // BLOCK_M])
        assert torch.equal(got["e"][: n // BLOCK_M], r_e[: n // BLOCK_M])
        assert torch.equal(s_ids[is_pad], d_ids[:n][is_pad])
        assert bool((s_w[is_pad] == 0).all())
        tok = (s_ids[~is_pad] & 0x00FFFFFF).long()
        slot = ((s_ids[~is_pad] >> 24) & 0xFF).long()
        block_expert = got["e"][: n // BLOCK_M].repeat_interleave(BLOCK_M)[~is_pad]
        assert torch.equal(ids[tok, slot], block_expert)
        assert torch.equal(s_w[~is_pad], w[tok, slot])
        # tokens without repeats are bit-identical to the deduplicated sort
        clean = first.all(dim=1)[tok]
        assert torch.equal(s_ids[~is_pad][clean], d_ids[:n][~is_pad][clean])
        assert torch.equal(s_w[~is_pad][clean], d_w[:n][~is_pad][clean])


def test_num_local_tokens_is_checked():
    x, ids, w = _routes(8, seed=3)
    for bad in (
        torch.tensor([8], dtype=dtypes.i32),  # host memory
        torch.tensor([8], dtype=torch.int16, device="cuda"),
        torch.empty(0, dtype=dtypes.i32, device="cuda"),
    ):
        with pytest.raises(RuntimeError, match="num_local_tokens"):
            _fused(x, ids, w, bad)


def test_buffers_are_checked():
    """The kernel loads hidden_states and zeroes moe_buf 16 bytes at a time, in CTAs
    that run alongside each other: a misaligned or overlapping buffer is refused
    before the launch."""
    x, ids, w = _routes(8, seed=5)
    nloc = torch.tensor([8], dtype=dtypes.i32, device="cuda")
    wide = torch.zeros(8 * HIDDEN + 8, dtype=torch.bfloat16, device="cuda")
    shifted = wide[1 : 1 + 8 * HIDDEN].view(8, HIDDEN)  # 2 bytes off
    with pytest.raises(RuntimeError, match="aligned"):
        _fused(shifted, ids, w, nloc)
    with pytest.raises(RuntimeError, match="aligned"):
        _fused(x, ids, w, nloc, buf=shifted)
    with pytest.raises(RuntimeError, match="overlap"):
        _fused(x, ids, w, nloc, buf=x)


def _weights(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)

    def fp8(*shape):
        b = torch.randint(0, 0x70, shape, dtype=torch.uint8, device="cuda", generator=g)
        b |= (
            torch.randint(0, 2, shape, dtype=torch.uint8, device="cuda", generator=g)
            << 7
        )
        return b.view(dtypes.fp8)

    w1, w2 = fp8(E, 2 * INTER, HIDDEN), fp8(E, HIDDEN, INTER)
    s1 = (
        torch.rand(E, 2 * INTER // 128, HIDDEN // 128, device="cuda", generator=g)
        * 2e-3
        + 1e-3
    )
    s2 = (
        torch.rand(E, HIDDEN // 128, INTER // 128, device="cuda", generator=g) * 2e-3
        + 1e-3
    )
    return w1, w2, s1, s2


# The M whose plan for this shape (current gfx950 dispatch) is the CK 2-stage, block_m
# 16, no split-K plan the fused path needs: M <= 4 runs split-K and M = 257-320 the
# asm 1-stage kernel, so fused_moe keeps the generic path there. The launch count below
# fails if a tuning change takes one of these M off that plan.
@pytest.mark.parametrize("m", [8, 16, 32, 64, 136, 256])
def test_fused_moe_matches_generic(m, monkeypatch):
    w1, w2, s1, s2 = _weights(7)
    x, ids, w = _routes(m, seed=m)
    nloc = torch.tensor([m], dtype=dtypes.i32, device="cuda")
    # Count the fused launches: the comparison below is only meaningful if the
    # enabled run takes the fused path and the disabled one does not.
    launches, moe_bufs = [], []
    fused_op = aiter.fp8_1x128_moe_sort_quant_fwd

    def spy(*args, **kwargs):
        launches.append(args[0].shape[0])
        moe_bufs.append(args[7].data_ptr())
        return fused_op(*args, **kwargs)

    monkeypatch.setattr(aiter, "fp8_1x128_moe_sort_quant_fwd", spy)

    def run(disabled, output=None):
        fused_moe_mod._fused_decode_sort_quant_disabled = disabled
        launches.clear()
        moe_bufs.clear()
        try:
            return fused_moe(
                x,
                w1,
                w2,
                w,
                ids,
                None,
                ActivationType.Silu,
                QuantType.per_1x128,
                False,
                s1,
                s2,
                None,
                None,
                num_local_tokens=nloc,
                output=output,
            ).float()
        finally:
            fused_moe_mod._fused_decode_sort_quant_disabled = False

    generic = []
    for _ in range(3):
        generic.append(run(True))
        assert launches == [], "the kill switch must keep fused_moe on the generic path"
    fused = []
    for _ in range(2):
        fused.append(run(False))
        assert launches == [m], "fused_moe did not take the fp8 fused sort+quant path"
    # A caller's output is the fused path's moe_buf (stage 2 accumulates into it, no
    # copy), whatever it held before.
    out = torch.full((m, HIDDEN), 7.0, dtype=torch.bfloat16, device="cuda")
    fused.append(run(False, out))
    assert launches == [m] and moe_bufs == [out.data_ptr()]
    assert torch.equal(fused[-1], out.float())
    # Stage 2 adds atomically in bf16, so each arm differs from itself by about one
    # bf16 step at the output's magnitude; stage 1 reads bit-identical inputs. The
    # bound comes from the runs into fused_moe's own buffers only (the three generic
    # runs and the first two fused ones): the caller-output run is checked against it,
    # not part of it, so an un-zeroed or empty result there cannot widen it.
    a = generic[0]
    noise = max(
        (p - q).abs().max().item()
        for arm in (generic, fused[:2])
        for p in arm
        for q in arm
    )
    peak = a.abs().max().item()
    for f in fused:
        assert (f - a).abs().max().item() <= max(noise, peak * 2**-6)


class _GenericSort(Exception):
    pass


@pytest.fixture
def fp8_decode(monkeypatch):
    """Capture real decode plans and stop at the generic sort before either GEMM."""
    from aiter.ops.shuffle import shuffle_weight

    m = 8
    x, ids, w = _routes(m, seed=m)
    nloc = torch.tensor([m], dtype=dtypes.i32, device="cuda")
    plans = []
    get_cfgs = fused_moe_mod.get_2stage_cfgs

    def spy(*a, **k):
        plans.append(get_cfgs(*a, **k))
        return plans[-1]

    def generic_sort(ids, weights, experts, hidden, dtype, block_size, *a, **k):
        raise _GenericSort(block_size)

    monkeypatch.setattr(fused_moe_mod, "get_2stage_cfgs", spy)
    monkeypatch.setattr(fused_moe_mod, "moe_sorting", generic_sort)

    def run(quant_type, **kwargs):
        w1, w2, s1, s2 = _weights(7)
        if quant_type == QuantType.per_Token:
            g = torch.Generator(device="cuda").manual_seed(7)
            w1, w2 = (shuffle_weight(t, (16, 16)) for t in (w1, w2))
            s1 = torch.rand(E, 2 * INTER, 1, device="cuda", generator=g) * 2e-3 + 1e-3
            s2 = torch.rand(E, HIDDEN, 1, device="cuda", generator=g) * 2e-3 + 1e-3
        return fused_moe(
            x,
            w1,
            w2,
            w,
            ids,
            None,
            ActivationType.Silu,
            quant_type,
            False,
            s1,
            s2,
            None,
            None,
            num_local_tokens=nloc,
            **kwargs,
        )

    return run, plans


def test_another_fp8_format_keeps_the_generic_path(monkeypatch, fp8_decode):
    """Hold the CK plan fixed so only the quant type rules out fused sort+quant."""
    run, plans = fp8_decode

    class FusedSort(Exception):
        pass

    def fused_sort(*a, **k):
        raise FusedSort

    monkeypatch.setattr(aiter, "fp8_1x128_moe_sort_quant_fwd", fused_sort)
    with pytest.raises(FusedSort):
        run(QuantType.per_1x128)
    md = plans[-1]
    assert getattr(md.stage1, "func", md.stage1) is fused_moe_mod.ck_moe_stage1
    assert not md.run_1stage and md.full_impl is None and md.ksplit <= 1
    assert md.block_m == BLOCK_M

    # The real per-token plan would miss the gate on both stage 1 and block size.
    # Reuse the plan that just reached the fused op. Neither GEMM will run.
    def refuse(*a, **k):
        raise AssertionError("an fp8 per_Token call took the per-1x128 fused path")

    monkeypatch.setattr(aiter, "fp8_1x128_moe_sort_quant_fwd", refuse)
    monkeypatch.setattr(fused_moe_mod, "get_2stage_cfgs", lambda *a, **k: md)
    with pytest.raises(_GenericSort) as sort:
        run(QuantType.per_Token, block_size_M=BLOCK_M)
    assert sort.value.args == (BLOCK_M,)


def test_per_token_decode_uses_the_flydsl_sort_block(fp8_decode):
    if get_cu_num() != 256:
        pytest.skip("per-token FlyDSL default requires 256 CUs")
    run, plans = fp8_decode
    with pytest.raises(_GenericSort) as sort:
        run(QuantType.per_Token)
    md = plans[-1]
    assert sort.value.args == (32,) and md.block_m == 32
    assert not md.run_1stage and md.full_impl is None and md.ksplit == 0
    assert md.stage1.func is fused_moe_mod._flydsl_stage1_wrapper
    assert md.stage2.func is fused_moe_mod._flydsl_stage2_wrapper
    for stage in (md.stage1, md.stage2):
        assert stage.keywords["kernelName"].endswith("_pt")


def test_per_token_decode_rejects_the_fused_sort_block(fp8_decode):
    if get_cu_num() != 256:
        pytest.skip("per-token FlyDSL default requires 256 CUs")
    run, _ = fp8_decode
    with pytest.raises(ValueError, match=r"per_Token fp8 .*block_size_M .*got 16"):
        run(QuantType.per_Token, block_size_M=BLOCK_M)


def test_output_the_kernel_cannot_zero_is_copied_into(monkeypatch):
    """An output the kernel cannot zero in place (here: 8 bytes off the 16-byte
    alignment of its stores) gets the result copied in, as on the generic path."""
    m = 16
    w1, w2, s1, s2 = _weights(7)
    x, ids, w = _routes(m, seed=m)
    nloc = torch.tensor([m], dtype=dtypes.i32, device="cuda")
    args = (x, w1, w2, w, ids, None, ActivationType.Silu, QuantType.per_1x128)
    args += (False, s1, s2, None, None)
    ref = fused_moe(*args, num_local_tokens=nloc).float()
    moe_bufs = []
    fused_op = aiter.fp8_1x128_moe_sort_quant_fwd

    def spy(*a, **k):
        moe_bufs.append(a[7].data_ptr())
        return fused_op(*a, **k)

    monkeypatch.setattr(aiter, "fp8_1x128_moe_sort_quant_fwd", spy)
    wide = torch.full((m * HIDDEN + 4,), 7.0, dtype=torch.bfloat16, device="cuda")
    out = wide[4:].view(m, HIDDEN)
    assert out.data_ptr() % 16 == 8
    got = fused_moe(*args, num_local_tokens=nloc, output=out)
    assert len(moe_bufs) == 1 and moe_bufs[0] != out.data_ptr()
    assert torch.equal(got, out)
    peak = ref.abs().max().item()
    assert (got.float() - ref).abs().max().item() <= peak * 2**-6


def test_prequantized_a1_needs_the_ck_stage1():
    """`fused_moe_2stages` takes per-1x128 `prequantized_a1` (row-major scales) only
    for the CK stage 1, the one the fused gate admits."""
    import dataclasses

    w1, w2, s1, s2 = _weights(7)
    x, ids, w = _routes(16, seed=16)
    sorting = moe_sorting(ids, w, E, HIDDEN, torch.bfloat16, BLOCK_M)[:5]
    a1, a1_scale = get_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)

    def run(transform):
        return fused_moe_mod.fused_moe_2stages(
            x,
            w1,
            w2,
            TOPK,
            *sorting,
            True,
            BLOCK_M,
            activation=ActivationType.Silu,
            quant_type=QuantType.per_1x128,
            q_dtype_a=dtypes.fp8,
            q_dtype_w=dtypes.fp8,
            w1_scale=s1,
            w2_scale=s2,
            topk_ids=ids,
            topk_weights=w,
            prequantized_a1=a1,
            prequantized_a1_scale=a1_scale.view(16, -1),
            _metadata_transform=transform,
        )

    for stage1 in (fused_moe_mod.asm_stage1, fused_moe_mod.cktile_moe_stage1):
        with pytest.raises(ValueError, match="CK stage 1"):
            run(lambda md, s=stage1: dataclasses.replace(md, stage1=s))


def _generic(x, ids, w, nloc):
    moe_sorting(ids, w, E, HIDDEN, torch.bfloat16, BLOCK_M, None, nloc)
    get_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8, num_rows=nloc)


def _perf(ms):
    from aiter.test_common import run_perftest

    for m in ms:
        x, ids, w = _routes(m, seed=m)
        nloc = torch.tensor([m], dtype=dtypes.i32, device="cuda")
        _, t_generic = run_perftest(_generic, x, ids, w, nloc)
        # Outputs are allocated (no device work) outside the timed call, so both
        # sides time only their kernels: the generic pair also zeroes moe_buf itself.
        out = _outputs(m, ids.numel())
        _, t_fused = run_perftest(_launch, x, ids, w, nloc, out)
        print(
            f"M={m:4d}  generic sort+quant {t_generic:7.2f} us  fused {t_fused:7.2f} us"
        )


def _perf_moe(ms):
    """Whole `fused_moe` (generic vs fused sort+quant), without and with a caller
    `output` (the fused path accumulates into it; the generic one copies into it)."""
    from aiter.test_common import run_perftest

    w1, w2, s1, s2 = _weights(7)
    for m in ms:
        x, ids, w = _routes(m, seed=m)
        nloc = torch.tensor([m], dtype=dtypes.i32, device="cuda")
        out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device="cuda")
        args = (x, w1, w2, w, ids, None, ActivationType.Silu, QuantType.per_1x128)
        args += (False, s1, s2, None, None)
        times = {}
        for disabled in (True, False):
            fused_moe_mod._fused_decode_sort_quant_disabled = disabled
            try:
                for output in (None, out):
                    _, times[disabled, output is not None] = run_perftest(
                        fused_moe, *args, num_local_tokens=nloc, output=output
                    )
            finally:
                fused_moe_mod._fused_decode_sort_quant_disabled = False
        print(
            f"M={m:4d}  fused_moe us: generic {times[True, False]:7.2f} "
            f"(output= {times[True, True]:7.2f})  fused {times[False, False]:7.2f} "
            f"(output= {times[False, True]:7.2f})"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--perf-moe", action="store_true")
    ap.add_argument(
        "-m", type=int, nargs="*", default=[1, 4, 16, 32, 64, 128, 136, 256, 320]
    )
    args = ap.parse_args()
    if args.perf:
        _perf(args.m)
    elif args.perf_moe:
        _perf_moe(args.m)
    else:
        sys.exit(pytest.main([__file__, "-q"]))
