# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""4-wave MXFP8 backend (aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave): kernelName round trip,
launch plan, scale shuffle, and the dispatcher entry ``run_gemm_a8w8_mxfp8_gfx950`` against
the 8-wave backend (bit-identical: same MFMA, same per-accumulator K order)."""

import pytest
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import (
    launch_plan,
    make_mxfp8_4wave_kernel_name,
    parse_mxfp8_4wave_kernel_name,
)

# The running GPU, not the build target (get_gfx() reads GPU_ARCHS): ask only with a GPU present.
_GFX950 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="needs a gfx950 GPU",
)
_8W = "flydsl_mxfp8_8w_256x256x128_F8_F8_B16_2x0"


@pytest.mark.parametrize("xcd", [True, False])
@pytest.mark.parametrize("nt", [True, False])
def test_kernel_name_round_trip(xcd, nt):
    name = make_mxfp8_4wave_kernel_name(xcd, nt)
    cfg = parse_mxfp8_4wave_kernel_name(name)
    assert cfg["xcd_remap"] is xcd and cfg["store_nt"] is nt
    assert (cfg["block_m"], cfg["block_n"], cfg["block_k"]) == (256, 256, 128)
    assert parse_mxfp8_4wave_kernel_name(name + "_x") is None
    assert (
        parse_mxfp8_4wave_kernel_name("flydsl_mxfp8_8w_256x256x128_F8_F8_B16_1x8")
        is None
    )


def test_launch_plan():
    # no remainder round / a full round: one launch over the parent grid
    assert launch_plan(2048, 6144, 256, True) == [((4, 4), 0, 192)]
    assert launch_plan(5120, 6144, 256, True) == [
        ((4, 4), 0, 480)
    ]  # 480 % 256 = 224 > 128
    # 288 parents: 32 left over -> 128x128 sub-tiles (4 per parent, parents dealt 8 at a time)
    assert launch_plan(3072, 6144, 256, True) == [((4, 4), 0, 256), ((2, 2), 256, 128)]
    # 384 parents: 128 left over -> 128x256 sub-tiles (2 per parent)
    assert launch_plan(4096, 6144, 256, True) == [((4, 4), 0, 256), ((2, 4), 256, 256)]
    assert launch_plan(3072, 6144, 256, False) == [((4, 4), 0, 256), ((2, 2), 256, 128)]
    # 128 CUs over 4 XCDs: 140 parents leave 12, dealt 4 at a time (8 at a time on 8 XCDs)
    assert launch_plan(35840, 256, 128, True, 4) == [
        ((4, 4), 0, 128),
        ((2, 2), 128, 48),
    ]
    assert launch_plan(35840, 256, 128, True, 8) == [
        ((4, 4), 0, 128),
        ((2, 2), 128, 64),
    ]


def test_split_first_round():
    # 90 parents padded to 96 for XCD and 120 parents already aligned.
    assert launch_plan(2420, 2304, 256, True, split_first=True) == [((2, 4), 0, 192)]
    assert launch_plan(5120, 1536, 256, True, split_first=True) == [((2, 4), 0, 240)]
    assert launch_plan(4096, 2048, 256, True, split_first=True) == [((2, 4), 0, 256)]
    # 65 parents at M=255 and M=256. Only the latter fills 130 children.
    assert launch_plan(255, 16640, 256, True, split_first=True) == [((4, 4), 0, 65)]
    assert launch_plan(256, 16640, 256, True, split_first=True) == [((2, 4), 0, 144)]
    # 128 parents. At M=257 just 128 children are full, at M=384 it is 192.
    assert launch_plan(257, 16384, 256, True, split_first=True) == [((4, 4), 0, 128)]
    assert launch_plan(384, 16384, 256, True, split_first=True) == [((2, 4), 0, 256)]
    for m, n, cus, xcd in (
        (2048, 2048, 256, True),  # quarter round
        (3585, 2304, 256, True),  # more than half a round
        (2420, 2304, 256, False),
        (2420, 2304, 192, True),
        (3072, 6144, 256, True),  # existing multi-round tail
    ):
        assert launch_plan(m, n, cus, xcd, split_first=True) == launch_plan(
            m, n, cus, xcd
        )
    assert launch_plan(2420, 2304, 256, True) == [((4, 4), 0, 90)]
    # Only 8 XCDs are measured; other dies keep the existing plan.
    assert launch_plan(2420, 2304, 256, True, 4, split_first=True) == [((4, 4), 0, 90)]


def _scale_case(m, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(
        100, 140, (m, k // 32), dtype=torch.uint8, device="cuda", generator=g
    )


@_GFX950
@pytest.mark.parametrize("m", [1, 31, 32, 1000, 4100, 8192])
@pytest.mark.parametrize("k", [512, 8192])
def test_scale_shuffle_matches_a16w4(m, k):
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import _shuffled_scale
    from aiter.ops.shuffle import shuffle_scale_a16w4

    s = _scale_case(m, k)
    pad = -(-m // 32) * 32
    p = torch.full((pad, k // 32), 127, dtype=torch.uint8, device="cuda")
    p[:m] = s
    ref = (
        shuffle_scale_a16w4(p.view(dtypes.fp8_e8m0), 1, False)
        .view(torch.uint8)
        .view(-1)
    )
    assert torch.equal(_shuffled_scale(s.view(dtypes.fp8_e8m0)), ref)


def _nan_out(m, n):
    """A bf16 output filled with NaN: an element the kernel never stores fails the comparison."""
    return torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")


def _operands(m, n, k, seed=0):
    from aiter.ops.quant import per_group_quant_hip
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
    kw = {"quant_dtype": dtypes.fp8, "group_size": 32, "scale_type": dtypes.fp8_e8m0}
    xq, xs = per_group_quant_hip(x, **kw)
    wq, ws = per_group_quant_hip(w, **kw)
    return xq, xs, shuffle_weight(wq, layout=(16, 16)), ws


@_GFX950
@pytest.mark.parametrize(
    "m,n,k",
    [
        (300, 512, 1024),
        (300, 512, 512),  # K == 512
        (2048, 6144, 768),  # K % 512 == 256
        (3072, 6144, 8192),  # 288 parents: a 128x128 sub-tile remainder round
        (4096, 6144, 8192),  # 384 parents: a 128x256 sub-tile remainder round
        (4100, 6144, 8192),
        (5120, 2560, 6144),
    ],
)
@pytest.mark.parametrize("xcd", [True, False])
@pytest.mark.parametrize("nt", [False, True])
def test_dispatch_bit_identical_to_8wave(m, n, k, xcd, nt):
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    xq, xs, wsh, ws = _operands(m, n, k)
    ref = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, ref, _8W)
    got = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(
        xq, wsh, xs, ws, got, make_mxfp8_4wave_kernel_name(xcd, nt)
    )
    assert torch.equal(got, ref)


@_GFX950
@pytest.mark.parametrize(
    "m,n,k",
    [
        (300, 1792, 5120),
        (2048, 3072, 512),  # first round alone, K loop with no middle steps
        (2049, 3072, 768),  # two-step unroll with one valid row in the tail
        (2420, 2304, 5120),  # last parent row has an empty lower half
        (2434, 2304, 5120),  # same plan, two valid rows in its lower half
        (4228, 1792, 5120),
        (5120, 1536, 5120),  # 120 parents, no XCD padding
        (4224, 4608, 5120),  # 342 parents: a 128x256 sub-tile remainder round
        (8320, 5120, 2304),  # K % 512 == 256
        (2048, 32768, 1280),
    ],
)
@pytest.mark.parametrize("xcd", [True, False])
def test_dispatch_w32x32_bit_identical_to_8wave(m, n, k, xcd, monkeypatch):
    """A 32x32 block w_scale [N/32, K/32] (DeepSeek-V4.1): the kernel reads it as is; the
    output equals the 8-wave kernel's on the same 32x32 scale. A spy on the 4-wave
    entry makes a dispatch that falls back to another kernel fail."""
    import aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave as backend
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    calls = []
    orig = backend.run_gemm_a8w8_mxfp8_4wave
    monkeypatch.setattr(
        backend,
        "run_gemm_a8w8_mxfp8_4wave",
        lambda *a, **kw: calls.append(a[5]) or orig(*a, **kw),
    )

    # A correct result alone cannot catch a disconnected planner flag.
    launches, dies = [], []

    def record_plan(*args, **kwargs):
        plan = launch_plan(*args, **kwargs)
        dies.append(args[4])
        launches.extend(plan)
        return plan

    monkeypatch.setattr(backend, "launch_plan", record_plan)
    xq, xs, wsh, _ = _operands(m, n, k)
    g = torch.Generator(device="cuda").manual_seed(1)
    ws = torch.randint(
        110, 140, (n // 32, k // 32), dtype=torch.uint8, device="cuda", generator=g
    ).view(dtypes.fp8_e8m0)
    ref = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, ref, _8W)
    got = _nan_out(m, n)
    name = make_mxfp8_4wave_kernel_name(xcd, True)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, got, name)
    assert calls == [name], "the call did not run the 4-wave kernel"
    assert len(set(dies)) == 1
    assert launches == launch_plan(m, n, get_cu_num(), xcd, dies[0], split_first=True)
    assert torch.equal(got, ref)


@_GFX950
def test_dispatch_padded_row_stride_output(monkeypatch):
    """An Out with a padded row stride (a column slice of a wider buffer, which the 8-wave
    backend takes) runs the 4-wave kernel into a contiguous scratch copied back: equal to
    the 8-wave output, the padding columns untouched."""
    import aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave as backend
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    calls = []
    orig = backend.flydsl_mxfp8_4wave_gemm
    monkeypatch.setattr(
        backend,
        "flydsl_mxfp8_4wave_gemm",
        lambda *a, **kw: calls.append(1) or orig(*a, **kw),
    )
    m, n, k = 300, 1792, 5120
    xq, xs, wsh, _ = _operands(m, n, k)
    g = torch.Generator(device="cuda").manual_seed(1)
    ws = torch.randint(
        110, 140, (n // 32, k // 32), dtype=torch.uint8, device="cuda", generator=g
    ).view(dtypes.fp8_e8m0)
    ref = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, ref, _8W)
    backing = torch.full((m, n + 64), -7.0, dtype=torch.bfloat16, device="cuda")
    out = backing[:, :n]
    run_gemm_a8w8_mxfp8_gfx950(
        xq, wsh, xs, ws, out, make_mxfp8_4wave_kernel_name(True, True)
    )
    assert calls, "the call did not run the 4-wave kernel"
    assert torch.equal(out, ref)
    assert (backing[:, n:] == -7.0).all()


@_GFX950
def test_public_op_runs_an_injected_4wave_row(monkeypatch):
    """``gemm_a8w8_blockscale_bpreshuffle`` runs the 4-wave kernel a (monkeypatched) tuned row names, and
    its output equals the 8-wave's. The row is injected: the test does not depend on the shipped CSVs.
    """
    import aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave as backend
    import aiter.ops.gemm_op_a8w8 as op

    m, n, k = 3072, 6144, 8192
    xq, xs, wsh, ws = _operands(m, n, k)
    name = make_mxfp8_4wave_kernel_name(True)
    row = {"libtype": "flydsl", "kernelId": "mxfp8", "kernelName": name}
    monkeypatch.setattr(op, "get_mxscale_bpreshuffle_config", lambda *a: dict(row))
    calls = []
    orig = backend.run_gemm_a8w8_mxfp8_4wave
    monkeypatch.setattr(
        backend,
        "run_gemm_a8w8_mxfp8_4wave",
        lambda *a, **kw: calls.append(a[5]) or orig(*a, **kw),
    )
    got = op.gemm_a8w8_blockscale_bpreshuffle(xq, wsh, xs, ws, dtypes.bf16)
    assert calls == [name], "the op did not run the injected 4-wave row"
    row["kernelName"] = _8W  # the lookup now names the 8-wave row
    ref = op.gemm_a8w8_blockscale_bpreshuffle(xq, wsh, xs, ws, dtypes.bf16)
    assert torch.equal(got, ref)


@_GFX950
def test_a_row_the_kernel_does_not_take_runs_the_heuristic(monkeypatch):
    """A padded-M lookup can hand the 4-wave row an M it does not take (``fits_shape`` false, e.g. 32-bit
    buffer sizes): the call runs the generic heuristic tile instead of raising."""
    import aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave as backend
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950
    from aiter.test_common import checkAllclose

    m, n, k = 300, 512, 1024
    xq, xs, wsh, ws = _operands(m, n, k)
    ref = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, ref, _8W)
    seen = []
    monkeypatch.setattr(backend, "fits_shape", lambda *a: False)
    monkeypatch.setattr(
        backend, "run_gemm_a8w8_mxfp8_4wave", lambda *a, **kw: seen.append(1)
    )
    got = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, got, make_mxfp8_4wave_kernel_name(True))
    assert not seen
    assert checkAllclose(ref.float(), got.float(), rtol=1e-2, atol=5e-2) == 0


@_GFX950
def test_launch_rejects_malformed_operands():
    """The producer-facing entry validates what the raw-scale wrapper does, and the scale lengths."""
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import (
        _shuffled_scale,
        launch_mxfp8_4wave_shuffled,
    )

    m, n, k = 256, 512, 1024
    xq, xs, wsh, ws = _operands(m, n, k)
    xs_s, ws_s = _shuffled_scale(xs), _shuffled_scale(ws)
    out = _nan_out(m, n)
    launch_mxfp8_4wave_shuffled(xq, wsh, xs_s, ws_s, out)
    assert not out.isnan().any()
    with pytest.raises(ValueError):  # N = 384 is no whole number of 256-column tiles
        launch_mxfp8_4wave_shuffled(
            xq, wsh[:384], xs_s, ws_s[: 384 * (k // 32)], _nan_out(m, 384)
        )
    with pytest.raises(ValueError):  # a shuffled x_scale shorter than the padded rows
        launch_mxfp8_4wave_shuffled(xq, wsh, xs_s[:-1], ws_s, out)
    with pytest.raises(ValueError):  # not bf16
        launch_mxfp8_4wave_shuffled(xq, wsh, xs_s, ws_s, out.float())


@_GFX950
def test_empty_batch_returns_out():
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave import flydsl_mxfp8_4wave_gemm

    _, _, wsh, ws = _operands(256, 512, 1024)
    xq = torch.empty(0, 1024, dtype=dtypes.fp8, device="cuda")
    xs = torch.empty(0, 32, dtype=torch.uint8, device="cuda").view(dtypes.fp8_e8m0)
    out = torch.empty(0, 512, dtype=torch.bfloat16, device="cuda")
    assert flydsl_mxfp8_4wave_gemm(xq, wsh, xs, ws, out) is out


@_GFX950
def test_w_scale_cache_follows_in_place_update():
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    m, n, k = 512, 512, 1024
    xq, xs, wsh, ws = _operands(m, n, k)
    name = make_mxfp8_4wave_kernel_name(True)
    a = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, a, name)
    ws.view(torch.uint8).add_(1)  # a new weight scale in the same storage
    b = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, b, name)
    ref = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, ref, _8W)
    assert torch.equal(b, ref) and not torch.equal(a, b)


@_GFX950
def test_w_scale_cache_accepts_inference_tensor():
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    m, n, k = 512, 512, 1024
    xq, xs, wsh, ws = _operands(m, n, k)
    with torch.inference_mode():
        ws_inf = ws.clone()  # an inference tensor: no version counter
    assert ws_inf.is_inference()
    name = make_mxfp8_4wave_kernel_name(True)
    a, b, ref = _nan_out(m, n), _nan_out(m, n), _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws_inf, a, name)
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws_inf, b, name)  # cache hit
    run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws, ref, name)
    assert torch.equal(a, ref) and torch.equal(b, ref)


@_GFX950
def test_w_scale_cache_miss_in_capture_is_not_published():
    """A first call for a w_scale inside a CUDA graph capture only records the shuffle: the cache must not
    publish that buffer to eager calls or other graphs."""
    from aiter.ops.flydsl import gemm_a8w8_mxfp8_4wave as backend
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    m, n, k = 512, 512, 1024
    xq, xs, wsh, ws = _operands(m, n, k)
    name = make_mxfp8_4wave_kernel_name(True)
    warm = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(
        xq, wsh, xs, ws, warm, name
    )  # compile outside the capture
    ws2 = ws.clone()  # a scale the cache has not seen
    n_entries = len(backend._W_SCALE_CACHE)
    out = _nan_out(m, n)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_gemm_a8w8_mxfp8_gfx950(xq, wsh, xs, ws2, out, name)
    assert len(backend._W_SCALE_CACHE) == n_entries
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, warm)
    eager = _nan_out(m, n)
    run_gemm_a8w8_mxfp8_gfx950(
        xq, wsh, xs, ws2, eager, name
    )  # now cached from an eager call
    assert len(backend._W_SCALE_CACHE) == n_entries + 1
    assert torch.equal(eager, warm)


def _bmm_operands(m, b, n, k, seed=0, w_block="32x32"):
    """Batched operands as DeepSeek-V4.1's wo_a has them: x [M, b, K] with a row-major
    [M, b, K/32] scale, w [b, N, K] preshuffled with a 32x32 [b, N/32, K/32] scale
    (``w_block`` "1x32": a [b, N, K/32] one)."""
    from aiter.ops.shuffle import shuffle_weight

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, b, k, device="cuda", generator=g).to(dtypes.fp8)
    w = (torch.randn(b, n, k, device="cuda", generator=g) * 0.5).to(dtypes.fp8)
    wsh = shuffle_weight(w.view(b * n, k), layout=(16, 16)).view(b, n, k)
    xs = torch.randint(
        110, 140, (m, b, k // 32), dtype=torch.uint8, device="cuda", generator=g
    ).view(dtypes.fp8_e8m0)
    w_rows = n // 32 if w_block == "32x32" else n
    ws = torch.randint(
        110, 140, (b, w_rows, k // 32), dtype=torch.uint8, device="cuda", generator=g
    ).view(dtypes.fp8_e8m0)
    return x, wsh, xs, ws


_BMM_REF = "flydsl_bmm_mxfp8_mfma_t256x256x128_w1x4_nb2_sk1_bd1_xcd"


@_GFX950
@pytest.mark.parametrize(
    "m,b,n,k,w_block",
    [
        (300, 8, 1024, 4096, "32x32"),  # M % 32 != 0
        (2048, 8, 1024, 4096, "32x32"),
        (4224, 8, 1024, 4096, "32x32"),  # a 128x256 sub-tile remainder round
        (1000, 2, 512, 768, "32x32"),  # K % 512 == 256
        (64, 16, 256, 512, "32x32"),
        # 1x32 w_scale (shuffled by the backend): the four-load gather (row-major x_scale
        # read in the kernel) and the dwordx4 gather (shuffled x_scale)
        (300, 8, 1024, 4096, "1x32"),
        (4224, 8, 1024, 4096, "1x32"),
    ],
)
@pytest.mark.parametrize("xcd", [True, False])
@pytest.mark.parametrize("nt", [False, True])
def test_bmm_bit_identical_to_bmm_kernel(m, b, n, k, w_block, xcd, nt, monkeypatch):
    """The batched 4-wave GEMM through the bmm runner: bf16 out equals the bmm kernel's;
    the fused group-32 quant equals quantize_fp8 of it. A spy on the 4-wave launch makes a
    dispatch that falls back to the bmm heuristic fail.
    """
    import aiter.ops.flydsl.gemm_a8w8_mxfp8_4wave as backend
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8
    from aiter.ops.quant import per_1x32_mx_quant_hip

    builds = []
    orig = backend._launch
    monkeypatch.setattr(
        backend,
        "_launch",
        lambda *a, **kw: builds.append(kw) or orig(*a, **kw),
    )
    x, wsh, xs, ws = _bmm_operands(m, b, n, k, w_block=w_block)
    name = make_mxfp8_4wave_kernel_name(xcd, nt)
    ref = torch.full((m, b, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    run_bmm_a8w8_mxfp8(x, wsh, xs, ws, ref, kernel_name=_BMM_REF)
    got = torch.full_like(ref, float("nan"))
    run_bmm_a8w8_mxfp8(x, wsh, xs, ws, got, kernel_name=name)
    assert builds and all(
        kw["batch"] == b
        and kw["n_per_batch"] == n
        and not kw["fuse_quant"]
        and kw.get("b_scale_32x32", False) == (w_block == "32x32")
        for kw in builds
    ), "the call did not run the batched 4-wave kernel"
    assert torch.equal(got, ref)
    q, s = per_1x32_mx_quant_hip(
        ref.view(m, b * n), quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    # the kernel's own layout (codes then scales in one buffer) and a caller's two buffers
    nq = m * b * n
    buf = torch.full((nq + nq // 32,), 0xFF, dtype=torch.uint8, device="cuda")
    y8, ys = buf[:nq].view(dtypes.fp8).view(m, b, n), buf[nq:].view(m, b * n // 32)
    o8 = torch.empty((m, b, n), dtype=dtypes.fp8, device="cuda")
    os_ = torch.empty((m, b * n // 32), dtype=torch.uint8, device="cuda")
    for yq, yscale in ((y8, ys), (o8, os_)):
        builds.clear()
        run_bmm_a8w8_mxfp8(x, wsh, xs, ws, yq, kernel_name=name, y_scale_out=yscale)
        assert builds and all(kw["fuse_quant"] for kw in builds), "no fused quant"
        assert torch.equal(yq.view(torch.uint8), q.view(torch.uint8).view(m, b, n))
        assert torch.equal(yscale.view(torch.uint8), s.view(torch.uint8))


@_GFX950
@pytest.mark.parametrize("four_wave", [True, False])
def test_bmm_fused_quant_caps_the_scale_on_bf16_overflow(four_wave):
    """FP8 ones with both e8m0 scale bytes at 200 overflow the bf16 output (Inf): the fused
    quant of the 4-wave and the bmm kernels writes what per_1x32_mx_quant_hip does for that
    output -- the scale capped at 2^127 (0xFE), not 0xFF."""
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8
    from aiter.ops.quant import per_1x32_mx_quant_hip
    from aiter.ops.shuffle import shuffle_weight

    m, b, n, k = 64, 2, 256, 512
    x = torch.ones(m, b, k, device="cuda").to(dtypes.fp8)
    w = torch.ones(b * n, k, device="cuda").to(dtypes.fp8)
    wsh = shuffle_weight(w, layout=(16, 16)).view(b, n, k)
    xs = torch.full((m, b, k // 32), 200, dtype=torch.uint8, device="cuda")
    ws = torch.full((b, n // 32, k // 32), 200, dtype=torch.uint8, device="cuda")
    xs, ws = xs.view(dtypes.fp8_e8m0), ws.view(dtypes.fp8_e8m0)
    name = make_mxfp8_4wave_kernel_name(True) if four_wave else _BMM_REF
    y = torch.empty((m, b, n), dtype=torch.bfloat16, device="cuda")
    run_bmm_a8w8_mxfp8(x, wsh, xs, ws, y, kernel_name=name)
    assert torch.isinf(y).all()
    q, s = per_1x32_mx_quant_hip(
        y.view(m, b * n), quant_dtype=dtypes.fp8, scale_type=dtypes.fp8_e8m0
    )
    assert (s.view(torch.uint8) == 0xFE).all()
    nq = m * b * n
    buf = torch.zeros(nq + nq // 32, dtype=torch.uint8, device="cuda")
    yq, ys = buf[:nq].view(dtypes.fp8).view(m, b, n), buf[nq:]
    run_bmm_a8w8_mxfp8(x, wsh, xs, ws, yq, kernel_name=name, y_scale_out=ys)
    assert torch.equal(ys, s.view(torch.uint8).view(-1))
    assert torch.equal(yq.view(torch.uint8), q.view(torch.uint8).view(m, b, n))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-x"]))
