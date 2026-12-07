# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""A16W16 OPUS exact-kid regressions and benchmark coverage.

Usage:
    python3 op_tests/test_opus_a16w16_gemm.py --kid KID [-m M -n N -k K -b B]
    python3 op_tests/test_opus_a16w16_gemm.py --csv_file <shape_csv>
"""

import argparse
import sys
from pathlib import Path

import pytest
import torch

from aiter.benchmark_data_init import (
    DATA_DISTS,
    add_data_init_args,
    fill,
    make_generator,
)

# Skip on unsupported arch via the same probe opus uses at import time.
from aiter.ops.opus._arch import _detect_arch, _device_arch_and_cu
from aiter.ops.opus.launch_plan import _get_cached_a16w16_launch_plan

_arch_ok, _detected_gfx = _detect_arch({"gfx950", "gfx942", "gfx1250"})

from aiter.ops.opus import opus_bmm, opus_gemm
from aiter.test_common import checkAllclose, run_perftest


def _torch_ref(A: torch.Tensor, B: torch.Tensor, out_dtype):
    # A: [batch, M, K], B: [N, K] or [batch, N, K] -> bmm.
    # run_torch computes in fp32 then casts to match the opus path.
    if B.dim() == 2:
        return torch.einsum("bmk,nk->bmn", A.float(), B.float()).to(out_dtype)
    return torch.bmm(A.float(), B.float().transpose(-1, -2)).to(out_dtype)


# Keep the benchmark's public initialization choices available to external
# power/debug scripts. A16W16 has no scale tensor, so scale initialization is
# accepted by the shared CLI for compatibility but is not consumed here.
DATA_INITS = DATA_DISTS


def _make_tensor(shape, dist="norm", gen=None, const_val=1.0):
    """Build a reproducible BF16 operand under the requested distribution."""
    return fill(
        shape,
        dist,
        gen,
        dtype=torch.bfloat16,
        device="cuda",
        uniform=(-1.0, 1.0),
        constant=const_val,
    )


def _make_a(
    batch: int,
    M: int,
    K: int,
    dist: str = "norm",
    gen=None,
    const_val: float = 1.0,
) -> torch.Tensor:
    """Build batch-first activations under the requested distribution."""
    return _make_tensor((batch, M, K), dist, gen, const_val)


def _make_b(
    batch: int,
    N: int,
    K: int,
    dist: str = "norm",
    gen=None,
    const_val: float = 1.0,
) -> torch.Tensor:
    """Build batch-first physical weights for the exact BMM path."""
    B2D = _make_tensor((N, K), dist, gen, const_val)
    return B2D.unsqueeze(0).expand(batch, -1, -1).contiguous()


def _run_exact_a16w16(
    A: torch.Tensor,
    B: torch.Tensor,
    Y: torch.Tensor,
    *,
    kid: int,
    split_k: int,
    use_graph: bool,
):
    kwargs = {"family": "a16w16", "kid": kid, "split_k": split_k}
    if not use_graph:
        return run_perftest(opus_bmm, A, B, Y, **kwargs)

    arch, cu_num = _device_arch_and_cu(A.device)
    plan = _get_cached_a16w16_launch_plan(
        arch,
        A.shape[1],
        B.shape[1],
        A.shape[2],
        A.shape[0],
        cu_num,
        False,
        A.dtype,
        Y.dtype,
        kid,
        split_k,
    )
    workspace = (
        torch.empty(
            plan.workspace_spec.shape,
            dtype=plan.workspace_spec.dtype,
            device=A.device,
        )
        if plan.workspace_spec is not None
        else None
    )
    kwargs["workspace"] = workspace

    opus_bmm(A, B, Y, **kwargs)
    current = torch.cuda.current_stream(A.device)
    side = torch.cuda.Stream(device=A.device)
    side.wait_stream(current)
    with torch.cuda.stream(side):
        opus_bmm(A, B, Y, **kwargs)
    side.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        opus_bmm(A, B, Y, **kwargs)
    current.wait_stream(side)
    _, us = run_perftest(graph.replay, use_cuda_event=True)
    return Y, us


def run_a16w16_case(
    batch: int,
    M: int,
    N: int,
    K: int,
    *,
    kid: int,
    split_k: int = 0,
    out_dtype=torch.bfloat16,
    use_graph: bool = False,
    dist: str = "norm",
    gen=None,
    const_val: float = 1.0,
):
    A = _make_a(batch, M, K, dist, gen, const_val)
    B = _make_b(batch, N, K, dist, gen, const_val)
    Y = torch.empty((batch, M, N), device="cuda", dtype=out_dtype)

    ref = _torch_ref(A, B, out_dtype)

    Y, us = _run_exact_a16w16(
        A,
        B,
        Y,
        kid=kid,
        split_k=split_k,
        use_graph=use_graph,
    )

    err = checkAllclose(
        Y,
        ref,
        msg=f"a16w16 b={batch} m={M} n={N} k={K}",
        rtol=0.1,
        atol=0.5,
    )
    flops = 2.0 * batch * M * N * K
    tflops = flops / us / 1e6
    print(
        f"[a16w16] batch={batch} M={M} N={N} K={K} dtype={out_dtype} "
        f"| {us:.1f}us | {tflops:.2f} TFLOPs | err={err}"
    )
    return err


def load_shapes_from_csv(csv_path, *, default_kid=None, default_split_k=0):
    import pandas as pd

    df = pd.read_csv(csv_path)
    kid_column = next(
        (name for name in ("kernelId", "solidx", "kid") if name in df), None
    )
    split_column = next((name for name in ("splitK", "split_k") if name in df), None)
    if kid_column is None and default_kid is None:
        raise ValueError(
            "exact-kid CSV sweep needs a kernelId/solidx/kid column or --kid"
        )
    rows = []
    for row in df.to_dict("records"):
        rows.append(
            (
                int(row["M"]),
                int(row["N"]),
                int(row["K"]),
                int(default_kid if default_kid is not None else row[kid_column]),
                (
                    int(row[split_column])
                    if split_column is not None
                    else int(default_split_k)
                ),
            )
        )
    return list(dict.fromkeys(rows))


def run_a16w16_csv_sweep(
    csv_path: str,
    batch: int = 1,
    *,
    kid: int | None = None,
    split_k: int = 0,
    out_dtype=torch.bfloat16,
    use_graph: bool = False,
    dist: str = "norm",
    gen=None,
    const_val: float = 1.0,
):
    shapes = load_shapes_from_csv(csv_path, default_kid=kid, default_split_k=split_k)
    return _run_a16w16_sweep(
        shapes,
        source=csv_path,
        batch=batch,
        out_dtype=out_dtype,
        use_graph=use_graph,
        dist=dist,
        gen=gen,
        const_val=const_val,
    )


def _run_a16w16_sweep(
    shapes,
    *,
    source: str,
    batch: int,
    out_dtype: torch.dtype,
    use_graph: bool,
    dist: str,
    gen,
    const_val: float,
):
    print(f"\n{'=' * 80}")
    mode = "graph" if use_graph else "eager"
    print(
        f"a16w16 sweep from {source}: {len(shapes)} unique shapes, "
        f"batch={batch}, mode={mode}"
    )
    print("=" * 80)
    passed = failed = 0
    for M, N, K, row_kid, row_split_k in shapes:
        tag = (
            f"a16w16 b={batch} M={M} N={N} K={K} "
            f"kid={row_kid} split_k={row_split_k}"
        )
        try:
            A = _make_a(batch, M, K, dist, gen, const_val)
            B = _make_b(batch, N, K, dist, gen, const_val)
            Y = torch.empty((batch, M, N), device="cuda", dtype=out_dtype)
            ref = _torch_ref(A, B, out_dtype)
            Y, us = _run_exact_a16w16(
                A,
                B,
                Y,
                kid=row_kid,
                split_k=row_split_k,
                use_graph=use_graph,
            )
            err = checkAllclose(Y, ref, msg=tag, rtol=0.1, atol=0.5)
            tflops = 2.0 * batch * M * N * K / us / 1e6
            print(f"[PASS] {tag} | {us:.1f}us | {tflops:.2f} TFLOPs | err={err}")
            passed += 1
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {tag} | {type(e).__name__}: {e}")
            failed += 1
    print(f"\nSummary: {passed} passed, {failed} failed out of {len(shapes)}")
    return failed == 0


def _runtime_arch() -> str | None:
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return str(props.gcnArchName).split(":", 1)[0].lower()


def _assert_matches_golden(actual, A, B, bias=None):
    golden = A.float() @ B.float().transpose(-1, -2)
    if bias is not None:
        golden = golden + bias.float()
    # BF16 output has one final rounding; fp32 output is normally much tighter.
    atol = 0.5 if actual.dtype == torch.bfloat16 else 0.05
    rtol = 0.03 if actual.dtype == torch.bfloat16 else 1e-3
    torch.testing.assert_close(actual.float(), golden, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("kid", "M", "N", "K", "split_k"),
    ((6, 64, 64, 512, 2), (92, 192, 256, 128, 0)),
)
def test_gfx950_logical_2d_gemm_matches_torch(kid, M, N, K, split_k):
    """The public GEMM adapter adds only a no-copy batch-one raw view."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    torch.manual_seed(0x2D950 + kid)
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    actual = opus_gemm(A, B, Y, family="a16w16", kid=kid, split_k=split_k)
    torch.cuda.synchronize()
    assert actual is Y
    _assert_matches_golden(actual, A, B)


def test_gfx950_batch_first_bmm_matches_torch():
    """The public BMM contract preserves a real batch dimension."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    torch.manual_seed(0xB950)
    A = torch.randn((2, 192, 128), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((2, 256, 128), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((2, 192, 256), device="cuda", dtype=torch.bfloat16)
    actual = opus_bmm(A, B, Y, family="a16w16", kid=92)
    torch.cuda.synchronize()
    assert actual is Y
    _assert_matches_golden(actual, A, B)


@pytest.mark.parametrize(
    ("arch", "kid", "M", "N", "K", "split_k", "out_dtype"),
    [
        ("gfx950", 6, 64, 64, 512, 2, torch.bfloat16),
        ("gfx950", 6, 64, 64, 512, 2, torch.float32),
        ("gfx942", 4, 128, 128, 512, 2, torch.float32),
        ("gfx942", 9, 128, 128, 512, 2, torch.bfloat16),
        ("gfx1250", 0, 16, 32, 512, 2, torch.bfloat16),
        ("gfx1250", 0, 16, 32, 512, 2, torch.float32),
    ],
)
def test_split_k_matches_torch_golden(arch, kid, M, N, K, split_k, out_dtype):
    if _runtime_arch() != arch:
        pytest.skip(f"requires {arch} hardware")
    torch.manual_seed(8192 + kid)
    A = torch.randn((1, M, K), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((1, N, K), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((1, M, N), device="cuda", dtype=out_dtype)
    actual = opus_bmm(
        A,
        B,
        Y,
        family="a16w16",
        kid=kid,
        split_k=split_k,
    )
    torch.cuda.synchronize()
    _assert_matches_golden(actual, A, B)


@pytest.mark.parametrize("workspace_splits", (None, 1, 16))
def test_gfx942_short_k_auto_split_matches_torch(workspace_splits):
    if _runtime_arch() != "gfx942":
        pytest.skip("requires gfx942 hardware")
    torch.manual_seed(10201)
    A = torch.randn((1, 128), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((64, 128), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((1, 64), device="cuda", dtype=torch.bfloat16)
    # kid 5 uses FP32 workspace with 64x64 tiles. The short K launches
    # one split; a caller may provide either one slice or a larger workspace.
    workspace = (
        None
        if workspace_splits is None
        else torch.empty(
            (workspace_splits, 1, 64, 64), device="cuda", dtype=torch.float32
        )
    )
    actual = opus_gemm(A, B, Y, family="a16w16", kid=5, split_k=0, workspace=workspace)
    torch.cuda.synchronize()
    _assert_matches_golden(actual, A, B)


@pytest.mark.parametrize("kid", (92, 135))
def test_gfx950_mono_fp32_overwrites_poisoned_output(kid):
    """Regress the ordinary and 4G-safe mono FP32 physical-store paths."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")

    torch.manual_seed(0x950000 + kid)
    A = torch.randn((1, 192, 128), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((1, 256, 128), device="cuda", dtype=torch.bfloat16)
    out = torch.full((1, 192, 256), 12345.0, device="cuda", dtype=torch.float32)

    actual = opus_bmm(
        A,
        B,
        out,
        family="a16w16",
        kid=kid,
    )
    torch.cuda.synchronize()

    assert actual is out
    assert int((actual != 12345.0).sum().item()) == actual.numel()
    _assert_matches_golden(actual, A, B)


def test_gfx950_xcd_swizzle_tail_writes_every_tile():
    """The XCD swizzle's tail must cover every tile."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")

    torch.manual_seed(0x5848)
    # 13x20 tiles: the swizzle covers 256 of 260 at 4 or 8 dies, ending inside
    # the last row group, which has 5 rows, fewer than SWIZZLE_W = 8.
    M = 13 * 256
    N = 20 * 256
    A = torch.randn((1, M, 256), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((1, N, 256), device="cuda", dtype=torch.bfloat16)
    out = torch.full((1, M, N), float("nan"), device="cuda", dtype=torch.bfloat16)

    # kid 5 is the a16w16 pipeline with 256x256 tiles.
    actual = opus_bmm(A, B, out, family="a16w16", kid=5)
    torch.cuda.synchronize()

    assert not actual.isnan().any()
    _assert_matches_golden(actual, A, B)


def test_gfx950_bias_dtype_rules_and_numerics():
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    A = torch.randn((1, 64, 512), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((1, 64, 512), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((64,), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((1, 64, 64), device="cuda", dtype=torch.bfloat16)
    actual = opus_bmm(
        A,
        B,
        Y,
        family="a16w16",
        kid=6,
        bias=bias,
        split_k=2,
    )
    torch.cuda.synchronize()
    _assert_matches_golden(actual, A, B, bias)

    with pytest.raises(RuntimeError, match="bias dtype must match Y dtype"):
        opus_bmm(
            A,
            B,
            Y,
            family="a16w16",
            kid=6,
            bias=bias.float(),
            split_k=2,
        )


def test_gfx942_workspace_kid_rejects_bias_without_framework_fallback():
    if _runtime_arch() != "gfx942":
        pytest.skip("requires gfx942 hardware")
    A = torch.randn((1, 128, 4096), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((1, 256, 4096), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((1, 128, 256), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((256,), device="cuda", dtype=torch.float32)

    with pytest.raises(ValueError, match="rejects bias on split-K kernels"):
        opus_bmm(
            A,
            B,
            Y,
            family="a16w16",
            kid=5,
            bias=bias,
            split_k=2,
        )


def test_gfx1250_bf16_output_accepts_fp32_bias():
    if _runtime_arch() != "gfx1250":
        pytest.skip("requires gfx1250 hardware")
    A = torch.randn((1, 16, 512), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((1, 32, 512), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((1, 16, 32), device="cuda", dtype=torch.bfloat16)
    bias = torch.randn((32,), device="cuda", dtype=torch.float32)
    actual = opus_bmm(
        A,
        B,
        Y,
        family="a16w16",
        kid=0,
        bias=bias,
        split_k=2,
    )
    torch.cuda.synchronize()
    _assert_matches_golden(actual, A, B, bias)


@pytest.mark.parametrize(
    ("arch", "kid", "K", "split_k", "launch_split_k", "expected_shape"),
    (
        ("gfx942", 5, 128, 0, 1, (1, 1, 64, 64)),
        ("gfx942", 5, 128, 16, 1, (1, 1, 64, 64)),
        ("gfx942", 5, 512, 0, 4, (4, 1, 64, 64)),
        ("gfx1250", 0, 128, 2, 1, None),
    ),
)
def test_a16w16_split_k_plan_converges_before_workspace(
    arch, kid, K, split_k, launch_split_k, expected_shape
):
    args = _a16_policy_args(arch, 1, 64, K)
    if arch == "gfx942":
        args["cu_num"] = 80
    plan = _get_cached_a16w16_launch_plan(**args, kid=kid, split_k=split_k)

    assert plan.resolved_kid == kid
    assert plan.workspace_capacity_split_k == launch_split_k
    assert plan.abi_split_k == launch_split_k
    assert plan.workspace_spec is not None
    assert plan.workspace_spec.shape[0] == launch_split_k
    if expected_shape is not None:
        assert plan.workspace_spec.shape == expected_shape
    assert plan.workspace_spec.dtype == torch.float32


@pytest.mark.parametrize(
    ("K", "caller_splits", "allocated_splits", "launch_split_k"),
    ((128, None, 1, 1), (512, None, 4, 4), (128, 16, 16, 1)),
)
def test_gfx942_workspace_allocation_and_launch_split_k(
    monkeypatch, K, caller_splits, allocated_splits, launch_split_k
):
    from aiter.ops.opus import dispatch, gemm_op_a16w16

    calls = []

    def capture(_A, _B, _Y, _bias, workspace, kid, split_k):
        calls.append((workspace, kid, split_k))

    monkeypatch.setattr(dispatch, "_device_arch_and_cu", lambda _: ("gfx942", 80))
    monkeypatch.setattr(gemm_op_a16w16, "_device_arch_and_cu", lambda _: ("gfx942", 80))
    monkeypatch.setattr(gemm_op_a16w16, "_opus_gemm_a16w16_launch_raw", capture)
    A = torch.empty((1, K), device="meta", dtype=torch.bfloat16)
    B = torch.empty((64, K), device="meta", dtype=torch.bfloat16)
    Y = torch.empty((1, 64), device="meta", dtype=torch.bfloat16)
    workspace = (
        None
        if caller_splits is None
        else torch.empty((caller_splits, 1, 64, 64), device="meta", dtype=torch.float32)
    )

    assert (
        opus_gemm(A, B, Y, family="a16w16", kid=5, split_k=0, workspace=workspace) is Y
    )
    assert len(calls) == 1
    actual_workspace, actual_kid, actual_split_k = calls[0]
    assert (actual_kid, actual_split_k) == (5, launch_split_k)
    assert actual_workspace.shape == (allocated_splits, 1, 64, 64)
    assert actual_workspace.dtype == torch.float32
    if workspace is not None:
        assert actual_workspace is workspace


@pytest.mark.parametrize(
    ("arch", "kid", "K", "split_k", "error"),
    (
        ("gfx942", 5, 64, 0, "too small for gfx942"),
        ("gfx942", 5, 192, 0, "needs even loops per split"),
        ("gfx950", 6, 128, 3, "too small for gfx950"),
    ),
)
def test_a16w16_launch_plan_preserves_split_k_limits(arch, kid, K, split_k, error):
    with pytest.raises(ValueError, match=error):
        _get_cached_a16w16_launch_plan(
            **_a16_policy_args(arch, 1, 64, K), kid=kid, split_k=split_k
        )


@pytest.mark.parametrize("arch", ("gfx942", "gfx950", "gfx1250"))
def test_a16w16_launch_plan_refuses_4gib_operands_without_4g_safe(arch):
    """Kids without 64-bit operand addressing refuse an A, B or C of 4 GiB;
    one 256-wide step below, no kid is refused for size."""
    from aiter.ops.opus.launch_plan import (
        _GFX1250_CO_TAGS,
        _build_a16w16_launch_plan,
    )
    from csrc.opus_gemm.opus_gemm_common import get_kernel_instance, get_registry

    def size_error(kid, M, N, K):
        try:
            _build_a16w16_launch_plan(
                **_a16_policy_args(arch, M, N, K), kid=kid, split_k=0
            )
        except ValueError as exc:
            return "uses 32-bit operand offsets" in str(exc)
        return False

    cu_num = _a16_policy_args(arch, 1, 1, 1)["cu_num"]
    k = 1024
    rows = (1 << 32) // (2 * k)
    at_limit = ((rows, 256, k), (256, rows, k), (16384, 131072, k))
    below = ((rows - 256, 256, k), (256, rows - 256, k), (16384, 130816, k))
    limited = 0
    for kid in sorted(get_registry("a16w16", arch, cu_num)):
        instance = get_kernel_instance(
            arch, "a16w16", kid, torch.bfloat16, cu_num=cu_num
        )
        if instance is None:
            continue
        expect = not instance.is_4g_safe and instance.kernel_tag not in _GFX1250_CO_TAGS
        limited += expect
        for shape in at_limit:
            assert size_error(kid, *shape) == expect, (kid, shape)
        for shape in below:
            assert not size_error(kid, *shape), (kid, shape)
    assert limited > 0


def test_gfx950_fp32_output_limit_follows_c_addressing():
    """Persistent (30) and mono-tile (92) kids size C's descriptor in bytes and
    left tiles unwritten at a 4 GiB fp32 C. Split-barrier kids (5, 102) offset
    C in int elements and computed an 8 GiB fp32 C (2^31 elements) correctly,
    so their fp32 limit is 2^31 elements."""
    from aiter.ops.opus.launch_plan import _build_a16w16_launch_plan

    def refused(kid, N):
        args = _a16_policy_args("gfx950", 16384, N, 128)
        args["output_dtype"] = torch.float32
        try:
            _build_a16w16_launch_plan(**args, kid=kid, split_k=0)
        except ValueError as exc:
            assert "uses 32-bit operand offsets" in str(exc)
            return True
        return False

    for kid in (30, 92):
        assert not refused(kid, 65280)
        assert refused(kid, 65536)
    for kid in (5, 102):
        assert not refused(kid, 65536)
        assert not refused(kid, 130816)
        assert refused(kid, 131072)


def test_gfx950_split_k_kid_refuses_4gib_workspace():
    """The fp32 split-K workspace is split_k x M x N; kid 6 returned wrong
    values once it reached 4 GiB, even with a 0.25 GiB C."""
    from aiter.ops.opus.launch_plan import _build_a16w16_launch_plan

    def plan(M, N, K, split_k):
        return _build_a16w16_launch_plan(
            **_a16_policy_args("gfx950", M, N, K), kid=6, split_k=split_k
        )

    assert plan(16384, 16128, 1024, 4).abi_split_k == 4
    assert plan(8192, 16128, 2048, 8).abi_split_k == 8
    for shape in (
        (16384, 16384, 1024, 4),
        (8192, 16384, 2048, 8),
        (16384, 130816, 256, 1),
    ):
        with pytest.raises(ValueError, match="workspace.*smaller than 4 GiB"):
            plan(*shape)


def test_gfx950_tuned_row_without_4g_safe_falls_through_at_4gib():
    """tuned_gemm drops an OPUS row whose plan is refused and tries the next
    padded row or the default backend."""
    from aiter.ops.opus.policy import resolve_a16w16_tuned_candidate

    def resolve(kid, N):
        return resolve_a16w16_tuned_candidate(
            **_a16_policy_args("gfx950", 16384, N, 512), requested_kid=kid
        )

    assert resolve(5, 130816) is not None
    assert resolve(5, 131072) is None
    assert resolve(120, 131072) is not None


def test_gfx950_kid_without_4g_safe_rejects_4gib_output():
    """Kid 5 refuses a 4 GiB C before launching; its 4g_safe twin, kid 120,
    computes the same shape."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    M, N, K = 16384, 131072, 128
    free, _ = torch.cuda.mem_get_info()
    if free < 6 << 30:
        pytest.skip("needs 6 GiB of free GPU memory")
    torch.manual_seed(0x2032)
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((N, K), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="32-bit operand offsets"):
        opus_gemm(A, B, Y, family="a16w16", kid=5)
    opus_gemm(A, B, Y, family="a16w16", kid=120)
    torch.cuda.synchronize()
    _assert_matches_golden(Y[-256:], A[-256:], B)


def test_gfx1250_split_k_reducer_row_limit():
    from csrc.opus_gemm.opus_gemm_common import (
        gfx1250_clusterlaunch_kernels_list,
        gfx1250_kernels_list,
    )

    for instances in (gfx1250_kernels_list, gfx1250_clusterlaunch_kernels_list):
        assert instances
        kid = min(instances)
        instance = instances[kid]
        args = _a16_policy_args("gfx1250", 65535, instance.B_N, 2 * instance.B_K)
        plan = _get_cached_a16w16_launch_plan(**args, kid=kid, split_k=2)
        assert plan.workspace_spec.dtype == torch.float32

        args["M"] = 65536
        with pytest.raises(ValueError, match="requires M <= 65535"):
            _get_cached_a16w16_launch_plan(**args, kid=kid, split_k=2)


def test_global_a16_stale_opus_row_keeps_framework_fallback(monkeypatch):
    import aiter.tuned_gemm as tuned

    warnings = []
    key = (
        "gfx942",
        304,
        32,
        256,
        1024,
        False,
        str(torch.bfloat16),
        str(torch.bfloat16),
        False,
        False,
    )
    row = {"libtype": "opus", "solidx": 999999, "splitK": 2, "kernelName": ""}
    monkeypatch.setattr(tuned, "get_GEMM_A16W16_config_", lambda: {key: row})
    monkeypatch.setattr(tuned, "get_gfx_runtime", lambda: "gfx942")
    monkeypatch.setattr(tuned, "get_cu_num", lambda: 304)
    # Revisit the stale key in both padded lookups without the native helper.
    monkeypatch.setattr(tuned, "get_padded_m", lambda M, _N, _K, _gl: M)
    monkeypatch.setattr(tuned, "_opus_launch", object())
    monkeypatch.setattr(
        tuned.logger,
        "warning",
        lambda message, *args: warnings.append(message % args),
    )
    tuned.get_GEMM_A16W16_config.cache_clear()
    try:
        config = tuned.get_GEMM_A16W16_config(
            32,
            256,
            1024,
            False,
            str(torch.bfloat16),
            str(torch.bfloat16),
        )
    finally:
        tuned.get_GEMM_A16W16_config.cache_clear()

    assert (config["libtype"], config["solidx"]) == ("torch", 0)
    stale_warnings = [
        message
        for message in warnings
        if message.startswith("Ignoring invalid OPUS tuned row")
    ]
    assert len(stale_warnings) == 1
    assert "kid=999999, splitK=2" in stale_warnings[0]


def _capture_shape_driven_opus_launch(monkeypatch, *, arch, tuned_config):
    from aiter.ops import opus
    from aiter.ops.opus import gemm_op_a16w16, policy

    calls = []

    def capture(operation):
        def fake_launch(XQ, WQ, Y, **kwargs):
            calls.append((operation, XQ, WQ, Y, kwargs))
            return Y

        return fake_launch

    monkeypatch.setattr(
        gemm_op_a16w16,
        "_device_arch_and_cu",
        lambda _device: (arch, {"gfx950": 256, "gfx942": 304, "gfx1250": 256}[arch]),
    )
    monkeypatch.setattr(
        policy,
        "lookup_a16w16_opus_config",
        lambda **_kwargs: tuned_config,
    )
    monkeypatch.setattr(gemm_op_a16w16, "_launch_a16w16_gemm", capture("gemm"))
    monkeypatch.setattr(gemm_op_a16w16, "_launch_a16w16_bmm", capture("bmm"))
    return opus, calls


def _a16_policy_args(arch, M, N, K):
    return {
        "arch": arch,
        "M": M,
        "N": N,
        "K": K,
        "batch": 1,
        "cu_num": {"gfx950": 256, "gfx942": 304, "gfx1250": 256}[arch],
        "has_bias": False,
        "input_dtype": torch.bfloat16,
        "output_dtype": torch.bfloat16,
    }


def _mock_a16w16_policy_csv(monkeypatch, read_csv):
    from types import SimpleNamespace

    from aiter.ops.opus import policy

    monkeypatch.setattr(
        policy,
        "AITER_CONFIGS",
        SimpleNamespace(AITER_CONFIG_GEMM_BF16_FILE="test.csv"),
    )
    monkeypatch.setattr(policy.pd, "read_csv", read_csv)
    policy._load_a16w16_opus_tuned.cache_clear()
    return policy


@pytest.mark.parametrize("case", ("missing", "empty", "partial", "unreadable"))
def test_a16w16_policy_loader_bad_csv_is_a_miss(monkeypatch, case):
    import pandas as pd

    warnings = []
    errors = {
        "missing": FileNotFoundError(),
        "empty": pd.errors.EmptyDataError("empty CSV"),
        "unreadable": pd.errors.ParserError("bad CSV"),
    }

    def read_csv(_path):
        if case in errors:
            raise errors[case]
        return pd.DataFrame({"libtype": ["opus"], "solidx": [6]})

    policy = _mock_a16w16_policy_csv(monkeypatch, read_csv)
    monkeypatch.setattr(
        policy.logger,
        "warning",
        lambda *args, **_kwargs: warnings.append(args),
    )
    try:
        assert policy._load_a16w16_opus_tuned() == {}
        assert bool(warnings) == (case in ("partial", "unreadable"))
    finally:
        policy._load_a16w16_opus_tuned.cache_clear()


def test_a16w16_policy_loader_skips_malformed_kid_and_splitk_rows(monkeypatch):
    import pandas as pd

    from aiter.ops.opus import policy

    key = (
        "gfx950",
        256,
        128,
        64,
        512,
        False,
        "torch.bfloat16",
        "torch.bfloat16",
        False,
        False,
    )
    columns = (
        *policy._A16W16_TUNED_KEY_COLUMNS,
        "libtype",
        "solidx",
        "splitK",
        "us",
    )
    rows = [
        (*key, "opus", "not-a-kid", 2, 1.0),
        (*key, "opus", 6, "not-a-split", 1.5),
        (*key, "opus", 6, -1, 1.75),
        (*key, "opus", "6", "2", 2.0),
    ]
    policy = _mock_a16w16_policy_csv(
        monkeypatch, lambda _path: pd.DataFrame(rows, columns=columns)
    )
    try:
        configs = policy._load_a16w16_opus_tuned()
        assert [(row["solidx"], row["splitK"]) for row in configs.values()] == [(6, 2)]
    finally:
        policy._load_a16w16_opus_tuned.cache_clear()


def test_shape_driven_opus_selection_and_rank_route(monkeypatch):
    from aiter.ops.opus import gemm_op_a16w16, policy

    tuned = [None]
    opus, calls = _capture_shape_driven_opus_launch(
        monkeypatch, arch="gfx950", tuned_config=None
    )
    monkeypatch.setattr(policy, "lookup_a16w16_opus_config", lambda **_kwargs: tuned[0])
    A = torch.empty((128, 512), device="meta", dtype=torch.bfloat16)
    B = torch.empty((64, 512), device="meta", dtype=torch.bfloat16)

    opus.gemm_a16w16_opus(A, B)
    tuned[0] = {"solidx": 6, "splitK": 2}
    opus.gemm_a16w16_opus(A, B)
    opus.gemm_a16w16_opus(A, B, kernelId=12, splitK=3)
    tuned[0] = None
    opus.gemm_a16w16_opus(
        A.unsqueeze(0).expand(2, -1, -1).contiguous(),
        B.unsqueeze(0).expand(2, -1, -1).contiguous(),
    )

    assert [(op, args["kid"], args["split_k"]) for op, *_, args in calls] == [
        ("gemm", 52, 0),
        ("gemm", 6, 2),
        ("gemm", 12, 3),
        ("bmm", 52, 0),
    ]
    tuned[0] = {"solidx": -1, "splitK": 0}
    warnings = []
    gemm_op_a16w16._warn_invalid_a16w16_tuned_row.cache_clear()
    monkeypatch.setattr(gemm_op_a16w16.logger, "warning", warnings.append)
    try:
        opus.gemm_a16w16_opus(A, B)
        opus.gemm_a16w16_opus(A, B)
    finally:
        gemm_op_a16w16._warn_invalid_a16w16_tuned_row.cache_clear()

    assert [(op, args["kid"], args["split_k"]) for op, *_, args in calls[-2:]] == [
        ("gemm", 52, 0),
        ("gemm", 52, 0),
    ]
    assert len(warnings) == 1
    assert "kid=-1, splitK=0" in warnings[0]


@pytest.mark.parametrize("kid", (9, 10, 11))
def test_gfx942_exact_plan_rejects_non_exact_n_bf16_workspace_kid(kid):
    with pytest.raises(ValueError, match=rf"gfx942 exact kid {kid} requires N"):
        _get_cached_a16w16_launch_plan(
            "gfx942",
            256,
            1000,
            4096,
            1,
            304,
            False,
            torch.bfloat16,
            torch.bfloat16,
            kid,
            2,
        )


@pytest.mark.parametrize(
    ("selection", "requested_kid", "resolved_kid"),
    (("explicit", 9, 4), ("tuned", 10, 6)),
)
def test_gfx942_compat_redirects_non_exact_n_bf16_workspace_kid(
    monkeypatch, selection, requested_kid, resolved_kid
):
    tuned_config = (
        {"solidx": requested_kid, "splitK": 2} if selection == "tuned" else None
    )
    opus, calls = _capture_shape_driven_opus_launch(
        monkeypatch, arch="gfx942", tuned_config=tuned_config
    )
    A = torch.empty((256, 4096), device="meta", dtype=torch.bfloat16)
    B = torch.empty((1000, 4096), device="meta", dtype=torch.bfloat16)
    kwargs = {"kernelId": requested_kid, "splitK": 2} if selection == "explicit" else {}

    opus.gemm_a16w16_opus(A, B, **kwargs)

    assert [(op, args["kid"], args["split_k"]) for op, *_, args in calls] == [
        ("gemm", resolved_kid, 2)
    ]


def test_gfx942_compat_rejects_non_exact_n_bf16_workspace_kid_without_sibling(
    monkeypatch,
):
    from aiter.ops.opus import gemm_op_a16w16, policy

    monkeypatch.setattr(
        gemm_op_a16w16,
        "_device_arch_and_cu",
        lambda _device: ("gfx942", 304),
    )
    monkeypatch.setattr(policy, "lookup_a16w16_opus_config", lambda **_kwargs: None)
    A = torch.empty((256, 4096), device="meta", dtype=torch.bfloat16)
    B = torch.empty((1000, 4096), device="meta", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="gfx942 exact kid 11 requires N"):
        gemm_op_a16w16.gemm_a16w16_opus(A, B, kernelId=11, splitK=2)


def test_legacy_a16w16_tune_routes_to_family_executor(monkeypatch):
    from aiter.ops import deepgemm
    from aiter.ops.opus import gemm_op_a16w16

    calls = []

    def capture(XQ, WQ, Y, bias=None, **kwargs):
        calls.append((XQ, WQ, Y, bias, kwargs))
        return Y

    monkeypatch.setattr(gemm_op_a16w16, "_execute_a16w16", capture)
    monkeypatch.setattr(
        gemm_op_a16w16,
        "_launch_a16w16_gemm",
        lambda *_args, **_kwargs: pytest.fail("compatibility used public GEMM route"),
    )
    monkeypatch.setattr(
        gemm_op_a16w16,
        "_launch_a16w16_bmm",
        lambda *_args, **_kwargs: pytest.fail("GEMM compatibility used BMM"),
    )
    XQ = torch.empty((1, 8, 16), device="meta", dtype=torch.bfloat16)
    WQ = torch.empty((1, 32, 16), device="meta", dtype=torch.bfloat16)
    Y = torch.empty((1, 8, 32), device="meta", dtype=torch.bfloat16)

    assert gemm_op_a16w16.opus_gemm_a16w16_tune(XQ, WQ, Y, 12, 3) is Y
    assert gemm_op_a16w16.opus_gemm_a16w16_tune(XQ, WQ, Y, 13, splitK=4) is Y
    with pytest.warns(DeprecationWarning, match="has moved"):
        assert deepgemm.opus_gemm_a16w16_tune(XQ, WQ, Y, 14, 5) is Y
    assert [
        (tuple(xq.shape), tuple(wq.shape), tuple(y.shape), bias, kwargs)
        for xq, wq, y, bias, kwargs in calls
    ] == [
        ((1, 8, 16), (1, 32, 16), (1, 8, 32), None, {"kid": 12, "split_k": 3}),
        ((1, 8, 16), (1, 32, 16), (1, 8, 32), None, {"kid": 13, "split_k": 4}),
        ((1, 8, 16), (1, 32, 16), (1, 8, 32), None, {"kid": 14, "split_k": 5}),
    ]


@pytest.mark.parametrize("arch", ("gfx950", "gfx1250"))
def test_shape_driven_opus_heuristic_rejects_over_4g_shape(arch):
    from aiter.ops.opus.policy import resolve_a16w16_heuristic_candidate

    with pytest.raises(RuntimeError, match="refuses >4 GiB shape"):
        resolve_a16w16_heuristic_candidate(**_a16_policy_args(arch, 1, 1, 1 << 31))


def test_gfx950_heuristic_does_not_try_secondary_kids(monkeypatch):
    from aiter.ops.opus import policy

    attempted = []
    monkeypatch.setattr(
        policy,
        "select_a16w16_heuristic_kid",
        lambda **_kwargs: 52,
    )

    def reject_candidate(**kwargs):
        attempted.append(kwargs["kid"])

    monkeypatch.setattr(policy, "_resolve_a16w16_candidate", reject_candidate)
    plan = policy.resolve_a16w16_heuristic_candidate(
        **_a16_policy_args("gfx950", 128, 64, 512)
    )

    assert plan is None
    assert attempted == [52]


# ---- partial-K contract (ROCm/aiter#5954) --------------------------------
# The gfx950 split-barrier, persistent, mono_tile (each with a 4g_safe form) and
# flatmm_splitk pipelines (A16W16_K_TAIL_MASKED_TAGS) zero the K tail (k >= K) of
# the A and B register fragments in the last K tile, so a partial K must give the
# same result whatever bytes (including NaN/Inf) sit past logical K in each row.
# Any other gfx950 tag stays alignment-required (a16w16_requires_k_aligned) and is
# tested separately below.
#
# GPU coverage depends on the build. A default build compiles kids
# 6, 12, 14, 30, 52, 58, 60, 76 (DEFAULT_COMPILED_KIDS_GFX950) plus the kids named
# by tuned rows; on the CI build that includes 5 (split-barrier), 120 (4g_safe
# split-barrier), 135 (4g_safe mono_tile) and 47 (B_K=32 split-barrier). The
# cases that name other kids (2, 117, 121, 92, ...) skip with a reason where the
# kid is not compiled and run on a build with the full registry.

_PARTIAL_K_PADS = (0.0, 1.0, -3.0, float("nan"), float("inf"))


def _gfx950_a16_registry():
    from csrc.opus_gemm.opus_gemm_common import KERNEL_REGISTRY

    return KERNEL_REGISTRY["a16w16"]["gfx950"][256]


def _gfx950_masked_registry():
    """The registry restricted to the tags that mask the K tail."""
    from csrc.opus_gemm.opus_gemm_common import A16W16_K_TAIL_MASKED_TAGS

    return {
        kid: inst
        for kid, inst in _gfx950_a16_registry().items()
        if inst.kernel_tag in A16W16_K_TAIL_MASKED_TAGS
    }


def _gfx950_masked_pipelines():
    """(tag, is_4g_safe) forms of the masked tags, e.g. ("a16w16", True)."""
    return sorted(
        {(i.kernel_tag, i.is_4g_safe) for i in _gfx950_masked_registry().values()}
    )


def _k_tiles(kid, K):
    block_k = _gfx950_a16_registry()[kid].B_K
    return (K + block_k - 1) // block_k


def _launch_or_skip_uncompiled(kid, A, B, Y):
    try:
        return opus_bmm(A, B, Y, family="a16w16", kid=kid, split_k=0)
    except RuntimeError as exc:
        if "is not compiled in the current OPUS module" in str(exc):
            pytest.skip(f"kid {kid} is not compiled in this build")
        raise


def _padded_k_operand(rows, K, row_stride, pad, gen):
    """Return a [1, rows, K] view whose physical rows are row_stride wide."""
    buf = torch.full((1, rows, row_stride), pad, device="cuda", dtype=torch.bfloat16)
    buf[:, :, :K] = torch.randn(
        (1, rows, K), device="cuda", dtype=torch.bfloat16, generator=gen
    )
    return buf[:, :, :K]


def _k_operands(rows, K, pad, gen):
    """A [1, rows, K] operand: contiguous (stride == K) or padded rows."""
    if pad == "contiguous":
        return torch.randn(
            (1, rows, K), device="cuda", dtype=torch.bfloat16, generator=gen
        )
    return _padded_k_operand(rows, K, (K + 63) // 64 * 64 + 64, pad, gen)


@pytest.mark.parametrize(("tag", "is_4g_safe"), _gfx950_masked_pipelines())
def test_gfx950_partial_k_is_accepted_by_launch_plan(tag, is_4g_safe):
    """No kid of a masked pipeline is rejected on the host for K % B_K != 0."""
    kids = [
        kid
        for kid, inst in _gfx950_masked_registry().items()
        if (inst.kernel_tag, inst.is_4g_safe) == (tag, is_4g_safe)
    ]
    assert kids
    for kid in kids:
        block_k = _gfx950_a16_registry()[kid].B_K
        # 1536 is a multiple of every gfx950 a16w16 B_M/B_N; 15 * B_K + 2 is not a
        # multiple of B_K and keeps ceil(K / B_K) = 16 even.
        plan = _get_cached_a16w16_launch_plan(
            **_a16_policy_args("gfx950", 1536, 1536, 15 * block_k + 2),
            kid=kid,
            split_k=0,
        )
        assert plan.resolved_kid == kid


@pytest.mark.parametrize("arch_prefix", ("", "gfx950"))
def test_gfx950_unmasked_tag_requires_aligned_k(arch_prefix):
    """Tags outside the masked set keep a K % B_K == 0 rejection path.

    A gfx950 kid spells its architecture either as an empty ``arch_prefix`` (the
    legacy registry) or as "gfx950" (for example the 4-wave kids); both count.
    """
    import dataclasses

    from aiter.ops.opus.launch_plan import _supports_a16w16_shape
    from csrc.opus_gemm.opus_gemm_common import (
        A16W16_K_TAIL_MASKED_TAGS,
        a16w16_requires_k_aligned,
    )

    kid6 = _gfx950_a16_registry()[6]
    for tag in ("a16w16_flatmm", "a16w16_4wave"):
        assert tag not in A16W16_K_TAIL_MASKED_TAGS
        unmasked = dataclasses.replace(kid6, kernel_tag=tag, arch_prefix=arch_prefix)
        assert a16w16_requires_k_aligned(unmasked), (tag, arch_prefix)
        assert _supports_a16w16_shape(unmasked, M=1536, N=1536, K=16 * kid6.B_K)
        assert not _supports_a16w16_shape(unmasked, M=1536, N=1536, K=16 * kid6.B_K + 2)
        # The same instance is not covered once the tag is a masked one.
        masked = dataclasses.replace(unmasked, kernel_tag="a16w16_flatmm_splitk")
        assert not a16w16_requires_k_aligned(masked)


def test_k_alignment_rule_ignores_other_architectures():
    from csrc.opus_gemm.opus_gemm_common import (
        a16w16_requires_k_aligned,
        get_registry,
    )

    assert not any(
        a16w16_requires_k_aligned(inst) for inst in _gfx950_masked_registry().values()
    )
    for gfx, cu in (("gfx942", 304), ("gfx1250", 256)):
        assert not any(
            a16w16_requires_k_aligned(inst)
            for inst in get_registry("a16w16", gfx, cu).values()
        )


# Pair-consuming kids (split-barrier, persistent, mono_tile, each with 4g_safe) and
# K values whose ceil(K / B_K) is odd: 1 (the one-tile boundary), 3 (also an
# aligned K, 192) and 5 tiles. They are partial-K shapes except K=64, 192, 32, 96.
_ODD_TILE_CASES = [
    (kid, K)
    for kid in (2, 5, 30, 76, 92, 117, 120, 121, 135)
    for K in (64, 130, 192, 258)
] + [(47, K) for K in (32, 96, 130)]


@pytest.mark.parametrize(("kid", "K"), _ODD_TILE_CASES)
def test_gfx950_odd_k_tile_count_is_rejected_by_launch_plan(kid, K):
    """Pair-consuming pipelines reject an odd ceil(K / B_K) instead of mis-computing.

    mono_tile used to accept it (also for aligned K, e.g. K=192) and returned a
    wrong result: the main loop plus two epilogue MMAs re-read tile loops-2.
    """
    assert _k_tiles(kid, K) % 2 == 1
    with pytest.raises(ValueError, match="even ceil"):
        _get_cached_a16w16_launch_plan(
            **_a16_policy_args("gfx950", 1536, 1536, K), kid=kid, split_k=0
        )


@pytest.mark.parametrize(("kid", "K"), _ODD_TILE_CASES)
@pytest.mark.parametrize("pad", ("contiguous", float("nan")))
def test_gfx950_odd_k_tile_count_never_launches_a_paired_kid(kid, K, pad):
    """On hardware: NaN padding or stride == K, odd tile count -> rejected, Y untouched."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    gen = torch.Generator(device="cuda").manual_seed(0x130 + K)
    A = _k_operands(512, K, pad, gen)
    B = _k_operands(512, K, pad, gen)
    Y = torch.full((1, 512, 512), 7.0, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="even ceil"):
        opus_bmm(A, B, Y, family="a16w16", kid=kid, split_k=0)
    torch.cuda.synchronize()
    assert bool((Y == 7.0).all()), "a rejected kid must not launch"


# ceil(K / 64) = 5 and 7; kids 6 and 52 need at least 4 tiles.
@pytest.mark.parametrize("K", (258, 420))
@pytest.mark.parametrize("kid", (6, 52))
@pytest.mark.parametrize("pad", ("contiguous", float("nan")))
def test_gfx950_odd_k_tile_count_is_correct_for_flatmm_splitk(kid, K, pad):
    """flatmm_splitk handles any tile count (it is not a paired pipeline)."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    gen = torch.Generator(device="cuda").manual_seed(0x130 + K)
    A = _k_operands(512, K, pad, gen)
    B = _k_operands(512, K, pad, gen)
    Y = torch.empty((1, 512, 512), device="cuda", dtype=torch.bfloat16)
    actual = _launch_or_skip_uncompiled(kid, A, B, Y)
    torch.cuda.synchronize()
    _assert_matches_golden(actual, A, B)


# flatmm_splitk kids need ceil(K / B_K) >= their prefetch depth, B_K=32 kids need
# an even tile count (K=194 gives 7), and K=66 is the smallest partial K of the
# two-tile pair-consuming kids (a 2-element tail in the second tile).
_PAIRED_B_K64_KIDS = (2, 5, 30, 76, 92, 117, 120, 121, 135)
_PARTIAL_K_CASES = (
    [(kid, K) for kid in _PAIRED_B_K64_KIDS for K in (66, 194, 254, 1250)]
    + [(47, 254), (47, 1250)]
    + [(6, 194), (6, 254), (6, 1250), (12, 578), (12, 1250), (52, 578)]
)


@pytest.mark.parametrize(("kid", "K"), _PARTIAL_K_CASES)
def test_gfx950_partial_k_result_is_independent_of_row_padding(kid, K):
    """Same logical A/B, any bytes in the row padding -> same, correct output."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    M, N = 1536, 1536  # a multiple of every B_M/B_N used above
    stride = (K + 63) // 64 * 64 + 64
    outputs = []
    for pad in _PARTIAL_K_PADS:
        gen = torch.Generator(device="cuda").manual_seed(0x5954 + K)
        A = _padded_k_operand(M, K, stride, pad, gen)
        B = _padded_k_operand(N, K, stride, pad, gen)
        Y = torch.empty((1, M, N), device="cuda", dtype=torch.bfloat16)
        actual = _launch_or_skip_uncompiled(kid, A, B, Y)
        torch.cuda.synchronize()
        _assert_matches_golden(actual, A, B)
        outputs.append(actual.clone())
    assert all(torch.equal(outputs[0], other) for other in outputs[1:])


@pytest.mark.parametrize("kid", (2, 5, 6, 30, 47, 76, 92, 120, 135))
def test_gfx950_partial_k_contiguous_rows_match_torch(kid):
    """stride == K: the over-read of the last K tile lands in the next row."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    torch.manual_seed(0x5954 + kid)
    K = 254  # 4 tiles of 64 (8 of 32): even for every kid here
    A = torch.randn((1, 1536, K), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((1, 1536, K), device="cuda", dtype=torch.bfloat16)
    Y = torch.empty((1, 1536, 1536), device="cuda", dtype=torch.bfloat16)
    actual = _launch_or_skip_uncompiled(kid, A, B, Y)
    torch.cuda.synchronize()
    _assert_matches_golden(actual, A, B)


def _tuner_rejects_shape():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "csrc/opus_gemm"))
    from opus_gemm_tune import kid_rejects_shape

    return kid_rejects_shape


def test_gfx950_tuner_ignores_k_tail_for_masked_kids():
    """A partial last K tile alone never makes the tuner reject a masked kid."""
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    kid_rejects_shape = _tuner_rejects_shape()
    for kid, inst in sorted(_gfx950_masked_registry().items()):
        # Same ceil(K / B_K) = 16 (so the even-tile / prefetch-depth rules see
        # the same tile count); only the K tail differs.
        aligned = kid_rejects_shape(inst, 1536, 1536, 16 * inst.B_K, 256)
        partial = kid_rejects_shape(inst, 1536, 1536, 15 * inst.B_K + 2, 256)
        assert partial == aligned, kid


def test_gfx950_tuner_rejects_odd_k_tile_count_for_paired_kids():
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    kid_rejects_shape = _tuner_rejects_shape()
    for kid, K in _ODD_TILE_CASES:
        inst = _gfx950_a16_registry()[kid]
        assert kid_rejects_shape(inst, 1536, 1536, K, 256), (kid, K)


@pytest.mark.parametrize("arch_prefix", ("", "gfx950"))
def test_gfx950_tuner_rejects_partial_k_for_unmasked_tag(arch_prefix):
    if _runtime_arch() != "gfx950":
        pytest.skip("requires gfx950 hardware")
    import dataclasses

    kid_rejects_shape = _tuner_rejects_shape()
    kid6 = _gfx950_a16_registry()[6]
    unmasked = dataclasses.replace(
        kid6, kernel_tag="a16w16_4wave", arch_prefix=arch_prefix
    )
    assert kid_rejects_shape(unmasked, 1536, 1536, 16 * kid6.B_K + 2, 256)


if __name__ == "__main__":
    if not _arch_ok:
        print(
            "[skip] test_opus_a16w16_gemm requires "
            f"gfx950/gfx942/gfx1250 (detected {_detected_gfx!r})"
        )
        sys.exit(0)

    # The standard Aiter runner executes each file directly.
    if len(sys.argv) == 1:
        sys.exit(pytest.main([__file__]))

    parser = argparse.ArgumentParser(description="A16W16 OPUS exact-kid benchmark")
    parser.add_argument("-m", type=int, default=None)
    parser.add_argument("-n", type=int, default=None)
    parser.add_argument("-k", type=int, default=None)
    parser.add_argument("-b", "--batch", type=int, default=None)
    parser.add_argument("--kid", type=int, default=None)
    parser.add_argument("--split-k", type=int, default=0)
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp32"],
        help="Output dtype (default: bf16)",
    )
    parser.add_argument(
        "--csv_file",
        type=str,
        default=None,
        metavar="CSV",
        help=(
            "Optional CSV with M,N,K columns. When given, skips the "
            "single-shape test and runs a full sweep instead."
        ),
    )
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Use CUDA-graph mode for the single-shape / --csv_file paths too.",
    )
    add_data_init_args(parser, default_dist="norm")
    parser.add_argument(
        "--const-val",
        type=float,
        default=1.0,
        help="Fill value used by --data-init constant (default: 1.0).",
    )
    args = parser.parse_args()

    out_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if len(args.data_init) != 1:
        parser.error("--data-init accepts exactly one distribution")
    init_kwargs = {
        "dist": args.data_init[0],
        "gen": make_generator(args.seed),
        "const_val": args.const_val,
    }
    if args.csv_file is not None and args.m is not None:
        parser.error("--csv_file cannot be combined with -m")

    if args.csv_file is not None:
        ok = run_a16w16_csv_sweep(
            args.csv_file,
            batch=args.batch or 8,
            kid=args.kid,
            split_k=args.split_k,
            out_dtype=out_dtype,
            use_graph=args.graph,
            **init_kwargs,
        )
        sys.exit(0 if ok else 1)
    else:
        if args.kid is None:
            parser.error("--kid is required for a single-shape exact run")
        M = args.m if args.m is not None else 256
        N = args.n if args.n is not None else 512
        K = max(args.k if args.k is not None else 256, 128)
        batch = args.batch or 8
        run_a16w16_case(
            batch,
            M,
            N,
            K,
            kid=args.kid,
            split_k=args.split_k,
            out_dtype=out_dtype,
            use_graph=args.graph,
            **init_kwargs,
        )
