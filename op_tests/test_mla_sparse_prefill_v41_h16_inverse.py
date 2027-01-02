# SPDX-License-Identifier: MIT
"""H16 S1 fused inverse RoPE: byte oracles and mutable graph inputs."""

import itertools
import sys
from pathlib import Path

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from op_tests import test_mla_sparse_prefill_v41_h16 as h16
from op_tests.test_mla_sparse_prefill_v41_h16 import (
    SCALE,
    _case,
    mla_sparse_prefill_v41,
    torch,
)

pytestmark = h16.pytestmark
_tp4_profile = h16._tp4_profile

if h16._H16_SUPPORTED:
    from aiter.ops.inverse_rope_group_quant import inverse_rope_group_quant
    from aiter.ops.mla_sparse_prefill import try_mla_v41_h16_inv_rope

ROWS = (0, 1, 6, 12, 16, 24, 32, 36, 48, 72, 96, 128, 257, 512, 769)


def inputs(n, ragged):
    data = _case(n, 512, 128, ragged=ragged)
    angles = torch.outer(
        torch.arange(16384, device="cuda"), torch.linspace(0.0001, 1, 32, device="cuda")
    )
    positions = torch.tensor(
        [-1, -100, 0, 4095, 16383, 16384, 2**35, 31], device="cuda"
    )
    return dict(
        **data,
        softmax_scale=SCALE,
        positions=positions.repeat(n // 8 + 1)[:n],
        cos_cache=angles.cos().bfloat16(),
        sin_cache=angles.sin().bfloat16(),
        x_fp8=torch.empty((n, 2, 4096), dtype=torch.float8_e4m3fn, device="cuda"),
        x_scale=torch.empty((n, 2, 128), dtype=torch.float8_e8m0fnu, device="cuda"),
    )


def reference(positions, cos_cache, sin_cache, x_fp8, x_scale, **data):
    bf16 = mla_sparse_prefill_v41(**data, backend="asm")
    if not positions.numel():
        return torch.empty_like(x_fp8), torch.empty_like(x_scale)
    return inverse_rope_group_quant(bf16, positions, cos_cache, sin_cache, 2, 32)


def compare(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.stride() == expected.stride()
    different = (
        (actual.view(torch.uint8) != expected.view(torch.uint8)).count_nonzero().item()
    )
    assert different == 0, (actual.shape, different)
    return different


@pytest.mark.parametrize("n", ROWS)
@pytest.mark.parametrize("ragged", [False, True])
def test_bytes(n, ragged):
    case = inputs(n, ragged)
    x, s = reference(**case)
    assert try_mla_v41_h16_inv_rope(**case, num_kv_splits=1 if ragged else None)
    compare(case["x_fp8"], x)
    compare(case["x_scale"], s)


def test_declines():
    case = inputs(6, True)
    for changes in (
        {"q": case["q"].repeat(1, 4, 1)},
        {"unified_kv": case["kv"]},
        {"num_kv_splits": 2},
        {"num_kv_splits": True},
        {"softmax_scale": 1.0},
        {"positions": case["positions"].int()},
        {"positions": case["positions"][:-1]},
        {"positions": case["positions"].view(2, 3)},
        {"positions": case["positions"].repeat(2)[::2]},
        {"cos_cache": case["cos_cache"].float()},
        {"sin_cache": case["sin_cache"][:-1]},
        {"cos_cache": case["cos_cache"][:, :16]},
        {"x_scale": case["x_scale"].transpose(0, 1)},
        {"x_fp8": case["q"].view(6, 2, 4096)},
    ):
        assert not try_mla_v41_h16_inv_rope(**{**case, **changes})


def test_positions_replay():
    case = inputs(257, True)
    p = case["positions"]
    source = torch.arange(p.numel(), device=p.device)
    assert try_mla_v41_h16_inv_rope(**case)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        p.copy_(source)
        p.add_(7)
        assert try_mla_v41_h16_inv_rope(**case)
    previous = None
    for _ in range(10):
        source.add_(97)
        graph.replay()
        expected = reference(**{**case, "positions": source + 7})
        compare(case["x_fp8"], expected[0])
        compare(case["x_scale"], expected[1])
        if previous is not None:
            assert not torch.equal(previous, case["x_fp8"].view(torch.uint8))
        previous = case["x_fp8"].view(torch.uint8).clone()


@(torch.inference_mode() if torch is not None else (lambda fn: fn))
def test_mutating_csr_replay():
    from aiter import gemm_a8w8_blockscale
    from aiter.ops.batched_gemm_op_a8w8 import (
        batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant,
    )

    # Cross the persistent grid boundary. Each replay changes both the row
    # boundaries and the page IDs, including transitions to and from empty rows.
    n = 257
    case = inputs(n, False)
    rows = torch.arange(n, device="cuda")

    def snapshot(step):
        data = {"positions": rows + 97 * step}
        for source, capacity, shift in (("prefix", 512, 1), ("extend", 128, 3)):
            lengths = torch.tensor([0, 1, 63, 64, 65, capacity, 17, 2], device="cuda")[
                (rows + shift * step) % 8
            ]
            ptr = torch.zeros(n + 1, dtype=torch.int32, device="cuda")
            torch.cumsum(lengths, 0, dtype=ptr.dtype, out=ptr[1:])
            ids = torch.arange(n * capacity, dtype=ptr.dtype, device="cuda")
            data[f"kv_indptr_{source}"] = ptr
            data[f"kv_indices_{source}"] = (ids * 5 + step * 31) % capacity
        return data

    # Keep each oracle snapshot alive at distinct addresses. In particular,
    # the unfused kernel must not read the graph's potentially stale CSR.
    snapshots = [snapshot(i) for i in range(9)]
    staging = {key: value.clone() for key, value in snapshots[0].items()}
    addresses = {key: case[key].data_ptr() for key in staging}
    for before, after in itertools.pairwise(snapshots):
        for key in staging:
            assert not torch.equal(before[key], after[key]), key

    gen = torch.Generator(device="cuda").manual_seed(41)

    def weight(*shape):
        w = torch.randn(shape, device="cuda", generator=gen).to(torch.float8_e4m3fn)
        scale = torch.randint(
            118,
            123,
            (*shape[:-2], shape[-2] // 32, shape[-1] // 32),
            generator=gen,
            device="cuda",
            dtype=torch.uint8,
        )
        return w, scale.view(torch.float8_e8m0fnu)

    wa, sa = weight(2, 1024, 4096)
    wb, sb = weight(5120, 2048)

    def project(x, scale):
        y, ys = batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant(x, wa, scale, sa)
        return gemm_a8w8_blockscale(
            y.view(n, 2048),
            wb,
            ys.view(n, 64),
            sb,
            dtype=torch.bfloat16,
            isBpreshuffled=True,
            split_k=None,
        )

    def run():
        for key, value in staging.items():
            case[key].copy_(value)
        assert try_mla_v41_h16_inv_rope(**case)
        return project(case["x_fp8"], case["x_scale"])

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            wo_b = run()
        previous = None
        for step, fresh in enumerate(snapshots[1:], 1):
            for key, value in fresh.items():
                staging[key].copy_(value)
            graph.replay()
            x, scale = reference(**{**case, **fresh})
            expected = project(x, scale)
            for key, addr in addresses.items():
                assert case[key].data_ptr() == addr and torch.equal(
                    case[key], fresh[key]
                )
            compare(case["x_fp8"], x)
            compare(case["x_scale"], scale)
            compare(wo_b, expected)
            assert expected.isfinite().all() and expected.count_nonzero().item()
            if previous is not None:
                assert not torch.equal(previous, expected), step
            previous = expected.clone()
    torch.cuda.current_stream().wait_stream(stream)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
