# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Generic FlyDSL paged decode correctness test.

Run with: python -m pytest -q op_tests/test_flydsl_pa_decode.py
"""

import importlib.util
import subprocess
import sys
from functools import partial

import pytest
import torch

from aiter import dtypes, per_tensor_quant, pertoken_quant
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.quant import dynamic_per_token_scaled_quant, per_1x32_f4_quant
from aiter.test_common import checkAllclose
from aiter.utility import fp4_utils
from op_tests.flydsl_tests.pa_decode_cases import (
    _MXFP4_GFX950_ONLY_INVALID,
    _MXFP4_GFX1250_ONLY_INVALID,
    _NVFP4_CASES,
    _PA_DECODE_CASES,
    _QUANT_ARG_ERRORS,
    _QUANT_OPERAND_ERRORS,
    _SELECT_INVALID,
)


@pytest.fixture
def device(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("ROCm is not available")
    if get_gfx_runtime() not in ("gfx942", "gfx950", "gfx1250"):
        pytest.skip(f"pa_decode is unsupported on {get_gfx_runtime()}")
    if importlib.util.find_spec("flydsl") is None:
        pytest.skip("FlyDSL is not installed")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    return torch.device("cuda")


def test_pa_decode_gfx1250_window_bound_near_int32_limit(device):
    """Extending a window past the newest token still leaves that row visible."""
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("gfx1250 score window bounds")
    from aiter.ops.flydsl import pa_decode, plan_pa_decode

    context_length, query_length, window = 2**31 - 256, 384, 383
    page, dim, vector = 128, 64, 8
    lengths = torch.tensor([context_length], dtype=torch.int32, device=device)
    # Reuse one physical page so the long logical context needs only a block table.
    table = torch.zeros((1, context_length // page), dtype=torch.int32, device=device)
    query = torch.zeros((query_length, 1, dim), dtype=torch.bfloat16, device=device)
    output = torch.full_like(query, float("nan"))
    key = torch.zeros(
        (1, 1, dim // vector, page, vector), dtype=query.dtype, device=device
    )
    value = torch.ones(
        (1, 1, page // vector, dim, vector), dtype=query.dtype, device=device
    )
    plan = plan_pa_decode(
        lengths, 1, max_partitions=1, query_length=query_length, sliding_window=window
    )
    pa_decode(
        output,
        query,
        key,
        value,
        lengths,
        table,
        dim**-0.5,
        query_length,
        work_plan=plan,
        max_context_length=context_length,
        sliding_window=window,
        causal=False,
    )
    _check_output(output, torch.ones_like(output, dtype=torch.float32))


@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float8_e4m3fn])
def test_pa_decode_rejects_noncausal_fp4_blocks(device, scale_dtype):
    """The FP4 kernels apply a causal mask to multi-token blocks."""
    from aiter.ops.flydsl import pa_decode, plan_pa_decode, prepare_pa_decode_plan

    query = torch.empty((2, 1, 128), dtype=torch.bfloat16, device=device)
    cache = torch.empty((1, 1, 128, 64), dtype=torch.uint8, device=device)
    scale_width = 4 if scale_dtype == torch.uint8 else 8
    scale = torch.empty((1, 1, 128, scale_width), dtype=scale_dtype, device=device)
    lengths = torch.tensor([128], dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    args = (query, cache, cache, lengths, table, 128**-0.5, 2)
    opts = {"key_scale": scale, "value_scale": scale, "causal": False}
    plan = plan_pa_decode(lengths, 1, query_length=2)
    with pytest.raises(NotImplementedError, match="FP4 KV requires causal masking"):
        pa_decode(torch.empty_like(query), *args, work_plan=plan, **opts)
    with pytest.raises(NotImplementedError, match="FP4 KV requires causal masking"):
        prepare_pa_decode_plan(*args, **opts)


@pytest.mark.parametrize(
    "batch,max_parts,budget,window,query_length,max_batch_size,bucket",
    [
        (1, 1, 1, 0, 1, None, 1),
        (6, 7, 160, 257, 4, None, 8),
        (63, 7, 160, 0, 1, None, 64),
        (65, 7, 512, 1, 4, None, 128),
        (257, None, 4096, 8193, 4, None, 512),
        (4096, None, 8192, 0, 1, None, 4096),
        (1, 1, 1, 0, 1, 1, 1),
        (65, None, None, 0, 1, 100, 128),
        (100, None, None, 0, 1, 100, 128),
        (4097, None, None, 0, 1, 5000, 8192),
        pytest.param(None, None, None, 0, 1, None, None, id="lds-limit"),
    ],
)
def test_pa_decode_plan(
    device,
    monkeypatch,
    batch,
    max_parts,
    budget,
    window,
    query_length,
    max_batch_size,
    bucket,
):
    """Packed tasks cover visible tiles, refresh in graphs and reuse batch buckets."""
    from aiter.ops.flydsl.kernels import pa_decode_plan as planner

    properties = torch.cuda.get_device_properties(device)
    lds_limit = batch is None
    if lds_limit:
        lds_bytes = getattr(properties, "shared_memory_per_block", None)
        if lds_bytes is None:
            lds_bytes = planner.get_lds_capacity_bytes(properties.gcnArchName)
        batch = bucket = (lds_bytes - planner._PLAN_SCAN_LDS_BYTES) // 16 * 4
        max_batch_size = batch + 1

    compile_plan = planner.compile_pa_decode_plan
    calls = []

    def spy_compile(*args):
        # The planner launches the factory's lazy handle (AOT cache).
        launch = compile_plan.lazy(*args)
        calls.append((args, launch))
        return launch

    spy_compile.lazy = spy_compile
    monkeypatch.setattr(planner, "compile_pa_decode_plan", spy_compile)

    def check(plan, lengths):
        window, query_length = plan.sliding_window, plan.query_length
        info = plan.reduce_info.cpu().tolist()
        work = plan.work_info.cpu().tolist()
        ranges = [
            (
                max(max(ctx, 0) - query_length + 1 - window, 0) // 256 if window else 0,
                (max(ctx, 0) + 255) // 256,
            )
            for ctx in lengths
        ]
        total_tiles = max(sum(last - first for first, last in ranges), 1)
        remaining = plan.capacity - sum(last > first for first, last in ranges)
        # gfx942/gfx950 single-block plans bound every task by the smallest
        # tile count T whose tasks fit the capacity; others split
        # proportionally.
        args = calls[-1][0]
        balanced = len(args) > 3 and args[3] and args[0] <= args[1]
        if balanced:

            def tasks(tiles, bound):
                return min(-(-tiles // bound), plan.max_partitions) if tiles else 0

            # The smallest feasible bound from ceil(total / capacity) up;
            # ceil(total / (capacity - rows)) always fits.
            low = max(-(-total_tiles // plan.capacity), 1)
            bound = max(-(-total_tiles // max(remaining, 1)), low)
            while low < bound:
                mid = (low + bound) // 2
                need = sum(tasks(last - first, mid) for first, last in ranges)
                low, bound = (low, mid) if need <= plan.capacity else (mid + 1, bound)
        cursor = prefix_tiles = 0
        for seq, (ctx, (start, count), (first, last)) in enumerate(
            zip(lengths, info, ranges)
        ):
            assert start == cursor
            tiles = last - first
            # Verify that the runtime capacity supplies the task budget used
            # to distribute slots by cumulative visible tile count.
            if balanced:
                assert count == tasks(tiles, bound)
            else:
                extra = (prefix_tiles + tiles) * remaining // total_tiles
                extra -= prefix_tiles * remaining // total_tiles
                assert count == min(int(tiles > 0) + extra, tiles, plan.max_partitions)
            tile = first
            for record in work[start : start + count]:
                row, begin, end, original_length = record
                assert row == seq and original_length == ctx
                assert begin == tile and begin < end <= last
                tile = end
            assert tile == last
            cursor += count
            prefix_tiles += tiles
        assert cursor <= plan.capacity
        assert all(record == [0, 0, 0, 0] for record in work[cursor:])

    pattern = (-1, 0, 1, 255, 256, 257, 65537, 2**31 - 1)
    lengths = [pattern[i % len(pattern)] for i in range(batch)]
    context = torch.tensor(lengths, dtype=torch.int32, device=device)
    plan = planner.plan_pa_decode(
        context,
        2,
        max_partitions=max_parts,
        max_batch_size=max_batch_size,
        workgroup_budget=budget,
        sliding_window=window,
        query_length=query_length,
    )
    check(plan, lengths)
    config, launch = calls[-1]
    assert config[0] == bucket
    if max_batch_size is not None:
        assert plan.max_batch_size == max_batch_size
    pointers = (plan.work_info.data_ptr(), plan.reduce_info.data_ptr())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refreshed = planner.plan_pa_decode(
            context, 2, sliding_window=window, query_length=query_length, plan=plan
        )
    assert refreshed is plan
    # All-empty replay must erase old active records, then mixed lengths must
    # rebuild them using the same buffers without stale padding or readback.
    for values in ([0] * batch, list(reversed(lengths))):
        context.copy_(torch.tensor(values, dtype=torch.int32, device=device))
        graph.replay()
        check(plan, values)
        assert (plan.work_info.data_ptr(), plan.reduce_info.data_ptr()) == pointers

    if bucket > 1:
        # Change every runtime value inside the same batch/block-size bucket
        # and window mode.
        if batch < min(bucket, plan.max_batch_size):
            other_batch = batch + 1
        else:
            other_batch = batch - 1
        # Move the capacity by one slot within the block size.
        threads = planner._block_threads(plan.capacity)
        other_capacity = plan.capacity - 1
        if (
            other_capacity < other_batch
            or planner._block_threads(other_capacity) != threads
        ):
            other_capacity = plan.capacity + 1
        # The smallest partition cap that admits it, so long rows reach the cap.
        other_parts = max(2, -(-other_capacity // other_batch))
        assert other_parts != plan.max_partitions
        other_window = window + 256 if window else 0
        values = [pattern[i % len(pattern)] for i in range(other_batch)]
        other_context = torch.tensor(values, dtype=torch.int32, device=device)
        other_plan = planner.plan_pa_decode(
            other_context,
            2,
            max_partitions=other_parts,
            max_batch_size=plan.max_batch_size,
            workgroup_budget=2 * other_capacity,
            sliding_window=other_window,
            query_length=query_length + 1,
        )
        assert other_plan.capacity == other_capacity
        check(other_plan, values)
        other_config, other_launch = calls[-1]
        assert other_config == config
        assert other_launch is launch

    if max_batch_size is not None:
        invalid_batch = batch + 1 if lds_limit else max_batch_size + 1
        message = "exceeds planner LDS capacity" if lds_limit else "supports batches"
        with pytest.raises(ValueError, match=message):
            planner.plan_pa_decode(
                torch.zeros(invalid_batch, dtype=torch.int32, device=device),
                2,
                max_batch_size=max_batch_size,
            )


@pytest.mark.parametrize(
    "head_size,dtype,with_sinks",
    [
        (128, torch.bfloat16, False),
        (128, torch.bfloat16, True),
        (64, torch.float16, False),
        (192, torch.bfloat16, True),
        (256, torch.float16, False),
        (512, torch.bfloat16, False),
    ],
)
def test_pa_decode_reduce_split_groups(device, head_size, dtype, with_sinks):
    """Rungs split across partition groups match the single-group ladder bit for bit.

    Register-only CTAs (24 and 32 partition bounds) and the register branch of
    dual-mode CTAs reduce the same packed partials with one group and with
    split groups; sequences above 32 partitions take the LDS branch and match
    a float64 reference. Slots past the live tasks hold NaN. gfx950 splits only
    dual-mode CTAs (bounds above 64), and its single 32-partition dual rung
    must match the register-only ladder bit for bit. On gfx1250 the same
    kernels with the MXFP8 output store the same rows and their group-32 quant.
    """
    arch = get_gfx_runtime()
    if arch not in ("gfx950", "gfx1250"):
        pytest.skip("partition groups split rungs on gfx950 and gfx1250")
    wave = 32 if arch == "gfx1250" else 64
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.pa_decode_reduce import compile_pa_decode_ps_reduce
    from aiter.ops.flydsl.kernels.tensor_shim import (
        _run_compiled,
        get_dtype_str,
        ptr_arg,
    )

    kv_heads, rows = 2, 16
    counts = (17, 0, 32, 1, 24, 16, 31, 20, 40, 256, 100)
    first = [sum(counts[:i]) for i in range(len(counts))]
    capacity = sum(counts) + 8
    torch.manual_seed(0)
    exp_sums = torch.full((kv_heads, capacity, rows), float("nan"), device=device)
    max_logits = torch.full_like(exp_sums, float("nan"))
    logits = torch.full(
        (kv_heads, capacity, rows, head_size), float("nan"), dtype=dtype, device=device
    )
    live = sum(counts)
    exp_sums[:, :live] = torch.rand(kv_heads, live, rows, device=device) * 50 + 0.5
    max_logits[:, :live] = torch.randn(kv_heads, live, rows, device=device) * 4
    logits[:, :live] = torch.randn(kv_heads, live, rows, head_size, device=device).to(
        dtype
    )
    reduce_info = torch.tensor(
        [[f, c] for f, c in zip(first, counts)], dtype=torch.int32, device=device
    )
    sinks = None
    if with_sinks:
        sinks = torch.linspace(-3, 3, kv_heads * rows, device=device).to(dtype)
        sinks[0] = float("-inf")

    def pairs_for(partitions):
        return head_size % 128 == 0 if partitions > 32 else head_size in (128, 256)

    def run(partitions, groups, mxfp8=None):
        pairs = pairs_for(partitions)
        compiled = compile_pa_decode_ps_reduce(
            architecture=arch,
            max_context_partition_num=partitions,
            head_size=head_size,
            output_dtype_str=get_dtype_str(dtype),
            logits_dtype_str=get_dtype_str(dtype),
            sink_dtype_str=get_dtype_str(dtype),
            use_sinks=with_sinks,
            query_group_size=rows,
            pairs=pairs,
            parallel_groups=groups,
            **({"quant_dtype": "mxfp8"} if mxfp8 else {}),
        )
        out = torch.full(
            (len(counts), 1, kv_heads, rows, head_size),
            float("nan"),
            dtype=dtype,
            device=device,
        )
        pointer = fx.BFloat16 if dtype == torch.bfloat16 else fx.Float16
        _run_compiled(
            compiled["launch"],
            ptr_arg(out, pointer),
            ptr_arg(exp_sums, fx.Float32),
            ptr_arg(max_logits, fx.Float32),
            ptr_arg(logits, pointer),
            (
                flyc.from_c_void_p(pointer, 0)
                if sinks is None
                else ptr_arg(sinks, pointer)
            ),
            *out.stride()[:4],
            *exp_sums.stride()[:2],
            *logits.stride()[:3],
            1,
            len(counts),
            kv_heads,
            ptr_arg(reduce_info, fx.Int32),
            -(-(1 << 30) // rows),
            -(-(1 << 30) // (rows * kv_heads)),
            *(
                [ptr_arg(tensor, fx.Uint8) for tensor in mxfp8]
                if mxfp8
                else [flyc.from_c_void_p(fx.Uint8, 0)] * 2
            ),
            torch.cuda.current_stream(),
        )
        return out

    reference = torch.zeros(len(counts), kv_heads, rows, head_size, device=device)
    for seq, (f, c) in enumerate(zip(first, counts)):
        if c == 0:
            continue
        maxima = max_logits[:, f : f + c].double()
        top = maxima.max(dim=1).values
        if sinks is not None:
            top = torch.maximum(top, sinks.double().view(kv_heads, rows))
        mass = exp_sums[:, f : f + c].double() * torch.exp(maxima - top[:, None])
        total = mass.sum(dim=1)
        if sinks is not None:
            total = total + torch.exp(sinks.double().view(kv_heads, rows) - top)
        weights = mass / total[:, None]
        reference[seq] = (
            (weights[..., None] * logits[:, f : f + c].double()).sum(1).float()
        )

    def fits(partitions, split):
        # A CTA holds at most 1024 threads.
        waves = head_size // (2 if pairs_for(partitions) else 1) // wave
        return split * waves <= 1024 // wave

    if arch == "gfx950":
        # Up to 32 live partitions, the dual CTA's single 32-wide rung adds the
        # same products in the same order as the register-only ladder.
        ladder = run(32, 1)
        small = [seq for seq, c in enumerate(counts) if c <= 32]
        for split in (1, 4):
            if fits(256, split):
                rung = run(256, split)
                assert torch.equal(
                    ladder[small].view(torch.int16), rung[small].view(torch.int16)
                ), f"gfx950 dual rung split={split} differs from the ladder"
    for partitions, split in ((32, 4), (24, 4), (32, 2), (64, 16), (256, 4), (256, 16)):
        if not fits(partitions, split) or (arch == "gfx950" and partitions <= 64):
            continue
        single, grouped = run(partitions, 1), run(partitions, split)
        register = [seq for seq, c in enumerate(counts) if c <= min(partitions, 32)]
        assert torch.equal(
            single[register].view(torch.int16), grouped[register].view(torch.int16)
        )
        # Plans keep every count within the partition bound.
        bounded = [seq for seq, c in enumerate(counts) if c <= partitions]
        err = checkAllclose(
            grouped[bounded, 0].float(),
            reference[bounded],
            atol=2e-2,
            rtol=2e-2,
            msg=f"split_groups partitions={partitions} split={split}",
        )
        assert err == 0, (
            f"split_groups partitions={partitions} split={split}: "
            f"mismatch ratio={err}"
        )
        if arch != "gfx1250":
            continue
        # The same kernels with the MXFP8 output store the same rows and their
        # quant. The FP8 and scale buffers have the output's size, which bounds
        # every offset the kernel forms, and are poisoned: unwritten bytes show.
        for groups, plain in ((1, single), (split, grouped)):
            fp8 = torch.empty_like(plain, dtype=dtypes.fp8)
            scale = torch.empty(
                len(counts),
                plain[0].numel() // 32,
                dtype=dtypes.fp8_e8m0,
                device=device,
            )
            fp8.view(torch.uint8).fill_(0x7F)
            scale.view(torch.uint8).fill_(0xFF)
            out = run(partitions, groups, (fp8, scale))[bounded]
            ref_fp8, ref_scale = _mxfp8_quant(out)
            assert torch.equal(out.view(torch.int16), plain[bounded].view(torch.int16))
            assert torch.equal(
                fp8.view(torch.uint8)[bounded], ref_fp8.view(torch.uint8)
            )
            assert torch.equal(scale.view(torch.uint8)[bounded], ref_scale)


@pytest.mark.parametrize(
    "first",
    [
        "PADecodePlan",
        "pa_decode_default_workgroup_budget",
        "pa_decode_nhd_max_query_length",
        "plan_pa_decode",
        "prepare_pa_decode_plan",
    ],
)
def test_pa_decode_export_import_order(first):
    """Loading a sibling export first must not leave ``pa_decode`` a module."""
    if importlib.util.find_spec("flydsl") is None:
        pytest.skip("FlyDSL is not installed")
    code = (
        f"from aiter.ops.flydsl import {first}, pa_decode; assert callable(pa_decode)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


_NHD_CONFIG = {
    "kv_dtype": torch.float8_e4m3fn,
    "head_dim": 256,
    "block_size": 64,
    "query_group_size": 8,
}


@pytest.mark.parametrize(
    "overrides,gfx950_max",
    [
        ({}, 4),
        ({"query_group_size": 16}, 2),
        ({"query_group_size": 32}, 1),
        ({"query_group_size": 33}, 0),
        ({"block_size": 16}, 0),
        ({"block_size": 128}, 0),
        ({"head_dim": 128}, 0),
        ({"kv_dtype": torch.bfloat16}, 0),
        ({"kv_dtype": torch.float8_e4m3fnuz}, 0),
    ],
    ids=[
        "gqa8",
        "gqa16",
        "gqa32",
        "gqa33",
        "page16",
        "page128",
        "head128",
        "bf16",
        "fnuz",
    ],
)
def test_pa_decode_nhd_max_query_length(overrides, gfx950_max, device):
    """NHD runs gfx950 FP8 head 256 page 64 with at most 32 query rows."""
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    expected = gfx950_max if get_gfx_runtime() == "gfx950" else 0
    config = {**_NHD_CONFIG, **overrides}
    assert pa.pa_decode_nhd_max_query_length(device, **config) == expected


@pytest.mark.parametrize(
    "overrides,one_cta_per_cu",
    [
        ({}, True),
        ({"query_length": 1}, True),
        ({"sliding_window": 4096}, False),
        ({"block_size": 16}, False),
        ({"head_dim": 128}, False),
        ({"query_group_size": 16}, False),
        ({"kv_dtype": torch.bfloat16}, False),
    ],
)
def test_pa_decode_default_workgroup_budget(overrides, one_cta_per_cu, device):
    """Dense page-64 head-256 FP8 pipe shapes get one CTA per CU, else two."""
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    config = {**_NHD_CONFIG, "query_length": 4, **overrides}
    num_cu = torch.cuda.get_device_properties(device).multi_processor_count
    one_cta_per_cu = one_cta_per_cu and get_gfx_runtime() == "gfx950"
    budget = pa.pa_decode_default_workgroup_budget(device, **config)
    assert budget == (num_cu if one_cta_per_cu else 2 * num_cu)


@pytest.mark.parametrize(
    "shape", ["page64", "nhd", "page16", "window", "head128", "rows64"]
)
def test_prepare_pa_decode_plan_default_budget(shape, device, tmp_path, monkeypatch):
    """A cache miss plans dense page-64 head-256 pipe shapes at the CU count."""
    from aiter.ops.flydsl.pa_decode_tuning import prepare_pa_decode_plan

    monkeypatch.delenv("FLYDSL_AUTOTUNE", raising=False)
    arch = get_gfx_runtime()
    fp8 = dtypes.fp8
    page = 16 if shape == "page16" else 64
    dim = 128 if shape == "head128" else 256
    group = 16 if shape == "rows64" else 8
    batch, query_length, hkv = 4, 4, 1
    window = 4096 if shape == "window" else 0
    pages = batch * 2
    query = torch.zeros(
        batch * query_length, hkv * group, dim, dtype=torch.bfloat16, device=device
    )
    if shape == "nhd":
        kv = torch.zeros(pages, page, hkv, 2, dim, dtype=fp8, device=device)
        key_cache, value_cache = kv[:, :, :, 0], kv[:, :, :, 1]
    else:
        key_cache = torch.zeros(
            pages, hkv, dim // 16, page, 16, dtype=fp8, device=device
        )
        value_cache = torch.zeros(pages, hkv, dim, page, dtype=fp8, device=device)
    context = torch.full((batch,), 2 * page, dtype=torch.int32, device=device)
    table = torch.arange(pages, dtype=torch.int32, device=device).view(batch, 2)
    plan = prepare_pa_decode_plan(
        query,
        key_cache,
        value_cache,
        context,
        table,
        dim**-0.5,
        query_length,
        compute_type=fp8,
        key_scale=1.0,
        value_scale=1.0,
        sliding_window=window,
        config_dir=tmp_path,
    )
    num_cu = torch.cuda.get_device_properties(device).multi_processor_count
    one_cta_per_cu = arch == "gfx950" and shape in ("page64", "nhd")
    assert plan.capacity == (num_cu if one_cta_per_cu else 2 * num_cu)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "mode,dim,scratch_offset",
    [
        ("last", 128, 0),
        ("last", 128, 1),
        ("last", 128, 2),
        ("last", 128, 3),
        ("cluster", 128, 1),
        ("cluster", 384, 1),
        ("reducer", 128, 1),
    ],
)
def test_pa_decode_merge_alignment(
    device, monkeypatch, mode, dim, scratch_offset, dtype
):
    """Offset scratch and odd query/output strides retain element alignment.

    Last-arriver atomics require eight-byte scratch alignment; unaligned
    scratch falls back to the cluster merge. Cluster loads and final stores
    support the otherwise valid offset views directly, as does the reducer,
    which a -inf sink selects without adding attention mass.
    """
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("gfx1250 tile-kernel partition merges")
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    lengths = (1024,) if mode == "cluster" else (1024, 0, 0, 0)
    page, group = 16, 16
    query, key, value, table, context = _make_inputs(
        1, 1, group, dim, page, dtype, "random", device, lengths
    )
    # Both the base address and each head's stride may be only two-byte aligned.
    query_storage = torch.empty(
        query.numel() + query.shape[0] * group + 1, dtype=dtype, device=device
    )
    query_view = query_storage[1:].as_strided(
        query.shape, (group * (dim + 1), dim + 1, 1)
    )
    query_view.copy_(query)
    query = query_view
    output_storage = torch.full_like(query_storage, float("nan"))
    output = output_storage[1:].as_strided(query.shape, query.stride())
    key_cache = (
        key.to(torch.bfloat16)
        .reshape(-1, 1, page, dim // 8, 8)
        .permute(0, 1, 3, 2, 4)
        .contiguous()
    )
    value_cache = (
        value.to(torch.bfloat16)
        .reshape(-1, 1, page // 8, 8, dim)
        .permute(0, 1, 2, 4, 3)
        .contiguous()
    )
    plan = pa.plan_pa_decode(
        context, 1, max_partitions=4, workgroup_budget=None if mode == "cluster" else 1
    )
    sinks = (
        torch.full((group,), float("-inf"), dtype=dtype, device=device)
        if mode == "reducer"
        else None
    )
    scalar_shape = (1, plan.capacity, group)
    partial_shape = (*scalar_shape, dim)
    partials = torch.empty(
        plan.capacity * group * dim + scratch_offset, dtype=dtype, device=device
    )[scratch_offset:].reshape(partial_shape)
    workspace = {
        "exp_sums": torch.empty(scalar_shape, device=device),
        "max_logits": torch.empty(scalar_shape, device=device),
        "temporary_output": partials,
    }
    compile_kwargs = []
    compile_tile = pa.compile_pa_decode_tile

    def spy_tile(**kwargs):
        compile_kwargs.append(kwargs)
        return compile_tile(**kwargs)

    monkeypatch.setattr(pa, "compile_pa_decode_tile", spy_tile)
    reference = _reference(
        query,
        key.to(torch.bfloat16).float(),
        value.to(torch.bfloat16).float(),
        table,
        context,
        1,
        0,
        sinks,
    )
    for _ in range(3):
        output.fill_(float("nan"))
        for tensor in workspace.values():
            tensor.fill_(float("nan"))
        pa.pa_decode(
            output,
            query,
            key_cache,
            value_cache,
            context,
            table,
            dim**-0.5,
            1,
            sinks=sinks,
            work_plan=plan,
            **workspace,
        )
        _check_output(output, reference)
        assert torch.count_nonzero(plan.arrival_counters) == 0
    last_arriver = mode == "last" and scratch_offset == 0
    assert compile_kwargs[-1]["direct_output"] == last_arriver
    # A one-row D128 decode splits its row into 16 step-sized parts; the
    # one-slot budget of the last-arriver plans leaves no room for them.
    steps = mode == "cluster" and dim == 128
    assert compile_kwargs[-1]["cluster_merge"] == (
        0 if last_arriver or mode == "reducer" else 16 if steps else 4
    )
    assert compile_kwargs[-1]["cluster_steps"] == steps


@pytest.mark.parametrize("architecture", ["gfx942", "gfx950"])
@pytest.mark.parametrize("invalid_input", [False, True])
def test_pa_decode_fp16_bf16_case_policy(
    device, monkeypatch, architecture, invalid_input
):
    """Skip positive FP16-query cases while retaining input rejection checks."""
    monkeypatch.setattr(
        importlib.import_module(__name__), "get_gfx_runtime", lambda: architecture
    )
    monkeypatch.setattr(
        importlib.import_module("aiter.ops.flydsl.pa_decode"),
        "get_gfx_runtime",
        lambda: architecture,
    )
    case = {
        "kv_dtype": "bf16",
        "query_dtype": torch.float16,
        "query_length": 4,
        "group_size": 16,
        "block_size": 128,
        "max_partitions": 3,
    }
    if invalid_input:
        case.update(
            invalid_input="fp16-query",
            error=NotImplementedError,
            match="BF16 KV requires bfloat16 queries",
        )
        test_pa_decode(case, device, monkeypatch)
    else:
        with pytest.raises(
            pytest.skip.Exception, match="BF16 KV requires bfloat16 queries"
        ):
            test_pa_decode(case, device, monkeypatch)


def _reference(
    query,
    key,
    value,
    table,
    lengths,
    query_length,
    window,
    sinks,
    causal=True,
    dtype=torch.float32,
):
    """Attention over logical KV in ``dtype``, independent of kernel Q/P rounding."""
    batch = lengths.numel()
    heads, dim = query.shape[1:]
    kv_heads, page_size = key.shape[1:3]
    group = heads // kv_heads
    queries = query.to(dtype).reshape(batch, query_length, kv_heads, group, dim)
    output = torch.zeros_like(queries)
    positions = torch.arange(query_length, device=query.device)

    for seq, length in enumerate(lengths.cpu().tolist()):
        if length == 0:
            continue
        tokens = torch.arange(length, device=query.device)
        pages = table[seq, tokens // page_size].long()
        offsets = tokens % page_size
        keys = key[pages, :, offsets].to(dtype)
        values = value[pages, :, offsets].to(dtype)
        scores = torch.einsum("qhgd,khd->qhgk", queries[seq], keys) * dim**-0.5
        # Row i sits at key position length - query_length + i.
        distance = (length - query_length + positions)[:, None] - tokens[None, :]
        masked = distance < 0 if causal else torch.zeros_like(distance, dtype=bool)
        if window > 0:
            # A non-causal window is two-sided: |distance| < window.
            masked |= (distance if causal else distance.abs()) >= window
        scores.masked_fill_(masked[:, None, None, :], float("-inf"))
        denominator = torch.logsumexp(scores, dim=-1, keepdim=True)
        if sinks is not None:
            denominator = torch.logaddexp(
                denominator, sinks.float().reshape(1, kv_heads, group, 1)
            )
        probs = torch.exp(scores - denominator)
        # Empty query rows have no attention mass, including with -inf sinks.
        probs.masked_fill_(masked.all(dim=-1)[:, None, None, None], 0)
        output[seq] = torch.einsum("qhgk,khd->qhgd", probs, values)
    return output.reshape_as(query).float()


def _make_inputs(
    query_length,
    kv_heads,
    group_size,
    dim,
    page_size,
    dtype,
    pattern,
    device,
    lengths,
    table_width=None,
):
    if lengths is None:
        lengths = (0, 1, 255, 256, 257, 1027) if pattern == "random" else (1024,)
    batch = len(lengths)
    pages_per_seq = (max(lengths) + page_size - 1) // page_size
    num_pages = batch * pages_per_seq
    table = torch.randperm(num_pages, device=device, dtype=torch.int32).reshape(
        batch, pages_per_seq
    )
    if table_width is not None:
        # Block-table padding beyond the live pages must not reach the kernel.
        table = torch.nn.functional.pad(table, (0, table_width - pages_per_seq))
    query = torch.empty(
        (batch * query_length, kv_heads * group_size, dim), dtype=dtype, device=device
    ).uniform_(-0.5, 0.5)
    key = torch.empty(
        (num_pages, kv_heads, page_size, dim), dtype=dtype, device=device
    ).uniform_(-0.5, 0.5)
    value = torch.empty_like(key).uniform_(-0.5, 0.5)

    if pattern == "constant":
        query.zero_()
        key.zero_()
        value.fill_(0.5)
    elif pattern == "small_query":
        # Tiny Q values must survive FP8 normalization or native BF16 loads.
        query.fill_(2**-12)
        key.fill_(14)
        key[:, :, 1::2] = -14
        value.fill_(3.5)
        value[:, :, 1::2] = 0
    elif pattern == "probability_tail":
        # Individually tiny probabilities carry substantial mass together.
        # Keep the maximum first and use one partition to retain all 1023 tails.
        # These Q/K values give the same scores in E4M3FN and E4M3FNUZ,
        # with tail probabilities near 2**-12. Scaling P preserves the tails
        # in both formats; converting unscaled P to FP8 rounds them to zero.
        query.zero_()
        query[..., 0] = 13.4375
        key.zero_()
        key[..., 0] = -7
        key[..., 2] = -14
        value.fill_(3.5)
        first_page = table[0, 0].item()
        key[first_page, :, 0] = 0
        value[first_page, :, 0] = 0
        # Give both quantization modes the same V absmax; the other channels
        # still isolate the probability-tail mass.
        value[first_page, :, 0, 0] = 3.5
    elif pattern in ("peaked", "peaked-extreme"):
        # One token per sequence leads every other by ``gap`` in logit (softmax
        # weights e**-gap): at 12 the 128k-1 others still carry most of the mass, at 90
        # their weights sit below 2**-113, the floor of the fixed P shift.
        gap = 12.0 if pattern == "peaked" else 90.0
        query.fill_(1.0)
        key.zero_()
        for seq, length in enumerate(lengths):
            peak = length // 3
            key[table[seq, peak // page_size].long(), :, peak % page_size] = (
                gap / dim**0.5
            )
    elif pattern == "varied":
        # Uniform draws quantize to nearly one per-token scale, so a shifted
        # scale still matches the oracle. Token magnitudes spanning about a
        # decade make a wrong scale index fail it.
        key.mul_(torch.randn_like(key[..., :1]).mul_(0.4).exp_())
        value.mul_(torch.randn_like(value[..., :1]).mul_(0.4).exp_())
    elif pattern == "block_scales":
        # MXFP4 scales are per 32 elements: unequal blocks expose a block/scale mix-up.
        blocks = torch.tensor([1.0, 0.5, 0.25, 0.125], device=device)
        key.mul_(blocks.repeat_interleave(dim // 4))
        value.mul_(blocks.repeat_interleave(dim // 4))

    context = torch.tensor(lengths, dtype=torch.int32, device=device)
    return query, key, value, table, context


def _mxfp4_pages(x):
    """x [pages, kv_heads, 128, 128] -> (page pool, f32 dequantization).

    A pool row is one (page, head): [128 x 64 B e2m1][128 x 4 B e8m0].
    """
    pages, heads, _, dim = x.shape
    data, scale = per_1x32_f4_quant(x.reshape(-1, dim))
    # Bytes here: torch.cat packs data and scale into one pool (see _mxfp4_views).
    data = data.view(torch.uint8).reshape(-1, dim // 2)
    scale = scale.view(torch.uint8).reshape(-1, dim // 32)
    dequant = fp4_utils.mxfp4_to_f32(data.clone()) * fp4_utils.e8m0_to_f32(
        scale
    ).repeat_interleave(32, dim=-1)
    pool = torch.cat(
        [data.reshape(pages, heads, -1), scale.reshape(pages, heads, -1)], -1
    )
    return pool, dequant.reshape(x.shape)


def _round_query_e4m3(query):
    """A bf16 query as the MXFP4 kernel sees it: each head row rounded to e4m3."""
    scale = (query.float().abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30)
    return (query.float() / scale).to(torch.float8_e4m3fn).float() * scale


def _mxfp4_views(pool):
    """The fp4x2 data and fp8_e8m0 scale views of a pool that pa_decode takes.

    The pool holds both per (page, head), so the two views share page and head strides.
    """
    pages, heads, _ = pool.shape
    page_head = pool.stride()[:2]
    data = pool.as_strided((pages, heads, 128, 64), (*page_head, 64, 1))
    scale = pool.as_strided((pages, heads, 128, 4), (*page_head, 4, 1), 128 * 64)
    return data.view(dtypes.fp4x2), scale.view(dtypes.fp8_e8m0)


def _check_output(output, reference, tol=5e-3):
    assert torch.isfinite(output).all()
    torch.testing.assert_close(output.float(), reference, atol=tol, rtol=tol)


# gfx1250 MXFP4 runs PV in FP8 with an E4M3 P (3 mantissa bits), as the FP8 KV
# path does: rows with few tokens keep P's rounding (a 3-token row: 6-8%).
_MXFP4_GFX1250_TOL = 1.5e-2


def _check_unsupported_input(pa, arguments, options, plan, case, monkeypatch):
    query, key, value, *rest = arguments
    invalid = case["invalid_input"]
    if invalid == "fp16-query":
        query = query.to(torch.float16)
    elif invalid == "plain-v":
        value = torch.empty((1, 1, 128, 64), dtype=query.dtype, device=query.device)
    elif invalid == "scaled-kv":
        options.update(
            key_scale=torch.ones(1, dtype=torch.float32, device=query.device),
            value_scale=torch.ones(1, dtype=torch.float32, device=query.device),
        )
    elif invalid == "vector16-k":
        key = torch.empty((1, 1, 8, 64, 16), dtype=query.dtype, device=query.device)
    elif invalid == "vector16-v":
        value = torch.empty((1, 1, 4, 128, 16), dtype=query.dtype, device=query.device)
    elif invalid == "scale-only":
        options["output_scale"] = torch.ones(query.shape[0], 1, device=query.device)
    elif invalid == "fp8-only":
        options["quantized_output"] = torch.empty_like(query, dtype=dtypes.fp8)
    elif invalid in _QUANT_ARG_ERRORS:
        options.update(_QUANT_ARG_ERRORS[invalid])
    elif invalid in _QUANT_OPERAND_ERRORS:
        bad, rows = _QUANT_OPERAND_ERRORS[invalid], query.shape[0]
        options.update(
            quantized_pad_rows=1,
            quantized_output=torch.empty(
                (rows + bad.get("pad", 1), *query.shape[1:]),
                dtype=bad.get("fp8", dtypes.fp8),
                device=query.device,
            ),
            output_scale=torch.empty(
                (rows + 1, *bad.get("scale_tail", (1,))),
                dtype=bad.get("scale", torch.float32),
                device=query.device,
            ),
        )

    def unexpected_compile(**_):
        pytest.fail("invalid BF16 inputs reached kernel compilation")

    monkeypatch.setattr(pa, "compile_pa_decode_tile", unexpected_compile)
    with pytest.raises(case["error"], match=case["match"]):
        pa.pa_decode(
            torch.empty_like(query),
            query,
            key,
            value,
            *rest,
            work_plan=plan,
            **options,
        )


def _mxfp4_inputs(device, lengths=(300, 1, 2048, 5)):
    """e4m3 query, MXFP4 K/V views and the dequantized reference, one query token."""
    torch.manual_seed(0)
    query, key, value, table, context = _make_inputs(
        1, 1, 16, 128, 128, torch.bfloat16, "block_scales", device, lengths
    )
    query = query.to(torch.float8_e4m3fn)
    (key_pool, logical_key), (value_pool, logical_value) = (
        _mxfp4_pages(key),
        _mxfp4_pages(value),
    )
    (kd, ks), (vd, vs) = _mxfp4_views(key_pool), _mxfp4_views(value_pool)
    return query, kd, ks, vd, vs, table, context, (logical_key, logical_value)


def _check_unsupported_mxfp4(invalid, error, match, device):
    """An MXFP4 input the wrapper refuses before any kernel compiles."""
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    query, kd, ks, vd, vs, table, context, _ = _mxfp4_inputs(device)
    output = torch.empty(query.shape, dtype=torch.bfloat16, device=device)
    options = {"key_scale": ks, "value_scale": vs, "work_plan": None}
    query_length = 1
    if invalid == "fp16-output":
        output = output.half()
    elif invalid == "fp16-query":
        query = query.to(torch.float16)
    elif invalid == "page-64":
        kd = kd[:, :, :64]
    elif invalid == "17-heads":
        query = torch.cat([query, query[:, :1]], 1)
        output = torch.empty(query.shape, dtype=torch.bfloat16, device=device)
    elif invalid == "sinks":
        options["sinks"] = torch.zeros(16, device=device)
    elif invalid == "sliding-window":
        options["sliding_window"] = 256
    elif invalid == "query-length-2":
        query_length = 2
    elif invalid == "compute-type":
        options["compute_type"] = torch.float8_e4m3fn
    elif invalid == "plan-free-strides":
        output = torch.empty(4, 32, 128, dtype=torch.bfloat16, device=device)[:, :16]
    elif invalid == "oversized-task":
        table = torch.zeros(4, 4097, dtype=torch.int32, device=device)
    elif invalid == "non-contiguous-table":
        table = torch.cat([table, table], 1)[:, ::2]
    elif invalid == "context-on-cpu":
        context = context.cpu()
    elif invalid == "context-length-mismatch":
        context = context[:3]
    elif invalid == "table-rows-mismatch":
        table = table[:3]
    elif invalid == "query-stride-2":
        strided = torch.empty(4, 16, 256, dtype=query.dtype, device=device)[..., ::2]
        query = strided.copy_(query)
    elif invalid == "output-stride-2":
        output = torch.empty(4, 16, 256, dtype=torch.bfloat16, device=device)[..., ::2]
    elif invalid == "query-span":
        # Just over 2**31 - 1 bytes between the first and the last row's end.
        rows = query.shape[0] - 1
        base = torch.empty(rows * 720_000_000 + 2048, dtype=query.dtype, device=device)
        query = base.as_strided(query.shape, (720_000_000, *query.stride()[1:]))
    elif invalid == "output-span":
        rows = output.shape[0] - 1
        base = torch.empty(rows * 400_000_000 + 2048, dtype=output.dtype, device=device)
        output = base.as_strided(output.shape, (400_000_000, *output.stride()[1:]))
    elif invalid == "output-on-cpu":
        output = output.cpu()
    elif invalid == "scratch-on-cpu":
        # Scratch is only used (and checked) when the plan has more than one partition.
        options["work_plan"] = pa.plan_pa_decode(context, 1, max_partitions=2)
        options["exp_sums"] = torch.empty(
            1, options["work_plan"].capacity, 16, device="cpu"
        )
    elif invalid == "key-scale-none":
        options["key_scale"] = None
    elif invalid == "scale-pages-mismatch":
        ks = ks[:1]
        options["key_scale"] = ks
    elif invalid == "misaligned-key":
        # One byte into the pool: in bounds, with the shape and strides unchanged.
        kd = kd.as_strided(kd.shape, kd.stride(), kd.storage_offset() + 1)
    elif invalid == "misaligned-scale":
        ks = ks.as_strided(ks.shape, ks.stride(), ks.storage_offset() - 1)
        options["key_scale"] = ks
    elif invalid == "rows-over-64":
        query_length = 5
        query = query.repeat_interleave(5, 0)
        output = torch.empty(query.shape, dtype=torch.bfloat16, device=device)
    elif invalid == "windowed-plan-query-length":
        options["sliding_window"] = 256
        options["work_plan"] = pa.plan_pa_decode(
            context, 1, sliding_window=256, query_length=2
        )
    elif invalid.startswith("windowed-plan"):
        options["work_plan"] = pa.plan_pa_decode(
            context, 1, max_partitions=int(invalid[-1]), sliding_window=256
        )
    with pytest.raises(error, match=match):
        pa.pa_decode(
            output, query, kd, vd, context, table, 1.0, query_length, **options
        )


def _check_select_rejected(monkeypatch, invalid, error, match):
    """The schedule refuses these itself, whatever the Python wrapper checks first."""
    traits = importlib.import_module("aiter.ops.flydsl.kernels.pa_decode.traits")
    arch, kv_dtype, query_dtype = _SELECT_INVALID[invalid]
    monkeypatch.setattr(traits, "get_rocm_arch", lambda: arch)
    with pytest.raises(error, match=match):
        traits.PaDecodeSchedule.select(
            head_dim=128,
            query_group_size=16,
            block_size=128,
            num_seqs=1,
            num_kv_heads=1,
            num_compute_units=256,
            work_capacity=1,
            query_dtype=query_dtype,
            kv_dtype=kv_dtype,
        )


def _one_hot_kv(key, value, table, context, compute_type, tokens_per_channel=256):
    """Zero K and one-hot V in channel (token // tokens_per_channel) % dim.

    With 256 tokens per channel each tile owns one output channel, so a task
    that drops or repeats a tile changes that channel's mean. With one, a row's
    output marks exactly the tokens it sees, and zero K keeps FP8 P exact.
    Scales are explicit because a zero K must not reach the quantizer.
    """
    dim, page = value.shape[-1], value.shape[2]
    dense = torch.zeros(value.shape, dtype=torch.float32, device=value.device)
    for seq, length in enumerate(context.tolist()):
        tokens = torch.arange(length, device=value.device)
        pages = table[seq, tokens // page].long()
        dense[pages, :, tokens % page, (tokens // tokens_per_channel) % dim] = 224
    scale = torch.ones(1, dtype=torch.float32, device=value.device)
    return (
        torch.zeros_like(key, dtype=compute_type),
        scale,
        dense.to(compute_type),
        scale * 0.25,
    )


def _nhd_caches(key, value, table, context, order, pool_blocks=None):
    """K and V views of one [page, token, KV head, 2 * dim] row store.

    ``order`` is the storage order outside the rows: "token" puts every KV
    head in one token row, "page" puts each head's page contiguous within a
    block, and "head" makes KV heads outermost. Unwritten K and V tails hold
    FP8 NaN: masking must drop K tails, and the kernel must zero-fill V tails
    because 0 * NaN would poison PV. Pool blocks past the table's pages stay
    unwritten.
    """
    pages, kv_heads, page, dim = key.shape
    pool = pool_blocks or pages
    options = {"dtype": key.dtype, "device": key.device}
    if order == "head":
        rows = torch.empty((kv_heads, pool, page, 2 * dim), **options).transpose(0, 1)
    elif order == "token":
        rows = torch.empty((pool, page, kv_heads, 2 * dim), **options).transpose(1, 2)
    else:
        rows = torch.empty((pool, kv_heads, page, 2 * dim), **options)
    rows[:pages, ..., :dim] = key
    rows[:pages, ..., dim:] = value
    nan = torch.tensor(0x7F, dtype=torch.uint8, device=key.device).view(key.dtype)
    for seq, length in enumerate(context.tolist()):
        if length % page:
            rows[table[seq, length // page], :, length % page :] = nan
    return rows.transpose(1, 2).split(dim, dim=-1)


def _check_pipe_policy(pa, case, arch, compile_kwargs):
    """Pin the selected specialization so a case cannot drift off its path."""
    from aiter.ops.flydsl.kernels.pa_decode.traits import (
        PaDecodeSchedule,
        PaDecodeTraits,
    )

    assert compile_kwargs[-1]["wide_kv_addressing"] == case["wide"]
    if case["cluster"] is not None:
        expected = case["cluster"] if arch == "gfx1250" else 0
        assert compile_kwargs[-1]["cluster_merge"] == expected
    if case["cluster_seqs"] is not None and arch == "gfx1250":
        assert compile_kwargs[-1]["cluster_seqs"] == case["cluster_seqs"]
    if case["cluster_steps"] is not None and arch == "gfx1250":
        assert compile_kwargs[-1]["cluster_steps"] == case["cluster_steps"]
    if case["cluster_runs"] is not None and arch == "gfx1250":
        assert compile_kwargs[-1]["cluster_runs"] == case["cluster_runs"]
    schedule_kwargs = dict(compile_kwargs[-1])
    schedule_kwargs.pop("architecture", None)
    schedule_kwargs.pop("direct_output", None)
    schedule_kwargs.pop("cluster_merge", None)
    schedule_kwargs.pop("cluster_seqs", None)
    schedule_kwargs.pop("cluster_steps", None)
    schedule_kwargs.pop("cluster_runs", None)
    if case["mtp4_fused"] is not None:
        tuned = (
            arch == "gfx950"
            and case["scale_mode"] == "per-token"
            and case["query_dtype"] == torch.bfloat16
        )
        schedule = PaDecodeSchedule.select(**schedule_kwargs)
        fused = PaDecodeTraits.create(schedule).MTP4_FUSED
        assert fused == (tuned and case["mtp4_fused"])
    if case["pipe"]:
        traits = PaDecodeTraits.create(PaDecodeSchedule.select(**schedule_kwargs))
        assert traits.D256_PIPE == (arch == "gfx950")
        if traits.D256_PIPE:
            assert (traits.stage_page_capacity > 0) == (case["staged"] is not False)
            if case["nhd_bufs"]:
                assert traits.NHD_V_BUFS == case["nhd_bufs"]


def _check_nhd_contracts(pa, output, arguments, options, plan, check):
    """Reject NHD views that break the 16-byte loads or the V tail bound."""
    query, key, value, *rest = arguments
    block, token, head, _ = key.stride()

    def view(tensor, stride, offset=0):
        return tensor.as_strided(tensor.shape, stride, tensor.storage_offset() + offset)

    def run(out, bad_key, bad_value):
        pa.pa_decode(out, query, bad_key, bad_value, *rest, work_plan=plan, **options)

    for invalid, message in [
        (view(key, key.stride(), offset=1), "16-byte"),
        (view(key, (block, token - 8, head, 1)), "16-byte"),
        (view(key, (block, 128, head, 1)), "overlap"),
    ]:
        with pytest.raises(ValueError, match=message):
            run(torch.empty_like(query), invalid, value)
    if key.shape[2] == 1:
        # A single KV head is never stepped, so its stride may be anything.
        odd = (block, token, 2**40 + 8, 1)
        output.fill_(float("nan"))
        run(output, view(key, odd), view(value, odd))
        check(output)


@pytest.mark.parametrize("case", _PA_DECODE_CASES)
def test_pa_decode(case, device, monkeypatch):
    """FP8/BF16/MXFP4 decode shares input, reference, planning and replay checks."""
    _run_pa_decode_case(case, device, monkeypatch)


def test_pa_decode_quant_empty_long_query(device, monkeypatch):
    """An empty sequence writes every descale of a query longer than a CTA."""
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("the fused FP8 output runs on gfx1250")
    _run_pa_decode_case(
        {
            "query_length": 129,
            "group_size": 1,
            "head_dim": 256,
            "block_size": 16,
            "lengths": (129, 0),
            "quant": "fused",
        },
        device,
        monkeypatch,
    )


def _run_pa_decode_case(case, device, monkeypatch):
    """FP8/BF16/MXFP4 decode shares input, reference, planning and replay checks.

    A case with ``invalid_input`` is an input the wrapper must refuse before any
    kernel compiles.
    """
    case = dict(
        {
            "query_length": 1,
            "kv_heads": 1,
            "group_size": 8,
            "head_dim": 128,
            "block_size": 64,
            "max_partitions": 1,
            "window": 0,
            "sink_dtype": None,
            "pattern": "random",
            "kv_dtype": "bf16",
            "query_dtype": torch.bfloat16,
            "scale_mode": "none",
            "trans_v": True,
            "capture": False,
            "lengths": None,
            "layout": "packed",
            "nhd_order": "page",
            "pool_blocks": None,
            "budget": None,
            "table_width": None,
            "max_context": "lengths",
            "wide": False,
            "pipe": False,
            "staged": None,
            "nhd_bufs": None,
            "nhd_contracts": False,
            "invalid_kind": "bf16",
            "plan_free": False,
            "pool": None,
            "exact": False,
            "strided_output": False,
            "ref_mean_min": None,
            "variants": False,
            "cluster": None,
            "query_splits": None,
            "fused": None,
            "pairs": None,
            "dims": None,
            "splits": None,
            "cluster_seqs": None,
            "cluster_steps": None,
            "cluster_runs": None,
            "quant": None,  # gfx1250 FP8 output path: "fused" or "fallback"
            "causal": True,
            "mtp4_fused": None,
        },
        **case,
    )
    arch = get_gfx_runtime()
    if case["kv_dtype"] == "mxfp4" and arch not in ("gfx950", "gfx1250"):
        pytest.skip("MXFP4 pa_decode runs on gfx950 and gfx1250")
    if case["invalid_kind"] == "mxfp4" and (
        (arch == "gfx1250" and case["invalid_input"] in _MXFP4_GFX950_ONLY_INVALID)
        or (arch == "gfx950" and case["invalid_input"] in _MXFP4_GFX1250_ONLY_INVALID)
    ):
        pytest.skip(f"MXFP4 on {arch} does not refuse {case['invalid_input']}")
    if (
        case["kv_dtype"] == "mxfp4"
        and arch == "gfx950"
        and (case["query_length"] > 1 or case["window"] or case["query_splits"])
    ):
        pytest.skip("gfx950 MXFP4 takes one query token without a window")
    if (
        arch != "gfx1250"
        and case["kv_dtype"] == "bf16"
        and case["query_dtype"] == torch.float16
        and "invalid_input" not in case
    ):
        pytest.skip("BF16 KV requires bfloat16 queries on gfx942/gfx950")
    if (
        arch != "gfx1250"
        and case["kv_dtype"] == "bf16"
        and not case["trans_v"]
        and "invalid_input" not in case
    ):
        pytest.skip("BF16 KV requires packed V caches on gfx942/gfx950")
    num_cu = torch.cuda.get_device_properties(device).multi_processor_count
    if case["max_partitions"] is not None and case["max_partitions"] > num_cu:
        pytest.skip(f"plan_pa_decode caps max_partitions at {num_cu} CUs")
    if case["layout"] == "nhd" and arch != "gfx950":
        pytest.skip("NHD decode is gfx950 only")
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    if arch != "gfx1250" and case.get("invalid_input") in _QUANT_OPERAND_ERRORS:
        pytest.skip("quantized PA output requires gfx1250")
    if get_gfx_runtime() == "gfx1250":
        if case["invalid_kind"] == "bf16" and case.get("invalid_input") in (
            "fp16-query",
            "plain-v",
        ):
            pytest.skip("gfx1250 supports FP16 queries and plain BF16 V caches")
        if (
            case["kv_dtype"] == "bf16"
            and case["head_dim"] % 128
            and case["head_dim"] != 64
        ):
            pytest.skip("gfx1250 supports head_dim 64 or multiples of 128")
    if case["invalid_kind"] == "mxfp4":
        _check_unsupported_mxfp4(
            case["invalid_input"], case["error"], case["match"], device
        )
        return
    if case["invalid_kind"] == "select":
        _check_select_rejected(
            monkeypatch, case["invalid_input"], case["error"], case["match"]
        )
        return
    query_length, kv_heads, group_size, dim, page, window = (
        case[name]
        for name in (
            "query_length",
            "kv_heads",
            "group_size",
            "head_dim",
            "block_size",
            "window",
        )
    )
    if case["pool_blocks"]:
        pool_bytes = case["pool_blocks"] * kv_heads * page * 2 * dim
        if torch.cuda.mem_get_info(device)[0] < pool_bytes + 2**30:
            pytest.skip(f"needs {pool_bytes} B of free GPU memory for the KV pool")
    torch.manual_seed(0)
    # An e4m3 query is the bf16 one rounded.
    query, key, value, table, context = _make_inputs(
        query_length,
        kv_heads,
        group_size,
        dim,
        page,
        (
            torch.bfloat16
            if case["query_dtype"] == torch.float8_e4m3fn
            else case["query_dtype"]
        ),
        case["pattern"],
        device,
        case["lengths"],
        case["table_width"],
    )
    nhd = case["layout"] == "nhd"
    pools = None
    if case["pool"]:
        # Hand-built pages: the pool, table, context and query replace the random ones.
        query, *pools, table, context = case["pool"](device=device)
    query = query.to(case["query_dtype"])
    compute_type = torch.bfloat16
    key_scale = value_scale = None
    vector = 8
    if case["kv_dtype"] == "fp8":
        compute_type = (
            torch.float8_e4m3fn
            if get_gfx_runtime() in ("gfx950", "gfx1250")
            else torch.float8_e4m3fnuz
        )
        vector = 16
        mode = case["scale_mode"]
        if case["pattern"] in ("one_hot_v", "one_hot_token"):
            tokens_per_channel = 1 if case["pattern"] == "one_hot_token" else 256
            key, key_scale, value, value_scale = _one_hot_kv(
                key, value, table, context, compute_type, tokens_per_channel
            )
        elif mode in ("per-tensor", "per-token"):
            quantize = pertoken_quant if mode == "per-token" else per_tensor_quant
            key, key_scale = quantize(key, quant_dtype=compute_type)
            value, value_scale = quantize(value, quant_dtype=compute_type)
        else:
            key, value = key.to(compute_type), value.to(compute_type)
            if mode == "python":
                key_scale, value_scale = 0.25, 2.0
    elif case["kv_dtype"] == "bf16":
        # FP16 queries read BF16 caches.
        key, value = key.to(compute_type), value.to(compute_type)
    if case["kv_dtype"] == "mxfp4":
        compute_type = torch.uint8
        (key_pool, logical_key), (value_pool, logical_value) = pools or (
            _mxfp4_pages(key),
            _mxfp4_pages(value),
        )
        (key_cache, key_scale), (value_cache, value_scale) = (
            _mxfp4_views(key_pool),
            _mxfp4_views(value_pool),
        )
    else:
        logical_key = key.float() * (1.0 if key_scale is None else key_scale)
        logical_value = value.float() * (1.0 if value_scale is None else value_scale)
        pages = key.shape[0]
    if nhd:
        assert query_length <= pa.pa_decode_nhd_max_query_length(
            device,
            kv_dtype=compute_type,
            head_dim=dim,
            block_size=page,
            query_group_size=group_size,
        )
        key_cache, value_cache = _nhd_caches(
            key, value, table, context, case["nhd_order"], case["pool_blocks"]
        )
    elif case["kv_dtype"] != "mxfp4":
        key_cache = (
            key.reshape(pages, kv_heads, page, dim // vector, vector)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )
        value_cache = (
            value.reshape(pages, kv_heads, page // vector, vector, dim)
            .permute(0, 1, 2, 4, 3)
            .contiguous()
            if case["trans_v"]
            else value.permute(0, 1, 3, 2).contiguous()
        )
    sinks = None
    if case["sink_dtype"] is not None:
        sinks = torch.linspace(
            -2, 2, query.shape[1], dtype=case["sink_dtype"], device=device
        )
        sinks[0], sinks[-1] = float("-inf"), float("inf")
    options = {
        "compute_type": compute_type,
        "key_scale": key_scale,
        "value_scale": value_scale,
        "sinks": sinks,
        "sliding_window": window,
        "causal": case["causal"],
        "max_context_length": (
            None
            if case["max_context"] is None
            else (
                context.max().item()
                if case["max_context"] == "lengths"
                else case["max_context"]
            )
        ),
    }
    arguments = (query, key_cache, value_cache, context, table, dim**-0.5, query_length)
    plan = pa.plan_pa_decode(
        context,
        kv_heads,
        max_partitions=case["max_partitions"],
        workgroup_budget=case["budget"],
        query_length=query_length,
        sliding_window=window,
    )
    if "invalid_input" in case:
        _check_unsupported_input(pa, arguments, options, plan, case, monkeypatch)
        return

    compile_kwargs = []
    compile_tile = pa.compile_pa_decode_tile

    def spy_tile(**kwargs):
        if case["query_splits"]:
            kwargs["query_splits"] = case["query_splits"]
        compile_kwargs.append(kwargs)
        return compile_tile(**kwargs)

    monkeypatch.setattr(pa, "compile_pa_decode_tile", spy_tile)

    output = torch.full_like(
        query,
        float("nan"),
        dtype=torch.bfloat16 if query.dtype == torch.float8_e4m3fn else query.dtype,
    )
    if case["strided_output"]:
        # Rows of a wider tensor: the output cannot be written directly (the reducer).
        output = torch.full(
            (query.shape[0], 2 * query.shape[1], dim),
            float("nan"),
            dtype=output.dtype,
            device=device,
        )[:, : query.shape[1]]
    workspace = {}
    if case["capture"]:
        scalar_shape = (kv_heads, plan.capacity, query_length * group_size)
        workspace = {
            "exp_sums": torch.empty(scalar_shape, dtype=torch.float32, device=device),
            "max_logits": torch.empty(scalar_shape, dtype=torch.float32, device=device),
            "temporary_output": torch.empty(
                (*scalar_shape, dim), dtype=output.dtype, device=device
            ),
        }

    def launch(**quant):
        pa.pa_decode(
            output,
            *arguments,
            work_plan=None if case["plan_free"] else plan,
            **options,
            **workspace,
            **quant,
        )

    def check(out=None):
        out = output if out is None else out
        if case["exact"]:
            # K = 0, Q = 0: the output is the mean of V, bit for bit and nonzero (the 5e-3
            # atol would pass a flushed result at 2**-126).
            rows = min(context[0].item(), 128)
            expected = logical_value[0, 0, :rows].double().mean(0).to(torch.bfloat16)
            assert (expected != 0).all()
            assert torch.equal(out[0, 0], expected), (out[0, 0, :4], expected[:4])
            return
        reference = _reference(
            # The kernel quantizes a bf16 query; an e4m3 query is used as stored (a
            # hand-built pool's query is used as given, its logits are what is extreme).
            (
                _round_query_e4m3(query)
                if case["kv_dtype"] == "mxfp4"
                and query.dtype == torch.bfloat16
                and not case["pool"]
                else query
            ),
            logical_key,
            logical_value,
            table,
            context,
            query_length,
            window,
            sinks,
            case["causal"],
            # The long peaked cases are the accuracy check of the P shift: fp64.
            torch.float64 if case["pattern"].startswith("peaked") else torch.float32,
        )
        if case["pool"]:
            assert torch.isfinite(reference).all() and reference.abs().max() > 0.1
        if case["ref_mean_min"]:
            assert reference.mean() > case["ref_mean_min"]
        _check_output(
            out,
            reference,
            (
                _MXFP4_GFX1250_TOL
                if case["kv_dtype"] == "mxfp4" and arch == "gfx1250"
                else 5e-3
            ),
        )

    launch()
    check()
    if case["variants"]:
        # Plan-free, a one-partition plan and uint8 views of the same bytes are one
        # task; a strided output takes the reducer, and a context-0 row is zero-filled
        # on every path (7.0 would stay otherwise).
        def run(out, caches=(key_cache, value_cache, key_scale, value_scale), **opts):
            key, value, ks, vs = caches
            pa.pa_decode(
                out,
                query,
                key,
                value,
                context,
                table,
                dim**-0.5,
                query_length,
                key_scale=ks,
                value_scale=vs,
                **opts,
            )
            return out

        free = run(torch.full_like(output, 7.0), work_plan=None)
        planned = run(torch.full_like(output, 7.0), work_plan=plan)
        as_bytes = run(
            torch.full_like(output, 7.0),
            caches=tuple(
                t.view(torch.uint8)
                for t in (key_cache, value_cache, key_scale, value_scale)
            ),
            work_plan=None,
        )
        assert torch.equal(free, planned) and torch.equal(free, as_bytes)
        check(free)
        padded = torch.full(
            (query.shape[0], 32, dim), 7.0, dtype=output.dtype, device=device
        )
        check(run(padded[:, : query.shape[1]], work_plan=plan))
        assert (padded[:, query.shape[1] :] == 7.0).all()
    if case["kv_dtype"] != "mxfp4":
        _check_pipe_policy(pa, case, arch, compile_kwargs)
    else:
        # MXFP4 KV is per-token KV: its e8m0 bytes are each row's scales.
        assert compile_kwargs and all(k["per_token_kv"] for k in compile_kwargs)
        if case["fused"] is not None:
            fused = any(k.get("fuse_tasks") == 2 for k in compile_kwargs)
            assert fused == case["fused"], compile_kwargs[-1]
        if case["pairs"] is not None and arch == "gfx1250":
            pairs = any(k.get("wave_pairs") for k in compile_kwargs)
            assert pairs == case["pairs"], compile_kwargs[-1]
        if case["splits"] is not None and arch == "gfx1250":
            assert compile_kwargs[-1]["query_splits"] == case["splits"]
        if case["dims"] is not None and arch == "gfx1250":
            dims = any(k.get("wave_dims") for k in compile_kwargs)
            assert dims == case["dims"], compile_kwargs[-1]
        if case["cluster"] is not None and arch == "gfx1250":
            assert compile_kwargs[-1]["cluster_merge"] == case["cluster"]
    if case["nhd_contracts"]:
        _check_nhd_contracts(pa, output, arguments, options, plan, check)
    if case["quant"] and arch == "gfx1250":
        _check_quant_output(launch, query, output, compile_kwargs, case)
        # FP8 and BF16 tiles leave the MXFP8 output to the reducer, whatever
        # the V layout and the K/V scales: one of each checks it. Its plan may
        # round differently from the plain call's, so the reference calls take
        # it too, with an MXFP8 output of their own.
        if case["trans_v"] and case["scale_mode"] != "per-token":
            scratch = {
                "quantized_output": torch.empty_like(output, dtype=dtypes.fp8),
                "output_scale": torch.empty(
                    output.shape[0],
                    output[0].numel() // 32,
                    dtype=dtypes.fp8_e8m0,
                    device=device,
                ),
            }
            _check_quant_output(
                lambda **quant: launch(**{**scratch, **quant}),
                query,
                output,
                compile_kwargs,
                {**case, "quant": "fallback", "mx": True},
            )
            check()
    elif case["quant"]:
        with pytest.raises(NotImplementedError, match="requires gfx1250"):
            launch(
                quantized_output=torch.empty_like(output, dtype=dtypes.fp8),
                output_scale=torch.empty(output.shape[0], 1, device=device),
            )
    if case["capture"]:
        # Compile/allocate before capture; replay must observe changed query data.
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            launch()
        torch.cuda.current_stream().wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            launch()
        for _ in range(2):
            query.neg_()
            output.fill_(float("nan"))
            graph.replay()
            check()

    # Reuse the validated inputs after restoring the test compilation spy.
    return case, launch, check, arguments, options, plan


@pytest.mark.parametrize("variant", ["arch", "bf16", "mtp", "page16", "page128"])
def test_pa_decode_nhd_rejected(variant, device, monkeypatch):
    """NHD requires gfx950 FP8 page 64 and at most 32 query rows."""
    arch = get_gfx_runtime()
    if (variant == "arch") == (arch == "gfx950"):
        pytest.skip(f"{variant} is not a rejected NHD variant on {arch}")
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    fp8 = dtypes.fp8

    def unexpected_compile(**_):
        pytest.fail("rejected NHD inputs reached kernel compilation")

    monkeypatch.setattr(pa, "compile_pa_decode_tile", unexpected_compile)
    page = {"page16": 16, "page128": 128}.get(variant, 64)
    # GQA 8: query length 5 is 40 rows, past the pipe's two M-tiles.
    query_length = 5 if variant == "mtp" else 1
    dtype = torch.bfloat16 if variant == "bf16" else fp8
    query = torch.zeros((query_length, 8, 256), dtype=torch.bfloat16, device=device)
    cache = torch.zeros((2, page, 1, 256), dtype=dtype, device=device)
    context = torch.tensor([page], dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    plan = pa.plan_pa_decode(context, 1, max_partitions=1, query_length=query_length)
    assert query_length > pa.pa_decode_nhd_max_query_length(
        device, kv_dtype=dtype, head_dim=256, block_size=page, query_group_size=8
    )
    with pytest.raises(NotImplementedError, match="NHD"):
        pa.pa_decode(
            torch.empty_like(query),
            query,
            cache,
            cache,
            context,
            table,
            256**-0.5,
            query_length,
            compute_type=dtype,
            key_scale=None if variant == "bf16" else scale,
            value_scale=None if variant == "bf16" else scale,
            work_plan=plan,
        )


@pytest.mark.parametrize(
    "softmax_scale", [-(256**-0.5), 0.0, float("nan"), float("inf")]
)
def test_pa_decode_softmax_scale_rejected(softmax_scale, device, monkeypatch):
    """Masked scores can be scaled after masking, so the scales must be positive.

    The same value is also passed as a host-scalar K scale.
    """
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")

    def unexpected_compile(**_):
        pytest.fail("a rejected scale reached kernel compilation")

    monkeypatch.setattr(pa, "compile_pa_decode_tile", unexpected_compile)
    query = torch.zeros((1, 8, 256), dtype=torch.bfloat16, device=device)
    # Packed caches pass layout validation on every arch; NHD is gfx950-only.
    key = torch.zeros((2, 1, 16, 64, 16), dtype=dtypes.fp8, device=device)
    value = torch.zeros((2, 1, 4, 256, 16), dtype=dtypes.fp8, device=device)
    context = torch.tensor([64], dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    plan = pa.plan_pa_decode(context, 1, max_partitions=1)
    for bad, softmax, key_scale in (
        ("softmax_scale", softmax_scale, scale),
        ("key_scale", 256**-0.5, softmax_scale),
    ):
        with pytest.raises(ValueError, match=bad):
            pa.pa_decode(
                torch.empty_like(query),
                query,
                key,
                value,
                context,
                table,
                softmax,
                1,
                key_scale=key_scale,
                value_scale=scale,
                work_plan=plan,
            )


def _mxfp8_quant(x):
    """Group-32 MXFP8 of the rows of ``x`` as o_proj's split quant: E8M0 scale
    ceil_pow2(max(amax, 1e-10) / 448), values clamped to +-448, RNE."""
    groups = x.float().flatten(1).unflatten(-1, (-1, 32))
    amax = groups.abs().amax(-1).clamp_min(1e-10)
    bits = (amax * torch.tensor(1.0 / 448.0, device=x.device)).view(torch.int32)
    code = (bits >> 23) + ((bits & 0x7FFFFF) != 0).int()
    scaled = groups * ((254 - code).clamp_min(0) << 23).view(torch.float32)[..., None]
    return scaled.clamp(-448.0, 448.0).to(dtypes.fp8).view(x.shape), code.byte()


def _check_quant_output(launch, query, output, compile_kwargs, case, pad=3):
    """The FP8 output equals a separate quant of PA's output bit for bit (the
    standalone per-token quant, or with ``case["mx"]`` the group-32 MXFP8 one),
    eagerly and in graph replays; poisoned outputs show every row is written,
    padded rows included. ``case["quant"]`` pins the path: "fused" quantizes in
    the tile epilogue; "fallback" runs the standalone quant after the BF16
    output, or leaves the MXFP8 output to the reducer, so a plan that silently
    stops fusing fails here.
    """
    fused, mx = case["quant"] == "fused", case.get("mx", False)
    tile_quant = ("mxfp8" if mx else "fp8") if fused else None
    rows = output.shape[0]
    fp8 = torch.empty(
        (rows + pad, *output.shape[1:]), dtype=dtypes.fp8, device=output.device
    )
    scale = torch.empty(
        rows + pad,
        output[0].numel() // 32 if mx else 1,
        dtype=dtypes.fp8_e8m0 if mx else torch.float32,
        device=output.device,
    )

    def run(store_output):
        output.fill_(float("nan"))
        fp8.view(torch.uint8).fill_(0x7F)
        scale.view(torch.uint8).fill_(0xFF)
        launch(
            quantized_output=fp8,
            output_scale=scale,
            store_output=store_output,
            quantized_pad_rows=pad,
        )

    def check(store_output):
        stored = output.clone()
        launch()
        if mx:
            ref_fp8, ref_scale = _mxfp8_quant(output)
        else:
            ref_fp8, ref_scale = torch.empty_like(fp8[:rows]), torch.empty_like(
                scale[:rows]
            )
            dynamic_per_token_scaled_quant(
                ref_fp8.view(rows, -1), output.view(rows, -1), ref_scale
            )
        assert torch.equal(stored, output) if store_output else stored.isnan().all()
        assert torch.equal(fp8[:rows].view(torch.uint8), ref_fp8.view(torch.uint8))
        assert torch.equal(scale[:rows].view(torch.uint8), ref_scale.view(torch.uint8))
        # Padded rows: FP8 zeros with a unit scale (E8M0 127).
        ones = scale[rows:].view(torch.uint8) == 127 if mx else scale[rows:] == 1
        assert (fp8[rows:].view(torch.uint8) == 0).all() and ones.all()

    for store_output in (True, False):
        run(store_output)
        assert compile_kwargs[-1].get("quant_dtype") == tile_quant
        check(store_output)
    if case["capture"]:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(False)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(False)
        query.neg_()
        graph.replay()
        check(False)


def _poison_unowned(cache, scale, owned, fill):
    """Overwrite K/V rows no sequence owns (and their per-token scales)."""
    rows = ~owned[:, None, :].expand(-1, cache.shape[1], -1)
    if cache.dtype == torch.bfloat16:
        bits = {"zero": 0, "nan": 0x7FC0, "inf": 0x7F80}[fill]
        cache.view(torch.int16)[rows] = bits
    else:
        # E4M3 has no infinity; its largest finite magnitude stands in.
        nan = 0x80 if cache.dtype == torch.float8_e4m3fnuz else 0x7F
        bits = {"zero": 0, "nan": nan, "inf": 0x7E}[fill]
        cache.view(torch.uint8)[rows] = bits
    if scale is not None and scale.dtype in (torch.uint8, dtypes.fp8_e8m0):
        # e8m0: 255 is NaN, 254 is 2**127.
        scale.view(torch.uint8)[rows] = {"zero": 0, "nan": 255}.get(fill, 254)
    elif scale is not None and scale.numel() > 1:
        scale.view(scale.shape[:3])[rows] = {"zero": 0.0, "nan": float("nan")}.get(
            fill, float("inf")
        )


@pytest.mark.parametrize("fill", ["nan", "inf"])
@pytest.mark.parametrize(
    "query_length,kv_heads,group_size,head_dim",
    [(1, 1, 8, 128), (4, 2, 8, 256), (4, 1, 16, 128)],
)
@pytest.mark.parametrize("block_size", [16, 64, 128])
@pytest.mark.parametrize(
    "kv",
    ["fp8-per-tensor", "fp8-per-tensor-plain-v", "fp8-per-token", "bf16", "mxfp4"],
)
def test_pa_decode_unowned_kv_rows(
    device, kv, block_size, query_length, kv_heads, group_size, head_dim, fill
):
    """Rows no sequence owns contribute exactly zero, even when NaN or Inf.

    Padded block-table lanes read block 0 and the last page's tail past the
    context is read as is. Both may hold NaN (a recycled page, a checkpoint
    image); P is zero there but 0 * NaN is NaN in PV.
    ``mask_unowned_kv=False`` skips the masking and matches it on clean input.
    """
    if get_gfx_runtime() == "gfx1250" and kv != "mxfp4":
        pytest.skip("gfx1250 FP8/BF16 pipelines still require finite unowned V rows")
    if kv == "mxfp4" and (
        get_gfx_runtime() not in ("gfx950", "gfx1250")
        or (block_size, head_dim) != (128, 128)
        or (get_gfx_runtime() == "gfx950" and query_length != 1)
    ):
        pytest.skip("MXFP4 pa_decode: page 128, head_dim 128; gfx950 one query token")
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    torch.manual_seed(0)
    lengths = tuple(max(n, query_length) for n in (1, 17, 255, 257, 1000))
    query, key, value, table, context = _make_inputs(
        query_length,
        kv_heads,
        group_size,
        head_dim,
        block_size,
        torch.bfloat16,
        "random",
        device,
        lengths,
    )
    # Page 0 is owned by no sequence; padded block-table lanes point at it.
    spare = torch.zeros_like(key[:1])
    key, value = torch.cat([spare, key]), torch.cat([spare, value])
    table = torch.nn.functional.pad(table + 1, (0, 2))
    owned = torch.zeros(key.shape[0], block_size, dtype=torch.bool, device=device)
    for seq, length in enumerate(lengths):
        tokens = torch.arange(length, device=device)
        owned[table[seq, tokens // block_size].long(), tokens % block_size] = True

    key_scale = value_scale = None
    vector = 8
    if kv.startswith("fp8"):
        compute_type = (
            torch.float8_e4m3fn
            if get_gfx_runtime() == "gfx950"
            else torch.float8_e4m3fnuz
        )
        vector = 16
        quantize = pertoken_quant if kv == "fp8-per-token" else per_tensor_quant
        key, key_scale = quantize(key, quant_dtype=compute_type)
        value, value_scale = quantize(value, quant_dtype=compute_type)
    if kv == "mxfp4":
        (key_pool, logical_key), (value_pool, logical_value) = (
            _mxfp4_pages(key),
            _mxfp4_pages(value),
        )
    else:
        logical_key = key.float() * (1.0 if key_scale is None else key_scale)
        logical_value = value.float() * (1.0 if value_scale is None else value_scale)
    reference = _reference(
        query, logical_key, logical_value, table, context, query_length, 0, None
    )
    plan = pa.plan_pa_decode(context, kv_heads, query_length=query_length)

    def run(fill, mask_unowned_kv=True):
        if kv == "mxfp4":
            (k, ks), (v, vs) = (
                _mxfp4_views(key_pool.clone()),
                _mxfp4_views(value_pool.clone()),
            )
        else:
            k, v = key.clone(), value.clone()
            ks = None if key_scale is None else key_scale.clone()
            vs = None if value_scale is None else value_scale.clone()
        _poison_unowned(k, ks, owned, fill)
        _poison_unowned(v, vs, owned, fill)
        key_cache, value_cache = k, v
        if kv != "mxfp4":
            pages = k.shape[0]
            key_cache = (
                k.reshape(pages, kv_heads, block_size, head_dim // vector, vector)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )
            if kv == "fp8-per-tensor-plain-v":
                value_cache = v.permute(0, 1, 3, 2).contiguous()
            else:
                value_cache = (
                    v.reshape(pages, kv_heads, block_size // vector, vector, head_dim)
                    .permute(0, 1, 2, 4, 3)
                    .contiguous()
                )
        output = torch.full_like(query, float("nan"))
        pa.pa_decode(
            output,
            query,
            key_cache,
            value_cache,
            context,
            table,
            head_dim**-0.5,
            query_length,
            compute_type=key_cache.dtype,
            key_scale=ks,
            value_scale=vs,
            work_plan=plan,
            max_context_length=max(lengths),
            mask_unowned_kv=mask_unowned_kv,
        )
        return output

    clean, poisoned = run("zero"), run(fill)
    assert torch.isfinite(poisoned).all()
    # Short FP8 contexts round P coarsely; exactness is the bitwise check.
    tol = 5e-3 if kv == "bf16" else 2.5e-2
    torch.testing.assert_close(poisoned.float(), reference, atol=tol, rtol=tol)
    assert torch.equal(poisoned, clean)
    if fill == "nan":
        assert torch.equal(run("zero", mask_unowned_kv=False), clean)


def test_pa_decode_nhd_partial_tile_zero_logits(device):
    """Multi-tile NHD q=1 decode must mask scores on the final partial tile."""
    if get_gfx_runtime() != "gfx950":
        pytest.skip("NHD pa_decode is gfx950-only")
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    num_blocks = 5
    block_size = 64
    head_dim = 256
    query = torch.zeros((1, 8, head_dim), dtype=torch.bfloat16, device=device)
    key_cache = torch.zeros(
        (num_blocks, block_size, 1, head_dim), dtype=torch.float8_e4m3fn, device=device
    )
    value_cache = torch.ones(
        (num_blocks, block_size, 1, head_dim), dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    block_tables = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(
        0
    )
    context_lengths = torch.tensor([257], dtype=torch.int32, device=device)
    plan = pa.plan_pa_decode(
        context_lengths,
        1,
        query_length=1,
        workgroup_budget=1,
    )
    output = torch.empty_like(query)
    pa.pa_decode(
        output,
        query,
        key_cache,
        value_cache,
        context_lengths,
        block_tables,
        head_dim**-0.5,
        1,
        compute_type=torch.float8_e4m3fn,
        key_scale=1.0,
        value_scale=1.0,
        work_plan=plan,
        max_context_length=257,
    )
    torch.testing.assert_close(
        output.float(),
        torch.ones_like(output, dtype=torch.float32),
        atol=1e-2,
        rtol=1e-2,
    )


# NVFP4 K/V (gfx1250 wave tile), the MiniMax-M3 sparse KV pool layout: per (page,
# KV head) [128, D / 2] e2m1 bytes (element 2j in the low nibble) and [128, D / 16]
# E4M3 scales. Every row is its own sequence over a compacted table of its top-16
# pages, the partial tail page last, as ATOM builds it.
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _nvfp4_dequant(payload, scales):
    codes = torch.stack([payload & 15, payload >> 4], -1).flatten(-2).long()
    values = torch.tensor(_E2M1, device=payload.device)[codes & 7]
    values = values * (1 - 2 * (codes >> 3)).float()
    return (values.unflatten(-1, (-1, 16)) * scales.float()[..., None]).flatten(-2)


def _nvfp4_inputs(
    rows,
    device,
    dtype,
    kv_heads=1,
    group=16,
    max_len=2048,
    query_length=1,
    window=0,
    sinks=False,
    interleave=False,
):
    """Query, (K, K scales, V, V scales), table, lengths, sinks and the fp32
    reference over the dequantized cache. ``interleave`` stores a page's K and V
    scales side by side, so both planes are strided views."""
    g = torch.Generator(device=device).manual_seed(0)
    seqs, pages = rows // query_length, rows // query_length * 16 + 8
    shape = (2, pages, kv_heads, 128)
    payload = torch.randint(0, 256, (*shape, 64), generator=g, device=device)
    # K head rows spread over E4M3's range, as real activations are.
    spread = torch.randint(-6, 4, (*shape, 1), generator=g, device=device)
    spread[1] = -1
    scales = torch.rand(*shape, 8, generator=g, device=device) * torch.exp2(spread)
    payload, scales = payload.to(torch.uint8), scales.to(torch.float8_e4m3fn)
    perm = torch.randperm(pages, generator=g, device=device)
    table = perm[: seqs * 16].view(seqs, 16).int()
    lengths = torch.randint(1, max_len + 1, (seqs,), generator=g, device=device)
    lengths[::7], lengths[3::11] = max_len, 0
    lengths[5::13] = lengths[5::13] % 128 + 1
    # Nonempty MTP sequences hold their own query tokens.
    lengths = torch.where(lengths > 0, lengths.clamp(min=query_length), lengths).int()
    query = torch.randn(rows, kv_heads * group, 128, generator=g, device=device)
    query[:, ::5] *= 8  # o_proj inputs of very different magnitude per head
    query = query.to(dtype)
    # Sinks as large as the scores' log-sum-exp, so that dropping them shows.
    sink = torch.linspace(0, 40, kv_heads * group, device=device) if sinks else None
    k, v = _nvfp4_dequant(payload, scales).unbind(0)
    expected = _reference(query, k, v, table, lengths, query_length, window, sink)
    if interleave:
        ks, vs = scales.transpose(0, 1).contiguous().unbind(1)
    else:
        ks, vs = scales.unbind(0)
    for seq, n in enumerate(lengths.tolist()):
        if n % 128:  # never-written tail bytes must not be read
            for plane in (ks, vs):
                plane[table[seq, (n - 1) // 128], :, n % 128 :] = float("nan")
    k, v = payload.unbind(0)
    return query, (k, ks, v, vs), table, lengths, sink, expected


def _nvfp4_mode(kwargs):
    if kwargs.get("cluster_merge"):
        shared = kwargs.get("cluster_seqs", 1)
        return f"cluster{kwargs['cluster_merge']}" + (
            f"x{shared}" if shared > 1 else ""
        )
    if kwargs.get("direct_output"):
        return "direct" if kwargs["num_partitions"] == 1 else "merge"
    return "reduce"


@pytest.mark.parametrize("case", list(_NVFP4_CASES))
def test_pa_decode_nvfp4(case, device, monkeypatch):
    """NVFP4 K/V against an fp32 reference over the dequantized cache, then the
    per-token FP8 and the MXFP8 outputs bit for bit against separate quants of
    the same call's output."""
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("NVFP4 pa_decode runs on gfx1250")
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    rows, plan_kwargs, kwargs, mode = _NVFP4_CASES[case]
    kwargs = dict(kwargs)
    dtype, view = kwargs.pop("dtype", torch.bfloat16), kwargs.pop("view", torch.uint8)
    query, (k, ks, v, vs), table, lengths, sinks, expected = _nvfp4_inputs(
        rows, device, dtype, **kwargs
    )
    query_length, window = kwargs.get("query_length", 1), kwargs.get("window", 0)
    plan = pa.plan_pa_decode(
        lengths,
        k.shape[1],
        query_length=query_length,
        sliding_window=window,
        **plan_kwargs,
    )
    compiled = []
    compile_tile = pa.compile_pa_decode_tile
    monkeypatch.setattr(
        pa,
        "compile_pa_decode_tile",
        lambda **kw: compiled.append(kw) or compile_tile(**kw),
    )
    output = torch.empty_like(query)
    launch = partial(
        pa.pa_decode, output, query, k.view(view), v.view(view), lengths, table,
        128**-0.5, query_length, key_scale=ks, value_scale=vs, work_plan=plan,
        max_context_length=kwargs.get("max_len", 2048), sinks=sinks,
        sliding_window=window,
    )  # fmt: skip
    for _ in range(2):  # the second call takes the recorded-launch path
        output.fill_(float("nan"))
        launch()
        assert torch.isfinite(output).all()
        torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)
    assert compiled[-1]["kv_scale_dtype"] == torch.float8_e4m3fn
    assert _nvfp4_mode(compiled[-1]) == mode
    # Empty rows free slots, so merge plans split some row over several tasks.
    assert mode != "merge" or (plan.reduce_info[:, 1] > 1).any()
    # One KV head a CTA, or a cluster merging one sequence (a shared cluster's
    # mode ends in its sequence count), holds whole tokens; query-split tiles
    # do not.
    fused = (
        k.shape[1] == 1
        and (mode == "direct" or (mode.startswith("cluster") and "x" not in mode))
        and query_length * kwargs.get("group", 16) <= 16
    )
    quant = {"quant": "fused" if fused else "fallback", "capture": True}
    _check_quant_output(launch, query, output, compiled, quant)
    # MXFP8 groups lie in one head row: the tile writes them in every mode that
    # writes final rows, query-split tiles included.
    mx = {"quant": "fallback" if mode == "reduce" else "fused", "mx": True}
    _check_quant_output(launch, query, output, compiled, {**mx, "capture": True})


def test_pa_decode_nvfp4_rejects(device):
    """Partial or unaligned scale planes, pages other than 128 tokens and more
    than 16 query heads a KV head raise."""
    if get_gfx_runtime() != "gfx1250":
        pytest.skip("NVFP4 pa_decode runs on gfx1250")
    pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    query, (k, ks, v, vs), table, lengths, _, _ = _nvfp4_inputs(
        6, device, torch.bfloat16
    )
    plan = pa.plan_pa_decode(lengths, 1)
    call = partial(
        pa.pa_decode, torch.empty_like(query), query, k, v, lengths, table, 0.1, 1,
        work_plan=plan,
    )  # fmt: skip
    with pytest.raises(ValueError, match="key_scale/value_scale must be"):
        call(key_scale=ks[..., :4], value_scale=vs[..., :4])
    shifted = torch.empty(ks.numel() + 16, dtype=ks.dtype, device=device)
    with pytest.raises(ValueError, match="16-byte aligned"):
        call(key_scale=shifted[8 : 8 + ks.numel()].view(ks.shape), value_scale=vs)
    # The same storage as 64-token pages: every page id stays in bounds even
    # for the page-128 tile this call must not reach.
    short = lengths.clamp(max=16 * 64)
    k64, v64, ks64, vs64 = (x.view(2 * x.shape[0], 1, 64, -1) for x in (k, v, ks, vs))
    with pytest.raises(NotImplementedError, match="page 128"):
        pa.pa_decode(
            torch.empty_like(query),
            query,
            k64,
            v64,
            short,
            table,
            0.1,
            1,
            key_scale=ks64,
            value_scale=vs64,
            work_plan=pa.plan_pa_decode(short, 1),
        )
    wide = torch.cat([query, query], 1)  # 32 query heads over the one KV head
    with pytest.raises(NotImplementedError, match="16 query rows"):
        pa.pa_decode(
            torch.empty_like(wide),
            wide,
            k,
            v,
            lengths,
            table,
            0.1,
            1,
            key_scale=ks,
            value_scale=vs,
            work_plan=plan,
        )
