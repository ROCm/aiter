# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Native paged FP8 correctness checks on gfx950."""

import math
from types import SimpleNamespace

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import flydsl_flash_attn_paged_prefill_func
from aiter.ops.flydsl.kernels import flash_attn_paged_fp8_func_gfx950 as paged
from aiter.test_common import checkAllclose

# Match the paged-FMHA benchmark for active rows; masked rows stay exact.
FP8_RTOL = 0.02
FP8_ATOL = 0.02
LSE_RTOL = 1e-4
LSE_ATOL = 1e-4

DIMS = [(128, 128), (192, 128), (192, 192)]
# Every layout/width pair, with both metadata forms distributed across them.
LAYOUT_CASES = [
    (1, "linear3d", 128, 128, False),
    (1, "linear3d", 192, 128, True),
    (1, "linear3d", 192, 192, False),
    (1, "linear", 128, 128, True),
    (1, "linear", 192, 128, False),
    (1, "linear", 192, 192, True),
    (16, "vectorized", 128, 128, False),
    (16, "vectorized", 192, 128, True),
    (16, "vectorized", 192, 192, False),
    (64, "vectorized", 128, 128, True),
    (64, "vectorized", 192, 128, False),
    (64, "vectorized", 192, 192, True),
    (1024, "vectorized", 128, 128, False),
    (1024, "vectorized", 192, 128, True),
    (1024, "vectorized", 192, 192, False),
]
gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950",
    reason="native paged FP8 requires gfx950",
)


def _quantize(x):
    scale = (x.abs().max() / 448).clamp_min(1e-8).reshape(1)
    return (x / scale).to(torch.float8_e4m3fn), scale


def make_case(
    page,
    layout,
    d,
    dv,
    *,
    qlens=(33, 17),
    klens=(129, 65),
    heads=(6, 2),
    seed=17,
):
    """Build independent physical caches and a packed query batch."""
    torch.manual_seed(seed)
    hq, hkv = heads
    counts = [(n + page - 1) // page for n in klens]
    maxkv = ((max(klens, default=0) + 127) // 128) * 128
    capacity = (maxkv + page - 1) // page
    npages = max(1, sum(counts))
    ids = torch.randperm(npages, device="cuda", dtype=torch.int32)
    table = torch.full((len(qlens), capacity), -1, device="cuda", dtype=torch.int32)
    offset = 0
    for b, count in enumerate(counts):
        table[b, :count] = ids[offset : offset + count]
        offset += count
    q, qs = _quantize(torch.randn(max(sum(qlens), 1), hq, d, device="cuda") * 0.2)
    q = q[: sum(qlens)]
    klin, ks = _quantize(torch.randn(npages, page, hkv, d, device="cuda") * 0.2)
    vlin, vs = _quantize(torch.randn(npages, page, hkv, dv, device="cuda") * 0.2 + 0.25)
    if layout == "vectorized":
        k = (
            klin.view(npages, page, hkv, d // 16, 16)
            .permute(0, 2, 3, 1, 4)
            .contiguous()
        )
        v = (
            vlin.view(npages, page // 16, 16, hkv, dv)
            .permute(0, 3, 1, 4, 2)
            .contiguous()
        )
    elif layout == "linear3d":
        k, v = klin[:, 0], vlin[:, 0]
    else:
        k, v = klin, vlin
    cuq = torch.tensor(
        [0, *torch.tensor(qlens).cumsum(0).tolist()], dtype=torch.int32, device="cuda"
    )
    lengths = torch.tensor(klens, dtype=torch.int32, device="cuda")
    output = torch.full(
        (sum(qlens), hq, dv), float("nan"), dtype=torch.bfloat16, device="cuda"
    )
    return SimpleNamespace(
        page=page,
        layout=layout,
        d=d,
        dv=dv,
        hq=hq,
        hkv=hkv,
        q=q,
        k=k,
        v=v,
        qs=qs,
        ks=ks,
        vs=vs,
        cuq=cuq,
        lengths=lengths,
        table=table,
        qlens=list(qlens),
        klens=list(klens),
        maxq=max(qlens, default=0),
        maxkv=maxkv,
        out=output,
    )


def reference(case, *, scale=None, lengths=None, return_lse=False):
    """Logical token reconstruction and FP32 attention, without kernel helpers."""
    scale = case.d**-0.5 if scale is None else scale
    lengths = case.klens if lengths is None else lengths
    output, lse = [], []
    offset = 0
    for b, (qlen, klen) in enumerate(zip(case.qlens, lengths)):
        if klen == 0:
            output.append(torch.zeros(qlen, case.hq, case.dv, device="cuda"))
            if return_lse:
                lse.append(torch.full((case.hq, qlen), -float("inf"), device="cuda"))
            offset += qlen
            continue
        physical = case.table[b, : (klen + case.page - 1) // case.page].long()
        k, v = case.k[physical], case.v[physical]
        if case.layout == "vectorized":
            k, v = k.permute(0, 3, 1, 2, 4), v.permute(0, 2, 4, 1, 3)
        k = k.reshape(-1, case.hkv, case.d)[:klen].float() * case.ks
        v = v.reshape(-1, case.hkv, case.dv)[:klen].float() * case.vs
        q = case.q[offset : offset + qlen].float() * case.qs
        offset += qlen
        k = k.repeat_interleave(case.hq // case.hkv, dim=1)
        v = v.repeat_interleave(case.hq // case.hkv, dim=1)
        scores = q.transpose(0, 1) @ k.transpose(0, 1).transpose(-1, -2) * scale
        allowed = (
            torch.arange(klen, device="cuda")[None, :]
            <= torch.arange(qlen, device="cuda")[:, None] + klen - qlen
        )
        scores = scores.masked_fill(~allowed, float("-inf"))
        if return_lse:
            lse.append(torch.logsumexp(scores, dim=-1))
        probability = torch.softmax(scores, dim=-1).nan_to_num(0)
        output.append((probability @ v.transpose(0, 1)).transpose(0, 1))
    output = (
        torch.cat(output) if output else torch.empty_like(case.out, dtype=torch.float32)
    )
    if return_lse:
        return output, (
            torch.cat(lse, dim=1)
            if lse
            else torch.empty((case.hq, 0), dtype=torch.float32, device=case.q.device)
        )
    return output


def run_case(case, **kwargs):
    options = {
        "block_table": case.table,
        "seqlen_k": case.lengths,
        "q_descale": case.qs,
        "k_descale": case.ks,
        "v_descale": case.vs,
        "out": case.out,
    }
    options.update(kwargs)
    # Scheduling variants are kernel-only controls, not public API options.
    fn = (
        paged.flydsl_flash_attn_paged_fp8_func
        if "dualwave_swp_lazy_rescale" in options
        else flydsl_flash_attn_paged_prefill_func
    )
    return fn(case.q, case.k, case.v, case.cuq, case.maxq, case.maxkv, **options)


def csr_metadata(case, prefix=0):
    counts = [(length + case.page - 1) // case.page for length in case.klens]
    offsets = [prefix]
    chunks = [torch.full((prefix,), -1, dtype=torch.int32, device=case.q.device)]
    for batch, count in enumerate(counts):
        offsets.append(offsets[-1] + count)
        chunks.append(case.table[batch, :count])
    chunks.append(torch.full((3,), -1, dtype=torch.int32, device=case.q.device))
    last = [(length - 1) % case.page + 1 if length else 0 for length in case.klens]
    return {
        "block_table": None,
        "kv_indptr": torch.tensor(offsets, dtype=torch.int32, device=case.q.device),
        "kv_page_indices": torch.cat(chunks),
        "kv_last_page_lens": torch.tensor(
            last, dtype=torch.int32, device=case.q.device
        ),
    }


@gfx950
def test_csr_page1_optional_last_lengths():
    case = make_case(1, "linear3d", 128, 128)
    options = csr_metadata(case)
    explicit = check_case(case, **options).clone()
    options["kv_last_page_lens"] = None
    torch.testing.assert_close(check_case(case, **options), explicit, rtol=0, atol=0)


def check_accuracy(case, actual, expected, *, msg="paged FP8"):
    """Check masked rows exactly and all active rows with the benchmark tolerance."""
    offset = 0
    actual, expected = actual.float(), expected.float()
    for batch, (qlen, klen) in enumerate(zip(case.qlens, case.klens)):
        masked = min(qlen, max(0, qlen - klen))
        for begin, end, rtol, atol in (
            (0, masked, 0, 0),
            (masked, qlen, FP8_RTOL, FP8_ATOL),
        ):
            if begin == end:
                continue
            rows = slice(offset + begin, offset + end)
            context = f"{msg}, batch={batch}, rows[{rows.start}:{rows.stop}]: "
            error = checkAllclose(
                actual[rows],
                expected[rows],
                rtol=rtol,
                atol=atol,
                tol_err_ratio=0,
                msg=context,
            )
            assert error == 0, (
                f"{context}{error:.2%} of elements outside tolerance "
                f"(rtol={rtol}, atol={atol})"
            )
        offset += qlen
    assert offset == actual.shape[0] == expected.shape[0]


def check_case(case, **kwargs):
    actual = run_case(case, **kwargs)
    torch.cuda.synchronize()
    assert actual is kwargs.get("out", case.out)
    assert bool(actual.isfinite().all())
    check_accuracy(
        case,
        actual,
        reference(case, scale=kwargs.get("softmax_scale")),
    )
    return actual


def check_lse(actual, expected):
    assert actual.dtype == torch.float32 and actual.shape == expected.shape
    assert torch.equal(actual.isneginf(), expected.isneginf())
    finite = expected.isfinite()
    assert bool(actual[finite].isfinite().all())
    if bool(finite.any()):
        err = checkAllclose(
            actual[finite],
            expected[finite],
            rtol=LSE_RTOL,
            atol=LSE_ATOL,
            tol_err_ratio=0,
            msg="paged FP8 LSE",
        )
        assert err == 0


# NHD (rank-4 linear) caches at page 64, each width with both metadata forms.
NHD_PAGE64_CASES = [(d, dv, csr) for d, dv in DIMS for csr in (False, True)]
# Short requests fit in the prologue prefetch (at most 4 tiles). The long ones
# (16, 16 and 10 tiles) wrap the 6- or 8-slot LDS ring, so the main loop's
# prefetch and slot reuse run; 300 queries span two 256-row Q blocks.
NHD_PAGE64_SHAPES = {
    "short": {"qlens": (33, 17, 1), "klens": (129, 65, 200)},
    "long": {"qlens": (300, 1, 64), "klens": (1000, 1024, 577)},
}


def _poison_last_page_tails(case):
    """Fill the unwritten slots of each request's last page with FP8 NaN (NHD only)."""
    assert case.layout == "linear"
    k_bytes, v_bytes = case.k.view(torch.uint8), case.v.view(torch.uint8)
    for b, klen in enumerate(case.klens):
        used = klen % case.page
        if used == 0:
            continue
        last = int(case.table[b, (klen - 1) // case.page])
        k_bytes[last, used:] = 0x7F  # e4m3fn NaN
        v_bytes[last, used:] = 0x7F


@gfx950
@pytest.mark.parametrize("shape", NHD_PAGE64_SHAPES)
@pytest.mark.parametrize("d,dv,csr", NHD_PAGE64_CASES)
def test_nhd_page64_matches_vectorized(d, dv, csr, shape):
    # Same seed and shapes give the same logical K/V, page table and queries in
    # both layouts. Partial and full last pages, two KV heads and a shuffled
    # page table; the NHD tails are NaN-poisoned, the 5D ones are not.
    shape = {**NHD_PAGE64_SHAPES[shape], "heads": (6, 2)}
    vectorized = make_case(64, "vectorized", d, dv, **shape)
    nhd = make_case(64, "linear", d, dv, **shape)
    _poison_last_page_tails(nhd)
    expected = check_case(vectorized, **(csr_metadata(vectorized) if csr else {}))
    actual = check_case(nhd, **(csr_metadata(nhd) if csr else {}))
    assert torch.equal(actual, expected), "NHD output must match 5D bit for bit"


@gfx950
@pytest.mark.parametrize("page,layout,d,dv,csr", LAYOUT_CASES)
def test_lse_ragged_and_output_buffers(page, layout, d, dv, csr):
    # One representative spans two query blocks; all cases cross a KV page.
    qlen = 257 if (page, d, dv) == (64, 192, 128) else 17
    case = make_case(
        page,
        layout,
        d,
        dv,
        qlens=(0, 5, qlen, 33),
        klens=(33, 0, max(129, page + 1), 17),
    )
    case.table[3, 0] = case.table[2, 0]  # Shared prefix page across live requests.
    if (page, d, dv) == (16, 192, 128):
        case.maxq += 256  # Small overestimate must not overwrite output padding.
    output_storage = torch.full(
        (case.q.shape[0] + 2, case.hq, dv), 123, dtype=torch.bfloat16, device="cuda"
    )
    case.out = output_storage[1:-1]
    options = csr_metadata(case, prefix=5) if csr else {}
    scale = 0.137 if csr else None
    expected, expected_lse = reference(case, scale=scale, return_lse=True)
    plain = run_case(case, **options, softmax_scale=scale).clone()
    storage = torch.full((case.hq * case.q.shape[0] + 32,), 123.0, device="cuda")
    buffer = storage[16:-16].view(case.hq, -1)
    actual, lse = run_case(
        case, **options, softmax_scale=scale, return_lse=True, lse=buffer
    )
    assert actual is case.out and lse is buffer
    torch.testing.assert_close(actual, plain, rtol=0, atol=0)
    check_accuracy(case, actual, expected)
    check_lse(lse, expected_lse)
    assert bool((storage[:16] == 123).all() & (storage[-16:] == 123).all())
    assert bool((output_storage[0] == 123).all() & (output_storage[-1] == 123).all())


@gfx950
@pytest.mark.parametrize("qlens,klens", [((0, 0), (1, 2)), ((1, 65), (0, 0))])
def test_lse_empty_launch(qlens, klens):
    case = make_case(64, "vectorized", 128, 128, qlens=qlens, klens=klens)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    output = torch.empty_like(case.out)
    buffer = torch.empty((case.hq, case.q.shape[0]), device="cuda")
    for out_arg, lse_arg in ((None, None), (output, buffer)):
        actual, lse = run_case(
            case, out=out_arg, lse=lse_arg, return_lse=True, stream=stream
        )
        stream.synchronize()
        if out_arg is not None:
            assert actual is output and lse is buffer
        expected, expected_lse = reference(case, return_lse=True)
        torch.testing.assert_close(actual.float(), expected, rtol=0, atol=0)
        check_lse(lse, expected_lse)


@gfx950
def test_lse_buffer_validation():
    case = make_case(64, "vectorized", 128, 128, qlens=(17,), klens=(65,))
    shape = (case.hq, case.q.shape[0])
    for buffer in (
        torch.empty((shape[0], shape[1] - 1), device="cuda"),
        torch.empty(shape, dtype=torch.bfloat16, device="cuda"),
        torch.empty(shape, device="cpu"),
        torch.empty((shape[0], shape[1] * 2), device="cuda")[:, ::2],
    ):
        with pytest.raises(ValueError, match="lse must be contiguous FP32"):
            run_case(case, return_lse=True, lse=buffer)
    with pytest.raises(ValueError, match="lse requires return_lse=True"):
        run_case(case, lse=torch.empty(shape, device="cuda"))
    # Disjoint output/LSE slices may share an allocation, even across dtypes.
    output_bytes = case.out.numel() * case.out.element_size()
    storage = torch.empty(
        output_bytes + case.hq * case.q.shape[0] * 4, dtype=torch.uint8, device="cuda"
    )
    output = storage[:output_bytes].view(torch.bfloat16).view_as(case.out)
    buffer = storage[output_bytes:].view(torch.float32).view(shape)
    actual, lse = run_case(case, out=output, return_lse=True, lse=buffer)
    assert actual is output and lse is buffer
    expected, expected_lse = reference(case, return_lse=True)
    check_accuracy(case, actual, expected)
    check_lse(lse, expected_lse)


@gfx950
@pytest.mark.parametrize(
    "destination,source,empty_kv",
    [("out", "q", False), ("lse", "k", False), ("lse", "out", True)],
)
def test_output_storage_overlap(destination, source, empty_kv, monkeypatch):
    case = make_case(
        1,
        "linear3d",
        128,
        128,
        qlens=(1,),
        klens=(0 if empty_kv else 1,),
        heads=(1, 1),
    )
    original = getattr(case, source)
    source_bytes = original.numel() * original.element_size()
    shape = case.out.shape if destination == "out" else (case.hq, case.q.shape[0])
    dtype = torch.bfloat16 if destination == "out" else torch.float32
    destination_bytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    storage = torch.empty(
        max(source_bytes, destination_bytes + 4), dtype=torch.uint8, device="cuda"
    )
    view = storage[:source_bytes].view(original.dtype).view_as(original)
    view.copy_(original)
    setattr(case, source, view)
    overlapping = storage[4 : 4 + destination_bytes].view(dtype).view(shape)
    original_bytes = storage.clone()

    def unexpected_build(*args, **kwargs):
        pytest.fail("overlapping buffers reached kernel compilation")

    monkeypatch.setattr(paged, "_build", unexpected_build)
    with pytest.raises(ValueError, match="must not overlap"):
        run_case(case, return_lse=True, **{destination: overlapping})
    assert torch.equal(storage, original_bytes)


@gfx950
@pytest.mark.parametrize("d,dv", DIMS)
def test_scalar_and_paired_page64_paths(d, dv):
    case = make_case(64, "vectorized", d, dv, heads=(16, 1))
    even = check_case(case).clone()
    case.maxkv -= 64
    torch.testing.assert_close(check_case(case), even, rtol=0, atol=0)


@gfx950
@pytest.mark.parametrize("csr", [False, True])
def test_paired_page64_ids_are_bounded_by_request(csr):
    """An even launch capacity must not expose an odd/empty request's padding."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.fmha_gfx950.paged_pipeline import (
        DualwaveFp8KernelContext,
        _make_paged_dualwave_swp_fp8_traits,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

    traits = _make_paged_dualwave_swp_fp8_traits(
        1, 1, 128, 128, 6.0, metadata_mode="csr" if csr else "block_table"
    )
    # The request starts at slot 10; unused slots and neighboring rows are poison.
    table = torch.full((30,), -1, dtype=torch.int32, device="cuda")
    output = torch.empty(2, dtype=torch.int64, device="cuda")

    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe(table: fx.Pointer, output: fx.Pointer, klen: fx.Int32, tile: fx.Int32):
        ctx = DualwaveFp8KernelContext(traits)
        ctx.BlockTable = fx.make_view(table, fx.make_layout(30, 1))
        ctx.block_table_stride = 10
        ctx.batch_idx = fx.Index(1)
        ctx.page_base = fx.Int64(10)
        ctx.seqlen_kv_v = fx.Index(klen)
        ctx.request_page_count = (fx.Int64(klen) + 63) // 64
        ctx.init_page_table()
        pages = ctx.load_page_id_pair(fx.Int64(tile) * 64)
        if fx.thread_idx.x == 0:
            fx.generic_store(output, fx.Vector.from_elements(pages, fx.Int64))

    @flyc.jit
    def launch(
        table: fx.Pointer,
        output: fx.Pointer,
        klen: fx.Int32,
        tile: fx.Int32,
        stream: fx.Stream,
    ):
        probe(table, output, klen, tile).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    for klen, tile, expected in (
        (640, 8, [108, 109]),  # Both halves of the last pair are valid.
        (513, 8, [108, 0]),  # Nine pages in a ten-slot row: preserve the last ID.
        (1, 0, [100, 0]),
        (0, 0, [0, 0]),
        (513, 10, [0, 0]),  # A speculative pair beyond this request is all zero.
    ):
        count = (klen + 63) // 64
        table.fill_(-1)
        table[10 : 10 + count] = torch.arange(
            100, 100 + count, dtype=torch.int32, device="cuda"
        )
        output.fill_(-1)
        _run_compiled(
            launch,
            ptr_arg(table, fx.Int32),
            ptr_arg(output, fx.Int64),
            klen,
            tile,
            torch.cuda.current_stream(),
        )
        assert output.tolist() == expected, (csr, klen, tile)


@gfx950
@pytest.mark.parametrize("csr", [False, True])
def test_graph_reads_updated_lengths(csr):
    case = make_case(64, "vectorized", 192, 128)
    metadata = csr_metadata(case, prefix=5) if csr else {}
    metadata.update(
        return_lse=True, lse=torch.empty((case.hq, case.q.shape[0]), device="cuda")
    )
    run_case(case, **metadata, softmax_scale=0.137)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_case(case, **metadata, softmax_scale=0.137)
    for first_length in (65, 0, case.klens[0]):
        lengths = [first_length, case.klens[1]]
        if csr:
            counts = [(n + case.page - 1) // case.page for n in lengths]
            offsets = [5, 5 + counts[0], 5 + sum(counts)]
            metadata["kv_indptr"].copy_(
                torch.tensor(offsets, dtype=torch.int32, device="cuda")
            )
            metadata["kv_last_page_lens"].copy_(
                torch.tensor(
                    [(n - 1) % case.page + 1 if n else 0 for n in lengths],
                    dtype=torch.int32,
                    device="cuda",
                )
            )
            metadata["kv_page_indices"].fill_(-1)
            for batch, count in enumerate(counts):
                metadata["kv_page_indices"][offsets[batch] : offsets[batch + 1]].copy_(
                    case.table[batch, :count]
                )
        else:
            case.lengths.copy_(torch.tensor(lengths, dtype=torch.int32, device="cuda"))
        case.out.fill_(float("nan"))
        metadata["lse"].fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        expected, expected_lse = reference(
            case, scale=0.137, lengths=lengths, return_lse=True
        )
        torch.testing.assert_close(
            case.out.float(), expected, rtol=FP8_RTOL, atol=FP8_ATOL
        )
        check_lse(metadata["lse"], expected_lse)


@gfx950
@pytest.mark.parametrize("csr,explicit_stream", [(False, False), (True, True)])
def test_copies_follow_nondefault_stream(monkeypatch, csr, explicit_stream):
    from aiter.ops.flydsl.kernels.fmha_gfx950 import (
        flash_attn_paged_fp8_gfx950 as kernel,
    )

    case = make_case(64, "vectorized", 192, 128)
    expected, expected_lse = reference(case, return_lse=True)
    metadata = csr_metadata(case, prefix=5) if csr else {}
    for name in ("q", "k", "v"):
        tensor = getattr(case, name)
        setattr(case, name, tensor.repeat_interleave(2, dim=-1)[..., ::2])
    case.cuq = case.cuq.repeat_interleave(2)[::2]
    if csr:
        for name in ("kv_indptr", "kv_page_indices", "kv_last_page_lens"):
            metadata[name] = metadata[name].repeat_interleave(2)[::2]
    else:
        case.lengths = case.lengths.repeat_interleave(2)[::2]
        case.table = case.table.repeat_interleave(2, dim=1)[:, ::2]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    original = kernel._run_compiled
    calls = []

    def record_launch(executable, *args, **kwargs):
        # Verify routing directly, without timing-sensitive GPU sleeps.
        actual_stream = args[-1].value
        assert actual_stream is not None
        assert actual_stream.cuda_stream == stream.cuda_stream
        calls.append(actual_stream.cuda_stream)
        return original(executable, *args, **kwargs)

    monkeypatch.setattr(kernel, "_run_compiled", record_launch)
    options = dict(
        metadata,
        return_lse=True,
        q_descale=case.qs.reshape(()),
        k_descale=case.ks.as_strided((1,), (0,)),
        v_descale=case.vs.reshape(1, 1),
    )
    if explicit_stream:
        actual, lse = run_case(case, **options, stream=stream)
    else:
        with torch.cuda.stream(stream):
            actual, lse = run_case(case, **options)
    stream.synchronize()
    assert len(calls) == 1
    check_accuracy(case, actual, expected)
    check_lse(lse, expected_lse)


@gfx950
def test_direct_prefill_metadata_precedence():
    case = make_case(64, "vectorized", 192, 128)
    metadata = csr_metadata(case, prefix=5)
    metadata["block_table"] = case.table
    metadata["seqlen_k"] = case.lengths
    metadata["kv_page_indices"].fill_(-1)
    actual = run_case(case, **metadata, softmax_scale=0.137)
    torch.cuda.synchronize()
    assert actual is case.out
    check_accuracy(case, actual, reference(case, scale=0.137))


def _native_cache(case, key, value):
    pages = key.shape[0]
    if case.layout == "vectorized":
        key = key.view(pages, case.page, case.hkv, case.d // 16, 16).permute(
            0, 2, 3, 1, 4
        )
        value = value.view(pages, case.page // 16, 16, case.hkv, case.dv).permute(
            0, 3, 1, 4, 2
        )
    elif case.layout == "linear3d":
        key, value = key[:, 0], value[:, 0]
    case.k, case.v = key.contiguous(), value.contiguous()


@gfx950
@pytest.mark.parametrize(
    "page,layout,d,dv,csr",
    [
        (1, "linear3d", 128, 128, False),
        (16, "vectorized", 192, 128, True),
        (64, "vectorized", 192, 192, False),
        (1024, "vectorized", 192, 192, True),
    ],
)
def test_inactive_nan_bytes_and_empty_request(page, layout, d, dv, csr):
    # Cross token groups, 64/128-token tiles and the 1024-token page boundary
    # through the real attention pipeline, with inactive K/V bytes poisoned.
    for length in (1, page + 1, 129):
        case = make_case(page, layout, d, dv, qlens=(17, 17), klens=(length, 0))
        case.q.zero_()
        key = torch.full(
            (case.k.shape[0], page, case.hkv, d),
            float("nan"),
            dtype=torch.float32,
            device="cuda",
        )
        value = torch.full(
            (case.k.shape[0], page, case.hkv, dv),
            float("nan"),
            dtype=torch.float32,
            device="cuda",
        )
        count = (length + page - 1) // page
        logical_key, logical_value = torch.full_like(
            key, float("nan")
        ), torch.full_like(value, float("nan"))
        logical_key.view(-1, case.hkv, d)[:length].zero_()
        logical_value.view(-1, case.hkv, dv)[:length].fill_(1)
        physical = case.table[0, :count].long()
        key[physical], value[physical] = logical_key[:count], logical_value[:count]
        _native_cache(case, key.to(case.q.dtype), value.to(case.q.dtype))
        case.qs.fill_(1)
        case.ks.fill_(1)
        case.vs.fill_(1)
        actual = run_case(case, **(csr_metadata(case, prefix=3) if csr else {}))
        expected = torch.zeros_like(actual)
        expected[max(0, 17 - length) : 17].fill_(1)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@gfx950
@pytest.mark.parametrize(
    "mode,csr",
    [("bounded", False), ("escape", True), ("mixed-waves", False), ("negative", True)],
)
def test_d128_query_bound_preserves_rescaling(mode, csr):
    batch, hkv = {
        "bounded": (2, 1),
        "escape": (3, 2),
        "mixed-waves": (3, 2),
        "negative": (5, 1),
    }[mode]
    case = make_case(
        64,
        "vectorized",
        128,
        128,
        qlens=(65, 33, 17, 9, 7)[:batch],
        klens=(384, 256, 256, 256, 128)[:batch],
        heads=(16, hkv),
        seed=29,
    )
    query = torch.zeros_like(case.q, dtype=torch.float32)
    key = torch.zeros_like(case.k, dtype=torch.float32)
    signs = torch.where(torch.arange(hkv, device="cuda") % 2 == 0, 1.0, -1.0)
    offset = 0
    for b, (qlen, klen) in enumerate(zip(case.qlens, case.klens)):
        rows = torch.arange(qlen, device="cuda")
        coefficients = torch.ones(qlen, device="cuda")
        if mode == "mixed-waves":
            coefficients = torch.where((rows // 32) % 2 == 0, 1.0, 4.0)
        query[offset : offset + qlen, :, 0] = coefficients[:, None]
        offset += qlen
        count = klen // 64
        levels = torch.where(
            (torch.arange(count, device="cuda") // 2) % 2 == 1, 1.0, -1.0
        )
        levels[:2] = 0
        if mode == "negative":
            levels.fill_(-1)
        key[case.table[b, :count].long(), :, 0, :, 0] = (
            levels[:, None, None] * signs[None, :, None] * 448
        )
    case.q, case.k = query.to(case.q.dtype), key.to(case.k.dtype)
    case.qs.fill_(1)
    # Use a non-default runtime scale: the query-bound proof must use the
    # same logit scale as the softmax, not an implicit rsqrt(D).
    scale = 0.137
    peak = {"bounded": 3.0, "escape": 16.0, "mixed-waves": 3.0, "negative": 2.5}[mode]
    case.ks.fill_(peak / (448 * scale * math.log2(math.e)))
    expected, expected_lse = reference(case, scale=scale, return_lse=True)
    options = csr_metadata(case, prefix=5) if csr else {}
    for lazy in (True, False):
        actual, lse = run_case(
            case,
            **options,
            softmax_scale=scale,
            dualwave_swp_lazy_rescale=lazy,
            return_lse=True,
        )
        assert bool(actual.isfinite().all())
        torch.testing.assert_close(
            actual.float(), expected, rtol=FP8_RTOL, atol=FP8_ATOL
        )

        check_lse(lse, expected_lse)


@gfx950
def test_explicit_compile_then_launch(monkeypatch):
    case = make_case(64, "vectorized", 192, 128)
    original = paged._build
    original.cache_clear()
    compiled = []

    def build(**kwargs):
        launcher = original(**kwargs)

        def run(*args, **options):
            before = case.out.view(torch.uint8).clone()
            before_lse = options["lse"].clone()
            compiled.append(launcher.compile(*args, **options))
            torch.cuda.synchronize()
            torch.testing.assert_close(
                case.out.view(torch.uint8), before, rtol=0, atol=0
            )
            torch.testing.assert_close(options["lse"], before_lse, rtol=0, atol=0)
            return launcher(*args, **options)

        return run

    monkeypatch.setattr(paged, "_build", build)
    expected, expected_lse = reference(case, return_lse=True)
    for _ in range(2):  # Before and after a real launch.
        case.out.fill_(123)
        buffer = torch.full((case.hq, case.q.shape[0]), 123.0, device="cuda")
        actual, lse = run_case(
            case, **csr_metadata(case, prefix=1), return_lse=True, lse=buffer
        )
        check_accuracy(case, actual, expected)
        check_lse(lse, expected_lse)
    assert len(compiled) == 2


@gfx950
def test_causal_tile_bounds_int32_limit():
    """Run the production 256x64 bound calculation at its signed-int32 edges."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.fmha_gfx950.paged_pipeline import (
        DualwaveFp8KernelContext,
        _make_paged_dualwave_swp_fp8_traits,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

    # Head widths do not participate in this calculation; native tests cover them.
    traits = _make_paged_dualwave_swp_fp8_traits(1, 1, 128, 128, 6.0)
    limit = 2**31 - 1
    tiles = (limit + 1) // traits.BLOCK_N
    cases = [
        # name, Q length, KV length, Q-block start, expected exclusive tile end
        ("last safe padded bound", 1, limit - 255, 0, tiles - 4),
        ("first overflowing bound", 1, limit - 254, 0, tiles - 2),
        ("maximum KV length", 1, limit, 0, tiles),
        ("aligned Q block", 256, limit, 0, tiles),
        ("partial second Q block", 257, limit, 256, tiles),
        ("fully masked Q block", 512, 1, 0, 0),
        ("inactive Q block", 257, 128, 512, 0),
    ]
    output = torch.empty(1, dtype=torch.int64, device="cuda")

    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe(output: fx.Pointer, qlen: fx.Int32, klen: fx.Int32, start: fx.Int32):
        if fx.thread_idx.x == 0:
            ctx = DualwaveFp8KernelContext(traits)
            ctx.seqlen_q_v = fx.Index(qlen)
            ctx.seqlen_kv_v = fx.Index(klen)
            ctx.delta_i32 = klen - qlen
            ctx.q_start = fx.Index(start)
            ctx.init_tile_bounds()
            fx.generic_store(output, fx.Int64(ctx.split_t_end))

    @flyc.jit
    def launch(
        output: fx.Pointer,
        qlen: fx.Int32,
        klen: fx.Int32,
        start: fx.Int32,
        stream: fx.Stream,
    ):
        probe(output, qlen, klen, start).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    for name, qlen, klen, start, expected in cases:
        output.fill_(-1)
        _run_compiled(
            launch,
            ptr_arg(output, fx.Int64),
            qlen,
            klen,
            start,
            torch.cuda.current_stream(),
        )
        assert output.item() == expected, name


@gfx950
def test_causal_pair_mask_int32_limit():
    """Exercise a real wave's 32 query rows at the final KV pair boundary."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.fmha_gfx950.paged_op_softmax import (
        DualwaveFp8SoftmaxHelper,
    )
    from aiter.ops.flydsl.kernels.fmha_gfx950.paged_pipeline import (
        DualwaveFp8KernelContext,
        _make_paged_dualwave_swp_fp8_traits,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg

    traits = _make_paged_dualwave_swp_fp8_traits(1, 1, 128, 128, 6.0)
    output = torch.empty(64, device="cuda")

    @flyc.kernel(known_block_size=[64, 1, 1])
    def probe(output: fx.Pointer, klen: fx.Int32):
        lane = fx.thread_idx.x
        ctx = DualwaveFp8KernelContext(traits)
        ctx.delta_i32 = klen - 32
        ctx.q_start_pos_i32 = fx.Int32(0)
        ctx.q_row_i32 = lane % 32
        ctx.lane_div_32 = fx.Index(lane // 32)
        ctx.c_neg_inf = fx.Float32(float("-inf"))
        helper = DualwaveFp8SoftmaxHelper(ctx)
        scores = fx.Vector.filled(16, 0, fx.Float32).ir_value()
        tile_a = fx.Index(((fx.Int64(klen) + 127) // 128 - 1) * 2)
        _, second = helper.causal_mask_pair_if_needed(
            (scores, scores), (scores, scores), tile_a
        )
        fx.generic_store(fx.add_offset(output, lane), fx.Vector(second[1])[15])

    @flyc.jit
    def launch(output: fx.Pointer, klen: fx.Int32, stream: fx.Stream):
        probe(output, klen).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    lanes = torch.arange(64, device="cuda")
    for length in (128, 2**31 - 128, 2**31 - 16, 2**31 - 1):
        output.fill_(float("nan"))
        _run_compiled(
            launch, ptr_arg(output, fx.Float32), length, torch.cuda.current_stream()
        )
        tile_a = ((length + 127) // 128 - 1) * 2
        # Element 15 in the upper score fragment: 32 + (15//4)*8 + 15%4 = 59.
        key_position = (tile_a + 1) * 64 + (lanes // 32) * 4 + 59
        query_position = length - 32 + lanes % 32
        expected = torch.where(key_position <= query_position, 0.0, float("-inf"))
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
