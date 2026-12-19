# tests are adapted from https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py
import pytest
import torch

import aiter.ops.triton.attention.fp8_mqa_logits as mqa_module
from aiter.ops.triton.attention.fp8_mqa_logits import fp8_mqa_logits
from aiter.ops.triton.utils.types import get_fp8_dtypes

e5m2_type, e4m3_type = get_fp8_dtypes()
fp8_info = torch.finfo(e4m3_type)
fp8_max = fp8_info.max


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


def check_logits(logits, ref_logits, where="", check_mask=True, tol=1e-3):
    ref_neginf_mask = ref_logits == float("-inf")
    if check_mask:
        assert torch.equal(logits == float("-inf"), ref_neginf_mask), f"mask {where}"
    if ref_neginf_mask.all():
        return  # nothing left to compare
    diff = calc_diff(
        logits.masked_fill(ref_neginf_mask, 0),
        ref_logits.masked_fill(ref_neginf_mask, 0),
    )
    assert diff < tol, f"{where}{diff=}"


def ceil_to_ue8m0(x: torch.Tensor):
    assert x.view(-1).amax().item() > 0
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def per_custom_dims_cast_to_fp8(
    x: torch.Tensor, dims: tuple, use_ue8m0: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    excluded_dims = tuple([i for i in range(x.dim()) if i not in set(dims)])
    x_amax = x.abs().float().amax(dim=excluded_dims, keepdim=True).clamp(1e-4)
    sf = x_amax / fp8_max
    sf = ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x * (1.0 / sf)).to(e4m3_type)
    return x_scaled, sf.squeeze()


def ref_fp8_mqa_logits(
    q: torch.Tensor,
    kv: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    cost_only: bool = False,
):
    seq_len_kv = kv.shape[0]

    if cost_only:
        start = cu_seqlen_ks.clamp(min=0, max=seq_len_kv)
        end = cu_seqlen_ke.clamp(min=0, max=seq_len_kv)
        count_ones_per_row = (end - start).clamp(min=0)
        return count_ones_per_row.sum()

    k = kv
    q = q.float()
    k = k.float()

    mask_lo = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi

    score = torch.einsum("mhd,nd->hmn", q, k)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    logits = logits.masked_fill(~mask, float("-inf"))

    cost = mask.sum()
    return logits, cost


def generate_cp_test_data(seq_len, seq_len_kv):
    assert seq_len_kv % seq_len == 0 and seq_len % 2 == 0
    chunk_size = seq_len // 2
    cp_size = seq_len_kv // seq_len
    # Select an arbitrary CP rank
    cp_id = cp_size // 3
    ks = torch.zeros(seq_len, dtype=torch.int, device="cuda")
    ke = torch.zeros(seq_len, dtype=torch.int, device="cuda")
    for i in range(chunk_size):
        ke[i] = cp_id * chunk_size + i
        ke[i + chunk_size] = (cp_size * 2 - 1 - cp_id) * chunk_size + i
    return ks, ke


@pytest.mark.parametrize(
    "s_q, s_k",
    [
        (1, 1),
        (1, 16),
        (1, 113),
        (17, 76),
        (61, 113),
        (61, 1024),
        (128, 1024),
        (1024, 1024),
        (1024, 1560),
    ],
)
@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("disable_cp", [True, False])
@pytest.mark.parametrize("clean_logits", [True, False])
@torch.inference_mode()
def test_fp8_mqa_logits(
    s_q: int,
    s_k: int,
    num_heads: int,
    head_dim: int,
    disable_cp: bool,
    clean_logits: bool,
) -> None:
    torch.manual_seed(0)
    q = torch.randn(s_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(s_k, head_dim, device="cuda", dtype=torch.bfloat16)
    kv_fp8, scales = per_custom_dims_cast_to_fp8(kv, (0,), False)
    kv = kv_fp8.to(torch.float32) * scales.reshape(-1, 1)
    weights = torch.randn(s_q, num_heads, device="cuda", dtype=torch.float32)
    # to respect the assert in generate_cp_test_data
    if disable_cp or s_k % s_q != 0 or s_q % 2 != 0:
        ks = torch.zeros(s_q, dtype=torch.int, device="cuda")
        ke = torch.arange(s_q, dtype=torch.int, device="cuda") + (s_k - s_q)
    else:
        ks, ke = generate_cp_test_data(s_q, s_k)

    q_fp8 = q.to(e4m3_type)
    q = q_fp8.to(torch.float32)

    ref_logits, _ref_cost = ref_fp8_mqa_logits(
        q=q, kv=kv, weights=weights, cu_seqlen_ks=ks, cu_seqlen_ke=ke
    )

    logits = fp8_mqa_logits(q_fp8, kv_fp8, scales, weights, ks, ke, clean_logits)
    assert logits.size() == (s_q, s_k)
    check_logits(logits, ref_logits, check_mask=clean_logits, tol=1e-4)


@pytest.mark.parametrize("s_q, s_k", [(8192, 65664), (8192, 98304)])
@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("clean_logits", [True, False])
@torch.inference_mode()
def test_fp8_mqa_logits_logits_past_2gib(
    s_q: int, s_k: int, num_heads: int, head_dim: int, clean_logits: bool
) -> None:
    """Prefill shapes whose fp32 logits tensor exceeds 2 GiB.

    Tests for potential buffer store/load issues and split-k.
    """
    # logit bytes with alignment
    logits_bytes = s_q * ((s_k + 255) // 256 * 256) * 4
    # the previous parametrization's logits are still held by the caching
    # allocator, and they are the same size as this one's
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < logits_bytes * 2:
        pytest.skip(f"needs {logits_bytes * 2 / 2**30:.1f} GiB free")

    torch.manual_seed(0)
    q = torch.randn(s_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(s_k, head_dim, device="cuda", dtype=torch.bfloat16)
    kv_fp8, scales = per_custom_dims_cast_to_fp8(kv, (0,), False)
    kv = (kv_fp8.to(torch.float32) * scales.reshape(-1, 1)).to(torch.bfloat16)
    weights = torch.randn(s_q, num_heads, device="cuda", dtype=torch.float32)
    ks = torch.zeros(s_q, dtype=torch.int, device="cuda")
    ke = torch.arange(s_q, dtype=torch.int, device="cuda") + (s_k - s_q)

    q_fp8 = q.to(e4m3_type)
    kv_fp8, scales = per_custom_dims_cast_to_fp8(kv, (0,), False)

    logits = fp8_mqa_logits(
        q_fp8, kv_fp8, scales, weights, ks, ke, clean_logits=clean_logits
    )
    assert logits.shape == (s_q, s_k)

    # Slicing to reduce memory usage when testing
    ROWS_PER_CHECK = 32
    for a in range(0, s_q, ROWS_PER_CHECK):
        b = min(a + ROWS_PER_CHECK, s_q)
        ref_logits, _ = ref_fp8_mqa_logits(
            q=q[a:b],
            kv=kv,
            weights=weights[a:b],
            cu_seqlen_ks=ks[a:b],
            cu_seqlen_ke=ke[a:b],
        )
        check_logits(
            logits[a:b], ref_logits, where=f"rows {a}:{b}: ", check_mask=clean_logits
        )


@pytest.mark.parametrize("cu_start", [1, 128, 2529])
@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("head_dim", [64])
@torch.inference_mode()
def test_fp8_mqa_logits_nonzero_cu_start(
    cu_start: int, num_heads: int, head_dim: int
) -> None:
    """Regression: rows whose kv window does not start at column 0 -- under
    vLLM, every row of the 2nd+ prefill request packed into one indexer
    chunk. The epilogue store masks scaled start_ind by BLOCK_KV."""
    torch.manual_seed(0)
    block_kv = 128  # BLOCK_KV on gfx1250
    seg_lens = [
        n * block_kv + tail
        for n in range(6)
        for tail in (0, 37)
        if n * block_kv + tail > 0
    ]
    s_q = len(seg_lens)
    s_k = cu_start + max(seg_lens)

    q = torch.randn(s_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(s_k, head_dim, device="cuda", dtype=torch.bfloat16)
    kv_fp8, scales = per_custom_dims_cast_to_fp8(kv, (0,), False)
    kv = kv_fp8.to(torch.float32) * scales.reshape(-1, 1)
    weights = torch.randn(s_q, num_heads, device="cuda", dtype=torch.float32)

    ks = torch.full((s_q,), cu_start, dtype=torch.int, device="cuda")
    ke = ks + torch.tensor(seg_lens, dtype=torch.int, device="cuda")

    q_fp8 = q.to(e4m3_type)
    q = q_fp8.to(torch.float32)

    # kv_fp8/scales are the kernel's KV; kv is what they dequantize to, so the
    # reference works from the same values. Re-quantizing kv here would rebind
    # kv_fp8/scales and hand the kernel a slightly different KV.
    ref_logits, _ref_cost = ref_fp8_mqa_logits(
        q=q, kv=kv, weights=weights, cu_seqlen_ks=ks, cu_seqlen_ke=ke
    )
    logits = fp8_mqa_logits(q_fp8, kv_fp8, scales, weights, ks, ke, True)

    ref_neginf_mask = ref_logits == float("-inf")
    neginf_mask = logits == float("-inf")
    assert torch.equal(neginf_mask, ref_neginf_mask)
    ref_logits = ref_logits.masked_fill(ref_neginf_mask, 0)
    logits = logits.masked_fill(neginf_mask, 0)
    diff = calc_diff(logits, ref_logits)
    assert diff < 1e-4, f"{diff=}"


# The tests below cover the gfx950 eight-row path. It needs a Triton build with
# the folded head reduction.
requires_rows8 = pytest.mark.skipif(
    not (
        mqa_module.arch == "gfx950"
        and e4m3_type == torch.float8_e4m3fn
        and mqa_module.ASYNC_COPY_SUPPORTS_DISTRIBUTED
        and mqa_module.FOLDED_REDUCTED_SUPPORT
    ),
    reason="Requires the gfx950 eight-row path",
)


@pytest.fixture
def mqa_launches(monkeypatch):
    """Record the Gluon kernel of each wrapper launch: "existing" or "rows8"."""
    launches = []

    class _Recorder:
        def __init__(self, name, kernel):
            self.name, self.kernel = name, kernel

        def __getitem__(self, grid):
            launches.append(self.name)
            return self.kernel[grid]

    for name, attr in (
        ("existing", "_gluon_fp8_mqa_logits_kernel"),
        ("rows8", "_gluon_fp8_mqa_logits_rows8_kernel"),
    ):
        kernel = getattr(mqa_module, attr)
        if kernel is not None:
            monkeypatch.setattr(mqa_module, attr, _Recorder(name, kernel))
    return launches


@requires_rows8
@pytest.mark.parametrize(
    "s_q,s_k,expected",
    [
        (0, 4097, False),
        (2040, 4096, False),
        (2048, 4096, True),
        (4096, 4095, False),
        (64, 193536, False),
        (64, 193537, True),
    ],
)
def test_fp8_mqa_logits_rows8_gate(s_q, s_k, expected):
    """The eight-row path needs min_programs programs and min_seq_len_kv keys."""
    assert (mqa_module._gfx950_rows8_launch(s_q, s_k) is not None) == expected


def _rows8_test_inputs(s_q, s_k, variant):
    """FP8 inputs with 32 heads of 128 and ragged windows.

    ``requests``: three requests, each with causal windows in its own keys and
    its first row inside an eight-row block. ``out-of-range``: windows also
    start before key 0 and end after the last key. ``narrow``: all windows are
    keys 17 to 145. ``strided-kv``: the KV tensor is not contiguous.
    """
    q = torch.randn(s_q, 32, 128, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(s_k, 128, device="cuda", dtype=torch.bfloat16)
    kv_fp8, scales = per_custom_dims_cast_to_fp8(kv, (0,), False)
    if variant == "strided-kv":
        storage = torch.empty(2 * s_k, 128, device="cuda", dtype=kv_fp8.dtype)
        kv_fp8 = storage[::2].copy_(kv_fp8)
    weights = torch.randn(s_q, 32, device="cuda", dtype=torch.float32)
    row = torch.arange(s_q, dtype=torch.int32, device="cuda")
    if variant == "requests":
        # Request r starts at row r * (s_q // 3) + r.
        first_row = torch.arange(3, dtype=torch.int32, device="cuda")
        first_row = first_row * (s_q // 3) + first_row
        owner = torch.searchsorted(first_row, row, right=True).to(torch.int32) - 1
        keys = s_k // 3
        starts = owner * keys
        ends = (starts + 1 + (row - first_row[owner]) * 3).clamp_max(starts + keys)
    elif variant == "narrow":
        starts, ends = torch.full_like(row, 17), torch.full_like(row, 146)
    else:
        phase = (row + row // 8) % 8
        starts = (row * 131) % (s_k - 1)
        starts = torch.where(phase == 5, s_k - 1, starts)
        starts = torch.where(phase == 7, 0, starts)
        lengths = torch.tensor(
            [0, 1, 63, 64, 65, 1, 127, s_k], dtype=torch.int32, device="cuda"
        )[phase]
        lengths = torch.where(phase == 6, 127 + (row // 8) % 3, lengths)
        ends = (starts + lengths).clamp_max(s_k)
        if variant == "out-of-range":
            # Four phases start 200 keys early and four end 200 keys late. Two
            # rows in each 64 have a window that is fully outside the keys.
            starts = torch.where(phase < 4, starts - 200, starts)
            ends = torch.where(phase >= 4, ends + 200, ends)
            starts = torch.where(row % 64 == 3, s_k + 5, starts)
            ends = torch.where(row % 64 == 3, s_k + 50, ends)
            starts = torch.where(row % 64 == 11, -50, starts)
            ends = torch.where(row % 64 == 11, -5, ends)
    return q.to(e4m3_type), kv_fp8, scales, weights, starts, ends


@requires_rows8
@pytest.mark.parametrize(
    "s_q,s_k,variant,route",
    [
        pytest.param(4096, 4097, "", "rows8", id="ragged"),
        pytest.param(4096, 4097, "out-of-range", "rows8", id="out-of-range"),
        pytest.param(4096, 4097, "narrow", "rows8", id="narrow"),
        pytest.param(4104, 8192, "requests", "rows8", id="requests"),
        pytest.param(2048, 32768, "", "rows8", id="kv-splits"),
        pytest.param(4098, 4097, "", "existing", id="row-tail"),
        pytest.param(4096, 4097, "strided-kv", "existing", id="strided-kv"),
    ],
)
@torch.inference_mode()
def test_fp8_mqa_logits_rows8(s_q, s_k, variant, route, mqa_launches):
    """The expected kernel runs, and its scores equal the scores of the
    existing kernel bit for bit.

    The output is a view into a wider NaN buffer. A key that the kernel does
    not write fails the comparison, and a write past a row shows in the spare
    columns.
    """
    torch.manual_seed(0)
    inputs = _rows8_test_inputs(s_q, s_k, variant)
    cols = torch.arange(s_k, device="cuda")
    inside = (cols >= inputs[4][:, None]) & (cols < inputs[5][:, None])
    storage = torch.full(
        (s_q, s_k + 64), float("nan"), device="cuda", dtype=torch.float32
    )
    dense = fp8_mqa_logits(*inputs, clean_logits=False, out=storage[:, :s_k])
    clean = fp8_mqa_logits(*inputs, clean_logits=True)
    assert mqa_launches == [route, "existing"]
    assert torch.equal(dense[inside], clean[inside])
    assert torch.isnan(storage[:, s_k:]).all()


@pytest.mark.parametrize(
    "s_q, s_k", [(1, 113), (61, 1024), (1024, 1560), (1019, 40000)]
)
@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("clean_logits", [True, False])
@pytest.mark.parametrize("layout", ["aligned", "tight", "offset"])
@torch.inference_mode()
def test_fp8_mqa_logits_into_caller_buffer(
    s_q: int, s_k: int, num_heads: int, clean_logits: bool, layout: str
) -> None:
    """`out=` gets the allocating path's scores in each row's range and writes
    nothing past seq_len_kv columns or outside the view."""
    torch.manual_seed(0)
    head_dim = 128
    q = torch.randn(s_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(s_k, head_dim, device="cuda", dtype=torch.bfloat16)
    kv_fp8, scales = per_custom_dims_cast_to_fp8(kv, (0,), False)
    weights = torch.randn(s_q, num_heads, device="cuda", dtype=torch.float32)
    ks = torch.randint(0, s_k // 2 + 1, (s_q,), dtype=torch.int, device="cuda")
    span = torch.randint(1, s_k + 1, (s_q,), dtype=torch.int, device="cuda")
    ke = torch.minimum(ks + span, torch.full_like(ks, s_k))
    q_fp8 = q.to(e4m3_type)
    expected = fp8_mqa_logits(q_fp8, kv_fp8, scales, weights, ks, ke, True)

    aligned = (s_k + 255) // 256 * 256
    pitch, offset = {
        "aligned": (aligned, 0),
        "tight": (s_k, 0),
        "offset": (aligned + 17, 37),
    }[layout]
    guard = 4096
    plane = torch.full(
        (offset + s_q * pitch + guard,),
        float("nan"),
        device="cuda",
        dtype=torch.float32,
    )
    rows = plane[offset : offset + s_q * pitch].view(s_q, pitch)
    view = rows[:, :s_k]
    logits = fp8_mqa_logits(
        q_fp8, kv_fp8, scales, weights, ks, ke, clean_logits, out=view
    )
    assert logits.data_ptr() == view.data_ptr()
    cols = torch.arange(s_k, device="cuda")
    inside = (cols[None, :] >= ks[:, None]) & (cols[None, :] < ke[:, None])
    assert torch.equal(logits[inside], expected[inside])
    if clean_logits:
        assert torch.isneginf(logits[~inside]).all()
    assert torch.isnan(plane[:offset]).all()
    assert torch.isnan(plane[offset + s_q * pitch :]).all()
    assert torch.isnan(rows[:, s_k:]).all()


@pytest.mark.parametrize(
    "rows,keys", [(9, 1025), (4097, 1025), (9, 65539), (1019, 40000)]
)
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_fp8_mqa_logits_packed(rows, keys, heads, clean_logits, offset_dtype):
    """Packed rows match the plane and leave gaps and guards untouched."""
    torch.manual_seed(7517)
    q = torch.randn(rows, heads, 128, device="cuda", dtype=torch.float32).to(e4m3_type)
    kv = torch.randn(keys, 128, device="cuda", dtype=torch.float32).to(e4m3_type)
    scales = torch.rand(keys, device="cuda", dtype=torch.float32) + 0.5
    weights = torch.randn(rows, heads, device="cuda", dtype=torch.float32)
    pattern = [0, 1, 63, 64, 65, 127, 128, 129, keys - 17]
    lengths = [pattern[i % len(pattern)] for i in range(rows)]
    visible = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    starts = (
        torch.arange(rows, device="cuda", dtype=torch.int32)
        * 193
        % (keys - visible + 1)
    )
    ends = starts + visible
    # Reverse the storage order to cover negative distances between row bases.
    locations, capacity = [0] * rows, 0
    for row in reversed(range(rows)):
        locations[row] = capacity
        capacity += lengths[row] + 7
    offsets = torch.tensor(locations, device="cuda", dtype=offset_dtype)
    storage = torch.full(
        (capacity + 34,), float("nan"), device="cuda", dtype=torch.float32
    )
    packed = storage[17:-17]
    dense = fp8_mqa_logits(q, kv, scales, weights, starts, ends, clean_logits=False)
    actual = fp8_mqa_logits(
        q,
        kv,
        scales,
        weights,
        starts,
        ends,
        clean_logits=clean_logits,
        out=packed,
        out_offsets=offsets,
    )
    assert actual is packed
    row_ids = torch.repeat_interleave(torch.arange(rows, device="cuda"), visible)
    first = visible.to(torch.int64).cumsum(0) - visible
    columns = torch.arange(sum(lengths), device="cuda") - first[row_ids]
    destinations = offsets[row_ids] + columns
    torch.testing.assert_close(
        packed[destinations], dense[row_ids, starts[row_ids] + columns], rtol=0, atol=0
    )
    untouched = torch.ones(capacity, device="cuda", dtype=torch.bool)
    untouched[destinations] = False
    assert torch.isnan(packed[untouched]).all()
    assert torch.isnan(storage[:17]).all() and torch.isnan(storage[-17:]).all()


@pytest.mark.parametrize("rows", [0, 5])
@torch.inference_mode()
def test_fp8_mqa_logits_packed_empty_rows(rows):
    q = torch.zeros(rows, 32, 128, device="cuda", dtype=e4m3_type)
    kv = torch.zeros(73, 128, device="cuda", dtype=e4m3_type)
    scales = torch.ones(73, device="cuda", dtype=torch.float32)
    weights = torch.ones(rows, 32, device="cuda", dtype=torch.float32)
    bounds = torch.zeros(rows, device="cuda", dtype=torch.int32)
    packed = torch.full((19,), float("nan"), device="cuda", dtype=torch.float32)
    assert (
        fp8_mqa_logits(
            q, kv, scales, weights, bounds, bounds, out=packed, out_offsets=bounds
        )
        is packed
    )
    assert torch.isnan(packed).all()
