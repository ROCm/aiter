import pytest
import torch

from aiter.ops.triton.fusions.fused_bmm_rope_kv_cache import (
    fused_fp4_bmm_rope_cat_and_cache_mla,
    fused_fp8_bmm_rope_cat_and_cache_mla,
)
from aiter.ops.triton.fusions.fused_kv_cache import (
    fused_qk_rope_cat_and_cache_mla,
)
from aiter.ops.triton.gemm.batched.batched_gemm_a16wfp4 import (
    batched_gemm_a16wfp4,
)
from aiter.ops.triton.utils._triton import arch_info
from op_tests.test_rope import RotateStyle, ref_rope_sbhd_fwd
from op_tests.triton_tests.gemm.batched.test_batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (
    generate_batched_gemm_a16w8_inputs,
)
from op_tests.triton_tests.gemm.batched.test_batched_gemm_a16wfp4 import (
    generate_batched_gemm_a16wfp4_inputs,
)
from op_tests.triton_tests.gemm.batched.test_batched_gemm_a16wfp4 import (
    run_torch as run_torch_batched_a16wfp4,
)
from op_tests.triton_tests.quant.test_fused_fp8_quant import per_token_fp8_group_quant
from op_tests.triton_tests.rope.test_rope import generate_rope_inputs


@pytest.mark.parametrize("T", [1, 2, 32, 2048])
@pytest.mark.parametrize("QH_per_KH", [16])
@pytest.mark.parametrize("KH", [1, 8])
@pytest.mark.parametrize("D", [128])  # For now, D is power of 2. D >= 16
@pytest.mark.parametrize("D_q_nope", [128])
@pytest.mark.parametrize("D_lora", [512])
@pytest.mark.parametrize("num_kv_cahce_tokens", [16384])
@pytest.mark.parametrize("rotate_style", [RotateStyle.GPTJ, RotateStyle.NEOX])
@pytest.mark.parametrize("reuse_freqs_front_part", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.uint8])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fused_fp4_bmm_rope_cat_and_cache_mla(
    T: int,
    QH_per_KH: int,
    KH: int,
    D: int,
    D_q_nope: int,
    D_lora: int,
    num_kv_cahce_tokens: int,
    rotate_style: int,
    reuse_freqs_front_part: bool,
    cache_dtype: bool,
    dtype: torch.dtype,
):
    if not arch_info.is_fp4_avail():
        pytest.skip("MXFP4 is not available on this device")

    torch.manual_seed(0)
    _, w_k, _, w_k_scale, _ = generate_batched_gemm_a16wfp4_inputs(
        QH_per_KH * KH, T, D_lora, D_q_nope, dtype, layout="TN", output=False
    )

    _, _, _, _, _, positions, _, cos, sin = generate_rope_inputs(
        1,
        T,
        KH,
        QH_per_KH,
        D,
        cached=True,
        reuse_freqs_front_part=reuse_freqs_front_part,
        nope=False,
        pos=True,
        offs=False,
        two_inputs=True,
        layout="thd",
        dtype=dtype,
    )
    q = torch.randn((T, QH_per_KH * KH, D_q_nope + D), dtype=dtype, device="cuda")
    q_nope, q_pe = q.split((D_q_nope, D), dim=-1)
    k_lora = torch.randn((T, KH, D_lora), dtype=dtype, device=q.device) / (
        20 if cache_dtype == torch.uint8 else 1
    )
    k_pe = torch.randn((T, KH, D), dtype=dtype, device=q.device) / (
        20 if cache_dtype == torch.uint8 else 1
    )

    if cache_dtype == torch.uint8:
        if arch_info.get_arch() in ["gfx950"]:
            cache_dtype_actual = torch.float8_e4m3fn
        else:
            cache_dtype_actual = torch.float8_e4m3fnuz

    kv_cache = torch.zeros(
        (num_kv_cahce_tokens, KH, D_lora + D), dtype=cache_dtype, device="cuda"
    )

    if cache_dtype == torch.uint8:
        k_scale = torch.randn(
            [
                1,
            ],
            dtype=torch.float32,
            device="cuda",
        )[0]
    else:
        k_scale = torch.ones(
            [
                1,
            ],
            dtype=torch.float32,
            device="cuda",
        )[0]
    slot_mapping = torch.randperm(T, device="cuda")
    kv_cache_og_dtype = kv_cache.dtype

    ref_q_nope_out = batched_gemm_a16wfp4(
        q_nope.transpose(0, 1),
        w_k,
        w_k_scale,
        dtype,
        transpose_bm=True,
        prequant=True,
        y_scale=None,
    )

    ref_kv_cache = kv_cache.clone()
    if cache_dtype == torch.uint8:
        ref_kv_cache = ref_kv_cache.view(cache_dtype_actual)
    ref_q, ref_decode_q_pe, ref_k_pe, ref_zeros = fused_qk_rope_cat_and_cache_mla(
        ref_q_nope_out,
        q_pe,
        k_lora,
        k_pe,
        ref_kv_cache,
        slot_mapping,
        positions,
        cos,
        sin,
        k_scale=k_scale,
        is_neox=(rotate_style == RotateStyle.NEOX),
        num_decode_toks_for_zeros=T,
        apply_scale=(k_pe.dtype != kv_cache.dtype),
        decode_q_pe_out=None,
        k_pe_out=None,
    )
    ref_kv_cache = ref_kv_cache.view(kv_cache_og_dtype)

    triton_kv_cache = kv_cache.clone()
    if cache_dtype == torch.uint8:
        triton_kv_cache = triton_kv_cache.view(cache_dtype_actual)
    triton_q, triton_decode_q_pe, triton_k_pe, triton_zeros = (
        fused_fp4_bmm_rope_cat_and_cache_mla(
            q_nope.transpose(0, 1),
            w_k,
            w_k_scale,
            q_pe,
            k_lora,
            k_pe,
            triton_kv_cache,
            slot_mapping,
            positions,
            cos,
            sin,
            y=None,
            transpose_bm=True,
            prequant=True,
            y_scale=None,
            k_scale=k_scale,
            is_neox=(rotate_style == RotateStyle.NEOX),
            q_out_dtype=None,
            num_decode_toks_for_zeros=T,
        )
    )
    triton_kv_cache = triton_kv_cache.view(kv_cache_og_dtype)

    torch.testing.assert_close(ref_q, triton_q, atol=1e-1, rtol=1e-1)
    torch.testing.assert_close(
        ref_decode_q_pe, triton_decode_q_pe, atol=1e-1, rtol=1e-1
    )
    torch.testing.assert_close(ref_k_pe, triton_k_pe, atol=1e-1, rtol=1e-1)
    torch.testing.assert_close(ref_zeros, triton_zeros, atol=0.1, rtol=0.1)

    if cache_dtype == torch.uint8:
        ref_kv_cache = ref_kv_cache.view(cache_dtype_actual).to(dtype)
        triton_kv_cache = triton_kv_cache.view(cache_dtype_actual).to(dtype)

    torch.testing.assert_close(
        ref_kv_cache[slot_mapping, :, :],
        triton_kv_cache[slot_mapping, :, :],
        atol=1e-1,
        rtol=1e-1,
    )

    torch.testing.assert_close(ref_kv_cache, triton_kv_cache, atol=1e-1, rtol=1e-1)


def ref_fp8_bmm(x, w, w_scale, group_size, dtype):
    """Torch BMM on the kernels' per-token-group FP8 quant of x: [QH, T, K] -> [T, QH, N]."""
    QH, T, K = x.shape
    xq, xs = per_token_fp8_group_quant(x.reshape(-1, K), w.dtype, group_size)
    x = (xq.float() * xs.repeat_interleave(group_size, dim=-1)[:, :K]).view(QH, T, K)
    y = torch.bmm(x, w.float().transpose(1, 2)) * w_scale
    return y.transpose(0, 1).to(dtype)


@pytest.mark.parametrize("T", [1, 2, 32, 2048])
@pytest.mark.parametrize("QH_per_KH", [16])
@pytest.mark.parametrize("KH", [1, 8])
@pytest.mark.parametrize("D", [128])
@pytest.mark.parametrize(
    "D_q_nope, D_lora", [(128, 512), (512, 192)], ids=["N128-K512", "N512-K192"]
)
@pytest.mark.parametrize("num_kv_cahce_tokens", [16384])
@pytest.mark.parametrize("rotate_style", [RotateStyle.GPTJ, RotateStyle.NEOX])
@pytest.mark.parametrize("reuse_freqs_front_part", [False, True])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.uint8])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fused_fp8_bmm_rope_cat_and_cache_mla(
    T: int,
    QH_per_KH: int,
    KH: int,
    D: int,
    D_q_nope: int,
    D_lora: int,
    num_kv_cahce_tokens: int,
    rotate_style: int,
    reuse_freqs_front_part: bool,
    cache_dtype: bool,
    dtype: torch.dtype,
):
    if not arch_info.is_fp8_avail():
        pytest.skip("MXFP8 is not available on this device")

    QH = QH_per_KH * KH
    torch.manual_seed(0)
    q_nope, w_k, w_k_scale, _, _ = generate_batched_gemm_a16w8_inputs(
        QH,
        T,
        D_q_nope,
        D_lora,
        dtype,
        has_bias=False,
        output=False,
        layout="TN",
        transpose_bm=True,
    )
    q_nope = torch.randn_like(q_nope)

    _, _, _, _, _, positions, _, cos, sin = generate_rope_inputs(
        1,
        T,
        KH,
        QH_per_KH,
        D,
        cached=True,
        reuse_freqs_front_part=reuse_freqs_front_part,
        nope=False,
        pos=True,
        offs=False,
        two_inputs=True,
        layout="thd",
        dtype=dtype,
    )

    q_pe = torch.randn((T, QH, D), dtype=dtype, device="cuda") * 0.1
    k_lora = torch.randn((T, KH, D_q_nope), dtype=dtype, device="cuda") / (
        20 if cache_dtype == torch.uint8 else 1
    )
    k_pe = torch.randn((T, KH, D), dtype=dtype, device="cuda") / (
        20 if cache_dtype == torch.uint8 else 1
    )

    if cache_dtype == torch.uint8:
        if arch_info.get_arch() in ["gfx950"]:
            cache_dtype_actual = torch.float8_e4m3fn
        else:
            cache_dtype_actual = torch.float8_e4m3fnuz

    kv_cache = torch.zeros(
        (num_kv_cahce_tokens, KH, D_q_nope + D), dtype=cache_dtype, device="cuda"
    )

    if cache_dtype == torch.uint8:
        k_scale = torch.randn([1], dtype=torch.float32, device="cuda")[0]
    else:
        k_scale = torch.ones([1], dtype=torch.float32, device="cuda")[0]

    slot_mapping = torch.randperm(T, device="cuda")
    kv_cache_og_dtype = kv_cache.dtype

    ref_q_nope_out = ref_fp8_bmm(q_nope, w_k, w_k_scale, 128, dtype)

    ref_kv_cache = kv_cache.clone()
    if cache_dtype == torch.uint8:
        ref_kv_cache = ref_kv_cache.view(cache_dtype_actual)

    ref_q, ref_decode_q_pe, ref_k_pe, ref_zeros = fused_qk_rope_cat_and_cache_mla(
        ref_q_nope_out,
        q_pe,
        k_lora,
        k_pe,
        ref_kv_cache,
        slot_mapping,
        positions,
        cos,
        sin,
        k_scale=k_scale,
        is_neox=(rotate_style == RotateStyle.NEOX),
        num_decode_toks_for_zeros=T,
        apply_scale=(k_pe.dtype != kv_cache.dtype),
        q_out=None,
        decode_q_pe_out=None,
        k_pe_out=None,
    )
    ref_kv_cache = ref_kv_cache.view(kv_cache_og_dtype)

    triton_kv_cache = kv_cache.clone()
    if cache_dtype == torch.uint8:
        triton_kv_cache = triton_kv_cache.view(cache_dtype_actual)

    triton_q, triton_decode_q_pe, triton_k_pe, triton_zeros = (
        fused_fp8_bmm_rope_cat_and_cache_mla(
            q_nope,
            w_k,
            w_k_scale,
            q_pe,
            k_lora,
            k_pe,
            triton_kv_cache,
            slot_mapping,
            positions,
            cos,
            sin,
            group_size=128,
            transpose_bm=True,
            config=None,
            k_scale=k_scale,
            is_neox=(rotate_style == RotateStyle.NEOX),
            q_out_dtype=dtype,
            num_decode_toks_for_zeros=T,
        )
    )
    triton_kv_cache = triton_kv_cache.view(kv_cache_og_dtype)

    torch.testing.assert_close(ref_q, triton_q, atol=1e-1, rtol=1e-1)
    torch.testing.assert_close(
        ref_decode_q_pe, triton_decode_q_pe, atol=1e-1, rtol=1e-1
    )
    torch.testing.assert_close(ref_k_pe, triton_k_pe, atol=1e-1, rtol=1e-1)
    torch.testing.assert_close(ref_zeros, triton_zeros, atol=0.1, rtol=0.1)

    if cache_dtype == torch.uint8:
        ref_kv_cache = ref_kv_cache.view(cache_dtype_actual).to(dtype)
        triton_kv_cache = triton_kv_cache.view(cache_dtype_actual).to(dtype)

    torch.testing.assert_close(
        ref_kv_cache[slot_mapping, :, :],
        triton_kv_cache[slot_mapping, :, :],
        atol=1e-1,
        rtol=1e-1,
    )

    torch.testing.assert_close(ref_kv_cache, triton_kv_cache, atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("D_q_nope", [128, 192, 1120])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_fused_fp4_bmm_rope_odd_k_tail_masks(D_q_nope: int, dtype: torch.dtype):
    """Checks the FP4 BMM K tail when EVEN_K is false.

    The kernel must read all 2 * K logical A columns, because K is packed.
    It must not read B scale groups past the end of w_k_scale. The input
    generator puts 0xFF bytes after the scales, and 0xFF is NaN in e8m0.
    With the gfx950 configs (BLOCK_SIZE_K=256), D_q_nope=128 has no tail,
    192 has a tail in the first K block and 1120 has a tail after 4 blocks.
    """
    if not arch_info.is_fp4_avail():
        pytest.skip("MXFP4 is not available on this device")

    torch.manual_seed(0)
    T, QH_per_KH, KH, D, D_lora = 32, 16, 1, 128, 512
    QH = QH_per_KH * KH
    rotate_style = RotateStyle.GPTJ

    q_nope, w_k, _, w_k_scale, _ = generate_batched_gemm_a16wfp4_inputs(
        QH, T, D_lora, D_q_nope, dtype, layout="TN", output=False
    )

    _, _, _, _, _, positions, _, cos, sin = generate_rope_inputs(
        1,
        T,
        KH,
        QH_per_KH,
        D,
        cached=True,
        reuse_freqs_front_part=True,
        nope=False,
        pos=True,
        offs=False,
        two_inputs=True,
        layout="thd",
        dtype=dtype,
    )
    q_pe = torch.randn((T, QH, D), dtype=dtype, device="cuda")
    k_lora = torch.randn((T, KH, D_lora), dtype=dtype, device="cuda")
    k_pe = torch.randn((T, KH, D), dtype=dtype, device="cuda")
    kv_cache = torch.zeros((16384, KH, D_lora + D), dtype=dtype, device="cuda")
    k_scale = torch.ones([1], dtype=torch.float32, device="cuda")[0]
    slot_mapping = torch.randperm(T, device="cuda")

    triton_q, _, _, _ = fused_fp4_bmm_rope_cat_and_cache_mla(
        q_nope,
        w_k,
        w_k_scale,
        q_pe,
        k_lora,
        k_pe,
        kv_cache,
        slot_mapping,
        positions,
        cos,
        sin,
        y=None,
        transpose_bm=True,
        prequant=True,
        y_scale=None,
        k_scale=k_scale,
        is_neox=(rotate_style == RotateStyle.NEOX),
        q_out_dtype=None,
        num_decode_toks_for_zeros=T,
    )

    ref = run_torch_batched_a16wfp4(q_nope, w_k, w_k_scale, dtype).transpose(0, 1)
    torch.testing.assert_close(ref, triton_q[..., :D_lora], atol=1e-1, rtol=1e-1)


def _fp8_prefill_inputs(T, variant=""):
    """Arguments of a pure-prefill FP8 call with QH=8, KH=1, kv_lora_rank=512,
    P=192 and RoPE dim 64, the RoPE angles of its tokens, and the buffer that
    holds the KV cache.

    ``variant`` changes the arguments:
    - ``query-view``: q_nope is a view of a (T, QH, P + d_pe) tensor.
    - ``query-transposed``: q_nope is a view of a (T, QH, P) tensor.
    - ``negative-slots``: two tokens have slot -1. The storage of the KV cache
      is larger than 2 GiB.
    - ``no-k-scale``: k_scale is None.
    - ``neox``: the rotation is NEOX.
    - ``full-frequencies``: cos and sin have one column for each RoPE column.
    - ``bf16-cache``: the KV cache is BF16.
    """
    if arch_info.get_arch() != "gfx950":
        pytest.skip("The prefill configs are for gfx950")
    q_nope, w_k, w_k_scale, _, _ = generate_batched_gemm_a16w8_inputs(
        8, T, 512, 192, torch.bfloat16, False, False, transpose_bm=True
    )
    _, _, _, _, freqs, positions, _, cos, sin = generate_rope_inputs(
        1,
        T,
        1,
        8,
        64,
        cached=True,
        reuse_freqs_front_part="full-frequencies" not in variant,
        nope=False,
        pos=True,
        offs=False,
        two_inputs=True,
        layout="thd",
        dtype=torch.bfloat16,
    )
    torch.manual_seed(0)
    q_nope.normal_()
    q_nope[..., :128].mul_(0.25)
    w_k.copy_(torch.randn_like(w_k, dtype=torch.bfloat16) * 0.25)
    w_k_scale.fill_(0.5)
    if variant == "query-view":
        queries = torch.zeros((T, 8, 256), dtype=torch.bfloat16, device="cuda")
        queries[..., :192].copy_(q_nope.transpose(0, 1))
        q_nope = queries[..., :192].transpose(0, 1)
    if variant == "query-transposed":
        q_nope = q_nope.transpose(0, 1).contiguous().transpose(0, 1)
    slot_mapping = torch.randperm(T, device="cuda") + 3
    if variant == "negative-slots":
        slot_mapping[[0, -1]] = -1
    k_scale = torch.full((), 0.75, dtype=torch.float32, device="cuda")
    # Triton checks the bounds of a store when the storage of the tensor is less
    # than 2 GiB, and a write for slot -1 then has no effect. The KV cache of a
    # model is larger, so ``negative-slots`` uses a larger storage.
    spare = 2**31 if variant == "negative-slots" else 0
    # The cache is an inner part of this buffer. A write outside the cache
    # changes a guard row.
    cache_buffer = torch.full(
        (spare + (T + 9) * 576,),
        0.25,
        dtype=torch.bfloat16 if variant == "bf16-cache" else w_k.dtype,
        device="cuda",
    )[: (T + 9) * 576].view(T + 9, 1, 576)
    inputs = {
        "q_nope": q_nope,
        "w_k": w_k,
        "w_k_scale": w_k_scale,
        "q_pe": torch.randn((T, 8, 64), dtype=torch.bfloat16, device="cuda"),
        "k_nope": torch.randn((T, 1, 512), dtype=torch.bfloat16, device="cuda"),
        "k_rope": torch.randn((T, 1, 64), dtype=torch.bfloat16, device="cuda"),
        # The call leaves cache rows on both sides of the slots as they are.
        "kv_cache": cache_buffer[1:-1],
        "slot_mapping": slot_mapping,
        "positions": positions,
        "cos": cos[:, None, None, :],
        "sin": sin[:, None, None, :],
        "group_size": 128,
        "k_scale": None if variant == "no-k-scale" else k_scale,
        "is_neox": "neox" in variant,
        "q_out_dtype": w_k.dtype,
        "num_decode_toks_for_zeros": 0,
    }
    return inputs, freqs[positions].squeeze(-2), cache_buffer


@pytest.mark.parametrize(
    "T, variant",
    [
        (300, ""),
        (512, ""),
        (1027, "bf16-cache"),
        (131072, ""),
        (2048, "neox"),
        (4099, "neox-full-frequencies"),
        (11073, "full-frequencies"),
        (11073, "no-k-scale"),
        (2049, "negative-slots"),
        (11073, "query-view"),
        (24577, "query-transposed"),
    ],
)
def test_fused_fp8_bmm_mla_prefill(T, variant):
    """A pure-prefill FP8 call gives the PyTorch results for the projection,
    the RoPE outputs and the KV-cache write."""
    inputs, ref_freqs, cache_buffer = _fp8_prefill_inputs(T, variant)
    ref_buffer = cache_buffer.float()

    q_out, _, k_pe_out, _ = fused_fp8_bmm_rope_cat_and_cache_mla(**inputs)

    ref_q_nope = ref_fp8_bmm(
        inputs["q_nope"], inputs["w_k"], inputs["w_k_scale"], 128, torch.float32
    )
    ref_q_pe, ref_k_pe = (
        ref_rope_sbhd_fwd(
            x.unsqueeze(0),
            ref_freqs,
            rotate_style=RotateStyle.NEOX if inputs["is_neox"] else RotateStyle.GPTJ,
            reuse_freqs_front_part="full-frequencies" not in variant,
            nope_first=False,
        ).squeeze(0)
        for x in (inputs["q_pe"], inputs["k_rope"])
    )
    ref_k = torch.cat((inputs["k_nope"], ref_k_pe), dim=-1).float()
    if inputs["k_scale"] is not None:
        ref_k = ref_k / inputs["k_scale"]
    # A negative slot writes no cache row. Its k_pe output row is unspecified.
    valid = inputs["slot_mapping"] >= 0
    # Row 0 of the buffer is the guard row before the cache.
    ref_buffer[inputs["slot_mapping"][valid] + 1] = ref_k[valid]

    torch.testing.assert_close(
        q_out.float(),
        torch.cat((ref_q_nope, ref_q_pe.float()), dim=-1),
        atol=1e-1,
        rtol=1e-1,
    )
    torch.testing.assert_close(k_pe_out[valid], ref_k_pe[valid], atol=1e-1, rtol=1e-1)
    torch.testing.assert_close(cache_buffer.float(), ref_buffer, atol=1e-1, rtol=1e-1)
