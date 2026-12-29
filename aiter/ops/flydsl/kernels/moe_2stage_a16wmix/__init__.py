# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Fused a16w4/a16wi4/a16w16 (bf16 A x mxfp4/int4/bf16 W) 2-stage MoE kernels.

The gfx942 FP8 specializations use the private packed tensors from
``prepare_mxfp4_moe``, per-row FNUZ activations and 16x16x32 FP8 MFMAs
in both stages. See ``aiter.ops.flydsl.moe_mxfp4`` for the public API.

The BF16 pipeline upconverts W1/W2 to BF16 in the kernel:

  - stage1 (:mod:`gemm1`): fused gate+up GEMM + SiLU/SiTUv2 -> bf16 intermediate
    ``[sorted_size, inter_dim]`` by sorted position (no requant/scale).
  - stage2 (:mod:`gemm2`): down-proj GEMM + routing-weighted atomic bf16 scatter
    to ``[tokens, model_dim]``.

Reuses the standard sorting/cumsum/m_indices contract and the
shuffle_weight+e8m0_shuffle W layout. Shared low-level helpers live in
:mod:`utils`; host-side launch glue is defined below.

Launch args are raw device pointers (``fx.Int64``); tensors passed as
``.data_ptr()``.

Optional shared expert (both stages): a dense expert that every token uses. Its
weights are ``fused_shared_w1`` ``[2*D_INTER, D_HIDDEN]`` (gate|up) and ``fused_shared_w2``
``[D_HIDDEN, D_INTER]``, each preshuffled with ``shuffle_weight(w, layout=(16, 16))``,
in one of two formats, chosen by the weight dtype:

  - bf16: raw bf16 weights, no scales.
  - MXFP8: ``torch.float8_e4m3fn`` codes plus ``fused_shared_w1_scale`` / ``fused_shared_w2_scale``,
    their e8m0 (uint8) per-1x32 scales ``[N, K/32]`` preshuffled with
    ``shuffle_scale`` (the routed MXFP4 scale layout). The tiles scale the codes to
    bf16 in registers (``v_cvt_scalef32_pk_bf16_fp8``; e4m3 x 2^k is exact in bf16) and
    run the bf16 MFMAs of the bf16 format, so the output is bitwise the bf16 format's
    on the upcast weights, at half the weight bytes.

``shared_inter_bf16`` ``[n_tokens, D_INTER]`` holds its intermediate between the
stages. Its tiles take the first program ids. The routed tiles and the sort do not
change. Stage 2 adds the shared output into ``flat_out`` at weight 1.0 (atomic
epilog). Only gfx950 is validated.
"""

import torch
from flydsl.runtime.device import get_rocm_arch

from aiter.jit.utils.chip_info import get_num_xcds
from aiter.jit.utils.hip_runtime import get_current_hip_device
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

from .gemm1 import (
    a16w4_default_shared_tile_n,
    a16w4_shared_tiles,
    compile_gemm1_a16w4_port,
    gemm1_a16w4_grid,
)
from .gemm1_a8w4_gfx942 import (
    GFX942_LDS_BYTES,
    a8w4_gfx942_stage1_lds_bytes,
    compile_gemm1_a8w4_gfx942,
    flydsl_a8w4_gemm1_gfx942,
)
from .gemm2 import compile_gemm2_a16w4_port, gemm2_a16w4_grid

__all__ = [
    "GFX942_LDS_BYTES",
    "a8w4_gfx942_stage1_lds_bytes",
    "a16w4_default_shared_tile_n",
    "a16w4_shared_tiles",
    "compile_gemm1_a8w4_gfx942",
    "compile_gemm1_a16w4_port",
    "compile_gemm2_a16w4_port",
    "flydsl_a8w4_gemm1_gfx942",
    "flydsl_a16w4_gemm1",
    "flydsl_a16w4_gemm2",
    "flydsl_a16w4_moe",
    "gemm1_a16w4_grid",
    "gemm2_a16w4_grid",
]


def _shared_kw(shared_tile_n, **tile):
    # Pass the shared-tile kwargs only when set: the compile_gemm{1,2}_a16w4_port
    # functools.cache keys then stay equal to moe_kernels.py's direct calls.
    if shared_tile_n is None:
        return {}
    return {"shared_tile_n": shared_tile_n, **{k: v for k, v in tile.items() if v}}


# (name, dtypes) a shared-expert tensor may have
_BF16 = ("bf16", (torch.bfloat16,))
_E4M3 = ("float8_e4m3fn", (torch.float8_e4m3fn,))
_E8M0 = (
    "uint8 (e8m0)",
    tuple(
        t
        for t in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
        if t is not None
    ),
)


def _shared_scale_bytes(N, K):
    """Bytes of a ``shuffle_scale`` e8m0 scale of an ``[N, K]`` weight the kernels read."""
    return N * ((K + 255) // 256) * 8


def _shared_weight_args(name, w, scale, N, K):
    """Return the check entries and the kernel ``shared_w_dtype`` of a shared weight:
    bf16 (no scale) or MXFP8 (e4m3 codes + e8m0 scale)."""
    if w.dtype in _E4M3[1]:
        if scale is None:
            raise ValueError(f"an fp8 {name} needs {name}_scale (e8m0, shuffle_scale)")
        entries = {
            name: (w, N * K, _E4M3),
            f"{name}_scale": (scale, _shared_scale_bytes(N, K), _E8M0),
        }
        return entries, "fp8"
    if scale is not None:
        raise ValueError(f"{name}_scale is only for an fp8 (MXFP8) {name}")
    return {name: (w, N * K, _BF16)}, "bf16"


def _check_shared(device, **tensors):
    """Check the shared-expert inputs; ``tensors`` maps name -> (tensor, min numel,
    allowed dtypes)."""
    from aiter.jit.utils import chip_info

    if chip_info.get_gfx_runtime() != "gfx950":
        raise NotImplementedError("the a16w4 shared expert is validated on gfx950 only")
    for name, (t, numel, (want, dtypes)) in tensors.items():
        if (
            t.dtype not in dtypes
            or not t.is_contiguous()
            or t.numel() < numel
            or t.device != device
        ):
            raise ValueError(
                f"{name} must be a contiguous {want} tensor of >= {numel} elements "
                f"on {device}, got {t.dtype} {tuple(t.shape)} on {t.device}"
            )


# gfx942 (CDNA3) lacks K=32 mfma_f32_16x16x32_bf16 + v_cvt_pk_bf16_f32 -> K=16 MFMA +
# scalar dequant fallback; gfx950 (CDNA4) uses the K=32 path. compile_gemm{1,2}_a16w4_port
# are @functools.cache'd, so building through them directly (all-keyword) shares one
# compile with moe_kernels.py's AOT/runtime direct calls.


def _check_bias(
    bias: torch.Tensor | None, numel: int, like: torch.Tensor, w_dtype: str
) -> None:
    """Validate an optional per-expert bias: the kernels read it as flat f32 on the
    device of ``like`` (a tensor of the same launch)."""
    if bias is None:
        return
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        raise NotImplementedError("A16W4 expert bias is supported on gfx950 only")
    if w_dtype != "fp4":
        raise ValueError("per-expert bias requires FP4 weights")
    if like.dtype != torch.bfloat16:
        raise ValueError("A16W4 expert bias requires BF16 activations and output")
    if (
        bias.dtype != torch.float32
        or bias.numel() != numel
        or not bias.is_contiguous()
        or bias.device != like.device
    ):
        raise ValueError(
            f"bias must be a contiguous float32 tensor of {numel} elements on "
            f"{like.device}, got dtype={bias.dtype}, shape={tuple(bias.shape)}, "
            f"device={bias.device}"
        )


def _a16w4_compile_kwargs(
    w_dtype: str, device: torch.device | None, enable_bias: bool
) -> dict:
    """Keep the original builder arguments for BF16 and INT4 weights.

    AOT records the device type. The FP4 runtime cache also needs the
    device index because a compiled HIP handle is local to one device.
    """
    if w_dtype != "fp4":
        return {}
    if device is None:
        # The direct compiler has no input tensor to supply the device.
        device = torch.device("cuda", get_current_hip_device())
    if enable_bias:
        return {"enable_bias": True, "device": device}
    return {"device": device}


def _launch_xcds(w_dtype: str, like: torch.Tensor, num_xcds: int | None) -> int:
    if num_xcds is not None:
        return num_xcds
    if w_dtype == "fp4":
        return get_num_xcds(device_index=like.device.index)
    return get_num_xcds()


def _launch_stream(
    w_dtype: str, like: torch.Tensor, stream: torch.cuda.Stream | None
) -> torch.cuda.Stream:
    if stream is not None:
        return stream
    if w_dtype == "fp4":
        return torch.cuda.current_stream(like.device)
    return torch.cuda.current_stream()


def _bias_ptrs(bias: torch.Tensor | None) -> tuple[int, ...]:
    return () if bias is None else (bias.data_ptr(),)


def _launch_on_device(w_dtype: str, like: torch.Tensor, launch, *args) -> None:
    # HIP loads and dispatches the module in the current device context,
    # even when the launcher already has the correct device's stream.
    if (
        w_dtype == "fp4"
        and like.is_cuda
        and like.device.index != torch.cuda.current_device()
    ):
        with torch.cuda.device(like.device):
            _run_compiled(launch, *args)
    else:
        _run_compiled(launch, *args)


def _non_default_a_dtype(a_dtype, fp8_subnormals, row_mode):
    # Passed only when not bf16: an explicit a_dtype="bf16" would be a different
    # functools.cache key from moe_kernels.py's calls and compile the kernel twice.
    if row_mode not in ("sorted", "compact", "compact1", "compact4"):
        raise ValueError(f"unknown row layout {row_mode!r}")
    if a_dtype == "bf16":
        if row_mode != "sorted":
            raise ValueError("BF16 activations require sorted rows")
        return {}
    return {
        "a_dtype": a_dtype,
        "fp8_subnormals": fp8_subnormals,
        "row_mode": row_mode,
    }


def flydsl_a16w4_gemm1(
    *,
    a_bf16,
    w1_u8,
    w1_scale_u8,
    sorted_expert_ids,
    cumsum_tensor,
    m_indices,
    inter_sorted_bf16,
    n_tokens,
    NE,
    D_HIDDEN,
    D_INTER,
    topk,
    tile_m=32,
    tile_n=None,
    tile_k=256,
    waves_per_eu=None,
    k_batch=1,
    k_wave=1,
    b_nt=None,
    xcd_swizzle=0,
    num_xcds=None,
    gate_mode="separated",
    act="silu",
    situ_beta=1.0,
    situ_linear_beta=1.0,
    swiglu_limit=float("inf"),
    w_dtype="fp4",
    w_layout="standard",
    activation_bf16=False,
    prefetch=1,
    a_dtype="bf16",
    fp8_subnormals=False,
    row_mode="sorted",
    a_scale=None,
    w1_sref=None,
    stream_tail=False,
    stream=None,
    fused_shared_w1=None,
    shared_inter_bf16=None,
    shared_tile_n=None,
    shared_tile_m=None,
    shared_tile_k=None,
    shared_k_wave=None,
    fused_shared_w1_scale=None,
    bias=None,
):
    """a16w4/a16wi4/a16w16 fused stage1: gate+up GEMM + SiLU -> bf16 intermediate.

    ``w_dtype="fp4"`` (default): W1 mxfp4, ``w1_scale_u8`` = shuffled e8m0. ``"int4"``:
    W1 packed signed int4 (``pack_int8_to_packed_int4(shuffle_weight(w, (16,16)))``),
    ``w1_scale_u8`` groupwise bf16 in the ``shuffle_scale_for_int4`` ``(E, G//2, N_OUT, 2)``
    bf16-pair layout (dword = e*(G//2*N_OUT) + (group//2)*N_OUT + n).
    ``"bf16"``: RAW bf16 W1 preshuffled ``shuffle_weight (16,16)``; ``w1_scale_u8`` unused.

    ``w_layout="standard"`` (default) consumes the N-major GGUU preshuffle. ``"guinterleave"``
    (mxfp4 only) consumes aiter's native GUGU stage1 W1+scale layout
    (``shuffle_weight_a16w4``/``shuffle_scale_a16w4``) directly, with no host relayout.

    ``a_bf16`` is bf16 ``[n_tokens, D_HIDDEN]``. Writes the bf16 intermediate
    ``[sorted_size, D_INTER]`` (by sorted position) into ``inter_sorted_bf16``.

    Tile config: ``tile_m/n/k`` -> BM/TILE_N/TILE_K, ``waves_per_eu`` ->
    rocdl.waves_per_eu, ``b_nt`` -> W-load cache modifier (0=cached, 2=nt),
    ``xcd_swizzle`` -> XCD/HBM grid remap, ``k_wave`` -> intra-block slice-K ({1,2,4}).
    ``k_batch``/``gate_mode`` accepted for parity (only k_batch=1/separated supported).
    Tiles are CSV/registry-driven and always supplied by the caller; ``b_nt`` is
    the W-load cache modifier (0=cached, 2=nt), taken as-is (nt when unset).

    ``situ_beta``/``situ_linear_beta`` (SiTUv2 only) are runtime f32 scalars (nothing baked).
    ``swiglu_limit`` is the SiLU / SwiGLU / SiTUv2 clamp bound; SiLU treats a
    falsy or +inf limit as no clamp (``runtime_swiglu_limit``).

    ``act="silu_clamped"`` computes ``silu(min(gate, limit)) *
    clamp(up, -limit, limit)`` with runtime ``swiglu_limit > 0``; +inf disables
    the clamp. ``activation_bf16=True`` rounds both GEMM accumulators to bf16
    before this activation. Plain ``silu`` and the default rounding are unchanged.

    ``fused_shared_w1`` / ``shared_inter_bf16`` (together): the shared-expert prologue (see
    the module docstring); bf16 ``fused_shared_w1``, or fp8 e4m3 with ``fused_shared_w1_scale``
    (MXFP8). ``shared_tile_n`` defaults to ``a16w4_default_shared_tile_n``.

    ``bias`` (FP4 only): per-expert f32 ``[NE, 2*D_INTER]`` in logical order (gate
    columns, then up columns) for either ``w_layout``, added before the activation.

    ``a_dtype="fp8"`` (gfx942, mxfp4 W, standard layout): ``a_bf16`` holds per-token
    e4m3fnuz activations, ``a_scale`` their ``[n_tokens]`` f32 scales and ``w1_sref``
    the ``[E, 2*D_INTER]`` u8 reference exponents of ``w1_scale_u8``
    (from prepare_mxfp4_moe). The GEMM runs on FP8 MFMA.

    stream_tail is an FP8 stage-1 hint for BM64. Use cache modifier 2
    on short tail blocks, keeping the configured b_nt for full blocks.
    In both stages, row_mode="sorted" uses the original padded block order.
    "compact" stores the local expert in bits 0..9, the unpadded
    row offset in bits 10..23 and the live row count minus one in
    bits 24..29.
    "compact1" and "compact4" use compact offsets, with at most one or
    four tokens. W13 directly reads FP8 input with each K8 in
    [0, 2, 4, 6, 1, 3, 5, 7] order. W2 quantizes in LDS.
    """
    if k_batch != 1:
        raise NotImplementedError(f"a16w4 gemm1 only supports k_batch=1, got {k_batch}")
    if a_dtype == "fp8" and (a_scale is None or w1_sref is None):
        raise ValueError("a16w4 gemm1 a_dtype='fp8' needs a_scale and w1_sref")
    if row_mode in ("compact1", "compact4") and (
        n_tokens > (1 if row_mode == "compact1" else 4) or tile_m != 16 or prefetch != 1
    ):
        raise ValueError("invalid direct FP8 input shape or prefetch")
    if gate_mode != "separated":
        raise NotImplementedError(
            f"a16w4 gemm1 only supports gate_mode='separated', got {gate_mode!r}"
        )
    if act == "silu_clamped" and not float(swiglu_limit) > 0.0:
        raise ValueError("silu_clamped requires swiglu_limit > 0")

    BM = tile_m
    TILE_K = tile_k
    TILE_N = tile_n
    if w_dtype in ("fp4", "int4") and (TILE_K <= 0 or TILE_K % 128):
        raise ValueError(
            f"{w_dtype} TILE_K must be a positive multiple of 128, got {TILE_K}"
        )
    # Tile config is fully CSV/registry-driven: the caller resolves tile_n/tile_k/
    # k_wave/b_nt/xcd_swizzle from the tuned kernelName1 and always passes them.
    b_cache_mod = 2 if b_nt is None else b_nt
    if D_HIDDEN % TILE_K != 0:
        raise NotImplementedError(
            f"a16w4 gemm1 requires D_HIDDEN (K) % {TILE_K} == 0, got H={D_HIDDEN}"
        )
    if (2 * D_INTER) % 256 != 0:
        raise NotImplementedError(
            f"a16w4 gemm1 requires 2*D_INTER % 256 == 0, got D_INTER={D_INTER}"
        )
    if D_INTER % TILE_N != 0:
        raise NotImplementedError(
            f"a16w4 gemm1 requires D_INTER % TILE_N({TILE_N}) == 0, got D_INTER={D_INTER}"
        )

    shared = fused_shared_w1 is not None or shared_inter_bf16 is not None
    sh_tn = None
    sh_wd = "bf16"
    shared_tiles = 0
    if shared:
        if fused_shared_w1 is None or shared_inter_bf16 is None:
            raise ValueError(
                "fused_shared_w1 and shared_inter_bf16 must be given together"
            )
        w_entries, sh_wd = _shared_weight_args(
            "fused_shared_w1",
            fused_shared_w1,
            fused_shared_w1_scale,
            2 * D_INTER,
            D_HIDDEN,
        )
        _check_shared(
            a_bf16.device,
            **w_entries,
            shared_inter_bf16=(shared_inter_bf16, n_tokens * D_INTER, _BF16),
        )
        sh_tn = shared_tile_n or a16w4_default_shared_tile_n(
            TILE_N, D_INTER, step=16 * (4 // (shared_k_wave or k_wave))
        )
        shared_tiles = a16w4_shared_tiles(
            shared_tile_m or BM, n_tokens=n_tokens, N=D_INTER, shared_tile_n=sh_tn
        )
    _check_bias(bias, NE * 2 * D_INTER, a_bf16, w_dtype)
    launch = compile_gemm1_a16w4_port(
        BM=BM,
        D_HIDDEN=D_HIDDEN,
        D_INTER=D_INTER,
        NE=NE,
        TOPK=topk,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        act=act,
        b_cache_mod=b_cache_mod,
        xcd_swizzle=xcd_swizzle,
        num_xcds=_launch_xcds(w_dtype, a_bf16, num_xcds),
        waves_per_eu=waves_per_eu,
        w_dtype=w_dtype,
        w_layout=w_layout,
        k_wave=k_wave,
        activation_bf16=activation_bf16,
        rocm_arch=str(get_rocm_arch()),
        prefetch=prefetch,
        **_shared_kw(
            sh_tn,
            shared_tile_m=shared_tile_m,
            shared_tile_k=shared_tile_k,
            shared_k_wave=shared_k_wave,
            shared_w_dtype=sh_wd if sh_wd != "bf16" else None,
        ),
        **_a16w4_compile_kwargs(w_dtype, a_bf16.device, bias is not None),
        **_non_default_a_dtype(a_dtype, fp8_subnormals, row_mode),
        **({"stream_tail": True} if stream_tail else {}),
    )
    max_m_blocks = int(sorted_expert_ids.numel())
    grid = gemm1_a16w4_grid(
        BM,
        INTER=D_INTER,
        TILE_N=TILE_N,
        max_m_blocks=max_m_blocks,
        shared_tiles=shared_tiles,
    )
    # SiTUv2 beta/linear_beta + swiglu_limit -> runtime f32 scalars (host precomputes
    # reciprocals; no device rcp). swiglu_limit is the SiTUv2 clamp bound (+inf =
    # no clamp), matching the a8w4/mixed_moe situv2 clamp so a16w4 == a8w4.
    _beta = float(situ_beta)
    _lbeta = float(situ_linear_beta)
    if _beta <= 0.0 or _lbeta <= 0.0:
        raise ValueError(
            f"situ_beta/situ_linear_beta must be > 0, got {_beta!r}/{_lbeta!r}"
        )
    shared_ptrs = ()
    if shared:
        # bf16: the kernel does not read the scale pointer (passed the weight's).
        sh_scale = (
            fused_shared_w1 if fused_shared_w1_scale is None else fused_shared_w1_scale
        )
        shared_ptrs = (
            fused_shared_w1.data_ptr(),
            sh_scale.data_ptr(),
            shared_inter_bf16.data_ptr(),
        )
    _fp8_args = (a_scale.data_ptr(), w1_sref.data_ptr()) if a_dtype == "fp8" else ()
    _launch_on_device(
        w_dtype,
        a_bf16,
        launch,
        a_bf16.data_ptr(),
        w1_u8.data_ptr(),
        w1_scale_u8.data_ptr(),
        sorted_expert_ids.data_ptr(),
        cumsum_tensor.data_ptr(),
        m_indices.data_ptr(),
        int(n_tokens),
        int(grid),
        _beta,
        1.0 / _beta,
        _lbeta,
        1.0 / _lbeta,
        float(swiglu_limit),
        *_fp8_args,
        inter_sorted_bf16.data_ptr(),
        *shared_ptrs,
        *_bias_ptrs(bias),
        _launch_stream(w_dtype, a_bf16, stream),
    )
    return inter_sorted_bf16


def flydsl_a16w4_gemm2(
    *,
    inter_sorted_bf16,
    w2_u8,
    w2_scale_u8,
    sorted_expert_ids,
    cumsum_tensor,
    sorted_token_ids,
    sorted_weights,
    flat_out,
    M_logical,
    max_sorted,
    NE,
    D_HIDDEN,
    D_INTER,
    topk,
    tile_m=32,
    tile_n=256,
    tile_k=256,
    waves_per_eu=None,
    k_batch=1,
    b_nt=None,
    xcd_swizzle=1,
    num_xcds=None,
    w_dtype="fp4",
    persist=None,
    epilog="atomic",
    use_valid_token_count=False,
    a_dtype="bf16",
    fp8_subnormals=False,
    row_mode="sorted",
    a_scale=None,
    w2_sref=None,
    stream=None,
    reuse_lds=None,
    shared_inter_bf16=None,
    fused_shared_w2=None,
    shared_tile_n=None,
    shared_tile_m=None,
    shared_tile_k=None,
    fused_shared_w2_scale=None,
    bias=None,
):
    """a16w4/a16wi4/a16w16 fused stage2 (down-proj). Consumes the bf16 [sorted_size,
    D_INTER] intermediate; adds routing-weighted bf16 into ``flat_out`` with atomics
    or, with the reduce epilogue, writes one row per route.

    Tile config: ``tile_m/n/k`` -> BM/TILE_N/TILE_K, ``waves_per_eu`` ->
    rocdl.waves_per_eu, ``b_nt`` -> W-load cache modifier, ``xcd_swizzle`` -> XCD/HBM
    grid remap. ``k_batch`` for parity (must be 1). ``b_nt`` is the W-load cache
    modifier (0=cached, 2=nt), taken as-is (cached when unset).

    ``reuse_lds`` sizes the atomic-epilogue LDS as max(A tile, f32 scratch), which
    the kernel already overlaps after the K-loop barrier, instead of their sum.
    ``None`` (the default) does so on gfx942 for MXFP4 weights with the atomic
    epilogue and no shared expert, when it fits the LDS; ``True`` requires it
    (gfx942 MXFP4 atomic only); ``False`` keeps the summed allocation.

    ``shared_inter_bf16`` / ``fused_shared_w2`` (together, atomic epilog): the shared-expert
    prologue adds ``shared_inter_bf16 [M_logical, D_INTER] @ fused_shared_w2^T`` into every
    token; bf16 ``fused_shared_w2``, or fp8 e4m3 with ``fused_shared_w2_scale`` (MXFP8).
    ``shared_tile_n`` defaults to ``a16w4_default_shared_tile_n``.

    ``bias`` (FP4 only): per-expert f32 ``[NE, D_HIDDEN]``, added to the GEMM result
    before the routing weight.

    ``a_dtype="fp8"`` (gfx942, mxfp4 W): ``inter_sorted_bf16`` holds the
    intermediate quantized per row to e4m3fnuz, ``a_scale`` its
    f32 row scales and ``w2_sref`` the ``[E, D_HIDDEN]`` u8 reference
    exponents of ``w2_scale_u8``. With "compact1" or "compact4", pass
    the BF16 intermediate and no a_scale for in-kernel quantization.
    """
    if k_batch != 1:
        raise NotImplementedError(f"a16w4 gemm2 only supports k_batch=1, got {k_batch}")
    inline = row_mode in ("compact1", "compact4")
    if a_dtype == "fp8" and (w2_sref is None or (a_scale is None and not inline)):
        raise ValueError("missing W2 reference exponents or activation scales")
    if inline:
        if (
            M_logical > (1 if row_mode == "compact1" else 4)
            or D_INTER != 2304
            or tile_m != 16
            or a_scale is not None
            or inter_sorted_bf16.dtype != torch.bfloat16
            or inter_sorted_bf16.shape != (M_logical * topk, D_INTER)
        ):
            raise ValueError("invalid input for in-kernel W2 quantization")
    elif a_dtype == "fp8":
        required = M_logical * topk + tile_m if row_mode == "compact" else max_sorted
        if a_scale.numel() < required or inter_sorted_bf16.shape[0] < required:
            raise ValueError("W2 activation or scale buffer is too small")

    BM = tile_m
    TILE_N = tile_n
    TILE_K = tile_k
    if w_dtype in ("fp4", "int4") and (TILE_K <= 0 or TILE_K % 128):
        raise ValueError(
            f"{w_dtype} TILE_K must be a positive multiple of 128, got {TILE_K}"
        )
    # Tile config is CSV/registry-driven: the caller resolves tile_n/tile_k/b_nt/
    # xcd_swizzle from the tuned kernelName2 and always passes them.
    if D_INTER % TILE_K != 0:
        raise NotImplementedError(
            f"a16w4 gemm2 requires D_INTER (K) % {TILE_K} == 0, got D_INTER={D_INTER}"
        )
    if D_HIDDEN % TILE_N != 0:
        raise NotImplementedError(
            f"a16w4 gemm2 requires D_HIDDEN (model_dim) % {TILE_N} == 0, got H={D_HIDDEN}"
        )

    # W-load cache modifier (0=cached, 2=nt): CSV/registry-driven via b_nt, taken
    # as-is (cached when unset).
    _b_cache_mod = 0 if b_nt is None else b_nt
    max_m_blocks = int(sorted_expert_ids.numel())
    # Persistent CU-limited grid (opt-in, default OFF; byte-identical when off): does NOT
    # close the E896 gap (padded launch's empty CTAs early-return ~free), kept as an
    # opt-in building block.
    _persist = False if persist is None else bool(persist)
    shared = fused_shared_w2 is not None or shared_inter_bf16 is not None
    sh_tn = None
    sh_wd = "bf16"
    shared_tiles = 0
    if shared:
        if fused_shared_w2 is None or shared_inter_bf16 is None:
            raise ValueError(
                "fused_shared_w2 and shared_inter_bf16 must be given together"
            )
        if epilog != "atomic":
            raise ValueError("the shared-expert prologue needs epilog='atomic'")
        w_entries, sh_wd = _shared_weight_args(
            "fused_shared_w2", fused_shared_w2, fused_shared_w2_scale, D_HIDDEN, D_INTER
        )
        _check_shared(
            flat_out.device,
            **w_entries,
            shared_inter_bf16=(shared_inter_bf16, int(M_logical) * D_INTER, _BF16),
        )
        sh_tn = shared_tile_n or a16w4_default_shared_tile_n(TILE_N, D_HIDDEN, step=64)
        shared_tiles = a16w4_shared_tiles(
            shared_tile_m or BM, n_tokens=M_logical, N=D_HIDDEN, shared_tile_n=sh_tn
        )
    _check_bias(bias, NE * D_HIDDEN, flat_out, w_dtype)
    launch = compile_gemm2_a16w4_port(
        BM=BM,
        NE=NE,
        N_OUT=D_HIDDEN,
        D_INTER=D_INTER,
        TILE_N=TILE_N,
        TILE_K=TILE_K,
        b_cache_mod=_b_cache_mod,
        xcd_swizzle=xcd_swizzle,
        num_xcds=_launch_xcds(w_dtype, flat_out, num_xcds),
        waves_per_eu=waves_per_eu,
        w_dtype=w_dtype,
        persist=_persist,
        rocm_arch=str(get_rocm_arch()),
        epilog=epilog,
        topk=topk,
        reuse_lds=reuse_lds,
        use_valid_token_count=use_valid_token_count,
        **_shared_kw(
            sh_tn,
            shared_tile_m=shared_tile_m,
            shared_tile_k=shared_tile_k,
            shared_w_dtype=sh_wd if sh_wd != "bf16" else None,
        ),
        **_a16w4_compile_kwargs(w_dtype, flat_out.device, bias is not None),
        **_non_default_a_dtype(a_dtype, fp8_subnormals, row_mode),
    )
    grid = gemm2_a16w4_grid(
        BM,
        N_OUT=D_HIDDEN,
        TILE_N=TILE_N,
        max_m_blocks=max_m_blocks,
        persist=_persist,
        shared_tiles=shared_tiles,
    )
    shared_ptrs = ()
    if shared:
        sh_scale = (
            fused_shared_w2 if fused_shared_w2_scale is None else fused_shared_w2_scale
        )
        shared_ptrs = (
            shared_inter_bf16.data_ptr(),
            fused_shared_w2.data_ptr(),
            sh_scale.data_ptr(),
        )
    _fp8_args = (
        (0 if inline else a_scale.data_ptr(), w2_sref.data_ptr())
        if a_dtype == "fp8"
        else ()
    )
    _launch_on_device(
        w_dtype,
        flat_out,
        launch,
        inter_sorted_bf16.data_ptr(),
        w2_u8.data_ptr(),
        w2_scale_u8.data_ptr(),
        sorted_expert_ids.data_ptr(),
        cumsum_tensor.data_ptr(),
        sorted_token_ids.data_ptr(),
        sorted_weights.data_ptr(),
        int(M_logical),
        int(max_m_blocks),
        int(grid),
        *_fp8_args,
        flat_out.data_ptr(),
        *shared_ptrs,
        *_bias_ptrs(bias),
        _launch_stream(w_dtype, flat_out, stream),
    )
    return flat_out


def flydsl_a16w4_moe(
    *,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    swiglu_limit: float,
    logical_inter_dim: int | None = None,
    activation_bf16: bool = False,
    out: torch.Tensor | None = None,
    intermediate: torch.Tensor | None = None,
    tiles=None,
) -> torch.Tensor:
    """Run clamped A16W4 MoE with paired tiles and a same-math fallback.

    Weights and E8M0 scales are in the standard separated AITER preshuffle
    layout, viewed as uint8. Any logical-intermediate padding is already zero
    in both weight matrices. No router scoring, bias, EP or TP collective is
    performed here. Explicit tiles bypass tuned selection. The fallback is
    G1=32x128x256/G2=32x256x128, not generic fused_moe's backend selection.

    Caller-owned output and sorted-intermediate buffers may be reused; output
    is cleared before every atomic reduction, including graph replay.
    """
    from aiter.fused_moe import moe_sorting
    from aiter.jit.utils.chip_info import get_gfx_runtime
    from aiter.ops.flydsl.moe_a16w4_policy import (
        A16W4Tiles,
        get_a16w4_tuned_tiles,
    )

    if get_gfx_runtime() not in ("gfx942", "gfx950"):
        raise NotImplementedError("clamped A16W4 MoE requires gfx942 or gfx950")
    if not float(swiglu_limit) > 0.0:
        raise ValueError("silu_clamped requires swiglu_limit > 0")
    if hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16:
        raise ValueError("hidden_states must be a BF16 matrix")
    token_num, model_dim = hidden_states.shape
    if w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("packed weights must be three-dimensional")
    experts, doubled_inter_dim, packed_model_dim = w1.shape
    inter_dim = doubled_inter_dim // 2
    if (
        doubled_inter_dim != 2 * inter_dim
        or 2 * packed_model_dim != model_dim
        or tuple(w2.shape) != (experts, model_dim, inter_dim // 2)
        or model_dim % 256
        or inter_dim % 128
    ):
        raise ValueError("incompatible A16W4 packed weight shapes")
    if logical_inter_dim is None:
        logical_inter_dim = inter_dim
    if not 0 < logical_inter_dim <= inter_dim:
        raise ValueError("logical_inter_dim must be within the padded intermediate")
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != token_num
        or topk_ids.dtype != torch.int32
        or topk_weights.shape != topk_ids.shape
        or topk_weights.dtype != torch.float32
    ):
        raise ValueError("routing requires matching int32 IDs and float32 weights")
    topk = topk_ids.shape[1]
    if token_num <= 0 or not 0 < topk <= experts:
        raise ValueError("token count and top-k must be positive and valid")
    if (
        w1_scale.numel() != experts * 2 * inter_dim * ((model_dim + 255) // 256) * 8
        or w2_scale.numel() != experts * model_dim * ((inter_dim + 255) // 256) * 8
        or any(tensor.dtype != torch.uint8 for tensor in (w1, w2, w1_scale, w2_scale))
    ):
        raise ValueError(
            "packed weights and E8M0 scales must have matching uint8 storage"
        )
    tensors = (hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights)
    if any(
        tensor.device != hidden_states.device or not tensor.is_contiguous()
        for tensor in tensors
    ):
        raise ValueError("MoE inputs must be contiguous and on the same device")
    if tiles is None:
        tiles = get_a16w4_tuned_tiles(
            token_num,
            model_dim,
            inter_dim,
            logical_inter_dim,
            experts,
            topk,
            act="silu_clamped",
            activation_bf16=activation_bf16,
            swiglu_limit=swiglu_limit,
        )
        if tiles is None:
            tiles = A16W4Tiles(32, 128, 256, 256, 128)
    if (
        tiles.stage1_k <= 0
        or tiles.stage1_k % 128
        or tiles.stage2_k <= 0
        or tiles.stage2_k % 128
    ):
        raise ValueError("MXFP4 K tiles must be positive multiples of 128")
    if (
        tiles.block_m not in (16, 32, 64, 128)
        or min(tiles.stage1_n, tiles.stage1_k, tiles.stage2_n, tiles.stage2_k) <= 0
        or inter_dim % tiles.stage1_n
        or model_dim % tiles.stage1_k
        or model_dim % tiles.stage2_n
        or inter_dim % tiles.stage2_k
        or tiles.stage1_k_wave not in (1, 2, 4)
        or model_dim % (tiles.stage1_k_wave * tiles.stage1_k)
        or tiles.stage1_prefetch not in (1, 2, 3, 4)
    ):
        raise ValueError("tile pair does not divide the physical MoE dimensions")
    # Routing only: the caller clears its own `out` and discards the sort's moe_buf, so
    # the sort must not take over a pending addend (a rebound `_moe_sorting_impl` may).
    sorted_ids, sorted_weights, sorted_experts, cumsum, _ = moe_sorting(
        topk_ids,
        topk_weights,
        experts,
        model_dim,
        hidden_states.dtype,
        tiles.block_m,
        accumulate=False,
    )
    sorted_size = sorted_experts.numel() * tiles.block_m
    if intermediate is None:
        intermediate = torch.empty(
            (sorted_size, inter_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
    if out is None:
        out = torch.empty_like(hidden_states)
    for buffer, shape in (
        (out, (token_num, model_dim)),
        (intermediate, (sorted_size, inter_dim)),
    ):
        if (
            tuple(buffer.shape) != shape
            or buffer.dtype != hidden_states.dtype
            or buffer.device != hidden_states.device
            or not buffer.is_contiguous()
        ):
            raise ValueError(
                "output and intermediate buffers must match their sorted shapes"
            )
        if any(
            buffer.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
            for tensor in tensors
        ):
            raise ValueError("MoE output buffers must not alias inputs")
    if out.untyped_storage().data_ptr() == intermediate.untyped_storage().data_ptr():
        raise ValueError("MoE output buffers must not alias each other")
    out.zero_()
    flydsl_a16w4_gemm1(
        a_bf16=hidden_states,
        w1_u8=w1,
        w1_scale_u8=w1_scale,
        sorted_expert_ids=sorted_experts,
        cumsum_tensor=cumsum,
        m_indices=sorted_ids,
        inter_sorted_bf16=intermediate,
        n_tokens=token_num,
        NE=experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        tile_m=tiles.block_m,
        tile_n=tiles.stage1_n,
        tile_k=tiles.stage1_k,
        k_wave=tiles.stage1_k_wave,
        prefetch=tiles.stage1_prefetch,
        act="silu_clamped",
        activation_bf16=activation_bf16,
        swiglu_limit=swiglu_limit,
    )
    return flydsl_a16w4_gemm2(
        inter_sorted_bf16=intermediate,
        w2_u8=w2,
        w2_scale_u8=w2_scale,
        sorted_expert_ids=sorted_experts,
        cumsum_tensor=cumsum,
        sorted_token_ids=sorted_ids,
        sorted_weights=sorted_weights,
        flat_out=out,
        M_logical=token_num,
        max_sorted=sorted_size,
        NE=experts,
        D_HIDDEN=model_dim,
        D_INTER=inter_dim,
        topk=topk,
        tile_m=tiles.block_m,
        tile_n=tiles.stage2_n,
        tile_k=tiles.stage2_k,
        reuse_lds=tiles.reuse_lds,
    )
