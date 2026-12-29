# SPDX-License-Identifier: MIT
"""Local MXFP4 MoE with per-row FNUZ activations on gfx942.

The two FP8 MFMA specializations build on MHYangAMD's ROCm/aiter#7153.
Here the weights own the metadata, including exact zeros and K32 exponents.
"""

import math
from typing import NamedTuple

import torch

from aiter.aot.flydsl.call_warm_up import HOST_CONTEXT, replayed_entry
from aiter.jit.utils.chip_info import get_gfx_runtime, get_num_xcds
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.enum import ActivationType
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
)
from aiter.ops.flydsl.moe_common import (
    MXFP4Projection as Projection,
)
from aiter.ops.moe_limits import activation_clamp
from aiter.ops.quant import dynamic_per_token_scaled_quant

from .moe_mxfp4_config import Compact, select_config
from .moe_mxfp4_decode import _decode

_ACTIVATIONS = {
    "silu": ActivationType.Silu,
    "swiglu": ActivationType.Swiglu,
    "situv2": ActivationType.Situv2,
}


class MXFP4MoE(NamedTuple):
    """Pass these two projections as w1 and w2 to fused_moe on gfx942."""

    w13: Projection
    w2: Projection


def _prepare(
    w: torch.Tensor, s: torch.Tensor, standard: bool, interleaved: bool = False
) -> Projection:
    from .kernels.moe_mxfp4_pack import build_exponents, build_mxfp4_pack
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    e, n, k2 = w.shape
    g = k2 // 16
    if s.data_ptr() % 8:
        s = s.clone()
    base = s.new_empty((e, n // 16, (g + 7) // 8, 16, 4))
    ref = s.new_empty((e, n))
    spans = torch.empty_like(ref)
    _run_compiled(
        build_exponents.lazy(g, standard, n // 32 if interleaved else 0),
        s.data_ptr(),
        base.data_ptr(),
        ref.data_ptr(),
        spans.data_ptr(),
        e * n,
        torch.cuda.current_stream(),
    )
    span = spans.amax().item()
    if span > 14:
        raise ValueError("need finite E8M0 and a per-row span <= 14")
    # The pack kernel uses 128-bit loads even on contiguous sliced input.
    if w.data_ptr() % 16:
        w = w.clone()
    clean = torch.empty_like(w)
    _run_compiled(
        build_mxfp4_pack.lazy(n, g, standard, interleaved),
        ptr_arg(w),
        ptr_arg(clean),
        e,
        torch.cuda.current_stream(),
    )
    return Projection(clean, base, ref, span > 11)


def prepare_mxfp4_moe(
    w13: torch.Tensor,
    scale13: torch.Tensor,
    w2: torch.Tensor,
    scale2: torch.Tensor,
    *,
    preshuffled: bool = False,
    gate_up_interleave: bool = False,
) -> MXFP4MoE:
    """Prepare private uint8 tensors before capture. Keep the result alive.

    Input is logical [E, N, K/2] packed low nibble first with [E, N, K/32]
    E8M0 bytes. H must be a multiple of 256. Logical I can be any
    multiple of 32. The loader zero-pads I to a multiple of 128,
    which is required on entry for A16W4 preshuffled weights.
    Gate rows precede up rows. With preshuffled=True use
    shuffle_weight_a16w4(w, 16, gu) and shuffle_scale_a16w4(s.flatten(0, 1), E, gu).
    For W13 set gate_up_interleave to the same gu, for W2 gu must be False.
    The prepared layout is always separated, even for A16W4 GUGU input.
    Tensor views can lose layout tags. Pass both flags to match the actual layout.
    Requires finite E8M0 with max - min <= 14 in every output row. These
    tensors are a snapshot. Prepare again after updating weights or scales,
    and recapture graphs that reference the previous buffers.
    """
    if not w13.is_cuda or get_gfx_runtime() != "gfx942":
        raise NotImplementedError("FP8 MXFP4 MoE requires gfx942")
    if w13.device.index != torch.cuda.current_device():
        raise ValueError("make the weight device current before packing")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare MXFP4 weights before graph capture")
    if not isinstance(preshuffled, bool):
        raise TypeError("preshuffled must be a bool")
    if not isinstance(gate_up_interleave, bool):
        raise TypeError("gate_up_interleave must be a bool")
    if gate_up_interleave and not preshuffled:
        raise ValueError("A16W4 GUGU requires preshuffled=True")
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("expected rank-three packed weights")
    e, h, i2 = w2.shape
    if (
        not e
        or not h
        or not i2
        or h % 256
        or i2 % 16
        or w13.shape != (e, 4 * i2, h // 2)
    ):
        raise ValueError("require paired MXFP4 weights with H % 256 = I % 32 = 0")
    pad = -(2 * i2) % 128
    if pad and preshuffled:
        raise ValueError("A16W4 preshuffled weights require I % 128 = 0")
    padded = 2 * i2 + pad
    if max(h * padded, e * h * padded // 16) >= (1 << 31):
        raise ValueError("per-expert weights or scale array exceeds signed offsets")
    for w, s, gu in ((w13, scale13, gate_up_interleave), (w2, scale2, False)):
        if any(
            t.device != w13.device or not t.is_contiguous() or t.dtype != torch.uint8
            for t in (w, s)
        ):
            raise ValueError(
                "expected contiguous uint8 weights and scales on one device"
            )
        if any(getattr(t, "gate_up_interleave", gu) != gu for t in (w, s)):
            raise ValueError("A16W4 GUGU flag disagrees with the weight or scale")
        if not preshuffled and (
            getattr(w, "is_shuffled", False) or hasattr(s, "gate_up_interleave")
        ):
            raise ValueError("pass preshuffled=True for A16W4 preshuffled inputs")
        if preshuffled and getattr(w, "aiter_shuffle_layout", (16, 16)) != (16, 16):
            raise ValueError("expected the N16 A16W4 preshuffle")
        groups = w.shape[2] // 16
        if preshuffled:
            groups = (groups + 7) // 8 * 8
        shape = (e, w.shape[1], groups)
        if s.shape != shape and not (
            preshuffled and s.shape == (e * shape[1], shape[2])
        ):
            raise ValueError("incompatible K32 scales")
    if pad:
        # Pad the two projections separately. A zero gate keeps the
        # extra activations zero for all three supported nonlinearities.
        from torch.nn.functional import pad as extend

        def pad_up(t, fill):
            gu = t.view(e, 2, 2 * i2, t.shape[-1])
            return extend(gu, (0, 0, 0, pad), value=fill).flatten(1, 2)

        w13 = pad_up(w13, 0)
        scale13 = pad_up(scale13, 127)
        w2 = extend(w2, (0, pad // 2))
        # Repeat a real exponent in each W2 row to preserve its range.
        tail = scale2[..., :1].expand(-1, -1, pad // 32)
        scale2 = torch.cat((scale2, tail), dim=-1)
    return MXFP4MoE(
        _prepare(w13, scale13, preshuffled, gate_up_interleave),
        _prepare(w2, scale2, preshuffled),
    )


def _quantize_routed(x, count, ids, tokens, q, scale, stream):
    """Padding rows are masked by the W2 epilogue and need no input."""
    from .kernels.moe_mxfp4_qrow import build_quant_rows
    from .kernels.tensor_shim import _run_compiled

    n, k = x.shape
    _run_compiled(
        build_quant_rows.lazy(k),
        x.data_ptr(),
        q.data_ptr(),
        scale.data_ptr(),
        ids.data_ptr(),
        count.data_ptr(),
        tokens,
        n // 2,
        stream,
    )


def flydsl_mxfp4_moe(
    x: torch.Tensor,
    weights: MXFP4MoE,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    swiglu_limit: float | None = None,
    act: str = "silu",
    situ_beta: float = DEFAULT_SITUV2_BETA,
    situ_linear_beta: float = DEFAULT_SITUV2_LINEAR_BETA,
    expert_mask: torch.Tensor | None = None,
    deterministic: bool = False,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute a BF16 local routed sum. Use prepare_mxfp4_moe before capture.

    topk_ids is int32 [M, k], topk_weights is float32 [M, k] and x is
    BF16 [M, H]. Route IDs lie in [0, global_experts) and are distinct
    within each token. A global int32 mask
    must contain exactly E ones and zeros elsewhere, in global order. The
    E prepared experts must occur in the same order. Keep all inputs contiguous
    and the prepared weights alive until the last graph replay completes.
    A caller-provided output must not overlap any input or prepared tensor.

    As in fused_moe, None or zero means no clamp for SiLU and a limit
    of 7 for SwiGLU. Pass +inf to disable clamping or an explicit positive
    limit (e.g. 10.0 for clamped SiLU). SiTUv2 ignores this argument.
    The default uses BF16 atomics. For batch-invariant results, set
    deterministic=True to fix the K accumulation order and sum contributions
    in slot order. The [M, topk, H] BF16 slots reuse the intermediate
    storage after quantization. Compact calls with up to four tokens
    need separate slots because W2 reads BF16 activations directly.
    For H5120, I2304 and topk=6, M=1 reduces in LDS instead.
    """
    if not isinstance(weights, MXFP4MoE):
        raise TypeError("pass the result of prepare_mxfp4_moe")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be a bool")
    activation = _ACTIVATIONS.get(act)
    if activation is None:
        raise ValueError(f"unsupported activation: {act}")
    provided = output is not None
    if not provided:
        output = torch.empty_like(x)
    _flydsl_mxfp4_moe(
        x,
        *weights.w13,
        *weights.w2,
        topk_ids,
        topk_weights,
        output,
        output_provided=provided,
        swiglu_limit=activation_clamp(activation, swiglu_limit) or math.inf,
        act=act,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        expert_mask=expert_mask,
        deterministic=deterministic,
    )
    return output


@torch_compile_guard(
    mutates_args=["output"], gen_fake=lambda *args, **kwargs: None, direct_eager=True
)
@replayed_entry(
    "flydsl_mxfp4_moe",
    tokens=("x", "topk_ids", "topk_weights", "output"),
    context=HOST_CONTEXT,
    edges=f"{__package__}.moe_mxfp4_config:_tile_edges",
    archs=("gfx942",),
)
def _flydsl_mxfp4_moe(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    up_base: torch.Tensor,
    up_ref: torch.Tensor,
    up_subnormals: bool,
    down_weight: torch.Tensor,
    down_base: torch.Tensor,
    down_ref: torch.Tensor,
    down_subnormals: bool,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    swiglu_limit: float,
    output_provided: bool = True,
    act: str = "silu",
    situ_beta: float = DEFAULT_SITUV2_BETA,
    situ_linear_beta: float = DEFAULT_SITUV2_LINEAR_BETA,
    expert_mask: torch.Tensor | None = None,
    deterministic: bool = False,
) -> None:
    """Write the BF16 local expert sum. Routing IDs refer to global experts."""
    from .kernels.tensor_shim import current_stream_arg

    w1 = Projection(up_weight, up_base, up_ref, up_subnormals)
    w2 = Projection(down_weight, down_base, down_ref, down_subnormals)
    if not x.is_cuda or get_gfx_runtime() != "gfx942":
        raise NotImplementedError("FP8 MXFP4 MoE requires gfx942")
    if x.device.index != torch.cuda.current_device():
        raise ValueError("make the input device current before launching")
    if act not in ("silu", "swiglu", "situv2"):
        raise ValueError("expected silu, swiglu or situv2")
    if act == "situv2" and any(
        not (v > 0 and math.isfinite(v)) for v in (situ_beta, situ_linear_beta)
    ):
        raise ValueError("SiTUv2 beta and linear_beta must be finite and positive")
    if w2.weight.ndim != 3:
        raise ValueError("invalid packed W2")
    e, h, i2 = w2.weight.shape
    if not e or not h or not i2 or h % 256 or i2 % 64:
        raise ValueError("invalid packed projection dimensions")
    for proj, n, k in ((w1, 4 * i2, h), (w2, h, 2 * i2)):
        if (
            proj.weight.shape != (e, n, k // 2)
            or proj.ref.shape != (e, n)
            or proj.base.shape != (e, n // 16, (k + 255) // 256, 16, 4)
            or proj.weight.dtype != torch.uint8
            or proj.base.dtype != torch.uint8
            or proj.ref.dtype != torch.uint8
            or not isinstance(proj.subnormals, bool)
        ):
            raise ValueError("incompatible prepared weight or scale metadata")
    i = 2 * i2
    if (
        x.ndim != 2
        or x.shape[1] != h
        or x.dtype != torch.bfloat16
        or not swiglu_limit > 0
    ):
        raise ValueError("expected BF16 hidden states and a positive SwiGLU limit")
    m = x.shape[0]
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != m
        or topk_ids.dtype != torch.int32
        or topk_weights.shape != topk_ids.shape
        or topk_weights.dtype != torch.float32
    ):
        raise ValueError("expected int32 IDs and float32 weights of shape [M, topk]")
    k = topk_ids.shape[1]
    ne = e if expert_mask is None else expert_mask.numel()
    if expert_mask is not None and (
        expert_mask.shape != (ne,) or expert_mask.dtype != torch.int32 or ne < e
    ):
        raise ValueError("expected an int32 vector of global expert flags")
    if not 0 < k <= min(255, ne) or not 0 < m < 2**24:
        raise ValueError("invalid M or top-k")
    device = x.device
    inputs = (x, topk_ids, topk_weights, expert_mask, *w1[:3], *w2[:3])
    for t in inputs:
        if t is not None and (t.device != device or not t.is_contiguous()):
            raise ValueError("all buffers must be contiguous and on the input device")
    if output_provided:
        from aiter.moev2.execute.output import _validate_output_buffer_metadata
        from aiter.presorted_moe import bytes_overlap

        _validate_output_buffer_metadata(output, x.shape, x.dtype, device)
        if any(bytes_overlap(output, t) for t in inputs if t is not None):
            raise RuntimeError("output overlaps a W4A8 MoE input")
    # Sorting zeroes output with vector stores. Preserve the public contract
    # for a contiguous but unaligned slice via a private aligned buffer.
    out = output if output.data_ptr() % 16 == 0 else torch.empty_like(x)
    # Use the caller's current stream for this invocation only.
    stream = current_stream_arg(device)
    num_xcds = get_num_xcds(device_index=device.index)
    config = select_config(
        m, h, i, ne, e, k, act, expert_mask is not None, deterministic
    )
    if isinstance(config, Compact):
        _decode(
            config.stop,
            x,
            topk_ids,
            topk_weights,
            expert_mask,
            w1,
            w2,
            m,
            e,
            stream,
            num_xcds,
            swiglu_limit,
            deterministic,
            out,
            h,
            i,
            ne,
            k,
            act,
            situ_beta if act == "situv2" else 1.0,
            situ_linear_beta if act == "situv2" else 1.0,
        )
        if out is not output:
            output.copy_(out)
        return

    from aiter.fused_moe import moe_sorting

    from .kernels.moe_2stage_a16wmix import flydsl_a16w4_gemm1, flydsl_a16w4_gemm2

    bm = config.block
    # Each touched local expert needs at most bm - 1 padding rows.
    routes = m * k
    if deterministic and routes * h * 2 >= 2**32:
        raise ValueError("per-slot buffer exceeds 32-bit offsets")
    max_blocks = (routes + min(e, routes) * (bm - 1)) // bm
    max_rows = max_blocks * bm
    if max(m * h * 2, max_rows * i * 2) >= 2**32:
        raise ValueError("activation or intermediate exceeds 32-bit buffer offsets")
    a, b, c, d, sorted_out = moe_sorting(
        topk_ids,
        topk_weights,
        ne,
        h,
        x.dtype,
        bm,
        expert_mask=expert_mask,
        accumulate=not deterministic,
        output=out if not deterministic else None,
    )
    if not deterministic:
        out = sorted_out
    # Bound the grid and scratch without reading back the device count.
    if c.numel() > max_blocks:
        c = c[:max_blocks]
    sorted_size = c.numel() * bm
    # The two quantizations never overlap on the invocation stream. The
    # BF16 intermediate is dead after Q2, before any slot is written.
    q = x.new_empty(max(m * h, sorted_size * i), dtype=torch.float8_e4m3fnuz)
    scales = x.new_empty((max(m, sorted_size), 1), dtype=torch.float32)
    xq, xs = q[: m * h].view(m, h), scales[:m]
    if config.skip_remote:
        # Skip Q1 rows that cannot reach a local expert on this shard.
        from .kernels.moe_mxfp4_qrow import build_quant_rows
        from .kernels.tensor_shim import _run_compiled

        _run_compiled(
            build_quant_rows.lazy(h, False, (ne, k)),
            x.data_ptr(),
            xq.data_ptr(),
            xs.data_ptr(),
            topk_ids.data_ptr(),
            expert_mask.data_ptr(),
            m,
            m,
            stream,
        )
    else:
        dynamic_per_token_scaled_quant(xq, x, xs)
    scratch = x.new_empty(max(sorted_size * i, routes * h if deterministic else 0))
    z = scratch[: sorted_size * i].view(sorted_size, i)
    common = {
        "sorted_expert_ids": c,
        "cumsum_tensor": d,
        "NE": e,
        "D_HIDDEN": h,
        "D_INTER": i,
        "topk": k,
        "tile_m": bm,
        "num_xcds": num_xcds,
        "stream": stream,
        "a_dtype": "fp8",
        "row_mode": "sorted",
    }
    flydsl_a16w4_gemm1(
        a_bf16=xq,
        a_scale=xs,
        w1_u8=w1.weight,
        w1_scale_u8=w1.base,
        w1_sref=w1.ref,
        fp8_subnormals=w1.subnormals,
        inter_sorted_bf16=z,
        m_indices=a,
        n_tokens=m,
        act="silu_clamped" if act == "silu" else act,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        **config.w13._asdict(),
        **common,
    )
    zq, zs = q[: sorted_size * i].view(sorted_size, i), scales[:sorted_size]
    if config.quantize_routed:
        _quantize_routed(z, d, a, m, zq, zs, stream)
    else:
        dynamic_per_token_scaled_quant(zq, z, zs, num_rows=d)
    slots = scratch[: routes * h].view(routes, h) if deterministic else out
    flydsl_a16w4_gemm2(
        inter_sorted_bf16=zq,
        a_scale=zs,
        w2_u8=w2.weight,
        w2_scale_u8=w2.base,
        w2_sref=w2.ref,
        fp8_subnormals=w2.subnormals,
        sorted_token_ids=a,
        sorted_weights=b,
        flat_out=slots,
        epilog="reduce" if deterministic else "atomic",
        M_logical=m,
        max_sorted=sorted_size,
        **config.w2._asdict(),
        **common,
    )
    if deterministic:
        from .moe_kernels import _run_moe_reduction

        _run_moe_reduction(
            slots,
            out,
            m,
            k,
            h,
            expert_mask,
            topk_ids,
            stream=stream,
            streaming_loads=True,
        )
    if out is not output:
        output.copy_(out)
