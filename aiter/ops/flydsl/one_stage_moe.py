# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host entry point for completion-bytemap gfx1250 MoE GEMM1 + GEMM2."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .kernels.one_stage_moe_gfx1250.config import OneStageMoeConfig
from .kernels.tensor_shim import _run_compiled, ptr_arg


def _run_one_stage(
    out: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    a1_scale: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a2: torch.Tensor,
    a2_scale: torch.Tensor,
    psum: torch.Tensor,
    *,
    config: OneStageMoeConfig,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    swiglu_limit: float = 7.0,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    stream: torch.cuda.Stream | None = None,
    ep_context=None,
    ep_rowmap=None,
) -> torch.Tensor:
    """Run both grouped GEMMs in one launch, preserving existing MX layouts.

    Args:
        out: Contiguous grouped output, with model hidden dimension last.
        a1: Routed MXFP4/MXFP8 input payload in the existing TDM layout.
        w1: Preshuffled paired gate/up MXFP4 weights.
        w2: Preshuffled down-projection MXFP4 weights.
        a1_scale: Preshuffled input E8M0 scales for stage1's M-repeat.
        w1_scale: Preshuffled stage1 weight scales.
        w2_scale: Preshuffled stage2 weight scales.
        a2: Dedicated intermediate payload scratch, written by stage1.
        a2_scale: Dedicated intermediate E8M0 scale scratch.
        psum: Int32 expert ends. Expert starts must be aligned to tile_m,
            following grouped_moe_gfx1250's contiguous-M routing contract.
        config: Validated tile, worker, layout, and activation configuration.
        bias1: Optional bias matching config.bias1_mode.
        bias2: Optional bias matching config.bias2_mode.
        swiglu_limit: Existing stage1 activation clamp parameter.
        situ_beta: Positive SiTUv2 beta.
        situ_linear_beta: Positive SiTUv2 linear beta.
        stream: Stream on out's device; defaults to its current stream.

    Returns:
        The supplied output tensor. Routing and top-k gather/reduce are external.

    A private bytemap is reset on the launch stream on every call.
    Graph capture includes this reset, so replay cannot reuse stale ready flags.
    The reset precedes the single fused GEMM launch and has a separate cost.
    """
    from .kernels.one_stage_moe_gfx1250.kernel import make_one_stage_moe

    if out.ndim < 2 or out.shape[-1] != config.hidden:
        raise ValueError("out must have the model hidden dimension last")
    capacity = out.numel() // config.hidden
    if capacity <= 0 or capacity % config.stage1.tile_m:
        raise ValueError("output capacity must contain complete M tiles")
    out_dtype = torch.float16 if config.out_is_f16 else torch.bfloat16
    if out.dtype != out_dtype:
        raise ValueError(f"out must have dtype {out_dtype}")
    if psum.dtype != torch.int32 or psum.numel() != config.experts:
        raise ValueError("psum must contain one int32 end per expert")
    pack = 2 if config.a_is_fp4 else 1
    sizes = (
        ("a1", a1, capacity * config.hidden // pack),
        ("w1", w1, config.experts * config.intermediate * config.hidden),
        ("w2", w2, config.experts * config.hidden * config.intermediate // 2),
        ("a1_scale", a1_scale, capacity * config.hidden // 32),
        (
            "w1_scale",
            w1_scale,
            config.experts * 2 * config.intermediate * config.hidden // 32,
        ),
        (
            "w2_scale",
            w2_scale,
            config.experts * config.hidden * config.intermediate // 32,
        ),
        ("a2", a2, capacity * config.intermediate // pack),
        ("a2_scale", a2_scale, capacity * config.intermediate // 32),
    )
    tensors = [("out", out), ("psum", psum)]
    for name, tensor, required_bytes in sizes:
        if tensor.numel() * tensor.element_size() < required_bytes:
            raise ValueError(f"{name} needs at least {required_bytes} bytes")
        tensors.append((name, tensor))
    bias_dtypes = {1: torch.bfloat16, 2: torch.float32, 3: torch.float16}
    for name, bias, mode, width in (
        ("bias1", bias1, config.bias1_mode, 2 * config.intermediate),
        ("bias2", bias2, config.bias2_mode, config.hidden),
    ):
        if mode == 0:
            if bias is not None:
                raise ValueError(f"{name} is present but its bias mode is zero")
        elif bias is None or bias.dtype != bias_dtypes[mode]:
            raise ValueError(f"{name} does not match its configured bias mode")
        else:
            if bias.numel() != config.experts * width:
                raise ValueError(f"{name} must have one row per expert")
            tensors.append((name, bias))
    for name, tensor in tensors:
        if not tensor.is_cuda or tensor.device != out.device:
            raise ValueError(f"{name} must be on the same GPU as out")
        row_stride = {
            "a1": config.a_row_stride_bytes,
            "a1_scale": config.a_scale_row_stride_bytes,
        }.get(name, 0)
        if row_stride:
            if (
                tensor.ndim < 2
                or tensor.stride(-1) != 1
                or tensor.stride(-2) * tensor.element_size() != row_stride
            ):
                raise ValueError(f"{name} must match its configured wire stride")
        elif not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        if tensor.data_ptr() % 4:
            raise ValueError(f"{name} must have a four-byte-aligned base")
    if config.activation == 3 and (situ_beta <= 0 or situ_linear_beta <= 0):
        raise ValueError("SiTUv2 beta parameters must be positive")
    properties = torch.cuda.get_device_properties(out.device)
    arch = getattr(properties, "gcnArchName", "unknown").split(":")[0]
    if arch != "gfx1250":
        raise ValueError(f"one-stage MoE requires gfx1250, got {arch}")
    if stream is None:
        stream = torch.cuda.current_stream(out.device)
    if stream.device != out.device:
        raise ValueError("stream must be on the same GPU as out")
    workers = config.workers or properties.multi_processor_count
    workspace_words = config.workspace_words(capacity, workers)
    with torch.cuda.device(out.device), torch.cuda.stream(stream):
        # Allocate on the execution stream so the caching allocator tracks the
        # asynchronous launch. Never cache this state across concurrent calls.
        workspace = torch.zeros(workspace_words, dtype=torch.int32, device=out.device)
        args = (
            *(
                ptr_arg(tensor, fx.Int32)
                for tensor in (
                    out,
                    a1,
                    w1,
                    w2,
                    a1_scale,
                    w1_scale,
                    w2_scale,
                    a2,
                    a2_scale,
                    psum,
                    bias1 if bias1 is not None else a1,
                    bias2 if bias2 is not None else a1,
                    workspace,
                )
            ),
            workers,
            capacity,
            float(swiglu_limit),
            float(situ_beta),
            float(situ_linear_beta),
            stream,
        )
        if ep_context is not None:
            ep = ep_context.config
            if config.overlap_output_store:
                raise ValueError("EP does not support deferred output stores")
            if config.out_is_f16:
                raise ValueError("EP combine requires BF16 routed output")
            if ep.slot_stride_bytes < config.hidden * 2:
                raise ValueError("BF16 combine slot is smaller than the hidden width")
            if ep_rowmap is None or ep_rowmap.dtype != torch.int32:
                raise ValueError("EP requires an int32 scatter row map")
            flags = torch.zeros(
                ep.workspace_words(workers), dtype=torch.int32, device=out.device
            )
            shared = ep_context.shared
            shared_buffers = (
                (
                    shared.x,
                    shared.w1,
                    shared.w2,
                    shared.x_scale,
                    shared.w1_scale,
                    shared.w2_scale,
                    shared.a2,
                    shared.a2_scale,
                    shared.output,
                )
                if shared is not None
                else (out,) * 9
            )
            extra = (
                ep_rowmap,
                flags,
                ep_context.combine_input,
                ep_context.output,
                ep_context.phase,
                *shared_buffers,
            )
            if any(t.device != out.device or not t.is_contiguous() for t in extra):
                raise ValueError("EP buffers must be contiguous and on out's GPU")
            args = (*args[:-1], *(ptr_arg(t, fx.Int32) for t in extra), args[-1])
            launcher = make_one_stage_moe(config, ep)
        else:
            launcher = make_one_stage_moe(config)
        if getattr(launcher, "_cf", None) is None:
            # _run_compiled normally launches while compiling. Residency must
            # be checked before the first launch, not after a possible deadlock.
            # The pinned FlyDSL compile API suppresses execution when all
            # device pointers are null placeholders. No live pointer may leak
            # into this call: a live pointer permits an initial launch.
            compile_args = tuple(
                (
                    flyc.from_c_void_p(fx.Int32, 0)
                    if index < 13 or 18 <= index < len(args) - 1
                    else value
                )
                for index, value in enumerate(args)
            )
            launcher._cf = flyc.compile(launcher, *compile_args)
        limits = getattr(launcher, "_resident_limits", {})
        if out.device not in limits:
            limits[out.device] = (
                launcher._cf.max_blocks_per_cu() * properties.multi_processor_count
            )
            launcher._resident_limits = limits
        if workers > limits[out.device]:
            raise ValueError(
                f"static one-stage workers={workers} exceeds compiled residency "
                f"limit={limits[out.device]}; use a smaller worker pool"
            )
        _run_compiled(launcher, *args)
    return out


def flydsl_one_stage_moe(
    out: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    a1_scale: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    a2: torch.Tensor,
    a2_scale: torch.Tensor,
    psum: torch.Tensor,
    *,
    config: OneStageMoeConfig,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
    swiglu_limit: float = 7.0,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    stream: torch.cuda.Stream | None = None,
) -> torch.Tensor:
    """Run routed GEMM1/GEMM2 on one GPU, with no communication dependency."""
    return _run_one_stage(
        out,
        a1,
        w1,
        w2,
        a1_scale,
        w1_scale,
        w2_scale,
        a2,
        a2_scale,
        psum,
        config=config,
        bias1=bias1,
        bias2=bias2,
        swiglu_limit=swiglu_limit,
        situ_beta=situ_beta,
        situ_linear_beta=situ_linear_beta,
        stream=stream,
    )


def flydsl_one_stage_moe_ep(*args, ep_context, ep_rowmap, **kwargs):
    """Run routed GEMMs, P2P scatter, sync, shared FFN and combine in one kernel.

    The caller completes dispatch first and owns the communication arena and
    phase counter. Do not run a second combine after this entry point.
    """
    _run_one_stage(*args, ep_context=ep_context, ep_rowmap=ep_rowmap, **kwargs)
    return ep_context.output
