# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Warm the grouped GEMMs using the live process's arena, without dispatch."""

import torch

from aiter import dtypes, logger
from aiter.aot.flydsl import call_warm_up
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.moev2.policy import resolve_activation_dtype

from ..... import grouped_moe_gfx1250 as grouped
from ....tensor_shim import preload_launches
from .stages.base import BatchLayout, ExpertGrouping, Routing, _DispatchBatch


def recv_bounds(config):
    """Represent every interval on which the grouped tile selection is fixed."""
    cap = int(config.max_recv)
    from aiter.aot.flydsl.call_replay import token_points

    edges = set()
    if config.stage1_fused:
        from .compact_plan import compact_plan_blocks
        from .s1f_ctl import s1f_max_recv, s1f_prefill_min_recv

        edges.add(s1f_max_recv(config.world_size, config.topk))
        edges.add(s1f_prefill_min_recv(config))
        # LDS can raise the alignment each time the plan needs more blocks.
        previous = None
        for n in range(1, config.max_tokens_per_rank + 1):
            blocks = compact_plan_blocks(n * config.topk)
            if blocks != previous:
                edges.add(n)
                previous = blocks
    else:
        from aiter.jit.utils.chip_info import get_cu_num

        edges.update(
            grouped.grouped_token_edges(config.topk, config.hidden_dim, get_cu_num())
        )
    # A grouped CSV row can split a power-of-two bucket anywhere, including
    # consecutive rows that a fixed sampling stride would miss entirely.
    for row in grouped._load_grouped_config_rows():
        try:
            edges.add(int(float(row["token"])))
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
    edges.add(cap)  # a non-power-of-two capacity
    return [n for n in token_points(None, cap, extra_edges=edges) if n]


def _batch(config, dispatch, bound):
    """Meta views with the same layout choices as the two dispatch stages."""
    rows = tokens = bound
    layout = BatchLayout.TOKEN_MAJOR
    grouping = None
    if config.stage1_fused:
        layout = BatchLayout.EXPERT_GROUPED
        step = dispatch.step_geometry(bound)
        rows, tokens = step.rows, 1
        grouping = ExpertGrouping(
            masked_m=torch.empty(
                config.experts_per_rank, dtype=torch.int32, device="meta"
            ),
            psum=torch.empty(config.experts_per_rank, dtype=torch.int32, device="meta"),
            ep_rowmap=torch.empty((rows + 1, 2), dtype=torch.int32, device="meta"),
            wire_row_stride=dispatch.compact.wire_row,
            recv_bound=bound,
            align_m=step.align_m,
            rows=rows,
            # Always include the ordinary GEMM1 fallback. Fused GEMM1 has
            # its own collective warm-up, which must never be called here.
            row_gather=True,
        )
    dtype = config.dispatch_wire_spec.recv_dtype
    width = config.dispatch_token_nbytes // dtype.itemsize
    return _DispatchBatch(
        x=torch.empty((rows, width), dtype=dtype, device="meta"),
        topk_weights=torch.empty(
            (tokens, config.topk), device="meta", dtype=torch.float32
        ),
        topk_ids=torch.empty((tokens, config.topk), device="meta", dtype=torch.int32),
        scales=(
            torch.empty(
                (rows, config.dispatch_scale_nbytes), dtype=torch.uint8, device="meta"
            )
            if config.is_quant_dispatch_wire
            else None
        ),
        num_local_tokens=(
            None if grouping else torch.empty(1, dtype=torch.int32, device="meta")
        ),
        routing=Routing(1, torch.empty(1, dtype=torch.int32, device="meta")),
        layout=layout,
        grouping=grouping,
    )


def _preload(mega, biases):
    config, ep = mega._config, mega._ep
    keys = mega._gemm_keys()
    # The GEMM launcher takes pointers. No device allocation, data movement
    # or communicator operation is needed to select and compile its kernels.
    weight = torch.empty(4, dtype=torch.uint8, device="meta")
    mask = torch.empty(config.geometry.experts, dtype=torch.int32, device="meta")
    with call_warm_up.not_a_launch(), preload_launches():
        for bound in recv_bounds(config):
            batch = _batch(config, ep._dispatch, bound)
            q = keys["quant_dtype_a"]
            if q is None:
                q = resolve_activation_dtype(
                    keys["quant_type"],
                    dtypes.fp4x2,
                    activation=keys["activation"],
                    gate_mode=keys["gate_mode"],
                    M=bound,
                    hidden_dtype=batch.x.dtype,
                    gfx=get_gfx_runtime(),
                )
            for bits in config.combine_quant_bit_modes:
                target = ep.prepare(batch, bits)
                scatter = target.scatter
                norm = scatter is not None and scatter.post_norm_combine
                result = grouped.grouped_gemm_gfx1250_a8w4(
                    batch.x,
                    weight,
                    weight,
                    batch.topk_weights,
                    batch.topk_ids,
                    E=config.experts_per_rank,
                    model_dim=config.hidden_dim,
                    inter_dim=config.geometry.inter_dim,
                    dtype=keys["dtype"],
                    activation=keys["activation"],
                    quant_type=keys["quant_type"],
                    q_dtype_a=q,
                    q_dtype_w=dtypes.fp4x2,
                    isG1U1=True,
                    doweight_stage1=False,
                    w1_scale=weight,
                    w2_scale=weight,
                    expert_mask=mask,
                    hidden_pad=config.recipe.compute.hidden_pad,
                    intermediate_pad=config.recipe.compute.intermediate_pad,
                    swiglu_limit=config.recipe.compute.swiglu_limit,
                    bias1=biases[0],
                    bias2=biases[1],
                    num_local_tokens=batch.num_local_tokens,
                    a1_scale=batch.scales,
                    stage2_scatter=scatter,
                    dispatch_context=target.dispatch_context,
                    post_gemm2_rms_weight=weight if norm else None,
                )
                if result is None:
                    raise RuntimeError(f"grouped GEMM declined recv bound {bound}")


def try_preload(what: str, fn, *args) -> bool:
    """Run an optional in-process preload. A failure is logged once and its
    kernels compile at their first launch, as without the preload; under
    ``AITER_FLYDSL_AOT_STRICT=1`` it raises. Strict is a check for one
    process: a rank that raises leaves the other EP ranks waiting in their
    next collective."""
    try:
        fn(*args)
    except Exception:
        if call_warm_up.strict():
            raise
        if call_warm_up._first("preload", what):
            logger.warning(
                f"[FlyDSL AOT] {what}: the in-process warm-up failed; its "
                "kernels compile at their first launch",
                exc_info=True,
            )
        return False
    return True


def warm_up(mega) -> None:
    """Compile, at construction, the grouped GEMMs every recv bound and
    combine width can launch and, with stage-1 fusion, its launchers: they
    take this process's arena, so no replay process remakes them. The
    dispatch, combine and plan launchers are compiled as the stages are
    made. Without a bias: the bias dtypes are first known at a forward, and
    a biased call compiles its GEMMs at its first (eager) launch, as before.
    Nothing here communicates or launches."""
    if not call_warm_up._enabled() or torch.cuda.is_current_stream_capturing():
        return
    g = mega.geometry
    what = (
        f"MegaMoEGfx1250(world_size={g.world_size}, hidden={g.model_dim}, "
        f"inter={g.inter_dim}, experts={g.experts}, topk={g.topk}, "
        f"max_tokens_per_rank={g.max_tokens_per_rank})"
    )

    def build():
        _preload(mega, (None, None))
        if mega._config.stage1_fused:
            mega._ep._dispatch.fusion.preload()

    try_preload(what, build)
