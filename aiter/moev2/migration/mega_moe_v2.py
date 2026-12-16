# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `mega_moe_v2`: `MegaMoEV2.forward` and `forward_prequant` (gfx950, EP).

The plan is one segment, `mega_moe_v2`, over the instance: `forward` runs its steps in
legacy's order (the call's route, the shared expert's handling, the launch stream,
then the route's runtime or the staged steps), with the instance's own kernels and
bundle entries. `claims`: a gfx950 device; elsewhere the call stays legacy.

`MegaMoEV2Template` serves the segment to `MoeEngine` with one instance (staged, as
legacy's constructor and vLLM build it, or routed) and a caller's per-layer handling:
the shared-expert route, then the layer's weights bound, then the forward with the
bucket's `max_tokens` (routed only).
"""

import functools
from dataclasses import dataclass, replace

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .. import paths
from ..dispatch.plan import MoePlan, SegmentChoice
from ..engine import BucketPlan, MoeWeights, PlanSource, _canonical, _weights_signature
from ..segments.mega_moe_v2 import (
    MegaMoEV2Segment,
    MegaV2Spec,
    _config,
    _mega,
    _num_cu,
    structure,
)

NAME = "mega_moe_v2"


def _supported_device() -> bool:
    """MegaMoEV2's GEMMs use CDNA4 MFMA_Scale: gfx950 only."""
    return get_gfx_runtime() == "gfx950"


def claims(call) -> bool:
    return _supported_device()


def _torch_stream(stream):
    from aiter.ops.flydsl.kernels.tensor_shim import torch_stream

    return torch_stream(stream)


def forward(segment: MegaMoEV2Segment, call):
    """`MegaMoEV2.forward` (or `forward_prequant`) over the segment, in its order
    (`call`: the hook's arguments by name)."""
    call = {**call, "max_tokens": segment.call_max_tokens(call["max_tokens"])}
    if call["prequant"]:
        return _forward_prequant(segment, call)
    route = segment.route(int(call["x"].shape[0]), call["max_tokens"])
    if call["shared_in"] is not None:
        return _forward_shared(segment, route, call)
    return _forward_route(segment, route, call, call["stream"])


def _forward_shared(segment, route, call):
    """The shared expert in the route's kernel where it takes it, else its dense rows
    added to the routed ones; every launch on the call's stream."""
    cfg = _config()
    x, wts, ids, shared_in = call["x"], call["wts"], call["topk_ids"], call["shared_in"]
    slice_output = call["slice_output"]
    rows = int(x.shape[0])
    kind, capacity = route
    fused = _mega().v41_shared_enabled()
    with torch.cuda.stream(_torch_stream(call["stream"])):
        if fused and kind == cfg.ROUTE_SMALL_M:
            runtime = segment.small_m(capacity)
            if runtime.shared_in_ready(rows, shared_in):
                return runtime.forward(
                    x, wts, ids, slice_output=slice_output, shared_in=shared_in
                )
        elif (
            fused
            and kind == cfg.ROUTE_LARGE_M
            and slice_output
            and (call["max_tokens"] is None or call["max_tokens"] <= capacity)
            and segment.large_m().shared_in_ready(rows, shared_in)
        ):
            return segment.large_m().forward(
                x,
                wts,
                ids,
                slice_output=True,
                max_tokens=call["max_tokens"],
                shared_in=shared_in,
            )
        shared = shared_in.dense() if rows else None
        out = _forward_route(segment, route, call, None)
        if shared is not None:
            out[:rows].add_(shared)
        return out


def _forward_route(segment, route, call, stream):
    if stream is None:
        return _launch_route(segment, route, call, torch.cuda.current_stream())
    launch_stream = _torch_stream(stream)
    with torch.cuda.stream(launch_stream):
        return _launch_route(segment, route, call, launch_stream)


def _launch_route(segment, route, call, stream):
    """The route's launches on `stream` (the current torch stream)."""
    cfg = _config()
    x, wts, ids = call["x"], call["wts"], call["topk_ids"]
    slice_output = call["slice_output"]
    kind, capacity = route
    if kind == cfg.ROUTE_LARGE_M:
        return segment.large_m_forward(
            x, wts, ids, slice_output=slice_output, max_tokens=call["max_tokens"]
        )
    if kind == cfg.ROUTE_SMALL_M:
        return segment.small_m(capacity).forward(x, wts, ids, slice_output=slice_output)
    run_tokens = segment.check(x, wts, ids)
    if segment.fixed_slot():
        x_q, scales = segment.quantize(x, run_tokens)
        return _joint(segment, call, x_q, scales, run_tokens, stream)
    config = segment.select(run_tokens)
    x_q, scales = segment.prepare_compact(x, ids, run_tokens, config, stream)
    return _joint(segment, call, x_q, scales, run_tokens, stream, config, True)


def _joint(segment, call, x, scales, run_tokens, stream, config=None, prepared=False):
    """Stage 1 and stage 2 of the staged route; combine skips the -1 slots only when
    the caller says ids may be -1."""
    if config is None:
        config = segment.select(run_tokens)
    ids = call["topk_ids"]
    segment.stage1(x, scales, call["wts"], ids, stream, config, prepared)
    return segment.stage2(
        run_tokens,
        stream,
        call["slice_output"],
        config,
        ids if call["mask_invalid_slots"] else None,
    )


def _forward_prequant(segment, call):
    """`forward_prequant`: the staged or large-input route (no small-input one)."""
    x_q, stream = call["x"], call["stream"]
    run_tokens = int(x_q.shape[0])
    segment.check_prequant(run_tokens)
    kind, _ = segment.route(run_tokens, call["max_tokens"], small_m=False)
    if kind == _config().ROUTE_LARGE_M:
        return segment.large_m_forward(
            x_q,
            call["wts"],
            call["topk_ids"],
            scales=call["scales"],
            stream=stream,
            slice_output=call["slice_output"],
            max_tokens=call["max_tokens"],
        )
    launch_stream = _torch_stream(stream)
    if stream is None:
        return _joint(segment, call, x_q, call["scales"], run_tokens, launch_stream)
    with torch.cuda.stream(launch_stream):
        return _joint(segment, call, x_q, call["scales"], run_tokens, launch_stream)


def run(call):
    return forward(MegaMoEV2Segment.adopt(call["mega"]), call)


# AITER_MOEV2=mega_moe_v2 until its EP8 differential passes and it is asked to graduate.
PATH = paths.Path(NAME, claims, run, entry="mega_v2", tuned_tables=None)
paths.register(PATH)


@dataclass
class MegaMoEV2Template(PlanSource):
    """`MegaMoEV2` for `MoeEngine` (gfx950, EP). `weights`: one layer's weights (the
    constructor needs real ones; each forward binds its own with `bind_weights`, of the
    same shapes and dtypes). `experts` and `topk`: the routed ones; with
    `fuse_shared_expert` each rank has one more local expert (its shared slot, the
    last) and each token one more route, appended by the engine
    (`routing.shared_route`). `max_tokens_per_rank`: the instance's capacity, the
    largest `StepInfo.max_tokens_across_ranks` (a power of two). The other fields are
    the constructor's; `routed` (default False, as the constructor's; todo 2.43)
    builds the small- and large-input routes the layout supports; `large_m_mtpr` caps
    the large-input route (the instance builds the plans' capacity, without a fit).
    `mask_invalid_slots`: the forward argument (None or False: off).

    One instance. A bucket's forwards pass `max_tokens` = the bucket's padded count
    (at most the capacity; legacy's graph-padding bound, the same on every rank), so the
    bucket has one route (`route` in its plan); without `routed`, the staged route. A
    routed EP8 Kimi-K3 instance (a `fused_only` plan) takes no staged route: a bucket
    above its large-input capacity runs as several large-input launches (route
    `large_m:<capacity>`, a new output tensor), and `large_m_mtpr=0` is refused.
    Optional side input `shared_in` (a `SharedExpertInput`; not with
    `fuse_shared_expert`). The result is a view of the route's output buffer, which the
    next forward overwrites (a new tensor where the large-input route adds `shared_in`).
    `capture()` loads the instance's kernels once (legacy's `preload_aot_bundles`, no
    GPU dispatch) and compiles the shared route. The weight layout is the one the AOT
    replay shuffles to (`shuffle_weight_a16w4(16)`); `weight_layout()` does not name it
    yet (4.10). Weights with `bias1` or `bias2` are refused, and counts above
    `max_tokens_per_rank` are not served (`engine.supports`)."""

    weights: MoeWeights
    world_size: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    max_tokens_per_rank: int
    quant: str = "a8w4"
    mega_scheme: str = "fixedslot"
    stage2_p2p_quant: str = "auto"
    swiglu_limit: float = 0.0
    fanout_masks: tuple = ()
    act: str = "silu"
    situ_beta: float = 1.0
    situ_linear_beta: float = 1.0
    small_m_mtprs: tuple | None = None
    routed: bool = False
    large_m_mtpr: int | None = None
    fuse_shared_expert: bool = False
    mask_invalid_slots: bool | None = None

    serves_parallel = True

    def __post_init__(self):
        if self.world_size <= 0 or self.experts % self.world_size:
            raise ValueError(
                f"experts={self.experts} must be divisible by "
                f"world_size={self.world_size}"
            )
        m = self.max_tokens_per_rank
        if m <= 0 or m & (m - 1):
            raise ValueError(f"max_tokens_per_rank={m} must be a power of two")
        if self.weights.w1_scale is None or self.weights.w2_scale is None:
            raise ValueError("MegaMoEV2 needs w1_scale and w2_scale")
        if self.weights.bias1 is not None or self.weights.bias2 is not None:
            # The instance has no biases: `_build` and `bind` would drop them.
            raise NotImplementedError(f"{NAME}: MegaMoEV2 has no bias1 or bias2")
        self.fanout_masks = tuple(int(mask) for mask in self.fanout_masks)
        if self.small_m_mtprs is not None:
            self.small_m_mtprs = tuple(int(c) for c in self.small_m_mtprs)
        self.routed_per_rank = self.experts // self.world_size
        self._check_weight_sizes()
        self.optional_side_inputs = (
            frozenset() if self.fuse_shared_expert else frozenset({"shared_in"})
        )
        self._signature = _weights_signature(self.weights)
        self._segment = None
        self._plan = None

    def _check_weight_sizes(self) -> None:
        """The instance indexes the weights by its geometry: `routed_per_rank` local
        experts (with `fuse_shared_expert`, the shared slot too) of packed FP4 rows and
        their e8m0 scales, which the scale shuffle may pad."""
        local = self.routed_per_rank + int(bool(self.fuse_shared_expert))
        w = self.weights
        down = self.model_dim * self.inter_dim
        gate_up = 2 * down
        sizes = (
            ("w1", w.w1, local * gate_up // 2, True),
            ("w1_scale", w.w1_scale, local * gate_up // 32, False),
            ("w2", w.w2, local * down // 2, True),
            ("w2_scale", w.w2_scale, local * down // 32, False),
        )
        experts = f"{local} local experts"
        if self.fuse_shared_expert:
            experts += " (the routed ones and the shared slot)"
        for name, tensor, need, exact in sizes:
            got = tensor.numel() * tensor.element_size()
            if got != need if exact else got < need:
                raise ValueError(
                    f"weights.{name} has {got} bytes; {experts} of "
                    f"model_dim={self.model_dim}, inter_dim={self.inter_dim} need "
                    + (f"{need}" if exact else f"at least {need}")
                )

    def spec(self) -> MegaV2Spec:
        shared = int(bool(self.fuse_shared_expert))
        return MegaV2Spec(
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts + shared * self.world_size,
            topk=self.topk + shared,
            quant=self.quant,
            max_tok_per_rank=self.max_tokens_per_rank,
            mega_scheme=self.mega_scheme,
            stage2_p2p_quant=self.stage2_p2p_quant,
            swiglu_limit=float(self.swiglu_limit),
            fanout_masks=self.fanout_masks,
            act=self.act,
            situ_beta=float(self.situ_beta),
            situ_linear_beta=float(self.situ_linear_beta),
            small_m_mtprs=self.small_m_mtprs,
            routed=bool(self.routed),
            large_m_mtpr=self.large_m_mtpr,
        )

    def bundle_plan(self):
        """The instance's bundle plan on this device (as its constructor builds it);
        off gfx950 (`claims`' device), NotImplementedError."""
        if self._plan is None:
            if not _supported_device():
                raise NotImplementedError(
                    f"{NAME}: MegaMoEV2 runs on gfx950; this device is "
                    f"{get_gfx_runtime()}"
                )
            device = torch.device("cuda", torch.cuda.current_device())
            self._plan = self.spec().bundle_plan(get_gfx_runtime(), _num_cu(device))
        return self._plan

    def segment(self) -> MegaMoEV2Segment:
        if self._segment is None:
            plan, spec = self.bundle_plan(), self.spec()
            # The instance builds the plans' large-input capacity, not a fit of its own.
            if plan.large_m:
                spec = replace(spec, large_m_mtpr=plan.large_m_capacity)
            self._segment = MegaMoEV2Segment.for_spec(spec, self.weights)
            self._segment.expected = structure(plan)
        return self._segment

    def max_tokens(self, bucket: int):
        """The `max_tokens` the bucket's forwards pass (None: the staged route)."""
        return min(bucket, self.max_tokens_per_rank) if self.routed else None

    def resolve(self, bucket: int, graph_capture: bool) -> BucketPlan:
        if bucket > self.max_tokens_per_rank:
            raise NotImplementedError(
                f"{NAME}: bucket {bucket} is above max_tokens_per_rank="
                f"{self.max_tokens_per_rank}"
            )
        segment = self.segment()
        plan = self.bundle_plan()
        max_tokens = self.max_tokens(bucket)
        if max_tokens is None:
            kind, capacity = _config().ROUTE_STAGED, plan.mtpr
        else:
            kind, capacity = plan.route_for(max_tokens)
        params = structure(plan).replace(route=f"{kind}:{capacity}")
        moe_plan = MoePlan((SegmentChoice(segment, params),), "default")
        identity = _canonical(
            {
                "spec": segment.spec,
                "fuse_shared_expert": bool(self.fuse_shared_expert),
                "mask_invalid_slots": self.mask_invalid_slots,
                "max_tokens": max_tokens,
                "structure": dict(params),
            }
        )
        return BucketPlan(
            bucket,
            moe_plan.describe(),
            functools.partial(self._run, max_tokens),
            identity=identity,
            warmup=self._warmup,
            stateful=(segment,),
            optional_side_inputs=self.optional_side_inputs,
            output_lifetime=segment.output_lifetime,
            supports=self._supports,
        )

    def _supports(self, tokens: int) -> bool:
        """The instance takes at most `max_tokens_per_rank` rows (the top bucket also
        holds larger counts, and `forward` raises above, on that rank alone, while its
        peers enter the dispatch). The agreed count bounds every rank's, so refusing it
        refuses on every rank before any transport."""
        return tokens <= self.max_tokens_per_rank

    def check_weights(self, weights: MoeWeights) -> None:
        theirs = _weights_signature(weights)
        for name, mine in self._signature.items():
            if theirs[name] != mine:
                raise ValueError(
                    f"weights.{name} is {theirs[name]}, the engine was prepared for "
                    f"{mine} (shape, dtype, is_shuffled, gate_up_interleave)"
                )

    def _warmup(self):
        segment = self._segment
        if not segment.preload():
            return
        if self.fuse_shared_expert:
            from ..routing import shared_route

            ids = torch.zeros(1, self.topk, dtype=torch.int32, device=segment.mega.dev)
            shared_route.append_shared_expert(
                torch.ones(ids.shape, dtype=torch.float32, device=ids.device),
                ids,
                shared_expert_id=shared_route.shared_expert_id(
                    segment.rank, self.routed_per_rank
                ),
                routed_per_rank=self.routed_per_rank,
            )

    def _run(self, max_tokens, x, topk_ids, topk_weights, weights, side, hints, out):
        segment = self._segment
        if self.fuse_shared_expert:
            from ..routing import shared_route

            topk_weights, topk_ids = shared_route.append_shared_expert(
                topk_weights,
                topk_ids,
                shared_expert_id=shared_route.shared_expert_id(
                    segment.rank, self.routed_per_rank
                ),
                routed_per_rank=self.routed_per_rank,
            )
        segment.bind(weights)
        call = {
            "mega": segment.mega,
            "prequant": False,
            "x": x.contiguous(),
            "scales": None,
            "wts": topk_weights,
            "topk_ids": topk_ids,
            "stream": None,
            "slice_output": True,
            "mask_invalid_slots": self.mask_invalid_slots,
            "max_tokens": max_tokens,
            "shared_in": side.get("shared_in"),
        }
        return forward(segment, call)
