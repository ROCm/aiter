# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Path `mega_moe_gfx1250`: `MegaMoEGfx1250.forward` (gfx1250, EP).

The plan is `comm.dispatch_gfx1250 | grouped_gfx1250 (P2P) | comm.combine_gfx1250` over
the instance's pipeline. `forward` runs it as legacy does, without the nested `fused_moe`
call and without `set_flydsl_dispatch_context`: the grouped launch gets the compute
target's scatter (as `fused_moe` rebuilds it from its `ep_*` fields) or staging rows,
and the dispatch context, as arguments.

`claims`: a gfx1250 device, weights of the pipeline's shapes and formats with both
scales, float arguments the nested `fused_moe_` op takes (it converts numbers and
one-element tensors, and raises for the rest), and a nested call legacy's grouped
branch serves (`grouped_gemm_gfx1250_a8w4`
returns a result; when it returns None legacy falls through to the 2-stage dispatch,
which ignores the scatter), decided before the dispatch on the stage's recv views (the
grouped checks read shapes and dtypes only). Everything else stays legacy, which raises
for invalid arguments as before.

`MegaMoEGfx1250Template` serves the same plans to `MoeEngine`, whose dispatch segment then
creates the pipeline at `prepare`.
"""

import functools
import numbers
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from aiter import ActivationType, dtypes, presorted_moe
from aiter.jit.utils.chip_info import get_gfx_runtime

from .. import api, paths
from ..dispatch.plan import MoePlan, SegmentChoice
from ..engine import (
    BucketPlan,
    PlanSource,
    _canonical,
    _fused_moe_defaults,
    bucket_range,
    file_digest,
)
from ..execute import executor
from ..execute.output import _return_output
from ..policy import quant_remap
from ..segments.base import Params
from ..segments.comm_gfx1250 import (
    CommCombineGfx1250,
    CommDispatchGfx1250,
    MegaSpec,
    compact_geometry,
    stage_classes,
    weight_shapes,
)
from ..segments.grouped_gfx1250 import GFX1250, GROUPED_P2P, WEIGHT_DTYPES
from . import local

NAME = "mega_moe_gfx1250"


def _nested_scatter(op):
    """The scatter context `_fused_moe_impl` gets: `fused_moe_` rebuilds it from the
    `ep_*` fields `fused_moe` passes."""
    if op["ep_source_token_map"] is None:
        return None
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext

    return Stage2ScatterContext(
        arena_handle=op["ep_arena_handle"],
        combine_input_offset=op["ep_combine_input_offset"],
        slot_stride_bytes=op["ep_slot_stride_bytes"],
        max_tokens_per_rank=op["ep_max_tokens_per_rank"],
        world_size=op["ep_world_size"],
        source_token_map=op["ep_source_token_map"],
        combine_quant_bits=int(op["ep_combine_quant"]),
    )


def _op_float(value):
    """`value` as the nested `fused_moe_` op passes a float argument on."""
    return None if value is None else float(value)


def _op_float_ok(value) -> bool:
    """Whether the op takes `value` for a float argument."""
    if isinstance(value, torch.Tensor):
        return value.numel() == 1
    return value is None or isinstance(value, numbers.Real)


def _op_floats_ok(mega, call) -> bool:
    values = [call["post_gemm2_rms_eps"]]
    if mega.recipe.compute.activation == ActivationType.Situv2:
        values += [mega.situ_beta, mega.situ_linear_beta]
    return all(_op_float_ok(v) for v in values)


def _grouped_call(mega, call, x, topk_weights, topk_ids, scales, nlt, target):
    """The `fused_moe_` arguments of legacy's nested `fused_moe` call (`_compute`), into
    `target` (a `_ComputeTarget`, or None before the dispatch)."""
    compute = mega.recipe.compute
    extra = {}
    quant_dtype_a = mega._config.dispatch_wire_spec.quant_dtype
    if quant_dtype_a is not None:
        extra["quant_dtype_a"] = quant_dtype_a
    if compute.activation == ActivationType.Situv2:
        extra["beta"] = _op_float(mega.situ_beta)
        extra["linear_beta"] = _op_float(mega.situ_linear_beta)
    return api.op_call(
        {
            **_fused_moe_defaults(),
            "hidden_states": x,
            "w1": call["w1"],
            "w2": call["w2"],
            "topk_weight": topk_weights,
            "topk_ids": topk_ids,
            "expert_mask": mega.expert_mask,
            "activation": compute.activation,
            "gate_mode": compute.gate_mode,
            "quant_type": compute.quant_type,
            "w1_scale": call["w1_scale"],
            "w2_scale": call["w2_scale"],
            "a1_scale": call["a1_scale"] if scales is None else scales,
            "a2_scale": call["a2_scale"],
            "bias1": call["bias1"],
            "bias2": call["bias2"],
            "hidden_pad": compute.hidden_pad,
            "intermediate_pad": compute.intermediate_pad,
            "dtype": dtypes.bf16,
            "num_local_tokens": nlt,
            "swiglu_limit": compute.swiglu_limit,
            "stage2_scatter": None if target is None else target.scatter,
            "output": None if target is None else target.output,
            "post_gemm2_rms_weight": call["post_gemm2_rms_weight"],
            "post_gemm2_rms_eps": _op_float(call["post_gemm2_rms_eps"]),
            **extra,
        }
    )


def grouped_unsupported(dispatch: CommDispatchGfx1250, call) -> str | None:
    """Why legacy's grouped branch would not serve the nested call, or None; decided
    before the dispatch, on the recv views the dispatch hands on."""
    x, weights, ids, scales, nlt = dispatch.preview(call["recv_token_bound"])
    op = _grouped_call(dispatch.mega, call, x, weights, ids, scales, nlt, None)
    return GROUPED_P2P.unsupported(
        executor.prologue(op, quant_remap, prepare=False), local.activation_dtype(op)
    )


def _supported_device() -> bool:
    return get_gfx_runtime() in GFX1250


def claims(call) -> bool:
    # This path handles an already computed shared_add, not a shared FFN.
    if not _supported_device() or call.get("shared_experts") is not None:
        return False
    mega = call["mega"]
    if not _op_floats_ok(mega, call):
        return False
    w1, w2 = call["w1"], call["w2"]
    if not isinstance(w1, torch.Tensor) or not isinstance(w2, torch.Tensor):
        return False
    if (tuple(w1.shape), tuple(w2.shape)) != weight_shapes(mega):
        return False
    if w1.dtype not in WEIGHT_DTYPES or w2.dtype not in WEIGHT_DTYPES:
        return False
    if call["w1_scale"] is None or call["w2_scale"] is None:
        return False
    return grouped_unsupported(CommDispatchGfx1250.adopt(mega), call) is None


def forward(
    dispatch: CommDispatchGfx1250, combine: CommCombineGfx1250, call, claimed=False
):
    """`MegaMoEGfx1250.forward` over the segments, in its order (`call`: its arguments
    by name; `claimed`: `claims` accepted it)."""
    mega = dispatch.mega
    bits = combine.bits(call["combine_quant"], call["combine_wire"])
    dispatch.check(call)
    reason = None if claimed else grouped_unsupported(dispatch, call)
    if reason is not None:
        raise NotImplementedError(
            f"{NAME}: grouped_gfx1250 does not serve this call ({reason})"
        )
    weights, scale = mega._staged_routed_scale(
        call["topk_weights"],
        float(call.get("routed_scale", 1.0)),
        bits,
        call["post_gemm2_rms_weight"],
    )
    if weights is not call["topk_weights"]:
        # Both dispatch and the optional post-norm reducer use these weights.
        call = {**call, "topk_weights": weights}
    step = dispatch.begin(call)
    batch = dispatch.dispatch(call, step)
    target = combine.target(batch, bits, step.hook)
    op = _grouped_call(
        mega,
        call,
        batch.x,
        batch.topk_weights,
        batch.topk_ids,
        batch.scales,
        batch.num_local_tokens,
        target,
    )
    # Legacy's nested fused_moe consumes a registered presort (its grouped branch
    # reads none); left registered, the next fused_moe of this thread could match it.
    presorted_moe.pop_presorted_moe()
    c = executor.prologue(op, quant_remap)
    out = GROUPED_P2P.launch(
        c,
        local.activation_dtype(op),
        stage2_scatter=_nested_scatter(op),
        dispatch_context=target.dispatch_context,
    )
    if out is None:
        raise RuntimeError(f"{NAME}: grouped_gfx1250 declined after the dispatch")
    expert_out = _return_output(out, c["output"])
    dispatch.finish(step)
    if call["shared_ready"] is not None:
        torch.cuda.current_stream().wait_event(call["shared_ready"])
    weight = call["post_gemm2_rms_weight"]
    post_norm = (
        None
        if weight is None
        else (weight, call["post_gemm2_rms_eps"], call["topk_weights"])
    )
    return combine.combine(
        batch.routing,
        bits,
        expert_out,
        call["shared_add"],
        post_norm,
        routed_scale=scale,
    )


def run(call):
    dispatch = CommDispatchGfx1250.adopt(call["mega"])
    return forward(dispatch, CommCombineGfx1250(dispatch), call, claimed=True)


# AITER_MOEV2=mega_moe_gfx1250 until its multi-GPU differential passes on gfx1250.
PATH = paths.Path(NAME, claims, run, entry="mega_gfx1250", tuned_tables=None)
paths.register(PATH)


def _boundaries(dispatch, dispatch_params, grouped_params, combine, combine_params):
    """Boundaries A and B of the plan, checked against what the next segment reads."""
    a = dispatch.produces(None, dispatch_params)
    b = GROUPED_P2P.produces(None, grouped_params)
    for reader, params, have in (
        (GROUPED_P2P, grouped_params, a),
        (combine, combine_params, b),
    ):
        for need in reader.reads_with(None, params):
            problem = need.mismatch(have)
            if problem is not None:
                raise ValueError(f"{reader.name} {problem}")
    return a, b


@dataclass
class MegaMoEGfx1250Template(PlanSource):
    """`MegaMoEGfx1250` for `MoeEngine` (gfx1250, EP). `comm=`: the group the engine
    agrees over (a torch group or `GroupCoordinator`); `communicator`: the cco
    communicator the pipeline's arena is allocated on; `recipe`: its `MegaMoERecipe`.
    The other fields are the geometry besides the rank and the SiTUv2 betas
    (`from_recipe`'s; numbers, as the nested `fused_moe_` op takes them).

    Per bucket: `combine_wire`, the wire of the bucket's steps (one value for every
    bucket, or `{bucket: wire}` with "bf16" elsewhere; legacy's per-step argument), one
    of the recipe's `combine_wires`, and `recv_token_bound` (`{bucket: rows}`; elsewhere
    unbound unless the compact megakernel is enabled). Weights per call
    (`MoeWeights`: w1, w2, w1_scale,
    w2_scale, bias1, bias2); `side_inputs`: of a1_scale, a2_scale and
    post_gemm2_rms_weight (required exactly when the recipe has `post_expert_norm`; its
    eps is `post_gemm2_rms_eps`); optional side input `shared_add`, which the combine
    adds; hint `next_topk_ids` (the next layer's plan, with this bucket's bound). The
    result is a view of the pipeline's output buffer, which the next forward overwrites.
    Counts above `max_tokens_per_rank` are not served (`engine.supports`). `capture()`
    compiles the compact plans of the captured buckets (it cannot run a forward: that is
    a collective, and the weights are the caller's)."""

    communicator: object
    recipe: object
    world_size: int
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    max_tokens_per_rank: int
    situ_beta: float | None = None
    situ_linear_beta: float | None = None
    combine_wire: str | Mapping = "bf16"
    recv_token_bound: Mapping = field(default_factory=dict)
    side_inputs: frozenset = frozenset()
    post_gemm2_rms_eps: float = 1e-6

    serves_parallel = True
    allowed_side_inputs = frozenset({"a1_scale", "a2_scale", "post_gemm2_rms_weight"})
    optional_side_inputs = frozenset({"shared_add"})

    def __post_init__(self):
        self.side_inputs = frozenset(self.side_inputs)
        unknown = sorted(self.side_inputs - self.allowed_side_inputs)
        if unknown:
            raise ValueError(
                f"side_inputs {unknown} are not per-call inputs "
                f"({sorted(self.allowed_side_inputs)})"
            )
        norm = "post_gemm2_rms_weight" in self.side_inputs
        if norm != bool(self.recipe.post_expert_norm):
            raise ValueError(
                "side input post_gemm2_rms_weight: needed exactly when the recipe "
                "enables post_expert_norm"
            )
        wires = (
            set(self.combine_wire.values())
            if isinstance(self.combine_wire, Mapping)
            else {self.combine_wire}
        )
        unbuilt = sorted(wires - set(self.recipe.combine_wires))
        if unbuilt:
            raise ValueError(
                f"combine_wire {unbuilt} not in the recipe's combine_wires "
                f"{self.recipe.combine_wires}"
            )
        for name in ("situ_beta", "situ_linear_beta"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {type(value).__name__}")
        self.spec().geometry()  # checks the geometry
        self._dispatch = None

    def spec(self) -> MegaSpec:
        return MegaSpec(
            recipe=self.recipe,
            communicator=self.communicator,
            world_size=self.world_size,
            model_dim=self.model_dim,
            inter_dim=self.inter_dim,
            experts=self.experts,
            topk=self.topk,
            max_tokens_per_rank=self.max_tokens_per_rank,
            situ_beta=self.situ_beta,
            situ_linear_beta=self.situ_linear_beta,
        )

    def _segments(self) -> tuple:
        if self._dispatch is None:
            self._dispatch = CommDispatchGfx1250.for_spec(self.spec())
            self._combine = CommCombineGfx1250(self._dispatch)
        return self._dispatch, self._combine

    def _combine_wire(self, bucket: int) -> str:
        if isinstance(self.combine_wire, Mapping):
            return self.combine_wire.get(bucket, "bf16")
        return self.combine_wire

    def _compact(self) -> bool:
        dispatch, _ = stage_classes(self.recipe)
        return dispatch.output_layout.value == "expert_grouped"

    def resolve(self, bucket: int, graph_capture: bool) -> BucketPlan:
        if not _supported_device():
            raise NotImplementedError(
                f"{NAME}: MegaMoEGfx1250 runs on gfx1250; this device is "
                f"{get_gfx_runtime()}"
            )
        dispatch, combine = self._segments()
        wire = self._combine_wire(bucket)
        bound = self._recv_bound(bucket)
        kind = self.recipe.combine.value
        dispatch_params = dispatch.params()
        grouped_params = Params(recv_token_bound=bound, combine=kind, combine_wire=wire)
        combine_params = Params(combine=kind, combine_wire=wire)
        plan = MoePlan(
            (
                SegmentChoice(dispatch, dispatch_params),
                SegmentChoice(GROUPED_P2P, grouped_params),
                SegmentChoice(combine, combine_params),
            ),
            "default",
            boundaries=_boundaries(
                dispatch, dispatch_params, grouped_params, combine, combine_params
            ),
        )
        spec = {k: v for k, v in vars(dispatch.spec).items() if k != "communicator"}
        identity = {
            **spec,
            "post_gemm2_rms_eps": self.post_gemm2_rms_eps,
            "combine_wire": wire,
            "recv_token_bound": bound,
            "compact": compact_geometry(dispatch.spec, bound),
        }
        return BucketPlan(
            bucket,
            plan.describe(),
            functools.partial(self._run, bound, wire),
            identity=_canonical(identity),
            warmup=(
                functools.partial(self._warmup, bucket, bound)
                if graph_capture and self._compact()
                else None
            ),
            stateful=(dispatch,),
            side_inputs=self.side_inputs,
            optional_side_inputs=self.optional_side_inputs,
            hints=dispatch.hints,
            output_lifetime=combine.output_lifetime,
            supports=self._supports,
        )

    def digests(self) -> dict:
        from aiter.ops.flydsl.grouped_moe_gfx1250 import grouped_config_path

        files = [f for f in grouped_config_path().split(os.pathsep) if f]
        return {"grouped_fmoe_tuned": [file_digest(f) for f in files]}

    def _recv_bound(self, bucket: int) -> int | None:
        """Keep legacy defaults outside the opt-in compact megakernel.
        For its unbound buckets, use the busiest rank's
        largest count in the bucket on every rank. The bucket comes from the agreed
        (largest) count, so every rank passes the same bound and none receives more.
        Without it the arena's capacity sized every step, so a real instance ran its
        decode steps on compact's largest tile or slots' 64-row one."""
        if bucket in self.recv_token_bound:
            return self.recv_token_bound[bucket]
        from aiter.ops.flydsl.kernels.mega_moe_gfx1250.config import read_megakernel

        if not read_megakernel() or not self._compact():
            return None
        highest = bucket_range(bucket)[1]
        if highest is None or highest > self.max_tokens_per_rank:
            highest = self.max_tokens_per_rank
        return self.world_size * highest

    def _supports(self, tokens: int) -> bool:
        """The pipeline takes at most `max_tokens_per_rank` rows (`forward` raises above,
        on that rank alone, while its peers enter the dispatch). The agreed count bounds
        every rank's, so refusing it refuses on every rank before any transport."""
        return tokens <= self.max_tokens_per_rank

    def _warmup(self, bucket, bound):
        """Without a fixed bound the staged path infers a plan per count."""
        mega = self._dispatch.mega
        if bound is not None:
            mega.warmup_compact_plan(recv_token_bound=bound)
            return
        lowest, highest = bucket_range(bucket)
        if highest is None:
            highest = self.max_tokens_per_rank
        for tokens in range(lowest, min(highest, self.max_tokens_per_rank) + 1):
            mega.warmup_compact_plan(token_count=tokens)

    def _run(self, bound, wire, x, topk_ids, topk_weights, weights, side, hints, out):
        dispatch, combine = self._segments()
        call = {
            "mega": dispatch.mega,
            "hidden_states": x,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "w1": weights.w1,
            "w2": weights.w2,
            "w1_scale": weights.w1_scale,
            "w2_scale": weights.w2_scale,
            "bias1": weights.bias1,
            "bias2": weights.bias2,
            "a1_scale": side.get("a1_scale"),
            "a2_scale": side.get("a2_scale"),
            "recv_token_bound": bound,
            "next_topk_ids": hints.get("next_topk_ids"),
            "next_recv_token_bound": bound,
            "combine_quant": None,
            "combine_wire": wire,
            "recv_counter_is_zero": False,
            "shared_add": side.get("shared_add"),
            "shared_ready": None,
            "post_gemm2_rms_weight": side.get("post_gemm2_rms_weight"),
            "post_gemm2_rms_eps": self.post_gemm2_rms_eps,
        }
        return forward(dispatch, combine, call)
