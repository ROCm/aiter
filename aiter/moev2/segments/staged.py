# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The public two-stage API (`aiter.fused_moe.fused_moe_prepare_stage2` and
`fused_moe_run_stage2`): what the prepared call hands back (`MoeStage2Inputs`), the
checks and the stage 2 run of `fused_moe_run_stage2` (`run_stage2`), moved verbatim
from aiter/fused_moe.py, which imports them from here; the `fused_moe_` call a
prepared call makes (`staged_call`, the calls of the entry "stage2"); and the segment
`staged.stage2`, the stage 2 of a prepared call v2 runs (`LocalDispatch.run_staged`).

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
This module is shared with the legacy MoE path (re-exported from aiter.fused_moe, run
by legacy MoE calls): changes must keep legacy behavior
(`python tests/moe_dispatch/snapshot.py --check`). Please coordinate any change in this
module with the moev2 owners. See aiter/moev2/README.md.
"""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.mxfp4_kname import (
    native_scale_layout_for,
    parse_flydsl_v2_gemm2_kernel,
)
from aiter.presorted_moe import bytes_overlap

from .. import hooks
from ..dispatch.ops import Op
from ..execute.metadata import MOEMetadata
from ..execute.output import _validate_output_buffer_metadata
from .flydsl import (
    _flydsl_stage2_wrapper,
    _flydsl_v2_stage2_wrapper,
    _get_flydsl_moe_kernels,
    _stage2_runtime_uses_route_reduce,
)
from .mxmoe import (
    _mxfp4_a4w4_stage2_fw,
    _mxmoe_gemm2_sort_block_m,
    mxmoe_inter_scale_shape,
)
from .sort import AUX_SORT_OPUS, _aux_uses_opus
from .stage import Stage2


@dataclass
class MoeStage2Inputs:
    """Returned by ``fused_moe_prepare_stage2`` for ``fused_moe_run_stage2``.
    Only the stage1 output ``a2`` / ``a2_scale`` is public."""

    # One row per route or per sorted slot; the last dim is the intermediate.
    a2: torch.Tensor
    a2_scale: torch.Tensor | None
    _stage2: Callable
    # (w1, w2, sorted_ids, sorted_expert_ids, num_valid_ids, moe_out, topk);
    # moe_out is the [token_num, model_dim] output prepared by the sorting.
    _args: tuple
    _kwargs: dict
    # Set once stage2 has written moe_out.
    _moe_out_written: bool = False


def _stage2_override_kind(stage2: Callable) -> str | None:
    """Return "v1", "v2" or "mxmoe_v2" if ``stage2`` is a FlyDSL MXFP4 kernel
    that supports per-slot output and replaced operands, else None.
    "mxmoe_v2" is the MXMOE front-end with a FlyDSL v2 GEMM2 behind it."""
    func = getattr(stage2, "func", stage2)
    keywords = getattr(stage2, "keywords", {})
    if func is _flydsl_stage2_wrapper:
        params = _get_flydsl_moe_kernels().get_flydsl_kernel_params(
            keywords.get("kernelName", "")
        )
        fp4 = params is not None and params["a_dtype"] == params["b_dtype"] == "fp4"
        return "v1" if fp4 else None
    if func is _flydsl_v2_stage2_wrapper or func is _mxfp4_a4w4_stage2_fw:
        mxmoe = func is _mxfp4_a4w4_stage2_fw
        cfg = parse_flydsl_v2_gemm2_kernel(
            keywords.get("kernelName2" if mxmoe else "kernelName", "")
        )
        fp4 = cfg is not None and cfg["a_dtype"] == cfg["b_dtype"] == "fp4"
        if not fp4 or cfg["epilog"] == "scatter":
            return None
        return "mxmoe_v2" if mxmoe else "v2"
    return None


def supports_stage2_overrides(
    metadata: "MOEMetadata | MoeStage2Inputs",
) -> bool:
    """Whether ``fused_moe_run_stage2`` supports ``per_slot`` and replaced
    operands for ``metadata`` (from ``get_2stage_cfgs``) or for the inputs
    from ``fused_moe_prepare_stage2``. Nothing is run.

    False for an MXMOE row sorted in blocks of 16: ``moe_sorting`` can sort
    its routes with the fused aux sort, in no fixed order from one prepare to
    the next (``_mxmoe_sort_order_varies``), so an ``a2`` from another prepare
    (e.g. gathered across ranks) would not match its rows."""
    if isinstance(metadata, MoeStage2Inputs):
        return _captured_stage2_supports_overrides(metadata)
    if (
        metadata.run_1stage
        or metadata.full_impl is not None
        or metadata.stage2 is None
        or metadata.stage2_has_bias
        # Split-K stage1 leaves the intermediate unquantized.
        or metadata.ksplit > 1
    ):
        return False
    kind = _stage2_override_kind(metadata.stage2)
    # The MXMOE front-end always sorts with the aux outputs; only the scatter
    # epilogue, which no kind takes, reads them.
    if metadata.output_aux and kind != "mxmoe_v2":
        return False
    if kind == "mxmoe_v2" and _mxmoe_sort_order_varies(
        metadata.stage2, metadata.block_m
    ):
        return False
    return kind is not None


def _captured_stage2_supports_overrides(inputs: "MoeStage2Inputs") -> bool:
    """``supports_stage2_overrides`` for a captured stage2: split-K leaves
    ``a2_scale`` None, and a stage2 bias or the aux sort is in the kwargs."""
    kwargs = inputs._kwargs
    kind = _stage2_override_kind(inputs._stage2)
    return (
        kind is not None
        and inputs.a2_scale is not None
        and kwargs.get("bias2") is None
        and (kwargs.get("reverse_sorted") is None or kind == "mxmoe_v2")
        and not (
            kind == "mxmoe_v2"
            and _mxmoe_sort_order_varies(inputs._stage2, kwargs.get("block_m"))
        )
    )


def _scaled_dim(dim: int, cols: int, ref_cols: int) -> int:
    """Logical width of ``cols`` stored columns, if ``ref_cols`` stored
    columns hold ``dim`` elements."""
    if (dim * cols) % ref_cols:
        raise ValueError(
            f"{cols} stored columns do not hold whole elements "
            f"({ref_cols} hold {dim})"
        )
    return dim * cols // ref_cols


def _mxmoe_sort_order_varies(stage2: Callable, block_m: int | None) -> bool:
    """Whether an MXMOE stage2's routes can come sorted in another order from
    one prepare to the next. Its rows are sorted by ``moe_sorting`` before
    GEMM1, with the Opus aux sort, whose order is fixed, or the fused one
    (``_adaptive_moe_sort``), whose order is not: whatever ``_aux_uses_opus``
    does not send to Opus for the sort block (the GEMM2's ``_sbm``, else the
    call's ``block_m``). Without a token count that is a block of 16. (Every
    "mxmoe_v2" stage2 has an FP4 intermediate.)"""
    sort_block_m = _mxmoe_gemm2_sort_block_m(stage2.keywords["kernelName2"], block_m)
    return not _aux_uses_opus(AUX_SORT_OPUS, sort_block_m)


def _mxmoe_a2_scale_shape(
    inputs: "MoeStage2Inputs", a2: torch.Tensor
) -> tuple[int, int] | None:
    """The a2_scale shape the MXMOE GEMM1 writes for an ``a2`` of this width
    (its rows follow the width, not only a2's rows), or None off the MXMOE
    front-end or where the captured a2_scale is not that layout."""
    stage2 = inputs._stage2
    if _stage2_override_kind(stage2) != "mxmoe_v2" or inputs.a2_scale is None:
        return None
    kernel_name2 = stage2.keywords["kernelName2"]
    block_m = _mxmoe_gemm2_sort_block_m(kernel_name2, inputs._kwargs.get("block_m"))
    if not block_m:
        return None
    out_dtype = "fp8" if inputs.a2.dtype == dtypes.fp8 else "fp4"
    native = native_scale_layout_for(block_m, out_dtype, kernel_name2)
    max_sorted, inter = inputs.a2.shape[0], inputs._args[0].shape[1] // 2
    shape = mxmoe_inter_scale_shape(max_sorted, inter, block_m, native)
    if shape != tuple(inputs.a2_scale.shape):
        return None
    inter = _scaled_dim(inter, a2.shape[-1], inputs.a2.shape[-1])
    return mxmoe_inter_scale_shape(max_sorted, inter, block_m, native)


def _check_stage2_operands(
    inputs: "MoeStage2Inputs",
    w2: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    a2: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
) -> None:
    """Raise ``ValueError`` if a replacing stage2 operand does not fit the
    one it replaces (see ``fused_moe_run_stage2``). Shuffled E8M0 scales pad
    rows and groups, so only their minimum size is checked."""
    old_a2, old_a2_scale = inputs.a2, inputs.a2_scale
    old_w2 = inputs._args[1]
    old_w2_scale = inputs._kwargs.get("w2_scale")
    new_a2 = old_a2 if a2 is None else a2
    new_w2 = old_w2 if w2 is None else w2

    def fail(msg: str) -> None:
        raise ValueError(f"fused_moe_run_stage2: {msg}")

    for name, new in (
        ("w2", w2),
        ("w2_scale", w2_scale),
        ("a2", a2),
        ("a2_scale", a2_scale),
    ):
        if new is None:
            continue
        if new.device != old_a2.device:
            fail(f"{name} is on {new.device}, stage1 ran on {old_a2.device}")
        if not new.is_contiguous():
            fail(f"{name} is not contiguous")
    for name, new in (("w2_scale", w2_scale), ("a2_scale", a2_scale)):
        if new is not None and new.element_size() != 1:
            fail(f"{name} is a {new.dtype} tensor, not E8M0")
    for name, new, old in (("a2", a2, old_a2), ("w2", w2, old_w2)):
        if new is not None and (new.dtype != old.dtype or new.dim() != old.dim()):
            fail(
                f"{name} is a {new.dim()}-d {new.dtype} tensor; the one it "
                f"replaces is a {old.dim()}-d {old.dtype} tensor"
            )
    if a2 is not None and a2.shape[:-1] != old_a2.shape[:-1]:
        fail(
            f"a2 has rows {tuple(a2.shape[:-1])}, stage1 produced "
            f"{tuple(old_a2.shape[:-1])}"
        )
    if w2 is not None and w2.shape[0] != old_w2.shape[0]:
        fail(f"w2 has {w2.shape[0]} experts, stage1 ran {old_w2.shape[0]}")
    # The last dims of w2 and a2 are both the reduction dim (K).
    if new_w2.shape[-1] * old_a2.shape[-1] != new_a2.shape[-1] * old_w2.shape[-1]:
        fail(
            f"w2 last dim {new_w2.shape[-1]} does not match a2 last dim "
            f"{new_a2.shape[-1]} (stage1: {old_w2.shape[-1]} and "
            f"{old_a2.shape[-1]})"
        )
    if a2 is not None and a2.shape[-1] != old_a2.shape[-1] and a2_scale is None:
        fail("an a2 of another width needs its a2_scale")
    if w2 is not None and w2.shape != old_w2.shape and w2_scale is None:
        fail("a w2 of another shape needs its w2_scale")
    if w2_scale is not None:
        if w2 is None and (
            old_w2_scale is None or w2_scale.shape != old_w2_scale.shape
        ):
            fail(
                f"w2_scale has shape {tuple(w2_scale.shape)}, the one it "
                f"replaces {None if old_w2_scale is None else tuple(old_w2_scale.shape)}"
            )
        # [E * model_dim, groups] or [E, model_dim, groups], rows padded.
        scale_rows = math.prod(w2_scale.shape[:-1])
        if scale_rows < new_w2.shape[0] * new_w2.shape[1]:
            fail(
                f"w2_scale has {scale_rows} rows, w2 needs at least "
                f"{new_w2.shape[0] * new_w2.shape[1]}"
            )
    if a2_scale is not None:
        rows = None if old_a2_scale is None else old_a2_scale.shape[0]
        mxmoe = _mxmoe_a2_scale_shape(inputs, new_a2)
        if mxmoe is not None:
            rows, cols = mxmoe
            if a2_scale.shape[-1] != cols:
                fail(
                    f"a2_scale has {a2_scale.shape[-1]} columns, the MXMOE "
                    f"GEMM1 writes {cols} for this a2"
                )
            # A scale gathered band by band from narrower shards keeps their
            # row count, which is at least the wider stage 1's.
            if a2_scale.shape[0] < rows:
                fail(
                    f"a2_scale has {a2_scale.shape[0]} rows, the MXMOE GEMM1 "
                    f"writes {rows} for this a2"
                )
        elif a2_scale.shape[0] != rows:
            fail(f"a2_scale has {a2_scale.shape[0]} rows, stage1 produces {rows}")
    # One E8M0 scale per 32 FP4 values (2 per byte) of K.
    groups = -(-new_a2.shape[-1] * 2 // 32)
    for name, new in (("w2_scale", w2_scale), ("a2_scale", a2_scale)):
        if new is not None and new.shape[-1] < groups:
            fail(
                f"{name} has {new.shape[-1]} groups, the reduction dim needs "
                f"{groups}"
            )


def run_stage2(
    inputs: MoeStage2Inputs,
    *,
    out: torch.Tensor | None = None,
    per_slot: bool = False,
    w2: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    a2: torch.Tensor | None = None,
    a2_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """`aiter.fused_moe.fused_moe_run_stage2`, whose docstring describes it."""
    stage2 = inputs._stage2
    w1, w2_, sorted_ids, sorted_expert_ids, num_valid_ids, moe_buf, topk = inputs._args
    w2_ = w2_ if w2 is None else w2
    a2_ = inputs.a2 if a2 is None else a2
    kwargs = dict(inputs._kwargs)
    kwargs["a2_scale"] = inputs.a2_scale if a2_scale is None else a2_scale
    if per_slot or any(t is not None for t in (w2, w2_scale, a2, a2_scale)):
        if not _captured_stage2_supports_overrides(inputs):
            raise NotImplementedError(
                f"stage2 {stage2} does not support per_slot or replaced "
                "operands; see supports_stage2_overrides"
            )
        _check_stage2_operands(inputs, w2, w2_scale, a2, a2_scale)
        if w2_scale is not None:
            kwargs["w2_scale"] = w2_scale.view(dtypes.fp8_e8m0)
        # v2 takes the GEMM shape from its config, v1 from the operands, the
        # MXMOE front-end from w2 and (the intermediate width) w1.
        config = getattr(stage2, "keywords", {})
        if w2 is not None and "model_dim" in config:
            kwargs["model_dim"] = w2.shape[1]
        if a2 is not None and "inter_dim" in config:
            kwargs["inter_dim"] = _scaled_dim(
                config["inter_dim"], a2.shape[-1], inputs.a2.shape[-1]
            )
        elif a2 is not None and _stage2_override_kind(stage2) == "mxmoe_v2":
            kwargs["inter_dim"] = _scaled_dim(
                w1.shape[1] // 2, a2.shape[-1], inputs.a2.shape[-1]
            )
    token_num, dtype, device = moe_buf.shape[0], moe_buf.dtype, moe_buf.device
    model_dim = w2_.shape[1]
    if out is not None and bytes_overlap(out, a2_):
        raise ValueError("fused_moe_run_stage2: out overlaps a2")
    if per_slot:
        shape = (token_num, topk, model_dim)
        if out is None:
            out = torch.zeros(shape, dtype=dtype, device=device)
        _validate_output_buffer_metadata(out, shape, dtype, device)
        moe_out = moe_buf
        kwargs["per_slot_out"] = out
    elif out is None and w2 is None:
        if inputs._moe_out_written:
            raise RuntimeError(
                "fused_moe_run_stage2: the summed output of these inputs was "
                "already returned; pass out= to run stage2 again"
            )
        moe_out = out = moe_buf
    else:
        if out is None:
            out = torch.empty((token_num, model_dim), dtype=dtype, device=device)
        _validate_output_buffer_metadata(out, (token_num, model_dim), dtype, device)
        if not _stage2_runtime_uses_route_reduce(stage2, token_num, model_dim):
            # Accumulating stage2 kernels add into their output.
            out.zero_()
        moe_out = out
    stage2(
        a2_,
        w1,
        w2_,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        moe_out,
        topk,
        **kwargs,
    )
    if moe_out is moe_buf and not per_slot:
        inputs._moe_out_written = True
    return out


# The `fused_moe_prepare_stage2` arguments `_fused_moe_impl` takes as they are; the
# others are `config_shape` (the key `staged_call` keeps it under) and those it converts.
_STAGED_ARGS = (
    "hidden_states",
    "w1",
    "w2",
    "topk_weight",
    "topk_ids",
    "expert_mask",
    "doweight_stage1",
    "w1_scale",
    "w2_scale",
    "a1_scale",
    "a2_scale",
    "num_local_tokens",
    "moe_sorting_dispatch_policy",
    "dtype",
    "hidden_pad",
    "intermediate_pad",
    "bias1",
    "bias2",
    "splitk",
    "swiglu_limit",
    "beta",
    "linear_beta",
    "gate_mode",
    "quant_dtype_a",
    "quant_dtype_a2",
    "deterministic",
)
# Where a `fused_moe_` call (`staged_call`) holds the `config_shape` of the
# `fused_moe_prepare_stage2` call it comes from; only such calls have it.
CONFIG_SHAPE = "config_shape"


def staged_call(call) -> dict:
    """The `fused_moe_` call of a `fused_moe_prepare_stage2` call (`call` maps its
    parameter names), as that function passes it to `_fused_moe_impl` (the arguments it
    does not take at `fused_moe_`'s defaults), with its `config_shape` (`CONFIG_SHAPE`):
    the calls of the entry "stage2" (`paths.ENTRIES`)."""
    quant_type_a = call["quant_type_a"]
    return {
        "ep_arena_handle": 0,
        "ep_combine_input_offset": 0,
        "ep_slot_stride_bytes": 0,
        "ep_max_tokens_per_rank": 0,
        "ep_world_size": 0,
        "ep_combine_quant": 0,
        "ep_source_token_map": None,
        "output": None,
        "herd_topk": 0,
        "herd_routed_scaling_factor": 1.0,
        "w1_global_scale": None,
        "w2_global_scale": None,
        "post_gemm2_rms_weight": None,
        "post_gemm2_rms_eps": 1e-6,
        "post_gemm2_rms_zero_centered": False,
        **{name: call[name] for name in _STAGED_ARGS},
        "activation": ActivationType(call["activation"]).value,
        "quant_type": QuantType(call["quant_type"]).value,
        "block_size_M": call["block_size_M"] or -1,
        "quant_type_a": None if quant_type_a is None else QuantType(quant_type_a).value,
        CONFIG_SHAPE: call[CONFIG_SHAPE],
    }


def is_staged(call) -> bool:
    """Whether the `fused_moe_` call `call` (its arguments by name, or the prologue's
    `executor.Call` of them) comes from `fused_moe_prepare_stage2` (`staged_call`)."""
    return CONFIG_SHAPE in getattr(call, "args", call)


NO_STAGE2 = "fused_moe_prepare_stage2: the selected MoE pipeline has no separate stage2"


def capture(*, ordinary_stage2, stage2_args, stage2_kwargs) -> MoeStage2Inputs:
    """The stage 2 of `fused_moe_prepare_stage2` (legacy's `_stage2_override`): the
    `MoeStage2Inputs` of the launch `ordinary_stage2(*stage2_args, **stage2_kwargs)`,
    which it does not make."""
    kwargs = dict(stage2_kwargs)
    return MoeStage2Inputs(
        a2=stage2_args[0],
        a2_scale=kwargs.pop("a2_scale"),
        _stage2=ordinary_stage2,
        _args=tuple(stage2_args[1:]),
        _kwargs=kwargs,
    )


# The stage 2 settings v2 passes a FlyDSL or MXMOE stage 2 as its plan read them
# (`mxfp4._flydsl_stage2_args`), where legacy's launch reads them itself.
_PLAN_SETTINGS = frozenset(
    {"force_reduce", "stage2_fp8", "requires_reduce", "mxfp4_intermediate"}
)


class StagedStage2(Stage2):
    """The stage 2 of a `fused_moe_prepare_stage2` call v2 runs
    (`LocalDispatch.run_staged`), in place of the plan's own, its parameter `wraps`
    (`local.with_stage2`): the call's result is the launch that stage 2 would make
    (`capture`), recorded as legacy records its `_stage2_override`, without the
    settings the plan read for it (`_PLAN_SETTINGS`): `fused_moe_run_stage2` makes the
    launch later, on operands it may replace, and the kernel reads them then, as in
    legacy. With the parameter `capture` False, a warm-up's replay of the call, it
    makes that launch instead, as the replay of legacy's call passes the ordinary
    stage 2 for the override. No path lists it, so the resolver never picks it."""

    name = "staged.stage2"
    covers = (Op.GEMM2, Op.REDUCE)

    def check_call(self, run):
        wraps = run.plan.starting(Op.GEMM2).params["wraps"]
        wraps.segment.check_call(run)

    def stage2_args(self, run, params):
        wraps = params["wraps"]
        return wraps.segment.stage2_args(run, wraps.params)

    def launch(self, run, params, args, kwargs):
        wraps = params["wraps"]
        if not params["capture"]:
            return wraps.segment.launch(run, wraps.params, args, kwargs)
        _stage2_call = functools.partial(
            capture,
            ordinary_stage2=run.metadata.stage2,
            stage2_args=args,
            stage2_kwargs={k: v for k, v in kwargs.items() if k not in _PLAN_SETTINGS},
        )
        hooks.record_kernel("stage2", _stage2_call)
        run.held.append(_stage2_call)
        return _stage2_call()


STAGE2 = StagedStage2()
