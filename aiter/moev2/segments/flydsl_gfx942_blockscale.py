# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx942 FlyDSL FP8 block-scale MoE pipeline
(`aiter.ops.flydsl.fused_moe_fp8_blockscale_gfx942`) as segments.

The backend runs per_1x128 FP8 MoE on gfx942 in 256-row blocks:

- `flydsl942bs.sort`: the backend's checks of the call, which raise as legacy raises
  before any launch; the activation quant per (token, 128 columns) with transposed
  scales (an FP8 input takes its `a1_scale`); the output buffer; the sort in 256-row
  blocks; and the output cleared for the plan's Down: the sort clears it for the
  atomic Down, the route counts and the row clearing of the single-store Down follow
  it. Legacy quantizes before it sorts, so this segment covers both;
- `flydsl942bs.gemm1`: GateUp, act(gate) * up of every sorted row in FP8 with its
  scales (GEMM2's input format);
- `flydsl942bs.gemm2`: Down, each route added into the output (`atomic`), or the rows
  of single-route tokens stored and the others added (`single_store`).

The sort hands on its own `sorted` rows (`buf.ROWS`), so these GEMMs follow no other
sort and no other GEMM follows it.

Tuned rows name the two stages' kernels (`kernels_of`, `config_of`: a pair is one
backend config, its Down mode); the shipped legacy rows
`impl__flydsl_gfx942_fp8_blockscale__<config>` are converted to that pair
(`legacy_kernels`). Legacy runs this pipeline as one whole graph, as these segments
declare (`Segment.legacy_whole_graph`): one log line naming the config
(`legacy_label`), no lookup after the sort, and its checks: the row's for the key
(`Gfx942BlockscaleGemm1.check_row`, legacy's `dispatch_unsupported_reason`; expert
parallelism and num_local_tokens run) and the call's (`call_fallback`, which
`LocalDispatch` applies as legacy's `_fused_moe_impl` does: the key resolved again
without the row). A `fused_moe_prepare_stage2` call, which needs the separate stage 2
the whole graph does not have, runs the CK block-scale pair in place of a row the
check keeps (`staged_fallback`), which no check of the call follows. Legacy never runs
the pipeline without a tuned row, so no ranking entry lists it.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners. See
aiter/moev2/README.md.
"""

import dataclasses
import functools
from typing import NamedTuple

import torch

from aiter import logger
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import caller_swiglu_limit

from .. import hooks
from ..archs import GFX942
from ..dispatch import kernel_names
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import ScaleSpec
from . import flydsl_gfx942
from .base import FIXED_SWIGLU, Params, RowRejection, Segment, with_clamps
from .ck import a8w8_blockscale_caps

# The legacy kernel name of a config: what legacy's tuned rows name and its log says.
LEGACY_PREFIX = "impl__flydsl_gfx942_fp8_blockscale__"
# The rows the sort hands on (`buf.ROWS`), read only by these GEMMs.
ROWS = "cleared_out"


def _backend():
    from aiter.ops.flydsl import fused_moe_fp8_blockscale_gfx942

    return fused_moe_fp8_blockscale_gfx942


def kernels_of(config) -> tuple:
    """The stage kernels `(kernel1, kernel2)` of backend config `config` (a `Config` or
    its string): GateUp, and the Down of its output mode, both of the 256-row block."""
    backend = _backend()
    if isinstance(config, str):
        config = backend.Config.from_string(config)
    family, block = kernel_names.FLYDSL942BS, backend.SORT_BLOCK_M
    return (
        f"{family}_moe1_m{block}",
        f"{family}_moe2_m{block}_{config.out_mode}",
    )


def config_of(kernel1, kernel2) -> str:
    """The backend config string whose stage kernels are `kernel1` and `kernel2`
    (`kernels_of`); ValueError for a pair that is no config."""
    for config in _backend().get_tune_space():
        if kernels_of(config) == (kernel1, kernel2):
            return config
    raise ValueError(
        f"{kernel1!r} and {kernel2!r} are no gfx942 FlyDSL FP8 block-scale pipeline"
    )


def legacy_kernels(kernel_name1, kernel_name2) -> tuple:
    """The kernels v2 holds for a legacy row's `(kernelName1, kernelName2)`: the stage
    kernels of a config of this backend (`impl__flydsl_gfx942_fp8_blockscale__<config>`,
    `kernels_of`), any other pair as is."""
    if not kernel_name1.startswith(LEGACY_PREFIX):
        return kernel_name1, kernel_name2
    return kernels_of(kernel_name1.removeprefix(LEGACY_PREFIX))


def legacy_label(kernel1, kernel2) -> str:
    """The legacy name of the config of the pair, which legacy logs."""
    return LEGACY_PREFIX + config_of(kernel1, kernel2)


def _row_config(row):
    """The backend config string of tuned `row`'s stage kernels, or None."""
    try:
        return config_of(
            str(row.get("kernelName1", "")), str(row.get("kernelName2", ""))
        )
    except ValueError:
        return None


def unsupported_reason(p) -> str | None:
    """Legacy `get_2stage_cfgs`'s check of a tuned row of this backend for the key of
    `p` (`dispatch_unsupported_reason`; None: the row runs), with the reason it
    discards the row for a call that cannot run it (`_exclude_flydsl_blockscale`, the
    extra `exclude_flydsl_blockscale`) first."""
    if p.extras.get("exclude_flydsl_blockscale"):
        return "excluded for this invocation"
    s, layout, features = p.shape, p.layout, p.features
    return _backend().dispatch_unsupported_reason(
        gfx=p.arch,
        model_dim=s.model_dim,
        inter_dim=s.inter_dim,
        expert=s.experts,
        topk=s.topk,
        dtype=p.out_dtype,
        q_dtype_a=p.act_in.dtype,
        q_dtype_w=p.w1.dtype,
        q_type=p.quant_type,
        use_g1u1=p.is_g1u1,
        activation=p.activation.activation,
        doweight_stage1="doweight_stage1" in features,
        weights_shuffled=p.fully_shuffled,
        has_bias=bool(features & {"bias1", "bias2"}),
        input_dtype=p.in_dtype,
        has_stage2_scatter="scatter" in features,
        has_a1_scale="a1_scale" in features,
        has_a2_scale="act_scales" in features and "a1_scale" not in features,
        hidden_pad=layout.hidden_pad,
        intermediate_pad=layout.intermediate_pad,
        gate_mode_is_separated=p.gate_mode is GateMode.SEPARATED
        and layout.gate_up_interleave is not True,
        # A SiLU clamp is discarded before this check (the segments apply none); a
        # Swiglu fails it on its activation first.
        swiglu_limit_active=p.activation.swiglu_limit is not None,
    )


@functools.cache
def warn_call_fallback(message):
    """Log `call_fallback`'s `message` once per process, as legacy's
    `_warn_flydsl_blockscale_fallback` logs it once per reason."""
    logger.warning(message)


def call_fallback(c) -> str:
    """Legacy `_fused_moe_impl`'s check of the prepared call `c` (`executor.Call`)
    against a resolved row of this backend: the warning it logs (`warn_call_fallback`)
    before it resolves the key again without the row, or "" where the call runs it."""
    reason = _backend().call_unsupported_reason(
        # The contiguous copy the launch takes anyway, so a strided input keeps the row.
        c["hidden_states"].contiguous(),
        c["w1"],
        c["w2"],
        c["w1_scale"],
        c["w2_scale"],
        c["a1_scale"],
        c["topk_ids"],
        c["num_local_tokens"],
        c.block_size_M,
        c.activation,
    )
    if reason is None:
        return ""
    return (
        "[fused_moe] the tuned gfx942 FlyDSL FP8 block-scale MoE cannot run this "
        f"call ({reason}); using default heuristics"
    )


def staged_fallback(p, row, found, keys=None):
    """For a `fused_moe_prepare_stage2` call (the problem's `staged` extra, which
    `LocalDispatch` sets where the call's key resolves to a plan legacy runs as one
    whole graph), whose separate stage 2 this pipeline does not have: `(RowRejection,
    pair)` where legacy's `_staged_2stage_cfgs` replaces a tuned `row` of this
    pipeline its check of the key keeps (`Gfx942BlockscaleGemm1.check_row`) by the CK
    block-scale pair (`flydsl_gfx942.ck_pair`; None: the default heuristics), run past
    the row checks; None for any other call or row. `found`: the `tuned_table.Found`
    of the row; `keys`: the keys the warning names (by default `p.log_keys()`)."""
    if not p.extras.get("staged") or _row_config(row) is None:
        return None
    pair = flydsl_gfx942.ck_pair(p, row, found)
    warning = (
        f"[fused_moe] discarding FlyDSL FP8 block-scale config for "
        f"{keys or p.log_keys()}: unsupported a staged call (separate stage 2); "
        "using " + flydsl_gfx942.fallback_name(pair)
    )
    return RowRejection(warning), pair


def runs_backend(plan) -> bool:
    """`plan` runs these segments."""
    return any(isinstance(c.segment, Gfx942BlockscaleSegment) for c in plan.segments)


class Gfx942BlockscaleSegment(Segment):
    """What the segments share: the problems whose tuned row legacy checks, on any
    arch (`Gfx942BlockscaleGemm1.check_row` discards those the backend does not run,
    as legacy does), and legacy's whole-graph run."""

    reach = "tuned"
    legacy_whole_graph = True

    @property
    def capabilities(self):
        """The CK block-scale formats on any arch, Swiglu at its built-in 7.0 (no
        Swiglu runs here: such a row reaches legacy's discard, `check_row`; another
        Swiglu clamp, as a SiLU one, is discarded as a row whose kernels do not apply
        it)."""
        return tuple(
            dataclasses.replace(cap, arch=None)
            for cap in with_clamps(a8w8_blockscale_caps(), FIXED_SWIGLU)
        )


class Gfx942BlockscaleGemm(Gfx942BlockscaleSegment):
    """What the two GEMM segments share: the tuned rows they run (`stage`), and the
    tuner's candidates."""

    prefixes = (kernel_names.FLYDSL942BS,)
    stage = 0

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.FLYDSL942BS
            and kernel.stage == self.stage
        )

    def fits_row(self, p, row) -> bool:
        """The row's two kernels are one backend config."""
        return _row_config(row) is not None

    def kernel_of(self, config) -> str:
        """Its kernel of backend config `config`."""
        return kernels_of(config)[self.stage - 1]

    def param_space(self, p):
        """The kernels of the configs legacy `FmoeTuner.e2e_tune` (`--e2e_tune`,
        `_flydsl_blockscale_e2e_candidates`) times for `p`: on gfx942, Silu or Gelu,
        without doweight_stage1, the shape at the token count
        (`shape_unsupported_reason`), each config of `get_tune_space()`; () where
        dispatch discards such a row (`unsupported_reason`)."""
        backend = _backend()
        s = p.shape
        if (
            not self.accepts(p)
            or p.arch != GFX942
            or p.activation.activation not in backend.ACTIVATIONS
            or "doweight_stage1" in p.features
            or unsupported_reason(p) is not None
            or backend.shape_unsupported_reason(
                s.m, s.model_dim, s.inter_dim, s.topk, s.experts
            )
            is not None
        ):
            return ()
        return tuple(
            dict.fromkeys(
                Params(kernel=self.kernel_of(config), block_m=backend.SORT_BLOCK_M)
                for config in backend.get_tune_space()
            )
        )


def _launch(run, stage, fn, *args):
    """Run `fn(*args)` as a launch of the call, as part of a v2 call (the backend sorts
    through `aiter.fused_moe.moe_sorting`, `hooks.run_on_v2`): recorded for a benchmark
    and held until the run returns."""
    call = functools.partial(hooks.run_on_v2, fn, *args)
    hooks.record_kernel(stage, call)
    run.held.append(call)
    return call()


def _plan_config(run) -> str:
    """The backend config string of `run`'s plan (its stage kernels)."""
    plan = run.plan
    return config_of(
        plan.covering(Op.GEMM1).params["kernel"],
        plan.starting(Op.GEMM2).params["kernel"],
    )


def check_request(run) -> None:
    """The checks legacy's `run_flydsl_moe_fp8_blockscale_gfx942_impl` makes on the
    request `_fused_moe_impl` builds for `run`'s call (NotImplementedError)."""
    c = run.c
    _backend().check_request(
        w1=c["w1"],
        w2=c["w2"],
        bias1=c["bias1"],
        bias2=c["bias2"],
        doweight_stage1=c["doweight_stage1"],
        a2_scale=c["a2_scale"],
        hidden_pad=c["hidden_pad"],
        intermediate_pad=c["intermediate_pad"],
        gate_mode=c.gate_mode,
        activation=c.activation,
        quant_type=c.quant_type,
        dtype=c.dtype,
        ksplit=run.metadata.ksplit,
        swiglu_limit=caller_swiglu_limit(c.activation, c["swiglu_limit"]),
        q_dtype_a=run.q_dtype_a,
        w1_global_scale=c["w1_global_scale"],
        w2_global_scale=c["w2_global_scale"],
    )


def prepare_and_sort(run, config):
    """`(call, routing)`: the call as the backend runs it at `config`
    (`fused_moe_fp8_blockscale_gfx942.PreparedCall`, after its checks, which raise
    where legacy's raise), and its sort's routing."""
    backend = _backend()
    c = run.c
    call = backend.prepare(
        c["hidden_states"],
        c["w1"],
        c["w2"],
        c["topk_weight"],
        c["topk_ids"],
        c["w1_scale"],
        c["w2_scale"],
        c["a1_scale"],
        c["expert_mask"],
        c["num_local_tokens"],
        c["moe_sorting_dispatch_policy"],
        config,
        c["output"],
        run.block_size_M,
        c.activation,
    )
    return call, backend.sort(call)


class Routed(NamedTuple):
    """`run.values["sorted"]`: the call as the backend prepared it
    (`fused_moe_fp8_blockscale_gfx942.PreparedCall`) and its sort's routing."""

    call: object
    routing: object


class Gfx942BlockscaleSort(Gfx942BlockscaleSegment):
    """The backend's checks of the call, the activation quant, the output buffer, the
    sort and the output cleared for the Down (`fused_moe_fp8_blockscale_gfx942.
    prepare` and `sort`). A call without tokens is answered here, as legacy
    `_fused_moe_impl` answers it before it builds the request: an empty output."""

    name = "flydsl942bs.sort"
    covers = (Op.SORT, Op.QUANT_A1)

    def reads(self, p):
        return (CALL_INPUT,)

    def produces(self, p, params):
        return Buf("tokens", p.act_in, scales="transposed")

    def side_outputs(self, p, params):
        return (Buf("sorted", None, rows=ROWS),)

    def execute(self, run, params):
        c = run.c
        if c.M == 0:
            run.done = True
            run.values["out"] = torch.empty(
                (0, c.model_dim), dtype=run.dtype, device=run.device
            )
            return
        check_request(run)
        call, routing = _launch(run, "sort", prepare_and_sort, run, _plan_config(run))
        run.values["tokens"] = (call.a1, call.a1_scale_t)
        run.values["sorted"] = Routed(call, routing)


def _check_kernel(call, kernel_name, stage):
    if kernels_of(call.config)[stage - 1] != kernel_name:
        raise AssertionError(
            f"the call runs {kernels_of(call.config)}, not {kernel_name!r}"
        )


def gate_up(call, routing, *, kernelName):
    """Stage 1, which runs `kernelName`: GateUp
    (`fused_moe_fp8_blockscale_gfx942.gate_up`)."""
    _check_kernel(call, kernelName, 1)
    return _backend().gate_up(call, routing)


def down(call, routing, inter, *, kernelName):
    """Stage 2, which runs `kernelName`: the Down of its output mode
    (`fused_moe_fp8_blockscale_gfx942.down`)."""
    _check_kernel(call, kernelName, 2)
    return _backend().down(call, routing, inter)


class Gfx942BlockscaleGemm1(Gfx942BlockscaleGemm):
    """GateUp of the sorted routes, writing GEMM2's FP8 input with its scales. A tuned
    row of the backend is discarded as legacy discards it (`check_row`)."""

    name = "flydsl942bs.gemm1"
    covers = (Op.GEMM1, Op.QUANT_INTER)
    stage = 1

    def reads(self, p):
        return (
            Buf("tokens", p.act_in, scales="transposed"),
            Buf("sorted", None, rows=ROWS),
        )

    def produces(self, p, params):
        return Buf("inter", p.act_in, rows="expert_sorted", scales="transposed")

    def legacy_label(self, kernel1, kernel2):
        return legacy_label(kernel1, kernel2)

    def check_row(self, p, row, kernel_name1="", fallback=None, exact=False, keys=None):
        """Legacy's check of the row for the key (`unsupported_reason`), with its
        warning, which names `keys` (by default `p.log_keys()`). `fallback` and
        `exact`, which the resolver passes a whole-graph stage 1, change nothing:
        legacy runs the default heuristics in place of such a row, whatever activation
        it is keyed on."""
        unsupported = unsupported_reason(p)
        if unsupported is None:
            return None
        return RowRejection(
            f"[fused_moe] discarding FlyDSL FP8 block-scale config for "
            f"{keys or p.log_keys()}: unsupported {unsupported}; using default "
            "heuristics"
        )

    def build(self, p, params):
        return functools.partial(gate_up, kernelName=params.kernel)

    def execute(self, run, params):
        routed = run.values["sorted"]
        run.values["inter"] = _launch(
            run, "stage1", run.metadata.stage1, routed.call, routed.routing
        )


class Gfx942BlockscaleGemm2(Gfx942BlockscaleGemm):
    """Down of GateUp's rows into the output the sort cleared: atomic or single-store,
    as its kernel names."""

    name = "flydsl942bs.gemm2"
    covers = (Op.GEMM2, Op.REDUCE)
    stage = 2

    def reads(self, p):
        return (
            Buf("inter", p.act_in, rows="expert_sorted", scales="transposed"),
            Buf("sorted", None, rows=ROWS),
        )

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def build(self, p, params):
        return functools.partial(down, kernelName=params.kernel)

    def execute(self, run, params):
        routed, inter = run.values["sorted"], run.values["inter"]
        run.values["out"] = _launch(
            run, "stage2", run.metadata.stage2, routed.call, routed.routing, inter
        )


# The segments of this pipeline, as a path lists them.
SEGMENTS = (
    Gfx942BlockscaleSort(),
    Gfx942BlockscaleGemm1(),
    Gfx942BlockscaleGemm2(),
)
