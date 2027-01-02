# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The gfx942 FlyDSL MoE pipelines (`aiter.ops.flydsl.fused_moe_gfx942`) as segments.

The backend runs one of three pipelines, each a chain of launches, chosen by its config
and the call's token count:

- prefill (the config's `use_prefill`): `flydsl942.sort` (the routes in BLOCK_M blocks,
  with each route's sorted row), `flydsl942.gemm1` (the activation quant, Gate/Up and
  the intermediate quant, which the 16-row block-scale Gate/Up does in its epilogue and
  BF16 weights skip), then `flydsl942.gemm2` (Down, a row per sorted route) and
  `flydsl942.reduce` (the routing sum), or `flydsl942.gemm2_atomic` (the atomic Down,
  adding each route into the output the sort zeroed);
- decode: `flydsl942.sort_decode`, `flydsl942.gemm1_decode` and `flydsl942.gemm2_decode`:
  the split-K kernels on the sorted routes from 2 to 256 tokens, and the batch-1 kernels
  on the routes as they are, unsorted, for one token or a direct config (`_True`),
  which take the place of the sort.

Each stage 1 quantizes the caller's activations itself and writes GEMM2's input format:
the generic quant segments pass other arguments (a row count, the routed per_1x128
entry, the HIP per-tensor quant), and they would compose with these GEMMs on the same
formats into plans no backend runs. The two sorts hand on their own `sorted` rows
(`buf.ROWS`), so these GEMMs follow no other sort and no other GEMM follows them.

Tuned rows name the two stages' kernels (`kernels_of`, `config_of`: a pair is one
backend config): the shipped legacy rows `impl__flydsl_gfx942__<config>` are converted
to that pair (`legacy_kernels`). Legacy runs these pipelines as one whole graph, as
these segments declare (`Segment.legacy_whole_graph`): one log line naming the config
(`legacy_label`), no lookup after the sort, and the backend's own checks of the call,
which the sorts run before any launch and raise as legacy raises. A per_1x128 row falls
back to the CK block-scale pair where its kernels cannot run the call
(`gfx942_blockscale`, `Gfx942Gemm1.check_row`) and for a `fused_moe_prepare_stage2`
call, which needs the separate stage 2 legacy's whole graph does not have
(`staged_blockscale`); any other plan of these pipelines raises legacy's error for such
a call before it runs (`LocalDispatch.run`). The ranking runs legacy's defaults: a
gfx942 per-token FP8 SiLU clamp CK stage 1 cannot apply (`flydsl_clamps_by_default`),
and a gfx942 FP8 Swiglu clamp other than the 7.0 CK and ASM build in
(`flydsl_applies_swiglu`); and the deterministic FP8 pipeline (`deterministic.STRUCTURES`)
runs the prefill segments at the config of its tile.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
Please do not modify this code without coordinating with the moev2 owners (@qli88). See
aiter/moev2/README.md.
"""

import dataclasses
import functools
import logging
import re
from typing import NamedTuple

import torch

from aiter import ActivationType, QuantType, dtypes
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.moe_limits import SWIGLU_DEFAULT_LIMIT, caller_swiglu_limit

from .. import hooks
from ..archs import GFX942
from ..dispatch import kernel_names
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import FrozenMap, ScaleSpec
from . import deterministic
from .base import RUNTIME, RUNTIME_CLAMPS, Params, RowRejection, Segment, with_clamps
from .ck import (
    a8w8_blockscale_caps,
    a8w8_per_tensor_caps,
    a8w8_per_token_caps,
    a16w16_caps,
)

# The legacy kernel name of a config: what legacy's tuned rows name and its log says.
LEGACY_PREFIX = "impl__flydsl_gfx942__"
PREFILL = "prefill"
DECODE = "decode"

_PREFIX = "flydsl942_moe"
_DOWN = re.compile(
    r"(?P<down>default|atomic|1x4_64x256|8x1_compact)(?:_pad(?P<pad>\d+))?"
    r"(?:_s(?P<split>\d+))?(?P<al>_al)?"
)


def _backend():
    from aiter.ops.flydsl import fused_moe_gfx942

    return fused_moe_gfx942


def kernels_of(config) -> tuple:
    """The stage kernels `(kernel1, kernel2)` of backend config `config` (a `Config` or
    its string): stage 1 the Gate/Up tile (`direct` for the batch-1 algorithm), stage 2
    the Down (its path, output padding, split and `al`), both `nt` with the
    non-temporal weight loads; a decode stage 2 `sk` with the split-K batch-1 Down."""
    if isinstance(config, str):
        config = _backend().Config.from_string(config)
    pipeline = PREFILL if config.use_prefill else DECODE
    nt = "_nt" if config.weight_nt else ""
    kernel1 = (
        f"{_PREFIX}1_{pipeline}_m{config.BLOCK_M}n{config.BLOCK_N}k{config.BLOCK_K}"
        f"{'_direct' if config.use_batch1_algorithm else ''}{nt}"
    )
    kernel2 = f"{_PREFIX}2_{pipeline}_m{config.BLOCK_M}"
    if config.use_prefill:
        kernel2 += f"_{config.down_path}"
        if config.down_output_padding_bytes:
            kernel2 += f"_pad{config.down_output_padding_bytes}"
        if config.down_split:
            kernel2 += f"_s{config.down_split}"
        if config.atomic_after_loads:
            kernel2 += "_al"
    elif config.batch1_splitk_down:
        kernel2 += "_sk"
    return kernel1, kernel2 + nt


@functools.lru_cache(maxsize=1024)
def config_of(kernel1, kernel2) -> str:
    """The backend config string whose stage kernels are `kernel1` and `kernel2`
    (`kernels_of`); ValueError for a pair that is no config."""
    k1, k2 = kernel_names.try_parse(kernel1), kernel_names.try_parse(kernel2)
    if not (
        k1 is not None
        and k2 is not None
        and k1.family == k2.family == kernel_names.FLYDSL942
        and (k1.stage, k2.stage) == (1, 2)
        and k1["pipeline"] == k2["pipeline"]
        and k1["tile_m"] == k2["tile_m"]
    ):
        raise ValueError(f"{kernel1!r} and {kernel2!r} are no gfx942 FlyDSL pipeline")
    opts1, opts2 = "_".join(k1["opts"]), "_".join(k2["opts"])
    options = ["nt"] if opts1.endswith("nt") else []
    prefill = k1["pipeline"] == PREFILL
    down, padding = "default", 0
    if prefill:
        m = _DOWN.match(opts2)
        if m is None:
            raise ValueError(f"{kernel2!r} names no Down path")
        down, padding = m["down"], int(m["pad"] or 0)
        if m["split"]:
            options.append(f"s{m['split']}")
        if m["al"]:
            options.append("al")
    elif opts2.removesuffix("nt").removesuffix("_") == "sk":
        options.append("sk")
    direct = "_True" if opts1.removesuffix("nt").rstrip("_") == "direct" else ""
    config = (
        f"{k1['tile_m']}_{k1['tile_n']}_{k1['tile_k']}_{prefill}{direct}:{down}:"
        f"{padding}{':' + '-'.join(options) if options else ''}"
    )
    try:
        parsed = _backend().Config.from_string(config)
    except ValueError as error:
        raise ValueError(f"{kernel1!r} and {kernel2!r}: {error}") from None
    if kernels_of(parsed) != (kernel1, kernel2):
        raise ValueError(f"{kernel1!r} and {kernel2!r} are no gfx942 FlyDSL pipeline")
    return parsed.to_string()


def legacy_kernels(kernel_name1, kernel_name2) -> tuple:
    """The kernels v2 holds for a legacy row's `(kernelName1, kernelName2)`: the stage
    kernels of a gfx942 FlyDSL whole-graph config (`impl__flydsl_gfx942__<config>`,
    `kernels_of`), any other pair as is."""
    if not kernel_name1.startswith(LEGACY_PREFIX):
        return kernel_name1, kernel_name2
    return kernels_of(kernel_name1.removeprefix(LEGACY_PREFIX))


def legacy_label(kernel1, kernel2) -> str:
    """The legacy name of the config of the pair, which legacy logs."""
    return LEGACY_PREFIX + config_of(kernel1, kernel2)


def _row_config(row):
    """The backend `Config` of tuned `row`'s stage kernels, or None."""
    try:
        config = config_of(
            str(row.get("kernelName1", "")), str(row.get("kernelName2", ""))
        )
    except ValueError:
        return None
    return _backend().Config.from_string(config)


def _gfx942_blockscale_ck_cfg(cfg, model_dim, inter_dim, activation, doweight_stage1):
    """Legacy `fused_moe._gfx942_blockscale_ck_cfg`: the CK block-scale pair these
    shapes were tuned to before their rows named FlyDSL, as a tuned row, or None."""
    act = {ActivationType.Silu: "silu", ActivationType.Gelu: "gelu"}.get(activation)
    if act is None or model_dim % 128 != 0 or inter_dim % 128 != 0:
        return None
    if model_dim % 256 == 0 and inter_dim % 256 == 0:
        tile, block_m = "256x16x128x256_1x4_MulABScaleExpertWeightA8W8blkscale_v1", 16
    else:
        tile, block_m = "256x64x128x128_1x4_MulABScaleExpertWeightA8W8blkscale_v3", 64
    weight1 = int(bool(doweight_stage1))
    stem = f"{tile}_Nswizzle0_Quant4_MulRoutedWeight"
    return dict(
        cfg,
        kernelName1=f"moe_ck2stages_gemm1_{stem}{weight1}_{act}_F8_F8_B16",
        kernelName2=f"moe_ck2stages_gemm2_{stem}{1 - weight1}_F8_F8_B16",
        block_m=block_m,
        ksplit=0,
        run_1stage=False,
    )


# The quant type names of `run_flydsl_moe_gfx942`'s FP8 configs.
_FP8_QUANT_NAMES = {
    QuantType.per_Token: "ptpc",
    QuantType.per_Tensor: "per_tensor",
    QuantType.per_1x128: "per_1x128",
}


def _gfx942_default_layout(p) -> bool:
    """A gfx942 g1u1 call the default pipelines run: preshuffled weights, gate and up
    separated (`gate_mode`, and w1 not tagged `gate_up_interleave=True`), bf16 input,
    and no bias, prequantized activations, scatter, padding or EP."""
    return (
        p.arch == GFX942
        and p.is_g1u1
        and p.fully_shuffled
        and p.gate_mode is GateMode.SEPARATED
        and p.layout.gate_up_interleave is not True
        and p.in_dtype in (None, dtypes.bf16)
        and not p.features & {"bias1", "bias2", "act_scales", "scatter"}
        and not (p.layout.hidden_pad or p.layout.intermediate_pad)
        and not p.is_ep
    )


def flydsl_clamps_by_default(p) -> bool:
    """Legacy `get_2stage_cfgs` runs a gfx942 per-token FP8 SiLU it clamps, where CK's
    clamping stage 1 cannot (`inter_dim` not a multiple of 128, or activations other
    than FP8), on the backend's default config (`fused_moe_gfx942.default_config`),
    which clamps."""
    ck_clamps = p.shape.inter_dim % 128 == 0 and p.act_in.dtype == dtypes.fp8
    return (
        _gfx942_default_layout(p)
        and p.activation.activation == ActivationType.Silu
        and p.activation.swiglu_limit is not None
        and not ck_clamps
        and p.quant_type == QuantType.per_Token
        and p.w1.dtype == dtypes.fp8
        and "doweight_stage1" not in p.features
    )


def flydsl_applies_swiglu(p) -> bool:
    """A gfx942 FP8 Swiglu with a clamp other than the 7.0 CK and ASM build in (legacy
    runs them at 7.0), which the backend applies: fnuz weights and activations,
    per-token, per-tensor or per_1x128, bf16 output (with stage-1 routing weights
    too)."""
    return (
        _gfx942_default_layout(p)
        and p.activation.kind == "swiglu"
        and p.activation.swiglu_limit != SWIGLU_DEFAULT_LIMIT
        and p.quant_type in _FP8_QUANT_NAMES
        and {p.w1.dtype, p.w2.dtype, p.act_in.dtype} == {torch.float8_e4m3fnuz}
        and p.out_dtype == dtypes.bf16
    )


def default_prefill(p) -> bool:
    """The default config of a problem the ranking runs on these pipelines is a
    prefill one: past 256 tokens (`fused_moe_gfx942.default_config`), and for a
    per_1x128 Swiglu, whose decode and batch-1 kernels run no Swiglu, at any count."""
    return p.shape.m > 256 or (
        p.quant_type == QuantType.per_1x128 and p.activation.kind == "swiglu"
    )


def _decode_cannot_run(shape) -> bool:
    """The decode and batch-1 kernels run up to 256 tokens, with `model_dim` a multiple
    of 256, as their split-K and batch-1 kernels assert. `Config.unsupported_reason`
    checks `inter_dim`, whose step depends on the weights."""
    return shape.m > 256 or shape.model_dim % 256


def _default_config(p):
    """The config legacy runs without a tuned row: for a call of the deterministic FP8
    pipeline (`CallFacts.deterministic`), the prefill config of its tile, which legacy
    chose; else `fused_moe_gfx942.default_config` for the call's token count (the
    prefill pipeline at any for a per_1x128 Swiglu, `default_prefill`) where legacy
    runs it (`flydsl_clamps_by_default`) or where it applies a Swiglu clamp CK and ASM
    do not (`flydsl_applies_swiglu`); None elsewhere, and where the backend would
    refuse the call: an output other than the bf16 input (it converts no dtype),
    activations or weights other than fnuz FP8 (the FP8 dtype it runs), a shape the
    config does not run, or a caller's `block_size_M` other than its BLOCK_M (but for
    per_1x128, whose row block is internal to the backend)."""
    pipeline = p.call.deterministic
    if pipeline[:1] == (deterministic.FP8,):
        return pipeline[1]
    if flydsl_clamps_by_default(p):
        prefill = False
    elif flydsl_applies_swiglu(p):
        prefill = p.quant_type == QuantType.per_1x128
    else:
        return None
    backend = _backend()
    if p.out_dtype != dtypes.bf16:
        return None
    if {p.act_in.dtype, p.w1.dtype} != {torch.float8_e4m3fnuz}:
        return None
    s = p.shape
    config = backend.default_config(s.m, prefill=prefill)
    parsed = backend.Config.from_string(config)
    if not parsed.use_prefill and _decode_cannot_run(s):
        return None
    block_size_M = p.extras.get("block_size_M")
    if (
        block_size_M is not None
        and block_size_M != parsed.BLOCK_M
        and p.quant_type != QuantType.per_1x128
    ):
        return None
    args = (s.m, s.model_dim, s.inter_dim, s.experts, s.topk, p.quant_type)
    return config if backend.config_runs(config, *args) else None


def _flydsl_unsupported(p, gelu_row):
    """What of the call a tuned row of these pipelines cannot run, as legacy
    `get_2stage_cfgs` discards a gfx942 FlyDSL whole-graph row (None: nothing); GELU on
    a row keyed on it (`gelu_row`)."""
    if not p.fully_shuffled:
        return "both w1 and w2 must be marked is_shuffled=True"
    if "bias1" in p.features or "bias2" in p.features:
        return "per-expert bias"
    if p.in_dtype is not None and p.in_dtype != dtypes.bf16:
        return f"activation dtype {p.in_dtype}"
    if "scatter" in p.features:
        return "stage2_scatter"
    if "act_scales" in p.features:
        return "prequantized activations"
    if p.layout.hidden_pad:
        return "hidden/intermediate padding"
    if p.gate_mode is not GateMode.SEPARATED:
        return f"gate mode {p.gate_mode.value!r}"
    if (
        p.activation.activation not in (ActivationType.Silu, ActivationType.Swiglu)
        and not gelu_row
    ):
        return f"activation {p.activation.activation}"
    return None


def _intermediate_pad_reason(p, config_string):
    """Why config `config_string` cannot run the call's intermediate_pad, or None."""
    if not p.layout.intermediate_pad:
        return None
    return _backend().intermediate_pad_reason(
        config_string,
        p.shape.inter_dim,
        p.layout.intermediate_pad,
        p.quant_type == QuantType.No and p.w1.dtype == dtypes.bf16,
    )


def gfx942_blockscale(p, row, logs, found):
    """For a gfx942 per_1x128 call whose tuned row names these pipelines, as in legacy
    `get_2stage_cfgs`: `(row, pair)`, the row to run (None: the default heuristics,
    with the line legacy logs appended to `logs`; the CK block-scale pair, run past
    the row checks, for a Swiglu on a row of the batch-1 kernels, which have none) and
    the CK block-scale pair it falls back to where its kernels cannot run the call
    (None: the default heuristics). Other calls keep `(row, None)`. `found`: the
    `tuned_table.Found` the row was selected from (whether it is keyed on the call's
    activation, and the CK row it replaced)."""
    config = _blockscale_config(p, row)
    if config is None:
        return row, None
    label = legacy_label(row["kernelName1"], row["kernelName2"])
    activation = p.activation.activation
    if not found.exact:
        # The CK rows these rows replaced name their activation, so they were never in
        # the activation-agnostic table: such a call had no tuned row.
        line = (
            f"[fused_moe] FlyDSL block-scale config {label!r} is tuned for "
            f"another activation than {p.log_keys()}; using default heuristics"
        )
        logs.append((logging.INFO, line))
        return None, None
    backend = _backend()
    pair = ck_pair(p, row, found)
    if (
        "num_local_tokens" in p.features
        and config.use_prefill
        and pair is not None
        and config.BLOCK_M > pair["block_m"] == 16
        and p.shape.model_dim % 512 == 0
        # The 16-row pipeline has its own shape limits (inter_dim % 256, ...).
        and backend.config_runs(
            backend.BLOCK_SCALE_SORTED_CONFIG,
            p.shape.m,
            p.shape.model_dim,
            p.shape.inter_dim,
            p.shape.experts,
            p.shape.topk,
            QuantType.per_1x128,
        )
    ):
        # The live row count is a device value: with few rows a 32/64-row tile pads
        # every expert more than the pair's 16-row one, and the 16-row pipeline does not.
        kernel1, kernel2 = kernels_of(backend.BLOCK_SCALE_SORTED_CONFIG)
        row = dict(row, kernelName1=kernel1, kernelName2=kernel2, block_m=16)
        label = legacy_label(kernel1, kernel2)
    if activation == ActivationType.Swiglu and not config.use_prefill:
        line = (
            f"[fused_moe] FlyDSL block-scale config {label!r} for {p.log_keys()} does "
            "not run SwiGLU (the batch-1 kernels have no SwiGLU); using "
            + fallback_name(pair)
        )
        logs.append((logging.WARNING, line))
        return pair, None
    return row, pair


def ck_pair(p, row, found):
    """The CK block-scale pair a gfx942 per_1x128 FlyDSL `row` falls back to, as a
    tuned row (None: the default heuristics): the CK row it replaced, where its table
    keeps one at the row's tier (legacy's `_replaced_ck_row`), else
    `_gfx942_blockscale_ck_cfg`'s. `found`: the `tuned_table.Found` of the row."""
    replaced, replaced_tier = found.replaced
    if (
        replaced is not None
        and replaced_tier == found.tier
        and str(replaced.get("kernelName1", "")).startswith("moe_ck2stages")
    ):
        return dict(replaced)
    return _gfx942_blockscale_ck_cfg(
        row,
        p.shape.model_dim,
        p.shape.inter_dim,
        p.activation.activation,
        "doweight_stage1" in p.features,
    )


def _blockscale_config(p, row):
    """The backend `Config` of tuned `row` where `p` is a gfx942 per_1x128 FP8 call
    and the row names these pipelines, else None."""
    if not (
        p.arch == GFX942
        and p.quant_type == QuantType.per_1x128
        and p.w1.dtype == dtypes.fp8
    ):
        return None
    return _row_config(row)


def fallback_name(pair) -> str:
    """What a log line says a call gets in place of its FlyDSL block-scale row."""
    if pair is None:
        return "default heuristics"
    return f"the CK block-scale pair (block_m={pair['block_m']})"


def staged_blockscale(p, row, pair):
    """For a `fused_moe_prepare_stage2` call (the problem's `staged` extra, which
    `LocalDispatch` sets where the call's key resolves to a plan legacy runs as one
    whole graph), whose separate stage 2 legacy's whole graph does not have:
    `(RowRejection, pair)` where legacy's `_staged_2stage_cfgs` replaces `row`, a
    per_1x128 row of these pipelines as `gfx942_blockscale` gave it, by its CK `pair`
    (None: the default heuristics); None for any other call or row."""
    if not p.extras.get("staged") or _blockscale_config(p, row) is None:
        return None
    label = legacy_label(row["kernelName1"], row["kernelName2"])
    warning = (
        f"[fused_moe] FlyDSL block-scale config {label!r} for {p.log_keys()} does "
        "not run a staged call (separate stage 2); using " + fallback_name(pair)
    )
    return RowRejection(warning), pair


_SWIGLU = FrozenMap({"swiglu": frozenset({RUNTIME})})


class Gfx942Segment(Segment):
    """What the gfx942 FlyDSL segments share: the formats the backend runs (Swiglu at
    the call's clamp; SiLU too for the per-token and 1x128 pipelines,
    `fused_moe_gfx942.runs_clamped_silu`), and legacy's whole-graph run."""

    legacy_whole_graph = True

    def legacy_label(self, kernel1, kernel2):
        return legacy_label(kernel1, kernel2)

    @property
    def capabilities(self):
        return (
            with_clamps(a8w8_per_tensor_caps(), _SWIGLU)
            + with_clamps(
                a8w8_per_token_caps() + a8w8_blockscale_caps(), RUNTIME_CLAMPS
            )
            + with_clamps(a16w16_caps(), _SWIGLU)
        )


class CallRouting(NamedTuple):
    """`run.values["sorted"]` of these pipelines: the call as the backend prepared it
    (`fused_moe_gfx942.PreparedCall`) and its sort's routing (None where the batch-1
    kernels read the routes unsorted)."""

    call: object
    routing: object


class RoutedRows(NamedTuple):
    """`run.values["routed_out"]` of the prefill Down: a row per sorted route, and
    what the routing sum reads besides (the routing, the row count)."""

    call: object
    routing: object
    rows: torch.Tensor
    block_count: torch.Tensor | None


def _launch(run, stage, fn, *args):
    """Run `fn(*args)` as a launch of the call, as part of a v2 call (the backend
    sorts through `aiter.fused_moe.moe_sorting`, `hooks.run_on_v2`): recorded for a
    benchmark and held until the run returns."""
    call = functools.partial(hooks.run_on_v2, fn, *args)
    hooks.record_kernel(stage, call)
    run.held.append(call)
    return call()


def _plan_config(run):
    """The backend config string of `run`'s plan (its stage kernels)."""
    plan = run.plan
    return config_of(
        plan.covering(Op.GEMM1).params["kernel"],
        plan.starting(Op.GEMM2).params["kernel"],
    )


class Gfx942Sort(Gfx942Segment):
    """The prefill pipeline's sort (`fused_moe_gfx942.prefill_sort`), after the
    backend's checks of the call, which raise as legacy raises before its first
    launch. A call without tokens is answered here, as legacy `_fused_moe_impl`
    answers it before it builds the request: an empty output."""

    name = "flydsl942.sort"
    covers = (Op.SORT, Op.SORT)
    pipeline = PREFILL
    rows = "route_rows"

    def reads(self, p):
        return ()

    def produces(self, p, params):
        return Buf("sorted", None, rows=self.rows)

    def default_params(self, p):
        return Params() if self.reach == "ranked" else None

    def execute(self, run, params):
        c = run.c
        if c.M == 0:
            run.done = True
            run.values["out"] = torch.empty(
                (0, c.model_dim), dtype=run.dtype, device=run.device
            )
            return
        call = prepare(run, _plan_config(run))
        if (call.pipeline == _backend().PREFILL) != (self.pipeline == PREFILL):
            raise AssertionError(f"{self.name} sorts no {call.pipeline} pipeline")
        run.values["sorted"] = CallRouting(call, self.sort(run, call))

    def sort(self, run, call):
        return _launch(run, "sort", _backend().prefill_sort, call)


def prepare(run, config):
    """The call of `run` as the backend runs it at `config`
    (`fused_moe_gfx942.PreparedCall`), after its checks, which raise where legacy's
    `run_flydsl_moe_gfx942_impl` raises on the request `_fused_moe_impl` builds."""
    backend = _backend()
    c = run.c
    hidden_states, w1 = c["hidden_states"], c["w1"]
    backend.check_request(
        backend.Config.from_string(config),
        w1=w1,
        w2=c["w2"],
        bias1=c["bias1"],
        bias2=c["bias2"],
        a1_scale=c["a1_scale"],
        a2_scale=c["a2_scale"],
        hidden_pad=c["hidden_pad"],
        gate_mode=c.gate_mode,
        dtype=c.dtype,
        hidden_states=hidden_states,
        quant_type=c.quant_type,
        block_size_m=run.block_size_M,
        ksplit=run.metadata.ksplit,
        q_dtype_a=run.q_dtype_a,
        q_dtype_w=w1.dtype,
    )
    return backend.prepare(
        hidden_states,
        w1,
        c["w2"],
        c["topk_weight"],
        c["topk_ids"],
        c.activation,
        c.quant_type,
        c["w1_scale"],
        c["w2_scale"],
        c["expert_mask"],
        c["num_local_tokens"],
        c["moe_sorting_dispatch_policy"],
        config,
        # The backend keys its compiles on the caller's value: AOT prebuilds a
        # Swiglu's None, not the 7.0 it means.
        caller_swiglu_limit(c.activation, c["swiglu_limit"]),
        bool(c["doweight_stage1"]),
        c["intermediate_pad"],
    )


class Gfx942SortDecode(Gfx942Sort):
    """The decode pipeline's sort (`fused_moe_gfx942.decode_sort`), or none where the
    batch-1 kernels run (one token, or a direct config): they read the routes as they
    are."""

    name = "flydsl942.sort_decode"
    pipeline = DECODE
    rows = "decode"

    def sort(self, run, call):
        if call.pipeline == _backend().BATCH1:
            return None
        return _launch(run, "sort", _backend().decode_sort, call)


def _gemm_space(p, pipeline):
    """`(kernel1, kernel2, block_m)` of each config legacy `FmoeTuner.e2e_tune`
    (`--e2e_tune`) times and keeps for `p` on `pipeline`: those of `get_tune_space()`
    its shape probe (`Config.unsupported_reason` without the quant type) keeps where
    `run_flydsl_moe_gfx942` runs: bf16 output, g1u1, no doweight (the tuner refuses
    it); bf16 weights unquantized or fp8 fnuz weights per-token, per-tensor or
    per-1x128; Silu, Swiglu or Gelu; the config valid for the call's quant type
    (per-1x128 Swiglu only on the prefill pipeline); the decode configs up to 256
    tokens, with `model_dim` a multiple of 256 and `inter_dim` of 64 (32 for bf16
    weights), as their split-K and batch-1 kernels assert; the call's intermediate_pad
    where the config runs it. None where dispatch discards a row of these pipelines
    (`Gfx942Gemm1.check_row`, the row keyed on the call's activation as a tuned one
    is), or EP."""
    if (
        not p.is_g1u1
        or p.out_dtype != dtypes.bf16
        or "doweight_stage1" in p.features
        or p.is_ep
    ):
        return ()
    operand_dtypes = {p.w1.dtype, p.w2.dtype, p.act_in.dtype}
    bf16 = p.quant_type == QuantType.No and operand_dtypes == {dtypes.bf16}
    fp8 = p.quant_type in _FP8_QUANT_NAMES and operand_dtypes == {torch.float8_e4m3fnuz}
    gelu = p.activation.activation == ActivationType.Gelu
    if not (bf16 or fp8) or _flydsl_unsupported(p, gelu) is not None:
        return ()
    backend = _backend()
    s = p.shape
    probe = backend._Problem(
        batch=s.m,
        experts=s.experts,
        gateup_dim=2 * s.inter_dim,
        hidden_dim=s.model_dim,
        model_dim=s.model_dim,
        inter_dim=s.inter_dim,
        topk=s.topk,
        quant_type="no" if bf16 else "",
        intermediate_pad=p.layout.intermediate_pad,
    )
    problems = [probe]
    if fp8:
        problems.append(
            dataclasses.replace(probe, quant_type=_FP8_QUANT_NAMES[p.quant_type])
        )
    block_scale_swiglu = (
        p.quant_type == QuantType.per_1x128
        and p.activation.activation == ActivationType.Swiglu
    )
    out = []
    for config_string in backend.get_tune_space():
        config = backend.Config.from_string(config_string)
        if config.use_prefill != (pipeline == PREFILL):
            continue
        if any(config.unsupported_reason(q) is not None for q in problems):
            continue
        if not config.use_prefill and (_decode_cannot_run(s) or block_scale_swiglu):
            continue
        out.append((*kernels_of(config), config.BLOCK_M))
    return tuple(out)


class Gfx942Gemm1(Gfx942Segment):
    """The prefill pipeline's stage 1 (`fused_moe_gfx942.prefill_gate_up`): the
    activation quant, Gate/Up and the intermediate quant (in the 16-row block-scale
    Gate/Up's epilogue; none for BF16 weights). It owns the prefill stage-1 kernels;
    a tuned row it cannot run is discarded as legacy discards a whole-graph row
    (`check_row`)."""

    name = "flydsl942.gemm1"
    prefixes = (kernel_names.FLYDSL942,)
    covers = (Op.QUANT_A1, Op.QUANT_INTER)
    pipeline = PREFILL
    sorted_rows = "route_rows"

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.FLYDSL942
            and kernel.stage == 1
            and kernel["pipeline"] == self.pipeline
        )

    def fits_row(self, p, row) -> bool:
        """The row's two kernels are one backend config."""
        return _row_config(row) is not None

    def reads(self, p):
        return (CALL_INPUT, Buf("sorted", None, rows=self.sorted_rows))

    def produces(self, p, params):
        return Buf("inter", self.inter_format(p))

    def inter_format(self, p):
        return p.act_in

    def check_row(self, p, row, kernel_name1="", fallback=None, exact=False, keys=None):
        """As `Segment.check_row`, for legacy's checks of a whole-graph row; `fallback`
        is the CK pair a rejected gfx942 block-scale row runs instead
        (`gfx942_blockscale`), for the warning; `exact`: the row is keyed on the call's
        activation (a GELU row runs only then); `keys`: the keys the warning names (by
        default `p.log_keys()`)."""
        config = _row_config(row)
        unsupported = _flydsl_unsupported(
            p, gelu_row=p.activation.activation == ActivationType.Gelu and exact
        )
        if unsupported is None:
            unsupported = _intermediate_pad_reason(p, config.to_string())
        if unsupported is not None:
            using = (
                "default heuristics"
                if fallback is None
                else f"the CK block-scale pair (block_m={fallback['block_m']})"
            )
            return RowRejection(
                f"[fused_moe] discarding FlyDSL whole-graph config for "
                f"{keys or p.log_keys()}: unsupported {unsupported}; using {using}"
            )
        if p.is_ep:
            return RowRejection(None)
        return None

    def param_space(self, p):
        if not self.accepts(p):
            return ()
        return tuple(
            dict.fromkeys(
                Params(kernel=k1, block_m=block_m)
                for k1, _, block_m in _gemm_space(p, self.pipeline)
            )
        )

    def default_params(self, p):
        """The kernels of the backend's default config for the call
        (`_default_config`) where the ranking runs it on this pipeline; None
        elsewhere."""
        kernels = _default_kernels(p, self.pipeline)
        if kernels is None:
            return None
        kernel1, _, block_m = kernels
        return Params(kernel=kernel1, block_m=block_m, ksplit=0, nt=False)

    def build(self, p, params):
        return functools.partial(gate_up, kernelName=params.kernel)

    def execute(self, run, params):
        routed = run.values["sorted"]
        run.values["inter"] = _launch(
            run, "stage1", run.metadata.stage1, routed.call, routed.routing
        )


def _default_kernels(p, pipeline):
    """`(kernel1, kernel2, block_m)` of `_default_config(p)` if it runs on
    `pipeline`, else None."""
    config = _default_config(p)
    if config is None:
        return None
    parsed = _backend().Config.from_string(config)
    if parsed.use_prefill != (pipeline == PREFILL):
        return None
    return (*kernels_of(parsed), parsed.BLOCK_M)


def _check_kernel(call, kernel_name, stage):
    if kernels_of(call.config)[stage - 1] != kernel_name:
        raise AssertionError(
            f"the call runs {kernels_of(call.config)}, not {kernel_name!r}"
        )


def gate_up(call, routing, *, kernelName):
    """Stage 1 of a prefill plan, which runs `kernelName`: the activation quant,
    Gate/Up and intermediate quant (`fused_moe_gfx942.prefill_gate_up`)."""
    _check_kernel(call, kernelName, 1)
    return _backend().prefill_gate_up(call, routing)


def down(call, routing, inter, *, kernelName):
    """Stage 2 of a prefill plan, which runs `kernelName`
    (`fused_moe_gfx942.prefill_down`)."""
    _check_kernel(call, kernelName, 2)
    return _backend().prefill_down(call, routing, inter)


def decode_gate_up(call, routing, *, kernelName):
    """Stage 1 of a decode plan, which runs `kernelName`: the split-K Gate/Up, or the
    batch-1 one where the call runs the batch-1 kernels."""
    _check_kernel(call, kernelName, 1)
    backend = _backend()
    if call.pipeline == backend.BATCH1:
        return backend.batch1_gate_up(call)
    return backend.decode_gate_up(call, routing)


def decode_down(call, routing, inter, *, kernelName):
    """Stage 2 of a decode plan, which runs `kernelName`: the split-K Down, or the
    batch-1 one."""
    _check_kernel(call, kernelName, 2)
    backend = _backend()
    if call.pipeline == backend.BATCH1:
        return backend.batch1_down(call, inter)
    return backend.decode_down(call, routing, inter)


class Gfx942Gemm1Decode(Gfx942Gemm1):
    """The decode pipeline's stage 1 (`decode_gate_up`): the split-K Gate/Up on the
    bf16 activations, or the batch-1 Gate/Up, which also clears the output the Down
    adds into."""

    name = "flydsl942.gemm1_decode"
    pipeline = DECODE
    sorted_rows = "decode"

    def inter_format(self, p):
        return ScaleSpec(dtypes.bf16)

    def build(self, p, params):
        return functools.partial(decode_gate_up, kernelName=params.kernel)


class Gfx942Gemm2(Gfx942Segment):
    """The prefill pipeline's Down into a row per sorted route
    (`fused_moe_gfx942.prefill_down`: the default, 1x4_64x256 and 8x1_compact Down
    paths), which `flydsl942.reduce` sums."""

    name = "flydsl942.gemm2"
    prefixes = (kernel_names.FLYDSL942,)
    covers = (Op.GEMM2, Op.GEMM2)
    pipeline = PREFILL
    sorted_rows = "route_rows"
    atomic = False

    def owns(self, kernel) -> bool:
        return (
            kernel is not None
            and kernel.family == kernel_names.FLYDSL942
            and kernel.stage == 2
            and kernel["pipeline"] == self.pipeline
            and (kernel["opts"][:1] == ("atomic",)) == self.atomic
        )

    def reads(self, p):
        return (
            Buf("inter", self.inter_format(p)),
            Buf("sorted", None, rows=self.sorted_rows),
        )

    def inter_format(self, p):
        return p.act_in

    def produces(self, p, params):
        return Buf("routed_out", ScaleSpec(p.out_dtype), rows="expert_sorted")

    def param_space(self, p):
        if not self.accepts(p):
            return ()
        return tuple(
            dict.fromkeys(
                Params(kernel=k2, block_m=block_m)
                for _, k2, block_m in _gemm_space(p, self.pipeline)
                if self.owns(kernel_names.parse(k2))
            )
        )

    def default_params(self, p):
        kernels = _default_kernels(p, self.pipeline)
        if kernels is None or not self.owns(kernel_names.parse(kernels[1])):
            return None
        return Params(kernel=kernels[1])

    def build(self, p, params):
        return functools.partial(down, kernelName=params.kernel)

    def execute(self, run, params):
        routed, inter = run.values["sorted"], run.values["inter"]
        rows = _launch(
            run, "stage2", run.metadata.stage2, routed.call, routed.routing, inter
        )
        run.values["routed_out"] = RoutedRows(
            routed.call, routed.routing, rows, inter.block_count
        )


class Gfx942Gemm2Atomic(Gfx942Gemm2):
    """The prefill pipeline's atomic Down (`fused_moe_gfx942.prefill_down`): each
    route added into the output the sort zeroed."""

    name = "flydsl942.gemm2_atomic"
    covers = (Op.GEMM2, Op.REDUCE)
    reach = "tuned"
    atomic = True

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def execute(self, run, params):
        routed, inter = run.values["sorted"], run.values["inter"]
        run.values["out"] = _launch(
            run, "stage2", run.metadata.stage2, routed.call, routed.routing, inter
        )


class Gfx942Gemm2Decode(Gfx942Gemm2):
    """The decode pipeline's stage 2 (`decode_down`): the split-K Down adding each
    route into the output the sort zeroed, or the batch-1 Down."""

    name = "flydsl942.gemm2_decode"
    covers = (Op.GEMM2, Op.REDUCE)
    pipeline = DECODE
    sorted_rows = "decode"

    def inter_format(self, p):
        return ScaleSpec(dtypes.bf16)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def build(self, p, params):
        return functools.partial(decode_down, kernelName=params.kernel)

    def execute(self, run, params):
        routed, inter = run.values["sorted"], run.values["inter"]
        run.values["out"] = _launch(
            run, "stage2", run.metadata.stage2, routed.call, routed.routing, inter
        )


class Gfx942Reduce(Gfx942Segment):
    """The prefill pipeline's routing sum (`fused_moe_gfx942.prefill_reduce`): each
    token's rows of the Down into the output."""

    name = "flydsl942.reduce"
    covers = (Op.REDUCE, Op.REDUCE)

    def reads(self, p):
        return (Buf("routed_out", None, rows="expert_sorted"),)

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        return Params()

    def execute(self, run, params):
        rows = run.values["routed_out"]
        run.values["out"] = _launch(
            run,
            "reduce",
            _backend().prefill_reduce,
            rows.call,
            rows.routing,
            rows.rows,
            rows.block_count,
        )


# The segments of these pipelines, as a path lists them.
SEGMENTS = (
    Gfx942Sort(),
    Gfx942Gemm1(),
    Gfx942Gemm2(),
    Gfx942Reduce(),
    Gfx942Gemm2Atomic(),
    Gfx942SortDecode(),
    Gfx942Gemm1Decode(),
    Gfx942Gemm2Decode(),
)
