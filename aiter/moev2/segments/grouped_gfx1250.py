# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""`grouped_gfx1250`: the gfx1250 grouped MoE (route, quant, both TDM batched GEMMs and
the gather-reduce), legacy's `grouped_gemm_gfx1250_a8w4`.

It runs interleaved (GUGU) g1u1 MXFP4 weights with fp4 or fp8 activations. Its tile
table (`tuned_grouped_fmoe.csv`, `AITER_CONFIG_GROUPED_FMOE`) and the `AITER_TDM_*`
tile overrides are read inside the launch, as in legacy; no `tuned_fmoe.csv` row names
it. `GROUPED`: the local call, output the routed result (`routed_out`; with a stage-2
scatter GEMM2 writes the peers' combine slots, and the output is a placeholder, as in
legacy). `GROUPED_P2P`:
between the `MegaMoEGfx1250` dispatch and combine (`comm_gfx1250`), it reads the
dispatched tokens and leaves its rows where the combine takes them: scattered into the
peers' slots (`p2p_scatter`, the fused combine) or in this rank's staging rows
(`routed_out`, mori's combine).
"""

import functools
import os

from aiter import ActivationType, QuantType, dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
)

from ..archs import GFX1250, GFX1250_FAMILY
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..problem import ScaleSpec
from .base import RUNTIME_CLAMPS, Cap, Segment
from .mxfp4 import mxfp4, mxfp8

ACTIVATIONS = (ActivationType.Silu, ActivationType.Swiglu, ActivationType.Situv2)
# The weight dtypes it reads as MXFP4: ATOM's loader keeps the packed bytes as uint8.
WEIGHT_DTYPES = (dtypes.fp4x2, dtypes.u8)


@functools.cache
def _grouped():
    from aiter.ops.flydsl import grouped_moe_gfx1250

    return grouped_moe_gfx1250


# The combine wires' formats (`MegaMoERecipe.combine_wires`): what GEMM2's epilogue packs
# into the fused combine's slots.
COMBINE_FORMATS = {"bf16": ScaleSpec(dtypes.bf16), "fp8": mxfp8(), "fp4": mxfp4()}
# The dispatched rows it reads: one per received token, or grouped per expert (the
# `BatchLayout`).
TOKEN_ROWS = frozenset({"received", "expert_grouped"})
# Where mori's combine takes the rows from: this rank's staging rows, one per received
# token.
STAGED = "comb_staging"


def dispatch_context():
    """The FlyDSL dispatch context `MegaMoEGfx1250` sets around its `fused_moe` call
    (`set_flydsl_dispatch_context`), or None."""
    return _grouped()._flydsl_dispatch_context()


def stage2_scatter(call):
    """The `Stage2ScatterContext` `fused_moe_` builds from its `ep_*` arguments (`call`
    maps them by name), or None without `ep_source_token_map`."""
    if call["ep_source_token_map"] is None:
        return None
    from aiter.ops.flydsl.kernels.mega_moe_gfx1250.types import Stage2ScatterContext

    return Stage2ScatterContext(
        arena_handle=call["ep_arena_handle"],
        combine_input_offset=call["ep_combine_input_offset"],
        slot_stride_bytes=call["ep_slot_stride_bytes"],
        max_tokens_per_rank=call["ep_max_tokens_per_rank"],
        world_size=call["ep_world_size"],
        source_token_map=call["ep_source_token_map"],
        combine_quant_bits=int(call["ep_combine_quant"]),
    )


def enabled() -> bool:
    """`grouped_gemm_gfx1250_a8w4`'s switches: AITER_USE_GROUPED_GEMM (on by default on
    a gfx1250 device) and the AITER_DISABLE_GROUPED_A8W4 kill switch."""
    grouped = _grouped()
    return (
        grouped._use_grouped_gemm_enabled()
        and os.environ.get("AITER_DISABLE_GROUPED_A8W4", "0") != "1"
    )


def arch_named() -> bool:
    """`grouped_gemm_gfx1250_a8w4`'s arch check: the device, the build variables
    (`GPU_ARCHS`, `TARGET_ARCH`, `AITER_GPU_ARCHS`) or AITER_FORCE_GFX1250 name gfx1250
    (todo 5.26: the variables send other devices' calls to the gfx1250 kernels)."""
    gfx_env = ";".join(
        str(os.environ.get(k, "")).lower()
        for k in ("GPU_ARCHS", "TARGET_ARCH", "AITER_GPU_ARCHS")
    )
    return (
        get_gfx_runtime() in GFX1250_FAMILY
        or GFX1250 in gfx_env
        or os.environ.get("AITER_FORCE_GFX1250", "0") in _grouped()._TRUTHY_ENV
    )


class GroupedGfx1250(Segment):
    """No resolver dispatches it (no ranking entry or `tuned_fmoe.csv` row names it):
    path `grouped_gfx1250` runs `GROUPED` where legacy's branch does, path
    `mega_moe_gfx1250` runs `GROUPED_P2P` between the gfx1250 dispatch and combine. It
    owns no kernel-name family and `reach` is not checked.

    `p2p`: it covers SORT..GEMM2 (the combine reduces); its output follows the plan's
    `combine` ("fused_scatter": `p2p_scatter` in the `combine_wire` format, which its
    epilogue packs; "mori": bf16 `routed_out` in the staging rows). Its local parameter
    is `recv_token_bound` (the received rows the GEMM is shown, static per bucket)."""

    name = "grouped_gfx1250"

    def __init__(self, p2p: bool = False):
        self.p2p = p2p
        self.covers = (Op.SORT, Op.GEMM2) if p2p else (Op.SORT, Op.REDUCE)
        if p2p:
            self.structure_params = frozenset({"combine", "combine_wire"})

    @property
    def capabilities(self):
        features = {
            "bias1",
            "bias2",
            "doweight_stage1",
            "ep_mask",
            "num_local_tokens",
            "act_scales",
            "a1_scale",
            "scatter",
        }
        if self.p2p:
            features -= {"doweight_stage1"}
        return (
            Cap(
                arch=frozenset(GFX1250_FAMILY),
                act_in=frozenset({mxfp4(), mxfp8()}),
                w1=frozenset({mxfp4()}),
                w2=frozenset({mxfp4()}),
                out_dtype=frozenset(
                    {dtypes.bf16} if self.p2p else {dtypes.bf16, dtypes.fp16}
                ),
                activation=frozenset({"silu", "swiglu", "situv2"}),
                gate_mode=frozenset({"interleave"}),
                g1u1=frozenset({True}),
                features=frozenset(features),
                pads=True,
                parallel=self.p2p,
                clamps=RUNTIME_CLAMPS,
            ),
        )

    def reads(self, p):
        if self.p2p:
            return (Buf("tokens", None, rows=TOKEN_ROWS),)
        return (CALL_INPUT,)

    def produces(self, p, params):
        if not self.p2p:
            return Buf("out", ScaleSpec(p.out_dtype))
        if params.combine == "mori":
            return Buf("routed_out", ScaleSpec(dtypes.bf16), rows=STAGED)
        return Buf("p2p_scatter", COMBINE_FORMATS[params.combine_wire])

    def build(self, p, params):
        return self.launch

    @staticmethod
    def unsupported(c, q_dtype_a) -> str | None:
        """Why `grouped_gemm_gfx1250_a8w4` returns None for the call (`executor.Call`,
        its activation format `q_dtype_a`), leaving it to the 2-stage dispatch, or
        None: it runs the call. It ignores the padding, `a2_scale` and `block_size_M`
        (todo 5.39)."""
        w1 = c["w1"]
        if c.gate_mode != GateMode.INTERLEAVE:
            return "gate/up not interleaved"
        if not enabled():
            return "AITER_USE_GROUPED_GEMM off, or AITER_DISABLE_GROUPED_A8W4=1"
        if not c.isG1U1 or c.quant_type != QuantType.per_1x32:
            return "not g1u1 per_1x32"
        if c.activation not in ACTIVATIONS:
            return f"activation {c.activation}"
        if w1.dtype not in WEIGHT_DTYPES or q_dtype_a not in (dtypes.fp4x2, dtypes.fp8):
            return f"{q_dtype_a} activations into {w1.dtype} weights"
        if c["w1_scale"] is None or c["w2_scale"] is None:
            return "weight scales missing"
        if not arch_named():
            return "gfx1250 named by neither the device nor the build variables"
        if c.M and c["expert_mask"] is not None and c["doweight_stage1"]:
            return "doweight_stage1 with expert_mask"
        return None

    @staticmethod
    def launch(c, q_dtype_a, stage2_scatter=None, dispatch_context=None):
        """`_fused_moe_impl`'s call of `grouped_gemm_gfx1250_a8w4`; its result (None
        where `unsupported` gives a reason; every None comes before a launch). Given
        `output`, it writes the result there. `stage2_scatter`: the combine slots GEMM2
        writes (`p2p_scatter`); `dispatch_context`: the FlyDSL dispatch's context (an
        expert-grouped batch's grouping), which legacy passes through
        `set_flydsl_dispatch_context`."""
        beta, linear_beta = (
            (DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA)
            if c.activation == ActivationType.Situv2
            else (1.0, 1.0)
        )
        if c["beta"] is not None:
            beta = c["beta"]
        if c["linear_beta"] is not None:
            linear_beta = c["linear_beta"]
        return _grouped().grouped_gemm_gfx1250_a8w4(
            c["hidden_states"],
            c["w1"],
            c["w2"],
            c["topk_weight"],
            c["topk_ids"],
            E=c.E,
            model_dim=c.model_dim,
            inter_dim=c.inter_dim,
            dtype=c.dtype,
            activation=c.activation,
            quant_type=c.quant_type,
            q_dtype_a=q_dtype_a,
            q_dtype_w=c["w1"].dtype,
            isG1U1=c.isG1U1,
            doweight_stage1=c["doweight_stage1"],
            w1_scale=c["w1_scale"],
            w2_scale=c["w2_scale"],
            a1_scale=c["a1_scale"],
            expert_mask=c["expert_mask"],
            hidden_pad=c["hidden_pad"],
            intermediate_pad=c["intermediate_pad"],
            bias1=c["bias1"],
            bias2=c["bias2"],
            swiglu_limit=c["swiglu_limit"],
            num_local_tokens=c["num_local_tokens"],
            situ_beta=float(beta),
            situ_linear_beta=float(linear_beta),
            stage2_scatter=stage2_scatter,
            post_gemm2_rms_weight=c["post_gemm2_rms_weight"],
            post_gemm2_rms_eps=c["post_gemm2_rms_eps"],
            post_gemm2_rms_zero_centered=c["post_gemm2_rms_zero_centered"],
            herd_topk=c["herd_topk"],
            herd_routed_scaling_factor=c["herd_routed_scaling_factor"],
            output=c["output"],
            dispatch_context=dispatch_context,
        )


GROUPED = GroupedGfx1250()
GROUPED_P2P = GroupedGfx1250(p2p=True)
