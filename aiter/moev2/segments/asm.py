# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""ASM kernels: stage 1 (`_ZN5aiter...fmoe_stage1...E`) and the 1-stage `fmoe` family.

NOTE: aiter.moev2 is under active development (MoE v2 migration, not graduated).
`asm_stage1`, `fused_moe_1stage` and its activation helpers moved here from
aiter/fused_moe.py and are shared with the legacy MoE path (re-exported from
aiter.fused_moe, run by legacy MoE calls): changes to them must keep legacy behavior
(`python tests/moe_dispatch/snapshot.py --check`). Please coordinate any change in this
module with the moev2 owners (@qli88). See aiter/moev2/README.md.
"""

import csv
import functools
import os
from dataclasses import replace

import torch

import aiter
from aiter import (
    ActivationType,
    QuantType,
    dtypes,
    fused_dynamic_mxfp8_quant_moe_sort,
    mxfp4_moe_sort_fwd,
)
from aiter import get_hip_quant as get_quant
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.moe_limits import normalize_swiglu_limit

from .. import hooks
from ..archs import GFX942, GFX950, GFX1250_FAMILY
from ..dispatch import kernel_names
from ..dispatch.buf import CALL_INPUT, Buf
from ..dispatch.ops import Op
from ..execute.metadata import AsmMoeMode
from ..problem import ScaleSpec, scale_spec
from ..shapes import get_inter_dim
from .base import FIXED_SWIGLU, Cap, Params, Segment
from .ck import (
    a8w8_blockscale_caps,
    a8w8_per_tensor_caps,
    a8w8_per_token_caps,
    ck_module_builds,
    int8_per_tensor_caps,
    int8_per_token_caps,
    with_gfx1250,
)
from .defaults import BLOCK_SIZE_M, TUNE_BLOCK_MS, default_stage1_params, tunable
from .flydsl import _get_flydsl_moe_kernels
from .stage import Stage1


def asm_stage1(
    input,
    w1,
    w2,
    sorted_ids,
    sorted_expert_ids,
    num_valid_ids,
    out,  # [token_num, topk, inter_dim]
    topk,
    block_m: int,
    kernelName: str = "",
    ksplit: int = 0,
    activation=ActivationType.Silu,
    quant_type=QuantType.No,
    a1_scale=None,
    w1_scale=None,
    sorted_weights=None,
    swiglu_limit=None,
):
    if swiglu_limit is not None and activation == ActivationType.Silu:
        swiglu_limit = normalize_swiglu_limit(swiglu_limit)
        if swiglu_limit is not None and ksplit <= 0:
            raise NotImplementedError(
                f"ASM MoE stage1 cannot apply swiglu_limit={swiglu_limit!r} without "
                "split-K; the fused SiLU epilogue does not clamp."
            )
    dtype = dtypes.bf16  # out.dtype, asm only support bf16
    if quant_type != QuantType.per_1x128:
        out = out.view(dtype)
    device = out.device
    token_num, _, _ = out.shape
    E, _model_dim, inter_dim = get_inter_dim(w1.shape, w2.shape)

    if quant_type == QuantType.per_Tensor:
        a1_scale = a1_scale.view(1, 1).repeat(token_num, 1)
        w1_scale = w1_scale.view(E, 1).repeat(1, w1.shape[1])
        quant_type = QuantType.per_Token

    tmp_out = out
    if ksplit > 0:
        tmp_out = torch.zeros(
            (token_num, topk, w1.shape[1]),
            dtype=dtypes.fp32,
            device=device,
        ).view(dtype)

    aiter.moe_stage1_g1u1(
        input,
        w1,
        w2,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        tmp_out,
        inter_dim,
        kernelName,
        block_m,
        ksplit=ksplit,
        activation=activation,
        quant_type=quant_type,
        a1_scale=a1_scale,
        w1_scale=w1_scale,
        sorted_weights=sorted_weights,
    )
    if ksplit > 0:
        if activation == ActivationType.Silu:
            # silu_and_mul takes a float32 limit. Keep a positive limit from
            # narrowing to 0 (no clamp) or inf, like the CK launcher does.
            limit = (
                min(max(swiglu_limit, 2.0**-149), torch.finfo(dtypes.fp32).max)
                if swiglu_limit
                else 0.0
            )
            aiter.silu_and_mul(out, tmp_out.view(dtypes.fp32), limit)
        elif activation == ActivationType.Swiglu:
            aiter.swiglu_and_mul(out, tmp_out.view(dtypes.fp32))
        elif activation == ActivationType.Gelu:
            aiter.gelu_and_mul(out, tmp_out.view(dtypes.fp32))
        else:
            raise ValueError(
                f"Unsupported activation for split-k post-activation: {activation}"
            )
    return out


def fused_moe_1stage(
    hidden_states,
    w1,  # [expert(local_expert:EP), inter_dim*2, dim] N,K
    w2,  # [expert(local_expert:EP), dim, inter_dim]
    topk,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    isG1U1,
    block_size_M=32,
    activation=ActivationType.Silu,
    quant_type=QuantType.No,
    xbf16=False,
    kernelName: str = "",
    # following for quant
    q_dtype_a=None,
    q_dtype_w=None,
    w1_scale=None,  # [expert(local_expert:EP), inter_dim, 1]
    w2_scale=None,  # [expert(local_expert:EP), model_dim, 1]
    a1_scale=None,  # [expert(local_expert:EP), 1, model_dim]
    a2_scale=None,  # [expert(local_expert:EP), 1, inter_dim]
    num_local_tokens: torch.Tensor | None = None,
    M: int | None = None,
    device=None,
    doweight_stage1: bool | None = None,
    flat: AsmMoeMode | int = AsmMoeMode.SORTED,
    expert_mask: torch.Tensor | None = None,
    intermediate_pad: int = 0,
):
    asm_mode = AsmMoeMode(flat)
    if "pertokenMXfp4Fp8_g1u1_novs_situv2" in kernelName:
        if block_size_M != 32:
            raise ValueError(f"{kernelName} needs block_size_M=32, got {block_size_M}")
        # same shape and dtype as the a16w4 preshuffle; only the tag tells them apart
        _w1_relaid = tuple(
            getattr(t, "a8w4_gfx942_layout", False) for t in (w1, w1_scale)
        )
        if not all(_w1_relaid):
            raise ValueError(
                f"the gfx942 asm kernel {kernelName} reads W1 and W1 scale relaid by "
                "shuffle_weight_a8w4_gfx942 / shuffle_scale_a8w4_gfx942 (tagged "
                f"a8w4_gfx942_layout); got tags (w1, w1_scale) = {_w1_relaid}"
            )
    if hidden_states.shape[0] == 0:
        # No tokens to route -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before any of the
        # branches below reach a kernel launch: the first one (pure bf16)
        # dispatches immediately, before token_num is even read.
        return moe_buf
    if quant_type == QuantType.No and activation == ActivationType.Silu and not isG1U1:
        # pure bf16
        aiter.fmoe(
            moe_buf,
            hidden_states,
            w1,
            w2,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            topk,
        )
    elif quant_type == QuantType.per_Token and doweight_stage1 and isG1U1:
        a8_type = w1.dtype
        _, model_dim, _ = w2.shape

        a8 = torch.empty((M, model_dim), dtype=a8_type, device=device)
        a8_scale = torch.empty(M, dtype=dtypes.fp32, device=device)
        aiter.dynamic_per_token_scaled_quant(a8, hidden_states, a8_scale)

        aiter.fmoe_g1u1_tkw1(
            moe_buf,
            a8,
            w1,
            w2,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            a8_scale,
            w1_scale,
            w2_scale,
            kernelName,
            a2_scale,
            activation,
        )
    else:
        token_num = hidden_states.shape[0]
        mxfp8_sorted = (
            "pertokenMXfp4Fp8_g1u1_novs_situv2" in kernelName
            and quant_type == QuantType.per_1x32
            and q_dtype_a == dtypes.fp8
            and hidden_states.dtype in (dtypes.bf16, dtypes.fp16)
        )
        if xbf16:
            # xquant happens inside the asm kernel for per_1x128
            a1 = hidden_states
            a1_scale = torch.empty(0, device="cuda")
        elif mxfp8_sorted:
            a1, a1_scale = fused_dynamic_mxfp8_quant_moe_sort(
                hidden_states,
                sorted_ids=sorted_ids,
                num_valid_ids=num_valid_ids,
                token_num=token_num,
                topk=topk,
                block_size=block_size_M,
                num_rows=num_local_tokens,
                sorted_weights=sorted_weights,
            )
        else:
            quant_func = get_quant(quant_type)
            if hidden_states.dtype != q_dtype_a:
                if quant_type == QuantType.per_1x128:
                    quant_func = functools.partial(quant_func, transpose_scale=True)
                a1, a1_scale = quant_func(
                    hidden_states,
                    scale=a1_scale,
                    quant_dtype=q_dtype_a,
                    num_rows=num_local_tokens,
                )
            else:
                assert (
                    a1_scale is not None or quant_type == QuantType.No
                ), "a1_scale must be provided for quantized input for fused_moe"
                a1 = hidden_states
                if quant_type == QuantType.per_1x128:
                    scale_t = torch.empty_like(a1_scale)
                    aiter.partial_transpose(
                        scale_t, a1_scale, num_rows=num_local_tokens
                    )
                    a1_scale = scale_t

        E, model_dim, _inter_dim = get_inter_dim(w1.shape, w2.shape)
        if quant_type == QuantType.per_1x32:
            # FLAT per_1x32 kernels work only with xbf16 on, non-flat ones only
            # with xbf16 off. FLAT: X stays bf16 and is dynamic-quantized to MXFP4
            # inside the kernel, so there is no host activation e8m0 scale to pack.
            # Non-flat: the kernel reads fp4 X, with a host scale that needs
            # sorting, as does pre-quantized fp8 X for the gfx942 asm kernel. The
            # other pairing faults or gives NaN (todo 5.65).
            if not xbf16 and not mxfp8_sorted:
                a1_scale = mxfp4_moe_sort_fwd(
                    a1_scale,
                    sorted_ids=sorted_ids,
                    num_valid_ids=num_valid_ids,
                    token_num=token_num,
                    cols=model_dim,
                )
            w1_scale = w1_scale.view(E, -1)
            w2_scale = w2_scale.view(E, -1)

        if quant_type == QuantType.per_1x128:
            fmoe_func = functools.partial(
                aiter.fmoe_fp8_blockscale_g1u1,
                fc_scale_blkn=128,
                fc_scale_blkk=128,
                block_size_M=block_size_M,
            )
        elif isG1U1 and asm_mode is AsmMoeMode.POST_REDUCE:
            # The by-name launcher lookup does not check the sorted tile size.
            if int(block_size_M) != 256:
                raise ValueError(
                    f"{kernelName} needs block_size_M=256, got {block_size_M}"
                )
            if a2_scale is not None:
                raise ValueError("Q256 does not support caller-provided hidden scales")
            # The ASM stores one weighted BF16 row per token/topk slot.
            # These partials are consumed once by the FP32 reduction.
            covers_all_slots = expert_mask is None and num_local_tokens is None
            partials = (torch.empty if covers_all_slots else torch.zeros)(
                (token_num, topk, model_dim),
                dtype=moe_buf.dtype,
                device=moe_buf.device,
            )
            aiter.fmoe_g1u1(
                partials.view(token_num, -1),
                a1,
                w1,
                w2,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                topk,
                a1_scale,
                w1_scale,
                w2_scale,
                kernelName,
                fc2_smooth_scale=None,
                activation=activation,
            )
            _get_flydsl_moe_kernels()._run_moe_reduction(
                partials, moe_buf, token_num, topk, model_dim, streaming_loads=True
            )
            return moe_buf
        elif isG1U1:
            fmoe_func = functools.partial(
                aiter.fmoe_g1u1, intermediate_pad=intermediate_pad
            )
        else:
            aiter.fmoe_int8_g1u0(
                moe_buf,
                a1,
                w1,
                w2,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                topk,
                a1_scale,
                w1_scale,
                w2_scale,
                fc2_smooth_scale=None,
                activation=activation,
            )
            return moe_buf

        fmoe_func(
            moe_buf,
            a1,
            w1,
            w2,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            topk,
            a1_scale,
            w1_scale,
            w2_scale,
            kernelName,
            fc2_smooth_scale=None,
            activation=activation,
        )
    return moe_buf


# Itanium symbols encode the activation (`_silu_` / `_gelu_` / `_situv2_`).
# SiLU and GELU are the same length, so swapping the tag keeps the mangled
# name valid and names the twin kernel in the other activation's cfg map.
_ASM_ACT_TAG = {
    ActivationType.Silu: "_silu_",
    ActivationType.Gelu: "_gelu_",
    ActivationType.Situv2: "_situv2_",
}


def _retarget_asm_activation(kernel_name, activation):
    """Point a 1-stage asm symbol at the kernel for `activation`.

    A tuned row is stored under one activation. The act-type-disabled fallback
    can hand that symbol to a different activation. SiLU/GELU twins share the
    mangled length, so the tag is swapped in place. A length-changing tag is
    dropped and the activation's own cfg map selects a kernel.
    """
    if not isinstance(kernel_name, str) or not kernel_name:
        return kernel_name
    want = _ASM_ACT_TAG.get(activation)
    if want is None or want in kernel_name:
        return kernel_name
    for other in _ASM_ACT_TAG.values():
        if other not in kernel_name:
            continue
        if len(other) == len(want):
            return kernel_name.replace(other, want, 1)
        return ""
    return kernel_name


def stage2_block_m(block_m):
    """Round a tuned block_m up to one CK stage 2 supports (16, 32, 64 or 128)."""
    # TODO: remove when stage2 support more size
    tmpList = [16, 32, 64, 128]
    if block_m not in tmpList:
        block_m = ([el for el in tmpList if block_m < el] + [128])[0]
    return block_m


def _stage1_kernel_table(p) -> str:
    """The ASM stage 1 kernel table legacy's `gen_2stages_asm1_task` reads for `p`."""
    from aiter.jit.core import AITER_ASM_DIR

    quant = "Int8" if p.act_in.dtype == dtypes.i8 else "Fp8"
    blockscale = "_blockscale" if p.quant_type == QuantType.per_1x128 else ""
    doweight = "_doweight" if "doweight_stage1" in p.features else ""
    return os.path.join(
        AITER_ASM_DIR,
        p.arch,
        "fmoe_2stages",
        f"fmoe_stage1_bf16_pertoken{quant}{blockscale}{doweight}_g1u1.csv",
    )


@functools.cache
def _stage1_kernels(path):
    """`(knl_name, tile_m)` rows of a kernel table; () when the arch ships none."""
    if not os.path.exists(path):
        return ()
    with open(path, newline="") as f:
        return tuple((row["knl_name"], int(row["tile_m"])) for row in csv.DictReader(f))


class AsmStage1(Stage1):
    name = "asm.stage1"
    prefixes = (kernel_names.ASM,)
    covers = (Op.GEMM1, Op.ACT)

    @property
    def capabilities(self):
        # The kernel tables (`get_cfg` in asm_moe_2stage.cu): fp8 with or without
        # doweight, int8 without; per-tensor runs as per-token; g1u1 only. `asm_stage1`
        # clamps a SiLU only after a split-K reduction, and `build` passes no ksplit.
        # On gfx1250 legacy's int8 branch runs it too (`with_gfx1250`), g1u0 included
        # (which those g1u1 tables do not hold, todo 5.3), and Swiglu unclamped for it.
        from .mxfp4 import gfx1250_unclamped_swiglu

        int8 = tuple(
            replace(cap, features=cap.features - {"doweight_stage1"})
            for cap in with_gfx1250(int8_per_tensor_caps() + int8_per_token_caps())
        )
        caps = a8w8_per_tensor_caps() + a8w8_per_token_caps() + int8
        return gfx1250_unclamped_swiglu(
            replace(
                cap,
                g1u1=cap.g1u1 if cap.arch <= set(GFX1250_FAMILY) else frozenset({True}),
                clamps=FIXED_SWIGLU,
            )
            for cap in caps
        )

    def reads(self, p):
        return (Buf("sorted", None), Buf("tokens", p.act_in))

    def produces(self, p, params):
        return Buf("inter", ScaleSpec(dtypes.bf16))

    def default_params(self, p):
        return default_stage1_params(p) if self.reach == "ranked" else None

    def build(self, p, params):
        return functools.partial(
            asm_stage1,
            kernelName=params.kernel,
            activation=p.activation.activation,
            quant_type=p.quant_type,
        )

    def param_space(self, p):
        if not (self.accepts(p) and tunable(p)):
            return ()
        return tuple(
            Params(kernel=name, block_m=tile_m)
            for name, tile_m in _stage1_kernels(_stage1_kernel_table(p))
            if tile_m in TUNE_BLOCK_MS
        )


class AsmStage1Blockscale(AsmStage1):
    """ASM stage 1 for 1x128 fp8: it writes the intermediate already quantized.

    It reads the A1 scales transposed (`quant.a1_transposed`) and writes fp8 rows
    followed by their fp32 scales into one buffer (`out_buffer`); `split_out` cuts that
    into the GEMM2 inputs.
    """

    name = "asm.stage1_1x128"
    reach = "hibernating"
    covers = (Op.GEMM1, Op.QUANT_INTER)

    @property
    def capabilities(self):
        return tuple(
            replace(cap, clamps=FIXED_SWIGLU) for cap in a8w8_blockscale_caps()
        )

    def param_space(self, p):
        """None where its stage 2, CK, does not build (`ck.ck_module_builds`)."""
        return super().param_space(p) if ck_module_builds(p) else ()

    def reads(self, p):
        return (Buf("sorted", None), Buf("tokens", p.act_in, scales="transposed"))

    def produces(self, p, params):
        return Buf("inter", p.act_in)

    @staticmethod
    def out_buffer(a1, a1_scale, token_num, topk, inter_dim, q_dtype_a):
        ratio = a1_scale.element_size() // a1.element_size()
        return torch.empty(
            (token_num + (token_num * ratio + 127) // 128, topk, inter_dim),
            dtype=q_dtype_a,
            device=a1.device,
        )

    @staticmethod
    def split_out(a2, a1, a1_scale, token_num, topk, inter_dim):
        """`(a2, a2_scale)` from the `out_buffer` stage 1 wrote."""
        ratio = a1_scale.element_size() // a1.element_size()
        a2_scale = (
            a2[token_num:, ...]
            .view(-1)[: token_num * topk * inter_dim * ratio // 128]
            .view(dtypes.fp32)
            .view(token_num, -1)
        )
        return a2[:token_num, :, :], a2_scale


# fmt: off
# The formats a tuned 1-stage row runs beyond the keys of the legacy
# `fused_moe_1stage_dict` (`ranking.FMOE_1STAGE_KEYS`), which only gate legacy's untuned
# default: legacy's tuner times these kernel tables and legacy dispatch runs the row
# without the dict. Same key layout; `_F8` stands for the arch's fp8. The gfx942 MXFP8
# x MXFP4 SiTUv2 kernel (`pertokenMXfp4Fp8_g1u1_novs_situv2`) reads w1 relaid for it.
# The gfx950 MXFP4 Gelu rows are SiLU rows legacy retargets (`_retarget_asm_activation`).
_S, _G, _SITU = ActivationType.Silu, ActivationType.Gelu, ActivationType.Situv2
_TOK, _1X128, _1X32 = QuantType.per_Token, QuantType.per_1x128, QuantType.per_1x32
_F8 = "fp8"
_BF, _I8, _FP4 = dtypes.bf16, dtypes.i8, dtypes.fp4x2
FMOE_1STAGE_TUNED_KEYS = {
    GFX942: frozenset({
        (_G, _1X128, _BF, _F8, _F8, True, False),
        (_S, _TOK,   _BF, _F8, _F8, True, True),
        (_G, _TOK,   _BF, _F8, _F8, True, True),
        (_SITU, _1X32, _BF, _F8, _FP4, True, False),
    }),
    GFX950: frozenset({
        (_G,    _TOK,  _BF, _F8, _F8,  True, True),
        (_S,    _TOK,  _BF, _I8, _I8,  True, False),
        (_G,    _TOK,  _BF, _I8, _I8,  True, False),
        (_G,    _1X32, _BF, _FP4, _FP4, True, False),
        (_SITU, _1X32, _BF, _FP4, _FP4, True, False),
    }),
}
# fmt: on


def fmoe_1stage_formats(arch):
    """The formats 1-stage `fmoe` runs on `arch`: the `fused_moe_1stage_dict` keys and
    `FMOE_1STAGE_TUNED_KEYS`."""
    from ..dispatch import ranking

    tuned = (
        tuple(dtypes.fp8 if el is _F8 else el for el in key)
        for key in FMOE_1STAGE_TUNED_KEYS.get(arch, ())
    )
    return ranking.fmoe_1stage_keys(arch) | frozenset(tuned)


def fmoe_1stage_caps():
    """One `Cap` per format of `fmoe_1stage_formats`, on the arch that lists it; with
    padding off per-1x32 (the kernels get `intermediate_pad`, the padded weights are
    zero)."""
    caps = []
    for arch in (GFX942, GFX950):
        for key in sorted(fmoe_1stage_formats(arch), key=str):
            activation, quant_type, out_dtype, q_dtype_a, q_dtype_w, g1u1, doweight = (
                key
            )
            weights = frozenset({scale_spec(quant_type, q_dtype_w)})
            features = {"ep_mask", "num_local_tokens", "act_scales", "a1_scale"}
            if doweight:
                features.add("doweight_stage1")
            caps.append(
                Cap(
                    arch=frozenset({arch}),
                    act_in=frozenset({scale_spec(quant_type, q_dtype_a)}),
                    w1=weights,
                    w2=weights,
                    out_dtype=frozenset({out_dtype}),
                    activation=frozenset({activation.name.lower()}),
                    gate_mode=frozenset({"separated"}),
                    g1u1=frozenset({g1u1}),
                    features=frozenset(features),
                    pads=quant_type != QuantType.per_1x32,
                    clamps=FIXED_SWIGLU,
                )
            )
    return tuple(caps)


class AsmFmoe1Stage(Segment):
    """1-stage ASM `fmoe` (`fused_moe_1stage`): the activation quant, both GEMMs and the
    weighted sum in one launch, into the sort's output buffer."""

    name = "asm.fmoe_1stage"
    prefixes = (kernel_names.ASM,)
    covers = (Op.QUANT_A1, Op.REDUCE)

    @property
    def capabilities(self):
        return fmoe_1stage_caps()

    def owns(self, kernel) -> bool:
        return super().owns(kernel) and kernel.stage is None

    def declines_row(self, p, row):
        """A row of another activation whose twin kernel (`_retarget_asm_activation`,
        as dispatch retargets it) the arch does not ship: legacy runs the twin's name,
        and `fmoe_g1u1` raises at launch ("not find kernel"), or, where the swap names
        none, its heuristic kernel, which ignores the row's sort mode. Under
        AITER_BYPASS_TUNE_CONFIG legacy runs no tuned row."""
        from aiter.jit.core import AITER_ASM_DIR

        from ..dispatch import overrides

        name = row.get("kernelName1", "")
        retargeted = _retarget_asm_activation(name, p.activation.activation)
        if retargeted == name or overrides.bypass_tuned():
            return None
        act = _FMOE_ACT_DIRS.get(p.activation.activation, "")
        if retargeted in _shipped_fmoe_kernels(AITER_ASM_DIR, p.arch, act):
            return None
        twin = f"kernel {retargeted}" if retargeted else "twin (the swap names none)"
        return (
            f"no segment runs 1-stage {name} for {act}: {p.arch} ships no {act} {twin}"
        )

    def reads(self, p):
        # The plain sort, the FLAT pass-through for FLAT rows, or the post-reduction
        # sort for post-reduction rows.
        return (
            Buf(
                "sorted",
                None,
                rows=frozenset({"expert_sorted", "flat", "post_reduce"}),
            ),
            CALL_INPUT,
        )

    def produces(self, p, params):
        return Buf("out", ScaleSpec(p.out_dtype))

    def default_params(self, p):
        """Legacy's default 1-stage call: the launcher's heuristic kernel, `xbf16` for
        the gfx950 1x128 kernels under AITER_XBFLOAT16=1."""
        from ..dispatch import overrides

        xbf16 = (
            p.quant_type == QuantType.per_1x128
            and p.arch == GFX950
            and overrides.xbf16()
        )
        return Params(
            kernel="",
            block_m=BLOCK_SIZE_M,
            ksplit=0,
            xbf16=xbf16,
            flat=AsmMoeMode.SORTED,
        )

    def build(self, p, params):
        return functools.partial(
            fused_moe_1stage,
            kernelName=params.get("kernel", ""),
            activation=p.activation.activation,
            quant_type=p.quant_type,
            xbf16=params.get("xbf16", False),
            flat=params.get("flat", 0),
            intermediate_pad=p.layout.intermediate_pad,
        )

    def check_call(self, run):
        assert AsmMoeMode(run.metadata.flat).requires_host_sort or get_gfx() in (
            GFX942,
            GFX950,
        ), f"FLAT fmoe asm kernels are gfx942/gfx950-only; refusing to launch on {get_gfx()}. "

    def execute(self, run, params):
        c = run.c
        w1 = c["w1"]
        routing = run.values["sorted"]
        _stage1_call = functools.partial(
            run.metadata.stage1,
            c["hidden_states"],
            w1,
            c["w2"],
            c.topk,
            routing.ids,
            routing.weights,
            routing.expert_ids,
            routing.num_valid,
            routing.out,
            c.isG1U1,
            run.block_size_M,
            q_dtype_a=run.q_dtype_a,
            q_dtype_w=w1.dtype,
            w1_scale=c["w1_scale"],
            w2_scale=c["w2_scale"],
            a1_scale=c["a1_scale"],
            a2_scale=c["a2_scale"],
            num_local_tokens=c["num_local_tokens"],
            M=c.M,
            device=c["topk_ids"].device,
            doweight_stage1=c["doweight_stage1"],
            expert_mask=c["expert_mask"],
        )
        hooks.record_kernel("stage1", _stage1_call)
        run.values["out"] = _stage1_call()

    def param_space(self, p):
        """Legacy's `gen_1stage_asm_task`: the kernels of the 1-stage tables (`xbf16`:
        the `blockscaleBf16` table for 1x128 fp8, which legacy reads on gfx950 only),
        `block_m` their `subGU_m`, `flat` from the table. A kernel whose `subGU_n` does
        not divide `inter_dim`, or with `smf`, is left out. Per-1x32 reads the
        `pertokenMXfp4` table: legacy times its post-reduce kernels, for MXFP4 x MXFP4
        into bf16 with `inter_dim` equal to their `subGU_n`; v2 adds the others, which
        legacy's tuner does not time: a FLAT kernel with `xbf16` unless the input is
        fp4 already, a non-flat one without it and for fp4 X only."""
        if not (
            self.accepts(p)
            and tunable(p)
            and p.quant_type not in (QuantType.No, QuantType.per_Tensor)
            and p.w1.dtype != torch.int4
        ):
            return ()
        if p.quant_type == QuantType.per_1x32:
            # A FLAT kernel works only with `xbf16` on, a non-flat one only with it
            # off: a FLAT kernel quantizes bf16 X itself, a non-flat one reads fp4 X
            # and its sorted host scales. The launcher takes either X for any kernel
            # of the table, and the other pairing faults (non-flat, `xbf16` on) or
            # gives NaN (FLAT, `xbf16` off) (todo 5.65). It raises unless `model_dim`
            # is a positive multiple of 512.
            if p.shape.model_dim < 512 or p.shape.model_dim % 512:
                return ()
            # Dispatch discards a SiTUv2 row on preshuffled weights
            # (`resolver._situv2_asm_row`).
            if p.activation.activation == ActivationType.Situv2 and p.any_shuffled:
                return ()
            # Only SiLU rows retargeted to their Gelu twins reach the Gelu format
            # (`FMOE_1STAGE_TUNED_KEYS`); legacy's tuner times no Gelu kernel here.
            if p.activation.activation == ActivationType.Gelu:
                return ()
            fp4_x = p.act_in.dtype == dtypes.fp4x2
            bf16_x = p.in_dtype != dtypes.fp4x2
            post_reduce_fits = (
                fp4_x and p.w1.dtype == dtypes.fp4x2 and p.out_dtype == dtypes.bf16
            )
            out = []
            for name, tile_m, tile_n, flat in _fmoe_1stage_fits(p, "pertokenMXfp4"):
                if flat == AsmMoeMode.POST_REDUCE:
                    fits = post_reduce_fits and p.shape.inter_dim == tile_n
                else:
                    fits = bf16_x if flat else fp4_x
                if fits:
                    xbf16 = bool(flat) and flat != AsmMoeMode.POST_REDUCE
                    out.append(
                        Params(kernel=name, block_m=tile_m, xbf16=xbf16, flat=flat)
                    )
            return tuple(out)
        quant = {dtypes.i8: "Int8", dtypes.fp8: "Fp8"}.get(p.act_in.dtype, "")
        blockscale = p.quant_type == QuantType.per_1x128
        tables = [(("blockscale" if blockscale else "pertoken") + quant, False)]
        if blockscale and p.act_in.dtype == dtypes.fp8:
            tables.append(("blockscaleBf16", True))
        return tuple(
            Params(kernel=name, block_m=tile_m, xbf16=xbf16, flat=flat)
            for quant_name, xbf16 in tables
            for name, tile_m, _, flat in _fmoe_1stage_fits(p, quant_name)
        )


def _fmoe_1stage_fits(p, quant):
    """`(knl_name, subGU_m, subGU_n, flat)` of the table with quant part `quant` whose
    `subGU_n` divides `inter_dim`, without `smf`."""
    return tuple(
        (name, tile_m, tile_n, flat)
        for name, tile_m, tile_n, smf, flat in _fmoe_1stage_kernels(
            _fmoe_1stage_table(p, quant)
        )
        if smf == 0 and p.shape.inter_dim % tile_n == 0
    )


_FMOE_ACT_DIRS = {
    ActivationType.Silu: "silu",
    ActivationType.Gelu: "gelu",
    ActivationType.Situv2: "situv2",
    ActivationType.Swiglu: "swiglu_oai",
}


def _fmoe_1stage_table(p, quant) -> str:
    """The path of the 1-stage kernel table with quant part `quant` (`pertokenFp8`, ...)
    for `p`, named as legacy's `gen_1stage_asm_task` names it, by output dtype as
    `asm_fmoe.cu` picks it. Situv2 and Swiglu (`swiglu_oai`), which legacy's tuner
    maps to no directory, have their per-1x32 tables."""
    from aiter.jit.core import AITER_ASM_DIR

    act = _FMOE_ACT_DIRS.get(p.activation.activation, "")
    up = 1 if p.is_g1u1 else 0
    tkw1 = "_tkw1" if "doweight_stage1" in p.features else ""
    out = "fp16" if p.out_dtype == dtypes.fp16 else "bf16"
    name = f"fmoe_{out}_{quant}_g1u{up}_{act}{tkw1}.csv"
    return os.path.join(AITER_ASM_DIR, p.arch, "fmoe", act, name)


@functools.cache
def _fmoe_1stage_kernels(path):
    """`(knl_name, subGU_m, subGU_n, smf, flat)` rows of a 1-stage kernel table; () when
    the arch ships none."""
    if not os.path.exists(path):
        return ()
    with open(path, newline="") as f:
        return tuple(
            (
                row["knl_name"],
                int(row["subGU_m"]),
                int(row["subGU_n"]),
                int(row["smf"]),
                int(float(row.get("flat") or 0)),
            )
            for row in csv.DictReader(f)
        )


@functools.cache
def _shipped_fmoe_kernels(asm_dir, arch, act) -> frozenset:
    """The kernel names of the 1-stage tables `<asm_dir>/<arch>/fmoe/<act>/*.csv`: the
    cfg maps `asm_fmoe.cu` finds a named 1-stage kernel in."""
    directory = os.path.join(asm_dir, arch, "fmoe", act)
    if not os.path.isdir(directory):
        return frozenset()
    names = set()
    for table in sorted(os.listdir(directory)):
        if table.endswith(".csv"):
            with open(os.path.join(directory, table), newline="") as f:
                names.update(row["knl_name"] for row in csv.DictReader(f))
    return frozenset(names)
