# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch keys: every tuned row plus a grid of untuned keys, per simulated arch.

A key is the full argument set of one `get_2stage_cfgs` call, built the way
`_fused_moe_impl` and `aiter.fhmoe` build it. Keys come in four sections:

- `tuned`: one key per row of the merged runtime table for the arch, in three call
  variants (`base`, `ep`, `unshuffled`), with the row's intermediate_pad where it has
  one;
- `fhmoe`: one key per row of the dedicated FHMoE table (`config_file=` path);
- `limit`: one key per row of the swiglu_limit table, with the row's limit
  (`limit_keys`);
- `grid`: the quant combinations found in any tuned table (fp8 mapped to the arch's
  fp8), times `GRID_SHAPES`, times `GRID_M`, in the `base` and `ep` variants; the
  `per_1x32` combinations also on `MXFP4_SHAPES` and in the `MXFP4_VARIANTS`, for
  `MXFP4_VARIANT_M`.

A call-only arch (gfx1250) has a section of its own instead, `call` (`call_only_keys`):
the keys its calls reach.

The `base` tuned and grid keys of the quant types in `FEATURE_QUANT_TYPES` also come in
feature variants (`feature_keys`): the same call with one more `get_2stage_cfgs` feature
(`num_local_tokens`, activation scales, bias, padding, ...), so a changed decision for
it shows up as its own key.

NOTE: part of the aiter.moev2 migration (under active development, not graduated).
Please coordinate changes with the moev2 owners (@qli88). See aiter/moev2/README.md.

Golden snapshots: after an intended change to legacy MoE dispatch, run
`python tests/moe_dispatch/snapshot.py --update` and paste the changes it prints into
the PR.
"""

from dataclasses import dataclass, field

import torch

GRID_SHAPES = (
    # (model_dim, inter_dim, experts, topk)
    (7168, 256, 256, 8),  # DeepSeek-V3 / Kimi, TP8
    (7168, 2048, 256, 8),  # DeepSeek-V3, TP1
    (4096, 192, 128, 8),  # Qwen3-235B, TP8
    (4096, 1536, 128, 8),  # Qwen3-235B, TP1
    (2880, 2880, 128, 4),  # GPT-OSS-120B, TP1
    (2880, 360, 128, 4),  # GPT-OSS-120B, TP8 (inter_dim not 256-aligned)
    (4096, 14336, 8, 2),  # Mixtral-8x7B
    (2048, 768, 128, 8),  # Qwen3-30B-A3B
)

GRID_M = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    131072,
)

# Combinations no tuned table contains yet, but that dispatch has branches for.
EXTRA_COMBOS = (
    # (activation, dtype, q_dtype_a, q_dtype_w, q_type, use_g1u1, doweight_stage1)
    ("Silu", "bfloat16", "int8", "int8", "per_Token", True, False),
    ("Silu", "bfloat16", "int8", "int8", "per_Token", False, False),
    ("Silu", "bfloat16", "bfloat16", "bfloat16", "No", False, False),
    ("Silu", "float16", "float16", "float16", "No", True, False),
    ("Relu2", "bfloat16", "bfloat16", "float4_e2m1fn_x2", "per_1x32", False, False),
    # #9185: gate-only Relu2 per-tensor fp8 runs `ck_moe_stage1` on gfx950 and raises
    # elsewhere; int8 raises.
    ("Relu2", "bfloat16", "fp8", "fp8", "per_Tensor", False, False),
    ("Relu2", "bfloat16", "int8", "int8", "per_Tensor", False, False),
    ("Silu", "bfloat16", "fp8", "fp8", "per_Tensor", True, False),
    ("Gelu", "bfloat16", "fp8", "fp8", "per_Token", True, False),
    ("Silu", "bfloat16", "fp8", "uint32", "per_Token", True, False),
    ("Silu", "bfloat16", "fp8", "uint32", "per_Tensor", True, False),
    # Swiglu and GeluTanh outside per_1x32: CK (or ASM for int8) stage 1, CK stage 2.
    *(
        (act, dtype, qa, qw, qt, True, False)
        for act in ("Swiglu", "GeluTanh")
        for dtype, qa, qw, qt in (
            ("bfloat16", "fp8", "fp8", "per_Tensor"),
            ("bfloat16", "int8", "int8", "per_Tensor"),
            ("bfloat16", "fp8", "uint32", "per_Tensor"),
            ("bfloat16", "fp8", "fp8", "per_Token"),
            ("bfloat16", "int8", "int8", "per_Token"),
            ("bfloat16", "fp8", "uint32", "per_Token"),
            ("bfloat16", "fp8", "fp8", "per_1x128"),
            ("bfloat16", "bfloat16", "bfloat16", "No"),
            ("float16", "float16", "float16", "No"),
        )
    ),
    ("Swiglu", "bfloat16", "fp8", "fp8", "per_Token", True, True),
    ("Swiglu", "bfloat16", "int8", "int8", "per_Token", False, False),
    ("Swiglu", "bfloat16", "bfloat16", "bfloat16", "No", False, False),
    # Not the FlyDSL heuristic on preshuffled weights: CK-Tile split-K at decode sizes.
    (
        "Silu",
        "bfloat16",
        "float4_e2m1fn_x2",
        "float4_e2m1fn_x2",
        "per_1x32",
        True,
        True,
    ),
    # bf16 into MXFP4 SiLU: the a16w4 FlyDSL kernels on gfx950 (#9336), in either
    # gate/up layout, but at CK-Tile split-K sizes; elsewhere CK-Tile split-K or CK.
    ("Silu", "bfloat16", "bfloat16", "float4_e2m1fn_x2", "per_1x32", True, False),
    # bf16 into MXFP4 SiTUv2 with routed weights in stage 1: not FlyDSL, CK-Tile split-K.
    (
        "Situv2",
        "bfloat16",
        "bfloat16",
        "float4_e2m1fn_x2",
        "per_1x32",
        True,
        True,
    ),
)

TUNED_VARIANTS = ("base", "ep", "unshuffled")
GRID_VARIANTS = ("base", "ep")
# Quant types whose keys get the feature variants; a v2 path adds its quant type.
FEATURE_QUANT_TYPES = ("per_Tensor", "No", "per_Token", "per_1x128", "per_1x32")
# Call features only the per_1x32 branches read: per-expert bias, gate/up interleaved
# (`w1.gate_up_interleave=True`), separated and tagged so (`w1.gate_up_interleave=False`,
# as `shuffle_weight_a16w4` leaves it), hidden and intermediate padding (2880 -> 3072).
MXFP4_VARIANTS = ("bias", "interleave", "standard", "pad")
MXFP4_VARIANT_M = (1, 256, 512, 2048, 4096, 16384)
MXFP4_PADS = (192, 192)
# per_1x32 only: inter_dim 128- but not 256-aligned, where FlyDSL takes over from CK-Tile.
MXFP4_SHAPES = ((4096, 384, 128, 8),)  # Qwen3-235B, TP4
# The token counts of `call_only_keys`.
CALL_ONLY_M = (1, 16, 64, 256, 1024, 4096, 32768)

_FP8_NAMES = ("float8_e4m3fn", "float8_e4m3fnuz")


@dataclass(frozen=True)
class Key:
    section: str
    variant: str
    args: tuple
    kwargs: tuple = field(default=())

    def call_kwargs(self):
        return dict(self.kwargs)

    def label(self):
        a = self.args
        parts = [
            self.section,
            self.variant,
            f"M={a[0]}",
            f"H={a[1]}",
            f"I={a[2]}",
            f"E={a[3]}",
            f"k={a[4]}",
            _short(a[10]),
            _short(a[5]),
            _short(a[6]),
            _short(a[7]),
            _short(a[8]),
            f"g1u1={int(a[9])}",
            f"dw={int(a[11])}",
        ]
        if a[12] or a[13]:
            parts.append(f"pad={a[12]},{a[13]}")
        kw = dict(self.kwargs)
        if self.section == "limit":
            parts.append(f"limit={kw['swiglu_limit']:g}")
        if "gate_mode" in kw:
            parts.append(f"gate={_short(kw['gate_mode'])}")
        if kw.get("config_file"):
            parts.append("config=fhmoe")
        return "|".join(parts)


def _short(value):
    text = str(value)
    for prefix in ("torch.", "ActivationType.", "QuantType.", "GateMode."):
        text = text.replace(prefix, "")
    return text


def parse_dtype(text, arch_fp8=None):
    name = str(text).replace("torch.", "")
    if name == "fp8" or (arch_fp8 is not None and name in _FP8_NAMES):
        return arch_fp8
    return getattr(torch, name)


def _enum(enum_cls, text):
    return getattr(enum_cls, str(text).split(".")[-1])


def _activation_kwargs(activation):
    from aiter.fused_moe import _normalize_mxfp4_activation_params

    situ_beta, situ_linear_beta, swiglu_limit = _normalize_mxfp4_activation_params(
        activation, None, None, None
    )
    return {
        "situ_beta": situ_beta,
        "situ_linear_beta": situ_linear_beta,
        "swiglu_limit": swiglu_limit,
    }


def _variant_kwargs(variant, activation):
    from aiter.ops.flydsl.moe_common import GateMode

    shuffled = variant != "unshuffled"
    interleave = variant == "interleave"
    return {
        "is_shuffled": shuffled,
        "gate_mode": GateMode.INTERLEAVE if interleave else GateMode.SEPARATED,
        "is_ep": variant == "ep",
        "has_stage1_bias": variant == "bias",
        "has_stage2_bias": variant == "bias",
        **_activation_kwargs(activation),
        "opus_weights_shuffled": shuffled,
        "gate_up_interleave": (
            True if interleave else False if variant == "standard" else None
        ),
    }


def _make_key(section, variant, shape, combo, extra_kwargs=None):
    token, model_dim, inter_dim, expert, topk = shape
    activation, dtype, q_dtype_a, q_dtype_w, q_type, use_g1u1, doweight, pads = combo
    kwargs = _variant_kwargs(variant, activation)
    kwargs["input_dtype"] = dtype
    if extra_kwargs:
        kwargs.update(extra_kwargs)
    args = (
        int(token),
        int(model_dim),
        int(inter_dim),
        int(expert),
        int(topk),
        dtype,
        q_dtype_a,
        q_dtype_w,
        q_type,
        bool(use_g1u1),
        activation,
        bool(doweight),
        int(pads[0]),
        int(pads[1]),
    )
    return Key(section, variant, args, tuple(sorted(kwargs.items())))


def _row_combo(row, arch_fp8):
    from aiter import ActivationType, QuantType

    return (
        _enum(ActivationType, row["act_type"]),
        parse_dtype(row["dtype"]),
        parse_dtype(row["q_dtype_a"], arch_fp8),
        parse_dtype(row["q_dtype_w"], arch_fp8),
        _enum(QuantType, row["q_type"]),
        bool(int(row["use_g1u1"])),
        bool(int(row["doweight_stage1"])),
        (0, 0),
    )


def _row_shape(row):
    return (
        row["token"],
        row["model_dim"],
        row["inter_dim"],
        row["expert"],
        row["topk"],
    )


def tuned_table():
    import pandas as pd

    from aiter.jit.core import AITER_CONFIGS

    return pd.read_csv(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE)


def fhmoe_table():
    import pandas as pd

    from aiter.jit.core import AITER_CONFIGS

    path = AITER_CONFIGS.AITER_CONFIG_FHMOE_FILE
    return path, pd.read_csv(path)


def limit_table():
    import pandas as pd

    from aiter.jit.core import AITER_CONFIGS

    return pd.read_csv(
        AITER_CONFIGS.AITER_CONFIG_FMOE_SWIGLU_LIMIT_FILE,
        dtype={"_tag": str},
        keep_default_na=False,
    )


def _row_intermediate_pad(row):
    """The row's intermediate_pad: legacy matches a row with a nonzero one only to
    calls with that pad (none: a table without the column, or a blank cell)."""
    import pandas as pd

    pad = row.get("intermediate_pad", 0)
    return 0 if pd.isna(pad) or pad == "" else int(pad)


def tuned_keys(gfx, cu_num, arch_fp8, table=None):
    df = tuned_table() if table is None else table
    rows = df[(df["gfx"] == gfx) & (df["cu_num"] == cu_num)]
    keys = []
    for _, row in rows.iterrows():
        combo = _row_combo(row, arch_fp8)
        pad = _row_intermediate_pad(row)
        if pad:
            combo = (*combo[:-1], (0, pad))
        for variant in TUNED_VARIANTS:
            keys.append(_make_key("tuned", variant, _row_shape(row), combo))
    return keys


def limit_keys(gfx, cu_num, arch_fp8):
    """One key per row of the swiglu_limit table for the arch, with the limit its
    `_tag` names (`swiglu_limit=<limit>`), in the `base` variant; not the CK rows a
    FlyDSL row replaced (`<tag>;flydsl_fallback`), which are read with their pair."""
    from aiter.fused_moe import FLYDSL_FALLBACK_TAG

    df = limit_table()
    rows = df[(df["gfx"] == gfx) & (df["cu_num"] == cu_num)]
    keys = []
    for _, row in rows.iterrows():
        tag = row["_tag"]
        if tag.endswith(f";{FLYDSL_FALLBACK_TAG}"):
            continue
        limit = {"swiglu_limit": float(tag.removeprefix("swiglu_limit="))}
        combo = _row_combo(row, arch_fp8)
        keys.append(_make_key("limit", "base", _row_shape(row), combo, limit))
    return keys


def fhmoe_keys(gfx, cu_num, arch_fp8):
    from aiter.ops.flydsl.moe_common import GateMode

    path, df = fhmoe_table()
    rows = df[(df["gfx"] == gfx) & (df["cu_num"] == cu_num)]
    keys = []
    # Twice the largest tuned token count of each geometry: a token count without an
    # exact row, which the dedicated table does not fall back from.
    untuned = {}
    for _, row in rows.iterrows():
        combo = list(_row_combo(row, arch_fp8))
        combo[-1] = (row["hidden_pad"], row["intermediate_pad"])
        extra = {
            "gate_mode": _enum(GateMode, row["gate_mode"]),
            "config_file": path,
        }
        shape = _row_shape(row)
        keys.append(_make_key("fhmoe", "base", shape, tuple(combo), extra))
        group = (shape[1:], tuple(combo), extra["gate_mode"])
        token = max(int(shape[0]), untuned.get(group, (0,))[0])
        untuned[group] = (token, extra)
    tuned_tokens = {(int(r["token"]), *_row_shape(r)[1:]) for _, r in rows.iterrows()}
    for (dims, combo, _), (token, extra) in untuned.items():
        if (2 * token, *dims) not in tuned_tokens:
            keys.append(_make_key("fhmoe", "base", (2 * token, *dims), combo, extra))
    return keys


def grid_combos(arch_fp8, table=None):
    from aiter import ActivationType, QuantType

    df = tuned_table() if table is None else table
    cols = [
        "act_type",
        "dtype",
        "q_dtype_a",
        "q_dtype_w",
        "q_type",
        "use_g1u1",
        "doweight_stage1",
    ]
    combos = set()
    for _, row in df[cols].drop_duplicates().iterrows():
        combos.add(_row_combo(row, arch_fp8))
    for act, dtype, qa, qw, qt, g1u1, dw in EXTRA_COMBOS:
        combos.add(
            (
                getattr(ActivationType, act),
                parse_dtype(dtype),
                parse_dtype(qa, arch_fp8),
                parse_dtype(qw, arch_fp8),
                getattr(QuantType, qt),
                g1u1,
                dw,
                (0, 0),
            )
        )
    return sorted(combos, key=lambda c: tuple(_short(x) for x in c))


def grid_keys(arch_fp8, table=None):
    from aiter import QuantType

    keys = []
    for combo in grid_combos(arch_fp8, table):
        mxfp4 = combo[4] == QuantType.per_1x32
        shapes = GRID_SHAPES + (MXFP4_SHAPES if mxfp4 else ())
        for model_dim, inter_dim, expert, topk in shapes:
            for token in GRID_M:
                shape = (token, model_dim, inter_dim, expert, topk)
                for variant in GRID_VARIANTS:
                    keys.append(_make_key("grid", variant, shape, combo))
                if not mxfp4 or token not in MXFP4_VARIANT_M:
                    continue
                for variant in MXFP4_VARIANTS:
                    padded = (*combo[:-1], MXFP4_PADS) if variant == "pad" else combo
                    keys.append(_make_key("grid", variant, shape, padded))
    return keys


def call_only_keys(arch_fp8, table=None):
    """The keys a `fused_moe` call reaches on a call-only arch (gfx1250,
    `arch_sim.CALL_ONLY_ARCHS`) past its grouped branch: the grid's quant combinations
    with the activations of every format quantized to fp4, or to fp8 under
    AITER_FORCE_A8W4 (`policy.resolve_activation_dtype`), each g1u1 one also g1u0,
    gate and up interleaved for g1u1 (legacy raises for separated ones there), times
    `GRID_SHAPES` (and
    `MXFP4_SHAPES` for per_1x32), `CALL_ONLY_M`, in the `base` and `ep` variants."""
    from aiter import QuantType
    from aiter.ops.flydsl.moe_common import GateMode

    combos = {
        (*combo[:2], q_dtype_a, *combo[3:5], g1u1, *combo[6:])
        for combo in grid_combos(arch_fp8, table)
        for q_dtype_a in (torch.float4_e2m1fn_x2, arch_fp8)
        for g1u1 in {combo[5], False}
    }
    interleave = {"gate_mode": GateMode.INTERLEAVE, "gate_up_interleave": True}
    keys = []
    for combo in sorted(combos, key=lambda c: tuple(_short(x) for x in c)):
        mxfp4 = combo[4] == QuantType.per_1x32
        shapes = GRID_SHAPES + (MXFP4_SHAPES if mxfp4 else ())
        for model_dim, inter_dim, expert, topk in shapes:
            for token in CALL_ONLY_M:
                shape = (token, model_dim, inter_dim, expert, topk)
                for variant in GRID_VARIANTS:
                    extra = interleave if combo[5] else None
                    keys.append(_make_key("call", variant, shape, combo, extra))
    return keys


_USE_G1U1, _ACTIVATION, _DOWEIGHT, _HIDDEN_PAD, _INTER_PAD = 9, 10, 11, 12, 13


def _feature_variants(arch_fp8):
    """{variant: (positional argument overrides by index, keyword overrides)}."""
    from aiter import ActivationType
    from aiter.ops.flydsl.moe_common import GateMode

    return {
        "num_local_tokens": ({}, {"has_num_local_tokens": True}),
        "act_scales": ({}, {"has_activation_scales": True}),
        "input_act_scales": (
            {},
            {"has_activation_scales": True, "_has_input_activation_scales": True},
        ),
        "fp8_input": ({}, {"input_dtype": arch_fp8, "has_activation_scales": True}),
        "fp8_input_a1_scale": (
            {},
            {
                "input_dtype": arch_fp8,
                "has_activation_scales": True,
                "_has_input_activation_scales": True,
            },
        ),
        "fp8_input_no_scales": ({}, {"input_dtype": arch_fp8}),
        "scatter": ({}, {"has_stage2_scatter": True}),
        "unshuffled": ({}, {"is_shuffled": False, "opus_weights_shuffled": False}),
        "half_shuffled": ({}, {"opus_weights_shuffled": False}),
        "bias1": ({}, {"has_stage1_bias": True}),
        "bias2": ({}, {"has_stage2_bias": True}),
        "gate_interleave": ({}, {"gate_mode": GateMode.INTERLEAVE}),
        "gate_interleave_act_scales": (
            {},
            {"gate_mode": GateMode.INTERLEAVE, "has_activation_scales": True},
        ),
        "gate_interleave_input_act_scales": (
            {},
            {
                "gate_mode": GateMode.INTERLEAVE,
                "has_activation_scales": True,
                "_has_input_activation_scales": True,
            },
        ),
        "gate_up_interleave": ({}, {"gate_up_interleave": True}),
        "limit0": ({}, {"swiglu_limit": 0.0}),
        "limit7": ({}, {"swiglu_limit": 7.0}),
        "limit3": ({}, {"swiglu_limit": 3.0}),
        "limitinf": ({}, {"swiglu_limit": float("inf")}),
        "exclude_mxmoe": ({}, {"_exclude_mxmoe": True}),
        "block_size_M": ({}, {"block_size_M": 64}),
        "q_dtype_a2": ({}, {"q_dtype_a2": arch_fp8}),
        "doweight": ({_DOWEIGHT: True}, {}),
        "gelu": ({_ACTIVATION: ActivationType.Gelu}, {}),
        "no_g1u1": ({_USE_G1U1: False}, {}),
        "pad": ({_HIDDEN_PAD: 128, _INTER_PAD: 128}, {}),
    }


def feature_keys(base_keys, arch_fp8):
    """The `base` tuned and grid keys of `FEATURE_QUANT_TYPES`, one feature added each."""
    from aiter import QuantType

    quant_types = {getattr(QuantType, q) for q in FEATURE_QUANT_TYPES}
    variants = _feature_variants(arch_fp8)
    keys = []
    for key in base_keys:
        if (
            key.variant != "base"
            or key.section not in ("tuned", "grid")
            or key.args[8] not in quant_types
        ):
            continue
        for name, (positional, keyword) in variants.items():
            if key.section == "tuned" and name in TUNED_VARIANTS:
                continue
            args = list(key.args)
            for index, value in positional.items():
                args[index] = value
            kwargs = key.call_kwargs()
            if _ACTIVATION in positional:
                kwargs.update(_activation_kwargs(args[_ACTIVATION]))
            kwargs.update(keyword)
            keys.append(
                Key(key.section, name, tuple(args), tuple(sorted(kwargs.items())))
            )
    return keys


# Token counts between those of `GRID_M`, where the row of a smaller token tier is read:
# a model's overlay geometries are swept at both (`model_keys`).
MODEL_M = (3, 100, 300, 3000, 20000, 65536)


def model_overlay_rows(model, gfx, cu_num):
    """The rows of the arch of model `model`'s overlay tables, of every table legacy
    lays one over (`tuned_table.model_sources`)."""
    import pandas as pd

    from aiter.moev2.dispatch import tuned, tuned_table

    frames = [
        tuned.ensure_gfx_column(pd.read_csv(path))
        for files in tuned_table.model_sources(model)
        for path in files
    ]
    if not frames:
        return pd.DataFrame(columns=["gfx", "cu_num"])
    rows = pd.concat(frames, ignore_index=True)
    return rows[(rows["gfx"] == gfx) & (rows["cu_num"] == cu_num)]


def model_keys(base_keys, gfx, cu_num, arch_fp8, model):
    """The keys model `model`'s overlay changes on the arch: those of `base_keys` (the
    keys of the tables with the overlay laid over them) of a geometry (model_dim,
    inter_dim, experts, topk) one of its rows has, and each geometry and quant
    combination of its rows at every token count of `GRID_M` and `MODEL_M`, in the
    `GRID_VARIANTS` and the feature variants (`feature_keys`)."""
    rows = model_overlay_rows(model, gfx, cu_num)
    geometries = set()
    swept = {}
    for _, row in rows.iterrows():
        geometry = tuple(int(v) for v in _row_shape(row)[1:])
        geometries.add(geometry)
        combo = _row_combo(row, arch_fp8)
        pad = _row_intermediate_pad(row)
        if pad:
            combo = (*combo[:-1], (0, pad))
        for token in sorted({*GRID_M, *MODEL_M}):
            for variant in GRID_VARIANTS:
                key = _make_key("grid", variant, (token, *geometry), combo)
                swept[key.label()] = key
    swept = list(swept.values())
    kept = [k for k in base_keys if tuple(k.args[1:5]) in geometries]
    return kept + swept + feature_keys(swept, arch_fp8)


ACT_DTYPE_QUANT = (
    # (q_type, q_dtype_w)
    ("No", "bfloat16"),
    ("per_Tensor", "fp8"),
    ("per_Token", "fp8"),
    ("per_Token", "int8"),
    ("per_1x128", "fp8"),
    ("per_128x128", "fp8"),
    ("per_1x32", "float4_e2m1fn_x2"),
    ("per_1x32", "fp8"),
    ("per_1x32", "int4"),
    ("per_1x32", "uint32"),
)
ACT_DTYPE_M = (None, 1, 255, 256, 4096)


def activation_dtype_keys(arch_fp8):
    """Argument sets for `resolve_activation_dtype` (the activation quant policy)."""
    from aiter import ActivationType, QuantType
    from aiter.ops.flydsl.moe_common import GateMode

    keys = []
    for q_type, q_dtype_w in ACT_DTYPE_QUANT:
        for activation in ("Silu", "Gelu", "Swiglu", "Situv2", "Relu2"):
            for gate_mode in (GateMode.SEPARATED, GateMode.INTERLEAVE):
                for interleave in (None, True, False):
                    for M in ACT_DTYPE_M:
                        for hidden, a1 in (("bfloat16", False), ("fp8", True)):
                            keys.append(
                                {
                                    "quant_type": getattr(QuantType, q_type),
                                    "q_dtype_w": parse_dtype(q_dtype_w, arch_fp8),
                                    "activation": getattr(ActivationType, activation),
                                    "gate_mode": gate_mode,
                                    "M": M,
                                    "hidden_dtype": parse_dtype(hidden, arch_fp8),
                                    "has_a1_scale": a1,
                                    "gate_up_interleave": interleave,
                                }
                            )
    return keys
