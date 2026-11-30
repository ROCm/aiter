# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Multi-backend bf16 / a16w16 GEMM tuner.

Follows the csrc tuner pattern (like ck_gemm_a8w8, ck_gemm_a8w8_blockscale).
Backends: asm, opus, flydsl, triton, skinny, torch.
hipblaslt is opt-in via --with-hipblaslt (imports from gradlib).
"""

import argparse
import functools
import os
import sys
from functools import lru_cache
from typing import Any, ClassVar

import pandas as pd
import torch
import torch.nn.functional as F

import aiter
from aiter import dtypes, logger
from aiter.jit.core import AITER_CONFIG_GEMM_BF16, get_asm_dir
from aiter.jit.utils.chip_info import get_cu_num, get_gfx, get_gfx_runtime
from aiter.ops.flydsl.gemm_a16w16_policy import (
    get_flydsl_a16w16_configs,
    get_flydsl_a16w16_decode_configs,
)
from aiter.ops.flydsl.gemm_kernels import (
    flydsl_decode_gemm,
    flydsl_hgemm,
    flydsl_hgemm_kernel_name,
)
from aiter.ops.gemm_op_a16w16 import ASM_SPLITK_MAX_GRID
from aiter.ops.opus._arch import _device_arch_and_cu
from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16 as triton_gemm_a16w16
from aiter.utility.base_tuner import GemmCommonTuner
from aiter.utility.mp_tuner import mp_tuner

# ---------------------------------------------------------------------------
# Optional backend imports
# ---------------------------------------------------------------------------

OPUS_TUNE_ERROR = None
try:
    _opus_csrc = os.path.join(os.path.dirname(__file__), "../opus_gemm")
    if _opus_csrc not in sys.path:
        sys.path.insert(0, os.path.abspath(_opus_csrc))
    from opus_gemm_common import get_registry as _opus_get_registry
    from opus_gemm_tune import (
        _ensure_kids_compiled as _opus_ensure_kids_compiled,
    )
    from opus_gemm_tune import (
        _tune_arch,
        _tune_cu,
    )
    from opus_gemm_tune import (
        candidate_kids_for_shape as _opus_candidate_kids_for_shape,
    )
    from opus_gemm_tune import (
        candidate_splitK as _opus_candidate_splitK,
    )
    from opus_gemm_tune import (
        kid_rejects_bias as _opus_kid_rejects_bias,
    )
    from opus_gemm_tune import (
        kid_rejects_shape as _opus_kid_rejects_shape,
    )

    from aiter.ops.opus import opus_gemm as _opus_gemm

    _opus_tune_identity = (_tune_arch, _tune_cu)
except Exception as _opus_exc:  # noqa: BLE001
    _opus_gemm = None
    _opus_tune_identity = None
    _opus_get_registry = None
    _opus_candidate_kids_for_shape = None
    _opus_kid_rejects_shape = None
    _opus_kid_rejects_bias = None
    _opus_candidate_splitK = None
    _opus_ensure_kids_compiled = None
    OPUS_TUNE_ERROR = str(_opus_exc)

HIPBLASLT_TUNE_ERROR = None
try:
    _gradlib_path = os.path.join(os.path.dirname(__file__), "../../gradlib/gradlib")
    if _gradlib_path not in sys.path:
        sys.path.insert(0, os.path.abspath(_gradlib_path))
    from GemmTuner import Gemm as HipblasltGemm
except Exception as _hipb_exc:  # noqa: BLE001
    HipblasltGemm = None
    HIPBLASLT_TUNE_ERROR = str(_hipb_exc)

# ---------------------------------------------------------------------------
# Tolerance helpers
# ---------------------------------------------------------------------------


def _default_tol(outdtype):
    """Return (rtol, atol) for the given output dtype."""
    tol = 5e-2 if outdtype == dtypes.bf16 else 1e-2
    return tol, tol


# ---------------------------------------------------------------------------
# Data generation & reference
# ---------------------------------------------------------------------------


def generate_data(
    m,
    n,
    k,
    indtype,
    outdtype,
    scaleAB,
    is_shuffle=False,
    seed=0,
    bias=False,
    device="cuda:0",
):
    torch.manual_seed(seed)
    if indtype == dtypes.fp8:
        randn_dtype = dtypes.bf16
    else:
        randn_dtype = indtype
    inp = torch.randn((m, k), device=device).to(randn_dtype)
    weights = torch.randn((n, k), device=device).to(randn_dtype)
    if indtype == dtypes.fp8:
        inp, x_scale = aiter.pertoken_quant(inp, quant_dtype=dtypes.fp8)
        weights, w_scale = aiter.pertoken_quant(weights, quant_dtype=dtypes.fp8)
    else:
        scale_half = torch.tensor(0.5, dtype=dtypes.fp32, device=device)
        w_scale = scale_half
        x_scale = scale_half
    if is_shuffle:
        from aiter.ops.shuffle import shuffle_weight

        shuffleweights = shuffle_weight(weights, layout=(16, 16))
    else:
        shuffleweights = weights

    bias = torch.randn(n, device=device).to(outdtype) if bias else None
    out_asm = torch.empty(m, n, dtype=outdtype, device=device)
    return {
        "inp": inp,
        "weights": weights,
        "weights_t": weights.t(),
        "bias": bias,
        "x_scale": x_scale,
        "out_asm": out_asm,
        "shuffleweights": shuffleweights,
        "w_scale": w_scale,
    }


def get_gemm_ref(inp, weights, bias, scaleA, scaleB, indtype, outdtype):
    if indtype == dtypes.fp8:
        x = inp.to(dtypes.fp32) * scaleA
        weight = weights.to(dtypes.fp32) * scaleB
        out = F.linear(x, weight)
        if bias is not None:
            out = out.to(bias) + bias
        return out.to(outdtype)
    else:
        ref = (
            (
                F.linear(inp.to(dtypes.fp32), weights.to(dtypes.fp32))
                + bias.to(dtypes.fp32)
            ).to(outdtype)
            if bias is not None
            else F.linear(inp.to(dtypes.fp32), weights.to(dtypes.fp32)).to(outdtype)
        )
    return ref


# ---------------------------------------------------------------------------
# Per-backend run functions
# ---------------------------------------------------------------------------


def run_gemm_bf16_asm(
    inp, w, out, bias=None, splitK=None, kernelName=None, bpreshuffle=False
):
    return aiter.gemm_a16w16_asm(
        inp,
        w,
        out,
        bias=bias,
        splitK=splitK,
        kernelName=kernelName,
        bpreshuffle=bpreshuffle,
    )


def run_triton_gemm_bf16(input, weight, bias=None, otype=dtypes.bf16):
    return triton_gemm_a16w16(input, weight, bias=bias, dtype=otype)


_opus_max_delta_checked = set()


def run_opus_gemm_bf16(inp, weight, out, bias=None, kid=0, splitK=0):
    """Launch one OPUS kid and run the existing maximum-error check."""
    _opus_gemm(
        inp,
        weight,
        out,
        bias=bias,
        family="a16w16",
        kid=kid,
        split_k=splitK,
    )
    if torch.cuda.is_current_stream_capturing():
        return out
    cache_key = (
        kid,
        splitK,
        inp.size(0),
        weight.size(0),
        inp.size(-1),
        bias is not None,
        str(out.dtype),
    )
    if cache_key in _opus_max_delta_checked:
        return out
    # ``opus_gemm`` is the strict logical-2D public entry point.  Keep this
    # catastrophic-error guard in the same shape domain instead of referring
    # to the pre-split adapter's removed 3D views.
    ref_fp32 = F.linear(inp.float(), weight.float())
    if bias is not None:
        ref_fp32 = ref_fp32 + bias.float()
    max_delta = (out.float() - ref_fp32).abs().max().item()
    max_ref = ref_fp32.abs().max().item()
    bound = max(max_ref * 0.1, 1.0)
    if max_delta > bound:
        raise RuntimeError(
            f"opus maxDelta {max_delta:.3f} > bound {bound:.3f} "
            f"(max|ref|={max_ref:.3f}, scale=0.1) "
            f"for kid={kid} splitK={splitK} bias={bias is not None} "
            f"M={inp.size(0)} N={weight.size(0)} K={inp.size(-1)}"
        )
    _opus_max_delta_checked.add(cache_key)
    return out


@lru_cache(maxsize=1)
def get_native_gemm_funcs():
    from aiter.tuned_gemm import is_skinny_default_shape, skinny_gemm, torch_gemm

    return torch_gemm, skinny_gemm, is_skinny_default_shape


def run_torch_gemm_a16w16(
    input,
    weight,
    bias=None,
    scale_a=None,
    scale_b=None,
    otype=dtypes.bf16,
):
    native_torch_gemm, _, _ = get_native_gemm_funcs()
    return native_torch_gemm(
        input,
        weight,
        0,
        bias=bias,
        otype=otype,
        scale_a=scale_a,
        scale_b=scale_b,
    )


def run_skinny_gemm_a16w16(input, weight, bias=None, otype=dtypes.bf16):
    _, native_skinny_gemm, _ = get_native_gemm_funcs()
    return native_skinny_gemm(input, weight, 2, bias=bias, otype=otype)


def run_flydsl_gemm_bf16(
    input,
    weight,
    out,
    bias=None,
    otype=dtypes.bf16,
    config=None,
    bpreshuffle=False,
):
    if config is None:
        raise ValueError("flydsl tuning requires a kernel config")
    fused_bias = None
    if (
        bias is not None
        and (otype is None or otype == input.dtype)
        and bias.dtype == input.dtype
    ):
        fused_bias = bias
    out = flydsl_hgemm(
        input,
        weight,
        out=out,
        bias=fused_bias,
        block_m=config["block_m"],
        block_n=config["block_n"],
        block_k=config["block_k"],
        split_k=config["split_k"],
        m_waves=config["m_waves"],
        n_waves=config["n_waves"],
        k_waves=config["k_waves"],
        stages=config["stages"],
        group_m=config["group_m"],
        k_stagger=config.get("k_stagger", 0),
        b_non_temporal=config.get("b_non_temporal", False),
        policy=config.get(
            "policy", "ht" if config["use_half_tile_interleaved"] else "ft"
        ),
        out_dtype=otype,
        bpreshuffle=bpreshuffle,
    )
    if bias is not None and fused_bias is None:
        out = out.to(bias.dtype) + bias
    if otype is not None and out.dtype != otype:
        out = out.to(otype)
    return out


def run_flydsl_decode_gemm_bf16(input, weight, out, bias=None, kernel_name=None):
    return flydsl_decode_gemm(input, weight, kernel_name, bias=bias, out=out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _flydsl_b_non_temporal_configs(configs, mode, gfx):
    """Select B's cache policy without changing old names or CSV columns."""
    if mode not in ("auto", "off", "on", "both"):
        raise ValueError(f"Invalid FlyDSL B non-temporal mode: {mode}")
    if mode == "auto":
        # Preserve the previous catalog, including its order and solidx values.
        return configs
    choices = (False, True) if mode == "both" else (mode == "on",)
    selected = []
    for config in configs:
        policy = config.get(
            "policy", "ht" if config["use_half_tile_interleaved"] else "ft"
        )
        if policy in ("rg", "rk"):
            # The ring GEMMs stream B once with their own cache policy; no BNT variants.
            selected.append(config)
        elif gfx == "gfx950" and policy in ("ft", "ht", "hti"):
            selected.extend(dict(config, b_non_temporal=nt) for nt in choices)
        elif config.get("b_non_temporal", False) in choices:
            # Skinny/TDM do not implement BNT; band-stream requires it.
            # Do not manufacture unsupported variants for these policies.
            selected.append(config)
    return selected


def _policy_tuple(value):
    """``--flydsl-policies`` as a tuple of names, or None for the whole catalog."""
    if not value:
        return None
    return tuple(p.strip() for p in value.split(",") if p.strip())


# FlyDSL policies whose kernels read AITER's (16, 16)-preshuffled weight (bpreshuffle=True) at tuning time.
FLYDSL_SHUFFLE_POLICIES = ("rg", "rk")


@lru_cache(maxsize=1)
def get_flydsl_bf16_catalog(
    m: int,
    n: int,
    k: int,
    out_dtype: torch.dtype,
    has_bias: bool,
    in_dtype: torch.dtype = torch.bfloat16,
    b_non_temporal: str = "auto",
    is_shuffle: bool = False,
    policies: tuple | None = None,
):
    if flydsl_hgemm_kernel_name is None:
        return []
    fused_bias = bool(has_bias and out_dtype == in_dtype)
    configs = get_flydsl_a16w16_configs(
        m,
        n,
        k,
        in_dtype,
        out_dtype,
        fused_bias,
    )
    configs = _flydsl_b_non_temporal_configs(configs, b_non_temporal, get_gfx_runtime())
    if policies:
        configs = [
            c
            for c in configs
            if c.get("policy", "ht" if c.get("use_half_tile_interleaved") else "ft")
            in policies
        ]
    if is_shuffle:
        # Only the ring policies read AITER's preshuffled weight (bpreshuffle=True) among the tuned candidates.
        configs = [c for c in configs if c.get("policy") in FLYDSL_SHUFFLE_POLICIES]
    kernels = {
        flydsl_hgemm_kernel_name(
            dtype=in_dtype,
            out_dtype=out_dtype,
            config=config,
            has_bias=fused_bias,
        ): config
        for config in configs
    }
    catalog = [
        (idx, name, dict(kernels[name])) for idx, name in enumerate(sorted(kernels))
    ]
    logger.info(
        f"FlyDSL bf16 catalog size for M={m}, N={n}, K={k}, "
        f"b_non_temporal={b_non_temporal}: {len(catalog)} kernels"
    )
    return catalog


@functools.lru_cache(maxsize=1024)
def compute_gemm_SplitK(M, N, K, tile_m, tile_n, tile_k):
    cu_num = get_cu_num()
    tile_num = ((M + tile_m - 1) // tile_m) * ((N + tile_n - 1) // tile_n)
    if tile_num < cu_num:
        return int(cu_num / tile_num)
    return 4


def get_asm_kernels(file, is_shuffle=False):
    if not os.path.exists(file):
        print(f"ASM kernel list file not exist: {file}")
        return {}
    df = pd.read_csv(file)
    return (
        df.groupby(["tileM", "tileN", "pf", "splitK", "subK", "bias", "bPreshuffle"])[
            "knl_name"
        ]
        .apply(list)
        .to_dict()
    )


ALL_LIBTYPES = [
    "all",
    "asm",
    "hipblaslt",
    "triton",
    "flydsl",
    "torch",
    "skinny",
    "opus",
]


def libtype_list(string):
    values = string.split(",")
    for value in values:
        if value not in ALL_LIBTYPES:
            raise argparse.ArgumentTypeError(f"Invalid libtype: {value}")
    return values


# ---------------------------------------------------------------------------
# Tuner
# ---------------------------------------------------------------------------


class GemmA16W16Tuner(GemmCommonTuner):
    def get_gfx(self):
        return _device_arch_and_cu(torch.cuda.current_device())[0]

    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **GemmCommonTuner.ARG_DEFAULTS,
        "tune_file": f"{AITER_CONFIG_GEMM_BF16}",
        "untune_file": "aiter/configs/bf16_untuned_gemm.csv",
        "errRatio": 0.05,
        "batch": 100,
        "profile_file": "",
        "config_env_name": "AITER_CONFIG_GEMM_BF16",
        "flydsl_b_non_temporal": "auto",
    }

    def __init__(self, name, keys, resultList, description=""):
        super().__init__(name, keys, resultList, description)

    def _setup_specific_arguments(self):
        self.parser.add_argument(
            "--tuned_file",
            type=str,
            default=os.getenv("GTUNE_TUNED", AITER_CONFIG_GEMM_BF16),
            dest="tune_file",
            help="output file for tuned gemm solutions",
        )
        self.parser.add_argument(
            "--input_file",
            type=str,
            default=os.getenv("GTUNE_INPUT", None),
            dest="untune_file",
            help="list of gemms to tune for, mutually exclusive with model_dir",
        )
        self.parser.add_argument(
            "--indtype",
            type=str,
            default=None,
            choices=["f32", "f16", "bf16", "fp8"],
            help="dtype override for all shapes",
        )
        self.parser.add_argument(
            "--outdtype",
            type=str,
            default=None,
            choices=["f32", "f16", "bf16", "fp8"],
            help="output dtype override",
        )
        self.parser.add_argument(
            "--all_bias",
            action="store_true",
            help="Tune for both bias and non-bias cases",
        )
        self.parser.add_argument(
            "--libtype",
            type=libtype_list,
            default=["all"],
            required=False,
            help="choose libtype to tune: all, asm, hipblaslt, triton, flydsl, torch, skinny, opus. "
            "hipblaslt requires --with-hipblaslt.",
        )
        self.parser.add_argument(
            "--flydsl-b-non-temporal",
            "--b-non-temporal",
            dest="flydsl_b_non_temporal",
            choices=("auto", "off", "on", "both"),
            default=self.ARG_DEFAULTS["flydsl_b_non_temporal"],
            help="FlyDSL B cache-policy candidates: auto preserves the existing "
            "catalog; off/on select cached/non-temporal loads; both compares "
            "both for every eligible gfx950 FT/HT tile. Policies without that "
            "mode are excluded (on yields no candidates on non-gfx950). "
            "This controls tuning only, not runtime CSV selection. Winning "
            "names encode _bnt_; old names without it remain cached.",
        )
        self.parser.add_argument(
            "--flydsl-policies",
            dest="flydsl_policies",
            type=str,
            default=None,
            help="comma-separated FlyDSL policies to keep in the candidate catalog "
            "(ft,ht,hti,sk,bs,rg,rk,...); default keeps all. Narrows the sweep, e.g. at "
            "large K where the full ft/ht catalog has ~10^4 candidates per shape.",
        )
        self.parser.add_argument(
            "--with-hipblaslt",
            action="store_true",
            default=False,
            dest="with_hipblaslt",
            help="Include hipblaslt in tuning (disabled by default). "
            "hipblaslt tuning is also available standalone via gradlib/gradlib/gemm_tuner.py.",
        )
        self.parser.add_argument(
            "--candidate-policy",
            choices=("bounded", "deep"),
            default="bounded",
            help="FlyDSL decode (M = 1..5) candidate breadth: 'bounded' times a "
            "small sample, 'deep' times the full catalog.",
        )

    def _clear_op_caches(self):
        from aiter.tuned_gemm import get_GEMM_A16W16_config, get_GEMM_A16W16_config_

        get_GEMM_A16W16_config_.cache_clear()
        get_GEMM_A16W16_config.cache_clear()

    def getKernelName(self, kernelId):
        return None

    def calculate(self, results, bpes=(2, 2, 2)):
        return super().calculate(results, bpes=(2, 2, 2))

    def run_config(self, args):
        from aiter.test_common import checkAllclose, run_perftest
        from aiter.tuned_gemm import gemm_a16w16

        untunedf = self.untunedf
        results = []
        for i in range(len(untunedf)):
            row = untunedf.iloc[i]
            M, N, K = int(row["M"]), int(row["N"]), int(row["K"])
            bias = row["bias"]
            indtype = str(row["dtype"])
            outdtype = str(row["outdtype"])
            scaleAB = row["scaleAB"]
            bpreshuffle = row["bpreshuffle"]
            shape_str = f"({M}, {N}, {K}, {indtype}, bias={bias})"
            allowed_err_ratio, allowed_err_ratio_desc = (
                self._get_run_config_err_ratio_limit(row, args)
            )
            try:
                data = generate_data(
                    M,
                    N,
                    K,
                    eval(indtype),
                    eval(outdtype),
                    scaleAB,
                    bpreshuffle,
                    0,
                    bias,
                )
                inp = data["inp"]
                weights = data["weights"]
                bias_tensor = data["bias"]
                x_scale, w_scale = data["x_scale"], data["w_scale"]
                shuffleweights = data["shuffleweights"]
                w = shuffleweights if bpreshuffle else weights
                scale_a = x_scale if scaleAB else None
                scale_b = w_scale if scaleAB else None
                out, us = run_perftest(
                    gemm_a16w16,
                    inp,
                    w,
                    bias=bias_tensor,
                    otype=eval(outdtype),
                    scale_a=scale_a,
                    scale_b=scale_b,
                    num_warmup=args.warmup,
                    num_iters=args.iters,
                )
                ref = get_gemm_ref(
                    inp,
                    weights,
                    bias_tensor,
                    x_scale,
                    w_scale,
                    eval(indtype),
                    eval(outdtype),
                )
                _rtol, _atol = _default_tol(eval(outdtype))
                err_ratio = checkAllclose(
                    out, ref, atol=_atol, rtol=_rtol, msg=f"run_config {shape_str}"
                )
                status = (
                    "ok"
                    if err_ratio <= allowed_err_ratio
                    else f"mismatch:err_ratio={err_ratio:.6g}(>{allowed_err_ratio_desc})"
                )
                results.append({"shape": shape_str, "e2e_us": us, "status": status})
            except Exception as e:  # noqa: BLE001
                results.append(
                    {"shape": shape_str, "e2e_us": -1, "status": f"error:{e}"}
                )
            finally:
                torch.cuda.empty_cache()
        return results

    def get_untuned_gemm_list(self, untuned_gemm_file):
        assert os.path.exists(
            untuned_gemm_file
        ), f"Not exist untuned file: {untuned_gemm_file}"
        untunedf = pd.read_csv(untuned_gemm_file).fillna("")
        return untunedf.drop_duplicates().reset_index(drop=True)

    def pre_process(self, args):
        if args.all:
            self.get_retune_gemm_list(args)
        else:
            self.untunedf = self.get_untuned_gemm_list(args.untune_file)
            if "outdtype" not in self.untunedf.columns:
                self.untunedf["outdtype"] = self.untunedf["dtype"]
            if "scaleAB" not in self.untunedf.columns:
                self.untunedf["scaleAB"] = False
            _cli_to_dtypes = {
                "f16": "fp16",
                "f32": "fp32",
                "bf16": "bf16",
                "fp8": "fp8",
            }
            if args.indtype is not None:
                self.untunedf["dtype"] = f"dtypes.{_cli_to_dtypes[args.indtype]}"
            if args.outdtype is not None:
                self.untunedf["outdtype"] = f"dtypes.{_cli_to_dtypes[args.outdtype]}"
            self.tunedf = self.get_tuned_gemm_list(self.get_out_file(args.tune_file))
            self.untunedf["gfx"] = self.get_gfx()
            self.untunedf["cu_num"] = self.get_cu_num()
            self.untunedf = self.untunedf[self.keys]
            untunedf_cols = self.untunedf.columns
            if len(self.tunedf) != 0:
                mask = self.untunedf.apply(tuple, axis=1).isin(
                    self.tunedf[untunedf_cols].apply(tuple, axis=1)
                )
                if args.verbose:
                    logger.info("skiped tuned shapes:")
                    print(self.untunedf[mask])
                self.untunedf = self.untunedf[~mask]
            self.untunedf = self.untunedf.drop_duplicates().reset_index(drop=True)
            print("untunedf is ", self.untunedf)

    # -------------------------------------------------------------------
    # Per-backend task builders (called from tune())
    # -------------------------------------------------------------------

    def _get_asm_tasks(
        self, info_keys, has_bias, indtype, outdtype, scaleAB, is_shuffle, run_kwargs
    ):
        M, N, K = info_keys[2], info_keys[3], info_keys[4]
        if (scaleAB or K % 64 != 0 or indtype != dtypes.bf16) and get_gfx() == "gfx942":
            return []
        if (
            scaleAB or K % 64 != 0 or N % 64 != 0 or indtype != dtypes.bf16
        ) and get_gfx() == "gfx950":
            return []
        asm_kernel_list_csv = f"{get_asm_dir()}/bf16gemm/bf16gemm_fp32bf16.csv"
        asm_kernels = get_asm_kernels(asm_kernel_list_csv, is_shuffle)
        rtol, atol = _default_tol(outdtype)
        tasks = []
        solidx = 0
        for key in asm_kernels:
            tile_m, tile_n, _pf, splitK_flag, subK, bias_flag, bPreshuffle = key
            kernelName = asm_kernels[key][0]
            start = 1
            if splitK_flag:
                maxSplitK = compute_gemm_SplitK(M, N, K, tile_m, tile_n, 256)
                start = 2
            else:
                maxSplitK = 1
            maxSplitK = min(maxSplitK, 16)
            if not bias_flag and has_bias:
                continue
            if (bPreshuffle == 0 and is_shuffle) or (
                bPreshuffle == 1 and not is_shuffle
            ):
                continue
            solidx += 1
            for sk in range(start, maxSplitK + 1):
                if K / sk < subK:
                    break
                if sk > 1:
                    gdx = (N + tile_n - 1) // tile_n
                    gdy = (M + tile_m - 1) // tile_m
                    if gdx * gdy > ASM_SPLITK_MAX_GRID:
                        continue
                info = (info_keys, solidx, sk, kernelName, "asm", is_shuffle)
                tasks.append(
                    (
                        info,
                        generate_data,
                        (M, N, K, indtype, outdtype, scaleAB, is_shuffle, 0, has_bias),
                        run_gemm_bf16_asm,
                        (
                            ["inp", "shuffleweights", "out_asm", "bias"],
                            sk,
                            kernelName,
                            is_shuffle,
                        ),
                        dict(run_kwargs),
                        get_gemm_ref,
                        (
                            ["inp", "weights", "bias", "x_scale", "w_scale"],
                            indtype,
                            outdtype,
                        ),
                        {},
                        None,
                        rtol,
                        atol,
                        None,
                        None,
                        ("out_asm",),
                    )
                )
        return tasks

    def _get_opus_tasks(
        self, info_keys, has_bias, indtype, outdtype, scaleAB, is_shuffle, run_kwargs
    ):
        if _opus_gemm is None:
            logger.warning(f"opus not available, skip. reason: {OPUS_TUNE_ERROR}")
            return []
        if scaleAB or indtype != dtypes.bf16:
            return []
        M, N, K = info_keys[2], info_keys[3], info_keys[4]
        gfx, cu_num = info_keys[0], int(info_keys[1])
        if (gfx, cu_num) != _opus_tune_identity:
            raise ValueError("Opus task namespace disagrees with the tuner catalog")
        kernels = _opus_get_registry("a16w16", gfx, cu_num)
        rtol, atol = _default_tol(outdtype)
        cand_kids = _opus_candidate_kids_for_shape(M, N, K, has_bias, cu_num)
        tasks = []
        for kid in sorted(cand_kids):
            k_inst = kernels.get(kid)
            if k_inst is None:
                continue
            if _opus_kid_rejects_shape(k_inst, M, N, K, cu_num):
                continue
            if _opus_kid_rejects_bias(k_inst, has_bias):
                continue
            if k_inst.splitk_workspace_dtype is not None:
                splitK_range = _opus_candidate_splitK(M, N, K, 1, cu_num, k_inst)
            else:
                splitK_range = [0]
            for sk in splitK_range:
                info = (info_keys, kid, sk, k_inst.name, "opus", is_shuffle)
                tasks.append(
                    (
                        info,
                        generate_data,
                        (M, N, K, indtype, outdtype, scaleAB, is_shuffle, 0, has_bias),
                        run_opus_gemm_bf16,
                        (["inp", "weights", "out_asm", "bias"], kid, sk),
                        dict(run_kwargs),
                        get_gemm_ref,
                        (
                            ["inp", "weights", "bias", "x_scale", "w_scale"],
                            indtype,
                            outdtype,
                        ),
                        {},
                        None,
                        rtol,
                        atol,
                        None,
                        None,
                        ("out_asm",),
                    )
                )
        logger.info(f"opus candidate count for M={M}, N={N}, K={K}: {len(tasks)}")
        return tasks

    def _get_flydsl_tasks(
        self,
        info_keys,
        has_bias,
        indtype,
        outdtype,
        scaleAB,
        is_shuffle,
        run_kwargs,
        b_non_temporal="auto",
        policies=None,
    ):
        supported_dtype = indtype == dtypes.bf16 or (
            get_gfx_runtime() == "gfx1250" and indtype == dtypes.fp16
        )
        if scaleAB or not supported_dtype:
            return []
        M, N, K = (int(info_keys[2]), int(info_keys[3]), int(info_keys[4]))
        rtol, atol = _default_tol(outdtype)
        flydsl_catalog = get_flydsl_bf16_catalog(
            M,
            N,
            K,
            outdtype,
            has_bias,
            indtype,
            b_non_temporal,
            bool(is_shuffle),
            policies,
        )
        tasks = []
        # Decode kernels read the plain weight; preshuffled shapes get none.
        decode_configs = (
            []
            if is_shuffle
            else get_flydsl_a16w16_decode_configs(
                M,
                N,
                K,
                outdtype,
                has_bias,
                getattr(self, "candidate_policy", "bounded"),
            )
        )
        for solidx, kernel_name, config in decode_configs:
            info = (info_keys, solidx, 0, kernel_name, "flydsl", is_shuffle)
            tasks.append(
                (
                    info,
                    generate_data,
                    (M, N, K, indtype, outdtype, scaleAB, is_shuffle, 0, has_bias),
                    run_flydsl_decode_gemm_bf16,
                    (["inp", "weights", "out_asm", "bias"], kernel_name),
                    dict(run_kwargs),
                    get_gemm_ref,
                    (
                        ["inp", "weights", "bias", "x_scale", "w_scale"],
                        indtype,
                        outdtype,
                    ),
                    {},
                    None,
                    rtol,
                    atol,
                    None,
                    None,
                    ("out_asm",),
                )
            )
        for solidx, kernel_name, config in flydsl_catalog:
            info = (
                info_keys,
                solidx,
                config["split_k"],
                kernel_name,
                "flydsl",
                is_shuffle,
            )
            tasks.append(
                (
                    info,
                    generate_data,
                    (M, N, K, indtype, outdtype, scaleAB, is_shuffle, 0, has_bias),
                    run_flydsl_gemm_bf16,
                    (
                        [
                            "inp",
                            "shuffleweights" if is_shuffle else "weights",
                            "out_asm",
                            "bias",
                        ],
                        outdtype,
                        config,
                        bool(is_shuffle),
                    ),
                    dict(run_kwargs),
                    get_gemm_ref,
                    (
                        ["inp", "weights", "bias", "x_scale", "w_scale"],
                        indtype,
                        outdtype,
                    ),
                    {},
                    None,
                    rtol,
                    atol,
                    None,
                    None,
                    ("out_asm",),
                )
            )
        logger.info(f"FlyDSL candidate count for M={M}, N={N}, K={K}: {len(tasks)}")
        return tasks

    def _get_skinny_tasks(
        self, info_keys, has_bias, indtype, outdtype, scaleAB, is_shuffle, run_kwargs
    ):
        if is_shuffle:
            return []
        M, N, K = info_keys[2], info_keys[3], info_keys[4]
        _, _, native_is_skinny = get_native_gemm_funcs()
        if not native_is_skinny(M, N, K, indtype):
            return []
        rtol, _ = _default_tol(outdtype)
        info = (info_keys, 2, 0, "sol2", "skinny", is_shuffle)
        return [
            (
                info,
                generate_data,
                (M, N, K, indtype, outdtype, scaleAB, is_shuffle, 0, has_bias),
                run_skinny_gemm_a16w16,
                (["inp", "weights", "bias"], outdtype),
                dict(run_kwargs),
                get_gemm_ref,
                (["inp", "weights", "bias", "x_scale", "w_scale"], indtype, outdtype),
                {},
                None,
                rtol,
                rtol,
            )
        ]

    def _get_torch_tasks(
        self, info_keys, has_bias, indtype, outdtype, scaleAB, is_shuffle, run_kwargs
    ):
        if is_shuffle:
            return []
        if indtype not in [dtypes.fp16, dtypes.bf16, dtypes.fp8]:
            return []
        M, N, K = info_keys[2], info_keys[3], info_keys[4]
        rtol, _ = _default_tol(outdtype)
        info = (info_keys, 0, 0, "native", "torch", is_shuffle)
        return [
            (
                info,
                generate_data,
                (M, N, K, indtype, outdtype, scaleAB, is_shuffle, 0, has_bias),
                run_torch_gemm_a16w16,
                (["inp", "weights", "bias", "x_scale", "w_scale"], outdtype),
                dict(run_kwargs),
                get_gemm_ref,
                (["inp", "weights", "bias", "x_scale", "w_scale"], indtype, outdtype),
                {},
                None,
                rtol,
                rtol,
            )
        ]

    def _get_triton_tasks(
        self, info_keys, has_bias, indtype, outdtype, scaleAB, is_shuffle, run_kwargs
    ):
        if scaleAB or is_shuffle or indtype != dtypes.bf16:
            return []
        M, N, K = info_keys[2], info_keys[3], info_keys[4]
        rtol, _ = _default_tol(outdtype)
        info = (info_keys, 0, 0, "auto", "triton", is_shuffle)
        return [
            (
                info,
                generate_data,
                (M, N, K, indtype, outdtype, scaleAB, is_shuffle, 0, has_bias),
                run_triton_gemm_bf16,
                (["inp", "weights", "bias"], outdtype),
                dict(run_kwargs),
                get_gemm_ref,
                (["inp", "weights", "bias", "x_scale", "w_scale"], indtype, outdtype),
                {},
                None,
                rtol,
                rtol,
            )
        ]

    # -------------------------------------------------------------------
    # hipblaslt (delegates to gradlib)
    # -------------------------------------------------------------------

    def _run_hipblaslt(self, ds, args):
        """Run hipblaslt tuning for a single shape via gradlib's Gemm class.

        Gradlib's Gemm uses the same info format:
            (shape_8tuple, solidx, splitK, kernelName, libtype, bpreshuffle)
        We just prepend (gfx, cu_num) to the shape tuple to match self.keys.
        """
        if HipblasltGemm is None:
            logger.warning(
                f"hipblaslt not available, skip. reason: {HIPBLASLT_TUNE_ERROR}"
            )
            return []
        indtype = eval(ds["dtype"])
        outdtype = eval(ds["outdtype"])
        rtol, atol = _default_tol(outdtype)
        gfx = self.get_gfx()
        cu_num = self.get_cu_num()
        gemmobj = HipblasltGemm(
            ds["M"],
            ds["N"],
            ds["K"],
            ds["bias"],
            indtype=indtype,
            outdtype=outdtype,
            scaleAB=ds["scaleAB"],
            is_shuffle=ds["bpreshuffle"],
            mp=args.mp,
            err_ratio=args.errRatio,
            profile_file=args.profile_file,
            num_warmup=10,
            timeout=args.timeout,
            verbose=args.verbose,
            rtol=rtol,
            atol=atol,
            policy=self.policy_for(args),
        )
        rets = gemmobj.run_solutions()
        gemmobj.cleanup()

        result = []
        from aiter.utility.tune_result import TuneResult

        for el in rets:
            info, us, err_ratio = el
            shape_tuple, solidx, splitK, kernelName, libtype, bpreshuffle = info
            keys_10 = (gfx, cu_num) + shape_tuple
            result.append(
                TuneResult(
                    (keys_10, solidx, splitK, kernelName, libtype, bpreshuffle),
                    us,
                    err_ratio,
                    getattr(el, "watts", float("nan")),
                )
            )
        return result

    # -------------------------------------------------------------------
    # Main tune loop
    # -------------------------------------------------------------------

    def tune(self, untunedf, tunedf, args):
        libtype = args.libtype
        with_hipblaslt = getattr(args, "with_hipblaslt", False)
        self.candidate_policy = getattr(args, "candidate_policy", "bounded")
        gfx = self.get_gfx()
        cu_num = self.get_cu_num()
        run_kwargs = {"num_warmup": 10, "num_iters": 101}

        task = []
        tasks_data = []
        hipblaslt_rets = []
        opus_kids = set()

        for i in range(len(untunedf)):
            ds = untunedf.loc[i, :]
            indtype = eval(ds["dtype"])
            outdtype = eval(ds["outdtype"])
            outdtype = outdtype if outdtype is not None else indtype
            M, N, K = ds["M"], ds["N"], ds["K"]
            has_bias = ds["bias"]
            scaleAB = ds["scaleAB"]
            is_shuffle = ds["bpreshuffle"]
            info_keys = (
                gfx,
                cu_num,
                M,
                N,
                K,
                has_bias,
                str(indtype),
                str(outdtype),
                scaleAB,
                is_shuffle,
            )
            common = (
                info_keys,
                has_bias,
                indtype,
                outdtype,
                scaleAB,
                is_shuffle,
                run_kwargs,
            )

            prev_count = len(task)
            if "all" in libtype or "asm" in libtype:
                task.extend(self._get_asm_tasks(*common))
            if "all" in libtype or "flydsl" in libtype:
                task.extend(
                    self._get_flydsl_tasks(
                        *common,
                        b_non_temporal=getattr(args, "flydsl_b_non_temporal", "auto"),
                        policies=_policy_tuple(getattr(args, "flydsl_policies", None)),
                    )
                )
            if "all" in libtype or "skinny" in libtype:
                task.extend(self._get_skinny_tasks(*common))
            if "all" in libtype or "torch" in libtype:
                task.extend(self._get_torch_tasks(*common))
            if "all" in libtype or "triton" in libtype:
                task.extend(self._get_triton_tasks(*common))
            if "all" in libtype or "opus" in libtype:
                opus_tasks = self._get_opus_tasks(*common)
                opus_kids.update(t[0][1] for t in opus_tasks)
                task.extend(opus_tasks)

            shape_kernel_nums = len(task) - prev_count
            tasks_data.append((shape_kernel_nums, ()))

            if with_hipblaslt and ("all" in libtype or "hipblaslt" in libtype):
                hipblaslt_rets.extend(self._run_hipblaslt(ds, args))

        if (
            opus_kids
            and _opus_ensure_kids_compiled is not None
            and _opus_ensure_kids_compiled(opus_kids)
        ):
            logger.info(
                f"opus subset-compile: prepared module for "
                f"{len(opus_kids)} candidate kids"
            )

        ret = []
        if task:
            ret = mp_tuner(
                task,
                tasks_data,
                args.mp,
                False,
                args.shape_grouped,
                args.errRatio,
                timeout=args.timeout,
                verbose=args.verbose,
            )

        return ret + hipblaslt_rets

    def result_to_df(self, results):
        resultdf = pd.DataFrame(columns=self.columns)
        rows = []
        for el in results:
            info, time, err_ratio = el
            keys, kernelId, splitK, kernelName, libtype, _bpreshuffle = info
            if kernelName == "" or pd.isna(kernelName):
                if libtype == "hipblaslt":
                    try:
                        kernelName = aiter.getHipblasltKernelName(int(kernelId))
                    except Exception:  # noqa: BLE001
                        kernelName = "None"
                else:
                    kernelName = "None"
            tflops, bw = self.calculate(el)
            key_dict = dict(zip(self.keys, keys))
            metrics = {
                "libtype": [libtype],
                "solidx": [kernelId],
                "splitK": [splitK],
                "us": [time],
                "kernelName": [kernelName],
                "err_ratio": [err_ratio],
                "tflops": [tflops],
                "bw": [bw],
            }
            extra, watt_text = self.policy.result_metrics(el, tflops)
            metrics.update(extra)
            if len(results) == self.topk:
                print(
                    f"Tuning result for {str(key_dict).strip('{}')} is "
                    f"libtype={libtype} kernelId={kernelId} {kernelName} "
                    f"splitK={splitK}, {time}us, err_ratio={err_ratio}, "
                    f"tflops={tflops} TFLOPS, bw={bw} GB/s{watt_text}"
                )
            key_dict.update(metrics)
            rows.append(key_dict)
        # Build the frame once. Concatenating per row is O(n^2) in both time and
        # allocation: with -o2 (profile of every candidate) a 42-shape x ~600
        # candidate run spends hours here AFTER all GPU work is done.
        if rows:
            resultdf = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
        return resultdf


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    key = [
        "gfx",
        "cu_num",
        "M",
        "N",
        "K",
        "bias",
        "dtype",
        "outdtype",
        "scaleAB",
        "bpreshuffle",
    ]
    resultList = [
        "libtype",
        "solidx",
        "splitK",
        "us",
        "kernelName",
        "err_ratio",
        "tflops",
        "bw",
    ]
    tuner = GemmA16W16Tuner(
        "GemmA16W16Tuner",
        key,
        resultList,
        description="Tune a16w16 (bf16) GEMM across multiple backends",
    )
    args = tuner.parse_args()
    tuner.run(args, False)
