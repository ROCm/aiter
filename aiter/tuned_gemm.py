"""
* Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
* Copyright (C) 2024-2026, The vLLM team.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*      http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
"""

import functools
import os

import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from aiter import dtypes, gemm_a16w16_asm, hipb_create_extension, hipb_mm, logger
from aiter.aot.flydsl.call_warm_up import GEMM_REPLAY, replayed_entry
from aiter.jit.core import AITER_CONFIGS, AITER_LOG_TUNED_CONFIG
from aiter.jit.utils.build_targets import base_gfx_arch
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.gemm_op_a16w16 import gemm_a16w16_asm_has_kernel
from aiter.ops.gemm_op_common import get_padded_m
from aiter.ops.opus import _arch as _opus_arch
from aiter.plugin import route as _route

try:
    from aiter.ops.opus import opus_gemm as _opus_launch
    from aiter.ops.opus.gemm_op_a16w16 import (
        _launch_a16w16_gemm_resolved as _opus_launch_resolved,
    )
except Exception:  # noqa: BLE001  blanket catch is intentional here
    _opus_launch = None
    _opus_launch_resolved = None

_DEFAULT_OPUS_LAUNCH = _opus_launch


@functools.lru_cache(maxsize=1)
def _get_flydsl_gemm_kernels():
    from aiter.ops.flydsl import gemm_kernels

    return gemm_kernels


def _gfx1250_gluon_a16w16_has_config(N, K):
    """Whether Triton (gluon) has a gfx1250 A16W16 config made for this (N, K)."""
    from aiter.ops.triton.utils.config_utils import resolve_config_dir

    # The file's "any" entry covers the M buckets it does not list, so a file for (N, K), not
    # get_gemm_config's is_tuned for this M, tells whether Triton runs a config made for this shape.
    cfg_dir = resolve_config_dir("gemm", "GEMM-A16W16", backend="gluon")
    return os.path.isfile(f"{cfg_dir}/GEMM-A16W16-N={N}-K={K}.json")


def _gfx1250_flydsl_default_kernel(M, N, K, bias, dtype, otype):
    """The FlyDSL kernel for a gfx1250 BF16 GEMM without a tuned row, or None.

    The limits come from timing these two FlyDSL configs against Triton's gluon DEFAULT.json on a 256-CU gfx1250 B0,
    over the untuned BF16 CSV shapes with N >= 4096 and K >= 512 (FlyDSL 0.4.0; the limits again with 0.5.5). FlyDSL
    was faster for M from 512 to 1024 and above 4096, and not for 1024 < M <= 4096, the M_LEQ_2048 and M_LEQ_4096
    buckets of that file. With fewer tiles Triton was faster, and K < 512 is too short for the 4-stage pipeline.
    op_tests/op_benchmarks/flydsl/bench_gfx1250_bf16_default.py repeats the measurement.
    """
    if dtype != dtypes.bf16 or otype not in (dtypes.bf16, dtypes.fp32):
        return None
    # flydsl_gemm adds a bias it cannot fuse in the bias dtype, so a BF16 bias would round an FP32 output.
    if bias and otype == dtypes.fp32:
        return None
    if M < 512 or N < 4096 or K < 512:
        return None
    # Tied to the gfx1250 gluon DEFAULT.json buckets, which TestGfx1250DefaultDispatch pins; measure again when they change.
    if 1024 < M <= 4096:
        return None
    big = M > 768
    config = {
        "block_m": 256 if big else 128,
        "block_n": 128,
        "block_k": 64,
        "stages": 4,
        "split_k": 1,
        "m_waves": 4 if big else 2,
        "n_waves": 2,
        "k_waves": 1,
        "group_m": 0,
        "use_half_tile_interleaved": False,
    }
    return _get_flydsl_gemm_kernels().flydsl_hgemm_kernel_name(
        dtype=dtype, out_dtype=otype, config=config, has_bias=bias, target_gfx="gfx1250"
    )


def _gfx1250_flydsl_c_fits(M, N, kernel_name):
    """Whether the gfx1250 FlyDSL kernel can write all of a contiguous M x N output C."""
    params = _get_flydsl_gemm_kernels().get_flydsl_hgemm_kernel_params(kernel_name)
    block_m = params["block_m"]
    out_bytes = 4 if params["out_dtype"] == "fp32" else 2
    # C takes 32-bit byte offsets and a 32-bit record count, which alone drops the last tile's rows past M;
    # those rows wrap onto the first rows of C once they reach 2^32.
    return -(-M // block_m) * block_m * N * out_bytes < 1 << 32


this_dir = os.path.dirname(os.path.abspath(__file__))

extensions_created = False
untune_path = f"{this_dir}/configs/bf16_untuned_gemm.csv"
tune_path = AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE
tuned_df = pd.DataFrame(
    columns=[
        "M",
        "N",
        "K",
        "bias",
        "dtype",
        "outdtype",
        "scaleAB",
        "bpreshuffle",
    ]
)


@functools.lru_cache(maxsize=1)
def get_GEMM_A16W16_config_():
    tuned_file = AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE
    gemm_dict = {}
    if os.path.exists(tuned_file):
        gemm_dict = pd.read_csv(f"{tuned_file}").drop_duplicates()
        gemm_dict = gemm_dict.set_index(
            [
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
        ).to_dict("index")
    return gemm_dict


def is_skinny_default_shape(
    M: int,
    N: int,
    K: int,
    dtype,
    cu_num: int | None = None,
):
    if isinstance(dtype, str):
        dtype = eval(dtype)
    cu_num = get_cu_num() if cu_num is None else cu_num
    return (
        dtype in [dtypes.fp16, dtypes.bf16]
        and K % 8 == 0
        and (
            (
                ((M == 1 and N <= 2 * cu_num) or (M > 1 and M <= 4 and N <= cu_num))
                and K <= 9216
            )
            or ((M > 4 and M <= 8 and N <= cu_num) and K <= 5120)
            or ((M > 8 and M <= 16 and N <= cu_num) and K <= 256)
        )
    )


def get_GEMM_A16W16_tuned_config(
    M: int,
    N: int,
    K: int,
    bias: bool,
    dtype: str,
    otype: str,
    scaleAB: bool = False,
    bpreshuffle: bool = False,
    gfx: str | None = None,
    cu_num: int | None = None,
):
    """Return the tuned config for this GEMM, or None if no usable row exists.

    Rows naming a FlyDSL kernel missing from the catalog, or an OPUS candidate
    that no longer resolves, are skipped as if absent.
    """
    cfg = get_GEMM_A16W16_config_()
    cu_num = get_cu_num() if cu_num is None else cu_num
    padded_M = M
    config = None
    if gfx is None:
        gfx = get_gfx_runtime()
    runtime_gfx = gfx
    # A0 bring-up: a gfx1250-strict build has no tuned rows of its own; reuse
    # the gfx1250 family rows for coverage (perf parity is a later follow-up).
    # An exact strict row still wins when one exists; the guard keeps the scan
    # off the normal (non-strict) runtime path entirely.
    borrowed_rows = base_gfx_arch(gfx) != gfx and gfx not in {
        k[0] for k in cfg if isinstance(k, tuple) and k
    }
    if borrowed_rows:
        gfx = base_gfx_arch(gfx)
    warned_invalid_opus = set()
    for gl in [None, 0, 1]:
        padded_M = M if gl is None else get_padded_m(M, N, K, gl)
        config = cfg.get(
            (
                gfx,
                cu_num,
                padded_M,
                N,
                K,
                bias,
                str(dtype),
                str(otype),
                scaleAB,
                bpreshuffle,
            ),
            None,
        )
        if config is not None:
            if config["libtype"] == "flydsl":
                kernels = _get_flydsl_gemm_kernels()
                flydsl_config = kernels.get_flydsl_hgemm_kernel_params(
                    config["kernelName"]
                )
                # None means the tuned CSV names a kernel absent from this
                # catalog version; it is unrelated to FlyDSL import availability.
                if flydsl_config is None or (
                    bpreshuffle
                    and (
                        flydsl_config["policy"] not in ("ft", "sk", "rg", "rk")
                        or (
                            flydsl_config["policy"] == "ft"
                            and (
                                flydsl_config["split_k"] != 1
                                or flydsl_config["k_waves"] != 1
                            )
                        )
                        or gfx != "gfx950"
                        or str(dtype) != str(dtypes.bf16)
                    )
                ):
                    logger.warning(
                        f"FlyDSL kernel '{config['kernelName']}' from tuned config is not "
                        "recognized by the current catalog; falling back to next candidate."
                    )
                    config = None
                elif (
                    flydsl_config["policy"] in kernels.SMALL_M_POLICIES
                    and padded_M != M
                ):
                    # Small-M kernels are compiled for an exact M; a padded-M
                    # row of another M does not apply.
                    config = None
                elif not kernels.flydsl_hgemm_policy_runs_on(
                    flydsl_config["policy"], runtime_gfx
                ):
                    # e.g. a gfx1250-strict runtime borrowing a gfx1250 TDM row.
                    logger.warning(
                        f"FlyDSL kernel '{config['kernelName']}' from tuned config does not "
                        f"run on {runtime_gfx}; falling back to next candidate."
                    )
                    config = None
                elif flydsl_config["use_split_k_workspace"] and (
                    runtime_gfx != "gfx950"
                    or bias
                    or str(dtype) != str(dtypes.bf16)
                    or str(otype) != str(dtypes.bf16)
                    or not kernels.flydsl_hgemm_workspace_shape_supported(
                        flydsl_config, M, N, K
                    )
                ):
                    logger.warning(
                        f"FlyDSL workspace kernel '{config['kernelName']}' does not "
                        f"support shape ({M}, {N}, {K}) or the requested dtype, bias, "
                        f"or device; falling back to next candidate."
                    )
                    config = None
            elif (
                config["libtype"] == "asm"
                and gemm_a16w16_asm_has_kernel(runtime_gfx, N, bpreshuffle, bias) != 1
            ):
                # The asm module's kernel table holds only the arches it was
                # built for (GPU_ARCHS): without the running one, launching this
                # row raises, so treat it as missing and let the default decide.
                logger.warning(
                    f"asm kernel '{config['kernelName']}' from tuned config has no "
                    f"bf16gemm kernel table for {runtime_gfx} in this build; "
                    "falling back to next candidate."
                )
                config = None
            if config is None:
                continue
            # OPUS resolves kernel ids for the exact arch, so a borrowed gfx1250
            # OPUS row cannot launch on gfx1250-strict; fall through to the default.
            if borrowed_rows and config["libtype"] == "opus":
                config = None
                continue
            if config["libtype"] == "opus":
                resolved = None
                if _opus_launch is not None:
                    from aiter.ops.opus.policy import resolve_a16w16_tuned_candidate
                    from csrc.opus_gemm.opus_gemm_common import (
                        get_kernel_instance,
                        parse_integer,
                    )

                    # OPUS dispatch resolves the kid under the device's exact
                    # arch, not the gfx1250 row key a strict device reuses.
                    try:
                        kid = parse_integer(config["solidx"], name="saved kernel id")
                        instance = get_kernel_instance(
                            runtime_gfx, "a16w16", kid, cu_num=cu_num
                        )
                        name = str(config.get("kernelName", ""))
                        if instance is not None and (
                            name in ("", "nan", "None") or name == instance.name
                        ):
                            resolved = resolve_a16w16_tuned_candidate(
                                arch=runtime_gfx,
                                M=M,
                                N=N,
                                K=K,
                                batch=1,
                                cu_num=cu_num,
                                has_bias=bias,
                                input_dtype=eval(dtype),
                                output_dtype=eval(otype),
                                requested_kid=kid,
                                requested_split_k=config.get("splitK"),
                            )
                    except (ValueError, KeyError, TypeError):
                        pass
                if resolved is None:
                    # Discard the whole stale (kid, split-K) pair before
                    # trying another padded row or the default fallback.
                    invalid_row = (
                        padded_M,
                        config.get("solidx"),
                        config.get("splitK"),
                    )
                    if invalid_row not in warned_invalid_opus:
                        logger.warning(
                            "Ignoring invalid OPUS tuned row for gfx=%s, "
                            "shape=(%d,%d,%d), kid=%r, splitK=%r; trying "
                            "the next padded row or default backend",
                            runtime_gfx,
                            padded_M,
                            N,
                            K,
                            config.get("solidx"),
                            config.get("splitK"),
                        )
                        warned_invalid_opus.add(invalid_row)
                    config = None
                    continue
                config = dict(config)
                config["solidx"] = int(resolved.resolved_kid)
                config["_opus_plan"] = resolved
            if AITER_LOG_TUNED_CONFIG:
                kernelName = (
                    config["kernelName"] if config["libtype"] != "hipblaslt" else ""
                )
                logger.info(
                    f"shape is M:{M}, N:{N}, K:{K} {dtype=} {otype=} {bias=}, {scaleAB=}, {bpreshuffle=} found padded_M: {padded_M}, N:{N}, K:{K} is tuned on cu_num = {cu_num} in {AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE}, libtype is {config['libtype']}, kernel name is {kernelName}"
                )
            return config
    return None


# FlyDSL HGEMM kernels that read a preshuffled B on gfx950, in order of
# preference; the first one whose own validator accepts (M, N, K) is used.
# The skinny (psk) kernels run M <= block_m and K % 256 == 0 without a bias and
# are the fastest there. The full-tile (pft) kernels run any M but need stages - 1 K tiles: the
# 4-stage one K >= 192, the 2-stage one K >= 64, so together they serve every
# K % 64 == 0. Only the fallback for a missing asm kernel uses these.
_FLYDSL_BPRESHUFFLE_FALLBACK = (
    "flydsl_hgemm_abf16_wbf16_bf16_t8x16x64x3_ks1_w1x1x4_bias0_ktail0_gm0_psk_gfx950",
    "flydsl_hgemm_abf16_wbf16_bf16_t16x16x64x3_ks1_w1x1x4_bias0_ktail0_gm0_psk_gfx950",
    "flydsl_hgemm_abf16_wbf16_bf16_t32x16x64x3_ks1_w1x1x4_bias0_ktail0_gm0_psk_gfx950",
    "flydsl_hgemm_abf16_wbf16_bf16_t128x128x64x4_ks1_w4x4x1_bias0_ktail0_gm0_pft_gfx950",
    "flydsl_hgemm_abf16_wbf16_bf16_t128x128x64x2_ks1_w4x4x1_bias0_ktail0_gm0_pft_gfx950",
)


def _flydsl_bpreshuffle_kernel_fits(
    kernels, params: dict, M: int, N: int, K: int, bias: bool
) -> bool:
    """Whether a parsed preshuffled-B FlyDSL kernel runs (M, N, K), asked of the
    same validator its launch asserts with."""
    if params["policy"] == kernels.SKINNY_POLICY:
        # A skinny kernel writes bf16 and `flydsl_gemm` adds the bias after that
        # rounding, unlike asm and the full-tile kernel, which add it to the fp32
        # accumulator: where the bias cancels most of the product the result
        # loses everything below the product's bf16 step (bf16(257) - 256 = 0,
        # not 1). FlyDSL's own tuner offers no skinny config with a bias either.
        if bias:
            return False
        from aiter.ops.flydsl.kernels.gemm_a16w16_skinny_gfx950 import (
            skinny_config_error,
        )

        return (
            1 <= M <= params["block_m"]
            and skinny_config_error(
                N,
                K,
                params["block_m"],
                params["block_n"],
                params["block_k"],
                params["stages"],
                params["k_waves"],
            )
            is None
        )
    from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import (
        GEMM_A16W16_DTYPE_BF16,
        make_gemm_a16w16_param_and_validate,
    )

    validation_config = {
        name: params[name]
        for name in (
            "block_m",
            "block_n",
            "block_k",
            "stages",
            "split_k",
            "m_waves",
            "n_waves",
            "k_waves",
            "group_m",
            "use_half_tile_interleaved",
        )
    }
    validation_config.update(
        in_dtype_id=GEMM_A16W16_DTYPE_BF16,
        out_dtype_id=GEMM_A16W16_DTYPE_BF16,
        a_is_transposed=False,
        b_is_transposed=True,
        has_bias=bool(bias),
        bpreshuffle=True,
    )
    return make_gemm_a16w16_param_and_validate(M, N, K, validation_config) is not None


def _flydsl_bpreshuffle_fallback_kernel(
    M: int, N: int, K: int, gfx: str, dtype: str, otype: str, bias: bool
) -> str | None:
    """A FlyDSL kernel for a bf16 GEMM with a preshuffled B, or None.

    Serves gfx950 bf16 -> bf16 with N % 64 == 0 and K % 64 == 0 (the kernels'
    block_k, no K tail): the first `_FLYDSL_BPRESHUFFLE_FALLBACK` entry whose
    validator accepts the shape. None when none does or FlyDSL is not importable.
    """
    if gfx != "gfx950" or N % 64 != 0 or K % 64 != 0:
        return None
    if eval(dtype) != dtypes.bf16 or eval(otype) != dtypes.bf16:
        return None
    try:
        kernels = _get_flydsl_gemm_kernels()
        for name in _FLYDSL_BPRESHUFFLE_FALLBACK:
            params = kernels.get_flydsl_hgemm_kernel_params(name)
            if params is not None and _flydsl_bpreshuffle_kernel_fits(
                kernels, params, M, N, K, bias
            ):
                return name
    except ImportError:
        return None
    return None


@functools.lru_cache(maxsize=4096)
def get_GEMM_A16W16_config(
    M: int,
    N: int,
    K: int,
    bias: bool,
    dtype: torch.dtype | str,
    otype: torch.dtype | str,
    scaleAB: bool = False,
    bpreshuffle: bool = False,
    gfx: str | None = None,
    cu_num: int | None = None,
    *,
    allow_flydsl_default: bool = True,
):
    # Tensor callers key the LRU with dtype objects; CSV strings are needed only
    # on a miss. Keep accepting the string keys used by tuning tools.
    dtype, otype = str(dtype), str(otype)
    cu_num = get_cu_num() if cu_num is None else cu_num
    if gfx is None:
        gfx = get_gfx_runtime()
    config = get_GEMM_A16W16_tuned_config(
        M, N, K, bias, dtype, otype, scaleAB, bpreshuffle, gfx, cu_num
    )
    if config is None:
        default_config = {}
        if bpreshuffle:
            default_config["bpreshuffle"] = True
            if gfx == "gfx942":
                default_config["libtype"] = "hipblaslt"
                default_config["solidx"] = -1
                default_config["kernelName"] = ""
            elif (
                eval(dtype) == dtypes.bf16
                and N % 64 == 0
                and K % 64 == 0
                and (eval(otype) == dtypes.bf16 or eval(otype) == dtypes.fp32)
            ):
                if gemm_a16w16_asm_has_kernel(gfx, N, True, bias) == 1:
                    default_config["libtype"] = "asm"
                    default_config["solidx"] = 0
                    default_config["splitK"] = None
                    default_config["kernelName"] = None
                else:
                    # The asm heuristic would select nothing and its launch would
                    # raise -- under CUDA-graph capture that takes the server down.
                    # A preshuffled B cannot go to torch, so fall back to FlyDSL.
                    fly_name = _flydsl_bpreshuffle_fallback_kernel(
                        M, N, K, gfx, dtype, otype, bias
                    )
                    assert fly_name is not None, (
                        f"no solution for {M=} {N=} {K=} {dtype=} {otype=} {bias=}, "
                        f"{bpreshuffle=}: the gemm_a16w16_asm module has no bf16gemm "
                        f"kernel for {gfx} (built without it in GPU_ARCHS?) and no "
                        "FlyDSL fallback serves this shape"
                    )
                    logger.warning(
                        f"gemm_a16w16_asm has no bf16gemm kernel for {gfx} at "
                        f"N={N} bpreshuffle=True bias={bias}; the module was likely "
                        f"built without {gfx} in GPU_ARCHS (GPU_ARCHS="
                        f"{os.environ.get('GPU_ARCHS', 'native')!r} now). Falling back "
                        f"to FlyDSL {fly_name} for M={M} K={K}."
                    )
                    default_config["libtype"] = "flydsl"
                    default_config["solidx"] = 0
                    default_config["kernelName"] = fly_name
            else:
                assert (
                    False
                ), f"no solution for {M=} {N=} {K=} {dtype=} {bias=}, {scaleAB=}, {bpreshuffle=}"
        # `otype == dtype` because the skinny kernels allocate their output at
        # the input dtype and write it there; picking one when the caller asked
        # for a wider output means the widening happens after the values have
        # already been rounded, which is not what asking for it meant. Those
        # shapes go to torch instead, which writes the accumulator.
        elif (
            gfx in ("gfx90a", "gfx942", "gfx950")
            and otype == dtype
            and is_skinny_default_shape(M, N, K, dtype, cu_num)
        ):
            # soltype, solution_idx = 3, 2
            default_config["libtype"] = "skinny"
            default_config["solidx"] = 2
            default_config["kernelName"] = ""
        if not default_config:
            # gfx1250 has no tuned ASM/skinny/hipblaslt bf16 kernels, so the
            # torch fallback lands on hipBLASLt, which is markedly slower than
            # the Triton (gluon) a16w16 kernel for these shapes. Prefer Triton
            # for unscaled bf16/fp16 GEMMs; explicit tuned CSV entries still win
            # since they are matched before this fallback is reached.
            if (
                gfx in ("gfx1250", "gfx1250-strict")
                and not scaleAB
                and eval(dtype) in (dtypes.bf16, dtypes.fp16)
            ):
                # An (N, K) with its own Triton config can beat FlyDSL, so FlyDSL only replaces
                # Triton's default config, and only on the 256-CU gfx1250 where its limits were measured.
                kernel_name = None
                if (
                    gfx == "gfx1250"
                    and cu_num == 256
                    and allow_flydsl_default
                    and not _gfx1250_gluon_a16w16_has_config(N, K)
                ):
                    kernel_name = _gfx1250_flydsl_default_kernel(
                        M, N, K, bias, eval(dtype), eval(otype)
                    )
                if kernel_name is not None and _gfx1250_flydsl_c_fits(
                    M, N, kernel_name
                ):
                    default_config["libtype"] = "flydsl"
                    default_config["solidx"] = 0
                    default_config["splitK"] = 1
                    default_config["kernelName"] = kernel_name
                else:
                    default_config["libtype"] = "triton"
                    default_config["solidx"] = 0
            else:
                default_config["libtype"] = "torch"
                default_config["solidx"] = 0
        logger.info(
            f"shape is M:{M}, N:{N}, K:{K} {dtype=} {otype=} {bias=}, {scaleAB=}, {bpreshuffle=}, not found tuned config in {AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE}, will use default config! using {default_config['libtype']} solution:{default_config['solidx']}"
        )
        return default_config

    return config


@functools.cache
def _record_gemm_shapes() -> bool:
    """AITER_TUNE_GEMM, read once: shape recording is on or off for the run."""
    return bool(int(os.environ.get("AITER_TUNE_GEMM", "0")))


def save_shapes(
    M,
    N,
    K,
    bias,
    dtype,
    otype,
    scaleAB,
    bpreshuffle,
):
    global tuned_df
    if _record_gemm_shapes():
        tuned_df = pd.concat(
            [
                tuned_df,
                pd.DataFrame(
                    {
                        "M": [M],
                        "N": [N],
                        "K": [K],
                        "bias": [bias is not None],
                        "dtype": [dtype],
                        "outdtype": [otype],
                        "scaleAB": [scaleAB],
                        "bpreshuffle": [bpreshuffle],
                    }
                ),
            ]
        ).drop_duplicates()
        tuned_df.to_csv(untune_path, index=False)


def gen_gemm_a16w16_fake_tensor(
    A: Tensor,
    B: Tensor,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
) -> Tensor:
    return torch.empty(
        *A.shape[:-1],
        B.shape[0],
        dtype=otype or A.dtype,
        device=A.device,
    )


@torch_compile_guard(mutates_args=[], gen_fake=gen_gemm_a16w16_fake_tensor)
def gemm_a16w16(
    A: Tensor,
    B: Tensor,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
) -> Tensor:
    return _gemm_a16w16(A, B, bias, otype, scale_a, scale_b, scale_c)


@torch_compile_guard(mutates_args=["out"], gen_fake=lambda *a, **k: None)
def gemm_a16w16_out(
    A: Tensor,
    B: Tensor,
    out: Tensor,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
) -> None:
    """`gemm_a16w16` written into ``out`` -- the [M, N] tensor of ``otype`` --
    for a caller whose consumer reads one fixed address."""
    result = _gemm_a16w16(A, B, bias, otype, scale_a, scale_b, scale_c, out)
    # The return value is dropped here, so a provider that answers in a tensor
    # of its own would leave `out` unwritten; the native path asserts the same.
    if result.data_ptr() != out.data_ptr():
        raise RuntimeError("gemm_a16w16_out: the result was not written into out=")


def _flydsl_kernel_bias(
    bias: Tensor | None, inp_dtype: torch.dtype, otype: torch.dtype | None
) -> Tensor | None:
    """The bias that ``flydsl_gemm`` hands to a kernel that fuses one: a bias of
    the input dtype at an output of the input dtype. Any other bias, None here,
    is added after the GEMM."""
    if (
        bias is not None
        and (otype is None or otype == inp_dtype)
        and bias.dtype == inp_dtype
    ):
        return bias
    return None


@functools.cache
def _is_small_m_kernel_name(name: str) -> bool:
    """Whether a tuned FlyDSL kernel name is a small-M row; parsed once per name."""
    kernels = _get_flydsl_gemm_kernels()
    params = kernels.get_flydsl_hgemm_kernel_params(name)
    return params is not None and params["policy"] in kernels.SMALL_M_POLICIES


def _small_m_row_rejects_layout(config, a, b, bias, out) -> bool:
    """Whether ``config`` is a small-M FlyDSL row whose kernels cannot read these operands."""
    if not _is_small_m_kernel_name(str(config.get("kernelName", ""))):
        return False
    from aiter.ops.flydsl.kernels.gemm_a16w16_small_m import small_m_layout_supported

    return not small_m_layout_supported(a, b, bias, out)


def _opus_reads_layout(operand: Tensor, k: int) -> bool:
    """Whether the OPUS launcher accepts this 2D operand: K-contiguous rows
    with an optional padded leading dimension. It raises on any other layout."""
    return operand.stride(-1) == 1 and operand.stride(0) >= k


# Routed here, beneath both guarded spellings and `tgemm.mm`, for the reason
# `rmsnorm` is: every one of them arrives here, so this is where the op begins.
@_route(op="gemm_a16w16", version=1)
@replayed_entry("gemm_a16w16", tokens=("A", "out"), flat=("A", "out"), **GEMM_REPLAY)
def _gemm_a16w16(
    A: Tensor,
    B: Tensor,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    """Dense GEMM ``A @ B.T + bias`` in ``otype``, by the tuned backend.

    Returns the ``[*A.shape[:-1], N]`` result. Without ``out`` it is a newly
    allocated tensor and nothing is written through the arguments. With
    ``out`` the result is written into ``out`` and ``out`` is returned, viewed
    to that shape: a provider serving this contract must write it there, since
    `gemm_a16w16_out` drops the return value and reads only the buffer.

    Args:
        A: ``[..., K]`` activations, bf16 or fp16 (fp8 with the scales below);
            the leading dims are the ``M`` rows.
        B: ``[N, K]`` weights. ``B.is_shuffled`` True says ``B`` holds the
            preshuffled layout the asm kernels read, not row-major bytes.
        bias: ``[N]``, added to every row, or None.
        otype: output dtype; None is ``A``'s dtype.
        scale_a, scale_b, scale_c: per-tensor scales of a scaled GEMM (``A``
            and ``B`` dequant, output); all None for a plain 16-bit GEMM.
        out: ``[M, N]`` buffer of ``otype``, or one shaped like the result;
            None allocates the result.

    An ``M == 0`` input (e.g. an idle data-parallel rank's dummy step) answers
    immediately with the empty ``[*A.shape[:-1], N]`` result, before the tuned
    backend is looked up; it never reaches a kernel. ``K == 0`` is unrelated
    to that path: it still reaches the normal tuned dispatch, so it is only as
    well-defined as the selected backend's handling of a zero contraction.
    """
    bpreshuffle = False
    if hasattr(B, "is_shuffled") and B.is_shuffled is True:
        bpreshuffle = True
    if A.dim() >= 3:
        try:
            inp_view = A.view(-1, A.size(-1))
            batched = True
        except RuntimeError:
            if not bpreshuffle:
                return _into(out, F.linear(A, B, bias))
            inp_view = A.reshape(-1, A.size(-1))
            batched = True
    else:
        inp_view = A
        batched = False
    m, k = inp_view.shape
    n = B.shape[0]
    use_bias = bias is not None
    otype = otype if otype is not None else inp_view.dtype
    if out is not None and out.dtype != otype:
        raise ValueError(f"gemm_a16w16: out is {out.dtype} but otype is {otype}")
    if m == 0:
        # No rows to compute -- e.g. the dummy step an idle data-parallel rank
        # runs to stay in its group's collectives. Answer before the tuned
        # lookup: backends reject a zero dimension (the gfx1250 FlyDSL TDM
        # validator raises on it), and an M=0 shape is not worth recording.
        shape = (*A.shape[:-1], n)
        if out is not None:
            return out.view(shape)
        return torch.empty(shape, dtype=otype, device=A.device)
    try:
        gfx, cu_num = _opus_arch._device_arch_and_cu(inp_view.device)
    except RuntimeError:
        # The arch lookup rejects non-GPU tensors; those keep the Torch fallback.
        if inp_view.is_cuda:
            raise
        config = {"libtype": "torch", "solidx": 0}
    else:
        if gfx not in _opus_arch.SUPPORTED_OPUS_ARCHES:
            gfx = get_gfx_runtime()
            cu_num = get_cu_num()
        config = get_GEMM_A16W16_config(
            M=m,
            N=n,
            K=k,
            bias=use_bias,
            dtype=inp_view.dtype,
            otype=otype,
            scaleAB=scale_a is not None or scale_b is not None,
            bpreshuffle=bpreshuffle,
            gfx=gfx,
            cu_num=cu_num,
            # The offset guard assumes dense C. An unfused bias sees a rounded BF16 dot product.
            allow_flydsl_default=(out is None or out.is_contiguous())
            and (bias is None or bias.dtype == inp_view.dtype),
        )
        if config["libtype"] == "opus" and not (
            _opus_reads_layout(inp_view, k)
            and _opus_reads_layout(B, k)
            and (out is None or out.is_contiguous())
        ):
            # Both backends read arbitrary strides, and an OPUS row implies no
            # scales and no bpreshuffle, which is all Triton requires.
            config = {
                "libtype": (
                    "triton" if gfx in ("gfx1250", "gfx1250-strict") else "torch"
                ),
                "solidx": 0,
            }
    # the [M, N] view of a batched out=, which is what the backend writes and the
    # small-M layout check must see
    out_2d = None if out is None else out.view(-1, n)
    if config["libtype"] == "flydsl" and _small_m_row_rejects_layout(
        config, inp_view, B, _flydsl_kernel_bias(bias, inp_view.dtype, otype), out_2d
    ):
        # A small-M row is chosen from shape and dtype alone, but its kernels
        # read only packed B / out and a row-major A: fall back, as for OPUS.
        config = {"libtype": "torch", "solidx": 0}
    libtype = config["libtype"]
    solution_idx = config["solidx"]
    solfunc = solMap[libtype]
    result = solfunc(
        inp_view,
        B,
        solution_idx,
        bias,
        otype,
        scale_a,
        scale_b,
        scale_c,
        bpreshuffle,
        config=config,
        out=out_2d,
    )
    # Every backend must answer in the caller's buffer: one that hands back a
    # tensor of its own leaves `out` unwritten, and nothing downstream notices.
    assert (
        out_2d is None or result.data_ptr() == out_2d.data_ptr()
    ), f"the {libtype} gemm did not write into out="
    if batched:
        result = result.view(*A.shape[:-1], B.shape[0])
    if otype is not None and result.dtype != otype:
        result = result.to(otype)
    save_shapes(
        m,
        n,
        k,
        bias,
        inp_view.dtype,
        otype,
        scale_a is not None or scale_b is not None,
        bpreshuffle,
    )
    return result


def _result_buffer(
    out: Tensor | None, m: int, n: int, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """The [m, n] buffer a backend writes: the caller's ``out``, else a new one."""
    return torch.empty(m, n, dtype=dtype, device=device) if out is None else out


def _into(out: Tensor | None, result: Tensor) -> Tensor:
    """``result``, or the caller's ``out`` holding it.

    For the paths that cannot write in place: a copy, so only off the tuned ones.
    A ``result`` that already is ``out`` is returned as is.
    """
    if out is None or result is out:
        return result
    return out.copy_(result)


def skinny_gemm(
    inp: Tensor,
    weights: Tensor,
    solidx: int,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    bpreshuffle=False,
    config: dict | None = None,
    out: Tensor | None = None,
):
    import aiter as ops

    assert not bpreshuffle, "bpreshuffle is not supported in skinny_gemm!"
    # The skinny kernels write the input dtype, so a caller's buffer of another
    # dtype takes the result by copy rather than as the kernels' output.
    direct = out if out is not None and out.dtype == inp.dtype else None
    result = _result_buffer(
        direct, inp.shape[0], weights.shape[0], inp.dtype, inp.device
    )
    if solidx == 0:
        ops.wvSpltK(weights, inp, result, inp.shape[0], get_cu_num())
    elif solidx == 1:
        ops.LLMM1(weights, inp, result, 4)
    if solidx == 2:
        ops.wv_splitk_small_fp16_bf16(weights, inp, result, inp.shape[0], get_cu_num())
    if bias is not None:
        result += bias
    if otype is not None and result.dtype != otype:
        result = result.to(otype)
    return _into(out, result)


def hipb_gemm(
    inp: Tensor,
    weights: Tensor,
    solidx: int,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    bpreshuffle=False,
    config: dict | None = None,
    out: Tensor | None = None,
):
    if otype is None:
        otype = inp.dtype
    global extensions_created
    if not extensions_created:
        hipb_create_extension()
        extensions_created = True
    return hipb_mm(
        inp,
        weights.t(),
        solidx,
        bias,
        otype,
        scale_a,
        scale_b,
        scale_c,
        bpreshuffle,
        out=out,
    )


def _torch_scaled_gemm(
    inp: Tensor,
    weights: Tensor,
    bias: Tensor | None,
    otype: torch.dtype | None,
    scale_a: Tensor | None,
    scale_b: Tensor | None,
) -> Tensor:
    """FP8 through `torch._scaled_mm`, or an FP32 emulation where it is refused."""
    if scale_a is None:
        scale_a = torch.ones(1, dtype=dtypes.fp32, device=inp.device)
    if scale_b is None:
        scale_b = torch.ones(1, dtype=dtypes.fp32, device=inp.device)
    try:
        return torch._scaled_mm(
            inp,
            weights.t(),
            out_dtype=otype,
            scale_a=scale_a,
            scale_b=scale_b,
            bias=bias,
        )
    except RuntimeError:
        result = (
            F.linear(inp.to(dtypes.fp32), weights.to(dtypes.fp32)) * scale_a * scale_b
        )
        return (result.to(otype) + bias) if bias is not None else result.to(otype)


def torch_gemm(
    inp: Tensor,
    weights: Tensor,
    solidx: int,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    bpreshuffle=False,
    config: dict | None = None,
    out: Tensor | None = None,
):
    assert not bpreshuffle, "bpreshuffle is not supported in torch_gemm!"
    if inp.dtype == dtypes.fp8:
        return _into(
            out, _torch_scaled_gemm(inp, weights, bias, otype, scale_a, scale_b)
        )
    if otype == dtypes.fp32 and inp.dtype in (dtypes.bf16, dtypes.fp16):
        # `F.linear` returns the *input* dtype, so widening its result
        # afterwards preserves nothing: the values are already on the BF16
        # grid and a caller that asked for FP32 silently gets BF16 precision.
        # `out_dtype` writes the accumulator instead, which is what the tuned
        # ASM (`bf16gemm_fp32bf16_*`) and OPUS kernels do -- an untuned shape
        # must not disagree with them about what `otype` means.
        if inp.is_cuda:
            result = torch.mm(inp, weights.t(), out_dtype=otype, out=out)
        else:
            # out_dtype is CUDA-only; CPU matmul needs FP32 operands to retain
            # the accumulator precision requested by the caller.
            result = torch.mm(inp.to(otype), weights.t().to(otype), out=out)
        return result if bias is None else result.add_(bias)
    if out is not None and out.dtype == inp.dtype:
        # F.linear's own form, bias added in the accumulator.
        if bias is None:
            return torch.mm(inp, weights.t(), out=out)
        return torch.addmm(bias, inp, weights.t(), out=out)
    result = F.linear(inp, weights, bias)
    if otype is not None and result.dtype != otype:
        result = result.to(otype)
    return _into(out, result)


def asm_gemm(
    inp: Tensor,
    weights: Tensor,
    solidx: int,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    bpreshuffle=False,
    config: dict | None = None,
    out: Tensor | None = None,
):
    kernelName = config.get("kernelName") if config else None
    splitK = config.get("splitK") if config else None
    result = _result_buffer(out, inp.shape[0], weights.shape[0], otype, inp.device)
    return gemm_a16w16_asm(inp, weights, result, bias, splitK, kernelName, bpreshuffle)


@functools.cache
def _flydsl_hgemm_kernel_params(kernel_name: str) -> dict | None:
    """Parsed once per tuned name; `flydsl_gemm` only reads the result."""
    return _get_flydsl_gemm_kernels().get_flydsl_hgemm_kernel_params(kernel_name)


def flydsl_gemm(
    inp: Tensor,
    weights: Tensor,
    solidx: int,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    bpreshuffle=False,
    config: dict | None = None,
    out: Tensor | None = None,
):
    assert (
        scale_a is None and scale_b is None and scale_c is None
    ), "FlyDSL hgemm does not support scaling yet."
    flydsl_gemm_kernels = _get_flydsl_gemm_kernels()
    flydsl_config = _flydsl_hgemm_kernel_params(config["kernelName"])
    skinny = flydsl_config["policy"] in (
        flydsl_gemm_kernels.SKINNY_POLICY,
        flydsl_gemm_kernels.RING_POLICY,
        flydsl_gemm_kernels.RING_SPLITK_POLICY,
    )  # no bias fusion, input-dtype output
    fused_bias = None if skinny else _flydsl_kernel_bias(bias, inp.dtype, otype)
    if skinny or flydsl_config["policy"] in (
        "bs",
        *flydsl_gemm_kernels.SMALL_M_POLICIES,
        *flydsl_gemm_kernels.TDM_POLICIES,
    ):
        policy = flydsl_config["policy"]
    else:
        policy = "ht" if flydsl_config["use_half_tile_interleaved"] else "ft"
    result = flydsl_gemm_kernels.flydsl_hgemm(
        inp,
        weights,
        out=out,
        bias=fused_bias,
        block_m=flydsl_config["block_m"],
        block_n=flydsl_config["block_n"],
        block_k=flydsl_config["block_k"],
        split_k=flydsl_config["split_k"],
        m_waves=flydsl_config["m_waves"],
        n_waves=flydsl_config["n_waves"],
        k_waves=flydsl_config["k_waves"],
        stages=flydsl_config["stages"],
        group_m=flydsl_config["group_m"],
        k_stagger=flydsl_config["k_stagger"],
        b_non_temporal=flydsl_config["b_non_temporal"],
        policy=policy,
        out_dtype=None if skinny else otype,
        bpreshuffle=bpreshuffle,
        split_k_workspace=flydsl_config["use_split_k_workspace"],
        **flydsl_gemm_kernels.small_m_hgemm_kwargs(flydsl_config),
    )

    if bias is not None and fused_bias is None:
        # Into the caller's buffer it can only be added in place, at its dtype.
        result = result.to(bias.dtype) + bias if out is None else result.add_(bias)
    if otype is not None and result.dtype != otype:
        result = result.to(otype)
    return result


def opus_gemm(
    inp: Tensor,
    weights: Tensor,
    solidx: int,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    bpreshuffle: bool | None = False,
    config: dict | None = None,
    out: Tensor | None = None,
):
    """Run one tuned OPUS A16W16 row through the exact-kid interface."""
    if _opus_launch is None:
        logger.warning(
            "opus tuned config found but opus is not available; falling back to torch"
        )
        return torch_gemm(
            inp,
            weights,
            solidx,
            bias,
            otype,
            scale_a,
            scale_b,
            scale_c,
            bpreshuffle,
            config,
        )
    assert (
        scale_a is None and scale_b is None and scale_c is None
    ), "opus_gemm does not support scaling"
    assert not bpreshuffle, "opus_gemm does not support bpreshuffle"
    splitK = int(config.get("splitK", 0)) if config is not None else 0
    m, _k = inp.shape
    n = weights.shape[0]
    Y = _result_buffer(out, m, n, otype or inp.dtype, inp.device)
    plan = config.get("_opus_plan") if config is not None else None
    if (
        _opus_launch is _DEFAULT_OPUS_LAUNCH
        and _opus_launch_resolved is not None
        and plan is not None
        and weights.shape == (n, _k)
        and weights.dtype == inp.dtype
        and (out is None or (Y.shape == (m, n) and Y.is_contiguous()))
        and (bias is None or (bias.shape == (n,) and bias.is_contiguous()))
    ):
        _opus_launch_resolved(inp, weights, Y, bias, plan)
        return Y
    _opus_launch(
        inp,
        weights,
        Y,
        kid=int(solidx),
        bias=bias,
        split_k=splitK,
        family="a16w16",
    )
    # The OPUS launcher already applies bias, including split-K reduction.
    return Y


def triton_gemm(
    inp: Tensor,
    weights: Tensor,
    solidx: int,
    bias: Tensor | None = None,
    otype: torch.dtype | None = None,
    scale_a: Tensor | None = None,
    scale_b: Tensor | None = None,
    scale_c: Tensor | None = None,
    bpreshuffle: bool | None = False,
    config: dict | None = None,
    out: Tensor | None = None,
):
    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16

    assert (
        scale_a is None and scale_b is None and scale_c is None
    ), "Triton gemm_a16w16 does not support scaling yet"
    assert not bpreshuffle, "Triton gemm_a16w16 does not support bpreshuffle yet."
    return gemm_a16w16(inp, weights, bias=bias, dtype=otype, y=out)


solMap = {
    "torch": torch_gemm,
    "hipblaslt": hipb_gemm,
    "skinny": skinny_gemm,
    "asm": asm_gemm,
    "triton": triton_gemm,
    "flydsl": flydsl_gemm,
    "opus": opus_gemm,
}


class TunedGemm:
    """bf16/fp16 with per tensor fp8 quant"""

    def __init__(self):
        # self.extensions_created = False
        self.save_gemm = int(os.environ.get("AITER_TUNE_GEMM", "0"))
        self.untune_path = f"{this_dir}/configs/bf16_untuned_gemm.csv"
        self._tune_path = None
        if self.save_gemm == 1:
            self.tuned_df = pd.DataFrame(
                columns=[
                    "M",
                    "N",
                    "K",
                    "bias",
                    "dtype",
                    "outdtype",
                    "scaleAB",
                    "bpreshuffle",
                ]
            )
        else:
            self.tuned_df = None

    def mm(
        self,
        inp: Tensor,
        weights: Tensor,
        bias: Tensor | None = None,
        otype: torch.dtype | None = None,
        scale_a: Tensor | None = None,
        scale_b: Tensor | None = None,
        scale_c: Tensor | None = None,
        out: Tensor | None = None,
    ):
        """``out``: write the result there (`gemm_a16w16_out`) and return it."""
        if out is None:
            return gemm_a16w16(
                inp,
                weights,
                bias=bias,
                otype=otype,
                scale_a=scale_a,
                scale_b=scale_b,
                scale_c=scale_c,
            )
        gemm_a16w16_out(
            inp,
            weights,
            out,
            bias=bias,
            otype=otype,
            scale_a=scale_a,
            scale_b=scale_b,
            scale_c=scale_c,
        )
        return out

    @property
    def tune_path(self) -> str:
        if self._tune_path is not None:
            return self._tune_path
        return AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE

    @tune_path.setter
    def tune_path(self, value: str | None) -> None:
        self._tune_path = value


tgemm = TunedGemm()


def _clear_model_key_caches():
    get_GEMM_A16W16_config_.cache_clear()
    get_GEMM_A16W16_config.cache_clear()
    gemm = globals().get("tgemm")
    if gemm is not None:
        gemm._tune_path = None


AITER_CONFIGS.register_cache_clearer("aiter.tuned_gemm", _clear_model_key_caches)
