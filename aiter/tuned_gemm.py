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
from aiter.jit.core import AITER_CONFIGS, AITER_LOG_TUNED_CONFIG
from aiter.jit.utils.build_targets import base_gfx_arch
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.jit.utils.torch_guard import torch_compile_guard
from aiter.ops.gemm_op_common import get_padded_m
from aiter.plugin import route as _route

_PREFER_FLYDSL_BF16 = os.getenv("AITER_PREFER_FLYDSL_BF16", "0") == "1"

try:
    from aiter.ops.opus import opus_gemm as _opus_launch
except Exception:  # noqa: BLE001  blanket catch is intentional here
    _opus_launch = None


@functools.lru_cache(maxsize=1)
def _get_flydsl_gemm_kernels():
    from aiter.ops.flydsl import gemm_kernels

    return gemm_kernels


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
                flydsl_config = (
                    _get_flydsl_gemm_kernels().get_flydsl_hgemm_kernel_params(
                        config["kernelName"]
                    )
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
                elif not _get_flydsl_gemm_kernels().flydsl_hgemm_policy_runs_on(
                    flydsl_config["policy"], runtime_gfx
                ):
                    # e.g. a gfx1250-strict runtime borrowing a gfx1250 TDM row.
                    logger.warning(
                        f"FlyDSL kernel '{config['kernelName']}' from tuned config does not "
                        f"run on {runtime_gfx}; falling back to next candidate."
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
            if AITER_LOG_TUNED_CONFIG:
                kernelName = (
                    config["kernelName"] if config["libtype"] != "hipblaslt" else ""
                )
                logger.info(
                    f"shape is M:{M}, N:{N}, K:{K} {dtype=} {otype=} {bias=}, {scaleAB=}, {bpreshuffle=} found padded_M: {padded_M}, N:{N}, K:{K} is tuned on cu_num = {cu_num} in {AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE}, libtype is {config['libtype']}, kernel name is {kernelName}"
                )
            return config
    return None


@functools.lru_cache(maxsize=4096)
def get_GEMM_A16W16_config(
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
                default_config["libtype"] = "asm"
                default_config["solidx"] = 0
                default_config["splitK"] = None
                default_config["kernelName"] = None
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
    save_gemm = int(os.environ.get("AITER_TUNE_GEMM", "0"))
    global tuned_df
    if save_gemm:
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


def _flydsl_bf16_options(rows: int, columns: int, depth: int) -> dict:
    """Select gfx1250 projection tiles by output area and aspect ratio."""
    if depth < 512 or depth % 128:
        return {}
    area = rows * columns
    if depth >= 5120 and depth % 1024 == 0 and area <= 65536 and columns <= 1024:
        return dict(
            tile_m=16, tile_n=16, tile_k=128, m_warp=1, n_warp=1,
            num_buffers=6, split_k=8,
        )
    if columns <= 32:
        return dict(
            tile_m=64, tile_n=32, tile_k=128, m_warp=2, n_warp=1, num_buffers=4,
        )
    if rows <= 16 or (depth <= 1024 and rows <= 128):
        return dict(
            tile_m=16, tile_n=64, tile_k=128, m_warp=1, n_warp=2, num_buffers=4,
        )
    if area <= 262144 and depth >= 2048 and depth % 512 == 0:
        return dict(
            tile_m=32, tile_n=32, tile_k=128, m_warp=1, n_warp=1,
            split_k=4, num_buffers=4,
        )
    if area <= 1048576:
        if depth >= 2048 and columns >= 128:
            return dict(
                tile_m=64, tile_n=64, tile_k=128, m_warp=2, n_warp=2,
                num_buffers=6, sched_strategy="max-ilp",
            )
        return dict(
            tile_m=32, tile_n=64, tile_k=128, m_warp=1, n_warp=2, num_buffers=4,
        )
    if area <= 4194304 or rows <= 128:
        if rows >= 512 and depth >= 2048:
            wide_k = rows % 64 == 0 and columns >= 512 and columns % 128 == 0
            return dict(
                tile_m=64, tile_n=128, tile_k=128 if wide_k else 64,
                m_warp=2, n_warp=2, num_buffers=4 if wide_k else 6,
                variant="compute_bound",
            )
        return dict(
            tile_m=64, tile_n=128, tile_k=64, m_warp=2, n_warp=2, num_buffers=4,
        )
    if (
        area >= 16777216 and depth >= 2048 and columns >= 512
        and rows % 256 == 0 and columns % 256 == 0
    ):
        return dict(
            tile_m=256, tile_n=256, tile_k=64, m_warp=2, n_warp=4,
            num_buffers=3, variant="compute_bound",
        )
    return dict(
        tile_m=128, tile_n=128, tile_k=64, m_warp=2, n_warp=2,
        num_buffers=4, variant="compute_bound",
    )


def _opus_reads_layout(operand: Tensor, k: int) -> bool:
    """Whether the OPUS launcher accepts this 2D operand: K-contiguous rows
    with an optional padded leading dimension. It raises on any other layout."""
    return operand.stride(-1) == 1 and operand.stride(0) >= k


# Routed here, beneath both guarded spellings and `tgemm.mm`, for the reason
# `rmsnorm` is: every one of them arrives here, so this is where the op begins.
@_route(op="gemm_a16w16", version=1)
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
    from aiter.ops.opus._arch import SUPPORTED_OPUS_ARCHES, _device_arch_and_cu

    try:
        gfx, cu_num = _device_arch_and_cu(inp_view.device)
    except RuntimeError:
        # The arch lookup rejects non-GPU tensors; those keep the Torch fallback.
        if inp_view.is_cuda:
            raise
        config = {"libtype": "torch", "solidx": 0}
    else:
        if gfx not in SUPPORTED_OPUS_ARCHES:
            gfx = get_gfx_runtime()
            cu_num = get_cu_num()
        if (
            gfx == "gfx1250" and cu_num == 256
            and (m, n, k) == (64, 32320, 5120)
            and not batched and tuple(B.shape) == (32320, 5120)
            and not bpreshuffle and not use_bias
            and scale_a is None and scale_b is None and scale_c is None
            and inp_view.dtype == B.dtype == otype == torch.bfloat16
            and inp_view.is_contiguous() and B.is_contiguous()
            and (out is None or out.is_contiguous())
        ):
            from aiter.ops.flydsl.gemm_a16w16_native_m64_gfx1250 import gemm_a16w16

            result = gemm_a16w16(
                inp_view, B, y=None if out is None else out.view(m, n),
            )
            return result.view(*A.shape[:-1], n)
        if (
            gfx == "gfx1250" and cu_num == 256
            and m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 320, 384, 448, 512, 1024)
            and (n, k) == (128, 512)
            and not batched and tuple(B.shape) == (128, 512)
            and not bpreshuffle and not use_bias
            and scale_a is None and scale_b is None and scale_c is None
            and inp_view.dtype == B.dtype == otype == torch.bfloat16
            and inp_view.is_contiguous() and B.is_contiguous()
            and (out is None or out.is_contiguous())
        ):
            from aiter.ops.flydsl.gemm_a16w16_main_gluon_gfx1250 import gemm_a16w16

            result = gemm_a16w16(
                inp_view, B, y=None if out is None else out.view(m, n),
            )
            return result.view(*A.shape[:-1], n)
        if (
            gfx == "gfx1250" and cu_num == 256
            and m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 896, 1024, 1280, 1408, 1536, 1920, 2048, 2176, 2304, 2688, 2944, 3072, 3328, 3456, 3584, 3712, 3840, 3968, 4224, 4352, 4480, 4608, 4736, 5120, 5248, 6016, 6400, 6656, 7040, 7168, 7296, 7424, 7680, 7936, 8064, 8192, 8448, 8704, 8960, 9088, 9216, 9344, 9600, 9984, 10112, 10240, 10368, 10624, 10752, 10880, 11008, 11136, 11264, 11392, 11520, 11776, 11904, 12288, 12416, 12544, 12672, 12800, 13056, 13440, 13568, 13696, 13952, 14080, 14464, 14592, 14848, 14976, 15232, 15360, 15488, 15616, 15744, 15872, 16000, 16128, 16256, 16384)
            and (n, k) == (1024, 5120)
            and not batched and tuple(B.shape) == (1024, 5120)
            and not bpreshuffle and not use_bias
            and scale_a is None and scale_b is None and scale_c is None
            and inp_view.dtype == B.dtype == otype == torch.bfloat16
            and inp_view.is_contiguous() and B.is_contiguous()
            and (out is None or out.is_contiguous())
        ):
            from aiter.ops.flydsl.gemm_a16w16_main_gluon_band_gfx1250 import gemm_a16w16

            result = gemm_a16w16(
                inp_view, B, y=None if out is None else out.view(m, n),
            )
            return result.view(*A.shape[:-1], n)
        if (
            gfx == "gfx1250" and cu_num == 256
            and m in (1, 2, 4, 8, 16, 32, 64, 4224, 4352, 4480, 4608, 4736, 5248, 6016, 6400, 6656, 7040, 7168, 7296, 7424, 7680, 7936, 8064, 8192)
            and n in (32, 512) and k == 5120
            and not batched and tuple(B.shape) == (n, k)
            and not bpreshuffle and not use_bias
            and scale_a is None and scale_b is None and scale_c is None
            and inp_view.dtype == B.dtype == otype == torch.bfloat16
            and inp_view.is_contiguous() and B.is_contiguous()
            and (out is None or out.is_contiguous())
        ):
            from aiter.ops.flydsl.gemm_a16w16_main_gluon_narrow_gfx1250 import gemm_a16w16

            result = gemm_a16w16(
                inp_view, B, y=None if out is None else out.view(m, n),
            )
            return result.view(*A.shape[:-1], n)
        if (
            _PREFER_FLYDSL_BF16
            and gfx == "gfx1250"
            and not bpreshuffle
            and not use_bias
            and scale_a is None
            and scale_b is None
            and scale_c is None
            and inp_view.dtype == B.dtype == torch.bfloat16
            and otype in (torch.bfloat16, torch.float32)
            and n > 0
            and n % 16 == 0
            and k > 0
            and k % 32 == 0
            and inp_view.is_contiguous()
            and B.is_contiguous()
            and (out is None or out.is_contiguous())
        ):
            from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16

            options = _flydsl_bf16_options(m, n, k)
            result = gemm_a16w16(
                inp_view, B, dtype=otype, y=None if out is None else out.view(m, n),
                **options,
            )
            return result.view(*A.shape[:-1], n)
        config = get_GEMM_A16W16_config(
            M=m,
            N=n,
            K=k,
            bias=use_bias,
            dtype=str(inp_view.dtype),
            otype=str(otype),
            scaleAB=scale_a is not None or scale_b is not None,
            bpreshuffle=bpreshuffle,
            gfx=gfx,
            cu_num=cu_num,
        )
        if config["libtype"] == "opus" and not (
            _opus_reads_layout(inp_view, k) and _opus_reads_layout(B, k)
        ):
            # Both backends read arbitrary strides, and an OPUS row implies no
            # scales and no bpreshuffle, which is all Triton requires.
            config = {
                "libtype": (
                    "triton" if gfx in ("gfx1250", "gfx1250-strict") else "torch"
                ),
                "solidx": 0,
            }
    libtype = config["libtype"]
    solution_idx = config["solidx"]
    solfunc = solMap[libtype]
    out_2d = None if out is None else out.view(-1, n)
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
    if inp.shape[0] == 0:
        # A zero-row launch has an empty grid, which hipModuleLaunchKernel rejects.
        if out is not None:
            return out
        dtype = otype or (bias.dtype if bias is not None else inp.dtype)
        return torch.empty((0, weights.shape[0]), dtype=dtype, device=inp.device)
    flydsl_gemm_kernels = _get_flydsl_gemm_kernels()
    flydsl_config = _flydsl_hgemm_kernel_params(config["kernelName"])
    skinny = flydsl_config["policy"] in (
        flydsl_gemm_kernels.SKINNY_POLICY,
        flydsl_gemm_kernels.RING_POLICY,
        flydsl_gemm_kernels.RING_SPLITK_POLICY,
    )  # no bias fusion, input-dtype output
    fused_bias = None
    if (
        not skinny
        and bias is not None
        and (otype is None or otype == inp.dtype)
        and bias.dtype == inp.dtype
    ):
        fused_bias = bias
    if skinny or flydsl_config["policy"] in ("bs", *flydsl_gemm_kernels.TDM_POLICIES):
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
        self.tune_path = AITER_CONFIGS.AITER_CONFIG_GEMM_BF16_FILE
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


tgemm = TunedGemm()
