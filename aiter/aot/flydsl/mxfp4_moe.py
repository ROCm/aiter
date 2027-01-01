# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compile for the FlyDSL MXMOE a4w4/a8w4 port (GEMM1 / GEMM2) and the
layout-v2 GEMM2 kernels.

Parses flydsl_mxmoe_* and flydsl_moe2_layout_* rows from the existing model
configs plus the active FMoE CSV, and warms the FlyDSL disk cache via the same
runtime entry points, keyed identically so inference hits the cache.

Not part of the AOT build, which replays these rows through ``fused_moe``
itself (``moe.py``). The MXFP4 tuner's ``--fast-scan`` precompiles its
candidates with ``jobs_from_rows`` and ``compile_job_batch``.

Standalone:
    python -m aiter.aot.flydsl.mxfp4_moe [--csv /path/to/foo_fp4_tuned_fmoe.csv]
"""

import argparse
import csv
import glob
import io
import itertools
import os
import sys
import time
from contextlib import nullcontext

from aiter.aot.flydsl.common import (
    aot_target_archs,
    collect_aot_jobs,
    compile_only_env,
    override_env,
    resolve_target_arch,
)
from aiter.jit.core import AITER_CONFIGS, AITER_ROOT_DIR
from aiter.jit.utils.build_targets import target_num_xcds
from aiter.ops.flydsl.kernels.mxfp4_gemm2 import DEFAULT_NUM_CU

AOT_ARCH = "gfx950"
_MODEL_CONFIG_DIR = f"{AITER_ROOT_DIR}/aiter/configs/model_configs"
DEFAULT_CSVS = sorted(
    set(
        glob.glob(f"{_MODEL_CONFIG_DIR}/*_fp4_tuned_fmoe.csv")
        + glob.glob(f"{_MODEL_CONFIG_DIR}/*_fp8fp4_tuned_fmoe.csv")
        + glob.glob(f"{_MODEL_CONFIG_DIR}/*_a4w4_tuned_fmoe.csv")
        + glob.glob(f"{_MODEL_CONFIG_DIR}/*_a8w4_tuned_fmoe.csv")
    )
)
_ACTIVE_FMOE_CSV = AITER_CONFIGS.AITER_CONFIG_FMOE_FILE
if os.path.exists(_ACTIVE_FMOE_CSV) and _ACTIVE_FMOE_CSV not in DEFAULT_CSVS:
    DEFAULT_CSVS.append(_ACTIVE_FMOE_CSV)


def _job_key(job: dict) -> tuple:
    """Dedup key == the runtime FlyDSL cache key."""
    if job.get("v2_stage2"):
        return (
            2,
            "layout",
            job["BM"],
            job["BN"],
            job["BK"],
            job["use_nt"],
            job["epilog"],
            job["D_INTER"],
            job["N_OUT"],
            job["a_dtype"],
            job["b_dtype"],
            job["topk"] if job["epilog"] == "reduce" else 1,
            job["SBM"],
            job["persist"],
            job["cu_num"] if job["persist"] else 0,
            job["out_dtype"],
            job.get("enable_bias", False),
            job.get("g2_spart"),
            job.get("g2_bf16_lds"),
            bool(job.get("use_valid_token_count", False) and job["epilog"] == "atomic"),
            bool(job.get("g2_scatter_lds_pairs", False)),
        )
    if job["stage"] == 1:
        return (
            1,
            job["BM"],
            job["BN"],
            job["BK"],
            job["use_nt"],
            job["inline_quant"],
            job["prefetch_hidden"],
            job["D_HIDDEN"],
            job["D_INTER"],
            job["NE"],
            job["topk"],
            job["xcd_swizzle"],
            job["a_dtype"],
            job["out_dtype"],
            job["act"],
            job["situ_beta"],
            job["situ_linear_beta"],
            job["swiglu_limit"],
            job["enable_bias"],
            job["interleave"],
            job["native_scale_layout"],
            job["num_waves"],
            job["k_wave"],
            target_num_xcds(AOT_ARCH, job["cu_num"]),
            job.get("unsorted", False),
            job["bf16_act_quant"],
        )
    return (
        2,
        job["BM"],
        job["use_nt"],
        job["NE"],
        job["N_OUT"],
        job["epilog"],
        job["D_INTER"],
        job["D_INTER_REAL"],
        job["xcd_swizzle"],
        target_num_xcds(AOT_ARCH, job["cu_num"]),
        job["cu_num"] or DEFAULT_NUM_CU,
    )


def parse_csv(
    csv_path: "str | io.TextIOBase", swiglu_limit: float | None = None
) -> "list[dict[str, object]]":
    """Parse a tuned CSV path or text stream into deduplicated AOT jobs.

    ``swiglu_limit`` defaults to AITER_MXFP4_TUNE_SWIGLU_LIMIT, else the
    activation default.
    """
    from aiter.ops.flydsl.moe_common import (
        DEFAULT_SITUV2_BETA,
        DEFAULT_SITUV2_LINEAR_BETA,
        _flydsl_stage2_fp8_enabled,
        _mxfp4_intermediate_enabled,
        resolve_swiglu_limit,
    )
    from aiter.ops.flydsl.mxfp4_gemm2_kernels import _epilog_of
    from aiter.ops.flydsl.mxfp4_kname import (
        _is_mxfp4_kname,
        _parse_mxfp4_g1_kname,
        _parse_mxfp4_g2_kname,
        native_scale_layout_for,
        parse_flydsl_v2_gemm2_kernel,
    )

    swiglu_limit, limit_source = resolve_swiglu_limit(swiglu_limit)
    mxfp4_intermediate = _mxfp4_intermediate_enabled()
    stage2_fp8_route_out = _flydsl_stage2_fp8_enabled()

    jobs = []
    seen = set()

    def _add(job):
        key = _job_key(job)
        if key in seen:
            return
        seen.add(key)
        jobs.append(job)

    # ``csv_path`` is either a filesystem path or an already-open stream (the
    # in-memory tuner candidate path), so the context manager is chosen inline.
    with (
        nullcontext(csv_path)
        if hasattr(csv_path, "read")
        else open(csv_path, newline="")
    ) as f:
        for row in csv.DictReader(f):
            token = int(row["token"])
            topk = int(row["topk"])
            # Shape comes from CSV columns; layout-v2 uses the exact K.
            model_dim = int(row["model_dim"])
            expert = int(row["expert"])
            inter_dim = int(row["inter_dim"])
            d_inter = ((inter_dim + 255) // 256) * 256
            d_inter_real = inter_dim if inter_dim != d_inter else None

            kn1 = (row.get("kernelName1") or "").strip()
            kn2 = (row.get("kernelName2") or "").strip()
            v2_g2 = parse_flydsl_v2_gemm2_kernel(kn2)
            if v2_g2 is not None:
                v2_d_inter = inter_dim
            else:
                v2_d_inter = d_inter
            bias_supported = (
                row.get("q_type", "").strip().split(".")[-1] == "per_1x32"
                and row.get("dtype", "") in ("torch.bfloat16", "torch.float16")
                and "float4_e2m1fn_x2" in row.get("q_dtype_w", "")
            )
            # Tuner precompiles measure without bias and skip both stages' bias
            # variants; shipped CSV rows build every runtime bias choice.
            include_bias_variants = row.get("_include_bias_variants", "1") != "0"
            enable_bias_options = (
                [False, True] if bias_supported and include_bias_variants else [False]
            )

            if _is_mxfp4_kname(kn1):
                p1 = _parse_mxfp4_g1_kname(kn1)
                situ_params = [(1.0, 1.0)]
                if p1["act"] == "situv2":
                    if swiglu_limit is not None:
                        raise ValueError(
                            f"swiglu_limit is not supported for situv2: "
                            f"{getattr(f, 'name', '<in-memory rows>')} row {kn1} with "
                            f"{limit_source}={swiglu_limit:g}"
                        )
                    situ_params.append(
                        (DEFAULT_SITUV2_BETA, DEFAULT_SITUV2_LINEAR_BETA)
                    )
                for situ_beta, situ_linear_beta in situ_params:
                    # gate_mode selects the layout at runtime; CSV kernel names
                    # represent both layouts, with separate compiled cache keys.
                    # Like ordinary MOE1, one CSV name covers both runtime
                    # bias choices. Shared-expert calls have no bias variant.
                    g1_bias_options = (
                        [False]
                        if int(row.get("shared_expert_id", "-1") or "-1") >= 0
                        else enable_bias_options
                    )
                    for interleave, enable_bias in itertools.product(
                        (False, True), g1_bias_options
                    ):
                        _add(
                            {
                                "stage": 1,
                                "kernel_name": kn1,
                                "cu_num": int(row.get("cu_num", "0") or "0"),
                                "BM": p1["BM"],
                                "BN": p1["BN"],
                                "BK": p1["BK"],
                                "use_nt": p1["use_nt"],
                                "n_tokens": token,
                                "inline_quant": p1["inline_quant"],
                                "prefetch_hidden": p1.get("prefetch_hidden", False),
                                "D_HIDDEN": model_dim,
                                # Config lookup and runtime GEMM1 both use the
                                # unpadded logical width represented by this row.
                                "D_INTER": inter_dim,
                                "NE": expert,
                                "topk": topk,
                                "xcd_swizzle": p1["xcd_swizzle"],
                                "a_dtype": p1["a_dtype"],
                                "out_dtype": p1["out_dtype"],
                                "act": p1.get("gemm1_epilogue", p1["act"]),
                                "situ_beta": situ_beta,
                                "situ_linear_beta": situ_linear_beta,
                                # The limit is a compile-time closure scalar in
                                # MXMOE. +inf preserves historical unclamped
                                # SiLU; SwiGLU retains its default limit of 7.
                                "swiglu_limit": (
                                    swiglu_limit
                                    if swiglu_limit is not None
                                    else (
                                        7.0 if p1["act"] == "swiglu" else float("inf")
                                    )
                                ),
                                "enable_bias": enable_bias,
                                "interleave": interleave,
                                "native_scale_layout": native_scale_layout_for(
                                    p1["BM"], p1["out_dtype"], kn2
                                ),
                                "num_waves": p1.get("num_waves", 4),
                                "k_wave": p1.get("k_wave", 1),
                                "bf16_act_quant": p1["bf16_act_quant"],
                                "unsorted": p1["unsorted"],
                            }
                        )

            if v2_g2 is not None:
                bm = v2_g2["tile_m"]
                out_dtype = (
                    "fp8"
                    if v2_g2["epilog"] == "reduce"
                    and (stage2_fp8_route_out or v2_g2["out_dtype"] == "fp8")
                    else "bf16"
                )
                count_options = (
                    (False, True) if v2_g2["epilog"] == "atomic" else (False,)
                )
                for enable_bias in enable_bias_options:
                    effective_out_dtype = out_dtype
                    # AITER_MXFP4_INTERMEDIATE matches _flydsl_v2_stage2_wrapper:
                    # scatter quantizes BM128/BN128/BN256 without bias, and reduce
                    # writes MXFP4 route rows when the hidden size is 32-aligned.
                    # Stage2 FP8 keeps the reduce kernel; an unaligned hidden size
                    # and doweight_stage1 stay on BF16, which is what runtime launches.
                    route_weight_after_gemm = str(
                        row.get("doweight_stage1", "0")
                    ).strip() in ("", "0")
                    if (
                        v2_g2["epilog"] == "scatter"
                        and bm == 128
                        and v2_g2["tile_n"] in (128, 256)
                        and not enable_bias
                        and mxfp4_intermediate
                    ) or (
                        v2_g2["epilog"] == "reduce"
                        and out_dtype != "fp8"
                        and mxfp4_intermediate
                        and route_weight_after_gemm
                        and model_dim % 32 == 0
                    ):
                        effective_out_dtype = "fp4"
                    for use_valid_token_count in count_options:
                        _add(
                            {
                                "stage": 2,
                                "v2_stage2": True,
                                "kernel_name": kn2,
                                "BM": bm,
                                "BN": v2_g2["tile_n"],
                                "BK": v2_g2["tile_k"],
                                "use_nt": v2_g2["use_nt"],
                                "NE": expert,
                                "N_OUT": model_dim,
                                "epilog": v2_g2["epilog"],
                                "D_INTER": v2_d_inter,
                                "topk": topk,
                                "SBM": v2_g2["sort_block_m"] or bm,
                                "persist": v2_g2["persist"]
                                or v2_g2["epilog"] == "scatter",
                                "cu_num": int(row.get("cu_num", "0") or "0"),
                                "a_dtype": v2_g2["a_dtype"],
                                "b_dtype": v2_g2["b_dtype"],
                                "out_dtype": effective_out_dtype,
                                "enable_bias": enable_bias,
                                "use_valid_token_count": use_valid_token_count,
                                "g2_spart": v2_g2["spart"],
                                "g2_bf16_lds": v2_g2["bf16_lds"],
                                # Runtime uses the stock epilogue for bias or fp4 out.
                                "g2_scatter_lds_pairs": v2_g2["scatter_lds_pairs"]
                                and effective_out_dtype == "bf16"
                                and not enable_bias,
                            }
                        )
            elif _is_mxfp4_kname(kn2):
                p2 = _parse_mxfp4_g2_kname(kn2)
                # An _f4out row falls back to the plain kernel whenever the
                # mxfp4-out path is gated off -- by AITER_MXFP4_INTERMEDIATE
                # here, or by the shape check in fused_moe at runtime. Emit that
                # fallback too, else RUN_ONLY has no cache entry for the kernel
                # that actually launches.
                mxfp4outs = [False]
                if p2["mxfp4out"] and mxfp4_intermediate:
                    mxfp4outs.append(True)
                for mxfp4out in mxfp4outs:
                    _add(
                        {
                            "stage": 2,
                            "kernel_name": (
                                kn2 if mxfp4out else kn2.replace("_f4out", "")
                            ),
                            "BM": p2["BM"],
                            "use_nt": p2["use_nt"],
                            "NE": expert,
                            "N_OUT": model_dim,
                            "epilog": _epilog_of(
                                p2["atomic"], mxfp4out, p2["cshuffle"]
                            ),
                            "D_INTER": d_inter,
                            "D_INTER_REAL": d_inter_real,
                            "topk": topk,  # unused by the kernel; for the entry signature
                            "xcd_swizzle": p2["xcd_swizzle"],
                            "cu_num": int(row.get("cu_num", "0") or "0"),
                        }
                    )

    return jobs


def jobs_from_rows(rows, *, include_bias_variants=True):
    """Build deduplicated AOT jobs from in-memory tuner candidate rows."""
    rows = [
        dict(row, _include_bias_variants="1" if include_bias_variants else "0")
        for row in rows
    ]
    if not rows:
        return []
    stream = io.StringIO()
    fieldnames = sorted({key for row in rows for key in row})
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return parse_csv(stream)


def _dummy(nbytes=256):
    import torch

    # CPU tensor: AOT precompile is GPU-free; only data_ptr()/.device are read
    # and nothing is dispatched under COMPILE_ONLY.
    return torch.zeros(nbytes, dtype=torch.uint8, device="cpu")


def _compile_stage1(job):
    from flydsl.expr import Stream

    from aiter.ops.flydsl.mxfp4_gemm1_kernels import flydsl_mxfp4_gemm1

    d = _dummy()
    flydsl_mxfp4_gemm1(
        a_quant=d,
        a_scale_sorted_shuffled=d,
        w1_u8=d,
        w1_scale_u8=d,
        sorted_expert_ids=d,
        cumsum_tensor=d,
        m_indices=d,
        inter_sorted_quant=d,
        inter_sorted_shuffled_scale=d,
        hidden_states=d,
        hidden_row_stride_bytes=job["D_HIDDEN"] * 2,
        n_tokens=job["n_tokens"],
        BM=job["BM"],
        BN=job["BN"],
        BK=job["BK"],
        use_nt=job["use_nt"],
        inline_quant=job["inline_quant"],
        prefetch_hidden=job["prefetch_hidden"],
        NE=job["NE"],
        D_HIDDEN=job["D_HIDDEN"],
        D_INTER=job["D_INTER"],
        topk=job["topk"],
        xcd_swizzle=job["xcd_swizzle"],
        a_dtype=job["a_dtype"],
        out_dtype=job["out_dtype"],
        act=job["act"],
        situ_beta=job["situ_beta"],
        situ_linear_beta=job["situ_linear_beta"],
        swiglu_limit=job["swiglu_limit"],
        bias=d if job["enable_bias"] else None,
        interleave=job["interleave"],
        native_scale_layout=job["native_scale_layout"],
        num_waves=job["num_waves"],
        k_wave=job["k_wave"],
        bf16_act_quant=job["bf16_act_quant"],
        num_xcds=target_num_xcds(AOT_ARCH, job["cu_num"]),
        # A tensor here selects the unsorted-routes GEMM1, which alone reads
        # the three after it.
        topk_weights=d if job.get("unsorted") else None,
        sorted_token_ids=d,
        sorted_weights=d,
        moe_buf=d,
        # AOT key signatures distinguish a raw integer from the runtime stream.
        stream=Stream(None),
    )


def _compile_stage2(job):
    from aiter.ops.flydsl.mxfp4_gemm2_kernels import flydsl_mxfp4_gemm2

    epilog = job["epilog"]
    mxfp4out = epilog == "nonatomic_mxfp4"
    d = _dummy()
    flydsl_mxfp4_gemm2(
        inter_sorted_quant=d,
        inter_sorted_shuffled_scale=d,
        w2_u8=d,
        w2_scale_u8=d,
        sorted_expert_ids=d,
        cumsum_tensor=d,
        sorted_token_ids=d,
        sorted_weights=d,
        flat_out=d,
        M_logical=job["BM"],
        max_sorted=job["BM"],
        BM=job["BM"],
        use_nt=job["use_nt"],
        atomic=epilog == "atomic",
        mxfp4out=mxfp4out,
        NE=job["NE"],
        D_HIDDEN=job["N_OUT"],
        D_INTER=job["D_INTER"],
        topk=job["topk"],
        flat_out_scale=_dummy() if mxfp4out else None,
        cshuffle=epilog == "nonatomic_cshuffle",
        D_INTER_REAL=job["D_INTER_REAL"],
        xcd_swizzle=job["xcd_swizzle"],
        num_xcds=target_num_xcds(AOT_ARCH, job["cu_num"]),
        num_cu=job["cu_num"] or DEFAULT_NUM_CU,
        stream=0,
    )


def _compile_v2_stage2(job):
    import torch

    from aiter.ops.flydsl.kernels.mxmoe_dispatcher import mxfp4_moe_gemm2

    d = _dummy()
    bias = _dummy(max(256, job["NE"] * job["N_OUT"] * 4))
    max_sorted = job["BM"]
    if job["persist"]:
        max_sorted = max(max_sorted, job["cu_num"] * job["BM"])
    is_fp8_route_out = job["epilog"] == "reduce" and job["out_dtype"] == "fp8"
    is_fp4_route_out = job["epilog"] == "reduce" and job["out_dtype"] == "fp4"
    out = torch.empty((job["BM"], job["N_OUT"]), dtype=torch.bfloat16, device="cpu")
    target_scale = None
    if job["epilog"] == "scatter":
        if job["out_dtype"] == "fp4":
            target = torch.empty(
                (max_sorted, job["N_OUT"] // 2), dtype=torch.uint8, device="cpu"
            )
            target_scale = torch.empty(
                (max_sorted, job["N_OUT"] // 32), dtype=torch.uint8, device="cpu"
            )
        else:
            target = torch.empty(
                (max_sorted, job["N_OUT"]), dtype=torch.bfloat16, device="cpu"
            )
    elif job["epilog"] == "reduce":
        if is_fp8_route_out:
            from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp8out_row_bytes

            target = torch.empty(
                (
                    job["BM"] * job["topk"],
                    fp8out_row_bytes(job["N_OUT"]),
                ),
                dtype=torch.uint8,
                device="cpu",
            )
        elif is_fp4_route_out:
            from aiter.ops.flydsl.kernels.mxfp4_gemm_common import fp4out_row_bytes

            target = torch.empty(
                (
                    job["BM"] * job["topk"],
                    fp4out_row_bytes(job["N_OUT"]),
                ),
                dtype=torch.uint8,
                device="cpu",
            )
        else:
            target = torch.empty(
                (job["BM"], job["topk"], job["N_OUT"]),
                dtype=torch.bfloat16,
                device="cpu",
            )
    else:
        target = out
    mxfp4_moe_gemm2(
        inter_sorted_quant=d,
        inter_sorted_shuffled_scale=d,
        w2_u8=d,
        w2_scale_u8=d,
        sorted_expert_ids=d,
        cumsum_tensor=d,
        sorted_token_ids=d,
        sorted_weights=d,
        out=target,
        M_logical=job["BM"],
        max_sorted=max_sorted,
        NE=job["NE"],
        D_HIDDEN=job["N_OUT"],
        D_INTER=job["D_INTER"],
        topk=job["topk"],
        BM=job["BM"],
        BN=job["BN"],
        BK=job["BK"],
        use_nt=job["use_nt"],
        a_dtype=job["a_dtype"],
        b_dtype=job["b_dtype"],
        epilog=job["epilog"],
        SBM=job["SBM"],
        persist=job["persist"],
        cu_num=job["cu_num"],
        n_sorted_padded=max_sorted,
        out_dtype=job["out_dtype"],
        out_scale=target_scale,
        g2_spart=job.get("g2_spart"),
        g2_bf16_lds=job.get("g2_bf16_lds"),
        g2_scatter_lds_pairs=job.get("g2_scatter_lds_pairs", False),
        bias=bias if job.get("enable_bias", False) else None,
        use_valid_token_count=bool(
            job.get("use_valid_token_count", False) and job["epilog"] == "atomic"
        ),
        stream=0,
    )
    if job["epilog"] == "reduce":
        from aiter.ops.flydsl.moe_kernels import _run_moe_reduction

        _run_moe_reduction(
            target,
            out,
            job["BM"],
            job["topk"],
            job["N_OUT"],
            expert_mask=None,
            topk_ids=None,
            stream=0,
            is_fp8=is_fp8_route_out,
            topk_weights=d if (is_fp8_route_out or is_fp4_route_out) else None,
            is_fp4=is_fp4_route_out,
        )


def compile_one_config(**job):
    stage = job["stage"]
    shape_str = (
        f"{job['kernel_name']} NE={job['NE']} D_INTER={job['D_INTER']} BM={job['BM']}"
    )
    if job.get("v2_stage2"):
        shape_str += f" out_dtype={job['out_dtype']}"
    result = {"kernel_name": job["kernel_name"], "stage": stage, "compile_time": None}

    t0 = time.time()
    try:
        # mxfp4 a4w4 kernels are gfx950-only. In the GPU-free AOT build,
        # get_rocm_arch() detects gfx942 and the gfx950 intrinsics fail to
        # select (LLVM aborts), so pin FLYDSL_GPU_ARCH=gfx950.
        with compile_only_env(), override_env("FLYDSL_GPU_ARCH", AOT_ARCH):
            if stage == 1:
                _compile_stage1(job)
            elif job.get("v2_stage2"):
                _compile_v2_stage2(job)
            else:
                _compile_stage2(job)
        elapsed = time.time() - t0
        result["compile_time"] = elapsed
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] compile  stage{stage}  {shape_str}: {e}")

    return result


def compile_job_batch(jobs):
    """Compile a batch in one worker process to amortize AITER import cost."""
    started = time.monotonic()
    results = [compile_one_config(**job) for job in jobs]
    return {
        "kernel_name": f"mxfp4 batch ({len(jobs)} jobs)",
        "compile_time": time.monotonic() - started,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="AOT pre-compile FlyDSL mxmoe/layout-v2 kernels from tuned FMoE CSVs",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--csv",
        type=str,
        nargs="+",
        default=DEFAULT_CSVS,
        help="Path(s) to tuned FMoE CSVs; default: fp4, fp8fp4, a4w4, and a8w4 "
        "model configs plus the active merged FMoE config",
    )
    parser.add_argument(
        "--swiglu-limit",
        type=float,
        default=None,
        help="Positive finite SiLU/SwiGLU clamp limit; default: "
        "AITER_MXFP4_TUNE_SWIGLU_LIMIT or activation defaults. "
        "Use the same limit and stage2 environment as tuning and production.",
    )
    args = parser.parse_args()

    # mxfp4/layout-v2 FlyDSL MoE is gfx950-only (FLYDSL_GPU_ARCH is pinned to
    # gfx950). Skip when GPU_ARCHS omits that family, e.g. a gfx1250-strict wheel.
    targets = aot_target_archs()
    if targets and resolve_target_arch(AOT_ARCH, targets) is None:
        print(
            "[aiter] FlyDSL mxfp4 MoE AOT: skipped, GPU_ARCHS omits gfx950",
            flush=True,
        )
        return

    csv_paths = [os.path.abspath(p) for p in args.csv]
    for csv_path in csv_paths:
        if not os.path.isfile(csv_path):
            print(f"Error: CSV file not found: {csv_path}")
            sys.exit(1)
    if not csv_paths:
        print("Error: no fp4 tuned CSVs found and none given via --csv")
        sys.exit(1)

    try:
        all_jobs = collect_aot_jobs(
            csv_paths, lambda path: parse_csv(path, swiglu_limit=args.swiglu_limit)
        )
    except ValueError as error:
        parser.error(str(error))
    stage1_jobs = [j for j in all_jobs if j["stage"] == 1]
    stage2_jobs = [j for j in all_jobs if j["stage"] == 2]

    print("=" * 72)
    print("FlyDSL MXMOE a4w4/a8w4 AOT Pre-compilation")
    print("=" * 72)
    for csv_path in csv_paths:
        print(f"  CSV:          {csv_path}")
    print(f"  Stage1 jobs:  {len(stage1_jobs)}")
    print(f"  Stage2 jobs:  {len(stage2_jobs)}")
    print(f"  Total jobs:   {len(all_jobs)}")
    print("=" * 72)

    total_t0 = time.time()
    results = []
    for i, job in enumerate(stage1_jobs + stage2_jobs, 1):
        print(f"\n[{i}/{len(all_jobs)}] ", end="")
        results.append(compile_one_config(**job))

    ok = sum(1 for r in results if r["compile_time"] is not None)
    fail = sum(1 for r in results if r["compile_time"] is None)
    print("\n" + "=" * 72)
    print("Summary")
    print("=" * 72)
    print(f"  Total time:   {time.time() - total_t0:.1f}s")
    print(f"  Compiled:     {ok} ok, {fail} failed")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
