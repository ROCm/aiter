# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import itertools
import os
from typing import Any, ClassVar

import pandas as pd
import torch
from gemm_a4w4_blockscale_common import kernels_list

import aiter
from aiter import dtypes
from aiter.jit.core import (
    AITER_CONFIG_GEMM_A4W4,
    AITER_CONFIG_GEMM_A4W4_OPUS_FALLBACK,
    AITER_ROOT_DIR,
    get_asm_dir,
)
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import perftest
from aiter.utility import fp4_utils
from aiter.utility.base_tuner import (
    GemmCommonTuner,
    _key_text,
    _read_csv,
    _write_csv_atomic,
)
from aiter.utility.mp_tuner import mp_tuner

# torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)
torch.random.manual_seed(0)
SCALE_GROUP_SIZE = 32
block_shape = (128, 128)


def checkClose(a, b, rtol=1e-3, atol=0.01):
    isClose = torch.isclose(a, b, rtol=rtol, atol=atol)
    mask = ~isClose
    if isClose.all():
        return True
    else:
        percent = (a[mask]).numel() / a.numel()
        return not percent > 0.01


def run_torch(x, w, x_scales, w_scales, dtype):
    m, _k = x.shape
    n, _k = w.shape
    # First convert the x and w inputs to f32.
    x_f32 = fp4_utils.mxfp4_to_f32(x)
    w_f32 = fp4_utils.mxfp4_to_f32(w)
    # Next convert the e8m0 scales to f32.
    x_scales = x_scales[:m]
    x_scales = x_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    x_scales_f32 = fp4_utils.e8m0_to_f32(x_scales)
    x_f32 = x_f32 * x_scales_f32
    w_scales = w_scales[:n]
    w_scales = w_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    w_scales_f32 = fp4_utils.e8m0_to_f32(w_scales)
    w_f32 = w_f32 * w_scales_f32
    return torch.mm(x_f32, w_f32.T).to(dtype)[:m, :n]


@perftest()
def kernel_instance_test(x, weight, x_scale, w_scale, out, kernel_id, splitK=0):
    aiter.gemm_a4w4_blockscale_tune(x, weight, x_scale, w_scale, out, kernel_id, splitK)
    return out


def run_gemm_a4w4_blockscale(x, weight, x_scale, w_scale, out, kernel_id, splitK):
    m, _k = x.shape
    _n, _k = weight.shape
    res = aiter.gemm_a4w4_blockscale_tune(
        x, weight, x_scale, w_scale, out, kernel_id, splitK
    )
    return res[:m]


def run_gemm_a4w4_blockscale_asm(
    x,
    weight_shuffle,
    x_scale,
    w_scale,
    out,
    bias,
    kernelName,
    dtype=dtypes.bf16,
    bpreshuffle=True,
    splitK=None,
):
    m, _k = x.shape
    # if splitK is not None and splitK > 0:
    #    out_reset = torch.zeros(
    #        out.shape[0], out.shape[1], dtype=dtype, device=torch.cuda.current_device()
    #    )
    #    out = out_reset
    res = aiter.gemm_a4w4_asm(
        x,
        weight_shuffle,
        x_scale,
        w_scale,
        out,
        kernelName,
        bias,
        bpreshuffle=bpreshuffle,
        log2_k_split=splitK,
    )
    return res[:m]


def generate_data(m, n, k, seed, device="cuda", dtype=dtypes.bf16):
    torch.manual_seed(seed)
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    x = torch.randn((m, k), dtype=dtype, device=device)
    w = torch.randn((n, k), dtype=dtype, device=device)
    _, x_scales = quant_func(x, shuffle=False)
    _, w_scales = quant_func(w, shuffle=False)
    x, x_scales_shuffle = quant_func(x, shuffle=True)
    w, w_scales_shuffle = quant_func(w, shuffle=True)
    w_shuffle = shuffle_weight(w)
    out_ck = torch.empty((m + 255) // 256 * 256, n, dtype=dtype, device=device)
    x_scales = x_scales.view(torch.uint8)
    w_scales = w_scales.view(torch.uint8)
    bias_f32 = None
    return {
        "x": x,
        "w": w,
        "x_scales": x_scales,
        "w_scales": w_scales,
        "w_shuffle": w_shuffle,
        "x_scales_shuffle": x_scales_shuffle,
        "w_scales_shuffle": w_scales_shuffle,
        "out_ck": out_ck,
        "bias_f32": bias_f32,
    }


def opus_candidates(M, N, K):
    """gfx950 OPUS a4w4 kids as {instance name: (local kid, splitK)}; tuned rows
    store all three. splitK is the K segments the kid picks (1: no split)."""
    from aiter.ops.opus._arch import _device_arch_and_cu
    from aiter.ops.opus.gemm_op_a4w4 import _a4w4_bpreshuffle_plan
    from csrc.opus_gemm.opus_gemm_common import A4W4_BPRESHUFFLE_TAGS, get_registry

    if min(M, N, K) <= 0 or N % 16 or K % 256:
        return {}
    gfx, cu_num = _device_arch_and_cu(torch.cuda.current_device())
    try:
        registry = get_registry("a4w4", gfx, cu_num)
    except ValueError:  # no OPUS a4w4 table for this CU count (e.g. a CPX partition)
        return {}

    def split_k(kid):
        try:
            return _a4w4_bpreshuffle_plan(gfx, cu_num, kid, M, N, K, 1, 0)[0]
        except ValueError:  # the kid does not run this shape: its candidate fails
            return 1

    # The namespace also holds the layout="plain" kids, which gemm_a4w4 cannot run.
    return {
        inst.name: (kid, split_k(kid))
        for kid, inst in sorted(registry.items())
        if inst.kernel_tag in A4W4_BPRESHUFFLE_TAGS
    }


def preshuffle_candidates(M, N, K, backends, split_k):
    """Reuse the FlyDSL catalog; sweep Triton tiles/splits with replayable names."""
    names = list(opus_candidates(M, N, K)) if "opus" in backends else []
    if M < 32 or N % 16 or K % 256:
        return names
    if "flydsl" in backends:
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
            candidates_for,
        )

        names.extend(
            ki.name
            for _, ki in candidates_for(
                "fp4",
                "fp4",
                M,
                N,
                K,
                a_scale_block="1x32",
                b_scale_block="1x32",
                a_scale_layout="mfma_tile",
                b_scale_layout="mfma_tile",
            )
            if split_k or ki.split_k == 1
        )
    if "triton" in backends:
        from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import _get_config

        config, _ = _get_config(M, N, K // 2, shuffle=True)
        if not split_k:
            config = dict(config, NUM_KSPLIT=1)
        cache = (config["cache_modifier"] or "none").lstrip(".")
        names.append(
            f"triton_preshuffle_bm{config['BLOCK_SIZE_M']}_bn{config['BLOCK_SIZE_N']}"
            f"_bk{config['BLOCK_SIZE_K']}_ks{config['NUM_KSPLIT']}"
            f"_w{config['num_warps']}_wpe{config['waves_per_eu']}"
            f"_s{config['num_stages']}_g{config['GROUP_SIZE_M']}"
            f"_mi{config['matrix_instr_nonkdim']}_cm{cache}"
        )
        splits = (1, 2, 4, 7, 8, 14, 16, 28, 32) if split_k else (1,)
        for tm, tn, sk, stages in itertools.product(
            (32, 64), (64, 128), splits, (2, 3)
        ):
            if tm <= M:
                names.append(
                    f"triton_preshuffle_bm{tm}_bn{tn}_bk256_ks{sk}_w4_wpe2_s{stages}_g1_mi16_cmcg"
                )
    return names


def run_gemm_preshuffle(x, w, x_scale, w_scale, out, kernel_name):
    from aiter.ops.gemm_op_a4w4 import _gemm_a4w4_preshuffle

    result = _gemm_a4w4_preshuffle(x, w, x_scale, w_scale, out, kernel_name)
    if result is None:
        raise ValueError(f"Unlaunchable A4W4 tune candidate: {kernel_name}")
    return result


# An OPUS / Triton / FlyDSL row declines some calls (OPUS and Triton write BF16
# only). These columns keep the CK/ASM choice gemm_a4w4 runs for those calls.
FALLBACK_COLUMNS = ["fallbackKernelName", "fallbackSplitK"]


def _normalize_fallback_columns(df):
    """Missing fallback cells as "" / 0, never the "Null" the tuner writes for NaN."""
    df = df.copy()
    if "fallbackKernelName" in df:
        names = df["fallbackKernelName"].fillna("").astype(str).str.strip()
        df["fallbackKernelName"] = names.where(
            ~names.isin(["Null", "None", "nan", "0"]), ""
        )
    if "fallbackSplitK" in df:
        splits = pd.to_numeric(df["fallbackSplitK"], errors="coerce")
        df["fallbackSplitK"] = splits.fillna(0).astype(int)
    return df


def carry_fallback(resultdf, prior, keys):
    """Give each new OPUS winner the CK choice its shape had in ``prior``.

    An OPUS winner keeps the shape's previous CK kernelName and splitK (FP16
    output): the previous row's own choice, or the fallback that row already
    carried. Any other winner needs none. Shapes absent from ``prior`` get no
    fallback, which selects the default ASM kernel.
    """
    from aiter.ops.gemm_op_a4w4 import _A4W4_PRESHUFFLE_PREFIXES

    def key_of(row):
        return tuple(_key_text(row[k]) for k in keys)

    def split_of(value):
        value = pd.to_numeric(value, errors="coerce")
        return 0 if pd.isna(value) else int(value)

    previous = {}
    if set(keys) <= set(prior.columns):
        prior = _normalize_fallback_columns(prior)
        for _, row in prior.iterrows():
            name = str(row.get("kernelName", ""))
            if name.startswith(_A4W4_PRESHUFFLE_PREFIXES):
                choice = (
                    row.get("fallbackKernelName", ""),
                    split_of(row.get("fallbackSplitK", 0)),
                )
            else:
                choice = (name, split_of(row.get("splitK", 0)))
            if choice[0] not in ("", "None", "Null", "nan"):
                previous[key_of(row)] = choice
    resultdf = resultdf.copy()
    choices = [
        (
            previous.get(key_of(row), ("", 0))
            if str(row["kernelName"]).startswith("opus_")
            else ("", 0)
        )
        for _, row in resultdf.iterrows()
    ]
    # ASM writes BF16 only, like OPUS: of the previous choices only a CK kernel
    # (FP16 output) is kept.
    for i, (name, _) in enumerate(choices):
        if name.startswith("_ZN"):
            choices[i] = ("", 0)
    resultdf["fallbackKernelName"] = [name for name, _ in choices]
    resultdf["fallbackSplitK"] = [split for _, split in choices]
    return resultdf


# The checked-in main table: its rows with a fallback go to the fallback table.
MAIN_TABLE = f"{AITER_ROOT_DIR}/aiter/configs/a4w4_blockscale_tuned_gemm.csv"


def _is_main_table(file):
    return bool(file) and os.path.realpath(
        file.split(os.pathsep)[0]
    ) == os.path.realpath(MAIN_TABLE)


def _row_keys(df, keys):
    return [
        tuple(_key_text(v) for v in row) for row in df[keys].itertuples(index=False)
    ]


def split_fallback_rows(main_file, fallback_file, keys):
    """Move the rows of ``main_file`` that keep a fallback to ``fallback_file``."""
    main = _normalize_fallback_columns(_read_csv(main_file))
    old = main.iloc[0:0]
    if os.path.exists(fallback_file):
        old = _normalize_fallback_columns(_read_csv(fallback_file))
    held = set(_row_keys(main, keys))
    stays = [key not in held for key in _row_keys(old, keys)]
    if not set(FALLBACK_COLUMNS) & set(main.columns) and all(stays):
        return
    moves = main.get("fallbackKernelName", pd.Series("", index=main.index)) != ""
    _write_csv_atomic(
        main[~moves].drop(columns=FALLBACK_COLUMNS, errors="ignore"),
        main_file,
        index=False,
    )
    _write_csv_atomic(
        pd.concat([old.loc[stays], main[moves]], ignore_index=True),
        fallback_file,
        index=False,
    )


class GemmA4W4BlockScaleTuner(GemmCommonTuner):
    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **GemmCommonTuner.ARG_DEFAULTS,
        "tune_file": f"{AITER_CONFIG_GEMM_A4W4}",
        "untune_file": "aiter/configs/a4w4_blockscale_untuned_gemm.csv",
        "config_env_name": "AITER_CONFIG_GEMM_A4W4",
    }

    def _normalize_tuned_csv(self, tunedf):
        return _normalize_fallback_columns(super()._normalize_tuned_csv(tunedf))

    def get_tuned_gemm_list(self, tuned_gemm_file, columns=None):
        tunedf = super().get_tuned_gemm_list(tuned_gemm_file, columns)
        # The main table is read with its fallback rows, as gemm_a4w4 reads it.
        if (
            _is_main_table(tuned_gemm_file)
            and os.path.exists(AITER_CONFIG_GEMM_A4W4_OPUS_FALLBACK)
            and set(self.keys) <= set(tunedf.columns)
        ):
            extra = _read_csv(AITER_CONFIG_GEMM_A4W4_OPUS_FALLBACK)
            held = set(_row_keys(tunedf, self.keys))
            extra = extra.loc[[k not in held for k in _row_keys(extra, self.keys)]]
            tunedf = self._normalize_tuned_csv(
                pd.concat([tunedf, extra], ignore_index=True)
            )
        return tunedf

    def _init_compare_candidate_file(self, args, output_file):
        candidate = super()._init_compare_candidate_file(args, output_file)
        # A copy of the main table lacks its fallback rows.
        if candidate and os.path.exists(candidate) and _is_main_table(output_file):
            _write_csv_atomic(
                self.get_tuned_gemm_list(output_file), candidate, index=False
            )
        return candidate

    def sortResults(self, tune_file, issorted, values):
        super().sortResults(tune_file, issorted, values)
        if _is_main_table(tune_file) and os.path.exists(tune_file):
            fallback_file = AITER_CONFIG_GEMM_A4W4_OPUS_FALLBACK
            split_fallback_rows(tune_file, fallback_file, self.keys)
            super().sortResults(fallback_file, issorted, values)

    def result_to_csv(self, resultdf, file, concat=False):
        resultdf = carry_fallback(resultdf, self.get_tuned_gemm_list(file), self.keys)
        # The merge keeps self.columns of a new row; the profile file does not
        # take the fallback columns.
        columns = self.columns
        self.columns = [*columns, *FALLBACK_COLUMNS]
        try:
            super().result_to_csv(resultdf, file, concat)
        finally:
            self.columns = columns

    def _clear_op_caches(self):
        from aiter.ops.gemm_op_a4w4 import get_GEMM_config

        get_GEMM_config.cache_clear()
        if hasattr(get_GEMM_config, "gemm_dict"):
            del get_GEMM_config.gemm_dict

    def _setup_specific_arguments(self):
        self.parser.add_argument(
            "--backends",
            default="ck,asm,opus",
            help="Comma-separated candidates: ck,asm,opus,triton,flydsl (gfx950 preshuffle)",
        )

    def run_config(self, args):
        from aiter.ops.gemm_op_a4w4 import gemm_a4w4
        from aiter.test_common import checkAllclose, run_perftest

        untunedf = self.untunedf
        results = []
        for i in range(len(untunedf)):
            row = untunedf.iloc[i]
            M = int(row["M"])
            N = int(row["N"])
            K = int(row["K"])
            shape_str = f"({M}, {N}, {K})"
            allowed_err_ratio, allowed_err_ratio_desc = (
                self._get_run_config_err_ratio_limit(row, args)
            )
            try:
                gd = generate_data(M, N, K, 0)
                x, w = gd["x"], gd["w"]
                x_scales, w_scales = gd["x_scales"], gd["w_scales"]
                w_shuffle = gd["w_shuffle"]
                x_scales_shuffle = gd["x_scales_shuffle"]
                w_scales_shuffle = gd["w_scales_shuffle"]
                out, us = run_perftest(
                    gemm_a4w4,
                    x,
                    w_shuffle,
                    x_scales_shuffle,
                    w_scales_shuffle,
                    num_warmup=args.warmup,
                    num_iters=args.iters,
                )
                ref = run_torch(x, w, x_scales, w_scales, dtypes.bf16)
                err_ratio = checkAllclose(
                    out[:M].to(dtypes.bf16), ref, msg=f"run_config {shape_str}"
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

    def calculate(self, results, bpes=(1 / 2, 1 / 2, 2)):
        return super().calculate(results, bpes=bpes)

    def get_asm_kernels(self, file):
        if not os.path.exists(file):
            print(f"ASM kernel list file not exist: {file}")
            return {}
        df = pd.read_csv(file, comment="#")
        shuffle_df = (
            df[df["bpreshuffle"] == 1]
            .reset_index()
            .sort_values(by=["tile_M", "tile_N", "splitK", "ps"])
        )
        kernel_dict = (
            shuffle_df.groupby(["tile_M", "tile_N", "splitK", "ps"])["knl_name"]
            .apply(list)
            .to_dict()
        )
        return kernel_dict

    def getKernelName(self, kernelId):
        # kernels_list is a dict keyed by kernel index; do not use len() bounds only.
        if kernelId is None or kernelId < 0 or kernelId not in kernels_list:
            return None
        return kernels_list[kernelId].name

    def tune(
        self,
        untunedf,
        tunedf,
        args,
    ):
        useSplitK = args.splitK
        mp_num = args.mp
        shape_grouped = args.shape_grouped
        errRatio = args.errRatio
        from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx

        if get_gfx() not in ["gfx950"]:
            print(f"tuning is not supported in this chip {get_gfx()}")
            return []
        gfx = self.get_gfx()
        cu_num = self.get_cu_num()
        task = []
        tasks_in_data = []

        ck_kernels_num = len(kernels_list)
        gemm_ck_keys = [
            "x",
            "w_shuffle",
            "x_scales_shuffle",
            "w_scales_shuffle",
            "out_ck",
        ]
        gemm_asm_keys = [
            "x",
            "w_shuffle",
            "x_scales_shuffle",
            "w_scales_shuffle",
            "out_ck",
            "bias_f32",
        ]
        ref_keys = ["x", "w", "x_scales", "w_scales"]
        seed = 0
        backends = set(args.backends.split(","))
        if not backends or not backends <= {"ck", "asm", "opus", "triton", "flydsl"}:
            raise ValueError(f"Unknown --backends: {args.backends}")
        for shape_idx in range(len(untunedf)):
            row = untunedf.iloc[shape_idx]
            # Native int keys so post_process grouping matches single-shape runs (no np.int64 vs int split).
            M, N, K = int(row["M"]), int(row["N"]), int(row["K"])

            total_kernel_nums = 0

            for kernel_idx in range(ck_kernels_num) if "ck" in backends else ():
                kernel = kernels_list[kernel_idx]
                maxsplitK = (
                    aiter.compute_gemm_SplitK(
                        M,
                        N,
                        K,
                        kernel.MPerBLOCK,
                        kernel.NPerBLOCK,
                        kernel.KPerBLOCK,
                    )
                    if useSplitK
                    else 0
                )
                for splitK in range(maxsplitK + 1):
                    info = ((gfx, cu_num, M, N, K), kernel_idx, splitK, "")
                    task.append(
                        (
                            info,
                            generate_data,
                            (M, N, K, seed),
                            run_gemm_a4w4_blockscale,
                            (
                                gemm_ck_keys,
                                kernel_idx,
                                splitK,
                            ),
                            {
                                "num_warmup": 10,
                                "num_iters": 101,
                            },
                            run_torch,
                            (
                                ref_keys,
                                dtypes.bf16,
                            ),
                            {},
                            None,
                            1e-2,
                            0.01,
                            None,
                            None,
                            ("out_ck",),
                        )
                    )
                    total_kernel_nums = total_kernel_nums + 1
            ### asm kernels
            asm_kernels_id = ck_kernels_num + 1
            asm_kernel_list_csv = f"{get_asm_dir()}/f4gemm/f4gemm_bf16_per1x32Fp4.csv"
            asm_kernels = self.get_asm_kernels(asm_kernel_list_csv)
            asm_tiles = [key for key in asm_kernels]
            for key in asm_tiles if "asm" in backends else ():
                tile_m, tile_n, splitk, _ps = key
                maxsplitK = (
                    aiter.compute_gemm_SplitK(M, N, K, tile_m, tile_n, 256)
                    if useSplitK
                    else 0
                )
                kernelName = asm_kernels.get(key, [])
                if len(kernelName) == 0:
                    print(f"no kernel name for ({tile_m}, {tile_n})!!!!")
                    continue
                if splitk == 0:
                    maxsplitK = 0
                for splitK in range(maxsplitK + 1):
                    kernel_name = kernelName[0]
                    info = ((gfx, cu_num, M, N, K), asm_kernels_id, splitK, kernel_name)
                    task.append(
                        (
                            info,
                            generate_data,
                            (M, N, K, seed),
                            run_gemm_a4w4_blockscale_asm,
                            (
                                gemm_asm_keys,
                                kernel_name,
                                dtypes.bf16,
                                True,
                                splitK,
                            ),
                            {
                                "num_warmup": 10,
                                "num_iters": 101,
                            },
                            run_torch,
                            (
                                ref_keys,
                                dtypes.bf16,
                            ),
                            {},
                            None,
                            1e-2,
                            0.01,
                            None,
                            None,
                            ("out_ck",),
                        )
                    )
                    asm_kernels_id = asm_kernels_id + 1

                    total_kernel_nums = total_kernel_nums + 1
            opus_kids = opus_candidates(M, N, K) if "opus" in backends else {}
            for candidate_id, name in enumerate(
                preshuffle_candidates(M, N, K, backends, useSplitK)
            ):
                kernel_id, split_k = opus_kids.get(name, (100000 + candidate_id, 0))
                info = ((gfx, cu_num, M, N, K), kernel_id, split_k, name)
                task.append(
                    (
                        info,
                        generate_data,
                        (M, N, K, seed),
                        run_gemm_preshuffle,
                        (gemm_ck_keys, name),
                        {"num_warmup": 10, "num_iters": 101},
                        run_torch,
                        (ref_keys, dtypes.bf16),
                        {},
                        None,
                        1e-2,
                        0.01,
                        None,
                        None,
                        ("out_ck",),
                    )
                )
                total_kernel_nums += 1
            tasks_in_data.append((total_kernel_nums, ()))

        ret = []
        if task:
            ret = mp_tuner(
                task,
                tasks_in_data,
                mp_num,
                False,
                shape_grouped,
                errRatio,
                timeout=args.timeout,
                verbose=args.verbose,
            )
        return ret


if __name__ == "__main__":
    # key = [
    #    "cu_num",
    #    "M",
    #    "N",
    #    "K",
    # ]
    # resultList = key + [
    #    "kernelId",
    #    "splitK",
    #    "us",
    #    "kernelName",
    #    "errRatio",
    #    "tflops",
    #    "bw",
    # ]
    ## use default key and resultList
    tuner = GemmA4W4BlockScaleTuner(
        "GemmA4W4BlockScaleTuner", description="gen API for CK gemm a4w4 kernel"
    )

    args = tuner.parse_args()

    tuner.run(args, False)
