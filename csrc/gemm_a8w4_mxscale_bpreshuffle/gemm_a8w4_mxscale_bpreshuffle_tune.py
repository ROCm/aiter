# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tune gemm_a8w4_mxfp8 on gfx950 (FlyDSL mxscale preshuffle GEMM, fp8 A x fp4 B).

gfx950 runs one pipeline for a8w4, the mxpsh kernel, on a row-major fp8 A, a
shuffle_weight(., (16, 16)) fp4 B and shuffle_scale'd 1x32 e8m0 scales. Every
(fp8, fp4) catalog candidate that fits the shape is timed, as the mxfp8 tuner
times its mxpsh pipeline; the fastest lands in the a8w4_mxscale_bpreshuffle
table (gfx, cu_num, M, N, K -> libtype, kernelId, splitK, us, kernelName, ...),
which gemm_a8w4_mxfp8 reads:

    python3 csrc/gemm_a8w4_mxscale_bpreshuffle/gemm_a8w4_mxscale_bpreshuffle_tune.py \\
        -i aiter/configs/model_configs/dsv41_a8w4_mxscale_bpreshuffle_untuned_gemm.csv \\
        -o aiter/configs/model_configs/dsv41_a8w4_mxscale_bpreshuffle_tuned_gemm.csv

--list prints the candidates and the kernels to compile per shape and exits;
it needs no GPU. --wpe / --xcd keep only those waves_per_eu / XCD-swizzle
variants, and --screen-top N times every candidate at --screen-iters
iterations first and then only the N fastest of each shape at --iters:

    python3 csrc/gemm_a8w4_mxscale_bpreshuffle/gemm_a8w4_mxscale_bpreshuffle_tune.py \\
        -i <untuned.csv> -o <tuned.csv> --screen-top 8 --wpe 0 --mp 8

Check the result with --run_config <tuned.csv> (the production op on every
shape) and op_tests/tuning_tests/test_config_shape_collision.py.

--combo fp4,fp8 tunes gemm_a4w8_mxfp8 instead (fp4 A x fp8 B, read through
AITER_CONFIG_GEMM_A4W8_MXSCALE_BPRESHUFFLE). No a4w8 table ships yet, so -i and
-o have no default and must be given (--list needs only -i):

    python3 csrc/gemm_a8w4_mxscale_bpreshuffle/gemm_a8w4_mxscale_bpreshuffle_tune.py \\
        --combo fp4,fp8 -i <untuned.csv> -o <a4w8 tuned.csv>
"""

import argparse
from typing import Any, ClassVar

import pandas as pd
import torch
import torch.nn.functional as F

from aiter import dtypes, logger
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from aiter.utility import fp4_utils
from aiter.utility.base_tuner import GemmCommonTuner
from aiter.utility.mp_tuner import mp_tuner

TUNED_FILE = "aiter/configs/model_configs/dsv41_a8w4_mxscale_bpreshuffle_tuned_gemm.csv"
UNTUNED_FILE = (
    "aiter/configs/model_configs/dsv41_a8w4_mxscale_bpreshuffle_untuned_gemm.csv"
)
A8W4, A4W8 = ("fp8", "fp4"), ("fp4", "fp8")
GEMM_KEYS = ["x", "weight_shuffle", "x_scale", "w_scale", "out"]
REF_ARGS = (["x_deq", "w_deq"], dtypes.bf16)


def _fp8(rows, k, device):
    return (torch.randn((rows, k), device=device) * 2).to(dtypes.fp8)


def _fp4(rows, k, device):
    return fp4_utils.f32_to_mxfp4(torch.randn((rows, k), device=device)).view(
        torch.uint8
    )


def _deq(q):
    return fp4_utils.mxfp4_to_f32(q) if q.dtype == torch.uint8 else q.to(dtypes.fp32)


def generate_data(m, n, k, seed, device="cuda", combo=A8W4):
    """fp8 / fp4 operands of ``combo`` (A, B) with e8m0 scales around 2^-3..2^3
    (as the mxfp8 tuner's), the scales shuffle_scale'd for the kernel and
    dequantized for the reference."""
    torch.manual_seed(seed)
    x = (_fp8 if combo[0] == "fp8" else _fp4)(m, k, device)
    weight = (_fp8 if combo[1] == "fp8" else _fp4)(n, k, device)
    x_scale = torch.randint(124, 131, (m, k // 32), dtype=torch.uint8, device=device)
    w_scale = torch.randint(124, 131, (n, k // 32), dtype=torch.uint8, device=device)

    def scale(s):
        return torch.exp2(s.float() - 127).repeat_interleave(32, 1)

    return {
        "x": x,
        "weight_shuffle": shuffle_weight(weight, layout=(16, 16)),
        "x_scale": shuffle_scale(x_scale.view(dtypes.fp8_e8m0)),
        "w_scale": shuffle_scale(w_scale.view(dtypes.fp8_e8m0)),
        "out": torch.empty(m, n, dtype=dtypes.bf16, device=device),
        "x_deq": _deq(x) * scale(x_scale),
        "w_deq": _deq(weight) * scale(w_scale),
    }


def run_torch(x_deq, w_deq, dtype=dtypes.bf16):
    return F.linear(x_deq, w_deq).to(dtype)


def run_gemm_flydsl(x, weight_shuffle, x_scale, w_scale, out, kernel_name):
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w4_gfx950

    return run_gemm_a8w4_gfx950(x, weight_shuffle, x_scale, w_scale, out, kernel_name)


def run_gemm_flydsl_a4w8(x, weight_shuffle, x_scale, w_scale, out, kernel_name):
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a4w8_gfx950

    return run_gemm_a4w8_gfx950(x, weight_shuffle, x_scale, w_scale, out, kernel_name)


def candidates(m, n, k, wpe=None, xcd=None, combo=A8W4):
    """[(kernel_id, kernelInstance)] of the ``combo`` catalog that run (m, n, k), less
    the waves_per_eu / xcd_swizzle values not in ``wpe`` / ``xcd`` (None: all)."""
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        A8W4_MFMA_TILE_SCALES,
        candidates_for,
    )

    if n % 32:  # gemm_a8w4_mxfp8's gfx950 bound (whole 32-row B scale chunks)
        return []
    return [
        (i, ki)
        for i, ki in candidates_for(*combo, m, n, k, **dict(A8W4_MFMA_TILE_SCALES))
        if (wpe is None or ki.waves_per_eu in wpe)
        and (xcd is None or ki.xcd_swizzle in xcd)
    ]


class GemmA8W4MxscaleBpreshuffleTuner(GemmCommonTuner):
    COMBO = A8W4
    TAG = "a8w4"
    RUN = staticmethod(run_gemm_flydsl)
    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **GemmCommonTuner.ARG_DEFAULTS,
        "tune_file": TUNED_FILE,
        "untune_file": UNTUNED_FILE,
        "config_env_name": "AITER_CONFIG_GEMM_A8W4_MXSCALE_BPRESHUFFLE",
    }

    def getKernelName(self, kernelId):
        from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
            kernels_list,
        )

        ki = kernels_list.get(kernelId)
        return ki.name if ki is not None else None

    def _clear_op_caches(self):
        from aiter.ops import gemm_op_a8w4 as _op

        getattr(_op, f"_{self.TAG}_mxscale_kernel_name_gfx950").cache_clear()
        _op._load_mxscale_tuned.cache_clear()

    def _setup_specific_arguments(self):
        self.parser.add_argument(
            "--combo",
            choices=["fp8,fp4", "fp4,fp8"],
            default="fp8,fp4",
            help="A,B dtypes: fp8,fp4 tunes gemm_a8w4_mxfp8, fp4,fp8 gemm_a4w8_mxfp8",
        )
        self.parser.add_argument(
            "--wpe",
            type=int,
            nargs="*",
            default=None,
            help="waves_per_eu variants to time (default: all the catalog has)",
        )
        self.parser.add_argument(
            "--xcd",
            type=int,
            nargs="*",
            default=None,
            help="xcd_swizzle variants to time (default: all the catalog has)",
        )
        self.parser.add_argument(
            "--screen-top",
            type=int,
            default=0,
            help="time every candidate at --screen-iters first, then only the N "
            "fastest of each shape at --iters (default 0: every candidate at --iters)",
        )
        self.parser.add_argument(
            "--screen-iters",
            type=int,
            default=10,
            help="iterations of the --screen-top screening pass",
        )
        self.parser.add_argument(
            "--list",
            action="store_true",
            help="print the candidates and kernels to compile per shape, then exit",
        )

    def pre_process(self, args):
        if args.list:  # before the base class asks the GPU for its CU count
            self._list(args)
            raise SystemExit(0)
        super().pre_process(args)

    def _list(self, args):
        shapes = self.get_untuned_gemm_list(args.untune_file)
        total, compiles = 0, set()
        for r in shapes.itertuples(index=False):
            m, n, k = int(r.M), int(r.N), int(r.K)
            cands = candidates(m, n, k, args.wpe, args.xcd, self.COMBO)
            total += len(cands)
            compiles.update((ki.name, n, k) for _, ki in cands)
            print(f"M={m} N={n} K={k}: {len(cands)} candidates")
        print(
            f"{len(shapes)} shapes, {total} candidate runs, "
            f"{len(compiles)} kernels to compile"
        )

    def calculate(self, results, bpes=(1, 0.5, 2)):
        return super().calculate(results, bpes=bpes)

    def _run(self, per_shape, gfx, cu_num, args, iters, every_result):
        tasks, groups = [], []
        run_kwargs = {"num_warmup": args.warmup, "num_iters": iters}
        for (m, n, k), cands in per_shape.items():
            info_keys = (gfx, cu_num, m, n, k)
            for kernel_id, ki in cands:
                tasks.append(
                    (
                        (info_keys, kernel_id, ki.split_k, ki.name, "flydsl"),
                        generate_data,
                        (m, n, k, 0, "cuda", self.COMBO),
                        self.RUN,
                        (GEMM_KEYS, ki.name),
                        dict(run_kwargs),
                        run_torch,
                        REF_ARGS,
                        {},
                        None,
                        1e-2,
                        0.01,
                        None,
                        None,
                        ("out",),
                    )
                )
            if cands:
                groups.append((len(cands), ()))
        if not tasks:
            return []
        return mp_tuner(
            tasks,
            groups,
            args.mp,
            every_result,
            args.shape_grouped,
            args.errRatio,
            timeout=args.timeout,
            verbose=args.verbose,
        )

    def tune(self, untunedf, tunedf, args):
        gfx = self.get_gfx()
        if gfx != "gfx950":
            logger.warning(f"gemm_{self.TAG}_mxfp8 tuner covers gfx950 only, got {gfx}")
            return []
        cu_num = self.get_cu_num()
        per_shape = {}
        for r in untunedf.itertuples(index=False):
            shape = (int(r.M), int(r.N), int(r.K))
            per_shape[shape] = candidates(*shape, args.wpe, args.xcd, self.COMBO)
            if not per_shape[shape]:
                logger.warning(
                    f"no {self.TAG} kernel fits M={shape[0]} N={shape[1]} K={shape[2]}"
                )
        if args.screen_top <= 0:
            return self._run(per_shape, gfx, cu_num, args, args.iters, False)

        screened = self._run(per_shape, gfx, cu_num, args, args.screen_iters, True)
        ranked = {}
        for info, us, err in screened:
            if us > 0 and err <= args.errRatio:
                ranked.setdefault(tuple(info[0][2:]), []).append((us, info[1]))
        by_id = {shape: dict(cands) for shape, cands in per_shape.items()}
        top = {
            shape: [
                (kid, by_id[shape][kid])
                for _, kid in sorted(ranked.get(shape, ()))[: args.screen_top]
            ]
            for shape in per_shape
        }
        return self._run(top, gfx, cu_num, args, args.iters, False)

    def result_to_df(self, results):
        rows = []
        for el in results:
            info, time, err_ratio = el
            keys, kernelId, splitK, kernelName, libtype = info
            if time in (self.INVALID_TIME, self.INF_TIME):
                kernelName = "None"
            tflops, bw = self.calculate(el)
            key_dict = dict(zip(self.keys, keys))
            if len(results) == self.topk:
                print(
                    f"Tuning result for {str(key_dict).strip('{}')} is "
                    f"{kernelName} splitK={splitK}, {time}us, err_ratio={err_ratio}, "
                    f"tflops={tflops} TFLOPS, bw={bw} GB/s"
                )
            key_dict.update(
                {
                    "libtype": [libtype],
                    "kernelId": [kernelId],
                    "splitK": [splitK],
                    "us": [time],
                    "kernelName": [kernelName],
                    "tflops": [tflops],
                    "bw": [bw],
                    "errRatio": [err_ratio],
                }
            )
            rows.append(key_dict)
        if not rows:
            return pd.DataFrame(columns=self.columns)
        return pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)

    def run_config(self, args):
        """The production op on every shape: gemm_{a8w4,a4w8}_mxfp8 with the tuned
        table in effect."""
        from aiter.ops import gemm_op_a8w4
        from aiter.test_common import checkAllclose, run_perftest

        op = getattr(gemm_op_a8w4, f"gemm_{self.TAG}_mxfp8")

        results = []
        for i in range(len(self.untunedf)):
            row = self.untunedf.iloc[i]
            M, N, K = int(row["M"]), int(row["N"]), int(row["K"])
            shape_str = f"({M}, {N}, {K})"
            allowed, allowed_desc = self._get_run_config_err_ratio_limit(row, args)
            try:
                d = generate_data(M, N, K, 0, combo=self.COMBO)
                out, us = run_perftest(
                    op,
                    d["x"],
                    d["weight_shuffle"],
                    d["x_scale"],
                    d["w_scale"],
                    num_warmup=args.warmup,
                    num_iters=args.iters,
                )
                err_ratio = checkAllclose(
                    out,
                    run_torch(d["x_deq"], d["w_deq"]),
                    msg=f"run_config {shape_str}",
                )
                status = (
                    "ok"
                    if err_ratio <= allowed
                    else f"mismatch:err_ratio={err_ratio:.6g}(>{allowed_desc})"
                )
                results.append({"shape": shape_str, "e2e_us": us, "status": status})
            except Exception as e:  # noqa: BLE001
                results.append(
                    {"shape": shape_str, "e2e_us": -1, "status": f"error:{e}"}
                )
            finally:
                torch.cuda.empty_cache()
        return results


class GemmA4W8MxscaleBpreshuffleTuner(GemmA8W4MxscaleBpreshuffleTuner):
    """--combo fp4,fp8: gemm_a4w8_mxfp8's pipeline, data and table."""

    COMBO = A4W8
    TAG = "a4w8"
    RUN = staticmethod(run_gemm_flydsl_a4w8)
    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **GemmA8W4MxscaleBpreshuffleTuner.ARG_DEFAULTS,
        "tune_file": "",
        "untune_file": "",
        "config_env_name": "AITER_CONFIG_GEMM_A4W8_MXSCALE_BPRESHUFFLE",
    }

    def parse_args(self):
        args = super().parse_args()
        missing = ["-i <untuned.csv>"] if not args.untune_file else []
        if not args.tune_file and not args.list:
            missing.append("-o <tuned.csv>")
        if missing:
            self.parser.error(
                "--combo fp4,fp8 has no default a4w8 table yet; pass "
                + " and ".join(missing)
            )
        return args


if __name__ == "__main__":
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--combo", default="fp8,fp4")
    a4w8 = pre.parse_known_args()[0].combo == "fp4,fp8"
    key = ["gfx", "cu_num", "M", "N", "K"]
    resultList = [
        "libtype",
        "kernelId",
        "splitK",
        "us",
        "kernelName",
        "tflops",
        "bw",
        "errRatio",
    ]
    cls = GemmA4W8MxscaleBpreshuffleTuner if a4w8 else GemmA8W4MxscaleBpreshuffleTuner
    tuner = cls(
        f"{cls.TAG}_mxscale_bpreshuffle_tuned_gemm",
        key=key,
        resultList=resultList,
        description=f"Tune gemm_{cls.TAG}_mxfp8 on gfx950 (FlyDSL mxscale preshuffle, "
        f"{cls.COMBO[0]} A x {cls.COMBO[1]} B, shuffle_scale'd 1x32 e8m0 scales)",
    )
    args = tuner.parse_args()
    tuner.run(args, False)
