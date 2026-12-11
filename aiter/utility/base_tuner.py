# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
from abc import abstractmethod
from operator import itemgetter
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import torch

from aiter import dtypes, logger
from aiter.jit.core import model_config_files
from aiter.jit.utils import chip_info
from aiter.utility import dispatch_verification
from aiter.utility.selection_policy import LATENCY, make_policy, use_policy

_REPOSITORY_ROOT = str(Path(__file__).resolve().parents[2])

INVALID_TIME = -1

RUN_CONFIG_RESULT_PREFIX = "RUN_CONFIG_RESULT "

# A launch that misses a FlyDSL AOT entry builds it, for later processes: not
# for the candidate configs a tuner tries, of which one or none is kept.
os.environ.setdefault("AITER_FLYDSL_AOT_RUNTIME_BUILD", "0")


def _read_csv(filepath, **kwargs):
    """Read CSV with automatic cleanup of common formatting issues:
    trailing tabs/spaces, extra unnamed columns, whitespace in headers/values.
    """
    # Tags are labels; numeric parsing would rewrite "0" as "0.0".
    kwargs.setdefault("dtype", {"_tag": str})
    df = pd.read_csv(filepath, **kwargs)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")].copy()
    str_cols = df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
    df.dropna(how="all", inplace=True)
    return df


def _write_csv_atomic(df, filepath, **kwargs):
    """Atomically replace filepath, so inference never reads a truncated CSV.

    Keeps the old file's mode (mkstemp alone would leave it 0600) and writes
    through a symlink rather than replacing it.
    """
    filepath = os.path.realpath(filepath)
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(filepath),
        prefix=f".{os.path.basename(filepath)}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", newline="") as f:
            df.to_csv(f, **kwargs)
        if os.path.exists(filepath):
            shutil.copymode(filepath, tmp_path)
        else:
            os.chmod(tmp_path, 0o666 & ~_current_umask())
        os.replace(tmp_path, filepath)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _current_umask():
    mask = os.umask(0)
    os.umask(mask)
    return mask


def _key_text(value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def _improvement_pct(text):
    value = float(text)
    if not 0.0 <= value < 100.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 100), got {text}")
    return value


class TunerCommon:
    input_metadata: ClassVar[tuple[str, ...]] = ()
    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        "verbose": False,
        "tune_file": "",
        "untune_file": "",
        "errRatio": 0.05,
        "batch": 100,
        "profile_file": "",  # for all results
        # Per-task watchdog (seconds). A worker killed by a GPU memory-access
        # fault leaves its in-flight task unresolvable; with no timeout the whole
        # run hangs. A generous default lets the existing reaping path drop the
        # lost task and restart the pool, while staying comfortably above any
        # legitimate shape-group tuning time so healthy tasks are never falsely
        # reaped. Override with --timeout for tighter/looser bounds.
        "timeout": 1800,
        "warmup": 5,  # 5 warmup iters for profiling
        "iters": 101,  # 101 run iters for profiling
        "min_improvement_pct": 3.0,  # only write shapes improved by >= N%
    }
    dtype2bpe_dict: ClassVar[dict[str, Any]] = {
        dtypes.fp16: 2,
        dtypes.bf16: 2,
        dtypes.i16: 2,
        dtypes.fp8: 1,
        dtypes.fp8_e8m0: 1,
        dtypes.i8: 1,
        dtypes.i32: 4,
        dtypes.i4x2: 1,
        dtypes.fp4x2: 1,
        torch.uint8: 1,
        torch.uint32: 4,
        dtypes.fp32: 4,
        torch.int4: 1 / 2,
        torch.float8_e4m3fnuz: 1,
        torch.float8_e4m3fn: 1,
    }
    # Opt in per tuner. A tuner that only ranks by latency must not stamp
    # select=power, including ones whose post-pass keeps a kernel for its speed.
    SUPPORTS_POWER_SELECT = False
    # Every latency-or-power decision goes through this. ``--select`` sets it.
    policy = LATENCY
    # Columns that count as a real package-power measurement. MoE's tuned row
    # uses ``watts`` (the stage-energy mean); stage columns stay on the profile.
    POWER_WATT_COLUMNS = ("watts",)
    # Columns naming the tuned kernel. When set, a tuned row that names no
    # kernel does not count as tuned, so pre_process tunes its shape again.
    KERNEL_NAME_COLUMNS: ClassVar[tuple[str, ...]] = ()
    # Tagged rows dropped from a tuned table: "none", "fallback" (only
    # flydsl_fallback, which the runtime skips) or "all" (every tagged row and
    # the _tag column).
    TAG_ROWS_DROPPED: ClassVar[str] = "none"

    INVALID_TIME = -1  # op not support or error

    INF_TIME = float("inf")  # op time is too large
    INVLAID_ERR_RATIO = 1.0  # err ratio is too large

    def __init__(self, name, key, resultList, description=None):
        self.parser = argparse.ArgumentParser(description=description)
        self._setup_common_arguments()
        self._setup_specific_arguments()
        self.columns = key + resultList
        self.keys = key
        self.tunedf = None
        self.untunedf = None
        self.name = name
        self.topk = 1
        self.success = pd.DataFrame(columns=self.columns)
        self.failed = pd.DataFrame(columns=self.columns)

        self.remain_untuned = pd.DataFrame(columns=self.keys)
        self.sort_keys = key
        self.start_time = 0
        self.num_warmup = 10
        self.num_iters = 101

    def get_arg_defaults(self):
        """get default arguments"""
        return self.ARG_DEFAULTS.copy()

    def get_bpe(self, dtype):
        return self.dtype2bpe_dict[dtype]

    def set_run_iters(self, input, indtype):
        """set warm iters and run iter for profiling"""
        """suggest warm iters * time1_per_iter > 100us"""

    def _setup_common_arguments(self):
        """set common arguments"""
        defaults = self.get_arg_defaults()
        self.parser.add_argument(
            "--verbose", "-v", action="store_true", help="more info"
        )
        self.parser.add_argument(
            "-i",
            "--untune_file",
            default=defaults["untune_file"],
            dest="untune_file",
            required=False,
            help="input",
        )
        self.parser.add_argument(
            "-o",
            "--tune_file",
            default=defaults["tune_file"],
            dest="tune_file",
            required=False,
            help="output: tuning result store this file",
        )
        self.parser.add_argument(
            "--mp",
            type=int,
            default=torch.cuda.device_count(),
            help="Tuning on multiple GPUs using multiple processes",
        )
        self.parser.add_argument(
            "-k",
            "--splitK",
            action="store_true",
            required=False,
            help="Use splitK kernels",
        )
        self.parser.add_argument(
            "--shape_grouped",
            action="store_true",
            default=False,
            required=False,
            help="Group all kernel candidates for the same shape onto one GPU "
            "to eliminate cross-GPU timing variance (also saves generate_data calls)",
        )
        self.parser.add_argument(
            "--sort",
            type=dtypes.str2bool,
            default=defaults.get("sort", False),
            required=False,
            help="Arranged according to the keys (True/False)",
        )
        self.parser.add_argument(
            "--errRatio",
            type=float,
            default=defaults["errRatio"],
            help="Tolerable error ratio (default 0.05). During tuning, kernels "
            "with observed error above this are rejected. During --run_config, "
            "the effective threshold per shape is max(this value, the observed "
            "errRatio stored in the tuned CSV), so kernels that were tuned with "
            "a larger observed error are not falsely flagged.",
        )
        self.parser.add_argument(
            "--batch",
            type=int,
            default=defaults["batch"],
            help="split untuned shapes to batches to tune",
        )
        self.parser.add_argument(
            "--all",
            action="store_true",
            required=False,
            help="retune all shapes in tune_file if tune file and untune file are the same, or retune shapes in untune file if tune file and untune file are different",
        )
        self.parser.add_argument(
            "-o2",
            "--profile_file",
            default=defaults["profile_file"],
            required=False,
            help=getattr(
                self, "PROFILE_HELP", "output: all tuning results stored in this file"
            ),
        )
        self.parser.add_argument(
            "--warmup",
            type=int,
            default=defaults["warmup"],
            help="warmup iters for profiling",
        )
        self.parser.add_argument(
            "--iters",
            type=int,
            default=defaults["iters"],
            help="run iters for profiling",
        )
        self.parser.add_argument(
            "--timeout",
            type=int,
            default=defaults["timeout"],
            help="per-task watchdog in seconds; a lost task (dead worker) is "
            "reaped and the pool restarted after this many seconds. Defaults "
            "generous so healthy shape groups are never falsely reaped.",
        )
        self.parser.add_argument(
            "--run_config",
            nargs="?",
            const=True,
            default=False,
            metavar="TUNED_CSV",
            help="Run production operator benchmark and exit (no tuning). "
            "If a tuned CSV path is given, read shapes and kernels from it; "
            "otherwise read shapes from -i and run with default kernels.",
        )
        self.parser.add_argument(
            "--e2e_tune",
            action="store_true",
            required=False,
            help="Run e2e tuning as an alternative to main tuning, using production-op benchmark as the indicator",
        )
        self.parser.add_argument(
            "--compare",
            action="store_true",
            required=False,
            help="Run production-op benchmark before and after tuning, print compare results, and keep a compare candidate CSV. The report compares latency (e2e us) only.",
        )
        self.parser.add_argument(
            "--update_improved",
            action="store_true",
            required=False,
            help="With --compare, update the final tuned CSV for shapes improved by at least --min_improvement_pct, or when pre-run has no valid baseline but post-run passes.",
        )
        self.parser.add_argument(
            "--min_improvement_pct",
            dest="min_improvement_pct",
            type=_improvement_pct,
            default=defaults.get("min_improvement_pct", 3.0),
            help="With --compare --update_improved, update tuned CSV only when a valid pre/post benchmark shows at least this percent improvement. Shapes with no valid pre-run baseline but passing post-run are still allowed to update.",
        )
        self.parser.add_argument(
            "--select",
            default="latency",
            help="How to pick the winner among kernels that pass errRatio. "
            "'latency' (default) keeps the lowest us. "
            "'power' (experimental; aliases: efficiency, power_efficiency) "
            "ranks by package energy (us * PPT watts), measured from the GPU PPT "
            "sysfs node (power1_input) over AITER_POWER_WINDOW_S seconds "
            "(default 0.4) while a CUDA graph of the kernel replays back to "
            "back (eager launches when it cannot be captured; the temporary "
            "rollback switch AITER_POWER_GRAPH=0 forces them), on the "
            "accurate pass only. It adds no latency "
            "bound, and the score is an isolated replay under the clock and "
            "power cap in effect, so the winner can change in another model "
            "or power-management state. AITER_SELECT does not set this; it "
            "only picks the tables dispatch loads at runtime. "
            "PPT is the whole package, so the GPU should otherwise be idle. "
            "Use --shape_grouped so every candidate for a shape is measured "
            "on the same GPU. AITER_POWER_PATH overrides the hwmon file; "
            "with more than one process it must contain {device}. "
            "Each power row records select, perf_level, power_cap_w, and "
            "sclk_max_mhz. When -o is a shipped table under aiter/configs/, "
            "a power tune writes to aiter/configs/power_configs/ instead. "
            "The fused-MoE tuner writes every surviving pair, ranked, to "
            "--profile_file (-o2). In power mode that file is "
            "<tune_file>.ranked.csv when -o2 is omitted.",
        )

    def _apply_select(self, args):
        from aiter.utility.tune_result import normalize_select

        select = normalize_select(getattr(args, "select", None))
        if select not in ("latency", "power"):
            self.parser.error(
                f"unknown --select {getattr(args, 'select', None)!r}; use latency or power"
            )
        args.select = select
        self.policy = make_policy(select)
        if select == "power":
            if not self.SUPPORTS_POWER_SELECT:
                self.parser.error(
                    f"--select power is not supported by {type(self).__name__}"
                )
            if getattr(args, "compare", False) and getattr(
                args, "update_improved", False
            ):
                self.parser.error(
                    "--compare --update_improved gates on latency only and "
                    "cannot be combined with --select power"
                )
            self._redirect_power_output(args)
        return select

    def policy_for(self, args):
        """The selection policy for this call; ``args.select`` wins when present."""
        select = getattr(args, "select", None)
        return self.policy if select is None else make_policy(select)

    def _redirect_power_output(self, args):
        """Send a power tune of a shipped table to aiter/configs/power_configs/.

        Writing power rows into a shipped latency table would make the
        model_configs/ shape merge rank one against the other. Any ``-o``
        under ``aiter/configs/``, including an explicit ``model_configs/``
        path, is redirected. A path outside that tree is left alone.
        """
        from aiter.jit.core import AITER_ROOT_DIR
        from aiter.utility.tune_result import POWER_CONFIG_DIRNAME

        tune_file = getattr(args, "tune_file", None)
        if not tune_file:
            return
        first = os.path.abspath(self.get_out_file(tune_file))
        configs_dir = os.path.abspath(os.path.join(AITER_ROOT_DIR, "aiter", "configs"))
        power_dir = os.path.join(configs_dir, POWER_CONFIG_DIRNAME)
        try:
            shipped = os.path.commonpath([first, configs_dir]) == configs_dir
        except ValueError:
            shipped = False
        if not shipped or os.path.dirname(first) == power_dir:
            return
        os.makedirs(power_dir, exist_ok=True)
        args.tune_file = os.path.join(power_dir, os.path.basename(first))
        logger.info(
            f"select=power: writing to {args.tune_file} instead of the shipped "
            f"table {first}. Load it with AITER_SELECT=power or the op's "
            "AITER_CONFIG_* variable."
        )

    def power_metrics(self, df):
        """Add ``tflops_per_w`` when both inputs exist and the column is absent.

        MoE writes the column from stage energy (``us1*watts1 + us2*watts2``)
        before this runs. Recomputing ``tflops / watts`` there would replace
        that pair formula, so an existing column is kept.
        """
        if (
            not isinstance(df, pd.DataFrame)
            or df.empty
            or "tflops_per_w" in df.columns
            or not {"tflops", "watts"} <= set(df.columns)
        ):
            return df
        import math

        def positive(value) -> float | None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            if math.isfinite(number) and number > 0:
                return number
            return None

        df = df.copy()
        tflops = pd.to_numeric(df["tflops"], errors="coerce")
        watts = pd.to_numeric(df["watts"], errors="coerce")
        per_w = []
        for tflops_f, watts_f in zip(tflops, watts):
            tflops_n = positive(tflops_f)
            watts_n = positive(watts_f)
            if tflops_n is None or watts_n is None:
                per_w.append(float("nan"))
            else:
                per_w.append(round(tflops_n / watts_n, 6))
        df["tflops_per_w"] = per_w
        return df

    def _rows_with_finite_watts(self, df):
        import math

        def finite_positive(value) -> bool:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return False
            return math.isfinite(number) and number > 0

        measured = pd.Series(False, index=df.index)
        for column in self.POWER_WATT_COLUMNS:
            if column not in df.columns:
                continue
            values = pd.to_numeric(df[column], errors="coerce")
            measured = measured | values.map(finite_positive)
        return measured

    def _stamp_power_rows(self, results, args):
        """Keep only rows whose power was measured and record their conditions.

        A shape whose watts are missing was ranked by latency. Writing it to
        ``power_configs/`` would let that latency pick override the shipped
        row under ``AITER_SELECT=power``, so it is dropped and stays untuned
        for the next power tune.
        """
        from aiter.utility.tune_result import POWER_ROW_COLUMNS, SELECT_COLUMN

        if (
            not isinstance(results, pd.DataFrame)
            or not self.policy_for(args).measures_power
        ):
            return results
        results = self.power_metrics(results)
        measured = self._rows_with_finite_watts(results)
        if not bool(measured.all()):
            keys = [k for k in self.keys if k in results.columns]
            skipped = results.loc[~measured, keys].to_dict("records")
            logger.warning(
                f"select=power: no finite package watts for {len(skipped)} "
                f"shape(s); not writing them, so they stay untuned: {skipped}"
            )
            results = results[measured]
        if results.empty:
            return results
        conditions = getattr(self, "_power_conditions", None)
        if conditions is None:
            from aiter.utility.package_power import tune_conditions

            gpu_num = torch.cuda.device_count()
            mp_num = int(getattr(args, "mp", gpu_num) or gpu_num)
            if mp_num < 1 or mp_num > gpu_num:
                mp_num = gpu_num
            conditions = tune_conditions(range(mp_num))
            self._power_conditions = conditions
            logger.info(f"select=power: tune conditions {conditions}")
        results = results.copy()
        results[SELECT_COLUMN] = "power"
        for name, value in conditions.items():
            results[name] = value
        # watts / tflops_per_w are power-tune columns. They stay off the
        # latency CSV schema, which is the column list a latency tune writes.
        power_columns = ("watts", "tflops_per_w", "power_sample") + POWER_ROW_COLUMNS
        missing = [
            c for c in power_columns if c in results.columns and c not in self.columns
        ]
        if missing:
            self.columns = list(self.columns) + missing
        return results

    def parse_args(self):
        args = self.parser.parse_args()
        if args.update_improved and not args.compare:
            self.parser.error("--update_improved requires --compare")
        self._apply_select(args)
        return args

    @abstractmethod
    def _setup_specific_arguments(self):
        """set specific arguments"""

    @abstractmethod
    def pre_process(self, args):
        """pre_process tunedf and untunedf"""

    @abstractmethod
    def tune(self, untunedf, tunedf, args):
        """tune process, return all results"""

    @abstractmethod
    def getKernelName(self, kernel_id):
        """obtain name of the kernel from its id"""

    @abstractmethod
    def calculate(self, results, inbpe=2, outbpe=2):
        """calculate TFLOPS and bandwidth"""

    @abstractmethod
    def result_to_df(self, rets):
        """transfer results to dataframe"""

    def update_config_files(self, file_path: str, merge_name: str):
        path_list = file_path.split(os.pathsep) if file_path else []
        if len(path_list) <= 1:
            return file_path
        df_list = []
        ## merge config files
        ##example: AITER_CONFIG_GEMM_A4W4="/path1:/path2"

        df_list.append(self._normalize_tuned_identity(_read_csv(path_list[0])))
        for i, path in enumerate(path_list[1:]):
            if os.path.exists(path):
                df = self._normalize_tuned_identity(_read_csv(path))
                df_list.append(df)
            else:
                print(f"path {i+1}: {path} (not exist)")

        if len(df_list) > 1:
            all_cols = list(df_list[0].columns)
            for df in df_list[1:]:
                for c in df.columns:
                    if c not in all_cols:
                        insert_before = (
                            "tflops" if "tflops" in all_cols else all_cols[-1]
                        )
                        all_cols.insert(all_cols.index(insert_before), c)
            _FILL_DEFAULTS = {"xbf16": 0, "run_1stage": 0, "ksplit": 0}
            for j in range(len(df_list)):
                for c in all_cols:
                    if c not in df_list[j].columns:
                        df_list[j][c] = _FILL_DEFAULTS.get(c, 0)
                df_list[j] = df_list[j][all_cols]
        merge_df = pd.concat(df_list, ignore_index=True) if df_list else pd.DataFrame()
        dedup_keys = self.keys
        if "_tag" in merge_df.columns:
            merge_df["_tag"] = merge_df["_tag"].fillna("")
            dedup_keys = self.keys + ["_tag"]
        merge_df = (
            self.policy.sort_frame(merge_df)
            .drop_duplicates(subset=dedup_keys, keep="first")
            .reset_index(drop=True)
        )
        pid = os.getpid()
        new_file_path = f"/tmp/{merge_name}.{pid}.csv"
        merge_df.to_csv(new_file_path, index=False)
        return new_file_path

    # Columns of an untuned shape list that name a quantization dtype.
    _QUANT_DTYPE_COLS: ClassVar[tuple[str, ...]] = ("q_dtype_a", "q_dtype_w")

    @staticmethod
    def _resolve_fp8_name(value):
        """Map a 'torch.float8_e4m3*' cell onto the arch-native e4m3 encoding.

        Only one e4m3 encoding exists per chip (gfx942 e4m3fnuz, gfx950 OCP
        e4m3fn), so a shape list naming the other one describes an unrunnable
        configuration rather than a distinct problem; left alone it aborts with
        "Unsupported dtype" or is silently skipped by the tuners that require
        q_dtype_w == dtypes.fp8.

        Resolved by name lookup rather than eval(): these cells come from CSV
        files whose path is caller-supplied, and eval() would turn the tuner
        into a code-execution sink. Anything that is not a recognised e4m3
        dtype name is returned untouched.
        """
        if not isinstance(value, str):
            return value
        name = value.strip()
        if not name.startswith("torch.float8_e4m3"):
            return value
        dtype = getattr(torch, name[len("torch.") :], None)
        if dtype is None:
            return value
        return str(dtypes.normalize_fp8_dtype(dtype))

    def _normalize_fp8_columns(self, untunedf):
        """Resolve the fp8 flavor of every quant-dtype column in a shape list.

        Applied on ingest, in the shared loader, so that every tuner family
        benefits -- a8w8, a8w8_bpreshuffle, blockscale, batched and fmoe alike.
        Normalizing here rather than at point of use also keeps the shape keys,
        the tuned rows we emit and the tuner's own tuned/untuned bookkeeping all
        agreeing on one dtype; applied late, a tuned row lands as e4m3fnuz while
        the untuned frame still says e4m3fn and the shape is reported as never
        tuned.
        """
        for col in self._QUANT_DTYPE_COLS:
            if col in untunedf.columns:
                untunedf[col] = untunedf[col].map(self._resolve_fp8_name)
        return untunedf

    def get_untuned_gemm_list(self, untuned_gemm_file):
        assert os.path.exists(
            untuned_gemm_file
        ), f"Not exist untuned file: {untuned_gemm_file}"
        untunedf = _read_csv(untuned_gemm_file)
        untunedf = self._normalize_fp8_columns(untunedf)
        filtered_df = untunedf.drop_duplicates().reset_index(drop=True)
        return filtered_df

    def get_out_file(self, tuned_file):
        """if there are multiple tuned file, then write tuning result to the first file"""
        path_list = tuned_file.split(os.pathsep) if tuned_file else []
        assert path_list, "output tuned file is empty"
        return path_list[0]

    def get_tuned_gemm_list(self, tuned_gemm_file, columns=None):
        if columns is None:
            columns = []
        all_tuned_file = self.update_config_files(tuned_gemm_file, self.name)
        if os.path.exists(all_tuned_file):
            try:
                column_order = _read_csv(all_tuned_file, nrows=0).columns.tolist()
                tunedf = _read_csv(all_tuned_file)
                tunedf = tunedf[column_order]
            except pd.errors.EmptyDataError:
                print(f"Empty tuned file: {all_tuned_file}")
                columns = self.columns if not columns else columns
                tunedf = pd.DataFrame(columns=columns)
        else:
            print(f"Not exist tuned file: {all_tuned_file}")
            columns = self.columns if not columns else columns
            tunedf = pd.DataFrame(columns=columns)
        return self._normalize_tuned_csv(tunedf)

    def _normalize_tuned_csv(self, tunedf: "pd.DataFrame") -> "pd.DataFrame":
        return self._normalize_tuned_identity(tunedf)

    def _normalize_tuned_identity(self, tunedf: "pd.DataFrame") -> "pd.DataFrame":
        """Fill missing legacy gfx values; keep explicit ones."""
        tunedf = tunedf.copy()
        if "gfx" in self.keys:
            if "gfx" not in tunedf:
                tunedf.insert(0, "gfx", pd.Series(index=tunedf.index, dtype=object))
            missing = tunedf["gfx"].isna() | tunedf["gfx"].astype(str).str.strip().eq(
                ""
            )
            if missing.any():
                if "cu_num" in tunedf:
                    tunedf.loc[missing, "gfx"] = tunedf.loc[missing, "cu_num"].map(
                        chip_info.gfx_from_cu_num
                    )
                else:
                    tunedf.loc[missing, "gfx"] = self.get_gfx()
        return tunedf

    def get_retune_gemm_list(self, args):
        """get retune gemm list from tune_file and untune_file"""
        if args.untune_file is None:
            raise ValueError("untune_file must be specified for retuning")
        if self.get_out_file(args.tune_file) == args.untune_file:
            # retune all shapes in tune_file
            self.untunedf = self.get_untuned_gemm_list(args.untune_file)
            gfx = self.get_gfx()
            cu_num = self.get_cu_num()
            if "gfx" not in self.untunedf.columns:
                self.untunedf["gfx"] = gfx
            if "cu_num" not in self.untunedf.columns:
                self.untunedf["cu_num"] = cu_num
            target_mask = (self.untunedf["gfx"] == gfx) & (
                self.untunedf["cu_num"] == cu_num
            )
            self.tunedf = self.untunedf[~target_mask]
            self.untunedf = self.untunedf[target_mask]
            self.untunedf = self.untunedf[
                self.keys + [c for c in self.input_metadata if c in self.untunedf]
            ]
        else:
            # retune shapes that are in both untune_file and tune_file
            untunedf = self.get_untuned_gemm_list(args.untune_file)
            gfx = self.get_gfx()
            cu_num = self.get_cu_num()
            if "cu_num" not in untunedf.columns:
                untunedf["gfx"] = gfx
                untunedf["cu_num"] = cu_num
            else:
                target_mask = untunedf["cu_num"] == cu_num
                if "gfx" in untunedf.columns:
                    target_mask = target_mask & (untunedf["gfx"] == gfx)
                else:
                    untunedf["gfx"] = gfx
                untunedf = untunedf[target_mask]
            self.untunedf = untunedf[
                self.keys + [c for c in self.input_metadata if c in untunedf]
            ]
            self.tunedf = self.get_tuned_gemm_list(args.tune_file)
            if "gfx" not in self.tunedf.columns and "gfx" in self.untunedf.columns:
                self.tunedf.insert(0, "gfx", gfx)

            untunedf_cols = self.keys
            mask = (
                self.tunedf[untunedf_cols]
                .apply(tuple, axis=1)
                .isin(self.untunedf[untunedf_cols].apply(tuple, axis=1))
            )
            if args.verbose:
                logger.info(f"retuning {mask.sum()} shapes")
                print(self.tunedf[mask])
            self.tunedf = self.tunedf[~mask]

    def update_tunedf(self, df_old, df_updates):
        """update tuned result to old df"""
        """ for shapes already tuned, we update the result inplace"""
        df_old = self._normalize_tuned_csv(df_old)
        if df_updates.empty:
            return df_old
        key_columns = self.keys
        from aiter.utility.tune_result import POWER_ROW_COLUMNS

        # Power columns exist only on power-tuned rows; a latency result frame
        # without them stays valid.
        optional = ("watts", "tflops_per_w", "power_sample") + POWER_ROW_COLUMNS
        missing = [
            c for c in self.columns if c in optional and c not in df_updates.columns
        ]
        if missing:
            df_updates = df_updates.assign(**{c: pd.NA for c in missing})
        df_updates = df_updates.loc[:, self.columns]
        # Backfill columns present in the new results but missing from a legacy
        # tuned CSV (for example a newly added gfx key column), so that the
        # key construction and per-column assignment below do not KeyError
        # during migration. gfx/cu_num default to the running device; any other
        # missing column defaults to NA.
        for col in df_updates.columns:
            if col not in df_old.columns:
                if col == "gfx":
                    # Keep gfx as the leading key column (canonical layout)
                    # rather than appending it at the end when migrating a
                    # legacy CSV.
                    df_old.insert(0, col, self.get_gfx())
                elif col == "cu_num":
                    df_old[col] = self.get_cu_num()
                else:
                    df_old[col] = pd.NA
        # Dedup on backfilled keys so each key updates a single old row.
        dedup_keys = key_columns + (["_tag"] if "_tag" in df_old else [])
        df_old = self._drop_superseded_rows(df_old, dedup_keys).copy()
        # Widen integer columns to object so that float/string updates don't
        # trigger a Pandas dtype-coercion error (e.g. tflops=0 stored as int64
        # cannot accept a float like 2.61).
        import numpy as np

        for col in df_old.columns:
            if col in df_updates.columns and df_old[col].dtype != df_updates[col].dtype:
                try:
                    common = np.result_type(df_old[col].dtype, df_updates[col].dtype)
                except TypeError:
                    common = object
                df_old[col] = df_old[col].astype(common)
        df_old["_tmp_key"] = df_old[key_columns].apply(tuple, axis=1)
        df_updates["_tmp_key"] = df_updates[key_columns].apply(tuple, axis=1)
        matched_keys = df_updates[df_updates["_tmp_key"].isin(df_old["_tmp_key"])][
            "_tmp_key"
        ].tolist()
        unmatched_keys = df_updates[~df_updates["_tmp_key"].isin(df_old["_tmp_key"])][
            "_tmp_key"
        ].tolist()
        for key in matched_keys:
            old_idx = df_old.index[df_old["_tmp_key"] == key][0]
            update_row = df_updates.loc[df_updates["_tmp_key"] == key].iloc[0]
            # Assign by column name so migrated legacy CSVs with newly inserted
            # columns (for example gfx) do not corrupt rows by positional shift.
            df_old.loc[old_idx, df_updates.columns] = update_row
        if unmatched_keys:
            unmatched_rows = df_updates[
                df_updates["_tmp_key"].isin(unmatched_keys)
            ].copy()
            df_old = pd.concat([df_old, unmatched_rows], ignore_index=True)
        df_old.drop("_tmp_key", axis=1, inplace=True)
        df_updates.drop("_tmp_key", axis=1, inplace=True)
        return df_old

    def sortResults(self, tune_file, issorted, values):
        if not os.path.exists(tune_file):
            return
        try:
            tunedf = self._normalize_tuned_csv(_read_csv(tune_file))
        except pd.errors.EmptyDataError:
            return
        # Migrate legacy tuned files lacking a gfx column so the gfx-aware
        # dedup/sort keys below do not KeyError; keep gfx as the leading column.
        if "gfx" in self.keys and "gfx" not in tunedf.columns:
            tunedf.insert(0, "gfx", self.get_gfx())
        if issorted:
            tunedf = tunedf.sort_values(by=values)
        dedup_keys = self.keys
        if "_tag" in tunedf.columns:
            tunedf["_tag"] = tunedf["_tag"].fillna("")
            dedup_keys = self.keys + ["_tag"]
        tunedf = self._drop_superseded_rows(tunedf, dedup_keys)
        _write_csv_atomic(tunedf, tune_file, index=False)

    def _sort_output(self, args, output_file):
        """Sort ``output_file``, unless the run cannot have changed it. A
        ``--compare`` run without ``--update_improved`` writes its results to a
        candidate file, so the shipped table stays as it is."""
        if getattr(args, "compare", False) and not getattr(
            args, "update_improved", False
        ):
            return
        self.sortResults(output_file, args.sort, self.sort_keys)

    def _drop_superseded_rows(
        self, tunedf: "pd.DataFrame", dedup_keys: "list[str]"
    ) -> "pd.DataFrame":
        """Drop duplicate-key rows that a later row supersedes."""
        return tunedf.drop_duplicates(subset=dedup_keys, keep="last")

    def _names_kernel(self, tunedf: "pd.DataFrame") -> "pd.Series":
        """Rows naming a kernel in KERNEL_NAME_COLUMNS, even without a timing."""
        names = [c for c in self.KERNEL_NAME_COLUMNS if c in tunedf]
        kernels = tunedf[names].fillna("").astype(str)
        return kernels.apply(lambda c: c.str.strip().ne("")).any(axis=1)

    def _already_tuned_mask(
        self, dedup_cols: "list[str]", tuned: "pd.DataFrame | None" = None
    ) -> "pd.Series":
        """Untuned rows matching a tuned row (self.tunedf by default) on dedup_cols."""
        if tuned is None:
            tuned = self.tunedf
        if self.KERNEL_NAME_COLUMNS:
            tuned = tuned[self._names_kernel(tuned)]
        return (
            self.untunedf[dedup_cols]
            .apply(tuple, axis=1)
            .isin(tuned[dedup_cols].apply(tuple, axis=1))
        )

    def _apply_tag_rule(self, tunedf: "pd.DataFrame") -> "pd.DataFrame":
        """Drop the tagged rows TAG_ROWS_DROPPED names."""
        rule = self.TAG_ROWS_DROPPED
        if rule not in ("none", "fallback", "all"):
            raise ValueError(f"unknown TAG_ROWS_DROPPED: {rule!r}")
        if rule == "none" or "_tag" not in tunedf:
            return tunedf
        if rule == "all":
            return tunedf[tunedf["_tag"].fillna("") == ""].drop(columns=["_tag"])
        tags = tunedf["_tag"].fillna("").astype(str).str.strip()
        return tunedf[tags.ne("flydsl_fallback")]

    def get_cu_num(self):
        gpu = torch.cuda.current_device()
        device_properties = torch.cuda.get_device_properties(gpu)
        cu_num = device_properties.multi_processor_count
        return cu_num

    def get_gfx(self):
        return chip_info.get_gfx_runtime()

    def post_process(self, rets, args, topk=-1, fast_mode=False):
        """post process, post process all results to return topk results"""
        from aiter.utility.tune_result import TuneResult

        rets = list(rets)
        policy = self.policy_for(args)
        if args.profile_file != "":
            if args.verbose:
                logger.info(f"saving profile to {args.profile_file}")
            profile_rets = sorted(rets, key=itemgetter(0))
            profiledf = self.power_metrics(
                policy.attach_columns(self.result_to_df(profile_rets), profile_rets)
            )
            if os.path.exists(args.profile_file):
                old_df = _read_csv(args.profile_file)
            else:
                old_df = pd.DataFrame(columns=self.columns)
            profiledf = pd.concat([old_df, profiledf], ignore_index=True)
            profiledf.to_csv(args.profile_file, index=False, na_rep="Null")

        if fast_mode or topk == -1:
            return rets
        from collections import defaultdict

        grouped_rets = defaultdict(list)
        bestConfigs = []

        for el in rets:
            info, us, max_err_ratio = el
            watts = getattr(el, "watts", float("nan"))
            sample = getattr(el, "power_sample", "")
            grouped_rets[info[0]].append((info[1:], us, max_err_ratio, watts, sample))

        grouped_results = list(grouped_rets.items())

        for info_key, time_list in grouped_results:
            tol_err_ratio = args.errRatio
            # Drop invalid candidates before sorting: a NaN timing makes every
            # comparison False, so sorting first leaves the list out of order.
            valid_time = [
                (info_ex, us, max_err_ratio, watts, sample)
                for info_ex, us, max_err_ratio, watts, sample in time_list
                if max_err_ratio <= tol_err_ratio and math.isfinite(us) and us > 0
            ]
            filtered_time = [
                (info_ex, round(us, 4), max_err_ratio, watts, sample)
                for info_ex, us, max_err_ratio, watts, sample in sorted(
                    valid_time, key=lambda x: policy.rank(x[1], x[3], x[4])
                )
            ]
            if len(filtered_time) == 0:
                logger.error(
                    f"error: no valid candidate found for {info_key}, please check the result or errRatio in all result file running with --profile_file"
                )

            effective_topk = min(topk, len(filtered_time))
            if effective_topk < topk:
                print(f"choose {effective_topk} kernels")
            self.topk = effective_topk
            best_config = [
                TuneResult((info_key, *info_ex), us, max_err_ratio, watts, sample)
                for info_ex, us, max_err_ratio, watts, sample in filtered_time[
                    0:effective_topk
                ]
            ]
            if not best_config:
                logger.info(f"No kernel can be used for {info_key}")
                best_config = [
                    TuneResult((info_key, *time_list[0][0]), self.INVALID_TIME, 1.0)
                ]
            bestConfigs.extend(best_config)
        resultdf = policy.attach_columns(self.result_to_df(bestConfigs), bestConfigs)
        return resultdf

    def _summary_shape_keys(self) -> "list[str]":
        return self.keys

    def tune_summary(self, status):
        """Summary of tuning results"""
        logger.info("============= Tuning results Summary: ==============")
        tuning_time = round(time.time() - self.tune_start_time, 4)
        tunedf = pd.concat([self.success, self.failed])
        logger.info(
            f"Tuning {status}. tune {len(tunedf)} shapes, total tuning time is {tuning_time} seconds"
        )
        logger.info("Successfully tuned shapes:")
        if not self.success.empty:
            print(self.success, flush=True)
        logger.info("Failed shapes:")
        print(self.failed, flush=True)

        # Match on shape keys only; input-only columns are not persisted.
        keys = self._summary_shape_keys()
        requested = self.untunedf[keys].copy()
        tunedf_subset = tunedf[keys].astype(requested.dtypes)
        for column in requested.select_dtypes(include="object"):
            requested[column] = requested[column].map(str)
            tunedf_subset[column] = tunedf_subset[column].map(str)
        mask = requested.apply(tuple, axis=1).isin(tunedf_subset.apply(tuple, axis=1))
        self.remain_untuned = self.untunedf[~mask]

        if not self.remain_untuned.empty:
            logger.info("untuned shapes:")
            print(self.remain_untuned)
        if not self.remain_untuned.empty or not self.failed.empty:
            logger.error(
                "\033[91m[Tuning not Finished]\033[0m some shapes are not tuned or all failed, please check the result file or tune with --profile_file to get more details"
            )
            sys.exit(1)

    @abstractmethod
    def result_to_csv(self, results, file, concat=False):
        """write result to csv file, all means concat all results to file"""

    def update_tflops_bw(self, tune_file):
        """update tflops and bw from old tune_file"""

    # Fresh-process dispatch verification (aiter/utility/dispatch_verification.py):
    # a family opts in by naming the module that runs run_selection_probe.
    SELECTION_PROBE_MODULE: ClassVar[str | None] = None
    SELECTION_FAMILY: ClassVar[str | None] = None
    # --compare also times auto-select (the shape with no row) for shapes that
    # have a row, and removes a row auto-select beats.
    COMPARE_AUTOSELECT: ClassVar[bool] = False
    _substituted_config: str | None = None
    # The tuned table that ``_substituted_config`` stands in for in a compare
    # run: the ``-o`` table. A probe must not read it next to its own copy.
    _replaced_table: str | None = None
    _probe_copy_dir: str | None = None
    _probe_copies: dict[str, str] | None = None

    def lookup_key(self, row) -> tuple:
        """The key a tuned row is found by. Override to canonicalize."""
        return tuple(_key_text(row[key]) for key in self.keys)

    def stale_reason(self, row) -> str:
        """Why dispatch no longer honours a tuned row, or "" if it does. A
        stale row does not count as tuned, so a plain run retunes its shape."""
        return ""

    def current_rows(self, tunedf):
        """``tunedf`` without the rows ``stale_reason`` rejects."""
        if tunedf is None or tunedf.empty:
            return tunedf
        reasons = [self.stale_reason(row) for _, row in tunedf.iterrows()]
        for (_, row), reason in zip(tunedf.iterrows(), reasons):
            if reason:
                logger.warning(
                    f"tuned row for {self.lookup_key(row)} is stale, retuning: {reason}"
                )
        return tunedf[[not reason for reason in reasons]]

    def expected_selection(self, row) -> dict[str, Any] | None:
        """What a fresh process must record for ``row``; None verifies only
        that the operator runs correctly, as ``unchecked``."""
        return None

    def verify_dispatch(self, row, config_file, args):
        """Run ``row`` with ``config_file`` in a fresh process and time it,
        checking it dispatches as ``expected_selection`` says when that names
        a selection; None keeps the caller's config."""
        if self.SELECTION_PROBE_MODULE is None:
            raise NotImplementedError(f"{self.name} has no selection probe")
        probe_row = {
            str(key): value.item() if hasattr(value, "item") else value
            for key, value in row.items()
            if pd.notna(value)
        }
        expected = self.expected_selection(row)
        mismatch = self._hardware_mismatch(probe_row)
        if mismatch:
            return dispatch_verification.DispatchVerification(
                "failed", expected, [], None, mismatch, 0.0
            )
        return dispatch_verification.verify_dispatch(
            family=self.SELECTION_FAMILY or self.name,
            probe_module=self.SELECTION_PROBE_MODULE,
            row=probe_row,
            expected=expected,
            config_env=self.get_arg_defaults().get("config_env_name"),
            config_file=self._with_model_configs(config_file),
            warmup=args.warmup,
            iters=args.iters,
            timeout=args.timeout,
            repository_root=_REPOSITORY_ROOT,
            err_limit=self._get_run_config_err_ratio_limit(row, args),
        )

    def table_name(self) -> str:
        """The tuned table this run serves, as ``model_config_files`` names it.
        A tuner that serves more than one table overrides this."""
        default = self.get_arg_defaults().get("tune_file", "")
        return os.path.splitext(os.path.basename(default))[0]

    def _probe_copy(self, path):
        """A temporary copy of ``path``. The loader rewrites a source file to
        remove duplicate shapes. A probe reads copies, so it cannot change a
        source table."""
        if self._probe_copies is None:
            self._probe_copies = {}
        key = os.path.realpath(path)
        if key not in self._probe_copies:
            if self._probe_copy_dir is None:
                self._probe_copy_dir = tempfile.mkdtemp(prefix="aiter-probe-")
            copy = os.path.join(self._probe_copy_dir, os.path.basename(path))
            shutil.copyfile(path, copy)
            self._probe_copies[key] = copy
        return self._probe_copies[key]

    def _drop_probe_copies(self):
        if self._probe_copy_dir is not None:
            shutil.rmtree(self._probe_copy_dir, ignore_errors=True)
        self._probe_copy_dir = None
        self._probe_copies = None

    def _with_model_configs(self, config_file):
        """``config_file`` plus the model_configs CSVs serving merges with the
        family's default table, so a duplicate shape fails here as it would
        there. Only a table the tuner wrote and times itself stands in for the
        default table; a file the user names, in the config variable or with
        ``--run_config``, is read as given, as serving reads it.

        A compare run gives the probe copies of the source tables and never a
        source table. The candidate replaces the ``-o`` table. The loader
        removes duplicate shapes from the files it reads, so a copy takes that
        cleanup and a source table never changes."""
        name = self.table_name()
        if not config_file or not name or config_file != self._substituted_config:
            return config_file
        sources = {os.path.realpath(p): p for p in model_config_files(name)}
        own = os.path.realpath(config_file)
        replaced = self._replaced_table and os.path.realpath(self._replaced_table)
        extra = [
            self._probe_copy(path)
            for real, path in sources.items()
            if real not in (own, replaced)
        ]
        head = (
            self._probe_copy(config_file)
            if own in sources or own == replaced
            else config_file
        )
        return os.pathsep.join([head, *extra])

    def _live_hardware(self):
        return {
            "gfx": self.get_gfx,
            "cu_num": self.get_cu_num,
        }

    def _rows_for_this_gpu(self, tunedf):
        """``tunedf``'s rows keyed on this GPU, on every field ``_live_hardware``
        names that the table has."""
        for field, resolve in self._live_hardware().items():
            if field in tunedf.columns:
                live = _key_text(resolve())
                tunedf = tunedf[tunedf[field].map(_key_text) == live]
        return tunedf

    def _hardware_mismatch(self, row) -> str:
        """Why ``row`` cannot be verified here, or "": the child keys on its own
        device, as serving does, so a row keyed on other hardware would miss."""
        for field, resolve in self._live_hardware().items():
            value = row.get(field)
            if value is None or str(value).strip() == "":
                continue
            live = resolve()
            if _key_text(value).lower() != _key_text(live).lower():
                return f"row is keyed on {field}={value}, this GPU is {live}"
        return ""

    def run_config(self, args):
        """Run the production operator for each shape in the untuned CSV.
        Subclasses should override this to call the actual production operator.
        Returns a list of dicts: [{"shape": str, "us": float, "status": "ok"/"error"}]
        A family with a selection probe gets this for free: each shape runs in
        a fresh process; when ``expected_selection`` names a selection for the
        config file's row, the process must dispatch it (``selection``
        records what it dispatched).
        """
        if self.SELECTION_PROBE_MODULE is None:
            logger.info(
                f"run_config not implemented for {self.name}, skipping benchmark"
            )
            return []
        env_name = self.get_arg_defaults().get("config_env_name")
        config_file = os.environ.get(env_name) if env_name else None
        tuned_rows = {}
        if config_file:
            tunedf = self.get_tuned_gemm_list(self._with_model_configs(config_file))
            if set(self.keys) <= set(tunedf.columns):
                tuned_rows = {self.lookup_key(r): r for _, r in tunedf.iterrows()}
        results = []
        unchecked_rows = 0
        for _, shape in self.untunedf.iterrows():
            row = tuned_rows.get(self.lookup_key(shape), shape)
            stale = self.stale_reason(row) if row is not shape else ""
            verification = (
                None if stale else self.verify_dispatch(row, config_file, args)
            )
            passed = verification is not None and verification.status in (
                "verified",
                "unchecked",
            )
            if (
                row is not shape
                and verification is not None
                and verification.status == "unchecked"
            ):
                unchecked_rows += 1
            if stale:
                code, status = "stale", f"error: stale: {stale}"
            elif passed:
                code, status = verification.status, "ok"
            elif verification.status == "mismatch":
                code, status = "mismatch", f"mismatch: {verification.detail}"
            else:
                code = verification.status
                status = f"error: {code}: {verification.detail}"
            results.append(
                {
                    "shape": str(tuple(shape[key] for key in self.keys)),
                    "e2e_us": verification.latency_us if passed else -1,
                    "status": status,
                    "code": code,
                    "selection": "; ".join(
                        ",".join(f"{k}={v}" for k, v in sorted(observed.items()))
                        for observed in (verification.observed if verification else [])
                    ),
                }
            )
        if unchecked_rows:
            logger.warning(
                f"{self.SELECTION_FAMILY or self.name}: {unchecked_rows} tuned "
                "row(s) ran correctly but no selection was checked "
                "(expected_selection returned None)"
            )
        return results

    def _clear_op_caches(self):
        """Clear operator-specific config caches. Subclasses should override this
        to clear only their own caches."""

    def _set_config_env_for_run_config(self, args, config_file=None):
        """Set the config env var to point to a tuned config file, clear caches,
        and enable AITER_REBUILD so that run_config rebuilds with new configs.
        *config_file* overrides the default (``-o`` / ``args.tune_file``).
        """
        defaults = self.get_arg_defaults()
        env_name = defaults.get("config_env_name")
        if not env_name:
            # Must return a 2-tuple: callers always unpack into old_val, old_rebuild.
            return None, None
        output_file = config_file if config_file else self.get_out_file(args.tune_file)
        old_val = os.environ.get(env_name)
        os.environ[env_name] = output_file
        logger.info(f"Setting {env_name}={output_file} for benchmark")
        # Clear operator-specific config caches
        self._clear_op_caches()
        # Enable AITER_REBUILD (level 2: rm .so only, keep build cache for faster rebuild)
        # and clear module caches so operators rebuild with new config
        from aiter.jit import core as jit_core

        old_rebuild = jit_core.AITER_REBUILD
        jit_core.AITER_REBUILD = 2
        jit_core.get_module.cache_clear()
        # Reset rebuilded_list so all modules get rebuilt on next call
        jit_core.rebuilded_list = ["module_aiter_enum"]
        # Clear loaded modules dict (use getattr to avoid Python name mangling of __ prefix in class methods)
        mds = getattr(jit_core, "__mds", None)
        if mds is not None:
            mds.clear()
        # Clear get_config_file lru_cache so it re-reads the env var
        jit_core.AITER_CONFIGS.get_config_file.cache_clear()
        return old_val, old_rebuild

    def _restore_config_env(self, env_name, old_val, old_rebuild=0):
        """Restore the config env var and AITER_REBUILD to original values."""
        self._substituted_config = None
        self._drop_probe_copies()
        if env_name is None:
            return
        if old_val is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = old_val
        try:
            from aiter.jit import core as jit_core

            jit_core.AITER_REBUILD = old_rebuild
        except ImportError:
            pass

    def _emit_report_lines(self, lines, report_file=None):
        if report_file:
            with open(report_file, "a") as f:
                f.write("\n".join(lines) + "\n")
            return
        for line in lines:
            print(line, flush=True)

    def _split_benchmark_status(self, status):
        status = "" if status is None else str(status)
        if status == "ok":
            return "OK", ""
        if status.startswith("error:"):
            return "ERROR", status[len("error:") :].strip()
        if status.startswith("mismatch"):
            detail = status[len("mismatch") :].lstrip(":").strip()
            return "MISMATCH", detail or "output mismatch vs reference"
        if not status:
            return "UNKNOWN", ""
        return status.upper(), ""

    def _failed_rows(self, results) -> int:
        """How many rows the table shows as ERROR or MISMATCH."""
        return sum(
            self._split_benchmark_status(result.get("status"))[0]
            in ("ERROR", "MISMATCH")
            for result in results
        )

    def _report_run_config(self, results) -> int:
        """Print one ``RUN_CONFIG_RESULT {json}`` line and return how many rows
        failed. ``counts`` has one entry per typed status (``verified``,
        ``unchecked``, ``wrong_selection``, ``mismatch``, ``failed``, ``stale``,
        or ``ok`` from a family without a probe). A failed row is one the table
        shows as ERROR or MISMATCH."""
        counts: dict[str, int] = {}
        failures = []
        for result in results:
            summary, detail = self._split_benchmark_status(result.get("status"))
            code = result.get("code") or {"ERROR": "failed"}.get(
                summary, summary.lower()
            )
            counts[code] = counts.get(code, 0) + 1
            if summary in ("ERROR", "MISMATCH"):
                failures.append(
                    {
                        "shape": result.get("shape", ""),
                        "code": code,
                        "detail": detail[:500],
                    }
                )
        print(
            RUN_CONFIG_RESULT_PREFIX
            + json.dumps({"counts": counts, "failures": failures}, sort_keys=True),
            flush=True,
        )
        return len(failures)

    # Margin added to CSV observed errRatio to absorb seed/run-to-run variance.
    _ERR_RATIO_MARGIN = 0.05

    def _get_run_config_err_ratio_limit(self, row, args):
        """Return ``(threshold, desc)`` for run_config pass/fail.

        Threshold = max(--errRatio, csv_observed_errRatio + margin).

        Tuned CSVs store the observed error ratio at tuning time, which may
        have been measured with a different random seed. Adding a small margin
        (0.05) absorbs the run-to-run variance so that run_config does
        not falsely flag kernels whose error fluctuates slightly across seeds.
        """
        default_limit = float(
            getattr(args, "errRatio", self.ARG_DEFAULTS.get("errRatio", 0.05))
        )
        default_desc = f"--errRatio={default_limit:.6g}"
        if row is None or not hasattr(row, "get"):
            return default_limit, default_desc

        csv_label = None
        csv_value = None
        for column in ("errRatio", "err_ratio", "err"):
            value = row.get(column, None)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            if not pd.notna(value):
                continue
            try:
                csv_value = float(value)
            except (TypeError, ValueError):
                continue
            csv_label = f"csv {column}"
            break

        if csv_value is None:
            stage_limits = []
            for column in ("err1", "err2"):
                value = row.get(column, None)
                if value is None or (isinstance(value, str) and not value.strip()):
                    continue
                if not pd.notna(value):
                    continue
                try:
                    stage_limits.append(float(value))
                except (TypeError, ValueError):
                    continue
            if stage_limits:
                csv_value = max(stage_limits)
                csv_label = "csv max(err1,err2)"

        if csv_value is None:
            return default_limit, default_desc

        csv_with_margin = csv_value + self._ERR_RATIO_MARGIN
        csv_part = f"{csv_label}={csv_value:.6g}+{self._ERR_RATIO_MARGIN:.0%}margin"
        if csv_with_margin > default_limit:
            return csv_with_margin, f"{csv_part}={csv_with_margin:.6g}"
        return default_limit, f"{default_desc}, {csv_part} baseline"

    def _format_benchmark_keys(self, row):
        parts = []
        for key in self.keys:
            value = row.get(key, "")
            parts.append(f"{key}={value}")
        return "keys: " + ", ".join(parts)

    def _emit_repro_csv(self, failed_repros, report_file=None):
        """Emit a copy-pasteable CSV block for reproducing failed shapes."""
        if not failed_repros:
            return
        untuned_keys = [k for k in self.keys if k != "cu_num"]
        csv_header = ",".join(untuned_keys)
        lines = [
            "",
            f"============= Repro CSV ({len(failed_repros)} failed shapes) =============",
            "Copy the lines below into a CSV file to reproduce:",
            csv_header,
        ]
        for kd in failed_repros:
            lines.append(",".join(str(kd.get(k, "")) for k in untuned_keys))
        self._emit_report_lines(lines, report_file)

    def _get_benchmark_e2e_us(self, row, suffix=""):
        return getattr(row, f"benchmark_e2e_us{suffix}", -1)

    def _get_benchmark_kernel_us(self, row, suffix=""):
        return getattr(row, f"benchmark_kernel_us{suffix}", None)

    def _print_benchmark_results(
        self, label, results, report_file=None, shapes_df=None
    ):
        """Print benchmark results to stdout or append them to a report file."""
        if not results:
            self._emit_report_lines([f"{label}: no results"], report_file)
            return
        results_df = self._benchmark_results_to_df(results, shapes_df=shapes_df)
        lines = [f"============= {label} Benchmark Results ============="]
        has_kernel_us = (
            not results_df.empty
            and "benchmark_kernel_us" in results_df.columns
            and results_df["benchmark_kernel_us"].notna().any()
        )
        if has_kernel_us:
            header = (
                f"{'Shape':<40} | {'Kernel(us)':>10} | {'E2E(us)':>10} | {'Status':>8}"
            )
        else:
            header = f"{'Shape':<40} | {'E2E(us)':>10} | {'Status':>8}"
        lines.append(header)
        lines.append("-" * len(header))
        failed_repros = []
        if results_df.empty:
            for idx, r in enumerate(results):
                shape_str = r.get("shape", "unknown")
                e2e_us = r.get("e2e_us", -1)
                status = r.get("status", "unknown")
                status_summary, status_detail = self._split_benchmark_status(status)
                e2e_str = f"{e2e_us:.2f}" if e2e_us > 0 else "N/A"
                lines.append(f"{shape_str:<40} | {e2e_str:>10} | {status_summary:>8}")
                if status_detail:
                    lines.append(f"reason: {status_detail}")
                if status_summary in ("ERROR", "MISMATCH"):
                    if shapes_df is not None and idx < len(shapes_df):
                        key_dict = {
                            k: shapes_df.iloc[idx].get(k, "") for k in self.keys
                        }
                    elif self.untunedf is not None and idx < len(self.untunedf):
                        key_dict = {
                            k: self.untunedf.iloc[idx].get(k, "") for k in self.keys
                        }
                    else:
                        key_dict = {}
                    if key_dict:
                        failed_repros.append(key_dict)
            self._emit_report_lines(lines, report_file)
            self._emit_repro_csv(failed_repros, report_file)
            return
        for row in results_df.itertuples(index=False):
            shape_str = getattr(row, "shape", "unknown")
            e2e_us = self._get_benchmark_e2e_us(row)
            kernel_us = self._get_benchmark_kernel_us(row)
            status = getattr(row, "benchmark_status", "unknown")
            status_summary, status_detail = self._split_benchmark_status(status)
            e2e_str = f"{e2e_us:.2f}" if e2e_us > 0 else "N/A"
            if has_kernel_us:
                kernel_str = (
                    f"{kernel_us:.2f}"
                    if kernel_us is not None and pd.notna(kernel_us) and kernel_us > 0
                    else "N/A"
                )
                lines.append(
                    f"{shape_str:<40} | {kernel_str:>10} | {e2e_str:>10} | {status_summary:>8}"
                )
            else:
                lines.append(f"{shape_str:<40} | {e2e_str:>10} | {status_summary:>8}")
            key_dict = {key: getattr(row, key, "") for key in self.keys}
            lines.append(self._format_benchmark_keys(key_dict))
            if row.benchmark_selection:
                lines.append(f"selection: {row.benchmark_selection}")
            if status_detail:
                lines.append(f"reason: {status_detail}")
            if status_summary in ("ERROR", "MISMATCH"):
                failed_repros.append(key_dict)
        self._emit_report_lines(lines, report_file)
        self._emit_repro_csv(failed_repros, report_file)

    def _print_comparison(self, pre_results, post_results, report_file=None):
        """Print comparison to stdout or append it to a report file."""
        if not pre_results or not post_results:
            self._emit_report_lines(
                ["Cannot print comparison: missing pre or post results"],
                report_file,
            )
            return
        pre_df = self._benchmark_results_to_df(pre_results)
        post_df = self._benchmark_results_to_df(post_results)
        if pre_df.empty or post_df.empty:
            self._emit_report_lines(
                ["Cannot print comparison: missing comparable benchmark rows"],
                report_file,
            )
            return
        comparison_df = pre_df.merge(
            post_df,
            on=self.keys,
            how="outer",
            suffixes=("_pre", "_post"),
        )
        comparison_df["shape"] = comparison_df["shape_pre"]
        missing_shape_mask = comparison_df["shape"].isna() | (
            comparison_df["shape"] == ""
        )
        comparison_df.loc[missing_shape_mask, "shape"] = comparison_df.loc[
            missing_shape_mask, "shape_post"
        ]
        lines = ["============= Tune Performance Comparison ============="]
        header = f"{'Shape':<40} | {'Pre-E2E(us)':>13} | {'Post-E2E(us)':>14} | {'Speedup':>8} | {'Status':>8}"
        lines.append(header)
        lines.append("-" * len(header))
        compare_failed_repros = []
        for row in comparison_df.itertuples(index=False):
            shape = getattr(row, "shape", "unknown")
            pre_us = self._get_benchmark_e2e_us(row, "_pre")
            post_us = self._get_benchmark_e2e_us(row, "_post")
            post_status = getattr(row, "benchmark_status_post", "error")
            if pd.isna(post_status):
                pre_str = f"{pre_us:.2f}" if pd.notna(pre_us) and pre_us > 0 else "N/A"
                lines.append(
                    f"{shape:<40} | {pre_str:>13} | {'N/A':>14} | {'N/A':>8} | {'MISS':>8}",
                )
                lines.append(
                    self._format_benchmark_keys(
                        {key: getattr(row, key, "") for key in self.keys}
                    )
                )
                continue
            status_summary, status_detail = self._split_benchmark_status(post_status)
            if pre_us > 0 and post_us > 0:
                speedup = pre_us / post_us
                speedup_str = f"{speedup:.2f}x"
            else:
                speedup_str = "N/A"
            pre_str = f"{pre_us:.2f}" if pre_us > 0 else "N/A"
            post_str = f"{post_us:.2f}" if post_us > 0 else "N/A"
            lines.append(
                f"{shape:<40} | {pre_str:>13} | {post_str:>14} | {speedup_str:>8} | {status_summary:>8}"
            )
            key_dict = {key: getattr(row, key, "") for key in self.keys}
            lines.append(self._format_benchmark_keys(key_dict))
            if status_detail:
                lines.append(f"reason: {status_detail}")
            if status_summary in ("ERROR", "MISMATCH"):
                compare_failed_repros.append(key_dict)
        self._emit_report_lines(lines, report_file)
        self._emit_repro_csv(compare_failed_repros, report_file)

    def _benchmark_results_to_df(self, results, shapes_df=None):
        columns = self.keys + [
            "shape",
            "benchmark_status",
            "benchmark_kernel_us",
            "benchmark_e2e_us",
            "benchmark_selection",
        ]
        if shapes_df is None:
            shapes_df = self.untunedf
        if shapes_df is None or len(shapes_df) == 0 or not results:
            return pd.DataFrame(columns=columns)

        shapes_df = shapes_df[self.keys].reset_index(drop=True)
        limit = min(len(shapes_df), len(results))
        if len(shapes_df) != len(results):
            logger.warning(
                f"benchmark results count mismatch in {self.name}: "
                f"{len(results)} results for {len(shapes_df)} shapes; matching by row order"
            )

        rows = []
        for idx in range(limit):
            bench = results[idx] or {}
            row = shapes_df.iloc[idx].to_dict()
            row["shape"] = bench.get("shape", "")
            row["benchmark_status"] = bench.get("status", "unknown")
            row["benchmark_kernel_us"] = bench.get("kernel_us", None)
            row["benchmark_e2e_us"] = bench.get("e2e_us", -1)
            row["benchmark_selection"] = bench.get("selection", "")
            rows.append(row)
        return pd.DataFrame(rows, columns=columns)

    def _build_compare_update_plan(
        self,
        pre_results,
        post_results,
        threshold_percent,
        shapes_df=None,
        autoselect_results=None,
        autoselect_shapes=None,
    ):
        """Per shape, whether the candidate row replaces the tuned one.

        With auto-select timings (shapes that have a tuned row, run with
        no row), a candidate must also beat auto-select by the bar, and the
        tuned row is removed when auto-select beats it (or it failed) and
        the candidate does not beat auto-select.
        """
        pre_df = self._benchmark_results_to_df(pre_results, shapes_df=shapes_df)
        post_df = self._benchmark_results_to_df(post_results, shapes_df=shapes_df)
        columns = self.keys + [
            "shape",
            "pre_us",
            "post_us",
            "pre_status",
            "post_status",
            "improvement_pct",
            "update",
            "update_reason",
        ]
        if pre_df.empty or post_df.empty:
            return pd.DataFrame(columns=columns)

        comparison = pre_df.merge(
            post_df,
            on=self.keys,
            how="outer",
            suffixes=("_pre", "_post"),
        )
        comparison["shape"] = comparison["shape_pre"]
        missing_shape_mask = comparison["shape"].isna() | (comparison["shape"] == "")
        comparison.loc[missing_shape_mask, "shape"] = comparison.loc[
            missing_shape_mask, "shape_post"
        ]
        comparison["pre_us"] = comparison["benchmark_e2e_us_pre"]
        comparison["post_us"] = comparison["benchmark_e2e_us_post"]
        comparison["pre_status"] = comparison["benchmark_status_pre"]
        comparison["post_status"] = comparison["benchmark_status_post"]

        valid = (
            (comparison["pre_status"] == "ok")
            & (comparison["post_status"] == "ok")
            & (comparison["pre_us"] > 0)
            & (comparison["post_us"] > 0)
        )
        no_baseline = (
            (comparison["post_status"] == "ok")
            & (comparison["post_us"] > 0)
            & ~((comparison["pre_status"] == "ok") & (comparison["pre_us"] > 0))
        )
        comparison["improvement_pct"] = (
            (comparison["pre_us"] - comparison["post_us"])
            / comparison["pre_us"]
            * 100.0
        )
        comparison.loc[~valid, "improvement_pct"] = float("nan")
        comparison["update_reason"] = "skip"
        comparison.loc[
            valid & (comparison["improvement_pct"] >= threshold_percent),
            "update_reason",
        ] = "threshold_met"
        comparison.loc[no_baseline, "update_reason"] = "no_baseline"
        if autoselect_results is not None:
            auto_df = self._benchmark_results_to_df(
                autoselect_results, shapes_df=autoselect_shapes
            ).rename(
                columns={
                    "benchmark_e2e_us": "autoselect_us",
                    "benchmark_status": "autoselect_status",
                }
            )
            comparison = comparison.merge(
                auto_df[[*self.keys, "autoselect_us", "autoselect_status"]],
                on=self.keys,
                how="left",
            )
            columns += ["autoselect_us", "autoselect_status"]

            def beats(baseline_ok, baseline_us, candidate_us):
                if not baseline_ok:
                    return True
                margin = (baseline_us - candidate_us) / baseline_us * 100.0
                return margin >= threshold_percent

            pre_ok = (comparison["pre_status"] == "ok") & (comparison["pre_us"] > 0)
            post_ok = (comparison["post_status"] == "ok") & (comparison["post_us"] > 0)
            auto_ok = (comparison["autoselect_status"] == "ok") & (
                comparison["autoselect_us"] > 0
            )
            for i in comparison.index[auto_ok]:
                auto_us = comparison.at[i, "autoselect_us"]
                if post_ok[i] and beats(True, auto_us, comparison.at[i, "post_us"]):
                    continue
                if beats(pre_ok[i], comparison.at[i, "pre_us"], auto_us):
                    comparison.at[i, "update_reason"] = "autoselect"
                else:
                    comparison.at[i, "update_reason"] = "skip"
        comparison["update"] = comparison["update_reason"] != "skip"
        return comparison[columns]

    def _print_compare_update_plan(
        self,
        comparison,
        threshold_percent,
        tuned_file=None,
        report_file=None,
        apply_updates=True,
    ):
        if comparison is None or comparison.empty:
            self._emit_report_lines(
                ["Compare-gated CSV update skipped: no comparable benchmark rows"],
                report_file,
            )
            return

        # Count actions
        update_count = len(comparison[comparison["update_reason"] == "threshold_met"])
        no_baseline_count = len(
            comparison[comparison["update_reason"] == "no_baseline"]
        )
        removed_count = len(comparison[comparison["update_reason"] == "autoselect"])
        skip_count = len(comparison[comparison["update_reason"] == "skip"])
        total = len(comparison)

        target_desc = tuned_file if tuned_file else "tuned csv"
        verb = "Updated" if apply_updates else "Would update"

        lines = [
            "============= Compare Report =============",
            "Comparison is latency only (pre_us / post_us).",
            (
                f"Total shapes: {total} | {verb}: {total - skip_count} "
                f"(improved: {update_count}, new: {no_baseline_count}"
                + (f", removed: {removed_count}" if removed_count else "")
                + f") | Skipped: {skip_count}"
            ),
            f"Threshold: >= {threshold_percent:.1f}% improvement to update {target_desc}",
            "",
        ]

        # Updated shapes first
        if total > skip_count:
            lines.append(f"--- {verb} ({total - skip_count} shapes) ---")
            header = f"{'Shape':<40} | {'Pre(us)':>10} | {'Post(us)':>10} | {'Improve':>9} | {'Action':>18}"
            lines.append(header)
            lines.append("-" * len(header))
            for row in comparison.itertuples(index=False):
                if row.update_reason == "skip":
                    continue
                pre_str = (
                    f"{row.pre_us:.2f}"
                    if pd.notna(row.pre_us) and row.pre_us > 0
                    else "N/A"
                )
                post_str = (
                    f"{row.post_us:.2f}"
                    if pd.notna(row.post_us) and row.post_us > 0
                    else "N/A"
                )
                improve_str = (
                    f"{row.improvement_pct:.2f}%"
                    if pd.notna(row.improvement_pct)
                    else "N/A"
                )
                action = {
                    "threshold_met": "UPDATE",
                    "autoselect": "REMOVE (auto-select)",
                }.get(row.update_reason, "NEW")
                lines.append(
                    f"{row.shape:<40} | {pre_str:>10} | {post_str:>10} | {improve_str:>9} | {action:>18}"
                )
            lines.append("")

        # Skipped shapes
        if skip_count > 0:
            lines.append(f"--- Skipped ({skip_count} shapes) ---")
            header = f"{'Shape':<40} | {'Pre(us)':>10} | {'Post(us)':>10} | {'Improve':>9} | {'Reason':>18}"
            lines.append(header)
            lines.append("-" * len(header))
            for row in comparison.itertuples(index=False):
                if row.update_reason != "skip":
                    continue
                pre_str = (
                    f"{row.pre_us:.2f}"
                    if pd.notna(row.pre_us) and row.pre_us > 0
                    else "N/A"
                )
                post_str = (
                    f"{row.post_us:.2f}"
                    if pd.notna(row.post_us) and row.post_us > 0
                    else "N/A"
                )
                improve_str = (
                    f"{row.improvement_pct:.2f}%"
                    if pd.notna(row.improvement_pct)
                    else "N/A"
                )
                _pre_summary, _ = self._split_benchmark_status(row.pre_status)
                post_summary, _post_detail = self._split_benchmark_status(
                    row.post_status
                )
                if post_summary in ("ERROR", "MISMATCH"):
                    reason = f"post-{post_summary.lower()}"
                elif (
                    pd.notna(row.improvement_pct)
                    and row.improvement_pct < threshold_percent
                ):
                    reason = f"< {threshold_percent:.1f}% improve"
                else:
                    reason = "no improvement"
                lines.append(
                    f"{row.shape:<40} | {pre_str:>10} | {post_str:>10} | {improve_str:>9} | {reason:>18}"
                )

        if not apply_updates:
            lines.append("")
            lines.append("Re-run with --update_improved to apply.")

        self._emit_report_lines(lines, report_file)

    def _merge_compare_filtered_results(self, base_file, candidate_file, comparison):
        old_df = self.get_tuned_gemm_list(base_file)
        if not os.path.exists(candidate_file):
            return old_df

        candidate_df = self.get_tuned_gemm_list(candidate_file)
        if comparison is None or comparison.empty:
            return old_df

        def keys_of(rows):
            if rows.empty:
                return set()
            return set(rows[self.keys].astype(str).apply(tuple, axis=1).tolist())

        improved_keys = keys_of(comparison.loc[comparison["update"]])
        if not improved_keys:
            return old_df
        removed_keys = keys_of(
            comparison.loc[comparison["update_reason"] == "autoselect"]
        )

        def key_mask(df, keys):
            if df.empty:
                return pd.Series([], index=df.index, dtype=bool)
            return df[self.keys].astype(str).apply(tuple, axis=1).isin(keys)

        kept_old = old_df[~key_mask(old_df, improved_keys)].copy()
        improved_rows = candidate_df[
            key_mask(candidate_df, improved_keys - removed_keys)
        ].copy()
        merged = pd.concat([kept_old, improved_rows], ignore_index=True)
        dedup_keys = list(self.keys)
        if "_tag" in merged.columns:
            merged["_tag"] = merged["_tag"].fillna("")
            dedup_keys.append("_tag")
        return self._drop_superseded_rows(merged, dedup_keys).reset_index(drop=True)

    def _run_config_for_shapes(self, args, shapes_df, config_file=None):
        original_untunedf = self.untunedf
        shapes_df = shapes_df.reset_index(drop=True)
        self.untunedf = shapes_df
        try:
            if config_file is None:
                return self.run_config(args)
            defaults = self.get_arg_defaults()
            env_name = defaults.get("config_env_name")
            old_val, old_rebuild = self._set_config_env_for_run_config(
                args, config_file=config_file
            )
            self._substituted_config = config_file
            try:
                return self.run_config(args)
            finally:
                self._restore_config_env(env_name, old_val, old_rebuild)
        finally:
            self.untunedf = original_untunedf

    def _init_compare_report(self, args, output_file, batch_size, total_batches):
        if not args.compare or (total_batches <= 1 and len(self.untunedf) <= 30):
            return None

        compare_dir = os.path.join(tempfile.gettempdir(), "aiter_compare")
        os.makedirs(compare_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(output_file))[0]
        pid = os.getpid()
        compare_report_file = os.path.join(
            compare_dir, f"{base_name}.{pid}.compare.txt"
        )
        with open(compare_report_file, "w") as f:
            f.write(
                f"Compare report for {self.name}\n"
                f"Shapes: {len(self.untunedf)}\n"
                f"Batch size: {batch_size}\n"
                f"Total batches: {total_batches}\n\n"
            )
        print(f"Compare results will be written to {compare_report_file}", flush=True)
        return compare_report_file

    def _init_compare_candidate_file(self, args, output_file):
        if not args.compare:
            return None

        compare_dir = os.path.join(tempfile.gettempdir(), "aiter_compare")
        os.makedirs(compare_dir, exist_ok=True)
        base_name, candidate_ext = os.path.splitext(os.path.basename(output_file))
        pid = os.getpid()
        compare_candidate_file = os.path.join(
            compare_dir, f"{base_name}.{pid}.candidate{candidate_ext or '.csv'}"
        )
        if os.path.exists(output_file):
            shutil.copyfile(output_file, compare_candidate_file)
        elif os.path.exists(compare_candidate_file):
            os.remove(compare_candidate_file)
        print(
            f"Compare candidate CSV will be written to {compare_candidate_file}",
            flush=True,
        )
        return compare_candidate_file

    def _emit_compare_batch_header(self, header, report_file=None):
        print(header, flush=True)
        if report_file:
            self._emit_report_lines([header], report_file)

    def _run_compare_benchmark(
        self,
        args,
        batch,
        header,
        result_label,
        report_file=None,
        config_file=None,
        print_results=True,
    ):
        self._emit_compare_batch_header(header, report_file)
        results = self._run_config_for_shapes(args, batch, config_file=config_file)
        if print_results:
            self._print_benchmark_results(
                result_label, results, report_file=report_file
            )
        return results

    def _create_batch_compare_output_file(
        self,
        args,
        results,
        output_file,
        processed_batches,
        compare_candidate_file=None,
    ):
        pid = os.getpid()
        compare_dir = os.path.join(tempfile.gettempdir(), "aiter_compare")
        os.makedirs(compare_dir, exist_ok=True)
        batch_compare_output_file = os.path.join(
            compare_dir,
            f"{self.name}_compare_batch_{processed_batches}_{pid}.csv",
        )
        candidate_base_file = (
            compare_candidate_file
            if compare_candidate_file and os.path.exists(compare_candidate_file)
            else output_file
        )
        if os.path.exists(candidate_base_file):
            shutil.copyfile(candidate_base_file, batch_compare_output_file)
        else:
            pd.DataFrame(columns=self.columns).to_csv(
                batch_compare_output_file, index=False
            )
        self.result_to_csv(results, batch_compare_output_file, not args.all)
        if os.path.exists(batch_compare_output_file):
            self.sortResults(batch_compare_output_file, args.sort, self.sort_keys)
            if compare_candidate_file:
                shutil.copyfile(batch_compare_output_file, compare_candidate_file)
        return batch_compare_output_file

    def _apply_compare_batch_results(
        self,
        args,
        batch,
        results,
        batch_pre_tune_results,
        output_file,
        processed_batches,
        total_batches,
        compare_report_file=None,
        compare_candidate_file=None,
        autoselect=(None, None),
    ):
        batch_compare_output_file = self._create_batch_compare_output_file(
            args,
            results,
            output_file,
            processed_batches,
            compare_candidate_file=compare_candidate_file,
        )
        try:
            batch_header = f"=== Running post-tune benchmark (verification) for batch {processed_batches}/{total_batches} ==="
            batch_post_tune_results = self._run_compare_benchmark(
                args,
                batch,
                batch_header,
                "Post-tune",
                report_file=compare_report_file,
                config_file=batch_compare_output_file,
                print_results=args.verbose,
            )
            batch_compare_plan = self._build_compare_update_plan(
                batch_pre_tune_results,
                batch_post_tune_results,
                args.min_improvement_pct,
                shapes_df=batch,
                autoselect_results=autoselect[0],
                autoselect_shapes=autoselect[1],
            )
            if args.update_improved:
                final_df = self._merge_compare_filtered_results(
                    output_file,
                    batch_compare_output_file,
                    batch_compare_plan,
                )
                _write_csv_atomic(final_df, output_file, index=False)
                if os.path.exists(output_file):
                    self.sortResults(output_file, args.sort, self.sort_keys)
                self.tunedf = self.get_tuned_gemm_list(output_file)
            return batch_post_tune_results, batch_compare_plan
        finally:
            if os.path.exists(batch_compare_output_file):
                os.remove(batch_compare_output_file)

    def _run_autoselect_benchmark(self, args, batch, output_file, report_file=None):
        """Time auto-select (no row) for the batch shapes that have a row in
        ``output_file``; (results, shapes), or (None, None) when off."""
        if not self.COMPARE_AUTOSELECT or not os.path.exists(output_file):
            return None, None
        tunedf = self.get_tuned_gemm_list(output_file)
        tuned = {self.lookup_key(row) for _, row in tunedf.iterrows()}
        shapes = batch[[self.lookup_key(row) in tuned for _, row in batch.iterrows()]]
        if shapes.empty:
            return None, None
        fd, empty_table = tempfile.mkstemp(prefix="autoselect-", suffix=".csv")
        os.close(fd)
        try:
            pd.DataFrame(columns=tunedf.columns).to_csv(empty_table, index=False)
            results = self._run_compare_benchmark(
                args,
                shapes,
                "=== Running auto-select benchmark (no tuned row) ===",
                "Auto-select",
                report_file=report_file,
                config_file=empty_table,
                print_results=args.verbose,
            )
        finally:
            os.unlink(empty_table)
        return results, shapes.reset_index(drop=True)

    def _record_completed_compare_batch(
        self,
        completed_pre_tune_results,
        completed_post_tune_results,
        compare_plans,
        batch_pre_tune_results,
        batch_post_tune_results,
        batch_compare_plan,
    ):
        completed_pre_tune_results.extend(batch_pre_tune_results or [])
        completed_post_tune_results.extend(batch_post_tune_results or [])
        compare_plans.append(batch_compare_plan)

    def _print_compare_summary(
        self,
        completed_pre_tune_results,
        completed_post_tune_results,
        compare_plans,
        threshold_percent,
        tuned_file,
        report_file=None,
        apply_updates=True,
        candidate_file=None,
    ):
        if not completed_pre_tune_results:
            return

        self._print_comparison(
            completed_pre_tune_results,
            completed_post_tune_results,
            report_file=report_file,
        )
        combined_compare_plan = (
            pd.concat(compare_plans, ignore_index=True).reset_index(drop=True)
            if compare_plans
            else pd.DataFrame()
        )
        self._print_compare_update_plan(
            combined_compare_plan,
            threshold_percent,
            tuned_file=tuned_file,
            report_file=report_file,
            apply_updates=apply_updates,
        )
        extra_lines = []
        if candidate_file:
            extra_lines.append(f"Compare candidate CSV written to {candidate_file}")
        if not apply_updates:
            extra_lines.append(
                "Final tuned CSV was not updated. Re-run with --update_improved to apply improved shapes."
            )
        if extra_lines:
            self._emit_report_lines(extra_lines, report_file)
        if report_file:
            print(f"Compare results written to {report_file}", flush=True)

    def run(self, args, fast_mode=False):
        """tuner run function"""
        select = self._apply_select(args)
        if select == "power":
            logger.warning(
                "select=power is experimental: ranking kernels that pass "
                "errRatio by package energy (us * PPT watts) with no latency "
                "bound. Keep the GPU otherwise idle."
            )
        with use_policy(self.policy):
            return self._run_selected(args, fast_mode)

    def _run_selected(self, args, fast_mode=False):
        self.pre_process(args)

        # Resolve --run_config: can be False, True (no file), or a file path string.
        # Strict semantics:
        #   --run_config <tuned_csv>  -> tuned kernels using that config file
        #   --run_config              -> default kernels (no config env override)
        run_config_file = args.run_config if isinstance(args.run_config, str) else None

        # --run_config with tuned file: load shapes from the tuned CSV.
        # --run_config without file: keep shapes from -i (pre_process), run default kernels.
        # --compare: always use untuned shapes from -i (pre_process).
        if args.run_config and run_config_file:
            tunedf = self.get_tuned_gemm_list(run_config_file)
            if not tunedf.empty and self.keys[0] in tunedf.columns:
                tunedf = self._rows_for_this_gpu(tunedf)
                self.untunedf = tunedf.drop_duplicates(subset=self.keys).reset_index(
                    drop=True
                )

        print(self.untunedf)
        output_file = self.get_out_file(args.tune_file)
        self._replaced_table = output_file if getattr(args, "compare", False) else None
        if args.verbose:
            logger.info(f"args: {args}")

        # --run_config: only run benchmark and exit (no tuning)
        if args.run_config:
            if self.untunedf.empty:
                logger.info("No shapes to benchmark, nothing to run")
                self._report_run_config([])
                return pd.DataFrame()
            if run_config_file:
                defaults = self.get_arg_defaults()
                env_name = defaults.get("config_env_name")
                old_val, old_rebuild = self._set_config_env_for_run_config(
                    args, config_file=run_config_file
                )
                try:
                    print(
                        "=== Running production operator benchmark (tuned) ===",
                        flush=True,
                    )
                    results = self.run_config(args)
                    self._print_benchmark_results("Benchmark (tuned)", results)
                finally:
                    self._restore_config_env(env_name, old_val, old_rebuild)
            else:
                print(
                    "=== Running production operator benchmark (default) ===",
                    flush=True,
                )
                results = self.run_config(args)
                self._print_benchmark_results("Benchmark (default)", results)
            failed = self._report_run_config(results)
            if failed:
                logger.error(f"--run_config: {failed} of {len(results)} rows failed")
                sys.exit(1)
            return self.tunedf if self.tunedf is not None else pd.DataFrame()

        # Only include batches that fully completed compare+update in the final summary.
        completed_pre_tune_results = []
        completed_post_tune_results = []
        compare_plans = []

        if len(self.untunedf) == 0:
            # self.update_tflops_bw(args.tune_file)
            self._sort_output(args, output_file)
            logger.info(
                f"no shapes to be tuned, skip tuning, tuned file is {args.tune_file}"
            )
            return self.tunedf if self.tunedf is not None else pd.DataFrame()
        batch_size = min(args.batch, len(self.untunedf))
        total_batches = (len(self.untunedf) + batch_size - 1) // batch_size
        compare_report_file = self._init_compare_report(
            args, output_file, batch_size, total_batches
        )
        compare_candidate_file = self._init_compare_candidate_file(args, output_file)
        if args.verbose:
            logger.info(
                f"total shapes to be tuned: {len(self.untunedf) }, total_batches: {total_batches}, batch_size: {batch_size}"
            )
            if args.compare and not args.update_improved:
                logger.info(
                    f"compare candidate results will be written to {compare_candidate_file}"
                )
            else:
                logger.info(f"results will be written to {output_file}")
        processed_batches = 0
        completed_batches = 0
        results = []
        topk = -1 if fast_mode else 1
        self.tune_start_time = time.time()
        tuning_status = "Finished"
        try:
            for i in range(0, len(self.untunedf), batch_size):
                batch = self.untunedf.iloc[i : i + batch_size].reset_index(drop=True)
                processed_batches += 1
                batch_pre_tune_results = None
                if args.compare:
                    batch_header = f"=== Running pre-tune benchmark (batch {processed_batches}/{total_batches}) ==="
                    batch_pre_tune_results = self._run_compare_benchmark(
                        args,
                        batch,
                        batch_header,
                        "Pre-tune",
                        report_file=compare_report_file,
                        # A probe verifies the row the tuned CSV holds.
                        config_file=(
                            output_file
                            if self.SELECTION_PROBE_MODULE
                            and os.path.exists(output_file)
                            else None
                        ),
                        print_results=args.verbose,
                    )
                    autoselect = self._run_autoselect_benchmark(
                        args, batch, output_file, compare_report_file
                    )
                all_results = self.tune(batch, self.tunedf, args)
                if all_results:
                    results = self.post_process(all_results, args, topk)
                    results = self._stamp_power_rows(results, args)
                    if args.compare:
                        batch_post_tune_results, batch_compare_plan = (
                            self._apply_compare_batch_results(
                                args,
                                batch,
                                results,
                                batch_pre_tune_results,
                                output_file,
                                processed_batches,
                                total_batches,
                                compare_report_file=compare_report_file,
                                compare_candidate_file=compare_candidate_file,
                                autoselect=autoselect,
                            )
                        )
                        self._record_completed_compare_batch(
                            completed_pre_tune_results,
                            completed_post_tune_results,
                            compare_plans,
                            batch_pre_tune_results,
                            batch_post_tune_results,
                            batch_compare_plan,
                        )
                    else:
                        self.result_to_csv(results, output_file, not args.all)
                    completed_batches += 1
                    logger.info(
                        f"processed {completed_batches} batches of {total_batches}, Processing Status ====> {round(completed_batches / total_batches,2)*100:.1f}% tuned in {self.name}"
                    )
                else:
                    logger.info(
                        f"tune result is none or all shape is tuned in {args.tune_file}!"
                    )
            if os.path.exists(output_file):
                self._sort_output(args, output_file)
        except KeyboardInterrupt:
            tuning_status = "Interrupted"
            logger.error(
                f"interrupted by user, tuning stopped, {completed_batches} batches processed"
            )
        except Exception as e:  # noqa: BLE001  blanket catch is intentional here
            tuning_status = "Error"
            logger.error(
                f"error in batch {processed_batches} of {total_batches} after {completed_batches} completed batches: {e!s}",
                exc_info=True,
            )
        finally:
            tune_exit = None
            summary_exc = None
            try:
                self.tune_summary(tuning_status)
            except SystemExit as e:
                tune_exit = e
            except Exception as e:  # noqa: BLE001
                summary_exc = e
                logger.error(
                    f"tune_summary failed (tuning may still have written results): {e}",
                    exc_info=True,
                )
            if args.compare:
                self._print_compare_summary(
                    completed_pre_tune_results,
                    completed_post_tune_results,
                    compare_plans,
                    args.min_improvement_pct,
                    output_file,
                    report_file=compare_report_file,
                    apply_updates=args.update_improved,
                    candidate_file=compare_candidate_file,
                )
            if tune_exit is not None:
                raise tune_exit
            if summary_exc is not None:
                raise summary_exc
            # An error or interrupt may leave results unsaved, even for shapes
            # counted as tuned.
            if tuning_status != "Finished":
                logger.error(f"tuning {tuning_status.lower()}; exiting nonzero")
                sys.exit(1)
            failed = self._failed_rows(completed_post_tune_results)
            if failed:
                logger.error(
                    f"--compare: the post-tune probe failed for {failed} of "
                    f"{len(completed_post_tune_results)} rows; exiting nonzero"
                )
                sys.exit(1)


class GemmCommonTuner(TunerCommon):
    # The accurate pass goes through mp_tuner.worker, which replays via
    # run_perftest. a6w6 and mixed MXFP override this: their gain guard
    # keeps a kernel only when it is faster.
    SUPPORTS_POWER_SELECT = True

    ARG_DEFAULTS: ClassVar[dict[str, Any]] = {
        **TunerCommon.ARG_DEFAULTS,
        "sort": True,  # Enable sorting by default for GEMM tuners
    }

    def __init__(
        self,
        name,
        key=None,
        resultList=None,
        description=None,
    ):
        if resultList is None:
            resultList = [
                "kernelId",
                "splitK",
                "us",
                "kernelName",
                "tflops",
                "bw",
                "errRatio",
            ]
        if key is None:
            key = ["gfx", "cu_num", "M", "N", "K"]
        super().__init__(name, key, resultList, description)
        # Swap M and N positions to ensure N comes before M
        self.sort_keys = list(key)
        m_idx = self.sort_keys.index("M")
        n_idx = self.sort_keys.index("N")
        self.sort_keys[m_idx], self.sort_keys[n_idx] = (
            self.sort_keys[n_idx],
            self.sort_keys[m_idx],
        )

    def pre_process(self, args):
        if args.all:
            self.get_retune_gemm_list(args)
        else:
            self.untunedf = self.get_untuned_gemm_list(args.untune_file)
            self.untunedf["gfx"] = self.get_gfx()
            self.untunedf["cu_num"] = self.get_cu_num()
            self.untunedf = self.untunedf[self.keys]
            self.tunedf = self.get_tuned_gemm_list(args.tune_file)
            # Backfill gfx for legacy tuned CSVs so the key-based skip mask
            # below does not KeyError when gfx is part of the tuner keys.
            if "gfx" not in self.tunedf.columns and "gfx" in self.untunedf.columns:
                self.tunedf.insert(0, "gfx", self.get_gfx())

            current = self.current_rows(self.tunedf)
            if len(current) != 0:
                mask = self._already_tuned_mask(list(self.untunedf.columns), current)
                if args.verbose:
                    logger.info("skiped tuned shapes:")
                    print(self.untunedf[mask])
                self.untunedf = self.untunedf[~mask].reset_index(drop=True)

    def calculate(self, results, bpes=(2, 2, 2)):
        """calculate TFLOPS and bandwidth"""
        ### bpes: (inbpe, w_bpe, outbpe)
        ### gemm flops,bw
        info, time, _err_ratio = results
        if not math.isfinite(time) or time <= 0:
            return 0, 0
        if len(info[0]) >= 5:  # gfx-aware key: (gfx, cu_num, m, n, k, ...)
            _gfx, _cu_num, m, n, k, *_rest = info[0]
        else:  # legacy subclass key: (cu_num, m, n, k, ...)
            _cu_num, m, n, k, *_rest = info[0]
        flop = m * n * k * 2
        tflops = round(flop / (time * 1000000), 2)
        lhs_bpe, rhs_bpe, out_bpe = bpes
        bw = round(
            (m * k * lhs_bpe + n * k * rhs_bpe + m * n * out_bpe) / (time * 1e-6) / 1e9,
            2,
        )
        return tflops, bw

    def result_to_df(self, results):
        resultdf = pd.DataFrame(columns=self.columns)
        rows = []
        for el in results:
            info, time, err_ratio = el
            keys, kernelId, splitK, kernelName = info
            # Resolve kernel name for both success and failure (profile CSV / debugging).
            # Treat missing/NA like "" so we always look up CK kernel names; otherwise NaN
            # would serialize as "Null" via na_rep in to_csv.
            need_lookup = kernelName == "" or pd.isna(kernelName)
            resolved = self.getKernelName(kernelId) if need_lookup else kernelName
            if resolved is None or pd.isna(resolved):
                kernelName = "None"
            else:
                kernelName = str(resolved)
            tflops, bw = self.calculate((info, time, err_ratio))
            key_dict = dict(zip(self.keys, keys))
            metrics = {
                "kernelId": [kernelId],
                "splitK": [splitK],
                "us": [time],
                "kernelName": [kernelName],
                "errRatio": [err_ratio],
                "tflops": [tflops],
                "bw": [bw],
            }
            extra, watt_text = self.policy.result_metrics(el, tflops)
            metrics.update(extra)
            if len(results) == self.topk:
                print(
                    f"Tuning result for {str(key_dict).strip('{}')} is kernelId={kernelId} {kernelName} {splitK=}, {time}us, {err_ratio=}, {tflops=} TFLOPS, {bw=} GB/s{watt_text}"
                )
            key_dict.update(metrics)
            rows.append(key_dict)
        # Build the frame once. Concatenating per row is O(n^2) in both time and
        # allocation: with -o2 (profile of every candidate) a 42-shape x ~600
        # candidate run spends hours here AFTER all GPU work is done.
        if rows:
            resultdf = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
        return resultdf

    def result_to_csv(self, resultdf, file, concat=False):
        """post process of tuning results"""
        old_df = self.get_tuned_gemm_list(file)
        numeric_us = pd.to_numeric(resultdf["us"], errors="coerce")
        valid_time = numeric_us.gt(0) & numeric_us.map(math.isfinite)
        self.failed = pd.concat(
            [
                self.failed,
                resultdf[~valid_time],
            ],
            ignore_index=True,
        )
        self.success = pd.concat(
            [
                self.success,
                resultdf[valid_time],
            ],
            ignore_index=True,
        )
        update_tunedf = resultdf[valid_time]  # self.success
        if not concat:
            resultdf = self.update_tunedf(old_df, update_tunedf)
        else:
            resultdf = pd.concat([old_df, update_tunedf], ignore_index=True)
        resultdf.to_csv(file, index=False, na_rep="Null")

    def update_tflops_bw(self, file):
        resultdf = self.get_tuned_gemm_list(file)
        for i in range(len(resultdf)):
            if len(resultdf.loc[i]) == 8:
                *keys, kernelId, splitK, us, _kernelName = tuple(resultdf.loc[i])
            else:
                (
                    *keys,
                    kernelId,
                    splitK,
                    us,
                    _kernelName,
                    tflops,
                    bw,
                    errRatio,
                ) = resultdf.iloc[i]
            errRatio = 0
            keys = tuple(keys)
            info = (keys, kernelId, splitK, ""), us, errRatio
            tflops, bw = self.calculate(info)
            resultdf.loc[i, "tflops"] = tflops
            resultdf.loc[i, "bw"] = bw
            resultdf.loc[i, "errRatio"] = 0
        resultdf.to_csv(file, index=False, na_rep="Null")

    def set_run_iters(self, input, inputdtype):
        if len(input) >= 5:  # gfx-aware key: (gfx, cu_num, m, n, k, ...)
            _gfx, _cu_num, m, n, k, *_rest = input
        else:  # legacy subclass key: (cu_num, m, n, k, ...)
            _cu_num, m, n, k, *_rest = input
        flops = m * n * k * 2
        if flops < 256 * 5120 * 256 * 2:
            self.num_warmup = 50
        elif flops <= 1024 * 5120 * 256 * 2:
            self.num_warmup = 30
