# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""
Level 2: End-to-end tuning pipeline smoke tests (GPU required).

Runs each tuner on small shapes, verifies CSV output, and tests
--shape_grouped with profile row count comparison.
"""

import csv
import glob
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from typing import Any, ClassVar

import pandas as pd

AITER_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


def _gpu_available():
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.device_count() > 0
    except ImportError:
        return False


def _get_gfx_runtime():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


def _get_platform_dtypes():
    """Return (fp8_str, quant_type_str) based on GPU arch."""
    try:
        from aiter.jit.utils.chip_info import get_gfx

        gfx = get_gfx()
    except Exception:  # noqa: BLE001
        gfx = "gfx942"
    if gfx in ("gfx950", "gfx1250"):
        return "torch.float8_e4m3fn", "QuantType.per_1x128"
    else:
        return "torch.float8_e4m3fnuz", "QuantType.per_Token"


def _is_gfx950():
    try:
        from aiter.jit.utils.chip_info import get_gfx

        return get_gfx() == "gfx950"
    except Exception:  # noqa: BLE001
        return False


# Smoke: two kn1×kn2 pairs, not the full FlyDSL cartesian.
_FHMOE_KN1 = "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w4_gui_kw4_fp8"
_FHMOE_KN2 = "flydsl_moe2_afp8_wfp4_bf16_t32x256x128_atomic"
_FHMOE_KERNEL_REGEX = (
    rf"^{_FHMOE_KN1} {_FHMOE_KN2}_bnt2$|^{_FHMOE_KN1} {_FHMOE_KN2}_persist$"
)


def _write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def _cleanup_stale_lock_files():
    """Remove stale FileBaton lock files left by killed subprocesses."""
    build_dir = os.path.join(AITER_ROOT, "aiter", "jit", "build")
    if not os.path.isdir(build_dir):
        return
    lock_patterns = [
        os.path.join(build_dir, "lock_*"),
        os.path.join(build_dir, "*", "build", "lock"),
        os.path.join(build_dir, "lock_3rdparty_*"),
    ]
    for pattern in lock_patterns:
        for lock_file in glob.glob(pattern):
            try:
                os.remove(lock_file)
                print(f"Cleaned up stale lock file: {lock_file}", flush=True)
            except OSError:
                pass


def _run_tuner(
    script, untuned, tuned, extra_args=None, timeout=300, mp=1, extra_env=None
):
    _cleanup_stale_lock_files()
    cmd = [
        sys.executable,
        os.path.join(AITER_ROOT, script),
        "-i",
        untuned,
        "-o",
        tuned,
        "--warmup",
        "2",
        "--iters",
        "5",
    ]
    if mp is not None:
        cmd.extend(["--mp", str(mp)])
    if extra_args:
        cmd.extend(extra_args)
    env = os.environ.copy()
    script_dir = os.path.dirname(os.path.join(AITER_ROOT, script))
    env["PYTHONPATH"] = script_dir + ":" + env.get("PYTHONPATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=AITER_ROOT,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        _cleanup_stale_lock_files()
        raise AssertionError(
            f"Tuner timed out after {timeout}s (likely GPU hang or infinite loop)\n"
            f"  cmd: {' '.join(cmd)}\n"
            f"  stdout (last 500): {(e.stdout or b'')[-500:]}\n"
            f"  stderr (last 500): {(e.stderr or b'')[-500:]}"
        ) from None


@unittest.skipUnless(_gpu_available(), "No GPU available")
class TestTunePipeline(unittest.TestCase):
    """Smoke test: run each tuner on 1 small shape, verify CSV output."""

    @classmethod
    def setUpClass(cls):
        fp8, qtype = _get_platform_dtypes()
        cls.TUNERS = {
            "a8w8": {
                "script": "csrc/ck_gemm_a8w8/gemm_a8w8_tune.py",
                "header": ["M", "N", "K", "q_dtype_w"],
                "shapes": [
                    (1, 1024, 512, "torch.int8"),
                    (1, 1024, 512, fp8),
                ],
                "shapes_mp1": [
                    (1, 1024, 512, "torch.int8"),
                ],
                "keys": ["cu_num", "M", "N", "K", "q_dtype_w"],
            },
            "a8w8_blockscale": {
                "script": "csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py",
                "header": ["M", "N", "K"],
                # Use the B-preshuffle ASM path to avoid expensive CK JIT builds
                # in the smoke pipeline.
                "shapes": [(16, 1536, 7168)],
                "shapes_mp1": [(16, 1536, 7168)],
                "keys": ["cu_num", "M", "N", "K"],
                "extra_args": ["--libtype", "asm", "--preshuffle", "--batch", "1"],
            },
            "a8w8_bpreshuffle": {
                "script": "csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py",
                "header": ["M", "N", "K", "q_dtype_w"],
                "shapes": [
                    (1, 1024, 512, "torch.int8"),
                    (1, 1024, 512, fp8),
                ],
                "shapes_mp1": [
                    (1, 1024, 512, "torch.int8"),
                ],
                "keys": ["cu_num", "M", "N", "K", "q_dtype_w"],
                "timeout": 900,
                "timeout_mp1": 1200,
            },
            "batched_a8w8": {
                "script": "csrc/ck_batched_gemm_a8w8/batched_gemm_a8w8_tune.py",
                "header": ["B", "M", "N", "K"],
                "shapes": [(2, 1, 512, 256)],
                "shapes_mp1": [(2, 1, 512, 256)],
                "keys": ["cu_num", "B", "M", "N", "K"],
            },
            "batched_bf16": {
                "script": "csrc/ck_batched_gemm_bf16/batched_gemm_bf16_tune.py",
                "header": ["B", "M", "N", "K"],
                "shapes": [(2, 1, 512, 256)],
                "shapes_mp1": [(2, 1, 512, 256)],
                "keys": ["cu_num", "B", "M", "N", "K"],
            },
            "fmoe": {
                "script": "csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py",
                "header": [
                    "token",
                    "model_dim",
                    "inter_dim",
                    "expert",
                    "topk",
                    "act_type",
                    "dtype",
                    "q_dtype_a",
                    "q_dtype_w",
                    "q_type",
                    "use_g1u1",
                    "doweight_stage1",
                ],
                "shapes": [
                    # bf16 (no quant)
                    (
                        512,
                        6144,
                        4096,
                        8,
                        2,
                        "ActivationType.Silu",
                        "torch.bfloat16",
                        "torch.bfloat16",
                        "torch.bfloat16",
                        "QuantType.No",
                        1,
                        0,
                    ),
                    # fp8 per-token (platform-aware)
                    (
                        16,
                        7168,
                        256,
                        256,
                        8,
                        "ActivationType.Silu",
                        "torch.bfloat16",
                        fp8,
                        fp8,
                        qtype,
                        1,
                        0,
                    ),
                    # int8 per-tensor
                    (
                        512,
                        6144,
                        4096,
                        8,
                        2,
                        "ActivationType.Silu",
                        "torch.bfloat16",
                        "torch.int8",
                        "torch.int8",
                        "QuantType.per_Tensor",
                        1,
                        0,
                    ),
                    # Gelu activation + doweight_stage1
                    (
                        4,
                        2304,
                        1536,
                        8,
                        2,
                        "ActivationType.Gelu",
                        "torch.bfloat16",
                        fp8,
                        fp8,
                        qtype,
                        1,
                        1,
                    ),
                ],
                "shapes_mp1": [
                    # single small bf16 shape for mp=1
                    (
                        4,
                        2304,
                        1536,
                        8,
                        2,
                        "ActivationType.Silu",
                        "torch.bfloat16",
                        "torch.bfloat16",
                        "torch.bfloat16",
                        "QuantType.No",
                        1,
                        0,
                    ),
                ],
                "keys": [
                    "cu_num",
                    "token",
                    "model_dim",
                    "inter_dim",
                    "expert",
                    "topk",
                    "act_type",
                    "dtype",
                    "q_dtype_a",
                    "q_dtype_w",
                    "q_type",
                    "use_g1u1",
                    "doweight_stage1",
                ],
                "timeout": 1800,
                "timeout_mp1": 2400,
            },
            "fhmoe": {
                "script": "op_tests/tuners/tune_fhmoe.py",
                "header": [
                    "gfx",
                    "cu_num",
                    "token",
                    "model_dim",
                    "inter_dim",
                    "expert",
                    "topk",
                    "shared_expert_id",
                    "act_type",
                    "dtype",
                    "q_dtype_a",
                    "q_dtype_w",
                    "q_type",
                    "use_g1u1",
                    "doweight_stage1",
                    "hidden_pad",
                    "intermediate_pad",
                    "gate_mode",
                    "block_m",
                    "ksplit",
                    "kernelName1",
                    "kernelName2",
                ],
                "shapes": [
                    (
                        "gfx950",
                        256,
                        32,
                        6144,
                        256,
                        257,
                        9,
                        256,
                        "ActivationType.Silu",
                        "torch.bfloat16",
                        "torch.float8_e4m3fn",
                        "torch.float8_e4m3fn",
                        "QuantType.per_1x32",
                        1,
                        0,
                        0,
                        0,
                        "GateMode.INTERLEAVE",
                        32,
                        0,
                        "flydsl_moe1_afp8_wfp8_bf16_t32x64x256_w3_gui_fp8",
                        "flydsl_moe2_afp8_wfp8_bf16_t32x128x256_atomic",
                    )
                ],
                "keys": [
                    "gfx",
                    "cu_num",
                    "token",
                    "model_dim",
                    "inter_dim",
                    "expert",
                    "topk",
                    "shared_expert_id",
                ],
                "extra_args": ["--tokens", "32", "--quick"],
                "timeout": 900,
                "timeout_mp1": 900,
            },
            "fhmoe_dsv4": {
                "script": "csrc/ck_gemm_moe_2stages_codegen/fhmoe_tune.py",
                "header": [
                    "token",
                    "model_dim",
                    "inter_dim",
                    "expert",
                    "topk",
                    "shared_expert_id",
                    "act_type",
                    "dtype",
                    "q_dtype_a",
                    "q_dtype_w",
                    "q_type",
                    "use_g1u1",
                    "doweight_stage1",
                    "hidden_pad",
                    "intermediate_pad",
                    "gate_mode",
                ],
                "shapes": [
                    (
                        1,
                        7168,
                        384,
                        385,
                        7,
                        384,
                        "ActivationType.Silu",
                        "torch.bfloat16",
                        "torch.float8_e4m3fn",
                        "torch.float4_e2m1fn_x2",
                        "QuantType.per_1x32",
                        1,
                        0,
                        0,
                        0,
                        "GateMode.INTERLEAVE",
                    ),
                ],
                "keys": [
                    "gfx",
                    "cu_num",
                    "token",
                    "model_dim",
                    "inter_dim",
                    "expert",
                    "topk",
                    "act_type",
                    "dtype",
                    "q_dtype_a",
                    "q_dtype_w",
                    "q_type",
                    "use_g1u1",
                    "doweight_stage1",
                    "shared_expert_id",
                    "hidden_pad",
                    "intermediate_pad",
                    "gate_mode",
                ],
                "extra_env": {"TUNE_MOE_KERNEL_REGEX": _FHMOE_KERNEL_REGEX},
                "timeout_mp1": 1200,
            },
            "gdn_k5_opt": {
                "script": "csrc/gdn_k5/chunk_gdn_h_opt_tune.py",
                "header": [
                    "gfx",
                    "dtype",
                    "K",
                    "V",
                    "BT",
                    "H",
                    "Hg",
                    "is_varlen",
                    "use_h0",
                    "store_fs",
                ],
                "shapes": [
                    (
                        "gfx942",
                        "torch.bfloat16",
                        128,
                        128,
                        64,
                        8,
                        2,
                        True,
                        True,
                        True,
                    ),
                ],
                "shapes_mp1": [
                    (
                        "gfx942",
                        "torch.bfloat16",
                        128,
                        128,
                        64,
                        8,
                        2,
                        True,
                        True,
                        True,
                    ),
                ],
                "keys": [
                    "gfx",
                    "H",
                    "Hg",
                    "V",
                    "BV",
                    "us",
                    "total_chunks",
                    "max_seq_chunks",
                ],
                "extra_args": [
                    "--case",
                    "Qwen3.5-397B-varlen-tp8-bf16snap.*TP8_T8192_mnbt16384",
                ],
                "timeout": 900,
                "timeout_mp1": 900,
            },
            "a6w6_blockscale": {
                "script": "csrc/gemm_a6w6/gemm_a6w6_tune.py",
                "header": ["M", "N", "K"],
                "shapes": [(512, 5120, 5120)],
                "keys": ["M", "N", "K"],
                "timeout": 300,
            },
            "a6w4_asm": {
                "script": "csrc/gemm_a6w4/gemm_a6w4_tune.py",
                "header": ["M", "N", "K"],
                "shapes": [(512, 5120, 5120)],
                "keys": ["M", "N", "K"],
                "timeout": 300,
            },
            "a4w6_asm": {
                "script": "csrc/gemm_a4w6/gemm_a4w6_tune.py",
                "header": ["M", "N", "K"],
                "shapes": [(512, 5120, 5120)],
                "keys": ["M", "N", "K"],
                "timeout": 300,
            },
            "csrc_bf16": {
                "script": "csrc/gemm_a16w16/gemm_a16w16_tune.py",
                "header": [
                    "M",
                    "N",
                    "K",
                    "bias",
                    "dtype",
                    "outdtype",
                    "scaleAB",
                    "bpreshuffle",
                ],
                "shapes": [
                    (
                        1,
                        1024,
                        512,
                        "False",
                        "torch.bfloat16",
                        "torch.float32",
                        "False",
                        "False",
                    ),
                    (
                        512,
                        5120,
                        1280,
                        "False",
                        "torch.bfloat16",
                        "torch.bfloat16",
                        "False",
                        "False",
                    ),
                ],
                "shapes_mp1": [
                    (
                        1,
                        1024,
                        512,
                        "False",
                        "torch.bfloat16",
                        "torch.float32",
                        "False",
                        "False",
                    ),
                ],
                "keys": ["M", "N", "K"],
                "timeout": 900,
                "timeout_mp1": 1800,
            },
            "gradlib_bf16": {
                "script": "gradlib/gradlib/gemm_tuner.py",
                "header": [
                    "M",
                    "N",
                    "K",
                    "bias",
                    "dtype",
                    "outdtype",
                    "scaleAB",
                    "bpreshuffle",
                ],
                "shapes": [
                    (
                        1,
                        1024,
                        512,
                        "False",
                        "torch.bfloat16",
                        "torch.float32",
                        "False",
                        "False",
                    ),
                ],
                "shapes_mp1": [
                    (
                        1,
                        1024,
                        512,
                        "False",
                        "torch.bfloat16",
                        "torch.float32",
                        "False",
                        "False",
                    ),
                ],
                "keys": ["M", "N", "K"],
                "timeout": 900,
                "timeout_mp1": 1800,
            },
        }

    def _run_one(self, name, mp=1):
        cfg = self.TUNERS[name]
        timeout = (
            cfg.get("timeout_mp1", cfg.get("timeout", 300))
            if mp == 1
            else cfg.get("timeout", 300)
        )
        shapes = cfg.get("shapes_mp1", cfg["shapes"]) if mp == 1 else cfg["shapes"]
        mp_label = f"mp={mp}" if mp is not None else "mp=default"
        with tempfile.TemporaryDirectory() as tmp:
            untuned = os.path.join(tmp, "untuned.csv")
            tuned = os.path.join(tmp, "tuned.csv")
            _write_csv(untuned, cfg["header"], shapes)

            result = _run_tuner(
                cfg["script"],
                untuned,
                tuned,
                extra_args=cfg.get("extra_args"),
                timeout=timeout,
                mp=mp,
                extra_env=cfg.get("extra_env"),
            )
            if result.returncode != 0:
                print(f"\n=== {name} ({mp_label}) STDOUT ===\n{result.stdout[-2000:]}")
                print(f"\n=== {name} ({mp_label}) STDERR ===\n{result.stderr[-2000:]}")
            self.assertEqual(
                result.returncode,
                0,
                f"{name} ({mp_label}) tuner exited with code {result.returncode}",
            )
            self.assertTrue(
                os.path.exists(tuned), f"{name} ({mp_label}): tuned CSV not created"
            )

            df = pd.read_csv(tuned)
            df.columns = df.columns.str.strip()
            self.assertGreaterEqual(
                len(df),
                len(shapes),
                f"{name} ({mp_label}): expected >= {len(shapes)} rows",
            )
            for key in cfg["keys"]:
                self.assertIn(
                    key, df.columns, f"{name} ({mp_label}): missing column {key}"
                )
            if name in ("fhmoe", "fhmoe_dsv4"):
                self.assertIn("kernelName1", df.columns)
                self.assertIn("kernelName2", df.columns)
                self.assertTrue(df["kernelName1"].fillna("").str.strip().ne("").all())
                self.assertTrue(df["kernelName2"].fillna("").str.strip().ne("").all())
            # fhmoe tuned rows carry no `us` column; only check families that do.
            if "us" in df.columns:
                for _, row in df.iterrows():
                    us = float(row["us"])
                    self.assertNotEqual(
                        us, 0, f"{name} ({mp_label}): us == 0 for {dict(row)}"
                    )

    def test_a8w8_mp1(self):
        self._run_one("a8w8", mp=1)

    def test_a8w8_mp_default(self):
        self._run_one("a8w8", mp=None)

    def test_a8w8_blockscale_mp1(self):
        self._run_one("a8w8_blockscale", mp=1)

    def test_a8w8_blockscale_mp_default(self):
        self._run_one("a8w8_blockscale", mp=None)

    def test_a8w8_blockscale_bpreshuffle_asm_mp1(self):
        """Smoke-test the a8w8 blockscale B-preshuffle ASM tuner path."""
        cfg = self.TUNERS["a8w8_blockscale"]
        with tempfile.TemporaryDirectory() as tmp:
            untuned = os.path.join(tmp, "untuned.csv")
            tuned = os.path.join(tmp, "tuned.csv")
            _write_csv(untuned, cfg["header"], [(16, 1536, 7168)])

            result = _run_tuner(
                cfg["script"],
                untuned,
                tuned,
                extra_args=["--libtype", "asm", "--preshuffle", "--batch", "1"],
                timeout=900,
                mp=1,
            )
            if result.returncode != 0:
                print(
                    f"\n=== a8w8_blockscale bpreshuffle asm STDOUT ===\n{result.stdout[-2000:]}"
                )
                print(
                    f"\n=== a8w8_blockscale bpreshuffle asm STDERR ===\n{result.stderr[-2000:]}"
                )
            self.assertEqual(
                result.returncode,
                0,
                "a8w8_blockscale bpreshuffle asm tuner failed",
            )
            self.assertTrue(
                os.path.exists(tuned),
                "a8w8_blockscale bpreshuffle asm: tuned CSV not created",
            )

            df = pd.read_csv(tuned)
            df.columns = df.columns.str.strip()
            self.assertGreaterEqual(len(df), 1)
            self.assertTrue((df["libtype"] == "asm").any())
            self.assertTrue((df["errRatio"].astype(float) <= 0.05).all())

    def test_a8w8_bpreshuffle_mp1(self):
        self._run_one("a8w8_bpreshuffle", mp=1)

    def test_a8w8_bpreshuffle_mp_default(self):
        self._run_one("a8w8_bpreshuffle", mp=None)

    def test_batched_a8w8_mp1(self):
        self._run_one("batched_a8w8", mp=1)

    def test_batched_a8w8_mp_default(self):
        self._run_one("batched_a8w8", mp=None)

    def test_batched_bf16_mp1(self):
        self._run_one("batched_bf16", mp=1)

    def test_batched_bf16_mp_default(self):
        self._run_one("batched_bf16", mp=None)

    def test_fmoe_mp1(self):
        self._run_one("fmoe", mp=1)

    def test_fmoe_mp_default(self):
        self._run_one("fmoe", mp=None)

    def test_fhmoe_mp1(self):
        if _get_gfx_runtime() != "gfx950":
            self.skipTest("FHMoE tuning requires gfx950")
        self._run_one("fhmoe", mp=1)

    def test_fhmoe_dsv4_mp1(self):
        if not _is_gfx950():
            self.skipTest("FHMoE requires gfx950")
        self._run_one("fhmoe_dsv4", mp=1)

    def test_a6w6_blockscale_mp1(self):
        self._run_one("a6w6_blockscale", mp=1)

    def test_a6w6_blockscale_mp_default(self):
        self._run_one("a6w6_blockscale", mp=None)

    def test_a6w4_asm_mp1(self):
        self._run_one("a6w4_asm", mp=1)

    def test_a6w4_asm_mp_default(self):
        self._run_one("a6w4_asm", mp=None)

    def test_a4w6_asm_mp1(self):
        self._run_one("a4w6_asm", mp=1)

    def test_a4w6_asm_mp_default(self):
        self._run_one("a4w6_asm", mp=None)

    def test_csrc_bf16_mp1(self):
        self._run_one("csrc_bf16", mp=1)

    def test_csrc_bf16_mp_default(self):
        self._run_one("csrc_bf16", mp=None)

    def _run_gradlib(self, mp):
        """gradlib spawns an internal subprocess; use /tmp paths that persist."""
        cfg = self.TUNERS["gradlib_bf16"]
        timeout = (
            cfg.get("timeout_mp1", cfg.get("timeout", 300))
            if mp == 1
            else cfg.get("timeout", 300)
        )
        shapes = cfg.get("shapes_mp1", cfg["shapes"]) if mp == 1 else cfg["shapes"]
        pid = os.getpid()
        mp_tag = f"mp{mp}" if mp is not None else "mp_default"
        untuned = f"/tmp/_test_gradlib_untuned_{pid}_{mp_tag}.csv"
        tuned = f"/tmp/_test_gradlib_tuned_{pid}_{mp_tag}.csv"
        mp_label = f"mp={mp}" if mp is not None else "mp=default"
        try:
            _write_csv(untuned, cfg["header"], shapes)
            if os.path.exists(tuned):
                os.remove(tuned)
            result = _run_tuner(cfg["script"], untuned, tuned, timeout=timeout, mp=mp)
            if result.returncode != 0:
                print(f"\n=== gradlib ({mp_label}) STDOUT ===\n{result.stdout[-2000:]}")
                print(f"\n=== gradlib ({mp_label}) STDERR ===\n{result.stderr[-2000:]}")
            self.assertEqual(result.returncode, 0, f"gradlib ({mp_label}) tuner failed")
            self.assertTrue(
                os.path.exists(tuned),
                f"gradlib ({mp_label}): tuned CSV not created",
            )
        finally:
            for f in (untuned, tuned):
                if os.path.exists(f):
                    os.remove(f)

    def test_gradlib_bf16_mp1(self):
        self._run_gradlib(mp=1)

    def test_gradlib_bf16_mp_default(self):
        self._run_gradlib(mp=None)

    def test_gdn_k5_opt_mp1(self):
        self._run_one("gdn_k5_opt", mp=1)


@unittest.skipUnless(_gpu_available(), "No GPU available")
class TestShapeGrouped(unittest.TestCase):
    """Test --shape_grouped: same profile count, correct tuned row count."""

    CONFIGS: ClassVar[dict[str, Any]] = {
        "a8w8_blockscale": {
            "script": "csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py",
            "header": ["M", "N", "K"],
            "shapes": [(16, 1536, 7168), (32, 1536, 7168), (64, 1536, 7168)],
            "keys": ["cu_num", "M", "N", "K"],
            "extra_args": ["--libtype", "asm", "--preshuffle"],
            "timeout": 600,
        },
        "batched_bf16": {
            "script": "csrc/ck_batched_gemm_bf16/batched_gemm_bf16_tune.py",
            "header": ["B", "M", "N", "K"],
            "shapes": [(2, 1, 512, 256), (4, 16, 1024, 512)],
            "keys": ["cu_num", "B", "M", "N", "K"],
        },
    }

    def _run_grouped_vs_ref(self, name):
        cfg = self.CONFIGS[name]
        num_shapes = len(cfg["shapes"])
        timeout = cfg.get("timeout", 300)
        with tempfile.TemporaryDirectory() as tmp:
            untuned = os.path.join(tmp, "untuned.csv")
            tuned_ref = os.path.join(tmp, "tuned_ref.csv")
            profile_ref = os.path.join(tmp, "profile_ref.csv")
            tuned = os.path.join(tmp, "tuned.csv")
            profile = os.path.join(tmp, "profile.csv")
            _write_csv(untuned, cfg["header"], cfg["shapes"])

            r_ref = _run_tuner(
                cfg["script"],
                untuned,
                tuned_ref,
                extra_args=cfg.get("extra_args", []) + ["-o2", profile_ref],
                timeout=timeout,
            )
            self.assertEqual(
                r_ref.returncode, 0, f"{name} ref tuner failed:\n{r_ref.stderr[-1000:]}"
            )

            r = _run_tuner(
                cfg["script"],
                untuned,
                tuned,
                extra_args=cfg.get("extra_args", [])
                + ["--shape_grouped", "-o2", profile],
                timeout=timeout,
            )
            if r.returncode != 0:
                print(f"\n=== {name} grouped STDERR ===\n{r.stderr[-2000:]}")
            self.assertEqual(r.returncode, 0, f"{name} grouped tuner failed")

            df = pd.read_csv(tuned)
            df.columns = df.columns.str.strip()
            self.assertEqual(
                len(df),
                num_shapes,
                f"{name}: expected {num_shapes} tuned rows, got {len(df)}",
            )

            if os.path.exists(profile) and os.path.exists(profile_ref):
                prof = pd.read_csv(profile)
                prof_ref = pd.read_csv(profile_ref)
                self.assertEqual(
                    len(prof),
                    len(prof_ref),
                    f"{name}: profile rows grouped={len(prof)} vs ref={len(prof_ref)}",
                )

    def test_a8w8_blockscale(self):
        self._run_grouped_vs_ref("a8w8_blockscale")

    def test_batched_bf16(self):
        self._run_grouped_vs_ref("batched_bf16")


@unittest.skipUnless(_gpu_available(), "No GPU available")
class TestComparePipeline(unittest.TestCase):
    """Test --compare --update_improved end-to-end."""

    CONFIGS: ClassVar[dict[str, Any]] = {
        "a8w8_blockscale": {
            "script": "csrc/ck_gemm_a8w8_blockscale/gemm_a8w8_blockscale_tune.py",
            "header": ["M", "N", "K"],
            "shapes": [(16, 1536, 7168)],
            "keys": ["cu_num", "M", "N", "K"],
            "timeout": 3600,
        },
    }

    def test_compare_and_update(self):
        """--compare --update_improved: tune, compare, update tuned CSV."""
        cfg = self.CONFIGS["a8w8_blockscale"]
        timeout = cfg.get("timeout", 900)
        tmp = tempfile.mkdtemp()
        try:
            untuned = os.path.join(tmp, "untuned.csv")
            tuned = os.path.join(tmp, "tuned.csv")
            _write_csv(untuned, cfg["header"], cfg["shapes"])

            result = _run_tuner(
                cfg["script"],
                untuned,
                tuned,
                extra_args=[
                    "--compare",
                    "--update_improved",
                    "--libtype",
                    "asm",
                    "--preshuffle",
                    "--batch",
                    "1",
                ],
                timeout=timeout,
                mp=1,
            )
            if result.returncode != 0:
                print(f"\n=== compare STDOUT ===\n{result.stdout[-2000:]}")
                print(f"\n=== compare STDERR ===\n{result.stderr[-2000:]}")
            self.assertEqual(result.returncode, 0, "compare+update tuner failed")
            output = result.stdout + result.stderr
            self.assertIn(
                "Compare Report", output, "Expected 'Compare Report' in output"
            )
        finally:
            import shutil

            shutil.rmtree(tmp, ignore_errors=True)

    def test_gradlib_fp8_compare(self):
        """Both production benchmarks must validate per-token/channel FP8 scales."""
        if __package__:
            from .test_run_config import _parse_benchmark_results
        else:
            from test_run_config import _parse_benchmark_results

        gfx = _get_gfx_runtime()
        if gfx not in ("gfx942", "gfx950"):
            self.skipTest("Row-wise hipBLASLt FP8 comparison requires gfx942/gfx950")
        fp8 = "torch.float8_e4m3fn" if gfx == "gfx950" else "torch.float8_e4m3fnuz"
        with tempfile.TemporaryDirectory() as tmp:
            untuned = os.path.join(tmp, "untuned.csv")
            tuned = os.path.join(tmp, "tuned.csv")
            _write_csv(
                untuned,
                ["M", "N", "K", "bias", "dtype", "outdtype", "scaleAB", "bpreshuffle"],
                [(80, 4096, 8192, False, fp8, "torch.bfloat16", True, False)],
            )
            script = "gradlib/gradlib/gemm_tuner.py"
            seed = _run_tuner(script, untuned, tuned, timeout=900)
            self.assertEqual(seed.returncode, 0, seed.stdout + seed.stderr)
            self.assertTrue(os.path.isfile(tuned), seed.stdout + seed.stderr)
            self.assertEqual(len(pd.read_csv(tuned)), 1)
            result = _run_tuner(
                script,
                untuned,
                tuned,
                extra_args=["--all", "--compare", "--update_improved", "--verbose"],
                timeout=900,
            )
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 0, output)
            for label in ("Pre-tune", "Post-tune"):
                self.assertIn(f"{label} Benchmark Results", output)
            # The final comparison table also ends in OK. Count only the
            # individual benchmarks (Shape | E2E(us) | Status).
            benchmark_lines = [
                line for line in output.splitlines() if line.count("|") == 2
            ]
            errors, mismatches, ok_count, skip_count = _parse_benchmark_results(
                benchmark_lines
            )
            self.assertEqual(errors, [], output)
            self.assertEqual(mismatches, [], output)
            self.assertEqual(skip_count, 0, output)
            self.assertEqual(ok_count, 2, output)  # pre-tune and post-tune
            self.assertIn("Compare Report", output)


@unittest.skipUnless(_gpu_available(), "No GPU available")
class TestOnlineTuneE2E(unittest.TestCase):
    """E2E: AITER_ONLINE_TUNE=1 with empty config -> tuner runs inline, op succeeds."""

    def _run_online_tune_script(self, tmp_dir, timeout=600):
        tuned_csv = os.path.join(tmp_dir, "tuned_fmoe.csv")
        untuned_csv = os.path.join(tmp_dir, "untuned_fmoe.csv")
        with open(tuned_csv, "w") as f:
            f.write(
                "cu_num,token,model_dim,inter_dim,expert,topk,act_type,dtype,"
                "q_dtype_a,q_dtype_w,q_type,use_g1u1,doweight_stage1,"
                "block_m,ksplit,kernelName1,kernelName2,us\n"
            )
        with open(untuned_csv, "w"):
            pass

        fp8, qtype = _get_platform_dtypes()
        script = textwrap.dedent(f"""\
            import torch
            from aiter.fused_moe import fused_moe, fused_topk
            from aiter.ops.shuffle import shuffle_weight
            from aiter import ActivationType, QuantType, pertoken_quant

            torch.set_default_device("cuda")
            token, model_dim, inter_dim, E, topk = 16, 2048, 1024, 8, 2
            dtype = torch.bfloat16
            fp8_dtype = {fp8}

            inp = torch.randn((token, model_dim), dtype=dtype)
            w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtype) / 10.0
            w2 = torch.randn((E, model_dim, inter_dim), dtype=dtype) / 10.0
            score = torch.randn((token, E), dtype=dtype)
            topk_weights, topk_ids = fused_topk(inp, score, topk, True)

            w1_qt, w1_scale = pertoken_quant(w1, quant_dtype=fp8_dtype)
            w2_qt, w2_scale = pertoken_quant(w2, quant_dtype=fp8_dtype)
            w1_qt = w1_qt.view(w1.shape)
            w2_qt = w2_qt.view(w2.shape)
            w1s = shuffle_weight(w1_qt, layout=(16, 16))
            w2s = shuffle_weight(w2_qt, layout=(16, 16))

            out = fused_moe(
                inp, w1s, w2s, topk_weights, topk_ids,
                w1_scale=w1_scale, w2_scale=w2_scale,
                activation=ActivationType.Silu,
                quant_type={qtype},
            )
            print(f"OUTPUT_SHAPE={{out.shape}}")
            print(f"OUTPUT_OK={{out.shape[0] == token and out.shape[1] == model_dim}}")
        """)

        script_path = os.path.join(tmp_dir, "online_tune_e2e.py")
        with open(script_path, "w") as f:
            f.write(script)

        env = os.environ.copy()
        env["AITER_ONLINE_TUNE"] = "1"
        env["AITER_CONFIG_FMOE"] = tuned_csv
        # Force subprocess to import aiter from this checkout, not any editable
        # install on PYTHONPATH (e.g. an older /app/aiter-test with the stale
        # fmoe_2stages/tune.py online-tune path).
        env["PYTHONPATH"] = AITER_ROOT + os.pathsep + env.get("PYTHONPATH", "")

        try:
            result = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=AITER_ROOT,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise AssertionError(
                f"Online tune e2e timed out after {timeout}s\n"
                f"  stdout (last 500): {(e.stdout or b'')[-500:]}\n"
                f"  stderr (last 500): {(e.stderr or b'')[-500:]}"
            ) from None

        return result, tuned_csv, untuned_csv

    def test_online_tune_triggers_and_succeeds(self):
        """AITER_ONLINE_TUNE=1 with empty config -> tuner runs, op succeeds."""
        with tempfile.TemporaryDirectory() as tmp:
            result, tuned_csv, _untuned_csv = self._run_online_tune_script(tmp)

            if result.returncode != 0:
                print(f"\n=== ONLINE TUNE E2E STDOUT ===\n{result.stdout[-3000:]}")
                print(f"\n=== ONLINE TUNE E2E STDERR ===\n{result.stderr[-3000:]}")
            self.assertEqual(
                result.returncode,
                0,
                f"Online tune e2e failed with code {result.returncode}",
            )

            self.assertIn(
                "OUTPUT_OK=True", result.stdout, "fused_moe output shape mismatch"
            )

            df = pd.read_csv(tuned_csv)
            df.columns = df.columns.str.strip()
            self.assertGreaterEqual(
                len(df),
                1,
                f"Tuned CSV should have at least 1 row after online tune, got {len(df)}",
            )

            self.assertIn("token", df.columns)
            self.assertTrue(
                (df["token"] == 16).any(),
                f"Tuned CSV should contain token=16 row. Rows: {df['token'].tolist()}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
