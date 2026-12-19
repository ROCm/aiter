# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU source-level regressions for the FMoE token-bucket contract.

GPU-only imports are intentionally outside this test boundary. The helpers
compile the argparse, CSV and preprocessing methods from this tree and stub
hardware identity and the unrelated power policy hook.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import math
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT / "aiter/fused_moe.py"
MOE_SHAPES = ROOT / "aiter/moev2/shapes.py"
GROUPED_RUNTIME = ROOT / "aiter/ops/flydsl/grouped_moe_gfx1250.py"
DP_SHARED = ROOT / "aiter/fused_moe_dp_shared_expert.py"
BASE_TUNER = ROOT / "aiter/utility/base_tuner.py"
FMOE_TUNER = ROOT / "csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py"
MOE_LIMITS = ROOT / "aiter/ops/moe_limits.py"
FLYDSL_MOE_COMMON = ROOT / "aiter/ops/flydsl/moe_common.py"
KEYS = [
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
]


def _class(source, name):
    return next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.ClassDef) and n.name == name
    )


def _methods(source, class_name, required=(), optional=()):
    found = {
        n.name: n
        for n in _class(source, class_name).body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    missing = set(required) - found.keys()
    if missing:
        raise AssertionError(f"missing {class_name} methods: {sorted(missing)}")
    return [found[name] for name in (*required, *optional) if name in found]


def _assignment(source, class_name, name):
    for node in _class(source, class_name).body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            return node
    raise AssertionError(f"missing {class_name}.{name}")


def _top_level(source, names):
    result = []
    for node in ast.parse(source).body:
        node_names = {node.name} if isinstance(node, ast.FunctionDef) else set()
        if isinstance(node, ast.Assign):
            node_names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if node_names & set(names):
            result.append(node)
    if (
        set(names)
        - {n.name for n in result if isinstance(n, ast.FunctionDef)}
        - {
            t.id
            for n in result
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Name)
        }
    ):
        raise AssertionError(f"missing top-level nodes: {names}")
    return result


def _compile(nodes, path, namespace=None):
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {} if namespace is None else namespace
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102
    return namespace


def _bucket(path, names, function="get_padded_M"):
    source = path.read_text(encoding="utf-8")
    return _compile(_top_level(source, names), path)[function]


def _normalizer(runtime_bucket, grouped_bucket):
    source = FMOE_TUNER.read_text(encoding="utf-8")
    cls = ast.ClassDef(
        name="FmoeTuner",
        bases=[],
        keywords=[],
        decorator_list=[],
        type_params=[],
        body=_methods(source, "FmoeTuner", required=("_normalize_tuning_tokens",)),
    )
    namespace = {"get_padded_M": runtime_bucket, "_grouped_padded_m": grouped_bucket}
    return _compile([cls], FMOE_TUNER, namespace)["FmoeTuner"]._normalize_tuning_tokens


class _Dtypes:
    @staticmethod
    def normalize_fp8_dtype(dtype):
        return "torch.float8_e4m3fnuz"

    @staticmethod
    def str2bool(value):
        value = str(value).lower()
        if value in {"1", "true", "yes"}:
            return True
        if value in {"0", "false", "no"}:
            return False
        raise argparse.ArgumentTypeError(value)


def _grouped_runtime_bucket():
    return _bucket(GROUPED_RUNTIME, {"_next_pow2", "_get_padded_m"}, "_get_padded_m")


def _tuner_classes(runtime_bucket, grouped_bucket):
    base = BASE_TUNER.read_text(encoding="utf-8")
    fmoe = FMOE_TUNER.read_text(encoding="utf-8")
    base_names = (
        "__init__",
        "get_arg_defaults",
        "_setup_common_arguments",
        "parse_args",
        "update_config_files",
        "get_untuned_gemm_list",
        "get_out_file",
        "get_tuned_gemm_list",
        "get_retune_gemm_list",
        "_normalize_tuned_csv",
        "_normalize_tuned_identity",
        "_resolve_fp8_name",
        "_normalize_fp8_columns",
    )
    base_body = [
        _assignment(base, "TunerCommon", name)
        for name in ("ARG_DEFAULTS", "_QUANT_DTYPE_COLS", "input_metadata")
    ]
    base_body += _methods(base, "TunerCommon", required=base_names)
    base_body += ast.parse(
        "def get_cu_num(self):\n    return 80\n"
        "def get_gfx(self):\n    return 'gfx942'\n"
        "def _apply_select(self, args):\n    pass\n"
    ).body
    base_cls = ast.ClassDef(
        name="TunerCommon",
        bases=[],
        keywords=[],
        decorator_list=[],
        type_params=[],
        body=base_body,
    )

    def tuner_class(name, parent, attributes, methods=()):
        return ast.ClassDef(
            name=name,
            bases=[ast.Name(id=parent, ctx=ast.Load())],
            keywords=[],
            decorator_list=[],
            type_params=[],
            body=[_assignment(fmoe, name, attr) for attr in attributes]
            + _methods(fmoe, name, required=methods),
        )

    fmoe_cls = tuner_class(
        "FmoeTuner",
        "TunerCommon",
        (
            "ARG_DEFAULTS",
            "TOKEN_BUCKET_CONTRACTS",
            "SUPPORTS_FAST_SCAN",
            "swiglu_limit_tag",
        ),
        (
            "_setup_specific_arguments",
            "parse_args",
            "pre_process",
            "_already_tuned_mask",
            "_normalize_tuning_tokens",
            "get_untuned_gemm_list",
        ),
    )
    grouped_cls = tuner_class(
        "GroupedFmoeTuner", "FmoeTuner", ("ARG_DEFAULTS", "TOKEN_BUCKET_CONTRACTS")
    )
    mxfp4_cls = tuner_class(
        "Mxfp4FlydslTuner",
        "FmoeTuner",
        ("SUPPORTS_FAST_SCAN", "input_metadata"),
        (
            "_setup_specific_arguments",
            "parse_args",
            "pre_process",
            "_normalize_tuned_csv",
            "_capture_configuration",
            "_invocation_configuration",
            "_require_distinct_input_output",
        ),
    )
    namespace = {
        "Any": Any,
        "ClassVar": ClassVar,
        "argparse": argparse,
        "pd": pd,
        "math": math,
        "os": os,
        "dtypes": _Dtypes(),
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(device_count=lambda: 2),
            float8_e4m3fnuz="torch.float8_e4m3fnuz",
            float8_e4m3fn="torch.float8_e4m3fn",
        ),
        "get_padded_M": runtime_bucket,
        "_grouped_padded_m": grouped_bucket,
        "get_gfx_runtime": lambda: "gfx942",
        "gfx_from_cu_num": lambda cu: "gfx942" if int(cu) == 80 else "gfx950",
        "AITER_ROOT_DIR": ROOT,
        "AITER_CONFIG_FMOE": ROOT / "aiter/configs/tuned_fmoe.csv",
        "AITER_CONFIG_GROUPED_FMOE": ROOT / "aiter/configs/tuned_grouped_fmoe.csv",
    }
    helpers = (
        _top_level(base, {"_read_csv", "_improvement_pct"})
        + _top_level(fmoe, {"_mxfp4_search_mode", "_parse_fast_scan_iters"})
        + _top_level(MOE_LIMITS.read_text(encoding="utf-8"), {"normalize_swiglu_limit"})
        + _top_level(RUNTIME.read_text(encoding="utf-8"), {"swiglu_limit_tag"})
        + _top_level(
            FLYDSL_MOE_COMMON.read_text(encoding="utf-8"), {"resolve_swiglu_limit"}
        )
    )
    namespace = _compile(
        helpers + [base_cls, fmoe_cls, grouped_cls, mxfp4_cls],
        FMOE_TUNER,
        namespace,
    )
    return (namespace[cls.name] for cls in (fmoe_cls, grouped_cls, mxfp4_cls))


@contextlib.contextmanager
def _argv(args):
    previous, sys.argv = sys.argv, ["gemm_moe_tune.py", *args]
    try:
        yield
    finally:
        sys.argv = previous


def _row(token, **changes):
    row = {
        "gfx": "gfx942",
        "cu_num": 80,
        "token": token,
        "model_dim": 6144,
        "inter_dim": 256,
        "expert": 257,
        "topk": 9,
        "act_type": "ActivationType.Silu",
        "dtype": "torch.bfloat16",
        "q_dtype_a": "torch.float8_e4m3fnuz",
        "q_dtype_w": "torch.float8_e4m3fnuz",
        "q_type": "QuantType.per_1x128",
        "use_g1u1": 1,
        "doweight_stage1": 0,
    }
    row.update(changes)
    return row


def _write(path, rows):
    pd.DataFrame(rows, columns=KEYS).to_csv(path, index=False)


def _tokens(frame):
    return [int(value) for value in frame["token"]]


class TestFmoeTunerTokenBuckets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime_bucket = staticmethod(
            _bucket(MOE_SHAPES, {"_PADDED_M_TIERS", "nextPow2", "get_padded_M"})
        )
        cls.grouped_bucket = staticmethod(_grouped_runtime_bucket())
        cls.dp_bucket = staticmethod(_bucket(DP_SHARED, {"nextPow2", "get_padded_M"}))
        cls.normalize = staticmethod(
            _normalizer(cls.runtime_bucket, cls.grouped_bucket)
        )

    def test_runtime_bucket_boundaries_match_lookup_contract(self):
        expected = {
            0: 1,
            1: 1,
            2: 2,
            3: 4,
            16: 16,
            17: 32,
            96: 128,
            32767: 32768,
            32768: 32768,
            65536: 32768,
            131071: 32768,
            131072: 131072,
            200000: 131072,
        }
        for raw, bucket in expected.items():
            with self.subTest(raw=raw):
                self.assertEqual(self.runtime_bucket(raw), bucket)

    def test_grouped_runtime_keeps_its_own_large_buckets(self):
        for raw, bucket in {96: 128, 65536: 65536, 131071: 131072}.items():
            with self.subTest(raw=raw):
                self.assertEqual(self.grouped_bucket(raw), bucket)

    def test_normalizer_keeps_newest_canonical_row_and_distinct_keys(self):
        rows = pd.DataFrame(
            {"token": [128, 64, 96, 128], "model_dim": [6144, 6144, 6144, 7168]}
        )
        original = rows.copy(deep=True)
        result = self.normalize(rows, "runtime")
        self.assertEqual(
            result[["token", "model_dim"]].values.tolist(),
            [[64, 6144], [128, 6144], [128, 7168]],
        )
        pd.testing.assert_frame_equal(rows, original)

    def test_grouped_contract_uses_grouped_runtime_bucket(self):
        rows = pd.DataFrame({"token": [96, 65536, 131071, 200000]})
        result = self.normalize(rows, "grouped")
        self.assertEqual(_tokens(result), [128, 65536, 131072])

    def test_grouped_tuner_bucket_calls_the_runtime_get_padded_m(self):
        source = FMOE_TUNER.read_text(encoding="utf-8")
        helper = _compile(_top_level(source, {"_grouped_padded_m"}), FMOE_TUNER)[
            "_grouped_padded_m"
        ]
        runtime = types.ModuleType("aiter.ops.flydsl.grouped_moe_gfx1250")
        stubs = {
            name: types.ModuleType(name)
            for name in ("aiter", "aiter.ops", "aiter.ops.flydsl")
        }
        stubs[runtime.__name__] = runtime
        sentinel = object()
        with mock.patch.dict(sys.modules, stubs):
            runtime._get_padded_m = lambda token: (sentinel, token)
            self.assertEqual(helper(96), (sentinel, 96))
            runtime._get_padded_m = self.grouped_bucket
            for raw, bucket in {96: 128, 65536: 65536, 200000: 131072}.items():
                with self.subTest(raw=raw):
                    self.assertEqual(helper(raw), bucket)

    def test_dp_shared_contract_is_passthrough_and_has_its_own_buckets(self):
        rows = pd.DataFrame({"token": [3, 16, 96, 1024]})
        self.assertIs(self.normalize(rows, "dp_shared"), rows)
        for raw, bucket in {1: 16, 16: 16, 17: 32, 1023: 1024, 1024: 1024}.items():
            with self.subTest(raw=raw):
                self.assertEqual(self.dp_bucket(raw), bucket)


class TestFmoeTunerTokenBucketIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime = _bucket(MOE_SHAPES, {"_PADDED_M_TIERS", "nextPow2", "get_padded_M"})
        cls.tuner_class, cls.grouped_class, cls.mxfp4_class = _tuner_classes(
            runtime, _grouped_runtime_bucket()
        )

    def _run(self, untuned, tuned, extra=(), tuner_class=None, keys=KEYS):
        tuner = (tuner_class or self.tuner_class)("review", keys, [], "CPU test")
        with _argv(["-i", str(untuned), "-o", str(tuned), *extra]):
            args = tuner.parse_args()
        tuner.pre_process(args)
        return tuner, args

    def test_runtime_default_and_last_use_canonical_newest_rows(self):
        cases = (
            ("default_tuned_filter", [96, 64], [], [64]),
            ("last_collision", [128, 64, 96], ["--last"], [128]),
            ("last_canonical_duplicate", [128, 64, 128], ["--last"], [128]),
            ("last_raw_duplicate", [96, 64, 96], ["--last"], [128]),
        )
        for name, raw, flags, expected in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                untuned, tuned = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
                _write(untuned, [_row(token) for token in raw])
                _write(tuned, [_row(128)] if name == "default_tuned_filter" else [])
                result, args = self._run(untuned, tuned, flags)
                self.assertEqual(args.token_bucket_contract, "runtime")
                self.assertEqual(_tokens(result.untunedf), expected)

    def test_dp_last_passthrough_and_argparse_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            untuned, tuned = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
            _write(untuned, [_row(token) for token in [16, 64, 16]])
            _write(tuned, [])
            result, args = self._run(
                untuned, tuned, ["--last", "--token-bucket-contract", "dp_shared"]
            )
            self.assertEqual(args.token_bucket_contract, "dp_shared")
            self.assertEqual(_tokens(result.untunedf), [16])

        tuner = self.tuner_class("review", KEYS, [], "CPU test")
        stderr = io.StringIO()
        with (
            _argv(["--token-bucket-contract", "unknown"]),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            tuner.parse_args()
        self.assertIn("invalid choice", stderr.getvalue())

    def test_all_same_and_different_files_canonicalize_without_disk_writes(self):
        for same_file in (True, False):
            with (
                self.subTest(same_file=same_file),
                tempfile.TemporaryDirectory() as tmp,
            ):
                untuned = Path(tmp) / "in.csv"
                tuned = untuned if same_file else Path(tmp) / "out.csv"
                if same_file:
                    _write(
                        untuned,
                        [_row(96), _row(96, gfx="gfx950", cu_num=304, model_dim=7168)],
                    )
                else:
                    _write(untuned, [_row(96)])
                    _write(
                        tuned,
                        [_row(128), _row(96, gfx="gfx950", cu_num=304, model_dim=7168)],
                    )
                before = {path: path.read_bytes() for path in {untuned, tuned}}
                result, _ = self._run(untuned, tuned, ["--all"])
                self.assertEqual(_tokens(result.untunedf), [128])
                self.assertEqual(result.tunedf["gfx"].tolist(), ["gfx950"])
                self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_grouped_normalizes_with_its_own_buckets(self):
        grouped_keys = [*KEYS, "gate_mode", "ep_fused"]
        with tempfile.TemporaryDirectory() as tmp:
            untuned, tuned = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
            pd.DataFrame(
                [
                    _row(token, gate_mode="GateMode.SEPARATED", ep_fused=0)
                    for token in (96, 65536, 64)
                ],
                columns=grouped_keys,
            ).to_csv(untuned, index=False)
            # In-repo grouped tuned files carry no gate_mode column.
            pd.DataFrame(
                [_row(token, ep_fused=0) for token in (128, 32768)],
                columns=[*KEYS, "ep_fused"],
            ).to_csv(tuned, index=False)
            result, args = self._run(
                untuned, tuned, ["--grouped-gemm"], self.grouped_class, grouped_keys
            )
            self.assertEqual(args.token_bucket_contract, "grouped")
            # 96 -> 128 and 65536 stays 65536 (not the 32768 runtime tier).
            # The grouped already-tuned filter needs every key column in the
            # tuned file, so nothing is filtered here.
            self.assertEqual(_tokens(result.untunedf), [128, 65536, 64])

    def test_grouped_last_uses_grouped_bucket(self):
        with tempfile.TemporaryDirectory() as tmp:
            untuned, tuned = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
            _write(untuned, [_row(token) for token in (128, 64, 96)])
            _write(tuned, [])
            result, _ = self._run(
                untuned, tuned, ["--grouped-gemm", "--last"], self.grouped_class
            )
            self.assertEqual(_tokens(result.untunedf), [128])

        tuner = self.grouped_class("review", KEYS, [], "CPU test")
        stderr = io.StringIO()
        with (
            _argv(["--grouped-gemm", "--token-bucket-contract", "runtime"]),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit),
        ):
            tuner.parse_args()
        self.assertIn("invalid choice", stderr.getvalue())

    def test_mxfp4_flydsl_last_uses_runtime_bucket(self):
        with tempfile.TemporaryDirectory() as tmp:
            untuned, tuned = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
            _write(
                untuned,
                [
                    _row(
                        token,
                        q_dtype_a="torch.float4_e2m1fn_x2",
                        q_dtype_w="torch.float4_e2m1fn_x2",
                        q_type="QuantType.per_1x32",
                    )
                    for token in (128, 64, 96)
                ],
            )
            _write(tuned, [])
            result, _ = self._run(
                untuned, tuned, ["--mxfp4-flydsl", "--last"], self.mxfp4_class
            )
            self.assertEqual(_tokens(result.untunedf), [128])

    def test_runtime_preserves_fp8_normalization_with_last(self):
        with tempfile.TemporaryDirectory() as tmp:
            untuned, tuned = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
            _write(
                untuned,
                [_row(128), _row(64), _row(96, q_dtype_a="torch.float8_e4m3fn")],
            )
            _write(tuned, [])
            result, _ = self._run(untuned, tuned, ["--last"])
            self.assertEqual(_tokens(result.untunedf), [128])
            self.assertEqual(
                result.untunedf["q_dtype_a"].tolist(), ["torch.float8_e4m3fnuz"]
            )

    def test_swiglu_validation_and_runtime_bucketing_coexist(self):
        with tempfile.TemporaryDirectory() as tmp:
            untuned, tuned = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
            _write(untuned, [_row(96)])
            _write(tuned, [_row(128)])
            result, _ = self._run(untuned, tuned, ["--swiglu_limit", "7"])
            self.assertEqual(result.swiglu_limit_tag, "swiglu_limit=7")
            self.assertEqual(_tokens(result.untunedf), [128])

            for flags, error in (
                (["--swiglu_limit", "-1"], "must be non-negative"),
                (
                    ["--swiglu_limit", "7", "--grouped-gemm"],
                    "only supported by the default",
                ),
                (
                    ["--swiglu_limit", "7", "--compare"],
                    "does not support --run_config or --compare",
                ),
            ):
                with (
                    self.subTest(flags=flags),
                    contextlib.redirect_stderr(io.StringIO()) as stderr,
                ):
                    with self.assertRaises(SystemExit):
                        self._run(untuned, tuned, flags)
                    self.assertIn(error, stderr.getvalue())

    def test_dp_command_has_contract_flag(self):
        source = DP_SHARED.read_text(encoding="utf-8")
        outer = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == "get_2stage_cfgs"
        )
        main = next(
            n
            for n in ast.walk(outer)
            if isinstance(n, ast.FunctionDef) and n.name == "MainFunc"
        )
        self.assertIn(
            '"--last", "--token-bucket-contract", "dp_shared"',
            " ".join(ast.get_source_segment(source, main).split()),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
