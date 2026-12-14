# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only regression tests for lightweight tuning scans."""

import csv
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

# CI executes this file directly; imports and fixtures must use this checkout.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def _ptpc_shapes(tokens, index=None):
    import pandas as pd

    from aiter.moev2.dispatch.tuned import index_columns

    row = (
        "gfx942",
        80,
        0,
        5120,
        576,
        385,
        7,
        "ActivationType.Silu",
        "torch.bfloat16",
        "torch.float8_e4m3fnuz",
        "torch.float8_e4m3fnuz",
        "QuantType.per_Token",
        True,
        False,
    )
    keys = index_columns(False)
    return pd.DataFrame([dict(zip(keys, row), token=t) for t in tokens], index=index)


class TestFastScanCliSafety(unittest.TestCase):
    def test_generic_fmoe_rejects_fast_scan_before_dispatch(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.FmoeTuner.__new__(gemm_moe_tune.FmoeTuner)
        args = SimpleNamespace(fast_scan=True)
        with (
            mock.patch.object(
                gemm_moe_tune,
                "mp_tuner",
                side_effect=AssertionError("generic candidates were dispatched"),
            ),
            self.assertRaisesRegex(ValueError, "requires --mxfp4-flydsl"),
        ):
            tuner.tune(None, None, args)

    def test_generic_parser_does_not_expose_fast_scan(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.FmoeTuner("testFmoe", [], [], "test parser")

        self.assertNotIn("--fast-scan", tuner.parser._option_string_actions)

    def test_mxfp4_parser_accepts_explicit_fast_scan_controls(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner("testMxfp4", [], [], "test parser")
        argv = [
            "gemm_moe_tune.py",
            "--mxfp4-flydsl",
            "--fast-scan",
            "--fast-scan-warmup-accuracy-checks",
            "2",
            "--fast-scan-iters",
            "7",
            "--fast-scan-final-iters",
            "31",
            "--fast-scan-finalists",
            "4",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = tuner.parse_args()

        self.assertTrue(args.fast_scan)
        self.assertEqual(args.fast_scan_warmup_accuracy_checks, 2)
        self.assertEqual(args.fast_scan_iters, 7)
        self.assertEqual(args.fast_scan_final_iters, 31)
        self.assertEqual(args.fast_scan_finalists, 4)

        for option in ("--fast-scan-iters", "--fast-scan-final-iters"):
            with (
                self.subTest(option=option),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "gemm_moe_tune.py",
                        "--mxfp4-flydsl",
                        "--fast-scan",
                        option,
                        "1",
                    ],
                ),
                self.assertRaises(SystemExit),
            ):
                tuner.parse_args()


class TestGfx942FlydslTuningFilter(unittest.TestCase):
    def test_per_token_requires_native_fp8_activations_and_weights(self):
        import torch

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        with mock.patch.object(moe.dtypes, "fp8", torch.float8_e4m3fnuz):
            for act, weight, expected in (
                ("torch.float8_e4m3fnuz", "torch.float8_e4m3fnuz", "ptpc"),
                ("torch.float8_e4m3fn", "torch.float8_e4m3fn", "ptpc"),
                ("dtypes.fp8", "dtypes.fp8", "ptpc"),
                ("dtypes.fp8", "dtypes.i4x2", None),
                ("dtypes.fp8", "unknown.weight_type", None),
                ("torch.float8_e4m3fnuz", "torch.int4", None),
                ("torch.int8", "torch.float8_e4m3fnuz", None),
            ):
                with self.subTest(act=act, weight=weight):
                    row = {
                        "dtype": "torch.bfloat16",
                        "act_type": "ActivationType.Silu",
                        "q_type": str(moe.QuantType.per_Token),
                        "q_dtype_a": act,
                        "q_dtype_w": weight,
                    }
                    self.assertEqual(
                        moe._gfx942_flydsl_tuning_quant_type(row), expected
                    )

    def test_e2e_m32_k576_candidates_preserve_quantization(self):
        import tempfile

        import torch

        from aiter.ops.flydsl.fused_moe_gfx942 import Config
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        shapes = _ptpc_shapes([384, 384])
        shapes.loc[1, "q_type"] = str(moe.QuantType.per_Tensor)
        tuner.untunedf = shapes
        tuner.keys = tuner.columns = list(shapes.columns)
        timing = {"status": "ok", "e2e_us": 100.0}
        measured = {}

        def measure(args, config_string, **kwargs):
            rows = tuner.untunedf
            measured[config_string] = set(zip(rows.token, rows.q_type))
            return [timing] * len(rows)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(moe.dtypes, "fp8", torch.float8_e4m3fnuz),
            mock.patch.object(
                tuner,
                "_gfx942_e2e_baselines",
                side_effect=lambda args, rows, config: dict.fromkeys(
                    rows.index, timing
                ),
            ),
            mock.patch.object(tuner, "run_config", side_effect=measure),
        ):
            tuner.e2e_tune(SimpleNamespace(tune_file=str(Path(directory) / "out.csv")))

        per_token = {(m, str(moe.QuantType.per_Token)) for m in (384, 512)}
        per_tensor = {(m, str(moe.QuantType.per_Tensor)) for m in (384, 512)}
        self.assertEqual(measured[Config(32, 128, 128, True).to_string()], per_token)
        self.assertEqual(
            measured[Config(16, 128, 64, False).to_string()], per_token | per_tensor
        )

    def test_e2e_captured_routes_require_every_physical_width(self):
        import tempfile

        import torch

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([384, 512])
        data = {}
        for m in (384, 512):
            ids = torch.arange(7, dtype=torch.int32).expand(m, 7)
            weights = torch.rand(m, 7, dtype=torch.float32)
            data[m, 385, 7] = (ids, weights)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routes.pt"
            torch.save(data, path)
            routes = moe._load_e2e_routes(path, shapes)
            for key, (ids, weights) in data.items():
                torch.testing.assert_close(routes[key][0], ids.cpu(), rtol=0, atol=0)
                torch.testing.assert_close(
                    routes[key][1], weights.cpu(), rtol=0, atol=0
                )
                self.assertTrue(routes[key][0].is_contiguous())
            key = (512, 385, 7)
            ids, weights = data.pop(key)
            torch.save(data, path)
            with self.assertRaisesRegex(ValueError, "Missing captured E2E routes"):
                moe._load_e2e_routes(path, shapes)
            for invalid in (
                (ids.long(), weights),
                (ids + 385, weights),
                (ids, weights * float("nan")),
            ):
                with self.subTest():
                    torch.save({**data, key: invalid}, path)
                    with self.assertRaises(ValueError):
                        moe._load_e2e_routes(path, shapes)

    def test_e2e_baseline_and_candidate_share_one_capture_for_all_widths(self):
        import tempfile

        import torch

        from aiter.ops.flydsl import fused_moe_gfx942 as fly
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.untunedf = _ptpc_shapes([384, 192])
        tuner.untunedf.loc[1, ["expert", "q_type", "q_dtype_w"]] = [
            129,
            "QuantType.per_1x32",
            "dtypes.fp4x2",
        ]
        tuner.keys = tuner.columns = list(tuner.untunedf.columns)
        captures = {
            (m, 385, 7): (
                torch.arange(7, dtype=torch.int32).repeat(m, 1),
                torch.rand(m, 7),
            )
            for m in (384, 512)
        }
        timings = [{"e2e_us": 100, "status": "ok"}] * 2
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routes.pt"
            torch.save(captures, path)
            args = SimpleNamespace(
                tune_file=str(Path(directory) / "out.csv"), e2e_routes=path
            )
            observed = []

            def baseline(measure_args, shapes, config):
                observed.append(measure_args._captured_e2e_routes)
                self.assertEqual(list(shapes.token), [384, 512])
                path.unlink()
                return dict(zip(shapes.index, timings, strict=True))

            def candidate(measure_args, **kwargs):
                self.assertIs(observed[0], measure_args._captured_e2e_routes)
                self.assertEqual(list(tuner.untunedf.token), [384, 512])
                for key, (ids, weights, live) in observed[0].items():
                    self.assertIsNone(live)
                    self.assertTrue(torch.equal(ids, captures[key][0]))
                    self.assertTrue(torch.equal(weights, captures[key][1]))
                return timings

            with (
                mock.patch.object(moe.dtypes, "fp8", torch.float8_e4m3fnuz),
                mock.patch.object(
                    fly, "get_tune_space", return_value=["32_128_128_True"]
                ),
                mock.patch.object(tuner, "_gfx942_e2e_baselines", side_effect=baseline),
                mock.patch.object(
                    tuner, "run_config", side_effect=candidate
                ) as measure,
            ):
                tuner.e2e_tune(args)
                measure.assert_called_once()
            self.assertFalse(hasattr(args, "_captured_e2e_routes"))

    def test_e2e_run_config_forwards_live_count_and_compares_only_live_rows(self):
        import tempfile

        import torch

        import aiter.fused_moe as serving
        from aiter import test_common
        from aiter.ops.flydsl import fused_moe_gfx942 as fly
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.untunedf = _ptpc_shapes([4]).assign(
            model_dim=128,
            inter_dim=128,
            expert=2,
            topk=1,
            q_type="QuantType.No",
            q_dtype_a="torch.bfloat16",
            q_dtype_w="torch.bfloat16",
        )
        tuner.keys = tuner.columns = list(tuner.untunedf.columns)
        ids = torch.tensor([[1], [0], [-1], [-1]], dtype=torch.int32, device="cpu")
        weights = (ids != -1).float()
        randn = torch.randn

        def cpu_randn(*args, **kwargs):
            return randn(*args, **dict(kwargs, device="cpu"))

        def output(hidden, actual_weights, actual_ids, live):
            torch.testing.assert_close(actual_ids, ids)
            torch.testing.assert_close(actual_weights, weights)
            torch.testing.assert_close(live, ids.new_tensor([2]))
            self.assertEqual(hidden[2:].count_nonzero().item(), 0)
            result = torch.ones_like(hidden)
            result[2:] = float("nan")
            return result

        def timed(fn, *args, num_warmup, num_iters, **kwargs):
            return fn(*args, **kwargs), 100.0

        def check_live(out, ref, **kwargs):
            self.assertEqual(tuple(out.shape), (2, 128))
            torch.testing.assert_close(out, ref)
            return 0.0

        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / "routes.pt"
            torch.save({(4, 2, 1): (ids, weights, 2)}, capture)
            args = SimpleNamespace(
                tune_file=str(Path(directory) / "out.csv"),
                e2e_routes=capture,
                warmup=1,
                iters=1,
            )
            with (
                mock.patch.object(torch, "randn", cpu_randn),
                mock.patch.object(
                    fly, "get_tune_space", return_value=["16_16_16_False"]
                ),
                mock.patch.object(
                    serving,
                    "fused_moe",
                    side_effect=lambda h, w1, w2, w, i, **kw: output(
                        h, w, i, kw["num_local_tokens"]
                    ),
                ) as baseline,
                mock.patch.object(
                    fly,
                    "run_flydsl_moe_gfx942",
                    side_effect=lambda h, w1, w2, w, i, act, quant, s1, s2, mask, live, policy, **kw: output(
                        h, w, i, live
                    ),
                ) as candidate,
                mock.patch.object(test_common, "run_perftest", timed),
                mock.patch.object(
                    tuner,
                    "torch_moe_2stages",
                    side_effect=lambda hidden, *a, **kw: torch.ones_like(hidden),
                ),
                mock.patch.object(
                    test_common, "checkAllclose", side_effect=check_live
                ) as compare,
            ):
                tuner.e2e_tune(args)
            baseline.assert_called_once()
            candidate.assert_called_once()
            self.assertEqual(compare.call_count, 2)

    def test_captured_padding_and_live_token_count(self):
        import tempfile

        import torch

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        key = (32, 385, 7)
        ids = torch.arange(7, dtype=torch.int32).expand(32, 7).clone()
        weights = torch.ones_like(ids, dtype=torch.float32)
        ids[1:3, -2:] = -1
        weights[1:3, -2:] = 0
        shapes = _ptpc_shapes([32])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routes.pt"
            for value, expected in (
                (4, 4),
                (torch.tensor([4], dtype=torch.int32), 4),
                (0, 0),
                (32, 32),
            ):
                torch.save({key: (ids, weights, value)}, path)
                i, w, live = moe._load_e2e_routes(path, shapes)[key]
                self.assertEqual(live, expected)
                torch.testing.assert_close(i, ids.cpu(), rtol=0, atol=0)
                torch.testing.assert_close(w, weights.cpu(), rtol=0, atol=0)
            for invalid in (-1, 33, 1.5, True, torch.tensor([1.0, 2.0])):
                with self.subTest(invalid=invalid):
                    torch.save({key: (ids, weights, invalid)}, path)
                    with self.assertRaisesRegex(ValueError, "live token count"):
                        moe._load_e2e_routes(path, shapes)
            weights[1, -1] = 1
            torch.save({key: (ids, weights, 4)}, path)
            with self.assertRaisesRegex(ValueError, "Invalid expert ID"):
                moe._load_e2e_routes(path, shapes)

    def test_fp16_hidden_is_ineligible_for_ptpc(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        row = _ptpc_shapes([32]).iloc[0].copy()
        row["dtype"] = "torch.float16"
        self.assertIsNone(moe._gfx942_flydsl_tuning_quant_type(row))

    def test_mixed_boolean_keys_survive_serving_merge(self):
        import tempfile

        from aiter.jit.core import AITER_CONFIGS
        from aiter.moev2.dispatch import tuned

        shapes = _ptpc_shapes([32, 256])
        keys = list(shapes.columns)
        with tempfile.TemporaryDirectory() as directory:
            base, overlay = (
                Path(directory) / name for name in ("base.csv", "overlay.csv")
            )
            shapes.iloc[:1].assign(kernelName1="first", us=20).to_csv(base, index=False)
            other = shapes.iloc[1:].assign(
                use_g1u1=1, doweight_stage1=0, kernelName1="second", us=21
            )
            other.to_csv(overlay, index=False)

            def merge():
                return AITER_CONFIGS.update_config_files(
                    os.pathsep.join(map(str, (base, overlay))),
                    "tuned_fmoe",
                    output_dir=directory,
                )

            tables = tuned.read_table(merge(), keys, False)
            for key, name in zip(
                shapes.itertuples(index=False, name=None), ("first", "second")
            ):
                with self.subTest(token=key[2]):
                    hit, tier = tuned.lookup_table_key(key, tables)
                    self.assertIsNotNone(hit)
                    self.assertEqual((hit["kernelName1"], tier), (name, key[2]))
            other.assign(token=32).to_csv(overlay, index=False)
            before = (base.read_bytes(), overlay.read_bytes())
            with self.assertRaisesRegex(RuntimeError, "Equivalent MoE shape keys"):
                merge()
            self.assertEqual((base.read_bytes(), overlay.read_bytes()), before)

    def test_literal_numeric_tags_survive_merge_and_tagged_lookup(self):
        import tempfile

        from aiter.jit.core import AITER_CONFIGS
        from aiter.moev2.dispatch import tuned

        shape = _ptpc_shapes([32])
        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / name for name in ("first.csv", "second.csv")]
            for file, tag in zip(files, ("01", "1")):
                shape.assign(_tag=tag, kernelName1=f"kernel-{tag}", us=15).to_csv(
                    file, index=False
                )
            original = [p.read_bytes() for p in files]
            merged = AITER_CONFIGS.update_config_files(
                os.pathsep.join(map(str, files)), "tuned_fmoe", output_dir=directory
            )
            for tag in ("01", "1"):
                primary, _ = tuned.read_table(merged, list(shape.columns), False, tag)
                self.assertEqual(
                    [row["kernelName1"] for row in primary.values()], [f"kernel-{tag}"]
                )
            self.assertEqual([p.read_bytes() for p in files], original)

    def test_gfx_placeholder_collision_keeps_both_source_files(self):
        import tempfile

        from aiter.jit.core import AITER_CONFIGS

        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / name for name in ("legacy.csv", "current.csv")]
            for file, gfx in zip(files, ("0.0", "gfx942")):
                _ptpc_shapes([32]).assign(gfx=gfx, kernelName1=gfx, us=12).to_csv(
                    file, index=False
                )
            original = [p.read_bytes() for p in files]
            for order in (files, files[::-1]):
                with self.assertRaisesRegex(RuntimeError, "Equivalent MoE shape keys"):
                    AITER_CONFIGS.update_config_files(
                        os.pathsep.join(map(str, order)),
                        "tuned_fmoe",
                        output_dir=directory,
                    )
                self.assertEqual([p.read_bytes() for p in files], original)

    def test_aot_replayed_weight_shape_uses_integral_float_flag(self):
        import torch

        from aiter.aot.flydsl import moe

        row = _ptpc_shapes([32]).iloc[0].to_dict()
        job = dict(
            row,
            m=32,
            expert=2,
            inter_dim=64,
            model_dim=128,
            use_g1u1="1.0",
            local_tokens=False,
            bias="stage1",
            shared_expert_id=-1,
        )
        # Inspect allocation and reshape metadata without running a GPU kernel.
        empty = torch.empty

        def cpu_empty(*shape, device=None, **kwargs):
            return empty(*shape, device="cpu", **kwargs)

        with mock.patch.object(torch, "empty", side_effect=cpu_empty):
            inputs = moe._caller_inputs(job)
        self.assertEqual(list(inputs["w1"].shape), [2, 128, 128])
        self.assertEqual(list(inputs["bias1"].shape), [2, 128])

    def test_explicit_grouped_paths_reject_new_aliases(self):
        import tempfile

        from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped

        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / name for name in ("a.csv", "b.csv")]
            row = _ptpc_shapes([32])
            row.assign(us=12).to_csv(files[0], index=False)
            row.assign(use_g1u1=1, doweight_stage1=0, us=10).to_csv(
                files[1], index=False
            )
            original = [p.read_bytes() for p in files]
            for order in (files, files[::-1]):
                path = os.pathsep.join(map(str, order))
                with (
                    mock.patch.dict(os.environ, AITER_CONFIG_GROUPED_FMOE=path),
                    self.assertRaisesRegex(RuntimeError, "Equivalent MoE shape keys"),
                ):
                    grouped._load_grouped_config_rows()
                self.assertNotIn(path, grouped._GROUPED_CONFIG_CACHE)
                self.assertEqual([p.read_bytes() for p in files], original)

    def test_power_overlay_matches_mixed_flags_and_preserves_literal_tags(self):
        import tempfile

        import pandas as pd

        from aiter.jit.core import AITER_CONFIGS
        from aiter.utility.power_configs import _overlay_power_tables

        with tempfile.TemporaryDirectory() as directory:
            base, overlay = (Path(directory) / n for n in ("base.csv", "power.csv"))
            rows = _ptpc_shapes([32, 32]).assign(
                _tag=["01", "1"], use_g1u1=["True", "1"], kernelName1=["old", "other"]
            )
            rows.to_csv(base, index=False)
            rows.iloc[:1].assign(
                gfx="0.0", use_g1u1=1, select="power", kernelName1="new"
            ).to_csv(overlay, index=False)
            with mock.patch.object(tempfile, "gettempdir", return_value=directory):
                result = _overlay_power_tables(
                    AITER_CONFIGS, base, [overlay], "tuned_fmoe", "AITER_CONFIG_FMOE"
                )
            actual = pd.read_csv(result, dtype={"_tag": str})
            self.assertEqual(
                sorted(zip(actual._tag, actual.kernelName1)),
                [("01", "new"), ("1", "other")],
            )

            # A legacy power table without tags or gfx owns only the untagged key.
            rows.iloc[:1].drop(columns=["_tag", "gfx"]).assign(
                use_g1u1=1, select="power", kernelName1="untagged"
            ).to_csv(overlay, index=False)
            with mock.patch.object(tempfile, "gettempdir", return_value=directory):
                result = _overlay_power_tables(
                    AITER_CONFIGS, base, [overlay], "tuned_fmoe", "AITER_CONFIG_FMOE"
                )
            actual = pd.read_csv(result, dtype={"_tag": str}).fillna({"_tag": ""})
            self.assertEqual(
                sorted(zip(actual._tag, actual.kernelName1)),
                [("", "untagged"), ("01", "old"), ("1", "other")],
            )

    def test_dedicated_serving_tables_reject_boolean_aliases_in_both_orders(self):
        import tempfile

        from aiter.jit.core import AITER_CONFIGS

        with tempfile.TemporaryDirectory() as directory:
            first, second = (Path(directory) / n for n in ("a.csv", "b.csv"))
            row = _ptpc_shapes([512])
            row.assign(kernelName1="first", us=1).to_csv(first, index=False)
            row.assign(
                use_g1u1="1", doweight_stage1="0", kernelName1="second", us=2
            ).to_csv(second, index=False)
            original = (first.read_bytes(), second.read_bytes())
            for table in ("tuned_swiglu_limit_fmoe", "tuned_stage2_fp8_fmoe"):
                for order in ((first, second), (second, first)):
                    with self.subTest(table=table, first=order[0].name):
                        with self.assertRaisesRegex(
                            RuntimeError, "Equivalent MoE shape keys"
                        ):
                            AITER_CONFIGS.update_config_files(
                                os.pathsep.join(map(str, order)),
                                table,
                                output_dir=directory,
                            )
                        self.assertEqual(
                            (first.read_bytes(), second.read_bytes()), original
                        )

    def test_cli_skipped_exact_row_removed_during_search(self):
        import tempfile

        import pandas as pd

        from aiter.ops.flydsl import fused_moe_gfx942
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([32768, 131072])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.keys = list(shapes.columns)
        tuner.columns = (
            pd.read_csv(
                REPO_ROOT
                / "aiter/configs/model_configs/dsv41_flash_mi308x_tp4_ptpc_tuned_fmoe.csv",
                nrows=0,
            )
            .columns.drop("_tag", errors="ignore")
            .tolist()
        )
        tuner.name = "tuned_fmoe"
        tuner.swiglu_limit_tag = ""
        for remove in (True, False):
            with (
                self.subTest(remove=remove),
                tempfile.TemporaryDirectory() as directory,
            ):
                source, output = (
                    Path(directory) / n for n in ("input.csv", "tuned.csv")
                )
                shapes.to_csv(source, index=False)
                stored = shapes.iloc[1:].assign(kernelName1="incumbent", us=100)
                stored.to_csv(output, index=False)
                args = SimpleNamespace(
                    tune_file=str(output),
                    untune_file=str(source),
                    e2e_tune=True,
                    all=False,
                    last=False,
                    verbose=False,
                    select="latency",
                )

                def measure(
                    *args, remove=remove, stored=stored, output=output, **kwargs
                ):
                    if remove:
                        stored.iloc[:0].to_csv(output, index=False)
                    return [{"status": "ok", "e2e_us": 60}]

                with (
                    mock.patch.object(tuner, "get_gfx", return_value="gfx942"),
                    mock.patch.object(tuner, "get_cu_num", return_value=80),
                    mock.patch.object(
                        fused_moe_gfx942,
                        "get_tune_space",
                        return_value=["32_128_128_True"],
                    ),
                    mock.patch.object(
                        tuner,
                        "_run_config_for_shapes",
                        return_value=[{"status": "ok", "e2e_us": 100}],
                    ),
                    mock.patch.object(tuner, "run_config", side_effect=measure),
                ):
                    tuner.pre_process(args)
                    self.assertEqual(tuner.untunedf.token.tolist(), [32768])
                    tuner.e2e_tune(args)
                self.assertEqual(
                    sorted(pd.read_csv(output).token.tolist()),
                    [] if remove else [32768, 131072],
                )

    def test_concurrent_e2e_writers_keep_disjoint_and_first_overlapping_winners(self):
        import fcntl
        import multiprocessing
        import tempfile

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        shapes = _ptpc_shapes([32, 256, 512])
        tuner.keys = shapes.columns.tolist()
        context = multiprocessing.get_context("fork")
        first_writing, second_locking = context.Event(), context.Event()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tuned.csv"
            alias = Path(directory) / "alias.csv"
            alias.symlink_to(output)
            shapes.iloc[:1].assign(kernelName1="old").to_csv(output, index=False)
            wanted = set(shapes.itertuples(index=False, name=None))
            with tuner._e2e_serving_snapshot(output, wanted) as (_, snapshot, _):
                pass

            def first():
                atomic = moe._write_csv_atomic

                def wait_before_replace(*args, **kwargs):
                    first_writing.set()
                    assert second_locking.wait(10)
                    atomic(*args, **kwargs)

                with mock.patch.object(moe, "_write_csv_atomic", wait_before_replace):
                    tuner._save_e2e_winners(
                        output,
                        output,
                        shapes.iloc[:2].assign(kernelName1="first"),
                        snapshot,
                    )

            def second():
                assert first_writing.wait(10)
                acquire = fcntl.flock

                def signal_then_lock(*args):
                    second_locking.set()
                    return acquire(*args)

                with mock.patch.object(fcntl, "flock", signal_then_lock):
                    tuner._save_e2e_winners(
                        alias, alias, shapes.assign(kernelName1="second"), snapshot
                    )

            workers = [context.Process(target=fn) for fn in (first, second)]
            try:
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(20)
                    self.assertEqual(worker.exitcode, 0)
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join()
            self.assertTrue(alias.is_symlink())
            rows = moe._read_e2e_output(output, tuner.keys).set_index("token")
            self.assertEqual(
                rows["kernelName1"].to_dict(),
                {32: "first", 256: "first", 512: "second"},
            )

    def test_concurrent_writers_with_reversed_config_files(self):
        import fcntl
        import multiprocessing
        import tempfile

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        shapes = _ptpc_shapes([256])
        tuner.keys = tuner.columns = list(shapes.columns)
        wanted = set(shapes.itertuples(index=False, name=None))
        context = multiprocessing.get_context("fork")
        writing, release = context.Event(), context.Event()

        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / name / "tuned.csv" for name in ("a", "b")]
            for path in files:
                path.parent.mkdir()
                shapes.iloc[:0].to_csv(path, index=False)
            configs = [
                os.pathsep.join(map(str, order)) for order in (files, files[::-1])
            ]
            snapshots = []
            for config in configs:
                with tuner._e2e_serving_snapshot(config, wanted) as (_, snapshot, _):
                    snapshots.append(snapshot)

            def write(index):
                tuner._save_e2e_winners(
                    files[index],
                    configs[index],
                    shapes.assign(kernelName1=str(index)),
                    snapshots[index],
                )

            def first():
                replace = moe._write_csv_atomic

                def wait_and_write(*args, **kwargs):
                    writing.set()
                    assert release.wait(10)
                    replace(*args, **kwargs)

                with mock.patch.object(moe, "_write_csv_atomic", wait_and_write):
                    write(0)

            def second():
                assert writing.wait(10)
                flock = fcntl.flock

                def signal_contention(file, mode):
                    try:
                        flock(file, mode | fcntl.LOCK_NB)
                    except BlockingIOError:
                        release.set()
                        flock(file, mode)

                try:
                    with mock.patch.object(fcntl, "flock", signal_contention):
                        write(1)
                finally:
                    release.set()

            workers = [context.Process(target=fn) for fn in (first, second)]
            try:
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(20)
                    self.assertEqual(worker.exitcode, 0)
            finally:
                for worker in workers:
                    if worker.is_alive():
                        worker.terminate()
                        worker.join()
            self.assertEqual(
                [len(moe._read_e2e_output(p, tuner.keys)) for p in files], [1, 0]
            )

    def test_concurrent_serving_fallback_and_overlay_changes(self):
        import tempfile

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([131072, 32, 256])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.keys = shapes.columns.tolist()
        wanted = set(shapes.itertuples(index=False, name=None))
        for fallback_file in ("output.csv", "overlay.csv"):
            with (
                self.subTest(fallback_file=fallback_file),
                tempfile.TemporaryDirectory() as directory,
            ):
                output = Path(directory) / "output.csv"
                overlay = Path(directory) / "overlay.csv"
                config = os.pathsep.join(map(str, (output, overlay)))
                fallback = Path(directory) / fallback_file
                for source in (output, overlay):
                    shapes.iloc[:0].assign(kernelName1="").to_csv(source, index=False)
                row = _ptpc_shapes([32768]).assign(kernelName1="old")
                row.to_csv(fallback, index=False)
                with tuner._e2e_serving_snapshot(config, wanted) as (_, snapshot, _):
                    self.assertEqual(
                        snapshot[tuple(shapes.iloc[0])].incumbent[:2],
                        (32768, {"kernelName1": "old"}),
                    )
                row.assign(kernelName1="new").to_csv(fallback, index=False)
                # A second concurrent change introduces an exact, read-only key.
                with overlay.open("a") as stream:
                    shapes.iloc[[1]].assign(kernelName1="external").to_csv(
                        stream, index=False, header=False
                    )
                tuner._save_e2e_winners(
                    output, config, shapes.assign(kernelName1="winner"), snapshot
                )
                saved = moe._read_e2e_output(output, tuner.keys)
                self.assertEqual(
                    saved.loc[saved.kernelName1 == "winner", "token"].tolist(), [256]
                )
                self.assertEqual(
                    moe._read_e2e_output(fallback, tuner.keys)
                    .set_index("token")
                    .at[32768, "kernelName1"],
                    "new",
                )

    def test_new_default_model_file_claims_key_after_baseline(self):
        import tempfile

        import pandas as pd

        from aiter.jit import core
        from aiter.ops.flydsl import fused_moe_gfx942
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([32, 256])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.untunedf = shapes
        tuner.keys = list(shapes.columns)
        schema = (
            REPO_ROOT
            / "aiter/configs/model_configs/dsv41_flash_mi308x_tp4_ptpc_tuned_fmoe.csv"
        )
        tuner.columns = pd.read_csv(schema, nrows=0).columns.drop("_tag").tolist()
        with tempfile.TemporaryDirectory() as directory:
            configs = Path(directory) / "aiter/configs"
            output = configs / "tuned_fmoe.csv"
            overlay = configs / "model_configs/new_model_tuned_fmoe.csv"
            overlay.parent.mkdir(parents=True)
            shapes.iloc[:0].assign(kernelName1="").to_csv(output, index=False)

            def add_model_file(*args, **kwargs):
                shapes.iloc[:1].assign(kernelName1="model").to_csv(overlay, index=False)
                return [{"status": "ok", "e2e_us": 70}] * 2

            with (
                mock.patch.object(moe, "AITER_CONFIG_FMOE", str(output)),
                mock.patch.object(core, "AITER_ROOT_DIR", directory),
                mock.patch.dict(os.environ, AITER_CONFIG_FMOE=""),
                mock.patch.object(
                    fused_moe_gfx942, "get_tune_space", return_value=["32_128_128_True"]
                ),
                mock.patch.object(
                    tuner,
                    "_run_config_for_shapes",
                    return_value=[{"status": "ok", "e2e_us": 100}] * 2,
                ),
                mock.patch.object(tuner, "run_config", side_effect=add_model_file),
            ):
                tuner.e2e_tune(SimpleNamespace(tune_file=str(output), select="latency"))
            self.assertEqual(moe._read_csv(output)["token"].tolist(), [256])
            self.assertEqual(moe._read_csv(overlay)["kernelName1"].tolist(), ["model"])

    def test_removing_exact_larger_row_during_search_vetoes_smaller_winner(self):
        import tempfile

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([32768, 131072, 256])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.keys = list(shapes.columns)
        wanted = set(shapes.itertuples(index=False, name=None))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tuned.csv"
            rows = shapes.assign(kernelName1="original")
            rows.to_csv(output, index=False)
            with tuner._e2e_serving_snapshot(output, wanted) as (_, snapshot, _):
                pass
            smaller = rows.loc[rows.token != 131072]
            smaller.to_csv(output, index=False)
            tuner._save_e2e_winners(
                output, output, smaller.assign(kernelName1="winner"), snapshot
            )
            saved = moe._read_csv(output).set_index("token").kernelName1.to_dict()
            self.assertEqual(saved, {32768: "original", 256: "winner"})

    def test_changed_smaller_tier_keeps_winner_measured_against_exact_row(self):
        import tempfile

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([32768, 131072])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.keys = shapes.columns.tolist()
        key = tuple(shapes.iloc[1])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.csv"
            rows = shapes.assign(kernelName1=["smaller", "exact"])
            rows.to_csv(output, index=False)
            with tuner._e2e_serving_snapshot(output, {key}) as (_, snapshot, _):
                self.assertEqual(
                    snapshot[key].incumbent[:2], (131072, {"kernelName1": "exact"})
                )
            rows.loc[0, "kernelName1"] = "new-smaller"
            rows.to_csv(output, index=False)
            tuner._save_e2e_winners(
                output, output, shapes.iloc[[1]].assign(kernelName1="winner"), snapshot
            )
            result = moe._read_e2e_output(output, tuner.keys).set_index("token")
            self.assertEqual(
                result.kernelName1.to_dict(), {32768: "new-smaller", 131072: "winner"}
            )

    def test_e2e_tune_skips_unknown_weight_and_writes_native_fp8_key(self):
        import importlib
        import tempfile

        import pandas as pd
        import torch

        from aiter.moev2.dispatch import tuned
        from aiter.moev2.problem import MoeProblem
        from aiter.ops.flydsl import fused_moe_gfx942
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        dtype = torch.float8_e4m3fnuz
        problem = MoeProblem.from_legacy_key(
            512,
            5120,
            576,
            385,
            7,
            torch.bfloat16,
            dtype,
            dtype,
            moe.QuantType.per_Token,
            True,
            moe.ActivationType.Silu,
            False,
            0,
            0,
            arch="gfx942",
            cu_num=80,
        )
        valid = dict(zip(tuned.index_columns(False), problem.log_keys(), strict=True))
        valid["act_type"] = str(moe.ActivationType.Silu)
        alias = dict(valid, q_dtype_w="dtypes.fp8", q_dtype_a="dtypes.fp8")
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.keys = tuned.index_columns(False)
        table = (
            REPO_ROOT
            / "aiter/configs/model_configs/dsv41_flash_mi308x_tp4_ptpc_tuned_fmoe.csv"
        )
        tuner.columns = pd.read_csv(table, nrows=0).columns.drop("_tag").tolist()
        config = "32_128_128_True"
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(moe.dtypes, "fp8", torch.float8_e4m3fnuz),
            mock.patch.object(
                tuner,
                "_run_config_for_shapes",
                return_value=[{"status": "ok", "e2e_us": 120.0}],
            ) as baseline,
            mock.patch.object(
                fused_moe_gfx942, "get_tune_space", return_value=[config]
            ),
            mock.patch.object(tuner, "run_config") as candidate,
        ):
            output = Path(directory) / "tuned.csv"
            legacy = dict(alias, _tag="", kernelName1="legacy", us=122.0)
            bare = dict(legacy, q_dtype_a="fp8", q_dtype_w="fp8", us=121.0)
            native = dict(valid, _tag="", kernelName1="old-native", us=120.0)
            tagged = dict(native, gfx="0", _tag="0", kernelName1="tagged")
            old_arch = dict(native, gfx="0", kernelName1="legacy-arch")
            duplicate = dict(native, us=180.0)
            other = dict(legacy, gfx="gfx950", kernelName1="other-arch")
            unknown = dict(legacy, q_dtype_w="unknown.weight_type")
            single = dict(native, use_g1u1=False)
            pd.DataFrame(
                [
                    unknown,
                    single,
                    legacy,
                    bare,
                    native,
                    duplicate,
                    old_arch,
                    tagged,
                    other,
                ],
                columns=tuner.columns + ["_tag"],
            ).to_csv(output, index=False)
            args = SimpleNamespace(
                all=True, untune_file=str(output), tune_file=str(output)
            )
            with (
                mock.patch.object(tuner, "get_gfx", return_value="gfx942"),
                mock.patch.object(tuner, "get_cu_num", return_value=80),
            ):
                tuner.pre_process(args)
            rows = tuner.untunedf
            self.assertTrue(rows[tuner.keys].duplicated().any())
            self.assertFalse(rows["q_dtype_a"].isin(["fp8", "dtypes.fp8"]).any())

            def measure(*args, **kwargs):
                self.assertEqual(tuner.untunedf.to_dict("records"), [valid])
                return [{"status": "ok", "e2e_us": 100.0}]

            def time_baseline(args, frame, config_file):
                self.assertEqual(frame.to_dict("records"), [valid])
                source = moe._read_csv(config_file)
                kept = source.loc[
                    (source["kernelName1"] == "old-native") & source["use_g1u1"], "us"
                ]
                self.assertEqual(kept.tolist(), [120.0])
                return [{"status": "ok", "e2e_us": 120.0}]

            baseline.side_effect = time_baseline
            candidate.side_effect = measure
            before = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "Cannot load serving config"):
                tuner.e2e_tune(SimpleNamespace(tune_file=str(output)))
            baseline.assert_not_called()
            candidate.assert_not_called()
            self.assertEqual(output.read_bytes(), before)
            fixed = pd.read_csv(output, dtype={"_tag": str})
            fixed.loc[fixed.us != duplicate["us"]].to_csv(output, index=False)
            before = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "Equivalent MoE shape keys"):
                tuner.e2e_tune(SimpleNamespace(tune_file=str(output)))
            baseline.assert_not_called()
            candidate.assert_not_called()
            self.assertEqual(output.read_bytes(), before)
            fixed.loc[
                (fixed.us != duplicate["us"]) & (fixed.kernelName1 != "legacy-arch")
            ].to_csv(output, index=False)
            tuner.e2e_tune(SimpleNamespace(tune_file=str(output)))
            baseline.assert_called_once()
            candidate.assert_called_once()
            self.assertIs(tuner.untunedf, rows)
            tables = tuned.read_table(str(output), tuner.keys, False)
            written = pd.read_csv(output, dtype={"_tag": str})
            self.assertEqual(len(written), 5)
            preserved = written[written["kernelName1"].isin(["tagged", "other-arch"])]
            self.assertEqual(set(preserved["kernelName1"]), {"tagged", "other-arch"})
            tagged_table = tuned.read_table(str(output), tuner.keys, False, tag="0")
            self.assertEqual(
                tuned.lookup(problem, tagged_table)["kernelName1"], "tagged"
            )
            self.assertEqual(
                preserved.set_index("kernelName1").loc["other-arch", "q_dtype_a"],
                "dtypes.fp8",
            )
            canonical = written[
                written["_tag"].isna() & written["kernelName1"].str.startswith("impl__")
            ]
            self.assertEqual(len(canonical), 1)
            self.assertEqual(canonical.iloc[0]["q_dtype_a"], str(dtype))
            tuner.untunedf = pd.DataFrame([valid])
            tuner.tunedf = written[written["_tag"].isna()]
            self.assertEqual(tuner._already_tuned_mask(tuner.keys).tolist(), [True])
            winner = tuned.lookup(problem, tables)
            self.assertEqual(winner["kernelName1"], f"impl__flydsl_gfx942__{config}")

            # A slower but correct candidate may replace a repeatably incorrect
            # winner, or introduce a default when only a fallback tag exists.
            for source_row, tag, status in (
                (native, "", "mismatch:err_ratio=1"),
                (
                    native,
                    "",
                    "error:output is all zeros (kernel produced no output); details",
                ),
                (native, "", "mismatch:nonfinite output; details"),
                (native, "flydsl_fallback", "ok"),
                (legacy, "", "ok"),
                (bare, "", "ok"),
            ):
                with self.subTest(
                    tag=tag, dtype=source_row["q_dtype_a"], status=status
                ):
                    pd.DataFrame(
                        [dict(source_row, _tag=tag)], columns=tuner.columns + ["_tag"]
                    ).to_csv(output, index=False)
                    if tag == "flydsl_fallback" or source_row is not native:
                        original = tuned.read_table(str(output), tuner.keys, False)
                        self.assertIsNone(tuned.lookup(problem, original))
                        shape_file = output.with_name("untuned.csv")
                        pd.DataFrame([valid]).to_csv(shape_file, index=False)
                        args = SimpleNamespace(
                            all=False,
                            last=False,
                            e2e_tune=True,
                            untune_file=str(shape_file),
                            tune_file=str(output),
                        )
                        tuner.name = "tuned_fmoe"
                        tuner.swiglu_limit_tag = ""
                        with (
                            mock.patch.object(tuner, "get_gfx", return_value="gfx942"),
                            mock.patch.object(tuner, "get_cu_num", return_value=80),
                        ):
                            tuner.pre_process(args)
                        self.assertEqual(tuner.untunedf.to_dict("records"), [valid])
                    else:
                        tuner.untunedf = pd.DataFrame([valid])
                    baseline.side_effect = None
                    baseline.return_value = [
                        {"status": status, "e2e_us": 120.0 if status == "ok" else 30.0}
                    ]
                    tuner.e2e_tune(SimpleNamespace(tune_file=str(output)))
                    tables = tuned.read_table(str(output), tuner.keys, False)
                    if tag:
                        tagged = tuned.read_table(
                            str(output), tuner.keys, False, tag=tag
                        )
                        self.assertEqual(
                            tuned.lookup(problem, tagged)["kernelName1"], "old-native"
                        )
                    self.assertEqual(
                        tuned.lookup(problem, tables)["kernelName1"],
                        f"impl__flydsl_gfx942__{config}",
                    )

            # A legacy literal M=384 row cannot serve a 384-token call: public
            # dispatch keys that call at 512. Exercise preprocessing and install
            # with both an unusable legacy table and an empty existing file.
            for empty in (False, True):
                with self.subTest(empty=empty):
                    raw = dict(valid, token=384.0, dtype="dtypes.bf16")
                    if empty:
                        output.write_text("")
                    else:
                        pd.DataFrame([dict(native, token=384)]).to_csv(
                            output, index=False
                        )
                    shape_file = output.with_name("untuned.csv")
                    pd.DataFrame([raw]).to_csv(shape_file, index=False)
                    args = SimpleNamespace(
                        all=False,
                        last=False,
                        e2e_tune=True,
                        untune_file=str(shape_file),
                        tune_file=str(output),
                    )
                    tuner.name = "tuned_fmoe"
                    tuner.swiglu_limit_tag = ""
                    with (
                        mock.patch.object(tuner, "get_gfx", return_value="gfx942"),
                        mock.patch.object(tuner, "get_cu_num", return_value=80),
                    ):
                        tuner.pre_process(args)
                    self.assertEqual(tuner.untunedf.to_dict("records"), [raw])
                    seen = []

                    def between_tiers(args, seen=seen, **kwargs):
                        seen.extend(tuner.untunedf["token"])
                        return [
                            {"status": "ok", "e2e_us": float(t)}
                            for t in tuner.untunedf["token"]
                        ]

                    candidate.side_effect = between_tiers

                    def measure_heuristic(args, frame, config_file):
                        primary, _ = tuned.read_table(config_file, tuner.keys, False)
                        self.assertNotIn(tuple(valid[k] for k in tuner.keys), primary)
                        return [{"status": "ok", "e2e_us": 600.0} for _ in frame.index]

                    baseline.side_effect = measure_heuristic
                    tuner.e2e_tune(args)
                    self.assertEqual(sorted(seen), [384, 512])
                    from aiter.moev2.shapes import get_padded_M

                    self.assertEqual(problem.shape.m, get_padded_M(384))
                    winner = tuned.lookup(
                        problem, tuned.read_table(str(output), tuner.keys, False)
                    )
                    self.assertEqual(
                        winner["kernelName1"], f"impl__flydsl_gfx942__{config}"
                    )
                    self.assertEqual(winner["us"], 512.0)
                    runtime = importlib.import_module("aiter.fused_moe")
                    tables = tuned.read_table(str(output), tuner.keys, False)
                    with (
                        mock.patch.object(runtime, "cfg_2stages", tables),
                        mock.patch.object(
                            runtime, "get_gfx_runtime", return_value="gfx942"
                        ),
                        mock.patch.object(runtime, "get_cu_num", return_value=80),
                    ):
                        runtime.get_2stage_cfgs.cache_clear()
                        self.addCleanup(runtime.get_2stage_cfgs.cache_clear)
                        selected = runtime.get_2stage_cfgs(
                            get_padded_M(384),
                            5120,
                            576,
                            385,
                            7,
                            torch.bfloat16,
                            dtype,
                            dtype,
                            moe.QuantType.per_Token,
                            True,
                            moe.ActivationType.Silu,
                            False,
                            0,
                            0,
                            swiglu_limit=10.0,
                            opus_weights_shuffled=True,
                            input_dtype=torch.bfloat16,
                        )
                        self.assertEqual(
                            selected.full_impl.config.split(":")[0], config
                        )
                    # A failing larger width prevents installing the same config
                    # for this bucket, even if the requested width improves.
                    output.write_text("")
                    tuner.untunedf = pd.DataFrame([raw, valid])
                    candidate.side_effect = lambda *a, **kw: [
                        {
                            "status": "ok" if t == 384 else "error:launch",
                            "e2e_us": 100.0,
                        }
                        for t in tuner.untunedf["token"]
                    ]
                    tuner.e2e_tune(args)
                    self.assertTrue(pd.read_csv(output).empty)

                    # The default serving heuristic took 600 us with the
                    # readable header. A 700 us candidate must leave it active.
                    candidate.side_effect = lambda *a, **kw: [
                        {"status": "ok", "e2e_us": 700.0} for _ in tuner.untunedf.index
                    ]
                    tuner.e2e_tune(args)
                    self.assertTrue(pd.read_csv(output).empty)

    def test_e2e_tuning_preserves_secondary_file_and_uses_tier_fallback(self):
        import tempfile

        from aiter.jit.core import AITER_CONFIGS
        from aiter.moev2.dispatch import tuned
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        shapes = _ptpc_shapes([384.0, 131072.0])
        tuner.keys = shapes.columns.tolist()
        tuner.columns = tuner.keys + ["kernelName1", "us"]
        tuner.name = "fmoe_test_overlay"
        tuner.swiglu_limit_tag = ""
        failed = {"status": "error:launch", "e2e_us": -1}
        with tempfile.TemporaryDirectory() as directory:
            first, second = (Path(directory) / n for n in ("output.csv", "overlay.csv"))
            _ptpc_shapes([]).reindex(columns=tuner.columns).to_csv(first, index=False)
            _ptpc_shapes([512, 32768]).assign(kernelName1="stored", us=5).to_csv(
                second, index=False
            )
            config = os.pathsep.join(map(str, (first, second)))
            source = first.with_name("shapes.csv")
            shapes.to_csv(source, index=False)
            args = SimpleNamespace(
                tune_file=config,
                untune_file=str(source),
                e2e_tune=True,
                all=True,
                last=False,
                verbose=False,
            )

            def preprocess():
                with (
                    mock.patch.object(tuner, "get_gfx", return_value="gfx942"),
                    mock.patch.object(tuner, "get_cu_num", return_value=80),
                ):
                    tuner.pre_process(args)

            preprocess()
            before = [p.read_bytes() for p in (first, second)]
            merged = AITER_CONFIGS.update_config_files(
                config, "tuned_fmoe", "AITER_CONFIG_FMOE"
            )
            tables = tuned.read_table(merged, tuner.keys, False)
            for (_, row), tier in zip(
                moe._gfx942_serving_shapes(shapes).iterrows(), (512, 32768), strict=True
            ):
                winner, selected_tier = tuned.lookup_table_key(tuple(row), tables)
                self.assertEqual(
                    (winner["kernelName1"], selected_tier), ("stored", tier)
                )
            with (
                mock.patch.object(
                    tuner, "_run_config_for_shapes", return_value=[failed]
                ) as measure,
                mock.patch.object(tuner, "run_config") as candidate,
            ):
                with mock.patch("builtins.print") as report:
                    tuner.e2e_tune(args)
                messages = "\n".join(str(c.args[0]) for c in report.call_args_list)
                self.assertIn("Skipping serving bucket 131072, token 131072", messages)
                self.assertIn("error:launch", messages)
                self.assertIn("No candidate timings collected", messages)
                self.assertNotIn("No improvements found", messages)
            for call_args, kwargs in measure.call_args_list:
                self.assertEqual(call_args[1]["token"].tolist(), [131072])
                self.assertEqual(len(kwargs["config_file"].split(os.pathsep)), 1)
                self.assertNotEqual(kwargs["config_file"], config)
            self.assertEqual(measure.call_count, 2)
            candidate.assert_not_called()
            self.assertEqual([p.read_bytes() for p in (first, second)], before)
            with self.assertRaisesRegex(ValueError, "latency only"):
                tuner.e2e_tune(SimpleNamespace(tune_file=config, select="power"))

            first.write_text("")
            preprocess()
            with mock.patch.object(
                tuner, "_run_config_for_shapes", return_value=[failed]
            ) as measure:
                tuner.e2e_tune(args)
            self.assertEqual(measure.call_count, 2)
            self.assertEqual(first.read_bytes(), before[0])
            served = AITER_CONFIGS.update_config_files(
                config, "tuned_fmoe", "AITER_CONFIG_FMOE"
            )
            tables = tuned.read_table(served, tuner.keys, False)
            for _, row in moe._gfx942_serving_shapes(shapes).iterrows():
                winner, _ = tuned.lookup_table_key(tuple(row), tables)
                self.assertEqual(winner["kernelName1"], "stored")
            self.assertEqual(second.read_bytes(), before[1])

    def test_smaller_winner_must_improve_larger_requested_fallback(self):
        import tempfile

        import pandas as pd

        from aiter.moev2.dispatch import tuned
        from aiter.ops.flydsl import fused_moe_gfx942
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([32768, 131072])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.untunedf = shapes
        tuner.keys = list(shapes.columns)
        schema = (
            REPO_ROOT
            / "aiter/configs/model_configs/dsv41_flash_mi308x_tp4_ptpc_tuned_fmoe.csv"
        )
        tuner.columns = pd.read_csv(schema, nrows=0).columns.drop("_tag").tolist()
        config = "32_128_128_True"
        for larger_exact, larger_us, smaller_wins in (
            (False, 140, False),
            (True, 140, True),
            (False, 80, True),
        ):
            with (
                self.subTest(exact=larger_exact, larger_us=larger_us),
                tempfile.TemporaryDirectory() as directory,
                mock.patch.object(
                    fused_moe_gfx942, "get_tune_space", return_value=[config]
                ),
                mock.patch.object(
                    tuner,
                    "_run_config_for_shapes",
                    return_value=[{"status": "ok", "e2e_us": 100}] * 2,
                ),
                mock.patch.object(
                    tuner,
                    "run_config",
                    return_value=[
                        {"status": "ok", "e2e_us": 70},
                        {"status": "ok", "e2e_us": larger_us},
                    ],
                ),
            ):
                output = Path(directory) / "tuned.csv"
                existing = shapes if larger_exact else shapes.iloc[:1]
                existing.assign(kernelName1="incumbent", us=100).to_csv(
                    output, index=False
                )
                before = output.read_bytes()
                tuner.e2e_tune(SimpleNamespace(tune_file=str(output), select="latency"))
                tables = tuned.read_table(str(output), tuner.keys, False, share=False)
                winners = [
                    tuned.lookup_table_key(key, tables)[0]["kernelName1"]
                    for key in shapes.itertuples(index=False, name=None)
                ]
                new = f"impl__flydsl_gfx942__{config}"
                self.assertEqual(
                    winners,
                    [
                        new if smaller_wins else "incumbent",
                        new if larger_us < 100 else "incumbent",
                    ],
                )
                if not smaller_wins:
                    self.assertEqual(output.read_bytes(), before)

    def test_default_e2e_tune_preserves_shipped_ptpc_bucket(self):
        import tempfile

        from aiter.jit.core import model_config_files
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shipped = "dsv41_flash_mi308x_tp4_ptpc_tuned_fmoe.csv"
        self.assertIn(shipped, [Path(p).name for p in model_config_files("tuned_fmoe")])
        shapes = _ptpc_shapes([32])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.untunedf = shapes
        tuner.keys = tuner.columns = shapes.columns.tolist()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "aiter/configs/tuned_fmoe.csv"
            output.parent.mkdir(parents=True)
            shapes.iloc[:0].to_csv(output, index=False)
            before = output.read_bytes()
            args = SimpleNamespace(tune_file=str(output), select="latency")
            with (
                mock.patch.object(moe, "AITER_CONFIG_FMOE", str(output)),
                mock.patch.dict(os.environ, AITER_CONFIG_FMOE=""),
                mock.patch.object(tuner, "_run_config_for_shapes") as baseline,
                mock.patch.object(tuner, "run_config") as candidate,
            ):
                tuner.e2e_tune(args)
            baseline.assert_not_called()
            candidate.assert_not_called()
            self.assertEqual(output.read_bytes(), before)

    def test_e2e_baseline_duplicate_repair_only_touches_private_sources(self):
        import tempfile

        from aiter.jit.core import AITER_CONFIGS
        from aiter.moev2.dispatch import tuned
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([384])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.keys = shapes.columns.tolist()
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "output.csv"
            second = Path(directory) / "overlay.csv"
            shapes.iloc[:0].to_csv(first, index=False)
            _ptpc_shapes([32, 32]).assign(us=[90, 80]).to_csv(second, index=False)
            before = second.read_bytes()

            def measure(args, frame, config_file):
                merged = Path(config_file)
                self.assertNotIn(merged, (first, second))
                self.assertNotEqual(merged.parent.name, "aiter_configs")
                primary, _ = tuned.read_table(str(merged), tuner.keys, False)
                self.assertEqual(len(primary), 1)
                # Interleave a different real serving merge before reading the
                # measured table again, as another tuner on the node could.
                other = first.with_name("competing.csv")
                _ptpc_shapes([256]).assign(us=12).to_csv(other, index=False)
                competing = AITER_CONFIGS.update_config_files(
                    os.pathsep.join(map(str, (first, other))),
                    "tuned_fmoe",
                    "AITER_CONFIG_FMOE",
                )
                self.assertNotEqual(str(merged), competing)
                self.assertEqual(moe._read_csv(merged)["token"].tolist(), [32])
                return [{"status": "ok", "e2e_us": 80.0}]

            with mock.patch.object(
                tuner, "_run_config_for_shapes", side_effect=measure
            ) as run:
                config = os.pathsep.join(map(str, (first, second)))
                output_before = first.read_bytes()
                with (
                    self.assertRaisesRegex(
                        ValueError, "Cannot load serving config"
                    ) as caught,
                    tuner._e2e_serving_snapshot(config, set()),
                ):
                    self.fail("invalid snapshot")
                self.assertIn(str(second), str(caught.exception))
                run.assert_not_called()
                self.assertEqual(first.read_bytes(), output_before)
                self.assertEqual(second.read_bytes(), before)
                _ptpc_shapes([32]).assign(us=80).to_csv(second, index=False)
                before = second.read_bytes()
                with tuner._e2e_serving_snapshot(config, set()) as (merged, _, _):
                    result = tuner._gfx942_e2e_baselines(None, shapes, merged)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(result[0]["e2e_us"], 80.0)
            self.assertEqual(second.read_bytes(), before)

    def test_e2e_baseline_measures_active_stage2_fallback_and_preserves_ownership(self):
        import tempfile

        import pandas as pd
        import torch

        import aiter.fused_moe as fmoe
        from aiter.moev2.dispatch.resolver import select_row
        from aiter.moev2.problem import MoeProblem
        from aiter.ops.flydsl import fused_moe_gfx942 as fly
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([32768, 131072])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.untunedf = shapes
        tuner.keys = list(shapes.columns)
        schema = (
            REPO_ROOT
            / "aiter/configs/model_configs/dsv41_flash_mi308x_tp4_ptpc_tuned_fmoe.csv"
        )
        tuner.columns = pd.read_csv(schema, nrows=0).columns.drop("_tag").tolist()
        problem = MoeProblem.from_legacy_key(
            131072,
            5120,
            576,
            385,
            7,
            torch.bfloat16,
            torch.float8_e4m3fnuz,
            torch.float8_e4m3fnuz,
            moe.QuantType.per_Token,
            True,
            moe.ActivationType.Silu,
            False,
            0,
            0,
            arch="gfx942",
            cu_num=80,
        )
        for candidate_us, change_override, saved in [
            (80, False, False),
            (40, False, True),
            (40, True, False),
        ]:
            with (
                self.subTest(us=candidate_us, changed=change_override),
                tempfile.TemporaryDirectory() as directory,
            ):
                output, override = (
                    Path(directory) / n for n in ("main.csv", "stage2.csv")
                )
                first = shapes.iloc[:1]
                first.assign(kernelName1="default", us=100).to_csv(output, index=False)
                first.assign(kernelName1="override", us=60).to_csv(
                    override, index=False
                )
                before = output.read_bytes()
                measured = []

                def measure(
                    args,
                    target_fused_moe=None,
                    *,
                    measured=measured,
                    change_override=change_override,
                    first=first,
                    override=override,
                    candidate_us=candidate_us,
                    **kwargs,
                ):
                    measured.append(tuner.untunedf.token.tolist())
                    if target_fused_moe is None:
                        row = select_row(problem, [])
                        latency = row["us"]
                    else:
                        if change_override:
                            first.assign(kernelName1="new", us=20).to_csv(
                                override, index=False
                            )
                        latency = candidate_us
                    return [{"status": "ok", "e2e_us": latency}] * len(tuner.untunedf)

                with (
                    mock.patch.dict(
                        os.environ,
                        AITER_FLYDSL_STAGE2_FP8="1",
                        AITER_CONFIG_FMOE_STAGE2_FP8=str(override),
                        AITER_MXFP4_TUNE_SWIGLU_LIMIT="",
                    ),
                    mock.patch.object(
                        fly, "get_tune_space", return_value=["32_128_128_True"]
                    ),
                    mock.patch.object(tuner, "run_config", side_effect=measure),
                ):
                    tuner.e2e_tune(SimpleNamespace(tune_file=str(output)))
                    self.assertIsNone(fmoe.cfg_2stages_stage2_fp8)
                self.assertEqual(measured, [[131072], [131072]])
                if saved:
                    self.assertEqual(
                        pd.read_csv(output).token.tolist(), [32768, 131072]
                    )
                else:
                    self.assertEqual(output.read_bytes(), before)

    def test_e2e_restores_active_serving_table_after_timing(self):
        import tempfile

        import aiter.fused_moe as fmoe
        from aiter.jit.core import AITER_CONFIGS
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        shapes = _ptpc_shapes([384])
        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        tuner.untunedf = shapes
        tuner.keys = tuner.columns = shapes.columns.tolist()
        with tempfile.TemporaryDirectory() as directory:
            active, target = (
                Path(directory) / n for n in ("serving.csv", "output.csv")
            )
            shapes.to_csv(active, index=False)
            shapes.iloc[:0].to_csv(target, index=False)

            def measure(args):
                snapshot = Path(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE)
                self.assertTrue(snapshot.exists())
                self.assertNotIn(snapshot, (target, active))
                self.assertEqual(fmoe.cfg_2stages_stage2_fp8, ({}, {}))
                return [{"status": "ok", "e2e_us": 10}]

            with (
                mock.patch.dict(os.environ, AITER_CONFIG_FMOE=str(active)),
                mock.patch.object(tuner, "run_config", side_effect=measure),
            ):
                AITER_CONFIGS.get_config_file.cache_clear()
                try:
                    with tuner._e2e_serving_snapshot(target, set()) as (merged, _, _):
                        tuner._gfx942_e2e_baselines(
                            SimpleNamespace(tune_file=str(target)), shapes, merged
                        )
                    self.assertEqual(Path(AITER_CONFIGS.AITER_CONFIG_FMOE_FILE), active)
                    self.assertIsNone(fmoe.cfg_2stages_stage2_fp8)
                finally:
                    AITER_CONFIGS.get_config_file.cache_clear()

    def test_invalid_moe_reference_is_inconclusive(self):
        import torch

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        finite = torch.tensor([1.0])
        for value in (float("inf"), float("-inf"), float("nan")):
            invalid = torch.tensor([value])
            with self.subTest(value=value):
                self.assertEqual(
                    moe._invalid_output_status(invalid, finite),
                    "mismatch:nonfinite output",
                )
                self.assertEqual(
                    moe._invalid_output_status(finite, invalid),
                    "error:nonfinite reference",
                )
                self.assertEqual(
                    moe._invalid_output_status(invalid, invalid),
                    "error:nonfinite reference",
                )
        for empty in (torch.zeros_like(finite), finite[:0]):
            self.assertEqual(
                moe._invalid_output_status(empty, empty),
                "error:reference is all zeros or empty",
            )
        self.assertIsNone(moe._invalid_output_status(finite, finite))
        self.assertEqual(
            moe._invalid_output_status(torch.zeros_like(finite), finite),
            moe._ZERO_OUTPUT_ERROR,
        )

    def test_numeric_arch_placeholders_in_tuner_and_serving(self):
        import pandas as pd

        from aiter.moev2.dispatch.tuned import ensure_gfx_column
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import FmoeTuner

        tuner = FmoeTuner.__new__(FmoeTuner)
        tuner.keys = ["gfx", "cu_num"]
        numeric = pd.DataFrame({"gfx": [0, None], "cu_num": [80, 304]})
        for normalize in (ensure_gfx_column, tuner._normalize_tuned_identity):
            self.assertEqual(normalize(numeric)["gfx"].tolist(), ["gfx942", "gfx942"])
        self.assertEqual(numeric["gfx"].iloc[0], 0)

    def test_failed_baseline_retry_keeps_existing_selection(self):
        import tempfile

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        shapes = _ptpc_shapes([32, 64, 128, 256], index=[2, 4, 6, 8])
        tuner.keys = shapes.columns.tolist()
        failed = {"status": "error", "e2e_us": -1}
        good = {"status": "ok", "e2e_us": 90.0}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tuned.csv"
            shapes.iloc[:2].to_csv(output, index=False)
            with mock.patch.object(
                tuner,
                "_run_config_for_shapes",
                side_effect=[[good, failed, failed, failed], [failed, good, failed]],
            ) as measure:
                result = tuner._gfx942_e2e_baselines(None, shapes, output)
            self.assertEqual(result, {2: good, 6: good})
            self.assertEqual(
                measure.call_args.args[1]["token"].tolist(), [64, 128, 256]
            )

    def test_failed_baselines_retry_mismatches_and_fallback_only_rows(self):
        import tempfile

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.FmoeTuner.__new__(moe.FmoeTuner)
        shapes = _ptpc_shapes([32, 64, 128, 256, 512, 1024])
        tuner.keys = shapes.columns.tolist()
        mismatch = {"status": "mismatch:catastrophic err_ratio=1", "e2e_us": 37.0}
        error = {"status": "error:launch", "e2e_us": -1}
        bad_reference = {"status": "error:nonfinite reference", "e2e_us": 37.0}
        bad_output = {"status": "mismatch:nonfinite output", "e2e_us": 37.0}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "tuned.csv"
            shapes.assign(_tag=["", "flydsl_fallback", "", "0", "", ""]).to_csv(
                output, index=False
            )
            with mock.patch.object(
                tuner,
                "_run_config_for_shapes",
                side_effect=[
                    [mismatch, error, error, mismatch, bad_reference, bad_output],
                    [mismatch, error, mismatch, error, bad_reference, bad_reference],
                ],
            ):
                result = tuner._gfx942_e2e_baselines(None, shapes, output)
            self.assertEqual(result, {0: mismatch})

    def test_grouped_retune_cu_only_shapes_use_current_arch(self):
        import tempfile

        import pandas as pd

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        tuner = moe.GroupedFmoeTuner.__new__(moe.GroupedFmoeTuner)
        tuner.keys = ["gfx", "cu_num", "token"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "untuned.csv"
            output = Path(directory) / "tuned.csv"
            pd.DataFrame({"cu_num": [256, 80], "token": [32, 64]}).to_csv(
                source, index=False
            )
            args = SimpleNamespace(
                all=True, untune_file=str(source), tune_file=str(output), verbose=False
            )
            with (
                mock.patch.object(tuner, "get_gfx", return_value="gfx1250"),
                mock.patch.object(tuner, "get_cu_num", return_value=256),
                mock.patch.object(
                    tuner,
                    "get_tuned_gemm_list",
                    return_value=pd.DataFrame(columns=tuner.keys),
                ),
            ):
                for table in (source, output):
                    args.tune_file = str(table)
                    with self.subTest(table=table.name):
                        tuner.pre_process(args)
                        self.assertEqual(
                            tuner.untunedf.to_dict("records"),
                            [{"gfx": "gfx1250", "cu_num": 256, "token": 32}],
                        )

                stored = pd.DataFrame(
                    {"gfx": ["0", "gfx950"], "cu_num": [256, 256], "token": [32, 64]}
                )
                stored.to_csv(source, index=False)
                args.tune_file = str(source)
                tuner.pre_process(args)
                self.assertEqual(tuner.untunedf["token"].tolist(), [32])
                self.assertEqual(tuner.tunedf["gfx"].tolist(), ["gfx950"])


class TestMxfp4ActivationPrecision(unittest.TestCase):
    def setUp(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        self.moe = moe
        self.row = {
            "gfx": "gfx950",
            "cu_num": 256,
            "token": 64,
            "model_dim": 512,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": str(moe.dtypes.bf16),
            "q_dtype_a": "torch.float8_e4m3fn",
            "q_dtype_w": str(moe.dtypes.fp4x2),
            "q_type": str(moe.QuantType.per_1x32),
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        self.tuner = moe.Mxfp4FlydslTuner.__new__(moe.Mxfp4FlydslTuner)
        self.tuner.keys = list(self.row)
        self.tuner._configuration = {"swiglu_limit": None}

    def test_pairs_match_csv_precision_and_sort_block(self):
        from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

        for dtype, precision in (
            (str(self.moe.dtypes.fp4x2), "fp4"),
            ("torch.float8_e4m3fn", "fp8"),
        ):
            row = dict(self.row, q_dtype_a=dtype)
            self.assertIsNone(self.tuner._unsupported_row_reason(row))
            for full in (False, True):
                with self.subTest(precision=precision, full=full):
                    candidates = self.tuner._candidate_rows(row, full_search=full)
                    self.assertTrue(candidates)
                    # BM16 has no FP8 variant, so A8W4 keeps every larger BM.
                    if precision == "fp8":
                        self.assertEqual(
                            {c["block_m"] for c in candidates}, {32, 64, 128}
                        )
                    if not full:
                        plan = self.tuner._staged_candidate_plan(row)
                        self.assertEqual(len(plan.pairs), len(candidates))
                    for candidate in candidates:
                        g1 = self.moe._parse_mxfp4_g1_kname(candidate["kernelName1"])
                        g2 = parse_flydsl_v2_gemm2_kernel(candidate["kernelName2"])
                        self.assertEqual(
                            (g1["a_dtype"], g1["out_dtype"]), (precision,) * 2
                        )
                        self.assertEqual(
                            (g2["a_dtype"], g2["b_dtype"]), (precision, "fp4")
                        )
                        self.assertEqual(g1["BM"], g2["tile_m"])
                        self.assertEqual(g1["BM"], g2["sort_block_m"])

    def test_a8w4_validates_activation_and_weight_layout(self):
        self.assertIsNone(
            self.tuner._unsupported_row_reason(dict(self.row, gate_mode="interleave"))
        )
        for column, value in (
            ("gate_mode", "separated"),
            ("q_dtype_a", "torch.float16"),
            ("q_dtype_w", "torch.float8_e4m3fn"),
        ):
            with self.subTest(column=column):
                reason = self.tuner._unsupported_row_reason(
                    dict(self.row, **{column: value})
                )
                self.assertIn(column, reason)

        candidate = self.tuner._candidate_rows(self.row)[0]
        candidate["kernelName2"] = candidate["kernelName2"].replace("afp8", "afp4")
        with self.assertRaisesRegex(ValueError, "GEMM2 a_dtype must be fp8"):
            self.moe.build_staged_candidate_plan(self.row, [candidate])

    def test_ep_drops_scatter_and_partial_dispatch_buffers(self):
        from aiter.ops.flydsl.mxfp4_kname import parse_flydsl_v2_gemm2_kernel

        situv2 = dict(self.row, act_type="ActivationType.Situv2")

        def epilogs(tuner):
            return {
                parse_flydsl_v2_gemm2_kernel(c["kernelName2"])["epilog"]
                for c in tuner._candidate_rows(situv2)
            }

        self.assertIn("scatter", epilogs(self.tuner))
        self.tuner._configuration = {"swiglu_limit": None, "ep_size": 32}
        self.assertEqual(epilogs(self.tuner), {"atomic", "reduce"})
        self.assertIsNone(self.tuner._unsupported_row_reason(situv2))
        self.assertIn(
            "multiple of 32",
            self.tuner._unsupported_row_reason(dict(situv2, token=48)),
        )
        self.assertIn("SiTUv2", self.tuner._unsupported_row_reason(self.row))
        self.assertEqual(self.moe.Mxfp4FlydslTuner._stage2_ep_args({}), {})
        ep_data = {"expert_mask": "mask", "topk_ids": "ids"}
        self.assertEqual(
            self.moe.Mxfp4FlydslTuner._stage2_ep_args(ep_data),
            {"expert_mask": "mask", "topk_ids": "ids", "use_valid_token_count": True},
        )

    def test_ep_drops_bm16_for_both_precisions(self):
        a8w4 = dict(self.row, act_type="ActivationType.Situv2")
        a4w4 = dict(a8w4, q_dtype_a=str(self.moe.dtypes.fp4x2))

        def block_ms(row):
            return {c["block_m"] for c in self.tuner._candidate_rows(row)}

        self.assertIn(16, block_ms(dict(a4w4, token=4)))
        self.tuner._configuration = {"swiglu_limit": None, "ep_size": 32}
        # Rank 0 gets about 4 local routes over 8 experts, so M_est is 1, which
        # the M_est rules hand to BM16 only.
        self.assertLess(self.tuner._m_est(a4w4), 4)
        for row in (a4w4, a8w4):
            with self.subTest(q_dtype_a=row["q_dtype_a"]):
                self.assertIsNone(self.tuner._unsupported_row_reason(row))
                self.assertEqual(block_ms(row), {32, 64, 128})

    def test_fast_scan_prepares_mxfp8_shared_fixture(self):
        args = SimpleNamespace(
            fast_scan=True, timeout=0, warmup=1, iters=2, errRatio=0.1
        )
        candidate = self.tuner._candidate_rows(self.row)[0]

        def run_candidate(row, result, args, **kwargs):
            self.assertEqual(kwargs["data"], "mxfp8 fixture")
            self.assertEqual(kwargs["reference"], "mxfp8 reference")
            result.update(us=1.0, _err=0.01)
            return 1.0

        with (
            mock.patch.object(self.tuner, "_candidate_rows", return_value=[candidate]),
            mock.patch.object(self.tuner, "_precompile_candidates"),
            mock.patch.object(
                self.tuner, "_prepare_case", return_value="mxfp8 fixture"
            ) as prepare,
            mock.patch.object(self.tuner, "_torch_ref", return_value="mxfp8 reference"),
            mock.patch.object(self.tuner, "_run_candidate", side_effect=run_candidate),
        ):
            winner = self.tuner._tune_one_shape(self.row, args)

        self.assertEqual(prepare.call_args.kwargs["a_dtype"], "fp8")
        self.assertEqual(winner["kernelName1"], candidate["kernelName1"])


class TestCkBlockscaleSplitkCandidates(unittest.TestCase):
    def setUp(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as moe

        self.moe = moe
        self.tuner = moe.FmoeTuner("testFmoe", [], [], "test splitk")
        self.tuner.swiglu_limit = None

    def _stage1_tasks(self, act_type, model_dim=6144):
        moe = self.moe
        key = (
            "gfx950",
            256,
            1,
            model_dim,
            256,
            257,
            9,
            act_type,
            moe.dtypes.bf16,
            moe.dtypes.fp8,
            moe.dtypes.fp8,
            moe.QuantType.per_1x128,
            1,
            0,
        )
        tasks = self.tuner.gen_2stages_task(key, [16, 32, 64, 128])
        return [task for task in tasks if task[0][1] == "stage1"]

    def test_eligible_keys_queue_splitk_tasks(self):
        Act = self.moe.ActivationType
        # Splits 2..8 that leave model_dim // splitk a multiple of 128.
        for act_type in (Act.Silu, Act.Gelu):
            for model_dim, splits in ((6144, {2, 3, 4, 6, 8}), (7168, {2, 4, 7, 8})):
                with self.subTest(act_type=act_type, model_dim=model_dim):
                    tasks = self._stage1_tasks(act_type, model_dim)
                    splitk_tasks = [t for t in tasks if t[5].get("splitk")]
                    self.assertTrue(splitk_tasks)
                    self.assertEqual({t[5]["splitk"] for t in splitk_tasks}, splits)
                    for task in tasks:
                        tag, kernel, kwargs = task[0], task[4][3], task[5]
                        if kwargs["splitk"]:
                            self.assertIn("Splitk", kernel)
                            self.assertEqual(tag[2], f"{kernel}_sk{kwargs['splitk']}")
                        else:
                            self.assertNotIn("Splitk", kernel)
                            self.assertEqual(tag[2], kernel)
                    # fp8 output: a byte comparison rejects correct split-K results.
                    self.assertTrue(
                        all(t[12] is self.moe.cosine_diff_compare for t in tasks)
                    )

    def test_ineligible_keys_queue_no_splitk_tasks(self):
        Act = self.moe.ActivationType
        cases = (
            ("clamped", Act.Silu, 6144, 7.0),
            ("gelu_tanh", Act.GeluTanh, 6144, None),
            ("no_valid_split", Act.Silu, 11 * 128, None),
        )
        for name, act_type, model_dim, limit in cases:
            with self.subTest(case=name):
                self.tuner.swiglu_limit = limit
                tasks = self._stage1_tasks(act_type, model_dim)
                self.assertTrue(tasks)
                self.assertFalse([t[0][2] for t in tasks if t[5].get("splitk")])
                self.assertFalse([t[0][2] for t in tasks if "_sk" in t[0][2]])


class TestMxfp4AccuracyFunnel(unittest.TestCase):
    @staticmethod
    def _candidate(name):
        return {"kernelName1": f"g1_{name}", "kernelName2": f"g2_{name}", "us": 0}

    @staticmethod
    def _pipeline_data():
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        # Timing passes each pipeline input to run_perftest positionally.
        inputs = gemm_moe_tune.Mxfp4FlydslTuner._PORT_E2E_INPUTS
        return {key: f"fixture:{key}" for key in inputs}

    def test_performance_finalists_keep_global_fastest(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        candidates = [self._candidate(f"candidate_{i}") for i in range(6)]
        for index, candidate in enumerate(candidates):
            candidate.update(us=100.0 + index * 0.2, err1=0.01 * (6 - index))

        finalists = gemm_moe_tune._select_mxfp4_performance_finalists(
            candidates, finalist_count=5
        )

        self.assertEqual(
            [candidate["us"] for candidate in finalists],
            [100.0, 100.2, 100.4, 100.6, 100.8],
        )
        self.assertIs(finalists[0], candidates[0])

    def test_final_global_gate_prefers_accuracy_without_chaining(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        fastest = self._candidate("fastest")
        fastest.update(us=100.0, err1=0.03)
        accurate_tie = self._candidate("accurate_tie")
        accurate_tie.update(us=100.9, err1=0.01)
        chained_only = self._candidate("chained_only")
        chained_only.update(us=101.8, err1=0.001)

        selected = gemm_moe_tune._select_mxfp4_finalist(
            [chained_only, fastest, accurate_tie]
        )

        self.assertIs(selected, accurate_tie)

    def test_final_global_gate_includes_exactly_one_percent(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        fastest = self._candidate("fastest")
        fastest.update(us=100.0, err1=0.03)
        accurate_boundary = self._candidate("accurate_boundary")
        accurate_boundary.update(us=101.0, err1=0.01)

        selected = gemm_moe_tune._select_mxfp4_finalist([fastest, accurate_boundary])

        self.assertIs(selected, accurate_boundary)

    def test_accuracy_promotion_selects_best_candidate_outside_speed_set(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        fast = self._candidate("fast")
        fast.update(us=100.0, err1=0.03)
        speed_finalist = self._candidate("speed_finalist")
        speed_finalist.update(us=100.5, err1=0.02)
        accuracy_candidate = self._candidate("accuracy_candidate")
        accuracy_candidate.update(us=102.0, err1=0.001)

        promoted = gemm_moe_tune._select_mxfp4_accuracy_promotion(
            [fast, speed_finalist, accuracy_candidate],
            [fast, speed_finalist],
        )

        self.assertIs(promoted, accuracy_candidate)

    def test_accuracy_promotion_skips_accurate_speed_finalist(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        globally_accurate = self._candidate("globally_accurate")
        globally_accurate.update(us=100.0, err1=0.001)
        next_accurate = self._candidate("next_accurate")
        next_accurate.update(us=102.0, err1=0.002)
        less_accurate = self._candidate("less_accurate")
        less_accurate.update(us=103.0, err1=0.01)

        promoted = gemm_moe_tune._select_mxfp4_accuracy_promotion(
            [globally_accurate, next_accurate, less_accurate],
            [globally_accurate],
        )

        self.assertIs(promoted, next_accurate)

    def test_inaccurate_candidate_is_rejected_before_timing(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        row = {
            "expert": 8,
            "model_dim": 256,
            "inter_dim": 256,
            "token": 1,
            "topk": 2,
            "act_type": "ActivationType.Silu",
        }
        args = SimpleNamespace(fast_scan=True, errRatio=0.1, warmup=1, iters=1)
        with (
            mock.patch.object(tuner, "_port_e2e", return_value="output"),
            mock.patch.object(gemm_moe_tune, "cosine_diff_compare", return_value=0.2),
            mock.patch(
                "aiter.test_common.run_perftest",
                side_effect=AssertionError("inaccurate candidate was timed"),
            ),
            self.assertRaisesRegex(RuntimeError, "cosine err_ratio"),
        ):
            tuner._run_candidate(
                row,
                self._candidate("bad"),
                args,
                data="fixture",
                reference="reference",
            )

    def test_finalists_are_revalidated_and_failures_are_discarded(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        fast = self._candidate("fast_bad")
        accurate = self._candidate("accurate")
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        calls = []

        def run_candidate(_row, candidate, _args, **kwargs):
            calls.append((candidate["kernelName1"], kwargs))
            if kwargs.get("num_iters") == 10:
                candidate["us"] = 1.0 if "fast_bad" in candidate["kernelName1"] else 2.0
                return candidate["us"]
            if "fast_bad" in candidate["kernelName1"]:
                raise gemm_moe_tune.Mxfp4AccuracyError("finalist accuracy regression")
            candidate["us"] = 2.0
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=[fast, accurate]),
            mock.patch.object(
                tuner, "_precompile_candidates", return_value=(2, 0)
            ) as precompile,
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            best = tuner._tune_one_shape(row, args)

        self.assertEqual(best["kernelName1"], "g1_accurate")
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(kwargs["reference"] == "reference" for _, kwargs in calls))
        self.assertEqual([call[1]["num_warmup"] for call in calls], [1, 1, 0, 0])
        self.assertEqual([call[1]["num_iters"] for call in calls], [10, 10, 100, 100])
        precompile.assert_called_once()

    def test_finalist_failures_backfill_from_coarse_survivors(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        candidates = [self._candidate(f"candidate_{i}") for i in range(1, 5)]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        calls = []

        def run_candidate(_row, candidate, _args, **kwargs):
            name = candidate["kernelName1"]
            calls.append((name, kwargs["num_iters"]))
            if kwargs["num_iters"] == 10:
                order = {
                    "g1_candidate_1": (1.0, 0.01),
                    "g1_candidate_2": (2.0, 0.02),
                    "g1_candidate_3": (3.0, 0.001),
                    "g1_candidate_4": (4.0, 0.002),
                }
                candidate["us"], candidate["err1"] = order[name]
                return candidate["us"]
            if name in {"g1_candidate_1", "g1_candidate_2", "g1_candidate_3"}:
                raise gemm_moe_tune.Mxfp4AccuracyError("final validation failed")
            candidate["us"] = 4.0
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(4, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            best = tuner._tune_one_shape(row, args)

        self.assertEqual(best["kernelName1"], "g1_candidate_4")
        self.assertEqual(
            [name for name, iters in calls if iters == 100],
            [
                "g1_candidate_1",
                "g1_candidate_2",
                "g1_candidate_3",
                "g1_candidate_4",
            ],
        )

    def test_backfill_is_latency_ordered_after_accuracy_promotion(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        candidates = [self._candidate(f"candidate_{i}") for i in range(10)]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=5,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        final_calls = []

        def run_candidate(_row, candidate, _args, **kwargs):
            name = candidate["kernelName1"]
            index = int(name.rsplit("_", 1)[1])
            if kwargs["num_iters"] == 10:
                candidate["us"] = 100.0 + index * 0.1
                candidate["err1"] = 0.001 if index == 9 else 0.01 + index * 1e-4
                return candidate["us"]

            final_calls.append(name)
            if index in {*range(5), 9}:
                raise gemm_moe_tune.Mxfp4AccuracyError("final validation failed")
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(10, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            tuner._tune_one_shape(row, args)

        self.assertEqual(
            final_calls,
            [
                "g1_candidate_0",
                "g1_candidate_1",
                "g1_candidate_2",
                "g1_candidate_3",
                "g1_candidate_4",
                "g1_candidate_9",
                "g1_candidate_5",
                "g1_candidate_6",
                "g1_candidate_7",
                "g1_candidate_8",
            ],
        )

    def test_warmup_outputs_are_accuracy_checks_outside_timing(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        # _run_candidate finishes by building the tuned row through calculate(),
        # which needs the real 14-column key layout.
        tuner = gemm_moe_tune.Mxfp4FlydslTuner(
            "testMxfp4",
            [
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
            ],
            [],
            "test parser",
        )
        args = SimpleNamespace(fast_scan=True, errRatio=0.1, warmup=1, iters=10)
        row = {
            "gfx": "gfx950",
            "cu_num": 256,
            "expert": 8,
            "model_dim": 256,
            "inter_dim": 256,
            "token": 1,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }

        def run_perftest(operation, *inputs, **kwargs):
            self.assertEqual(kwargs["num_warmup"], 0)
            self.assertEqual(kwargs["num_iters"], 10)
            self.assertFalse(kwargs.get("use_cuda_event", False))
            self.assertEqual(kwargs["profile_warm_iters"], 0)
            self.assertEqual(kwargs["num_rotate_args"], 1)
            return operation(*inputs), 7.0

        with (
            mock.patch.object(
                tuner, "_port_e2e", side_effect=["warm", "timed"]
            ) as port,
            mock.patch.object(
                gemm_moe_tune,
                "cosine_diff_compare",
                side_effect=[0.01, 0.02],
            ) as compare,
            mock.patch("aiter.test_common.run_perftest", side_effect=run_perftest),
        ):
            candidate = self._candidate("accurate")
            candidate.update(err1=0.03, err2=0.025, block_m=16)
            tuner._run_candidate(
                row,
                candidate,
                args,
                data=self._pipeline_data(),
                reference="reference",
                num_warmup=1,
                num_iters=10,
            )

        self.assertEqual(port.call_count, 2)
        self.assertEqual(compare.call_count, 2)
        # err1/err2 keep the upstream percent-string display format; the raw
        # ratio used by the funnel lives in the private _err key.
        self.assertEqual(candidate["err1"], "3.0%")
        self.assertEqual(candidate["err2"], "3.0%")
        self.assertEqual(candidate["_err"], 0.03)

    def test_shared_reference_uses_tuned_swiglu_limit(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=1,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        limits = []

        def torch_ref(_data, _topk, _dtype, _activation, swiglu_limit=None):
            limits.append(swiglu_limit)
            return "reference"

        def run_candidate(_row, candidate, _args, **kwargs):
            candidate["us"] = 1.0
            return 1.0

        with (
            mock.patch.dict(os.environ, {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"}),
            mock.patch.object(
                tuner, "_candidate_rows", return_value=[self._candidate("accurate")]
            ),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(1, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", side_effect=torch_ref),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            tuner._tune_one_shape(row, args)

        # The shared fast-scan reference must apply the same clamp that every
        # candidate's kernel launch applies, or setting the tuning limit rejects
        # all candidates against an unclamped reference.
        self.assertEqual(limits, [3.5])

    def test_candidate_kernel_and_reference_share_the_tuned_swiglu_limit(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        tuner.keys = [
            "token",
            "model_dim",
            "inter_dim",
            "expert",
            "topk",
            "act_type",
        ]
        args = SimpleNamespace(fast_scan=False, errRatio=0.1, warmup=1, iters=10)
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
        }
        limits = []

        def port_e2e(*_args, **kwargs):
            limits.append(kwargs.get("swiglu_limit"))
            return "out"

        with (
            mock.patch.dict(os.environ, {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"}),
            mock.patch.object(tuner, "_port_e2e", side_effect=port_e2e),
            mock.patch.object(tuner, "_torch_ref", return_value="ref") as torch_ref,
            mock.patch.object(gemm_moe_tune, "cosine_diff_compare", return_value=0.01),
            mock.patch.object(tuner, "calculate", return_value=(0.0, 0.0)),
            mock.patch(
                "aiter.test_common.run_perftest",
                side_effect=lambda operation, *inputs, **kwargs: (
                    operation(*inputs),
                    5.0,
                ),
            ),
        ):
            candidate = self._candidate("accurate")
            candidate.update(block_m=16)
            tuner._run_candidate(row, candidate, args, data=self._pipeline_data())

        # Kernel launch and reference must clamp identically, otherwise the
        # accuracy gate compares two different functions.
        self.assertEqual(limits, [3.5, 3.5])
        self.assertEqual(torch_ref.call_args.kwargs["swiglu_limit"], 3.5)

    def test_finalist_retime_preserves_unrounded_coarse_error(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        tuner.keys = [
            "token",
            "model_dim",
            "inter_dim",
            "expert",
            "topk",
            "act_type",
        ]
        args = SimpleNamespace(fast_scan=False, errRatio=0.1, warmup=1, iters=10)
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
        }
        candidate = self._candidate("fastest")
        candidate.update(
            block_m=16,
            err1="1.1%",
            err2="1.1%",
            _err=0.01149,
        )
        with (
            mock.patch.dict(os.environ, {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"}),
            mock.patch.object(tuner, "_port_e2e", return_value="out"),
            mock.patch.object(tuner, "_torch_ref", return_value="ref"),
            mock.patch.object(gemm_moe_tune, "cosine_diff_compare", return_value=0.010),
            mock.patch.object(tuner, "calculate", return_value=(0.0, 0.0)),
            mock.patch(
                "aiter.test_common.run_perftest",
                side_effect=lambda operation, *inputs, **kwargs: (
                    operation(*inputs),
                    5.0,
                ),
            ),
        ):
            tuner._run_candidate(row, candidate, args, data=self._pipeline_data())

        # The retime measured 0.010, but the coarse pass already saw 0.01149.
        # Keeping the raw value stops a 1.1% display string (0.011) from
        # rounding the candidate below a slower one with a true 0.01120.
        self.assertEqual(candidate["_err"], 0.01149)
        self.assertEqual(candidate["err1"], "1.1%")
        self.assertEqual(candidate["err2"], "1.1%")

    def test_accuracy_failure_rejects_only_the_candidate(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        candidates = [self._candidate("bad"), self._candidate("good")]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(2, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate") as run_candidate,
            mock.patch("builtins.print"),
        ):

            def candidate_result(_row, candidate, _args, **kwargs):
                if "bad" in candidate["kernelName1"]:
                    raise gemm_moe_tune.Mxfp4AccuracyError("warmup failed")
                candidate.update(us=2.0, err1=0.01, err2=0.01)
                return 2.0

            run_candidate.side_effect = candidate_result
            result = tuner._tune_one_shape(row, args)

        self.assertEqual(run_candidate.call_count, 3)
        self.assertEqual(result["kernelName1"], "g1_good")
        self.assertEqual(result["us"], 2.0)

    def test_shape_fails_only_when_no_accurate_candidate_survives(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        tuner.keys = ["token", "model_dim", "inter_dim", "expert", "topk"]
        candidates = [self._candidate("bad-1"), self._candidate("bad-2")]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=2,
            timeout=0,
            errRatio=0.1,
            warmup=2,
            iters=101,
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(2, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(
                tuner,
                "_run_candidate",
                side_effect=gemm_moe_tune.Mxfp4AccuracyError("warmup failed"),
            ) as run_candidate,
            mock.patch("builtins.print"),
        ):
            result = tuner._tune_one_shape(row, args)

        self.assertEqual(run_candidate.call_count, 2)
        self.assertEqual(result["us"], tuner.INVALID_TIME)
        self.assertTrue(result["kernelName1"].startswith("FAILED:"))


class TestGlm53TunedArtifact(unittest.TestCase):
    def test_token_one_row_matches_validated_coupled_winner(self):
        config = REPO_ROOT / "aiter/configs/model_configs/glm53_fp4_tuned_fmoe.csv"
        with config.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        token_one = next(row for row in rows if row["token"] == "1")

        self.assertEqual(len(rows), 16)
        self.assertEqual(
            token_one["kernelName1"],
            "flydsl_mxmoe_g1_a4w4_16x256x256_f16in_nt",
        )
        self.assertEqual(
            token_one["kernelName2"],
            "flydsl_moe2_layout_afp4_wfp4_bf16_t16x128x256_atomic_nt_sbm16",
        )
        self.assertGreater(float(token_one["us"]), 0.0)
        self.assertEqual(float(token_one["us1"]), float(token_one["us"]))
        self.assertEqual(float(token_one["us2"]), 0.0)
        self.assertGreater(float(token_one["err1"]), 0.0)
        self.assertGreater(float(token_one["err2"]), 0.0)

    def test_in_memory_jobs_match_file_parser(self):
        from aiter.aot.flydsl.mxfp4_moe import _job_key, jobs_from_rows, parse_csv

        config = REPO_ROOT / "aiter/configs/model_configs/glm53_fp4_tuned_fmoe.csv"
        with config.open(newline="") as handle:
            rows = list(csv.DictReader(handle))

        file_jobs = parse_csv(str(config))
        row_jobs = jobs_from_rows(rows)

        # The tuner feeds candidate rows through jobs_from_rows instead of a CSV
        # file, so the in-memory path must select exactly the jobs the shipped
        # file parser selects, stage-2 bias variants included.
        self.assertEqual(
            [_job_key(job) for job in row_jobs],
            [_job_key(job) for job in file_jobs],
        )
        no_bias_jobs = jobs_from_rows(rows, include_bias_variants=False)
        self.assertLess(len(no_bias_jobs), len(file_jobs))
        self.assertLessEqual(
            {_job_key(job) for job in no_bias_jobs},
            {_job_key(job) for job in file_jobs},
        )


class TestParallelMxfp4Precompile(unittest.TestCase):
    def test_uses_forkserver_pool_and_reports_failed_cache_jobs(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        row = {"token": 1, "model_dim": 256}
        candidates = [{"kernelName1": "g1", "kernelName2": "g2"}]
        jobs = [
            {"kernel_name": "g1"},
            {"kernel_name": "g2"},
            {"kernel_name": "g3"},
        ]
        results = [
            {
                "kernel_name": "batch 1",
                "compile_time": 1.0,
                "results": [
                    {"kernel_name": "g1", "compile_time": 0.5},
                    {"kernel_name": "g3", "compile_time": None},
                ],
            },
            {
                "kernel_name": "batch 2",
                "compile_time": 0.5,
                "results": [{"kernel_name": "g2", "compile_time": 0.5}],
            },
        ]
        with (
            mock.patch(
                "aiter.aot.flydsl.mxfp4_moe.jobs_from_rows", return_value=jobs
            ) as jobs_from_rows,
            mock.patch(
                "aiter.aot.flydsl.common.run_jobs_parallel", return_value=results
            ) as run_jobs_parallel,
            mock.patch("aiter.aot.flydsl.common.get_max_workers", return_value=2),
            mock.patch("builtins.print"),
        ):
            total, failed = tuner._precompile_candidates(row, candidates)

        self.assertEqual((total, failed), (3, 1))
        jobs_from_rows.assert_called_once_with(
            [{"token": 1, "model_dim": 256, **candidates[0]}],
            include_bias_variants=False,
        )
        self.assertEqual(
            run_jobs_parallel.call_args.args[1],
            [{"jobs": [jobs[0], jobs[2]]}, {"jobs": [jobs[1]]}],
        )
        self.assertEqual(
            run_jobs_parallel.call_args.kwargs["start_method"], "forkserver"
        )

    def test_precompile_failure_preserves_runtime_jit_fallback(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        with (
            mock.patch(
                "aiter.aot.flydsl.mxfp4_moe.jobs_from_rows",
                side_effect=RuntimeError("compiler unavailable"),
            ),
            mock.patch("builtins.print") as output,
        ):
            result = tuner._precompile_candidates({}, [{}])

        self.assertEqual(result, (0, 0))
        self.assertIn("falling back to runtime JIT", output.call_args.args[0])

    def test_flydsl_aot_pool_honors_explicit_worker_budget(self):
        from aiter.aot.flydsl import common

        with mock.patch.dict(os.environ, {"AITER_MAX_JOBS": "7"}, clear=False):
            self.assertEqual(common.get_max_workers(23), 7)

    def test_precompile_applies_tuning_swiglu_limit_to_stage1_jobs(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)
        jobs = [
            {"stage": 1, "act": "swiglu", "swiglu_limit": 7.0},
            {"stage": 1, "act": "silu", "swiglu_limit": float("inf")},
            {"stage": 2},
        ]
        with (
            mock.patch.dict(
                os.environ,
                {"AITER_MXFP4_TUNE_SWIGLU_LIMIT": "3.5"},
                clear=False,
            ),
            mock.patch("aiter.aot.flydsl.mxfp4_moe.jobs_from_rows", return_value=jobs),
            mock.patch(
                "aiter.aot.flydsl.common.run_jobs_parallel",
                return_value=[{"results": []}],
            ) as run_jobs_parallel,
            mock.patch("aiter.aot.flydsl.common.get_max_workers", return_value=1),
            mock.patch("builtins.print"),
        ):
            tuner._precompile_candidates({}, [{}])

        # The scan JITs on a cache miss, so the precompiled closure scalar must
        # match the runtime launch limit instead of jobs_from_rows' defaults.
        precompiled = run_jobs_parallel.call_args.args[1][0]["jobs"]
        self.assertEqual(precompiled[0]["swiglu_limit"], 3.5)
        self.assertEqual(precompiled[1]["swiglu_limit"], 3.5)
        self.assertNotIn("swiglu_limit", precompiled[2])


class TestMoePowerRanking(unittest.TestCase):
    def test_power_rank_orders_pairs_by_stage_energy(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {
                    "kernelName1": "fast_hot",
                    "kernelName2": "stage2_a",
                    "us1": 40.0,
                    "us2": 20.0,
                    "us": 60.0,
                    "watts1": 700.0,
                    "watts2": 700.0,
                    "tflops": 100.0,
                },
                {
                    "kernelName1": "slower_cooler",
                    "kernelName2": "stage2_b",
                    "us1": 50.0,
                    "us2": 20.0,
                    "us": 70.0,
                    "watts1": 400.0,
                    "watts2": 400.0,
                    "tflops": 80.0,
                },
                {
                    "kernelName1": "one_stage",
                    "kernelName2": None,
                    "us1": 55.0,
                    "us2": 0.0,
                    "us": 55.0,
                    "watts1": 500.0,
                    "watts2": float("nan"),
                    "tflops": 90.0,
                },
            ]
        )
        ranked = rank_moe_pairs(pairs, POWER)
        # one_stage 55*500 = 27500, slower_cooler 50*400+20*400 = 28000,
        # fast_hot 40*700+20*700 = 42000.
        self.assertEqual(
            list(ranked["kernelName1"]),
            ["one_stage", "slower_cooler", "fast_hot"],
        )
        self.assertEqual(list(ranked["rank"]), [1, 2, 3])
        self.assertEqual(float(ranked.iloc[0]["energy"]), 27500.0)
        self.assertAlmostEqual(float(ranked.iloc[0]["watts"]), 500.0, places=3)
        self.assertAlmostEqual(
            float(ranked.iloc[0]["tflops_per_w"]), 90 / 500, places=5
        )

    def test_latency_rank_ignores_energy_order(self):
        import pandas as pd

        from aiter.utility.selection_policy import LATENCY
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {
                    "kernelName1": "slow",
                    "us1": 80.0,
                    "us2": 0.0,
                    "us": 80.0,
                    "watts1": 100.0,
                },
                {
                    "kernelName1": "fast",
                    "us1": 40.0,
                    "us2": 0.0,
                    "us": 40.0,
                    "watts1": 600.0,
                },
            ]
        )
        ranked = rank_moe_pairs(pairs, LATENCY)
        # Latency keeps the -o2 profile exactly as main writes it: same
        # columns, same row order, no rank or energy columns.
        self.assertEqual(list(ranked.columns), list(pairs.columns))
        self.assertEqual(list(ranked["kernelName1"]), ["slow", "fast"])
        self.assertEqual(LATENCY.sort_frame(ranked).iloc[0]["kernelName1"], "fast")

    def test_unmeasured_power_sorts_last(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {"kernelName1": "no_watts", "us1": 10.0, "us2": 10.0, "us": 20.0},
                {
                    "kernelName1": "measured",
                    "us1": 30.0,
                    "us2": 10.0,
                    "us": 40.0,
                    "watts1": 500.0,
                    "watts2": 500.0,
                },
            ]
        )
        ranked = rank_moe_pairs(pairs, POWER)
        self.assertEqual(ranked.iloc[0]["kernelName1"], "measured")
        self.assertTrue(pd.isna(ranked.iloc[1]["energy"]))

    def test_pair_with_an_eager_stage_ranks_behind_graph_pairs(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        def pair(name, watts, sample1, sample2="graph", us2=10.0):
            return {
                "kernelName1": name,
                "us1": 10.0,
                "us2": us2,
                "us": 10.0 + us2,
                "watts1": watts,
                "watts2": watts,
                "power_sample1": sample1,
                "power_sample2": sample2,
            }

        ranked = rank_moe_pairs(
            pd.DataFrame(
                [
                    pair("eager_cheap", 100.0, "graph", "eager"),
                    pair("graph_hot", 900.0, "graph"),
                    pair("graph_cool", 500.0, "graph"),
                    # Stage 2 did not run, so its blank sample does not count.
                    pair("one_stage", 600.0, "graph", "", us2=0.0),
                ]
            ),
            POWER,
        )
        self.assertEqual(
            list(ranked["kernelName1"]),
            ["one_stage", "graph_cool", "graph_hot", "eager_cheap"],
        )
        self.assertEqual(
            list(ranked["power_sample"]), ["graph", "graph", "graph", "eager"]
        )

    def test_all_eager_pairs_rank_by_energy(self):
        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import rank_moe_pairs

        pairs = pd.DataFrame(
            [
                {
                    "kernelName1": name,
                    "us1": 10.0,
                    "us2": 10.0,
                    "us": 20.0,
                    "watts1": watts,
                    "watts2": watts,
                    "power_sample1": "eager",
                    "power_sample2": "eager",
                }
                for name, watts in (("hot", 800.0), ("cool", 300.0))
            ]
        )
        self.assertEqual(
            list(rank_moe_pairs(pairs, POWER)["kernelName1"]), ["cool", "hot"]
        )


class TestPowerSelectionGaps(unittest.TestCase):
    def test_candidate_beats_uses_energy_only_in_power_mode(self):
        from aiter.utility.tune_result import candidate_beats

        hot = {"us": 10.0, "watts": 1000.0}
        cool = {"us": 20.0, "watts": 200.0}
        self.assertTrue(candidate_beats(hot, cool, True))
        self.assertFalse(candidate_beats(cool, hot, True))
        self.assertFalse(candidate_beats(hot, cool, False))
        self.assertTrue(candidate_beats(hot, {"us": 9.0, "watts": 5000.0}, False))
        self.assertTrue(candidate_beats(None, hot, True))

    def test_grouped_power_keeps_lower_energy_tile(self):
        import pandas as pd

        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.GroupedFmoeTuner.__new__(gemm_moe_tune.GroupedFmoeTuner)
        hot = {"tile_m": 128, "kernelName1": "hot"}
        cool = {"tile_m": 16, "kernelName1": "cool"}
        args = SimpleNamespace(
            fast_scan=False,
            select="power",
            warmup=1,
            iters=1,
            tune_file="unused.csv",
        )
        frame = pd.DataFrame(
            [{"token": 4, "inter_dim": 32, "q_dtype_a": "fp4", "expert": 2, "topk": 1}]
        )

        def run_candidate(_row, candidate, _args):
            if candidate["tile_m"] == 128:
                candidate["watts"] = 1000.0
                return 10.0
            candidate["watts"] = 200.0
            return 20.0

        with (
            mock.patch.object(tuner, "_write_layout", return_value=([], [], set())),
            mock.patch.object(tuner, "_candidate_rows", return_value=[hot, cool]),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            rows = tuner.tune(frame, None, args)

        self.assertEqual(rows[0]["kernelName1"], "cool")

        args.select = "latency"
        with (
            mock.patch.object(tuner, "_write_layout", return_value=([], [], set())),
            mock.patch.object(tuner, "_candidate_rows", return_value=[hot, cool]),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            rows = tuner.tune(frame, None, args)

        self.assertEqual(rows[0]["kernelName1"], "hot")

    def test_mxfp4_power_retimes_every_accurate_candidate(self):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        tuner = gemm_moe_tune.Mxfp4FlydslTuner.__new__(gemm_moe_tune.Mxfp4FlydslTuner)

        def candidate(name):
            return {"kernelName1": f"g1_{name}", "kernelName2": f"g2_{name}", "us": 0}

        candidates = [candidate(f"candidate_{i}") for i in range(4)]
        args = SimpleNamespace(
            fast_scan=True,
            fast_scan_warmup_accuracy_checks=1,
            fast_scan_iters=10,
            fast_scan_final_iters=100,
            fast_scan_finalists=1,
            timeout=0,
            errRatio=0.1,
            warmup=1,
            iters=2,
            select="power",
            mxfp4_search_mode="prune",
        )
        row = {
            "token": 1,
            "model_dim": 256,
            "inter_dim": 256,
            "expert": 8,
            "topk": 2,
            "act_type": "ActivationType.Silu",
            "dtype": "torch.bfloat16",
            "q_dtype_a": "torch.float4_e2m1fn_x2",
            "q_dtype_w": "torch.float4_e2m1fn_x2",
            "q_type": "QuantType.per_1x32",
            "use_g1u1": 1,
            "doweight_stage1": 0,
        }
        final_names = []

        def run_candidate(_row, candidate, _args, **kwargs):
            name = candidate["kernelName1"]
            if kwargs.get("num_iters") == 10:
                candidate["us"] = 10.0 + candidates.index(candidate)
                candidate["err1"] = 0.01
                return candidate["us"]
            final_names.append(name)
            # Last candidate is slower and much cooler, so it wins on energy.
            candidate["us"] = 40.0 if name.endswith("_3") else 10.0
            candidate["watts"] = 100.0 if name.endswith("_3") else 1000.0
            candidate["err1"] = 0.01
            return candidate["us"]

        with (
            mock.patch.object(tuner, "_candidate_rows", return_value=candidates),
            mock.patch.object(tuner, "_precompile_candidates", return_value=(4, 0)),
            mock.patch.object(tuner, "_prepare_case", return_value="fixture"),
            mock.patch.object(tuner, "_torch_ref", return_value="reference"),
            mock.patch.object(tuner, "_run_candidate", side_effect=run_candidate),
            mock.patch("builtins.print"),
        ):
            best = tuner._tune_one_shape(row, args)

        self.assertEqual(
            final_names,
            [f"g1_candidate_{i}" for i in range(4)],
        )
        self.assertEqual(best["kernelName1"], "g1_candidate_3")

    def test_k5_post_process_keeps_lower_energy_duplicate(self):
        from csrc.gdn_k5.chunk_gdn_h_opt_tune import K5BvTuner

        tuner = K5BvTuner.__new__(K5BvTuner)
        tuner.keys = ["H"]
        tuner.columns = ["H", "BV", "us"]
        rows = [
            {"H": 1, "BV": 64, "us": 10.0, "watts": 1000.0},
            {"H": 1, "BV": 16, "us": 20.0, "watts": 200.0},
        ]
        power = tuner.post_process(rows, SimpleNamespace(select="power"))
        latency = tuner.post_process(rows, SimpleNamespace(select="latency"))
        self.assertEqual(int(power.iloc[0]["BV"]), 16)
        self.assertEqual(int(latency.iloc[0]["BV"]), 64)

    def test_unmeasured_power_dedup_keeps_lowest_latency(self):
        import pandas as pd

        from aiter.utility.tune_result import sort_by_energy_then_latency

        frame = pd.DataFrame(
            [
                {"name": "slow", "us": 20.0, "watts": float("nan"), "key": 1},
                {"name": "fast", "us": 10.0, "watts": float("nan"), "key": 1},
                {"name": "cool", "us": 30.0, "watts": 100.0, "key": 2},
            ]
        )
        ordered = sort_by_energy_then_latency(frame)
        same_key = ordered[ordered["key"] == 1]
        self.assertEqual(list(same_key["name"]), ["fast", "slow"])
        self.assertEqual(ordered.iloc[0]["name"], "cool")

    def test_latency_frame_does_not_gain_watts(self):
        import pandas as pd

        from aiter.utility.selection_policy import LATENCY, POWER

        frame = pd.DataFrame([{"us": 10.0, "tflops": 100.0}])
        results = [SimpleNamespace(watts=400.0)]
        self.assertNotIn("watts", LATENCY.attach_columns(frame, results).columns)
        self.assertEqual(
            float(POWER.attach_columns(frame, results).iloc[0]["watts"]), 400.0
        )
        candidate = {"us": 1.0}
        LATENCY.record(candidate, "watts", lambda: self.fail("latency measured"))
        self.assertNotIn("watts", candidate)

    def test_selection_prefers_energy_over_tflops_per_watt(self):
        import pandas as pd

        from aiter.utility.tune_result import sort_frame_for_selection

        # Same FLOPs would make the two orders agree. Different tflops here
        # shows the rank is us*watts, not the stored efficiency column.
        frame = pd.DataFrame(
            [
                {"name": "hot", "us": 10.0, "watts": 1000.0, "tflops_per_w": 9.0},
                {"name": "cool", "us": 20.0, "watts": 200.0, "tflops_per_w": 1.0},
            ]
        )
        ordered = sort_frame_for_selection(frame, select_power=True)
        self.assertEqual(list(ordered["name"]), ["cool", "hot"])

    def test_power_path_expands_per_device_and_rejects_one_file(self):
        from aiter.utility.package_power import (
            power_input_path,
            shared_power_override_rejected,
        )

        override = "AITER_POWER_PATH"
        previous = os.environ.get(override)
        try:
            os.environ[override] = "/sys/class/drm/card{device}/power1_input"
            self.assertEqual(power_input_path(3), "/sys/class/drm/card3/power1_input")
            self.assertIsNone(shared_power_override_rejected())
            os.environ[override] = "/sys/class/drm/card0/power1_input"
            self.assertEqual(power_input_path(2), "/sys/class/drm/card0/power1_input")
            self.assertIn("{device}", shared_power_override_rejected())
        finally:
            if previous is None:
                os.environ.pop(override, None)
            else:
                os.environ[override] = previous


class TestPowerTableSeparation(unittest.TestCase):
    def test_device_conditions_read_level_cap_and_sclk(self):
        import tempfile

        from aiter.utility import package_power

        with tempfile.TemporaryDirectory() as device_dir:
            os.makedirs(f"{device_dir}/hwmon/hwmon3")
            with open(f"{device_dir}/power_dpm_force_performance_level", "w") as f:
                f.write("perf_determinism\n")
            with open(f"{device_dir}/hwmon/hwmon3/power1_cap", "w") as f:
                f.write("1000000000\n")
            with open(f"{device_dir}/pp_od_clk_voltage", "w") as f:
                f.write("OD_SCLK:\n0: 500Mhz\n1: 2100Mhz\nOD_MCLK:\n0: 900Mhz\n")
            with mock.patch.object(
                package_power, "_device_sysfs_dir", return_value=device_dir
            ):
                conditions = package_power._device_conditions(0)
        self.assertEqual(
            conditions,
            {
                "perf_level": "perf_determinism",
                "power_cap_w": "1000",
                "sclk_max_mhz": "2100",
            },
        )

    def test_tune_conditions_mark_devices_that_differ(self):
        from aiter.utility import package_power

        states = [
            {"perf_level": "auto", "power_cap_w": "1400", "sclk_max_mhz": "2400"},
            {"perf_level": "auto", "power_cap_w": "1000", "sclk_max_mhz": "2400"},
        ]
        with mock.patch.object(package_power, "_device_conditions", side_effect=states):
            merged = package_power.tune_conditions([0, 1])
        self.assertEqual(merged["perf_level"], "auto")
        self.assertEqual(merged["power_cap_w"], "mixed")

    def test_power_rows_are_stamped_and_columns_extended(self):
        import pandas as pd

        from aiter.utility.base_tuner import TunerCommon

        def stamp_stub():
            stub = SimpleNamespace(
                columns=["M", "us"], keys=["M"], POWER_WATT_COLUMNS=("watts",)
            )
            stub.policy = TunerCommon.policy
            stub.policy_for = lambda args: TunerCommon.policy_for(stub, args)
            stub.power_metrics = lambda df: TunerCommon.power_metrics(stub, df)
            stub._rows_with_finite_watts = (
                lambda df: TunerCommon._rows_with_finite_watts(stub, df)
            )
            return stub

        stub = stamp_stub()
        args = SimpleNamespace(select="power", mp=1)
        frame = pd.DataFrame([{"M": 1, "us": 2.0, "tflops": 800.0, "watts": 400.0}])
        conditions = {
            "perf_level": "auto",
            "power_cap_w": "1400",
            "sclk_max_mhz": "2400",
        }
        with mock.patch(
            "aiter.utility.package_power.tune_conditions", return_value=conditions
        ):
            stamped = TunerCommon._stamp_power_rows(stub, frame, args)
        self.assertEqual(stamped.iloc[0]["select"], "power")
        self.assertEqual(stamped.iloc[0]["power_cap_w"], "1400")
        self.assertAlmostEqual(stamped.iloc[0]["tflops_per_w"], 2.0)
        self.assertEqual(
            stub.columns,
            [
                "M",
                "us",
                "watts",
                "tflops_per_w",
                "select",
                "perf_level",
                "power_cap_w",
                "sclk_max_mhz",
            ],
        )
        with mock.patch(
            "aiter.utility.package_power.tune_conditions", return_value=conditions
        ):
            unmeasured = TunerCommon._stamp_power_rows(
                stamp_stub(),
                pd.DataFrame([{"M": 1, "us": 2.0, "watts": float("nan")}]),
                args,
            )
            mixed = TunerCommon._stamp_power_rows(
                stamp_stub(),
                pd.DataFrame(
                    [
                        {"M": 1, "us": 2.0, "watts": 400.0},
                        {"M": 2, "us": 3.0, "watts": float("nan")},
                    ]
                ),
                args,
            )
        # Unmeasured shapes are latency picks: they are not written to
        # power_configs/ and stay untuned for the next power tune.
        self.assertTrue(unmeasured.empty)
        self.assertIn("M", unmeasured.columns)
        self.assertEqual(list(mixed["M"]), [1])
        self.assertEqual(list(mixed["select"]), ["power"])
        latency = TunerCommon._stamp_power_rows(
            stamp_stub(),
            frame,
            SimpleNamespace(select="latency"),
        )
        self.assertNotIn("select", latency.columns)

    def test_power_replay_launches_the_kernel_without_perftest_options(self):
        from aiter.utility.package_power import kernel_call

        calls = []

        def kernel(x, scale=1):
            calls.append((x, scale))

        call = kernel_call(
            kernel,
            (3,),
            {
                "num_warmup": 10,
                "num_iters": 101,
                "num_rotate_args": 0,
                "testGraph": False,
                "needTrace": False,
                "use_cuda_event": False,
                "profile_warm_iters": 1,
                "scale": 2,
            },
        )
        with mock.patch("aiter.test_common.run_perftest") as perftest:
            call()
            call()
        perftest.assert_not_called()
        self.assertEqual(calls, [(3, 2), (3, 2)])

    def test_power_window_keeps_few_calls_in_flight(self):
        from aiter.utility import package_power

        log = []

        class Event:
            def __init__(self):
                self.index = len(log)

            def record(self):
                log.append(("record", self.index))

            def synchronize(self):
                log.append(("wait", self.index))

        in_flight = package_power._InFlight()
        in_flight._event = Event
        for _ in range(10):
            in_flight.mark()
        waits = [index for kind, index in log if kind == "wait"]
        records = [index for kind, index in log if kind == "record"]
        depth = package_power._InFlight.DEPTH
        self.assertEqual(len(records), 10)
        # Each wait is on the call DEPTH launches back, so the GPU never drains.
        self.assertEqual(len(waits), 10 - depth)
        self.assertEqual(len(in_flight._events), depth)

        # A 10 us call gets one event per SPAN_S of work, not one per launch.
        log.clear()
        sparse = package_power._InFlight(10e-6)
        sparse._event = Event
        every = int(package_power._InFlight.SPAN_S / 10e-6)
        for _ in range(every * 3):
            sparse.mark()
        self.assertEqual(len([kind for kind, _ in log if kind == "record"]), 3)

    def test_power_sample_replays_a_graph_and_falls_back_to_eager(self):
        from aiter.utility import package_power

        class Graph:
            resets = 0

            def replay(self):
                pass

            def reset(self):
                Graph.resets += 1

        seen = []

        def window(fn, device_index=0, kernel_us=None):
            seen.append((fn, kernel_us))
            return 500.0

        def call():
            pass

        graph = Graph()
        with (
            mock.patch.object(package_power, "measure_package_watts", window),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "1"}),
        ):
            with mock.patch.object(
                package_power, "_capture_graph", return_value=(graph, 50)
            ):
                self.assertEqual(package_power.measure_kernel(call, 0, 20.0), 500.0)
            # Graph replay: the window replays the graph, which holds 50 calls.
            self.assertEqual(seen[-1], (graph.replay, 1000.0))
            self.assertEqual(Graph.resets, 1)

            with mock.patch.object(package_power, "_capture_graph", return_value=None):
                package_power.measure_kernel(call, 0, 20.0)
            # Capture failed: the eager loop with the launch-gap correction.
            self.assertEqual(seen[-1], (call, 20.0))

            with (
                mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "0"}),
                mock.patch.object(package_power, "_capture_graph") as capture,
            ):
                package_power.measure_kernel(call, 0, 20.0)
            capture.assert_not_called()
            self.assertEqual(seen[-1], (call, 20.0))

    def test_power_reading_records_graph_or_eager(self):
        import math
        import pickle

        from aiter.utility import package_power
        from aiter.utility.tune_result import PowerReading

        class Graph:
            def replay(self):
                pass

            def reset(self):
                pass

        readings = iter([500.0, 300.0, float("nan")])

        def window(fn, device_index=0, kernel_us=None):
            return next(readings)

        with (
            mock.patch.object(package_power, "measure_package_watts", window),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "1"}),
        ):
            with mock.patch.object(
                package_power, "_capture_graph", return_value=(Graph(), 50)
            ):
                graph = package_power.measure_kernel(lambda: None, 0, 20.0)
            with mock.patch.object(package_power, "_capture_graph", return_value=None):
                eager = package_power.measure_kernel(lambda: None, 0, 20.0)
                unread = package_power.measure_kernel(lambda: None, 0, 20.0)
        self.assertEqual((graph, graph.sample), (500.0, "graph"))
        self.assertEqual((eager, eager.sample), (300.0, "eager"))
        self.assertTrue(math.isnan(unread))
        self.assertEqual(unread.sample, "")
        restored = pickle.loads(pickle.dumps(eager))
        self.assertIsInstance(restored, PowerReading)
        self.assertEqual((restored, restored.sample), (300.0, "eager"))

    def test_eager_readings_rank_behind_graph_readings(self):
        import pickle

        import pandas as pd

        from aiter.utility.selection_policy import POWER
        from aiter.utility.tune_result import (
            PowerReading,
            TuneResult,
            sort_by_energy_then_latency,
        )

        graph = {"us": 10.0, "watts": 600.0, "power_sample": "graph"}
        eager = {"us": 10.0, "watts": 200.0, "power_sample": "eager"}
        unmeasured = {"us": 1.0, "watts": float("nan")}
        self.assertIs(POWER.best([eager, graph, unmeasured]), graph)
        self.assertTrue(POWER.beats(eager, graph))
        self.assertFalse(POWER.beats(graph, eager))
        self.assertIs(POWER.best([unmeasured, eager]), eager)
        cooler_eager = {"us": 10.0, "watts": 150.0, "power_sample": "eager"}
        self.assertIs(POWER.best([eager, cooler_eager]), cooler_eager)
        # A bare PowerReading carries its own sample (the K5 sweep's dict).
        self.assertLess(
            POWER.rank(10.0, PowerReading(600.0, "graph")),
            POWER.rank(10.0, PowerReading(200.0, "eager")),
        )

        result = TuneResult(("k",), 10.0, 0.0, PowerReading(200.0, "eager"))
        self.assertEqual(result.power_sample, "eager")
        self.assertEqual(pickle.loads(pickle.dumps(result)).power_sample, "eager")
        frame = pd.DataFrame(
            [
                {"name": "eager", "us": 10.0, "watts": 200.0, "power_sample": "eager"},
                {"name": "none", "us": 1.0, "watts": float("nan"), "power_sample": ""},
                {"name": "graph", "us": 10.0, "watts": 600.0, "power_sample": "graph"},
            ]
        )
        self.assertEqual(
            list(sort_by_energy_then_latency(frame)["name"]),
            ["graph", "eager", "none"],
        )

    def test_untagged_readings_rank_behind_graph_readings(self):
        from aiter.utility.selection_policy import POWER

        graph = POWER.rank(10.0, 900.0, "graph")
        self.assertEqual(graph[0], 0)
        self.assertEqual(POWER.rank(10.0, 900.0, " Graph ")[0], 0)
        # Pre-power_sample rows carry no tag, or the 0 the config merge fills in.
        for legacy in (None, "", "0", 0, float("nan")):
            with self.subTest(power_sample=legacy):
                self.assertEqual(POWER.rank(10.0, 100.0, legacy)[0], 1)
                self.assertLess(graph, POWER.rank(10.0, 100.0, legacy))

    def test_legacy_power_csv_merge_keeps_the_new_graph_row(self):
        import tempfile

        import pandas as pd

        from aiter.jit import core
        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS

        conditions = {
            "select": "power",
            "perf_level": "auto",
            "power_cap_w": "1400",
            "sclk_max_mhz": "2400",
        }
        with tempfile.TemporaryDirectory() as tmp:
            legacy_file = f"{tmp}/legacy_tuned_demo.csv"
            graph_file = f"{tmp}/graph_tuned_demo.csv"
            # Written before power_sample existed: eager-sampled and untagged.
            pd.DataFrame(
                [{"M": 1, "us": 10.0, "watts": 100.0, "kernel": "legacy", **conditions}]
            ).to_csv(legacy_file, index=False)
            pd.DataFrame(
                [
                    {
                        "M": 1,
                        "us": 10.0,
                        "watts": 900.0,
                        "power_sample": "graph",
                        "kernel": "graph",
                        **conditions,
                    }
                ]
            ).to_csv(graph_file, index=False)
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M"]
                ),
                mock.patch.object(core, "_runtime_power_selection", return_value=True),
                self.assertRaises(RuntimeError),
            ):
                AITER_CONFIGS.update_config_files(
                    os.pathsep.join([legacy_file, graph_file]), "tuned_demo"
                )
            legacy = pd.read_csv(legacy_file)
            graph = pd.read_csv(graph_file)
        self.assertTrue(legacy.empty)
        self.assertEqual(list(graph["kernel"]), ["graph"])

    def test_record_keeps_the_sample_next_to_watts(self):
        from aiter.utility.selection_policy import POWER
        from aiter.utility.tune_result import PowerReading

        candidate = {"us": 10.0}
        with mock.patch.object(
            type(POWER), "measure", return_value=PowerReading(250.0, "eager")
        ):
            POWER.record(candidate, "watts", lambda: None, kernel_us=10.0)
        self.assertEqual(candidate["watts"], 250.0)
        self.assertEqual(candidate["power_sample"], "eager")

    def test_power_sample_times_the_call_when_no_us_is_given(self):
        from aiter.utility import package_power

        seen = []

        def window(fn, device_index=0, kernel_us=None):
            seen.append(kernel_us)
            return 500.0

        with (
            mock.patch.object(package_power, "measure_package_watts", window),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.object(package_power, "_time_call_us", return_value=25.0),
            mock.patch.object(package_power, "_capture_graph", return_value=None),
        ):
            package_power.measure_kernel(lambda: None, 0)
        # The timed us sizes the graph and, on fallback, drives the correction.
        self.assertEqual(seen, [25.0])

    def test_graph_holds_about_a_millisecond_for_a_timed_call(self):
        import torch

        from aiter.utility import package_power

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")
        a = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
        call_us = package_power._time_call_us(lambda: torch.mm(a, b))
        self.assertIsNotNone(call_us)
        captured = package_power._capture_graph(lambda: torch.mm(a, b), call_us)
        self.assertIsNotNone(captured)
        graph, launches = captured
        graph.reset()
        expected = int(package_power.GRAPH_SPAN_US / call_us)
        self.assertEqual(
            launches, max(1, min(package_power.GRAPH_MAX_LAUNCHES, expected))
        )

    def test_failed_graph_capture_returns_none(self):
        import torch

        from aiter.utility import package_power

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")

        def host_sync():
            torch.ones(1, device="cuda").item()

        with self.assertLogs("aiter.utility.package_power", level="WARNING"):
            self.assertIsNone(package_power._capture_graph(host_sync, 10.0))
        # The device stays usable after a failed capture.
        torch.ones(4, device="cuda").sum().item()

    def test_launch_bound_window_is_scaled_to_kernel_power(self):
        import math
        import time

        from aiter.utility import package_power

        active = package_power.active_watts
        self.assertEqual(active(500.0, 300.0, 1.0), 500.0)
        self.assertAlmostEqual(active(400.0, 300.0, 0.5), 500.0)
        self.assertTrue(math.isnan(active(310.0, 300.0, 0.05)))
        self.assertEqual(active(400.0, None, 0.5), 400.0)

        def launch():
            # Host-bound: 1 ms of host time per "launch" of a 0.5 ms kernel.
            time.sleep(0.001)

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_read_watts", return_value=400.0),
            mock.patch.object(package_power, "idle_watts", return_value=300.0),
            mock.patch.object(package_power, "_sync_cuda"),
            mock.patch.object(package_power._InFlight, "mark"),
        ):
            raw = package_power.measure_package_watts(launch, seconds=0.1)
            corrected = package_power.measure_package_watts(
                launch, seconds=0.1, kernel_us=500.0
            )
        self.assertEqual(raw, 400.0)
        # busy is about 0.5, so 300 + (400 - 300) / 0.5 = 500.
        self.assertGreater(corrected, 430.0)
        self.assertLess(corrected, 620.0)

    def test_gpu_fault_in_power_pass_is_raised(self):
        from aiter.utility import package_power

        class AcceleratorError(RuntimeError):
            pass

        def faulting_launch():
            raise AcceleratorError("illegal memory access")

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            self.assertRaises(AcceleratorError),
        ):
            package_power.measure_kernel(faulting_launch, device_index=0)

    def test_error_that_breaks_synchronize_is_raised_as_the_fault(self):
        from aiter.utility import package_power

        lost = RuntimeError("HIP error: unspecified launch failure")

        def launch():
            raise ValueError("kernel rejected its arguments")

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_gpu_fault", return_value=lost),
            self.assertRaises(RuntimeError) as raised,
        ):
            package_power.measure_kernel(launch, device_index=0)
        self.assertIs(raised.exception, lost)
        self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_non_fault_error_in_power_pass_reads_as_nan(self):
        import math

        from aiter.utility import package_power

        def launch():
            raise ValueError("kernel rejected its arguments")

        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_gpu_fault", return_value=None),
        ):
            watts = package_power.measure_kernel(launch, device_index=0)
        self.assertTrue(math.isnan(watts))

    def test_gpu_fault_check_uses_synchronize(self):
        from aiter.utility import package_power

        lost = RuntimeError("HIP error: unspecified launch failure")
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_initialized", return_value=True),
            mock.patch("torch.cuda.synchronize", side_effect=lost),
        ):
            self.assertIs(package_power._gpu_fault(ValueError("x")), lost)
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.is_initialized", return_value=True),
            mock.patch("torch.cuda.synchronize"),
        ):
            self.assertIsNone(package_power._gpu_fault(ValueError("x")))

    def test_failed_synchronize_stops_the_sampling_thread(self):
        import threading

        from aiter.utility import package_power

        lost = RuntimeError("HIP error: unspecified launch failure")
        before = threading.active_count()
        with (
            mock.patch.object(package_power, "power_input_path", return_value="x"),
            mock.patch.object(package_power, "_read_watts", return_value=400.0),
            mock.patch.object(
                package_power, "_sync_cuda", side_effect=[None, None, lost]
            ),
            mock.patch.object(package_power._InFlight, "mark"),
            self.assertRaises(RuntimeError),
        ):
            package_power.measure_package_watts(lambda: None, seconds=0.05)
        self.assertEqual(threading.active_count(), before)

    def test_a16w16_hands_its_policy_to_hipblaslt(self):
        from csrc.gemm_a16w16 import gemm_a16w16_tune

        tuner = gemm_a16w16_tune.GemmA16W16Tuner.__new__(
            gemm_a16w16_tune.GemmA16W16Tuner
        )
        seen = {}

        class FakeGemm:
            def __init__(self, *args, **kwargs):
                seen.update(kwargs)

            def run_solutions(self):
                return []

            def cleanup(self):
                pass

        ds = {
            "M": 1,
            "N": 128,
            "K": 128,
            "bias": False,
            "dtype": "torch.bfloat16",
            "outdtype": "torch.bfloat16",
            "scaleAB": False,
            "bpreshuffle": False,
        }
        args = SimpleNamespace(
            select="power", mp=1, errRatio=0.05, profile_file="", timeout=0, verbose=0
        )
        with (
            mock.patch.object(gemm_a16w16_tune, "HipblasltGemm", FakeGemm),
            mock.patch.object(tuner, "get_gfx", return_value="gfx950"),
            mock.patch.object(tuner, "get_cu_num", return_value=256),
        ):
            tuner._run_hipblaslt(ds, args)
        self.assertEqual(seen["policy"].name, "power")

    def test_policy_owns_every_select_decision(self):
        from aiter.utility.selection_policy import (
            LATENCY,
            POWER,
            active_policy,
            make_policy,
            use_policy,
        )

        hot = {"us": 10.0, "watts": 1000.0}
        cool = {"us": 20.0, "watts": 200.0}
        self.assertIs(make_policy("efficiency"), POWER)
        self.assertIs(make_policy(SimpleNamespace(select="latency")), LATENCY)
        self.assertIs(make_policy(None), LATENCY)
        self.assertTrue(POWER.beats(hot, cool))
        self.assertFalse(LATENCY.beats(hot, cool))
        # Latency noise floor: 0.4 us faster is not a win at a 0.5 us margin.
        self.assertFalse(LATENCY.beats({"us": 10.0}, {"us": 9.6}, 0.5))
        self.assertTrue(LATENCY.beats({"us": 10.0}, {"us": 9.4}, 0.5))
        self.assertEqual(POWER.pair_energy(10.0, 100.0, 0.0, float("nan")), 1000.0)
        self.assertEqual(POWER.accurate_count(5, 40), 40)
        self.assertEqual(LATENCY.accurate_count(5, 40), 5)
        self.assertIs(POWER.best([hot, cool], latency_choice=lambda c: c[0]), cool)
        self.assertIs(LATENCY.best([cool, hot], latency_choice=lambda c: c[0]), cool)
        self.assertIs(active_policy(), LATENCY)
        with use_policy(POWER):
            self.assertIs(active_policy(), POWER)
        self.assertIs(active_policy(), LATENCY)

    def test_mp_tuner_reads_the_activated_policy(self):
        from aiter.utility import mp_tuner
        from aiter.utility.selection_policy import POWER, use_policy

        class PoolStarted(Exception):
            pass

        def run(fast_mode):
            mp_tuner.mp_tuner([((("k",), 0),)], [(1, ())], 2, fast_mode=fast_mode)

        # A single-file AITER_POWER_PATH is rejected only when this pass
        # measures power, so the error shows which policy mp_tuner used.
        with (
            mock.patch.dict(os.environ, {"AITER_POWER_PATH": "/tmp/one_file"}),
            mock.patch.object(mp_tuner.torch.cuda, "device_count", return_value=2),
            mock.patch.object(mp_tuner, "_new_pool", side_effect=PoolStarted),
        ):
            with self.assertRaises(PoolStarted):
                run(fast_mode=False)
            with use_policy(POWER):
                with self.assertRaises(ValueError):
                    run(fast_mode=False)
                with self.assertRaises(PoolStarted):
                    run(fast_mode=True)

    def test_tuners_do_not_decide_select_mode_themselves(self):
        import re

        tuner_files = [
            REPO_ROOT / "aiter/utility/base_tuner.py",
            REPO_ROOT / "aiter/utility/mp_tuner.py",
            REPO_ROOT / "gradlib/gradlib/GemmTuner.py",
            *sorted((REPO_ROOT / "csrc").rglob("*_tune.py")),
        ]
        forbidden = re.compile(
            r"power_selection_enabled|select_power|record_package_watts|"
            r"measure_package_watts|measure_kernel|selection_rank\(|"
            r"candidate_beats\(|sort_frame_for_selection|"
            r"os\.environ\[\"AITER_SELECT\"\]|os\.environ\.get\(\"AITER_SELECT\""
        )
        offenders = []
        for path in tuner_files:
            for number, line in enumerate(path.read_text().splitlines(), start=1):
                if forbidden.search(line):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}: {line}")
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_select_power_requires_support_and_refuses_latency_gate(self):
        from aiter.utility.base_tuner import TunerCommon

        def error(message):
            raise SystemExit(message)

        stub = SimpleNamespace(
            SUPPORTS_POWER_SELECT=False,
            parser=SimpleNamespace(error=error),
            get_out_file=lambda path: path,
        )
        previous = os.environ.get("AITER_SELECT")
        try:
            TunerCommon._apply_select(
                stub,
                SimpleNamespace(select="latency", compare=False, update_improved=False),
            )
            self.assertEqual(stub.policy.name, "latency")
            self.assertEqual(os.environ.get("AITER_SELECT"), previous)
            with self.assertRaises(SystemExit) as unsupported:
                TunerCommon._apply_select(
                    stub,
                    SimpleNamespace(
                        select="power", compare=False, update_improved=False
                    ),
                )
            self.assertIn("not supported", str(unsupported.exception))
            stub.SUPPORTS_POWER_SELECT = True
            with self.assertRaises(SystemExit) as gated:
                TunerCommon._apply_select(
                    stub,
                    SimpleNamespace(
                        select="power",
                        compare=True,
                        update_improved=True,
                        tune_file="/tmp/out.csv",
                    ),
                )
            self.assertIn("latency", str(gated.exception))
        finally:
            if previous is None:
                os.environ.pop("AITER_SELECT", None)
            else:
                os.environ["AITER_SELECT"] = previous

    def test_moe_post_process_keeps_measured_watts(self):
        from csrc.ck_gemm_moe_2stages_codegen.gemm_moe_tune import (
            GroupedFmoeTuner,
            _frame_keeping_watts,
        )

        frame = _frame_keeping_watts(
            ["token", "us"],
            [{"token": 1, "us": 2.0, "watts": 400.0}],
        )
        self.assertEqual(float(frame.iloc[0]["watts"]), 400.0)
        dropped = GroupedFmoeTuner.__new__(GroupedFmoeTuner)
        dropped.columns = ["token", "us"]
        kept = dropped.post_process([{"token": 1, "us": 2.0, "watts": 500.0}], None)
        self.assertEqual(float(kept.iloc[0]["watts"]), 500.0)

    def test_power_tune_of_shipped_table_writes_to_power_configs(self):
        import argparse
        import tempfile

        from aiter.utility.base_tuner import TunerCommon

        with tempfile.TemporaryDirectory() as root:
            shipped = f"{root}/aiter/configs/tuned_fmoe.csv"
            parser = argparse.ArgumentParser()
            parser.add_argument("-o", dest="tune_file", default=shipped)
            stub = SimpleNamespace(
                parser=parser, get_out_file=lambda path: path.split(os.pathsep)[0]
            )
            with mock.patch("aiter.jit.core.AITER_ROOT_DIR", root):
                args = SimpleNamespace(tune_file=shipped)
                TunerCommon._redirect_power_output(stub, args)
                self.assertEqual(
                    args.tune_file,
                    f"{root}/aiter/configs/power_configs/tuned_fmoe.csv",
                )
                chosen = SimpleNamespace(tune_file="/tmp/my_model_power.csv")
                TunerCommon._redirect_power_output(stub, chosen)
                self.assertEqual(chosen.tune_file, "/tmp/my_model_power.csv")
                explicit = SimpleNamespace(
                    tune_file=f"{root}/aiter/configs/model_configs/gptoss_tuned_fmoe.csv"
                )
                TunerCommon._redirect_power_output(stub, explicit)
                self.assertEqual(
                    explicit.tune_file,
                    f"{root}/aiter/configs/power_configs/gptoss_tuned_fmoe.csv",
                )

    def test_merge_refuses_power_and_latency_rows_for_one_shape(self):
        import pandas as pd

        from aiter.utility.power_configs import power_merge_conflict

        mixed = pd.DataFrame(
            [
                {"M": 1, "us": 5.0, "select": 0, "power_cap_w": 0},
                {"M": 1, "us": 9.0, "select": "power", "power_cap_w": "1400"},
            ]
        )
        self.assertIn("latency row", power_merge_conflict(mixed, ["M"]))
        caps = pd.DataFrame(
            [
                {"M": 1, "us": 5.0, "select": "power", "power_cap_w": "1400"},
                {"M": 1, "us": 9.0, "select": "power", "power_cap_w": "1000"},
            ]
        )
        self.assertIn("power_cap_w", power_merge_conflict(caps, ["M"]))
        same = caps.assign(power_cap_w="1400")
        self.assertIsNone(power_merge_conflict(same, ["M"]))
        latency_only = pd.DataFrame([{"M": 1, "us": 5.0}, {"M": 1, "us": 6.0}])
        self.assertIsNone(power_merge_conflict(latency_only, ["M"]))

    def test_power_overlay_replaces_only_covered_shapes(self):
        import tempfile

        import pandas as pd

        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS
        from aiter.utility.power_configs import _overlay_power_tables

        with tempfile.TemporaryDirectory() as tmp:
            latency_file = f"{tmp}/latency.csv"
            power_file = f"{tmp}/tuned_demo.csv"
            pd.DataFrame(
                [
                    {"M": 1, "us": 5.0, "kernel": "fast", "xbf16": 0},
                    {"M": 2, "us": 7.0, "kernel": "only_latency", "xbf16": 0},
                ]
            ).to_csv(latency_file, index=False)
            pd.DataFrame(
                [
                    {
                        "M": 1.0,
                        "us": 9.0,
                        "kernel": "cool",
                        "watts": 300.0,
                        "select": "power",
                    }
                ]
            ).to_csv(power_file, index=False)
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M"]
                ),
                mock.patch("tempfile.gettempdir", return_value=tmp),
            ):
                merged_path = _overlay_power_tables(
                    AITER_CONFIGS, latency_file, [power_file], "tuned_demo", None
                )
            merged = pd.read_csv(merged_path).sort_values("M")
        self.assertEqual(list(merged["kernel"]), ["cool", "only_latency"])
        self.assertEqual(list(merged["select"]), ["power", "latency"])
        self.assertEqual(list(merged["xbf16"]), [0, 0])

    def test_power_overlay_ignores_rows_not_stamped_power(self):
        import tempfile

        import pandas as pd

        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS
        from aiter.utility.power_configs import _overlay_power_tables

        with tempfile.TemporaryDirectory() as tmp:
            latency_file = f"{tmp}/latency.csv"
            stamped = f"{tmp}/tuned_demo.csv"
            unstamped = f"{tmp}/old_tuned_demo.csv"
            pd.DataFrame(
                [
                    {"M": 1, "us": 5.0, "kernel": "shipped_1"},
                    {"M": 2, "us": 7.0, "kernel": "shipped_2"},
                    {"M": 3, "us": 8.0, "kernel": "shipped_3"},
                ]
            ).to_csv(latency_file, index=False)
            pd.DataFrame(
                [
                    {"M": 1, "us": 9.0, "kernel": "cool", "select": "power"},
                    {"M": 2, "us": 6.0, "kernel": "latency_pick", "select": ""},
                ]
            ).to_csv(stamped, index=False)
            # An older or hand-copied table with no select column.
            pd.DataFrame([{"M": 3, "us": 4.0, "kernel": "hand_copied"}]).to_csv(
                unstamped, index=False
            )
            with (
                mock.patch.object(
                    AITER_CONFIG, "_shape_dedup_keys", return_value=["M"]
                ),
                mock.patch("tempfile.gettempdir", return_value=tmp),
            ):
                merged_path = _overlay_power_tables(
                    AITER_CONFIGS,
                    latency_file,
                    [stamped, unstamped],
                    "tuned_demo",
                    None,
                )
                only_unstamped = _overlay_power_tables(
                    AITER_CONFIGS, latency_file, [unstamped], "tuned_demo", None
                )
            merged = pd.read_csv(merged_path).sort_values("M")
        self.assertEqual(list(merged["kernel"]), ["cool", "shipped_2", "shipped_3"])
        self.assertEqual(only_unstamped, latency_file)

    def test_prebuild_config_load_does_not_import_aiter_package(self):
        import subprocess

        script = """
import os
import sys

sys.path.insert(0, os.path.join(os.environ["AITER_REPO"], "aiter"))
os.environ["AITER_SELECT"] = "power"
from jit import core

assert "aiter" not in sys.modules
path = core.AITER_CONFIGS.AITER_CONFIG_BF16_BATCHED_GEMM_FILE
assert path
assert "aiter" not in sys.modules
"""
        env = os.environ.copy()
        env["AITER_REPO"] = str(REPO_ROOT)
        env["AITER_SELECT"] = "power"
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def test_graph_replay_reads_a_launch_bound_kernel_at_full_power(self):
        """Real sensor: host work between launches must not dilute the sample."""
        import time

        import torch

        from aiter.test_common import run_perftest
        from aiter.utility import package_power

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")
        device = torch.cuda.current_device()
        path = package_power.power_input_path(device)
        if path is None or package_power._read_watts(path) is None:
            self.skipTest("package power sensor (power1_input) is not readable")

        a = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        _, us = run_perftest(torch.mm, a, b, num_warmup=2, num_iters=101)

        def launch_bound():
            # ~100 us of host work per ~20 us kernel, like a heavy launch path.
            end = time.perf_counter() + 100e-6
            while time.perf_counter() < end:
                pass
            torch.mm(a, b)

        back_to_back = package_power.measure_package_watts(
            lambda: torch.mm(a, b), device_index=device
        )
        eager_raw = package_power.measure_package_watts(
            launch_bound, device_index=device
        )
        with mock.patch.dict(os.environ, {"AITER_POWER_GRAPH": "1"}):
            graph = package_power.measure_kernel(
                launch_bound, device_index=device, kernel_us=us
            )
        print(
            f"\ngraph check: us={us:.1f} back_to_back={back_to_back:.0f} W "
            f"eager_raw={eager_raw:.0f} W graph={graph:.0f} W"
        )
        self.assertGreater(graph, 0.85 * back_to_back)
        self.assertGreater(graph, eager_raw + 0.5 * (back_to_back - eager_raw))

    def test_power_sample_of_a_large_gemm_tracks_a_busy_gpu(self):
        """Real sensor: the tuner's sample must see the kernel, not idle time."""
        import time

        import torch

        from aiter.utility import package_power
        from aiter.utility.selection_policy import POWER

        if not torch.cuda.is_available():
            self.skipTest("needs a GPU")
        device = torch.cuda.current_device()
        path = package_power.power_input_path(device)
        if path is None or package_power._read_watts(path) is None:
            self.skipTest("package power sensor (power1_input) is not readable")

        idle = []
        deadline = time.perf_counter() + 0.4
        while time.perf_counter() < deadline:
            watts = package_power._read_watts(path)
            if watts is not None:
                idle.append(watts)
            time.sleep(0.005)
        idle_w = sum(idle) / len(idle)

        a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
        back_to_back = package_power.measure_package_watts(
            lambda: torch.mm(a, b), device_index=device
        )
        timed_kwargs = {"num_warmup": 2, "num_iters": 101, "num_rotate_args": 0}
        tuner_sample = POWER.measure_timed(
            torch.mm, (a, b), timed_kwargs, device_index=device
        )
        print(
            f"\npower check: idle={idle_w:.0f} W back_to_back={back_to_back:.0f} W "
            f"tuner={tuner_sample:.0f} W"
        )
        self.assertGreater(tuner_sample, 1.5 * idle_w)
        self.assertGreater(tuner_sample, 0.85 * back_to_back)

    def test_prebuild_duplicate_shapes_resolve_without_aiter_package(self):
        import subprocess
        import tempfile

        script = """
import os
import sys

sys.path.insert(0, os.path.join(os.environ["AITER_REPO"], "aiter"))
from jit import core

try:
    core.AITER_CONFIGS.AITER_CONFIG_BF16_BATCHED_GEMM_FILE
except RuntimeError as exc:
    assert "lowest 'us'" in str(exc), exc
else:
    raise AssertionError("duplicate shapes were not reported")
assert "aiter" not in sys.modules
"""
        header = "gfx,cu_num,B,M,N,K,kernelId,splitK,us,kernelName,tflops,bw,errRatio"
        rows = [
            "gfx942,304,16,1,1280,8192,78,0,111.9,slow,3.0,3000.0,0.0",
            "gfx942,304,16,1,1280,8192,29,0,90.5,fast,3.5,3500.0,0.0",
        ]
        for select in ("latency", "power"):
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for index, row in enumerate(rows):
                    path = os.path.join(tmp, f"bf16_tuned_batched_gemm_{index}.csv")
                    with open(path, "w", encoding="ascii") as handle:
                        handle.write(f"{header}\n{row}\n")
                    paths.append(path)
                env = os.environ.copy()
                env["AITER_REPO"] = str(REPO_ROOT)
                env["AITER_SELECT"] = select
                env["AITER_CONFIG_BF16_BATCHED_GEMM"] = os.pathsep.join(paths)
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                    cwd=str(REPO_ROOT),
                    check=False,
                )
                self.assertEqual(
                    result.returncode, 0, select + result.stderr + result.stdout
                )
                with open(paths[0], encoding="ascii") as handle:
                    self.assertNotIn("slow", handle.read())


if __name__ == "__main__":
    unittest.main()
