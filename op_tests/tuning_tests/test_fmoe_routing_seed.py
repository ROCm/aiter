# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Random routing number ``routing_seed`` in the fmoe tuner input generators.

Routing 0 must stay the routing the tuner has always used, and routings 1 and
up must not depend on anything drawn before them. Every generator passes
``routing_seed`` down to the routing, and FlyDSL v2 gets the same routing as
generate_data. The GPU ops after the routing (quant, top-k, sorting) are
replaced: each check stops at the call that receives the router scores.
``--bench-routings`` picks the routings ``run_config`` times the operator on.
"""

import contextlib
import importlib.util
import inspect
import io
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

TOKEN, MODEL_DIM, INTER_DIM, EXPERT, TOPK, BLOCK_M = 8, 64, 32, 4, 2, 32


class _Stop(Exception):
    pass


def _stop(*args, **kwargs):
    raise _Stop


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestRoutingScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from aiter.tuning.moe.routing import routing_score

        cls.torch = torch
        cls.routing_score = staticmethod(routing_score)

    def score(self, routing_seed):
        return self.routing_score(
            TOKEN, EXPERT, routing_seed, self.torch.float32, "cpu"
        )

    def test_routing_0_continues_the_global_generator(self):
        torch = self.torch
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TUNE_MOE_ROUTING_SEED", None)
            torch.manual_seed(0)
            torch.randn(3)
            expected = torch.randn((TOKEN, EXPERT))
            torch.manual_seed(0)
            torch.randn(3)
            self.assertTrue(torch.equal(self.score(0), expected))

    def test_env_seed_reseeds_routing_0_only(self):
        torch = self.torch
        torch.manual_seed(5)
        expected = torch.randn((TOKEN, EXPERT))
        with mock.patch.dict(os.environ, {"TUNE_MOE_ROUTING_SEED": "5"}):
            torch.manual_seed(0)
            self.assertTrue(torch.equal(self.score(0), expected))
            torch.manual_seed(0)
            first = self.score(1)
        torch.manual_seed(0)
        self.assertTrue(torch.equal(first, self.score(1)))

    def test_routing_1_ignores_earlier_draws(self):
        torch = self.torch
        torch.manual_seed(1)
        a = self.score(2)
        torch.manual_seed(99)
        torch.randn(100)
        b = self.score(2)
        self.assertTrue(torch.equal(a, b))

    def test_every_routing_leaves_the_global_generator_as_routing_0(self):
        torch = self.torch
        for env in ({}, {"TUNE_MOE_ROUTING_SEED": "5"}):
            after = []
            for seed in (0, 1, 2):
                with (
                    self.subTest(env=env, routing=seed),
                    mock.patch.dict(os.environ, env),
                ):
                    if not env:
                        os.environ.pop("TUNE_MOE_ROUTING_SEED", None)
                    torch.manual_seed(0)
                    self.score(seed)
                    after.append(torch.randn(16))
            self.assertTrue(torch.equal(after[0], after[1]))
            self.assertTrue(torch.equal(after[0], after[2]))

    def test_routings_differ(self):
        torch = self.torch
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("TUNE_MOE_ROUTING_SEED", None)
            torch.manual_seed(0)
            scores = [self.score(seed) for seed in (0, 1, 2)]
        self.assertFalse(torch.equal(scores[0], scores[1]))
        self.assertFalse(torch.equal(scores[1], scores[2]))

    def test_negative_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            self.score(-1)

    def test_env_seed_draws_the_routing_of_the_same_number(self):
        with mock.patch.dict(os.environ, {"TUNE_MOE_ROUTING_SEED": "10"}):
            self.assertTrue(self.torch.equal(self.score(0), self.score(10)))

    def test_distinct_routings_skip_the_one_that_repeats_routing_0(self):
        from aiter.tuning.moe.routing import distinct_routings

        cases = [
            (None, 10, 3, (), [10, 11, 12]),
            ("100", 10, 3, (), [10, 11, 12]),
            ("10", 10, 3, (), [11, 12, 13]),
            ("11", 10, 3, (), [10, 12, 13]),
            ("1", 1, 2, (), [2, 3]),
            (None, 10, 3, (10,), [11, 12, 13]),
            (None, 1, 0, (), []),
        ]
        for env_seed, start, count, taken, expected in cases:
            with (
                self.subTest(env_seed=env_seed, start=start, taken=taken),
                mock.patch.dict(os.environ, {}),
            ):
                os.environ.pop("TUNE_MOE_ROUTING_SEED", None)
                if env_seed is not None:
                    os.environ["TUNE_MOE_ROUTING_SEED"] = env_seed
                self.assertEqual(distinct_routings(start, count, taken), expected)
        with self.assertRaises(ValueError):
            distinct_routings(0, 2)


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestGeneratorsPassRoutingSeed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from aiter import ActivationType, QuantType, dtypes
        from aiter.tuning.moe import inputs, mxfp4_v2_tune_utils
        from aiter.tuning.moe.backends import flydsl_v2

        cls.torch = torch
        cls.dtypes = dtypes
        cls.QuantType = QuantType
        cls.silu = ActivationType.Silu
        cls.inputs = inputs
        cls.v2_utils = mxfp4_v2_tune_utils
        cls.flydsl_v2 = flydsl_v2

    def test_routing_seed_is_a_keyword_after_device(self):
        # Existing tasks leave it out; a second-pass task adds it by name, and
        # a call that ends in device still passes the device.
        gens = [
            self.inputs.generate_data,
            self.inputs.generate_asm_stage1,
            self.inputs.generate_data_2stages,
            self.inputs.generate_data_1stage,
            self.flydsl_v2.generate_v2_stage1_data,
            self.flydsl_v2.generate_v2_stage2_data,
        ]
        for gen in gens:
            with self.subTest(gen=gen.__name__):
                params = inspect.signature(gen).parameters
                self.assertEqual(params["routing_seed"].default, 0)
                self.assertIs(
                    params["routing_seed"].kind, inspect.Parameter.KEYWORD_ONLY
                )
                self.assertEqual(list(params)[-2:], ["device", "routing_seed"])

    def common(self):
        dt = self.dtypes
        return (
            TOKEN,
            MODEL_DIM,
            INTER_DIM,
            EXPERT,
            TOPK,
            self.silu,
            dt.bf16,
            dt.bf16,
            dt.bf16,
            self.QuantType.No,
            True,
        )

    def forwarded(self, call):
        with (
            mock.patch.object(self.inputs, "generate_data", side_effect=_stop) as gd,
            self.assertRaises(_Stop),
        ):
            call()
        return gd.call_args.kwargs["routing_seed"]

    def test_wrappers_forward_routing_seed(self):
        i, c = self.inputs, self.common()
        cases = {
            "asm_stage1": lambda: i.generate_asm_stage1(
                *c, 0, BLOCK_M, device="cpu", routing_seed=2
            ),
            "2stages": lambda: i.generate_data_2stages(
                *c, 0, BLOCK_M, 1, False, device="cpu", routing_seed=2
            ),
            "opus_sorted_stage2": lambda: i.generate_opus_sorted_stage2_data(
                *c, 0, BLOCK_M, 2, False, device="cpu", routing_seed=2
            ),
            "1stage": lambda: i.generate_data_1stage(
                *c, BLOCK_M, device="cpu", routing_seed=2
            ),
        }
        for name, call in cases.items():
            with self.subTest(gen=name):
                self.assertEqual(self.forwarded(call), 2)

    def v2_args(self):
        return (
            TOKEN,
            MODEL_DIM,
            INTER_DIM,
            EXPERT,
            TOPK,
            BLOCK_M,
            "fp4",
            "fp4",
            self.silu,
        )

    def test_v2_generators_forward_routing_seed(self):
        for gen in (
            self.flydsl_v2.generate_v2_stage1_data,
            self.flydsl_v2.generate_v2_stage2_data,
        ):
            with (
                self.subTest(gen=gen.__name__),
                mock.patch.object(self.flydsl_v2, "_v2_gen", side_effect=_stop) as g,
            ):
                with self.assertRaises(_Stop):
                    gen(*self.v2_args(), 0, 0, device="cpu", routing_seed=2)
                self.assertEqual(g.call_args.kwargs["routing_seed"], 2)

    def test_v2_generators_draw_on_the_device_asked(self):
        torch = self.torch
        for gen in (
            self.flydsl_v2.generate_v2_stage1_data,
            self.flydsl_v2.generate_v2_stage2_data,
        ):
            seen = []

            def record(*args, seen=seen, **kwargs):
                seen.append(torch.get_default_device())
                raise _Stop

            with (
                self.subTest(gen=gen.__name__),
                mock.patch.object(self.flydsl_v2, "_v2_gen", side_effect=record),
            ):
                with self.assertRaises(_Stop):
                    gen(*self.v2_args(), device="meta")
                self.assertEqual(seen, [torch.device("meta")])

    def test_v2_ep_rejects_a_second_routing(self):
        for gen in (
            self.flydsl_v2.generate_v2_stage1_data,
            self.flydsl_v2.generate_v2_stage2_data,
        ):
            with (
                self.subTest(gen=gen.__name__),
                self.assertRaisesRegex(ValueError, "EP mode"),
            ):
                gen(*self.v2_args(), 8, 0, device="cpu", routing_seed=1)

    def scores(self, routing_seed):
        """Router scores generate_data and the FlyDSL v2 generator build."""
        torch, dt = self.torch, self.dtypes
        seen = {}

        def capture(key):
            def topk(inp, score, *args, **kwargs):
                seen[key] = score.clone()
                raise _Stop

            return topk

        def no_quant(w, *args, **kwargs):
            return w, None

        env = {k: v for k, v in os.environ.items() if k != "TUNE_MOE_ROUTING_SEED"}
        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.device("cpu"))
            stack.enter_context(mock.patch.dict(os.environ, env, clear=True))
            stack.enter_context(
                mock.patch.object(self.inputs, "weight_quant", side_effect=no_quant)
            )
            for module in (self.inputs, self.v2_utils):
                stack.enter_context(
                    mock.patch.object(module, "TUNE_MOE_EXPERT_BALANCE", False)
                )
            with (
                mock.patch.object(self.inputs, "fused_topk", capture("data")),
                self.assertRaises(_Stop),
            ):
                self.inputs.generate_data(
                    TOKEN,
                    MODEL_DIM,
                    INTER_DIM,
                    EXPERT,
                    TOPK,
                    dt.bf16,
                    dt.bf16,
                    dt.bf16,
                    self.QuantType.No,
                    True,
                    BLOCK_M,
                    device="cpu",
                    routing_seed=routing_seed,
                )
            with (
                mock.patch.object(self.v2_utils, "fused_topk", capture("v2")),
                self.assertRaises(_Stop),
            ):
                self.v2_utils.gen(
                    TOKEN,
                    MODEL_DIM,
                    INTER_DIM,
                    EXPERT,
                    TOPK,
                    BLOCK_M,
                    routing_seed=routing_seed,
                )
        return seen["data"], seen["v2"]

    def test_v2_gets_generate_datas_routing(self):
        for routing_seed in (0, 1, 2):
            with self.subTest(routing_seed=routing_seed):
                data, v2 = self.scores(routing_seed)
                self.assertTrue(self.torch.equal(data, v2))

    def test_second_routing_differs_from_the_first(self):
        self.assertFalse(self.torch.equal(self.scores(0)[0], self.scores(1)[0]))


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestBenchRoutingsOption(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune

        cls.gemm_moe_tune = gemm_moe_tune

    def parse(self, *argv):
        tuner = self.gemm_moe_tune.FmoeTuner("benchFmoe", ["token"], ["us"], "bench")
        with mock.patch.object(sys, "argv", ["gemm_moe_tune.py", *argv]):
            return tuner.parse_args()

    def test_default_times_routing_0_only(self):
        self.assertIsNone(self.parse("--run_config").bench_routings)

    def test_routings_are_listed(self):
        for argv in (
            ("--run_config", "--bench-routings", "10,11,12"),
            ("--compare", "--bench-routings", "10,11,12"),
        ):
            with self.subTest(argv=argv):
                self.assertEqual(self.parse(*argv).bench_routings, [10, 11, 12])

    def test_bad_routings_are_rejected(self):
        for argv in (
            ("--run_config", "--bench-routings", "-1"),
            ("--run_config", "--bench-routings", "10,x"),
            ("--bench-routings", "10"),
            ("--e2e_tune", "--ep-size", "8", "--bench-routings", "10,11"),
        ):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                    self.parse(*argv)
                self.assertIn("--bench-routings", err.getvalue())


if __name__ == "__main__":
    unittest.main()
