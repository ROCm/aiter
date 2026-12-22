# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Where the FlyDSL v2 data helpers create tensors when called directly.

Importing the tuner does not make CUDA the default device, so a direct call
must place its tensors with ``device=``, not with the process default. To run
without a GPU, the test makes ``meta`` the process default and asks for
``cpu``: a tensor that follows the default lands on ``meta``. The data
generators and the GPU kernels (``moe_sorting``, ``moe_sorting_flydsl``,
``moe_mxfp4_sort``, ``torch.cuda.synchronize``) are replaced, so this checks the
device each step runs under and where the buffers go, not that real kernels
accept them.
"""

import contextlib
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

TOKEN, MODEL_DIM, INTER_DIM, EXPERT, TOPK, BLOCK_M, EP = 4, 64, 64, 2, 2, 32, 8
MAX_SORTED = 64


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "the fmoe tuner needs torch"
)
class TestFmoeInputDevices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from aiter import ActivationType
        from aiter.tuning.moe import fused_moe, mxfp4_v2_tune_utils
        from aiter.tuning.moe.backends import flydsl_v2

        cls.torch = torch
        cls.ActivationType = ActivationType
        cls.FmoeTuner = fused_moe.FmoeTuner
        cls.flydsl_v2 = flydsl_v2
        cls.v2_utils = mxfp4_v2_tune_utils
        cls.default = torch.device("meta")
        cls.requested = torch.device("cpu")

    def setUp(self):
        torch = self.torch
        self.addCleanup(torch.set_default_device, torch.get_default_device())
        torch.set_default_device(self.default)
        self.ran = []

    def check_device(self, step):
        self.ran.append(step)
        self.assertEqual(
            self.torch.get_default_device(),
            self.requested,
            f"{step} ran under the process default, not under device=",
        )

    def zeros(self, *shape, dtype=None):
        return self.torch.zeros(shape, dtype=dtype or self.torch.uint8)

    def data(self):
        f32, i32 = self.torch.float32, self.torch.int32
        return {
            "inp": self.zeros(TOKEN, MODEL_DIM, dtype=f32),
            "a1_qt": self.zeros(TOKEN, MODEL_DIM // 2),
            "a1_scale": self.zeros(TOKEN, MODEL_DIM // 32),
            "topk_ids": self.zeros(TOKEN, TOPK, dtype=i32),
            "topk_weights": self.zeros(TOKEN, TOPK, dtype=f32),
            "local_topk_ids": self.zeros(TOKEN, TOPK, dtype=i32),
            "expert_mask": self.zeros(EXPERT * EP + 1, dtype=i32),
            "num_local_tokens": self.zeros(1, dtype=i32),
            "ref1": self.zeros(TOKEN, TOPK, INTER_DIM, dtype=f32),
            "ref2": self.zeros(TOKEN, MODEL_DIM, dtype=f32),
            "ref2_quantized": None,
            "adtype": "fp4",
            "stage2_adtype": "fp4",
            "base": {
                "w1_qt_shuf": self.zeros(EXPERT, 2 * INTER_DIM, MODEL_DIM // 2),
                "w1_scale_shuf": self.zeros(EXPERT, 2 * INTER_DIM, MODEL_DIM // 32),
                "w2_qt_shuf": self.zeros(EXPERT, MODEL_DIM, INTER_DIM // 2),
                "w2_scale_shuf": self.zeros(EXPERT, MODEL_DIM, INTER_DIM // 32),
            },
        }

    def fake_gen(self, step):
        def gen(*args, **kwargs):
            self.check_device(step)
            return self.data()

        return gen

    def fake_build_inputs(self, *args, **kwargs):
        self.check_device("_v2_build_inputs")
        i32 = self.torch.int32
        return {
            "isq": self.zeros(MAX_SORTED, INTER_DIM // 2),
            "iss": self.zeros(MAX_SORTED, INTER_DIM // 32),
            "w2u8": self.zeros(EXPERT, MODEL_DIM, INTER_DIM // 2),
            "w2sc": self.zeros(EXPERT, MODEL_DIM, INTER_DIM // 32),
            "sei": self.zeros(MAX_SORTED // BLOCK_M, dtype=i32),
            "cumsum": self.zeros(2, dtype=i32),
            "sti": self.zeros(MAX_SORTED, dtype=i32),
            "swt": self.zeros(MAX_SORTED, dtype=self.torch.float32),
            "n": 0,
            "max_sorted": MAX_SORTED,
        }

    def fake_populate(self, *args, **kwargs):
        self.check_device("_v2_populate_stage2")

    def fake_moe_sorting(self, topk_ids, topk_weights, *args, **kwargs):
        """Like the kernel: outputs on the device of topk_ids."""
        torch, dev = self.torch, topk_ids.device
        return (
            torch.zeros(MAX_SORTED, dtype=torch.int32, device=dev),
            torch.zeros(MAX_SORTED, dtype=torch.float32, device=dev),
            torch.zeros(MAX_SORTED // BLOCK_M, dtype=torch.int32, device=dev),
            torch.tensor([TOKEN * TOPK, 0], dtype=torch.int32, device=dev),
            None,
        )

    def fake_mxfp4_sort(self, scale, sorted_ids, **kwargs):
        return self.torch.zeros(1, dtype=self.torch.uint8, device=sorted_ids.device)

    def fake_moe_sorting_flydsl(self, topk_ids, topk_weights, sti, swt, sei, nv, *a):
        """Like the kernel: writes into the buffers it is given."""
        for t in (sti, swt, sei, nv):
            t.zero_()

    def fake_scale_shuffle(self, asc, sti, *args, **kwargs):
        return self.torch.zeros(1, dtype=self.torch.uint8, device=sti.device)

    @contextlib.contextmanager
    def replaced(self, gen=None):
        v2 = self.flydsl_v2
        with (
            mock.patch.object(v2, "_v2_gen", gen or self.fake_gen("_v2_gen")),
            mock.patch.object(v2, "_v2_gen_ep", self.fake_gen("_v2_gen_ep")),
            mock.patch.object(v2, "_v2_build_inputs", self.fake_build_inputs),
            mock.patch.object(v2, "_v2_populate_stage2", self.fake_populate),
            mock.patch.object(v2, "moe_sorting", self.fake_moe_sorting),
            mock.patch.object(v2, "moe_mxfp4_sort", self.fake_mxfp4_sort),
            mock.patch.object(self.torch.cuda, "synchronize"),
        ):
            yield

    def call(self, stage, ep):
        generate = {
            1: self.FmoeTuner.generate_v2_stage1_data,
            2: self.FmoeTuner.generate_v2_stage2_data,
        }[stage]
        return generate(
            TOKEN,
            MODEL_DIM,
            INTER_DIM,
            EXPERT,
            TOPK,
            BLOCK_M,
            "fp4",
            "fp4",
            self.ActivationType.Silu,
            ep=ep,
            device=str(self.requested),
        )

    def assertOnRequestedDevice(self, out):
        off = sorted(
            name
            for name, t in out.items()
            if self.torch.is_tensor(t) and t.device != self.requested
        )
        self.assertEqual(off, [], "tensors not on device=")

    def assertDefaultKept(self):
        self.assertEqual(self.torch.get_default_device(), self.default)

    def test_stage1_ep_buffers_follow_device(self):
        # _v2_build_inputs_ep runs after the generator's device context; isq is
        # the stage-1 kernel's output buffer.
        with self.replaced():
            out = self.call(1, EP)
        self.assertEqual(self.ran, ["_v2_gen_ep"])
        self.assertOnRequestedDevice(out)
        self.assertDefaultKept()

    def test_ep_buffers_follow_the_sorted_ids(self):
        # Stage 1 returns isq but not iss, and stage 2 runs this under
        # torch.device(device), which would hide a missing device= on either.
        with self.torch.device(self.requested):
            d = self.data()
        with self.replaced():
            v = self.flydsl_v2._v2_build_inputs_ep(d, MODEL_DIM, INTER_DIM, BLOCK_M)
        self.assertOnRequestedDevice(v)

    def test_buffers_follow_the_data(self):
        # Both stages call this for ep=0. Its buffers take device= explicitly,
        # so a device context around the call would not move them.
        with self.torch.device(self.requested):
            d = self.data()
        v2u = self.v2_utils
        with (
            mock.patch.object(v2u, "moe_sorting_flydsl", self.fake_moe_sorting_flydsl),
            mock.patch.object(
                v2u, "_mxfp4_a_scale_sorted_shuffled", self.fake_scale_shuffle
            ),
            mock.patch.object(self.torch.cuda, "synchronize"),
        ):
            v = v2u.build_v2_inputs(
                d, TOKEN, MODEL_DIM, INTER_DIM, EXPERT, TOPK, BLOCK_M
            )
        self.assertOnRequestedDevice(v)

    def test_stage2_runs_under_device(self):
        steps = {
            0: ["_v2_gen", "_v2_build_inputs", "_v2_populate_stage2"],
            EP: ["_v2_gen_ep", "_v2_populate_stage2"],
        }
        for ep, expected in steps.items():
            with self.subTest(ep=ep):
                self.ran = []
                with self.replaced():
                    out = self.call(2, ep)
                self.assertEqual(self.ran, expected)
                self.assertOnRequestedDevice(out)
                self.assertDefaultKept()

    def test_default_device_is_kept_after_an_error(self):
        def failing_gen(*args, **kwargs):
            raise RuntimeError("generator failed")

        for stage in (1, 2):
            with self.subTest(stage=stage):
                with (
                    self.replaced(gen=failing_gen),
                    self.assertRaisesRegex(RuntimeError, "generator failed"),
                ):
                    self.call(stage, 0)
                self.assertDefaultKept()


if __name__ == "__main__":
    unittest.main(verbosity=2)
