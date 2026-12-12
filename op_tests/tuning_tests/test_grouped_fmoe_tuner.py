# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""GroupedFmoeTuner times each candidate on its own row and activation dtype.

Each candidate is written to its own CSV, but ``_find_grouped_config`` is memoized
on the shape alone, so without a cache clear every candidate after the first is
timed with the first one's row. An a8w4 candidate also has to ask fused_moe for
fp8 activations: the gfx1250 default is fp4, which runs the a4w4 path and misses
the candidate's row.

Requires torch (importing aiter pulls it in). No GPU: the lookup's arch and CU
count are pinned to gfx1250 and 256, and fused_moe is replaced by the row lookup
it makes.

Run:
    GPU_ARCHS=gfx1250 CU_NUM=256 python3 -m unittest \
        op_tests.tuning_tests.test_grouped_fmoe_tuner -v
"""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("GPU_ARCHS", "gfx1250")
os.environ.setdefault("CU_NUM", "256")

try:
    import torch

    from aiter import dtypes
    from aiter.ops.flydsl import grouped_moe_gfx1250 as grouped_mod
    from csrc.ck_gemm_moe_2stages_codegen import gemm_moe_tune as tune

    _IMPORT_ERR = None
except Exception as e:  # noqa: BLE001
    _IMPORT_ERR = e

# The grouped tuner's key and result columns (gemm_moe_tune.py, __main__).
KEY = [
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
    "gate_mode",
    "ep_fused",
]
RESULT = [
    "max_m",
    "tile_m",
    "tile_n",
    "tile_k",
    "m_warp",
    "n_warp",
    "num_buffers",
    "grouped_persistent_m",
    "persistent_workers",
    "kernelName1",
    "kernelName2",
    "us",
    "tflops",
    "bw",
]
TOKEN = 2048
ARGS = SimpleNamespace(warmup=1, iters=1)


def _row(q_dtype_a):
    return {
        "gfx": "gfx1250",
        "cu_num": "256",
        "token": str(TOKEN),
        "model_dim": "7168",
        "inter_dim": "768",
        "expert": "384",
        "topk": "6",
        "act_type": "ActivationType.Silu",
        "dtype": "torch.bfloat16",
        "q_dtype_a": q_dtype_a,
        "q_dtype_w": str(dtypes.fp4x2),
        "q_type": "QuantType.per_1x32",
        "use_g1u1": "1",
        "doweight_stage1": "0",
        "gate_mode": "GateMode.SEPARATED",
        "ep_fused": "",
    }


class GroupedFmoeTunerCandidateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _IMPORT_ERR is not None:
            raise unittest.SkipTest(f"aiter import failed: {_IMPORT_ERR}")

    def setUp(self):
        grouped_mod._find_grouped_config.cache_clear()
        grouped_mod._GROUPED_CONFIG_CACHE.clear()
        self.addCleanup(grouped_mod._find_grouped_config.cache_clear)
        self.addCleanup(grouped_mod._GROUPED_CONFIG_CACHE.clear)
        self.seen = []
        self.tuner = tune.GroupedFmoeTuner("groupedFmoeTuner", KEY, RESULT, "test")
        self.tuner.policy_for = lambda args: SimpleNamespace(
            record=lambda *a, **k: None
        )
        for patcher in (
            mock.patch.object(grouped_mod, "get_gfx", return_value="gfx1250"),
            mock.patch("aiter.jit.utils.chip_info.get_cu_num", return_value=256),
            mock.patch.object(tune, "fused_moe", self._lookup_row),
            mock.patch.object(
                self.tuner, "_prepare_grouped_case", return_value=(None,) * 7
            ),
            mock.patch("aiter.test_common.run_perftest", return_value=(None, 1.0)),
            mock.patch.object(torch.cuda, "synchronize"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _lookup_row(self, *args, **kwargs):
        q_dtype_a = kwargs.get("quant_dtype_a", dtypes.fp4x2)
        row = grouped_mod._find_grouped_config(
            token_num=grouped_mod._get_padded_m(TOKEN),
            model_dim=7168,
            inter_dim=768,
            experts=384,
            topk=6,
            activation=kwargs["activation"],
            dtype=kwargs["dtype"],
            q_dtype_a=q_dtype_a,
            q_dtype_w=dtypes.fp4x2,
            quant_type=kwargs["quant_type"],
        )
        self.seen.append((q_dtype_a, None if row is None else int(row["tile_m"])))

    def _run(self, row, tile_m):
        self.tuner._run_candidate(row, self.tuner._candidate_row(row, tile_m), ARGS)
        return self.seen[-1]

    def test_each_candidate_is_timed_on_its_own_row(self):
        row = _row(str(dtypes.fp4x2))
        self.assertEqual([self._run(row, t)[1] for t in (32, 64, 128)], [32, 64, 128])

    def test_an_a8w4_candidate_runs_on_fp8_activations(self):
        self.assertEqual(self._run(_row(str(dtypes.fp8)), 64), (dtypes.fp8, 64))
        self.assertEqual(self._run(_row(str(dtypes.fp4x2)), 64), (dtypes.fp4x2, 64))


if __name__ == "__main__":
    unittest.main()
