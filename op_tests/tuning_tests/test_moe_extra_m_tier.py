# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Extra tuned-row tiers of the fused-MoE lookup (``tuned.tuned_token``).

A default-table fMoE row at a prefill token count between two ``get_padded_M``
buckets (Kimi-K3.1's A4W4 row at 3584 tokens) is a tier of its shape: M rows of
that shape with M <= tier < get_padded_M(M) key on it, every other shape keys on
its bucket. A row keyed on a nonzero ``intermediate_pad`` is no tier. No GPU:

    GPU_ARCHS=gfx950 CU_NUM=256 python3 -m unittest \
        op_tests.tuning_tests.test_moe_extra_m_tier -v
"""

import contextlib
import csv
import functools
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("GPU_ARCHS", "gfx950")
os.environ.setdefault("CU_NUM", "256")

import pandas as pd
import torch

import aiter.fused_moe as fm
from aiter import ActivationType, QuantType, dtypes
from aiter.moev2.dispatch import tuned
from aiter.moev2.shapes import get_padded_M

KIMI_A4W4 = Path(__file__).resolve().parents[2] / (
    "aiter/configs/model_configs/kimik3_a4w4_tuned_fmoe.csv"
)
# get_2stage_cfgs's positional arguments after the token (model_dim .. doweight_stage1)
A4W4 = (3584, 384, 896, 16, dtypes.bf16, dtypes.fp4x2, dtypes.fp4x2)
A4W4 += (QuantType.per_1x32, True, ActivationType.Situv2, False)
A8W4 = (3584, 512, 896, 16, dtypes.bf16, dtypes.fp8, dtypes.fp4x2)
A8W4 += (QuantType.per_1x32, True, ActivationType.Situv2, False)
OTHER = A4W4[:1] + (768,) + A4W4[2:]  # another inter_dim, same table
SILU = A4W4[:9] + (ActivationType.Silu,) + A4W4[10:]  # A4W4's dims, another key
SILU_ROW = {"act_type": str(ActivationType.Silu)}


@contextlib.contextmanager
def _table(rows):
    """The default table is `rows` [(inter_dim, token[, {column: cell}])] in the
    block: the Kimi-K3.1 A4W4 4096 row, re-keyed."""
    with open(KIMI_A4W4) as f:
        table = list(csv.DictReader(f))
    proto = next(r for r in table if r["token"] == "4096" and r["inter_dim"] == "384")
    rows = [
        {**proto, "inter_dim": i, "token": t, **(x[0] if x else {})}
        for i, t, *x in rows
    ]
    with tempfile.TemporaryDirectory() as d, mock.patch.dict(
        os.environ, {"AITER_CONFIG_FMOE": ""}
    ), mock.patch("aiter.jit.core.AITER_CONFIG_FMOE", f"{d}/t.csv"), mock.patch(
        "aiter.jit.core.model_config_files", lambda _: []
    ):
        pd.DataFrame(rows).to_csv(f"{d}/t.csv", index=False)
        tuned.clear_cache()
        try:
            yield
        finally:
            tuned.clear_cache()


def _gfx950(test):
    for target in (tuned, fm):
        for name in ("get_gfx_runtime", "get_gfx"):
            if hasattr(target, name):
                test = mock.patch.object(target, name, new=lambda: "gfx950")(test)
        test = mock.patch.object(target, "get_cu_num", new=lambda: 256)(test)
    return test


@_gfx950
class ExtraMTierTest(unittest.TestCase):
    def test_tier_comes_from_the_shape_rows(self):
        self.assertIs(tuned._is_tier_token(3000), True)  # a bool, not 3000 & 2999
        self.assertIs(tuned._is_tier_token(4096), False)
        with _table([(384, 2048), (384, 3584), (384, 4096)]):
            for m, want in ((2048, 2048), (2049, 3584), (3584, 3584), (3585, 4096)):
                self.assertEqual(tuned.tuned_token(m, *A4W4), want, m)
                self.assertEqual(tuned.tuned_token(m, *OTHER), get_padded_M(m), m)
            # a dedicated table (FHMoE's config_file) has no tiers
            self.assertEqual(
                tuned.tuned_token(3000, *A4W4, config_file="dedicated.csv"), 4096
            )
        with _table([(384, 2048), (384, 4096)]):
            self.assertEqual(tuned.tuned_token(3000, *A4W4), 4096)
        # one dims, two keys: each key's tier reaches its own lookups, in either order
        for rows in (
            [(384, 3584), (384, 6000, SILU_ROW)],
            [(384, 6000, SILU_ROW), (384, 3584)],
        ):
            with _table(rows):
                self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
                self.assertEqual(tuned.tuned_token(5000, *A4W4), 8192)
                self.assertEqual(tuned.tuned_token(5000, *SILU), 6000)
                self.assertEqual(tuned.tuned_token(3000, *SILU), 4096)

    def test_another_shapes_off_bucket_row_does_not_move_kimi(self):
        """tuned_token(2500, *A4W4) was 3000 when the tiers were one global list."""
        with _table([(384, 3584), (384, 4096), (768, 3000), (768, 4096)]):
            self.assertEqual(tuned.tuned_token(2500, *A4W4), 3584)
            self.assertEqual(tuned.tuned_token(3200, *A4W4), 3584)
            self.assertEqual(tuned.tuned_token(2500, *OTHER), 3000)
            self.assertEqual(tuned.tuned_token(3200, *OTHER), 4096)
            # the shape-free token (the call cache's row key) takes every shape's tiers
            self.assertEqual(tuned.tuned_token(2500), 3000)
            self.assertEqual(tuned.tuned_token(3200), 3584)

    def test_a_pad_keyed_row_is_no_tier(self):
        """Pad-keyed as `read_table` reads the cell: a nonzero number (32), not 0.5."""
        pad = "intermediate_pad"
        with _table([(384, 3584, {pad: "0.5"}), (768, 3584, {pad: "32"})]):
            self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
            self.assertEqual(tuned.tuned_token(3000, *OTHER), 4096)

    def test_decode_sizes_key_on_their_bucket(self):
        """Decode-size off-bucket rows (other models' tables) are no tiers."""
        with _table([(384, 40), (384, 168), (384, 1000), (384, 3000)]):
            self.assertEqual(tuned.tuned_token(30, *A4W4), 32)
            self.assertEqual(tuned.tuned_token(1000, *A4W4), 1024)
            self.assertEqual(tuned.tuned_token(1000), 1024)
            self.assertEqual(tuned.tuned_token(2500, *A4W4), 3000)

    def test_user_tables_turn_the_tiers_off(self):
        """v2 reads the user's table, which may lack the shipped tier row; so does
        legacy with a user's AITER_CONFIG_FMOE."""
        tuned.clear_cache()
        self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
        for name in ("AITER_MOEV2_TUNED_TABLE", "AITER_CONFIG_FMOE"):
            with mock.patch.dict(os.environ, {name: "user.csv"}):
                tuned.clear_cache()  # the variables are read once per process
                self.assertEqual(tuned.tuned_token(3000, *A4W4), 4096, name)
                self.assertEqual(tuned.tuned_token(3000), 4096, name)
        tuned.clear_cache()

    def test_shipped_table(self):
        """The shipped Kimi-K3.1 A4W4 shape has the 3584 tier, its A8W4 and A16W4
        shapes none."""
        tuned.clear_cache()
        self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
        self.assertEqual(tuned.tuned_token(3000, *A8W4), 4096)
        self.assertEqual(tuned.tuned_token(3600, *A4W4), 4096)
        # same dims, other activation dtype (the shipped A16W4 rows)
        for q_a in (dtypes.bf16, dtypes.fp8):
            shape = A4W4[:5] + (q_a,) + A4W4[6:]
            self.assertEqual(tuned.tuned_token(3000, *shape), 4096, q_a)
        self.assertIn(3584, tuned._all_tiers())
        # An empty AITER_CONFIG_FMOE leaves the default path empty: skipped, as the
        # merge skips it; the model tables still give their tiers.
        with mock.patch.dict(os.environ, {"AITER_CONFIG_FMOE": ""}), mock.patch(
            "aiter.jit.core.AITER_CONFIG_FMOE", ""
        ):
            tuned.clear_cache()
            self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
        tuned.clear_cache()

    def test_get_2stage_cfgs_runs_the_tier_row(self):
        def cfg(token, shape):
            return fm.get_2stage_cfgs(
                token, *shape, 0, 0, True, situ_beta=4.0, situ_linear_beta=1.0
            )

        fm.get_2stage_cfgs.cache_clear()
        try:
            tier = cfg(tuned.tuned_token(3000, *A4W4), A4W4)
            bucket = cfg(4096, A4W4)
        finally:
            fm.get_2stage_cfgs.cache_clear()
        self.assertEqual(tier.block_m, 64)
        self.assertNotEqual(tier.block_m, bucket.block_m)

    def test_moev2_reads_the_tier_row(self):
        from aiter.moev2 import api
        from aiter.moev2.dispatch import tuned_table

        tuned.clear_cache()
        args = (tuned.tuned_token(3000, *A4W4), *A4W4, 0, 0, True)
        kwargs = {"situ_beta": 4.0, "situ_linear_beta": 25.0}
        problem = api.problem_from_key(args, kwargs, arch="gfx950", cu_num=256)
        self.assertEqual(problem.shape.m, 3584)
        self.assertEqual(int(tuned_table.lookup(problem).cells["block_m"]), 64)

    @mock.patch.object(fm, "_MOE_ROW_STRIDED_QUANT_INPUT", True)
    def test_row_strided_quant_input_gate(self):
        """Each conjunct of the gate that leaves a column slice uncopied."""

        def gate(m, n, dtype=dtypes.bf16, qt=QuantType.per_1x32, qa=dtypes.fp4x2):
            x = torch.empty(m, 2 * n, dtype=dtype)[:, :n]  # a column slice
            return fm._row_strided_quant_input(x, qt, qa)

        self.assertTrue(gate(64, 7168))
        self.assertFalse(gate(128, 4096))  # the fused decode sort+quant's inputs
        self.assertTrue(gate(129, 4096))
        self.assertFalse(gate(64, 7168, qt=QuantType.per_1x128))
        self.assertFalse(gate(64, 7168, qa=dtypes.fp8))  # the MXFP8 sort reads dense
        self.assertFalse(gate(64, 7168, dtype=dtypes.fp32))
        with mock.patch.object(fm, "_MOE_ROW_STRIDED_QUANT_INPUT", False):
            self.assertFalse(gate(64, 7168))

    def test_fused_moe_1stage_reads_strided_rows(self):
        """Only `fused_moe_1stage`'s MXFP4 per-1x32 quant branch reads strided rows."""

        def stage1(func=fm.fused_moe_1stage, qa=dtypes.fp4x2, **kw):
            kw.setdefault("quant_type", QuantType.per_1x32)
            return fm.fused_moe_1stage_reads_strided_rows(
                functools.partial(func, **kw), qa
            )

        self.assertTrue(stage1())
        self.assertFalse(stage1(xbf16=True))
        self.assertFalse(stage1(qa=dtypes.fp8))
        self.assertFalse(stage1(quant_type=QuantType.per_1x128))
        self.assertFalse(stage1(func=fm.asm_stage1))


if __name__ == "__main__":
    unittest.main()
