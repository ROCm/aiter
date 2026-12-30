# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Extra tuned-row tiers of the fused-MoE lookup (``tuned.tuned_token``).

A default-table fMoE row at a prefill token count between two ``get_padded_M``
buckets (Kimi-K3.1's A4W4 row at 3584 tokens) is a tier of its shape: M rows of
that shape with M <= tier < get_padded_M(M) key on it, every other shape keys on
its bucket. A row keyed on a nonzero ``intermediate_pad`` is no tier. Checks
that the tier is resolved per shape (a second off-bucket row of another shape
does not move Kimi-K3.1's), that decode sizes never read the table, that legacy
``get_2stage_cfgs`` and ``moev2`` key on the resolved token, that ``call_cache``
keys rows finely enough, and that the DP shared-expert path keeps its own bucket
rule.

Requires torch (importing aiter pulls it in). No GPU: ``GPU_ARCHS`` and
``CU_NUM`` stand in for the device.

Run:
    GPU_ARCHS=gfx950 CU_NUM=256 python3 -m unittest \
        op_tests.tuning_tests.test_moe_extra_m_tier -v
"""

import csv
import functools
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("GPU_ARCHS", "gfx950")
os.environ.setdefault("CU_NUM", "256")

import torch

import aiter.fused_moe as fm
import aiter.fused_moe_dp_shared_expert as dp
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


def _rows(rows):
    """A tuned fMoE CSV body: the Kimi-K3.1 A4W4 4096 row, re-keyed per
    (inter, token[, act_type])."""
    with open(KIMI_A4W4) as f:
        table = list(csv.DictReader(f))
    proto = next(r for r in table if r["token"] == "4096" and r["inter_dim"] == "384")
    return list(proto), [
        {
            **proto,
            "inter_dim": str(i),
            "token": str(t),
            "act_type": str(act[0]) if act else proto["act_type"],
        }
        for i, t, *act in rows
    ]


def _tier_keys(table):
    """`tuned._tier_keys` of a `read_table` result: its keys at a tier token, less the
    keys of rows with a nonzero intermediate_pad (one field longer)."""
    return {
        k
        for k in table[0]
        if len(k) == len(tuned.INDEX_COLUMNS) and tuned._is_tier_token(int(k[2]))
    }


class _Table:
    """The default table replaced by `rows` [(inter_dim, token[, act_type])] for the block."""

    def __init__(self, rows):
        self.rows = rows

    def __enter__(self):
        self.dir = tempfile.TemporaryDirectory()
        path = f"{self.dir.name}/t.csv"
        fields, rows = _rows(self.rows)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        keys = _tier_keys(tuned.read_table(path, tuned.index_columns(False), False))
        self.patch = mock.patch.object(tuned, "_tier_keys", lambda: keys)
        self.patch.start()
        tuned.clear_cache()
        return self

    def __exit__(self, *exc):
        self.patch.stop()
        tuned.clear_cache()
        self.dir.cleanup()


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
        with _Table([(384, 2048), (384, 3584), (384, 4096)]):
            for m, want in ((2048, 2048), (2049, 3584), (3584, 3584), (3585, 4096)):
                self.assertEqual(tuned.tuned_token(m, *A4W4), want, m)
                self.assertEqual(tuned.tuned_token(m, *OTHER), get_padded_M(m), m)
            # a dedicated table (FHMoE's config_file) has no tiers
            self.assertEqual(
                tuned.tuned_token(3000, *A4W4, config_file="dedicated.csv"), 4096
            )
        with _Table([(384, 2048), (384, 4096)]):
            self.assertEqual(tuned.tuned_token(3000, *A4W4), 4096)
        # one dims, two keys: each key's tier reaches its own lookups, in either order
        for rows in (
            [(384, 3584), (384, 6000, ActivationType.Silu)],
            [(384, 6000, ActivationType.Silu), (384, 3584)],
        ):
            with _Table(rows):
                self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
                self.assertEqual(tuned.tuned_token(5000, *A4W4), 8192)
                self.assertEqual(tuned.tuned_token(5000, *SILU), 6000)
                self.assertEqual(tuned.tuned_token(3000, *SILU), 4096)

    def test_another_shapes_off_bucket_row_does_not_move_kimi(self):
        """tuned_M(2500, (3000, 3584)) was 3000 when the tiers were one global list."""
        with _Table([(384, 3584), (384, 4096), (768, 3000), (768, 4096)]):
            self.assertEqual(tuned.tuned_token(2500, *A4W4), 3584)
            self.assertEqual(tuned.tuned_token(3200, *A4W4), 3584)
            self.assertEqual(tuned.tuned_token(2500, *OTHER), 3000)
            self.assertEqual(tuned.tuned_token(3200, *OTHER), 4096)
            # call_cache: a cell never holds two tuned tokens of one shape
            cells = {}
            for m in range(2049, 4097, 7):
                for shape in (A4W4, OTHER, A8W4):
                    key = (tuned.tuned_token(m), shape)
                    self.assertEqual(
                        cells.setdefault(key, tuned.tuned_token(m, *shape)),
                        tuned.tuned_token(m, *shape),
                        m,
                    )

    def test_a_users_tuned_table_turns_the_tiers_off(self):
        """v2 reads the user's table, which may lack the shipped tier row."""
        with _Table([(384, 3584), (384, 4096)]):
            self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
            with mock.patch.dict(os.environ, {"AITER_MOEV2_TUNED_TABLE": "user.csv"}):
                tuned.clear_cache()  # the variable is read once per process
                self.assertEqual(tuned.tuned_token(3000, *A4W4), 4096)
                self.assertEqual(tuned.tuned_token(3000), 4096)
            tuned.clear_cache()
            self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)

    def test_the_tier_read_runs_no_table_merge_and_no_logging(self):
        """The tiers come from the shipped files themselves: reading them runs no
        `AITER_CONFIG_FMOE_FILE` merge (which logs) and leaves the logger alone, and
        gives the tiers of the merged table legacy reads."""
        from aiter import logger
        from aiter.jit.core import AITER_CONFIG, AITER_CONFIGS

        def merge(self):
            raise AssertionError("the tier read ran the table merge")

        with mock.patch.object(
            AITER_CONFIG, "AITER_CONFIG_FMOE_FILE", property(merge)
        ), mock.patch.object(
            logger, "setLevel", side_effect=AssertionError("set the logger level")
        ):
            tuned.clear_cache()
            tiers = tuned._shape_tiers()
        merged = _tier_keys(
            tuned.read_table(
                AITER_CONFIGS.AITER_CONFIG_FMOE_FILE, tuned.index_columns(False), False
            )
        )
        with mock.patch.object(tuned, "_tier_keys", lambda: merged):
            tuned.clear_cache()
            self.assertEqual(tiers, tuned._shape_tiers())
        self.assertIn((3584, 384, 896, 16), tiers)
        # An empty AITER_CONFIG_FMOE leaves the default path empty: skipped, as the
        # merge skips it; the model tables still give their tiers.
        with mock.patch.dict(os.environ, {"AITER_CONFIG_FMOE": ""}), mock.patch(
            "aiter.jit.core.AITER_CONFIG_FMOE", ""
        ):
            tuned.clear_cache()
            self.assertIn((3584, 384, 896, 16), tuned._shape_tiers())
        # A user's legacy table (AITER_CONFIG_FMOE) has no tiers.
        with mock.patch.dict(os.environ, {"AITER_CONFIG_FMOE": "user.csv"}):
            tuned.clear_cache()
            self.assertEqual(tuned._shape_tiers(), {})
        tuned.clear_cache()

    def test_a_pad_keyed_row_is_no_tier(self):
        """A row keyed on a nonzero intermediate_pad matches only calls with that pad,
        which `tuned_token` does not see: it gives no tier."""
        fields, rows = _rows([(384, 3584), (768, 3584)])
        rows[1]["intermediate_pad"] = "32"
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/t.csv"
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields + ["intermediate_pad"])
                w.writeheader()
                w.writerows(rows)
            with mock.patch.dict(os.environ, {"AITER_CONFIG_FMOE": ""}), mock.patch(
                "aiter.jit.core.AITER_CONFIG_FMOE", path
            ), mock.patch("aiter.jit.core.model_config_files", lambda _: []):
                tuned.clear_cache()
                self.assertEqual({k[3:5] for k in tuned._tier_keys()}, {(3584, 384)})
                table = tuned.read_table(path, tuned.index_columns(False), False)
                self.assertEqual(_tier_keys(table), tuned._tier_keys())
        tuned.clear_cache()

    def test_a_prefill_call_pays_cache_hits_only(self):
        """After a shape's first call, a call of it reads neither the environment, the
        table file nor the arch: cache hits only, `_shape_tiers` and `_tiers` on a tier
        shape, and `_shape_tiers` alone when M cannot reach any tier of its dims."""
        tuned.clear_cache()
        want = tuned.tuned_token(3000, *A4W4)

        def boom(*args, **kwargs):
            raise AssertionError("read again on a later call")

        with mock.patch.object(
            tuned.envs, "tuned_table_files", boom
        ), mock.patch.object(tuned, "_tier_keys", boom), mock.patch.object(
            tuned, "get_gfx_runtime", boom
        ), mock.patch.object(
            tuned, "get_cu_num", boom
        ):
            self.assertEqual(tuned.tuned_token(3000, *A4W4), want)
            self.assertEqual(tuned.tuned_token(2500, *A4W4), want)
        self.assertEqual(want, 3584)
        with mock.patch.object(tuned, "_tiers", boom):
            for m in (1025, 2048, 3585, 8192, 16384):
                self.assertEqual(tuned.tuned_token(m, *A4W4), get_padded_M(m), m)

    def test_decode_never_reads_the_table(self):
        def boom():
            raise AssertionError("decode read the tier table")

        with mock.patch.object(tuned, "_shape_tiers", boom), mock.patch.object(
            tuned, "_all_tiers", boom
        ):
            for m in (1, 7, 16, 129, 512, 1000, 1024):
                self.assertEqual(tuned.tuned_token(m, *A4W4), get_padded_M(m), m)
                self.assertEqual(tuned.tuned_token(m), get_padded_M(m), m)
        # decode-size off-bucket rows (other models' tables) are not tiers
        with _Table([(384, 40), (384, 168), (384, 1000), (384, 3000)]):
            self.assertEqual(tuned.tuned_token(30, *A4W4), 32)
            self.assertEqual(tuned.tuned_token(1000, *A4W4), 1024)
            self.assertEqual(tuned.tuned_token(2500, *A4W4), 3000)

    def test_shipped_table(self):
        """The shipped Kimi-K3.1 A4W4 shape has the 3584 tier, its A8W4 and A16W4
        shapes none."""
        tuned.clear_cache()
        self.assertEqual(tuned.tuned_token(3000, *A4W4), 3584)
        self.assertEqual(tuned.tuned_token(3000, *A8W4), 4096)
        self.assertEqual(tuned.tuned_token(3600, *A4W4), 4096)
        # same dims as the A4W4 row, other activation dtype (the shipped A16W4
        # rows): the tier key covers the dtypes, not only the dims
        for q_a in (dtypes.bf16, dtypes.fp8):
            shape = A4W4[:5] + (q_a,) + A4W4[6:]
            self.assertEqual(tuned.tuned_token(3000, *shape), 4096, q_a)
        self.assertIn(3584, tuned._all_tiers())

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

    def test_moev2_keys_on_the_tier(self):
        from aiter.moev2 import api
        from aiter.moev2.dispatch import tuned_table

        def key(m, shape):
            md, inter, e, topk, dtype, qa, qw, qt, g1u1, act, dw1 = shape
            w = SimpleNamespace(dtype=qw, is_shuffled=True)
            values = {"hidden_states": SimpleNamespace(dtype=dtype), "w1": w, "w2": w}
            values.update(doweight_stage1=dw1, hidden_pad=0, intermediate_pad=0)
            call = type("Call", (), {"__getitem__": lambda s, k: values.get(k)})()
            call.__dict__.update(
                M=m, model_dim=md, inter_dim=inter, E=e, topk=topk, dtype=dtype,
                quant_type=qt, isG1U1=g1u1, activation=act, gate_mode=None,
                block_size_M=None,
            )  # fmt: skip
            with mock.patch.object(
                api, "resolve_activation_dtype", return_value=qa
            ), mock.patch.object(
                api,
                "_normalize_mxfp4_activation_params",
                return_value=(4.0, 25.0, None),
            ), mock.patch.object(
                api, "get_gfx_runtime", return_value="gfx950"
            ):
                return api.dispatch_key(call)[0]

        def problem(args):
            kwargs = {"situ_beta": 4.0, "situ_linear_beta": 25.0}
            return api.problem_from_key(args[:15], kwargs, arch="gfx950", cu_num=256)

        tuned.clear_cache()
        for m, shape, want in ((3000, A4W4, 3584), (3000, A8W4, 4096)):
            args = key(m, shape)
            self.assertEqual(args[0], want)
            self.assertEqual(args[1:12], shape)
            self.assertEqual(problem(args).shape.m, want)
        row = tuned_table.lookup(problem(key(3000, A4W4))).cells
        self.assertEqual(int(row["block_m"]), 64)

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

    def test_dp_shared_expert_keeps_its_buckets(self):
        """The DP shared-expert path caps its token at 1024, below any tier."""
        for m, want in ((1, 16), (16, 16), (17, 32), (1000, 1024), (3000, 1024)):
            self.assertEqual(dp.get_padded_M(m), want, m)


if __name__ == "__main__":
    unittest.main()
