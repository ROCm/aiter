# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 Triton 3D lookup for plain head-dim <= 64 decode.

Requires torch. It does not need a GPU: the table is selected with arch="gfx1250".

Run:
    PYTHONPATH=. python3 op_tests/triton_tests/attention/test_unified_attention_config.py -v
"""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from aiter.ops.triton.utils._triton import arch_info

# types.py probes the architecture at import. Scope the stub to CPU imports.
with (
    patch.object(arch_info, "get_arch", return_value="gfx1250")
    if not torch.cuda.is_available()
    else nullcontext()
):
    from aiter.ops.triton.utils.types import e4m3_dtype
    from aiter.ops.triton.utils.unified_attention_utils import (
        explain,
        get_unified_attention_config,
    )

BF16 = torch.bfloat16
FP16 = torch.float16
FP8 = e4m3_dtype

# num_sms == num_2d_prgms, so NUM_SEGMENTS lands on SEGMENTS_PER_CU.
_SMS = 8


def _params(
    q_dtype,
    kv_dtype,
    *,
    head_size=64,
    max_seqlen_q=1,
    shuffled=False,
    max_seqlen_k=8192,
):
    return SimpleNamespace(
        head_size=head_size,
        head_size_v=head_size,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        sliding_window=0,
        shuffled_kv_cache=shuffled,
        q_dtype=q_dtype,
        kv_cache_dtype=kv_dtype,
        block_size=64,
        num_2d_prgms=_SMS,
        num_sms=_SMS,
        num_queries_per_kv=1,
        num_seqs=1,
    )


def _matched(op, params) -> str:
    for line in explain(op, params, arch="gfx1250").splitlines():
        if "matched:" in line:
            return line.split("matched:", 1)[1].strip()
    raise AssertionError("explain() did not report a matched key")


class TestGfx1250Ua3dPlainDecode(unittest.TestCase):
    def _attn(self, params):
        return get_unified_attention_config("attn_3d", params, arch="gfx1250")

    def _split(self, params):
        return get_unified_attention_config("kv_split", params, arch="gfx1250")

    def test_plain_decode_uses_the_tuned_entry(self):
        pairs = (
            (BF16, BF16, "bf16_bf16"),
            (BF16, FP8, "bf16_fp8"),
            (FP8, BF16, "fp8_bf16"),
            (FP8, FP8, "fp8_fp8"),
        )
        for q_dtype, kv_dtype, tag in pairs:
            for head_size in (32, 64):
                with self.subTest(tag=tag, head_size=head_size):
                    params = _params(q_dtype, kv_dtype, head_size=head_size)
                    key = f"D_LEQ_64.DT_{tag}.Q_LEQ_1"
                    self.assertEqual(_matched("attn_3d", params), key)
                    self.assertEqual(_matched("kv_split", params), key)
                    attn = self._attn(params)
                    # fp8 KV runs 4 stages, bf16 KV 3
                    stages = 4 if kv_dtype == FP8 else 3
                    self.assertEqual(
                        (attn["num_stages"], attn["num_warps"], attn["waves_per_eu"]),
                        (stages, 1, 2),
                    )
                    self.assertEqual(self._split(params)["NUM_SEGMENTS"], 16)

    def test_min_segments_floor_at_high_program_count(self):
        for q_dtype, kv_dtype in (
            (BF16, BF16),
            (BF16, FP8),
            (FP8, BF16),
            (FP8, FP8),
        ):
            with self.subTest(q=q_dtype, kv=kv_dtype):
                params = _params(q_dtype, kv_dtype, max_seqlen_k=32768)
                params.num_sms = 96
                params.num_seqs = 384
                params.num_2d_prgms = 384 * 4
                # The CU budget gives one segment; the decode row floors it at four.
                self.assertEqual(self._split(params)["NUM_SEGMENTS"], 4)

    def test_tp2_decode_segment_counts(self):
        for max_k, num_seqs, segments in (
            (32768, 168, 4),
            (131072, 44, 16),
            (131072, 48, 8),
            (1048576, 8, 64),
        ):
            with self.subTest(max_k=max_k, num_seqs=num_seqs):
                params = _params(FP8, FP8, max_seqlen_k=max_k)
                params.num_sms = 96
                params.num_seqs = num_seqs
                params.num_2d_prgms = num_seqs * 4
                self.assertEqual(self._split(params)["NUM_SEGMENTS"], segments)

    def test_short_context_limits_the_segment_floor(self):
        for max_k, segments in ((1, 1), (64, 1), (65, 2), (128, 2)):
            with self.subTest(max_k=max_k):
                params = _params(BF16, FP8, max_seqlen_k=max_k)
                params.num_sms = 96
                params.num_2d_prgms = 168 * 4
                self.assertEqual(self._split(params)["NUM_SEGMENTS"], segments)

    def _assert_fp8_kv_decode_key(self, key):
        """key is set on the head-dim <= 64 fp8-KV all-decode rows (bf16 and fp8 Q) and
        absent from every other row a 3D launch can take, which keeps the default."""
        for q_dtype in (BF16, FP8):
            for head_size in (32, 64):
                with self.subTest(key=key, q=q_dtype, head_size=head_size):
                    attn = self._attn(_params(q_dtype, FP8, head_size=head_size))
                    self.assertIs(attn.get(key), True)
        default = {
            "bf16 KV": _params(BF16, BF16),
            "fp8 Q, bf16 KV": _params(FP8, BF16),
            "query longer than one": _params(BF16, FP8, max_seqlen_q=16),
            "head dim 128": _params(BF16, FP8, head_size=128),
            "shuffled KV": _params(BF16, FP8, shuffled=True),
        }
        for name, params in default.items():
            with self.subTest(key=key, case=name):
                self.assertNotIn(key, self._attn(params))

    def test_kv_head_first_only_on_fp8_kv_decode_rows(self):
        self._assert_fp8_kv_decode_key("KV_HEAD_FIRST")

    def test_hoist_kv_addr_only_on_fp8_kv_decode_rows(self):
        self._assert_fp8_kv_decode_key("HOIST_KV_ADDR")

    def test_split_unmasked_loop_absent_from_triton_3d(self):
        # The 3D split loop fails parity; address hoisting does not need it.
        for q_dtype, kv_dtype in (
            (BF16, BF16),
            (BF16, FP8),
            (FP8, BF16),
            (FP8, FP8),
        ):
            for head_size, max_q, shuffled in (
                (32, 1, False),
                (64, 1, False),
                (64, 16, False),
                (128, 1, False),
                (64, 1, True),
            ):
                with self.subTest(
                    q=q_dtype,
                    kv=kv_dtype,
                    head=head_size,
                    query=max_q,
                    shuffled=shuffled,
                ):
                    params = _params(
                        q_dtype,
                        kv_dtype,
                        head_size=head_size,
                        max_seqlen_q=max_q,
                        shuffled=shuffled,
                    )
                    self.assertNotIn("SPLIT_UNMASKED_LOOP", self._attn(params))

    def test_fp16_decode_shares_the_bf16_entry(self):
        params = _params(FP16, FP16)
        key = "D_LEQ_64.DT_bf16_bf16.Q_LEQ_1"
        self.assertEqual(_matched("attn_3d", params), key)
        self.assertEqual(self._attn(params)["num_stages"], 3)
        self.assertEqual(self._split(params)["NUM_SEGMENTS"], 16)

    def test_query_longer_than_one_keeps_the_generic_entry(self):
        # 16 is the longest query gfx1250 still sends to the 3D kernel.
        params = _params(BF16, BF16, max_seqlen_q=16)
        self.assertEqual(_matched("attn_3d", params), "any")
        self.assertEqual(_matched("kv_split", params), "any")
        attn = self._attn(params)
        self.assertEqual((attn["num_stages"], attn["waves_per_eu"]), (2, 1))
        self.assertEqual(self._split(params)["NUM_SEGMENTS"], 4)

    def test_head_dim_above_64_keeps_the_generic_entry(self):
        params = _params(BF16, BF16, head_size=128)
        self.assertNotIn("Q_LEQ_1", _matched("attn_3d", params))
        self.assertNotIn("Q_LEQ_1", _matched("kv_split", params))

    def test_shuffled_decode_keeps_its_own_entry(self):
        bf16 = _params(BF16, BF16, shuffled=True)
        self.assertEqual(_matched("attn_3d", bf16), "D_LEQ_64.SHUF")
        self.assertEqual(_matched("kv_split", bf16), "D_LEQ_64.SHUF")
        self.assertEqual(self._attn(bf16)["num_stages"], 2)
        self.assertEqual(self._split(bf16)["NUM_SEGMENTS"], 8)

        fp8 = _params(BF16, FP8, shuffled=True)
        self.assertEqual(_matched("attn_3d", fp8), "D_LEQ_64.SHUF.DT_any_fp8")
        self.assertEqual(_matched("kv_split", fp8), "D_LEQ_64.SHUF.DT_any_fp8")
        self.assertEqual(self._split(fp8)["NUM_SEGMENTS"], 8)


class TestGfx1250DecodeTwoHeadsTable(unittest.TestCase):
    """attn_decode_2h has one launch row for every context length: num_warps 1,
    num_stages 3, waves_per_eu 2."""

    def test_one_row_for_every_context(self):
        for q_dtype, tag in ((BF16, "bf16_fp8"), (FP8, "fp8_fp8")):
            for max_k in (8192, 524287, 524288, 524289, 1052672):
                with self.subTest(q=tag, max_seqlen_k=max_k):
                    params = _params(q_dtype, FP8, max_seqlen_k=max_k)
                    self.assertEqual(_matched("attn_decode_2h", params), "any")
                    config = get_unified_attention_config(
                        "attn_decode_2h", params, arch="gfx1250"
                    )
                    self.assertEqual(
                        (
                            config["num_warps"],
                            config["num_stages"],
                            config["waves_per_eu"],
                        ),
                        (1, 3, 2),
                    )


if __name__ == "__main__":
    unittest.main()
