# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests for the MHA forward tuned-row lookup and dispatch."""

import contextlib
import csv
import os
import random
import sys
import tempfile
import types
import unittest
from unittest import mock

import triton  # noqa: F401  # isort: skip  # Must precede torch on this ROCm environment.
import torch

from aiter.ops import mha
from aiter.ops import mha_fwd_policy as policy
from aiter.ops.mha_fwd_policy import (
    MHA_FWD_CONFIG_ENV,
    MHA_FWD_RUNTIME_CSV_FIELDS,
    MHA_FWD_TUNED_CSV,
    MhaFwdProblem,
)
from aiter.utility import dispatch_verification


def _triton_mha_imports():
    try:
        import aiter.ops.triton.attention.mha  # noqa: F401
    except (ImportError, RuntimeError):
        return False
    return True


needs_triton_mha = unittest.skipUnless(
    _triton_mha_imports(), "Triton's MHA module probes the GPU when imported"
)

HARDWARE = {"gfx": "gfx942", "gpu_model": "mi325x", "cu_num": 304}
HARDWARE_CELLS = ("gfx942", "mi325x", "304")


def _problem_row(**overrides):
    return {
        **HARDWARE,
        "mode": "varlen",
        "batch": 1,
        "total_q": 4096,
        "total_k": 42700,
        "max_seqlen_q": 4096,
        "max_seqlen_k": 42700,
        "min_seqlen_q": 0,
        "nhead_q": 12,
        "nhead_k": 12,
        "hdim_q": 192,
        "hdim_v": 128,
        "dtype": "bfloat16",
        "causal": 0,
        "window_left": -1,
        "window_right": -1,
        "sink_size": 0,
        "dropout_p": 0.0,
        "logits_soft_cap": 0.0,
        "how_v3_bf16_cvt": 1,
        "return_lse": 0,
        "return_attn_probs": 0,
        "has_bias": 0,
        "has_alibi": 0,
        "has_sink": 0,
        "has_block_table": 0,
        "has_q_descale": 0,
        "has_physical_padding": 0,
        "is_grad": 0,
        **overrides,
    }


def _tuned_row(backend="ck", config_digest="", **key):
    return {
        **_problem_row(**key),
        "backend": backend,
        "us": "",
        "config_digest": config_digest,
    }


TRITON_TILE = {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 4}
TRITON_DIGEST = policy.config_digest(TRITON_TILE)


def _key_args(max_seqlen_k=42700, **overrides):
    return {
        "mode": "varlen",
        "q": torch.empty((4096, 12, 192), dtype=torch.bfloat16),
        "k": torch.empty((max_seqlen_k, 12, 192), dtype=torch.bfloat16),
        "v": torch.empty((max_seqlen_k, 12, 128), dtype=torch.bfloat16),
        "cu_seqlens_q": torch.tensor([0, 4096], dtype=torch.int32),
        "max_seqlen_q": 4096,
        "max_seqlen_k": max_seqlen_k,
        "min_seqlen_q": 0,
        "causal": False,
        "window_size": (-1, -1, 0),
        "dropout_p": 0.0,
        "logits_soft_cap": 0.0,
        "how_v3_bf16_cvt": 1,
        "return_lse": False,
        "return_attn_probs": False,
        "bias": None,
        "alibi_slopes": None,
        "sink_ptr": None,
        "block_table": None,
        "q_descale": None,
        "cu_seqlens_q_padded": None,
        "cu_seqlens_k_padded": None,
        **overrides,
    }


def _string_key(hardware, **call):
    """The key as the lookup built it before native keys: one CSV cell each."""
    q, k, v = call["q"], call["k"], call["v"]
    window = call["window_size"]
    values = {
        **dict(zip(policy.TUNING_HARDWARE_FIELDS, hardware)),
        "mode": call["mode"],
        "batch": call["cu_seqlens_q"].numel() - 1,
        "total_q": q.shape[0],
        "total_k": k.shape[0],
        "max_seqlen_q": int(call["max_seqlen_q"]),
        "max_seqlen_k": int(call["max_seqlen_k"]),
        "min_seqlen_q": int(call["min_seqlen_q"]),
        "nhead_q": q.shape[-2],
        "nhead_k": k.shape[-2],
        "hdim_q": q.shape[-1],
        "hdim_v": v.shape[-1],
        "dtype": str(q.dtype).removeprefix("torch."),
        "causal": bool(call["causal"]),
        "window_left": int(window[0]),
        "window_right": int(window[1]),
        "sink_size": int(window[2]) if len(window) > 2 else 0,
        "dropout_p": float(call["dropout_p"]),
        "logits_soft_cap": float(call["logits_soft_cap"]),
        "how_v3_bf16_cvt": int(call["how_v3_bf16_cvt"]),
        "return_lse": bool(call["return_lse"]),
        "return_attn_probs": bool(call["return_attn_probs"]),
        "has_bias": call["bias"] is not None,
        "has_alibi": call["alibi_slopes"] is not None,
        "has_sink": call["sink_ptr"] is not None,
        "has_block_table": call["block_table"] is not None,
        "has_q_descale": call["q_descale"] is not None,
        "has_physical_padding": (
            call["cu_seqlens_q_padded"] is not None
            or call["cu_seqlens_k_padded"] is not None
        ),
        "is_grad": torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v)),
    }
    return tuple(
        policy.csv_scalar(values[field]) for field in policy.MHA_FWD_TUNING_KEY_FIELDS
    )


def _shaped(shape, dtype):
    """A tensor with this shape and dtype and one element of storage."""
    return torch.empty(1, dtype=dtype).expand(*shape)


def _random_call(rng):
    total_q = rng.choice([512, 4096, 8192])
    total_k = rng.choice([total_q, 2 * total_q, 42700])
    dtype = rng.choice([torch.bfloat16, torch.float16])
    hdim_q = rng.choice([192, 128])
    call = _key_args(
        q=_shaped((total_q, 12, hdim_q), dtype),
        k=_shaped((total_k, 12, hdim_q), dtype),
        v=_shaped((total_k, 12, 128), dtype),
        max_seqlen_q=total_q,
        max_seqlen_k=total_k,
        causal=rng.choice([False, True, 0, 1]),
        dropout_p=rng.choice([0, 0.0, 0.5]),
        logits_soft_cap=rng.choice([0, 0.0, 30.0]),
        return_lse=rng.choice([False, True, 0]),
        window_size=rng.choice(
            [(-1, -1, 0), [-1, -1, 0], (128, 0, 0), (-1, -1), (64, 64, 4)]
        ),
        how_v3_bf16_cvt=rng.choice([0, 1, 2, None]),
        bias=rng.choice([None, None, torch.empty(1)]),
        sink_ptr=rng.choice([None, None, torch.empty(12)]),
        alibi_slopes=rng.choice([None, None, torch.empty(12)]),
    )
    if rng.random() < 0.15:
        call["q"].requires_grad_(True)
    return call


def _dummy_varlen_tensors():
    q = torch.empty((8, 12, 192), dtype=torch.bfloat16)
    k = torch.empty((16, 12, 192), dtype=torch.bfloat16)
    v = torch.empty((16, 12, 128), dtype=torch.bfloat16)
    cu_q = torch.tensor([0, 8], dtype=torch.int32)
    cu_k = torch.tensor([0, 16], dtype=torch.int32)
    return q, k, v, cu_q, cu_k


def _on_hardware(built_archs=("gfx942",)):
    """Run on HARDWARE (a gfx942) with ``built_archs`` as GPU_ARCHS."""
    return mock.patch.multiple(
        policy,
        get_tuning_hardware=mock.Mock(return_value=HARDWARE),
        get_gfx_list=mock.Mock(return_value=list(built_archs)),
    )


@contextlib.contextmanager
def _recorded_selections():
    """Yield a list that receives the backends dispatch recorded."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "trace.jsonl")
        selections = []
        with (
            mock.patch.dict(
                os.environ, {dispatch_verification.DISPATCH_TRACE_ENV: path}
            ),
            mock.patch.object(dispatch_verification, "_recorded", set()),
        ):
            yield selections
        selections.extend(dispatch_verification.read_selections(path, "mha_fwd"))


class _Table(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        policy.clear_mha_fwd_tuning_cache()
        self.addCleanup(policy.clear_mha_fwd_tuning_cache)

    def use(self, rows):
        """Point dispatch at a table holding ``rows``."""
        path = os.path.join(self.directory, MHA_FWD_TUNED_CSV)
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(MHA_FWD_RUNTIME_CSV_FIELDS))
            writer.writeheader()
            writer.writerows(rows)
        patch = mock.patch.object(policy, "_mha_fwd_table_path", return_value=path)
        patch.start()
        self.addCleanup(patch.stop)
        return path


class TestMhaFwdKey(unittest.TestCase):
    def test_a_call_and_its_row_share_one_key(self):
        spellings = {
            "plain": (_key_args(), _problem_row()),
            "int and list call": (
                _key_args(
                    dropout_p=0,
                    logits_soft_cap=0,
                    causal=0,
                    return_lse=0,
                    window_size=[-1, -1, 0],
                ),
                _problem_row(),
            ),
            "bf16 row": (_key_args(), _problem_row(dtype="bf16")),
        }
        for name, (call, row) in spellings.items():
            with self.subTest(name):
                self.assertEqual(
                    policy._mha_fwd_tuning_key(HARDWARE_CELLS, **call),
                    MhaFwdProblem.from_mapping(row).native_key(),
                )

    def test_a_digest_never_reads_as_a_number(self):
        digest = policy.config_digest({"BLOCK_M": 1})
        self.assertTrue(digest.startswith("sha256:"))
        self.assertEqual(len(digest), len("sha256:") + 12)


class TestMhaFwdTable(_Table):
    def test_a_bad_row_is_skipped_and_the_rest_still_load(self):
        rows = [
            _tuned_row("cutlass", total_q=2048, max_seqlen_q=2048),
            _tuned_row("ck", nhead_k=5),
            _tuned_row("ck", dtype="bfloat17"),
            _tuned_row("ck", mode="batch"),
            _tuned_row("ck", has_physical_padding=1),
            _tuned_row("ck", has_block_table=1),
            _tuned_row("ck", gpu_model="unknown"),
            _tuned_row("asm_v3"),
        ]
        with self.assertLogs("aiter", level="WARNING") as logs:
            table = policy._load_mha_fwd_tuning_table(self.use(rows))
        self.assertEqual(list(table.values()), ["asm_v3"])
        self.assertEqual(len(logs.records), 7)

    def test_a_mha_v4_row_loads(self):
        table = policy._load_mha_fwd_tuning_table(self.use([_tuned_row("mha_v4")]))
        self.assertEqual(list(table.values()), ["mha_v4"])

    def test_a_duplicate_key_keeps_the_first_row(self):
        rows = [_tuned_row("ck"), _tuned_row("asm_v3")]
        with self.assertLogs("aiter", level="WARNING"):
            table = policy._load_mha_fwd_tuning_table(self.use(rows))
        self.assertEqual(list(table.values()), ["ck"])

    def test_a_missing_file_named_by_the_env_var_warns(self):
        path = os.path.join(self.directory, "typo.csv")
        with (
            mock.patch.dict(os.environ, {MHA_FWD_CONFIG_ENV: path}),
            self.assertLogs("aiter", level="WARNING") as logs,
        ):
            self.assertEqual(policy._load_mha_fwd_tuning_table(path), {})
        self.assertIn("does not exist", logs.output[0])


class TestTritonRows(_Table):
    def load(self, rows, gfx="gfx942", tile=TRITON_TILE, host=()):
        with (
            mock.patch.object(policy, "triton_resolving_arch", return_value=gfx),
            mock.patch.object(policy, "_host_gfx_archs", return_value=frozenset(host)),
            mock.patch.object(policy, "triton_config", return_value=tile) as resolve,
        ):
            table = policy._load_mha_fwd_tuning_table(self.use(rows))
        return table, resolve

    def assert_skipped(self, row, reason, tile=TRITON_TILE):
        policy.clear_mha_fwd_tuning_cache()
        with self.assertLogs("aiter", level="WARNING") as logs:
            table, _ = self.load([row], tile=tile)
        self.assertEqual(table, {})
        self.assertIn(reason, logs.output[0])

    def test_a_row_tuned_with_the_tile_triton_resolves_loads(self):
        table, resolve = self.load([_tuned_row("triton", config_digest=TRITON_DIGEST)])
        self.assertEqual(list(table.values()), ["triton"])
        self.assertEqual(resolve.call_args.args[1], "triton")

    def test_a_stale_or_missing_digest_is_skipped(self):
        with self.subTest("triton resolves another tile"):
            self.assert_skipped(
                _tuned_row("triton", config_digest=TRITON_DIGEST),
                "retune it with op_tests/tuners/tune_mha_fwd.py",
                tile={**TRITON_TILE, "num_warps": 8},
            )
        with self.subTest("no digest"):
            self.assert_skipped(_tuned_row("triton"), "needs config_digest")

    def test_a_row_whose_digest_check_fails_to_run_is_skipped(self):
        # A renamed private resolver, or a row Triton cannot resolve, must
        # cost that row only, not every MHA call.
        rows = [
            _tuned_row("triton", config_digest=TRITON_DIGEST),
            _tuned_row("asm_v3", total_q=2048, max_seqlen_q=2048),
        ]
        for error in (ImportError("no _get_config"), AttributeError("bfloat17")):
            with self.subTest(error=type(error).__name__):
                policy.clear_mha_fwd_tuning_cache()
                with (
                    mock.patch.object(
                        policy, "triton_resolving_arch", return_value="gfx942"
                    ),
                    mock.patch.object(
                        policy, "_host_gfx_archs", return_value=frozenset()
                    ),
                    mock.patch.object(policy, "triton_config", side_effect=error),
                    self.assertLogs("aiter", level="WARNING"),
                ):
                    table = policy._load_mha_fwd_tuning_table(self.use(rows))
                self.assertEqual(list(table.values()), ["asm_v3"])

    @needs_triton_mha
    def test_a_row_triton_cannot_serve_is_skipped(self):
        cases = (
            ("triton", {"logits_soft_cap": 30.0}, "soft-cap"),
            ("triton", {"has_q_descale": 1}, "FP8"),
            ("triton", {"return_lse": 1}, "layout"),
            ("triton", {"is_grad": 1}, "backward"),
            ("triton", {"has_bias": 1}, "bias"),
            ("triton", {"min_seqlen_q": 16}, "min_seqlen_q"),
            ("triton", {"window_left": 0}, "left window"),
            ("triton", {"has_alibi": 1}, "ALiBi"),
            ("triton", {"has_sink": 1}, "sink logits"),
            ("triton", {"causal": 1, "window_left": 127, "window_right": 0}, "right"),
            ("gluon", {"dropout_p": 0.1}, "dropout"),
        )
        with mock.patch(
            "aiter.ops.triton.attention.mha.is_gluon_available", return_value=True
        ):
            for backend, key, reason in cases:
                with self.subTest(backend=backend, **key):
                    self.assert_skipped(
                        _tuned_row(backend, config_digest=TRITON_DIGEST, **key), reason
                    )

    def test_rows_for_another_arch_are_not_resolved(self):
        table, resolve = self.load(
            [_tuned_row("triton", config_digest="stale")], gfx="gfx950"
        )
        self.assertEqual(len(table), 1)
        resolve.assert_not_called()

    def test_a_row_for_another_arch_on_this_host_is_not_honored_unchecked(self):
        """Triton resolves one tile per process, so it cannot vouch for the
        digest of a row tuned for the other arch a device here runs on."""
        for digest in ("stale", policy.config_digest(TRITON_TILE)):
            with self.subTest(digest=digest):
                policy.clear_mha_fwd_tuning_cache()
                row = _tuned_row("triton", config_digest=digest, gfx="gfx950")
                with self.assertLogs("aiter", level="WARNING") as logs:
                    table, resolve = self.load(
                        [row], gfx="gfx942", host=("gfx942", "gfx950")
                    )
                self.assertEqual(table, {})
                resolve.assert_not_called()
                self.assertIn("gfx950 digest cannot be checked", logs.output[0])

    def test_a_row_for_the_arch_triton_resolves_is_checked_on_a_mixed_host(self):
        table, resolve = self.load(
            [_tuned_row("triton", config_digest=TRITON_DIGEST)],
            gfx="gfx942",
            host=("gfx942", "gfx950"),
        )
        self.assertEqual(list(table.values()), ["triton"])
        resolve.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available(), "Triton resolves per GPU arch")
    def test_the_digest_is_of_the_tile_triton_itself_resolves(self):
        from aiter.ops.triton.attention import mha as triton_mha

        batch, seqlen, nhead = 2, 64, 12
        problem = MhaFwdProblem.from_mapping(
            _problem_row(
                batch=batch,
                total_q=batch * seqlen,
                total_k=batch * seqlen,
                max_seqlen_q=seqlen,
                max_seqlen_k=seqlen,
                nhead_q=nhead,
                nhead_k=nhead,
            )
        )
        q = torch.randn(
            (batch * seqlen, nhead, 192), dtype=torch.bfloat16, device="cuda"
        )
        v = torch.randn(
            (batch * seqlen, nhead, 128), dtype=torch.bfloat16, device="cuda"
        )
        cu = torch.arange(
            0, (batch + 1) * seqlen, seqlen, dtype=torch.int32, device="cuda"
        )
        resolve = triton_mha._get_config
        resolved = []

        def record(*args, **kwargs):
            resolved.append(dict(resolve(*args, **kwargs)))
            return resolve(*args, **kwargs)

        with mock.patch.object(triton_mha, "_get_config", side_effect=record):
            triton_mha.flash_attn_varlen_func(
                q, torch.randn_like(q), v, cu, cu, seqlen, seqlen
            )
        self.assertEqual(resolved, [policy.triton_config(problem, "triton")])

    @needs_triton_mha
    def test_the_gluon_digest_derives_fp8_from_the_dtype_like_the_entry(self):
        from aiter.ops.triton._gluon_kernels.gfx950.attention import mha as gluon
        from aiter.ops.triton.utils import types

        problem = MhaFwdProblem.from_mapping(_problem_row(dtype="float8_e4m3fn"))
        with (
            mock.patch.object(types.arch_info, "is_fp8_avail", return_value=True),
            mock.patch.object(gluon, "_get_config", return_value={"t": 1}) as get,
        ):
            self.assertEqual(policy.triton_config(problem, "gluon"), {"t": 1})
        get.assert_called_once_with(is_fp8=True, has_pe=True)


TWO_DEVICES = {
    0: ("gfx942:sramecc+:xnack-", "AMD Instinct MI325X", 304),
    1: ("gfx950", "AMD Instinct MI355X", 256),
}


class TestMhaFwdHardware(unittest.TestCase):
    """A host can hold GPUs of different archs: each device keys on its own."""

    def setUp(self):
        policy.get_tuning_hardware.cache_clear()
        self.addCleanup(policy.get_tuning_hardware.cache_clear)
        # The node-wide arch cache holds the first device's arch.
        patch = mock.patch(
            "aiter.jit.utils.chip_info._detect_native", return_value=["gfx942"]
        )
        patch.start()
        self.addCleanup(patch.stop)

    def _properties(self, device_id):
        arch, _, cu_num = TWO_DEVICES[device_id]
        return mock.Mock(gcnArchName=arch, multi_processor_count=cu_num)

    def _two_devices(self):
        """Two devices of different gfx."""
        return mock.patch.multiple(
            "torch.cuda",
            get_device_properties=mock.Mock(side_effect=self._properties),
            get_device_name=mock.Mock(side_effect=lambda i: TWO_DEVICES[i][1]),
        )

    def test_the_second_device_keys_on_its_own_gfx(self):
        with self._two_devices():
            self.assertEqual(
                policy.get_tuning_hardware(0),
                {"gfx": "gfx942", "gpu_model": "mi325x", "cu_num": 304},
            )
            self.assertEqual(
                policy.get_tuning_hardware(1),
                {"gfx": "gfx950", "gpu_model": "mi355x", "cu_num": 256},
            )

    def test_the_lookup_cells_follow_the_device(self):
        with (
            self._two_devices(),
            mock.patch.object(
                policy, "get_gfx_list", return_value=["gfx942", "gfx950"]
            ),
        ):
            self.assertEqual(
                policy._mha_fwd_local_hardware(0), ("gfx942", "mi325x", "304")
            )
            self.assertEqual(
                policy._mha_fwd_local_hardware(1), ("gfx950", "mi355x", "256")
            )


class TestTritonRowsOnTwoDevices(_Table):
    """Device 0 is a gfx942 and Triton resolves for it; device 1 is a gfx950."""

    def setUp(self):
        super().setUp()
        for patch in (
            mock.patch("torch.cuda.device_count", return_value=len(TWO_DEVICES)),
            mock.patch(
                "torch.cuda.get_device_properties",
                side_effect=lambda i: mock.Mock(gcnArchName=TWO_DEVICES[i][0]),
            ),
            mock.patch.object(policy, "triton_resolving_arch", return_value="gfx942"),
            mock.patch.object(policy, "triton_config", return_value=TRITON_TILE),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_the_host_archs_are_those_of_every_device(self):
        self.assertEqual(policy._host_gfx_archs(), {"gfx942", "gfx950"})

    def test_a_gfx950_triton_row_with_a_stale_digest_is_not_honored(self):
        rows = [
            _tuned_row("triton", config_digest="stale", gfx="gfx950"),
            _tuned_row("triton", config_digest=TRITON_DIGEST, gfx="gfx942"),
        ]
        with self.assertLogs("aiter", level="WARNING") as logs:
            table = policy._load_mha_fwd_tuning_table(self.use(rows))
        self.assertEqual({key[0] for key in table}, {"gfx942"})
        self.assertIn("gfx950 digest cannot be checked", logs.output[0])


class TestMhaFwdLookup(_Table):
    def test_an_empty_table_returns_before_reading_the_hardware_or_the_key(self):
        self.use([])
        with (
            mock.patch.object(policy, "get_tuning_hardware") as hardware,
            mock.patch.object(policy, "_mha_fwd_tuning_key") as key,
        ):
            self.assertIsNone(policy.get_mha_fwd_tuned_backend(**_key_args()))
        hardware.assert_not_called()
        key.assert_not_called()

    def test_compiled_callers_auto_select_without_a_graph_break(self):
        """Traced, the key read sizes dynamo makes symbolic: fullgraph failed
        on the second token count once a row matched the GPU and head dims."""
        self.use([_tuned_row("ck")])

        def call(q, k, v):
            backend = policy.get_mha_fwd_tuned_backend(**_key_args(q=q, k=k, v=v))
            return q.sum() if backend is None else q.mean()

        with _on_hardware():
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "ck")
            for dynamic in (None, True):
                with self.subTest(dynamic=dynamic):
                    torch._dynamo.reset()
                    compiled = torch.compile(
                        call, fullgraph=True, dynamic=dynamic, backend="eager"
                    )
                    for total_q in (4096, 2048):
                        q = torch.ones((total_q, 12, 192), dtype=torch.bfloat16)
                        args = _key_args(q=q)
                        torch.testing.assert_close(
                            compiled(q, args["k"], args["v"]), q.sum()
                        )

    def test_a_hit_returns_the_pinned_backend(self):
        self.use([_tuned_row("opus")])
        with _on_hardware():
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "opus")

    def test_a_multi_arch_build_serves_rows_on_every_arch_it_targets(self):
        """get_gfx() names only the last GPU_ARCHS entry, so comparing with it
        dropped every row on a gfx942 under GPU_ARCHS=gfx942;gfx950."""
        self.use([_tuned_row("ck")])
        cases = {
            "gfx942;gfx950": (("gfx942", "gfx950"), "ck"),
            "gfx950 only": (("gfx950",), None),
        }
        for name, (built_archs, backend) in cases.items():
            with self.subTest(name):
                policy.clear_mha_fwd_tuning_cache()
                with _on_hardware(built_archs):
                    self.assertEqual(
                        policy.get_mha_fwd_tuned_backend(**_key_args()), backend
                    )

    def test_a_call_without_how_v3_bf16_cvt_auto_selects(self):
        """int(None) in the key raised before dispatch once a row matched."""
        self.use([_tuned_row("ck")])
        with _on_hardware():
            self.assertIsNone(
                policy.get_mha_fwd_tuned_backend(**_key_args(how_v3_bf16_cvt=None))
            )

    def test_rows_for_other_hardware_or_head_dims_skip_the_key(self):
        for row in (
            _tuned_row("ck", hdim_q=128, hdim_v=128),
            _tuned_row("ck", cu_num=80),
            _tuned_row("ck", gfx="gfx950", cu_num=256),
        ):
            with self.subTest(row=row):
                policy.clear_mha_fwd_tuning_cache()
                self.use([row])
                with (
                    _on_hardware(),
                    mock.patch.object(policy, "_mha_fwd_tuning_key") as key,
                ):
                    self.assertIsNone(policy.get_mha_fwd_tuned_backend(**_key_args()))
                key.assert_not_called()

    def test_a_model_without_rows_uses_another_models_with_its_gfx_and_cu_num(self):
        self.use(
            [
                _tuned_row("opus", gpu_model="mi308x"),
                _tuned_row("ck", gpu_model="mi300x"),
            ]
        )
        with _on_hardware(), self.assertLogs("aiter", level="INFO") as logs:
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "ck")
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "ck")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("tuned on mi300x", logs.output[0])

    def test_rows_without_a_model_serve_a_model_without_rows_of_its_own(self):
        cases = {
            "before another model's": ([("opus", "mi300x"), ("ck", "")], "ck"),
            "after its own": ([("ck", ""), ("opus", "mi325x")], "opus"),
        }
        for name, (rows, backend) in cases.items():
            with self.subTest(name):
                policy.clear_mha_fwd_tuning_cache()
                self.use([_tuned_row(b, gpu_model=model) for b, model in rows])
                with _on_hardware():
                    self.assertEqual(
                        policy.get_mha_fwd_tuned_backend(**_key_args()), backend
                    )

    def test_a_table_without_the_model_column_serves_every_model(self):
        path = self.use([])
        row = _tuned_row("opus")
        del row["gpu_model"]
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        with _on_hardware():
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "opus")

    def test_a_model_with_rows_of_its_own_uses_only_those(self):
        self.use(
            [
                _tuned_row("opus", gpu_model="mi300x"),
                _tuned_row("ck"),
                _tuned_row("opus", gpu_model="mi300x", total_q=2048, max_seqlen_q=2048),
            ]
        )
        q = torch.empty((2048, 12, 192), dtype=torch.bfloat16)
        with _on_hardware():
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "ck")
            self.assertIsNone(
                policy.get_mha_fwd_tuned_backend(**_key_args(q=q, max_seqlen_q=2048))
            )

    def test_the_native_key_finds_what_the_string_key_found(self):
        rng = random.Random(5762)
        calls = [_random_call(rng) for _ in range(300)]
        # Triton and Gluon rows also need a config_digest; TestTritonRows covers them.
        backends = sorted(policy.MHA_FWD_BACKENDS - policy.MHA_FWD_TRITON_BACKENDS)
        reference = {}
        for call in calls[::2]:
            if call["how_v3_bf16_cvt"] is None:
                continue
            key = _string_key(HARDWARE_CELLS, **call)
            reference.setdefault(key, rng.choice(backends))
        rows = [
            {**dict(zip(policy.MHA_FWD_TUNING_KEY_FIELDS, key)), "backend": b, "us": ""}
            for key, b in reference.items()
        ]
        self.use(rows)
        hits = misses = 0
        for grad_enabled in (True, False):
            with torch.set_grad_enabled(grad_enabled), _on_hardware():
                for call in calls:
                    want = None
                    if call["how_v3_bf16_cvt"] is not None:
                        want = reference.get(_string_key(HARDWARE_CELLS, **call))
                    got = policy.get_mha_fwd_tuned_backend(**call)
                    self.assertEqual(got, want)
                    hits += got is not None
                    misses += got is None
        self.assertGreater(hits, 50)
        self.assertGreater(misses, 50)

    def test_the_cache_clear_resets_the_table(self):
        path = self.use([_tuned_row("ck")])
        with _on_hardware():
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "ck")
            old_table = policy._load_mha_fwd_tuning_table(path)
            self.assertIn(
                MhaFwdProblem.from_mapping(_problem_row()).native_key(), old_table
            )
            self.use([_tuned_row("opus")])
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "ck")
            policy.clear_mha_fwd_tuning_cache()
            self.assertEqual(policy._load_mha_fwd_tuning_table.cache_info().currsize, 0)
            self.assertEqual(policy.get_mha_fwd_tuned_backend(**_key_args()), "opus")
            self.assertIsNot(policy._load_mha_fwd_tuning_table(path), old_table)

    def test_padded_or_paged_calls_skip_the_key(self):
        self.use([_tuned_row("opus")])
        for arg in ("block_table", "cu_seqlens_q_padded", "cu_seqlens_k_padded"):
            with (
                self.subTest(arg),
                _on_hardware(),
                mock.patch.object(policy, "_mha_fwd_tuning_key") as key,
            ):
                call = _key_args(**{arg: torch.zeros(2, dtype=torch.int32)})
                self.assertIsNone(policy.get_mha_fwd_tuned_backend(**call))
            key.assert_not_called()


class TestMhaVarlenForward(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(mha, "_IS_GFX1250_ASM_DEVICE", False)
        patch.start()
        self.addCleanup(patch.stop)

    def _varlen_forward(self, entry="fmha_v3_varlen_fwd", **overrides):
        """Dispatch once on gfx942 with ``entry`` mocked; return the selections."""
        q, k, v, cu_q, cu_k = _dummy_varlen_tensors()
        with (
            mock.patch.object(mha, "_FMHA_ARCH", "gfx942"),
            mock.patch.object(
                mha, entry, return_value=tuple(torch.empty(1) for _ in range(4))
            ) as backend,
            _recorded_selections() as selections,
        ):
            mha._flash_attn_varlen_forward(
                q, k, v, cu_q, cu_k, None, None, 8, 16, 0, 0.0, 0.125, False,
                **overrides,
            )  # fmt: skip
        backend.assert_called_once()
        return selections

    def test_no_row_runs_auto_select(self):
        selections = self._varlen_forward(selected_backend=None)
        self.assertEqual(selections, [{"backend": "asm_v3"}])

    def test_a_ck_row_displaces_asm_auto_select(self):
        selections = self._varlen_forward(entry="mha_varlen_fwd", selected_backend="ck")
        self.assertEqual(selections, [{"backend": "ck"}])

    def test_a_row_the_backend_cannot_serve_runs_auto_select_not_ck(self):
        # opus only serves gfx950, so on gfx942 the row is declined and the
        # call takes what auto-select takes there (asm_v3), not CK.
        mha.warn_declined_mha_fwd_row.cache_clear()
        with self.assertLogs("aiter", level="WARNING") as logs:
            self._varlen_forward(selected_backend="opus")
        self.assertIn("max_seqlen_k=16, nhead_q=12, hdim_q=192", logs.output[0])

    def test_an_opus_row_serves_hd128_only_where_opus_is_enabled(self):
        q = torch.empty((8, 12, 128), dtype=torch.bfloat16)
        k = torch.empty((16, 12, 128), dtype=torch.bfloat16)
        v = torch.empty((16, 12, 128), dtype=torch.bfloat16)
        cu_q = torch.tensor([0, 8], dtype=torch.int32)
        cu_k = torch.tensor([0, 16], dtype=torch.int32)
        for enabled, expected in (("1", "opus"), ("0", "asm_v3")):
            mha.warn_declined_mha_fwd_row.cache_clear()
            with self.subTest(AITER_ENABLE_FMHA_OPUS=enabled):
                with (
                    mock.patch.dict(os.environ, {"AITER_ENABLE_FMHA_OPUS": enabled}),
                    mock.patch.object(mha, "_FMHA_ARCH", "gfx950"),
                    mock.patch.object(
                        mha, "fmha_fwd_bf16_opus_varlen_fwd", return_value=q
                    ),
                    mock.patch.object(
                        mha,
                        "fmha_v3_varlen_fwd",
                        return_value=tuple(torch.empty(1) for _ in range(4)),
                    ),
                    (
                        self.assertNoLogs("aiter", level="WARNING")
                        if enabled == "1"
                        else self.assertLogs("aiter", level="WARNING")
                    ),
                    _recorded_selections() as selections,
                ):
                    mha._flash_attn_varlen_forward(
                        q, k, v, cu_q, cu_k, None, None, 8, 16, 0, 0.0, 0.125, False,
                        selected_backend="opus",
                    )  # fmt: skip
                self.assertEqual(selections, [{"backend": expected}])

    def test_a_declined_row_warns_once_per_shape(self):
        mha.warn_declined_mha_fwd_row.cache_clear()
        with self.assertLogs("aiter", level="WARNING") as logs:
            for hdim_q in (192, 192, 128):
                mha.warn_declined_mha_fwd_row("opus", hdim_q=hdim_q)
        self.assertEqual(len(logs.records), 2)


class TestMhaV4Rows(unittest.TestCase):
    """gfx950 BF16 hd256 self-attention, the shapes mha_v4's THD route serves."""

    def setUp(self):
        patch = mock.patch.object(mha, "_IS_GFX1250_ASM_DEVICE", False)
        patch.start()
        self.addCleanup(patch.stop)
        mha.warn_declined_mha_fwd_row.cache_clear()

    def _forward(self, selected_backend, same_cu_seqlens=True):
        """Dispatch once; return the selections and the mocked v4, v3 and CK entries."""
        q, k, v = (torch.empty((16, 8, 256), dtype=torch.bfloat16) for _ in range(3))
        cu_q = torch.tensor([0, 6, 16], dtype=torch.int32)
        cu_k = cu_q if same_cu_seqlens else cu_q.clone()
        v4 = mock.Mock(return_value=torch.empty_like(q))
        entries = tuple(torch.empty(1) for _ in range(4))
        with (
            mock.patch.object(mha, "_FMHA_ARCH", "gfx950"),
            mock.patch.object(mha, "_mha_v4_thd_entry", return_value=(v4, "bf16", 128)),
            mock.patch.object(mha, "fmha_v3_varlen_fwd", return_value=entries) as v3,
            mock.patch.object(mha, "mha_varlen_fwd", return_value=entries) as ck,
            _recorded_selections() as selections,
        ):
            mha._flash_attn_varlen_forward(
                q, k, v, cu_q, cu_k, None, None, 10, 10, 0, 0.0, 0.0625, False,
                selected_backend=selected_backend,
            )  # fmt: skip
        return selections, v4, v3, ck

    def test_auto_select_records_mha_v4(self):
        selections, v4, _, _ = self._forward(None)
        v4.assert_called_once()
        self.assertEqual(selections, [{"backend": "mha_v4"}])

    def test_a_mha_v4_row_runs_mha_v4(self):
        selections, v4, v3, ck = self._forward("mha_v4")
        v4.assert_called_once()
        v3.assert_not_called()
        ck.assert_not_called()
        self.assertEqual(selections, [{"backend": "mha_v4"}])

    def test_a_ck_row_keeps_a_v4_shape_off_mha_v4(self):
        selections, v4, _, ck = self._forward("ck")
        v4.assert_not_called()
        ck.assert_called_once()
        self.assertEqual(selections, [{"backend": "ck"}])

    def test_a_mha_v4_row_with_its_own_cu_seqlens_k_runs_auto_select(self):
        with self.assertLogs("aiter", level="WARNING") as logs:
            selections, v4, v3, _ = self._forward("mha_v4", same_cu_seqlens=False)
        self.assertIn("'mha_v4'", logs.output[0])
        v4.assert_not_called()
        v3.assert_called_once()
        self.assertEqual(selections, [{"backend": "asm_v3"}])


class TestFlashAttnVarlenFunc(_Table):
    def _route(self, backend, flydsl="flydsl", **kwargs):
        q, k, v, cu_q, cu_k = _dummy_varlen_tensors()
        # gfx950 sends inference without FlyDSL to Triton before any row is read.
        with (
            mock.patch.object(mha, "_FMHA_ARCH", "gfx942"),
            mock.patch.object(mha, "get_mha_fwd_tuned_backend", return_value=backend),
            mock.patch.object(
                mha.FlashAttnVarlenFunc, "apply", return_value="aiter"
            ) as apply,
            mock.patch(
                "aiter.ops.flydsl.fmha_kernels.flydsl_flash_attn_varlen_fwd",
                return_value=flydsl,
            ),
        ):
            result = mha.flash_attn_varlen_func(q, k, v, cu_q, cu_k, 8, 16, **kwargs)
        return result, apply

    def test_a_pinned_backend_reaches_the_forward(self):
        result, apply = self._route("asm_v3")
        self.assertEqual(result, "aiter")
        self.assertEqual(apply.call_args.args[-1], "asm_v3")

    def test_the_public_op_finds_its_row(self):
        # Batch 2 and unequal max_seqlen_q/k: an off-by-one batch or swapped
        # lengths at the call site would miss the row.
        self.use(
            [
                _tuned_row(
                    "opus",
                    batch=2,
                    total_q=8,
                    total_k=16,
                    max_seqlen_q=4,
                    max_seqlen_k=8,
                )
            ]
        )
        q = torch.empty((8, 12, 192), dtype=torch.bfloat16)
        k = torch.empty((16, 12, 192), dtype=torch.bfloat16)
        v = torch.empty((16, 12, 128), dtype=torch.bfloat16)
        cu_q = torch.tensor([0, 4, 8], dtype=torch.int32)
        cu_k = torch.tensor([0, 8, 16], dtype=torch.int32)
        with (
            _on_hardware(),
            mock.patch.object(mha, "_FMHA_ARCH", "gfx942"),
            mock.patch.object(mha.FlashAttnVarlenFunc, "apply") as apply,
        ):
            mha.flash_attn_varlen_func(q, k, v, cu_q, cu_k, 4, 8)
        self.assertEqual(apply.call_args.args[-1], "opus")

    @needs_triton_mha
    def test_a_triton_row_calls_triton_without_a_config_and_fills_out(self):
        out = torch.full((8, 12, 128), float("nan"))
        computed = torch.ones_like(out)
        with (
            mock.patch(
                "aiter.ops.triton.attention.mha.flash_attn_varlen_func",
                return_value=computed,
            ) as triton_entry,
            _recorded_selections() as selections,
        ):
            result, apply = self._route("gluon", out=out)
        apply.assert_not_called()
        self.assertIs(result, out)
        self.assertTrue(torch.equal(out, computed))
        kwargs = triton_entry.call_args.kwargs
        self.assertEqual(kwargs["backend"], "gluon")
        self.assertNotIn("config", kwargs)
        self.assertEqual(selections, [{"backend": "gluon"}])

    def test_a_declined_flydsl_row_continues_as_auto_select(self):
        for name, flydsl, available in (
            ("declined", None, True),
            ("not installed", "flydsl", False),
        ):
            with self.subTest(name):
                mha.warn_declined_mha_fwd_row.cache_clear()
                with (
                    mock.patch.object(mha, "_FLYDSL_AVAILABLE", available),
                    self.assertLogs("aiter", level="WARNING"),
                ):
                    result, apply = self._route("flydsl", flydsl=flydsl)
                self.assertEqual(result, "aiter")
                self.assertIsNone(apply.call_args.args[-1])


class TestGfx950VarlenRows(unittest.TestCase):
    """gfx950 BF16 varlen inference, which main sends to its own FlyDSL path."""

    def setUp(self):
        for name, value in (
            ("_FMHA_ARCH", "gfx950"),
            ("_IS_GFX1250_ASM_DEVICE", False),
        ):
            patch = mock.patch.object(mha, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        mha.warn_declined_mha_fwd_row.cache_clear()

    def _public(self, backend, available=True):
        """Call the public op with ``backend`` as the row; FlyDSL, Triton and
        the autograd forward are mocked."""
        q, k, v, cu_q, cu_k = _dummy_varlen_tensors()
        triton_fwd = mock.Mock(return_value=torch.zeros((8, 12, 128), dtype=q.dtype))
        # Triton's MHA module probes the GPU when imported, so a stub stands in.
        triton_mha = types.SimpleNamespace(
            flash_attn_varlen_func=triton_fwd,
            _resolve_implementation=lambda implementation: "default",
        )
        with (
            mock.patch.object(mha, "_FLYDSL_AVAILABLE", available),
            mock.patch.object(mha, "get_mha_fwd_tuned_backend", return_value=backend),
            mock.patch.object(
                mha.FlashAttnVarlenFunc, "apply", return_value="aiter"
            ) as apply,
            mock.patch(
                "aiter.ops.flydsl.fmha_kernels.flydsl_flash_attn_varlen_fwd",
                return_value="flydsl",
            ) as flydsl,
            mock.patch.dict(
                sys.modules, {"aiter.ops.triton.attention.mha": triton_mha}
            ),
            _recorded_selections() as selections,
        ):
            result = mha.flash_attn_varlen_func(q, k, v, cu_q, cu_k, 8, 16)
        return result, selections, apply, flydsl, triton_fwd

    def _forward(self, selected_backend, **kwargs):
        """Run the autograd forward on an hd128 shape; CK and the gfx950
        FlyDSL forward are mocked."""
        q, k, v = (torch.empty((16, 8, 128), dtype=torch.bfloat16) for _ in range(3))
        cu = torch.tensor([0, 6, 16], dtype=torch.int32)
        entries = tuple(torch.empty(1) for _ in range(4))
        gfx950_fwd = mock.Mock(return_value=entries)
        gfx950_fwd._eager_body = gfx950_fwd
        with (
            mock.patch.object(mha, "mha_varlen_fwd", return_value=entries) as ck,
            mock.patch.object(mha, "_gfx950_varlen_fwd", gfx950_fwd),
            _recorded_selections() as selections,
        ):
            mha._flash_attn_varlen_forward(
                q, k, v, cu, cu, None, None, 10, 10, 0, 0.0, 0.088, False,
                selected_backend=selected_backend, **kwargs,
            )  # fmt: skip
        return selections, ck, gfx950_fwd

    def test_a_flydsl_row_runs_flydsl_without_a_warning(self):
        with self.assertNoLogs("aiter", level="WARNING"):
            result, selections, apply, flydsl, _ = self._public("flydsl")
        self.assertEqual(result, "flydsl")
        flydsl.assert_called_once()
        apply.assert_not_called()
        self.assertEqual(selections, [{"backend": "flydsl"}])

    def test_a_ck_row_runs_ck(self):
        selections, ck, gfx950_fwd = self._forward("ck")
        ck.assert_called_once()
        gfx950_fwd.assert_not_called()
        self.assertEqual(selections, [{"backend": "ck"}])

    def test_auto_select_names_the_flydsl_forward_it_runs(self):
        # ALiBi keeps OPUS and the v3 ASM kernel out, so the call reaches FlyDSL.
        selections, ck, gfx950_fwd = self._forward(
            None, alibi_slopes=torch.zeros(8, dtype=torch.float32)
        )
        gfx950_fwd.assert_called_once()
        ck.assert_not_called()
        self.assertEqual(selections, [{"backend": "flydsl"}])

    def test_without_flydsl_a_row_warns_and_the_trace_names_triton(self):
        for backend in ("flydsl", "ck", "opus"):
            mha.warn_declined_mha_fwd_row.cache_clear()
            with self.subTest(backend):
                with self.assertLogs("aiter", level="WARNING") as logs:
                    _, selections, apply, _, triton_fwd = self._public(
                        backend, available=False
                    )
                self.assertIn(repr(backend), logs.output[0])
                triton_fwd.assert_called_once()
                apply.assert_not_called()
                self.assertEqual(selections, [{"backend": "triton"}])


if __name__ == "__main__":
    unittest.main()
