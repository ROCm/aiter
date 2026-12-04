# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU checks for RMSNorm config selection and public-wrapper launch grids.

Kernel launchers are replaced with recorders. These tests do not check numerics.
Run from the repository root:
    AITER_TRITON_ONLY=1 PYTHONPATH=. python3 op_tests/triton_tests/normalization/test_rmsnorm_config.py -v
"""

import importlib
import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from aiter.ops.triton.utils._triton import arch_info

# The dtype module needs an architecture before it can import on a CPU host.
with (
    patch.object(arch_info, "get_arch", return_value="gfx1250")
    if not torch.cuda.is_available()
    else nullcontext()
):
    from aiter.ops.triton.utils import config_utils

    rms = importlib.import_module("aiter.ops.triton.normalization.rmsnorm")


class _TensorMetadata:
    def __init__(self, rows, columns, element_bytes=2):
        self.shape = (rows, columns)
        self.element_bytes = element_bytes

    def element_size(self):
        return self.element_bytes


class _LaunchRecorder:
    def __init__(self):
        self.grids = []

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            self.grids.append(grid({}) if callable(grid) else grid)

        return record


class TestRmsnormLaunchConfig(unittest.TestCase):
    def setUp(self):
        self.arch = "gfx1250"
        self.cus = 96
        for target, name, value in (
            (arch_info, "get_arch", lambda: self.arch),
            (rms, "get_arch", lambda: self.arch),
            (rms, "get_num_sms", lambda: self.cus),
            (config_utils, "get_config_cu_num", lambda: self.cus),
        ):
            stub = patch.object(target, name, side_effect=value)
            stub.start()
            self.addCleanup(stub.stop)
        rms.get_normalization_config.cache_clear()
        self.addCleanup(rms.get_normalization_config.cache_clear)

    def test_96_cu_row_boundaries_on_both_gfx1250_targets(self):
        for self.arch in ("gfx1250", "gfx1250-strict"):
            for rows, expected in (
                (1, 1),
                (95, 95),
                (96, 96),
                (97, 97),
                (383, 383),
                (384, 384),
                (385, 384),
                (7500, 384),
            ):
                with self.subTest(arch=self.arch, rows=rows):
                    self.assertEqual(
                        rms.num_programs_fwd(_TensorMetadata(rows, 2880)), expected
                    )

    def test_block_boundary_and_backward_workspace(self):
        for self.arch in ("gfx1250", "gfx1250-strict"):
            for element_bytes in (2, 4):
                for columns, expected in (
                    (2880, 384),
                    (7168, 384),
                    (8192, 384),
                    (8193, 96),
                    (65537, 96),
                ):
                    with self.subTest(
                        arch=self.arch, columns=columns, element_bytes=element_bytes
                    ):
                        x = _TensorMetadata(7500, columns, element_bytes)
                        self.assertEqual(rms.num_programs_fwd(x), expected)
                        self.assertEqual(rms.num_programs(x), 96)
                        self.assertEqual(
                            rms.dg_tmp_rows(x), 7500 if columns == 65537 else 96
                        )

    def test_actual_cu_count_scales_the_forward_grid(self):
        for self.cus, expected in ((40, 160), (96, 384), (256, 1024)):
            with self.subTest(cus=self.cus):
                self.assertEqual(
                    rms.num_programs_fwd(_TensorMetadata(7500, 2880)), expected
                )

    def test_config_files_are_used_for_both_targets(self):
        for self.arch in ("gfx1250", "gfx1250-strict"):
            with self.subTest(arch=self.arch):
                config = rms.get_normalization_config("rmsnorm", self.arch)
                self.assertEqual(config["PROGRAMS_PER_CU"], 4)
                self.assertEqual(config["OVERSUB_MAX_BLOCK_SIZE"], 8192)
                path = config_utils.resolve_config_dir("normalization", "rmsnorm")
                self.assertTrue(
                    path.endswith(f"/{self.arch}/triton/normalization/rmsnorm")
                )

    def test_other_architectures_keep_their_grids(self):
        with patch.object(
            rms,
            "get_normalization_config",
            side_effect=AssertionError("A non-target arch read the new config"),
        ):
            for self.arch, columns, expected in (
                ("gfx950", 2880, 384),
                ("gfx950", 8192, 384),
                ("gfx950", 8193, 96),
                ("gfx950", 65537, 384),
                ("gfx942", 2880, 96),
                ("gfx942", 8192, 96),
                ("gfx1100", 2880, 96),
                ("gfx1100", 8193, 96),
            ):
                with self.subTest(arch=self.arch, columns=columns):
                    self.assertEqual(
                        rms.num_programs_fwd(_TensorMetadata(7500, columns)), expected
                    )

    def test_public_plain_wrapper_preserves_gluon_and_fallback_grids(self):
        for columns, gluon_grid, fallback_grid in (
            (2880, 384, 384),
            (7168, 192, 384),
            (8193, 192, 96),
        ):
            # Keep the input row pitch 16-byte aligned, including N=8193.
            pitch = (columns + 7) // 8 * 8
            x = torch.empty((512, pitch), dtype=torch.bfloat16, device="cpu")[
                :, :columns
            ]
            weight = torch.empty(columns, dtype=torch.bfloat16, device="cpu")
            for mode in ("aligned", "weight_offset", "compiling", "strict"):
                with self.subTest(columns=columns, mode=mode):
                    self.arch = "gfx1250-strict" if mode == "strict" else "gfx1250"
                    current_weight = weight
                    if mode == "weight_offset":
                        current_weight = torch.empty(
                            columns + 1, dtype=torch.bfloat16, device="cpu"
                        )[1:]
                    gluon = _LaunchRecorder()
                    triton = _LaunchRecorder()
                    with (
                        patch.object(rms, "_gluon_rms_norm_kernel", gluon),
                        patch.object(rms, "_rms_norm_kernel", triton),
                        patch.object(
                            torch.compiler,
                            "is_compiling",
                            return_value=mode == "compiling",
                        ),
                    ):
                        out = rms.rms_norm(x, current_weight, 1e-5)
                    self.assertEqual(out.shape, x.shape)
                    self.assertEqual(out.device.type, "cpu")
                    self.assertEqual(
                        gluon.grids, [(gluon_grid,)] if mode == "aligned" else []
                    )
                    self.assertEqual(
                        triton.grids, [] if mode == "aligned" else [(fallback_grid,)]
                    )

    def test_legacy_fused_add_and_all_quant_wrappers_use_the_grid(self):
        x = torch.empty((512, 2880), dtype=torch.bfloat16, device="cpu")
        weight = torch.empty(2880, dtype=x.dtype, device="cpu")
        residual = torch.empty_like(x)
        residual_out = torch.empty_like(x)
        out = torch.empty_like(x)
        quant_out = torch.empty(x.shape, dtype=torch.int8, device="cpu")
        xscale = torch.empty(2880, dtype=torch.float32, device="cpu")
        yscale = torch.empty((512, 1), dtype=torch.float32, device="cpu")
        cases = (
            (
                "rmsnorm2d_fwd_with_add",
                "_fused_add_rmsnorm_kernel",
                (out, x, residual, residual_out, weight, 1e-5),
            ),
            (
                "rmsnorm2d_fwd_with_smoothquant",
                "_quant_rms_norm_kernel",
                (quant_out, x, xscale, yscale, weight, 1e-5),
            ),
            (
                "rmsnorm2d_fwd_with_dynamicquant",
                "_quant_rms_norm_kernel",
                (quant_out, x, yscale, weight, 1e-5),
            ),
            (
                "rmsnorm2d_fwd_with_add_smoothquant",
                "_quant_fused_add_rmsnorm_kernel",
                (quant_out, x, residual, residual_out, xscale, yscale, weight, 1e-5),
            ),
            (
                "rmsnorm2d_fwd_with_add_dynamicquant",
                "_quant_fused_add_rmsnorm_kernel",
                (quant_out, x, residual, residual_out, yscale, weight, 1e-5),
            ),
        )
        for name, kernel_name, args in cases:
            with self.subTest(wrapper=name):
                launcher = _LaunchRecorder()
                with patch.object(rms, kernel_name, launcher):
                    getattr(rms, name)(*args)
                self.assertEqual(launcher.grids, [(384,)])


if __name__ == "__main__":
    unittest.main()
