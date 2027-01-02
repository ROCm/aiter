# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import sys
import unittest
from unittest import mock

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "aiter", "jit", "utils")
    ),
)

from aiter.jit.utils.build_targets import (
    base_gfx_arch,
    get_build_targets_env,
    is_gfx1250_family,
    torch_processor_count_to_cu,
)


class TestBuildTargetArchitecture(unittest.TestCase):
    def test_gfx1250_strict_offline_build_target(self):
        with mock.patch.dict(os.environ, {"GPU_ARCHS": "gfx1250-strict"}, clear=True):
            self.assertEqual(get_build_targets_env(), [("gfx1250-strict", 256)])

    def test_rdna_offline_build_targets_cover_every_listed_cu_count(self):
        targets = {
            "gfx1100": [96],
            "gfx1101": [60],
            "gfx1102": [32],
            "gfx1103": [12],
            "gfx1150": [16, 12],
            "gfx1151": [40],
            "gfx1170": [4],
            "gfx1171": [4],
            "gfx1200": [32, 28],
            "gfx1201": [64],
        }
        for gfx, cu_nums in targets.items():
            with (
                self.subTest(gfx=gfx),
                mock.patch.dict(os.environ, {"GPU_ARCHS": gfx}, clear=True),
            ):
                expected = [(gfx, cu_num) for cu_num in cu_nums]
                self.assertEqual(get_build_targets_env(), expected)

    def test_zero_cu_override_is_treated_as_unset(self):
        with mock.patch.dict(
            os.environ, {"GPU_ARCHS": "gfx1200", "CU_NUM": "0"}, clear=True
        ):
            self.assertEqual(
                get_build_targets_env(), [("gfx1200", 32), ("gfx1200", 28)]
            )

    def test_multi_arch_and_cu_override(self):
        with mock.patch.dict(
            os.environ,
            {"GPU_ARCHS": "gfx1151;gfx1200", "CU_NUM": "28"},
            clear=True,
        ):
            self.assertEqual(
                get_build_targets_env(), [("gfx1151", 28), ("gfx1200", 28)]
            )

    def test_rdna_cu_count_follows_hip_wgp_mode(self):
        cases = (
            (None, True),
            ("true", True),
            ("1", True),
            ("0", False),
            ("false", False),
        )
        for mode, wgp_enabled in cases:
            env = {} if mode is None else {"GPU_ENABLE_WGP_MODE": mode}
            with self.subTest(mode=mode), mock.patch.dict(os.environ, env, clear=True):
                processor_count = 20 if wgp_enabled else 40
                self.assertEqual(
                    torch_processor_count_to_cu("gfx1151:sramecc+", processor_count), 40
                )

    def test_cdna_count_is_unchanged(self):
        self.assertEqual(torch_processor_count_to_cu("gfx942", 304), 304)


class TestArchTablesStayInSync(unittest.TestCase):
    """The arch tables in build_targets.py and core.py must not drift apart.

    Adding a target means editing GFX_MAP, GFX_CU_NUMS_MAP and core.py's
    allowed_archs, and nothing ties the three together -- allowed_archs
    carried a duplicate "gfx1250" entry before gfx1250-strict was added,
    which is what that drift looks like.
    """

    def setUp(self):
        from aiter.jit import core
        from aiter.jit.utils import chip_info

        self.core = core
        self.chip_info = chip_info
        self.addCleanup(chip_info.get_gfx_custom_op_core.cache_clear)

    def _resolves_everywhere(self, gfx):
        from aiter.jit.utils.build_targets import GFX_MAP

        with mock.patch.dict(os.environ, {"GPU_ARCHS": gfx}, clear=True):
            # core.py accepts it as a build target and passes it through
            # unchanged, which is what reaches hipcc as --offload-arch.
            self.assertEqual(self.core.validate_and_update_archs(), [gfx])
            # and chip_info can map it back through GFX_MAP.
            self.chip_info.get_gfx_custom_op_core.cache_clear()
            self.assertEqual(GFX_MAP[self.chip_info.get_gfx_custom_op_core()], gfx)

    def test_every_offline_target_resolves_through_all_three_tables(self):
        from aiter.jit.utils.build_targets import GFX_CU_NUMS_MAP

        for gfx in GFX_CU_NUMS_MAP:
            with self.subTest(gfx=gfx):
                self._resolves_everywhere(gfx)


class TestClusterLaunchBuildArchs(unittest.TestCase):
    """build_module's -DAITER_ENABLE_CLUSTER_LAUNCH arch test (aiter.jit.core)."""

    def setUp(self):
        from aiter.jit import core

        self.core = core
        self.detect = lambda: "gfx942"

    def test_blank_gpu_archs_falls_back_to_detection(self):
        # A Dockerfile's `ENV GPU_ARCHS=` leaves the variable set but empty.
        # That must behave like "native", not raise out of every JIT build.
        for value in ("", " ", ";", " ; ", "native", "NATIVE", "gfx942;native"):
            with (
                self.subTest(value=value),
                mock.patch.dict(os.environ, {"GPU_ARCHS": value}, clear=True),
            ):
                self.assertEqual(
                    self.core._build_archs_from_env(self.detect), ["gfx942"]
                )
                self.assertFalse(self.core._cluster_launch_target(self.detect))

    def test_unset_gpu_archs_falls_back_to_detection(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.core._build_archs_from_env(self.detect), ["gfx942"])

    def test_explicit_archs_win_over_detection(self):
        with mock.patch.dict(
            os.environ, {"GPU_ARCHS": " gfx1250 ; gfx942 "}, clear=True
        ):
            self.assertEqual(
                self.core._build_archs_from_env(self.detect), ["gfx1250", "gfx942"]
            )

    def test_cluster_launch_follows_any_targeted_arch(self):
        cases = {
            "gfx1250": True,
            "gfx1250-strict": True,
            "gfx1250;gfx942": True,
            "gfx942;gfx1250-strict": True,
            "gfx942": False,
            "gfx950": False,
        }
        for value, expected in cases.items():
            with (
                self.subTest(value=value),
                mock.patch.dict(os.environ, {"GPU_ARCHS": value}, clear=True),
            ):
                self.assertEqual(
                    self.core._cluster_launch_target(self.detect), expected
                )

    def test_detected_strict_device_enables_cluster_launch(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(self.core._cluster_launch_target(lambda: "gfx1250-strict"))

    def test_gfx1250_target_follows_any_targeted_arch(self):
        # Also gates -DUSE_NEW_UNIFIED_FRAMEWORK=0, which CK needs for gfx1250.
        cases = {
            "gfx1250": True,
            "gfx942;gfx1250-strict": True,
            "gfx942": False,
            "gfx950": False,
        }
        for value, expected in cases.items():
            with (
                self.subTest(value=value),
                mock.patch.dict(os.environ, {"GPU_ARCHS": value}, clear=True),
            ):
                self.assertEqual(self.core._targets_gfx1250(self.detect), expected)

    def test_fp4x2_target_ignores_arch_order(self):
        # Gates -D__Float4_e2m1fn_x2: gfx942 listed last must not turn it off.
        cases = {
            "gfx942": False,
            "gfx950": True,
            "gfx1250": True,
            "gfx942;gfx950": True,
            "gfx950;gfx942": True,
            "gfx1250;gfx950;gfx942": True,
        }
        for value, expected in cases.items():
            with (
                self.subTest(value=value),
                mock.patch.dict(os.environ, {"GPU_ARCHS": value}, clear=True),
            ):
                self.assertEqual(self.core._fp4x2_target(self.detect), expected)


class TestRuntimeArchitecture(unittest.TestCase):
    def setUp(self):
        import torch

        from aiter.jit.utils import chip_info

        self.torch = torch
        self.chip_info = chip_info
        self.chip_info.get_gfx_runtime.cache_clear()

    def tearDown(self):
        self.chip_info.get_gfx_runtime.cache_clear()

    def test_selected_device_ignores_build_targets_and_tracks_current_device(self):
        current = 0
        devices = []
        architectures = ("gfx942:sramecc+", "GFX1250-strict:xnack-")

        def properties(device):
            devices.append(device)
            index = (
                device if isinstance(device, int) else getattr(device, "index", None)
            )
            index = current if index is None else index
            return type("Properties", (), {"gcnArchName": architectures[index]})()

        with (
            mock.patch.dict(os.environ, {"GPU_ARCHS": "gfx950"}),
            mock.patch.object(self.torch.cuda, "get_device_properties", properties),
            mock.patch.object(
                self.chip_info,
                "_detect_native",
                side_effect=AssertionError("node probe"),
            ),
        ):
            query = self.chip_info.get_gfx_runtime_for_device
            self.assertEqual(query(1), "gfx1250-strict")
            self.assertEqual(query(0), "gfx942")
            for current in (0, 1, 0):
                expected = ("gfx942", "gfx1250-strict")[current]
                self.assertEqual(query(), expected)
                self.assertEqual(query(self.torch.device("cuda")), expected)
            device = self.torch.device("cuda:1")
            self.assertEqual(query(device), "gfx1250-strict")
        self.assertEqual(devices[:2], [1, 0])
        self.assertEqual(devices[-1], device)

    def test_selected_device_query_errors_propagate(self):
        with (
            mock.patch.object(
                self.torch.cuda,
                "get_device_properties",
                side_effect=RuntimeError("device query failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "device query failed"),
        ):
            self.chip_info.get_gfx_runtime_for_device(1)

    def test_asic_revision_follows_the_selected_device(self):
        def attribute(result, _, device):
            result._obj.value = (0, 2, 15, -1, 16)[device]
            return 0

        with mock.patch.object(self.chip_info, "load_hip_runtime") as runtime:
            query = self.chip_info.get_asic_revision_device
            runtime().hipDeviceGetAttribute.side_effect = attribute
            self.assertEqual(query(0), 0)
            self.assertEqual(query(1), 2)
            self.assertEqual(query(2), 15)
            for device in (3, 4):
                with self.assertRaisesRegex(
                    RuntimeError, f"implausible ASIC Revision .*device {device}"
                ):
                    query(device)
            runtime().hipDeviceGetAttribute.side_effect = None
            runtime().hipDeviceGetAttribute.return_value = 101
            with self.assertRaisesRegex(RuntimeError, "AsicRevision.*101"):
                query(1)

    def test_runtime_arch_fullgraph_with_cold_and_warm_caches(self):
        if not self.torch.cuda.is_available():
            self.skipTest("requires a live GPU for runtime architecture detection")

        torch, chip_info = self.torch, self.chip_info
        probes = (
            chip_info.get_gfx_runtime,
            chip_info._detect_native,
            chip_info._gpu_info_output,
        )
        for probe in probes:
            self.addCleanup(probe.cache_clear)
        self.addCleanup(torch._dynamo.reset)

        def dispatch(x):
            arch = chip_info.get_gfx_runtime()
            return x + (1 if arch == "gfx950" else -1), arch

        for warm in (False, True):
            with self.subTest(warm=warm):
                torch._dynamo.reset()
                for probe in probes:
                    probe.cache_clear()
                if warm:
                    chip_info.get_gfx_runtime()
                compiled = torch.compile(dispatch, backend="eager", fullgraph=True)
                x = torch.ones(1, device="cpu")
                out, arch = compiled(x)
                expected, expected_arch = dispatch(x)
                self.assertEqual(arch, expected_arch)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_native_detection_preserves_strict_identity(self):
        # Regression lock: _detect_native must return the exact ROCr-reported
        # identity, NOT fold gfx1250-strict (A0) to gfx1250. Folding here makes
        # _needs_arch_rebuild treat a strict .so as not covering a strict device
        # and rebuild in a loop once ROCr reports gfx1250-strict. A0/B0 safety
        # lives in the asicRevision asm gate and the Opus mach-id check; the
        # kernel-family mapping lives in base_gfx_arch()/is_gfx1250_family(),
        # used only at explicitly validated dispatch sites.
        self.chip_info._detect_native.cache_clear()
        try:
            with (
                mock.patch.object(self.chip_info, "_hip_visible_gpus", return_value=[]),
                mock.patch.object(
                    self.chip_info,
                    "_gpu_info_output",
                    return_value="  Name: gfx1250-strict\n",
                ),
            ):
                self.assertEqual(self.chip_info._detect_native(), ["gfx1250-strict"])
        finally:
            self.chip_info._detect_native.cache_clear()

    def test_native_detection_asks_this_process_gpus_before_rocminfo(self):
        self.chip_info._detect_native.cache_clear()
        try:
            with (
                mock.patch.object(
                    self.chip_info,
                    "_hip_visible_gpus",
                    return_value=[("gfx1250-strict", 256), ("gfx1250-strict", 256)],
                ),
                mock.patch.object(
                    self.chip_info,
                    "_gpu_info_output",
                    side_effect=AssertionError("rocminfo started"),
                ),
            ):
                self.assertEqual(self.chip_info._detect_native(), ["gfx1250-strict"])
        finally:
            self.chip_info._detect_native.cache_clear()

    def test_hip_visible_gpus_are_read_in_process(self):
        properties = (
            type(
                "Properties",
                (),
                {"gcnArchName": "gfx1250-strict:xnack-", "multi_processor_count": 256},
            )(),
            type(
                "Properties",
                (),
                {"gcnArchName": "gfx1201", "multi_processor_count": 32},
            )(),
        )
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(self.torch.version, "hip", "7.1"),
            mock.patch.object(self.torch.cuda, "device_count", return_value=2),
            mock.patch.object(
                self.torch.cuda,
                "get_device_properties",
                side_effect=lambda index: properties[index],
            ),
        ):
            self.assertEqual(
                self.chip_info._hip_visible_gpus(),
                [("gfx1250-strict", 256), ("gfx1201", 64)],
            )

    def test_hip_visible_gpus_leave_an_aot_replay_process_off_the_device(self):
        with (
            mock.patch.dict(
                os.environ, {"AITER_AOT_REPLAY": "1", "GPU_ARCHS": "gfx950"}, clear=True
            ),
            mock.patch.object(
                self.torch.cuda,
                "device_count",
                side_effect=AssertionError("device runtime asked"),
            ),
        ):
            self.assertEqual(self.chip_info._hip_visible_gpus(), [])

    def test_hip_visible_gpus_need_a_loaded_torch(self):
        with mock.patch.dict(sys.modules, {"torch": None}):
            self.assertEqual(self.chip_info._hip_visible_gpus(), [])

    def _cu_num_body(self):
        # chip_info also loads by bare name (aiter/jit/utils is on sys.path),
        # and the op registered under this name runs the body of whichever
        # copy registered first, which these patches may not reach; call this
        # module's own.
        return self.chip_info.get_cu_num_custom_op.__wrapped__()

    def test_cu_num_asks_this_process_gpus_before_rocminfo(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(self.chip_info, "IS_WINDOWS", False),
            mock.patch.object(
                self.chip_info,
                "_hip_visible_gpus",
                return_value=[("gfx950", 256), ("gfx950", 256)],
            ),
            mock.patch.object(
                self.chip_info,
                "_gpu_info_output",
                side_effect=AssertionError("rocminfo started"),
            ),
        ):
            self.assertEqual(self._cu_num_body(), 256)

    def test_cu_num_falls_back_to_rocminfo_without_a_process_gpu(self):
        rocminfo = """Agent 1
  Device Type: CPU
  Compute Unit: 128
Agent 2
  Device Type: GPU
  Compute Unit: 256
"""
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(self.chip_info, "IS_WINDOWS", False),
            mock.patch.object(self.chip_info, "_hip_visible_gpus", return_value=[]),
            mock.patch.object(
                self.chip_info, "_gpu_info_output", return_value=rocminfo
            ),
        ):
            self.assertEqual(self._cu_num_body(), 256)

    def test_agent_parsers_preserve_strict_variant(self):
        rocminfo = """Agent 1
  Name: gfx1250-strict
  Device Type: GPU
  ASIC Revision: 0
"""
        hipinfo = """device#0
gcnArchName: gfx1250-strict
asicRevision: 0
"""
        for is_windows, output, parser in (
            (False, rocminfo, self.chip_info._rocminfo_gpu_agents),
            (True, hipinfo, self.chip_info._hipinfo_gpu_agents),
        ):
            with (
                self.subTest(is_windows=is_windows),
                mock.patch.object(self.chip_info, "IS_WINDOWS", is_windows),
                mock.patch.object(
                    self.chip_info, "_gpu_info_output", return_value=output
                ),
            ):
                parser.cache_clear()
                self.assertEqual(parser(), [("gfx1250-strict", 0)])
                parser.cache_clear()

    def test_strict_runtime_architecture_is_supported(self):
        with mock.patch.object(
            self.chip_info, "_detect_native", return_value=["gfx1250-strict"]
        ):
            self.assertEqual(self.chip_info.get_gfx_runtime(), "gfx1250-strict")

    def test_hipinfo_architecture_takes_precedence(self):
        with (
            mock.patch.object(self.chip_info, "IS_WINDOWS", True),
            mock.patch.object(
                self.chip_info, "_detect_native", return_value=["gfx942"]
            ),
            mock.patch.object(
                self.torch.cuda, "get_device_properties"
            ) as get_properties,
        ):
            self.assertEqual(self.chip_info.get_gfx_runtime(), "gfx942")
        get_properties.assert_not_called()

    def test_windows_fallback_uses_torch_and_ignores_gpu_archs(self):
        properties = type("Properties", (), {"gcnArchName": "gfx1151:sramecc+"})()
        with (
            mock.patch.dict(os.environ, {"GPU_ARCHS": "gfx942"}),
            mock.patch.object(self.chip_info, "IS_WINDOWS", True),
            mock.patch.object(
                self.chip_info,
                "_detect_native",
                side_effect=RuntimeError("hipinfo missing"),
            ),
            mock.patch.object(self.torch.version, "hip", "6.3"),
            mock.patch.object(self.torch.cuda, "is_available", return_value=True),
            mock.patch.object(
                self.torch.cuda, "get_device_properties", return_value=properties
            ) as get_properties,
        ):
            self.assertEqual(self.chip_info.get_gfx_runtime(), "gfx1151")
        get_properties.assert_called_once_with(0)

    def test_linux_runtime_errors_are_not_fallbacks(self):
        with (
            mock.patch.object(self.chip_info, "IS_WINDOWS", False),
            mock.patch.object(
                self.chip_info,
                "_detect_native",
                side_effect=RuntimeError("hipinfo error"),
            ),
            mock.patch.object(
                self.torch.cuda, "get_device_properties"
            ) as get_properties,
            self.assertRaisesRegex(RuntimeError, "hipinfo error"),
        ):
            self.chip_info.get_gfx_runtime()
        get_properties.assert_not_called()

    def test_windows_without_hip_or_device_rethrows_detector_error(self):
        for hip, available in ((None, True), ("6.3", False)):
            with self.subTest(hip=hip, available=available):
                with (
                    mock.patch.object(self.chip_info, "IS_WINDOWS", True),
                    mock.patch.object(
                        self.chip_info,
                        "_detect_native",
                        side_effect=RuntimeError("hipinfo missing"),
                    ),
                    mock.patch.object(self.torch.version, "hip", hip),
                    mock.patch.object(
                        self.torch.cuda, "is_available", return_value=available
                    ),
                    mock.patch.object(
                        self.torch.cuda, "get_device_properties"
                    ) as get_properties,
                    self.assertRaisesRegex(RuntimeError, "hipinfo missing"),
                ):
                    self.chip_info.get_gfx_runtime()
                get_properties.assert_not_called()

    def test_aot_replay_answers_its_gpu_archs_target_without_detection(self):
        with (
            mock.patch.dict(
                os.environ, {"AITER_AOT_REPLAY": "1", "GPU_ARCHS": "gfx942"}
            ),
            mock.patch.object(
                self.chip_info, "_detect_native", return_value=["gfx950"]
            ) as detect,
        ):
            self.assertEqual(self.chip_info.get_gfx_runtime(), "gfx942")
        detect.assert_not_called()

    def test_aot_replay_needs_exactly_one_gpu_archs_target(self):
        for gpu_archs in ("gfx942;gfx950", ""):
            with (
                self.subTest(gpu_archs=gpu_archs),
                mock.patch.dict(
                    os.environ, {"AITER_AOT_REPLAY": "1", "GPU_ARCHS": gpu_archs}
                ),
                self.assertRaises(RuntimeError),
            ):
                self.chip_info.get_gfx_runtime.cache_clear()
                self.chip_info.get_gfx_runtime()

    def test_unsupported_architectures_still_raise(self):
        properties = type("Properties", (), {"gcnArchName": "gfx9999"})()
        for detector_result in (["gfx9999"], RuntimeError("hipinfo missing")):
            with self.subTest(detector_result=detector_result):
                detect = (
                    mock.patch.object(
                        self.chip_info, "_detect_native", return_value=detector_result
                    )
                    if isinstance(detector_result, list)
                    else mock.patch.object(
                        self.chip_info, "_detect_native", side_effect=detector_result
                    )
                )
                with (
                    mock.patch.object(self.chip_info, "IS_WINDOWS", True),
                    detect,
                    mock.patch.object(self.torch.version, "hip", "6.3"),
                    mock.patch.object(
                        self.torch.cuda, "is_available", return_value=True
                    ),
                    mock.patch.object(
                        self.torch.cuda,
                        "get_device_properties",
                        return_value=properties,
                    ),
                    self.assertRaisesRegex(
                        KeyError, "Unknown GPU architecture: gfx9999"
                    ),
                ):
                    self.chip_info.get_gfx_runtime()


class TestTritonArchProbe(unittest.TestCase):
    """arch_info's probe follows the AOT replay rule get_gfx_runtime does."""

    def setUp(self):
        from aiter.ops.triton.utils._triton import arch_info

        self.arch_info = arch_info

    def test_aot_replay_answers_its_gpu_archs_target_without_a_driver(self):
        class NoDriver:
            def __getattr__(self, name):
                raise AssertionError("triton driver started")

        with (
            mock.patch.dict(
                os.environ, {"AITER_AOT_REPLAY": "1", "GPU_ARCHS": "gfx942"}
            ),
            mock.patch.object(self.arch_info.triton.runtime, "driver", NoDriver()),
        ):
            self.assertEqual(self.arch_info._probe_arch(), "gfx942")


class TestGfxFamilyHelper(unittest.TestCase):
    """base_gfx_arch / is_gfx1250_family: map strict to the gfx1250 family for
    source/kernel sharing only -- never a binary-compatibility claim."""

    def test_base_gfx_arch_folds_only_strict(self):
        self.assertEqual(base_gfx_arch("gfx1250-strict"), "gfx1250")
        self.assertEqual(base_gfx_arch("gfx1250"), "gfx1250")
        self.assertEqual(base_gfx_arch("gfx942"), "gfx942")
        self.assertEqual(base_gfx_arch("gfx950"), "gfx950")

    def test_is_gfx1250_family(self):
        self.assertTrue(is_gfx1250_family("gfx1250"))
        self.assertTrue(is_gfx1250_family("gfx1250-strict"))
        self.assertFalse(is_gfx1250_family("gfx942"))
        self.assertFalse(is_gfx1250_family("gfx950"))


class TestCodeObjectRebuildGuard(unittest.TestCase):
    """_needs_arch_rebuild keys on the EXACT identity (via get_gfx_runtime and
    the .so's embedded offload archs), so strict and gfx1250 code objects never
    satisfy each other. This is the whole point of preserving raw identity in
    _detect_native."""

    def setUp(self):
        from aiter.jit import core

        self.core = core

    def _needs_rebuild(self, running_arch, built_archs):
        with (
            mock.patch.object(self.core, "get_gfx_runtime", return_value=running_arch),
            mock.patch.object(
                self.core, "_so_offload_archs", return_value=set(built_archs)
            ),
        ):
            return self.core._needs_arch_rebuild("dummy_module")

    def test_matching_identity_is_accepted(self):
        # runtime strict + built strict -> accept; runtime gfx1250 + built
        # gfx1250 -> accept.
        self.assertFalse(self._needs_rebuild("gfx1250-strict", {"gfx1250-strict"}))
        self.assertFalse(self._needs_rebuild("gfx1250", {"gfx1250"}))

    def test_crossed_identity_forces_rebuild(self):
        # runtime strict + built gfx1250 (B0) -> reject; runtime gfx1250 +
        # built strict -> reject. A0 must never run a B0 code object and v.v.
        self.assertTrue(self._needs_rebuild("gfx1250-strict", {"gfx1250"}))
        self.assertTrue(self._needs_rebuild("gfx1250", {"gfx1250-strict"}))

    def test_host_only_so_is_not_rebuilt(self):
        # empty offload set = host-only module; never force a rebuild.
        self.assertFalse(self._needs_rebuild("gfx1250-strict", set()))


if __name__ == "__main__":
    unittest.main()
