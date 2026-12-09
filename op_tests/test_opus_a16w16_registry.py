# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only coverage for OPUS split-barrier cache-policy registrations."""

import ast
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from csrc.opus_gemm import opus_gemm_common as registry


class TestA16W16CachePolicyRegistry(unittest.TestCase):
    def test_gfx950_a16w16_subfamilies_have_distinct_local_ids(self):
        # Read the actual merge inputs so a newly added family is covered without
        # keeping a second, manually maintained list of family names in this test.
        module = ast.parse(Path(registry.__file__).read_text(encoding="utf-8"))
        merges = [
            node.value
            for node in module.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "gfx950_a16w16_kernels_list"
                for target in node.targets
            )
        ]
        self.assertEqual(len(merges), 1)
        merge = merges[0]
        self.assertIsInstance(merge, ast.Dict)
        self.assertTrue(merge.values)
        owners = {}
        for key, value in zip(merge.keys, merge.values):
            self.assertIsNone(key, "Expected named registry family unpacking")
            self.assertIsInstance(value, ast.Name)
            for kid, instance in getattr(registry, value.id).items():
                self.assertNotIn(
                    kid,
                    owners,
                    f"kid {kid} is shared by {owners.get(kid)} and {value.id}",
                )
                owners[kid] = value.id
                self.assertIs(registry.gfx950_a16w16_kernels_list[kid], instance)
        self.assertEqual(set(owners), set(registry.gfx950_a16w16_kernels_list))

    def test_each_cache_policy_survives_registry_merge(self):
        families = (
            registry.a16w16_kernels_list_cpol,
            registry.a16w16_kernels_list_cpol_nooob,
        )
        seen = set()
        for family in families:
            self.assertFalse(seen.intersection(family))
            seen.update(family)
            for kid, instance in family.items():
                with self.subTest(kid=kid):
                    self.assertIs(registry.gfx950_a16w16_kernels_list[kid], instance)

    def test_all_tiles_have_all_cache_policies_with_and_without_oob(self):
        expected = {
            (has_oob, ca, cb)
            for has_oob in (True, False)
            for ca, cb in ((1, 17), (17, 1), (0, 0))
        }
        for base in registry.a16w16_kernels_list.values():
            with self.subTest(tile=(base.B_M, base.B_N, base.B_K)):
                matching = [
                    inst
                    for inst in registry.gfx950_a16w16_kernels_list.values()
                    if inst.kernel_tag == base.kernel_tag
                    and not inst.is_4g_safe
                    and (inst.B_M, inst.B_N, inst.B_K) == (base.B_M, base.B_N, base.B_K)
                    and (inst.cachectl_a, inst.cachectl_b) != (0, 17)
                ]
                self.assertEqual(len(matching), len(expected))
                self.assertEqual(
                    {
                        (inst.has_oob, inst.cachectl_a, inst.cachectl_b)
                        for inst in matching
                    },
                    expected,
                )

    def test_local_variants_keep_their_configuration(self):
        # Local variant ranges preserve the former OOB/cache/4G-safe settings.
        offsets = (
            (0, True, 0, 17, False),
            (46, False, 0, 17, False),
            (97, True, 1, 17, False),
            (103, False, 1, 17, False),
            (109, False, 17, 1, False),
            (115, True, 0, 17, True),
            (125, False, 0, 17, True),
        )
        for base_kid, base in registry.a16w16_kernels_list.items():
            for offset, has_oob, ca, cb, safe in offsets:
                kid = base_kid + offset
                with self.subTest(kid=kid):
                    self.assertEqual(
                        registry.gfx950_a16w16_kernels_list[kid],
                        replace(
                            base,
                            has_oob=has_oob,
                            cachectl_a=ca,
                            cachectl_b=cb,
                            is_4g_safe=safe,
                        ),
                    )

    def test_cache_policy_ids_are_exact_routable(self):
        for family in (
            registry.a16w16_kernels_list_cpol,
            registry.a16w16_kernels_list_cpol_nooob,
        ):
            for kid, instance in family.items():
                with self.subTest(kid=kid):
                    self.assertIn(
                        kid,
                        registry.group_kids("NON_SPLITK_KIDS", "gfx950", cu_num=256),
                    )
                    self.assertIn(
                        kid,
                        registry.group_kids("BIAS_AWARE_KIDS", "gfx950", cu_num=256),
                    )
                    for dtype in ("bf16_t", "fp32_t"):
                        self.assertIs(
                            registry.get_kernel_instance(
                                "gfx950", "a16w16", kid, dtype, cu_num=256
                            ),
                            instance,
                        )
                    self.assertFalse(
                        registry.kernel_needs_external_workspace(
                            "gfx950", "a16w16", kid, cu_num=256
                        )
                    )


def _kernel_names(table):
    return {kid: instance.name for kid, instance in table.items()}


def _run_cpp(tmp, source):
    """Build ``source`` against the OPUS headers and return its stdout."""
    root = Path(registry.__file__).parent
    Path(tmp, "main.cpp").write_text(source)
    command = "hipcc -std=c++20 --offload-host-only -DENABLE_CK=0 main.cpp -o main"
    subprocess.run(
        command.split()
        + [f"-I{path}" for path in (root.parent / "include", root / "include", tmp)],
        cwd=tmp,
        check=True,
    )
    return subprocess.run(
        ["./main"], cwd=tmp, capture_output=True, text=True, check=True
    ).stdout


def _run_codegen(tmp, *args):
    """Run the real OPUS codegen into ``tmp`` without a GPU."""
    runner = (
        "import os, runpy, sys, types; "
        "sys.argv = sys.argv[1:]; "
        "sys.path.insert(0, os.path.dirname(sys.argv[0])); "
        "sys.modules['torch'] = types.SimpleNamespace("
        "cuda=types.SimpleNamespace(is_available=lambda: False)); "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    script = Path(registry.__file__).parent / "gen_instances.py"
    subprocess.run(
        [sys.executable, "-c", runner, str(script), "--working_path", tmp, *args],
        env={**os.environ, "GPU_ARCHS": "gfx950"},
        capture_output=True,
        check=True,
    )


class TestPartitionCuTables(unittest.TestCase):
    PARTITIONS = (
        ("gfx942", 152, 304),
        ("gfx942", 76, 304),
        ("gfx942", 38, 304),
        ("gfx950", 64, 256),
        ("gfx950", 32, 256),
    )

    def test_unlisted_cu_count_uses_full_chip_table(self):
        for gfx, cu_num, full_cu in self.PARTITIONS:
            families = [
                f for f, arches in registry.KERNEL_REGISTRY.items() if gfx in arches
            ]
            self.assertTrue(families)
            for family in families:
                with self.subTest(family=family, gfx=gfx, cu_num=cu_num):
                    self.assertEqual(
                        _kernel_names(registry.get_registry(family, gfx, cu_num)),
                        _kernel_names(registry.get_registry(family, gfx, full_cu)),
                    )
            with self.subTest(gfx=gfx, cu_num=cu_num):
                defaults = registry.default_compiled_kids(gfx, cu_num)
                self.assertTrue(defaults)
                self.assertEqual(defaults, registry.default_compiled_kids(gfx, full_cu))
                self.assertEqual(
                    registry.default_compiled_keys(gfx, cu_num),
                    registry.default_compiled_keys(gfx, full_cu),
                )

    @unittest.skipUnless(shutil.which("hipcc"), "needs hipcc")
    def test_cpp_table_cu_matches_python(self):
        """C++ dispatch resolves a CU count to the same table as Python."""
        cus = {
            "gfx942": (38, 76, 80, 152, 228, 304),
            "gfx950": (32, 64, 128, 256),
            "gfx1250": (48, 96, 256),
        }
        main = "".join(
            f"    {{ constexpr int t[] = {{OPUS_TABLE_CUS_{gfx.upper()}}};\n"
            f"      for (int cu : {{{', '.join(map(str, values))}}})\n"
            f'        std::printf("{gfx} %d %d\\n", cu, opus_table_cu(cu, t)); }}\n'
            for gfx, values in cus.items()
        )
        with tempfile.TemporaryDirectory() as tmp:
            # Only the smallest table of each arch is compiled.
            _run_codegen(tmp, "--targets", "gfx942/80", "gfx950/128", "gfx1250/96")
            output = _run_cpp(
                tmp,
                '#include "opus_gemm_arch.cuh"\n#include "opus_build_archs.h"\n'
                f"#include <cstdio>\nint main()\n{{\n{main}}}\n",
            ).split()
        resolved = {(g, int(c)): int(t) for g, c, t in zip(*[iter(output)] * 3)}
        self.assertEqual(len(resolved), sum(map(len, cus.values())))
        for (gfx, cu_num), table_cu in resolved.items():
            for family, arches in registry.KERNEL_REGISTRY.items():
                if gfx in arches:
                    with self.subTest(family=family, gfx=gfx, cu_num=cu_num):
                        self.assertEqual(
                            table_cu, registry.opus_namespace_cu(family, gfx, cu_num)
                        )

    @unittest.skipUnless(shutil.which("hipcc"), "needs hipcc")
    def test_cpp_arch_info_follows_current_device(self):
        """One process sees an SPX and a DPX gfx950 device with their own CUs."""
        source = """#include "aiter_hip_common.h"
#include <cstdio>
#include <cstring>
static int current = 0;
static hipError_t get_device(int* dev) { *dev = current; return hipSuccess; }
static hipError_t get_device_count(int* count) { *count = 2; return hipSuccess; }
static hipError_t get_device_properties(hipDeviceProp_t* prop, int dev)
{
    std::strcpy(prop->gcnArchName, "gfx950:sramecc+:xnack-");
    prop->multiProcessorCount = dev == 0 ? 256 : 128;
    return hipSuccess;
}
#undef hipGetDevice
#undef hipGetDeviceCount
#undef hipGetDeviceProperties
#define hipGetDevice get_device
#define hipGetDeviceCount get_device_count
#define hipGetDeviceProperties get_device_properties
#include "opus_gemm_arch.cuh"
int main()
{
    for (int dev : {0, 1, 0})
    {
        current = dev;
        std::printf("%d %d\\n", opus_get_arch_info().dev, opus_get_arch_info().cu_num);
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            output = _run_cpp(tmp, source)
        self.assertEqual(output.splitlines(), ["0 256", "1 128", "0 256"])

    def test_codegen_builds_partition_target_and_tuned_row_into_full_chip_table(self):
        """A partition target and its tuned row compile into the 304 table."""
        kid = 3
        name = registry.get_registry("a16w16", "gfx942", 304)[kid].name
        self.assertNotIn(kid, registry.default_compiled_kids("gfx942", 304))
        sidecars = {}
        for cu_num in (152, 304):
            with tempfile.TemporaryDirectory() as tmp:
                tune_file = Path(tmp, "tuned.csv")
                tune_file.write_text(
                    "gfx,cu_num,M,N,K,libtype,solidx,kernelName\n"
                    f"gfx942,152,64,4096,4096,opus,{kid},{name}\n"
                )
                _run_codegen(
                    tmp, "--targets", f"gfx942/{cu_num}", "--tune_files", str(tune_file)
                )
                sidecars[cu_num] = Path(tmp, "compiled_kids.json").read_text()
        self.assertIn(f'"a16w16/gfx942/304/{kid}"', sidecars[152])
        self.assertEqual(sidecars[152], sidecars[304])

    def test_invalid_cu_count_is_rejected(self):
        for cu_num in (0, -1, "304", 304.0):
            with self.subTest(cu_num=cu_num), self.assertRaises(ValueError):
                registry.get_registry("a16w16", "gfx942", cu_num)


if __name__ == "__main__":
    unittest.main()
