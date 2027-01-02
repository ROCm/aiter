# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU-only tests of the CK 2-stage MoE codegen for a GPU_ARCHS of several archs.

hipcc compiles a module for every GPU_ARCHS arch, so the module must carry each
arch's kernel table, not only the last arch's (#5766).
"""

import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

CODEGEN = Path(__file__).resolve().parents[1] / "csrc" / "ck_gemm_moe_2stages_codegen"
sys.path.insert(0, str(CODEGEN))
import gemm_moe_ck2stages_common as common
import gen_instances
from gemm_moe_ck2stages_common import get_gemm1_kernels_list, get_gemm2_kernels_list

ARCHS = ("gfx942", "gfx950")
# gen_instances.py arguments, and the get_gemm*_kernels_list arguments they map to.
CONFIGS = {
    "fp8_per_token": (
        "-a f8 -b f8 -c b16 -q per_token -act silu -m 2",
        ("F8", "F8", "B16", 2),
    ),
    "bf16": ("-a b16 -b b16 -c b16 -q no -act silu -m 2", ("B16", "B16", "B16", 0)),
}
HEADS = {
    "ck2stages_moe_stage1_heuristic_dispatch.hpp": gen_instances.gemm1_heuristic_dispatch_head,
    "ck2stages_moe_stage2_heuristic_dispatch.hpp": gen_instances.gemm2_heuristic_dispatch_head,
}


def generate(out, args, gpu_archs):
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(CODEGEN / "gen_instances.py"),
            *args.split(),
            "-w",
            str(out),
        ],
        check=True,
        env={**os.environ, "GPU_ARCHS": gpu_archs},
    )
    return out


def kernel_names(config, arch):
    a, b, c, quant = CONFIGS[config][1]
    _, gemm1 = get_gemm1_kernels_list(a, b, c, False, quant, "silu", False, arch=arch)
    _, gemm2 = get_gemm2_kernels_list(a, b, c, False, quant, True, arch=arch)
    return {kernel.name for kernel in [*gemm1.values(), *gemm2.values()]}


def instances(out):
    return {path.stem: path.read_text() for path in (out / "instances").glob("*.cu")}


LOOKUP_ENTRY = re.compile(
    r'\{"(moe_ck2stages_\w+)",[\s\\]*\{ck_moe_stage[12]_gemm<.*?>, \{([^}]*)\}\}\}'
)


def lookup_archs(out):
    """Each kernel's arch lists in the lookup: one per entry, however many."""
    text = (out / "gemm_moe_ck2stages_lookup.h").read_text()
    entries = LOOKUP_ENTRY.findall(text)
    assert len(entries) == text.count('{"moe_ck2stages_')
    listed = defaultdict(set)
    for name, archs in entries:
        listed[name].add(tuple(re.findall(r'"([^"]+)"', archs)))
    return listed


def dispatch(out, header):
    text = (out / header).read_text()
    return text[len(HEADS[header]) : -len(gen_instances.heuristic_dispatch_end)]


@pytest.mark.parametrize("config", CONFIGS)
def test_multi_arch_module_carries_each_arch_table(tmp_path, config):
    args = CONFIGS[config][0]
    multi = generate(tmp_path / "multi", args, ";".join(ARCHS))
    tables = {arch: kernel_names(config, arch) for arch in ARCHS}
    assert tables["gfx942"] != tables["gfx950"]

    multi_instances = instances(multi)
    assert set(multi_instances) == set.union(*tables.values())
    listed = lookup_archs(multi)
    assert set(listed) == set(multi_instances)
    for name, text in multi_instances.items():
        used = [arch for arch in ARCHS if name in tables[arch]]
        # arch_guard pairs gfx942 with __gfx9_4_generic__, so build the expected
        # single-arch guard from it rather than hard-coding __<arch>__.
        guard = gen_instances.arch_guard([used[0]], "").split("\n", 1)[0] + "\n"
        assert text.startswith(guard) == (len(used) == 1), name
        # moe_dispatch() takes a kernel by name only on the archs it lists.
        assert listed[name] == {tuple(used) if len(used) == 1 else ()}, name

    for arch in ARCHS:
        single = generate(tmp_path / arch, args, arch)
        assert set(instances(single)) == tables[arch]
        assert all(archs == {()} for archs in lookup_archs(single).values())
        for header in HEADS:
            # Each arch runs the dispatch a build for it alone has, on it only.
            branch = f'if (gfx == "{arch}")\n    {{{dispatch(single, header)}    }}'
            assert branch in (multi / header).read_text()


def test_table_shared_by_all_archs_is_generated_as_for_one(tmp_path):
    args = "-a f8 -b f8 -c b16 -q per_1x128 -act silu -m 2"
    multi = generate(tmp_path / "multi", args, ";".join(ARCHS))
    single = generate(tmp_path / "single", args, ARCHS[-1])
    files = sorted(p.relative_to(single) for p in single.rglob("*") if p.is_file())
    assert files == sorted(
        p.relative_to(multi) for p in multi.rglob("*") if p.is_file()
    )
    for file in files:
        assert (multi / file).read_text() == (single / file).read_text()


def test_regenerating_in_a_used_directory_rewrites_only_changed_instances(tmp_path):
    # A JIT build regenerates a module's sources where its last build left them.
    args = CONFIGS["bf16"][0]
    out = generate(tmp_path / "out", args, ";".join(ARCHS))
    before = {
        path.stem: (path.read_text(), path.stat().st_mtime_ns)
        for path in (out / "instances").glob("*.cu")
    }
    generate(out, args, "gfx90a")
    fresh = instances(generate(tmp_path / "fresh", args, "gfx90a"))
    assert any(before[name][0] != text for name, text in fresh.items())
    for name, text in fresh.items():
        path = out / "instances" / f"{name}.cu"
        assert path.read_text() == text, name
        if before[name][0] == text:
            assert path.stat().st_mtime_ns == before[name][1], name


def test_native_entry_of_an_arch_list_is_the_build_gpu(monkeypatch):
    # GPU_ARCHS="native;gfx950" builds for this machine's GPU and for gfx950.
    monkeypatch.setattr(common, "get_gfx_list", lambda: ["native", "gfx950"])
    monkeypatch.setattr(common, "get_gfx_runtime", lambda: "gfx942")
    tables = common.get_gemm_kernel_tables("B16", "B16", "B16", False, 0, "silu", 2)
    assert [archs for archs, _, _ in tables.values()] == [["gfx942"], ["gfx950"]]


def test_runtime_variant_of_a_listed_arch_gets_its_table(tmp_path, monkeypatch):
    # GPU_ARCHS="gfx950;gfx1250" on a gfx1250-strict GPU: build_module() also
    # builds for gfx1250-strict, and get_device_gfx() returns "gfx1250-strict".
    monkeypatch.setattr(common, "get_gfx_list", lambda: ["gfx950", "gfx1250"])
    monkeypatch.setattr("chip_info.get_gfx_runtime", lambda: "gfx1250-strict")
    out = tmp_path / "out"
    out.mkdir()
    gen_instances.generate_instance_and_lookUpTable_head(str(out))
    gen_instances.ck_moe_2stage_gemm_codegen(
        str(out), "b16", "b16", "b16", 0, "silu", 2, False, False
    ).generate_instance_and_lookUpTable()
    gen_instances.generate_instance_and_lookUpTable_end(str(out))

    for header in HEADS:
        assert (
            'if (gfx == "gfx1250" || gfx == "gfx1250-strict")'
            in (out / header).read_text()
        )
    guard = "defined(__gfx1250__) || defined(__gfx1250_strict__)"
    assert any(guard in text for text in instances(out).values())
    assert {("gfx1250", "gfx1250-strict")} in lookup_archs(out).values()


def test_arch_list_without_a_variant_base_does_not_read_the_gpu(monkeypatch):
    # GPU_ARCHS="gfx942;gfx950": no live GPU can add an arch, so none is read.
    monkeypatch.setattr(common, "get_gfx_list", lambda: ["gfx942", "gfx950"])
    reads = []
    monkeypatch.setattr("chip_info.get_gfx_runtime", lambda: reads.append(1))
    common.get_gemm_kernel_tables("B16", "B16", "B16", False, 0, "silu", 2)
    assert not reads


def device_code_archs(instance, module_archs):
    """The module archs an instance's guards leave its device code in."""
    archs = set(module_archs)
    guard = re.match(r"#if !defined\(__HIP_DEVICE_COMPILE__\) \|\| (.*)\n", instance)
    if guard:
        archs = {a for a in archs if f"defined(__{a.replace('-', '_')}__)" in guard[1]}
    if "#ifndef __gfx942__" in instance:
        archs.discard("gfx942")
    return archs


@pytest.mark.parametrize("gpu_archs", ["gfx942;gfx950", "gfx942;gfx950;gfx1250"])
def test_lookup_lists_the_archs_each_instance_is_built_for(tmp_path, gpu_archs):
    module_archs = set(gpu_archs.split(";"))
    out = generate(tmp_path / "out", "", gpu_archs)
    built = instances(out)
    listed = lookup_archs(out)
    assert set(listed) == set(built)
    for name, arch_lists in listed.items():
        (archs,) = arch_lists
        has_code = device_code_archs(built[name], module_archs)
        assert set(archs) == (has_code if has_code != module_archs else set()), name
    assert any("FP4" not in name and archs != {()} for name, archs in listed.items())
    # FP4 instances have no gfx942 device code even where both tables have them.
    assert any(
        "FP4" in name and "#ifndef __gfx942__" in built[name] and archs != {()}
        for name, archs in listed.items()
    )
