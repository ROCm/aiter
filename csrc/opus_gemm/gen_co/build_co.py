#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Offline builder for gfx1250 and gfx950 pre-compiled kernels.

``--arch gfx1250`` (default) builds the gfx1250 4-wave CO families described
below. With ``--arch gfx950``, ``--family`` selects ``a8w8_blockscale_bpreshuffle``
(default), ``a8w8_blockscale_mxfp8``, ``a16w16``, ``a16w16_grouped``, ``a4w4``,
``a4w4_bpreshuffle``, ``a4w4_grouped``, or ``a8w8_blockscale_grouped``. The a16w16 4-wave family
(``gen_co/co_kernels_gfx950_a16w16.json``, kernel tags ``a16w16_4wave`` and
``a16w16_4wave_ws``) builds an image for each kid and layout (NT/NN/TT/TN).
See ``_build_a16w16_gfx950``.

Why this exists
---------------
The 4wave_compute pipeline needs things a release ROCm toolchain does not have:

  * ``amdgpu_pin_vgpr`` automatic locals and ``amdgpu_num_vgpr(N)`` -- the
    named physical VGPR tuples the kernel's schedule is built around. The old
    value-hint builtin is no longer used. Stock ROCm cannot compile this path.
  * ``-mllvm -amdgpu-expert-scheduling-mode`` -- stock ROCm rejects it outright,
    and aiter's JIT ``hip_flag_checker`` SILENTLY DROPS rejected flags, so a JIT
    build would not fail loudly, it would quietly mis-schedule.
  * gfx1250's v256-v1023 register file.

So this kid's device code is compiled ahead of time, here, and loaded at runtime
by ``include/gfx1250/opus_co_launch_gfx1250.cuh``. Everything else about the kid
goes through the ordinary JIT path.

Source of truth
---------------
CO manifests are read by ``opus_gemm_common.py`` to build the kid table (which
drives the JIT codegen) and re-read from there by this script. One
file describes each variant's tile, cluster, launch bounds, VGPR budget, dtypes
and device flags, so adding a variant never touches Python. Both sides spell the
traits through ``co_traits_args()``, which is what makes the three names
identical without any sidecar::

    .co filename == extern "C" symbol inside the .co == host launcher symbol

gfx950 uses short image/launcher names while retaining each verified ELF symbol.
Its preshuffled-B manifest is
``gen_co/co_kernels_gfx950_a8w8_blockscale_bpreshuffle.json``; its images and
build metadata live in ``gen_co/gfx950/a8w8_blockscale_bpreshuffle/``. The
plain-B MXFP8 NT / NN / TT / TN kernels (the a8w8_blockscale_mxfp8 family, its
own kid space; select it with --family) are declared in
``gen_co/co_kernels_gfx950_a8w8_blockscale.json`` and live in
``gen_co/gfx950/a8w8_blockscale_mxfp8/``. Without --out-dir, a build goes to the
family's directory.
The a16w16 4-wave images live in ``gen_co/gfx950/a16w16/``.
``--family a8w8_mxfp8`` / ``a8w8_mxfp8_bpreshuffle`` build an MXFP8 1x32 family
instead (``co_kernels_gfx950_<family>.json``: a8w8_mxfp8 one image per layout,
a8w8_mxfp8_bpreshuffle the NT one, into ``gen_co/gfx950/<family>/``) with the pin toolchain's
``clang++ --cuda-device-only`` (``-cuid`` pinned, so rebuilds are byte-reproducible).
The gfx950 MXFP4 K-grouped family uses ``co_kernels_gfx950_a4w4_grouped.json``
and writes its images to ``gen_co/gfx950/a4w4_grouped/``.
The gfx1250 manifest is ``gen_co/co_kernels_gfx1250.json``.
``--family a16w16_grouped`` builds the gfx950 bf16 grouped GEMMs instead
(``co_kernels_gfx950_a16w16_grouped.json`` -> ``gen_co/gfx950/a16w16_grouped/``, see
GROUPED_FAMILIES).
``--family a8w8_blockscale_grouped`` builds the gfx950 FP8 blockscale grouped GEMMs instead
(``co_kernels_gfx950_a8w8_blockscale_grouped.json`` -> ``gen_co/gfx950/a8w8_blockscale_grouped/``,
see GROUPED_FAMILIES).

The compiler is NOT pinned to a version
---------------------------------------
``--llvm-bin`` just says which toolchain to use; nothing here checks what it is.
The resolved clang, its version and each entry's exact flags are recorded in
``build_info.json`` -- when behaviour changes after a toolchain bump, that
record plus the emitted assembly (``asm/*.s`` and ``asm/*.dis``) is how you find
out why.

Usage
-----
::

    python3 csrc/opus_gemm/gen_co/build_co.py --llvm-bin /path/to/llvm/build/bin

    # or via the environment
    OPUS_CO_LLVM_BIN=/path/to/llvm/build/bin \\
    python3 csrc/opus_gemm/gen_co/build_co.py

``HIP_CLANG_PATH`` is how hipcc is pointed at another clang, so the driver flags
stay identical whichever toolchain is selected.

gfx950 a16w16::

    python3 csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a16w16 \\
        --llvm-bin /path/to/amdgpu-pin-llvm/bin --fail-on-spill

gfx950 a4w4 (``--arch gfx950 --family a4w4`` / ``a4w4_bpreshuffle``)
-----------------------------------------------------------------
One family per input layout: ``a4w4`` is ``layout="plain"`` (row-major, the
a4w4_mxfp4_nt pipeline), ``a4w4_bpreshuffle`` is ``layout="bpreshuffle"`` (the
a4w4_mxfp4_nt_bpreshuffle pipeline). Both pipelines pin their A / B / C fragments
with ``[[clang::amdgpu_pin_agpr/vgpr]]``; only a pin toolchain compiles them. The
entries are ``co_kernels_gfx950_<family>.json`` and land in
``gen_co/gfx950/<family>/``; ``a4w4_bpreshuffle`` builds every kid twice, ``<name>.co``
(bf16 output) and ``<name>_fp16.co`` (fp16 output). The stub calls the pipeline's ``__device__`` body and is
compiled with that toolchain's ``clang++ --cuda-device-only`` (``-cuid`` pinned,
so a rebuild reproduces the device code; only ``.comment``, which names the
toolchain and ROCm install, differs between machines); ``--opus-include`` selects the opus headers
it builds against (default: this tree's ``csrc/include``). For ``a4w4``,
``build_info.json``
records ``source_sha256``, the comment- and whitespace-insensitive hash of the
pipeline header and the headers it includes by quotes, i.e. which headers the
images were built from; ``op_tests/test_gemm_a4w4.py`` recomputes it, so a header
change without a rebuild fails the test::

    python3 csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a4w4 \\
        --llvm-bin /path/to/pin-toolchain/bin --opus-include /path/to/csrc/include
    python3 csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a4w4_bpreshuffle \\
        --llvm-bin /path/to/pin-toolchain/bin --opus-include /path/to/csrc/include
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from typing import NamedTuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_OPUS_GEMM_DIR = os.path.dirname(_HERE)  # csrc/opus_gemm
_CSRC_DIR = os.path.dirname(_OPUS_GEMM_DIR)  # csrc
_REPO_ROOT = os.path.dirname(_CSRC_DIR)

# opus_gemm_common / codegen.* are imported the same way gen_instances.py does.
sys.path.insert(0, _OPUS_GEMM_DIR)
sys.path.insert(0, _REPO_ROOT)

from codegen.gen_instances_gfx1250 import (
    KARGS_NAME_MAP,
    KERNEL_FUNC_MAP,
    TRAITS_NAME_MAP,
    co_traits_args,
)
from opus_gemm_a8w8_blockscale_grouped_common import (
    a8w8_blockscale_grouped_kids_declared,
)

# The _declared_ table, not the filtered one: opus_gemm_common drops entries
# whose .co is not on disk (so nothing downstream can register an unlaunchable
# kid), and this script exists to create exactly those files.
from opus_gemm_common import (
    A4W4_BPRESHUFFLE_FP16_SUFFIX,
    A4W4_CO_PIPELINE_HEADER,
    A8W8_MXFP8_KARGS_BYTES,
    A16W16_4WAVE_FP32_SUFFIX,
    a4w4_bpreshuffle_co_kernels_declared,
    a4w4_bpreshuffle_co_traits_args,
    a4w4_co_kernels_declared,
    a4w4_co_traits_args,
    a8w8_mxfp8_bpreshuffle_co_kernels_declared,
    a8w8_mxfp8_co_images,
    a8w8_mxfp8_co_kernels_declared,
    a8w8_mxfp8_co_traits_args,
    a16w16_4wave_co_images,
    a16w16_co_kernels_declared,
    co_source_sha256,
    gfx950_co_kernels_declared,
    gfx950_mxfp8_co_kernels_declared,
    gfx1250_4wave_co_kernels_declared,
    mxfp8_direction,
)
from opus_gemm_grouped_common import (
    a4w4_grouped_kids_declared,
    a16w16_grouped_kids_declared,
)

from aiter_worker_limits import (
    JOBS_CLI_HELP,
    adopt_legacy_max_jobs,
    get_worker_count_for,
)

# Every pre-compiled family and the pipeline header each one's device body
# lives in. The rest of the stub (traits/kargs/body names) comes from the
# codegen maps, so a new family is one row here plus one row there.
_PIPELINE_HEADERS = {
    "a16w16_4wave_co": "opus_gemm_pipeline_a16w16_4wave_compute_gfx1250.cuh",
    "a16w16_4wave_wl_co": "opus_gemm_pipeline_a16w16_4wave_wl_gfx1250.cuh",
    "a16w16_4wave_wlr_co": "opus_gemm_pipeline_a16w16_4wave_wlr_gfx1250.cuh",
}

# Stub TU. Mirrors the standalone kernel's own stub: the host pass gets an empty
# body (so hipcc's two-pass compile has a definition on both sides) and only the
# device pass pulls in the pipeline.
#
# The attributes live HERE, on the extern "C" wrapper, not on the __device__
# body -- they describe the kernel entry point. extern "C" is what makes the
# symbol name predictable enough to equal the filename.
#
# Both architectures and the gfx950 short entry use the same kernel wrapper.
_KERNEL_TEMPLATE = """extern "C" __global__ __launch_bounds__({lb_threads}, {lb_waves})
{attributes}void {symbol}({kargs_name} kargs)
{{
#ifdef __HIP_DEVICE_COMPILE__
    {body_func}<{body_args}>(kargs);
#else
    (void)kargs;
#endif
}}
"""

# __cluster_dims__ is defined by hip_minimal only under __gfx1250__, i.e. only
# on the device pass; define it for the host pass too.
_STUB_TEMPLATE = """// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated by csrc/opus_gemm/gen_co/build_co.py. Do not edit or commit.
// strict has its own compiler macro/ELF target, but shares the BF16 layouts.
// Alias only the source-layout guard; the real device target remains strict.
#if defined(__gfx1250_strict__) && !defined(__gfx1250__)
#define __gfx1250__ 1
#endif
#include "gfx1250/opus_gemm_traits_a16w16_gfx1250.cuh"

#ifdef __HIP_DEVICE_COMPILE__
#include "gfx1250/{pipeline_header}"
#endif

#ifndef __cluster_dims__
#define __cluster_dims__(...) __attribute__((cluster_dims(__VA_ARGS__)))
#endif

// amdgpu_num_vgpr is a device-side codegen directive; asking for it on the host
// pass only earns an "attribute ignored" diagnostic.
#if defined(__HIP_DEVICE_COMPILE__) && {want_num_vgpr}
#define OPUS_CO_NUM_VGPR __attribute__((amdgpu_num_vgpr({num_vgpr})))
#else
#define OPUS_CO_NUM_VGPR
#endif

using CoTraits = {traits_name}<{traits_args}>;

""" + _KERNEL_TEMPLATE

_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def _run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, text=True, **kw)


def _compile(args, llvm_bin, device_flags, source, output, extra):
    # Preserve the existing flags before the includes for each architecture.
    entry_flags = (
        ["-DOPUS_ENABLE_RUNTIME_QUERY=0"]
        if args.offload_arch == "gfx950"
        else ["-Werror=ignored-attributes"]
    )
    env = dict(os.environ)
    if llvm_bin:
        env["HIP_CLANG_PATH"] = llvm_bin
    proc = _run(
        [
            *shlex.split(args.hipcc),
            "-x",
            "hip",
            f"--offload-arch={args.offload_arch}",
            "-std=c++20",
            "-O3",
            # Keep HIP's implicit runtime wrapper and hidden kernargs disabled.
            "-D__HIPCC_RTC__",
            *entry_flags,
            f"-I{_CSRC_DIR}/include",
            f"-I{_OPUS_GEMM_DIR}/include",
            *device_flags,
            *extra,
            "-o",
            output,
            source,
        ],
        env=env,
    )
    if proc.stderr.strip():
        sys.stderr.write(proc.stderr)


def _tool(llvm_bin, name):
    """Resolve an LLVM tool, preferring the selected toolchain so the metadata
    reader and the disassembler are the same version as the compiler -- a older
    llvm-objdump cannot decode gfx1250's newer opcodes."""
    if llvm_bin:
        cand = os.path.join(llvm_bin, name)
        if os.path.exists(cand):
            return cand
    found = shutil.which(name)
    if found:
        return found
    raise SystemExit(f"build_co: cannot find {name} (pass --llvm-bin)")


def _unbundle_if_needed(path, llvm_bin, arch):
    """--genco may emit a clang offload bundle; AiterAsmKernelFast hands the
    bytes straight to __hipRegisterFatBinary and needs a bare amdhsa ELF."""
    with open(path, "rb") as f:
        head = f.read(len(_BUNDLE_MAGIC))
    if head != _BUNDLE_MAGIC:
        return False
    bundler = _tool(llvm_bin, "clang-offload-bundler")
    tmp = path + ".unbundled"
    _run(
        [
            bundler,
            "--unbundle",
            "--type=o",
            f"--targets=hipv4-amdgcn-amd-amdhsa--{arch}",
            f"--input={path}",
            f"--output={tmp}",
        ]
    )
    os.replace(tmp, path)
    return True


def _elf_target_metadata(path, offload_arch):
    """Validate the real ELF processor identity, not an output-folder label."""
    with open(path, "rb") as stream:
        header = stream.read(64)
    if len(header) < 64 or header[:6] != b"\x7fELF\x02\x01":
        raise SystemExit(f"build_co: {path} is not a bare little-endian ELF64")
    machine = int.from_bytes(header[18:20], "little")
    flags = int.from_bytes(header[48:52], "little")
    processor = flags & 0xFF
    expected = {"gfx950": 0x4F, "gfx1250": 0x49, "gfx1250-strict": 0xEB}[offload_arch]
    if machine != 224 or processor != expected:
        raise SystemExit(
            f"build_co: {path} target mismatch: machine={machine}, "
            f"processor=0x{processor:02x}, expected {offload_arch}/0x{expected:02x}"
        )
    return {
        "offload_arch": offload_arch,
        "elf_machine": machine,
        "elf_flags": flags,
        "elf_processor_id": processor,
    }


def _device_link_metadata(readelf, path):
    symbols = _run([readelf, "--symbols", path]).stdout
    undefined = re.findall(
        r"^[ \t]*\d+:[^\n]*[ \t]UND[ \t]+(\S[^\n]*)$", symbols, re.MULTILINE
    )
    if undefined:
        raise SystemExit(f"build_co: {path} has unresolved device symbols: {undefined}")
    return {"undefined_symbols": []}


def _kernel_metadata(readelf, path, symbol, extra_keys=(), *, expected_symbols=None):
    """Pull (.vgpr_count, .sgpr_count, .group_segment_fixed_size,
    .kernarg_segment_size) for `symbol` out of the AMDGPU note."""
    out = _run([readelf, "--notes", path]).stdout
    names = re.findall(r"^\s*\.name:\s*(\S+)\s*$", out, re.MULTILINE)
    expected = list(expected_symbols or (symbol,))
    if len(names) != len(expected) or set(names) != set(expected):
        raise SystemExit(
            f"build_co: {os.path.basename(path)} should contain kernels "
            f"{expected!r}, found {names!r}"
        )
    # Kernel records start at indentation two; argument records are nested.
    if len(names) > 1:
        out = next(
            block
            for block in re.split(r"(?m)^  - (?=\.)", out)[1:]
            if re.search(rf"^\s*\.name:\s*{re.escape(symbol)}\s*$", block, re.MULTILINE)
        )
    fields = {}
    for key in (
        "vgpr_count",
        "sgpr_count",
        "vgpr_spill_count",
        "sgpr_spill_count",
        "group_segment_fixed_size",
        "kernarg_segment_size",
    ) + extra_keys:
        m = re.search(rf"^\s*(?:-\s*)?\.{key}:\s*(\d+)\s*$", out, re.MULTILINE)
        if m is None:
            raise SystemExit(f"build_co: .{key} missing from {path} metadata")
        fields[key] = int(m.group(1))
    return fields


_GFX950_STUB_TEMPLATE = """// Auto-generated by gen_co/build_co.py for gfx950.
#include "gfx950/{traits_header}"

#ifdef __HIP_DEVICE_COMPILE__
#include "gfx950/{pipeline_header}"
#endif

using CoTraits = {traits_type};

""" + _KERNEL_TEMPLATE


def _check_gfx950_pin(
    entry, path, llvm_bin, *, fail_on_spill=False, expected_symbols=None
):
    fields = _kernel_metadata(
        _tool(llvm_bin, "llvm-readelf"),
        path,
        entry["symbol"],
        ("agpr_count", "private_segment_fixed_size"),
        expected_symbols=expected_symbols,
    )
    if any(
        fields[key]
        for key in (
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
        )
    ):
        message = f"register spill/scratch for {entry['symbol']}: {fields}"
        if fail_on_spill:
            raise ValueError(message)
        print(f"[build_co] warning: {message}", file=sys.stderr)
    mask = entry.get("pin_mask", 0)
    if not mask:
        return fields
    asm = _run(
        [
            _tool(llvm_bin, "llvm-objdump"),
            "-d",
            "--mcpu=gfx950",
            f"--disassemble-symbols={entry['symbol']}",
            path,
        ]
    ).stdout
    if mxfp8_direction(entry):
        # NT / NN / TT / TN pin A / B anywhere in the AGPRs, loaded by plain or TR8 reads:
        # every MFMA A / B operand must be an AGPR range that an LDS read filled.
        reads = {
            reg
            for first, last in re.findall(r"\bds_read\w*\s+a\[(\d+):(\d+)\]", asm)
            for reg in range(int(first), int(last) + 1)
        }
        mmas = [
            re.split(r",\s*", line.split("//", 1)[0].strip().split(None, 1)[1])
            for line in asm.splitlines()
            if "v_mfma_scale_" in line
        ]
        if not mmas:
            raise ValueError("pin A/B: no MFMA instructions")
        for bit, index, operand in ((1, 1, "A"), (2, 2, "B")):
            if not mask & bit:
                continue
            for op in mmas:
                match = re.fullmatch(r"a\[(\d+):(\d+)\]", op[index])
                if match is None:
                    raise ValueError(f"pin {operand}: MFMA operand is not in AGPRs")
                first, last = map(int, match.groups())
                if not set(range(first, last + 1)).issubset(reads):
                    raise ValueError(
                        f"pin {operand}: MFMA AGPRs were not loaded from LDS"
                    )
    else:
        reads = {int(x) for x in re.findall(r"ds_read_b128\s+a\[(\d+):", asm)}
        bm, bn, bk = entry["tile"]
        wm, wn = entry["wave_layout"]
        a_regs = bm // (wm * 16) * (bk // 128) * 8
        b_regs = bn // (wn * 16) * 8
        for bit, first, size in ((1, 0, a_regs), (2, 64, b_regs)):
            if mask & bit and not set(range(first, first + size, 4)).issubset(reads):
                raise ValueError(
                    f"pin mask {mask}: LDS reads did not reach AGPR range {first}:{first + size}"
                )
    if mask & 4:
        mmas = [
            line.split("//", 1)[0].strip().split(None, 1)[1].split(", ")
            for line in asm.splitlines()
            if "v_mfma_scale_" in line
        ]
        seen = set()
        if not mmas:
            raise ValueError("pin C: no MFMA instructions")
        for op in mmas:
            # The first write may share a zero accumulator from initialization.
            # Subsequent updates must keep each C/D fragment in place.
            if not op[0].startswith("a[") or (op[0] in seen and op[0] != op[3]):
                raise ValueError("pin C: MFMA C/D are not the same AGPRs")
            seen.add(op[0])
    return fields


def build_one_gfx950(entry, args, llvm_bin, workdir):
    symbol = entry["symbol"]
    output = os.path.join(args.out_dir, entry["image"])
    staged = os.path.join(workdir, entry["image"])
    device_flags = list(entry["device_flags"]) + list(args.device_flag)
    if entry.get("pin_variant"):
        device_flags += ["-Werror=unknown-attributes", "-Werror=ignored-attributes"]
    try:
        stub_path = os.path.join(workdir, entry["name"] + ".hip")
        traits = entry["traits"]
        traits_type = traits["name"] + "<" + ", ".join(traits["args"]) + ">"
        with open(stub_path, "w") as stream:
            stream.write(
                _GFX950_STUB_TEMPLATE.format(
                    traits_header=entry.get(
                        "traits_header",
                        entry["pipeline_header"].replace("_pipeline_", "_traits_", 1),
                    ),
                    pipeline_header=entry["pipeline_header"],
                    traits_type=traits_type,
                    attributes="",
                    kargs_name="opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950",
                    body_func=entry["body_func"],
                    body_args=", ".join(entry["body_args"]),
                    symbol=symbol,
                    lb_threads=entry["launch_bounds"][0],
                    lb_waves=entry["launch_bounds"][1],
                )
            )
            if entry.get("short_symbol"):
                publication = (
                    "CoTraits::PUBLISH_M"
                    if entry["pipeline"] == "prefetch_b_vgpr_overlap"
                    else "-1"
                )
                stream.write(
                    "\nusing ShortCoTraits = opus_gemm_bpreshuffle_b_short_traits<CoTraits>;\n"
                    + _KERNEL_TEMPLATE.format(
                        attributes="",
                        kargs_name="opus_gemm_blockscale_mxscale_bpreshuffle_kargs_gfx950",
                        body_func="opus_gemm_prefetch_b_vgpr_detail::bulk_panel_body",
                        body_args=f"ShortCoTraits, {publication}, true",
                        symbol=entry["short_symbol"],
                        lb_threads=entry["launch_bounds"][0],
                        lb_waves=entry["launch_bounds"][1],
                    )
                )
        print(f"[build_co] compiling {entry['image']}", flush=True)
        _compile(args, llvm_bin, device_flags, stub_path, staged, ["--genco"])
        _unbundle_if_needed(staged, llvm_bin, args.offload_arch)
        image = staged
        symbols = (
            (symbol, entry["short_symbol"]) if entry.get("short_symbol") else (symbol,)
        )
        resources = _check_gfx950_pin(
            entry,
            image,
            llvm_bin,
            fail_on_spill=args.fail_on_spill,
            expected_symbols=symbols,
        )
        if entry.get("short_symbol"):
            resources["short_kernel"] = _check_gfx950_pin(
                {**entry, "symbol": entry["short_symbol"]},
                image,
                llvm_bin,
                fail_on_spill=args.fail_on_spill,
                expected_symbols=symbols,
            )
            if resources["short_kernel"]["kernarg_segment_size"] != 96:
                raise ValueError(
                    f"gfx950 kid {entry['kid']} short loop requires a 96-byte kernel ABI"
                )
        if resources["kernarg_segment_size"] != 96:
            raise ValueError(f"gfx950 kid {entry['kid']} requires a 96-byte kernel ABI")
        target = _elf_target_metadata(image, args.offload_arch)
        linked = _device_link_metadata(_tool(llvm_bin, "llvm-readelf"), image)
        with open(image, "rb") as stream:
            checksum = hashlib.sha256(stream.read()).hexdigest()
        os.replace(staged, output)
        record = {
            "kid": entry["kid"],
            "name": entry["name"],
            "image": entry["image"],
            "symbol": symbol,
            "status": "ready",
            "device_flags": device_flags,
            "co_sha256": checksum,
            **target,
            **linked,
            **resources,
        }
        return record
    except subprocess.CalledProcessError as error:
        diagnostics = (error.stdout or "") + (error.stderr or "")
        sys.stderr.write(diagnostics)
        if not entry.get("pin_variant"):
            raise SystemExit(
                f"build_co: compilation failed for gfx950 kid {entry['kid']}"
            ) from error
        return {
            "kid": entry["kid"],
            "status": "rejected",
            "reason": diagnostics.strip(),
        }
    except ValueError as error:
        return {"kid": entry["kid"], "status": "rejected", "reason": str(error)}


def _expected_lds(k, no_pad=False):
    """Mirror of the traits LDS formula (kLdsTotalBytes).

    Including the 1-WG/CU pad: a tile whose A/B segments fit twice in the
    320 KB budget is padded past 160 KB so a second workgroup cannot co-reside.
    Keep this in step with LDS_BYTES in the traits -- the check below compares
    the two and is the reason the drift was caught rather than shipped.

    ``no_pad`` mirrors -DOPUS_CO_NO_1WG_PAD, the debug switch that puts the
    padded variants back at 2 WG/CU.
    """
    pitch = k.B_K + 16 // 2  # + PAD_ELEMS for bf16
    seg = k.num_slots * (k.B_M + k.B_N) * pitch * 2
    half = 160 * 1024
    if no_pad:
        return seg
    return (half + 1024) if seg <= half else seg


# A WMMA destination prints as the ENCODED register plus a comment holding the
# physical one the pin produced:
#     v_wmma_f32_16x16x32_bf16 v[0:7] /*v[256:263]*/, ...
# The comment is the number that matters; without a pin there is no comment and
# the encoded operand is the physical register.
_WMMA_DST = re.compile(r"v_wmma\S*\s+v\[(\d+):\d+\]\s*(?:/\*v\[(\d+):)?")


def _asm_stats(text, prefix):
    """The numbers that used to be enforced by --min-vgpr, now RECORDED instead
    of judged: with several VGPR budgets in the table there is no single
    threshold that means "the pin was honoured". Compare them across builds.

    va_vdst(0) counts the full VALU->VMEM drains the pinning exists to avoid
    (21 in the pinned reference, 160 unpinned); wmma_dst_hi says whether the
    accumulators actually landed in the high register file (768/768 pinned,
    0/768 unpinned).
    """
    lines = text.splitlines()
    hi = total = 0
    for ln in lines:
        m = _WMMA_DST.search(ln)
        if not m:
            continue
        total += 1
        dst = int(m.group(2) or m.group(1))
        if 256 <= dst <= 1023:
            hi += 1
    return {
        f"{prefix}lines": len(lines),
        f"{prefix}va_vdst0": sum(1 for ln in lines if "va_vdst(0)" in ln),
        f"{prefix}wmma": total,
        f"{prefix}wmma_dst_hi": hi,
    }


def _check_wmma_placement(text, k, flags):
    """Reject a named storage build that still computes WMMA results elsewhere."""
    is_wlr = k.kernel_tag == "a16w16_4wave_wlr_co"
    tile_m, tile_n = k.co_wave_layout
    exp_m = k.B_M // (16 * tile_m)
    exp_n = k.B_N // (16 * tile_n)
    num_acc = exp_m * exp_n
    base = _integer_macro(flags, "OPUS_ACC_VGPR_BASE", 256) if is_wlr else 256
    allowed = {base + 8 * i for i in range(num_acc)}
    if is_wlr and _integer_macro(flags, "OPUS_C_BF16F32", 0):
        exp_n_sub = 4 if exp_n % 4 == 0 else 2 if exp_n % 2 == 0 else 1
        exp_k = _integer_macro(flags, "OPUS_EXP_K_HALF", k.B_K // 64)
        c_base = base + num_acc * 8 + 2 * exp_n_sub * exp_k * 8
        allowed |= {c_base + 4 * i for i in range(num_acc)}
    destinations = [int(m.group(2) or m.group(1)) for m in _WMMA_DST.finditer(text)]
    bad = sorted(set(destinations) - allowed)
    if not destinations or bad:
        raise SystemExit(
            f"build_co: WMMA destination pin lost for {k.name}: "
            f"{len(destinations)} WMMAs, unexpected physical destinations {bad}"
        )
    return {"wmma_placement_checked": True, "wmma_dst_in_named_bank": len(destinations)}


def _named_register_stats(text, require_pin=True, expected_tuples=None):
    """Verify named reads AND writes for every expected physical tuple."""
    names = dict(
        re.findall(
            r'^\s*!(\d+)\s*=\s*!\{!"(v(?:\d+|\[\d+:\d+\]))"\}', text, re.MULTILINE
        )
    )
    read_ids = re.findall(
        r"\bcall\b[^\n]*@llvm\.read_register\.[^\n]*?metadata !(\d+)", text
    )
    write_ids = re.findall(
        r"\bcall\b[^\n]*@llvm\.write_register\.[^\n]*?metadata !(\d+)", text
    )
    read_tuples = {names[i] for i in read_ids if i in names}
    write_tuples = {names[i] for i in write_ids if i in names}
    tuples = sorted(read_tuples | write_tuples)
    required = set(expected_tuples or tuples)
    missing_reads = required - read_tuples
    missing_writes = required - write_tuples
    if require_pin and (not required or missing_reads or missing_writes):
        raise SystemExit(
            "build_co: named VGPR pinning missing from device IR "
            f"(missing reads={sorted(missing_reads)}, missing writes={sorted(missing_writes)})"
        )
    return {
        "pinning_mode": "named-register" if require_pin else "unpinned-control",
        "ir_read_register": len(read_ids),
        "ir_write_register": len(write_ids),
        "named_vgpr_tuples": tuples,
    }


def _integer_macro(flags, name, default):
    """Resolve supported command-line integer defines in preprocessor order.

    Reject expressions rather than guess: misreading a zero-valued NO_PIN define
    must not disable the mandatory named-register evidence check.
    """
    value = default
    for flag in flags:
        if flag == f"-U{name}":
            value = default
        elif flag == f"-D{name}":
            value = 1
        elif flag.startswith(f"-D{name}="):
            literal = flag.split("=", 1)[1].strip()
            if literal in ("false", "true"):
                value = int(literal == "true")
                continue
            number = re.fullmatch(
                r"(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)([uUlL]*)", literal
            )
            if not number:
                raise SystemExit(
                    f"build_co: {name} must be an integer literal, got {literal!r}"
                )
            digits = number.group(1)
            base = (
                16
                if digits.lower().startswith("0x")
                else 8 if digits.startswith("0") else 10
            )
            value = int(digits, base)
    return value


def _no_pin(flags):
    return bool(_integer_macro(flags, "OPUS_NO_PIN", 0))


def _expected_named_tuples(k, flags):
    """Mirror the CO pipelines' accumulator/B/A fragment tuple placement.

    Keep this check at fragment granularity: a lone unrelated named local must
    not let a kernel whose accumulator or prefetch pin vanished ship silently.
    """
    is_wlr = k.kernel_tag == "a16w16_4wave_wlr_co"
    tile_m, tile_n = k.co_wave_layout
    exp_m = k.B_M // (16 * tile_m)
    exp_n = k.B_N // (16 * tile_n)
    exp_n_sub = 4 if exp_n % 4 == 0 else 2 if exp_n % 2 == 0 else 1
    exp_k = _integer_macro(flags, "OPUS_EXP_K_HALF", k.B_K // 64) if is_wlr else 2
    halves = k.B_K // (32 * exp_k)
    num_acc = exp_m * exp_n
    acc_base = _integer_macro(flags, "OPUS_ACC_VGPR_BASE", 256) if is_wlr else 256
    b_base = acc_base + num_acc * 8
    b_frags = exp_n_sub * exp_k
    a_base = b_base + 2 * b_frags * 8
    pin_a = is_wlr and _integer_macro(flags, "OPUS_PIN_A", 1)
    pin_c = is_wlr and _integer_macro(flags, "OPUS_C_BF16F32", 0)
    if pin_a and pin_c:
        raise SystemExit("build_co: named A and bf16 C banks overlap; disable one")

    def bank(base, width, count):
        return {
            f"v[{base + i * width}:{base + (i + 1) * width - 1}]" for i in range(count)
        }

    tuples = bank(acc_base, 8, num_acc) | bank(b_base, 8, 2 * b_frags)
    if pin_a:
        tuples |= bank(a_base, 8, halves * exp_m * exp_k)
    if pin_c:
        tuples |= bank(a_base, 4, num_acc)
    return tuples


def build_one(k, args, llvm_bin, workdir):
    symbol = k.name
    no_pad = "-DOPUS_CO_NO_1WG_PAD" in args.device_flag
    stub_path = os.path.join(workdir, f"{symbol}.cc")
    with open(stub_path, "w") as f:
        f.write(
            _STUB_TEMPLATE.format(
                pipeline_header=_PIPELINE_HEADERS[k.kernel_tag],
                traits_name=TRAITS_NAME_MAP[k.kernel_tag],
                traits_args=co_traits_args(k),
                kargs_name=KARGS_NAME_MAP[k.kernel_tag],
                body_func=KERNEL_FUNC_MAP[k.kernel_tag],
                body_args="CoTraits",
                symbol=symbol,
                lb_threads=k.BLOCK_SIZE,
                lb_waves=k.co_min_waves_per_eu,
                attributes=(
                    "OPUS_CO_NUM_VGPR\n"
                    f"__cluster_dims__({k.cluster_wg_m}, {k.cluster_wg_n}, 1)\n"
                ),
                want_num_vgpr=1 if k.co_num_vgpr else 0,
                num_vgpr=k.co_num_vgpr or 0,
            )
        )

    out_path = os.path.join(args.out_dir, f"{symbol}.co")
    device_flags = list(k.co_device_flags) + list(args.device_flag)
    if args.offload_arch == "gfx1250-strict" and "-nogpulib" not in device_flags:
        # These standalone BF16 kernels use only lowered instructions, not OCML
        # or OCKL. Installed ROCm SDKs need not ship isa_version_1250s bitcode.
        # Keep the real strict CPU/ELF identity; verify no undefined symbols below.
        device_flags.append("-nogpulib")

    def run_compile(extra, out, what):
        try:
            _compile(args, llvm_bin, device_flags, stub_path, out, extra)
        except subprocess.CalledProcessError as error:
            sys.stderr.write((error.stdout or "") + (error.stderr or ""))
            raise SystemExit(f"build_co: hipcc failed for {symbol} ({what})") from None

    print(f"[build_co] compiling {symbol}")
    run_compile(["--genco"], out_path, "genco")

    unbundled = _unbundle_if_needed(out_path, llvm_bin, args.offload_arch)

    readelf = _tool(llvm_bin, "llvm-readelf")
    md = _kernel_metadata(readelf, out_path, symbol)
    target_md = _elf_target_metadata(out_path, args.offload_arch)
    target_md.update(_device_link_metadata(readelf, out_path))

    # ABI/LDS/target/link and actual WMMA placement are hard checks. Spill
    # policy remains explicit via --fail-on-spill; other ISA metrics are recorded.
    want_lds = _expected_lds(k, no_pad)
    if md["kernarg_segment_size"] != 64:
        raise SystemExit(
            f"build_co: {symbol} kernarg mismatch: .co says "
            f"{md['kernarg_segment_size']}, host ABI requires 64"
        )
    if md["group_segment_fixed_size"] != want_lds:
        raise SystemExit(
            f"build_co: {symbol} LDS mismatch: .co says "
            f"{md['group_segment_fixed_size']}, traits say {want_lds}"
        )
    if md["vgpr_spill_count"] or md["sgpr_spill_count"]:
        msg = (
            f"{symbol} spills (vgpr={md['vgpr_spill_count']}, "
            f"sgpr={md['sgpr_spill_count']})"
        )
        if args.fail_on_spill:
            raise SystemExit(f"build_co: {msg} and --fail-on-spill is set")
        # Expected at the tighter VGPR budgets, so a warning: the counts are in
        # build_info.json for whoever is sweeping them.
        print(f"[build_co]   WARNING: {msg}", file=sys.stderr)

    with open(out_path, "rb") as f:
        co_sha256 = hashlib.sha256(f.read()).hexdigest()
    info = {
        "symbol": symbol,
        "co_sha256": co_sha256,
        "kid": next(
            kid for kid, v in gfx1250_4wave_co_kernels_declared.items() if v is k
        ),
        "tile": [k.B_M, k.B_N, k.B_K],
        "cluster": [k.cluster_wg_m, k.cluster_wg_n],
        "num_slots": k.num_slots,
        "launch_bounds": [k.BLOCK_SIZE, k.co_min_waves_per_eu],
        "num_vgpr_requested": k.co_num_vgpr,
        "device_flags": device_flags,
        "traits_args": co_traits_args(k),
        **target_md,
        **md,
    }

    # Always verify the new lowering, even when debug listings are disabled.
    # Keeping IR next to the ISA also makes the physical tuple requests auditable.
    asm_dir = os.path.join(args.out_dir, "asm")
    if not args.no_asm:
        os.makedirs(asm_dir, exist_ok=True)
    ir_path = os.path.join(workdir if args.no_asm else asm_dir, f"{symbol}.ll")
    run_compile(["-S", "--cuda-device-only", "-emit-llvm"], ir_path, "device IR")
    with open(ir_path) as f:
        info.update(
            _named_register_stats(
                f.read(),
                require_pin=not _no_pin(device_flags),
                expected_tuples=(
                    None
                    if _no_pin(device_flags)
                    else _expected_named_tuples(k, device_flags)
                ),
            )
        )

    # Check the actual ELF even when --no-asm disables debug file retention.
    objdump = _tool(llvm_bin, "llvm-objdump")
    dis = _run([objdump, "-d", f"--mcpu={args.offload_arch}", out_path]).stdout
    info.update(_asm_stats(dis, "dis_"))
    if not _no_pin(device_flags):
        info.update(_check_wmma_placement(dis, k, device_flags))

    if not args.no_asm:
        # (1) the compiler's own listing: .amdhsa_* directives, waitcnt and
        # register-allocation comments. Same flags, same clang, so it describes
        # the .co next to it -- but it IS a second compilation.
        s_path = os.path.join(asm_dir, f"{symbol}.s")
        run_compile(["-S", "--cuda-device-only"], s_path, "-S")
        # (2) the disassembly of the artifact that actually ships. When (1) and
        # (2) disagree, this one is the truth.
        dis_path = os.path.join(asm_dir, f"{symbol}.dis")
        with open(dis_path, "w") as f:
            f.write(dis)
        info["asm"] = {
            "ll": os.path.relpath(ir_path, args.out_dir),
            "s": os.path.relpath(s_path, args.out_dir),
            "dis": os.path.relpath(dis_path, args.out_dir),
        }
        # Both, because they count different things: the listing carries the
        # directives and scheduling comments (and is what the historical
        # 6463-line / 21 va_vdst(0) / 768 WMMA reference numbers came from),
        # while the disassembly is the artifact that actually ships.
        with open(s_path) as f:
            info.update(_asm_stats(f.read(), "asm_"))

    print(
        f"[build_co]   {symbol}: VGPR={md['vgpr_count']} SGPR={md['sgpr_count']} "
        f"LDS={md['group_segment_fixed_size']} kernarg={md['kernarg_segment_size']} "
        f"{'(unbundled)' if unbundled else '(bare ELF)'}"
    )
    return info


# Device-only clang++ flags of every gfx950 a4w4 entry (build_one_a4w4, recorded in build_info.json).
_A4W4_FLAGS = ["--cuda-device-only", "-D__HIPCC_RTC__", "-O3", "-std=c++17"]


class A4W4Family(NamedTuple):
    """What differs between the gfx950 a4w4 .co families (one per input layout)."""

    kids_declared: dict  # kid -> instance, with or without an image on disk
    traits_args: Callable  # instance -> template arguments of its traits
    kernarg_bytes: int  # sizeof of the pipeline's kargs struct
    # Pipeline header build_info.json records the source hash of (None: not recorded).
    hashed_header: str | None
    # The images of every kid: (symbol suffix, traits arguments appended).
    images: tuple = (("", ""),)


A4W4_FAMILIES = {
    # sizeof(opus_gemm_mxfp4_kargs_gfx950).
    "a4w4": A4W4Family(
        a4w4_co_kernels_declared, a4w4_co_traits_args, 128, A4W4_CO_PIPELINE_HEADER
    ),
    # sizeof(opus_gemm_mxfp4_bpreshuffle_kargs_gfx950).
    # Every kid twice: bf16 output and fp16 output.
    "a4w4_bpreshuffle": A4W4Family(
        a4w4_bpreshuffle_co_kernels_declared,
        a4w4_bpreshuffle_co_traits_args,
        136,
        None,
        (("", ""), (A4W4_BPRESHUFFLE_FP16_SUFFIX, ", opus::fp16_t")),
    ),
}

_A4W4_STUB_TEMPLATE = """// generated by build_co.py -- do not edit
#include <opus/hip_minimal.hpp>
#include "{pipeline_header}"
extern "C" __global__ __launch_bounds__({lb_threads}, {lb_waves}) void {symbol}({kargs_name} kargs) {{
    {body_func}<{traits_name}<{traits_args}>>(kargs);
}}
"""


def build_one_a4w4(job, args, llvm_bin, workdir):
    """Build one gfx950 a4w4 / a4w4_bpreshuffle image: device-only clang++ on the pin toolchain."""
    from codegen import gen_instances_gfx950 as gfx950

    family = A4W4_FAMILIES[args.family]
    k, (suffix, extra_traits) = job
    traits_args = family.traits_args(k) + extra_traits

    symbol = k.name + suffix
    stub_path = os.path.join(workdir, f"{symbol}.cc")
    with open(stub_path, "w") as f:
        f.write(
            _A4W4_STUB_TEMPLATE.format(
                pipeline_header=gfx950.PIPELINE_HEADER_MAP[k.kernel_tag],
                lb_threads=k.BLOCK_SIZE,
                lb_waves=k.co_min_waves_per_eu,
                symbol=symbol,
                kargs_name=gfx950.KARGS_NAME_MAP[k.kernel_tag],
                body_func=gfx950.KERNEL_FUNC_MAP[k.kernel_tag],
                traits_name=gfx950.TRAITS_NAME_MAP[k.kernel_tag],
                traits_args=traits_args,
            )
        )
    out_path = os.path.join(args.out_dir, f"{symbol}.co")
    device_flags = list(k.co_device_flags) + list(args.device_flag)
    include = os.path.join(_OPUS_GEMM_DIR, "include")
    cmd = [
        _tool(llvm_bin, "clang++"),
        "-x",
        "hip",
        stub_path,
        "--offload-arch=gfx950",
        *_A4W4_FLAGS,
        # Reproducible: the default CUID derives from the (temporary) path.
        f"-cuid={symbol}",
        f"-I{include}",
        f"-I{os.path.join(include, 'gfx950')}",
        f"-I{args.opus_include}",
        *device_flags,
        "-o",
        out_path,
    ]
    print(f"[build_co] compiling {symbol}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"build_co: clang++ failed for {symbol}")
    unbundled = _unbundle_if_needed(out_path, llvm_bin, "gfx950")
    readelf = _tool(llvm_bin, "llvm-readelf")
    md = _kernel_metadata(readelf, out_path, symbol)
    target_md = _elf_target_metadata(out_path, "gfx950")
    target_md.update(_device_link_metadata(readelf, out_path))
    if md["kernarg_segment_size"] != family.kernarg_bytes:
        raise SystemExit(
            f"build_co: {symbol} kernarg mismatch: .co says "
            f"{md['kernarg_segment_size']}, host ABI requires {family.kernarg_bytes}"
        )
    if md["vgpr_spill_count"]:
        msg = f"{symbol} spills {md['vgpr_spill_count']} VGPRs"
        if args.fail_on_spill:
            raise SystemExit(f"build_co: {msg} and --fail-on-spill is set")
        print(f"[build_co]   WARNING: {msg}", file=sys.stderr)
    with open(out_path, "rb") as f:
        co_sha256 = hashlib.sha256(f.read()).hexdigest()
    if not args.no_asm:
        asm_dir = os.path.join(args.out_dir, "asm")
        os.makedirs(asm_dir, exist_ok=True)
        objdump = _tool(llvm_bin, "llvm-objdump")
        with open(os.path.join(asm_dir, f"{symbol}.dis"), "w") as f:
            f.write(_run([objdump, "-d", "--mcpu=gfx950", out_path]).stdout)
    print(
        f"[build_co]   {symbol}: VGPR={md['vgpr_count']} SGPR={md['sgpr_count']} "
        f"LDS={md['group_segment_fixed_size']} kernarg={md['kernarg_segment_size']} "
        f"{'(unbundled)' if unbundled else '(bare ELF)'}"
    )
    return {
        "symbol": symbol,
        "status": "ready",
        "co_sha256": co_sha256,
        "kid": next(kid for kid, v in family.kids_declared.items() if v is k),
        "tile": [k.B_M, k.B_N, k.B_K],
        "variant": k.co_variant,
        "launch_bounds": [k.BLOCK_SIZE, k.co_min_waves_per_eu],
        "device_flags": device_flags,
        "traits_args": traits_args,
        **target_md,
        **md,
    }


# gfx950 CO families: their declared manifests (separate kid spaces) and image dirs.
_GFX950_CO_FAMILIES = {
    "a8w8_blockscale_bpreshuffle": gfx950_co_kernels_declared,
    "a8w8_blockscale_mxfp8": gfx950_mxfp8_co_kernels_declared,
}
# --family -> declared kids of the MXFP8 1x32 families.
_A8W8_MXFP8_FAMILIES = {
    "a8w8_mxfp8": a8w8_mxfp8_co_kernels_declared,
    "a8w8_mxfp8_bpreshuffle": a8w8_mxfp8_bpreshuffle_co_kernels_declared,
}
# Device-only clang++ flags of every a8w8_mxfp8 image (recorded in build_info.json).
_A8W8_MXFP8_FLAGS = ["--cuda-device-only", "-D__HIPCC_RTC__", "-O3", "-std=c++17"]

_A8W8_MXFP8_STUB_TEMPLATE = """// generated by build_co.py -- do not edit
#include <opus/hip_minimal.hpp>
#include "{pipeline_header}"
extern "C" __global__ __launch_bounds__({lb_threads}, {lb_waves}) void {symbol}({kargs_name} kargs) {{
    {body_func}<{traits_name}<{traits_args}>>(kargs);
}}
"""


def build_one_a8w8_mxfp8(item, args, llvm_bin, workdir):
    """Build one a8w8_mxfp8 image (kid, layout): device-only clang++ on the pin toolchain."""
    from codegen import gen_instances_gfx950 as gfx950

    kid, k, layout, symbol = item
    traits_args = a8w8_mxfp8_co_traits_args(k, layout)
    stub_path = os.path.join(workdir, f"{symbol}.cc")
    with open(stub_path, "w") as f:
        f.write(
            _A8W8_MXFP8_STUB_TEMPLATE.format(
                pipeline_header=gfx950.PIPELINE_HEADER_MAP[k.kernel_tag],
                lb_threads=k.BLOCK_SIZE,
                lb_waves=k.co_min_waves_per_eu,
                symbol=symbol,
                kargs_name=gfx950.KARGS_NAME_MAP[k.kernel_tag],
                body_func=gfx950.KERNEL_FUNC_MAP[k.kernel_tag],
                traits_name=gfx950.TRAITS_NAME_MAP[k.kernel_tag],
                traits_args=traits_args,
            )
        )
    out_path = os.path.join(args.out_dir, f"{symbol}.co")
    device_flags = list(k.co_device_flags) + list(args.device_flag)
    include = os.path.join(_OPUS_GEMM_DIR, "include")
    cmd = [
        _tool(llvm_bin, "clang++"),
        "-x",
        "hip",
        stub_path,
        "--offload-arch=gfx950",
        *_A8W8_MXFP8_FLAGS,
        # Reproducible: the default CUID derives from the (temporary) path.
        f"-cuid={symbol}",
        f"-I{include}",
        f"-I{os.path.join(include, 'gfx950')}",
        f"-I{os.path.join(_CSRC_DIR, 'include')}",
        *device_flags,
        "-o",
        out_path,
    ]
    print(f"[build_co] compiling {symbol}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + proc.stderr)
        raise SystemExit(f"build_co: clang++ failed for {symbol}")
    unbundled = _unbundle_if_needed(out_path, llvm_bin, "gfx950")
    readelf = _tool(llvm_bin, "llvm-readelf")
    md = _kernel_metadata(readelf, out_path, symbol)
    target_md = _elf_target_metadata(out_path, "gfx950")
    target_md.update(_device_link_metadata(readelf, out_path))
    if md["kernarg_segment_size"] != A8W8_MXFP8_KARGS_BYTES:
        raise SystemExit(
            f"build_co: {symbol} kernarg mismatch: .co says "
            f"{md['kernarg_segment_size']}, host ABI requires {A8W8_MXFP8_KARGS_BYTES}"
        )
    if md["vgpr_spill_count"]:
        msg = f"{symbol} spills {md['vgpr_spill_count']} VGPRs"
        if args.fail_on_spill:
            raise SystemExit(f"build_co: {msg} and --fail-on-spill is set")
        print(f"[build_co]   WARNING: {msg}", file=sys.stderr)
    with open(out_path, "rb") as f:
        co_sha256 = hashlib.sha256(f.read()).hexdigest()
    if not args.no_asm:
        asm_dir = os.path.join(args.out_dir, "asm")
        os.makedirs(asm_dir, exist_ok=True)
        objdump = _tool(llvm_bin, "llvm-objdump")
        with open(os.path.join(asm_dir, f"{symbol}.dis"), "w") as f:
            f.write(_run([objdump, "-d", "--mcpu=gfx950", out_path]).stdout)
    print(
        f"[build_co]   {symbol}: VGPR={md['vgpr_count']} SGPR={md['sgpr_count']} "
        f"LDS={md['group_segment_fixed_size']} kernarg={md['kernarg_segment_size']} "
        f"{'(unbundled)' if unbundled else '(bare ELF)'}"
    )
    return {
        "symbol": symbol,
        "status": "ready",
        "co_sha256": co_sha256,
        "kid": kid,
        "layout": layout,
        "tile": [k.B_M, k.B_N, k.B_K],
        "variant": k.co_variant,
        "launch_bounds": [k.BLOCK_SIZE, k.co_min_waves_per_eu],
        "device_flags": device_flags,
        "traits_args": traits_args,
        **target_md,
        **md,
    }


# ---------------------------------------------------------------------------
# gfx950 grouped GEMM families (--family): one image per kid and layout,
# <name>_<layout>.co, each with its plan kernel <symbol>_plan.
# ---------------------------------------------------------------------------
_M_STUB_TEMPLATE = """// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated by csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a16w16_grouped. Do not edit or commit.
#include "gfx950/opus_gemm_pipeline_a16w16_grouped_gfx950.cuh"

using CoTraits0 = opus_gemm_a16w16_grouped_traits_gfx950<256, {bn}, {b_t}>;
using CoTraits1 = opus_gemm_a16w16_grouped_traits_gfx950<192, {bn}, {b_t}>;
using CoTraits2 = opus_gemm_a16w16_grouped_traits_gfx950<128, {bn}, {b_t}>;

extern "C" __global__ __launch_bounds__(CoTraits0::BLOCK_SIZE, CoTraits0::WG_PER_CU)
void {symbol}(opus_gemm_a16w16_grouped_kargs_gfx950 kargs)
{{
#ifdef __HIP_DEVICE_COMPILE__
    gemm_a16w16_m_grouped_body<CoTraits0, CoTraits1, CoTraits2>(kargs);
#else
    (void)kargs;
#endif
}}
{plan}"""

_K_STUB_TEMPLATE = """// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated by csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a16w16_grouped. Do not edit or commit.
#include "gfx950/opus_gemm_pipeline_a16w16_grouped_gfx950.cuh"

using CoTraits = opus_gemm_a16w16_grouped_traits_gfx950<{bm}, {bn}, {b_t}, {k_grouped}, {c_f32}>;

extern "C" __global__ __launch_bounds__(CoTraits::BLOCK_SIZE, CoTraits::WG_PER_CU)
void {symbol}(opus_gemm_a16w16_grouped_kargs_t<CoTraits> kargs)
{{
#ifdef __HIP_DEVICE_COMPILE__
    gemm_a16w16_k_grouped_body<CoTraits>(kargs);
#else
    (void)kargs;
#endif
}}
{plan}"""

_M_PLAN_TEMPLATE = """
extern "C" __global__ __launch_bounds__(OPUS_M_GROUPED_PLAN_THREADS)
void {symbol}_plan(opus_gemm_a16w16_m_grouped_plan_kargs_gfx950 kargs)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    opus_a16w16_grouped::m_grouped_plan_body(kargs);
#else
    (void)kargs;
#endif
}}
"""

_PLAN_TEMPLATE = """
extern "C" __global__ __launch_bounds__(OPUS_K_GROUPED_PLAN_THREADS)
void {symbol}_plan(opus_gemm_a16w16_k_grouped_plan_kargs_gfx950 kargs)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    opus_a16w16_grouped::k_grouped_plan_body(kargs);
#else
    (void)kargs;
#endif
}}
"""


_A4W4_K_GROUPED_STUB_TEMPLATE = """// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated by csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a4w4_grouped. Do not edit or commit.
#include "gfx950/opus_gemm_pipeline_a4w4_mxfp4_tn_k_grouped_gfx950.cuh"

using CoTraits = opus_gemm_a4w4_mxfp4_tn_k_grouped_traits_gfx950<{bm}, {bn}>;

extern "C" __global__ __launch_bounds__(CoTraits::BLOCK_SIZE, 1)
void {symbol}(opus_gemm_a4w4_k_grouped_kargs_gfx950 kargs)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    gemm_a4w4_mxfp4_tn_k_grouped_body<CoTraits>(kargs);
#else
    (void)kargs;
#endif
}}

// The plan kernel: grouped_layout -> the work-item table.
extern "C" __global__ __launch_bounds__(OPUS_A4W4_K_GROUPED_PLAN_THREADS)
void {symbol}_plan(opus_gemm_a4w4_k_grouped_plan_kargs_gfx950 kargs)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    opus_mxfp4_tn::k_grouped_plan_body(kargs);
#else
    (void)kargs;
#endif
}}
"""


def _cpp_bool(value):
    return "true" if value else "false"


def _a16w16_grouped_stub(job):
    k, layout, symbol = job["k"], job["layout"], job["symbol"]
    k_grouped = k.kind == "k_grouped"
    template = _K_STUB_TEMPLATE if k_grouped else _M_STUB_TEMPLATE
    return template.format(
        bm=k.B_M,
        bn=k.B_N,
        b_t=_cpp_bool(layout != "nt"),
        k_grouped=_cpp_bool(k_grouped),
        c_f32=_cpp_bool(layout.endswith("_f32")),
        symbol=symbol,
        plan=(_PLAN_TEMPLATE if k_grouped else _M_PLAN_TEMPLATE).format(symbol=symbol),
    )


def _a4w4_grouped_stub(job):
    k = job["k"]
    return _A4W4_K_GROUPED_STUB_TEMPLATE.format(
        bm=k.B_M, bn=k.B_N, symbol=job["symbol"]
    )


# The device flags of the MXFP4 NT images (co_kernels_gfx950_a4w4.json), whose schedule the kernel keeps.
_MXFP4_K_GROUPED_FLAGS = ("-ffast-math", "-fno-gpu-rdc", "-Wno-deprecated-attributes")


_MXFP8_GROUPED_STUB_TEMPLATE = """// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated by csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a8w8_blockscale_grouped. Do not edit or commit.
#include "gfx950/opus_gemm_pipeline_a8w8_blockscale_grouped_gfx950.cuh"

using CoTraits = opus_gemm_a8w8_blockscale_grouped_tile_traits<{a_t}, {b_t}, {bm}, {bn}, {k_grouped}, {c_f32}>;

extern "C" __global__ __launch_bounds__(CoTraits::BLOCK_SIZE, 1)
void {symbol}({kargs} kargs)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    {body}<CoTraits>(kargs);
#else
    (void)kargs;
#endif
}}

extern "C" __global__ __launch_bounds__({plan_threads})
void {symbol}_plan({plan_kargs} kargs)
{{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)
    opus_a8w8_bs_grouped::{plan_body}(kargs);
#else
    (void)kargs;
#endif
}}
"""

# The MXFP8 1x128 4-wave pipeline's flags (co_kernels_gfx950_a8w8_blockscale_bpreshuffle.json).
_MXFP8_GROUPED_FLAGS = (
    "-fgpu-flush-denormals-to-zero",
    "-fno-offload-uniform-block",
    "-fno-gpu-rdc",
    "-fvisibility=hidden",
    "-fvisibility-inlines-hidden",
    "-mllvm",
    "--amdgpu-kernarg-preload-count=32",
    "-mllvm",
    "--amdgpu-mfma-vgpr-form",
    "-mllvm",
    "--lsr-drop-solution=1",
    "-mllvm",
    "-enable-post-misched=0",
)


def _cpp_bool(value):
    return "true" if value else "false"


def _a8w8_blockscale_grouped_stub(job):
    k, layout, symbol = job["k"], job["layout"], job["symbol"]
    k_grouped = k.kind == "k_grouped"
    kind = "k" if k_grouped else "m"
    return _MXFP8_GROUPED_STUB_TEMPLATE.format(
        a_t=_cpp_bool(k_grouped),
        b_t=_cpp_bool(layout != "nt"),
        bm=k.B_M,
        bn=k.B_N,
        k_grouped=_cpp_bool(k_grouped),
        c_f32=_cpp_bool(layout.endswith("_f32")),
        symbol=symbol,
        kargs=(
            "opus_gemm_a8w8_blockscale_k_grouped_kargs_gfx950"
            if k_grouped
            else "opus_gemm_a8w8_blockscale_grouped_kargs_gfx950"
        ),
        body=(
            "gemm_a8w8_bs_k_grouped_body"
            if k_grouped
            else "gemm_a8w8_bs_m_grouped_body"
        ),
        plan_threads=f"OPUS_A8W8_BS_{kind.upper()}_GROUPED_PLAN_THREADS",
        plan_kargs=f"opus_gemm_a8w8_blockscale_{kind}_grouped_plan_kargs_gfx950",
        plan_body=f"{kind}_grouped_plan_body",
    )


class GroupedFamily(NamedTuple):
    kids_declared: dict  # kid -> kid record with .kind / .B_M / .B_N / .images()
    stub: Callable  # job -> stub TU text
    kargs_bytes: dict  # kind -> kernarg bytes of the image's main kernel
    plan_kargs_bytes: dict  # kind -> kernarg bytes of its plan kernel
    b_k: int  # K tile (build_info "tile")
    device_flags: tuple


# opus.hpp deduction guides carry __host__ __device__ (newer clang warns).
_GROUPED_FLAGS = ("-Werror=ignored-attributes", "-Wno-deprecated-attributes")
GROUPED_FAMILIES = {
    # sizeof the kargs of include/gfx950/opus_gemm_traits_a16w16_grouped_gfx950.cuh
    "a16w16_grouped": GroupedFamily(
        a16w16_grouped_kids_declared,
        _a16w16_grouped_stub,
        {"m_grouped": 88, "k_grouped": 80},
        {"m_grouped": 3 * 8 + 2 * 4, "k_grouped": 3 * 8 + 8 * 4},  # k: 7 ints + pad
        64,
        _GROUPED_FLAGS,
    ),
    # sizeof the kargs of include/gfx950/opus_gemm_traits_a4w4_mxfp4_tn_k_grouped_gfx950.cuh
    "a4w4_grouped": GroupedFamily(
        a4w4_grouped_kids_declared,
        _a4w4_grouped_stub,
        {"k_grouped": 104},
        {"k_grouped": 3 * 8 + 6 * 4},
        256,
        _MXFP4_K_GROUPED_FLAGS,
    ),
    # sizeof the kargs of include/gfx950/opus_gemm_traits_a8w8_blockscale_grouped_gfx950.cuh
    "a8w8_blockscale_grouped": GroupedFamily(
        a8w8_blockscale_grouped_kids_declared,
        _a8w8_blockscale_grouped_stub,
        {"m_grouped": 128, "k_grouped": 104},
        {"m_grouped": 3 * 8 + 2 * 4, "k_grouped": 3 * 8 + 8 * 4},
        128,
        # opus.hpp deduction guides carry __host__ __device__ (newer clang warns).
        _MXFP8_GROUPED_FLAGS
        + ("-Werror=ignored-attributes", "-Wno-deprecated-attributes"),
    ),
}


def _grouped_jobs(fam, kids):
    """One build job per image of the kids."""
    return [
        {"kid": k.kid, "k": k, "layout": layout, "symbol": symbol, "fam": fam}
        for k in kids
        for layout, symbol in k.images()
    ]


def build_one_grouped(job, args, llvm_bin, workdir):
    """Build one grouped GEMM image (one of _grouped_jobs)."""
    fam, k, layout, symbol = job["fam"], job["k"], job["layout"], job["symbol"]
    stub_path = os.path.join(workdir, f"{symbol}.cc")
    with open(stub_path, "w") as f:
        f.write(fam.stub(job))
    out_path = os.path.join(args.out_dir, f"{symbol}.co")
    device_flags = list(fam.device_flags) + list(args.device_flag)
    print(f"[build_co] compiling {symbol}", flush=True)
    _compile(args, llvm_bin, device_flags, stub_path, out_path, ["--genco"])
    unbundled = _unbundle_if_needed(out_path, llvm_bin, args.offload_arch)

    readelf = _tool(llvm_bin, "llvm-readelf")
    symbols = (symbol, f"{symbol}_plan")
    md = _kernel_metadata(readelf, out_path, symbol, expected_symbols=symbols)
    target_md = _elf_target_metadata(out_path, args.offload_arch)
    target_md.update(_device_link_metadata(readelf, out_path))
    expected = {
        symbol: fam.kargs_bytes[k.kind],
        f"{symbol}_plan": fam.plan_kargs_bytes[k.kind],
    }
    for sym, kargs_bytes in expected.items():
        got = _kernel_metadata(readelf, out_path, sym, expected_symbols=symbols)
        if got["kernarg_segment_size"] != kargs_bytes:
            raise SystemExit(
                f"build_co: {sym} kernarg mismatch: .co says "
                f"{got['kernarg_segment_size']}, host ABI requires {kargs_bytes}"
            )
    if md["vgpr_spill_count"] or md["sgpr_spill_count"]:
        msg = (
            f"{symbol} spills (vgpr={md['vgpr_spill_count']}, "
            f"sgpr={md['sgpr_spill_count']})"
        )
        if args.fail_on_spill:
            raise SystemExit(f"build_co: {msg} and --fail-on-spill is set")
        print(f"[build_co]   WARNING: {msg}", file=sys.stderr)
    with open(out_path, "rb") as f:
        co_sha256 = hashlib.sha256(f.read()).hexdigest()
    if not args.no_asm:
        asm_dir = os.path.join(args.out_dir, "asm")
        os.makedirs(asm_dir, exist_ok=True)
        _compile(
            args,
            llvm_bin,
            device_flags,
            stub_path,
            os.path.join(asm_dir, f"{symbol}.s"),
            ["-S", "--cuda-device-only"],
        )
    print(
        f"[build_co]   {symbol}: VGPR={md['vgpr_count']} "
        f"SGPR={md['sgpr_count']} LDS={md['group_segment_fixed_size']} "
        f"kernarg={md['kernarg_segment_size']} spill={md['vgpr_spill_count']}/"
        f"{md['sgpr_spill_count']} {'(unbundled)' if unbundled else '(bare ELF)'}"
    )
    return {
        "symbol": symbol,
        "status": "ready",
        "co_sha256": co_sha256,
        "kid": k.kid,
        "kind": k.kind,
        "tile": [k.B_M, k.B_N, fam.b_k],
        "layout": layout,
        "device_flags": device_flags,
        **target_md,
        **md,
    }


def _built_sort_key(record):
    """build_info order: kid, then symbol (a grouped kid has one image per layout). A rejected
    gfx950 record carries no symbol."""
    return record["kid"], record.get("symbol", "")


def _default_co_output_dir(arch, offload_arch, family=None):
    if arch == "gfx950":
        return os.path.join(_HERE, arch, family or "a8w8_blockscale_bpreshuffle")
    if offload_arch == "gfx1250-strict":
        return os.path.join(_HERE, arch + "-strict")
    return os.path.join(_HERE, "named_reg", arch)


# ---------------------------------------------------------------------------
# gfx950: a16w16 4-wave family (gen_co/co_kernels_gfx950_a16w16.json)
# ---------------------------------------------------------------------------
# The pipeline needs [[clang::amdgpu_pin_agpr]] (pinned large tiles) and the
# newer LLVM's scheduling of ds_read_b64_tr_b16 (the M/N-contiguous layouts),
# so its device code is built here and loaded by
# include/gfx950/opus_co_launch_gfx950.cuh. One kid launches one of several
# images, chosen at runtime from the tensor strides (layout):
# <kid symbol>_<nt|nn|tt|tn>. Each image's extern "C" entry wraps the
# header's gemm_a16w16_4wave_body<Traits> with the traits' launch bounds.
_A16W16_GFX950_STUB_TEMPLATE = """// SPDX-License-Identifier: MIT
// Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
//
// Auto-generated by csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family a16w16. Do not edit or commit.
#include "gfx950/opus_gemm_pipeline_a16w16_4wave_gfx950.cuh"

using CoTraits = opus_gemm_a16w16_4wave_traits_gfx950<{bm}, {bn}, {a_t}, {b_t}, {splitk}, {c_acc}>;

extern "C" __global__ __launch_bounds__(CoTraits::BLOCK_SIZE, CoTraits::WG_PER_CU)
void {symbol}(opus_gemm_a16w16_4wave_kargs_gfx950 kargs)
{{
#ifdef __HIP_DEVICE_COMPILE__
    gemm_a16w16_4wave_body<CoTraits>(kargs);
#else
    (void)kargs;
#endif
}}
"""

# sizeof(opus_gemm_a16w16_4wave_kargs_gfx950): 4 pointers + 13 ints, padded to 8 bytes.
_A16W16_GFX950_KARGS_BYTES = (4 * 8 + 13 * 4 + 7) // 8 * 8


def _a16w16_gfx950_jobs(instances):
    jobs = []
    for kid, k in instances:
        splitk = k.kernel_tag == "a16w16_4wave_ws"
        for image, symbol in a16w16_4wave_co_images(k):
            # <layout> (bf16 C) or <layout>_f32_acc (fp32 C +=)
            c_acc = image.endswith(A16W16_4WAVE_FP32_SUFFIX)
            base = image.removesuffix(A16W16_4WAVE_FP32_SUFFIX)
            jobs.append(
                {
                    "kid": kid,
                    "instance": k,
                    "layout": image,
                    "a_t": base in ("tt", "tn"),
                    "b_t": base in ("nn", "tn"),
                    "c_acc": c_acc,
                    "splitk": splitk,
                    "symbol": symbol,
                }
            )
    return jobs


def build_one_a16w16_gfx950(job, args, llvm_bin, workdir):
    k = job["instance"]
    symbol = job["symbol"]
    stub_path = os.path.join(workdir, f"{symbol}.cc")
    with open(stub_path, "w") as f:
        f.write(
            _A16W16_GFX950_STUB_TEMPLATE.format(
                bm=k.B_M,
                bn=k.B_N,
                a_t=_cpp_bool(job["a_t"]),
                b_t=_cpp_bool(job["b_t"]),
                splitk=_cpp_bool(job["splitk"]),
                c_acc=_cpp_bool(job["c_acc"]),
                symbol=symbol,
            )
        )
    out_path = os.path.join(args.out_dir, f"{symbol}.co")
    device_flags = list(args.device_flag)
    common = [
        *args.hipcc.split(),
        "-x",
        "hip",
        f"--offload-arch={args.offload_arch}",
        "-std=c++20",
        "-O3",
        # No host runtime wrapper / hidden kernargs: launched through
        # HIP_LAUNCH_PARAM_BUFFER_POINTER with exactly the kargs bytes.
        "-D__HIPCC_RTC__",
        "-Werror=ignored-attributes",
        # opus.hpp deduction guides carry __host__ __device__ (newer clang warns).
        "-Wno-deprecated-attributes",
        f"-I{_CSRC_DIR}/include",
        f"-I{_OPUS_GEMM_DIR}/include",
        *device_flags,
    ]
    env = dict(os.environ)
    if llvm_bin:
        env["HIP_CLANG_PATH"] = llvm_bin

    def run_compile(extra, out, what):
        proc = subprocess.run(
            [*common, *extra, "-o", out, stub_path],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            sys.stderr.write(proc.stdout)
            sys.stderr.write(proc.stderr)
            raise SystemExit(f"build_co: hipcc failed for {symbol} ({what})")
        if proc.stderr.strip():
            sys.stderr.write(proc.stderr)

    print(f"[build_co] compiling {symbol}")
    run_compile(["--genco"], out_path, "genco")
    unbundled = _unbundle_if_needed(out_path, llvm_bin, args.offload_arch)

    readelf = _tool(llvm_bin, "llvm-readelf")
    md = _kernel_metadata(readelf, out_path, symbol)
    target_md = _elf_target_metadata(out_path, args.offload_arch)
    target_md.update(_device_link_metadata(readelf, out_path))

    if md["kernarg_segment_size"] != _A16W16_GFX950_KARGS_BYTES:
        raise SystemExit(
            f"build_co: {symbol} kernarg mismatch: .co says "
            f"{md['kernarg_segment_size']}, host ABI requires {_A16W16_GFX950_KARGS_BYTES}"
        )
    if md["vgpr_spill_count"] or md["sgpr_spill_count"]:
        msg = (
            f"{symbol} spills (vgpr={md['vgpr_spill_count']}, "
            f"sgpr={md['sgpr_spill_count']})"
        )
        if args.fail_on_spill:
            raise SystemExit(f"build_co: {msg} and --fail-on-spill is set")
        print(f"[build_co]   WARNING: {msg}", file=sys.stderr)

    with open(out_path, "rb") as f:
        co_sha256 = hashlib.sha256(f.read()).hexdigest()
    info = {
        "symbol": symbol,
        "co_sha256": co_sha256,
        "kid": job["kid"],
        "kernel_tag": k.kernel_tag,
        "tile": [k.B_M, k.B_N, k.B_K],
        "layout": job["layout"],
        "a_t": job["a_t"],
        "b_t": job["b_t"],
        "splitk": job["splitk"],
        "c_acc": job["c_acc"],
        "device_flags": device_flags,
        **target_md,
        **md,
    }
    if not args.no_asm:
        asm_dir = os.path.join(args.out_dir, "asm")
        os.makedirs(asm_dir, exist_ok=True)
        s_path = os.path.join(asm_dir, f"{symbol}.s")
        run_compile(["-S", "--cuda-device-only"], s_path, "-S")
    print(
        f"[build_co]   {symbol}: VGPR={md['vgpr_count']} "
        f"SGPR={md['sgpr_count']} LDS={md['group_segment_fixed_size']} "
        f"kernarg={md['kernarg_segment_size']} spill={md['vgpr_spill_count']}/"
        f"{md['sgpr_spill_count']} {'(unbundled)' if unbundled else '(bare ELF)'}"
    )
    return info


def _build_a16w16_gfx950(p, args, llvm_bin):
    declared = a16w16_co_kernels_declared
    instances = sorted(declared.items())
    if args.kids:
        try:
            selected = {
                int(kid.strip()) for token in args.kids for kid in token.split(",")
            }
        except ValueError:
            p.error("--kids must contain integer kids separated by spaces or commas")
        unknown = selected - set(declared)
        if unknown:
            p.error(f"unknown gfx950 4wave kids: {sorted(unknown)}")
        instances = [(kid, k) for kid, k in instances if kid in selected]
    jobs = _a16w16_gfx950_jobs(instances)
    if not jobs:
        raise SystemExit(
            "build_co: no gfx950 entries -- check gen_co/co_kernels_gfx950_a16w16.json"
        )
    n_jobs = get_worker_count_for(len(jobs), args.jobs)
    workdir = tempfile.mkdtemp(prefix="opus_build_co_gfx950_")
    try:
        if n_jobs == 1:
            built = [build_one_a16w16_gfx950(j, args, llvm_bin, workdir) for j in jobs]
        else:
            from concurrent.futures import ThreadPoolExecutor

            print(f"[build_co] {len(jobs)} images on {n_jobs} jobs")
            with ThreadPoolExecutor(max_workers=n_jobs) as pool:
                built = list(
                    pool.map(
                        lambda j: build_one_a16w16_gfx950(j, args, llvm_bin, workdir),
                        jobs,
                    )
                )
    finally:
        if args.keep_temps:
            print(f"[build_co] stub TUs kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)
    built.sort(key=lambda b: (b["kid"], b["symbol"]))

    try:
        clang = os.path.join(llvm_bin, "clang") if llvm_bin else "clang"
        ver = _run([clang, "--version"]).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        ver = "unknown"
    info = {
        "arch": args.arch,
        "offload_arch": args.offload_arch,
        "hipcc": args.hipcc,
        "device_clang": ver,
        "hip_clang_path": llvm_bin,
        "common_flags": [
            "-D__HIPCC_RTC__",
            "-O3",
            "-std=c++20",
            "-Werror=ignored-attributes",
            "-Wno-deprecated-attributes",
        ],
        "kernels": built,
    }
    info_path = os.path.join(args.out_dir, "build_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2, sort_keys=True)
        f.write("\n")
    spills = sum(1 for b in built if b["vgpr_spill_count"] or b["sgpr_spill_count"])
    print(
        f"[build_co] wrote {len(built)} gfx950 .co ({spills} with spills) + {info_path}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--hipcc",
        default=os.environ.get("HIPCC", "/opt/rocm/bin/hipcc"),
        help="hipcc driver (may include a leading `env ...`); default /opt/rocm/bin/hipcc",
    )
    p.add_argument(
        "--llvm-bin",
        dest="llvm_bin",
        default=os.environ.get("OPUS_CO_LLVM_BIN", ""),
        help="bin/ of the LLVM build to compile with; exported as "
        "HIP_CLANG_PATH and used for llvm-readelf / llvm-objdump / "
        "clang-offload-bundler. No version is assumed or checked -- what "
        "was used is recorded in build_info.json. "
        "Defaults to $OPUS_CO_LLVM_BIN.",
    )
    p.add_argument(
        "--arch",
        default="gfx1250",
        choices=("gfx1250", "gfx950"),
        help="logical runtime architecture (A0 images use an -a0 storage suffix)",
    )
    p.add_argument(
        "--family",
        choices=sorted(
            [
                *_GFX950_CO_FAMILIES,
                *_A8W8_MXFP8_FAMILIES,
                "a16w16",
                *A4W4_FAMILIES,
                *GROUPED_FAMILIES,
            ]
        ),
        default="a8w8_blockscale_bpreshuffle",
        help="gfx950 CO family (manifest) the --kids refer to; each has its own kid "
        "space and image directory. a16w16 builds the 4-wave family of "
        "co_kernels_gfx950_a16w16.json; a4w4 / a4w4_bpreshuffle / a8w8_mxfp8 / "
        "a8w8_mxfp8_bpreshuffle build co_kernels_gfx950_<family>.json into "
        "gen_co/gfx950/<family> (pin toolchain)",
    )
    p.add_argument(
        "--opus-include",
        default=os.environ.get(
            "OPUS_CO_OPUS_INCLUDE", os.path.join(_CSRC_DIR, "include")
        ),
        help="gfx950 a4w4: include dir holding the opus/ headers the pin toolchain builds "
        "against (default: this tree's csrc/include; $OPUS_CO_OPUS_INCLUDE)",
    )
    p.add_argument(
        "--offload-arch",
        choices=("gfx1250", "gfx1250-strict", "gfx950"),
        default=None,
        help="actual device target; gfx1250-strict builds independent A0 images "
        "while retaining gfx1250 runtime routing and kernel identities",
    )
    p.add_argument(
        "--device-flag",
        action="append",
        default=[],
        metavar="FLAG",
        help="extra device-pass flag appended to EVERY entry, repeatable. For "
        "investigations that need the whole family rebuilt one way, e.g. "
        "--device-flag=-DOPUS_CO_NO_1WG_PAD to drop the 1-WG/CU pad and "
        "put the affected variants back at 2 WG/CU. Recorded per entry in "
        "build_info.json, so an artifact never hides which one built it.",
    )
    p.add_argument(
        "--out-dir",
        default="",
        help="default: <this dir>/named_reg/<arch>; with gfx1250-strict: "
        "<this dir>/<arch>-strict; gfx950: <this dir>/gfx950. Pass an explicit "
        "output for production gfx1250 rebuilds",
    )
    p.add_argument(
        "--no-asm",
        action="store_true",
        help="skip the asm/<symbol>.s and asm/<symbol>.dis debug dumps",
    )
    p.add_argument(
        "--fail-on-spill",
        action="store_true",
        help="treat any VGPR/SGPR spill as an error. Off by default: at the "
        "tighter VGPR budgets spilling is the expected outcome, not a "
        "malfunction. The counts always land in build_info.json.",
    )
    p.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=None,
        help=JOBS_CLI_HELP,
    )
    p.add_argument(
        "--kids",
        nargs="+",
        default=None,
        help="comma-separated exact CO kids to rebuild (default: all); "
        "use a separate --out-dir for a subset",
    )
    p.add_argument("--keep-temps", action="store_true")
    args = p.parse_args()

    args.offload_arch = args.offload_arch or args.arch
    if args.offload_arch != args.arch and (args.arch, args.offload_arch) != (
        "gfx1250",
        "gfx1250-strict",
    ):
        p.error("--offload-arch does not match --arch")
    if args.family in GROUPED_FAMILIES and args.arch != "gfx950":
        p.error(f"--family {args.family} requires --arch gfx950")
    if not args.out_dir:
        args.out_dir = _default_co_output_dir(args.arch, args.offload_arch, args.family)
    os.makedirs(args.out_dir, exist_ok=True)

    llvm_bin = os.path.abspath(args.llvm_bin) if args.llvm_bin else ""
    print(f"[build_co] clang from: {llvm_bin or '(PATH / hipcc default)'}")
    if args.arch == "gfx950" and args.family == "a16w16":
        _build_a16w16_gfx950(p, args, llvm_bin)
        return

    mxfp8 = args.arch == "gfx950" and args.family in _A8W8_MXFP8_FAMILIES
    a4w4 = A4W4_FAMILIES.get(args.family) if args.arch == "gfx950" else None
    grouped = GROUPED_FAMILIES.get(args.family) if args.arch == "gfx950" else None
    if mxfp8:
        table = _A8W8_MXFP8_FAMILIES[args.family]
    elif a4w4:
        table = a4w4.kids_declared
    elif grouped:
        table = grouped.kids_declared
    else:
        table = (
            _GFX950_CO_FAMILIES[args.family]
            if args.arch == "gfx950"
            else gfx1250_4wave_co_kernels_declared
        )
    selected = set(table)
    if args.kids:
        try:
            selected = {
                int(kid.strip()) for token in args.kids for kid in token.split(",")
            }
        except ValueError:
            p.error("--kids must contain integer CO kids separated by spaces or commas")
        unknown = selected - set(table)
        if unknown:
            p.error(f"unknown CO kids: {sorted(unknown)}")
    instances = [
        entry
        for kid, entry in table.items()
        if kid in selected
        and (args.arch == "gfx950" or entry.kernel_tag in _PIPELINE_HEADERS)
    ]
    if mxfp8:
        # One build item per image: (kid, instance, layout, symbol).
        instances = [
            (kid, k, layout, symbol)
            for kid, k in table.items()
            if kid in selected
            for layout, symbol in a8w8_mxfp8_co_images(k)
        ]
    if not instances:
        raise SystemExit(f"build_co: no pre-compiled entries for {args.arch}")
    if mxfp8:
        build = build_one_a8w8_mxfp8
    elif a4w4:
        instances = [(k, image) for k in instances for image in a4w4.images]
        build = build_one_a4w4
    elif grouped:
        instances = _grouped_jobs(grouped, instances)
        build = build_one_grouped
    else:
        build = build_one_gfx950 if args.arch == "gfx950" else build_one
    jobs = get_worker_count_for(len(instances), args.jobs)

    workdir = tempfile.mkdtemp(
        prefix="opus_build_co_", dir=args.out_dir if args.arch == "gfx950" else None
    )
    try:
        if jobs == 1:
            built = [build(k, args, llvm_bin, workdir) for k in instances]
        else:
            # One hipcc per entry and they share nothing but the read-only headers,
            # so this is embarrassingly parallel. A full sweep is thousands of
            # entries; serially that is hours, and the box has hundreds of cores.
            # Threads, not processes: every worker spends its life in subprocess.
            from concurrent.futures import ThreadPoolExecutor

            print(f"[build_co] {len(instances)} entries on {jobs} jobs")
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                built = list(
                    pool.map(lambda k: build(k, args, llvm_bin, workdir), instances)
                )
            built.sort(key=_built_sort_key)
    finally:
        if args.keep_temps:
            print(f"[build_co] stub TUs kept in {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    # Reproducibility record: which compiler and which flags produced these, so
    # "it behaves differently after a toolchain bump" is answerable. This record
    # is what replaces the removed --min-vgpr check.
    ver = ""
    try:
        clang = os.path.join(llvm_bin, "clang") if llvm_bin else "clang"
        ver = _run([clang, "--version"]).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        ver = "unknown"
    common_flags = ["-D__HIPCC_RTC__", "-O3", "-std=c++20"]
    common_flags.append(
        "-DOPUS_ENABLE_RUNTIME_QUERY=0"
        if args.arch == "gfx950"
        else "-Werror=ignored-attributes"
    )
    info = {
        "arch": args.arch,
        "offload_arch": args.offload_arch,
        "target_profile": (
            "strict" if args.offload_arch == "gfx1250-strict" else "regular"
        ),
        "hipcc": args.hipcc,
        "device_clang": ver,
        "hip_clang_path": llvm_bin,
        # Shared by every entry; the per-entry -mllvm flags are in kernels[].
        "common_flags": common_flags,
        "kernels": built,
    }
    if mxfp8:
        # clang++ device-only, not hipcc (build_one_a8w8_mxfp8).
        del info["hipcc"]
        info["common_flags"] = [*_A8W8_MXFP8_FLAGS, "-cuid=<symbol>"]
    if a4w4:
        # clang++ device-only, not hipcc (build_one_a4w4).
        del info["hipcc"]
        info["common_flags"] = [*_A4W4_FLAGS, "-cuid=<symbol>"]
        info["opus_include"] = os.path.abspath(args.opus_include)
        if a4w4.hashed_header:
            # op_tests/test_gemm_a4w4.py fails once the headers no longer hash to this.
            info["source_sha256"] = co_source_sha256(a4w4.hashed_header)
    info_path = os.path.join(args.out_dir, "build_info.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2, sort_keys=True)
        f.write("\n")
    if args.arch == "gfx950":
        ready = sum(row["status"] == "ready" for row in built)
        print(f"[build_co] ready={ready} rejected={len(built) - ready} + {info_path}")
    else:
        print(f"[build_co] wrote {len(built)} .co + {info_path}")


if __name__ == "__main__":
    adopt_legacy_max_jobs()
    main()
