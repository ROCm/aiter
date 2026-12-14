# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Build the gfx950 FP8 x FP4 GEMM code objects, one per manifest entry.

``"layout": "nn"`` entries read B as [K, N/2] instead of [N, K/2].
``"split_k"`` entries take ``SplitArgs`` and split K over ``gridDim.z``; their
code object also holds ``<symbol>_reduce``, which sums the partials.
``"stages"`` sets the LDS ring depth (default 3).
``"stream_k"`` entries take ``StreamKArgs`` and run a persistent stream-K grid.

Entries with ``"pin"`` fix registers with [[clang::amdgpu_pin_*]], which only
the amdgpu-pin-op-dst LLVM understands. Pass its bin directory with
``--pin-hip-clang``; without it those entries keep their checked-in .co.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile


_PIPE_STUB = """#include "gfx950/opus_gemm_pipeline_a8w4_nt_gfx950.cuh"
extern "C" __global__ __launch_bounds__({threads})
void {symbol}(opus_a8w4_nt::Args args) {{
#if defined(__gfx950__)
    using namespace opus_a8w4_nt_pipe;
    gemm<Traits<{bm}, {bn}, {wm}, {wn}, {wk}, {group_m}, {xcd}, {pin}, {late}, {nn}, false, {stages}>>(args);
#else
    (void)args;
#endif
}}
"""

_SPLIT_STUB = """#include "gfx950/opus_gemm_pipeline_a8w4_nt_gfx950.cuh"
extern "C" __global__ __launch_bounds__({threads})
void {symbol}(opus_a8w4_nt::SplitArgs args) {{
#if defined(__gfx950__)
    using namespace opus_a8w4_nt_pipe;
    gemm<Traits<{bm}, {bn}, {wm}, {wn}, {wk}, {group_m}, {xcd}, {pin}, {late}, {nn}, true, {stages}>>(
        args.base, args.partials);
#else
    (void)args;
#endif
}}

extern "C" __global__ __launch_bounds__(256)
void {symbol}_reduce(opus_a8w4_nt::SplitReduceArgs args) {{
#if defined(__gfx950__)
    opus_a8w4_nt_pipe::split_reduce(args);
#else
    (void)args;
#endif
}}
"""

_STREAMK_STUB = """#include "gfx950/opus_gemm_pipeline_a8w4_nt_gfx950.cuh"
extern "C" __global__ __launch_bounds__({threads})
void {symbol}(opus_a8w4_nt::StreamKArgs args) {{
#if defined(__gfx950__)
    using namespace opus_a8w4_nt_pipe;
    gemm_stream_k<Traits<{bm}, {bn}, {wm}, {wn}, {wk}, {group_m}, {xcd}, {pin}, {late}, {nn}, false, {stages}, true>>(args);
#else
    (void)args;
#endif
}}
"""

_DECODE_STUB = """#include "gfx950/opus_gemm_pipeline_a8w4_nt_decode_gfx950.cuh"
extern "C" __global__ __launch_bounds__(256)
void {symbol}(opus_a8w4_nt::Args args) {{
#if defined(__gfx950__)
    opus_a8w4_nt_decode::gemm(args);
#else
    (void)args;
#endif
}}
"""


def variant_of(entry: dict) -> str:
    """Return the dispatch name suffix, e.g. ``w241_gm8_x`` or ``w221_pin``."""
    if entry.get("pipeline") == "decode":
        return "decode"
    wm, wn, wk = entry["waves"]
    variant = f"w{wm}{wn}{wk}"
    if entry.get("group_m", 16) != 16:
        variant += f"_gm{entry['group_m']}"
    if entry.get("xcd_order"):
        variant += "_x"

    if entry.get("pin"):
        variant += "_pin"
    if entry.get("stages", 3) != 3:
        variant += f"_st{entry['stages']}"
    if entry.get("split_k"):
        variant += "_sk"
    if entry.get("stream_k"):
        variant += "_pk"
    return variant


def symbol_of(entry: dict) -> str:
    bm, bn, bk = entry["tile"]
    layout = entry.get("layout", "nt")
    return f"opus_gemm_gfx950_fp8_fp4_{layout}_{bm}x{bn}x{bk}_{variant_of(entry)}"


def source_of(entry: dict) -> str:
    symbol = symbol_of(entry)
    layout = entry.get("layout", "nt")
    if layout not in ("nt", "nn"):
        raise ValueError(f"unknown B layout {layout!r}")
    if entry.get("pipeline") == "decode":
        if entry["tile"] != [16, 32, 128] or layout != "nt":
            raise ValueError("the decode kernel is a 16x32x128 NT tile")
        return _DECODE_STUB.format(symbol=symbol)
    bm, bn, bk = entry["tile"]
    wm, wn, wk = entry["waves"]
    if bk != 128:
        raise ValueError("the a8w4 NT pipeline uses BK = 128")
    if entry.get("pin") not in (None, "quadrant"):
        raise ValueError(f"unknown pin layout {entry['pin']!r}")
    if entry.get("stream_k") and (entry.get("split_k") or wk != 1 or entry.get("xcd_order") or entry.get("pin")):
        raise ValueError("stream-K tiles need waves[2] == 1 and no split_k, xcd_order or pin")
    stub = _STREAMK_STUB if entry.get("stream_k") else _SPLIT_STUB if entry.get("split_k") else _PIPE_STUB
    return stub.format(
        threads=wm * wn * wk * 64, symbol=symbol, bm=bm, bn=bn, wm=wm, wn=wn, wk=wk,
        group_m=entry.get("group_m", 16),
        xcd="true" if entry.get("xcd_order") else "false",
        pin="QuadrantPin<ScalePin::None>" if entry.get("pin") else "NoPin",
        late="true" if entry.get("late_barrier") else "false",
        nn="true" if layout == "nn" else "false",
        stages=entry.get("stages", 3),
    )


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build the gfx950 FP8 x FP4 NT GEMM code objects")
    parser.add_argument(
        "--hipcc",
        default=str(Path(os.environ.get("ROCM_PATH", "/opt/rocm")) / "bin/hipcc"),
    )
    parser.add_argument("--pin-hip-clang", default=os.environ.get("OPUS_PIN_HIP_CLANG_PATH"),
                        help="bin directory of the amdgpu-pin-op-dst LLVM")
    parser.add_argument("--output-dir", type=Path, default=here / "gfx950/a8w4_nt")
    parser.add_argument("--manifest", type=Path, default=here / "co_kernels_gfx950_a8w4_nt.json")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    flags = [
        args.hipcc,
        "-x", "hip", "-std=c++20", "-O3", "--offload-arch=gfx950", "--genco",
        "-I", str(here.parents[1] / "include"),
        "-I", str(here.parent / "include"),
    ]
    manifest = json.loads(args.manifest.read_text())
    with tempfile.TemporaryDirectory(prefix="a8w4_nt_") as work_dir:
        builds = []
        for entry in manifest["gfx950"]:
            symbol = symbol_of(entry)
            if entry.get("pin") and not args.pin_hip_clang:
                print(f"skip {symbol}: needs --pin-hip-clang")
                continue
            source = Path(work_dir) / f"{symbol}.hip"
            source.write_text(source_of(entry))
            builds.append((source, args.output_dir / f"{symbol}.co", bool(entry.get("pin"))))

        def compile_image(build):
            source, output, pinned = build
            env = dict(os.environ)
            extra = []
            if pinned:
                env["HIP_CLANG_PATH"] = args.pin_hip_clang
                # A compiler without the attributes would silently drop the pins.
                extra = ["-Werror=unknown-attributes"]
            subprocess.run([*flags, *extra, str(source), "-o", str(output)], check=True, env=env)

        with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, len(builds)))) as pool:
            list(pool.map(compile_image, builds))


if __name__ == "__main__":
    main()
