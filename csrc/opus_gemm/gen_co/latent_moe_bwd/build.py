# SPDX-License-Identifier: MIT
"""Build the gfx950 latent MoE backward images from the pinned OPUS grouped kernels."""
import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = "opus_gemm_gfx950_bf16_"
TILE = "256x256x256x64_2x2_16x16x32_0x0x0"
NN = PREFIX + "m_grouped_" + TILE + "_nn"
TN = PREFIX + "k_grouped_" + TILE + "_tn_f32"
PIPELINE = "opus_gemm_pipeline_a16w16_grouped_gfx950.cuh"
PIPELINE_SHA256 = "eb62ac68746d8ec762a99e40425326a0ca0bc6d1bf76662f733f5179d0870bc4"


def compile_hip(rocm, llvm, source, output, work, flags, env=None):
    bundle = work / "kernel.bundle"
    subprocess.run(
        [
            rocm / "bin/hipcc",
            "-x",
            "hip",
            "--genco",
            "--offload-arch=gfx950",
            "-std=c++20",
            "-O3",
            *flags,
            source,
            "-o",
            bundle,
        ],
        check=True,
        env=env,
    )
    with bundle.open("rb") as image:
        is_elf = image.read(4) == b"\x7fELF"
    if is_elf:
        shutil.copyfile(bundle, output)
        return
    subprocess.run(
        [
            llvm / "clang-offload-bundler",
            "--unbundle",
            "--type=o",
            "--targets=hipv4-amdgcn-amd-amdhsa--gfx950",
            "--input=" + str(bundle),
            "--output=" + str(output),
        ],
        check=True,
    )


def prepare_pipeline(csrc, work):
    gfx = csrc / "opus_gemm/include/gfx950"
    original = gfx / PIPELINE
    if hashlib.sha256(original.read_bytes()).hexdigest() != PIPELINE_SHA256:
        raise ValueError(f"unexpected upstream C++ source: {original}")
    subprocess.run(
        [
            "patch", "--batch", "--fuzz=0",
            "-o", work / PIPELINE, original, HERE / "dgrad_compact.patch",
        ],
        check=True,
    )


def compile_grouped(csrc, rocm, pin_llvm, source, output, work):
    gfx = csrc / "opus_gemm/include/gfx950"
    compile_hip(
        rocm,
        pin_llvm,
        HERE / source,
        output,
        work,
        [
            "-D__HIPCC_RTC__",
            "-DOPUS_ENABLE_RUNTIME_QUERY=0",
            "-Werror=ignored-attributes",
            "-Wno-deprecated-attributes",
            f"-I{work}",
            f"-I{gfx}",
            f"-I{csrc / 'include'}",
        ],
        dict(os.environ, HIP_CLANG_PATH=str(pin_llvm)),
    )


def build(csrc, rocm, pin_llvm, output):
    llvm = rocm / "llvm/bin"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        prepare_pipeline(csrc, work)
        compile_grouped(csrc, rocm, pin_llvm, "dgrad_compact.hip", output / (NN + "_compact.co"), work)
        subprocess.run(
            ["patch", "--batch", "--fuzz=0", work / PIPELINE, HERE / "wgrad_stream.patch"],
            check=True,
        )
        compile_grouped(csrc, rocm, pin_llvm, "wgrad_stream.hip", output / (TN + "_stream.co"), work)
        for symbol, source, flags in [
            (PREFIX + "latent_moe_bwd_plan", "plan.hip", []),
            (PREFIX + "latent_moe_bwd_scalar_nn", "scalar.hip", ["-DDGRAD"]),
            (PREFIX + "latent_moe_bwd_scalar_tn_f32", "scalar.hip", []),
        ]:
            compile_hip(rocm, llvm, HERE / source, output / (symbol + ".co"), work, flags)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "upstream_csrc",
        type=Path,
        help="csrc of ROCm/aiter revision 1221392f761b2a3da80b33be7bb4a3714f69655a",
    )
    parser.add_argument("--rocm", type=Path, default=Path("/opt/rocm"))
    parser.add_argument(
        "--llvm-bin",
        type=Path,
        required=True,
        help="amdgpu-named-reg-pin-std LLVM bin directory (583640bc54)",
    )
    parser.add_argument(
        "--out", type=Path, default=HERE.parent / "gfx950/a16w16_grouped"
    )
    args = parser.parse_args()
    build(args.upstream_csrc.resolve(), args.rocm.resolve(), args.llvm_bin.resolve(), args.out.resolve())
