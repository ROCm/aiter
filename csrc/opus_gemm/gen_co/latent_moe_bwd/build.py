# SPDX-License-Identifier: MIT
"""Build the gfx950 latent MoE backward images from the pinned OPUS grouped kernels."""
import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PREFIX = "opus_gemm_gfx950_bf16_"
TILE = "256x256x256x64_2x2_16x16x32_0x0x0"
NN = PREFIX + "m_grouped_" + TILE + "_nn"
TN = PREFIX + "k_grouped_" + TILE + "_tn_f32"
TN_SHA256 = "5ae0df53077174254045afe4e385261d26ef3d16b857ba0c734d0abce97f83cb"
PIPELINE = "opus_gemm_pipeline_a16w16_grouped_gfx950.cuh"
PIPELINE_SHA256 = "eb62ac68746d8ec762a99e40425326a0ca0bc6d1bf76662f733f5179d0870bc4"


def at_address(elf, address, size):
    offset = struct.unpack_from("<Q", elf, 40)[0]
    stride, count = struct.unpack_from("<HH", elf, 58)
    for index in range(count):
        flags, base, start, length = struct.unpack_from(
            "<QQQQ", elf, offset + index * stride + 8
        )
        if flags & 2 and base <= address and address + size <= base + length:
            return elf[start + address - base : start + address - base + size]
    raise ValueError(f"no mapped section for {address:#x}")


def assemble_stream(llvm, image, out, work):
    name = TN
    source = HERE / "wgrad_stream.s"
    elf = image.read_bytes()
    symbols = subprocess.check_output(
        [llvm / "llvm-readelf", "--symbols", image], text=True
    )
    addresses = {
        r[7]: int(r[1], 16)
        for line in symbols.splitlines()
        if len(r := line.split()) == 8 and r[3] in ("OBJECT", "FUNC")
    }
    kd = bytearray(at_address(elf, addresses[name + ".kd"], 64))
    kd[53] |= 1  # Enable workgroup_id_y in COMPUTE_PGM_RSRC2.
    body = at_address(elf, addresses[name], 0x5000)
    (work / "body.bin").write_bytes(body)
    notes = subprocess.check_output(
        [llvm / "llvm-readelf", "--notes", image], text=True
    )
    metadata = yaml.safe_load(notes[notes.index("---") : notes.index("...") + 3])
    (kernel,) = (item for item in metadata["amdhsa.kernels"] if item[".name"] == name)
    symbol = name + "_stream"
    kernel.update({".name": symbol, ".symbol": symbol + ".kd"})
    metadata["amdhsa.kernels"] = [kernel]
    signed = lambda seq: ",".join(map(str, seq))
    assembly = f""".text
.p2align 8
.globl {symbol}
.protected {symbol}
.type {symbol},@function
{symbol}:
.include "{source}"
.size {symbol}, .-{symbol}
.section .rodata,"a",@progbits
.p2align 6
.globl {symbol}.kd
.protected {symbol}.kd
.type {symbol}.kd,@object
{symbol}.kd:
.byte {signed(kd[:16])}
.quad {symbol} - {symbol}.kd
.byte {signed(kd[24:])}
.size {symbol}.kd,64
.amdgpu_metadata
{yaml.safe_dump(metadata,sort_keys=False,explicit_start=True,explicit_end=True)}
.end_amdgpu_metadata
"""
    (work / "kernel.s").write_text(assembly)
    subprocess.run(
        [
            llvm / "llvm-mc",
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx950",
            "--amdhsa-code-object-version=6",
            "-filetype=obj",
            "kernel.s",
            "-o",
            "kernel.o",
        ],
        cwd=work,
        check=True,
    )
    subprocess.run(
        [llvm / "ld.lld", "-shared", "kernel.o", "-o", out], cwd=work, check=True
    )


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


def build_compact(csrc, rocm, pin_llvm, output, work):
    gfx = csrc / "opus_gemm/include/gfx950"
    original = gfx / PIPELINE
    if hashlib.sha256(original.read_bytes()).hexdigest() != PIPELINE_SHA256:
        raise ValueError(f"unexpected upstream C++ source for {NN}")
    subprocess.run(
        [
            "patch", "--batch", "--fuzz=0",
            "-o", work / PIPELINE, original, HERE / "dgrad_compact.patch",
        ],
        check=True,
    )
    compile_hip(
        rocm,
        pin_llvm,
        HERE / "dgrad_compact.hip",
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
    base = csrc / "opus_gemm"
    stock = base / "gen_co/gfx950/a16w16_grouped"
    tn = stock / (TN + ".co")
    if hashlib.sha256(tn.read_bytes()).hexdigest() != TN_SHA256:
        raise ValueError(f"unexpected upstream code object for {TN}")

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        build_compact(csrc, rocm, pin_llvm, output / (NN + "_compact.co"), work)
        assemble_stream(llvm, tn, output / (TN + "_stream.co"), work)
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
