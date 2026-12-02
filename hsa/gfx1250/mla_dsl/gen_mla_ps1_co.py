# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Export the persistent page-size-1 FP8 MLA decode stage 1 as code objects.

Compiles aiter/ops/flydsl/kernels/mla_gfx1250/mla_pagesize1_fp8_fp8.py with
FlyDSL (compile only, no GPU needed), names the kernel with the symbol that
mla_ps1_fp8_asm_fwd (csrc/py_itfs_cu/asm_mla.cu) looks up in mla_dsl.csv, and
writes the code object next to this script. Prints the CSV rows.

    FLYDSL_GPU_ARCH=gfx1250 python3 hsa/gfx1250/mla_dsl/gen_mla_ps1_co.py \
        --heads 96 --qlen 7 8 --csv

qlen 0 exports the generic object (one query row per work item). An exact
qlen exports the object the row-packed shapes in mla_common.ROW_PACKED_SHAPES
need; it also serves the one-row work items the planner emits when it decides
not to pack.

The code is whatever the installed FlyDSL and its LLVM produce: objects built
with different toolchains differ in size, register allocation and speed, so
time a re-export against the object it replaces.
"""

import argparse
import os
import sys
import tempfile

os.environ.setdefault("FLYDSL_GPU_ARCH", "gfx1250")
# A cached artifact would keep the name it was first compiled under.
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
os.environ.setdefault(
    "FLYDSL_RUNTIME_CACHE_DIR", tempfile.mkdtemp(prefix="mla_ps1_co_")
)

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu
from flydsl.compiler.jit_function import _create_mlir_context

from aiter.ops.flydsl.kernels.mla_gfx1250 import (
    mla_pagesize1_fp8_fp8 as ps1,
)

# Only the launch grid and an LDS bound check read these; the code is the same.
NUM_CUS = 256
LDS_SIZE = 327680


def kernel_base(heads, qlen, causal, lse, cprr):
    groups = heads // 16 * max(qlen, 1)
    name = f"mla_a8w8_qh{heads}_1tg_16mx{groups}_64nx1"
    name += "" if causal else "_msk0"
    name += "_lse" if lse else ""
    name += "_cprr" if cprr else ""
    return name + "_ps"


def symbol(base):
    return f"_ZN5aiter{len(base)}{base}E"


def compile_object(heads, qlen, causal, lse, cprr):
    """Return the code object of one variant, its kernel named `symbol(...)`."""
    sym = symbol(kernel_base(heads, qlen, causal, lse, cprr))
    kernel = flyc.kernel

    def named_kernel(func=None, *, name=None, known_block_size=None):
        return kernel(func, name=sym, known_block_size=known_block_size)

    null = flyc.from_c_void_p
    args = (
        null(fx.Float32, 0),  # split_data
        null(fx.Float32, 0),  # split_lse
        null(fx.BFloat16, 0),  # final_output
        null(fx.Float32, 0),  # final_lse
        null(fx.Int8, 0),  # q
        null(fx.Int8, 0),  # kv_buffer
        null(fx.Int32, 0),  # kv_page_indices
        null(fx.Int32, 0),  # work_indptr
        null(fx.Int32, 0),  # work_info_set
        null(fx.Float32, 0),  # q_scale
        null(fx.Float32, 0),  # kv_scale
        1.0,  # softmax_scale
        1,  # num_pages
        1,  # num_page_indices
        null(fx.Int32, 0),  # qo_indptr
        null(fx.Int32, 0),  # kv_indptr
        null(fx.Int32, 0),  # g_kv_indptr
        1,  # cp_world_size
        0,  # cp_rank
        heads,
        qlen,
        causal,
        cprr,
        lse,
        NUM_CUS,
        LDS_SIZE,
    )
    flyc.kernel = named_kernel
    try:
        compiled = flyc.compile(
            ps1.launch_mla_pagesize1_fp8_fp8, *args, compile_only=True
        )
    finally:
        flyc.kernel = kernel

    objects = []

    def visit(op):
        if op.name == "gpu.binary":
            attr = ir.ArrayAttr(op.attributes["objects"])
            objects.append(bytes(gpu.ObjectAttr(attr[0]).object))
        return ir.WalkResult.ADVANCE

    # CompiledFunction keeps the lowered module on its artifact.
    with _create_mlir_context():
        ir.Module.parse(compiled._keepalive.ir).operation.walk(visit)
    if len(objects) != 1:
        raise RuntimeError(f"{sym}: expected one gpu.binary, found {len(objects)}")
    return sym, objects[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--heads", type=int, default=96)
    parser.add_argument("--qlen", type=int, nargs="+", default=[8])
    parser.add_argument("--causal", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--lse", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--cprr", type=int, nargs="+", default=[0])
    parser.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--csv", action="store_true", help="print the mla_dsl.csv rows")
    args = parser.parse_args()
    rows = []
    for qlen in args.qlen:
        for causal in args.causal:
            for lse in args.lse:
                for cprr in args.cprr:
                    if cprr and not causal:
                        continue
                    base = kernel_base(args.heads, qlen, causal, lse, cprr)
                    sym, blob = compile_object(args.heads, qlen, causal, lse, cprr)
                    path = os.path.join(args.out, base + ".co")
                    with open(path, "wb") as f:
                        f.write(blob)
                    print(f"wrote {path} ({len(blob)} bytes)", file=sys.stderr)
                    rows.append(
                        f"fp8,fp8,{args.heads},{qlen},{causal},{lse},{cprr},"
                        f"{ps1.OUTPUT_TAIL_END},{sym},{base}.co"
                    )
    if args.csv:
        print("\n".join(rows))


if __name__ == "__main__":
    main()
