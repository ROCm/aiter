# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The original main144 device argument: base112 followed by split32."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import extract_to_ir_values
from .sparse_mla_main112_s1_packed import (
    PackedMainPrimary, aggregate_type as base_type, pack_main_primary,
)

SPLIT_FIELDS = ("partial_o", "partial_max", "partial_sum", "num_splits")

def split_type():
    return ir.Type.parse("!llvm.struct<(!llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, i32)>")

def aggregate_type():
    return ir.Type.parse("!llvm.struct<(" + str(base_type()) + ", " + str(split_type()) + ")>")

class PackedMainPrimarySplit(PackedMainPrimary):
    """One natural LLVM aggregate, exactly the original main GPU ABI."""

    def field(self, name):
        if name == "base":
            return llvm.ExtractValueOp(base_type(), self.value, [0]).res
        if name == "split":
            return llvm.ExtractValueOp(split_type(), self.value, [1]).res
        raise KeyError(name)

def pack_main_primary_split(pointers, scalars, partial_pointers, num_splits):
    if len(partial_pointers) != 3:
        raise ValueError("main144 takes three independent FP32 split buffers")
    base = pack_main_primary(pointers, scalars)
    split = llvm.UndefOp(split_type()).res
    pointer_type = ir.Type.parse("!llvm.ptr<1>")
    for index, pointer in enumerate(partial_pointers):
        address = extract_to_ir_values(fx.Int64(fx.ptrtoint(pointer)))[0]
        raw = llvm.IntToPtrOp(pointer_type, address).res
        split = llvm.InsertValueOp(split, raw, [index]).res
    split = llvm.InsertValueOp(split, extract_to_ir_values(num_splits)[0], [3]).res
    value = llvm.UndefOp(aggregate_type()).res
    value = llvm.InsertValueOp(value, base.value, [0]).res
    value = llvm.InsertValueOp(value, split, [1]).res
    return PackedMainPrimarySplit(value)
