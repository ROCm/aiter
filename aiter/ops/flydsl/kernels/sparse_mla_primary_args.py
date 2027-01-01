# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Natural by-value GPU arguments matching the OPUS primary kernel ABI.

The original GPU kernels each take one C++ structure, not flattened scalar
arguments. LLVM insert/extract operations here only marshal that structure;
all attention computation belongs to sparse_mla_primary_api.py. No padding
fields, instruction strings, code-object modifications or external launchers
are used. The host JIT owns normal runtime argument packing.
"""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import extract_to_ir_values

FIELDS = (
    "q_ptr",
    "unified_kv_ptr",
    "kv_ptr",
    "attn_sink_ptr",
    "out_ptr",
    "kv_indptr_prefix",
    "kv_indices_prefix",
    "kv_indptr_extend",
    "kv_indices_extend",
    "N",
    "H",
    "D",
    "total_pages",
    "total_tokens",
    "stride_qo_n",
    "stride_qo_h",
    "stride_kv_page",
    "softmax_scale",
)
POINTER_DTYPES = (
    fx.BFloat16,
    fx.BFloat16,
    fx.BFloat16,
    fx.Float32,
    fx.BFloat16,
    fx.Int32,
    fx.Int32,
    fx.Int32,
    fx.Int32,
)


def primary_field_types():
    return (
        [ir.Type.parse("!llvm.ptr<1>")] * 9
        + [ir.IntegerType.get_signless(32)] * 8
        + [ir.F32Type.get()]
    )


def primary_type():
    return ir.Type.parse(
        "!llvm.struct<(" + ", ".join(map(str, primary_field_types())) + ")>"
    )


def split_type():
    return ir.Type.parse(
        "!llvm.struct<(!llvm.ptr<1>, !llvm.ptr<1>, !llvm.ptr<1>, i32)>"
    )


def primary_split_type():
    return ir.Type.parse(
        "!llvm.struct<(" + str(primary_type()) + ", " + str(split_type()) + ")>"
    )


def _typed_pointer(value, dtype):
    address = llvm.PtrToIntOp(ir.IntegerType.get_signless(64), value).res
    pointer_type = fx.Pointer[dtype, fx.AddressSpace.Global].ir_type
    return fx.inttoptr(pointer_type, fx.Int64(address))


class MainPrimaryArguments:
    """One LLVM structure: nine pointers, eight int32 values and one float32."""

    def __init__(self, value):
        self.value = value

    def __get_ir_types__(self):
        return [self.value.type]

    def __extract_to_ir_values__(self):
        return [self.value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if len(values) != 1:
            raise ValueError("The GPU primary ABI contains one by-value structure")
        return cls(values[0])

    def __c_abi_spec__(self):
        raise TypeError("Construct the GPU structure inside the traced host launcher")

    def __cache_signature__(self):
        return type(self), str(self.value.type)

    def values(self):
        result = []
        for position, field_type in enumerate(primary_field_types()):
            value = llvm.ExtractValueOp(field_type, self.value, [position]).res
            if position < 9:
                result.append(_typed_pointer(value, POINTER_DTYPES[position]))
            elif position < 17:
                result.append(fx.Int32(value))
            else:
                result.append(fx.Float32(value))
        return tuple(result)

    def grouped_kernarg_values(self):
        # == main112: one by-value 112-byte structure, unchanged field order.
        # Keep the bounded first 64 bytes as one typed constant-memory load.
        # Remaining fields use ordinary by-value extraction when consumed;
        # volatile is a scheduling constraint, not cache invalidation.
        constant_pointer = ir.Type.parse("!llvm.ptr<4>")
        i32 = ir.IntegerType.get_signless(32)
        i64 = ir.IntegerType.get_signless(64)
        base = llvm.CallIntrinsicOp(
            constant_pointer, "llvm.amdgcn.kernarg.segment.ptr", [], [], []
        ).results[0]
        address = fx.Int64(llvm.PtrToIntOp(i64, base).res)
        words = []
        for offset, count in ((0, 16),):
            pointer = llvm.IntToPtrOp(
                constant_pointer, (address + offset).ir_value()
            ).res
            group = llvm.LoadOp(
                ir.VectorType.get([count], i32), pointer, alignment=4, volatile_=False
            ).res
            for index in range(count):
                words.append(
                    llvm.ExtractElementOp(group, fx.Int32(index).ir_value()).res
                )
        result = list(self.values())
        for position in range(8):
            lo = fx.Uint32(words[position * 2]).to(fx.Uint64)
            hi = fx.Uint32(words[position * 2 + 1]).to(fx.Uint64)
            pointer = llvm.IntToPtrOp(
                ir.Type.parse("!llvm.ptr<1>"), (lo | (hi << 32)).ir_value()
            ).res
            result[position] = _typed_pointer(pointer, POINTER_DTYPES[position])
        return tuple(result)


class MainSplitArguments(MainPrimaryArguments):
    """The base112 structure followed by the naturally aligned split32."""

    def base(self):
        return MainPrimaryArguments(
            llvm.ExtractValueOp(primary_type(), self.value, [0]).res
        )

    def split_values(self):
        value = llvm.ExtractValueOp(split_type(), self.value, [1]).res
        pointer_type = ir.Type.parse("!llvm.ptr<1>")
        pointers = tuple(
            _typed_pointer(
                llvm.ExtractValueOp(pointer_type, value, [i]).res, fx.Float32
            )
            for i in range(3)
        )
        count = llvm.ExtractValueOp(ir.IntegerType.get_signless(32), value, [3]).res
        return *pointers, fx.Int32(count)


def pack_primary(pointers, scalars):
    if len(pointers) != 9 or len(scalars) != 9:
        raise ValueError(
            "The main primary structure has nine pointer and nine scalar fields"
        )
    value = llvm.UndefOp(primary_type()).res
    pointer_type = ir.Type.parse("!llvm.ptr<1>")
    for position, pointer in enumerate(pointers):
        address = extract_to_ir_values(fx.Int64(fx.ptrtoint(pointer)))[0]
        value = llvm.InsertValueOp(
            value, llvm.IntToPtrOp(pointer_type, address).res, [position]
        ).res
    for position, scalar in enumerate(scalars, start=9):
        value = llvm.InsertValueOp(
            value, extract_to_ir_values(scalar)[0], [position]
        ).res
    return MainPrimaryArguments(value)


def pack_primary_split(pointers, scalars, partials, num_splits):
    if len(partials) != 3:
        raise ValueError("The split primary requires three independent partial buffers")
    base = pack_primary(pointers, scalars)
    split = llvm.UndefOp(split_type()).res
    pointer_type = ir.Type.parse("!llvm.ptr<1>")
    for position, pointer in enumerate(partials):
        address = extract_to_ir_values(fx.Int64(fx.ptrtoint(pointer)))[0]
        split = llvm.InsertValueOp(
            split, llvm.IntToPtrOp(pointer_type, address).res, [position]
        ).res
    split = llvm.InsertValueOp(split, extract_to_ir_values(num_splits)[0], [3]).res
    value = llvm.UndefOp(primary_split_type()).res
    value = llvm.InsertValueOp(value, base.value, [0]).res
    value = llvm.InsertValueOp(value, split, [1]).res
    return MainSplitArguments(value)
