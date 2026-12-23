"""CPU-only probe of one by-value main MLA argument; not an MLA implementation."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import extract_to_ir_values


FIELDS = (
    "q_ptr", "unified_kv_ptr", "kv_ptr", "attn_sink_ptr", "out_ptr",
    "kv_indptr_prefix", "kv_indices_prefix", "kv_indptr_extend", "kv_indices_extend",
    "N", "H", "D", "total_pages", "total_tokens", "stride_qo_n", "stride_qo_h",
    "stride_kv_page", "softmax_scale",
)


def field_types():
    return ([ir.Type.parse("!llvm.ptr<1>")] * 9
            + [ir.IntegerType.get_signless(32)] * 8 + [ir.F32Type.get()])


def aggregate_type():
    return ir.Type.parse("!llvm.struct<(" + ", ".join(map(str, field_types())) + ")>")


class PackedMainPrimary:
    """Keep the argument as one LLVM aggregate at the GPU launch boundary."""

    def __init__(self, value):
        self.value = value

    def __get_ir_types__(self):
        return [self.value.type]

    def __extract_to_ir_values__(self):
        return [self.value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if len(values) != 1:
            raise ValueError("The main primary kernel has exactly one aggregate argument")
        return cls(values[0])

    def __c_abi_spec__(self):
        raise TypeError("Device-only aggregate: construct inside the traced host launcher")

    def __cache_signature__(self):
        return (type(self), str(self.value.type))

    def field(self, name):
        position = FIELDS.index(name)
        return llvm.ExtractValueOp(field_types()[position], self.value, [position]).res


def pack_main_primary(pointers, scalars):
    if len(pointers) != 9 or len(scalars) != 9:
        raise ValueError("Expected the nine main pointers and nine main scalar fields")
    value = llvm.UndefOp(aggregate_type()).res
    for position, pointer in enumerate(pointers):
        address = extract_to_ir_values(fx.Int64(fx.ptrtoint(pointer)))[0]
        raw = llvm.IntToPtrOp(field_types()[position], address).res
        value = llvm.InsertValueOp(value, raw, [position]).res
    for position, scalar in enumerate(scalars, start=9):
        raw = extract_to_ir_values(scalar)[0]
        value = llvm.InsertValueOp(value, raw, [position]).res
    return PackedMainPrimary(value)


@flyc.kernel
def packed_primary_abi_probe(args: PackedMainPrimary):
    if fx.thread_idx.x == 0:
        # Retain a real parameter-dependent store so the argument is not dead.
        output = args.field("out_ptr")
        n = fx.Int32(args.field("N"))
        scale = fx.Float32(args.field("softmax_scale"))
        value = fx.Float32(n) * scale
        rounded = value.to(fx.BFloat16)
        llvm.StoreOp(extract_to_ir_values(rounded)[0], output, alignment=2)


@flyc.jit
def launch(
    q_ptr: fx.Pointer, unified_kv_ptr: fx.Pointer, kv_ptr: fx.Pointer,
    attn_sink_ptr: fx.Pointer, out_ptr: fx.Pointer,
    kv_indptr_prefix: fx.Pointer, kv_indices_prefix: fx.Pointer,
    kv_indptr_extend: fx.Pointer, kv_indices_extend: fx.Pointer,
    N: fx.Int32, H: fx.Int32, D: fx.Int32, total_pages: fx.Int32,
    total_tokens: fx.Int32, stride_qo_n: fx.Int32, stride_qo_h: fx.Int32,
    stride_kv_page: fx.Int32, softmax_scale: fx.Float32,
    stream: fx.Stream,
):
    args = pack_main_primary(
        (q_ptr, unified_kv_ptr, kv_ptr, attn_sink_ptr, out_ptr,
         kv_indptr_prefix, kv_indices_prefix, kv_indptr_extend, kv_indices_extend),
        (N, H, D, total_pages, total_tokens, stride_qo_n, stride_qo_h,
         stride_kv_page, softmax_scale),
    )
    packed_primary_abi_probe(args).launch(grid=(1, 1, 1), block=(32, 1, 1))
