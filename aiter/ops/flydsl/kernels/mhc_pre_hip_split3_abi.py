"""Native-layout main HIP30 record for the complete split3 production kernel."""

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import extract_to_ir_values
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64


MAIN_FIELDS = ('residual', 'sublayer', 'post_mix', 'comb_mix', 'pre_mix', 'fn_packed', 'tokens', 'split_arg', 'residual_out', 'post_out', 'comb_out', 'layer_input', 'next_pre', 'hc_scale', 'hc_base', 'norm_weight', 'partials', 'counters', 'hidden_arg', 'rms_eps', 'pre_eps', 'sinkhorn_eps', 'post_mult', 'norm_eps', 'sinkhorn_repeat', 'tail_token0', 'quant_out', 'quant_scale', 'scale_row_major')
MAIN_FIELD_KINDS = ('pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'int32_t', 'int32_t', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'pointer', 'int32_t', 'float', 'float', 'float', 'float', 'float', 'int32_t', 'int32_t', 'pointer', 'pointer', 'uint8_t')


def _raw_view(pointer, element, shape, stride):
    pointer_type = fx.PointerType.get(element.ir_type, address_space=fx.AddressSpace.Global,
                                     alignment=max(element.width // 8, 1))
    view = fx.make_view(fx.inttoptr(pointer_type, buf_base_i64(pointer)), fx.make_layout(shape, stride))
    return fx.Tensor(view)


def _main_field_types():
    types = {'pointer': ir.Type.parse('!llvm.ptr<1>'), 'int32_t': ir.IntegerType.get_signless(32),
             'float': ir.F32Type.get(), 'uint8_t': ir.IntegerType.get_signless(8)}
    return [types[kind] for kind in MAIN_FIELD_KINDS]


def _main_record_type(hip=False):
    types = _main_field_types() + ([ir.IntegerType.get_signless(32)] if hip else [])
    return ir.Type.parse('!llvm.struct<(' + ', '.join(map(str, types)) + ')>')


class PackedMainMhc:
    def __init__(self, value):
        self.value = value

    def __get_ir_types__(self):
        return [self.value.type]

    def __extract_to_ir_values__(self):
        return [self.value]

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar=None):
        if len(values) != 1:
            raise ValueError('Expected the one main MHC record')
        return cls(values[0])

    def __c_abi_spec__(self):
        raise TypeError('Device-only record: construct in the traced host launcher')

    def __cache_signature__(self):
        return (type(self), str(self.value.type))

    def field(self, name):
        position = 29 if name == 'map_xcds' else MAIN_FIELDS.index(name)
        types = _main_field_types() + [ir.IntegerType.get_signless(32)]
        return llvm.ExtractValueOp(types[position], self.value, [position]).res


def _pack_main_record(values):
    if len(values) not in (29, 30):
        raise ValueError('Expected main ASM29 or HIP30 logical fields')
    hip = len(values) == 30
    kinds = MAIN_FIELD_KINDS + (('int32_t',) if hip else ())
    types = _main_field_types() + ([ir.IntegerType.get_signless(32)] if hip else [])
    value = llvm.UndefOp(_main_record_type(hip)).res
    for position, (kind, field) in enumerate(zip(kinds, values)):
        if kind == 'pointer':
            address = extract_to_ir_values(fx.Int64(fx.ptrtoint(field)))[0]
            raw = llvm.IntToPtrOp(types[position], address).res
        else:
            raw = extract_to_ir_values(field)[0]
        value = llvm.InsertValueOp(value, raw, [position]).res
    return PackedMainMhc(value)
