# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Low-level gfx1250 (wave32) primitives not yet exposed by FlyDSL or AITER."""

from __future__ import annotations

from collections.abc import Sequence

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import as_ir_value, rocdl
from flydsl.expr.typing import T

_CMP_PREDS = frozenset(
    {
        "lt_f32",
        "le_f32",
        "gt_f32",
        "ge_f32",
        "eq_f32",
        "ngt_f32",
        "nge_f32",
        "nlt_f32",
        "nle_f32",
        "lt_u32",
        "le_u32",
        "gt_u32",
        "ge_u32",
        "eq_u32",
        "ne_u32",
        "lt_i32",
        "le_i32",
        "gt_i32",
        "ge_i32",
    }
)


def _check_int(name: str, val: int, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int, got {type(val).__name__}")
    if not lo <= val <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val}")
    return val


def _vec_bits(val: fx.Vector) -> int:
    vty = as_ir_value(val).type
    if not isinstance(vty, ir.VectorType):
        raise TypeError(f"expected VectorType, got {vty}")
    ety = vty.element_type
    if isinstance(ety, ir.IntegerType):
        ebits = ety.width
    elif isinstance(ety, (ir.F16Type, ir.BF16Type)):
        ebits = 16
    elif isinstance(ety, ir.F32Type):
        ebits = 32
    elif isinstance(ety, ir.F64Type):
        ebits = 64
    else:
        raise TypeError(f"unsupported vector element type {ety}")
    total = ebits
    for dim in vty.shape:
        total *= dim
    return total


def _i32_int_ir(val, name: str = "value") -> ir.Value:
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a 32-bit integer, got bool")
    if isinstance(val, int):
        return as_ir_value(fx.Int32(val))
    if isinstance(val, (fx.Int32, fx.Uint32)):
        return as_ir_value(val)
    if isinstance(val, ir.Value):
        if val.type == T.i32:
            return val
        raise TypeError(f"{name} must have i32 IR type, got {val.type}")
    raise TypeError(f"{name} must be a 32-bit integer, got {type(val).__name__}")


def _b32_ir(val, name: str = "value") -> ir.Value:
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a 32-bit value, got bool")
    if isinstance(val, int):
        return as_ir_value(fx.Int32(val))
    if isinstance(val, float):
        return as_ir_value(fx.Float32(val).bitcast(fx.Int32))
    if isinstance(val, (fx.Int32, fx.Uint32)):
        return as_ir_value(val)
    if isinstance(val, fx.Float32):
        return as_ir_value(val.bitcast(fx.Int32))
    if isinstance(val, fx.Vector):
        if _vec_bits(val) != 32:
            raise TypeError(f"{name} vector must be 32 bits, got {_vec_bits(val)}")
        return as_ir_value(val.bitcast(fx.Int32)[0])
    if isinstance(val, ir.Value):
        if val.type == T.i32:
            return val
        if val.type == T.f32:
            return as_ir_value(fx.Float32(val).bitcast(fx.Int32))
        raise TypeError(f"{name} must have i32 or f32 IR type, got {val.type}")
    raise TypeError(f"{name} must be a 32-bit value, got {type(val).__name__}")


def _f32_ir(val, name: str = "value") -> ir.Value:
    if isinstance(val, float):
        return as_ir_value(fx.Float32(val))
    if isinstance(val, fx.Float32):
        return as_ir_value(val)
    if isinstance(val, ir.Value):
        if val.type == T.f32:
            return val
        raise TypeError(f"{name} must have f32 IR type, got {val.type}")
    raise TypeError(f"{name} must be a float32 value, got {type(val).__name__}")


def _s32_ir(val, name: str = "scalar", *, allow_float: bool = False) -> ir.Value:
    raw = _b32_ir(val, name) if allow_float else _i32_int_ir(val, name)
    return as_ir_value(rocdl.readfirstlane(T.i32, raw))


def _b64_ir(val_lo, val_hi=None) -> ir.Value:
    if val_hi is None:
        if isinstance(val_lo, bool):
            raise TypeError("val_lo must be a 64-bit value, got bool")
        if isinstance(val_lo, int):
            return as_ir_value(fx.Int64(val_lo))
        if isinstance(val_lo, (fx.Int64, fx.Uint64)):
            return as_ir_value(val_lo)
        if isinstance(val_lo, fx.Vector):
            if _vec_bits(val_lo) != 64:
                raise TypeError(
                    f"val_lo vector must be 64 bits, got {_vec_bits(val_lo)}"
                )
            return as_ir_value(val_lo.bitcast(fx.Int64)[0])
        if isinstance(val_lo, ir.Value):
            if val_lo.type == T.i64:
                return val_lo
            raise TypeError(f"val_lo must have i64 IR type, got {val_lo.type}")
        raise TypeError(
            f"val_lo must be a 64-bit value when val_hi is None, got {type(val_lo).__name__}"
        )
    pair = fx.Vector.from_elements(
        [fx.Int32(_b32_ir(val_lo, "val_lo")), fx.Int32(_b32_ir(val_hi, "val_hi"))],
        fx.Int32,
    )
    return as_ir_value(pair.bitcast(fx.Int64)[0])


def _offset_suffix(offset: int) -> str:
    off = _check_int("offset", offset, 0, 0xFFFF)
    return f" offset:{off}" if off else ""


def _offset2_suffix(offset0: int, offset1: int) -> str:
    off0 = _check_int("offset0", offset0, 0, 0xFF)
    off1 = _check_int("offset1", offset1, 0, 0xFF)
    parts = []
    if off0:
        parts.append(f"offset0:{off0}")
    if off1:
        parts.append(f"offset1:{off1}")
    return (" " + " ".join(parts)) if parts else ""


def pk_max_u16(a, b) -> fx.Int32:
    """Compute lane-wise packed unsigned 16-bit max via v_pk_max_u16."""
    operands = [_b32_ir(a, "a"), _b32_ir(b, "b")]
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=operands,
        asm_string="v_pk_max_u16 $0, $1, $2",
        constraints="=v,v,v",
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def pk_max_u16_both(a) -> fx.Int32:
    """Broadcast max(lo16(a), hi16(a)) into both u16 halves via v_pk_max_u16."""
    operands = [_b32_ir(a, "a")]
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=operands,
        asm_string="v_pk_max_u16 $0, $1, $1 op_sel:[0,1] op_sel_hi:[1,0]",
        constraints="=v,v",
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def inverse_ballot_w32(mask) -> fx.Boolean:
    """Return this lane's i1 predicate from a 32-bit wave mask."""
    mask_ir = _i32_int_ir(mask, "mask")
    res = llvm_dialect.call_intrinsic(
        ir.IntegerType.get_signless(1),
        "llvm.amdgcn.inverse.ballot.i32",
        [mask_ir],
        [],
        [],
    )
    return fx.Boolean(res)


def cndmask_b32(mask, true_val, false_val) -> fx.Int32:
    """Select true_val where mask bit is 1 else false_val via v_cndmask_b32_e64."""
    operands = [
        _b32_ir(false_val, "false_val"),
        _b32_ir(true_val, "true_val"),
        _s32_ir(mask, "mask"),
    ]
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=operands,
        asm_string="v_cndmask_b32_e64 $0, $1, $2, $3",
        constraints="=v,v,v,s",
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def dpp8_sel(
    s0: int, s1: int, s2: int, s3: int, s4: int, s5: int, s6: int, s7: int
) -> int:
    """Pack eight 3-bit lane selectors (0..7) into a 24-bit mov_dpp8 immediate."""
    sel = 0
    for i, v in enumerate((s0, s1, s2, s3, s4, s5, s6, s7)):
        sel |= _check_int(f"s{i}", v, 0, 7) << (3 * i)
    return sel


def mov_dpp8(src, sel: int) -> fx.Int32:
    """Permute an i32 VGPR across 8-lane groups via llvm.amdgcn.mov.dpp8.i32."""
    imm = _check_int("sel", sel, 0, (1 << 24) - 1)
    operands = [_b32_ir(src, "src"), as_ir_value(fx.Int32(imm))]
    res = llvm_dialect.call_intrinsic(
        T.i32,
        "llvm.amdgcn.mov.dpp8.i32",
        operands,
        [],
        [],
    )
    return fx.Int32(res)


def fma_mix_f32_bf16_lo(a_pk, b, c) -> fx.Float32:
    """Compute bf16_to_f32(lo16(a_pk)) * b + c via v_fma_mix_f32_bf16."""
    operands = [_b32_ir(a_pk, "a_pk"), _f32_ir(b, "b"), _f32_ir(c, "c")]
    op = llvm_dialect.InlineAsmOp(
        res=T.f32,
        operands_=operands,
        asm_string="v_fma_mix_f32_bf16 $0, $1, $2, $3 op_sel:[0,0,0] op_sel_hi:[1,0,0]",
        constraints="=v,v,v,v",
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Float32(op.res)


def fma_mix_f32_bf16_hi(a_pk, b, c) -> fx.Float32:
    """Compute bf16_to_f32(hi16(a_pk)) * b + c via v_fma_mix_f32_bf16."""
    operands = [_b32_ir(a_pk, "a_pk"), _f32_ir(b, "b"), _f32_ir(c, "c")]
    op = llvm_dialect.InlineAsmOp(
        res=T.f32,
        operands_=operands,
        asm_string="v_fma_mix_f32_bf16 $0, $1, $2, $3 op_sel:[1,0,0] op_sel_hi:[1,0,0]",
        constraints="=v,v,v,v",
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Float32(op.res)


def _ds_masked_void(
    inst: str,
    mask,
    addr,
    val_operands: Sequence[ir.Value],
    val_constraints: str,
    suffix: str,
) -> None:
    """Emit one EXEC-masked DS op with EXEC saved and restored inside one asm."""
    v_args = ", ".join(f"${i}" for i in range(2, 2 + 1 + len(val_operands)))
    operands = [_s32_ir(mask, "mask"), _i32_int_ir(addr, "addr"), *val_operands]
    llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=operands,
        asm_string=(
            "s_and_saveexec_b32 $0, $1\n"
            f"{inst} {v_args}{suffix}\n"
            "s_mov_b32 exec_lo, $0"
        ),
        constraints=f"=&s,s,v,{val_constraints},~{{scc}},~{{memory}}",
        has_side_effects=True,
        is_align_stack=False,
    )


def ds_add_u32_masked(mask, addr, val, *, offset: int = 0) -> None:
    """Atomically add val to LDS u32 at addr+offset for lanes active in mask."""
    suffix = _offset_suffix(offset)
    _ds_masked_void("ds_add_u32", mask, addr, [_i32_int_ir(val, "val")], "v", suffix)


def ds_add_rtn_u32_masked(mask, addr, val, *, offset: int = 0) -> fx.Int32:
    """Atomically add val to LDS u32 at addr+offset under mask and return old value."""
    suffix = _offset_suffix(offset)
    operands = [
        _s32_ir(mask, "mask"),
        _i32_int_ir(addr, "addr"),
        _i32_int_ir(val, "val"),
    ]
    op = llvm_dialect.InlineAsmOp(
        res=llvm_dialect.StructType.get_literal([T.i32, T.i32]),
        operands_=operands,
        asm_string=(
            "s_and_saveexec_b32 $0, $2\n"
            f"ds_add_rtn_u32 $1, $3, $4{suffix}\n"
            "s_mov_b32 exec_lo, $0\n"
            "s_wait_dscnt 0"
        ),
        constraints="=&s,=&v,s,v,v,~{scc},~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )
    return fx.Int32(llvm_dialect.extractvalue(T.i32, op.res, [1]))


def ds_or_b32_masked(mask, addr, val, *, offset: int = 0) -> None:
    """Atomically OR val into LDS u32 at addr+offset for lanes active in mask."""
    suffix = _offset_suffix(offset)
    _ds_masked_void("ds_or_b32", mask, addr, [_i32_int_ir(val, "val")], "v", suffix)


def ds_store_b32_masked(mask, addr, val, *, offset: int = 0) -> None:
    """Store 32-bit val to LDS at addr+offset for lanes active in mask."""
    suffix = _offset_suffix(offset)
    _ds_masked_void("ds_store_b32", mask, addr, [_b32_ir(val, "val")], "v", suffix)


def ds_store_b64_masked(mask, addr, val_lo, val_hi=None, *, offset: int = 0) -> None:
    """Store 64-bit value (i64/v2i32 or val_lo+val_hi) to LDS under mask."""
    suffix = _offset_suffix(offset)
    _ds_masked_void("ds_store_b64", mask, addr, [_b64_ir(val_lo, val_hi)], "v", suffix)


def ds_store_2addr_b32_masked(
    mask, addr, val0, val1, *, offset0: int = 0, offset1: int = 1
) -> None:
    """Store two 32-bit values to LDS at addr+4*offset{0,1} under mask."""
    suffix = _offset2_suffix(offset0, offset1)
    _ds_masked_void(
        "ds_store_2addr_b32",
        mask,
        addr,
        [_b32_ir(val0, "val0"), _b32_ir(val1, "val1")],
        "v,v",
        suffix,
    )


def ds_store_2addr_stride64_b32_masked(
    mask, addr, val0, val1, *, offset0: int = 0, offset1: int = 1
) -> None:
    """Store two 32-bit values to LDS at addr+256*offset{0,1} under mask."""
    suffix = _offset2_suffix(offset0, offset1)
    _ds_masked_void(
        "ds_store_2addr_stride64_b32",
        mask,
        addr,
        [_b32_ir(val0, "val0"), _b32_ir(val1, "val1")],
        "v,v",
        suffix,
    )


def ds_store_2addr_stride64_b32(
    addr, val0, val1, *, offset0: int = 0, offset1: int = 1
) -> None:
    """Store two 32-bit values to LDS at addr+256*offset{0,1} for active lanes."""
    suffix = _offset2_suffix(offset0, offset1)
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[
            _i32_int_ir(addr, "addr"),
            _b32_ir(val0, "val0"),
            _b32_ir(val1, "val1"),
        ],
        asm_string=f"ds_store_2addr_stride64_b32 $0, $1, $2{suffix}",
        constraints="v,v,v,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )


def ds_store_2addr_stride64_b32_masked4(
    masks, addrs, vals0, vals1, *, offset0: int = 0, offset1: int = 1
) -> None:
    """Store four masked 2-address stride-256 B LDS pairs under one EXEC save/restore."""
    if not (len(masks) == len(addrs) == len(vals0) == len(vals1) == 4):
        raise ValueError("expected 4 masks, 4 addrs, 4 vals0, and 4 vals1")
    suffix = _offset2_suffix(offset0, offset1)
    lines = ["s_mov_b32 $0, exec_lo"]
    for i in range(4):
        lines.append(f"s_and_b32 exec_lo, $0, ${1 + i}")
        lines.append(
            f"ds_store_2addr_stride64_b32 ${5 + i}, ${9 + i}, ${13 + i}{suffix}"
        )
    lines.append("s_mov_b32 exec_lo, $0")
    operands = [
        *(_s32_ir(m, "mask") for m in masks),
        *(_i32_int_ir(a, "addr") for a in addrs),
        *(_b32_ir(v, "val0") for v in vals0),
        *(_b32_ir(v, "val1") for v in vals1),
    ]
    llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=operands,
        asm_string="\n".join(lines),
        constraints="=&s," + "s," * 4 + "v," * 12 + "~{scc},~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )


def cmp4_masks(
    pred: str, scalar_lhs, vec_rhs4
) -> tuple[fx.Int32, fx.Int32, fx.Int32, fx.Int32]:
    """Compare one scalar against four VGPRs into four wave32 SGPR masks."""
    if not isinstance(pred, str) or pred not in _CMP_PREDS:
        raise ValueError(f"unsupported v_cmp predicate {pred!r}")
    if len(vec_rhs4) != 4:
        raise ValueError(f"expected 4 VGPR operands, got {len(vec_rhs4)}")
    is_f32 = pred.endswith("_f32")
    lhs_ir = _s32_ir(scalar_lhs, "scalar_lhs", allow_float=is_f32)
    rhs_irs = [
        _b32_ir(v, "vec_rhs") if is_f32 else _i32_int_ir(v, "vec_rhs") for v in vec_rhs4
    ]
    inst = f"v_cmp_{pred}_e64"
    op = llvm_dialect.InlineAsmOp(
        res=llvm_dialect.StructType.get_literal([T.i32, T.i32, T.i32, T.i32]),
        operands_=[lhs_ir, *rhs_irs],
        asm_string=(
            f"{inst} $0, $4, $5\n"
            f"{inst} $1, $4, $6\n"
            f"{inst} $2, $4, $7\n"
            f"{inst} $3, $4, $8"
        ),
        constraints="=&s,=&s,=&s,=&s,s,v,v,v,v",
        has_side_effects=True,
        is_align_stack=False,
    )
    return tuple(
        fx.Int32(llvm_dialect.extractvalue(T.i32, op.res, [i])) for i in range(4)
    )


def set_wave_sched_mode(value: int = 1, *, offset: int = 2, size: int = 1) -> None:
    """Write a bitfield of HW_REG_WAVE_SCHED_MODE via s_setreg_imm32_b32."""
    off = _check_int("offset", offset, 0, 31)
    sz = _check_int("size", size, 1, 32)
    if off + sz > 32:
        raise ValueError(f"invalid hwreg bitfield offset={off}, size={sz}")
    val = _check_int("value", value, 0, (1 << sz) - 1)
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string=(
            f"s_setreg_imm32_b32 hwreg(HW_REG_WAVE_SCHED_MODE, {off}, {sz}), {val}"
        ),
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


def opaque_sgpr_i32(val) -> fx.Int32:
    """An i32 in scalar registers that the compiler knows nothing about."""
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=[as_ir_value(val)],
        asm_string="",
        constraints="=s,0",  # tied: an empty asm does not copy
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Int32(op.res)


def opaque_sgpr_i64(val) -> fx.Int64:
    """The same uniform i64, but LLVM no longer sees how it was computed."""
    op = llvm_dialect.InlineAsmOp(
        res=T.i64,
        operands_=[as_ir_value(fx.Int64(val))],
        asm_string="",
        constraints="=s,0",  # tied: an empty asm does not copy
        has_side_effects=False,
        is_align_stack=False,
    )
    return fx.Int64(op.res)


def prefetch_long_code(max_bytes: int, *, func_index: int = 0, part: int = 0) -> None:
    """Prefetch the code from here to the end of the kernel, max_bytes of it at most.

    Like prefetch_kernel_code of gemm_common_gfx1250, for a block of one wave: nothing
    waits for it and it takes no scalar registers. The assembler computes the ranges,
    but not as the offset of s_prefetch_inst_pc_rel, so the two words of the instruction
    are written as data. *part*: another number for each call in a kernel.
    """
    page, line_shift = 4096, 7
    lines = ["s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1"]
    for i, off in enumerate(range(0, max_bytes, page)):
        here = f".Lprefetch_page{func_index}_{part}_{i}"
        last = f"(.Lfunc_end{func_index}-{here}-9)"  # from the next instruction on
        most = min(page, max_bytes - off) // (1 << line_shift) - 1
        count = f"({most}-max(0,{most}-(max(0,{last}-{off})>>{line_shift})))"
        start = f"({off}-max(0,{off}-{last}))"
        lines.append(f"{here}:")
        lines.append(f".long 0xF404A000|({count}<<6), 0xF8000000|{start}")
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="\n".join(lines),
        constraints="",
        has_side_effects=True,
        is_align_stack=False,
    )


def hold_sgprs(values) -> None:
    """Keep uniform values in their registers up to here."""
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[as_ir_value(v) for v in values],
        asm_string="",
        constraints=",".join("s" for _ in values),
        has_side_effects=True,
        is_align_stack=False,
    )


def load_sgprs(addrs) -> list:
    """The i32 at each of these uniform addresses, past the queue of the vector loads."""
    n = len(addrs)
    lines = [f"s_load_b32 ${i}, ${n + i}, 0x0" for i in range(n)]
    # The wait belongs to the loads: LLVM does not know about them and could copy the
    # registers too early.
    op = llvm_dialect.InlineAsmOp(
        res=llvm_dialect.StructType.get_literal([T.i32] * n),
        operands_=[as_ir_value(fx.Int64(a)) for a in addrs],
        asm_string="\n".join([*lines, "s_wait_kmcnt 0x0"]),
        constraints=",".join(["=&s"] * n + ["s"] * n + ["~{memory}"]),
        has_side_effects=True,
        is_align_stack=False,
    )
    return [fx.Int32(llvm_dialect.extractvalue(T.i32, op.res, [i])) for i in range(n)]


def row_xor(value, mask: int) -> fx.Int32:
    """The i32 of lane ``lane ^ mask``, within 16 lanes. LLVM folds it into its user."""
    mask = _check_int("mask", mask, 1, 15)
    src = _i32_int_ir(value)
    row_xmask = 0x160 | mask  # DPP control
    return fx.Int32(rocdl.update_dpp(T.i32, src, src, row_xmask, 0xF, 0xF, True))


def other_half(value) -> fx.Int32:
    """The i32 of the same lane in the other 16 lanes."""
    src = _i32_int_ir(value)
    low, high = fx.Int32(0x76543210), fx.Int32(0xFEDCBA98 - (1 << 32))
    return fx.Int32(
        rocdl.permlanex16(
            T.i32, src, src, as_ir_value(low), as_ir_value(high), False, False
        )
    )


def unlikely(cond) -> fx.Boolean:
    """*cond* of a branch whose code goes behind the rest of the kernel."""
    never = as_ir_value(fx.Boolean(False))
    return fx.Boolean(llvm_dialect.intr_expect(as_ir_value(cond), never))


def hold_vgprs(values) -> None:
    """Keep values in vector registers up to here: they are computed before."""
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[as_ir_value(v) for v in values],
        asm_string="",
        constraints=",".join("v" for _ in values),
        has_side_effects=True,
        is_align_stack=False,
    )


def _tensor_op(name: str, groups) -> None:
    """One piece of code, so that nothing gets between the instructions: without a v_nop
    directly behind it, a context save in the middle of the kernel can drop a tensor
    operation that is already issued. LLVM puts the wait in front of every tensor
    operation that it knows, at most 11 may be under way."""
    groups = [as_ir_value(g) for g in groups]
    registers = ", ".join(f"${i}" for i in range(len(groups)))
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=groups,
        asm_string=f"s_wait_tensorcnt 10\n\t{name} {registers}\n\tv_nop",
        constraints=",".join(["s"] * len(groups) + ["~{memory}"]),
        has_side_effects=True,
        is_align_stack=False,
    )


def tensor_load(*groups) -> None:
    """Start a load to LDS. *groups*: two or four words of the descriptor, uniform. Its
    end is seen with ``s_wait_tensorcnt``."""
    _tensor_op("tensor_load_to_lds", groups)


def tensor_store(*groups) -> None:
    """Start a store from LDS, as :func:`tensor_load`."""
    _tensor_op("tensor_store_from_lds", groups)


def memory_order() -> None:
    """Loads and stores stay on their side of this point. For waits and barriers, which
    LLVM does not take for accesses to memory."""
    llvm_dialect.InlineAsmOp(
        res=None,
        operands_=[],
        asm_string="",
        constraints="~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )


__all__ = [
    "cmp4_masks",
    "cndmask_b32",
    "dpp8_sel",
    "ds_add_rtn_u32_masked",
    "ds_add_u32_masked",
    "ds_or_b32_masked",
    "ds_store_2addr_b32_masked",
    "ds_store_2addr_stride64_b32",
    "ds_store_2addr_stride64_b32_masked",
    "ds_store_2addr_stride64_b32_masked4",
    "ds_store_b32_masked",
    "ds_store_b64_masked",
    "fma_mix_f32_bf16_hi",
    "fma_mix_f32_bf16_lo",
    "hold_sgprs",
    "hold_vgprs",
    "inverse_ballot_w32",
    "load_sgprs",
    "memory_order",
    "mov_dpp8",
    "opaque_sgpr_i32",
    "opaque_sgpr_i64",
    "other_half",
    "pk_max_u16",
    "pk_max_u16_both",
    "prefetch_long_code",
    "row_xor",
    "set_wave_sched_mode",
    "tensor_load",
    "tensor_store",
    "unlikely",
]
