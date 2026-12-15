"""Shared utilities for gfx1250 GEMM kernels (fp16 / mxfp4 / mxfp8)."""

import os
from collections import namedtuple

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as llvm_dialect
from flydsl.expr import as_ir_value, gpu, range_constexpr, rocdl
from flydsl.expr.rocdl import cluster, tdm_ops
from flydsl.expr.typing import T

from .act import sigmoid_f32
from .kernels_common import LOG2E


def get_flush_lds_size(num_waves: int) -> int:
    """Return scratch bytes for flush_lds_store, with a private dword per wave."""
    FLUSH_LANES = 5
    BANKS = 64
    DWORD_BYTES = 4
    STRIDE_BYTES = BANKS * DWORD_BYTES
    ALIGNMENT = 16
    assert 1 <= num_waves <= BANKS
    size = (FLUSH_LANES - 1) * STRIDE_BYTES + num_waves * DWORD_BYTES
    return (size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def flush_lds_store(flush_addr):
    """Flush gfx1250 wave32 LDS stores before a subsequent TDM store.

    Working hypothesis: DS loads may see pending stores through forwarding,
    while TDM may not share that path and can observe stale LDS data. This is
    not yet a confirmed hardware explanation for the concurrent replay failure.

    Call convergently after the payload stores and before the workgroup barrier
    handing LDS to TDM. This does not replace cross-wave synchronization.

    Args:
        flush_addr: Uniform LDS byte address, aligned to four bytes. The caller
            must reserve five unused dwords at offsets 0, 256, 512, 768, 1024,
            disjoint from live data and every other wave's scratch addresses.

    """
    # TODO: Record the first verified compiler fix version; none exists yet.
    _FLYDSL_LDS_STORE_FIX_VERSION = None
    FLUSH_LANES = 5
    STRIDE_BYTES = 64 * 4
    # No stable FlyDSL API expresses this hardware workaround: five deliberately
    # bank-conflicting stores followed by a read and drain. Keep EXEC changes
    # and the DS sequence in one asm, with memory ordering visible to LLVM.
    # EXEC is restored inside the asm, so it is not an outgoing clobber.
    # LLVM cannot insert waits within inline asm: address dependencies need
    # explicit ALU waits, including in expert scheduling mode.
    llvm_dialect.InlineAsmOp(
        res=ir.Type.parse("!llvm.struct<(i32, i32, i32)>"),
        operands_=[as_ir_value(fx.Int32(flush_addr))],
        asm_string=(
            "s_mov_b32 $0, exec_lo\n"
            f"s_mov_b32 exec_lo, 0x{(1 << FLUSH_LANES) - 1:x}\n"
            "v_mbcnt_lo_u32_b32 $1, -1, 0\n"
            "s_wait_alu depctr_va_vdst(0)\n"
            f"v_lshlrev_b32 $1, {STRIDE_BYTES.bit_length() - 1}, $1\n"
            "s_wait_alu depctr_va_vdst(0)\n"
            "v_add_nc_u32 $1, $3, $1\n"
            "v_mov_b32 $2, 0\n"
            "s_wait_alu depctr_va_vdst(0)\n"
            "ds_store_b32 $1, $2\n"
            "ds_load_b32 $2, $1\n"
            "s_mov_b32 exec_lo, $0\n"
            "s_wait_dscnt 0"
        ),
        constraints="=&s,=&v,=&v,s,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
    )


def make_lds_copy_ops(bits):
    """Create one reusable layout/copy atom and return its load/store callables."""
    assert bits in (32, 64, 128), f"bits must be 32/64/128, got {bits}"
    elem_count = bits // fx.Int32.width
    layout = fx.make_layout(elem_count, 1)
    atom = fx.make_copy_atom(fx.UniversalCopy(bits), fx.Int32)
    ptr_ty = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type,
        address_space=fx.AddressSpace.Shared,
        alignment=bits // 8,
    )

    def _view(lds_base_idx, byte_offset):
        addr_i32 = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
        ptr = fx.inttoptr(ptr_ty, addr_i32)
        return fx.Tensor(fx.make_view(ptr, layout))

    def load(lds_base_idx, byte_offset):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        fx.copy(atom, _view(lds_base_idx, byte_offset), rmem)
        return rmem.load()

    def store(lds_base_idx, byte_offset, data):
        rmem = fx.make_rmem_tensor(layout, fx.Int32)
        rmem.store(data)
        fx.copy(atom, rmem, _view(lds_base_idx, byte_offset))

    return load, store


def make_gemm_grid(
    M,
    N,
    tile_m,
    tile_n,
    cluster_m,
    *,
    split_k=1,
    persistent_n_tiles=1,
    fused_splitk=False,
):
    """Pad M to whole clusters and split long grids without duplicating tiles.

    Fused split-K reserves grid.z for the K splits of one tile. Other grids
    may put exact chunks of M there, keeping grid.x in whole cluster rows.
    """
    rows = fx.ceildiv(M, tile_m)
    rows = fx.ceildiv(fx.max(rows, 1), cluster_m) * cluster_m
    run = rows
    if not fused_splitk:
        divisor = rows & -rows
        capped = fx.min(divisor, 32)
        fits = (capped % cluster_m) == 0
        run = ((rows > 32) & (divisor >= 8) & fits).select(capped, rows)
    return run, fx.ceildiv(N, tile_n) // persistent_n_tiles, (rows // run) * split_k


def make_sgpr_opaque(val_i32):
    """Return ``val_i32`` unchanged but hidden from constant folding.

    A constexpr-unrolled region turns an LDS stage base (``base_ptr + s*PITCH``,
    where ``base_ptr`` is LDS offset 0) into a literal, so the backend folds it
    into every ds_load address and emits one v_add per load instead of one base
    register plus 16-bit ``offset:`` immediates -- the shape a rolled loop gets
    for free by keeping the stage in an SGPR. Routing the base through an
    "=s,s" asm gives the result no known definition, so the fold cannot happen.

    Emits no instruction.
    """
    op = llvm_dialect.InlineAsmOp(
        res=T.i32,
        operands_=[as_ir_value(val_i32)],
        asm_string="",
        constraints="=s,s",
        has_side_effects=False,
        is_align_stack=False,
    )
    return op.res


#: Kernels call prefetch_kernel_code at entry and add ``_ipf`` to their name.
INST_PREFETCH = os.environ.get("AITER_FLYDSL_INST_PREFETCH", "1") == "1"
# One s_prefetch_inst covers at most 32 lines of 128 B. The instruction cache is 64 KB, so only the head of a
# kernel larger than the cap is prefetched.
KERNEL_PREFETCH_MAX_BYTES = 56 * 1024
_PREFETCH_CHUNK_SHIFT = 12
_HWREG_MODE_SCALAR_PREFETCH_EN = 1 | (24 << 6)  # hwreg(HW_REG_MODE, 24, 1)


def _kernel_code_span(func_index):
    """(entry address, code bytes up to the end of the function).

    FlyDSL has no s_getpc or code-size query; only the assembler knows where the function ends,
    as .Lfunc_end<position of the function in its module>.
    """

    def asm(res, text, constraints="=s"):
        return llvm_dialect.InlineAsmOp(
            res=res,
            operands_=[],
            asm_string=text,
            constraints=constraints,
            has_side_effects=True,
            is_align_stack=False,
        ).res

    label = f".Lkprefetch{func_index}"
    pc = asm(T.i64, f"{label}:\ns_getpc_b64 $0")  # the address after the label
    size = asm(T.i32, f"s_mov_b32 $0, .Lfunc_end{func_index}-{label}")
    return fx.Int64(pc) - 4, fx.Int32(size)


def prefetch_kernel_code(num_waves, func_index=0):
    """Prefetch this kernel's code into the instruction cache; each wave takes every num_waves-th 4 KiB.

    Code that another large kernel evicted from the CU is otherwise refetched line by line in the prologue and
    epilogue. s_prefetch_inst is a no-op unless MODE.SCALAR_PREFETCH_EN is set, and a wave only starts with it set
    if it is the first of its program on the WGP, so set it first.

    ``func_index`` is the kernel's position among the functions of its module, in definition order.
    """
    # FlyDSL has no s_setreg or s_prefetch_inst wrapper, so these are the LLVM intrinsics.
    mode_en = fx.Int32(_HWREG_MODE_SCALAR_PREFETCH_EN).ir_value()
    llvm_dialect.call_intrinsic(
        None, "llvm.amdgcn.s.setreg", [mode_en, fx.Int32(1).ir_value()], [], []
    )
    start, size = _kernel_code_span(func_index)
    cap = fx.Int32(KERNEL_PREFETCH_MAX_BYTES)
    span = (size < cap).select(size, cap)
    last_line = ((span - 1) >> 7) << 7
    wave = fx.Int32(rocdl.wave_id())
    chunks = KERNEL_PREFETCH_MAX_BYTES >> _PREFETCH_CHUNK_SHIFT
    for i in range_constexpr(-(-chunks // num_waves)):
        off = (fx.Int32(i * num_waves) + wave) << _PREFETCH_CHUNK_SHIFT
        off = (off < last_line).select(
            off, last_line
        )  # chunks past the end repeat the last line
        lines = (span - off + 127) >> 7
        lines = (lines < 32).select(lines, fx.Int32(32)) - 1
        ptr = llvm_dialect.IntToPtrOp(
            llvm_dialect.PointerType.get(address_space=1),
            (start + fx.Int64(off)).ir_value(),
        ).result
        llvm_dialect.call_intrinsic(
            None, "llvm.amdgcn.s.prefetch.inst.p1", [ptr, lines.ir_value()], [], []
        )


def _lds_ptr(lds_base_idx, byte_offset, element_type, alignment):
    """Materialize an aligned LDS pointer from a pre-extracted byte base."""
    lds_ptr_ty = fx.PointerType.get(element_type, fx.AddressSpace.Shared, alignment)
    total_byte = fx.Int32(lds_base_idx) + fx.Int32(byte_offset)
    return fx.inttoptr(lds_ptr_ty, total_byte)


def lds_load_b128_raw(lds_base_idx, byte_offset):
    """Load 16 bytes from LDS using a pre-extracted byte base."""
    vec_type = fx.Vector.make_type(4, fx.Int32)
    ptr_val = _lds_ptr(lds_base_idx, byte_offset, fx.Int32.ir_type, 16)
    return as_ir_value(fx.ptr_load(ptr_val, result_type=vec_type))


def lds_load_b32_raw(lds_base_idx, byte_offset):
    """Load 4 bytes from LDS as ``i32`` using a pre-extracted base index."""
    ptr_val = _lds_ptr(lds_base_idx, byte_offset, fx.Int32.ir_type, 4)
    return as_ir_value(fx.ptr_load(ptr_val))


def lds_store_b128_raw(lds_base_idx, byte_offset, data):
    """Store 16 bytes to LDS using a pre-extracted byte base."""
    ptr_val = _lds_ptr(lds_base_idx, byte_offset, fx.Int32.ir_type, 16)
    fx.ptr_store(as_ir_value(data), ptr_val)


def workgroup_barrier(use_cluster=False):
    """Issue the appropriate barrier for LDS visibility.

    Cluster mode layers an inter-workgroup barrier on top of the regular
    workgroup barrier protocol, so call sites can treat it as a single
    "LDS is now readable" fence.
    """
    if use_cluster:
        cluster.cluster_barrier()
    else:
        gpu.barrier()


def pipeline_fence(outstanding=0, use_cluster=False):
    """Fused READY+REUSE fence for gfx1250 multi-buffer pipeline.

    Issues ``s_wait_tensorcnt`` followed by the appropriate barrier.
    """
    tdm_ops.tensor_wait(outstanding)
    workgroup_barrier(use_cluster=use_cluster)


WGP_BARRIER_ID = -1


def pipeline_fence_signal(outstanding=0, use_cluster=False):
    """Signal the first half of a split pipeline fence."""
    tdm_ops.tensor_wait(outstanding)
    rocdl.s_barrier_signal(WGP_BARRIER_ID)
    if use_cluster:
        cluster.cluster_signal_once_per_wg()


def pipeline_fence_wait(use_cluster=False):
    """Wait for the second half of a split pipeline fence."""
    rocdl.s_barrier_wait(WGP_BARRIER_ID)
    if use_cluster:
        cluster.cluster_wait()


def grouped_tile_owner(arg_psum, blk_m, n_experts, m_align=0, wave_size=32):
    """Owner of the M tile at row ``blk_m`` in a contiguous psum layout.

    ``arg_psum`` is int32 ``[n_experts]`` with the end row of each expert; an
    expert starts on a multiple of ``m_align`` (the tile M when 0). Returns
    ``(expert, rows)`` with ``rows <= 0`` for a tile that has no rows.
    """
    i32_ptr = fx.PointerType.get(
        elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Global, alignment=4
    )
    psum = fx.recast_iter(i32_ptr, arg_psum)
    lane = fx.Int32(fx.thread_idx.x) % wave_size
    # psum is sorted: the owner is the count of experts that end at or before blk_m.
    hits = fx.Int32(0)
    for i in range_constexpr((n_experts + wave_size - 1) // wave_size):
        e_idx = lane + i * wave_size
        e_ok = e_idx < n_experts
        end_e = fx.Int32(psum[e_ok.select(e_idx, n_experts - 1)])
        hits = hits + (e_ok & (end_e <= blk_m)).select(1, 0)
    for sh in range_constexpr(int.bit_length(wave_size) - 1):
        hits = hits + hits.shuffle_xor(fx.Int32(1 << sh), fx.Int32(wave_size))
    expert = rocdl.readfirstlane(T.i32, hits)
    in_range = expert < n_experts
    expert = in_range.select(expert, n_experts - 1)
    rows = in_range.select(fx.Int32(psum[expert]) - blk_m, 0)
    if m_align:
        prev = (expert > 0).select(expert - 1, 0)
        start = (fx.Int32(psum[prev]) + (m_align - 1)) // m_align * m_align
        start = (expert > 0).select(start, 0)
        rows = (blk_m >= start).select(rows, 0)
    return expert, rows


def fmin_f32(a, b):
    """Scalar f32 min (maps to v_min_num_f32)."""
    return fx.minnumf(fx.Float32(a), fx.Float32(b))


def fclamp_f32(x, lo, hi):
    """Scalar f32 clamp via v_med3_num_f32."""
    return fx.Float32(
        rocdl.fmed3(T.f32, as_ir_value(x), as_ir_value(lo), as_ir_value(hi))
    )


def _fma_f32(a, b, c):
    """Evaluate ``a * b + c`` as one fused f32 operation."""
    return fx.Float32(fx.fma(fx.Float32(a), fx.Float32(b), fx.Float32(c)))


def fused_silu_swiglu_elem(g, u, *, swiglu, limit_f32, neg_limit_f32):
    """One (gate, up) pair -> fused silu or swiglu scalar (gpt-oss clamp).

    Uses v_tanh_f32 (1 TRANS op) instead of exp2+rcp (2 TRANS ops):
        sigmoid(x) = 0.5*(1 + tanh(x/2))
    """
    _one = fx.Float32(1.0)
    _half = fx.Float32(0.5)
    g = fmin_f32(g, limit_f32)
    u = fclamp_f32(u, neg_limit_f32, limit_f32)
    half_gate = g * _half
    if swiglu:
        th = fx.Float32(rocdl.tanh(T.f32, as_ir_value(half_gate * fx.Float32(1.702))))
        return _fma_f32(half_gate, th, half_gate) * (u + _one)
    th = fx.Float32(rocdl.tanh(T.f32, as_ir_value(half_gate)))
    return _fma_f32(half_gate, th, half_gate) * u


def _tanh_f32(x, tanh_mul):
    """tanh(x) via the sigmoid identity tanh(z) = 2*sigmoid(2z) - 1.

    ``tanh_mul`` is the caller-hoisted ``-2*log2(e)/beta`` multiplier, so this
    evaluates ``2*rcp(1 + exp2(x * tanh_mul)) - 1`` for ``tanh(x/beta)`` in one
    exp2 + one rcp. Saturating rather than branchy: a large positive argument
    drives exp2 to +inf and rcp(+inf) to 0 (-> -1), a large negative one drives
    exp2 to 0 (-> +1), so no |x| fixup or sign select is needed.
    """
    _one = fx.Float32(1.0)
    _two = fx.Float32(2.0)
    exp_val = fx.Float32(rocdl.exp2(T.f32, as_ir_value(x * tanh_mul)))
    rcp_val = fx.Float32(rocdl.rcp(T.f32, _one + exp_val))
    return _two * rcp_val - _one


# Loop-invariant f32 multipliers for the SiTUv2 epilogue, hoisted out of the
# per-element math by situv2_consts().
SituV2Consts = namedtuple("SituV2Consts", "beta gate_tanh_mul linear_beta up_tanh_mul")


def situv2_consts(beta, linear_beta):
    """Fold the SiTUv2 betas into the per-element multipliers, once per kernel.

    The two reciprocals are taken here with v_rcp_f32 rather than passed in from
    the host: both are uniform across the tile, so this is two extra VALU ops per
    kernel, hoisted out of the inner loop, in exchange for two fewer kernel args
    and no way for a caller to hand in a beta and a reciprocal that disagree.
    v_rcp_f32's ~1 ulp sits far below the MXFP4 quantisation this feeds.

    Hoisting keeps the inner loop at 3 exp2 + 3 rcp per element.
    """
    neg_two_log2e = fx.Float32(-2.0 * LOG2E)
    return SituV2Consts(
        beta=beta,
        gate_tanh_mul=neg_two_log2e * fx.Float32(rocdl.rcp(T.f32, as_ir_value(beta))),
        linear_beta=linear_beta,
        up_tanh_mul=neg_two_log2e
        * fx.Float32(rocdl.rcp(T.f32, as_ir_value(linear_beta))),
    )


def fused_situv2_elem(g, u, *, consts):
    """One (gate, up) pair -> SiTUv2 (Kimi-K3 hidden_act="situ").

        beta * tanh(g/beta) * sigmoid(g) * linear_beta * tanh(u/linear_beta)

    ``consts`` comes from situv2_consts(). No clamp: SiTUv2 is bounded by
    construction, so the swiglu limit does not apply.
    """
    sig = sigmoid_f32(g)
    gate_act = consts.beta * _tanh_f32(g, consts.gate_tanh_mul) * sig
    up_act = consts.linear_beta * _tanh_f32(u, consts.up_tanh_mul)
    return gate_act * up_act


def batched_situv2(pairs, *, consts, range_constexpr):
    """Batched SiTUv2 with pipelined exp2/rcp for better TRANS utilisation.

    Same staging idea as batched_silu_swiglu, over the three transcendental
    pairs SiTUv2 needs per element: sigmoid(gate), tanh(gate/beta) and
    tanh(up/linear_beta). Grouping all exp2s, then all rcps, keeps the TRANS
    unit busy instead of stalling on each dependent pair in turn.

    Args:
        pairs: list of (gate, up) f32 value pairs.
        consts: SituV2Consts from situv2_consts().
        range_constexpr: the FlyDSL ``range_constexpr`` helper.

    Returns:
        list of activated f32 values, same length as *pairs*.
    """
    _one = fx.Float32(1.0)
    _two = fx.Float32(2.0)
    nlog2e = fx.Float32(-LOG2E)
    N = len(pairs)
    # Stage 1: all exp2 arguments, then all exp2.
    args = []
    for i in range_constexpr(N):
        g, u = pairs[i]
        args.append(g * nlog2e)  # sigmoid(gate)
        args.append(g * consts.gate_tanh_mul)  # tanh(gate/beta)
        args.append(u * consts.up_tanh_mul)  # tanh(up/linear_beta)
    rocdl.sched_barrier(0)
    exp_vals = []
    for i in range_constexpr(3 * N):
        exp_vals.append(fx.Float32(rocdl.exp2(T.f32, as_ir_value(args[i]))))
    # Stage 2a: 1 + exp
    rocdl.sched_barrier(0)
    sum_vals = []
    for i in range_constexpr(3 * N):
        sum_vals.append(_one + exp_vals[i])
    # Stage 2b: rcp
    rocdl.sched_barrier(0)
    rcp_vals = []
    for i in range_constexpr(3 * N):
        rcp_vals.append(fx.Float32(rocdl.rcp(T.f32, sum_vals[i])))
    # Stage 3: sigmoid / tanh assembly and the final product.
    rocdl.sched_barrier(0)
    results = []
    for i in range_constexpr(N):
        sig = rcp_vals[3 * i]
        gate_tanh = _two * rcp_vals[3 * i + 1] - _one
        up_tanh = _two * rcp_vals[3 * i + 2] - _one
        gate_act = consts.beta * gate_tanh * sig
        results.append(gate_act * (consts.linear_beta * up_tanh))
    return results


def batched_situv2_gfx1250(pairs, *, consts, range_constexpr):
    """Batched SiTUv2 on v_tanh_f32: 3 TRANS ops an element.

        sigmoid(g) = 0.5 * (1 + tanh(g / 2))
        beta * tanh(g / beta) * sigmoid(g) * linear_beta * tanh(u / linear_beta)

    The 1 / beta multipliers come from situv2_consts() (its tanh multipliers
    are -2 log2(e) / beta). All tanh arguments first, then all tanh, then the
    products, so the TRANS unit runs back to back.

    Args:
        pairs: list of (gate, up) f32 value pairs.
        consts: SituV2Consts from situv2_consts().
        range_constexpr: the FlyDSL ``range_constexpr`` helper.

    Returns:
        list of activated f32 values, same length as *pairs*.
    """
    _one = fx.Float32(1.0)
    _half = fx.Float32(0.5)
    to_inv = fx.Float32(-1.0 / (2.0 * LOG2E))
    inv_beta = consts.gate_tanh_mul * to_inv
    inv_lin = consts.up_tanh_mul * to_inv
    N = len(pairs)
    args = []
    for i in range_constexpr(N):
        g, u = pairs[i]
        args.append(g * _half)  # sigmoid(gate)
        args.append(g * inv_beta)  # tanh(gate / beta)
        args.append(u * inv_lin)  # tanh(up / linear_beta)
    rocdl.sched_barrier(0)
    th = []
    for i in range_constexpr(3 * N):
        th.append(fx.Float32(rocdl.tanh(T.f32, as_ir_value(args[i]))))
    rocdl.sched_barrier(0)
    results = []
    for i in range_constexpr(N):
        sig = _half * (_one + th[3 * i])
        gate_act = consts.beta * th[3 * i + 1] * sig
        results.append(gate_act * (consts.linear_beta * th[3 * i + 2]))
    return results


def batched_silu_swiglu(pairs, *, swiglu, limit_f32, neg_limit_f32, range_constexpr):
    """Batched silu/swiglu with pipelined tanh for better TRANS utilisation.

    Uses v_tanh_f32 (1 TRANS op) instead of exp2+rcp (2 TRANS ops):
        sigmoid(x) = 0.5*(1 + tanh(x/2))

    Tanh is issued in groups of CHUNK; after each group a sched_barrier
    lets the compiler interleave the previous group's VALU consumers
    (add-one, mul-half, final products) with the next group's TRANS
    latency, avoiding a long TRANS-only stall.

    Args:
        pairs: list of (gate, up) f32 value pairs.
        swiglu: True for swiglu, False for silu.
        limit_f32, neg_limit_f32: clamp bounds.
        range_constexpr: the FlyDSL ``range_constexpr`` helper.

    Returns:
        list of activated f32 values, same length as *pairs*.
    """
    _one = fx.Float32(1.0)
    _half = fx.Float32(0.5)
    _half_scale = fx.Float32((1.702 * 0.5) if swiglu else 0.5)
    N = len(pairs)
    CHUNK = 4
    # Stage 1: clamp all pairs
    gs, us = [], []
    for i in range_constexpr(N):
        g = fmin_f32(pairs[i][0], limit_f32)
        u = fclamp_f32(pairs[i][1], neg_limit_f32, limit_f32)
        gs.append(g)
        us.append(u)
    rocdl.sched_barrier(0)
    # Stage 2+3 interleaved: issue CHUNK tanh, then consume previous CHUNK.
    tanh_vals = [None] * N
    results = [None] * N
    n_chunks = (N + CHUNK - 1) // CHUNK
    for c in range_constexpr(n_chunks):
        lo = c * CHUNK
        hi = min(lo + CHUNK, N)
        for i in range_constexpr(lo, hi):
            tanh_vals[i] = fx.Float32(
                rocdl.tanh(T.f32, as_ir_value(gs[i] * _half_scale))
            )
        rocdl.sched_barrier(0)
        prev_lo = (c - 1) * CHUNK if c > 0 else None
        prev_hi = lo if c > 0 else None
        if prev_lo is not None:
            for i in range_constexpr(prev_lo, prev_hi):
                sig = _half * (_one + tanh_vals[i])
                if swiglu:
                    results[i] = gs[i] * sig * (us[i] + _one)
                else:
                    results[i] = gs[i] * sig * us[i]
    # Drain last chunk's VALU
    drain_lo = (n_chunks - 1) * CHUNK
    for i in range_constexpr(drain_lo, N):
        sig = _half * (_one + tanh_vals[i])
        if swiglu:
            results[i] = gs[i] * sig * (us[i] + _one)
        else:
            results[i] = gs[i] * sig * us[i]
    return results


# 6-bit s_wait_dscnt hardware counter ceiling on gfx1250.
DS_WAIT_LIMIT = 63


def cluster_dims_valid(cluster_m: int, cluster_n: int) -> bool:
    """Whether ``(cluster_m, cluster_n)`` fits a gfx1250 2-D cluster (<=16 WGs)."""
    return 1 <= cluster_m < 16 and 1 <= cluster_n < 16 and cluster_m * cluster_n <= 16


def gemm_a8w8_use_quadrant(wmma_m_rep: int, wmma_n_rep: int) -> bool:
    """Whether ``launch_gemm_a8w8`` selects its quadrant compute path."""
    return (
        (wmma_m_rep % 2 == 0)
        and (wmma_n_rep % 2 == 0)
        and (wmma_m_rep * wmma_n_rep >= 8)
    )


def gemm_a8w8_k_pipe_valid(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    m_warp: int,
    n_warp: int,
    k_pipe: int,
    is_mxscale: bool = True,
) -> bool:
    """Whether ``k_pipe`` is valid for ``launch_gemm_a8w8``'s mxscale row path."""
    if not k_pipe:
        return True
    if (
        not is_mxscale
        or k_pipe < 0
        or min(tile_m, tile_n, tile_k, m_warp, n_warp) <= 0
        or tile_k % 128 != 0
    ):
        return False
    wmma_m_rep = tile_m // (m_warp * 16)
    wmma_n_rep = tile_n // (n_warp * 16)
    if wmma_m_rep <= 0 or wmma_n_rep <= 0:
        return False
    return (
        not gemm_a8w8_use_quadrant(wmma_m_rep, wmma_n_rep) and k_pipe <= tile_k // 128
    )


def gemm_a8w8_pipelined_valid(
    tile_k: int,
    use_cluster: bool,
    k_pipe: int = 0,
    b_nt: bool = False,
    *,
    mx32: bool = True,
    preload: bool = False,
    split_k: int = 1,
    fuse_act_mul: bool = False,
    gate_up: bool = False,
    c_cache_modifier: int = 0,
    inline_task: bool = False,
) -> bool:
    """Whether ``launch_gemm_a8w8`` can take its software-pipelined K loop
    (kernelName suffix ``_pl``).

    The loop needs mxfp8_32, no scale preload, no cluster, split_k 1 and
    tile_k >= 256 (two 128-deep k-steps per K-tile). It is a K-step schedule
    of its own, so it does not combine with K-substep pipelining (``_pd``),
    and it has not been run with non-temporal B loads (``_bnt``), with the
    fused SwiGLU epilogue (``fuse_act_mul``), with the gate/up pair epilogue
    (``gate_up``, which carries ``swiglu_limit`` and ``swiglu_oai``), with an
    output cache policy (``c_cache_modifier``) or as a task inlined in another
    kernel (``inline_task``).
    """
    return bool(
        mx32
        and not preload
        and not use_cluster
        and split_k == 1
        and tile_k >= 256
        and not k_pipe
        and not b_nt
        and not fuse_act_mul
        and not gate_up
        and not c_cache_modifier
        and not inline_task
    )


def compute_kernel_k_pair(num_buffers: int, tile_n: int, tile_m: int) -> int:
    """K-tiles the compute-bound kernel stages per TDM super."""
    return 1 if num_buffers == 4 and (tile_m == 256 or tile_n in (256, 320)) else 2


COMPUTE_A8W8_PROFILES = (
    (256, 256, 128, 2, 2, 4),
    (256, 256, 128, 2, 2, 2),
    (256, 128, 128, 2, 2, 4),
    (192, 256, 128, 2, 2, 4),
    (192, 256, 128, 2, 2, 2),
    (192, 128, 128, 2, 2, 3),
    (128, 128, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 4),
    (128, 256, 128, 2, 2, 3),
    (192, 320, 128, 2, 2, 4),
)


L2_PREFETCH_LEAD = 4


def compute_quad_src_c(
    tile_m: int,
    tile_n: int,
    k_pair: int,
    w_scale_32x32: bool,
    k_tiles_class: int,
) -> bool:
    """Use Source C reuse for paired K-tiles with 32x32 scales on 192x128
    and on 128x128 for K classes -2, 1 and 2."""
    return (
        w_scale_32x32
        and k_pair == 2
        and tile_n == 128
        and (tile_m == 192 or (tile_m == 128 and k_tiles_class in (-2, 1, 2)))
    )


def compute_l2_prefetch_cfg_valid(
    tile_m: int,
    *,
    w_scale_32x32: bool,
    a_preshuffle: bool = False,
    persistent_n_tiles: int = 1,
    split_k: int = 1,
    n_major: bool = False,
) -> bool:
    """Whether static compute-kernel configuration supports GL2 prefetch (_l2pf)."""
    return (
        w_scale_32x32
        and not a_preshuffle
        and persistent_n_tiles == 1
        and int(split_k) == 1
        and tile_m < 256
        and not n_major
    )


# Schedule barrier mask allowing VALU/SALU/VMEM/DS overlap while locking WMMA
# issue order (bits 0x1 ALL_ALU, 0x8 MFMA/WMMA, and 0x400 TRANS cleared).
SCHED_BARRIER_LOCK_WMMA = 0x3F6


def k_zigzag_quad_schedule(
    n_m: int, n_n: int, n_fast: bool, k_group: int = 2
) -> list[tuple[int, int, int]]:
    """Return ``(local_k, i, j)`` WMMA issue order for one quadrant.

    Pairs ``k_group`` consecutive K-steps on each accumulator (d1 Source C
    Reuse) with K-zigzag serpentine traversal across the inner axis to preserve
    A/B operand reuse while keeping each outer index contiguous for safe
    rolling fragment overwrite.
    """
    n_outer, n_inner = (n_m, n_n) if n_fast else (n_n, n_m)
    sched: list[tuple[int, int, int]] = []
    tile_pos = 0
    for outer in range(n_outer):
        inners = range(n_inner) if outer % 2 == 0 else range(n_inner - 1, -1, -1)
        for inner in inners:
            i, j = (outer, inner) if n_fast else (inner, outer)
            ks = range(k_group) if tile_pos % 2 == 0 else range(k_group - 1, -1, -1)
            for lk in ks:
                sched.append((lk, i, j))
            tile_pos += 1
    return sched


def emit_mxfp8_group32_quant(lds_c, lds_off, c8, c_off, s8, s_off):
    """Quantize one 32-column group of a C tile in LDS to MXFP8.

    ``lds_c`` is the tile in the output dtype and ``lds_off`` the element
    offset of the group. The 32 e4m3 bytes go to ``c8 + c_off`` and the e8m0
    scale byte to ``s8 + s_off``. The codes match ATOM ``quantize_fp8`` of that
    output: amax floored at 1e-10, scale ``ceil_pow2(amax / 448)``.
    """
    from aiter.ops.flydsl.kernels.quant_utils import (
        emit_cvt_scalef32_pk8_fp8_f32,
        emit_mx_e8m0_scale,
    )
    from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

    vals = [
        fx.Float32(fx.ptr_load(fx.add_offset(lds_c, lds_off + e)))
        for e in range_constexpr(32)
    ]
    amax = abs(vals[0])
    for e in range_constexpr(1, 32):
        amax = fx.maxnumf(amax, abs(vals[e]))
    amax = fx.maxnumf(amax, fx.Float32(1e-10))
    e8 = emit_mx_e8m0_scale(
        amax, mode=MxScaleRoundModeInt.RoundUp, dtype=MxDtypeInt.FP8_E4M3
    )
    scale_f32 = (fx.Int32(e8) << 23).bitcast(fx.Float32)
    for q in range_constexpr(4):
        src8 = fx.Vector.from_elements(
            [vals[q * 8 + t] for t in range_constexpr(8)], fx.Float32
        )
        packed = emit_cvt_scalef32_pk8_fp8_f32(
            src8.ir_value(), scale_f32, v2i32_ty=T.vec(2, T.i32), rocdl=rocdl
        )
        fx.ptr_store(
            fx.Vector(packed).bitcast(fx.Int8), fx.add_offset(c8, c_off + q * 8)
        )
    fx.ptr_store(
        fx.Vector.from_elements([fx.Uint8(e8)], fx.Int8), fx.add_offset(s8, s_off)
    )


__all__ = [
    "COMPUTE_A8W8_PROFILES",
    "DS_WAIT_LIMIT",
    "L2_PREFETCH_LEAD",
    "LOG2E",
    "SCHED_BARRIER_LOCK_WMMA",
    "SituV2Consts",
    "batched_silu_swiglu",
    "batched_situv2",
    "batched_situv2_gfx1250",
    "cluster_dims_valid",
    "compute_kernel_k_pair",
    "compute_l2_prefetch_cfg_valid",
    "compute_quad_src_c",
    "emit_mxfp8_group32_quant",
    "fclamp_f32",
    "fmin_f32",
    "fused_silu_swiglu_elem",
    "fused_situv2_elem",
    "gemm_a8w8_k_pipe_valid",
    "gemm_a8w8_pipelined_valid",
    "gemm_a8w8_use_quadrant",
    "k_zigzag_quad_schedule",
    "lds_load_b32_raw",
    "lds_load_b128_raw",
    "lds_store_b128_raw",
    "make_lds_copy_ops",
    "make_sgpr_opaque",
    "pipeline_fence",
    "pipeline_fence_signal",
    "pipeline_fence_wait",
    "situv2_consts",
    "workgroup_barrier",
]
