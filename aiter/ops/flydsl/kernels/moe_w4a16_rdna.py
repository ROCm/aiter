# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL W4A16 grouped (MoE) GEMM for RDNA3.5 (gfx115x, wave32).

One kernel serves both MoE GEMMs: ``out[r, :] = W[expert(r)] @ x[row(r), :]``
for every routed row ``r``, with rows grouped by expert into 16-row blocks by
``moe_align_block_size``.

A wave computes a 16 x (16 * REG_N) output tile with bf16 WMMA. Weights stay
packed int4 until the WMMA operand: a nibble ``q`` is placed in the mantissa
of the bf16 value ``1 + q / 16`` by shift/mask/or, so no int->float conversion
is needed. Per quantization group the kernel therefore accumulates
``P = sum_k x_k * (1 + q_k / 16)`` and ``S = sum_k x_k`` (WMMA against ones),
and folds scale and zero point in f32:

    sum_k x_k * s * (q_k - zp) = (16 * s) * P - s * (16 + zp) * S

``pack_w4a16_weights`` produces the kernel's weight and coefficient layout.
"""

import functools

import torch

BLOCK_M = 16
REG_N = 4
TILE_N = 16 * REG_N
# K-steps whose loads are kept in flight ahead of the one being computed.
_LOOKAHEAD = 6
# Experts per token of the reduce kernel: every second row of a WMMA A operand.
MAX_REDUCE_ROWS = 8
# Up to this many tokens every routed row gets its own wave (the row and
# reduce kernels); more tokens are grouped into BLOCK_M-row blocks per expert.
# The default; gfx1150 uses 3 at intermediate sizes above 512, gfx1153 1
# there with groups of 128 or more (moe_w4a16_rdna._row_path_max_tokens).
ROW_PATH_MAX_TOKENS = 5

# A packed dword holds the nibbles of four element pairs, pair p at bits 4p
# and 4p + 16. In an operand pair a nibble sits in the top mantissa bits of
# 1.0: (1.0, lowest mantissa bit used) for bf16 and float16.
_OPERAND_FORMAT = {False: (0x3F80, 3), True: (0x3C00, 6)}

# DRAM channels interleave every 256 B on gfx115x. Waves of a launch read
# their tiles in lockstep, so tile strides that are a multiple of 512 B would
# make them all pull from the same channel at the same time.
_CHANNEL_BYTES = 256
# The same holds across experts: the one-token reduce kernel reads the same
# tile offset of every routed expert at once, so the expert stride gets one
# more granule.
_EXPERT_PAD_DWORDS = _CHANNEL_BYTES // 4
# Nibbles pack_w4a16_weights shifts at a time, in whole experts (at least
# one): int64 temporaries of 128 MiB for experts up to this size.
_PACK_CHUNK_NIBBLES = 1 << 24
# slc | dlc: weights of one token are read once, so they are loaded without
# being kept in the caches, like a non-temporal load.
_NON_TEMPORAL = 6


def _tile_stride(payload_dwords: int) -> int:
    """Dwords per tile, padded to an odd multiple of the channel granule."""
    granules = -(-payload_dwords * 4 // _CHANNEL_BYTES)
    return (granules | 1) * _CHANNEL_BYTES // 4


def pad_expert_stride(t: torch.Tensor) -> torch.Tensor:
    """Return ``t`` (``[E, tiles, tile stride]``) as a view of a buffer whose
    expert stride is ``_EXPERT_PAD_DWORDS`` longer."""
    E, flat = t.size(0), t[0].numel()
    extra = _EXPERT_PAD_DWORDS * 4 // t.element_size()
    buf = t.new_zeros((E, flat + extra))
    buf[:, :flat] = t.reshape(E, flat)
    return buf[:, :flat].view(t.shape)


def _expert_stride_dwords(t: torch.Tensor) -> int:
    return t.stride(0) * t.element_size() // 4


def _require(cond, msg: str) -> None:
    """Input validation that also holds under ``python -O``: the buffer
    resources are not bounds checked, so a bad input reads or writes out of
    bounds instead of failing."""
    if not cond:
        raise ValueError(msg)


def _check_coef(coef: torch.Tensor, K: int, group: int, pairs: bool) -> None:
    _require(coef.dtype == torch.float16, "coefficients are packed float16")
    _require(
        group > 0 and group % 16 == 0 and K % group == 0,
        "group size a multiple of 16 dividing K",
    )
    stride = _tile_stride(_coef_tile_dwords(K, group, pairs))
    _require(coef.size(-1) * coef.element_size() == stride * 4, "coefficient layout")


def _check_w(w: torch.Tensor, K: int) -> None:
    _require(w.dtype == torch.int32, "weights are packed int32")
    _require(w.size(-1) == _tile_stride(_w_tile_dwords(K)), "weight layout")


def row_lds_bytes(K: int, group: int) -> int:
    """LDS of the row kernel: one activation row and one group of a tile."""
    return (K // 2 + group * 8) * 4


def reduce_lds_bytes(K: int, top_k: int) -> int:
    """LDS of the reduce kernel: the activation rows of one token."""
    return top_k * K * 2


@functools.cache
def lds_capacity_bytes() -> int:
    from flydsl.runtime.device import get_rocm_arch

    from aiter.jit.utils.lds_capacity import get_lds_capacity_bytes

    return get_lds_capacity_bytes(get_rocm_arch())


def _w_tile_dwords(K: int) -> int:
    return (K // 16) * 16 * 2 * REG_N


def _coef_tile_dwords(K: int, group: int, pairs: bool) -> int:
    return (K // group) * 16 * REG_N * (2 if pairs else 1) // 2


def _kernel_name(
    kind: str, K: int, N: int, group: int, pairs: bool, silu: bool, fp16: bool
) -> str:
    """Symbol name of a kernel build; it is what profiles show."""
    name = f"flydsl_rdna_moe_{kind}_k{K}_n{N}_g{group}"
    name += ("_zp" if pairs else "") + ("_silu" if silu else "")
    return name + ("_f16" if fp16 else "")


def _operand_ops(fp16: bool):
    """``(unpack, wmma, ones)`` for bf16 or float16 activations: ``unpack``
    turns two packed dwords into the WMMA operand ``1 + q / 16``."""
    import flydsl.expr as fx

    one, lsb = _OPERAND_FORMAT[fp16]
    one_pair = one << 16 | one
    mask = (0xF << lsb) * 0x10001
    elem = fx.Float16 if fp16 else fx.BFloat16
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, elem))

    def unpack(wv):
        words = []
        for i in range(2):
            for p in range(4):
                sh = lsb - 4 * p
                w = wv[i] << sh if sh >= 0 else wv[i] >> -sh
                words.append((w & mask) | one_pair)
        return fx.Vector.from_elements(words, fx.Int32).bitcast(fx.Int16)

    def wmma(a, b, acc):
        frag_a = fx.make_rmem_tensor(16, elem)
        frag_a.store(a.bitcast(elem))
        frag_b = fx.make_rmem_tensor(16, elem)
        frag_b.store(b.bitcast(elem))
        frag_c = fx.make_rmem_tensor(8, fx.Float32)
        frag_c.store(acc)
        fx.gemm(atom, frag_c, frag_a, frag_b, frag_c)
        return fx.Vector(frag_c.load())

    return unpack, wmma, fx.full(16, one, fx.Int16)


def _buffer_ptr(t, dtype):
    """Buffer resource over ``t`` addressed in ``dtype`` elements. RDNA
    buffer resources of ``max_size`` are not bounds checked, so callers keep
    offsets in range. bf16/f16 activations are read as dwords; the resource
    addresses bytes, and the pointer alignment only has to admit ``dtype``
    for the recast (the generated buffer loads do not depend on it)."""
    import flydsl.expr as fx

    src = fx.get_iter(fx.rocdl.make_buffer_tensor(t, max_size=True))
    align = max(src.alignment, dtype.width // 8)
    return fx.recast_iter(fx.PointerType.get(dtype.ir_type, src.memspace, align), src)


def _buffer_slice(ptr, dtype, off, vec: int, cache_modifier: int):
    """Copy atom and the ``vec`` elements of ``ptr`` from element ``off``."""
    import flydsl.expr as fx

    # The unit-stride second mode turns a flat element offset into a slice.
    view = fx.make_view(ptr, fx.make_layout((vec, 1), (1, 1)))
    copy = fx.rocdl.BufferCopy(dtype.width * vec, cache_modifier)
    return fx.make_copy_atom(copy, dtype), fx.slice(view, (None, off))


def _buffer_load(ptr, dtype, off, vec: int = 1, cache_modifier: int = 0):
    import flydsl.expr as fx

    atom, src = _buffer_slice(ptr, dtype, off, vec, cache_modifier)
    frag = fx.make_rmem_tensor(vec, dtype)
    fx.copy(atom, src, frag)
    v = fx.Vector(frag.load())
    return v[0] if vec == 1 else v


def _buffer_store(ptr, dtype, value, off, vec: int = 1) -> None:
    import flydsl.expr as fx

    atom, dst = _buffer_slice(ptr, dtype, off, vec, 0)
    frag = fx.make_rmem_tensor(vec, dtype)
    frag.store(fx.Vector.from_elements([value], dtype) if vec == 1 else value)
    fx.copy(atom, frag, dst)


def _lds_dwords(n_dwords: int):
    """Pointer to ``n_dwords`` of LDS, 16 B aligned."""
    import flydsl.expr as fx

    @fx.struct
    class Lds:
        buf: fx.Array[fx.Int32, n_dwords, 16]

    return fx.SharedAllocator().allocate(Lds).peek().buf.ptr


def _lds_load(ptr, dword, n: int):
    import flydsl.expr as fx

    vec = fx.Vector.make_type(n, fx.Int32)
    return fx.Vector(fx.ptr_load(ptr + dword, result_type=vec))


def _lds_store(ptr, dword, value) -> None:
    import flydsl.expr as fx

    fx.ptr_store(value, ptr + dword)


def _scale_terms(c, pairs: bool):
    """Float32 ``(16 s, -s (16 + zp))`` from the loaded ``(16 s, zp)`` or
    ``16 s``. Both terms use the same rounded scale, so weights with
    ``q == zp`` cancel up to the float32 rounding of the sums."""
    import flydsl.expr as fx

    if pairs:
        cf = c.to(fx.Float32)
        return cf[0], cf[0] * (cf[1] * -0.0625 - 1.0)
    s16 = fx.Float16(c).to(fx.Float32)
    return s16, s16 * -1.5


def gate_up_tile_order(n_out: int, device: torch.device) -> torch.Tensor:
    """Column order that puts each gate column 16 * REG_N / 2 columns before
    its up column inside one tile, as the fused SiLU-and-multiply needs."""
    half = TILE_N // 2
    cols = torch.arange(n_out, device=device).view(2, -1, half)
    return cols.transpose(0, 1).reshape(-1)


def pack_w4a16_weights(
    q: torch.Tensor, scale: torch.Tensor, zp: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack unsigned int4 weights for the kernel.

    Args:
        q: ``[E, N, K]`` unsigned nibbles (0..15).
        scale: ``[E, N, K // group]`` group scales; the group size is a
            multiple of 16. ``16 * scale`` is stored as float16: scales
            from 4095 (rounding to inf) are rejected, and scales below
            about 5e-7 lose precision (float16 subnormals).
        zp: ``[E, N, K // group]`` group zero points (0..15), or None for
            symmetric weights (zero point 8).

    Returns:
        Per ``(expert, 64-column tile)`` rows of dwords: ``w`` int32 with the
        nibbles ordered ``[K/16, REG_N, 16, 2]`` and ``coef`` float16 pairs
        ``(16 s, zp)`` ordered ``[K/group, REG_N, 16]``. Rows are padded
        to the tile stride. Without ``zp`` only ``16 s`` is stored: the second
        coefficient is -1.5 times the first.

    """
    E, N, K = q.shape
    # [E, N, K // group]; checkpoints often store scales as [K // group, N].
    _require(scale.dim() == 3 and scale.shape[:2] == q.shape[:2], "scale shape")
    G = scale.shape[2]
    _require(G > 0 and K % G == 0, "scale groups must divide K")
    # Values outside a nibble would spill into the neighbouring ones.
    _require(int(q.min()) >= 0 and int(q.max()) <= 15, "q must be in 0..15")
    if zp is not None:
        _require(zp.shape == scale.shape, "zp must have the shape of scale")
        _require(int(zp.min()) >= 0 and int(zp.max()) <= 15, "zp must be in 0..15")
    tiles = N // TILE_N
    _require(
        N % TILE_N == 0 and K % G == 0 and (K // G) % 16 == 0,
        "N a multiple of 64, group size a multiple of 16 dividing K",
    )
    # [E, tile, rn, lane, kstep, dword, half, pair] -> nibble at 4 * pair + 16 * half
    qv = q.reshape(E, tiles, REG_N, 16, K // 16, 2, 4, 2)
    pair = torch.arange(4, device=q.device).view(4, 1)
    half = torch.arange(2, device=q.device).view(1, 2)
    w = torch.empty(qv.shape[:-2], dtype=torch.int32, device=q.device)
    # A few experts at a time: int64 temporaries of a whole 256-expert layer
    # take 8 GiB, more than a 16 GB APU has free.
    step = max(1, _PACK_CHUNK_NIBBLES // max(1, N * K))
    for e in range(0, E, step):
        part = (qv[e : e + step].to(torch.int64) << (4 * pair + 16 * half)).sum(
            dim=(-1, -2)
        )
        w[e : e + step] = torch.where(part >= 2**31, part - 2**32, part)
    w = w.permute(0, 1, 4, 2, 3, 5).reshape(E, tiles, -1)

    s16 = (16.0 * scale.to(torch.float32)).to(torch.float16)
    # Rejected rather than packed as inf: the kernel would compute inf - inf.
    _require(bool(s16.isfinite().all()), "16 * scale overflows float16")
    coef = s16.unsqueeze(-1)
    if zp is not None:
        # zp is exact in float16; the kernel derives -s (16 + zp) from 16 s.
        coef = torch.cat((coef, zp.to(torch.float16).unsqueeze(-1)), dim=-1)
    coef = coef.view(E, tiles, REG_N, 16, G, -1).permute(0, 1, 4, 2, 3, 5)
    coef = coef.reshape(E, tiles, -1)

    def _pad(t: torch.Tensor, dwords: int) -> torch.Tensor:
        per_dword = 4 // t.element_size()
        extra = (_tile_stride(dwords) - dwords) * per_dword
        return torch.nn.functional.pad(t, (0, extra)).contiguous()

    return (
        _pad(w, _w_tile_dwords(K)),
        _pad(coef, _coef_tile_dwords(K, K // G, zp is not None)),
    )


@functools.cache
def _build_gemm(
    K: int,
    N: int,
    x_row_div: int,
    group: int,
    silu_mul: bool,
    w_expert: int,
    c_expert: int,
    coef_pairs: bool,
    fp16: bool,
):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    _require(
        K % group == 0 and group % 16 == 0 and N % TILE_N == 0,
        "group size a multiple of 16 dividing K, N a multiple of 64",
    )
    out_type = fx.Float16 if fp16 else fx.BFloat16
    n_groups = K // group
    steps = group // 16  # WMMA K-steps per group
    k_dwords = K // 2
    w_step = 16 * 2 * REG_N  # dwords per K-step of one output tile
    w_tile = _tile_stride(_w_tile_dwords(K))
    # Coefficient offsets are in float16 elements.
    cw = 2 if coef_pairs else 1
    c_group = 16 * REG_N * cw
    c_tile = 2 * _tile_stride(_coef_tile_dwords(K, group, coef_pairs))
    c_expert *= 2
    # With ``silu_mul`` a tile holds gate columns then the matching up columns.
    out_reg = REG_N // 2 if silu_mul else REG_N
    n_out = N // 2 if silu_mul else N
    name = _kernel_name("gemm", K, N, group, coef_pairs, silu_mul, fp16)

    @flyc.kernel(name=name)
    def gemm_kernel(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_coef: fx.Tensor,
        arg_ids: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_num_valid: fx.Tensor,
        n_rows: fx.Int32,
    ):
        lane = fx.thread_idx.x
        tile_n = fx.block_idx.x
        block_m = fx.block_idx.y
        lane16 = lane % 16
        klane = lane // 16

        out_ptr = _buffer_ptr(arg_out, out_type)
        x_ptr = _buffer_ptr(arg_x, fx.Int32)
        w_ptr = _buffer_ptr(arg_w, fx.Int32)
        c_ptr = _buffer_ptr(arg_coef, fx.Float16)
        ids_ptr = _buffer_ptr(arg_ids, fx.Int32)
        eid_ptr = _buffer_ptr(arg_expert_ids, fx.Int32)
        nv_ptr = _buffer_ptr(arg_num_valid, fx.Int32)

        num_valid = _buffer_load(nv_ptr, fx.Int32, 0)
        row0 = block_m * BLOCK_M
        # Padding blocks and blocks without an expert (id -1) run zero groups
        # and store nothing.
        expert = _buffer_load(eid_ptr, fx.Int32, block_m)
        block_valid = (row0 < num_valid) & (expert >= 0)
        expert = block_valid.select(expert, fx.Int32(0))
        rid = _buffer_load(ids_ptr, fx.Int32, row0 + lane16)
        x_row = (block_valid & (rid < n_rows)).select(rid // x_row_div, fx.Int32(0))
        x_base = x_row * k_dwords
        w_base = expert * w_expert + tile_n * w_tile + lane16 * 2
        c_base = expert * c_expert + tile_n * c_tile + lane16 * cw

        zero = fx.full(8, 0.0, fx.Float32)

        def load_step(kstep):
            """Issue the loads of one K-step: 2 x and REG_N w vectors."""
            vecs = [
                _buffer_load(x_ptr, fx.Int32, x_base + kstep * 8 + j * 4, vec=4)
                for j in range_constexpr(2)
            ]
            for rn in range_constexpr(REG_N):
                vecs.append(
                    _buffer_load(
                        w_ptr, fx.Int32, w_base + kstep * w_step + rn * 32, vec=2
                    )
                )
            return vecs

        def load_coef(g):
            return [
                _buffer_load(
                    c_ptr, fx.Float16, c_base + g * c_group + rn * (16 * cw), vec=cw
                )
                for rn in range_constexpr(REG_N)
            ]

        unpack, wmma, ones = _operand_ops(fp16)

        # The loads of the next _LOOKAHEAD K-steps stay in flight while a step
        # is computed; across groups they are carried as loop state.
        n_ksteps = K // 16
        n_step_loads = 2 + REG_N
        n_iter = block_valid.select(fx.Int32(n_groups), fx.Int32(0))
        init = [zero for _ in range_constexpr(REG_N)]
        for d in range_constexpr(_LOOKAHEAD):
            init = init + load_step(fx.Int32(d % n_ksteps))
        init = init + load_coef(fx.Int32(0))
        for i, state in range(0, n_iter, 1, init=init):  # type: ignore[call-overload]
            tot = list(state[:REG_N])
            queue = list(state[REG_N:-REG_N])
            coef = list(state[-REG_N:])
            g = fx.Int32(i)
            # Loads past the end repeat the last ones, which are cached.
            coef_next = load_coef((g + 1 < n_groups).select(g + 1, g))

            acc = [zero for _ in range_constexpr(REG_N)]
            xsum = zero
            for step in range_constexpr(steps):
                ahead = g * steps + (step + _LOOKAHEAD)
                ahead = (ahead < n_ksteps).select(ahead, fx.Int32(n_ksteps - 1))
                queue = queue + load_step(ahead)
                cur = queue[:n_step_loads]
                queue = queue[n_step_loads:]
                a = cur[0].shuffle(cur[1], list(range(8))).bitcast(fx.Int16)
                xsum = wmma(a, ones, xsum)
                for rn in range_constexpr(REG_N):
                    wv = cur[2 + rn]
                    acc[rn] = wmma(a, unpack(wv), acc[rn])
            for rn in range_constexpr(REG_N):
                s16, szp = _scale_terms(coef[rn], coef_pairs)
                s16 = fx.full(8, s16, fx.Float32)
                szp = fx.full(8, szp, fx.Float32)
                tot[rn] = fx.fma(acc[rn], s16, fx.fma(xsum, szp, tot[rn]))
            results = yield tot + queue + coef_next
        tot = list(results[:REG_N])
        if silu_mul:
            tot = [
                tot[rn] / (1.0 + fx.exp(-tot[rn])) * tot[rn + out_reg]
                for rn in range_constexpr(out_reg)
            ]

        for si in range_constexpr(8):
            out_rid = _buffer_load(ids_ptr, fx.Int32, row0 + 2 * si + klane)
            # RDNA buffer resources are not bounds checked, so padding rows
            # have to be skipped rather than masked.
            if block_valid & (out_rid < n_rows):
                out_base = out_rid * n_out + tile_n * (16 * out_reg) + lane16
                for rn in range_constexpr(out_reg):
                    _buffer_store(
                        out_ptr, out_type, tot[rn][si].to(out_type), out_base + rn * 16
                    )

    @flyc.jit
    def launch(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_coef: fx.Tensor,
        arg_ids: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_num_valid: fx.Tensor,
        n_rows: fx.Int32,
        n_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        gemm_kernel(
            arg_out,
            arg_x,
            arg_w,
            arg_coef,
            arg_ids,
            arg_expert_ids,
            arg_num_valid,
            n_rows,
        ).launch(grid=(N // TILE_N, n_blocks, 1), block=(32, 1, 1), stream=stream)

    return launch


def _copy_to_lds(lds, src, n_dwords: int, lane, base=0) -> None:
    """Copy ``n_dwords`` of a dword buffer from dword ``base`` to the start of
    LDS, 4 dwords per lane and round."""
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    for j in range_constexpr(-(-n_dwords // 128)):
        idx = lane * 4 + j * 128
        idx = (idx < n_dwords).select(idx, fx.Int32(n_dwords - 4))
        _lds_store(lds, idx, _buffer_load(src, fx.Int32, base + idx, vec=4))


@functools.cache
def _build_gemm_row(
    K: int,
    N: int,
    x_row_div: int,
    group: int,
    silu_mul: bool,
    w_expert: int,
    c_expert: int,
    coef_pairs: bool,
    fp16: bool,
):
    """``out[r] = W[expert_ids[r]] @ x[r // x_row_div]``, one row per block.

    A wave needs each weight in two lanes, as WMMA operands are laid out, but
    it loads a group of K-steps with 32 distinct lanes (512 B per load) into
    LDS and reads the operands from there. The activations are in LDS too.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    _require(
        K % group == 0 and group % 16 == 0 and N % TILE_N == 0,
        "group size a multiple of 16 dividing K, N a multiple of 64",
    )
    out_type = fx.Float16 if fp16 else fx.BFloat16
    n_groups = K // group
    steps = group // 16
    k_dwords = K // 2
    w_step = 16 * 2 * REG_N
    chunk = steps * w_step  # dwords of one group of one tile
    w_tile = _tile_stride(_w_tile_dwords(K))
    # Coefficient offsets are in float16 elements.
    cw = 2 if coef_pairs else 1
    c_group = 16 * REG_N * cw
    c_tile = 2 * _tile_stride(_coef_tile_dwords(K, group, coef_pairs))
    c_expert *= 2
    out_reg = REG_N // 2 if silu_mul else REG_N
    n_out = N // 2 if silu_mul else N
    _require(row_lds_bytes(K, group) <= lds_capacity_bytes(), "row kernel LDS")
    # One wave per workgroup: workgroups of several waves (and their larger
    # LDS allocation) cost up to 5% of a decode step. Declaring the block
    # size matters here (59 vs 64 us per layer at K=2048, N=1024); on the
    # reduce kernel the same declaration is slower.
    lds_dwords = k_dwords + chunk
    name = _kernel_name("row", K, N, group, coef_pairs, silu_mul, fp16)

    @flyc.kernel(name=name, known_block_size=[32, 1, 1])
    def row_kernel(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_coef: fx.Tensor,
        arg_expert_ids: fx.Tensor,
    ):
        lane = fx.thread_idx.x
        tile_n = fx.block_idx.x
        row = fx.block_idx.y
        lane16 = lane % 16
        klane = lane // 16

        out_ptr = _buffer_ptr(arg_out, out_type)
        x_ptr = _buffer_ptr(arg_x, fx.Int32)
        w_ptr = _buffer_ptr(arg_w, fx.Int32)
        c_ptr = _buffer_ptr(arg_coef, fx.Float16)
        eid_ptr = _buffer_ptr(arg_expert_ids, fx.Int32)

        # Rows without an expert (id -1) run zero groups and store zeros.
        expert = _buffer_load(eid_ptr, fx.Int32, row)
        valid = expert >= 0
        expert = valid.select(expert, fx.Int32(0))
        w_base = expert * w_expert + tile_n * w_tile
        c_base = expert * c_expert + tile_n * c_tile + lane16 * cw

        lds = _lds_dwords(lds_dwords)
        _copy_to_lds(lds, x_ptr, k_dwords, lane, (row // x_row_div) * k_dwords)

        def load_chunk(start, spread):
            """Loads of one group; with ``spread`` 0 all lanes load the same
            16 B, for the group after the last."""
            return [
                _buffer_load(
                    w_ptr,
                    fx.Int32,
                    w_base + start + (lane * 4 + s * w_step) * spread,
                    vec=4,
                    cache_modifier=_NON_TEMPORAL,
                )
                for s in range_constexpr(steps)
            ]

        def load_coef(g):
            return [
                _buffer_load(
                    c_ptr, fx.Float16, c_base + g * c_group + rn * (16 * cw), vec=cw
                )
                for rn in range_constexpr(REG_N)
            ]

        unpack, wmma, ones = _operand_ops(fp16)

        zero = fx.full(8, 0.0, fx.Float32)
        n_iter = valid.select(fx.Int32(n_groups), fx.Int32(0))
        init = [zero for _ in range_constexpr(REG_N)]
        init = init + load_chunk(fx.Int32(0), fx.Int32(1)) + load_coef(fx.Int32(0))
        for i, state in range(0, n_iter, 1, init=init):  # type: ignore[call-overload]
            tot = list(state[:REG_N])
            cur = list(state[REG_N:-REG_N])
            coef = list(state[-REG_N:])
            g = fx.Int32(i)
            for s in range_constexpr(steps):
                _lds_store(lds, lane * 4 + (k_dwords + s * w_step), cur[s])
            more = g + 1 < n_groups
            nxt = load_chunk(
                more.select((g + 1) * chunk, fx.Int32(0)),
                more.select(fx.Int32(1), fx.Int32(0)),
            )
            coef_next = load_coef(more.select(g + 1, g))

            acc = [zero for _ in range_constexpr(REG_N)]
            xsum = zero
            for s in range_constexpr(steps):
                a = _lds_load(lds, (g * steps + s) * 8, 8).bitcast(fx.Int16)
                xsum = wmma(a, ones, xsum)
                for rn in range_constexpr(REG_N):
                    wv = _lds_load(
                        lds, lane16 * 2 + (k_dwords + s * w_step + rn * 32), 2
                    )
                    acc[rn] = wmma(a, unpack(wv), acc[rn])
            for rn in range_constexpr(REG_N):
                s16, szp = _scale_terms(coef[rn], coef_pairs)
                s16 = fx.full(8, s16, fx.Float32)
                szp = fx.full(8, szp, fx.Float32)
                tot[rn] = fx.fma(acc[rn], s16, fx.fma(xsum, szp, tot[rn]))
            results = yield tot + nxt + coef_next
        tot = list(results[:REG_N])
        if silu_mul:
            tot = [
                tot[rn] / (1.0 + fx.exp(-tot[rn])) * tot[rn + out_reg]
                for rn in range_constexpr(out_reg)
            ]

        # Row 0 of the WMMA result is element 0 of the first 16 lanes.
        if klane == 0:
            out_base = row * n_out + tile_n * (16 * out_reg) + lane16
            for rn in range_constexpr(out_reg):
                _buffer_store(
                    out_ptr, out_type, tot[rn][0].to(out_type), out_base + rn * 16
                )

    @flyc.jit
    def launch(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_coef: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        n_rows: fx.Int32,
        stream: fx.Stream,
    ):
        row_kernel(arg_out, arg_x, arg_w, arg_coef, arg_expert_ids).launch(
            grid=(N // TILE_N, n_rows, 1), block=(32, 1, 1), stream=stream
        )

    return launch


@functools.cache
def _build_gemm_reduce(
    K: int,
    N: int,
    group: int,
    top_k: int,
    w_expert: int,
    c_expert: int,
    coef_pairs: bool,
    fp16: bool,
):
    """Per token ``t``: ``out[t, n] = sum_e weight[t, e] * (W[expert[t, e]] @
    x[t * top_k + e])[n]``.

    Row ``2 e`` of the WMMA A operand holds ``x[e]``, so one WMMA per expert
    yields its 16 output columns in the lanes of the first half-wave and a
    single WMMA against ones yields all activation sums.

    ``x`` is copied to LDS first. Buffer loads complete in order, so loading
    ``x`` when it is needed would wait for the weight loads issued ahead.
    """
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    _require(
        K % group == 0 and group % 16 == 0 and N % TILE_N == 0,
        "group size a multiple of 16 dividing K, N a multiple of 64",
    )
    out_type = fx.Float16 if fp16 else fx.BFloat16
    _require(top_k <= MAX_REDUCE_ROWS, "top_k above MAX_REDUCE_ROWS")
    n_groups = K // group
    steps = group // 16
    n_ksteps = K // 16
    k_dwords = K // 2
    w_step = 16 * 2 * REG_N
    w_tile = _tile_stride(_w_tile_dwords(K))
    # Coefficient offsets are in float16 elements.
    cw = 2 if coef_pairs else 1
    c_group = 16 * REG_N * cw
    c_tile = 2 * _tile_stride(_coef_tile_dwords(K, group, coef_pairs))
    c_expert *= 2
    x_dwords = top_k * k_dwords
    _require(reduce_lds_bytes(K, top_k) <= lds_capacity_bytes(), "reduce kernel LDS")
    name = _kernel_name("reduce", K, N, group, coef_pairs, False, fp16)

    @flyc.kernel(name=name)
    def reduce_kernel(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_coef: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_weights: fx.Tensor,
    ):
        lane = fx.thread_idx.x
        col16 = fx.block_idx.x
        token = fx.block_idx.y
        lane16 = lane % 16
        klane = lane // 16

        out_ptr = _buffer_ptr(arg_out, out_type)
        x_ptr = _buffer_ptr(arg_x, fx.Int32)
        w_ptr = _buffer_ptr(arg_w, fx.Int32)
        c_ptr = _buffer_ptr(arg_coef, fx.Float16)
        eid_ptr = _buffer_ptr(arg_expert_ids, fx.Int32)
        tw_ptr = _buffer_ptr(arg_weights, fx.Float32)

        lds = _lds_dwords(x_dwords)
        _copy_to_lds(lds, x_ptr, x_dwords, lane, token * x_dwords)
        x_row = lane16 // 2
        x_base = (x_row < top_k).select(x_row, fx.Int32(0)) * k_dwords
        tile_n = col16 // REG_N
        rn = col16 % REG_N
        weight = []
        w_base = []
        c_base = []
        for e in range_constexpr(top_k):
            expert = _buffer_load(eid_ptr, fx.Int32, token * top_k + e)
            valid = expert >= 0
            tw = _buffer_load(tw_ptr, fx.Float32, token * top_k + e)
            # Experts with id -1 contribute nothing (the engine warm-up).
            weight.append(valid.select(tw, fx.Float32(0.0)))
            expert = valid.select(expert, fx.Int32(0))
            w_base.append(expert * w_expert + tile_n * w_tile + rn * 32 + lane16 * 2)
            c_base.append(expert * c_expert + tile_n * c_tile + (rn * 16 + lane16) * cw)

        zero = fx.full(8, 0.0, fx.Float32)

        def load_w(kstep):
            return [
                _buffer_load(
                    w_ptr,
                    fx.Int32,
                    w_base[e] + kstep * w_step,
                    vec=2,
                    cache_modifier=_NON_TEMPORAL,
                )
                for e in range_constexpr(top_k)
            ]

        def load_coef(g):
            return [
                _buffer_load(c_ptr, fx.Float16, c_base[e] + g * c_group, vec=cw)
                for e in range_constexpr(top_k)
            ]

        unpack, wmma, ones = _operand_ops(fp16)

        init = [fx.Float32(0.0)]
        for d in range_constexpr(_LOOKAHEAD):
            init = init + load_w(fx.Int32(d % n_ksteps))
        init = init + load_coef(fx.Int32(0))
        for i, state in range(0, n_groups, 1, init=init):  # type: ignore[call-overload]
            tot = fx.Float32(state[0])
            queue = list(state[1:-top_k])
            coef = list(state[-top_k:])
            g = fx.Int32(i)
            coef_next = load_coef((g + 1 < n_groups).select(g + 1, g))

            acc = [zero for _ in range_constexpr(top_k)]
            xsum = zero
            for step in range_constexpr(steps):
                ahead = g * steps + (step + _LOOKAHEAD)
                ahead = (ahead < n_ksteps).select(ahead, fx.Int32(n_ksteps - 1))
                queue = queue + load_w(ahead)
                a = _lds_load(lds, x_base + (g * steps + step) * 8, 8)
                a = a.bitcast(fx.Int16)
                xsum = wmma(a, ones, xsum)
                for e in range_constexpr(top_k):
                    acc[e] = wmma(a, unpack(queue[e]), acc[e])
                queue = queue[top_k:]
            for e in range_constexpr(top_k):
                s16, szp = _scale_terms(coef[e], coef_pairs)
                val = fx.fma(acc[e][e], s16, xsum[e] * szp)
                tot = fx.fma(val, weight[e], tot)
            results = yield [tot] + queue + coef_next
        tot = fx.Float32(results[0])

        if klane == 0:
            _buffer_store(
                out_ptr, out_type, tot.to(out_type), token * N + col16 * 16 + lane16
            )

    @flyc.jit
    def launch(
        arg_out: fx.Tensor,
        arg_x: fx.Tensor,
        arg_w: fx.Tensor,
        arg_coef: fx.Tensor,
        arg_expert_ids: fx.Tensor,
        arg_weights: fx.Tensor,
        n_tokens: fx.Int32,
        block_x: fx.Int32,
        stream: fx.Stream,
    ):
        # block_x is always 32. A runtime value keeps FlyDSL from inferring
        # known_block_size, which makes this kernel spill (284 B of scratch
        # instead of none at K=1024, group 32 with zero points).
        reduce_kernel(
            arg_out, arg_x, arg_w, arg_coef, arg_expert_ids, arg_weights
        ).launch(grid=(N // 16, n_tokens, 1), block=(block_x, 1, 1), stream=stream)

    return launch


# Columns of one top-k-sum workgroup: one wave, 8 elements (16 B) per lane.
# More waves per workgroup measured no faster on gfx1151 and up to 13% slower
# on gfx1150.
TOPK_SUM_COLS = 32 * 8


@functools.cache
def _build_topk_sum(top_k: int, fp16: bool, has_ids: bool):
    """``out[t] = sum_k w[t, k] * rows[t * top_k + k]`` in f32 for one block of
    ``TOPK_SUM_COLS`` columns per workgroup. With ``has_ids``, routes with a
    negative id add nothing, even if their row or weight is not finite."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr import range_constexpr

    dtype = fx.Float16 if fp16 else fx.BFloat16
    name = f"flydsl_rdna_moe_topk_sum_k{top_k}" + ("_ids" if has_ids else "")
    name += "_f16" if fp16 else ""

    @flyc.kernel(name=name)
    def topk_sum_kernel(
        arg_out: fx.Tensor,
        arg_rows: fx.Tensor,
        arg_weights: fx.Tensor,
        arg_ids: fx.Tensor,
        K: fx.Int32,
        out_stride: fx.Int32,
        rows_stride: fx.Int32,
    ):
        lane = fx.thread_idx.x
        # Column blocks are the fastest grid axis: workgroups in flight then
        # read different 256 B DRAM channels, not the same offset of
        # 4 KB-strided rows.
        token = fx.block_idx.y
        col = (fx.block_idx.x * 32 + lane) * 8
        in_range = col < K
        # The buffers are not bounds checked: lanes past K load the last
        # 8 columns and store nothing.
        col_ld = in_range.select(col, K - 8)

        out_ptr = _buffer_ptr(arg_out, fx.Int32)
        rows_ptr = _buffer_ptr(arg_rows, fx.Int32)
        w_ptr = _buffer_ptr(arg_weights, fx.Int32)
        ids_ptr = _buffer_ptr(arg_ids, fx.Int32)

        acc = fx.full(8, 0.0, fx.Float32)
        for k in range_constexpr(top_k):
            r = token * top_k + k
            # Weights and ids are wave-uniform: scalar loads keep them out of
            # the vector memory queue of the row loads.
            w = fx.rocdl.s_buffer_load(w_ptr, r).bitcast(fx.Float32)
            raw = _buffer_load(
                rows_ptr,
                fx.Int32,
                (r * rows_stride + col_ld) // 2,
                vec=4,
                # Each row is read once. Non-temporal loads make the stage
                # 40-49% faster than plain ones on gfx1151 at 64-512 tokens
                # (equal on gfx1150).
                cache_modifier=_NON_TEMPORAL,
            )
            if has_ids:
                e = fx.rocdl.s_buffer_load(ids_ptr, r)
                valid = e >= 0
                # Zero bits and a zero weight: a NaN or inf row of a route
                # without an expert cannot leak through 0 * x.
                raw = raw & valid.select(fx.Int32(-1), fx.Int32(0))
                w = valid.select(w, fx.Float32(0.0))
            x = raw.bitcast(dtype).to(fx.Float32)
            # Bit-identical to the Triton sum this replaces: with ids the
            # masked product is added (mul, then add), without ids it is an fma.
            wv = fx.full(8, w, fx.Float32)
            acc = acc + x * wv if has_ids else fx.fma(x, wv, acc)
        if in_range:
            _buffer_store(
                out_ptr,
                fx.Int32,
                acc.to(dtype).bitcast(fx.Int32),
                (token * out_stride + col) // 2,
                vec=4,
            )

    @flyc.jit
    def launch(
        arg_out: fx.Tensor,
        arg_rows: fx.Tensor,
        arg_weights: fx.Tensor,
        arg_ids: fx.Tensor,
        K: fx.Int32,
        out_stride: fx.Int32,
        rows_stride: fx.Int32,
        n_col_blocks: fx.Int32,
        n_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        topk_sum_kernel(
            arg_out, arg_rows, arg_weights, arg_ids, K, out_stride, rows_stride
        ).launch(grid=(n_col_blocks, n_tokens, 1), block=(32, 1, 1), stream=stream)

    return launch
