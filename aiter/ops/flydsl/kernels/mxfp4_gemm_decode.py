# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Decode MXFP4 GEMM for gfx950, 1 to 64 rows: C[M, N] = A[M, K] @ B[N, K]^T, fp4 with
1x32 e8m0 scales on both operands, bf16 out.

Operands as ``aiter.ops.gemm_op_a4w4.gemm_a4w4`` takes them on gfx950: A [M, K / 2]
packed row-major, B [N, K / 2] in ``shuffle_weight(.., (16, 16))``, both scales in the
quantizer's ``shuffle=True`` order (blocks of 32 rows x 256 K).

``compile_decode_gemm`` builds the kernel for up to 16 rows, ``compile_wide_gemm`` for
17 to 64. Derived from ROCm/aiter#6218 (B straight from global memory into the MFMA
operands, A staged through LDS); the A window of ``compile_wide_gemm`` follows
vllm-project/vllm#65188.

- A workgroup owns ``tile_n`` columns. A and its scales are staged once into LDS, or
  stream through a window of two K256 steps ("stream").
- Past 16 rows every 16-row tile reuses each load of B. K can also be split over
  ``k_parts`` workgroups: each reads less, which measured faster at K 17408.
- ``k_waves`` groups of waves split K. Each keeps a ring of ``num_buffers`` K256 steps
  of B in registers. K is a compile-time constant: the pipeline is unrolled, and the
  ring never moves between registers.
- The K groups' fp32 partials are summed in a fixed order through LDS, then stored as
  bf16, so equal calls give equal bits.
- A call reads B once and B's scales twice, so their loads are non-temporal.
- The kernel arguments are bare 64-bit addresses, so that the kernarg preload brings all
  of them in SGPRs.

No workgroup waits for another, and no buffer outlives a call.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr

K_TILE = 256  # K of one pipeline step: two 16x16x128 MFMAs, one scale dword per lane
LDS_MAX = 160 * 1024  # gfx950, per workgroup
A_BATCH = 10  # loads of A in flight per lane (4 VGPRs each) before their LDS writes
NON_TEMPORAL = 2  # the nt bit of a gfx950 buffer load
_I32_MAX = 2**31


def lds_bytes(M, K, tile_n, k_waves, a_mode="lds"):
    """LDS of a workgroup: A, its scales, the partial sums of all but one K group."""
    row_tiles, s_groups = -(-M // 16), -(-M // 32)
    k_held = K if a_mode == "lds" else k_waves * 2 * K_TILE  # K of A in LDS at a time
    return (
        M * k_held // 2
        + k_held * s_groups
        + (k_waves - 1) * row_tiles * 16 * tile_n * 4
    )


def config_ok(M, N, K, tile_n, k_waves, num_buffers, a_mode=None, k_parts=1):
    """Whether the kernels run a configuration. ``a_mode`` is None up to 16 rows, "lds"
    or "stream" above."""
    wide = a_mode is not None
    return (
        (16 < M <= 64 and a_mode in ("lds", "stream") if wide else 1 <= M <= 16)
        and num_buffers >= 1
        and (k_parts == 1 or (k_parts > 1 and a_mode == "stream"))
        and K > 0
        and K % K_TILE == 0
        and N > 0
        and N % 32 == 0  # B's scales are packed for 32 rows
        and (tile_n > 0 and tile_n % 16 == 0 if wide else tile_n in (16, 32, 64))
        and k_waves in (1, 2, 4, 8)
        and (wide or N % tile_n == 0)
        and (tile_n // 16) * k_waves <= 16
        and lds_bytes(M, K, tile_n, k_waves, a_mode or "lds") <= LDS_MAX
        # 32-bit byte offsets of B and of the fp32 partials
        and N * K // 2 < _I32_MAX
        and k_parts * M * N * 4 < _I32_MAX
    )


def kernel_name(M, N, K, tile_n, k_waves, num_buffers, a_mode=None, k_parts=1):
    """The name a profile shows; one per compiled kernel."""
    name = f"flydsl_a4w4_decode_m{M}_n{N}_k{K}_t{tile_n}_kw{k_waves}_d{num_buffers}"
    if a_mode is not None:
        name += f"_{a_mode}"
    return name if k_parts == 1 else f"{name}_sk{k_parts}"


def _buffer(addr, elem, size, align):
    """``size`` elements at the global address ``addr`` as a bounded buffer: the
    hardware loads zeros past its end and drops stores there."""
    ptr_ty = fx.PointerType.get(
        elem.ir_type, address_space=fx.AddressSpace.Global, alignment=align
    )
    view = fx.make_view(fx.inttoptr(ptr_ty, addr), fx.make_layout(size, 1))
    return fx.rocdl.make_buffer_tensor(view, max_size=False)


def _at(view, offset, width):
    """``width`` elements of ``view`` from element ``offset``."""
    return fx.make_view(
        fx.add_offset(fx.get_iter(view), offset), fx.make_layout(width, 1)
    )


def _load(atom, view, offset, width):
    """``width`` i32 from element ``offset`` of ``view``, in registers."""
    reg = fx.make_rmem_tensor(width, fx.Int32)
    fx.copy(atom, _at(view, offset, width), reg)
    return reg


def _mfma_atoms():
    """The scaled MFMA of each K128 half of a K256 step (its scale byte by op_sel)."""
    return [
        fx.make_mma_atom(
            fx.rocdl.cdna4.MFMA_Scale(
                16,
                16,
                128,
                fx.Float4E2M1FN,
                fx.Float4E2M1FN,
                opsel_a=half * 2,
                opsel_b=half * 2,
            )
        )
        for half in range(2)
    ]


def compile_decode_gemm(*, M, N, K, tile_n, k_waves, num_buffers):
    """Launcher for 1 to 16 rows: all of A in LDS, one launch."""
    name = kernel_name(M, N, K, tile_n, k_waves, num_buffers)
    if not config_ok(M, N, K, tile_n, k_waves, num_buffers):
        raise ValueError(f"unsupported configuration: {name}")
    n_waves = tile_n // 16
    n_threads = 64 * n_waves * k_waves
    k_tiles = K // K_TILE
    group_tiles = -(-k_tiles // k_waves)
    depth = min(num_buffers, group_tiles)
    a_quads = M * K // 32  # 16-byte units of A
    s_dwords = K // 4  # A scales: 64 dwords per K256 tile (rows 0-31)

    @fx.struct
    class SharedStorage:
        a: fx.Array[fx.Int32, a_quads * 4, 16]
        scales: fx.Array[fx.Int32, s_dwords, 16]
        partial: fx.Array[fx.Float32, max(1, (k_waves - 1) * n_waves * 256), 16]

    @flyc.kernel(name=name, known_block_size=[n_threads, 1, 1])
    def kernel(
        arg_a: fx.Int64,
        arg_b: fx.Int64,
        arg_sa: fx.Int64,
        arg_sb: fx.Int64,
        arg_c: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        lane = tid % 64
        wave = tid // 64
        nw = wave % n_waves
        kg = wave // n_waves
        col_group = bid * n_waves + nw  # 16 columns
        row = lane % 16
        k32 = lane // 16

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_a = lds.a.view(fx.make_layout(a_quads * 4, 1))
        lds_s = lds.scales.view(fx.make_layout(s_dwords, 1))
        lds_p = lds.partial.view(
            fx.make_layout(max(1, (k_waves - 1) * n_waves * 256), 1)
        )

        ga = _buffer(arg_a, fx.Int32, a_quads * 4, 16)
        gsa = _buffer(arg_sa, fx.Int32, s_dwords, 4)
        gb = _buffer(arg_b, fx.Int32, N * K // 8, 16)
        gsb = _buffer(arg_sb, fx.Int32, N * K // 128, 4)
        gc = _buffer(arg_c, fx.BFloat16, M * N, 2)

        buf128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        buf128_nt = fx.make_copy_atom(fx.rocdl.BufferCopy128b(NON_TEMPORAL), fx.Int32)
        buf32_nt = fx.make_copy_atom(fx.rocdl.BufferCopy32b(NON_TEMPORAL), fx.Int32)
        buf32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        buf16 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        lds128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        lds32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
        lds128f = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

        # B ring: [K128 half 0, half 1, scale dword] per K256 step. The bases are this
        # lane's offsets of its first one.
        b_base = (col_group * (K // 128) + kg * (group_tiles * 2)) * 256 + lane * 4
        s_base = ((col_group // 2) * k_tiles + kg * group_tiles) * 64 + lane
        s_shift = (col_group % 2) * 8
        # A K group past the last step reads out of range: the bounded buffers load
        # zeros for B and its scales, and their products are 0.
        ragged = k_tiles % k_waves != 0

        def load_b(t):
            b_off = b_base + t * 512
            s_off = s_base + t * 64
            if const_expr(ragged):
                live = kg * group_tiles + t < k_tiles
                b_off = live.select(b_off, fx.Int32(N * K // 8))
                s_off = live.select(s_off, fx.Int32(N * K // 128))
            return [
                _load(buf128_nt, gb, b_off, 4),
                _load(buf128_nt, gb, b_off + 256, 4),
                _load(buf32_nt, gsb, s_off, 1),
            ]

        # A staging. The LDS image is [K256 step][row][K32 group ^ (row % 8)][4 dwords]:
        # the xor spreads one wave's sixteen rows over the banks. Writes are contiguous,
        # reads apply the same xor.
        def stage_a(pos):
            q = pos * n_threads + tid
            chunk = q % 8
            a_row = (q // 8) % M
            stage = q // (8 * M)
            src = a_row * (K // 8) + stage * 32 + (chunk ^ (a_row % 8)) * 4
            src = (q < a_quads).select(src, fx.Int32(a_quads * 4))
            return _load(buf128, ga, src, 4)

        a_loads = -(-a_quads // n_threads)
        s_loads = -(-s_dwords // n_threads)
        batches = -(-a_loads // A_BATCH)
        ring = []
        for b in range_constexpr(batches):
            first = b * A_BATCH
            count = min(A_BATCH, a_loads - first)
            regs = []
            for i in range_constexpr(count):
                regs.append(stage_a(first + i))
            if const_expr(b == batches - 1):
                s_regs = []
                for i in range_constexpr(s_loads):
                    s_regs.append(_load(buf32, gsa, i * n_threads + tid, 1))
                # A before B in issue order: loads complete in order, so the LDS writes
                # below then wait for A alone.
                fx.rocdl.sched_barrier(0)
                for t in range_constexpr(depth):
                    ring.append(load_b(t))
                for i in range_constexpr(s_loads):
                    idx = i * n_threads + tid
                    if idx < s_dwords:
                        fx.copy(lds32, s_regs[i], _at(lds_s, idx, 1))
            for i in range_constexpr(count):
                q = (first + i) * n_threads + tid
                if q < a_quads:
                    fx.copy(lds128, regs[i], _at(lds_a, q * 4, 4))
        fx.barrier()

        # Rows past M read a live row (never stored).
        live_row = (row < M).select(
            row, (row // 8) * 8 if const_expr(M > 8) else fx.Int32(0)
        )
        a_first = (kg * group_tiles) * (M * 32) + live_row * 32
        sa_first = (kg * group_tiles) * 64 + lane

        def load_a(t):
            a_off = a_first + t * (M * 32)
            s_off = sa_first + t * 64
            if const_expr(ragged):
                live = kg * group_tiles + t < k_tiles
                a_off = live.select(a_off, live_row * 32)
                s_off = live.select(s_off, lane)
            out = []
            for half in range_constexpr(2):
                chunk = (half * 4 + k32) ^ (live_row % 8)
                out.append(_load(lds128, lds_a, a_off + chunk * 4, 4))
            out.append(_load(lds32, lds_s, s_off, 1))
            return out

        atoms = _mfma_atoms()

        acc = fx.make_rmem_tensor(4, fx.Float32)
        acc.store(fx.Vector.filled(4, 0.0, fx.Float32))

        def compute(a, b):
            scale_b = b[2].load()[0] >> s_shift
            scale_a = a[2].load()[0]
            for half in range_constexpr(2):
                fx.gemm(
                    atoms[half],
                    acc,
                    a[half],
                    b[half],
                    acc,
                    scale_a=scale_a,
                    scale_b=scale_b,
                )

        a_next = load_a(0)
        for t in range_constexpr(group_tiles):
            a_cur = a_next
            b_cur = ring[t % depth]
            if const_expr(t + depth < group_tiles):
                ring[t % depth] = load_b(t + depth)
            if const_expr(t + 1 < group_tiles):
                a_next = load_a(t + 1)
            # The next tile's loads are issued before this tile's MFMAs.
            fx.rocdl.sched_barrier(0)
            compute(a_cur, b_cur)

        # A lane holds rows k32 * 4 + i of column lane % 16 (the MFMA's C mapping).
        if const_expr(k_waves > 1):
            if kg > 0:
                fx.copy(
                    lds128f,
                    acc,
                    _at(lds_p, ((kg - 1) * n_waves + nw) * 256 + lane * 4, 4),
                )
            fx.barrier()
        if kg == 0:
            total = acc.load()
            for g in range_constexpr(k_waves - 1):
                part = fx.make_rmem_tensor(4, fx.Float32)
                fx.copy(
                    lds128f, _at(lds_p, (g * n_waves + nw) * 256 + lane * 4, 4), part
                )
                total = total + part.load()
            for i in range_constexpr(4):
                out_row = k32 * 4 + i
                if out_row < M:
                    reg = fx.make_rmem_tensor(1, fx.BFloat16)
                    reg.store(
                        fx.Vector.from_elements([total[i].to(fx.BFloat16)], fx.BFloat16)
                    )
                    fx.copy(buf16, reg, _at(gc, out_row * N + col_group * 16 + row, 1))

    @flyc.jit
    def launch(
        arg_a: fx.Int64,
        arg_b: fx.Int64,
        arg_sa: fx.Int64,
        arg_sb: fx.Int64,
        arg_c: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(arg_a, arg_b, arg_sa, arg_sb, arg_c).launch(
            grid=(N // tile_n, 1, 1), block=(n_threads, 1, 1), stream=stream
        )

    return launch


def compile_wide_gemm(*, M, N, K, tile_n, k_waves, num_buffers, a_mode, k_parts=1):
    """Launcher for 17 to 64 rows. Each 16-row tile has its own accumulator and reuses
    every load of B.

    ``a_mode`` "lds": all of A and its scales in LDS before the walk, as up to 16 rows.
    ``a_mode`` "stream": two K256 steps of A per K group in LDS. A group's own threads
    load step t + num_buffers with B's, write step t + 1 after step t's MFMAs, and a
    barrier ends each step.
    ``k_parts`` > 1 ("stream" only): K is split over k_parts workgroups, so each reads a
    part of A. They store fp32 partials [k_parts, M, N] in the caller's buffer, and a
    second launch adds them in a fixed order.
    """
    name = kernel_name(M, N, K, tile_n, k_waves, num_buffers, a_mode, k_parts)
    if not config_ok(M, N, K, tile_n, k_waves, num_buffers, a_mode, k_parts):
        raise ValueError(f"unsupported configuration: {name}")
    n_waves = tile_n // 16
    n_threads = 64 * n_waves * k_waves
    k_tiles = K // K_TILE
    group_tiles = -(-k_tiles // (k_waves * k_parts))
    depth = min(num_buffers, group_tiles)
    row_tiles = -(-M // 16)
    s_groups = -(-M // 32)  # A's scales are packed for 32 rows
    streamed = a_mode == "stream"
    a_words = (k_waves * 2 if streamed else k_tiles) * M * 32
    s_words = (k_waves * 2 if streamed else k_tiles) * s_groups * 64
    p_words = max(1, (k_waves - 1) * n_waves * row_tiles * 256)
    # dwords of the operands: an offset past them loads zeros
    a_end, sa_end = M * K // 8, s_groups * K // 4
    b_end, sb_end = N * K // 8, N * K // 128

    @fx.struct
    class SharedStorage:
        a: fx.Array[fx.Int32, a_words, 16]
        scales: fx.Array[fx.Int32, s_words, 16]
        partial: fx.Array[fx.Float32, p_words, 16]

    @flyc.kernel(name=name, known_block_size=[n_threads, 1, 1])
    def kernel(
        arg_a: fx.Int64,
        arg_b: fx.Int64,
        arg_sa: fx.Int64,
        arg_sb: fx.Int64,
        arg_c: fx.Int64,
        arg_parts: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x) // k_parts
        k_part = fx.Int32(fx.block_idx.x) % k_parts
        lane = tid % 64
        wave = tid // 64
        nw = wave % n_waves
        kg = wave // n_waves
        col_group = bid * n_waves + nw  # 16 columns
        row = lane % 16
        k32 = lane // 16

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        lds_a = lds.a.view(fx.make_layout(a_words, 1))
        lds_s = lds.scales.view(fx.make_layout(s_words, 1))
        lds_p = lds.partial.view(fx.make_layout(p_words, 1))

        ga = _buffer(arg_a, fx.Int32, a_end, 16)
        gsa = _buffer(arg_sa, fx.Int32, sa_end, 4)
        gb = _buffer(arg_b, fx.Int32, b_end, 16)
        gsb = _buffer(arg_sb, fx.Int32, sb_end, 4)
        gc = _buffer(arg_c, fx.BFloat16, M * N, 2)
        gparts = _buffer(arg_parts, fx.Float32, k_parts * M * N, 4)

        buf128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        buf32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        buf128_nt = fx.make_copy_atom(fx.rocdl.BufferCopy128b(NON_TEMPORAL), fx.Int32)
        buf32_nt = fx.make_copy_atom(fx.rocdl.BufferCopy32b(NON_TEMPORAL), fx.Int32)
        buf16 = fx.make_copy_atom(fx.rocdl.BufferCopy16b(), fx.BFloat16)
        buf32f = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
        lds128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        lds32 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)
        lds128f = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Float32)

        step0 = (k_part * k_waves + kg) * group_tiles

        def live(t, offset, end):
            """``offset``, or ``end`` in a K group that has no step t."""
            if const_expr(k_tiles % (k_waves * k_parts) == 0):
                return offset
            return (step0 + t < k_tiles).select(offset, fx.Int32(end))

        b_base = (col_group * k_tiles + step0) * 512 + lane * 4
        s_base = ((col_group // 2) * k_tiles + step0) * 64 + lane
        s_shift = (col_group % 2) * 8

        def load_b(t):
            b_off = live(t, b_base + t * 512, b_end)
            return [
                _load(buf128_nt, gb, b_off, 4),
                _load(buf128_nt, gb, b_off + 256, 4),
                _load(buf32_nt, gsb, live(t, s_base + t * 64, sb_end), 1),
            ]

        # A's LDS image is [K256 step][row][K32 group ^ (row % 8)][4 dwords], its
        # scales' [step][32 rows][64]. "lds" holds every step, filled by the whole
        # workgroup; "stream" holds [K group][step % 2], filled by that K group.
        team = n_waves * 64 if streamed else n_threads
        member = nw * 64 + lane if streamed else tid

        held = 1 if streamed else k_tiles  # K256 steps that one fill brings
        a_loads, s_loads = -(-held * M * 8 // team), -(-held * s_groups * 64 // team)

        def fetch_a(t, i):
            """This thread's load i of A: of step t of its K group (stream), or of the
            whole walk (lds)."""
            q = i * team + member
            a_row, step = (q // 8) % M, q // (8 * M)
            off = a_row * (K // 8) + step * 32 + ((q % 8) ^ (a_row % 8)) * 4
            if const_expr(streamed):
                off = live(t, off + (step0 + t) * 32, a_end)
            return _load(buf128, ga, (q < held * M * 8).select(off, fx.Int32(a_end)), 4)

        def fetch_s(t, i):
            q = i * team + member
            group, step = (q // 64) % s_groups, q // (64 * s_groups)
            off = group * (K // 4) + step * 64 + q % 64
            if const_expr(streamed):
                off = live(t, off + (step0 + t) * 64, sa_end)
            return _load(
                buf32, gsa, (q < held * s_groups * 64).select(off, fx.Int32(sa_end)), 1
            )

        def put_a(slot, i, reg):
            q = i * team + member
            if q < held * M * 8:
                fx.copy(lds128, reg, _at(lds_a, slot * (M * 32) + q * 4, 4))

        def put_s(slot, i, reg):
            q = i * team + member
            if q < held * s_groups * 64:
                fx.copy(lds32, reg, _at(lds_s, slot * (s_groups * 64) + q, 1))

        def fetch(t):
            words, scales = [], []
            for i in range_constexpr(a_loads):
                words.append(fetch_a(t, i))
            for i in range_constexpr(s_loads):
                scales.append(fetch_s(t, i))
            return words, scales

        def put(slot, fetched):
            for i in range_constexpr(a_loads):
                put_a(slot, i, fetched[0][i])
            for i in range_constexpr(s_loads):
                put_s(slot, i, fetched[1][i])

        # A before B in issue order: loads complete in order, so waiting for A must not
        # wait for B's deep ring.
        ring, fetched = [], {}
        if const_expr(streamed):
            for t in range_constexpr(depth):
                fetched[t] = fetch(t)
                ring.append(load_b(t))
            put(kg * 2, fetched.pop(0))
        else:
            for first in range_constexpr(0, a_loads, A_BATCH):
                regs, scales = [], []
                for i in range_constexpr(first, min(first + A_BATCH, a_loads)):
                    regs.append(fetch_a(0, i))
                if const_expr(first + A_BATCH >= a_loads):
                    for i in range_constexpr(s_loads):
                        scales.append(fetch_s(0, i))
                    fx.rocdl.sched_barrier(0)
                    for t in range_constexpr(depth):
                        ring.append(load_b(t))
                for i in range_constexpr(len(scales)):
                    put_s(0, i, scales[i])
                for i in range_constexpr(len(regs)):
                    put_a(0, first + i, regs[i])
        fx.barrier()

        # Row ``row`` of every row tile. A row past M reads a live one of the same tile
        # (never stored).
        rows = []
        for r in range_constexpr(row_tiles):
            a_row = r * 16 + row
            if const_expr((r + 1) * 16 > M):
                spare = (
                    r * 16 + (row // 8) * 8
                    if const_expr(M > r * 16 + 8)
                    else fx.Int32(r * 16)
                )
                a_row = (a_row < M).select(a_row, spare)
            rows.append(a_row)

        def load_a(t, r):
            slot = kg * 2 + t % 2 if const_expr(streamed) else live(t, step0 + t, 0)
            out = []
            for half in range_constexpr(2):
                chunk = (half * 4 + k32) ^ (rows[r] % 8)
                out.append(
                    _load(lds128, lds_a, (slot * M + rows[r]) * 32 + chunk * 4, 4)
                )
            out.append(_load(lds32, lds_s, (slot * s_groups + r // 2) * 64 + lane, 1))
            return out

        atoms = _mfma_atoms()

        accs = []
        for r in range_constexpr(row_tiles):
            acc = fx.make_rmem_tensor(4, fx.Float32)
            acc.store(fx.Vector.filled(4, 0.0, fx.Float32))
            accs.append(acc)

        def compute(r, a, b):
            scale_b = b[2].load()[0] >> s_shift
            scale_a = a[2].load()[0] >> (r % 2 * 8)
            for half in range_constexpr(2):
                fx.gemm(
                    atoms[half],
                    accs[r],
                    a[half],
                    b[half],
                    accs[r],
                    scale_a=scale_a,
                    scale_b=scale_b,
                )

        # Two row tiles are read from LDS ahead of the one that multiplies: across steps
        # only where all of A is there.
        ahead = {}
        for t in range_constexpr(group_tiles):
            b_cur = ring[t % depth]
            if const_expr(t + depth < group_tiles):
                if const_expr(streamed):
                    fetched[t + depth] = fetch(t + depth)
                ring[t % depth] = load_b(t + depth)
            for r in range_constexpr(row_tiles):
                n = t * row_tiles + r
                end = (t + 1 if const_expr(streamed) else group_tiles) * row_tiles
                for i in range_constexpr(n, min(n + 3, end)):
                    if const_expr(i not in ahead):
                        ahead[i] = load_a(i // row_tiles, i % row_tiles)
                fx.rocdl.sched_barrier(0)
                compute(r, ahead.pop(n), b_cur)
            if const_expr(streamed and t + 1 < group_tiles):
                put(kg * 2 + (t + 1) % 2, fetched.pop(t + 1))
                fx.barrier()

        # A lane holds rows r * 16 + k32 * 4 + i of column lane % 16 (the MFMA's C
        # mapping).
        def partial_at(g, r):
            return _at(lds_p, ((g * n_waves + nw) * row_tiles + r) * 256 + lane * 4, 4)

        if const_expr(k_waves > 1):
            if kg > 0:
                for r in range_constexpr(row_tiles):
                    fx.copy(lds128f, accs[r], partial_at(kg - 1, r))
            fx.barrier()
        # Where tile_n does not divide N, the last workgroup's waves past N load zeros
        # and store nothing.
        if kg == 0 and col_group < N // 16:
            for r in range_constexpr(row_tiles):
                total = accs[r].load()
                for g in range_constexpr(k_waves - 1):
                    part = fx.make_rmem_tensor(4, fx.Float32)
                    fx.copy(lds128f, partial_at(g, r), part)
                    total = total + part.load()
                for i in range_constexpr(4):
                    out_row = r * 16 + k32 * 4 + i
                    if out_row < M:
                        c_off = out_row * N + col_group * 16 + row
                        if const_expr(k_parts == 1):
                            reg = fx.make_rmem_tensor(1, fx.BFloat16)
                            reg.store(
                                fx.Vector.from_elements(
                                    [total[i].to(fx.BFloat16)], fx.BFloat16
                                )
                            )
                            fx.copy(buf16, reg, _at(gc, c_off, 1))
                        else:
                            reg = fx.make_rmem_tensor(1, fx.Float32)
                            reg.store(fx.Vector.from_elements([total[i]], fx.Float32))
                            fx.copy(
                                buf32f, reg, _at(gparts, k_part * (M * N) + c_off, 1)
                            )

    r_threads = 256  # of the second launch, four columns each

    @flyc.kernel(name=f"{name}_reduce", known_block_size=[r_threads, 1, 1])
    def reduce_kernel(arg_parts: fx.Int64, arg_c: fx.Int64):
        gparts = _buffer(arg_parts, fx.Float32, k_parts * M * N, 16)
        gc = _buffer(arg_c, fx.BFloat16, M * N, 2)
        buf128f = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
        buf64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.BFloat16)
        c_off = (fx.Int32(fx.block_idx.x) * r_threads + fx.Int32(fx.thread_idx.x)) * 4
        if c_off < M * N:
            parts = []
            for p in range_constexpr(k_parts):
                parts.append(fx.make_rmem_tensor(4, fx.Float32))
                fx.copy(buf128f, _at(gparts, p * (M * N) + c_off, 4), parts[p])
            total = parts[0].load()
            for p in range_constexpr(1, k_parts):
                total = total + parts[p].load()
            reg = fx.make_rmem_tensor(4, fx.BFloat16)
            reg.store(total.to(fx.BFloat16))
            fx.copy(buf64, reg, _at(gc, c_off, 4))

    @flyc.jit
    def launch(
        arg_a: fx.Int64,
        arg_b: fx.Int64,
        arg_sa: fx.Int64,
        arg_sb: fx.Int64,
        arg_c: fx.Int64,
        arg_parts: fx.Int64,
        stream: fx.Stream,
    ):
        kernel(arg_a, arg_b, arg_sa, arg_sb, arg_c, arg_parts).launch(
            grid=(-(-N // tile_n) * k_parts, 1, 1),
            block=(n_threads, 1, 1),
            stream=stream,
        )
        if const_expr(k_parts > 1):
            reduce_kernel(arg_parts, arg_c).launch(
                grid=(-(-M * N // (4 * r_threads)), 1, 1),
                block=(r_threads, 1, 1),
                stream=stream,
            )

    return launch
