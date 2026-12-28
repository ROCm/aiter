# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
"""GEMM1 compute of the fused MegaMoE kernels."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from .gemm_util import (
    _PACK,
    AS2RLoader,
    AScaleLoader,
    ATileLoader,
    BScaleLoader,
    BWeightLoader,
    MfmaScaleGU,
    SiluQuantEpilogue,
    TileScheduler,
    wait_lds_barrier,
)


class _LdsF32View:
    def __init__(self, ptr):
        self.ptr = ptr


# fmt: off
@flyc.jit
def do_tile(m_tile, n_tile_base, expert, sched, a_gather, a_s2r, b_loader, b_scale, a_scale, mfma, epi, a_buf,
    a_scale_lds, a_lds_i32, K_ITERS, M_REPEAT, NUM_ACC_N, A_K_STEP_BYTES, pipe_weights,
    mfma_amajor, async_a_copy, trb_rsrc, tib_rsrc, indirect_input, pair_k, narrow_final_a, tile_zero=False,
    row_map=None, w_early=False, m_groups=0, khalf=False, under=None, decode=False):
# fmt: on
    # under: (thread 0's call before the last K-step barrier, ...), see Gemm1Knobs.claim_under.
    # m_groups: only the tile's first m_groups 16-row groups hold real rows; the K-steps skip the others' A reads
    # and MFMAs (their outputs are those of zero accumulators).
    assert not m_groups or (pipe_weights and mfma_amajor and not pair_k and 0 < m_groups < M_REPEAT)
    N_ACC = M_REPEAT * NUM_ACC_N
    NUM_B_SCALE = NUM_ACC_N // _PACK
    # A folded tile (M_REPEAT odd) stages a whole last scale group.
    NUM_A_SCALE = (M_REPEAT + 1) // _PACK
    B_STATE_END = (
        N_ACC + NUM_ACC_N * _PACK
    )
    SB_STATE_END = B_STATE_END + NUM_B_SCALE
    last = fx.Int32(K_ITERS - 1)
    tile_row_base = trb_rsrc[m_tile]
    tile_input_base = tile_row_base
    if const_expr(indirect_input):
        tile_input_base = tib_rsrc[m_tile]
    b_row = sched.gate_base_row(expert) + n_tile_base
    w_first = []

    def load_b0():
        if const_expr(khalf):
            # K-half 0 of every N group first: the order call_pipe_km issues the next steps' loads in.
            b0 = [[None] * _PACK for _ in range(NUM_ACC_N)]
            for ks in range_constexpr(_PACK):
                for ni in range_constexpr(NUM_ACC_N):
                    b0[ni][ks] = b_loader.load_pack(b_row, ni, fx.Int32(0), ks)
            return b0
        return b_loader.load_step(b_row, fx.Int32(0))

    def issue_w_first():
        w_first.append(load_b0())
        w_first.append(b_scale.load_step(b_row, fx.Int32(0)))

    if const_expr(w_early):
        # The first K-step's W1 and W1 scales depend only on the expert and the n-tile: issued ahead of the
        # prologue's last barrier instead of one more load round trip in front of the first MFMA.
        assert pipe_weights and async_a_copy and row_map is not None
        if const_expr(w_early == 1):
            issue_w_first()
    if const_expr(row_map is not None):
        # The rows sit in the token-row region; row_map["wait"] returns once every row of the tile landed.
        assert not indirect_input
        a_srcs = a_gather.load_row_map(tile_row_base, row_map["srcmap"])
        s_srcs = a_scale.load_row_map(tile_row_base, row_map["srcmap"])
        row_map["wait"](a_srcs)
        a_gather.for_tile(tile_row_base, row_map, a_srcs)
    else:
        a_gather.for_tile(tile_input_base)
    if const_expr(pipe_weights):
        if const_expr(async_a_copy):
            a_gather.prefetch_to_lds(
                fx.Int32(0),
                a_buf,
                fx.Int32(0),
            )
        else:
            a_gather.store(
                a_buf,
                a_gather.load_regs(fx.Int32(0)),
                fx.Int32(0),
            )
        if const_expr(row_map is not None):
            if const_expr(w_early == 2):
                a_scale.stage(a_scale_lds, tile_row_base, row_map, s_srcs, after_loads=issue_w_first)
            else:
                a_scale.stage(a_scale_lds, tile_row_base, row_map, s_srcs)
        else:
            a_scale.stage(a_scale_lds, tile_input_base)
        wait_lds_barrier(0 if async_a_copy else 63)
        b0 = w_first[0] if const_expr(w_early) else load_b0()
        init = [mfma.zero_value for _ in range(N_ACC)]
        init += [h for ni_list in b0 for h in ni_list]
        if const_expr(async_a_copy):
            init += w_first[1] if const_expr(w_early) else b_scale.load_step(
                b_row,
                fx.Int32(0),
            )
            init += a_scale.load_step(
                a_scale_lds,
                fx.Int32(0),
            )
        def _kstep(sp_i, state):
            sp = fx.Int32(sp_i)
            acc = [Vec(a) for a in state[:N_ACC]]
            b_prev = [
                [Vec(state[N_ACC + ni * _PACK + ks]) for ks in range(_PACK)] for ni in range(NUM_ACC_N)
            ]
            cur_off = (sp & 1) * fx.Int32(a_lds_i32)
            nxt_off = ((sp + 1) & 1) * fx.Int32(a_lds_i32)
            spn = sp + 1
            if const_expr(async_a_copy):
                sb = [
                    fx.Int32(
                        state[B_STATE_END + group]
                    )
                    for group in range_constexpr(
                        NUM_B_SCALE
                    )
                ]
                sa = [
                    fx.Int32(
                        state[SB_STATE_END + group]
                    )
                    for group in range_constexpr(
                        NUM_A_SCALE
                    )
                ]
            else:
                sb = b_scale.load_step(b_row, sp)
                sa = a_scale.load_step(
                    a_scale_lds,
                    sp,
                )

            def a_load(mi, ks, _base=cur_off):
                return a_s2r.load_operand(a_buf, mi, ks, _base)

            def load_next(ni, _kn=spn):
                return b_loader.load_ni(b_row, ni, _kn)

            if const_expr(decode):
                assert async_a_copy and mfma_amajor and not m_groups and not khalf

                def issue_a(rounds):
                    a_gather.prefetch_to_lds(spn * fx.Int32(A_K_STEP_BYTES), a_buf, nxt_off, rounds=rounds)

                def load_scales():
                    return b_scale.load_step(b_row, spn) + a_scale.load_step(a_scale_lds, spn)

                return mfma.split_a_step(a_load, b_prev, acc, sa, sb, load_next, issue_a, load_scales)

            if const_expr(async_a_copy):
                rocdl.sched_barrier(0)
                a_gather.prefetch_to_lds(
                    spn * fx.Int32(A_K_STEP_BYTES),
                    a_buf,
                    nxt_off,
                )
                rocdl.sched_barrier(0)
                sb_next = b_scale.load_step(
                    b_row,
                    spn,
                )
                sa_next = a_scale.load_step(
                    a_scale_lds,
                    spn,
                )
            else:
                a_regs = a_gather.load_regs(
                    spn * fx.Int32(A_K_STEP_BYTES)
                )

            call_pipe = (
                mfma.call_pipe_am
                if mfma_amajor
                else mfma.call_pipe
            )
            if const_expr(m_groups):
                acc, b_next = mfma.call_pipe_am(a_load, b_prev, acc, sa, sb, load_next, groups=m_groups)
            elif const_expr(khalf):

                def load_next_k(ni, ks, _kn=spn):
                    return b_loader.load_pack(b_row, ni, _kn, ks)

                acc, b_next = mfma.call_pipe_km(a_load, b_prev, acc, sa, sb, load_next_k)
            else:
                acc, b_next = call_pipe(
                    a_load,
                    b_prev,
                    acc,
                    sa,
                    sb,
                    load_next,
                )
            if const_expr(async_a_copy):
                wait_lds_barrier(
                    NUM_ACC_N * _PACK
                    + NUM_B_SCALE
                )
            else:
                a_gather.store(a_buf, a_regs, nxt_off)
                wait_lds_barrier()
            yv = list(acc) + [h for ni_list in b_next for h in ni_list]
            if const_expr(async_a_copy):
                yv += sb_next
                yv += sa_next
            return yv

        if const_expr(pair_k):
            # Two K steps per iteration (ping-pong B registers): the rolled loop
            # copies the prefetched B tile into loop-carried registers, which
            # forces a vmcnt drain of the prefetch every step.
            pairs = (K_ITERS - 1) // 2
            for pr_i, state in range(0, pairs, 1, init=init):
                pr = fx.Int32(pr_i)
                mid = _kstep(pr * 2, state)
                yv = _kstep(pr * 2 + 1, mid)
                state = yield yv
            if const_expr((K_ITERS - 1) % 2):
                state = _kstep(fx.Int32(K_ITERS - 2), state)
        else:
            for sp_i, state in range(0, K_ITERS - 1, 1, init=init):
                yv = _kstep(sp_i, state)
                state = yield yv
        acc = [Vec(r) for r in state[:N_ACC]]
        b_prev = [
            [Vec(state[N_ACC + ni * _PACK + ks]) for ks in range(_PACK)]
            for ni in range(NUM_ACC_N)
        ]
        final_off = (last & 1) * fx.Int32(a_lds_i32)
        if const_expr(tile_zero):
            # m_tile >= 0, so this adds 0, but the offset is opaque per tile: without it every tail A ds_read
            # address folds to a loop invariant, is hoisted to the preheader and spilled at the VGPR cap.
            tile_zero_off = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
            if const_expr(tile_zero == 2):
                # A multiple of 16 bytes: the opaque term otherwise hides the reads' alignment and each 128-bit A
                # read becomes two ds_read2_b32, which the 8 waves' LDS traffic then serves about 5x slower.
                tile_zero_off = tile_zero_off << fx.Int32(2)
            final_off = final_off + tile_zero_off

        def final_a_load(mi, ks, _base=final_off):
            return a_s2r.load_operand(a_buf, mi, ks, _base, narrow_copy=narrow_final_a)

        if const_expr(async_a_copy):
            sb = [
                fx.Int32(
                    state[B_STATE_END + group]
                )
                for group in range_constexpr(
                    NUM_B_SCALE
                )
            ]
            sa = [
                fx.Int32(
                    state[SB_STATE_END + group]
                )
                for group in range_constexpr(
                    NUM_A_SCALE
                )
            ]
        else:
            sb = b_scale.load_step(b_row, last)
            sa = a_scale.load_step(
                a_scale_lds,
                last,
            )
        if const_expr(m_groups):
            acc = mfma.call_pipe_am_final(final_a_load, b_prev, acc, sa, sb, groups=m_groups)
        else:
            on_half, staged = None, ()
            if const_expr(decode):
                # The step's activations fill one half-pool slot: the row groups whose staging rows lie in it wait.
                assert M_REPEAT == 8 and NUM_ACC_N == 4 and async_a_copy
                slot = ((K_ITERS - 1) % 2) * (a_lds_i32 * 4)
                row_group = 16 * epi._tile_n // 2 * 4
                staged = tuple(mi for mi in range(8) if (mi + 1) * row_group <= slot or mi * row_group >= slot + a_lds_i32 * 4)

                def on_half(mi, half, accs):
                    if const_expr(mi in staged):
                        epi.stage_half(mi, half, accs, m_tile)

            acc = mfma.call_pipe_am_final(
                final_a_load,
                b_prev,
                acc,
                sa,
                sb,
                on_half=on_half,
            )
    else:
        if const_expr(async_a_copy):
            a_gather.prefetch_to_lds(
                fx.Int32(0),
                a_buf,
                fx.Int32(0),
            )
        else:
            a_gather.store(
                a_buf,
                a_gather.load_regs(fx.Int32(0)),
                fx.Int32(0),
            )
        if const_expr(row_map is not None):
            a_scale.stage(a_scale_lds, tile_row_base, row_map, s_srcs)
        else:
            a_scale.stage(a_scale_lds, tile_input_base)
        wait_lds_barrier(0 if async_a_copy else 63)
        init = [mfma.zero_value for _ in range(N_ACC)]
        for sp_i, state in range(0, K_ITERS, 1, init=init):
            sp = fx.Int32(sp_i)
            acc = [Vec(a) for a in state]
            cur_off = (sp & 1) * fx.Int32(a_lds_i32)
            nxt_off = ((sp + 1) & 1) * fx.Int32(a_lds_i32)
            spn = (sp + 1 < last).select(
                sp + 1,
                last,
            )

            def a_load(mi, ks, _base=cur_off):
                return a_s2r.load_operand(a_buf, mi, ks, _base)

            b = b_loader.load_step(b_row, sp)
            sa = a_scale.load_step(a_scale_lds, sp)
            sb = b_scale.load_step(b_row, sp)
            if const_expr(async_a_copy):
                rocdl.sched_barrier(0)
                a_gather.prefetch_to_lds(
                    spn * fx.Int32(A_K_STEP_BYTES),
                    a_buf,
                    nxt_off,
                )
                rocdl.sched_barrier(0)
            else:
                a_regs = a_gather.load_regs(
                    spn * fx.Int32(A_K_STEP_BYTES)
                )
            acc = mfma.call(
                a_load,
                b,
                acc,
                sa,
                sb,
            )
            if const_expr(async_a_copy):
                wait_lds_barrier(0)
            else:
                a_gather.store(a_buf, a_regs, nxt_off)
                wait_lds_barrier()
            state = yield list(acc)
        acc = [Vec(r) for r in state]
    if const_expr(under is not None and under[0] is not None):
        under[0]()
    # The epilogue aliases A_buf as cshuffle LDS after every wave finishes its final A ds_read.
    wait_lds_barrier()
    if const_expr(decode):
        epi.store(acc, m_tile, tile_row_base, n_tile_base, staged)
    else:
        epi.store(acc, m_tile, tile_row_base, n_tile_base)


# fmt: off
def build_fused_gemm1(*, x_tensor, w_rsrc, sw_rsrc, sx_rsrc,
    out_rsrc, os_rsrc, trb_rsrc, tib_rsrc, expert_rsrc, out_tensor, a_buf, a_scale_lds, c_tile,
    model_dim, inter_dim, sort_block_m, tile_n, num_waves, n_per_wave, wave_id,
    m_repeat, num_acc_n, a_k_step_bytes, total_threads, k_iters, a_lds_i32, n_tiles,
    experts_per_rank, b_cache_modifier, swizzle_a, pipe_weights, mfma_amajor, async_a_copy,
    use_tile_resource, indirect_input, indexed_input=False, row_map_rsrc=None,
    source_rows=0, a_dtype="fp8", out_dtype="fp8", swiglu_limit=0.0, pair_k=False, evec,
    act="silu", situ_beta=1.0, situ_linear_beta=1.0, narrow_final_a=False,
    out_cache_modifier=0, tile_zero=False, fused_v8=False, epi_lean=0, row_map=None, short_rows=0, fold_rows=0,
    a_async_lds=False, ascale_packed=False, a_look=False, w_early=False, ascale_wide=False, m_groups=0,
    w1_gate_up_separated=False, khalf=False, fresh=False, under=None, tile16=False, decode=False, trim_output=False,
    published_scale_pairs=None):
    # fmt: on
    """Build the GEMM1 atoms and return its expert resolver and tile runner.

    ``out_cache_modifier`` is the epilogue store cache policy and ``tile_zero`` is forwarded to :func:`do_tile`.
    The remaining knobs serve the fused kernels: ``fused_v8`` / ``epi_lean`` pick the fused evec 8 epilogue
    (SiluQuantEpilogue), ``row_map`` reads A through the srcmap (:func:`do_tile`), ``a_async_lds`` /
    ``ascale_packed`` are the A loaders' modes, ``khalf`` (pipe_weights) runs the K-loop's steps K-half-major
    (MfmaScaleGU.call_pipe_km; a trimmed tile's ``m_groups`` body keeps the A-major pipe).

    short_rows > 0 also returns a runner for tiles whose rows past the first short_rows are all padding: it
    computes and stores only those leading rows (m_repeat short_rows // 16) and leaves the rest unwritten.
    fold_rows > 0 also returns a runner for an m-tile followed by a tail tile of its expert with at most
    fold_rows real rows: one sort_block_m + fold_rows row tile (the rows are contiguous) storing both.
    ``decode``: the full tile's K-steps split the next activation copy (MfmaScaleGU.split_a_step), and its last one
    stages the finished row groups' outputs under the later groups' MFMAs.
    With tile16, a final runner computes an isolated tile of at most 16 rows.
    ``published_scale_pairs``: a halfword view for full tiles whose next loop head drains the stores and
    synchronizes all waves before publishing the stripe or reusing the LDS.
    """
    assert row_map is None or async_a_copy
    assert not khalf or (pipe_weights and not pair_k)
    assert published_scale_pairs is None or not (short_rows or fold_rows or m_groups)
    sched = TileScheduler(
        expert_rsrc=expert_rsrc,
        inter_dim=inter_dim,
        experts_per_rank=experts_per_rank,
    )
    n_wave_base = wave_id * fx.Int32(n_per_wave)

    # fmt: off
    a_pack = 2 if a_dtype == "fp4" else 1
    a_gather = ATileLoader(row_bytes=model_dim // a_pack, sort_block_m=sort_block_m,
        k_step_bytes=a_k_step_bytes, total_threads=total_threads, swizzle=swizzle_a,
        x_tensor=x_tensor, async_copy=async_a_copy, async_lds=a_async_lds,
        indexed_input=indexed_input, row_map_rsrc=row_map_rsrc,
        source_rows=source_rows, a_dtype=a_dtype)
    # fmt: on
    a_s2r = AS2RLoader(k_step_bytes=a_k_step_bytes, swizzle=swizzle_a, a_dtype=a_dtype)
    b_loader = BWeightLoader(
        w_rsrc=w_rsrc,
        num_acc_n=num_acc_n,
        model_dim=model_dim,
        cache_modifier=b_cache_modifier,
        inter_dim=inter_dim,
        w1_gate_up_separated=w1_gate_up_separated,
    )
    b_scale = BScaleLoader(scale_rsrc=sw_rsrc, num_acc_n=num_acc_n, model_dim=model_dim)
    a_scale = AScaleLoader(
        scale_rsrc=sx_rsrc,
        m_repeat=m_repeat,
        model_dim=model_dim,
        sort_block_m=sort_block_m,
        total_threads=total_threads,
        indexed_input=indexed_input,
        row_map_rsrc=row_map_rsrc,
        packed=ascale_packed,
        wide=ascale_wide,
    )
    mfma = MfmaScaleGU(m_repeat=m_repeat, num_acc_n=num_acc_n, a_dtype=a_dtype, a_look=a_look)

    def make_epilogue(e_repeat, tile_rows=None):
        # fmt: off
        return SiluQuantEpilogue(out_rsrc=out_rsrc, out_scale_rsrc=os_rsrc, sorted_rsrc=trb_rsrc, tokens=0,
            inter_dim=inter_dim, m_repeat=e_repeat, num_acc_n=num_acc_n, sort_block_m=sort_block_m, tile_n=tile_n,
            num_waves=num_waves, lds_out=c_tile, swiglu_limit=swiglu_limit, always_valid=True,
            out_tensor=out_tensor if use_tile_resource else None, evec=evec, out_dtype=out_dtype,
            act=act, situ_beta=situ_beta, situ_linear_beta=situ_linear_beta, out_cache_modifier=out_cache_modifier,
            tile_rows=tile_rows, lean=epi_lean, fused_v8=fused_v8, under=under,
            published_scale_pairs=published_scale_pairs)
        # fmt: on

    # A trimmed decode tile never consumes its padding rows. Quantize only
    # the live 16-row groups, keeping the physical 128-row output stride.
    if trim_output:
        assert m_groups and fused_v8 and evec == 8
        epi = make_epilogue(m_groups, m_groups * 16)
    else:
        epi = make_epilogue(m_repeat)

    def _decode(flat):
        m_tile = flat // fx.Int32(n_tiles)
        n_tile = flat - m_tile * fx.Int32(n_tiles)
        return m_tile, n_tile

    def expert_of_flat(flat):
        m_tile, _n = _decode(flat)
        return sched.expert_of(m_tile)

    def _per_unit(m_tile, loaders):
        # fresh: m_tile >= 0, so this adds 0 to the loaders' thread id, opaque per unit.
        if const_expr(fresh):
            zero = (m_tile < fx.Int32(0)).select(m_tile, fx.Int32(0))
            for loader in loaders:
                loader.per_unit(zero)

    def do_scheduled_tile(flat):
        m_tile, n_tile = _decode(flat)
        _per_unit(m_tile, (a_gather, a_scale))
        n_tile_base = n_wave_base + n_tile * fx.Int32(tile_n)
        expert = sched.expert_of(m_tile)
        # fmt: off
        do_tile(m_tile, n_tile_base, expert, sched, a_gather,
            a_s2r, b_loader, b_scale, a_scale, mfma, epi, a_buf,
            a_scale_lds, a_lds_i32, k_iters, m_repeat, num_acc_n,
            a_k_step_bytes, pipe_weights, mfma_amajor, async_a_copy,
            trb_rsrc, tib_rsrc, indirect_input, pair_k, narrow_final_a, tile_zero, row_map, w_early, m_groups, khalf,
            under, decode=decode)
        # fmt: on

    if const_expr(not short_rows):
        return expert_of_flat, do_scheduled_tile
    assert not indirect_input and sort_block_m % short_rows == 0
    s_repeat = short_rows // 16
    # fmt: off
    a_scale_s = AScaleLoader(scale_rsrc=sx_rsrc, m_repeat=s_repeat, model_dim=model_dim, sort_block_m=short_rows,
        total_threads=total_threads, packed=ascale_packed, wide=ascale_wide)
    # fmt: on

    def short_runner(rows, epilogue):
        # A-scale words cover two 16-row groups. Keep the 32-row scale loader
        # for the 16-row runner; only the low group participates in MFMA.
        repeat = rows // 16
        gather = ATileLoader(row_bytes=model_dim // a_pack, sort_block_m=rows, k_step_bytes=a_k_step_bytes,
            total_threads=total_threads, swizzle=swizzle_a, x_tensor=x_tensor, async_copy=async_a_copy,
            async_lds=a_async_lds, a_dtype=a_dtype)
        mma = MfmaScaleGU(m_repeat=repeat, num_acc_n=num_acc_n, a_dtype=a_dtype)

        def run(flat):
            m_tile, n_tile = _decode(flat)
            _per_unit(m_tile, (gather, a_scale_s))
            n_tile_base = n_wave_base + n_tile * fx.Int32(tile_n)
            expert = sched.expert_of(m_tile)
            # fmt: off
            do_tile(m_tile, n_tile_base, expert, sched, gather, a_s2r, b_loader, b_scale, a_scale_s, mma, epilogue,
                a_buf, a_scale_lds, a_lds_i32, k_iters, repeat, num_acc_n, a_k_step_bytes, pipe_weights, mfma_amajor,
                async_a_copy, trb_rsrc, tib_rsrc, False, pair_k, narrow_final_a, tile_zero, row_map, w_early, 0, khalf,
                under)
            # fmt: on

        return run

    epi_s = make_epilogue(s_repeat, short_rows)
    do_short_tile = short_runner(short_rows, epi_s)
    if const_expr(not fold_rows):
        return expert_of_flat, do_scheduled_tile, do_short_tile
    assert async_a_copy and pipe_weights and fold_rows in (16, short_rows)
    f_repeat = (sort_block_m + fold_rows) // 16
    # A and its scales are staged in whole 32-row groups (rows past the tail are its padding).
    f_rows = sort_block_m + short_rows
    # fmt: off
    a_gather_f = ATileLoader(row_bytes=model_dim // a_pack, sort_block_m=f_rows, k_step_bytes=a_k_step_bytes,
        total_threads=total_threads, swizzle=swizzle_a, x_tensor=x_tensor, async_copy=async_a_copy,
        async_lds=a_async_lds, a_dtype=a_dtype)
    a_scale_f = AScaleLoader(scale_rsrc=sx_rsrc, m_repeat=f_rows // 16, model_dim=model_dim, sort_block_m=f_rows,
        total_threads=total_threads, packed=ascale_packed, wide=ascale_wide)
    # fmt: on
    mfma_f = MfmaScaleGU(m_repeat=f_repeat, num_acc_n=num_acc_n, a_dtype=a_dtype)
    epi_t = epi_s if fold_rows == short_rows else make_epilogue(fold_rows // 16, fold_rows)
    epi_f = _FoldEpilogue(epi, epi_t, m_repeat * num_acc_n, sort_block_m)

    def do_fold_tile(flat):
        m_tile, n_tile = _decode(flat)
        _per_unit(m_tile, (a_gather_f, a_scale_f))
        n_tile_base = n_wave_base + n_tile * fx.Int32(tile_n)
        expert = sched.expert_of(m_tile)
        # fmt: off
        do_tile(m_tile, n_tile_base, expert, sched, a_gather_f, a_s2r, b_loader, b_scale, a_scale_f, mfma_f, epi_f,
            a_buf, a_scale_lds, f_rows * a_k_step_bytes // 4, k_iters, f_repeat, num_acc_n, a_k_step_bytes,
            pipe_weights, mfma_amajor, async_a_copy, trb_rsrc, tib_rsrc, False, pair_k, narrow_final_a, tile_zero,
            row_map, w_early, 0, khalf, under)
        # fmt: on

    runners = expert_of_flat, do_scheduled_tile, do_short_tile, do_fold_tile
    if const_expr(tile16):
        assert fold_rows == 16 and short_rows == 32
        return (*runners, short_runner(16, epi_t))
    return runners


class _FoldEpilogue:
    """Stores a folded tile: the head m-tile's accumulators, then the next m-tile's leading rows."""

    def __init__(self, head, tail, head_accs, sort_block_m):
        self._head, self._tail = head, tail
        self._head_accs, self._sort_block_m = head_accs, sort_block_m

    def store(self, acc, tile_i32, tile_row_base_i32, n_tile_base_i32):
        # Each store ends with an LDS barrier, so the second may reuse the cshuffle LDS.
        self._head.store(acc[: self._head_accs], tile_i32, tile_row_base_i32, n_tile_base_i32)
        self._tail.store(acc[self._head_accs :], tile_i32 + fx.Int32(1),
            tile_row_base_i32 + fx.Int32(self._sort_block_m), n_tile_base_i32)
