# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused up-projection + gated-mean for the Gated-Residual mix.

The gate is produced by an MFMA up-GEMM and consumed immediately in registers,
avoiding a ``hc_count*stream_dim`` gate tensor in global memory:

    gate[m, s*stream_dim + c] = lora[m, :] . w_up[s*stream_dim + c, :]
    block_input[m, c]         = mean_s sigmoid(gate[...]) * xn[m, s*stream_dim + c]

One workgroup owns a ``BLOCK_M x BLOCK_N`` tile of ``block_input`` (a token block
and a stream-channel block ``c``). For each of the ``hc_count`` streams it runs a
skinny ``[BLOCK_M, lowrank] x [lowrank, BLOCK_N]`` matrix-core GEMM, applies the
sigmoid gate against the matching ``xn`` slice, and accumulates the stream mean.
The MFMA shape is parameterized (``mma_m/n/k``) so the same body targets gfx950
and gfx942.
"""

from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from aiter.jit.utils.chip_info import get_gfx_runtime, get_lds_capacity_bytes
from aiter.ops.flydsl.kernels.act import sigmoid_f32
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual.common import (
    ab_k_perm,
    arch_name,
    check_no_overlap,
    check_norm_weight,
    check_streams,
    check_tensor,
    mfma_bf16,
    norm_weight_f32,
    require_supported_arch,
    stream_scope,
)
from aiter.ops.flydsl.kernels.hyper_connection_gated_residual.tuned import (
    up_gate_mix_config,
)
from aiter.ops.flydsl.kernels.kernels_common import set_slp_vectorize_once_used
from aiter.ops.flydsl.kernels.tensor_shim import GTensor, _run_compiled

VEC = 8
# Per-lane register file on CDNA3/CDNA4 (256 arch VGPRs + 256 AGPRs).
_MAX_REGS_PER_LANE = 512
_MAX_BLOCK_THREADS = 1024


def _validate_w_up(
    w_up: torch.Tensor, hidden: int, lowrank: int, device: torch.device
) -> None:
    check_tensor("w_up", w_up, (hidden, lowrank), device)


@lru_cache(maxsize=256)
def _k2_tile_error(
    arch,
    stream_dim,
    lowrank,
    block_m,
    block_n,
    m_waves,
    n_waves,
    branch_mode="branchwise",
) -> str | None:
    """Why a K2 tile cannot be built or launched for this shape, else ``None``.

    Common checks (tiling divisibility, workgroup size) apply to every branch
    mode; the branchwise kernel adds gated-mean, LDS and register limits and the
    register-branch kernels add only the combined n_waves rule (no register
    estimate: the formula was unverified and rejected a validated row).
    """
    ints = (stream_dim, lowrank, block_m, block_n, m_waves, n_waves)
    if any(type(v) is not int or v <= 0 for v in ints):
        return "tile sizes, wave counts and shape dims must be positive ints"
    mma = mfma_bf16(arch)
    block_threads = m_waves * n_waves * 64
    if block_m % (m_waves * mma.mma_m) or block_n % (n_waves * mma.mma_n):
        return "block_m/block_n must be multiples of waves * MFMA tile"
    if lowrank % mma.mma_k or stream_dim % block_n or block_n % VEC:
        return "lowrank, stream_dim and block_n must tile evenly"
    if block_threads > _MAX_BLOCK_THREADS:
        return f"{block_threads} threads exceed {_MAX_BLOCK_THREADS}"
    if branch_mode == "branchwise":
        if (block_m * (block_n // VEC)) % block_threads:
            return "the gated-mean tile must divide evenly across threads"
        lds_bytes = block_m * block_n * 4
        lds_cap = get_lds_capacity_bytes(arch)
        if lds_bytes > lds_cap:
            return f"the gate tile needs {lds_bytes} B LDS > {lds_cap} B"
        # Each lane holds its A and B fragments (bf16, two per register), its
        # gate fragment and the gated-mean accumulators (f32).
        a_regs = block_m * lowrank // (m_waves * 64) // 2
        b_regs = block_n * lowrank // (n_waves * 64) // 2
        gate_regs = block_m * block_n // block_threads
        acc_regs = (block_m * (block_n // VEC) // block_threads) * VEC
        regs = a_regs + b_regs + gate_regs + acc_regs
        if regs > _MAX_REGS_PER_LANE:
            return f"~{regs} registers per lane > {_MAX_REGS_PER_LANE}"
        return None
    if branch_mode not in ("combined", "separate"):
        return f"unknown branch_mode {branch_mode!r}"
    if branch_mode == "combined" and n_waves != 1:
        return "combined requires n_waves == 1"
    return None


@lru_cache(maxsize=16)
def _build_up_gate_mix_norm(
    hc_count: int,
    stream_dim: int,
    lowrank: int,
    w_len: int,
    block_m: int,
    block_n: int,
    m_waves: int,
    n_waves: int,
    mma_m: int,
    mma_n: int,
    mma_k: int,
    w_bf16: bool = False,
    _skip_norm: bool = False,
    _skip_gemm: bool = False,
    bounded_rows: bool = False,
):
    """K2: up-GEMM + gated mean that re-forms ``xn`` on-the-fly from ``r2`` +
    ``rrms`` instead of reading a materialized ``xn``.

    The gated-mean multiply builds ``xn = r2 * rrms[m, s] * (1 + w[c])`` in
    registers (the reference's normalize-then-bf16-round order) right where a plain
    up-GEMM would load ``xn``. This lets K2 consume K1's stored ``r2`` (+ the tiny
    per-stream ``rrms``) directly -- so the ``xn`` HBM round-trip never happens and
    no separate norm-rebuild launch is needed.
    """
    hidden = hc_count * stream_dim
    inv_hc = 1.0 / hc_count
    block_threads = m_waves * n_waves * 64
    assert block_m % (m_waves * mma_m) == 0
    assert block_n % (n_waves * mma_n) == 0
    assert lowrank % mma_k == 0
    assert stream_dim % block_n == 0
    n_cblocks = stream_dim // block_n
    assert block_n % VEC == 0
    assert (block_m * (block_n // VEC)) % block_threads == 0

    @flyc.kernel(
        name=f"gr_k2_up_gate_mix_norm_hc{hc_count}_hs{stream_dim}_r{lowrank}"
        f"_bm{block_m}_bn{block_n}{'_wbf16' if w_bf16 else ''}"
        f"{'_br' if bounded_rows else ''}",
        known_block_size=[block_threads, 1, 1],
    )
    def kernel(
        lora: fx.Tensor,  # [M, lowrank] bf16
        r2: fx.Tensor,  # [M, hidden] bf16 (un-normalized combined residual)
        rrms: fx.Tensor,  # [M, hc] f32
        w: fx.Tensor,  # [w_len] bf16 or f32 grouped-RMSNorm weight
        w_up: fx.Tensor,  # [hidden, lowrank] bf16
        block_input: fx.Tensor,  # [M, stream_dim] bf16
    ):
        tid = fx.thread_idx.x
        real_rows = fx.Int32(fx.get_scalar(r2.shape[0]))
        bid_m = fx.block_idx.x
        bid_c = fx.block_idx.y

        lora_buf = fx.rocdl.make_buffer_tensor(lora, max_size=True)
        wup_buf = fx.rocdl.make_buffer_tensor(w_up, max_size=True)
        out_buf = fx.rocdl.make_buffer_tensor(block_input, max_size=True)
        r2_g = GTensor(r2, T.bf16, (1, hidden))
        rrms_g = GTensor(rrms, T.f32, (1, hc_count))
        w_g = GTensor(w, T.bf16 if w_bf16 else T.f32, (1, w_len))

        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(mma_m, mma_n, mma_k, fx.BFloat16))
        tiled_mma = fx.make_tiled_mma(
            mma_atom,
            fx.make_layout((m_waves, n_waves, 1), (n_waves, 1, 0)),
            fx.make_tile(None, None, ab_k_perm(mma_k)),
        )
        thr_mma = tiled_mma.thr_slice(tid)

        copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        thr_copy_A = fx.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(tid)
        thr_copy_B = fx.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(tid)

        out_g = GTensor(block_input, T.bf16, (1, stream_dim))

        @fx.struct
        class SharedStorage:
            gate: fx.Array[fx.Float32, block_m * block_n, 16]

        storage = fx.SharedAllocator().allocate(SharedStorage)
        smem = storage.gate.peek().ptr

        bA = fx.slice(fx.zipped_divide(lora_buf, (block_m, lowrank)), (None, bid_m))
        frag_A = thr_mma.make_fragment_A(bA)
        copy_frag_A = thr_copy_A.retile(frag_A)
        fx.copy(copy_atom, thr_copy_A.partition_S(bA), copy_frag_A)

        row_coords = fx.make_view(0, fx.make_layout((block_m, block_n), (1, 0)))
        col_coords = fx.make_view(0, fx.make_layout((block_m, block_n), (0, 1)))
        cRow = thr_mma.partition_C(row_coords)
        cCol = thr_mma.partition_C(col_coords)

        bB_all = fx.zipped_divide(wup_buf, (block_n, lowrank))
        gC = fx.flat_divide(out_buf, (block_m, block_n))[None, None, bid_m, bid_c]
        frag_gate = thr_mma.make_fragment_C(gC)
        lds_layout = fx.make_layout((block_m, block_n), (block_n, 1))

        vecs_per_row = block_n // VEC
        iters = (block_m * vecs_per_row) // block_threads
        acc = [[fx.Float32(0.0)] * VEC for _ in range_constexpr(iters)]
        c_base = bid_c * block_n

        gate_n = fx.size(frag_gate.shape).unpack()
        sGate = fx.make_view(smem, lds_layout)
        for s in range_constexpr(hc_count):
            n_tile = s * n_cblocks + bid_c
            bB = fx.slice(bB_all, (None, n_tile))
            frag_B = thr_mma.make_fragment_B(bB)
            copy_frag_B = thr_copy_B.retile(frag_B)
            fx.copy(copy_atom, thr_copy_B.partition_S(bB), copy_frag_B)

            frag_gate.fill(0.0)
            if not _skip_gemm:
                fx.gemm(
                    tiled_mma,
                    frag_gate,
                    frag_A,
                    frag_B,
                    frag_gate,
                    traversal_order=fx.GemmTraversalOrder.KNM,
                )
            fx.gpu.barrier()
            for i in range_constexpr(gate_n):
                sGate[fx.get_scalar(cRow[i]), fx.get_scalar(cCol[i])] = frag_gate[i]
            fx.gpu.barrier()

            for it in range_constexpr(iters):
                v = it * block_threads + tid
                local_m = v // vecs_per_row
                c0 = (v % vecs_per_row) * VEC
                g_m = bid_m * block_m + local_m
                g_c = c_base + c0
                col = s * stream_dim + g_c
                gate_vec = fx.ptr_load(
                    smem + local_m * block_n + c0,
                    result_type=fx.Vector.make_type(VEC, fx.Float32),
                )
                # Match the reference order: normalize in f32, round to bf16,
                # then widen for the gated-mean multiply.
                safe_m = g_m
                if fx.const_expr(bounded_rows):
                    safe_m = (g_m < real_rows).select(g_m, 0)
                r2_vec = fx.Vector(r2_g.load(safe_m * hidden + col, vec_size=VEC)).to(
                    fx.Float32
                )
                # The diagnostic path omits normalization to isolate its cost.
                xn_vec = r2_vec
                if not _skip_norm:
                    rr = fx.Float32(rrms_g.load(safe_m * hc_count + s, vec_size=1))
                    wv = []
                    if w_bf16:
                        w8 = fx.Vector(w_g.load(col % w_len, vec_size=VEC)).to(
                            fx.Float32
                        )
                        for e in range_constexpr(VEC):
                            wv.append(w8[e])
                    else:
                        # Read the VEC-wide f32 (1+w) slice in 128-bit chunks.
                        for c4 in range_constexpr(VEC // 4):
                            w4 = fx.Vector(
                                w_g.load((col + c4 * 4) % w_len, vec_size=4)
                            ).to(fx.Float32)
                            for e4 in range_constexpr(4):
                                wv.append(w4[e4])
                    xn_e = [
                        (r2_vec[e] * rr * (fx.Float32(1.0) + wv[e]))
                        for e in range_constexpr(VEC)
                    ]
                    xn_vec = (
                        fx.Vector.from_elements(xn_e, dtype=fx.Float32)
                        .to(fx.BFloat16)
                        .to(fx.Float32)
                    )
                for e in range_constexpr(VEC):
                    acc[it][e] = acc[it][e] + sigmoid_f32(gate_vec[e]) * xn_vec[e]

        for it in range_constexpr(iters):
            v = it * block_threads + tid
            local_m = v // vecs_per_row
            c0 = (v % vecs_per_row) * VEC
            g_m = bid_m * block_m + local_m
            g_c = c_base + c0
            out_vec = [acc[it][e] * fx.Float32(inv_hc) for e in range_constexpr(VEC)]
            # The guard lets LLVM sink the epilogue math out of the stream loop
            # (fewer full vmcnt drains); the seam slices padded rows away anyway.
            # The bf16 vector must be built inside the guard so it sinks too.
            if fx.const_expr(bounded_rows):
                if g_m < real_rows:
                    dst = out_g
                    dst.store(
                        g_m * stream_dim + g_c,
                        fx.Vector.from_elements(out_vec, dtype=fx.Float32).to(
                            fx.BFloat16
                        ),
                        vec_size=VEC,
                    )
            else:
                out_g.store(
                    g_m * stream_dim + g_c,
                    fx.Vector.from_elements(out_vec, dtype=fx.Float32).to(fx.BFloat16),
                    vec_size=VEC,
                )

    @flyc.jit
    def launch(
        lora: fx.Tensor,
        r2: fx.Tensor,
        rrms: fx.Tensor,
        w: fx.Tensor,
        w_up: fx.Tensor,
        block_input: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        # Bounded callers size the grid by the real residual rows, so K2 never
        # launches all-padding row tiles.
        tokens = fx.Int32(fx.get_scalar(r2.shape[0] if bounded_rows else lora.shape[0]))
        grid_m = (tokens + block_m - 1) // block_m
        kernel(lora, r2, rrms, w, w_up, block_input).launch(
            grid=(fx.Int64(grid_m), n_cblocks, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


def flydsl_up_gate_mix_norm(
    lora: torch.Tensor,
    r2: torch.Tensor,
    rrms: torch.Tensor,
    norm_weight: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    block_input: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    m_waves: int | None = None,
    n_waves: int | None = None,
    stream: torch.cuda.Stream | None = None,
    _skip_norm: bool = False,
    _skip_gemm: bool = False,
    branch_mode: str = "branchwise",
    slp: bool = True,
    grid_swap: int = 0,
    bounded_rows: bool = False,
) -> torch.Tensor:
    """K2: fused up-GEMM + gated mean that re-forms ``xn`` from ``r2`` + ``rrms``.

    Takes K1's stored combined residual and per-stream reciprocal RMS instead of
    a materialized ``xn``. Returns ``block_input`` [M, stream_dim] bf16, written
    into ``block_input`` when given; it must not overlap any input.

    By default stores are not row-masked: ``M`` must be a multiple of the tile
    height (64 by default, or ``block_m``), and callers with a row tail pad every
    input and slice the result. With ``bounded_rows=True`` the grid and the
    residual reads and stores use the real row count of ``r2``, so ``lora`` and
    ``rrms`` may be padded while ``r2`` is not.

    ``branch_mode`` is "branchwise" (LDS-staged branch mean, uses ``w_up``) or
    "combined"/"separate" (register-only branch GEMMs, which take the
    16-channel-panel ``w_up``). ``slp`` enables LLVM SLP vectorization for the
    register-only modes only. ``grid_swap=1`` swaps the grid axes without
    changing which tile each workgroup computes.
    """
    require_supported_arch()
    # lora may be a strided view of K1's packed [M, lowrank+hc] output (the
    # first ``lowrank`` columns). Only the inner (lowrank) dim must be
    # contiguous; a non-unit row stride (= packed width) is read directly, so
    # the fused tail skips a full ``.contiguous()`` copy of lora.
    if lora.ndim != 2 or lora.dtype != torch.bfloat16 or lora.stride(1) != 1:
        raise ValueError("lora must be 2-D bf16 with a contiguous inner dimension")
    tokens, lowrank = lora.shape
    dev = lora.device
    residual_rows = r2.shape[0] if bounded_rows and r2.ndim == 2 else tokens
    if r2.ndim != 2 or residual_rows > tokens or r2.shape[0] != residual_rows:
        raise ValueError(f"r2 must be 2-D with {tokens} rows")
    hidden = r2.shape[1]
    stream_dim = check_streams(hidden, hc_count)
    check_tensor("r2", r2, (residual_rows, hidden), dev)
    check_tensor("rrms", rrms, (tokens, hc_count), dev, dtype=torch.float32)
    if branch_mode == "branchwise":
        _validate_w_up(w_up, hidden, lowrank, dev)
    else:
        check_tensor("w_up", w_up, (160, 4, 16, 320), dev)
    check_norm_weight(norm_weight, stream_dim, hidden, dev)
    if block_input is not None:
        check_tensor("block_input", block_input, (tokens, stream_dim), dev)
        check_no_overlap(
            {"block_input": block_input},
            {
                "lora": lora,
                "r2": r2,
                "rrms": rrms,
                "norm_weight": norm_weight,
                "w_up": w_up,
            },
        )
    ctx, stream = stream_scope(stream, dev)
    with ctx:
        return _up_gate_mix_norm(
            lora,
            r2,
            rrms,
            norm_weight,
            w_up,
            hc_count,
            stream,
            block_input,
            block_m,
            block_n,
            m_waves,
            n_waves,
            _skip_norm,
            _skip_gemm,
            branch_mode,
            slp,
            grid_swap,
            bounded_rows,
        )


def _up_gate_mix_norm(
    lora: torch.Tensor,
    r2: torch.Tensor,
    rrms: torch.Tensor,
    norm_weight: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    stream: int,
    block_input: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    m_waves: int | None = None,
    n_waves: int | None = None,
    _skip_norm: bool = False,
    _skip_gemm: bool = False,
    branch_mode: str = "branchwise",
    slp: bool = True,
    grid_swap: int = 0,
    bounded_rows: bool = False,
) -> torch.Tensor:
    """K2 body for validated inputs; ``stream`` is the raw handle of the current stream."""
    tokens, lowrank = lora.shape
    hidden = r2.shape[1]
    stream_dim = hidden // hc_count
    if block_input is None:
        block_input = torch.empty(
            tokens, stream_dim, dtype=torch.bfloat16, device=lora.device
        )
    if tokens == 0:
        return block_input
    w_bf16 = norm_weight.dtype == torch.bfloat16 and norm_weight.is_contiguous()
    w = norm_weight.reshape(-1) if w_bf16 else norm_weight_f32(norm_weight)
    w_len = w.numel()

    arch = arch_name(lora.device)
    mma = mfma_bf16(arch)
    tuned = up_gate_mix_config(arch, tokens, lora.stride(0))
    # The table is keyed by token count and packed width only; drop entries
    # whose tile does not fit this stream width, low rank or the device limits.
    if tuned and _k2_tile_error(
        arch,
        stream_dim,
        lowrank,
        tuned["block_m"],
        tuned["block_n"],
        tuned["m_waves"],
        tuned["n_waves"],
        branch_mode,
    ):
        tuned = None
    block_m, block_n, m_waves, n_waves = _resolve_up_gate_cfg(
        tuned,
        tokens,
        block_m,
        block_n,
        m_waves,
        n_waves,
    )
    if type(grid_swap) is not int or grid_swap not in (0, 1):
        raise ValueError(f"grid_swap must be 0 or 1, got {grid_swap!r}")
    err = _k2_tile_error(
        arch, stream_dim, lowrank, block_m, block_n, m_waves, n_waves, branch_mode
    )
    if err is not None:
        raise ValueError(f"invalid K2 tile {block_m}x{block_n} ({branch_mode}): {err}")
    if tokens % block_m:
        raise ValueError(
            f"tokens={tokens} must be a multiple of block_m={block_m}; pad the "
            "rows to a multiple of 64"
        )
    if branch_mode != "branchwise":
        # The register-branch kernel hardcodes these (10240-wide r2 view, 4
        # branches, 320-wide A tile, gfx950-only bf16 MFMA atom).
        if (
            hc_count != 4
            or hidden != 10240
            or lowrank != 320
            or norm_weight.numel() != hidden
        ):
            raise ValueError(
                "register-branch K2 requires hc_count=4, hidden=10240, "
                "lowrank=320 and a full-width norm_weight"
            )
        if get_gfx_runtime() != "gfx950":
            raise ValueError("register-branch K2 requires gfx950")
        launch = _build_up_gate_mix_interleaved(
            block_m, block_n, m_waves, n_waves, w_bf16, branch_mode, slp, grid_swap
        )
        _run_compiled(launch, lora, r2, rrms, w, w_up, block_input, fx.Stream(stream))
    else:
        launch = _build_up_gate_mix_norm(
            hc_count,
            stream_dim,
            lowrank,
            w_len,
            block_m,
            block_n,
            m_waves,
            n_waves,
            mma.mma_m,
            mma.mma_n,
            mma.mma_k,
            w_bf16,
            _skip_norm,
            _skip_gemm,
            bounded_rows,
        )
        _run_compiled(launch, lora, r2, rrms, w, w_up, block_input, fx.Stream(stream))
    return block_input


_UP_GATE_DEFAULTS = {"block_m": 64, "block_n": 64, "m_waves": 1, "n_waves": 2}


def _resolve_up_gate_cfg(tuned, tokens, block_m, block_n, m_waves, n_waves):
    """Merge explicit args over the tuned config over the hard-coded defaults.

    A tuned ``block_m`` that does not divide ``tokens`` is dropped back to the
    default so the tail assertion never fires on a table-selected block size.
    """
    base = dict(_UP_GATE_DEFAULTS)
    if tuned:
        base.update(tuned)
        if tokens % base["block_m"]:
            base = dict(_UP_GATE_DEFAULTS)
    override = {
        "block_m": block_m,
        "block_n": block_n,
        "m_waves": m_waves,
        "n_waves": n_waves,
    }
    for k, v in override.items():
        if v is not None:
            base[k] = v
    return base["block_m"], base["block_n"], base["m_waves"], base["n_waves"]


@lru_cache(maxsize=128)
def _build_up_gate_mix_interleaved(
    block_m,
    block_n,
    m_waves,
    n_waves,
    w_bf16,
    branch_mode,
    slp,
    grid_swap=0,
):
    """Register-owned branch mean; prepared 16-channel panels preserve K order.

    Combined N is (channel panel, branch, channel-in-panel). N waves stay
    within the panel for separate GEMMs; combined uses one N wave so all
    four branch values for each output remain in the same lane.
    """
    if type(grid_swap) is not int or grid_swap not in (0, 1):
        raise ValueError("K2 grid swap must be in {0,1}")
    threads = 64 * m_waves * n_waves
    combined = branch_mode == "combined"
    full_n = block_n * 4 if combined else block_n

    @flyc.kernel(
        name=f"gr_k2_interleaved_bm{block_m}_bn{block_n}_w{m_waves}x{n_waves}_{branch_mode}_slp{int(slp)}"
        f"_wb{int(w_bf16)}" + ("_gs1" if grid_swap else ""),
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        lora: fx.Tensor,
        r2: fx.Tensor,
        rrms: fx.Tensor,
        w: fx.Tensor,
        w_up: fx.Tensor,
        out: fx.Tensor,
    ):
        tid = fx.thread_idx.x
        bm, bc = fx.block_idx.x, fx.block_idx.y
        if fx.const_expr(grid_swap):
            # Groups operand-sharing workgroups on one XCD assuming gfx950's 8-XCD
            # round-robin placement; other XCD counts are correct but may lose L2 reuse.
            bm, bc = fx.block_idx.y, fx.block_idx.x
        rows = fx.Int32(fx.get_scalar(r2.shape[0]))
        mma = fx.make_tiled_mma(
            fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16)),
            fx.make_layout((m_waves, n_waves, 1), (n_waves, 1, 0)),
            fx.make_tile(None, None, ab_k_perm(32)),
        )
        thr = mma.thr_slice(tid)
        atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        ca = fx.make_tiled_copy_A(atom, mma).get_slice(tid)
        cb = fx.make_tiled_copy_B(atom, mma).get_slice(tid)
        la = fx.rocdl.make_buffer_tensor(lora, max_size=False)
        a = fx.zipped_divide(la, (block_m, 320))[None, bm]
        fa = thr.make_fragment_A(a)
        fx.copy(atom, ca.partition_S(a), ca.retile(fa))
        wu = fx.rocdl.make_buffer_tensor(w_up, max_size=False)
        ob = fx.rocdl.make_buffer_tensor(out, max_size=False)
        tile = fx.flat_divide(ob, (block_m, block_n))[None, None, bm, bc]
        coords_m = thr.partition_C(
            fx.make_view(0, fx.make_layout((block_m, block_n), (1, 0)))
        )
        coords_n = thr.partition_C(
            fx.make_view(0, fx.make_layout((block_m, block_n), (0, 1)))
        )
        result = thr.make_fragment_C(tile)
        count = fx.size(result.shape).unpack()
        sums = [fx.Float32(0.0) for _ in range_constexpr(count)]
        residual = fx.make_view(
            fx.get_iter(r2), fx.make_layout((r2.shape[0], 10240), (10240, 1))
        )
        scales = fx.make_view(
            fx.get_iter(rrms), fx.make_layout((rrms.shape[0], 4), (4, 1))
        )
        norm = fx.make_view(fx.get_iter(w), fx.make_layout(10240, 1))
        per_panel = 4 * (block_m // (16 * m_waves))
        branch_register_layout = fx.make_layout(
            ((per_panel, block_n // 16), 4), ((1, 4 * per_panel), per_panel)
        )
        if fx.const_expr(combined):
            bview = fx.make_view(
                fx.get_iter(wu), fx.make_layout((10240, 320), (320, 1))
            )
            b = fx.zipped_divide(bview, (full_n, 320))[None, bc]
            fb = thr.make_fragment_B(b)
            fx.copy(atom, cb.partition_S(b), cb.retile(fb))
            c = thr.make_fragment_C(
                fx.make_view(
                    fx.get_iter(ob), fx.make_layout((block_m, full_n), (full_n, 1))
                )
            )
            c.fill(0.0)
            fx.gemm(mma, c, fa, fb, c, traversal_order=fx.GemmTraversalOrder.KNM)
        for branch in range_constexpr(4):
            if fx.const_expr(not combined):
                # One branch view skips the other branches inside each 16-channel panel.
                bview = fx.make_view(
                    fx.add_offset(fx.get_iter(wu), branch * 16 * 320),
                    fx.make_layout(((16, 160), 320), ((320, 4 * 16 * 320), 1)),
                )
                b = fx.zipped_divide(bview, (block_n, 320))[None, bc]
                fb = thr.make_fragment_B(b)
                fx.copy(atom, cb.partition_S(b), cb.retile(fb))
                c = thr.make_fragment_C(tile)
                c.fill(0.0)
                fx.gemm(mma, c, fa, fb, c, traversal_order=fx.GemmTraversalOrder.KNM)
            for i in range_constexpr(count):
                row = bm * block_m + fx.Int32(fx.get_scalar(coords_m[i]))
                col = bc * block_n + fx.Int32(fx.get_scalar(coords_n[i]))
                safe_row = (row < rows).select(row, fx.Int32(0))
                x = fx.Float32(residual[safe_row, branch * 2560 + col])
                rs = fx.Float32(scales[safe_row, branch])
                wn = fx.Float32(norm[branch * 2560 + col])
                xn = ((x * rs) * (fx.Float32(1.0) + wn)).to(fx.BFloat16).to(fx.Float32)
                ci = i
                if fx.const_expr(combined):
                    ci = fx.get_scalar(
                        fx.crd2idx(
                            ((i % per_panel, i // per_panel), branch),
                            branch_register_layout,
                        )
                    )
                exponent = fx.math.exp2(
                    c[ci] * fx.Float32(-1.4426950408889634), fastmath="afn"
                )
                # arcp alone retains corrected division; fast selects the reciprocal sigmoid form.
                with fx.arith.fastmath("fast"):
                    sig = fx.Float32(1.0) / (fx.Float32(1.0) + exponent)
                sums[i] = sums[i] + sig * xn
        tile_coords = thr.partition_C(tile)
        for i in range_constexpr(count):
            row = bm * block_m + fx.Int32(fx.get_scalar(coords_m[i]))
            if row < rows:
                dst = tile_coords
                dst[i] = (sums[i] * fx.Float32(0.25)).to(fx.BFloat16)

    @flyc.jit
    def launch(
        lora: fx.Tensor,
        r2: fx.Tensor,
        rrms: fx.Tensor,
        w: fx.Tensor,
        w_up: fx.Tensor,
        out: fx.Tensor,
        stream: fx.Stream,
    ):
        rows = fx.Int32(fx.get_scalar(r2.shape[0]))
        kernel(lora, r2, rrms, w, w_up, out).launch(
            grid=(
                (2560 // block_n, fx.Int64((rows + block_m - 1) // block_m), 1)
                if fx.const_expr(grid_swap)
                else (fx.Int64((rows + block_m - 1) // block_m), 2560 // block_n, 1)
            ),
            block=(threads, 1, 1),
            stream=stream,
        )

    set_slp_vectorize_once_used(launch, slp)
    return launch
