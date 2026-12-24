# SPDX-License-Identifier: MIT
# ruff: noqa: B023  # closures are traced inside the unrolled iteration that defines them
"""Stage2 node reduction, rail transfer and output combine.

All CTAs pass through three phases rather than keeping fixed role partitions:

  Phase 1: Each CTA owns chunks, reads plane_slot_inbox with slot masks, and
           writes per-token node partials to node_accumulator. For remote-plane
           chunks, the same CTA posts a contiguous aggregate PUT WQE without
           ringing the doorbell, then increments wqe_posted[qp].

  Phase 2: The first NUM_QP CTAs each handle one QP in wave0. Wait for that
           QP's WQEs, publish return_group_ready for its chunks, and flush once
           to ring the doorbell. QPs need no ordering or shared barrier.

  Phase 3: All CTAs perform inter-node reduction. Phase 1 already reduced node
           partials; remote_partial_rx contains the peer's reduced values.
           Add and unpermute on chunk arrival without a global barrier.

Shapes are parameterized. Handle tail chunks when tokens is not divisible
by num_qp*chunk, rather than imposing the reference implementation's
"no tail transport here" divisibility restriction.
"""

from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import const_expr, gpu, ktrace, range_constexpr, rocdl
from flydsl.expr.typing import BFloat16, Float32, T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    _device_trap,
)
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    invalidate_l1 as _invalidate_l1,
)

from ..tensor_shim import buf_copy_store, ptr_buf_tensor
from . import communication as comm
from .buffer_addressing import (
    region_local_address,
    region_local_dev_comm,
    region_lsa_address,
    region_window_address,
)
from .communication import RailGda
from .communication import ccqe_enabled as _rail_ccqe
from .stage2_common import (
    _RETURN_SCALE_WORD,
    RETURN_BF16_PENDING,
    RETURN_FP8_PENDING,
    RETURN_SCALE_PENDING,
    _bf16_return_word,
    _ceil_div_rt,
    _fp8_encode8,
    _fp8_encode8_quad,
    _max_rt,
    _min_rt,
)
from .stage2_layout import (
    SD_CTR_B,
    SD_INV_B,
    _ceil_div,
    sdma_inverse_end,
    stage2_scratch_layout,
    tr_layout,
)

THREADS = (
    512  # kernel2 CTA width: 8 waves, the shape of the fused stage2 and single kernel
)


def _fp8_decode8(packed2, scale_e8m0):
    """Decode two i32 words (eight E4M3 bytes) and their E8M0 scale byte to Vector(8, f32).

    Follow moe_reduce.py:133-140. cvt_pk_f32_fp8 accepts one 32-bit source and a
    word selector, requiring four calls to decode two i32 words into eight f32 values.
    """
    scale_f32 = (
        (fx.Uint8(scale_e8m0).to(fx.Uint32).bitcast(fx.Int32)) << fx.Int32(23)
    ).bitcast(Float32)
    _v2f32 = T.vec(2, T.f32)
    w = fx.Vector(packed2)
    words = (w[0], w[0], w[1], w[1])
    lanes = []
    for pi in range_constexpr(4):
        pair = fx.Vector(
            rocdl.cvt_pk_f32_fp8(res=_v2f32, src=words[pi], word_sel=bool(pi & 1))
        )
        lanes.append(pair[0] * scale_f32)
        lanes.append(pair[1] * scale_f32)
    return fx.Vector.from_elements(lanes, Float32)


def _shared_entry_points(shared):
    """(drain(gen), combine_wait(gen), combine_loads(token, col), gate(gen, flags))
    of the fused shared experts (shared_experts.build_shared_experts), bound to
    their args; gate is None without the arrival-gate site."""
    hooks, args, lds = shared.hooks, shared.args, shared.lds

    def drain(gen, departed):
        if hooks.drain_gate is None:
            hooks.drain(lds, gen, args)
        else:
            hooks.drain(lds, gen, args, departed=departed)

    def gate(gen, flags_ptr):
        return hooks.drain_gate(lds, gen, args, flags_ptr)

    def wait(gen):
        hooks.combine_wait(gen, args)

    def loads(token, col):
        return hooks.combine_loads(token, col, args)

    return drain, wait, loads, (gate if hooks.drain_gate is not None else None)


def compile_stage2_node_combine(
    *,
    hidden: int,
    max_tokens: int,
    topk: int,
    rank: int,
    source_nodes: int = 2,
    gpus_per_node: int = 8,
    num_qp: int = 8,
    return_chunk_tokens: int = 16,
    rail_quant: str = "none",
    inbox_off: int,
    inbox_bytes: int,
    slot_mask_off: int,
    accumulator_off: int,
    accumulator_bytes: int,
    rx_off: int,
    rx_bytes: int,
    partial_ready_off: int,
    group_ready_off: int,
    consumed_off: int,
    arrival_off: int,
    s2_window_off: int,
    epoch_off: int,
    parity_planes: tuple,
    sdma: bool = False,
    threads: int = THREADS,
    token_ready: bool = False,
    rail_idx_off: int = 0,
    rail_idx_plane: int = 0,
    buffer_regions: tuple = (),
    gda_context_base: int = 0,
    lsa_peer_base: int = 0,
    gda_peer_stride: int = 1,
    gda_peer_lane: int = 0,
    gda_physical_width: int = 0,
    recv_overflow_off: int = 0,
    recv_overflow_plane: int = 0,
    forward_status_off: int = 0,
    shared_add: bool = False,
    local_bf16: bool = False,
    uncached_window: bool = False,
    p1dyn: int = 0,
    empty_packet_off: int = 0,
    return_rows_meta: tuple = (),
    check_return_payload: bool = False,
    internode_only_meta: tuple = (),
):
    """Build kernel2's body for a 512-thread (8-wave) CTA.

    ``shared_add``: the output buffer arrives holding a BF16 addend (the shared
    expert's output); the final combine stores bf16(bf16(routed) + addend) over it.
    ``uncached_window``: the CCO windows bypass L2, so Phase 3's completion counters
    take relaxed atomics (``_l1s``).

    ``local_bf16``: with the fp8 ``rail_quant``, only the remote planes
    (the rail payload) are quantized; the local plane's partial stays BF16 in
    the accumulator after the quantized planes (``LOCAL_ACC_OFF``).

    All *_off values are byte offsets relative to window local_ptr. Stage1 writes
    epoch_gate at epoch_off earlier on the same stream; read it for generation.
    Offsets refer to parity 0. Add each parity_planes size when generation & 1
    selects parity 1, so captured graph replays read the current generation/parity.
    parity_planes order: inbox, slot_mask, accumulator, rx, partial_ready,
    group_ready, consumed, arrival.
    """
    parity_planes = tuple(int(v) for v in parity_planes)
    RECV_STATUS = bool(recv_overflow_off)
    if RECV_STATUS and (not forward_status_off or not recv_overflow_plane):
        raise ValueError("receive overflow status needs both status and parity offsets")
    if RECV_STATUS and token_ready:
        raise NotImplementedError(
            "receive overflow propagation needs fixed-order return readiness"
        )
    _rail = RailGda(
        gda_context_base,
        peer_stride=gda_peer_stride,
        peer_lane=gda_peer_lane,
        rank=rank,
        physical_width=gda_physical_width,
    )
    # Atomic rail flags (communication.ATOMIC_FLAGS): return_consumed credits
    # are parity-plane words written once per generation (plane_flag_delta);
    # return_group_ready words exist only for this launch's chunks, so their
    # writer adds the difference to the value recorded in a shadow word
    # (shadow_flag_delta), and the add rides the chunk's data PUT.
    ATOMIC = _rail.atomic
    lsa_peer_base = int(lsa_peer_base)
    if lsa_peer_base < 0 or lsa_peer_base % int(gpus_per_node):
        raise ValueError("LSA peer base must align to a logical GPU node")
    region_indices = {(stage, name): index for stage, name, index in buffer_regions}
    NODES = int(source_nodes)
    if NODES < 2 or not 0 <= int(rank) < NODES * int(gpus_per_node):
        raise ValueError("rank must belong to the Stage2 node topology")
    if NODES != 2 and token_ready:
        raise NotImplementedError("multi-node Stage2 uses fixed-order rail")
    if epoch_off <= 0 or len(parity_planes) != 8:
        raise ValueError("kernel2 needs the epoch_gate offset and eight parity_planes")

    if hidden <= 0 or hidden % 512:
        # Require divisibility by 512, not 256: one wave covers 64 lanes x 8 BF16 values.
        # Otherwise tail columns would go unwritten. The upstream ABI already requires
        # hidden in [1024,8192] divisible by 512; also reject invalid direct calls here.
        raise ValueError("hidden must be a positive multiple of 512")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    # Every *_off must be window-relative and include stage2_offset. Region-relative
    # offsets silently redirect inter-node writes, so reject them at compile time.
    for _name in (
        "inbox_off",
        "slot_mask_off",
        "accumulator_off",
        "rx_off",
        "partial_ready_off",
        "group_ready_off",
    ):
        if int(locals()[_name]) < int(s2_window_off):
            raise ValueError(
                f"{_name} 小于 s2_window_off,看起来是 region 相对偏移;"
                "kernel2 要的是相对 window local_ptr 的偏移"
            )
    if int(num_qp) not in (1, 2, 4, 8):
        raise ValueError("num_qp must be one of 1,2,4,8")
    # The reference maps QP to wave. Extra waves idle when waves>QPs; otherwise
    # each wave handles num_qp//waves QPs sequentially. Both mappings require divisibility.
    THREADS = int(threads)
    if THREADS != 512:
        raise ValueError(f"kernel2 runs 512-thread (8-wave) CTAs, got {THREADS}")
    _waves = THREADS // 64
    if int(num_qp) < _waves or int(num_qp) % _waves:
        raise ValueError(f"num_qp({num_qp}) 必须是 wave 数({_waves}) 的整数倍")
    if int(consumed_off) < int(s2_window_off):
        raise ValueError("consumed_off 小于 s2_window_off,看起来是 region 相对偏移")
    if int(arrival_off) < int(s2_window_off):
        raise ValueError("arrival_off 小于 s2_window_off,看起来是 region 相对偏移")
    if return_chunk_tokens < 4:
        # return_group_ready has only max_tokens/4 slots; its granularity cannot be below four.
        raise ValueError("return_chunk_tokens must be >= 4")

    HIDDEN = int(hidden)
    MAX_TOKENS = int(max_tokens)
    TOPK = int(topk)
    CHUNK = int(return_chunk_tokens)
    # Use ceiling division: even CHUNK*TOPK < threads (for example, CHUNK=8) needs
    # one iteration. Bounds checks discard extra threads. Floor division previously
    # caused compilation failures when CHUNK changed.
    NUM_QP = int(num_qp)
    WAVES = THREADS // 64
    RECORD_BYTES = HIDDEN * 2  # One token's BF16 partial, without a header.
    # RECORD_BYTES describes rail PUT/GET bytes per token accumulator. Inbox rows
    # are per (token, topk slot), sized by kernel1 token_nbytes; these formats can
    # be quantized independently.
    # kernel1: row_base = slot * token_nbytes, token_nbytes = N_OUT + N_OUT//32
    if rail_quant not in ("none", "fp8_blockwise_1x32"):
        raise ValueError(
            f"rail_quant must be 'none' or 'fp8_blockwise_1x32' "
            f"(got {rail_quant!r})"
        )
    RAIL_FP8 = rail_quant == "fp8_blockwise_1x32"
    LOCAL_BF16 = bool(local_bf16)
    if check_return_payload and NODES != 2:
        raise ValueError("return payload checks require a two-node rail")
    if LOCAL_BF16 and not RAIL_FP8:
        raise ValueError("local_bf16 needs the fp8 rail")
    if RAIL_FP8:
        if HIDDEN % 32:
            raise ValueError("fp8 rail 要求 hidden 能被 32 整除(e8m0 块大小)")
        # Quantization halves RECORD_BYTES per token for PUT/GET, reducing the rail's
        # line-rate payload cost.
        RECORD_BYTES = HIDDEN + HIDDEN // 32
        if RECORD_BYTES % 8:
            raise ValueError(f"rail 行宽 {RECORD_BYTES} 不是 8 的倍数,put 源地址会错位")
    # LOCAL_BF16: the local plane's BF16 rows follow the NODES quantized planes.
    LOCAL_ACC_OFF = (NODES * MAX_TOKENS * RECORD_BYTES + 255) // 256 * 256
    if LOCAL_BF16 and int(accumulator_bytes) < LOCAL_ACC_OFF + MAX_TOKENS * HIDDEN * 2:
        raise ValueError(
            "local_bf16 needs max_tokens <= 4096 (the BF16 plane uses the FP32 capacity)"
        )
    INBOX_ROW_BYTES = HIDDEN * 2
    # Inbox bytes per plane; use separate descriptors when the two-plane inbox is >=2GiB.
    INBOX_PLANE_BYTES = MAX_TOKENS * TOPK * INBOX_ROW_BYTES
    INBOX_PER_PLANE = NODES * INBOX_PLANE_BYTES >= 1 << 31
    if INBOX_PLANE_BYTES >= 1 << 31:
        raise ValueError("inbox plane exceeds the 32-bit buffer-resource range")
    ACC_ROW_BYTES = RECORD_BYTES
    if INBOX_ROW_BYTES % 8:
        # VEC values per lane use one dwordx2/x4 load, requiring 8B-aligned row starts.
        raise ValueError(
            f"inbox 行宽 {INBOX_ROW_BYTES} 不是 8 的倍数,向量化 load 会错位"
        )
    VEC = 8  # Eight BF16 values per lane = 16B.
    PAYLOAD_WORDS = VEC // 4 if RAIL_FP8 else VEC // 2
    PENDING_WORD = RETURN_FP8_PENDING if RAIL_FP8 else RETURN_BF16_PENDING
    RED_BATCH = min(int(topk), 8)  # Outstanding top-k loads per reduction batch.
    RED_BATCHES = _ceil_div(int(topk), RED_BATCH)
    # Reduce units interleaved per wave step (see the reduce loop): at most 24
    # row loads in flight per wave (more intermittently ran far slower).
    RED_U = 4 if 4 * RED_BATCH <= 24 else 2
    # Combine units interleaved per wave step: NODES partial loads per unit, same 24 cap.
    CMB_U = max(1, min(4, 24 // NODES))
    CHUNKS_PER_WAVE = HIDDEN // (64 * VEC)  # One wave covers 512 columns.
    # Phase 1 assigns each (plane, token, hidden partition) to one wave.
    # HPARTS=CHUNKS_PER_WAVE gives exactly 512 columns per partition, avoiding
    # masked idle work. The old chunk mapping used four waves x two iterations
    # for seven useful slots, leaving one eighth idle.
    HPARTS = CHUNKS_PER_WAVE
    # [plane][chunk] completion counts identify the last wave to post the rail PUT.
    MAX_CHUNKS = _ceil_div(MAX_TOKENS, CHUNK)
    scratch = stage2_scratch_layout(NODES, MAX_TOKENS, CHUNK, NUM_QP)
    S_WQE, S_REQ, S_FINAL, S_CHUNK, S_P3 = (
        scratch[k] for k in ("wqe", "req", "final", "chunk", "p3")
    )
    S_SDMA_EPOCH = scratch["sdma_epoch"]
    S_SHADOW = scratch["shadow"]
    SH_CHUNKS = _ceil_div(MAX_TOKENS, CHUNK)

    node = int(rank) // int(gpus_per_node)
    REMOTE_NODES = tuple(n for n in range(NODES) if n != node)
    remote_node = REMOTE_NODES[0]
    local_plane = node
    remote_plane = remote_node
    RX_PEER_BYTES = int(rx_bytes) // (NODES - 1)
    GROUP_PEER_BYTES = parity_planes[5] // (NODES - 1)

    # Credits: a generation sends its return_consumed acknowledgements but
    # waits neither for the peers' nor for its own puts to land; a sender
    # instead checks the peer's g-2 credit (same parity slot) right before
    # overwriting that slot (Phase 1 post, token-ready _tr_post). The next
    # generation's posts and Phase 2 reap on the same ordered QP (ctx 0 ->
    # peer) drain the credit completions.
    # Phase1 / Phase3 entry acquires are invalidate_l1 only. It does not drop lines this CU
    # already holds, which suffices because within a launch no CU reads an
    # inbox, rail or accumulator line before its ready flag, and the launch acquire
    # already dropped older L2 lines, so a whole-L2 buffer_inv per CTA / chunk only
    # costs time.
    # Combine-tail paths: the NUM_QP QP-owner CTAs are dedicated (see the
    # Phase 1 work split).
    # Spin loops poll relaxed: a system-scope acquire load is a load plus an L2
    # invalidate (buffer_inv sc0 sc1) on every iteration; the g-2 credit only
    # orders our later RDMA put and S_FINAL is followed by an atomic.
    # Phase 1 puts different planes of a chunk on different CTAs (see the
    # Phase 1 work split).
    # Deferred credits (CRDEF, see _post_credits): generation g-1's credits go
    # out at the start of g; no Finalization (the last Phase 3 chunk resets the
    # counters and, with SDMA, does the copy-engine bookkeeping).
    # Chunk workers ring their own puts (WRING, see the Phase 1 post); CTA0
    # stamps S_CRDS once the credits are posted on ctx 0.
    # L1S: Phase 3's completion counters only count; the s_waitcnt + barrier before them already
    # completed this CTA's stores, so they need no release (relaxed atomics).
    L1S = uncached_window
    # FP8 node partials: the 1x32 block max by two DPP quad steps and the E8M0
    # derived in every lane (_fp8_encode8_quad, bit-identical to _fp8_encode8's
    # three dependent ds_bpermute round trips per unit).
    # PREPOST: each QP owner posts its chunk's
    # remote-plane PUT and ready value (doorbell unrung) right after the arrival wait,
    # while the work CTAs reduce; the chunk's last reducer then only waits for that
    # post and rings. MORI's post is a ~10 us chain of dependent QP-state accesses
    # (13.1 us after the reduce at TPR 128); the NIC reads the
    # source only after the doorbell, which still follows the chunk's release fence.
    # S_WQE[peer][qp] counts: owner posted (1), worker rang (2); Phase 2 resets it.
    # Not with virtual nodes (gda_peer_stride != 1): their LSA "put" copies the
    # source when it is posted (communication._virtual_put), i.e. before the reduce.
    PREPOST = gda_peer_stride == 1
    RM_COMPACT = bool(internode_only_meta)
    if RM_COMPACT and (return_rows_meta or token_ready or sdma or NODES != 2):
        raise ValueError(
            "internode_only_meta requires 2-node xgmi without return_rows_meta/token_ready"
        )
    if RM_COMPACT and (ATOMIC or RECV_STATUS) and not check_return_payload:
        raise ValueError("atomic or bounded compact returns require arrival checks")
    EARLY7 = (
        empty_packet_off > 0
        and PREPOST
        and not ATOMIC
        and not RM_COMPACT
        and not RECV_STATUS
        and not buffer_regions
        and not uncached_window
        and not p1dyn
        and RAIL_FP8
        and gda_context_base == 8
        and not gda_physical_width
        and (NODES, gpus_per_node, NUM_QP) == (2, 8, 8)
        and MAX_TOKENS == NUM_QP * CHUNK
        and 16 <= CHUNK <= 64
        and (CHUNK & (CHUNK - 1)) == 0
    )
    # CHUNK >= 16: the chunk-6 suffix packet is rows [8, CHUNK) (the owner then puts rows
    # [0, 8) only). With CHUNK 4 it starts at the end of the peer's rx plane with a
    # negative length (CHUNK - 8 rows): TPR 32 (return_chunk_tokens 4, fused shared
    # experts, default comm_alg) hung with node peers' arrival words reading 0.
    # Bookkeeping words without release/acquire: the Phase 1 chunk-counter reset
    # follows the chunk's release fence (a release store repeated its buffer_wbl2
    # sc0 sc1); the Phase 2 S_WQE reset and (no finalization reads S_FINAL) the
    # Phase 3 per-chunk / final counters only count: the next generation reads
    # them after the kernel boundary.
    # P1DYN=K (p1dyn=, fused part 1 only, NODES == 2): the remote-plane
    # reduce of part 1 is cut into slices of K CTA steps (K * WAVES * RED_U units of
    # one chunk) that CTAs claim from an agent counter as they reach the boundary,
    # instead of a fixed 1/n_cta share of every chunk per CTA. CTAs reach part 1 up to
    # one GEMM2 unit apart (t1024 ktrace: 49 us); with static shares every chunk waited
    # for its latest CTA. Each unit is still reduced by one wave in the same slot order,
    # so the output is bit-identical. Each slice counts one into the chunk counter; the
    # chunk's QP owner CTA polls it and posts (same fence / PREPOST / WRING chain).
    # The counter (scratch word S_P1C) is reset by the CTA whose claim returns the
    # last value of the call: every worker CTA claims until it gets an index past the
    # slices, exactly once past them, so that claim is the call's final access; the
    # next call's claims follow the kernel boundary (as the Phase 3 counters).
    # Chosen on the host (select_p1dyn: tune row + split_local), passed as p1dyn=.
    P1DYN = int(p1dyn)
    if P1DYN < 0:
        raise ValueError("p1dyn must be >= 0")
    if token_ready or sdma or NODES != 2:
        P1DYN = 0  # see select_p1dyn
    P1_SLU = P1DYN * WAVES * RED_U  # units per slice
    P1_SPC = _ceil_div(CHUNK * HPARTS, P1_SLU) if P1DYN else 0  # slices per full chunk
    S_P1C = scratch["final"] + 1
    if P1DYN and scratch["chunk"] <= S_P1C:
        raise ValueError("P1DYN claim word does not fit the scratch padding")
    S_CRDS = scratch["final"] + 2  # credits-posted stamp (see _post_credits)
    if scratch["chunk"] <= S_CRDS:
        raise ValueError("credit stamp word does not fit the scratch padding")
    check_tag = "rcheck_word" if L1S else "rcheck_word_wt"
    if not RAIL_FP8:
        check_tag = "rcheck_bf16"
    kernel_key = (
        f"megamoe_k2_h{HIDDEN}_t{MAX_TOKENS}_k{TOPK}"
        + ("_l1s" if L1S else "")
        + f"_qp{NUM_QP}_c{CHUNK}_w{WAVES}"
        # Include rail CQ CCQE polling mode in the kernel name, which is the FlyDSL cache key.
        + ("_ccqe" if _rail_ccqe() else "")
        + (f"_{check_tag}" if check_return_payload else "")
        + ("_qr8" if RAIL_FP8 else "")
        + (f"_p1d{P1DYN}" if P1DYN else "")
        + f"_de{epoch_off}_"
        + "_".join(str(v) for v in parity_planes)
        # Layout offsets are part of the compiled-handle cache identity.
        + "_scratch"
        + "x".join(
            str(scratch[k]) for k in ("req", "sdma_epoch", "final", "chunk", "p3")
        )
        + ("_sd" if sdma else "")
        + (f"_ru{RED_U}" if RED_U > 1 else "")
        + f"_cu{CMB_U}r"
        + ("_trf" if token_ready else "")  # token_ready implies sdma
        + ("_c1" if buffer_regions else "")
        + (
            f"_vl{gda_peer_stride}l{gda_peer_lane}b{lsa_peer_base}"
            if gda_peer_stride != 1
            else ""
        )
        + ("_recv_status_poster" if RECV_STATUS else "")
        + (f"_early7z{empty_packet_off}_early6s24" if EARLY7 else "")
        + (
            f"_rr8x{return_rows_meta[0]}x{return_rows_meta[1]}"
            if return_rows_meta
            else ""
        )
        + (
            f"_rmc{internode_only_meta[0]}x{internode_only_meta[1]}x{internode_only_meta[2]}"
            if RM_COMPACT
            else ""
        )
        + (f"_ctx{gda_context_base}" if gda_context_base else "")
        + (f"_n{NODES}_r{rank}" if NODES != 2 else "")
        + ("_sha" if shared_add else "")
        + ("_lb16" if LOCAL_BF16 else "")
        + ("_wadd" if ATOMIC else "")
    )
    kernel_tags = [
        f"cb{NUM_QP}x{CHUNK}",  # combine: rail QPs x tokens per chunk
        check_tag if check_return_payload else "",
        "qr8" if RAIL_FP8 else "",
        "lb16" if LOCAL_BF16 else "",
        f"p1d{P1DYN}" if P1DYN else "",
        "sd" if sdma else "",
        "trf" if token_ready else "",
        "e7" if EARLY7 else "",
        "rr" if return_rows_meta else "",
        "ioc" if RM_COMPACT else "",
        "rs" if RECV_STATUS else "",
        "sha" if shared_add else "",
        "wadd" if ATOMIC else "",
    ]
    # Token-ready rail (fused remote-first only, see tr_layout): the remote
    # plane goes out in completion order, CHUNK tokens a batch, each batch
    # with its token ids; part 2 reduces only the local plane and combines
    # the partner's batches through those ids.
    TRC = bool(token_ready)
    if TRC and (INBOX_PER_PLANE or CHUNK < WAVES or not RAIL_FP8):
        raise ValueError(
            "token_ready needs fp8 rail, one inbox descriptor and CHUNK >= waves"
        )
    if TRC and (
        int(rail_idx_off) < int(s2_window_off) or int(rail_idx_plane) < 8 * MAX_TOKENS
    ):
        raise ValueError("token_ready needs the rail_idx region")
    TRL2 = tr_layout(MAX_TOKENS, TOPK, atomic=comm.ATOMIC_FLAGS) if TRC else None
    RIDX_OFF, RIDX_PLANE = int(rail_idx_off), int(rail_idx_plane)

    # Token-ready addresses: the region table under separate buffers, else
    # window offset + parity plane from the single arena (as k2_body does).
    def _s2_local(arena_ptr, name, off, plane, par):
        if const_expr(bool(buffer_regions)):
            return region_local_address(arena_ptr, region_indices[2, name], par)
        return arena_ptr + fx.Int64(off) + par * fx.Int64(plane)

    def _s2_window(arena_win, arena_ptr, name, off, plane, par):
        if const_expr(bool(buffer_regions)):
            return region_window_address(arena_ptr, region_indices[2, name], par)
        return arena_win, fx.Int64(off) + par * fx.Int64(plane)

    def _tr_gen(arena_ptr):
        # Relaxed agent load of Stage1's epoch_gate (same stream); SGPR result.
        epoch_ptr = arena_ptr + fx.Int64(epoch_off)
        if const_expr(bool(buffer_regions)):
            epoch_ptr = region_local_address(
                arena_ptr, region_indices[1, "epoch_gate"], fx.Int64(0)
            )
        gen = fx.Int64(
            rocdl.readfirstlane(
                T.i64,
                fx.Int64(comm.load_i64_global_agent_relaxed(epoch_ptr)).ir_value(),
            )
        )
        return gen, gen & fx.Int64(1)

    def _tr_words(arena_ptr, par):
        return _s2_local(
            arena_ptr, "plane_slot_arrived", arrival_off, parity_planes[7], par
        )

    # SDMA stage2 (fused remote-first only): kernel1's rows land packed in the
    # inbox; inv (in the arrival region, see compile_mega_moe_stage2) maps each
    # (plane, token, slot) to its row, and each node peer's copy engine signals
    # once after the remote half and once at the end of every forward.
    sdma = bool(sdma)
    if TRC and not sdma:
        raise ValueError("token_ready needs the SDMA stage2")
    SD_RB8 = HIDDEN + HIDDEN // 32  # FP8 row + E8M0 scales (see p2p_scatter_epilog)
    LOCAL_RANK = int(rank) % int(gpus_per_node)
    if (
        sdma
        and sdma_inverse_end(NODES, MAX_TOKENS, TOPK) > NODES * MAX_TOKENS * TOPK * 8
    ):
        raise ValueError("inv does not fit the arrival region")

    @flyc.jit
    def _post_credits(
        dev_comm, arena_win, arena_ptr, par, generation, wave, ring=False
    ):
        """CTA0: generation g-1's return_consumed acknowledgements, one wave per
        peer on ctx 0 (deferred from the end of g-1). A peer reads them only
        before its g+1 puts into the same parity slot (g-2 check). ring: ring
        the doorbell now (token-ready; else a later ctx-0 ring releases them)."""
        _pv = fx.Int64(1) - par
        _cr_win = arena_win
        _cr_off = fx.Int64(consumed_off) + _pv * fx.Int64(parity_planes[6])
        if const_expr(bool(buffer_regions)):
            _cr_win, _cr_off = region_window_address(
                arena_ptr, region_indices[2, "return_consumed"], _pv
            )
        for _peer_index in range_constexpr(NODES - 1):
            if wave == fx.Int32(_peer_index % WAVES):
                _peer_node = REMOTE_NODES[_peer_index]
                _destination_index = node - int(node > _peer_node)
                _rail.post_credit(
                    dev_comm,
                    fx.Int32(0),
                    fx.Int32(_peer_node),
                    _cr_win,
                    _cr_off + fx.Int64(_destination_index * 8),
                    generation - fx.Int64(1),
                )
                if const_expr(ring):
                    _rail.flush_async(dev_comm, fx.Int32(0), fx.Int32(_peer_node))

    def _sdma_done(arg_scratch, arrival_ptr):
        """Thread 0 of the CTA that completed the forward's last Phase 3 chunk
        (CTA0 without chunks): every node peer claimed its landing rows here
        before its data (which we have read): free them for generation + 2,
        and count this forward's two copy-engine signals per peer. Both parts
        of every CTA read the epoch before (their arrival waits)."""
        comm.store_i32_global_system_relaxed(
            arrival_ptr + fx.Int64(SD_CTR_B), fx.Int32(0)
        )
        comm.atomic_add_agent(arg_scratch + fx.Int64(S_SDMA_EPOCH * 4), fx.Int32(1))

    # Device-function body: the fused stage2 kernel and the single kernel inline
    # it with a virtual block index and grid.
    @flyc.jit
    def k2_body(
        dev_comm: fx.Int64,
        arena_win: fx.Int64,
        arena_ptr: fx.Int64,
        arg_output_bf16: fx.Int64,
        arg_scratch: fx.Int64,
        local_tokens: fx.Int32,
        bx: fx.Int32,
        grid: fx.Int32,
        part=0,
        gen_value=None,
        p1_lds=None,
        shared=None,
    ):
        # shared (single kernel, fused shared experts; shared_experts.py):
        # SimpleNamespace(hooks, args, post). Phase 3 adds sh_out[j] to the
        # routed sum before the BF16 rounding; with post the non-QP-owner
        # CTAs drain the shared units right before Phase 3.
        if const_expr(shared is not None and (TRC or part == 1)):
            raise ValueError("fused shared experts need Phase 3 without token_ready")
        # Plain callables: the AST rewriter takes a method call on a captured
        # object inside a dynamic if/for (shared.hooks.x(...)) for a mutation
        # and tries to carry that object as scf state.
        sh_drain = sh_wait = sh_loads = sh_gate = None
        if const_expr(shared is not None):
            sh_drain, sh_wait, sh_loads, sh_gate = _shared_entry_points(shared)
        if const_expr(sdma and part not in (1, 2)):
            raise ValueError("sdma kernel2 runs only as the fused parts 1 and 2")
        # P1DYN applies to part 1 only; its claim broadcast uses the LDS word the
        # boundary hook hands over (kernel1's probe word, dead once part 1 starts).
        P1D = bool(P1DYN) and part == 1
        if const_expr(P1D and p1_lds is None):
            raise ValueError("P1DYN needs the boundary hook's LDS word")
        tx = fx.Int32(gpu.thread_id("x"))
        wave = tx // fx.Int32(64)
        lane = tx % fx.Int32(64)

        # As in kernel1: relaxed load without buffer_inv; readfirstlane keeps the value in SGPRs.
        if const_expr(gen_value is None):
            generation, _par = _tr_gen(arena_ptr)
        else:
            # Single fused kernel: Stage1 handed the generation over in registers.
            generation = gen_value
            _par = generation & fx.Int64(1)
        inbox_ptr = _s2_local(
            arena_ptr, "plane_slot_inbox", inbox_off, parity_planes[0], _par
        )
        mask_ptr = _s2_local(
            arena_ptr, "node_dest_slot_mask", slot_mask_off, parity_planes[1], _par
        )
        accum_ptr = _s2_local(
            arena_ptr, "node_accumulator", accumulator_off, parity_planes[2], _par
        )
        rx_ptr = _s2_local(
            arena_ptr, "remote_partial_rx", rx_off, parity_planes[3], _par
        )
        ready_ptr = _s2_local(
            arena_ptr, "node_partial_ready", partial_ready_off, parity_planes[4], _par
        )
        group_ready_ptr = _s2_local(
            arena_ptr, "return_group_ready", group_ready_off, parity_planes[5], _par
        )
        credit_ptr = _s2_local(
            arena_ptr, "return_consumed", consumed_off, parity_planes[6], _par
        )
        arrival_ptr = _tr_words(arena_ptr, _par)
        rx_win, _rx_off = _s2_window(
            arena_win, arena_ptr, "remote_partial_rx", rx_off, parity_planes[3], _par
        )
        accumulator_win, _accumulator_off = _s2_window(
            arena_win,
            arena_ptr,
            "node_accumulator",
            accumulator_off,
            parity_planes[2],
            _par,
        )
        group_ready_win, _group_ready_off = _s2_window(
            arena_win,
            arena_ptr,
            "return_group_ready",
            group_ready_off,
            parity_planes[5],
            _par,
        )

        def _ready_add(peer_index, ck, value):
            # Atomic flags: the add for return_group_ready word (plane _par, peer, ck).
            shadow = (
                arg_scratch
                + fx.Int64(S_SHADOW * 4)
                + (
                    (_par * fx.Int64(NODES - 1) + fx.Int64(peer_index))
                    * fx.Int64(SH_CHUNKS)
                    + fx.Int64(ck)
                )
                * fx.Int64(8)
            )
            return comm.shadow_flag_delta(shadow, value, lane)

        # This rank's Stage1 writes node_dest_slot_mask with local buffer_store
        # (stage1.py:891/:1487). kernel2 follows on the same rank and stream, with no
        # cross-GPU ordering dependency, so cache-bypassing system loads are unnecessary.
        # Previously both sites used load_i32_global_system_relaxed: once per (token,slot)
        # while waiting, repeating a token up to 16 times, and once per reduction unit,
        # for nearly 100,000 uncacheable reads.
        mask_rsrc = buffer_ops.create_buffer_resource_from_addr(
            mask_ptr, num_records_bytes=fx.Int32(NODES * MAX_TOKENS * 4)
        )
        if const_expr(not INBOX_PER_PLANE):
            inbox_rsrc = buffer_ops.create_buffer_resource_from_addr(
                inbox_ptr, num_records_bytes=fx.Int32(inbox_bytes)
            )
        accum_rsrc = buffer_ops.create_buffer_resource_from_addr(
            accum_ptr, num_records_bytes=fx.Int32(accumulator_bytes)
        )
        rx_rsrc = buffer_ops.create_buffer_resource_from_addr(
            rx_ptr, num_records_bytes=fx.Int32(rx_bytes)
        )
        out_rsrc = buffer_ops.create_buffer_resource_from_addr(
            arg_output_bf16, num_records_bytes=fx.Int32(MAX_TOKENS * HIDDEN * 2)
        )

        if const_expr(bool(return_rows_meta) or RM_COMPACT):
            owned_rows = local_tokens
            local_tokens = fx.Int32(MAX_TOKENS)
        total_chunks = _ceil_div_rt(local_tokens, fx.Int32(CHUNK))
        if const_expr(sdma):
            inv_rsrc = buffer_ops.create_buffer_resource_from_addr(
                arrival_ptr + fx.Int64(SD_INV_B),
                num_records_bytes=fx.Int32(NODES * MAX_TOKENS * TOPK * 4),
            )

        @flyc.jit
        def _node_recv_overflow():
            # Stage1 reservations are final once all local GEMM2 arrival
            # releases have been acquired. Only the rail poster waves and
            # CTA0's final status writer need this immutable node-wide vote.
            overflow = fx.Int32(0)
            for _p in range_constexpr(int(gpus_per_node)):
                if const_expr(bool(buffer_regions)):
                    overflow_ptr = region_lsa_address(
                        arena_ptr,
                        region_indices[1, "recv_overflow"],
                        _par,
                        fx.Int32(lsa_peer_base + _p),
                    )
                else:
                    overflow_ptr = fx.Int64(
                        cco.Window(arena_win).lsa_ptr(
                            fx.Int32(_p),
                            fx.Int64(recv_overflow_off)
                            + _par * fx.Int64(recv_overflow_plane),
                        )
                    )
                flag = fx.Int32(comm.load_i32_global_system_relaxed(overflow_ptr))
                flag = fx.Int32(rocdl.readfirstlane(T.i32, flag.ir_value()))
                overflow = overflow | (flag != fx.Int32(0)).select(
                    fx.Int32(1), fx.Int32(0)
                )
            return overflow

        # Phase 1: reduce and post WQEs.
        # Reduce the remote plane first and ring its rail as soon as it is posted,
        # overlapping transfer with local-plane reduction. G CTAs share each chunk
        # and report completion once per CTA, preserving memory-operation overlap.
        # Per-unit waits would serialize this bandwidth path.
        _PLANES = REMOTE_NODES + (local_plane,)
        _rail_req = fx.Int64(0)
        # Every node peer's kernel1 publishes once, at its end (word = its
        # local rank).  Poll relaxed, acquire once.  part 1 (fused stage2,
        # remote-first kernel1) needs only the remote-source half, which is
        # published at words 8 + local rank.
        # part 0: the whole kernel2; part 1: remote plane + ring; part 2: rest.
        _flag0 = int(gpus_per_node) if part == 1 else 0
        if const_expr(part != 2):  # noqa: SIM102
            # Deferred credits (token-ready: k2_tr_init). CTA0 posts them on
            # ctx 0 without a doorbell; its Phase 1 ring of each remote plane on
            # ctx 0 (or chunk 0's worker ring, after the stamp) releases them.
            if bx == fx.Int32(0):
                _post_credits(dev_comm, arena_win, arena_ptr, _par, generation, wave)
                gpu.barrier()
                # Credits posted (see WRING): ctx-0 chunk workers may ring now.
                if tx == fx.Int32(0):
                    comm.store_i32_global_system_relaxed(
                        arg_scratch + fx.Int64(S_CRDS * 4), fx.Int32(generation)
                    )
        if const_expr(TRC and part != 1):  # noqa: SIM102
            if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
                _tr_owner_step(
                    dev_comm,
                    arena_win,
                    arena_ptr,
                    _par,
                    generation,
                    arrival_ptr,
                    local_tokens,
                    bx,
                    lane,
                    drain=True,
                )
        sent_early = fx.Int32(0)
        sent_suffix = fx.Int32(0)
        if const_expr(bool(return_rows_meta)):
            stamp = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    fx.Int64(
                        comm.load_i64_global_system_relaxed(
                            arena_ptr
                            + fx.Int64(return_rows_meta[0])
                            + _par * fx.Int64(return_rows_meta[1])
                        )
                    ).ir_value(),
                )
            )
            full_chunks = (stamp >> fx.Int64(10)) != generation
        if const_expr(RM_COMPACT):
            _rm_rdy_ptr = (
                arena_ptr
                + fx.Int64(internode_only_meta[0])
                + _par * fx.Int64(internode_only_meta[1])
            )
            _rm_ctr_ptr = arena_ptr + fx.Int64(internode_only_meta[2])
            if const_expr(bool(buffer_regions)):
                _rm_rdy_ptr = region_local_address(
                    arena_ptr, region_indices[1, "remote_chunk_ready"], _par
                )
                _rm_ctr_ptr = region_local_address(
                    arena_ptr, region_indices[1, "dispatch_staging"], fx.Int64(1)
                )
            _rm_pref = _rm_ctr_ptr + fx.Int64(16)
            _rm_stamp = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    fx.Int64(
                        comm.load_i64_global_system_relaxed(_rm_rdy_ptr)
                    ).ir_value(),
                )
            )
            peer_rows = fx.Int32(_rm_stamp & fx.Int64((1 << 15) - 1))
            own_nx = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    fx.Int32(
                        comm.load_i32_global_system_relaxed(_rm_ctr_ptr)
                    ).ir_value(),
                )
            )

        def _try_empty_packet(chunk_id, first_row):
            # QP 7 can send the whole empty chunk. QP 6 can send its suffix
            # independently of the first eight rows, which the owner posts later.
            row = lane & fx.Int32(CHUNK - 1)
            token = fx.Int32(chunk_id * CHUNK) + row
            remote_mask = (
                mask_ptr
                + fx.Int64(REMOTE_NODES[0] * MAX_TOKENS * 4)
                + fx.Int64(token) * fx.Int64(4)
            )
            mask_word = fx.Int32(comm.load_i32_global_system_relaxed(remote_mask))
            if const_expr(first_row):
                active = (row >= fx.Int32(first_row)) & (mask_word != fx.Int32(0))
            else:
                active = mask_word != fx.Int32(0)
            nonempty = fx.Int64(rocdl.ballot(T.i64, active.ir_value()))
            credit = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    fx.Int64(
                        comm.load_i64_global_system_relaxed(credit_ptr)
                    ).ir_value(),
                )
            )
            sent = fx.Int32(0)
            if (nonempty == fx.Int64(0)) & (credit >= generation - fx.Int64(2)):
                comm.fence_system_acquire()
                _rail.put(
                    dev_comm,
                    bx,
                    fx.Int32(REMOTE_NODES[0]),
                    rx_win,
                    _rx_off + fx.Int64((chunk_id * CHUNK + first_row) * RECORD_BYTES),
                    arena_win,
                    fx.Int64(empty_packet_off + first_row * RECORD_BYTES),
                    fx.Int64((CHUNK - first_row) * RECORD_BYTES),
                    aggregate=True,
                )
                _rail.flush_async(dev_comm, bx, fx.Int32(REMOTE_NODES[0]))
                sent = fx.Int32(1)
            return sent

        if const_expr(EARLY7 and part == 0) and (
            const_expr(not return_rows_meta) or full_chunks
        ):
            if (
                (bx == fx.Int32(7))
                & (wave == fx.Int32(0))
                & (local_tokens == fx.Int32(MAX_TOKENS))
            ):
                sent_early = _try_empty_packet(7, 0)
            if (
                (bx == fx.Int32(6))
                & (wave == fx.Int32(0))
                & (local_tokens == fx.Int32(MAX_TOKENS))
            ):
                sent_suffix = _try_empty_packet(6, 8)
        sh_departed = fx.Int32(0)
        if const_expr(sh_gate is not None):  # noqa: SIM102
            # Fused shared experts, arrival-gate site: the post-site CTAs run
            # shared GEMM2 units while the node peers' arrival words are still
            # short (relaxed peeks; the blocking wait below is unchanged).
            # What is left goes to the post site before Phase 3, which then no
            # longer waits for shared GEMM2 after the peers' partials landed.
            if bx >= fx.Int32(NUM_QP):
                sh_departed = sh_gate(generation, arrival_ptr + fx.Int64(_flag0 * 8))
        ktrace.range_push("wait:s2 arrival", fx.Int32(part))
        if tx == fx.Int32(0):
            for _p in range_constexpr(int(gpus_per_node)):
                comm.spin_until_ge_i64_system_relaxed(
                    arrival_ptr + fx.Int64((_flag0 + _p) * 8), generation
                )
            if const_expr(sdma):
                # The flags cover inv, our own rows and any row a peer stored
                # directly; the copy-engine signal covers the rows it moved.
                # Forwards finished so far.  CTA 0 advances it only after
                # FINAL_DONE, which every kernel2 CTA feeds after both of its
                # waits, so both parts of every CTA read this forward's value.
                _epoch = fx.Int32(
                    comm.load_i32_global_system_relaxed(
                        arg_scratch + fx.Int64(S_SDMA_EPOCH * 4)
                    )
                )
                _sd = cco.DevComm(
                    region_local_dev_comm(arena_ptr, len(buffer_regions))
                    if buffer_regions
                    else dev_comm
                ).sdma()
                _want = fx.Int64(_epoch) * fx.Int64(2) + fx.Int64(part)
                for _p in range_constexpr(int(gpus_per_node)):
                    if const_expr(_p != LOCAL_RANK):
                        comm.spin_until_ge_i64_system_relaxed(
                            fx.Int64(_sd.signal_slot(fx.Int32(_p), fx.Int32(0))), _want
                        )
        gpu.barrier()
        _invalidate_l1()
        ktrace.range_pop()
        if const_expr(bool(return_rows_meta)):
            peer_rows = full_chunks.select(
                local_tokens,
                (fx.Int32(stamp & fx.Int64(1023)) + fx.Int32(7)) & fx.Int32(-8),
            )
            own_rows = full_chunks.select(
                local_tokens, (owned_rows + fx.Int32(7)) & fx.Int32(-8)
            )
            rx_rsrc = buffer_ops.create_buffer_resource_from_addr(
                rx_ptr, num_records_bytes=own_rows * fx.Int32(RECORD_BYTES)
            )
            local_read = buffer_ops.create_buffer_resource_from_addr(
                accum_ptr,
                num_records_bytes=(
                    fx.Int32(LOCAL_ACC_OFF) + own_rows * fx.Int32(HIDDEN * 2)
                    if LOCAL_BF16
                    else (fx.Int32(local_plane * MAX_TOKENS) + own_rows)
                    * fx.Int32(RECORD_BYTES)
                ),
            )
        elif const_expr(RM_COMPACT):
            own_rows = owned_rows
            rx_rsrc = buffer_ops.create_buffer_resource_from_addr(
                rx_ptr, num_records_bytes=own_nx * fx.Int32(RECORD_BYTES)
            )
            local_read = buffer_ops.create_buffer_resource_from_addr(
                accum_ptr,
                num_records_bytes=(
                    fx.Int32(LOCAL_ACC_OFF) + own_rows * fx.Int32(HIDDEN * 2)
                    if LOCAL_BF16
                    else (fx.Int32(local_plane * MAX_TOKENS) + own_rows)
                    * fx.Int32(RECORD_BYTES)
                ),
            )
        else:
            local_read = accum_rsrc
        if const_expr(check_return_payload):
            rx_rows = local_tokens
            if const_expr(RM_COMPACT):
                rx_rows = own_nx
            elif const_expr(bool(return_rows_meta)):
                rx_rows = own_rows
            rx_extent = rx_rows * fx.Int32(RECORD_BYTES)
            if const_expr(RAIL_FP8):
                scale_words = ptr_buf_tensor(
                    rx_ptr, fx.Int32, num_records_bytes=rx_extent
                )
            payload_vecs = ptr_buf_tensor(
                rx_ptr, fx.Int32, unit_elems=PAYLOAD_WORDS, num_records_bytes=rx_extent
            )

        def _checked_pair(lo, hi, pos, ok, pending):
            # Invalid CMB_U units alias a live unit. They must neither poll
            # nor rearm it. A compact local-only token maps out of bounds.
            if ok & ((lo == pending) | (hi == pending)):
                addr = rx_ptr + fx.Int64(pos)
                polls = fx.Int32(0)
                while ((lo == pending) | (hi == pending)) & (polls < fx.Int32(65536)):
                    lo = fx.Int32(comm.load_i32_global_system_relaxed(addr))
                    hi = fx.Int32(
                        comm.load_i32_global_system_relaxed(addr + fx.Int64(4))
                    )
                    polls = polls + fx.Int32(1)
                if (lo == pending) | (hi == pending):
                    _device_trap()
            return lo, hi

        def _checked_payload(packed, pos, ok):
            # Poll every dword before rearming the lane with a single store.
            # Each lane owns eight FP8 or BF16 values (two or four dwords).
            pending = fx.Int32(PENDING_WORD)
            words = fx.Vector(packed)
            checked = []
            for i in range_constexpr(0, PAYLOAD_WORDS, 2):
                lo, hi = _checked_pair(
                    fx.Int32(words[i]),
                    fx.Int32(words[i + 1]),
                    pos + fx.Int32(i * 4),
                    ok,
                    pending,
                )
                checked.append(lo)
                checked.append(hi)
            if ok:
                buf_copy_store(
                    payload_vecs,
                    pos // fx.Int32(PAYLOAD_WORDS * 4),
                    fx.Vector.from_elements([pending] * PAYLOAD_WORDS, fx.Int32),
                    fx.Int32,
                    unit_elems=PAYLOAD_WORDS,
                    cache_modifier=comm.RD_SYS,
                )
            return fx.Vector.from_elements(checked, fx.Int32).ir_value()

        def _checked_scale(value, pos, ok):
            # All four lanes of the quad load the same byte. Retry only
            # pending bytes, with system-scoped, naturally aligned polls.
            scale = fx.Uint8(value).to(fx.Uint32).bitcast(fx.Int32)
            pending = fx.Int32(RETURN_SCALE_PENDING)
            word = pos // fx.Int32(4)
            if ok & (scale == pending):
                addr = rx_ptr + fx.Int64(word) * fx.Int64(4)
                shift = (pos & fx.Int32(3)) * fx.Int32(8)
                polls = fx.Int32(0)
                while (scale == pending) & (polls < fx.Int32(65536)):
                    data = fx.Int32(comm.load_i32_global_system_relaxed(addr))
                    scale = data.shrui(shift) & fx.Int32(255)
                    polls = polls + fx.Int32(1)
                if scale == pending:
                    _device_trap()
            # One wave owns 512 columns = 16 scale bytes. All its lanes have
            # finished the loads before four leaders rearm their dwords.
            # The bounded descriptor ignores non-remote and padded rows.
            if ok & ((lane & fx.Int32(15)) == fx.Int32(0)):
                buf_copy_store(
                    scale_words,
                    word,
                    fx.Int32(_RETURN_SCALE_WORD),
                    fx.Int32,
                    cache_modifier=comm.RD_SYS,
                )
            return scale

        return_generation = generation
        if const_expr(RECV_STATUS):
            return_generation = generation * fx.Int64(2)
        # Work CTAs for the Phase 1 / Phase 3 reductions. The NUM_QP QP-owner
        # CTAs only wait for WQEs, ring and reap (token-ready: post and ring
        # the batches, then reap): as workers they posted a group-ready value
        # and flushed after every remote plane on their own critical path and
        # finished Phase 3 after the rest.
        _qd = (grid - fx.Int32(NUM_QP)) >= total_chunks
        wgrid = _qd.select(grid - fx.Int32(NUM_QP), grid)
        wbx = _qd.select(bx - fx.Int32(NUM_QP), bx)
        is_worker = wbx >= fx.Int32(0)
        ck_local = is_worker.select(wbx % total_chunks, total_chunks)
        sub = wbx // total_chunks
        n_cta = (wgrid - ck_local + total_chunks - fx.Int32(1)) // total_chunks
        # The rewriter needs range_constexpr to reach nested runtime loops.
        _PIS = {0: tuple(range(NODES)), 1: tuple(range(NODES - 1)), 2: (NODES - 1,)}[
            part
        ]
        # Each work CTA reduces one (plane, chunk) pair instead of every
        # plane of its chunk in turn, so the planes go out together and each
        # CTA pays one reduce/fence/count round instead of len(_PIS) of them.
        # my_pi -1: every plane (serial; also the fallback below len(_PIS)
        # work CTAs per chunk).
        my_pi = fx.Int32(-1)
        _wring = total_chunks <= fx.Int32(NUM_QP)
        if const_expr(len(_PIS) > 1):
            _pairs = total_chunks * fx.Int32(len(_PIS))
            _pp = wgrid >= _pairs
            _pair = wbx % _pairs
            my_pi = _pp.select(_pair // total_chunks, fx.Int32(-1))
            ck_local = is_worker.select(
                _pp.select(_pair % total_chunks, ck_local), total_chunks
            )
            sub = _pp.select(wbx // _pairs, sub)
            n_cta = _pp.select((wgrid - _pair + _pairs - fx.Int32(1)) // _pairs, n_cta)
        ktrace.range_push("S2 phase1", fx.Int32(part))
        if const_expr(RM_COMPACT):
            peer_chunks = _ceil_div_rt(peer_rows, fx.Int32(CHUNK))
        for _pii in range_constexpr(len(_PIS)):
            _pi = _PIS[_pii]
            plane = _PLANES[_pi]
            peer_index = plane - int(plane > node)
            destination_peer_index = node - int(node > plane)
            _p_rows = (
                peer_rows
                if const_expr(RM_COMPACT and plane != local_plane)
                else local_tokens
            )
            _p_chunks = (
                peer_chunks
                if const_expr(RM_COMPACT and plane != local_plane)
                else total_chunks
            )
            _p_wring = _wring
            if const_expr(RM_COMPACT and plane != local_plane):
                _p_wring = _p_chunks <= fx.Int32(NUM_QP)
            if const_expr(INBOX_PER_PLANE):
                # At mtpr>4096, the full inbox exceeds i32 num_records and masked out-of-range
                # reads stop returning zero. Use one descriptor per plane with plane-local token indices.
                inbox_rsrc_p = buffer_ops.create_buffer_resource_from_addr(
                    inbox_ptr + fx.Int64(plane * INBOX_PLANE_BYTES),
                    num_records_bytes=fx.Int32(INBOX_PLANE_BYTES),
                )

            def _ready_off(ck):
                return (
                    _group_ready_off
                    + fx.Int64(destination_peer_index * GROUP_PEER_BYTES)
                    + fx.Int64(ck) * fx.Int64(8)
                )

            def _return_status():
                if const_expr(RECV_STATUS):
                    return return_generation + fx.Int64(_node_recv_overflow())
                return return_generation

            def _post_ready(qp, ck, status):
                # Atomic data PUTs carry their own signal. Only an empty
                # compact return needs a standalone ADD with the same history.
                off = _ready_off(ck)
                if const_expr(ATOMIC):
                    _rail.add_flag(
                        dev_comm,
                        qp,
                        fx.Int32(plane),
                        group_ready_win,
                        off,
                        _ready_add(peer_index, ck, status),
                    )
                else:
                    _rail.put_value(
                        dev_comm, qp, fx.Int32(plane), group_ready_win, off, status
                    )

            def _post_partial(qp, ck, first, rows):
                signal = None
                if const_expr(ATOMIC):
                    signal = (
                        group_ready_win,
                        _ready_off(ck),
                        _ready_add(peer_index, ck, _return_status()),
                    )
                offset = fx.Int64(first) * fx.Int64(RECORD_BYTES)
                _rail.put(
                    dev_comm,
                    qp,
                    fx.Int32(plane),
                    rx_win,
                    _rx_off + fx.Int64(destination_peer_index * RX_PEER_BYTES) + offset,
                    accumulator_win,
                    _accumulator_off
                    + fx.Int64(plane * MAX_TOKENS) * fx.Int64(RECORD_BYTES)
                    + offset,
                    fx.Int64(rows) * fx.Int64(RECORD_BYTES),
                    signal=signal,
                )

            if const_expr(PREPOST and plane != local_plane):  # noqa: SIM102
                # The QP owner posts chunk bx's PUT + ready value (see PREPOST). With
                # WRING chunk ck rides QP ck, so owner bx has at most chunk bx.
                if (
                    _p_wring
                    & (bx < fx.Int32(NUM_QP))
                    & (bx < _p_chunks)
                    & (wave == fx.Int32(0))
                ):
                    _pfirst = bx * fx.Int32(CHUNK)
                    _ptok = _min_rt(fx.Int32(CHUNK), _p_rows - _pfirst)
                    if const_expr(bool(return_rows_meta)):
                        _ptok = _min_rt(fx.Int32(CHUNK), peer_rows - _pfirst)
                    if const_expr(ATOMIC):
                        _post_partial(bx, bx, _pfirst, _ptok)
                    else:
                        pre_status = _return_status()
                        if (
                            const_expr(not EARLY7 or part != 0)
                            or sent_early == fx.Int32(0)
                        ) and (const_expr(not return_rows_meta) or _ptok > fx.Int32(0)):
                            if const_expr(EARLY7 and part == 0):
                                _ptok = (sent_suffix != fx.Int32(0)).select(
                                    fx.Int32(8), _ptok
                                )
                            _post_partial(bx, bx, _pfirst, _ptok)
                        _post_ready(bx, bx, pre_status)
                    # Publish the posted QP state to the ringing CTA (another XCD).
                    comm.fence_system_release()
                    if lane == fx.Int32(0):
                        comm.atomic_add_agent(
                            arg_scratch
                            + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                            + fx.Int64(bx) * fx.Int64(4),
                            fx.Int32(1),
                        )
            # Keep a typed runtime range so branch rewriting preserves the loop.
            ck_start = ck_local
            _p_sub = sub
            _p_ncta = n_cta
            if const_expr(len(_PIS) > 1):
                ck_start = ((my_pi < fx.Int32(0)) | (my_pi == fx.Int32(_pii))).select(
                    ck_local, total_chunks
                )
            if const_expr(RM_COMPACT):
                if const_expr(len(_PIS) > 1):
                    _rm_pairs = peer_chunks + total_chunks
                    _rm_sp = _max_rt(_rm_pairs, fx.Int32(1))
                    _rm_hp = (_rm_pairs > fx.Int32(0)) & (wgrid >= _rm_pairs)
                    _rm_pr = wbx % _rm_sp
                    if const_expr(plane != local_plane):
                        _rm_act = is_worker & _rm_hp & (_rm_pr < peer_chunks)
                        _rm_ck = _rm_pr
                    else:
                        _rm_act = is_worker & _rm_hp & (_rm_pr >= peer_chunks)
                        _rm_ck = _rm_pr - peer_chunks
                    _fb_sc = _max_rt(_p_chunks, fx.Int32(1))
                    _fb_ck = wbx % _fb_sc
                    ck_start = _rm_hp.select(
                        _rm_act.select(_rm_ck, _p_chunks),
                        (is_worker & (_p_chunks > fx.Int32(0))).select(
                            _fb_ck, _p_chunks
                        ),
                    )
                    _p_sub = _rm_hp.select(wbx // _rm_sp, wbx // _fb_sc)
                    _p_ncta = _rm_hp.select(
                        (wgrid - _rm_pr + _rm_pairs - fx.Int32(1)) // _rm_sp,
                        (wgrid - _fb_ck + _p_chunks - fx.Int32(1)) // _fb_sc,
                    )
                else:
                    _fb_sc = _max_rt(_p_chunks, fx.Int32(1))
                    _fb_ck = wbx % _fb_sc
                    ck_start = (is_worker & (_p_chunks > fx.Int32(0))).select(
                        _fb_ck, _p_chunks
                    )
                    _p_sub = wbx // _fb_sc
                    _p_ncta = (wgrid - _fb_ck + _p_chunks - fx.Int32(1)) // _fb_sc

            def _p1_post(ck, cnt_idx):
                # The chunk's rail post (wave 0 of the CTA that saw its count complete; with
                # P1DYN the chunk's QP owner). ck_first / ck_tok as in _p1_chunk.
                ck_first = ck * fx.Int32(CHUNK)
                ck_tok = _min_rt(fx.Int32(CHUNK), _p_rows - ck_first)
                # Publish the whole chunk to the NIC with one system fence.
                ktrace.range_push("S2 combine post", fx.Int32(plane * 64) + ck)
                comm.fence_system_release()
                if lane == fx.Int32(0):
                    comm.store_i32_global_system_relaxed(
                        arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4), fx.Int32(0)
                    )
                    # Phase 3 reads only the chunk's first token.
                    # Use a relaxed store: the preceding fence already wrote back data;
                    # a release store would issue buffer_wbl2 again.
                    comm.store_i64_global_system_relaxed(
                        ready_ptr
                        + fx.Int64(fx.Int32(plane * MAX_TOKENS) + ck_first)
                        * fx.Int64(8),
                        generation,
                    )
                if const_expr(plane != local_plane):
                    # The peer must have consumed generation g-2 from this
                    # parity slot before this put overwrites it.
                    ktrace.range_push(
                        "wait:s2 return credit", fx.Int32(plane * 64) + ck
                    )
                    if lane == fx.Int32(0):
                        comm.spin_until_ge_i64_system_relaxed(
                            credit_ptr + fx.Int64(peer_index * 8),
                            generation - fx.Int64(2),
                        )
                    ktrace.range_pop()
                    _qp = ck % fx.Int32(NUM_QP)
                    _pre = fx.Int32(1) == fx.Int32(0)
                    if const_expr(PREPOST):
                        _pre = _p_wring
                    _prei = _pre.select(fx.Int32(1), fx.Int32(0))
                    if _prei != fx.Int32(0):
                        # PREPOST: the owner posted this chunk's PUT and ready value
                        # (after CRDEF's credits on QP 0); wait for that, then ring.
                        if lane == fx.Int32(0):
                            _pw = (
                                arg_scratch
                                + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                                + fx.Int64(_qp) * fx.Int64(4)
                            )
                            _pv = fx.Int32(comm.load_i32_global_system_relaxed(_pw))
                            while _pv < fx.Int32(1):
                                _pv = fx.Int32(comm.load_i32_global_system_relaxed(_pw))
                        comm.fence_system_acquire()  # the owner's QP state, as the owner's reap does
                        _rail.flush_async(dev_comm, _qp, fx.Int32(plane))
                    if _prei == fx.Int32(0):
                        _post_partial(_qp, ck, ck_first, ck_tok)
                    ktrace.mark("S2 put", fx.Int32(plane * 64) + ck)
                    # This chunk's ready value right behind its data on
                    # the same QP, and the doorbell now rather than when
                    # the QP owner gets to it. Only with one chunk per QP
                    # and plane: no other post on the QP is in flight
                    # (CALLER_ORDERED contract), except CRDEF's credits
                    # on ctx 0, which CTA0 stamps as posted.
                    if _p_wring & (_prei == fx.Int32(0)):
                        if const_expr(not ATOMIC):
                            _post_ready(_qp, ck, _return_status())
                        if (_qp == fx.Int32(0)) & (lane == fx.Int32(0)):
                            ktrace.range_push(
                                "wait:s2 crdef stamp", fx.Int32(plane * 64) + ck
                            )
                            _cs = fx.Int32(
                                comm.load_i32_global_system_relaxed(
                                    arg_scratch + fx.Int64(S_CRDS * 4)
                                )
                            )
                            while _cs != fx.Int32(generation):
                                _cs = fx.Int32(
                                    comm.load_i32_global_system_relaxed(
                                        arg_scratch + fx.Int64(S_CRDS * 4)
                                    )
                                )
                            ktrace.range_pop()
                        _rail.flush_async(dev_comm, _qp, fx.Int32(plane))
                        ktrace.mark("S2 ring", fx.Int32(plane * 64) + ck)
                    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    ktrace.mark("S2 post", fx.Int32(plane * 64) + ck)
                    if lane == fx.Int32(0):
                        comm.atomic_add_agent(
                            arg_scratch
                            + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                            + fx.Int64(_qp) * fx.Int64(4),
                            fx.Int32(1),
                        )
                ktrace.range_pop()

            def _p1_chunk(ck, n_cta, dyn_s=None):
                # One chunk share: static (this CTA's 1/n_cta interleaved share; n_cta
                # completion counts) or, with P1DYN, slice dyn_s of chunk ck (n_cta =
                # the chunk's slice count). Returns the next claimed slice (P1DYN).
                ck_first = ck * fx.Int32(CHUNK)
                ck_tok = _min_rt(fx.Int32(CHUNK), _p_rows - ck_first)
                if const_expr(bool(return_rows_meta) or RM_COMPACT):
                    extent = own_rows if const_expr(plane == local_plane) else peer_rows
                    ck_tok = _min_rt(fx.Int32(CHUNK), extent - ck_first)
                ktrace.range_push("S2 p1 reduce", fx.Int32(plane * 64) + ck)
                if const_expr(dyn_s is None):
                    unit0 = _p_sub * fx.Int32(WAVES) + wave
                    ustep = n_cta * fx.Int32(WAVES)
                else:
                    # Slice dyn_s = one contiguous P1_SLU-unit range; wave w takes
                    # units w, w + WAVES, ... (RED_U per step, P1DYN steps).
                    unit0 = dyn_s * fx.Int32(P1_SLU) + wave
                    ustep = fx.Int32(WAVES)
                ulo = fx.Int32(0)
                uhi = ck_tok * fx.Int32(HPARTS)
                if const_expr(dyn_s is not None):
                    uhi = _min_rt(uhi, (dyn_s + fx.Int32(1)) * fx.Int32(P1_SLU))
                # RED_U units per wave per step, interleaved: their slot masks,
                # then their inv words, then their rows go out together, so the
                # three dependent loads of a unit are paid once per RED_U units.
                for u in range(ulo + unit0, uhi, ustep * fx.Int32(RED_U)):
                    _ok_u, _tok, _tix, _col, _sm, _tot = [], [], [], [], [], []
                    for _j in range_constexpr(RED_U):
                        uj = u + fx.Int32(_j) * ustep
                        okj = uj < uhi
                        ujc = okj.select(uj, u)  # a valid unit; its work is masked off
                        token = ck_first + ujc // fx.Int32(HPARTS)
                        hpart = ujc - (ujc // fx.Int32(HPARTS)) * fx.Int32(HPARTS)
                        _ok_u.append(okj)
                        _tok.append(token)
                        _tix.append(fx.Int32(plane * MAX_TOKENS) + token)
                        _col.append((hpart * fx.Int32(64) + lane) * fx.Int32(VEC))
                    # One lane-parallel load for the RED_U slot masks (lane j reads
                    # unit j's), then readlane: as RED_U uniform loads LLVM
                    # readfirstlane'd each at once, 4 serial vmcnt(0) round trips
                    # (t1024 ISA).
                    _ltix = _tix[0]
                    for _j in range_constexpr(1, RED_U):
                        _ltix = (lane == fx.Int32(_j)).select(_tix[_j], _ltix)
                    _mv = fx.Int32(
                        buffer_ops.buffer_load(
                            mask_rsrc, _ltix, vec_width=1, dtype=T.i32
                        )
                    )
                    for _j in range_constexpr(RED_U):
                        _sm.append(
                            _ok_u[_j].select(
                                fx.Int32(rocdl.readlane(T.i32, _mv.ir_value(), _j)),
                                fx.Int32(0),
                            )
                        )
                        _tot.append(fx.Vector.filled(VEC, 0.0, Float32))
                    # Follow MegaMoEv2's pipeline (intranode_kernel.py:1010-1085): issue loads into
                    # a list before accumulation, using masks rather than branches for validity.
                    # buffer_load(mask=) maps invalid offsets to 0x7FFFFFFF, returning zero through
                    # hardware bounds checks. Issue RED_BATCH slots per unit and accumulate before
                    # the next batch. Loading all TOPK at once held 64 VGPRs of values, taking
                    # kernel2 to 117 VGPRs and reducing fused Stage2 occupancy below kernel1's
                    # five CTAs per CU.
                    for _rb in range_constexpr(RED_BATCHES):
                        if const_expr(sdma):
                            # inv first for the whole batch, then the rows.
                            _oks, _recs = [], []
                            for _j in range_constexpr(RED_U):
                                _oj, _rj_l = [], []
                                for _rj in range_constexpr(RED_BATCH):
                                    slot = _rb * RED_BATCH + _rj
                                    if const_expr(slot < TOPK):
                                        ok = (
                                            (_sm[_j] >> fx.Int32(slot)) & fx.Int32(1)
                                        ) != fx.Int32(0)
                                        _oj.append(ok)
                                        _rj_l.append(
                                            fx.Int32(
                                                buffer_ops.buffer_load(
                                                    inv_rsrc,
                                                    _tix[_j] * fx.Int32(TOPK)
                                                    + fx.Int32(slot),
                                                    vec_width=1,
                                                    dtype=T.i32,
                                                    mask=ok,
                                                )
                                            )
                                        )
                                _oks.append(_oj)
                                _recs.append(_rj_l)
                            # Rows are FP8 + E8M0 (SD_RB8 bytes); a masked load
                            # reads 0, which decodes to 0.
                            _pk, _sc = [], []
                            for _j in range_constexpr(RED_U):
                                _pj, _cj = [], []
                                for _k in range_constexpr(len(_oks[_j])):
                                    _rec = _recs[_j][_k]
                                    if const_expr(TRC):
                                        _rec = _rec & fx.Int32(0x0FFFFFFF)
                                    if const_expr(INBOX_PER_PLANE):
                                        # One-row descriptor: the packed row index can
                                        # pass the i32 byte range.  The row is
                                        # wave-uniform (one token-slot per wave).
                                        _ru = fx.Int32(
                                            rocdl.readfirstlane(T.i32, _rec.ir_value())
                                        )
                                        _row_rsrc = (
                                            buffer_ops.create_buffer_resource_from_addr(
                                                inbox_ptr
                                                + fx.Int64(_ru) * fx.Int64(SD_RB8),
                                                num_records_bytes=fx.Int32(SD_RB8),
                                            )
                                        )
                                        _b0 = fx.Int32(0)
                                    else:
                                        _row_rsrc = inbox_rsrc
                                        _b0 = _rec * fx.Int32(SD_RB8)
                                    _pj.append(
                                        buffer_ops.buffer_load(
                                            _row_rsrc,
                                            (_b0 + _col[_j]) // fx.Int32(4),
                                            vec_width=2,
                                            dtype=T.i32,
                                            mask=_oks[_j][_k],
                                        )
                                    )
                                    _cj.append(
                                        buffer_ops.buffer_load(
                                            _row_rsrc,
                                            _b0
                                            + fx.Int32(HIDDEN)
                                            + _col[_j] // fx.Int32(32),
                                            vec_width=1,
                                            dtype=T.i8,
                                            mask=_oks[_j][_k],
                                        )
                                    )
                                _pk.append(_pj)
                                _sc.append(_cj)
                            for _j in range_constexpr(RED_U):
                                for _k in range_constexpr(len(_pk[_j])):
                                    _tot[_j] = _tot[_j] + _fp8_decode8(
                                        _pk[_j][_k], _sc[_j][_k]
                                    )
                        else:
                            vals = []
                            for _j in range_constexpr(RED_U):
                                _vj = []
                                for _rj in range_constexpr(RED_BATCH):
                                    slot = _rb * RED_BATCH + _rj
                                    if const_expr(slot < TOPK):
                                        ok = (
                                            (_sm[_j] >> fx.Int32(slot)) & fx.Int32(1)
                                        ) != fx.Int32(0)
                                        if const_expr(INBOX_PER_PLANE):
                                            rec = _tok[_j] * fx.Int32(TOPK) + fx.Int32(
                                                slot
                                            )
                                            src = rec * fx.Int32(HIDDEN) + _col[_j]
                                            _vj.append(
                                                buffer_ops.buffer_load(
                                                    inbox_rsrc_p,
                                                    src // fx.Int32(2),
                                                    vec_width=4,
                                                    dtype=T.i32,
                                                    mask=ok,
                                                )
                                            )
                                        else:
                                            rec = _tix[_j] * fx.Int32(TOPK) + fx.Int32(
                                                slot
                                            )
                                            src = rec * fx.Int32(HIDDEN) + _col[_j]
                                            _vj.append(
                                                buffer_ops.buffer_load(
                                                    inbox_rsrc,
                                                    src // fx.Int32(2),
                                                    vec_width=4,
                                                    dtype=T.i32,
                                                    mask=ok,
                                                )
                                            )
                                vals.append(_vj)
                            for _j in range_constexpr(RED_U):
                                for _v in vals[_j]:
                                    _tot[_j] = _tot[_j] + fx.Vector(_v).bitcast(
                                        BFloat16
                                    ).to(Float32)
                        if const_expr(_rb + 1 < RED_BATCHES):
                            rocdl.sched_barrier(0)
                    # Keep the default accumulator store policy. An sc0|sc1 write-through
                    # variant (avoiding the per-chunk fence_system_release L2 writeback) gave
                    # no meaningful gain and was removed.
                    for _j in range_constexpr(RED_U):
                        totals = _tot[_j]
                        token_index = _tix[_j]
                        col = _col[_j]
                        # Both planes use comm_quant's format, unless LOCAL_BF16
                        # keeps the local partial (it never crosses the rail) in BF16.
                        _bf16_row = not RAIL_FP8 or (
                            LOCAL_BF16 and plane == local_plane
                        )
                        if const_expr(RAIL_FP8 and not _bf16_row):
                            _vals = [
                                fx.Float32(totals[i]) for i in range_constexpr(VEC)
                            ]
                            _w, _e8m0 = _fp8_encode8_quad(_vals)
                            _is_ldr = (lane & fx.Int32(3)) == fx.Int32(0)
                            _abyte = token_index * fx.Int32(ACC_ROW_BYTES) + col
                            buffer_ops.buffer_store(
                                fx.Vector.from_elements(_w, fx.Int32),
                                accum_rsrc,
                                _abyte // fx.Int32(4),
                                mask=_ok_u[_j],
                            )
                            # Mask the scale-byte store rather than branching, avoiding divergence and an exec-mask round trip.
                            buffer_ops.buffer_store(
                                _e8m0.to(fx.Int8),
                                accum_rsrc,
                                token_index * fx.Int32(ACC_ROW_BYTES)
                                + fx.Int32(HIDDEN)
                                + col // fx.Int32(32),
                                mask=_is_ldr & _ok_u[_j],
                            )
                        if const_expr(_bf16_row):
                            out = (
                                fx.Vector.from_elements(
                                    [
                                        fx.Float32(totals[i])
                                        for i in range_constexpr(VEC)
                                    ],
                                    Float32,
                                )
                                .to(BFloat16)
                                .bitcast(fx.Int32)
                            )
                            if const_expr(
                                check_return_payload and plane != local_plane
                            ):
                                out = fx.Vector.from_elements(
                                    [
                                        _bf16_return_word(out[i])
                                        for i in range_constexpr(PAYLOAD_WORDS)
                                    ],
                                    fx.Int32,
                                )
                            _elem = token_index * fx.Int32(HIDDEN) + col
                            if const_expr(LOCAL_BF16):
                                _elem = (
                                    fx.Int32(LOCAL_ACC_OFF // 2)
                                    + _tok[_j] * fx.Int32(HIDDEN)
                                    + col
                                )
                            buffer_ops.buffer_store(
                                out, accum_rsrc, _elem // fx.Int32(2), mask=_ok_u[_j]
                            )
                # Token-segment mode gives this CTA a contiguous byte range for its PUT.
                # Drain this CTA's stores before its acq_rel arrival. The last arrival observes
                # every partial before posting the chunk's WQE.
                _p1_next = None
                if const_expr(dyn_s is not None):
                    # Claim the next slice now: the drain below covers its round trip.
                    _p1n = fx.Int32(0)
                    if tx == fx.Int32(0):
                        _p1n = comm.atomic_add_agent_deferred(_p1_ctr, fx.Int32(1))
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                gpu.barrier()
                ktrace.range_pop()
                if const_expr(dyn_s is not None):
                    # Every wave read the previous claim before the barrier above.
                    if tx == fx.Int32(0):
                        _p1_publish(_p1n)
                    gpu.barrier()
                    _p1_next = fx.Int32(
                        rocdl.readfirstlane(T.i32, fx.ptr_load(p1_lds).ir_value())
                    )
                    # Wave 0 counts / posts below while waves 1.. start the next slice;
                    # the next slice's barrier joins them before the LDS word is reused.
                cnt_idx = fx.Int32(S_CHUNK + plane * MAX_CHUNKS) + ck
                if const_expr(dyn_s is not None):
                    # P1DYN: count only; the chunk's QP owner (owner loop below)
                    # posts it, so no reducer holds a claimed slice through a post.
                    if tx == fx.Int32(0):
                        comm.atomic_add_agent_acq_rel(
                            arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4), fx.Int32(1)
                        )
                else:
                    if wave == fx.Int32(0):
                        prev = fx.Int32(0)
                        if lane == fx.Int32(0):
                            prev = fx.Int32(
                                comm.atomic_add_agent_acq_rel(
                                    arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4),
                                    fx.Int32(1),
                                )
                            )
                        # prev is valid only in lane0. Broadcast it so the entire wave enters the
                        # following branch together; PUT is a warp-level collective.
                        prev = fx.Int32(rocdl.readfirstlane(T.i32, prev.ir_value()))
                        if (prev + fx.Int32(1)) == n_cta:
                            _p1_post(ck, cnt_idx)
                return _p1_next

            if const_expr(P1D):
                # Dynamic part 1 (see P1DYN): slices g in [0, _p1_tot), chunk-major,
                # P1_SPC per full chunk (only the last chunk may be partial).
                _p1_ctr = arg_scratch + fx.Int64(S_P1C * 4)
                _p1_ltok = _p_rows - (_p_chunks - fx.Int32(1)) * fx.Int32(CHUNK)
                _p1_tot = (_p_chunks > fx.Int32(0)).select(
                    (_p_chunks - fx.Int32(1)) * fx.Int32(P1_SPC)
                    + _ceil_div_rt(_p1_ltok * fx.Int32(HPARTS), fx.Int32(P1_SLU)),
                    fx.Int32(0),
                )
                # Each of the wgrid workers claims until its first index >= _p1_tot.
                _p1_lastv = _p1_tot + wgrid - fx.Int32(1)

                def _p1_publish(nx):
                    # Thread 0 of a worker: the call's final claim resets the counter
                    # for the next call; then broadcast the claim.
                    if nx == _p1_lastv:
                        comm.store_i32_global_system_relaxed(_p1_ctr, fx.Int32(0))
                    fx.ptr_store(nx, p1_lds)

                if tx == fx.Int32(0):
                    _p1g0 = _p1_tot  # non-workers (QP owners) take no slice
                    if is_worker:
                        _p1g0 = fx.Int32(comm.atomic_add_agent(_p1_ctr, fx.Int32(1)))
                        if _p1g0 == _p1_lastv:
                            comm.store_i32_global_system_relaxed(_p1_ctr, fx.Int32(0))
                    fx.ptr_store(_p1g0, p1_lds)
                gpu.barrier()
                _p1g = fx.Int32(
                    rocdl.readfirstlane(T.i32, fx.ptr_load(p1_lds).ir_value())
                )
                while _p1g < _p1_tot:
                    _p1ck = _p1g // fx.Int32(P1_SPC)
                    _p1s = _p1g - _p1ck * fx.Int32(P1_SPC)
                    _p1ct = _min_rt(fx.Int32(CHUNK), _p_rows - _p1ck * fx.Int32(CHUNK))
                    _p1g = _p1_chunk(
                        _p1ck,
                        _ceil_div_rt(_p1ct * fx.Int32(HPARTS), fx.Int32(P1_SLU)),
                        dyn_s=_p1s,
                    )
                # QP owner bx posts its chunks (bx, bx + NUM_QP, ...) once every slice is
                # counted: relaxed poll, then a system acquire (the counter's acq_rel adds
                # form one release sequence, as the last reducer's acq_rel add read it),
                # then the unchanged post (system release fence before the NIC reads).
                # The owners take no slice when they are dedicated, else they finish theirs first.
                _p1own = (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0))
                if _p1own:
                    for ck in range(bx, _p_chunks, fx.Int32(NUM_QP)):
                        cnt_idx = fx.Int32(S_CHUNK + plane * MAX_CHUNKS) + ck
                        _oct = _min_rt(fx.Int32(CHUNK), _p_rows - ck * fx.Int32(CHUNK))
                        _own = _ceil_div_rt(_oct * fx.Int32(HPARTS), fx.Int32(P1_SLU))
                        ktrace.range_push("wait:s2 p1 owner", fx.Int32(plane * 64) + ck)
                        if lane == fx.Int32(0):
                            _cw = arg_scratch + fx.Int64(cnt_idx) * fx.Int64(4)
                            _cv = fx.Int32(comm.load_i32_global_system_relaxed(_cw))
                            while _cv < _own:
                                _cv = fx.Int32(comm.load_i32_global_system_relaxed(_cw))
                        comm.fence_system_acquire()
                        ktrace.range_pop()
                        _p1_post(ck, cnt_idx)
            else:
                _p_step = (
                    _max_rt(_p_chunks, fx.Int32(1))
                    if const_expr(RM_COMPACT)
                    else _p_chunks
                )
                for ck in range(ck_start, _p_chunks, _p_step):
                    _p1_chunk(ck, _p_ncta)
            if const_expr(plane != local_plane):  # noqa: SIM102
                # One CTA's wave0 per QP rings it once all its WQEs are posted.
                # QPs are independent; this needs no CTA barrier.
                if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
                    _want = _max_rt(
                        (_p_chunks - bx + fx.Int32(NUM_QP - 1)) // fx.Int32(NUM_QP),
                        fx.Int32(0),
                    )
                    if const_expr(PREPOST):
                        # Its own post (see PREPOST) counts one.
                        _want = _want + (_p_wring & (_want > fx.Int32(0))).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    _posted = fx.Int32(
                        comm.load_i32_global_system_relaxed(
                            arg_scratch
                            + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                            + fx.Int64(bx) * fx.Int64(4)
                        )
                    )
                    ktrace.range_push("wait:s2 wqe posted", fx.Int32(plane * 64) + bx)
                    while _posted < _want:
                        _posted = fx.Int32(
                            comm.load_i32_global_system_relaxed(
                                arg_scratch
                                + fx.Int64(S_WQE + peer_index * NUM_QP) * fx.Int64(4)
                                + fx.Int64(bx) * fx.Int64(4)
                            )
                        )
                    ktrace.range_pop()
                    ktrace.range_push("S2 combine ring", fx.Int32(plane * 64) + bx)
                    comm.fence_system_acquire()
                    if const_expr(not ATOMIC):
                        status = _return_status()
                    if const_expr(RM_COMPACT and RECV_STATUS):  # noqa: SIM102
                        # Word zero carries the overflow vote even without a data
                        # chunk. QP 0 already owns the deferred credits and will
                        # ring below. Reuse the same parity credit and ADD history.
                        if (bx == fx.Int32(0)) & (_p_chunks == fx.Int32(0)):
                            if lane == fx.Int32(0):
                                comm.spin_until_ge_i64_system_relaxed(
                                    credit_ptr, generation - fx.Int64(2)
                                )
                            if const_expr(ATOMIC):
                                _post_ready(bx, bx, _return_status())
                            else:
                                _post_ready(bx, bx, status)
                    # WRING workers posted their own ready values. Atomic PUTs
                    # always carry a signal, including when WRING is disabled.
                    if const_expr(not ATOMIC):
                        _ow0 = _p_wring.select(_p_chunks, bx)
                        for chunk in range(_ow0, _p_chunks, fx.Int32(NUM_QP)):
                            _post_ready(bx, chunk, status)
                    _rail_req = fx.Int64(
                        _rail.flush_async(dev_comm, bx, fx.Int32(plane))
                    )
                    ktrace.mark("S2 ring", fx.Int32(plane * 64) + bx)
                    if const_expr(part == 1 or NODES != 2):  # noqa: SIM102
                        if lane == fx.Int32(0):
                            comm.store_i64_global_relaxed(
                                arg_scratch
                                + fx.Int64(S_REQ * 4 + peer_index * NUM_QP * 8)
                                + fx.Int64(bx) * fx.Int64(8),
                                _rail_req,
                            )
                    ktrace.range_pop()
        ktrace.range_pop()
        if const_expr(part != 1):
            # Phase 2: reap rail completion. The remote plane already rang the doorbell;
            # reap here after local-plane reduction.
            if const_expr(TRC):
                # Token-ready: this QP's owner posted and rang every batch of its QP
                # (_tr_owner_step drain at part 2's start); reap its last request.
                # A QP without batches reaps a fresh request: QP 0 still carries
                # the previous generation's credit puts (not waited for).
                if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
                    _nbq = _max_rt(
                        (total_chunks - bx + fx.Int32(NUM_QP - 1)) // fx.Int32(NUM_QP),
                        fx.Int32(0),
                    )
                    _tb = arrival_ptr
                    ktrace.range_push("wait:s2 combine cq", bx)
                    if _nbq > fx.Int32(0):
                        _rail.wait(
                            dev_comm,
                            bx,
                            fx.Int64(
                                rocdl.readfirstlane(
                                    T.i64,
                                    fx.Int64(
                                        comm.load_i64_global_system_relaxed(
                                            _tb
                                            + fx.Int64(TRL2["req"])
                                            + fx.Int64(bx) * fx.Int64(8)
                                        )
                                    ).ir_value(),
                                )
                            ),
                        )
                    else:
                        _rail.wait(
                            dev_comm,
                            bx,
                            fx.Int64(
                                _rail.flush_async(dev_comm, bx, fx.Int32(remote_node))
                            ),
                        )
                    ktrace.range_pop()
            else:
                if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
                    for _peer_index in range_constexpr(NODES - 1):
                        if const_expr(part == 2 or NODES != 2):
                            _rail_req = fx.Int64(
                                rocdl.readfirstlane(
                                    T.i64,
                                    fx.Int64(
                                        comm.load_i64_global(
                                            arg_scratch
                                            + fx.Int64(
                                                S_REQ * 4 + _peer_index * NUM_QP * 8
                                            )
                                            + fx.Int64(bx) * fx.Int64(8)
                                        )
                                    ).ir_value(),
                                )
                            )
                        ktrace.range_push(
                            "wait:s2 combine cq", fx.Int32(_peer_index * 64) + bx
                        )
                        _rail.wait(dev_comm, bx, _rail_req)
                        ktrace.range_pop()
                        if lane == fx.Int32(0):
                            comm.store_i32_global_system_relaxed(
                                arg_scratch
                                + fx.Int64(S_WQE + _peer_index * NUM_QP) * fx.Int64(4)
                                + fx.Int64(bx) * fx.Int64(4),
                                fx.Int32(0),
                            )
            if const_expr(shared is not None and shared.post):  # noqa: SIM102
                # Fused shared experts "post": the QP owners reap; the others
                # compute the shared units while the remote partials arrive.
                if bx >= fx.Int32(NUM_QP):
                    sh_drain(generation, sh_departed)
            # Phase 3: all CTAs perform inter-node reduction and unpermute output.
            # Both node partials are already reduced. Add and unpermute them;
            # synchronize once per CTA/chunk and distribute its work across waves.
            ktrace.range_push("S2 phase3")
            if const_expr(TRC):
                # A batch holds tokens of any local chunk: wait for all of them.
                ktrace.range_push("wait:s2 p3 local ready")
                for _c in range(tx, total_chunks, fx.Int32(THREADS)):
                    comm.spin_until_ge_i64_system_relaxed(
                        ready_ptr
                        + fx.Int64(
                            fx.Int32(local_plane * MAX_TOKENS) + _c * fx.Int32(CHUNK)
                        )
                        * fx.Int64(8),
                        generation,
                    )
                ktrace.range_pop()
                _ridx_rx = _s2_local(
                    arena_ptr, "rail_idx", RIDX_OFF, RIDX_PLANE, _par
                ) + fx.Int64(MAX_TOKENS * 4)

            for ck in range(
                is_worker.select(wbx % total_chunks, total_chunks), total_chunks, wgrid
            ):
                ck_first = ck * fx.Int32(CHUNK)
                ck_tok = _min_rt(fx.Int32(CHUNK), local_tokens - ck_first)
                ktrace.range_push("wait:s2 p3 ready", ck)
                if tx == fx.Int32(0):
                    # Phase 1 publishes readiness for the whole chunk together, so wait only on
                    # its first token instead of performing 32 separate waits.
                    if const_expr(not TRC):
                        comm.spin_until_ge_i64_system_relaxed(
                            ready_ptr
                            + fx.Int64(fx.Int32(local_plane * MAX_TOKENS) + ck_first)
                            * fx.Int64(8),
                            generation,
                        )
                        ktrace.mark("S2 p3 local", ck)
                    if const_expr(RM_COMPACT):
                        _t_lo = _min_rt(ck_first, own_rows)
                        _t_hi = _min_rt(ck_first + ck_tok, own_rows)
                        if _t_hi > _t_lo:
                            _c_lo = fx.Int32(
                                comm.load_i32_global_system_relaxed(
                                    _rm_pref + fx.Int64(_t_lo) * fx.Int64(4)
                                )
                            )
                            _c_hi = fx.Int32(
                                comm.load_i32_global_system_relaxed(
                                    _rm_pref + fx.Int64(_t_hi) * fx.Int64(4)
                                )
                            )
                            if _c_hi > _c_lo:
                                _rck0 = _c_lo // fx.Int32(CHUNK)
                                _rck1 = (_c_hi - fx.Int32(1)) // fx.Int32(CHUNK)
                                comm.spin_until_ge_i64_system_relaxed(
                                    group_ready_ptr + fx.Int64(_rck0) * fx.Int64(8),
                                    return_generation,
                                )
                                if _rck1 != _rck0:
                                    comm.spin_until_ge_i64_system_relaxed(
                                        group_ready_ptr + fx.Int64(_rck1) * fx.Int64(8),
                                        return_generation,
                                    )
                                ktrace.mark("S2 p3 peer", _rck0)
                    else:
                        for _peer_index in range_constexpr(NODES - 1):
                            comm.spin_until_ge_i64_system_relaxed(
                                group_ready_ptr
                                + fx.Int64(_peer_index * GROUP_PEER_BYTES)
                                + fx.Int64(ck) * fx.Int64(8),
                                return_generation,
                            )
                            ktrace.mark("S2 p3 peer", fx.Int32(_peer_index * 64) + ck)
                    if const_expr(shared is not None):
                        # Every shared GEMM2 unit of this rank is done (its rows
                        # are read with SC1 loads below).
                        sh_wait(generation)
                gpu.barrier()
                _invalidate_l1()
                ktrace.range_pop()
                ktrace.range_push("S2 p3 reduce", ck)
                if const_expr(RECV_STATUS):  # noqa: SIM102
                    # The first work CTA (chunk 0): with dedicated owners CTA0 is a QP owner
                    # and never reaches this loop.
                    if (wbx == fx.Int32(0)) & (tx == fx.Int32(0)):
                        overflow = _node_recv_overflow()
                        for _peer_index in range_constexpr(NODES - 1):
                            status_addr = (
                                group_ready_ptr
                                + fx.Int64(_peer_index * GROUP_PEER_BYTES)
                                + fx.Int64(ck) * fx.Int64(8)
                            )
                            # Compact chunk zero can be local-only, so its
                            # payload wait may have skipped the status word.
                            if const_expr(RM_COMPACT):
                                word = comm.spin_until_ge_i64_system_relaxed(
                                    status_addr, return_generation
                                )
                            else:
                                word = fx.Int64(
                                    comm.load_i64_global_system_relaxed(status_addr)
                                )
                            overflow = overflow | fx.Int32(word & fx.Int64(1))
                        # The error bit is constant across this forward's chunks.
                        # CTA0 observes the local vote and every peer's first
                        # chunk, so one writer suffices for this rank's status.
                        if overflow != fx.Int32(0):
                            status_ptr = arena_ptr + fx.Int64(forward_status_off)
                            if const_expr(bool(buffer_regions)):
                                status_ptr = region_local_address(
                                    arena_ptr,
                                    region_indices[1, "forward_status"],
                                    fx.Int64(0),
                                )
                            comm.store_i32_global_system_relaxed(
                                status_ptr, fx.Int32(1)
                            )
                n_cta = (wgrid - ck + total_chunks - fx.Int32(1)) // total_chunks
                sub = wbx // total_chunks

                def _cmb_load(u):
                    # Issue one unit's partial loads; decode/sum later in _cmb_sum.
                    token = ck_first + u // fx.Int32(HPARTS)
                    hpart = u - (u // fx.Int32(HPARTS)) * fx.Int32(HPARTS)
                    col = (hpart * fx.Int32(64) + lane) * fx.Int32(VEC)
                    rx_row = token
                    if const_expr(RM_COMPACT):
                        _in_m = token < own_rows
                        _ts = _in_m.select(token, fx.Int32(0))
                        _c0 = fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                fx.Int32(
                                    comm.load_i32_global_system_relaxed(
                                        _rm_pref + fx.Int64(_ts) * fx.Int64(4)
                                    )
                                ).ir_value(),
                            )
                        )
                        _c1 = fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                fx.Int32(
                                    comm.load_i32_global_system_relaxed(
                                        _rm_pref
                                        + fx.Int64(_ts + fx.Int32(1)) * fx.Int64(4)
                                    )
                                ).ir_value(),
                            )
                        )
                        rx_row = fx.Int32((_in_m & (_c1 > _c0)).select(_c0, own_nx))
                        rx_row = fx.Int32(rocdl.readfirstlane(T.i32, rx_row.ir_value()))
                    if const_expr(TRC):
                        # rx row = batch position; its token came with the batch.
                        token = fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                fx.Int32(
                                    comm.load_i32_global_system_relaxed(
                                        _ridx_rx + fx.Int64(rx_row) * fx.Int64(4)
                                    )
                                ).ir_value(),
                            )
                        )
                    local_index = (
                        fx.Int32(local_plane * MAX_TOKENS) + token
                    ) * fx.Int32(HIDDEN) + col
                    out_index = token * fx.Int32(HIDDEN) + col
                    # FP8 mode decodes every node partial before summing; only the
                    # remote partials crossed the rail. LOCAL_BF16 keeps the local
                    # partial in BF16 (only the rail hop is FP8). A part is a BF16
                    # vector, or (FP8 payload, E8M0 scale) for a decoded one.
                    # Phase 3 issues _invalidate_l1() (buffer_inv sc0) per chunk: local_read
                    # was written by Phase 1 with cached buffer_store (dirty in XCD L2, probed
                    # coherently across XCDs by cached buffer_load), whereas rx_rsrc is written
                    # to HBM/MALL by PCIe RDMA so SC0|SC1=17 avoids stale prefetched cache lines.
                    _CM_SYS = 17
                    parts = []
                    if const_expr(LOCAL_BF16):
                        parts.append(
                            buffer_ops.buffer_load(
                                local_read,
                                (fx.Int32(LOCAL_ACC_OFF // 2) + out_index)
                                // fx.Int32(2),
                                vec_width=4,
                                dtype=T.i32,
                            )
                        )
                    elif const_expr(RAIL_FP8):
                        _lrow = (fx.Int32(local_plane * MAX_TOKENS) + token) * fx.Int32(
                            ACC_ROW_BYTES
                        )
                        parts.append(
                            (
                                buffer_ops.buffer_load(
                                    local_read,
                                    (_lrow + col) // fx.Int32(4),
                                    vec_width=2,
                                    dtype=T.i32,
                                ),
                                buffer_ops.buffer_load(
                                    local_read,
                                    _lrow + fx.Int32(HIDDEN) + col // fx.Int32(32),
                                    vec_width=1,
                                    dtype=T.i8,
                                ),
                            )
                        )
                    else:
                        # A shortened BF16 return leaves the rest of this parity's
                        # accumulator untouched. Bound both loads to the live extent.
                        parts.append(
                            buffer_ops.buffer_load(
                                local_read,
                                local_index // fx.Int32(2),
                                vec_width=4,
                                dtype=T.i32,
                            )
                        )
                    for _peer_index in range_constexpr(NODES - 1):
                        if const_expr(RAIL_FP8):
                            _rrow = fx.Int32(
                                _peer_index * RX_PEER_BYTES
                            ) + rx_row * fx.Int32(ACC_ROW_BYTES)
                            parts.append(
                                (
                                    buffer_ops.buffer_load(
                                        rx_rsrc,
                                        (_rrow + col) // fx.Int32(4),
                                        vec_width=2,
                                        dtype=T.i32,
                                        cache_modifier=_CM_SYS,
                                    ),
                                    buffer_ops.buffer_load(
                                        rx_rsrc,
                                        _rrow + fx.Int32(HIDDEN) + col // fx.Int32(32),
                                        vec_width=1,
                                        dtype=T.i8,
                                        cache_modifier=_CM_SYS,
                                    ),
                                )
                            )
                            if const_expr(check_return_payload):
                                # Only the remote part carries addresses. Keep all
                                # CMB_U loads in flight until the consuming loop.
                                scale_pos = (
                                    _rrow + fx.Int32(HIDDEN) + col // fx.Int32(32)
                                )
                                parts[-1] = (*parts[-1], scale_pos, _rrow + col)
                        else:
                            word = fx.Int32(_peer_index * RX_PEER_BYTES // 4) + (
                                rx_row * fx.Int32(HIDDEN) + col
                            ) // fx.Int32(2)
                            data = buffer_ops.buffer_load(
                                rx_rsrc,
                                word,
                                vec_width=4,
                                dtype=T.i32,
                                cache_modifier=_CM_SYS,
                            )
                            if const_expr(check_return_payload):
                                parts.append((data, word * fx.Int32(4)))
                            else:
                                parts.append(data)
                    if const_expr(shared is not None):
                        # Shared-expert rows (BF16, j ascending), loaded with the partials.
                        return out_index, (parts, sh_loads(token, col))
                    return out_index, parts

                def _cmb_store(ok, out_index, parts):
                    sh_parts = []
                    if const_expr(shared is not None):
                        parts, sh_parts = parts
                    totals = None
                    for p in parts:
                        if const_expr(isinstance(p, tuple)):
                            if const_expr(not RAIL_FP8):
                                data = _checked_payload(p[0], p[1], ok)
                                vals = fx.Vector(data).bitcast(BFloat16).to(Float32)
                            elif const_expr(check_return_payload and len(p) == 4):
                                scale = _checked_scale(p[1], p[2], ok)
                                data = _checked_payload(p[0], p[3], ok)
                                vals = _fp8_decode8(data, scale.to(fx.Int8))
                            else:
                                vals = _fp8_decode8(p[0], p[1])
                        else:
                            vals = fx.Vector(p).bitcast(BFloat16).to(Float32)
                        if const_expr(totals is None):
                            totals = [fx.Float32(vals[i]) for i in range_constexpr(VEC)]
                        else:
                            totals = [
                                totals[i] + fx.Float32(vals[i])
                                for i in range_constexpr(VEC)
                            ]
                    for sp in sh_parts:
                        # routed (fp32) + sh_out[0] + sh_out[1] ..., one BF16 rounding.
                        svals = fx.Vector(sp).bitcast(BFloat16).to(Float32)
                        totals = [
                            totals[i] + fx.Float32(svals[i])
                            for i in range_constexpr(VEC)
                        ]
                    result = fx.Vector.from_elements(totals, Float32).to(BFloat16)
                    if const_expr(shared_add):
                        # The output holds the caller's BF16 addend: add it to the
                        # rounded routed sum, i.e. bf16(routed) + shared in BF16.
                        addend = (
                            fx.Vector(
                                buffer_ops.buffer_load(
                                    out_rsrc,
                                    out_index // fx.Int32(2),
                                    vec_width=4,
                                    dtype=T.i32,
                                )
                            )
                            .bitcast(BFloat16)
                            .to(Float32)
                        )
                        routed = result.to(Float32)
                        result = fx.Vector.from_elements(
                            [
                                fx.Float32(routed[i]) + fx.Float32(addend[i])
                                for i in range_constexpr(VEC)
                            ],
                            Float32,
                        ).to(BFloat16)
                    result = result.bitcast(fx.Int32)
                    buffer_ops.buffer_store(
                        result, out_rsrc, out_index // fx.Int32(2), mask=ok
                    )

                # CMB_U units per wave per step: all their partial loads go out
                # before the first sum (one unit per step kept 2 loads in flight
                # and paid a vmcnt(0) per 1 KiB, t1024 ISA).
                _cstep = n_cta * fx.Int32(WAVES)
                _cend = ck_tok * fx.Int32(HPARTS)
                for u0 in range(
                    sub * fx.Int32(WAVES) + wave, _cend, _cstep * fx.Int32(CMB_U)
                ):
                    _oks, _lds = [], []
                    for _j in range_constexpr(CMB_U):
                        uj = u0 + fx.Int32(_j) * _cstep
                        okj = uj < _cend
                        _oks.append(okj)
                        _lds.append(_cmb_load(okj.select(uj, u0)))
                    for _j in range_constexpr(CMB_U):
                        _cmb_store(_oks[_j], *_lds[_j])
                # RX sentinel stores bypass L2 coherently (sc0 | sc1).
                # Drain them in every wave before counting the CTA. The NIC
                # only overwrites these slots after the next launch posts
                # credit, so rearming needs no writeback of unrelated L2 lines.
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                gpu.barrier()
                if tx == fx.Int32(0):
                    prev = fx.Int32(
                        comm.atomic_add_agent(
                            arg_scratch + fx.Int64(S_P3 + ck) * fx.Int64(4), fx.Int32(1)
                        )
                    )
                    if (prev + fx.Int32(1)) == n_cta:
                        comm.store_i32_global_system_relaxed(
                            arg_scratch
                            + fx.Int64(S_P3) * fx.Int64(4)
                            + fx.Int64(ck) * fx.Int64(4),
                            fx.Int32(0),
                        )
                        _fin = fx.Int32(
                            comm.atomic_add_system(
                                arg_scratch + fx.Int64(S_FINAL) * fx.Int64(4), ck_tok
                            )
                        )
                        # No finalization (deferred credits): the last chunk resets
                        # the count for the next generation.
                        if (_fin + ck_tok) == local_tokens:
                            comm.atomic_add_agent(
                                arg_scratch + fx.Int64(S_FINAL) * fx.Int64(4),
                                fx.Int32(0) - local_tokens,
                            )
                            if const_expr(sdma):
                                _sdma_done(arg_scratch, arrival_ptr)
                ktrace.range_pop()
            if const_expr(sdma):  # noqa: SIM102
                # No chunk: CTA0 does the copy-engine bookkeeping.
                if (
                    (local_tokens == fx.Int32(0))
                    & (bx == fx.Int32(0))
                    & (tx == fx.Int32(0))
                ):
                    _sdma_done(arg_scratch, arrival_ptr)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            ktrace.range_pop()

    @flyc.jit
    def k2_remote_ready(
        dev_comm: fx.Int64, arena_ptr: fx.Int64, arg_scratch: fx.Int64, word_ptr
    ):
        """Non-blocking form of part 1's opening wait: thread 0 stores 1 into the
        LDS word ``word_ptr`` when every node peer has published its remote-source
        half (and, with SDMA, the copy engine signalled it), else 0.  The caller
        broadcasts the word (barrier) so the whole CTA takes the same branch."""
        tx = fx.Int32(gpu.thread_id("x"))
        if tx == fx.Int32(0):
            epoch_ptr = arena_ptr + fx.Int64(epoch_off)
            if const_expr(bool(buffer_regions)):
                epoch_ptr = region_local_address(
                    arena_ptr, region_indices[1, "epoch_gate"], fx.Int64(0)
                )
            generation = fx.Int64(comm.load_i64_global_agent_relaxed(epoch_ptr))
            _par = generation & fx.Int64(1)
            arrival_ptr = _tr_words(arena_ptr, _par)
            ok = fx.Int32(1)
            for _p in range_constexpr(int(gpus_per_node)):
                w = fx.Int64(
                    comm.load_i64_global_system_relaxed(
                        arrival_ptr + fx.Int64((int(gpus_per_node) + _p) * 8)
                    )
                )
                ok = (w < generation).select(fx.Int32(0), ok)
            if const_expr(sdma):
                _epoch = fx.Int32(
                    comm.load_i32_global_system_relaxed(
                        arg_scratch + fx.Int64(S_SDMA_EPOCH * 4)
                    )
                )
                _sd = cco.DevComm(
                    region_local_dev_comm(arena_ptr, len(buffer_regions))
                    if buffer_regions
                    else dev_comm
                ).sdma()
                _want = fx.Int64(_epoch) * fx.Int64(2) + fx.Int64(1)
                for _p in range_constexpr(int(gpus_per_node)):
                    if const_expr(_p != LOCAL_RANK):
                        w = fx.Int64(
                            comm.load_i64_global_system_relaxed(
                                fx.Int64(_sd.signal_slot(fx.Int32(_p), fx.Int32(0)))
                            )
                        )
                        ok = (w < _want).select(fx.Int32(0), ok)
            fx.ptr_store(ok, word_ptr)

    @flyc.jit
    def k2_tr_init(
        dev_comm: fx.Int64,
        arena_win: fx.Int64,
        arena_ptr: fx.Int64,
        local_tokens: fx.Int32,
        bx: fx.Int32,
        grid: fx.Int32,
    ):
        """Every CTA, before kernel1: clear the other parity's token-ready words
        (stream order: its last forward is over and the next one cannot start
        before ours ends), then add -E to this parity's counters (E = rows of
        the token its node peers will compute), publishing the tokens it closes.
        CTA0 also sends generation g-1's deferred credits (no part 1 here) and
        rings: ctx 0's later posts are its own wave 0's (QP 0 owner)."""
        tx = fx.Int32(gpu.thread_id("x"))
        gen, par = _tr_gen(arena_ptr)
        if bx == fx.Int32(0):
            _post_credits(
                dev_comm, arena_win, arena_ptr, par, gen, tx // fx.Int32(64), ring=True
            )
        cur = _tr_words(arena_ptr, par)
        oth = _tr_words(arena_ptr, fx.Int64(1) - par)
        step = grid * fx.Int32(THREADS)
        for t in range(bx * fx.Int32(THREADS) + tx, fx.Int32(MAX_TOKENS), step):
            comm.store_i32_global_system_relaxed(
                oth + fx.Int64(TRL2["cnt"]) + fx.Int64(t) * fx.Int64(4), fx.Int32(0)
            )
        if bx == fx.Int32(0):
            for w in range(tx, fx.Int32(MAX_TOKENS // 4 + 1), fx.Int32(THREADS)):
                comm.store_i32_global_system_relaxed(
                    oth + fx.Int64(TRL2["bdone"]) + fx.Int64(w) * fx.Int64(4),
                    fx.Int32(0),
                )
                comm.store_i32_global_system_relaxed(
                    oth + fx.Int64(TRL2["issued"]) + fx.Int64(w) * fx.Int64(4),
                    fx.Int32(0),
                )
            if tx == fx.Int32(0):
                comm.store_i32_global_system_relaxed(
                    oth + fx.Int64(TRL2["head"]), fx.Int32(0)
                )
        mask_base = _s2_local(
            arena_ptr, "node_dest_slot_mask", slot_mask_off, parity_planes[1], par
        )
        for t in range(bx * fx.Int32(THREADS) + tx, local_tokens, step):
            m = fx.Int32(
                comm.load_i32_global_system_relaxed(
                    mask_base
                    + fx.Int64(fx.Int32(remote_plane * MAX_TOKENS) + t) * fx.Int64(4)
                )
            )
            e = fx.Int32(0)
            for _k in range_constexpr(TOPK):
                e = e + ((m >> fx.Int32(_k)) & fx.Int32(1))
            old = fx.Int32(
                comm.atomic_add_system(
                    cur + fx.Int64(TRL2["cnt"]) + fx.Int64(t) * fx.Int64(4),
                    fx.Int32(0) - e,
                )
            )
            if old == e:
                comm.store_i64_global_system_relaxed(
                    cur + fx.Int64(TRL2["q"]) + fx.Int64(t) * fx.Int64(8), gen
                )

    @flyc.jit
    def _tr_landed_wave(arena_ptr, par, cur, g32, pos, lane):
        # One token per wave, one slot per lane. A single probe never holds
        # a GEMM2 ticket waiting for a copy-engine chunk to complete.
        qe = fx.Int64(0)
        if lane == fx.Int32(0):
            qe = fx.Int64(
                comm.load_i64_global_system_relaxed(
                    cur + fx.Int64(TRL2["q"]) + fx.Int64(pos) * fx.Int64(8)
                )
            )
        qe = fx.Int64(rocdl.readfirstlane(T.i64, qe.ir_value()))
        good = qe == g32  # full generation, token-indexed compute-ready word
        tok = pos
        if good:
            ti = fx.Int32(remote_plane * MAX_TOKENS) + tok
            sm = fx.Int32(0)
            if lane == fx.Int32(0):
                sm = fx.Int32(
                    comm.load_i32_global_system_relaxed(
                        _s2_local(
                            arena_ptr,
                            "node_dest_slot_mask",
                            slot_mask_off,
                            parity_planes[1],
                            par,
                        )
                        + fx.Int64(ti) * fx.Int64(4)
                    )
                )
            sm = fx.Int32(rocdl.readfirstlane(T.i32, sm.ir_value()))
            if lane < fx.Int32(TOPK):  # noqa: SIM102
                if ((sm >> lane) & fx.Int32(1)) != fx.Int32(0):
                    inv = fx.Int32(
                        comm.load_i32_global_system_relaxed(
                            cur
                            + fx.Int64(SD_INV_B)
                            + fx.Int64(ti * fx.Int32(TOPK) + lane) * fx.Int64(4)
                        )
                    )
                    if inv < fx.Int32(0):
                        src = inv.shrui(fx.Int32(28)) & fx.Int32(7)
                        prog = fx.Int64(
                            comm.load_i64_global_system_relaxed(
                                cur
                                + fx.Int64(TRL2["prog"])
                                + fx.Int64(src) * fx.Int64(8)
                            )
                        )
                        good = (
                            prog.shrui(fx.Int64(32)) == (g32 & fx.Int64(0xFFFFFFFF))
                        ) & (
                            (prog & fx.Int64(0xFFFFFFFF))
                            > fx.Int64(inv & fx.Int32(0x0FFFFFFF))
                        )
        missing = fx.Int64(rocdl.ballot(T.i64, (~good).ir_value()))
        return (missing == fx.Int64(0)).select(fx.Int32(1), fx.Int32(0))

    @flyc.jit
    def _tr_reduce(arena_ptr, par, cur, pos, lane, tok):
        """One wave: reduce token tok's (landed, see _tr_landed_wave)
        remote-plane rows (all HPARTS, RED_U at a time) into accumulator row
        pos, record the token id for the batch."""
        tix = fx.Int32(remote_plane * MAX_TOKENS) + tok
        sm = fx.Int32(0)
        if lane == fx.Int32(0):
            sm = fx.Int32(
                comm.load_i32_global_system_relaxed(
                    _s2_local(
                        arena_ptr,
                        "node_dest_slot_mask",
                        slot_mask_off,
                        parity_planes[1],
                        par,
                    )
                    + fx.Int64(tix) * fx.Int64(4)
                )
            )
        sm = fx.Int32(rocdl.readfirstlane(T.i32, sm.ir_value()))
        # Landing map is immutable once this token has passed readiness.
        # Fetch each valid row once rather than for every hidden-part group.
        tr_rows = []
        for slot in range_constexpr(TOPK):
            row = fx.Int32(0)
            if lane == fx.Int32(0):  # noqa: SIM102
                if ((sm >> fx.Int32(slot)) & fx.Int32(1)) != fx.Int32(0):
                    rec = fx.Int32(
                        comm.load_i32_global_system_relaxed(
                            cur
                            + fx.Int64(SD_INV_B)
                            + fx.Int64(tix * fx.Int32(TOPK) + fx.Int32(slot))
                            * fx.Int64(4)
                        )
                    )
                    row = (rec & fx.Int32(0x0FFFFFFF)) * fx.Int32(SD_RB8)
            tr_rows.append(fx.Int32(rocdl.readfirstlane(T.i32, row.ir_value())))
        inbox_rs = buffer_ops.create_buffer_resource_from_addr(
            _s2_local(arena_ptr, "plane_slot_inbox", inbox_off, parity_planes[0], par),
            num_records_bytes=fx.Int32(inbox_bytes),
        )
        acc_rs = buffer_ops.create_buffer_resource_from_addr(
            _s2_local(
                arena_ptr, "node_accumulator", accumulator_off, parity_planes[2], par
            ),
            num_records_bytes=fx.Int32(accumulator_bytes),
        )
        arow = (fx.Int32(remote_plane * MAX_TOKENS) + pos) * fx.Int32(ACC_ROW_BYTES)
        for _hg in range_constexpr(0, HPARTS, RED_U):
            hps = list(range(_hg, min(_hg + RED_U, HPARTS)))
            cols = [(fx.Int32(_hp * 64) + lane) * fx.Int32(VEC) for _hp in hps]
            tots = [fx.Vector.filled(VEC, 0.0, Float32) for _hp in hps]
            for _rb in range_constexpr(RED_BATCHES):
                vals, scales = [], []
                for _i in range_constexpr(len(hps)):
                    _vi = []
                    for _rj in range_constexpr(RED_BATCH):
                        slot = _rb * RED_BATCH + _rj
                        if const_expr(slot < TOPK):
                            ok = ((sm >> fx.Int32(slot)) & fx.Int32(1)) != fx.Int32(0)
                            row = tr_rows[slot]
                            _vi.append(
                                buffer_ops.buffer_load(
                                    inbox_rs,
                                    (row + cols[_i]) // fx.Int32(4),
                                    vec_width=2,
                                    dtype=T.i32,
                                    mask=ok,
                                    cache_modifier=17,
                                )
                            )
                            scales.append(
                                buffer_ops.buffer_load(
                                    inbox_rs,
                                    row + fx.Int32(HIDDEN) + cols[_i] // fx.Int32(32),
                                    vec_width=1,
                                    dtype=T.i8,
                                    mask=ok,
                                    cache_modifier=17,
                                )
                            )
                    vals.append(_vi)
                for _i in range_constexpr(len(hps)):
                    for _k in range_constexpr(len(vals[_i])):
                        sc = scales[_i * len(vals[_i]) + _k]
                        tots[_i] = tots[_i] + _fp8_decode8(vals[_i][_k], sc)
                if const_expr(_rb + 1 < RED_BATCHES):
                    rocdl.sched_barrier(0)
            for _i in range_constexpr(len(hps)):
                _vals = [fx.Float32(tots[_i][k]) for k in range_constexpr(VEC)]
                _w, _e8m0, _is_ldr = _fp8_encode8(_vals, lane, VEC=VEC)
                buffer_ops.buffer_store(
                    fx.Vector.from_elements(_w, fx.Int32),
                    acc_rs,
                    (arow + cols[_i]) // fx.Int32(4),
                )
                buffer_ops.buffer_store(
                    _e8m0.to(fx.Int8),
                    acc_rs,
                    arow + fx.Int32(HIDDEN) + cols[_i] // fx.Int32(32),
                    mask=_is_ldr,
                )
        if lane == fx.Int32(0):
            comm.store_i32_global_system_relaxed(
                _s2_local(arena_ptr, "rail_idx", RIDX_OFF, RIDX_PLANE, par)
                + fx.Int64(pos) * fx.Int64(4),
                tok,
            )

    @flyc.jit
    def _tr_post(dev_comm, arena_win, arena_ptr, par, gen, b, local_tokens):
        """Wave 0 of QP b % NUM_QP's owner CTA (see _tr_owner_step): batch b's
        rows, ids, then its ready word; the owner rings after it."""
        # The peer must have consumed generation g-2 from this parity's rx
        # and rail_idx slots before these puts overwrite them (async credits,
        # see the Finalization). g-2's credit does not depend on generation
        # g, so the GEMM2 hook may block here.
        if (fx.Int32(gpu.thread_id("x")) % fx.Int32(64)) == fx.Int32(0):
            _cp = _s2_local(
                arena_ptr, "return_consumed", consumed_off, parity_planes[6], par
            )
            comm.spin_until_ge_i64_system_relaxed(_cp, gen - fx.Int64(2))
        comm.fence_system_release()
        qp = b % fx.Int32(NUM_QP)
        pos0 = b * fx.Int32(CHUNK)
        nt = _min_rt(fx.Int32(CHUNK), local_tokens - pos0)
        rb = fx.Int64(RECORD_BYTES)
        rx_w, rx_o = _s2_window(
            arena_win, arena_ptr, "remote_partial_rx", rx_off, parity_planes[3], par
        )
        acc_w, acc_o = _s2_window(
            arena_win,
            arena_ptr,
            "node_accumulator",
            accumulator_off,
            parity_planes[2],
            par,
        )
        _rail.put(
            dev_comm,
            qp,
            fx.Int32(remote_node),
            rx_w,
            rx_o + fx.Int64(pos0) * rb,
            acc_w,
            acc_o + fx.Int64(remote_plane * MAX_TOKENS) * rb + fx.Int64(pos0) * rb,
            fx.Int64(nt) * rb,
            aggregate=True,
        )
        ridx_w, ridx = _s2_window(
            arena_win, arena_ptr, "rail_idx", RIDX_OFF, RIDX_PLANE, par
        )
        gr_w, gr_o = _s2_window(
            arena_win,
            arena_ptr,
            "return_group_ready",
            group_ready_off,
            parity_planes[5],
            par,
        )
        if const_expr(ATOMIC):
            # The batch's ready add rides its ids PUT; batch counts vary, so a
            # shadow word in this parity's token-ready words tracks its value.
            _sl = fx.Int32(gpu.thread_id("x")) % fx.Int32(64)
            _sh = (
                _tr_words(arena_ptr, par)
                + fx.Int64(TRL2["rshadow"])
                + fx.Int64(b) * fx.Int64(8)
            )
            _rail.put(
                dev_comm,
                qp,
                fx.Int32(remote_node),
                ridx_w,
                ridx + fx.Int64(MAX_TOKENS * 4) + fx.Int64(pos0) * fx.Int64(4),
                ridx_w,
                ridx + fx.Int64(pos0) * fx.Int64(4),
                fx.Int64(nt) * fx.Int64(4),
                aggregate=True,
                signal=(
                    gr_w,
                    gr_o + fx.Int64(b) * fx.Int64(8),
                    comm.shadow_flag_delta(_sh, gen, _sl),
                ),
            )
        else:
            _rail.put(
                dev_comm,
                qp,
                fx.Int32(remote_node),
                ridx_w,
                ridx + fx.Int64(MAX_TOKENS * 4) + fx.Int64(pos0) * fx.Int64(4),
                ridx_w,
                ridx + fx.Int64(pos0) * fx.Int64(4),
                fx.Int64(nt) * fx.Int64(4),
                aggregate=True,
            )
            _rail.put_value(
                dev_comm,
                qp,
                fx.Int32(remote_node),
                gr_w,
                gr_o + fx.Int64(b) * fx.Int64(8),
                gen,
                aggregate=True,
            )
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)

    @flyc.jit
    def _tr_owner_step(
        dev_comm,
        arena_win,
        arena_ptr,
        par,
        gen,
        cur,
        local_tokens,
        qp,
        lane,
        drain=False,
    ):
        # Only wave 0 of CTA qp touches this QP. Reducers publish bdone after
        # their drained output stores; this owner posts and rings serially.
        # No post/flush overlap and no posted/rung handoff are required.
        nb = _ceil_div_rt(local_tokens, fx.Int32(CHUNK))
        if const_expr(((MAX_TOKENS + CHUNK - 1) // CHUNK) <= NUM_QP):
            if qp < nb:
                issued = fx.Int32(0)
                if lane == fx.Int32(0):
                    issued = fx.Int32(
                        comm.load_i32_global_system_relaxed(
                            cur + fx.Int64(TRL2["issued"]) + fx.Int64(qp) * fx.Int64(4)
                        )
                    )
                issued = fx.Int32(rocdl.readfirstlane(T.i32, issued.ir_value()))
                if issued == fx.Int32(0):
                    done = fx.Int32(0)
                    if lane == fx.Int32(0):
                        done = fx.Int32(
                            comm.load_i32_global_system_relaxed(
                                cur
                                + fx.Int64(TRL2["bdone"])
                                + fx.Int64(qp) * fx.Int64(4)
                            )
                        )
                    done = fx.Int32(rocdl.readfirstlane(T.i32, done.ir_value()))
                    want = _min_rt(fx.Int32(CHUNK), local_tokens - qp * fx.Int32(CHUNK))
                    if const_expr(drain):
                        ktrace.range_push("wait:s2 tr bdone", qp)
                        while done < want:
                            fx.rocdl.s_sleep(1)
                            if lane == fx.Int32(0):
                                done = fx.Int32(
                                    comm.load_i32_global_system_relaxed(
                                        cur
                                        + fx.Int64(TRL2["bdone"])
                                        + fx.Int64(qp) * fx.Int64(4)
                                    )
                                )
                            done = fx.Int32(rocdl.readfirstlane(T.i32, done.ir_value()))
                        ktrace.range_pop()
                    if done == want:
                        comm.fence_system_acquire()
                        ktrace.mark("S2 tr post", qp)
                        _tr_post(
                            dev_comm, arena_win, arena_ptr, par, gen, qp, local_tokens
                        )
                        rq = fx.Int64(
                            _rail.flush_async(dev_comm, qp, fx.Int32(remote_node))
                        )
                        if lane == fx.Int32(0):
                            comm.store_i64_global_system_relaxed(
                                cur
                                + fx.Int64(TRL2["req"])
                                + fx.Int64(qp) * fx.Int64(8),
                                rq,
                            )
                            comm.store_i32_global_system_relaxed(
                                cur
                                + fx.Int64(TRL2["issued"])
                                + fx.Int64(qp) * fx.Int64(4),
                                fx.Int32(1),
                            )
        else:
            more = fx.Int32(1)
            while more != fx.Int32(0):
                more = fx.Int32(0)
                for b in range(qp, nb, fx.Int32(NUM_QP)):
                    issued = fx.Int32(0)
                    if lane == fx.Int32(0):
                        issued = fx.Int32(
                            comm.load_i32_global_system_relaxed(
                                cur
                                + fx.Int64(TRL2["issued"])
                                + fx.Int64(b) * fx.Int64(4)
                            )
                        )
                    issued = fx.Int32(rocdl.readfirstlane(T.i32, issued.ir_value()))
                    if issued == fx.Int32(0):
                        done = fx.Int32(0)
                        if lane == fx.Int32(0):
                            done = fx.Int32(
                                comm.load_i32_global_system_relaxed(
                                    cur
                                    + fx.Int64(TRL2["bdone"])
                                    + fx.Int64(b) * fx.Int64(4)
                                )
                            )
                        done = fx.Int32(rocdl.readfirstlane(T.i32, done.ir_value()))
                        want = _min_rt(
                            fx.Int32(CHUNK), local_tokens - b * fx.Int32(CHUNK)
                        )
                        if done == want:
                            comm.fence_system_acquire()
                            ktrace.mark("S2 tr post", b)
                            _tr_post(
                                dev_comm,
                                arena_win,
                                arena_ptr,
                                par,
                                gen,
                                b,
                                local_tokens,
                            )
                            rq = fx.Int64(
                                _rail.flush_async(dev_comm, qp, fx.Int32(remote_node))
                            )
                            if lane == fx.Int32(0):
                                comm.store_i64_global_system_relaxed(
                                    cur
                                    + fx.Int64(TRL2["req"])
                                    + fx.Int64(qp) * fx.Int64(8),
                                    rq,
                                )
                                comm.store_i32_global_system_relaxed(
                                    cur
                                    + fx.Int64(TRL2["issued"])
                                    + fx.Int64(b) * fx.Int64(4),
                                    fx.Int32(1),
                                )
                        else:
                            more = fx.Int32(1)
                if const_expr(drain):
                    if more != fx.Int32(0):
                        fx.rocdl.s_sleep(1)
                else:
                    more = fx.Int32(0)

    @flyc.jit
    def _tr_work(arena_ptr, lw, par, cur, p0, n, tx, wave, lane, tok):
        # Waves that landed a token (lw(4 + wave) = its offset in the packed
        # range, else -1) reduce it; thread 0 then counts the packed range
        # into its batches' bdone words for the QP owners (_tr_owner_step).
        offset = fx.Int32(
            rocdl.readfirstlane(T.i32, fx.ptr_load(lw(4 + wave)).ir_value())
        )
        if offset >= fx.Int32(0):
            ktrace.range_push("S2 tr reduce", tok)
            _tr_reduce(arena_ptr, par, cur, p0 + offset, lane, tok)
            ktrace.range_pop()
        fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
        gpu.barrier()
        if tx == fx.Int32(0):  # noqa: SIM102
            if n > fx.Int32(0):
                b0 = p0 // fx.Int32(CHUNK)
                b1 = (p0 + n - fx.Int32(1)) // fx.Int32(CHUNK)
                c0 = _min_rt(n, (b0 + fx.Int32(1)) * fx.Int32(CHUNK) - p0)
                comm.atomic_add_agent_acq_rel(
                    cur + fx.Int64(TRL2["bdone"]) + fx.Int64(b0) * fx.Int64(4), c0
                )
                if b1 != b0:
                    comm.atomic_add_agent_acq_rel(
                        cur + fx.Int64(TRL2["bdone"]) + fx.Int64(b1) * fx.Int64(4),
                        n - c0,
                    )

    @flyc.jit
    def k2_tr_sdma_step(
        dev_comm,
        arena_win,
        arena_ptr,
        local_tokens,
        bx,
        lw,
        drain,
        pre=None,
        post=None,
        owner_grid=256,
    ):
        # Fixed CTA/wave ownership replaces the global queue, scan and CAS.
        # Each service round probes one token per wave without waiting while
        # a CTA holds a GEMM ticket. The cursor covers all assigned tokens.
        tx = fx.Int32(gpu.thread_id("x"))
        wave, lane = tx // fx.Int32(64), tx % fx.Int32(64)
        gen, par = _tr_gen(arena_ptr)
        cur = _tr_words(arena_ptr, par)
        rounds = _ceil_div(MAX_TOKENS, owner_grid * WAVES)
        words = _ceil_div(rounds, 32)
        cursor_word = 12 + words * WAVES
        done_word = cursor_word + 1
        # Once all fixed-owner tokens have been reduced, GEMM2 may still
        # have tickets. Preserve producer publication and QP progress, but
        # stop probing completed tokens and packing empty service rounds.
        stride = fx.Int32(owner_grid * WAVES)
        want = (local_tokens // stride) * fx.Int32(WAVES) + _max_rt(
            _min_rt(local_tokens % stride - bx * fx.Int32(WAVES), fx.Int32(WAVES)),
            fx.Int32(0),
        )
        done_before = fx.Int32(
            rocdl.readfirstlane(T.i32, fx.ptr_load(lw(done_word)).ir_value())
        )
        service = done_before < want
        if tx == fx.Int32(0):
            if const_expr(pre is not None):
                pre()
            if service:
                cursor = fx.Int32(fx.ptr_load(lw(cursor_word)))
                fx.ptr_store(cursor, lw(0))
                fx.ptr_store((cursor + fx.Int32(1)) % fx.Int32(rounds), lw(cursor_word))
        if const_expr(pre is not None):  # noqa: SIM114
            gpu.barrier()
        elif service:
            gpu.barrier()
        if const_expr(post is not None):
            post()
        n = fx.Int32(0)
        if service:
            cursor = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(0)).ir_value()))
            tok = bx * fx.Int32(WAVES) + wave + cursor * fx.Int32(owner_grid * WAVES)
            bit = fx.Int32(1) << (cursor % fx.Int32(32))
            bitmap_ptr = lw(12 + (cursor // fx.Int32(32)) * fx.Int32(WAVES) + wave)
            got = fx.Int32(0)
            if tok < local_tokens:
                bitmap = fx.Int32(0)
                if lane == fx.Int32(0):
                    bitmap = fx.Int32(fx.ptr_load(bitmap_ptr))
                bitmap = fx.Int32(rocdl.readfirstlane(T.i32, bitmap.ir_value()))
                if (bitmap & bit) == fx.Int32(0):
                    got = fx.Int32(_tr_landed_wave(arena_ptr, par, cur, gen, tok, lane))
                    if lane == fx.Int32(0):  # noqa: SIM102
                        if got != fx.Int32(0):
                            fx.ptr_store(bitmap | bit, bitmap_ptr)
            if lane == fx.Int32(0):
                fx.ptr_store(got, lw(4 + wave))
            gpu.barrier()
            if tx == fx.Int32(0):
                n = fx.Int32(0)
                for w in range_constexpr(WAVES):
                    have = fx.Int32(fx.ptr_load(lw(4 + w)))
                    fx.ptr_store(
                        (have != fx.Int32(0)).select(n, fx.Int32(-1)), lw(4 + w)
                    )
                    n = n + have
                packed = fx.Int32(0)
                if n != fx.Int32(0):
                    packed = fx.Int32(
                        comm.atomic_add_agent(cur + fx.Int64(TRL2["head"]), n)
                    )
                fx.ptr_store(packed, lw(0))
                fx.ptr_store(n, lw(1))
                done = fx.Int32(fx.ptr_load(lw(done_word)))
                fx.ptr_store(done + n, lw(done_word))
            gpu.barrier()
            packed = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(0)).ir_value()))
            n = fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(1)).ir_value()))
            if n != fx.Int32(0):
                _tr_work(arena_ptr, lw, par, cur, packed, n, tx, wave, lane, tok)
        if (bx < fx.Int32(NUM_QP)) & (wave == fx.Int32(0)):
            _tr_owner_step(
                dev_comm, arena_win, arena_ptr, par, gen, cur, local_tokens, bx, lane
            )
        if const_expr(drain):
            if n == fx.Int32(0):
                fx.rocdl.s_sleep(16)
            if tx == fx.Int32(0):
                done = fx.Int32(fx.ptr_load(lw(done_word)))
                # lw3 remains stable until all waves cross the next barrier.
                fx.ptr_store((done < want).select(fx.Int32(1), fx.Int32(0)), lw(3))
            gpu.barrier()
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(lw(3)).ir_value()))
        return n

    return SimpleNamespace(
        kernel_key=kernel_key,
        kernel_tags=kernel_tags,
        body=k2_body,
        remote_ready=k2_remote_ready,
        tr_init=k2_tr_init,
        tr_step=k2_tr_sdma_step,
        token_ready=TRC,
        threads=THREADS,
    )
