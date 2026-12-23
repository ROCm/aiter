# SPDX-License-Identifier: MIT
# ruff: noqa: B023  # closures are traced inside the unrolled iteration that defines them
"""One-launch EP16 dispatch + A4W4 GMM1 + SiLU Stage-1.

This is the first production-shape specialization.  It deliberately keeps the
MORI InterNodeV1 semantic boundary:

* the caller quantizes BF16 once per source token (MXFP4 + E8M0, outside
  this kernel); Stage-1 only copies the packed row into its record;
* one activation row is copied per selected destination rank on the source node;
* one record crosses RAIL per source token / remote node;
* the aligned proxy copies its activation once per selected destination rank;
* each destination rank expands every locally owned top-k slot into an expert
  route that gathers the shared activation row.

The 4096-byte record carries a 16-bit top-k-slot bitmap per EP rank.  This keeps
node/rank payload deduplication while preserving duplicate-rank routes and
their independent expert IDs and weights.

For the sparse production path, a full BM32 expert tile is release-published
to an in-kernel ready queue by its last route arrival.  Finished communication
CTAs immediately rejoin as GMM1 consumers, overlapping remaining fanout with
GMM1, SiLU and A4 requant.  Partial expert tails are padded and published only
after the eight communication EOS signals are acquired.
"""

import math
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl._mlir.dialects import llvm as _llvm_d
from flydsl._mlir.dialects import rocdl as _mlir_rocdl
from flydsl.expr import const_expr, gpu, ktrace, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    _device_trap,
    hw_xcc_id,
)
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    atomic_add_workgroup as _atomic_add_wg,
)

from ..mxfp4_gemm_common import k_tiles_total_for
from . import communication as comm
from .buffer_addressing import (
    region_local_address,
    region_lsa_address,
    region_window_address,
)
from .communication import RailGda
from .communication import ccqe_enabled as _rail_ccqe
from .communication import rail as _default_rail

# GEMM helper changes must also invalidate this module's kernel cache.
from .gemm import (
    _bm_constants,
    _gemm1_body,
)
from .layout import (
    ENTRY_SLOTS,
    MAX_FUSED_TOKENS_PER_RANK,
    Stage1ArenaLayout,
)
from .mega_moe_internode_config import (
    GEMM1_B_CM_DEFAULT,
    GEMM1_B_PF_DEFAULT,
)

BK = 256
CCO_TICKET = 0
# Persistent grid.  The role split (comm / producer / compute tickets) is
# designed for 256 CTAs, one per CU.
WORKER_BLOCKS = 256


def _plane_bytes(layout: Stage1ArenaLayout, name: str) -> int:
    region = layout.region(name)
    if not region.shape or region.shape[0] != layout.parity_depth:
        raise ValueError(f"{name} is not parity indexed")
    return region.nbytes // layout.parity_depth


# Long kernel names can exceed disk-cache filename limits. Reuse launchers
# in-process; all window and weight addresses are runtime arguments.
_COMPILED: dict = {}


def compile_stage1(layout: Stage1ArenaLayout, stage2_layout, **kwargs):
    """Compile (or reuse) one EP16 Stage-1 persistent-kernel shape specialization."""
    key = (
        repr(layout),
        repr(stage2_layout),
        _rail_ccqe(),
        tuple(sorted(kwargs.items())),
    )
    launcher = _COMPILED.get(key)
    if launcher is None:
        launcher = _compile_stage1(layout, stage2_layout, **kwargs)
        _COMPILED[key] = launcher
    return launcher


def _compile_stage1(
    layout: Stage1ArenaLayout,
    stage2_layout,
    *,
    rank: int,
    stage2_window_offset: int = 0,
    fanout_ctas_per_dest: int = 2,
    split_local: bool = False,
    activation: str = "silu",
    swiglu_limit: float | None = None,
    situ_beta: float = 1.0,
    situ_linear_beta: float = 1.0,
    gemm1_xcd_n: bool = False,
    pad_skip: bool = False,
    psk_bm32: bool = False,
    buffer_regions: tuple = (),
    lsa_peer_base: int = 0,
    gda_peer_stride: int = 1,
    gda_peer_lane: int = 0,
    gda_physical_width: int = 0,
    gemm1_b_pf: int = GEMM1_B_PF_DEFAULT,
    gemm1_b_spread: bool = False,
    gemm1_b_cm: int = GEMM1_B_CM_DEFAULT,
    fanout_payload_rows: int = 0,
    uncached_window: bool = False,
    merge_small_source_tails: bool = False,
    fan2_qp_local: bool = False,
    internode_only: bool = False,
    rm_compact: bool = False,
    remote_order: bool = False,
    dispatch_split: tuple = (),
):
    """Compile one EP16 Stage-1 persistent-kernel shape specialization.

    ``internode_only``: the input quant (quant.build_rail_record_quant_internode_only) puts the
    records of the tokens with a routed expert on another node first (rows
    [0, n_x)) and the token index in ids word 0's high half. The rail sends
    only those n_x rows (ceil(n_x / RAIL_QPS) per QP, or DCT-token chunks when
    chunked dispatch is active); the ready words carry n_x in the low RM_SHIFT
    bits (below generation, or below generation << 16 | step with DCT), so the
    receivers learn n_x from the word they wait on and parse / fan out rows
    [0, n_x) only. The local fanout reads every row and takes the token index
    from the record. Off (falls back to the plain protocol) with atomic rail
    flags; ``.internode_only`` of the returned namespace tells the caller.

    ``gemm1_b_pf`` / ``gemm1_b_spread`` / ``gemm1_b_cm``: GMM1's weight stream
    (``_gemm1_body``'s b_pf / b_spread / b_cm); the defaults keep the original
    stream and kernel name.
    ``fanout_payload_rows`` > 0: a wave of the token-batch copy loads that many of its
    records before the group-base resolution instead of all of them, and loads
    the next one after each record's stores (bounds the payload registers;
    0 keeps the original copy and kernel name).
    Split rows: the largest power of two up to ``fanout_ctas_per_dest - 1`` of the
    fanout shards per destination copy remote-source rows; the other shards join
    local GMM1 after fan1.
    Two nodes: each rail QP posts its token segment in chunks (``DCT`` tokens, derived
    below), each followed by a progress value in the QP's ready word; fan2 copies
    contiguous token batches as their chunk lands (records read with system-coherent
    loads, at most 2 records per wave ahead) instead of after the whole dispatch.
    ``uncached_window``: the CCO windows bypass L2 (checked by the operator with
    ``window_bypasses_l2``), so in-kernel handoffs use the L1S protocol (``_l1s``).

    Single fused kernel: GMM1 writes h1 write-through and counts its jobs per
    physical tile group; the last job of a group stores the generation into
    ``h1_grp_sync`` so GEMM2 can start on that group.

    ``merge_small_source_tails`` defers local groups below 64 rows until final
    seal, where they may share an underfilled remote group.

    ``gemm1_xcd_n``: GMM1 jobs are claimed per XCD. XCD x owns the n-blocks
    [GNB*x/8, GNB*(x+1)/8) of every ready group and walks them group by group
    on its own claim head, so each W1 stripe is read by one XCD and the groups
    of an expert that run together reuse it from that XCD's L2. A CTA whose
    XCD has no job left claims from the next XCDs' heads.
    Only the job order changes: every job runs once, as before.

    ``arena_ptr`` is the base of the one registered two-kernel window.
    ``stage2_window_offset`` locates the logical :class:`Stage2ArenaLayout`
    inside that same window.  The launcher performs exactly one GPU launch.
    """

    # The tune table's split_local column selects one of two GMM1 paths and its switches.
    # Split: count and group local-source fan1 rows separately from remote-source
    # fan2 rows. Sealer phase 1 seals local groups after eight local_eos values,
    # using h1 base 0; phase 2 seals remote groups after all comm_eos values.
    # Full groups enqueue during fanout, and each sealer phase publishes its tails.
    # h1_local_eos orders local sealing before final permutation and remote sealing.
    # fan2_shards (split): only fanout_shard < fan2_shards handles fan2, using that token
    # stride. Other fan CTAs enter local GMM1 after fan1, using rail wait time for compute.
    # lazy_pad: phase 1 publishes h1_local_eos without padding local tail rows;
    # phase 2 pads them. GMM1 reads A only through bounds-checked tile_row_input.
    # Before padding, these entries contain valid initial/previous-generation row
    # IDs. Stage2 discards their h1 values using INVALID_SOURCE and zero weights,
    # both installed before Stage1 completes.
    # extra_consumers: tickets 1..COMPUTE_FIRST-1, except the finisher, also enter
    # GMM1 after fanout. consumer_index remains a bijection over all consumers,
    # with extra consumers appended after the original range.
    # Without split: static_g0 fixes expert e's first group at physical group e,
    # tiles [e*G,e*G+G). Before launch_ready, each GPU initializer sets its map,
    # tile_expert, and map_ready, and starts tile_alloc at LE*G. Only overflow
    # groups are claimed remotely. Even a zero-row expert owns one fully padded
    # group with invalid sources. Seal tails in parallel over expert*SPL threads
    # using _seal_pad_par and _seal_perm(par=True).
    # Both paths write h1 by physical group and seal the inverse tile_src_of_dst
    # map for Stage2's indirect A reads. Rail posting CTAs (_POST_LO.._POST_HI)
    # post first and do not receive fanout tokens.
    split_local = bool(split_local)
    worker_blocks = WORKER_BLOCKS
    early_local_gmm = split_local
    # 16 of the 17/18 shards of the split rows tuned before fan2 sharding, 8 of 9.
    fan2_shards = (
        1 << (int(fanout_ctas_per_dest) - 1).bit_length() - 1 if split_local else 0
    )
    extra_consumers = split_local
    static_g0 = not split_local
    # Unsplit groups publish row counts only after their batch stores retire.
    # Reservation completion fixes the final row counts before consumers pad tails.
    # Metadata/payload writes use system write-through, so publication needs no
    # repeated L2 writeback; consumers acquire once per job to preserve weight reuse.
    # Keep constexpr guards outside runtime guards: FlyDSL rewrites them separately.
    tile_ready = lite_sync = not split_local
    # Ready queue: a group is enqueued as soon as it fills. Dispatch reports arriving
    # rows in batches; the atomic that reaches 32*G rows appends the physical group
    # ID to the destination's gmm1_ready_q. Sealer phases 1/2 append local/remote
    # tails. GMM1 consumers claim jobs after their own fanout, without waiting for
    # both h1_local_eos and h1_queue_eos. Arrival counts require write-through
    # payload and metadata, so fanout stores are always write-through.
    # Without split (static_g0), consumer 0 pads tail arrival counts after all
    # reservations complete. Whichever atomic fills GROUP_ROWS enqueues the group;
    # see _rq_pad_tails.
    # buffer_store cache_modifier, pre-gfx12 encoding: 1=sc0(GLC), 16=sc1(SCC), 2=nt(SLC).
    _WT_META = 17
    _WT_PAY = 19

    if not isinstance(layout, Stage1ArenaLayout):
        raise TypeError("layout must be Stage1ArenaLayout")
    HIDDEN = int(layout.hidden)
    A_DTYPE = layout.activation_dtype
    INTER = int(layout.inter)
    EXPERTS = int(layout.experts)
    WORLD = int(layout.world_size)
    GPUS_PER_NODE = int(layout.gpus_per_node)
    LOCAL_EXPERTS = int(layout.local_experts)
    TOPK = int(layout.topk)
    BM = int(layout.block_m)
    # Claim G = gemm1_tile_m // BM adjacent BM32 tiles per expert; Stage2 retains the BM32 ABI.
    G = int(layout.gemm1_tile_m) // BM
    GBM = int(layout.gemm1_tile_m)
    # CTA width: 8 waves (two per SIMD, <= 256 registers each; GMM1 gives each
    # wave a 32-column slice over all rows, see _gemm1_body).
    WAVES = 8
    THREADS = 64 * WAVES
    GROUP_ROWS = BM * G
    BN = int(layout.block_n)
    if (
        WORLD not in (16, 32, 64)
        or GPUS_PER_NODE not in (4, 8)
        or WORLD // GPUS_PER_NODE not in (2, 4, 8)
    ):
        raise ValueError(
            "Stage-1 transport requires 2, 4 or 8 logical nodes of 4 or 8 GPUs"
        )
    if GPUS_PER_NODE == 4 and not buffer_regions:
        raise NotImplementedError(
            "four-GPU logical nodes require separated CCO buffers"
        )
    lsa_peer_base = int(lsa_peer_base)
    if lsa_peer_base < 0 or lsa_peer_base % GPUS_PER_NODE:
        raise ValueError("LSA peer base must align to a logical GPU node")
    _rail = (
        _default_rail
        if (gda_peer_stride, gda_peer_lane) == (1, 0)
        else RailGda(
            peer_stride=gda_peer_stride,
            peer_lane=gda_peer_lane,
            rank=rank,
            physical_width=gda_physical_width,
        )
    )
    # Atomic rail flags (communication.ATOMIC_FLAGS): remote_chunk_ready and
    # remote_chunk_credit are raised by WINDOW_ADD.  Both are parity-plane words
    # with one poster that ends every generation at the same final value, so
    # each add is the step from the previous value (plane_flag_delta for the
    # plain words; the DCT progress steps in _rail_post).
    ATOMIC = _rail.atomic
    if HIDDEN < 1024 or HIDDEN % 512:
        raise ValueError("Stage-1 hidden must be >= 1024 and divisible by 512")
    if HIDDEN > 8192:
        raise ValueError(
            "Stage-1 hidden must be <= 8192: one thread copies each 1x32 group"
        )
    if INTER <= 0 or INTER % BK:
        raise ValueError(f"Stage-1 inter must be positive and divisible by {BK}")
    if EXPERTS <= 0 or EXPERTS % WORLD:
        raise ValueError("Stage-1 experts must be positive and divisible by EP size")
    if LOCAL_EXPERTS > 256:
        raise ValueError("Stage-1 requires experts/world_size <= 256")
    if not 1 <= TOPK <= 16:
        raise ValueError("Stage-1 topk must be in [1,16]")
    if BN != 256 or BM not in (32, 64, 128):
        raise ValueError("Stage-1 requires BN=256 and BM in (32, 64, 128)")
    if activation not in ("silu", "situv2", "swigluoai"):
        raise ValueError("Stage-1 activation must be silu, situv2 or swigluoai")
    if activation == "swigluoai" and (
        swiglu_limit is None or not float(swiglu_limit) > 0.0
    ):
        raise ValueError("Stage-1 swigluoai requires a positive swiglu_limit")
    situ_beta, situ_linear_beta = float(situ_beta), float(situ_linear_beta)
    if activation == "situv2" and any(
        not math.isfinite(v) or v <= 0 for v in (situ_beta, situ_linear_beta)
    ):
        raise ValueError("Stage-1 situv2 requires finite positive beta / linear_beta")
    if swiglu_limit is not None and (
        activation == "situv2" or not float(swiglu_limit) > 0.0
    ):
        raise ValueError(
            "Stage-1 swiglu_limit applies to silu or swigluoai and must be positive"
        )
    if activation == "swigluoai" and swiglu_limit is None:
        raise ValueError("Stage-1 swigluoai requires a positive swiglu_limit")
    # Keep the progress grid resident even when token capacity grows.
    MAX_TOKENS = int(layout.max_tokens)
    BOUNDED_RECV = layout.route_capacity < (
        layout.source_capacity * layout.max_routes_per_token_per_rank
    )
    COMPACT_INPUT = layout.input_capacity < layout.source_capacity
    COMM_CTAS = GPUS_PER_NODE
    PRODUCER_FIRST = COMM_CTAS
    PRODUCER_CTAS = min(128, MAX_TOKENS)
    ESSENTIAL_CTAS = PRODUCER_FIRST + PRODUCER_CTAS
    WARM_FIRST = max(ESSENTIAL_CTAS, GPUS_PER_NODE * fanout_ctas_per_dest)
    # Producers may rejoin GEMM; communication CTAs must retain their rail
    # credit/reclaim role until the protocol completes, otherwise progress stalls.
    COMPUTE_FIRST = min(8, ESSENTIAL_CTAS)
    INVALID_SOURCE = WORLD * MAX_TOKENS
    if not 1 <= MAX_TOKENS <= MAX_FUSED_TOKENS_PER_RANK:
        raise ValueError(
            f"Stage-1 max_tokens must be in [1, {MAX_FUSED_TOKENS_PER_RANK}]"
        )
    if fanout_ctas_per_dest < 1 or GPUS_PER_NODE * fanout_ctas_per_dest > worker_blocks:
        # Fanout may borrow waiting compute CTAs; the whole grid must stay resident.
        raise ValueError(
            "fanout_ctas_per_dest must satisfy 1 <= GPUS_PER_NODE*shards <= "
            f"{worker_blocks}"
        )
    if not 0 <= int(rank) < WORLD:
        raise ValueError(f"rank must be in [0, {WORLD})")
    rank = int(rank)
    local_rank = rank % GPUS_PER_NODE
    node = rank // GPUS_PER_NODE
    NODES = WORLD // GPUS_PER_NODE
    REMOTE_NODES = tuple(peer for peer in range(NODES) if peer != node)
    # Rotated rail order: node s posts its i-th transfer to s+1+i, so receiver r's
    # i-th arrival comes from r-1-i. Consuming in that order lets each receiver
    # start on the earliest-posted transfer instead of all receivers favoring node 0.
    SEND_ORDER = tuple((node + 1 + i) % NODES for i in range(NODES - 1))
    RECV_ORDER = tuple((node - 1 - i) % NODES for i in range(NODES - 1))
    stage2_window_offset = int(stage2_window_offset)
    # rail_soa layout shared by dispatch_staging[p] and remote_dispatch_rx[p].
    from .quant import rail_record_layout as _rail_record_layout

    REC_BYTES, REC_Q, REC_S, REC_I, REC_W = _rail_record_layout(HIDDEN, TOPK, A_DTYPE)
    # Each poster borrows the first fanout shard of a nonzero destination.
    # A fourth poster on a four-GPU node would steal dest0's first token
    # shard as well as T0's reserved shard, leaving those tokens unprocessed.
    RAIL_QPS = min(4, GPUS_PER_NODE - 1)
    # Assign fanout CTAs by (dest, shard). T0 handles CCO, credits, and sealing,
    # so it cannot also handle a dest0 shard; at least two shards are required.
    if fanout_ctas_per_dest < 2:
        raise ValueError(
            "fanout_ctas_per_dest must be >= 2 (T0 does not take a fanout shard)"
        )
    if stage2_window_offset < 0 or stage2_window_offset % 4096:
        raise ValueError(
            "stage2_window_offset must be non-negative and 4096-byte aligned"
        )

    wire = layout.wire
    record_bytes = wire.record_bytes
    F2S = int(fan2_shards)
    # With more than one remote node, fan2 takes the nodes in arrival order (see
    # the fan2 loop). With one remote node there is nothing to order.
    F2_DYN = NODES > 2
    if F2S and fanout_ctas_per_dest - 1 < F2S:
        raise ValueError("fan2_shards must be <= fanout_ctas_per_dest - 1")
    _FIN_TICKET = local_rank
    _XC = (
        [t for t in range(1, COMPUTE_FIRST) if t != _FIN_TICKET]
        if extra_consumers
        else []
    )
    # Ticket q+1 posts QP q; T0 does not post.
    _POST_LO, _POST_HI = 1, RAIL_QPS + 1
    # Phase 1 runs on fan ticket 8*_SEG1_SHARD + local_rank. dest0 shard IDs shift
    # down by one, and posting CTAs have no tokens, so shift those ranks one more
    # slot to place them outside the fan2 pool.
    _SEG1_SHARD = 1
    if F2S:
        _s1 = F2S + (1 if local_rank == 0 or _POST_LO <= local_rank < _POST_HI else 0)
        if _s1 < fanout_ctas_per_dest:
            _SEG1_SHARD = _s1
    if record_bytes < REC_BYTES:
        raise ValueError("rail record does not fit one dispatch_staging record slot")
    if int(layout.num_qp) < RAIL_QPS:
        raise ValueError("rail_qps must be <= num_qp")
    payload_dwords = wire.payload_bytes // 4
    scale_bytes = wire.scale_bytes
    scale_dwords = scale_bytes // 4
    dispatch_chunks = layout.dispatch_chunks
    # Token-batch copy width: _GB_NB=THREADS/TOPK tokens, at most one group
    # (see _route_gbatch).
    _GB_NB = min(THREADS // TOPK, GROUP_ROWS) // WAVES * WAVES
    # Fanout batch cap: a batch holds at most ceil(MAX_TOKENS / token stride)
    # tokens of one CTA; size _GB_NB to that (rounded to WAVES). Every record
    # slot loads a payload row (token 0 when empty), so G3 at mtpr 64 loaded
    # 96 rows for ~5 tokens. Smallest token stride of a fanout CTA:
    # fanout_ctas_per_dest, one less for dest 0 and for rail-posting dests
    # (fan_tstride), or F2S.
    _gb_stride = max(1, fanout_ctas_per_dest - 2)
    if F2S:
        _gb_stride = min(_gb_stride, F2S)
    _gb_need = -(-MAX_TOKENS // _gb_stride)
    _GB_NB = min(_GB_NB, -(-_gb_need // WAVES) * WAVES)
    # Chunked dispatch (two nodes): each rail QP posts its DCT_SEG-token segment in
    # DCT-token chunks, and the remote_chunk_ready words of the one dispatch chunk
    # carry (generation << 16) | k: k chunks of the QP's segment landed, and
    # DCT_FINAL once all did (see _rail_post); fan2 copies each chunk as it lands.
    # DCT is the largest power of two up to DCT_MAX that splits the QP segment at
    # least in two and is a whole number of fan2 batches. A segment that cannot be
    # split (MAX_TOKENS < 2 * RAIL_QPS * _GB_NB: up to 512 tokens at tile_group 4)
    # is a single fan2 batch per shard round, and the QPs post in parallel on one
    # NIC, so the segments land together: no copy can start early, and the
    # chunked copy would only add its system-coherent loads and per-batch polls
    # (+2% at 512 tokens). Fan2 batches below DCT_MIN tokens (topk > 4,
    # or tile groups below 128 rows) pay those per-batch costs on fewer rows each.
    # Both keep one transfer per QP (plain generations). DCT_MAX: chunks of 256
    # tokens keep the WQEs per doorbell low at 16384 tokens.
    DCT_MIN, DCT_MAX = 128, 256
    DCT_SEG = (MAX_TOKENS + RAIL_QPS - 1) // RAIL_QPS
    split_chunked64 = (
        128 <= DCT_SEG <= 256
        and NODES == 2
        and GPUS_PER_NODE == 8
        and split_local
        and TOPK <= 8
        and fanout_ctas_per_dest > RAIL_QPS
        and dispatch_chunks == 1
        # Below forces _GB_NB to 64: the token-batch payload staging needs a
        # whole group's rows (GROUP_ROWS = BM * G) to hold it (gemm1_tile_m 32 / G 1 has GROUP_ROWS 32 and
        # trips the "token batch fits group-sized payload staging" assert).
        and GROUP_ROWS >= 64
    )
    if split_chunked64:
        _GB_NB = DCT_MIN = 64
    # Chunked dispatch on unsplit two-node rows (host select_dispatch_split):
    # dispatch_split = (dct, nb, b1, b2, ...) -- fan2 batches of nb tokens, dct-token
    # chunks, and each QP posts its segment as [0, b1) [b1, b2) ... [bk, end) chunks,
    # every post's data followed by its cumulative ready word, so fan2 starts on the
    # small first posts while the NIC still sends the rest. Every post but the last
    # rings its own doorbell: an IMMEDIATE post behind a pending CALLER_ORDERED WQE
    # on the QP hangs.
    DCT_UB = ()
    if (
        dispatch_split
        and not split_local
        and NODES == 2
        and GPUS_PER_NODE == 8
        and dispatch_chunks == 1
        and int(dispatch_split[1]) <= _GB_NB
    ):
        DCT_MAX = int(dispatch_split[0])
        _GB_NB = DCT_MIN = int(dispatch_split[1])
        DCT_UB = tuple(int(x) for x in dispatch_split[2:])
    DCT_U0 = len(DCT_UB)
    DCT_FINAL = 0xFFFF
    DCT = 0
    if NODES == 2 and dispatch_chunks == 1 and _GB_NB >= DCT_MIN:
        _c = DCT_MAX
        while _c >= _GB_NB and (_c > DCT_SEG // 2 or _c % _GB_NB):
            _c //= 2
        if _c >= _GB_NB:
            DCT = _c
            # Whole chunks per QP; the last live QP may be partial.
            DCT_SEG = -(-DCT_SEG // DCT) * DCT
    if merge_small_source_tails and not (
        split_local and GBM == 96 and DCT == 128 and _GB_NB == 64
    ):
        raise ValueError("small source tail merge requires the BM96 chunked split path")
    fan2_qp_local = (
        fan2_qp_local
        and not DCT
        and not split_local
        and NODES == 2
        and dispatch_chunks == 1
        and gda_peer_stride == 1
        and fanout_ctas_per_dest > RAIL_QPS
        and layout.num_qp >= RAIL_QPS
    )
    # _rail_post defers every WQE of a QP to one doorbell: two per chunk plus the
    # final ready words. Keep them within half of mori's default 128-entry send
    # queue (slots are indexed modulo its depth with no free-slot check).
    DCT_WQES = 2 * (DCT_SEG // DCT) + -(-int(layout.num_qp) // RAIL_QPS) if DCT else 0
    # internode_only (see the docstring): ready words carry n_x in the low RM_SHIFT bits.
    RM = bool(internode_only) and not ATOMIC
    if remote_order and (split_local or NODES != 2 or buffer_regions):
        raise ValueError(
            "remote_order needs the unsplit two-node path without buffer regions"
        )
    if remote_order and (BM != 32 or not pad_skip):
        raise ValueError("remote_order needs 32-row tiles and pad_skip")
    RM_COMPACT = RM and bool(rm_compact) and NODES == 2 and not BOUNDED_RECV
    RM_SHIFT = 15
    if RM and MAX_TOKENS >= 1 << RM_SHIFT:
        raise ValueError("internode_only: max_tokens must be below 2**15")
    if RM and EXPERTS >= 1 << 15:
        raise ValueError("internode_only: experts must be below 2**15")
    if DCT_WQES > 64:
        raise ValueError(
            f"chunked dispatch posts {DCT_WQES} WQEs per QP before one doorbell "
            "(limit 64)"
        )
    max_route_tiles = layout.max_route_tiles
    max_tiles_per_expert = layout.max_tiles_per_expert
    GR_N = max_route_tiles // G + 1  # h1_grp_sync words per half (see layout)
    # Tickets that skip GMM1 (single kernel): they reach Stage2 first and can
    # plan the SDMA layout while the others run GMM1 (see single_kernel.py).
    _NC_BASE = [t for t in range(COMPUTE_FIRST) if t not in _XC]
    N_NONCOMPUTE = len(_NC_BASE)
    # GMM1 N width is arena.block_n (256).
    # Count jobs using GNB.
    GNB = (2 * INTER) // BN
    gemm1_xcd_n = bool(gemm1_xcd_n)
    if gemm1_xcd_n and GNB < 8:
        raise ValueError(f"gemm1_xcd_n needs at least 8 GMM1 n-blocks (got {GNB})")
    # gemm1_xcd_n: XCD x's claim head is gmm1_job_head word XN_HEAD + x.
    XN_HEAD = 24

    kh_tile = BK if A_DTYPE == "fp8" else BK // 2
    k_tiles_total = k_tiles_total_for(HIDDEN, BK)
    # Size LDS for GMM1's actual M tile, not the arena tile. With G>1, _gemm1_body
    # processes BM*G rows and needs BM*G*BN*4 accumulator bytes. Sizing for BM
    # silently writes out of bounds.
    _, _, _, lds_bytes = _bm_constants(GBM, BN, kh_tile, k_tiles_total)
    assert lds_bytes % 16 == 0
    NC_MBOX_DW = lds_bytes // 4  # Ready-queue job broadcast after all GEMM1 LDS.
    lds_alloc_bytes = lds_bytes + 16
    # remote_order: the job's GBM input rows in sorted order (_sort_group_rows).
    SORT_DW = lds_alloc_bytes // 4
    if remote_order:
        lds_alloc_bytes += GBM * 4
    # h1_output_q at mtpr > 4096 passes the i32 byte range: GMM1 then puts each
    # m-block's row offset into the 64-bit base (sizes <= 4096 keep the old ISA).
    H1_ROW_BASE = layout.region("h1_output_q").nbytes // layout.parity_depth >= 1 << 31
    INPUT_ROW_BASE = (
        layout.region("grouped_input_q").nbytes // layout.parity_depth >= 1 << 31
    )

    # A resident non-fanout CTA seals while T0 returns rail credits. The
    # existing sealer EOS acquire is unchanged; no credit or CQ owner moves.
    SEALER_SPARE = max(
        GPUS_PER_NODE * fanout_ctas_per_dest, ESSENTIAL_CTAS, COMPUTE_FIRST + 1
    )
    SEPARATE_SEALER = (
        G == 3
        and not split_local
        and local_rank == CCO_TICKET
        and worker_blocks - 1 > SEALER_SPARE
    )

    # Compile-time region helpers.  CCO offsets are relative to the physical
    # window; local addresses add arena_ptr at runtime.
    def off(name):
        return int(layout.region(name).offset)

    def plane(name):
        return _plane_bytes(layout, name)

    region_indices = {(stage, name): index for stage, name, index in buffer_regions}

    s2_parity_depth = int(stage2_layout.parity_depth)
    stage2_geometry = (
        int(stage2_layout.hidden),
        int(stage2_layout.topk),
        int(stage2_layout.max_tokens),
        int(stage2_layout.world_size),
        int(stage2_layout.gpus_per_node),
        int(stage2_layout.tile_n),
        int(stage2_layout.num_qp),
    )
    expected_stage2_geometry = (
        HIDDEN,
        TOPK,
        MAX_TOKENS,
        WORLD,
        GPUS_PER_NODE,
        BN,
        int(layout.num_qp),
    )
    if stage2_geometry != expected_stage2_geometry:
        raise ValueError(
            "Stage-1/Stage-2 arena geometry mismatch: "
            f"stage2={stage2_geometry}, expected={expected_stage2_geometry}"
        )
    if s2_parity_depth != 2:
        raise ValueError("Stage-2 metadata must be double buffered")

    def s2_off(name):
        return int(stage2_layout.region(name).offset)

    def s2_plane(name):
        region = stage2_layout.region(name)
        if not region.shape or region.shape[0] != s2_parity_depth:
            raise ValueError(f"Stage-2 region {name} is not parity indexed")
        return region.nbytes // s2_parity_depth

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, lds_alloc_bytes, 16]

    # Names include only compile-time parameters that vary by shape or tune table.
    # Fixed switches are omitted. split_local represents its associated switches:
    # early local GMM, fan2, lazy padding, and extra consumers, or parallel sealing
    # and static group 0.
    # In-kernel handoffs of uncached-window data: L1-only acquires, drain-only releases.
    L1S = uncached_window
    # SEAL_PAR: thread 0 polls all of a sealer's peer words (comm_eos x8,
    # node_mask_ready xNODES) with back-to-back relaxed loads and loops on their
    # minimum, instead of one spin per word (each a dependent system-load round
    # trip even when the word is already there). The acquire that follows each
    # group (_cta_acquire / fence_system_acquire) is unchanged. Needs the relaxed
    # spins (no L1S); with L1S the serial spins are kept.
    SEAL_PAR = not L1S
    # Entry: roles come from the workgroup id, and each CTA counts its own
    # launches in entry_count[block_id] (load + store, no shared atomic). Every
    # launch runs every block id exactly once, so all slots hold the same count
    # and generation = launches + 1. Grid == WORKER_BLOCKS <= CUs (checked on the
    # host) at one CTA per CU, so all role CTAs become resident; Stage2 already
    # uses block ids.
    assert worker_blocks == ENTRY_SLOTS
    if ATOMIC and layout.num_qp < RAIL_QPS:
        raise ValueError("atomic rail flags: QP post_qp's ready word is word post_qp")
    # PSK_TAG (pad_skip, G > 1, both paths): the sealer tags every
    # tile_src_of_dst entry j of an expert segment with min(max(real_tiles - j,
    # 0), G) in bits 28-30, so a unit's first entry carries its number of real
    # 32-row tiles; GEMM2 reads it with the tile map (stage2 PAD_SKIP_MAP, same
    # pad_skip). PAD_SKIP (unsplit): GEMM1 also skips jobs of groups without
    # real rows (ready-queue tag). The operator decides pad_skip once for both
    # kernels (select_pad_skip).
    PSK_TAG = bool(pad_skip) and G > 1
    PAD_SKIP = PSK_TAG and not split_local
    PSK_SHIFT = 28
    # PSK_BM32 (psk_bm32, unsplit): a group with one real tile runs the BM32
    # body on that tile (GEMM1 and GEMM2) and _seal_pad_par pads only tiles a
    # reader loads (one real tile: that tile; zero rows: none). The BM32 body
    # rebuilds its epilogue lane (gemm lane_remat): its hoisted lane offsets
    # were spilled next to the BM96 body and each reload's vmcnt(0) waited for
    # an h1 store (2 per BM32 job). Without it such a group runs the tile_group
    # body on padded tiles (padding rows have invalid sources).
    PSK_BM32 = PAD_SKIP and bool(psk_bm32)
    # A 96-row group with two real tiles runs GEMM1's 64-row body on them (the
    # third tile's h1 rows stay unwritten: their sources are invalid).
    PSK_BM64 = PSK_BM32 and G == 3
    # Full compile-time key: part of the fused kernel's key (single_kernel.py).
    kernel_key = (
        f"megamoe_stage1_{activation}"
        + (
            f"_b{str(situ_beta).replace('.', 'p')}_lb{str(situ_linear_beta).replace('.', 'p')}"
            if activation == "situv2" and (situ_beta, situ_linear_beta) != (1.0, 1.0)
            else ""
        )
        + ("_a8w4" if A_DTYPE == "fp8" else "")
        # Distinguish the restored M16 helper from prior M32 compiled handles.
        + ("_am16_tailpair" if A_DTYPE == "fp8" and GBM in (96, 128) else "")
        + (f"_ep{WORLD}_gpn{GPUS_PER_NODE}" if NODES != 2 else "")
        + (
            ""
            if swiglu_limit is None
            else f"_swl{float(swiglu_limit):g}".replace(".", "p")
        )
        + ("_independent_sealer" if SEPARATE_SEALER else "")
        + f"_r{rank}_h{HIDDEN}_i{INTER}_e{EXPERTS}_k{TOPK}"
        f"_mt{MAX_TOKENS}_rpc{layout.max_routes_per_token_per_rank}"
        + f"_cf{COMPUTE_FIRST}"
        + (f"_bm{BM}" if BM != 32 else "")
        + (f"_tg{G}" if G != 1 else "")
        + (f"_fos{fanout_ctas_per_dest}" if fanout_ctas_per_dest != 1 else "")
        + ("_slg" if split_local else "_nsl")
        + f"_w{WAVES}"
        + ("_g1xn" if gemm1_xcd_n else "")
        + ("_f2d" if F2_DYN else "")
        + ("_l1s" if L1S else "")
        + ("_psk" if PSK_TAG else "")
        + ("n" if PSK_TAG and not PSK_BM32 else "")
        + ("_g1b64" if PSK_BM64 else "")
        + ("_c1" if buffer_regions else "")
        + (
            f"_vl{gda_peer_stride}l{gda_peer_lane}b{lsa_peer_base}"
            if gda_peer_stride != 1
            else ""
        )
        + (f"_g1pf{gemm1_b_pf}" if gemm1_b_pf != GEMM1_B_PF_DEFAULT else "")
        + ("_g1sp" if gemm1_b_spread else "")
        + (f"_g1cm{gemm1_b_cm}" if gemm1_b_cm != GEMM1_B_CM_DEFAULT else "")
        + (f"_fpr{fanout_payload_rows}" if fanout_payload_rows else "")
        + (f"_dct{DCT}" if DCT else "")
        + (f"nb{_GB_NB}" if DCT and DCT_U0 else "")
        + ("_v" + "x".join(map(str, DCT_UB)) if DCT and DCT_U0 else "")
        + ("_mst" if merge_small_source_tails else "")
        + ("_f2qp" if fan2_qp_local else "")
        + ("_rm2c" if RM_COMPACT else "_rm2" if RM else "")
        + ("_ros" if remote_order else "")
        + ("_recv_status" if BOUNDED_RECV else "")
        # Compile rail CQ polling in CCQE mode.
        + ("_ccqe" if _rail_ccqe() else "") + ("_wadd" if ATOMIC else "")
    )
    # Readable part of the name: shape and the main switches (MegaMoEV2 style).
    kernel_tags = [
        activation,
        "a8w4" if A_DTYPE == "fp8" else "a4w4",
        f"ep{WORLD}" if NODES != 2 else "",
        f"h{HIDDEN}",
        f"i{INTER}",
        f"e{EXPERTS}",
        f"k{TOPK}",
        f"mt{MAX_TOKENS}",
        f"g1t{GBM}x{BN}x{BK}",
        "io" if RM else "",
        "l1s" if L1S else "",
        "wadd" if ATOMIC else "",
    ]

    # The body is a device function so the single fused kernel can inline it
    # ahead of stage2 with one shared LDS allocation (``lds_raw``).
    @flyc.jit
    def s1_body(
        dev_comm: fx.Int64,
        arena_win: fx.Int64,
        arena_ptr: fx.Int64,
        x_q: fx.Int64,
        input_scale: fx.Int64,
        route_weights: fx.Int64,
        topk_ids: fx.Int64,
        w1q: fx.Int64,
        w1scale: fx.Int64,
        ntokens: fx.Int32,
        lds_raw=None,
        shared_pre=None,
        warm_keys=0,
        remat_job_lane=False,
        return_rows=None,
        dispatch_rows=False,
        quarter=False,
        assigned_qp_wait=False,
        g1_ahead=False,
        tg3_short=False,
        hot_w2=False,
    ):
        if RM and dispatch_rows:
            raise ValueError("internode_only and dispatch_rows cannot both be enabled")
        # shared_pre (single kernel, fused shared experts "pre"): called as
        # shared_pre(lds_raw, generation) by every GMM1 compute CTA after its
        # protocol roles, before the ready-queue loop (shared_experts.py).
        # Single fused kernel (caller's LDS): Stage1 hands generation to Stage2.
        gen_lds = lds_raw is not None
        ktrace.range_push("S1 kernel")
        if const_expr(lds_raw is None):
            lds_raw = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        # cco_lsa_ptr(w, peer, off) = winBase + peer*(stride4G<<32) + off.
        # Each call reloads two window fields.
        # Cache the base and peer stride at entry; later peer addresses use integer arithmetic.
        if const_expr(not buffer_regions):
            arena_window = cco.Window(arena_win)
            # The window fields come from a flat load, so they land in VGPRs and
            # every buffer descriptor built on a peer address became a VGPR
            # rsrc that LLVM legalizes with a readfirstlane waterfall loop
            # (80 loops at TPR128, 286 at TPR1024; each also forced vmcnt(0)
            # before the record's first remote store). They are uniform.
            arena_lsa_base = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    fx.Int64(arena_window.lsa_ptr(fx.Int32(0), fx.Int64(0))).ir_value(),
                )
            )
            arena_lsa_stride = fx.Int64(
                rocdl.readfirstlane(
                    T.i64,
                    fx.Int64(
                        fx.Int64(arena_window.lsa_ptr(fx.Int32(1), fx.Int64(0)))
                        - arena_lsa_base
                    ).ir_value(),
                )
            )

        def persistent_addr(name):
            address = arena_ptr + fx.Int64(off(name))
            if const_expr(bool(buffer_regions)):
                address = region_local_address(
                    arena_ptr, region_indices[1, name], fx.Int64(0)
                )
            return address

        tx = fx.Int32(gpu.thread_id("x"))
        lane = tx & fx.Int32(63)
        wave = rocdl.readfirstlane(T.i32, tx // fx.Int32(64))

        # An entry ticket advances on the GPU on every replay. All CTAs in an
        # ordered launch receive tickets from one worker_blocks-sized epoch.
        # Reusing a captured Python generation would accept stale ready flags.
        ticket_ptr = fx.recast_iter(fx.Int64, lds_raw)
        ticket_view = fx.make_view(ticket_ptr, fx.make_layout(1, 1))
        if tx == fx.Int32(0):
            # Launch n of this block id reads n-1 and leaves n. The previous
            # launch's store is ordered before this load by the kernel
            # boundary (same stream); agent-scope monotonic accesses are
            # coherent across XCDs, so placement does not matter.
            bid = fx.Int64(fx.Int32(fx.block_idx.x))
            slot = persistent_addr("entry_count") + bid * fx.Int64(8)
            launches = fx.Int64(comm.load_i64_global_agent_relaxed(slot))
            comm.store_i64_global_system_relaxed(slot, launches + fx.Int64(1))
            # ticket = launches * worker_blocks + block id, so generation =
            # launches + 1 and ticket % worker_blocks = block id.
            ticket_lane = launches * fx.Int64(worker_blocks) + bid
            fx.ptr_store(Vec.from_elements([ticket_lane], fx.Int64), ticket_ptr)
        gpu.barrier()
        ticket64 = Vec(ticket_view.load())[0]
        # Derive generation on device from entry tickets because CUDA graph replay
        # freezes host arguments. Each CTA increments entry_count once; each forward
        # launches this kernel once with worker_blocks CTAs.
        generation = ticket64 // fx.Int64(worker_blocks) + fx.Int64(1)
        parity = fx.Int64(generation & fx.Int64(1))

        def local_addr(name):
            address = arena_ptr + fx.Int64(off(name)) + parity * fx.Int64(plane(name))
            if const_expr(bool(buffer_regions)):
                address = region_local_address(
                    arena_ptr, region_indices[1, name], parity
                )
            return address

        def window_off(name):
            offset = fx.Int64(off(name)) + parity * fx.Int64(plane(name))
            if const_expr(bool(buffer_regions)):
                offset = region_window_address(
                    arena_ptr, region_indices[1, name], parity
                )[1]
            return offset

        def window_handle(name):
            handle = arena_win
            if const_expr(bool(buffer_regions)):
                handle = region_window_address(
                    arena_ptr, region_indices[1, name], parity
                )[0]
            return handle

        def stage2_addr(name):
            address = (
                arena_ptr
                + fx.Int64(stage2_window_offset + s2_off(name))
                + parity * fx.Int64(s2_plane(name))
            )
            if const_expr(bool(buffer_regions)):
                address = region_local_address(
                    arena_ptr, region_indices[2, name], parity
                )
            return address

        error_addr = persistent_addr("error_count")

        # internode_only: the quant's two row counters (cross-node, node-local) and
        # the initializer's copy of the cross-node count sit at the start of
        # dispatch_staging's parity-1 plane (the records use parity 0 only).
        def _rm_ctr():
            address = (
                arena_ptr
                + fx.Int64(off("dispatch_staging"))
                + fx.Int64(plane("dispatch_staging"))
            )
            if const_expr(bool(buffer_regions)):
                address = region_local_address(
                    arena_ptr, region_indices[1, "dispatch_staging"], fx.Int64(1)
                )
            return address

        def _dct_thr(step):
            if const_expr(RM):
                return (generation << fx.Int64(RM_SHIFT + 16)) | (
                    fx.Int64(step) << fx.Int64(RM_SHIFT)
                )
            return (generation << fx.Int64(16)) | fx.Int64(step)

        def _dct_val(step, rows_val):
            if const_expr(RM):
                return _dct_thr(step) | fx.Int64(rows_val)
            return _dct_thr(step)

        def _rm_ready():
            # Ready-word threshold of this generation (final step when DCT; any n_x passes).
            if const_expr(DCT):
                return _dct_thr(DCT_FINAL)
            if const_expr(RM):
                return generation << fx.Int64(RM_SHIFT)
            return generation

        def _rm_rows(ready_value):
            return fx.Int32(fx.Int64(ready_value) & fx.Int64((1 << RM_SHIFT) - 1))

        def _mst_live():
            if const_expr(RM):
                return comm.load_i32_global_system_relaxed(_rm_ctr()) > fx.Int32(
                    (3 * MAX_TOKENS) // 4
                )
            return fx.Int32(1) == fx.Int32(1)

        def _rm_id(word):
            # Sign-extend the low half (the quant stores ids in [-1, 2**15)).
            lo = word & fx.Int32(0xFFFF)
            return (lo >= fx.Int32(0x8000)).select(lo - fx.Int32(0x10000), lo)

        # Arrival tickets, rather than block IDs, ensure every progress role is
        # among the first resident CTAs on an oversubscribed persistent grid.
        ticket = fx.Int32(ticket64 % fx.Int64(worker_blocks))
        is_initializer = ticket == fx.Int32(0)

        is_cco = ticket == fx.Int32(CCO_TICKET)

        ktrace.mark("S1 ticket", ticket)
        # spin_relaxed uses relaxed polling; the caller performs one acquire afterward.
        _pl32 = comm.load_i32_global_system_relaxed
        _spin = (
            comm.spin_until_ge_i64_system_l1
            if L1S
            else comm.spin_until_ge_i64_system_rx
        )
        # L1S (uncached windows): the acquire is invalidate_l1, which does not drop lines this CU
        # already holds (peer words a CTA may re-read use comm.load_i32_published); the
        # release only drains this wave's stores.
        _acquire_fence = comm.invalidate_l1 if L1S else comm.fence_system_acquire
        # A spin whose own thread issues the acquire fence right after
        # (explicit fence, or _cta_acquire with the spinner = thread 0 of wave 0)
        # polls relaxed and skips the spin's exit acquire (one inv / reload less).
        _spin_t0 = comm.spin_until_ge_i64_system_relaxed if not L1S else _spin
        _sleep_t0 = (
            comm.spin_until_ge_i64_sleep_relaxed
            if not L1S
            else comm.spin_until_ge_i64_sleep_rx
        )
        _release_fence = comm.publish_uncached if L1S else comm.fence_system_release

        def _min_poll(addrs):
            # All loads issue before the first wait (relaxed, no dependency).
            vals = [
                fx.Int64(comm.load_i64_global_system_relaxed(addrs[i]))
                for i in range_constexpr(len(addrs))
            ]
            cur = vals[0]
            for i in range_constexpr(1, len(addrs)):
                cur = (vals[i] < cur).select(vals[i], cur)
            return cur

        def _spin_all_par(addrs, expected):
            cur = _min_poll(addrs)
            while cur < fx.Int64(expected):
                cur = _min_poll(addrs)

        def _spin_all_ser(addrs, expected):
            for i in range_constexpr(len(addrs)):
                _spin_t0(addrs[i], expected)

        # Relaxed multi-word spin of thread 0; the caller issues the acquire.
        _spin_all_t0 = _spin_all_par if SEAL_PAR else _spin_all_ser

        def _cta_acquire():
            """Acquire for the whole CTA after polling: barrier, wave0 acquire, barrier.

            vL1D is shared per CU and L2 per XCD, so one buffer_inv covers the entire CTA
            instead of one per wave. The second barrier orders other waves' reads after
            invalidation. The first is needed where waves finish polling independently.
            """
            gpu.barrier()
            if wave == fx.Int32(0):
                _acquire_fence()
            gpu.barrier()

        def peer_local_addr(name, peer):
            # RX/credit/request arrays omit this node; their full allocation
            # stride includes all peers and both parities.
            peer_bytes = plane(name) // (NODES - 1)
            index = peer - int(peer > node)
            return local_addr(name) + fx.Int64(index * peer_bytes)

        def peer_window_off(name, peer):
            # A remote write indexes the destination's array by our node,
            # excluding that destination. The source's local index differs.
            peer_bytes = plane(name) // (NODES - 1)
            index = node - int(node > peer)
            return window_off(name) + fx.Int64(index * peer_bytes)

        def _peer_addr(dest, name):
            if const_expr(bool(buffer_regions)):
                if const_expr(lsa_peer_base != 0):
                    dest = dest + fx.Int32(lsa_peer_base)
                address = region_lsa_address(
                    arena_ptr, region_indices[1, name], parity, dest
                )
            else:
                address = (
                    arena_lsa_base
                    + fx.Int64(dest) * arena_lsa_stride
                    + fx.Int64(window_off(name))
                )
            return address

        def _rail_post(post_qp):
            """Post QP post_qp's token records from one wave using rail_soa.

            Issue one PUT for the segment, this QP's ready words, and one doorbell without
            waiting. Save the request in remote_chunk_request[post_qp] for later reaping.
            First wait for this QP's generation g-2 credit on the same parity.
            """
            for remote_index in range_constexpr(NODES - 1):
                remote_node = SEND_ORDER[remote_index]
                src_base = fx.Int64(off("dispatch_staging"))
                if const_expr(bool(buffer_regions)):
                    src_base = region_window_address(
                        arena_ptr, region_indices[1, "dispatch_staging"], fx.Int64(0)
                    )[1]
                if const_expr(  # noqa: SIM102
                    return_rows is not None and not dispatch_rows
                ):
                    if (post_qp == fx.Int32(RAIL_QPS - 1)) & (lane == fx.Int32(0)):
                        comm.store_i64_global_system_relaxed(
                            arena_ptr + src_base + fx.Int64(MAX_TOKENS * REC_BYTES),
                            (generation << fx.Int64(10)) | fx.Int64(return_rows),
                        )
                comm.fence_system_release()
                ktrace.range_push(
                    "wait:s1 post credit", fx.Int32(remote_node * RAIL_QPS) + post_qp
                )
                if lane == fx.Int32(0):
                    for cchunk in range(
                        fx.Int32(0), fx.Int32(dispatch_chunks), fx.Int32(1)
                    ):
                        _spin(
                            peer_local_addr("remote_chunk_credit", remote_node)
                            + fx.Int64(cchunk * fx.Int32(layout.num_qp) + post_qp)
                            * fx.Int64(8),
                            generation - fx.Int64(2),
                        )
                ktrace.range_pop()
                ktrace.range_push(
                    "S1 data post", fx.Int32(remote_node * RAIL_QPS) + post_qp
                )
                rows = fx.Int32(DCT_SEG)
                rm_total = ntokens
                if const_expr(RM):
                    # The quant kernel (previous launch on this stream) wrote
                    # this call's exact cross-node row count into ctr[0].
                    rm_total = fx.Int32(comm.load_i32_global_system_relaxed(_rm_ctr()))
                    rows = (rm_total + fx.Int32(RAIL_QPS - 1)) // fx.Int32(RAIL_QPS)
                    if const_expr(DCT):
                        rows = (
                            (rows + fx.Int32(DCT - 1)) // fx.Int32(DCT) * fx.Int32(DCT)
                        )
                r0 = post_qp * rows
                left = (
                    rm_total
                    if const_expr(RM)
                    else (return_rows if const_expr(dispatch_rows) else ntokens)
                ) - r0
                left = (left > fx.Int32(0)).select(left, fx.Int32(0))
                nr = (left < rows).select(left, rows)
                if const_expr(ATOMIC):
                    ready_off = peer_window_off("remote_chunk_ready", remote_node)
                    # Atomic flags add (new value - previous value) to each ready
                    # word. Every word of this parity plane ends a generation at its
                    # final value, so generation g starts from what g - 2 left:
                    # g - 2, or ((g - 2) << 16) | DCT_FINAL with DCT (0 before g 2).
                    a_gen = fx.Int64(generation)
                    a_final = (
                        (a_gen << fx.Int64(16)) | fx.Int64(DCT_FINAL) if DCT else a_gen
                    )
                    a_prev = (a_gen < fx.Int64(2)).select(
                        fx.Int64(0),
                        (
                            ((a_gen - fx.Int64(2)) << fx.Int64(16))
                            | fx.Int64(DCT_FINAL)
                            if DCT
                            else a_gen - fx.Int64(2)
                        ),
                    )
                if const_expr(DCT and DCT_U0 and not ATOMIC):
                    # dispatch_split posts: DCT_UB chunk boundaries (see DCT_UB).
                    nch = (nr + fx.Int32(DCT - 1)) // fx.Int32(DCT)
                    _ub = (0,) + DCT_UB
                    for pc in range_constexpr(len(_ub)):
                        u_a = fx.Int32(_ub[pc])
                        u_b = fx.Int32(_ub[pc + 1]) if pc + 1 < len(_ub) else nch
                        u_a = (u_a < nch).select(u_a, nch)
                        u_b = (u_b < nch).select(u_b, nch)
                        if u_b > u_a:
                            dc0 = r0 + u_a * fx.Int32(DCT)
                            dcn = nr - u_a * fx.Int32(DCT)
                            pcn = (u_b - u_a) * fx.Int32(DCT)
                            dcn = (dcn < pcn).select(dcn, pcn)
                            _rail.put(
                                dev_comm,
                                post_qp,
                                fx.Int32(remote_node),
                                window_handle("remote_dispatch_rx"),
                                peer_window_off("remote_dispatch_rx", remote_node)
                                + fx.Int64(dc0 * fx.Int32(REC_BYTES)),
                                window_handle("dispatch_staging"),
                                src_base + fx.Int64(dc0 * fx.Int32(REC_BYTES)),
                                fx.Int64(dcn * fx.Int32(REC_BYTES)),
                                aggregate=(pc == len(_ub) - 1),
                            )
                            _rail.put_value(
                                dev_comm,
                                post_qp,
                                fx.Int32(remote_node),
                                window_handle("remote_chunk_ready"),
                                peer_window_off("remote_chunk_ready", remote_node)
                                + fx.Int64(post_qp) * fx.Int64(8),
                                _dct_val(u_b, rm_total),
                                aggregate=(pc == len(_ub) - 1),
                            )
                elif const_expr(DCT):
                    # Chunk by chunk, each with its progress value right behind
                    # its data on this QP (RC: in order), one doorbell below.
                    nch = (nr + fx.Int32(DCT - 1)) // fx.Int32(DCT)
                    for dc in range(fx.Int32(0), nch, fx.Int32(1)):
                        dc0 = r0 + dc * fx.Int32(DCT)
                        dcn = nr - dc * fx.Int32(DCT)
                        dcn = (dcn < fx.Int32(DCT)).select(dcn, fx.Int32(DCT))
                        if const_expr(ATOMIC):
                            # The chunk's PUT carries its progress add: chunk 0
                            # lifts the word from a_prev, later chunks by one.
                            _rail.put(
                                dev_comm,
                                post_qp,
                                fx.Int32(remote_node),
                                window_handle("remote_dispatch_rx"),
                                peer_window_off("remote_dispatch_rx", remote_node)
                                + fx.Int64(dc0 * fx.Int32(REC_BYTES)),
                                window_handle("dispatch_staging"),
                                src_base + fx.Int64(dc0 * fx.Int32(REC_BYTES)),
                                fx.Int64(dcn * fx.Int32(REC_BYTES)),
                                aggregate=True,
                                signal=(
                                    window_handle("remote_chunk_ready"),
                                    ready_off + fx.Int64(post_qp) * fx.Int64(8),
                                    (dc == fx.Int32(0)).select(
                                        ((a_gen << fx.Int64(16)) | fx.Int64(1))
                                        - a_prev,
                                        fx.Int64(1),
                                    ),
                                ),
                            )
                        else:
                            _rail.put(
                                dev_comm,
                                post_qp,
                                fx.Int32(remote_node),
                                window_handle("remote_dispatch_rx"),
                                peer_window_off("remote_dispatch_rx", remote_node)
                                + fx.Int64(dc0 * fx.Int32(REC_BYTES)),
                                window_handle("dispatch_staging"),
                                src_base + fx.Int64(dc0 * fx.Int32(REC_BYTES)),
                                fx.Int64(dcn * fx.Int32(REC_BYTES)),
                                aggregate=True,
                            )
                            _rail.put_value(
                                dev_comm,
                                post_qp,
                                fx.Int32(remote_node),
                                window_handle("remote_chunk_ready"),
                                peer_window_off("remote_chunk_ready", remote_node)
                                + fx.Int64(post_qp) * fx.Int64(8),
                                _dct_val(dc + fx.Int32(1), rm_total),
                                aggregate=True,
                            )
                    if const_expr(ATOMIC):
                        # Word post_qp's final add (zero bytes, behind the chunks).
                        _rail.add_flag(
                            dev_comm,
                            post_qp,
                            fx.Int32(remote_node),
                            window_handle("remote_chunk_ready"),
                            ready_off + fx.Int64(post_qp) * fx.Int64(8),
                            a_final
                            - (nch > fx.Int32(0)).select(
                                (a_gen << fx.Int64(16)) | fx.Int64(nch), a_prev
                            ),
                            aggregate=True,
                        )
                elif const_expr(ATOMIC):
                    # The data PUT (zero bytes when this QP has no rows) carries
                    # ready word post_qp's add and rings its own doorbell.
                    _rail.put(
                        dev_comm,
                        post_qp,
                        fx.Int32(remote_node),
                        window_handle("remote_dispatch_rx"),
                        peer_window_off("remote_dispatch_rx", remote_node)
                        + fx.Int64(r0 * fx.Int32(REC_BYTES)),
                        window_handle("dispatch_staging"),
                        src_base + fx.Int64(r0 * fx.Int32(REC_BYTES)),
                        fx.Int64(nr * fx.Int32(REC_BYTES)),
                        aggregate=False,
                        signal=(
                            window_handle("remote_chunk_ready"),
                            ready_off + fx.Int64(post_qp) * fx.Int64(8),
                            a_final - a_prev,
                        ),
                    )
                else:
                    if nr > fx.Int32(0):
                        # The segment's PUT rings its own doorbell (aggregate=False)
                        # instead of waiting for the ready-word post and the flush
                        # (each GDA call is 3-8 us), so the NIC starts on the data
                        # earlier. The ready words still follow it on the same QP and
                        # are released by the flush.
                        send_bytes = nr * fx.Int32(REC_BYTES)
                        if const_expr(return_rows is not None and not dispatch_rows):
                            send_bytes = send_bytes + (
                                post_qp == fx.Int32(RAIL_QPS - 1)
                            ).select(fx.Int32(8), fx.Int32(0))
                        _rail.put(
                            dev_comm,
                            post_qp,
                            fx.Int32(remote_node),
                            window_handle("remote_dispatch_rx"),
                            peer_window_off("remote_dispatch_rx", remote_node)
                            + fx.Int64(r0 * fx.Int32(REC_BYTES)),
                            window_handle("dispatch_staging"),
                            src_base + fx.Int64(r0 * fx.Int32(REC_BYTES)),
                            fx.Int64(send_bytes),
                            aggregate=False,
                        )
                # Consumers wait only for chunk 0's num_qp ready words. Each QP publishes at
                # least one ready word after its ordered data writes, so all data has arrived.
                # Ready words w = post_qp + k*RAIL_QPS: a runtime offset keeps one
                # put_value body per k (testing post_qp == w % RAIL_QPS for every w
                # inlined num_qp bodies, ~3k instructions at TPR128, of which
                # only num_qp/RAIL_QPS run). Atomic flags: word post_qp (k = 0) got
                # its add above; the others follow as zero-byte adds.
                for k in range_constexpr(
                    1 if ATOMIC else 0, (layout.num_qp + RAIL_QPS - 1) // RAIL_QPS
                ):
                    w = post_qp + fx.Int32(k * RAIL_QPS)
                    if w < fx.Int32(layout.num_qp):
                        if const_expr(ATOMIC):
                            _rail.add_flag(
                                dev_comm,
                                post_qp,
                                fx.Int32(remote_node),
                                window_handle("remote_chunk_ready"),
                                ready_off + fx.Int64(w) * fx.Int64(8),
                                a_final - a_prev,
                                aggregate=True,
                            )
                        else:
                            _rail.put_value(
                                dev_comm,
                                post_qp,
                                fx.Int32(remote_node),
                                window_handle("remote_chunk_ready"),
                                peer_window_off("remote_chunk_ready", remote_node)
                                + fx.Int64(w) * fx.Int64(8),
                                (
                                    _dct_val(DCT_FINAL, rm_total)
                                    if DCT
                                    else (
                                        (generation << fx.Int64(RM_SHIFT))
                                        | fx.Int64(rm_total)
                                        if RM
                                        else (
                                            (generation << fx.Int64(10))
                                            | fx.Int64(return_rows)
                                            if dispatch_rows
                                            else generation
                                        )
                                    )
                                ),
                                aggregate=True,
                            )
                request = _rail.flush_async(dev_comm, post_qp, fx.Int32(remote_node))
                if lane == fx.Int32(0):
                    comm.store_i64_global_system(
                        peer_local_addr("remote_chunk_request", remote_node)
                        + fx.Int64(post_qp) * fx.Int64(8),
                        request,
                    )
                ktrace.range_pop()

        # Role arrival counters remain host-readable through the CCO window's local_ptr
        # even if the kernel hangs. Write them directly into the arena so the host can
        # poll after launch without synchronizing and identify roles with no arriving CTA.

        pn_self = (ticket >= fx.Int32(_POST_LO)) & (ticket < fx.Int32(_POST_HI))
        if pn_self & (wave == fx.Int32(0)):
            _rail_post(ticket - fx.Int32(_POST_LO))

        # Owner initializes only counters/metadata.  Payload and generation
        # arrays are overwrite-before-publish and never need a hot-path memset.
        if is_initializer:
            if const_expr(dispatch_rows):  # noqa: SIM102
                if (tx >= return_rows) & (tx < fx.Int32(MAX_TOKENS)):
                    buffer_ops.buffer_store(
                        fx.Int32(0),
                        buffer_ops.create_buffer_resource_from_addr(
                            stage2_addr("node_dest_slot_mask")
                        ),
                        fx.Int32(node * MAX_TOKENS) + tx,
                    )
            expert_count = buffer_ops.create_buffer_resource_from_addr(
                local_addr("expert_count")
            )
            for item in range(tx, LOCAL_EXPERTS * (2 if split_local else 1), THREADS):
                buffer_ops.buffer_store(fx.Int32(0), expert_count, item)
            consumed = buffer_ops.create_buffer_resource_from_addr(
                local_addr("remote_chunk_consumed")
            )
            shard_done = buffer_ops.create_buffer_resource_from_addr(
                local_addr("fanout_shard_done")
            )
            if tx < fx.Int32(GPUS_PER_NODE * (2 if split_local else 1)):
                buffer_ops.buffer_store(fx.Int32(0), shard_done, tx)
            for item in range(
                tx,
                fx.Int32((NODES - 1) * dispatch_chunks * layout.num_qp),
                fx.Int32(THREADS),
            ):
                buffer_ops.buffer_store(fx.Int32(0), consumed, item)
            if tx == fx.Int32(0):
                buffer_ops.buffer_store(
                    fx.Int32(0),
                    buffer_ops.create_buffer_resource_from_addr(
                        local_addr("tile_alloc")
                    ),
                    fx.Int32(0),
                )
                if const_expr(BOUNDED_RECV):
                    buffer_ops.buffer_store(
                        fx.Int32(0),
                        buffer_ops.create_buffer_resource_from_addr(
                            local_addr("recv_overflow")
                        ),
                        fx.Int32(0),
                    )
                    buffer_ops.buffer_store(
                        fx.Int32(0),
                        buffer_ops.create_buffer_resource_from_addr(
                            persistent_addr("forward_status")
                        ),
                        fx.Int32(0),
                    )
                    buffer_ops.buffer_store(
                        fx.Int32(0),
                        buffer_ops.create_buffer_resource_from_addr(
                            local_addr("recv_route_count")
                        ),
                        fx.Int32(0),
                    )
                if const_expr(COMPACT_INPUT):
                    buffer_ops.buffer_store(
                        fx.Int32(0),
                        buffer_ops.create_buffer_resource_from_addr(
                            local_addr("grouped_input_alloc")
                        ),
                        fx.Int32(0),
                    )
                if const_expr(early_local_gmm):
                    _jh_res = buffer_ops.create_buffer_resource_from_addr(
                        local_addr("gmm1_job_head")
                    )
                    buffer_ops.buffer_store(fx.Int32(0), _jh_res, fx.Int32(0))
                    buffer_ops.buffer_store(fx.Int32(0), _jh_res, fx.Int32(16))
                    # word 8: ready queue write head; word 9: consumer job claim head.
                    buffer_ops.buffer_store(fx.Int32(0), _jh_res, fx.Int32(8))
                    buffer_ops.buffer_store(fx.Int32(0), _jh_res, fx.Int32(9))
                    if const_expr(gemm1_xcd_n):
                        for _xn_w in range_constexpr(XN_HEAD, XN_HEAD + 8):
                            buffer_ops.buffer_store(
                                fx.Int32(0), _jh_res, fx.Int32(_xn_w)
                            )
                if ntokens != fx.Int32(MAX_TOKENS):
                    comm.atomic_add_system(error_addr, fx.Int32(1))
            if const_expr(static_g0):
                # Static group 0: tx0 just cleared tile_alloc in this thread; now set it to LE*G.
                if tx == fx.Int32(0):
                    buffer_ops.buffer_store(
                        fx.Int32(LOCAL_EXPERTS * G),
                        buffer_ops.create_buffer_resource_from_addr(
                            local_addr("tile_alloc")
                        ),
                        fx.Int32(0),
                    )
                sg_map = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("expert_tile_map")
                )
                sg_te = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_expert")
                )
                for sg_i in range(tx, fx.Int32(LOCAL_EXPERTS * G), fx.Int32(THREADS)):
                    sg_e = sg_i // fx.Int32(G)
                    sg_m = (
                        sg_e * fx.Int32(max_tiles_per_expert)
                        + sg_i
                        - sg_e * fx.Int32(G)
                    )
                    buffer_ops.buffer_store(sg_i, sg_map, sg_m)
                    buffer_ops.buffer_store(sg_e, sg_te, sg_i)
                    comm.store_i64_global_relaxed(
                        local_addr("expert_tile_map_ready")
                        + fx.Int64(sg_m) * fx.Int64(8),
                        fx.Int64(generation),
                    )
                if const_expr(tile_ready):
                    # Clear group arrival and reservation counts before publishing launch_ready.
                    # Words 0..7 count this rank's completed fan CTAs by destination; word 16 counts
                    # sources. Also initialize the static groups' expert IDs.
                    tr_done = buffer_ops.create_buffer_resource_from_addr(
                        local_addr("tile_row_done")
                    )
                    for tr_i in range(tx, fx.Int32(max_route_tiles), fx.Int32(THREADS)):
                        buffer_ops.buffer_store(fx.Int32(0), tr_done, tr_i)
                    if tx < fx.Int32(32):
                        buffer_ops.buffer_store(
                            fx.Int32(0),
                            buffer_ops.create_buffer_resource_from_addr(
                                local_addr("gmm1_job_head")
                            ),
                            tx,
                        )
                    if const_expr(G > 1):
                        for tr_e in range(
                            tx, fx.Int32(LOCAL_EXPERTS), fx.Int32(THREADS)
                        ):
                            buffer_ops.buffer_store(
                                tr_e,
                                buffer_ops.create_buffer_resource_from_addr(
                                    local_addr("tile_expert_group")
                                ),
                                tr_e,
                            )
            if const_expr(not tile_ready):
                # Clear group arrivals before launch_ready; dispatch waits for it before atomics.
                rq_done = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_row_done")
                )
                for rq_i in range(tx, fx.Int32(max_route_tiles), fx.Int32(THREADS)):
                    buffer_ops.buffer_store(fx.Int32(0), rq_done, rq_i)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            if tx == fx.Int32(0):
                _release_fence()
                # pub_relaxed: one fence publishes all clears, avoiding an L2 writeback per gate store.
                _pub_st = comm.store_i64_global_system_relaxed
                _pub_st(
                    persistent_addr("epoch_gate"),
                    generation,
                )
                _pub_st(local_addr("launch_ready"), generation)
        else:
            ktrace.range_push("wait:s1 epoch gate")
            if tx == fx.Int32(0):
                _spin_t0(
                    persistent_addr("epoch_gate"),
                    generation,
                )
            _cta_acquire()
            ktrace.range_pop()
        # T0 (CCO): per remote node, wait for its rail segment (one ready word per QP),
        # then parse the received records' expert IDs into node_dest_slot_mask for Stage2.
        if is_cco:
            # One wave per QP; the extra waves repeat a QP's waits (reads only).
            qp = wave % fx.Int32(layout.num_qp)

            for remote_index in range_constexpr(NODES - 1):
                remote_node = RECV_ORDER[remote_index]
                # credit_async waits here for the peer's generation g-2 consumption credit,
                # just before overwriting the same remote_dispatch_rx parity plane.
                # Do not wait at kernel exit, which would require all peer fan2 work to finish.
                ktrace.range_push("wait:s1 rx credit", fx.Int32(remote_node))
                if lane == fx.Int32(0):
                    for cchunk in range(
                        fx.Int32(0), fx.Int32(dispatch_chunks), fx.Int32(1)
                    ):
                        _spin(
                            peer_local_addr("remote_chunk_credit", remote_node)
                            + fx.Int64(cchunk * fx.Int32(layout.num_qp) + qp)
                            * fx.Int64(8),
                            generation - fx.Int64(2),
                        )
                ktrace.range_pop()
                # rail_soa reads contiguous [q|scale|ids|weights|pad] records, REC bytes/token,
                # written by rail_record_quant into dispatch_staging's registered parity-0 plane.
                # Each QP sends one contiguous token segment: one PUT, one ready word, and one
                # doorbell. Reap requests at the final credit phase. WQE posting has a fixed
                # cost independent of size, so avoid separate PUTs by field.
                # The source is single-buffered: complete this PUT at kernel exit before the
                # next quantization. Tickets 1..RAIL_QPS post QPs before the epoch gate; T0 does not.
                comm.fence_system_release()

                # After posting all transfers, wait for the batch with one acquire fence.
                # rail_soa publishes only chunk 0 ready words.
                if const_expr(RM):
                    for zt in range(tx, ntokens, fx.Int32(THREADS)):
                        buffer_ops.buffer_store(
                            fx.Int32(0),
                            buffer_ops.create_buffer_resource_from_addr(
                                stage2_addr("node_dest_slot_mask")
                            ),
                            fx.Int32(remote_node * MAX_TOKENS) + zt,
                        )
                ktrace.range_push("wait:s1 rail ready", fx.Int32(remote_node))
                if lane == fx.Int32(0):
                    _spin(
                        peer_local_addr("remote_chunk_ready", remote_node)
                        + fx.Int64(qp) * fx.Int64(8),
                        (
                            _rm_ready()
                            if (DCT or RM)
                            else (
                                generation << fx.Int64(10)
                                if dispatch_rows
                                else generation
                            )
                        ),
                    )
                if const_expr(RM):
                    fx.rocdl.s_waitcnt(vmcnt=0)
                _cta_acquire()
                ktrace.range_pop()
                ktrace.range_push("S1 metadata parse", fx.Int32(remote_node))
                rx_all = buffer_ops.create_buffer_resource_from_addr(
                    peer_local_addr("remote_dispatch_rx", remote_node)
                )
                parse_rows = ntokens
                if const_expr(RM):
                    parse_rows = _rm_rows(
                        comm.load_i64_global_system_relaxed(
                            peer_local_addr("remote_chunk_ready", remote_node)
                            + fx.Int64(qp) * fx.Int64(8)
                        )
                    )
                # agent: the 256-thread CCO CTA parses all remote tokens with a strided loop.
                # Capacities above THREADS must process more than the first 256 records.
                if const_expr(dispatch_rows):
                    parse_rows = fx.Int32(
                        comm.load_i64_global_system_relaxed(
                            peer_local_addr("remote_chunk_ready", remote_node)
                        )
                    ) & fx.Int32(1023)
                    if (tx >= parse_rows) & (tx < fx.Int32(MAX_TOKENS)):
                        buffer_ops.buffer_store(
                            fx.Int32(0),
                            buffer_ops.create_buffer_resource_from_addr(
                                stage2_addr("node_dest_slot_mask")
                            ),
                            fx.Int32(remote_node * MAX_TOKENS) + tx,
                        )
                for token in range(tx, parse_rows, fx.Int32(THREADS)):
                    remote_slot_mask = fx.Int32(0)
                    # Token IDs vary by lane, but descriptors must be scalar. Per-token descriptors
                    # generate readfirstlane waterfall loops (up to 64 iterations per load).
                    # Use one RX descriptor with lane-specific offsets.
                    record_dword = token * fx.Int32(REC_BYTES // 4) + fx.Int32(
                        REC_I // 4
                    )
                    mask_token = token
                    for slot in range_constexpr(TOPK):
                        expert = buffer_ops.buffer_load(
                            rx_all,
                            record_dword + fx.Int32(slot),
                            vec_width=1,
                            dtype=T.i32,
                        )
                        if const_expr(RM and not RM_COMPACT and slot == 0):
                            mask_token = fx.Int32(expert).shrui(fx.Int32(16))
                        if const_expr(RM):
                            expert = _rm_id(fx.Int32(expert))
                        valid = (expert >= fx.Int32(0)) & (expert < fx.Int32(EXPERTS))
                        owner = valid.select(
                            expert // fx.Int32(LOCAL_EXPERTS),
                            fx.Int32(0),
                        )
                        on_node = valid & (
                            (owner // fx.Int32(GPUS_PER_NODE)) == fx.Int32(node)
                        )
                        remote_slot_mask = on_node.select(
                            remote_slot_mask | (fx.Int32(1) << fx.Int32(slot)),
                            remote_slot_mask,
                        )
                    buffer_ops.buffer_store(
                        remote_slot_mask,
                        buffer_ops.create_buffer_resource_from_addr(
                            stage2_addr("node_dest_slot_mask")
                        ),
                        fx.Int32(remote_node * MAX_TOKENS) + mask_token,
                    )
                # EOS on this rank's expert tiles does not join T0's mask
                # parser. Publish all lanes' mask writes before the sealer
                # hands the tables to concurrently executing Stage2 CTAs.
                fx.rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tx == fx.Int32(0):
                    comm.store_i64_global_system(
                        local_addr("node_mask_ready")
                        + fx.Int64((remote_node - int(remote_node > node) + 1) * 8),
                        generation,
                    )
                ktrace.range_pop()
        # Split fanout CTAs cover the eight node-local destinations. Each writes
        # both its local source rank and the aligned remote source rank directly
        # into destination expert tiles; there is no rank inbox/sort.
        is_finisher = ticket == fx.Int32(local_rank)

        is_sealer = (
            (ticket == fx.Int32(SEALER_SPARE)) if SEPARATE_SEALER else is_finisher
        )

        def _tr_resv_signal(dest, cnt):
            """Publish tile_ready after P2 completes for this rank's last fan CTA to dest."""
            tr_prev = fx.Int32(
                comm.atomic_add_agent(
                    local_addr("gmm1_job_head") + fx.Int64(dest) * fx.Int64(4),
                    fx.Int32(1),
                )
            )
            if tr_prev + fx.Int32(1) == cnt:
                comm.atomic_add_agent(
                    local_addr("gmm1_job_head") + fx.Int64(dest) * fx.Int64(4),
                    fx.Int32(0) - cnt,
                )
                comm.atomic_add_system(
                    _peer_addr(dest, "gmm1_job_head") + fx.Int64(16 * 4), fx.Int32(1)
                )

        def _rq_push(dest, pg):
            """Append physical group pg to dest's ready queue after its data is visible.
            dest=None selects this GPU.
            """
            rq_h = (
                local_addr("gmm1_job_head")
                if dest is None
                else _peer_addr(dest, "gmm1_job_head")
            )
            rq_b = (
                local_addr("gmm1_ready_q")
                if dest is None
                else _peer_addr(dest, "gmm1_ready_q")
            )
            rq_q = fx.Int32(comm.atomic_add_system(rq_h + fx.Int64(8 * 4), fx.Int32(1)))
            comm.store_i64_global_system_relaxed(
                rq_b + fx.Int64(rq_q) * fx.Int64(8),
                (fx.Int64(generation) << fx.Int64(32)) | fx.Int64(pg),
            )

        def _rq_entry(addr, valid):
            # Terminal claims may exceed physical queue capacity, especially
            # with few N blocks. Clamp the address and mask the generation:
            # adjacent arena data must never be accepted as a ready group.
            value = fx.Int64(comm.load_i64_global_system_relaxed(addr))
            return valid.select(value, fx.Int64(0))

        def _rq_seal_tails(EO, deferred=False):
            """Enqueue each expert's partial tail group for EO=0 (local) or EO=LE (remote).
            Dispatch already enqueued full groups. The caller has acquired all arrivals
            for this segment, so counts are final.
            """
            if tx < fx.Int32(LOCAL_EXPERTS):
                rq_c = buffer_ops.buffer_load(
                    buffer_ops.create_buffer_resource_from_addr(
                        local_addr("expert_count")
                    ),
                    tx + fx.Int32(EO),
                    vec_width=1,
                    dtype=T.i32,
                )
                publish = rq_c % fx.Int32(GROUP_ROWS) != fx.Int32(0)
                if const_expr(merge_small_source_tails and EO == 0):
                    mst_on = _mst_live()
                    if const_expr(deferred):
                        publish = publish & mst_on & (rq_c < fx.Int32(64))
                    else:
                        publish = publish & ((~mst_on) | (rq_c >= fx.Int32(64)))
                if publish:
                    rq_mi = (tx + fx.Int32(EO)) * fx.Int32(max_tiles_per_expert) + (
                        rq_c // fx.Int32(GROUP_ROWS)
                    ) * fx.Int32(G)
                    ktrace.range_push("wait:s1 tail map ready", rq_mi)
                    _spin_t0(
                        local_addr("expert_tile_map_ready")
                        + fx.Int64(rq_mi) * fx.Int64(8),
                        generation,
                    )
                    ktrace.range_pop()
                    comm.fence_system_acquire()
                    rq_pg = buffer_ops.buffer_load(
                        buffer_ops.create_buffer_resource_from_addr(
                            local_addr("expert_tile_map")
                        ),
                        rq_mi,
                        vec_width=1,
                        dtype=T.i32,
                    ) // fx.Int32(G)
                    _rq_push(None, rq_pg)

        def _row_arrivals(word):
            # remote_order: bits 16-31 of a group's arrival word count its
            # remote-source rows (Stage2 orders the units by them).
            word = fx.Int32(word)
            return word & fx.Int32(0xFFFF) if remote_order else word

        def _rq_pad_tails():
            """Complete tail groups' arrival counts (no split_local, consumer 0 only).
            Without split, expert_count is final once all source fan CTAs finish P2.
            Consumer 0 adds missing rows to each tail group's arrival count, including
            the fully padded static_g0 group for zero-row experts. Padding and real
            arrivals update the same word; the atomic reaching GROUP_ROWS enqueues it.
            The sealer later fills tile_row_* tails. GMM1 uses bounds-checked tile_row_input;
            Stage2 discards padded h1 values through INVALID_SOURCE and zero weights.
            """
            if ticket == fx.Int32(COMPUTE_FIRST):
                ktrace.range_push("wait:s1 pad fan done")
                if tx == fx.Int32(0):
                    pd_rf = fx.Int32(
                        _pl32(local_addr("gmm1_job_head") + fx.Int64(16 * 4))
                    )
                    while pd_rf < fx.Int32(GPUS_PER_NODE):
                        _mlir_rocdl.s_sleep(127)
                        pd_rf = fx.Int32(
                            _pl32(local_addr("gmm1_job_head") + fx.Int64(16 * 4))
                        )
                _cta_acquire()
                ktrace.range_pop()
                ktrace.range_push("S1 tail padding")
                for pd_e in range(tx, fx.Int32(LOCAL_EXPERTS), fx.Int32(THREADS)):
                    pd_c = buffer_ops.buffer_load(
                        buffer_ops.create_buffer_resource_from_addr(
                            local_addr("expert_count")
                        ),
                        pd_e,
                        vec_width=1,
                        dtype=T.i32,
                    )
                    pd_k = pd_c // fx.Int32(GROUP_ROWS)
                    pd_r = pd_c - pd_k * fx.Int32(GROUP_ROWS)
                    if (pd_r != fx.Int32(0)) | (pd_c == fx.Int32(0)):
                        pd_ph = pd_e * fx.Int32(G)
                        if pd_k != fx.Int32(0):
                            pd_mi = pd_e * fx.Int32(
                                max_tiles_per_expert
                            ) + pd_k * fx.Int32(G)
                            ktrace.range_push("wait:s1 tail map ready", pd_mi)
                            _spin_t0(
                                local_addr("expert_tile_map_ready")
                                + fx.Int64(pd_mi) * fx.Int64(8),
                                generation,
                            )
                            ktrace.range_pop()
                            comm.fence_system_acquire()
                            pd_ph = buffer_ops.buffer_load(
                                buffer_ops.create_buffer_resource_from_addr(
                                    local_addr("expert_tile_map")
                                ),
                                pd_mi,
                                vec_width=1,
                                dtype=T.i32,
                            )
                        pd_add = fx.Int32(GROUP_ROWS) - pd_r
                        if const_expr(quarter):  # noqa: SIM102
                            if pd_r <= fx.Int32(16):
                                comm.store_i32_global_system_relaxed(
                                    local_addr("tile_row_source")
                                    + fx.Int64(pd_ph * fx.Int32(BM) + fx.Int32(16))
                                    * fx.Int64(4),
                                    fx.Int32(INVALID_SOURCE),
                                )
                        if const_expr(  # noqa: SIM102
                            (dispatch_rows or RM)
                            and PSK_BM32
                            and G >= 2
                            and not remote_order
                        ):
                            # A later real xGMI arrival publishes a bare group id. Preserve
                            # the final short-group tag in the spare word cleared at
                            # launch, not in the head word used by the arrival counter.
                            if (pd_r > fx.Int32(0)) & (
                                pd_r <= fx.Int32(BM * (G - 1 if PSK_BM64 else 1))
                            ):
                                comm.store_i32_global_system_relaxed(
                                    local_addr("tile_row_done")
                                    + fx.Int64(pd_ph + fx.Int32(1)) * fx.Int64(4),
                                    fx.Int32(G)
                                    - (pd_r + fx.Int32(BM - 1)) // fx.Int32(BM),
                                )
                        if const_expr(remote_order):  # noqa: SIM102
                            # GEMM1 sorts the group's real rows (_sort_group_rows):
                            # bits 8+ of the spare word hold their count, visible
                            # before the group can be enqueued.
                            if pd_r > fx.Int32(0):
                                pd_word = pd_r << fx.Int32(8)
                                if const_expr(
                                    (dispatch_rows or RM) and PSK_BM32 and G >= 2
                                ):
                                    if const_expr(PSK_BM64):
                                        pd_word = pd_word | (
                                            fx.Int32(G)
                                            - (pd_r + fx.Int32(BM - 1)) // fx.Int32(BM)
                                        )
                                    else:
                                        pd_word = pd_word | (
                                            pd_r <= fx.Int32(BM)
                                        ).select(fx.Int32(G - 1), fx.Int32(0))
                                comm.store_i32_global_system_relaxed(
                                    local_addr("tile_row_done")
                                    + fx.Int64(pd_ph + fx.Int32(1)) * fx.Int64(4),
                                    pd_word,
                                )
                                fx.rocdl.s_waitcnt(vmcnt=0)
                        pd_old = _row_arrivals(
                            comm.atomic_add_system(
                                local_addr("tile_row_done")
                                + fx.Int64(pd_ph) * fx.Int64(4),
                                pd_add,
                            )
                        )
                        if pd_old + pd_add == fx.Int32(GROUP_ROWS):
                            pd_pg = pd_ph // fx.Int32(G)
                            if const_expr(PAD_SKIP):
                                # Padding-only 32-row tiles of this tail group
                                # (G for a zero-row expert's static group).
                                pd_real = (pd_r + fx.Int32(BM - 1)) // fx.Int32(BM)
                                pd_pg = pd_pg | (
                                    (fx.Int32(G) - pd_real) << fx.Int32(PSK_SHIFT)
                                )
                            _rq_push(None, pd_pg)
                ktrace.range_pop()

        def _alloc_tiles_for(count):
            """Return an expert's allocated tile count, rounded up to a multiple of G."""
            n = (count + fx.Int32(BM - 1)) // fx.Int32(BM)
            if const_expr(G > 1):
                n = ((n + fx.Int32(G - 1)) // fx.Int32(G)) * fx.Int32(G)
            if const_expr(static_g0):
                n = (n < fx.Int32(G)).select(fx.Int32(G), n)
            return n

        def _claim_tile_group(dest, map_index, local_expert, map_ready):
            """Claim G adjacent physical tiles, publish G map slots, and return the base.

            tile_alloc always increments by G, so bases are G-aligned. GMM1 can therefore
            treat [base,base+G) as one BM*G-row m_block. Later logical tiles in the group
            wait for map_ready in the else branch, as non-first rows did previously.
            """
            base = fx.Int32(
                comm.atomic_add_system(_peer_addr(dest, "tile_alloc"), fx.Int32(G))
            )
            if base >= fx.Int32(max_route_tiles - G + 1):
                comm.atomic_add_system(error_addr, fx.Int32(1))
                # llvm.intr_trap's noreturn CFG changes normal-path VGPR/scratch
                # allocation on gfx950. The shared s_trap 2 helper preserves
                # those resources while aborting before any map or payload store.
                _device_trap()
            map_res = buffer_ops.create_buffer_resource_from_addr(
                _peer_addr(dest, "expert_tile_map")
            )
            expert_res = buffer_ops.create_buffer_resource_from_addr(
                _peer_addr(dest, "tile_expert")
            )
            for j in range_constexpr(G):
                phys = base + fx.Int32(j)
                buffer_ops.buffer_store(
                    phys, map_res, map_index + fx.Int32(j), cache_modifier=_WT_META
                )
                buffer_ops.buffer_store(
                    local_expert, expert_res, phys, cache_modifier=_WT_META
                )
            if const_expr(G > 1):
                # local_expert is relative to the local/remote segment; GMM1 uses it for weights.
                buffer_ops.buffer_store(
                    local_expert,
                    buffer_ops.create_buffer_resource_from_addr(
                        _peer_addr(dest, "tile_expert_group")
                    ),
                    base // fx.Int32(G),
                    cache_modifier=_WT_META,
                )
            # These stores are write-through; completion makes them peer-visible without an L2 writeback.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            for j in range_constexpr(G):
                # claim_relaxed: one fence already publishes map/tile_expert; G release stores
                # would each trigger a full L2 writeback.
                comm.store_i64_global_system_relaxed(
                    map_ready + fx.Int64(j * 8), generation
                )
            return base

        # route_gbatch follows MegaMoEv2 emit_dispatch_group. Each CTA batches
        # _GB_NB=THREADS/TOPK tokens, one (token, slot) per thread. LDS atomics assign
        # batch-local positions; one system atomic per (dest, expert) reserves a
        # contiguous row segment. Its owner claims any group head in that segment.
        # Per-record routing spent most of its time at s_barrier waiting for a
        # serial chain: 16 mask loads, the A1 atomic, and A2 map_ready.
        # There are four barriers per batch; no final barrier is needed. Next-batch
        # P0/P1 writes only CNT/HIT, whose P2/P3 readers precede this batch's P3 barrier.
        # P4 reads ROW, which next-batch P3 overwrites only after three barriers.
        # Limit batch tokens by THREADS//TOPK and GROUP_ROWS, so an expert crosses at
        # most one group head. Round to a multiple of WAVES for even P3 record assignment.
        # When TOPK does not divide THREADS, the last THREADS-_GB_LANES threads skip P1.
        _GB_LANES = _GB_NB * TOPK
        # Dword distance from IDs to weights within a record (after record alignment).
        _GB_WDW_REC = (REC_W - REC_I) // 4
        # Arrival tickets have already been read into registers. Reuse one
        # dword of the reserved 16-dword prefix for the batch acceptance vote.
        _GB_ACCEPT = 4
        _GB_CNT = 16
        _GB_BASE = _GB_CNT + LOCAL_EXPERTS
        _GB_HIT = _GB_BASE + LOCAL_EXPERTS
        _GB_PH = _GB_HIT + _GB_NB
        # meta_opt caches (group ID, physical base) for groups this CTA claimed in P2.
        # Parsing can then avoid remote map lookups.
        _GB_OWN = _GB_PH + 2 * LOCAL_EXPERTS
        _GB_OWNB = _GB_OWN + LOCAL_EXPERTS
        _GB_UNITS = payload_dwords // 4
        _GB_IT = (_GB_UNITS + 63) // 64
        # Records a wave copies per batch, and how many it loads before its first
        # store (4 * _GB_IT payload VGPRs each): fanout_payload_rows, else 3.
        _GB_RW = _GB_NB // WAVES
        _GB_AHEAD = min(fanout_payload_rows or 3, _GB_RW)
        # The chunked fan2 copy (two nodes) runs one batch per landed
        # chunk with the batch-loop state live; unbounded, its payload loads
        # push that state to scratch. It loads at most 2 records ahead.
        _DCT_AHEAD = min(_GB_AHEAD, 2)
        assert _GB_NB >= WAVES and _GB_NB % WAVES == 0 and _GB_LANES <= THREADS
        assert (
            LOCAL_EXPERTS + _GB_NB <= THREADS
        ), "P0 clears HIT with threads [LE, LE+_GB_NB)"
        assert _GB_NB <= GROUP_ROWS, "token batch fits group-sized payload staging"
        assert payload_dwords % 4 == 0
        assert (
            layout.region("grouped_input_scale").nbytes // layout.parity_depth
            == int(layout.input_capacity) * scale_bytes
        ), "input scales must fit the grouped_input_scale region"

        def _gb_ptr(idx):
            return fx.add_offset(fx.recast_iter(fx.Int32, lds_raw), idx * fx.Int32(4))

        def _gb_ld(idx):
            return Vec(fx.make_view(_gb_ptr(idx), fx.make_layout(1, 1)).load())[0]

        def _gb_st(idx, value):
            fx.ptr_store(Vec.from_elements([value], fx.Int32), _gb_ptr(idx))

        def _peer_map_load(dest, index):
            """Slot ``index`` of GPU ``dest``'s expert_tile_map, read sc0 sc1 (system).

            The slots of one expert are adjacent, and a hot expert's groups are
            resolved over several batches and forwards, so this CU can hold the
            slot's line from an earlier read. A plain load after the L1S spin's
            ``buffer_inv sc0`` can return that stale line (last forward's group
            base: rows and arrivals land in the wrong group, which may then never
            reach GROUP_ROWS). sc0 sc1 is the system-scope load encoding on
            gfx950 and does not hit a stale L1/L2 copy.
            """
            return comm.load_i32_published(_peer_addr(dest, "expert_tile_map"), index)

        def _route_gbatch(
            rs,
            tok0,
            tstride,
            dest,
            src_base,
            emit_masks=False,
            remote=False,
            resv_last=None,
            resv_n=None,
            rd_cm=None,
            ahead=_GB_AHEAD,
            segment_end=None,
            row_end=None,
        ):
            # rs describes REC_BYTES-byte AoS records; batch token IDs are tok0+r*tstride.
            # row_end: rows [row_end, MAX_TOKENS) are not records of this forward
            # (internode_only remote plane: rows past n_x); None = ntokens.
            # internode_only: record rows are not token indices; the token (for the
            # Stage2 source and the local mask) is ids word 0's high half.
            # Payload rows (grouped_input / tile_row_input) stay per record row.
            # rd_cm: cache modifier of the record loads (None: the default policy).
            # ahead: payload records a wave loads before its stores (see P3).
            rd_kw = {} if rd_cm is None else {"cache_modifier": rd_cm}
            # In split_local, remote=True uses expert_count/map's [LE,2LE) half, counting
            # and grouping separately from local rows while sharing the same tile_alloc.
            _EO = LOCAL_EXPERTS if (split_local and remote) else 0
            # P0: clear batch counts and token hit flags.
            if tx < fx.Int32(LOCAL_EXPERTS):
                _gb_st(fx.Int32(_GB_CNT) + tx, fx.Int32(0))
            if (tx >= fx.Int32(LOCAL_EXPERTS)) & (
                tx < fx.Int32(LOCAL_EXPERTS + _GB_NB)
            ):
                _gb_st(fx.Int32(_GB_HIT - LOCAL_EXPERTS) + tx, fx.Int32(0))
            gpu.barrier()
            # P1: one (token, slot) per thread; assign a batch-local position for hits on dest.
            r = tx // fx.Int32(TOPK)
            slot = tx % fx.Int32(TOPK)
            tok = tok0 + r * tstride
            end_row = (
                (ntokens if row_end is None else row_end)
                if segment_end is None
                else segment_end
            )
            dummy_row = fx.Int32(0) if segment_end is None else tok0
            live = tok < end_row
            if const_expr(_GB_LANES < THREADS):
                # Extra threads with r == _GB_NB point into the next batch and must be invalidated.
                live = live & (tx < fx.Int32(_GB_LANES))
            rec_dw = live.select(tok, dummy_row) * fx.Int32(REC_BYTES // 4)
            # ID dword base: REC_I within the record.
            # Weights follow by _GB_WDW_REC dwords; record IDs are padded to 16B.
            id0 = rec_dw + fx.Int32(REC_I // 4)
            expert = buffer_ops.buffer_load(
                rs, id0 + slot, vec_width=1, dtype=T.i32, **rd_kw
            )
            tsrc = tok
            if const_expr(RM):
                if const_expr(not (RM_COMPACT and remote)):
                    tsrc = fx.Int32(expert).shrui(fx.Int32(16))
                expert = _rm_id(fx.Int32(expert))
            lo = (fx.Int32(node * GPUS_PER_NODE) + dest) * fx.Int32(LOCAL_EXPERTS)
            hit = live & (expert >= lo) & (expert < lo + fx.Int32(LOCAL_EXPERTS))
            le = hit.select(expert - lo, fx.Int32(0))
            intra = fx.Int32(0)
            if hit:
                intra = fx.Int32(
                    _atomic_add_wg(
                        fx.Int64(fx.ptrtoint(_gb_ptr(fx.Int32(_GB_CNT) + le))),
                        fx.Int32(1),
                    )
                )
                _gb_st(fx.Int32(_GB_HIT) + r, fx.Int32(1))
            if const_expr(emit_masks):  # noqa: SIM102
                # Retain the original producer loop's Stage2 local-plane mask, once per token
                # with identical semantics. dest0 shards collectively cover all tokens.
                # The dest0 shard join publishes these writes for the single
                # kernel; the two-kernel path also has a stream boundary.
                if (dest == fx.Int32(0)) & (slot == fx.Int32(0)) & live:
                    m_lslot = fx.Int32(0)
                    m_err = fx.Int32(0)
                    for s2 in range_constexpr(TOPK):
                        ex = buffer_ops.buffer_load(
                            rs, id0 + fx.Int32(s2), vec_width=1, dtype=T.i32
                        )
                        if const_expr(RM):
                            ex = _rm_id(fx.Int32(ex))
                        ok = (ex >= fx.Int32(0)) & (ex < fx.Int32(EXPERTS))
                        owner = ok.select(ex // fx.Int32(LOCAL_EXPERTS), fx.Int32(0))
                        loc = ok & ((owner // fx.Int32(GPUS_PER_NODE)) == node)
                        m_lslot = loc.select(m_lslot | fx.Int32(1 << s2), m_lslot)
                        m_err = ok.select(m_err, m_err + fx.Int32(1))
                    if m_err != fx.Int32(0):
                        comm.atomic_add_system(error_addr, m_err)
                    buffer_ops.buffer_store(
                        m_lslot,
                        buffer_ops.create_buffer_resource_from_addr(
                            stage2_addr("node_dest_slot_mask")
                        ),
                        fx.Int32(node * MAX_TOKENS) + tsrc,
                    )
            gpu.barrier()
            if const_expr(BOUNDED_RECV):
                # Reserve all routes in this batch before any tile or payload
                # write. The atomic serializes concurrent source CTAs at the
                # destination, so accepted batches can never exceed the arena.
                if tx == fx.Int32(0):
                    batch_routes = fx.Int32(0)
                    for ex in range_constexpr(LOCAL_EXPERTS):
                        batch_routes += _gb_ld(fx.Int32(_GB_CNT + ex))
                    prev_routes = fx.Int32(
                        comm.atomic_add_system(
                            _peer_addr(dest, "recv_route_count"), batch_routes
                        )
                    )
                    accepted = prev_routes + batch_routes <= fx.Int32(
                        layout.route_capacity
                    )
                    _gb_st(
                        fx.Int32(_GB_ACCEPT),
                        accepted.select(fx.Int32(1), fx.Int32(0)),
                    )
                    if prev_routes + batch_routes > fx.Int32(layout.route_capacity):
                        comm.atomic_add_system(error_addr, fx.Int32(1))
                        # Keep the protocol alive: rejected batches allocate no
                        # rows or payload slots. Stage2 propagates the error and
                        # the stream reports failure after every peer has drained.
                        comm.atomic_add_system(
                            _peer_addr(dest, "recv_overflow"), fx.Int32(1)
                        )
                gpu.barrier()
                accepted = _gb_ld(fx.Int32(_GB_ACCEPT)) != fx.Int32(0)
                hit = hit & accepted
                # Each count is consumed by the same thread in P2. Each HIT
                # word is consumed by the same thread for compact allocation;
                # P2's existing barrier publishes both clears before P3.
                if tx < fx.Int32(LOCAL_EXPERTS):
                    count = _gb_ld(fx.Int32(_GB_CNT) + tx)
                    _gb_st(
                        fx.Int32(_GB_CNT) + tx,
                        accepted.select(count, fx.Int32(0)),
                    )
                if tx < fx.Int32(_GB_NB):
                    token_hit = _gb_ld(fx.Int32(_GB_HIT) + tx)
                    _gb_st(
                        fx.Int32(_GB_HIT) + tx,
                        accepted.select(token_hit, fx.Int32(0)),
                    )
            if const_expr(COMPACT_INPUT):
                # A token may match several experts on this destination rank,
                # yet gets exactly one payload slot. Reuse the batch hit word
                # to carry slot+1 into metadata.
                # Keep the LDS load inside its thread bound; a DSL conjunction
                # may evaluate both operands before applying the predicate.
                if tx < fx.Int32(_GB_NB):  # noqa: SIM102
                    if _gb_ld(fx.Int32(_GB_HIT) + tx) != fx.Int32(0):
                        input_slot = fx.Int32(
                            comm.atomic_add_system(
                                _peer_addr(dest, "grouped_input_alloc"), fx.Int32(1)
                            )
                        )
                        if input_slot >= fx.Int32(layout.input_capacity):
                            comm.atomic_add_system(error_addr, fx.Int32(1))
                            _llvm_d.intr_trap()
                        _gb_st(fx.Int32(_GB_HIT) + tx, input_slot + fx.Int32(1))
                gpu.barrier()
            # P2: reserve one segment per expert with a system atomic. This thread claims
            # any group heads in its segment without waiting.
            if tx < fx.Int32(LOCAL_EXPERTS):
                n = _gb_ld(fx.Int32(_GB_CNT) + tx)
                if n > fx.Int32(0):
                    seg = fx.Int32(
                        comm.atomic_add_system(
                            _peer_addr(dest, "expert_count")
                            + fx.Int64(tx + fx.Int32(_EO)) * fx.Int64(4),
                            n,
                        )
                    )
                    _gb_st(fx.Int32(_GB_BASE) + tx, seg)
                    _gb_st(fx.Int32(_GB_OWN) + tx, fx.Int32(-1))
                    head = (
                        (seg + fx.Int32(GROUP_ROWS - 1)) // fx.Int32(GROUP_ROWS)
                    ) * fx.Int32(GROUP_ROWS)
                    if const_expr(static_g0):
                        head = (head == fx.Int32(0)).select(fx.Int32(GROUP_ROWS), head)
                    while head < seg + n:
                        m0 = (tx + fx.Int32(_EO)) * fx.Int32(
                            max_tiles_per_expert
                        ) + head // fx.Int32(BM)
                        own_base = _claim_tile_group(
                            dest,
                            m0,
                            tx,
                            _peer_addr(dest, "expert_tile_map_ready")
                            + fx.Int64(m0) * 8,
                        )
                        _gb_st(fx.Int32(_GB_OWN) + tx, head // fx.Int32(GROUP_ROWS))
                        _gb_st(fx.Int32(_GB_OWNB) + tx, own_base)
                        head += fx.Int32(GROUP_ROWS)
            gpu.barrier()
            if const_expr(tile_ready and resv_last is not None):  # noqa: SIM102
                # P2 system atomics completed before the barrier. No reservations follow fan2's last batch.
                if resv_last & (tx == fx.Int32(0)):
                    _tr_resv_signal(dest, resv_n)
            # P3: hit threads wait for map_ready and write metadata; each wave copies its records.

            def _load_rec(rr):
                prec = wave + fx.Int32(rr * WAVES)
                ptok = tok0 + prec * tstride
                ptok_c = (ptok < end_row).select(ptok, dummy_row)
                q0 = ptok_c * fx.Int32(REC_BYTES // 4) + fx.Int32(REC_Q // 4)
                vals = []
                for it in range_constexpr(_GB_IT):
                    d = (lane + fx.Int32(it * 64)) * fx.Int32(4)
                    dc = (d < fx.Int32(payload_dwords)).select(d, fx.Int32(0))
                    vals.append(
                        buffer_ops.buffer_load(
                            rs, q0 + dc, vec_width=4, dtype=T.i32, **rd_kw
                        )
                    )
                sv = buffer_ops.buffer_load(
                    rs,
                    ptok_c * fx.Int32(REC_BYTES // 4)
                    + fx.Int32(REC_S // 4)
                    + (lane < fx.Int32(scale_dwords)).select(lane, fx.Int32(0)),
                    vec_width=1,
                    dtype=T.i32,
                    **rd_kw,
                )
                return (prec, ptok, vals, sv)

            def _store_rec(rec):
                prec, ptok, vals, sv = rec
                if _gb_ld(fx.Int32(_GB_HIT) + prec) != fx.Int32(0):
                    input_row = src_base + ptok
                    if const_expr(COMPACT_INPUT):
                        input_row = _gb_ld(fx.Int32(_GB_HIT) + prec) - fx.Int32(1)
                    dst_payload = buffer_ops.create_buffer_resource_from_addr(
                        _peer_addr(dest, "grouped_input_q")
                        + fx.Int64(input_row) * fx.Int64(wire.payload_bytes),
                        num_records_bytes=wire.payload_bytes,
                    )
                    for it in range_constexpr(_GB_IT):
                        d = (lane + fx.Int32(it * 64)) * fx.Int32(4)
                        if d < fx.Int32(payload_dwords):
                            buffer_ops.buffer_store(
                                vals[it], dst_payload, d, cache_modifier=_WT_PAY
                            )
                    if lane < fx.Int32(scale_dwords):
                        buffer_ops.buffer_store(
                            sv,
                            buffer_ops.create_buffer_resource_from_addr(
                                _peer_addr(dest, "grouped_input_scale")
                                + fx.Int64(input_row) * fx.Int64(scale_bytes)
                            ),
                            lane,
                            cache_modifier=_WT_PAY,
                        )

            # The payload rows land at grouped_input_q[input_row], which P1
            # fixed: send them before the group-base resolution below so they
            # overlap its remote map spins (MegaMoEV2 sends its dedup row
            # before the counter atomics). Arrivals still follow vmcnt(0) +
            # barrier. Copy as a pipeline with `ahead` records loaded before
            # the first store: a record is ~(_GB_IT*4+1) VGPRs, and holding all
            # _GB_RW of them (16 at tile_group 4: ~460 VGPRs) spilled every
            # payload dword.
            _inflight = []
            for rr in range_constexpr(_GB_RW):
                _inflight.append(_load_rec(rr))
                if const_expr(len(_inflight) >= ahead):
                    _store_rec(_inflight.pop(0))
            for rec in _inflight:
                _store_rec(rec)
            # Resolve physical bases for at most two groups covered by [seg,seg+n).
            # P2 already claimed group heads, so this phase only waits, avoiding per-row
            # remote map reads. Two threads per expert resolve the first/last groups;
            # skip j=1 when both are the same. For groups this CTA claimed in P2, use
            # cached LDS bases; only other CTAs' groups require remote waits and reads.
            # This reduces worst-case serial remote round trips from four to two.
            if tx < fx.Int32(2 * LOCAL_EXPERTS):
                mo_e = tx % fx.Int32(LOCAL_EXPERTS)
                mo_j = tx // fx.Int32(LOCAL_EXPERTS)
                n = _gb_ld(fx.Int32(_GB_CNT) + mo_e)
                if n > fx.Int32(0):
                    seg = _gb_ld(fx.Int32(_GB_BASE) + mo_e)
                    g_first = seg // fx.Int32(GROUP_ROWS)
                    g_last = (seg + n - fx.Int32(1)) // fx.Int32(GROUP_ROWS)
                    gidx = (mo_j == fx.Int32(0)).select(g_first, g_last)
                    if (mo_j == fx.Int32(0)) | (g_last != g_first):
                        ph = fx.Int32(0)
                        # static_g0 fixes the first group's base at e*G, without remote map reads or waits.
                        sg_hit = gidx == fx.Int32(-1)
                        if const_expr(static_g0):
                            sg_hit = gidx == fx.Int32(0)
                        if _gb_ld(fx.Int32(_GB_OWN) + mo_e) == gidx:
                            ph = _gb_ld(fx.Int32(_GB_OWNB) + mo_e)
                        elif sg_hit:
                            ph = (mo_e + fx.Int32(_EO)) * fx.Int32(G)
                        else:
                            m = (mo_e + fx.Int32(_EO)) * fx.Int32(
                                max_tiles_per_expert
                            ) + gidx * fx.Int32(G)
                            ktrace.range_push("wait:s1 fan map ready", m)
                            _spin(
                                _peer_addr(dest, "expert_tile_map_ready")
                                + fx.Int64(m) * 8,
                                generation,
                            )
                            ktrace.range_pop()
                            ph = _peer_map_load(dest, m)
                        _gb_st(
                            mo_j * fx.Int32(LOCAL_EXPERTS) + fx.Int32(_GB_PH) + mo_e,
                            ph,
                        )
            gpu.barrier()
            grow = fx.Int32(-1)
            if hit:
                row_slot = _gb_ld(fx.Int32(_GB_BASE) + le) + intra
                g_row = row_slot // fx.Int32(GROUP_ROWS)
                g_0 = _gb_ld(fx.Int32(_GB_BASE) + le) // fx.Int32(GROUP_ROWS)
                pbase = (g_row == g_0).select(
                    _gb_ld(fx.Int32(_GB_PH) + le),
                    _gb_ld(fx.Int32(_GB_PH + LOCAL_EXPERTS) + le),
                )
                g_end = (
                    _gb_ld(fx.Int32(_GB_BASE) + le)
                    + _gb_ld(fx.Int32(_GB_CNT) + le)
                    - fx.Int32(1)
                ) // fx.Int32(GROUP_ROWS)
                # Middle groups (strictly between first and last) exist only when one
                # token repeats an exact expert ID (n > _GB_NB; normal top-k gives
                # n <= _GB_NB <= GROUP_ROWS, i.e. at most two groups). Their heads lie
                # inside [seg, seg+n), so this CTA's P2 thread claimed them itself:
                # write-through map stores + vmcnt(0) before the P2 barrier, so an
                # sc0 sc1 load here needs no map_ready wait.
                if (g_row > g_0) & (g_row < g_end):
                    pbase = _peer_map_load(
                        dest,
                        (le + fx.Int32(_EO)) * fx.Int32(max_tiles_per_expert)
                        + g_row * fx.Int32(G),
                    )
                grow = (pbase + (row_slot // fx.Int32(BM)) % fx.Int32(G)) * fx.Int32(
                    BM
                ) + row_slot % fx.Int32(BM)
                weight = buffer_ops.buffer_load(
                    rs,
                    id0 + fx.Int32(_GB_WDW_REC) + slot,
                    vec_width=1,
                    dtype=T.f32,
                    **rd_kw,
                )
                src = src_base + tsrc
                input_row = src_base + tok
                if const_expr(COMPACT_INPUT):
                    input_row = _gb_ld(fx.Int32(_GB_HIT) + r) - fx.Int32(1)
                buffer_ops.buffer_store(
                    input_row,
                    buffer_ops.create_buffer_resource_from_addr(
                        _peer_addr(dest, "tile_row_input")
                    ),
                    grow,
                    cache_modifier=_WT_META,
                )
                buffer_ops.buffer_store(
                    src | (slot << fx.Int32(24)),
                    buffer_ops.create_buffer_resource_from_addr(
                        _peer_addr(dest, "tile_row_source")
                    ),
                    grow,
                    cache_modifier=_WT_META,
                )
                buffer_ops.buffer_store(
                    weight,
                    buffer_ops.create_buffer_resource_from_addr(
                        _peer_addr(dest, "tile_row_weight")
                    ),
                    grow,
                    cache_modifier=_WT_META,
                )
            gpu.barrier()
            # Report group arrivals after all waves' remote metadata/payload stores complete.
            # [seg,seg+n) spans at most two groups for unique top-k IDs (_GB_PH holds
            # first/last); repeated IDs add middle groups, read from the map below.
            # The atomic that reaches GROUP_ROWS is responsible for enqueueing the group.
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            if tx < fx.Int32(LOCAL_EXPERTS):
                tr_n = _gb_ld(fx.Int32(_GB_CNT) + tx)
                if tr_n > fx.Int32(0):
                    tr_seg = _gb_ld(fx.Int32(_GB_BASE) + tx)
                    tr_g0 = tr_seg // fx.Int32(GROUP_ROWS)
                    tr_g1 = (tr_seg + tr_n - fx.Int32(1)) // fx.Int32(GROUP_ROWS)
                    tr_group = tr_g0
                    tr_remaining = tr_n
                    tr_amount = (tr_g0 + fx.Int32(1)) * fx.Int32(GROUP_ROWS) - tr_seg
                    while tr_remaining > fx.Int32(0):
                        tr_amount = (tr_amount < tr_remaining).select(
                            tr_amount, tr_remaining
                        )
                        tr_ph = (tr_group == tr_g0).select(
                            _gb_ld(fx.Int32(_GB_PH) + tx),
                            _gb_ld(fx.Int32(_GB_PH + LOCAL_EXPERTS) + tx),
                        )
                        if (tr_group > tr_g0) & (tr_group < tr_g1):
                            # Middle group: claimed in P2 by this same thread (see P3).
                            tr_ph = _peer_map_load(
                                dest,
                                (tx + fx.Int32(_EO)) * fx.Int32(max_tiles_per_expert)
                                + tr_group * fx.Int32(G),
                            )
                        tr_inc = tr_amount
                        if const_expr(remote_order and remote):
                            tr_inc = tr_amount * fx.Int32((1 << 16) + 1)
                        tr_old = _row_arrivals(
                            comm.atomic_add_system(
                                _peer_addr(dest, "tile_row_done")
                                + fx.Int64(tr_ph) * fx.Int64(4),
                                tr_inc,
                            )
                        )
                        if tr_old + tr_amount == fx.Int32(GROUP_ROWS):
                            _rq_push(dest, tr_ph // fx.Int32(G))
                        tr_remaining -= tr_amount
                        tr_amount = fx.Int32(GROUP_ROWS)
                        tr_group += fx.Int32(1)

        # early_local_gmm seals padding and group maps over expert*SPL threads instead
        # of serially per expert. Serial padding and map publication were both on
        # local GMM1's critical path.
        SPL = max(1, min(8, THREADS // max(1, LOCAL_EXPERTS)))

        def _seal_pad_par(EO):
            """Parallel _seal_pad for the non-split path (lite_sync, static_g0).
            Thread (e,l) handles rows l,l+SPL,... of each padded tile for expert e.
            The sealer has acquired all comm_eos values, so maps are published and
            per-tile map_ready polling is unnecessary.
            """
            expert_count = buffer_ops.create_buffer_resource_from_addr(
                local_addr("expert_count")
            )
            if tx < fx.Int32(LOCAL_EXPERTS * SPL):
                pe = tx // fx.Int32(SPL)
                pl = tx - pe * fx.Int32(SPL)
                count = buffer_ops.buffer_load(
                    expert_count, pe + fx.Int32(EO), vec_width=1, dtype=T.i32
                )
                alloc_tiles = _alloc_tiles_for(count)
                first_pad_tile = count // fx.Int32(BM)
                pad_end = alloc_tiles
                if const_expr(PSK_BM32):
                    # PAD_SKIP readers: a group with one real tile
                    # runs BM32 on it (GEMM1 tag G-1, GEMM2 nv 1) and skips the
                    # rest; a zero-row expert's static group is skipped whole.
                    pd_real = (count + fx.Int32(BM - 1)) // fx.Int32(BM)
                    pd_one = (pd_real - fx.Int32(1)) % fx.Int32(G) == fx.Int32(0)
                    pad_end = (count == fx.Int32(0)).select(
                        fx.Int32(0), pd_one.select(pd_real, alloc_tiles)
                    )
                elif const_expr(PAD_SKIP):
                    # A zero-row expert's static group is skipped whole.
                    pad_end = (count == fx.Int32(0)).select(fx.Int32(0), alloc_tiles)
                tile_map_res = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("expert_tile_map")
                )
                sources = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_row_source")
                )
                inputs = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_row_input")
                )
                weights = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_row_weight")
                )
                map_row0 = (pe + fx.Int32(EO)) * fx.Int32(max_tiles_per_expert)
                for pad_tile in range(first_pad_tile, pad_end, fx.Int32(1)):
                    map_index = map_row0 + pad_tile
                    physical = buffer_ops.buffer_load(
                        tile_map_res, map_index, vec_width=1, dtype=T.i32
                    )
                    head_physical = buffer_ops.buffer_load(
                        tile_map_res, map_row0, vec_width=1, dtype=T.i32
                    )
                    fallback_input = buffer_ops.buffer_load(
                        inputs, head_physical * fx.Int32(BM), vec_width=1, dtype=T.i32
                    )
                    # static_g0: a zero-row expert has no first row. Point padding at source row 0;
                    # its source is invalid, so the computed result is never consumed.
                    fallback_input = (count > fx.Int32(0)).select(
                        fallback_input, fx.Int32(0)
                    )
                    row_start = (pad_tile == first_pad_tile).select(
                        count % fx.Int32(BM), fx.Int32(0)
                    )
                    for row in range(row_start + pl, fx.Int32(BM), fx.Int32(SPL)):
                        dst = physical * fx.Int32(BM) + row
                        buffer_ops.buffer_store(fallback_input, inputs, dst)
                        buffer_ops.buffer_store(fx.Int32(INVALID_SOURCE), sources, dst)
                        buffer_ops.buffer_store(fx.Float32(0.0), weights, dst)

        def _fold_small_source_tails():
            """After both fan-outs seal, copy row descriptors, not input records.

            Peers wrote all of them and this CU may hold lines from the earlier
            seal phase: read them with comm.load_i32_published."""
            counts = buffer_ops.create_buffer_resource_from_addr(
                local_addr("expert_count")
            )
            mst_on = _mst_live()
            folded = fx.Int32(0)
            for stripe in range_constexpr((LOCAL_EXPERTS + WAVES - 1) // WAVES):
                expert = wave + fx.Int32(stripe * WAVES)
                if expert < fx.Int32(LOCAL_EXPERTS):
                    remote_expert = expert + fx.Int32(LOCAL_EXPERTS)
                    local = comm.load_i32_published(local_addr("expert_count"), expert)
                    remote = comm.load_i32_published(
                        local_addr("expert_count"), remote_expert
                    )
                    if (
                        mst_on
                        & (local > fx.Int32(0))
                        & (local < fx.Int32(64))
                        & (remote > fx.Int32(0))
                        & (local + remote < fx.Int32(GBM))
                    ):
                        src = comm.load_i32_published(
                            local_addr("expert_tile_map"),
                            expert * fx.Int32(max_tiles_per_expert),
                        ) * fx.Int32(BM)
                        dst = (
                            comm.load_i32_published(
                                local_addr("expert_tile_map"),
                                remote_expert * fx.Int32(max_tiles_per_expert),
                            )
                            * fx.Int32(BM)
                            + remote
                        )
                        if lane < local:
                            for name in range_constexpr(3):
                                rows_addr = local_addr(
                                    (
                                        "tile_row_input",
                                        "tile_row_source",
                                        "tile_row_weight",
                                    )[name]
                                )
                                rows = buffer_ops.create_buffer_resource_from_addr(
                                    rows_addr
                                )
                                value = comm.load_i32_published(rows_addr, src + lane)
                                buffer_ops.buffer_store(
                                    value, rows, dst + lane, cache_modifier=_WT_META
                                )
                        if lane == fx.Int32(0):
                            buffer_ops.buffer_store(
                                fx.Int32(0), counts, expert, cache_modifier=_WT_META
                            )
                            buffer_ops.buffer_store(
                                local + remote,
                                counts,
                                remote_expert,
                                cache_modifier=_WT_META,
                            )
                        folded = folded + fx.Int32(1)
            if lane == fx.Int32(0):
                _gb_st(wave, folded)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            _cta_acquire()

        def _seal_pad(EO):
            """Pad tail/empty tiles for expert_count[EO:EO+LE], EO=0 local/all or EO=LE remote."""
            expert_count = buffer_ops.create_buffer_resource_from_addr(
                local_addr("expert_count")
            )
            if tx < fx.Int32(LOCAL_EXPERTS):
                count = buffer_ops.buffer_load(
                    expert_count, tx + fx.Int32(EO), vec_width=1, dtype=T.i32
                )
                # With G>1, allocated tiles round up to a multiple of G. Pad both the last
                # real tile's tail rows and any extra empty tiles in the group.
                alloc_tiles = _alloc_tiles_for(count)
                first_pad_tile = count // fx.Int32(BM)
                tile_map_res = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("expert_tile_map")
                )
                sources = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_row_source")
                )
                inputs = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_row_input")
                )
                weights = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("tile_row_weight")
                )
                for pad_tile in range(first_pad_tile, alloc_tiles, fx.Int32(1)):
                    map_index = (tx + fx.Int32(EO)) * fx.Int32(
                        max_tiles_per_expert
                    ) + pad_tile
                    ktrace.range_push("wait:s1 seal map ready", map_index)
                    _spin(
                        local_addr("expert_tile_map_ready")
                        + fx.Int64(map_index) * fx.Int64(8),
                        generation,
                    )
                    ktrace.range_pop()
                    physical = buffer_ops.buffer_load(
                        tile_map_res, map_index, vec_width=1, dtype=T.i32
                    )
                    # Use row 0 of this expert's first tile as fallback. Extra empty tiles never
                    # received their own row 0. Here count>0; otherwise alloc_tiles is zero and
                    # the loop is empty. Logical tile 0 therefore exists and is populated.
                    head_physical = buffer_ops.buffer_load(
                        tile_map_res,
                        (tx + fx.Int32(EO)) * fx.Int32(max_tiles_per_expert),
                        vec_width=1,
                        dtype=T.i32,
                    )
                    fallback_input = buffer_ops.buffer_load(
                        inputs,
                        head_physical * fx.Int32(BM),
                        vec_width=1,
                        dtype=T.i32,
                    )
                    row_start = (pad_tile == first_pad_tile).select(
                        count % fx.Int32(BM), fx.Int32(0)
                    )
                    for row in range(row_start, fx.Int32(BM), fx.Int32(1)):
                        dst = physical * fx.Int32(BM) + row
                        buffer_ops.buffer_store(fallback_input, inputs, dst)
                        buffer_ops.buffer_store(fx.Int32(INVALID_SOURCE), sources, dst)
                        buffer_ops.buffer_store(fx.Float32(0.0), weights, dst)

        def _seal_perm(segs, check_tiles, par=False):
            """Build the expert-major permutation.
            segs concatenates map segments per expert: 0 is local/all, LE is remote.
            With split_local, segs=(0,LE) keeps each expert contiguous, with local
            groups before remote groups.
            With par, thread (e,l) handles tiles/groups l,l+SPL,... for expert e and
            recomputes prefix sums, shortening serial load/store chains by a factor of SPL.
            """
            PS = SPL if par else 1
            pe = tx // fx.Int32(PS)
            pl = tx - pe * fx.Int32(PS)
            counts_res = buffer_ops.create_buffer_resource_from_addr(
                local_addr("expert_count")
            )
            sorted_e_res = buffer_ops.create_buffer_resource_from_addr(
                local_addr("tile_expert_sorted")
            )
            inv_res = buffer_ops.create_buffer_resource_from_addr(
                local_addr("tile_src_of_dst")
            )
            if tx < fx.Int32(LOCAL_EXPERTS * PS):
                my_base = fx.Int32(0)
                all_tiles = fx.Int32(0)
                # range_constexpr, not a runtime loop: the accumulator is
                # loop-carried and this package only ever carries values
                # across unrolled loops.  One cache line of counts per segment.
                for si in range_constexpr(len(segs)):
                    so = segs[si]
                    for e in range_constexpr(LOCAL_EXPERTS):
                        c = buffer_ops.buffer_load(
                            counts_res, fx.Int32(so + e), vec_width=1, dtype=T.i32
                        )
                        n = _alloc_tiles_for(c)
                        my_base = my_base + (fx.Int32(e) < pe).select(n, fx.Int32(0))
                        all_tiles = all_tiles + n
                if (tx == fx.Int32(0)) & (all_tiles != check_tiles):
                    comm.atomic_add_system(error_addr, fx.Int32(1))
                tile_map = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("expert_tile_map")
                )
                # The two group maps have regions only when G>1. Even resource construction
                # raises KeyError during tracing at G=1; all uses stay inside const_expr(G > 1).
                group_e_res = (
                    buffer_ops.create_buffer_resource_from_addr(
                        local_addr("tile_expert_group")
                    )
                    if G > 1
                    else None
                )
                run_base = my_base
                for si in range_constexpr(len(segs)):
                    so = segs[si]
                    map0 = (pe + fx.Int32(so)) * fx.Int32(max_tiles_per_expert)
                    my_count = buffer_ops.buffer_load(
                        counts_res, pe + fx.Int32(so), vec_width=1, dtype=T.i32
                    )
                    my_tiles = _alloc_tiles_for(my_count)
                    if const_expr(PSK_TAG):
                        my_real = (my_count + fx.Int32(BM - 1)) // fx.Int32(BM)

                    def _write_tile(j):
                        src = buffer_ops.buffer_load(
                            tile_map, map0 + j, vec_width=1, dtype=T.i32
                        )
                        dst = run_base + j
                        buffer_ops.buffer_store(pe, sorted_e_res, dst)
                        if const_expr(quarter):
                            short = my_count - j * fx.Int32(BM) <= fx.Int32(16)
                            src = src | short.select(
                                fx.Int32(1 << PSK_SHIFT), fx.Int32(0)
                            )
                        if const_expr(PSK_TAG):
                            # Real 32-row tiles from j on, capped at G (see PSK_TAG).
                            rem = my_real - j
                            rem = (rem < fx.Int32(0)).select(fx.Int32(0), rem)
                            rem = (rem > fx.Int32(G)).select(fx.Int32(G), rem)
                            if const_expr(hot_w2):
                                # Bit 30 on a group head (single kernel, stage2
                                # hot_w2): the expert's rows, from this launch's
                                # counts, span further m-blocks reading the same
                                # W2 slice. Bits 28-29 keep the real-tile count;
                                # stage2 decodes the two fields separately.
                                reuse = (
                                    (my_count > fx.Int32((G + 1) * BM))
                                    & (rem >= fx.Int32(2))
                                    & (j % fx.Int32(G) == fx.Int32(0))
                                )
                                rem = rem | reuse.select(fx.Int32(4), fx.Int32(0))
                            src = src | (rem << fx.Int32(PSK_SHIFT))
                        buffer_ops.buffer_store(src, inv_res, dst)

                    if const_expr(split_local and G == 3 and not par and not L1S):
                        for first in range(fx.Int32(0), my_tiles, fx.Int32(G)):
                            head = local_addr("expert_tile_map_ready") + fx.Int64(
                                map0 + first
                            ) * fx.Int64(8)
                            samples = [
                                fx.Int64(
                                    comm.load_i64_global_system_relaxed(
                                        head + fx.Int64(slot * 8)
                                    )
                                )
                                for slot in range_constexpr(G)
                            ]
                            for slot in range_constexpr(G):
                                seen = samples[slot]
                                while seen < generation:
                                    seen = fx.Int64(
                                        comm.load_i64_global_system_relaxed(
                                            head + fx.Int64(slot * 8)
                                        )
                                    )
                            comm.fence_system_acquire()
                            for slot in range_constexpr(G):
                                _write_tile(first + fx.Int32(slot))
                    else:
                        for j in range(pl, my_tiles, fx.Int32(PS)):
                            map_index = map0 + j
                            if const_expr(not lite_sync):
                                ktrace.range_push("wait:s1 perm map ready", map_index)
                                _spin(
                                    local_addr("expert_tile_map_ready")
                                    + fx.Int64(map_index) * fx.Int64(8),
                                    generation,
                                )
                                ktrace.range_pop()
                            _write_tile(j)
                    if const_expr(G > 1):
                        # GMM1 uses groups as m_blocks, so provide group-level expert IDs and destinations.
                        # run_base is a G-aligned prefix sum, and source bases come from whole-group
                        # claims, aligning both sides to G. Use a separate group loop without modulo
                        # on the induction variable or conditional stores in its body.
                        for jg in range(pl, my_tiles // fx.Int32(G), fx.Int32(PS)):
                            j0 = jg * fx.Int32(G)
                            head_src = buffer_ops.buffer_load(
                                tile_map,
                                map0 + j0,
                                vec_width=1,
                                dtype=T.i32,
                            )
                            head_group = head_src // fx.Int32(G)
                            buffer_ops.buffer_store(pe, group_e_res, head_group)
                    run_base = run_base + my_tiles

        def _seal_seg1():
            """Seal split_local phase 1 after eight local_eos values confirm all local fan1.
            Publish the local tile count, the local tail groups, and h1_local_eos. Fan
            ticket GPUS_PER_NODE*_SEG1_SHARD+local_rank calls this after its fan1 work.
            """
            # Phase 1: eight local_eos values mean all local rows have arrived and counts are final.
            # Seal local padding/permutation at h1 base 0, then wait for comm_eos to seal remote groups.
            ktrace.range_push("wait:s1 local eos")
            if tx == fx.Int32(0):
                _spin_all_t0(
                    [
                        local_addr("comm_eos") + fx.Int64((GPUS_PER_NODE + peer) * 8)
                        for peer in range_constexpr(GPUS_PER_NODE)
                    ],
                    generation,
                )
            _cta_acquire()
            ktrace.range_pop()
            ktrace.range_push("S1 seal seg1")
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            # Phase 2 builds the full sorted view, local then remote per expert.
            # Publish only the local tile count here.
            if tx == fx.Int32(0):
                _lt = fx.Int32(0)
                _cr = buffer_ops.create_buffer_resource_from_addr(
                    local_addr("expert_count")
                )
                for e in range_constexpr(LOCAL_EXPERTS):
                    _lt = _lt + _alloc_tiles_for(
                        buffer_ops.buffer_load(
                            _cr, fx.Int32(e), vec_width=1, dtype=T.i32
                        )
                    )
                buffer_ops.buffer_store(
                    _lt,
                    buffer_ops.create_buffer_resource_from_addr(
                        local_addr("tile_alloc")
                    ),
                    fx.Int32(1),
                )
            _rq_seal_tails(0)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            if tx == fx.Int32(0):
                _release_fence()
                # The fence already published prior writes; a release store would write back L2 again.
                comm.store_i64_global_system_relaxed(
                    local_addr("h1_local_eos"), generation
                )

            ktrace.range_pop()

        dest = fx.Int32(0)
        # Shard each destination's fanout across CTAs to hide peer round trips.
        is_fanout = ticket < fx.Int32(GPUS_PER_NODE * fanout_ctas_per_dest)
        # T0 handles CCO, credits, and sealing on the critical path. Exclude it from
        # dest0 shard 0; distribute dest0 over the remaining fanout_ctas_per_dest-1 shards.
        is_fanout = is_fanout & (ticket != fx.Int32(0))
        if is_fanout:
            fan_stride = fx.Int32(fanout_ctas_per_dest)
            dest = ticket % fx.Int32(GPUS_PER_NODE)
            fanout_shard = ticket // fx.Int32(GPUS_PER_NODE)
            d0 = dest == fx.Int32(0)
            fanout_shard = d0.select(fanout_shard - fx.Int32(1), fanout_shard)
            fan_stride = d0.select(fx.Int32(fanout_ctas_per_dest - 1), fan_stride)
            # Shard ID/token stride for actual work; completion still uses fan_stride,
            # including posting CTAs with no tokens.
            fan_wshard = fanout_shard
            fan_tstride = fan_stride
            pn_dest = (dest >= fx.Int32(_POST_LO)) & (dest < fx.Int32(_POST_HI))
            fan_tstride = pn_dest.select(fan_stride - fx.Int32(1), fan_stride)
            fan_wshard = pn_self.select(
                fx.Int32(1 << 20),
                pn_dest.select(fanout_shard - fx.Int32(1), fanout_shard),
            )

            def _local_eos_arrive():
                # split_local: one arrival on dest's local-half shard counter; the
                # last of fan_stride publishes local_eos (acq_rel join, release, store).
                _ldone = (
                    local_addr("fanout_shard_done")
                    + fx.Int64(GPUS_PER_NODE * 4)
                    + fx.Int64(dest) * fx.Int64(4)
                )
                _lprev = fx.Int32(comm.atomic_add_system_acq_rel(_ldone, fx.Int32(1)))
                if _lprev + fx.Int32(1) == fan_stride:
                    comm.atomic_add_agent(_ldone, fx.Int32(0) - fan_stride)
                    comm.fence_system_release()
                    comm.store_i64_global_system_relaxed(
                        _peer_addr(dest, "comm_eos")
                        + fx.Int64((GPUS_PER_NODE + local_rank) * 8),
                        generation,
                    )

            ktrace.range_push("wait:s1 launch ready", dest)
            if tx == fx.Int32(0):
                _spin(_peer_addr(dest, "launch_ready"), generation)
            gpu.barrier()
            ktrace.range_pop()
            ktrace.range_push("S1 local fanout", dest)
            for token in range(
                fan_wshard,
                return_rows if const_expr(dispatch_rows) else fx.Int32(MAX_TOKENS),
                fan_tstride * fx.Int32(_GB_NB),
            ):
                _route_gbatch(
                    buffer_ops.create_buffer_resource_from_addr(x_q),
                    token,
                    fan_tstride,
                    dest,
                    fx.Int32(rank * MAX_TOKENS),
                    emit_masks=True,
                    **({"segment_end": return_rows} if dispatch_rows else {}),
                )
            ktrace.range_pop()
            if dest == fx.Int32(0):
                # Only dest0 shards write the local-source mask, but the
                # sealer observes EOS from shards targeting local_rank.
                # Join the actual writers rather than relying on their
                # scheduling relative to those unrelated EOS publishers.
                fx.rocdl.s_waitcnt(vmcnt=0)
                gpu.barrier()
                if tx == fx.Int32(0):
                    mask_join = local_addr("node_mask_ready") + fx.Int64(NODES * 8)
                    mask_prev = fx.Int64(
                        comm.atomic_add_agent_acq_rel(mask_join, fx.Int64(1))
                    )
                    if mask_prev + fx.Int64(1) == fx.Int64(fan_stride):
                        comm.atomic_add_agent(mask_join, -fx.Int64(fan_stride))
                        comm.store_i64_global_system(
                            local_addr("node_mask_ready"), generation
                        )
            if const_expr(split_local):
                # local_eos means this source rank's local fan1 half is complete for dest.
                # Use comm_eos-style shard counting and subtractive reset in counters [8,16).
                # It travels only over xGMI, independent of the rail, adding no inter-node wait cycle.
                fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                gpu.barrier()
                if tx == fx.Int32(0):
                    _local_eos_arrive()
            if const_expr(early_local_gmm):  # noqa: SIM102
                # Seal local groups after intra-node fanout; this does not wait
                # for remote fanout and stays outside the rail-post pool.
                if ticket == fx.Int32(GPUS_PER_NODE * _SEG1_SHARD + local_rank):
                    _seal_seg1()
            # fan2 token range for this shard: only shards below F2S take remote rows.
            f2_stride = fx.Int32(F2S) if F2S else fan_tstride
            f2_end = (
                (fan_wshard < fx.Int32(F2S)).select(fx.Int32(MAX_TOKENS), fx.Int32(0))
                if F2S
                else fx.Int32(MAX_TOKENS)
            )

            def _fan2_chunked():
                # Chunked dispatch (two nodes): the RAIL_QPS QPs post their
                # segments in parallel, so chunks land chunk-major (QP0 c0, QP1
                # c0, ..., QP0 c1, ...). Batches are taken in that order: batch b
                # is sub-batch s of chunk c of QP q, the contiguous tokens from
                # q*DCT_SEG + c*DCT + s*_GB_NB, shards take batches round robin,
                # and a batch waits only for its chunk's progress value. Phase A
                # covers the chunks every live QP has (the last live QP may be
                # partial), phase B the remaining chunks of the full QPs. The
                # relaxed poll has no acquire: the records are read system-coherent.
                NSB = DCT // _GB_NB
                dct_node = RECV_ORDER[0]
                f2_ready = peer_local_addr("remote_chunk_ready", dct_node)
                f2_active = fan_wshard < fx.Int32(F2S if F2S else 1 << 20)
                f2_rows = ntokens
                if const_expr(RM):
                    f2_box = fx.add_offset(
                        fx.recast_iter(fx.Int32, lds_raw), NC_MBOX_DW + 1
                    )
                    if f2_active:
                        if const_expr(F2S):
                            if tx < fx.Int32(min(layout.num_qp, RAIL_QPS)):
                                comm.spin_until_ge_i64_sleep_relaxed(
                                    f2_ready + fx.Int64(tx) * fx.Int64(8),
                                    _dct_thr(1),
                                    1,
                                )
                        else:
                            if tx == fx.Int32(0):
                                comm.spin_until_ge_i64_sleep_relaxed(
                                    f2_ready,
                                    _dct_thr(1),
                                    1,
                                )
                        if tx == fx.Int32(0):
                            fx.ptr_store(
                                Vec.from_elements(
                                    [
                                        _rm_rows(
                                            comm.load_i64_global_system_relaxed(
                                                f2_ready
                                            )
                                        )
                                    ],
                                    fx.Int32,
                                ),
                                f2_box,
                            )
                        gpu.barrier()
                        f2_rows = fx.Int32(
                            rocdl.readfirstlane(
                                T.i32,
                                Vec(fx.make_view(f2_box, fx.make_layout(1, 1)).load())[
                                    0
                                ].ir_value(),
                            )
                        )
                    else:
                        f2_rows = fx.Int32(0)
                f2_seg = fx.Int32(DCT_SEG)
                f2_max_ch = fx.Int32(DCT_SEG // DCT)
                if const_expr(RM):
                    f2_seg_raw = (
                        (
                            (f2_rows + fx.Int32(RAIL_QPS - 1)) // fx.Int32(RAIL_QPS)
                            + fx.Int32(DCT - 1)
                        )
                        // fx.Int32(DCT)
                        * fx.Int32(DCT)
                    )
                    f2_seg = (f2_seg_raw > fx.Int32(0)).select(
                        f2_seg_raw, fx.Int32(DCT)
                    )
                    f2_max_ch = f2_seg // fx.Int32(DCT)
                f2_nq = (f2_rows + f2_seg - fx.Int32(1)) // f2_seg
                f2_lch = (
                    f2_rows - (f2_nq - fx.Int32(1)) * f2_seg + fx.Int32(DCT - 1)
                ) // fx.Int32(DCT)
                f2_na = f2_lch * f2_nq * fx.Int32(NSB)
                f2_nqb = (f2_nq > fx.Int32(1)).select(f2_nq - fx.Int32(1), fx.Int32(1))
                f2_all = f2_na + (f2_max_ch - f2_lch) * (
                    f2_nq - fx.Int32(1)
                ) * fx.Int32(NSB)
                f2_nb = (f2_active & (f2_nq > fx.Int32(0))).select(f2_all, fx.Int32(0))
                # On split rows, lanes < RAIL_QPS first wait for their QP's
                # chunk 0 (the QPs post in parallel, so the chunk 0s land
                # together); thread 0 polls later chunks per batch. Without it the
                # batch loop's state costs 6 more spilled values in the GMM1 job
                # loop (2048 split rows, gfx950). Unsplit rows gain nothing from
                # it, and there every fanout shard takes fan2 batches: holding them
                # all for chunk 0 faulted (2048 tokens, virtual 2x4).
                if const_expr(F2S and not RM):
                    wait_lane = tx < fx.Int32(min(layout.num_qp, RAIL_QPS))
                    if const_expr(assigned_qp_wait):
                        wait_lane = wait_lane & (
                            (ntokens != fx.Int32(MAX_TOKENS))
                            | (tx == fan_wshard // fx.Int32(NSB))
                        )
                    if wait_lane & (f2_nb > fan_wshard):
                        comm.spin_until_ge_i64_sleep_relaxed(
                            f2_ready + fx.Int64(tx) * fx.Int64(8),
                            _dct_thr(1),
                            1,
                        )
                for f2_k in range(fan_wshard, f2_nb, f2_stride):
                    f2_inb = f2_k >= f2_na
                    f2_b = f2_inb.select(f2_k - f2_na, f2_k)
                    f2_w = f2_inb.select(f2_nqb, f2_nq) * fx.Int32(NSB)
                    f2_c = f2_b // f2_w + f2_inb.select(f2_lch, fx.Int32(0))
                    f2_q = (f2_b % f2_w) // fx.Int32(NSB)
                    f2_t0 = (
                        f2_q * f2_seg
                        + f2_c * fx.Int32(DCT)
                        + (f2_b % fx.Int32(NSB)) * fx.Int32(_GB_NB)
                    )
                    if const_expr(RM and F2S):
                        if f2_c > fx.Int32(0):
                            if tx == fx.Int32(0):
                                comm.spin_until_ge_i64_sleep_relaxed(
                                    f2_ready + fx.Int64(f2_q) * fx.Int64(8),
                                    _dct_thr(f2_c + fx.Int32(1)),
                                    1,
                                )
                            gpu.barrier()
                    else:
                        if tx == fx.Int32(0):
                            comm.spin_until_ge_i64_sleep_relaxed(
                                f2_ready + fx.Int64(f2_q) * fx.Int64(8),
                                _dct_thr(f2_c + fx.Int32(1)),
                                1,
                            )
                        gpu.barrier()
                    _route_gbatch(
                        buffer_ops.create_buffer_resource_from_addr(
                            peer_local_addr("remote_dispatch_rx", dct_node)
                        ),
                        f2_t0,
                        fx.Int32(1),
                        dest,
                        fx.Int32((dct_node * GPUS_PER_NODE + local_rank) * MAX_TOKENS),
                        row_end=(f2_rows if RM else None),
                        remote=True,
                        resv_last=(f2_k + f2_stride >= f2_nb if tile_ready else None),
                        resv_n=fan_stride,
                        rd_cm=comm.RD_SYS,  # chunked dispatch: system-coherent record reads
                        ahead=_DCT_AHEAD,
                    )
                if const_expr(tile_ready):  # noqa: SIM102
                    if (fan_wshard >= f2_nb) & (tx == fx.Int32(0)):
                        _tr_resv_signal(dest, fan_stride)

            if const_expr(F2_DYN):
                # Take the remote nodes in arrival order rather than RECV_ORDER:
                # each round picks the first unprocessed node (RECV_ORDER
                # preference) whose num_qp ready words all carry this generation,
                # so a late node no longer holds up one that already landed.
                # CTAs without fan2 work take the next node without waiting.
                f2_has = fan_wshard < fx.Int32(F2S if F2S else 1 << 20)
                f2_box = fx.add_offset(
                    fx.recast_iter(fx.Int32, lds_raw), NC_MBOX_DW + 1
                )
                f2_done = fx.Int32(0)
                for f2_it in range_constexpr(NODES - 1):
                    if tx == fx.Int32(0):
                        f2_first = fx.Int32(-1)
                        for ri in range_constexpr(NODES - 1):
                            f2_free = (
                                (f2_done >> fx.Int32(ri)) & fx.Int32(1)
                            ) == fx.Int32(0)
                            f2_first = ((f2_first < fx.Int32(0)) & f2_free).select(
                                fx.Int32(ri), f2_first
                            )
                        f2_pick = f2_has.select(fx.Int32(-1), f2_first)
                        ktrace.range_push("wait:s1 fan2 rail ready", fx.Int32(f2_it))
                        while f2_pick < fx.Int32(0):
                            for ri in range_constexpr(NODES - 1):
                                f2_ok = (
                                    (f2_done >> fx.Int32(ri)) & fx.Int32(1)
                                ) == fx.Int32(0)
                                for w in range_constexpr(layout.num_qp):
                                    f2_v = fx.Int64(
                                        comm.load_i64_global_system_relaxed(
                                            peer_local_addr(
                                                "remote_chunk_ready", RECV_ORDER[ri]
                                            )
                                            + fx.Int64(w * 8)
                                        )
                                    )
                                    f2_ok = f2_ok & (f2_v >= _rm_ready())
                                f2_pick = ((f2_pick < fx.Int32(0)) & f2_ok).select(
                                    fx.Int32(ri), f2_pick
                                )
                            if f2_pick < fx.Int32(0):
                                _mlir_rocdl.s_sleep(1)
                        ktrace.range_pop()
                        fx.ptr_store(Vec.from_elements([f2_pick], fx.Int32), f2_box)
                    gpu.barrier()
                    f2_pick = fx.Int32(
                        rocdl.readfirstlane(
                            T.i32,
                            Vec(fx.make_view(f2_box, fx.make_layout(1, 1)).load())[
                                0
                            ].ir_value(),
                        )
                    )
                    f2_done = f2_done | (fx.Int32(1) << f2_pick)
                    _cta_acquire()
                    f2_rx = peer_local_addr("remote_dispatch_rx", RECV_ORDER[0])
                    f2_src = fx.Int32(
                        (RECV_ORDER[0] * GPUS_PER_NODE + local_rank) * MAX_TOKENS
                    )
                    for ri in range_constexpr(NODES - 1):
                        if const_expr(ri > 0):
                            f2_sel = f2_pick == fx.Int32(ri)
                            f2_rx = f2_sel.select(
                                peer_local_addr("remote_dispatch_rx", RECV_ORDER[ri]),
                                f2_rx,
                            )
                            f2_src = f2_sel.select(
                                fx.Int32(
                                    (RECV_ORDER[ri] * GPUS_PER_NODE + local_rank)
                                    * MAX_TOKENS
                                ),
                                f2_src,
                            )
                    ktrace.range_push("S1 remote fanout", f2_pick)
                    f2_rows = None
                    f2_loop_end = f2_end
                    if const_expr(RM):
                        # Every CTA (with or without fan2 work) reads the picked
                        # node's word, which carries this generation already.
                        f2_rdy = peer_local_addr("remote_chunk_ready", RECV_ORDER[0])
                        for ri in range_constexpr(1, NODES - 1):
                            f2_rdy = (f2_pick == fx.Int32(ri)).select(
                                peer_local_addr("remote_chunk_ready", RECV_ORDER[ri]),
                                f2_rdy,
                            )
                        f2_rows = _rm_rows(comm.load_i64_global_system_relaxed(f2_rdy))
                        f2_loop_end = (f2_end > fx.Int32(0)).select(
                            f2_rows, fx.Int32(0)
                        )
                    for token in range(
                        fan_wshard, f2_loop_end, f2_stride * fx.Int32(_GB_NB)
                    ):
                        _route_gbatch(
                            buffer_ops.create_buffer_resource_from_addr(f2_rx),
                            token,
                            f2_stride,
                            dest,
                            f2_src,
                            remote=True,
                            resv_last=(
                                token + f2_stride * fx.Int32(_GB_NB) >= f2_loop_end
                                if tile_ready and f2_it == NODES - 2
                                else None
                            ),
                            resv_n=fan_stride,
                            row_end=f2_rows,
                        )
                    ktrace.range_pop()
                    if const_expr(tile_ready and f2_it == NODES - 2):  # noqa: SIM102
                        if (fan_wshard >= f2_loop_end) & (tx == fx.Int32(0)):
                            _tr_resv_signal(dest, fan_stride)
            elif const_expr(DCT):
                _fan2_chunked()
            elif const_expr(fan2_qp_local):
                qp_remote_node = RECV_ORDER[0]
                qp = fan_wshard % fx.Int32(RAIL_QPS)
                stride = (fan_tstride - qp + fx.Int32(RAIL_QPS - 1)) // fx.Int32(
                    RAIL_QPS
                )
                step = stride * fx.Int32(_GB_NB)

                def _fan2_segment(first, end):
                    # With DCT disabled, DCT_SEG bounds both full and compact QP segments.
                    if first < end:

                        def route(token, last):
                            _route_gbatch(
                                buffer_ops.create_buffer_resource_from_addr(
                                    peer_local_addr(
                                        "remote_dispatch_rx", qp_remote_node
                                    )
                                ),
                                token,
                                stride,
                                dest,
                                fx.Int32(
                                    (qp_remote_node * GPUS_PER_NODE + local_rank)
                                    * MAX_TOKENS
                                ),
                                remote=True,
                                resv_last=last,
                                resv_n=fan_stride,
                                segment_end=end,
                            )

                        if const_expr(
                            ((fanout_ctas_per_dest - 1) // RAIL_QPS) * _GB_NB >= DCT_SEG
                        ):
                            route(first, fx.Int32(1) == fx.Int32(1))
                        else:
                            for token in range(first, end, step):
                                route(token, token + step >= end)
                    elif tx == fx.Int32(0):
                        _tr_resv_signal(dest, fan_stride)

                if const_expr(RM):
                    if fan_wshard < fan_tstride:
                        if tx == fx.Int32(0):
                            _spin_t0(
                                peer_local_addr("remote_chunk_ready", qp_remote_node)
                                + fx.Int64(qp) * fx.Int64(8),
                                _rm_ready(),
                            )
                        _cta_acquire()
                        stamp = fx.Int64(
                            comm.load_i64_global_system_relaxed(
                                peer_local_addr("remote_chunk_ready", qp_remote_node)
                                + fx.Int64(qp) * fx.Int64(8)
                            )
                        )
                        peer_rows = _rm_rows(stamp)
                        peer_rows = fx.Int32(
                            rocdl.readfirstlane(T.i32, peer_rows.ir_value())
                        )
                        rm_seg = (peer_rows + fx.Int32(RAIL_QPS - 1)) // fx.Int32(
                            RAIL_QPS
                        )
                        rm_start = qp * rm_seg
                        rm_lim = rm_start + rm_seg
                        rm_end = (rm_lim < peer_rows).select(rm_lim, peer_rows)
                        rm_end = fx.Int32(rocdl.readfirstlane(T.i32, rm_end.ir_value()))
                        rm_first = rm_start + fan_wshard // fx.Int32(RAIL_QPS)
                        _fan2_segment(rm_first, rm_end)
                    elif tx == fx.Int32(0):
                        _tr_resv_signal(dest, fan_stride)
                else:
                    seg_start = qp * fx.Int32(DCT_SEG)
                    seg_limit = seg_start + fx.Int32(DCT_SEG)
                    seg_end = (seg_limit < ntokens).select(seg_limit, ntokens)
                    first = seg_start + fan_wshard // fx.Int32(RAIL_QPS)
                    if (fan_wshard < fan_tstride) & (first < seg_end):
                        if tx == fx.Int32(0):
                            _spin_t0(
                                peer_local_addr("remote_chunk_ready", qp_remote_node)
                                + fx.Int64(qp) * fx.Int64(8),
                                (
                                    generation << fx.Int64(10)
                                    if const_expr(dispatch_rows)
                                    else generation
                                ),
                            )
                        _cta_acquire()
                        if const_expr(dispatch_rows):
                            stamp = fx.Int64(
                                comm.load_i64_global_system_relaxed(
                                    peer_local_addr(
                                        "remote_chunk_ready", qp_remote_node
                                    )
                                    + fx.Int64(qp) * fx.Int64(8)
                                )
                            )
                            peer_rows = fx.Int32(stamp) & fx.Int32(1023)
                            seg_end = (peer_rows < seg_end).select(peer_rows, seg_end)
                            seg_end = fx.Int32(
                                rocdl.readfirstlane(T.i32, seg_end.ir_value())
                            )
                        _fan2_segment(first, seg_end)
                    elif tx == fx.Int32(0):
                        _tr_resv_signal(dest, fan_stride)
            else:
                for remote_index in range_constexpr(NODES - 1):
                    remote_node = RECV_ORDER[remote_index]
                    # One flush publishes all dispatch chunks together; wait once per CTA.
                    ktrace.range_push("wait:s1 fan2 rail ready", fx.Int32(remote_node))
                    if (tx < fx.Int32(layout.num_qp)) & (
                        fan_wshard < fx.Int32(F2S if F2S else 1 << 20)
                    ):
                        _spin(
                            peer_local_addr("remote_chunk_ready", remote_node)
                            + fx.Int64(tx) * fx.Int64(8),
                            _rm_ready(),
                        )
                    _cta_acquire()
                    ktrace.range_pop()
                    ktrace.range_push("S1 remote fanout", fx.Int32(remote_node))
                    f2_rows = None
                    f2_loop_end = f2_end
                    if const_expr(RM):
                        # n_x of this source: the (spun-on) ready word's low bits.
                        # A shard without fan2 work did not wait: it has no rows.
                        f2_rows = _rm_rows(
                            comm.load_i64_global_system_relaxed(
                                peer_local_addr("remote_chunk_ready", remote_node)
                            )
                        )
                        f2_loop_end = (f2_end > fx.Int32(0)).select(
                            f2_rows, fx.Int32(0)
                        )
                    for token in range(
                        fan_wshard, f2_loop_end, f2_stride * fx.Int32(_GB_NB)
                    ):
                        _route_gbatch(
                            buffer_ops.create_buffer_resource_from_addr(
                                peer_local_addr("remote_dispatch_rx", remote_node)
                            ),
                            token,
                            f2_stride,
                            dest,
                            fx.Int32(
                                (remote_node * GPUS_PER_NODE + local_rank) * MAX_TOKENS
                            ),
                            remote=True,
                            resv_last=(
                                token + f2_stride * fx.Int32(_GB_NB) >= f2_loop_end
                                if tile_ready and remote_node == RECV_ORDER[-1]
                                else None
                            ),
                            resv_n=fan_stride,
                            row_end=f2_rows,
                        )
                    ktrace.range_pop()
                    if const_expr(  # noqa: SIM102
                        tile_ready and remote_node == RECV_ORDER[-1]
                    ):
                        # Fan CTAs with no batch, including posting CTAs, must still report once to reach fan_stride.
                        if (fan_wshard >= f2_loop_end) & (tx == fx.Int32(0)):
                            _tr_resv_signal(dest, fan_stride)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            # Reap this CTA's data request before publishing its shard. It must complete
            # before all consumed credits arrive, so T0's credit phase cannot poll the same QP CQ concurrently.
            if pn_self:
                if wave == fx.Int32(0):
                    post_qp = ticket - fx.Int32(1)
                    for remote_index in range_constexpr(NODES - 1):
                        remote_node = SEND_ORDER[remote_index]
                        post_req = fx.Int64(
                            comm.load_i64_global(
                                peer_local_addr("remote_chunk_request", remote_node)
                                + fx.Int64(post_qp) * fx.Int64(8)
                            )
                        )
                        ktrace.range_push(
                            "wait:s1 data cq",
                            fx.Int32(remote_node * RAIL_QPS) + post_qp,
                        )
                        _rail.wait(dev_comm, post_qp, post_req)
                        ktrace.range_pop()
                gpu.barrier()
            # k1 never touches fanout_shard_done, comm_eos, or remote_chunk_consumed.
            # They describe all destination records completing, whereas k1 completes only
            # the local-source half.
            if tx == fx.Int32(0):
                # Only the final shard per destination publishes EOS and increments credit.
                # Each remote_chunk_consumed word must reach exactly GPUS_PER_NODE, not one
                # increment per shard. Reset by subtraction, as Stage2's arrival protocol does,
                # rather than relying on next-generation clearing.
                # The system release RMW publishes this shard's drained remote writes. Its
                # acquire lets the final arrival observe all shards, then the following
                # release publishes completion through comm_eos.
                # Fanout stores are write-through and complete at s_waitcnt(0), avoiding
                # release's full L2 writeback. Readers still acquire after observing comm_eos.
                _prev = fx.Int32(
                    comm.atomic_add_system(
                        local_addr("fanout_shard_done") + fx.Int64(dest) * fx.Int64(4),
                        fx.Int32(1),
                    )
                )
                _publish = _prev + fx.Int32(1) == fan_stride
                if _publish:
                    comm.atomic_add_agent(
                        local_addr("fanout_shard_done") + fx.Int64(dest) * fx.Int64(4),
                        fx.Int32(0) - fan_stride,
                    )
                    if const_expr(lite_sync):
                        # The acq_rel RMW already published this CTA's writes and acquired other shards.
                        # Only local T0 reads consumed, using a system load and acquire fence. Fan RX
                        # reads completed at s_waitcnt(0), so credit has no race and a relaxed atomic suffices.
                        for consume_index in range_constexpr(
                            (NODES - 1) * dispatch_chunks * layout.num_qp
                        ):
                            comm.atomic_add_system(
                                local_addr("remote_chunk_consumed")
                                + fx.Int64(consume_index * 4),
                                fx.Int32(1),
                            )
                    else:
                        comm.fence_system_release()
                        for consume_index in range_constexpr(
                            (NODES - 1) * dispatch_chunks * layout.num_qp
                        ):
                            comm.atomic_add_system_acq_rel(
                                local_addr("remote_chunk_consumed")
                                + fx.Int64(consume_index * 4),
                                fx.Int32(1),
                            )
                    comm.store_i64_global_system_relaxed(
                        _peer_addr(dest, "comm_eos") + fx.Int64(local_rank) * 8,
                        generation,
                    )

        # T0 credits each remote chunk back to its sender once all GPUS_PER_NODE
        # destinations' fanout has consumed it (remote_chunk_consumed).
        if is_cco:
            # One wave per QP posts its credits (a QP has one poster); the extra
            # waves of an 8-wave CTA only join the waits and barriers.
            qp = wave % fx.Int32(layout.num_qp)
            qp_poster = wave < fx.Int32(layout.num_qp)
            ktrace.range_push("S1 credit phase")
            for remote_index in range_constexpr(NODES - 1):
                remote_node = REMOTE_NODES[remote_index]
                for chunk in range(fx.Int32(0), fx.Int32(dispatch_chunks), fx.Int32(1)):
                    # Do not credit a chunk until every destination fanout role has
                    # consumed its reciprocal payload.
                    consume_index = chunk * fx.Int32(layout.num_qp) + qp
                    ktrace.range_push(
                        "wait:s1 credit consumed",
                        fx.Int32(remote_node * layout.num_qp) + qp,
                    )
                    if lane == fx.Int32(0):
                        consumed_count = fx.Int32(
                            comm.load_i32_global_system(
                                peer_local_addr("remote_chunk_consumed", remote_node)
                                + fx.Int64(consume_index) * fx.Int64(4)
                            )
                        )
                        while consumed_count < fx.Int32(GPUS_PER_NODE):
                            consumed_count = fx.Int32(
                                _pl32(
                                    peer_local_addr(
                                        "remote_chunk_consumed", remote_node
                                    )
                                    + fx.Int64(consume_index) * fx.Int64(4)
                                )
                            )
                        comm.fence_system_acquire()
                    _cta_acquire()
                    ktrace.range_pop()
                    credit_byte = peer_window_off(
                        "remote_chunk_credit", remote_node
                    ) + fx.Int64(consume_index) * fx.Int64(8)
                    if qp_poster:
                        ktrace.range_push(
                            "S1 credit post", fx.Int32(remote_node * layout.num_qp) + qp
                        )
                        if const_expr(ATOMIC):
                            _rail.add_flag(
                                dev_comm,
                                qp,
                                fx.Int32(remote_node),
                                window_handle("remote_chunk_credit"),
                                credit_byte,
                                comm.plane_flag_delta(generation),
                                aggregate=True,
                            )
                        else:
                            _rail.put_value(
                                dev_comm,
                                qp,
                                fx.Int32(remote_node),
                                window_handle("remote_chunk_credit"),
                                credit_byte,
                                generation,
                                aggregate=True,
                            )
                        # Ring per chunk so the peer sees each credit as soon as it is
                        # earned; nothing here needs our own completion, so reap only
                        # the last request (one QP completes in order).
                        credit_req_w = _rail.flush_async(
                            dev_comm,
                            qp,
                            fx.Int32(remote_node),
                        )
                        ktrace.range_pop()
                        if chunk == fx.Int32(dispatch_chunks - 1):
                            ktrace.range_push(
                                "wait:s1 credit cq",
                                fx.Int32(remote_node * layout.num_qp) + qp,
                            )
                            _rail.wait(dev_comm, qp, credit_req_w)
                            ktrace.range_pop()
            ktrace.range_pop()

        # The role targeting this rank observes exactly eight EOS values; each
        # one covers a local source rank and its aligned remote source rank.
        if is_sealer:
            if const_expr(early_local_gmm):
                # Fan ticket 8+local_rank runs phase 1 after its fan1 work; see fanout.
                # Phase 2 permutation/sortcopy reads local padding and must follow phase 1.
                ktrace.range_push("wait:s1 sealer local eos")
                if tx == fx.Int32(0):
                    _sleep_t0(local_addr("h1_local_eos"), generation, 127)
                _cta_acquire()
                ktrace.range_pop()
            ktrace.range_push("wait:s1 sealer eos")
            if tx == fx.Int32(0):
                # Independent lane acquires followed by a CTA barrier do not
                # merge into one happens-before chain. The publishing thread
                # itself must acquire all eight communication-role releases.
                _spin_all_t0(
                    [
                        local_addr("comm_eos") + fx.Int64(peer * 8)
                        for peer in range_constexpr(GPUS_PER_NODE)
                    ],
                    generation,
                )
            _cta_acquire()
            ktrace.range_pop()
            ktrace.range_push("S1 seal", ticket)
            if const_expr(merge_small_source_tails):
                _fold_small_source_tails()
            if const_expr(split_local):
                # Remote groups; also fill local tails deferred by lazy_pad.
                _seal_pad(LOCAL_EXPERTS)
                _seal_pad(0)
            else:
                _seal_pad_par(0)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            finish_scratch = fx.recast_iter(fx.Int32, lds_raw)
            if tx == fx.Int32(0):
                tiles = buffer_ops.buffer_load(
                    buffer_ops.create_buffer_resource_from_addr(
                        local_addr("tile_alloc")
                    ),
                    fx.Int32(0),
                    vec_width=1,
                    dtype=T.i32,
                )
                if const_expr(merge_small_source_tails):
                    for worker in range_constexpr(WAVES):
                        tiles = tiles - _gb_ld(fx.Int32(worker)) * fx.Int32(G)
                fx.ptr_store(Vec.from_elements([tiles], fx.Int32), finish_scratch)
            gpu.barrier()
            tiles = Vec(fx.make_view(finish_scratch, fx.make_layout(1, 1)).load())[0]
            # Expert-major view for Stage2.  expert_count is final here and
            # expert_tile_map[e][j] is dense in j, so one thread per expert
            # expands the permutation directly.  Each expert thread
            # recomputes its own tile base from the LOCAL_EXPERTS counts
            # rather than running a scan: the counts are one cache line
            # deep and this costs no LDS and no extra barrier.
            if const_expr(split_local):
                _seal_perm((0, LOCAL_EXPERTS), tiles)
                if const_expr(merge_small_source_tails):
                    _release_fence()
                    _rq_seal_tails(0, deferred=True)
                _rq_seal_tails(LOCAL_EXPERTS)
            else:
                _seal_perm((0,), tiles, par=True)
            fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            gpu.barrier()
            if tx == fx.Int32(0):
                if const_expr(merge_small_source_tails):
                    written = fx.Int32(
                        _pl32(local_addr("gmm1_job_head") + fx.Int64(8 * 4))
                    )
                    if written != tiles // fx.Int32(G):
                        comm.atomic_add_system(error_addr, fx.Int32(1))
                ktrace.range_push("wait:s1 node mask ready")
                _spin_all_t0(
                    [
                        local_addr("node_mask_ready") + fx.Int64(mask_plane * 8)
                        for mask_plane in range_constexpr(NODES)
                    ],
                    generation,
                )
                comm.fence_system_acquire()
                ktrace.range_pop()
                buffer_ops.buffer_store(
                    tiles * fx.Int32(BM),
                    buffer_ops.create_buffer_resource_from_addr(
                        local_addr("num_valid")
                    ),
                    fx.Int32(0),
                )
                _release_fence()
                # The fence already published prior writes; a release store would write back L2 again.
                comm.store_i64_global_system_relaxed(
                    local_addr("h1_queue_eos"), generation
                )
            ktrace.range_pop()

        def _run_gemm1_job(job):
            ktrace.range_push("S1 GEMM1 job", job)
            if const_expr(PAD_SKIP):
                # Tag = padding-only 32-row tiles of the job's group: G -> no
                # real row, skip; G-1 (PSK_BM32) -> only the first tile is
                # real, run the BM32 body on it (32-row m-block pg*G, per-tile
                # expert ids; h1 rows and scale chunks are addressed per 32-row
                # tile, so GEMM2 reads them as the BM-GBM body would have
                # written them).
                ps_tag = job.shrui(fx.Int32(PSK_SHIFT))
                ps_job = _job_id(job)
                if const_expr(PSK_BM32):
                    if ps_tag == fx.Int32(G - 1):
                        ps_pg = ps_job // fx.Int32(GNB)
                        _run_gemm1_body(
                            ps_pg * fx.Int32(G * GNB) + ps_job - ps_pg * fx.Int32(GNB),
                            BM,
                            local_addr("tile_expert"),
                        )
                    else:
                        if const_expr(PSK_BM64):
                            if ps_tag == fx.Int32(1):
                                _run_gemm1_body(
                                    ps_job,
                                    2 * BM,
                                    local_addr("tile_expert_group"),
                                    row_tile=ps_job // fx.Int32(GNB) * fx.Int32(G),
                                )
                            else:
                                if ps_tag != fx.Int32(G):
                                    _run_gemm1_body(ps_job, GBM, None)
                        else:
                            if ps_tag != fx.Int32(G):
                                _run_gemm1_body(ps_job, GBM, None)
                else:
                    if ps_tag != fx.Int32(G):
                        _run_gemm1_body(ps_job, GBM, None)
            else:
                if const_expr(quarter):
                    if job >= fx.Int32(1 << PSK_SHIFT):
                        _run_gemm1_body(_job_id(job), 16, None)
                    else:
                        _run_gemm1_body(job, GBM, None)
                else:
                    _run_gemm1_body(job, GBM, None)
            # Every wave's write-through h1 stores retire here; the job's
            # group count is taken by the next _rq_claim after its barrier,
            # in the same round trip as the claim atomic.
            fx.rocdl.s_waitcnt(vmcnt=0)
            ktrace.range_pop()

        def _sort_lds(i):
            return fx.add_offset(
                fx.recast_iter(fx.Int32, lds_raw), fx.Int32(SORT_DW) + i
            )

        def _sort_group_rows(job, bm):
            """Remote order: the job's rows, remote-source rows first (stable).
            Every job of a group derives the same order from the group's arrival-order
            sources (complete once the group is queued) and its real-row count (spare
            arrival word, 0 = full group); the input rows go to LDS and
            the group's n_block 0 job writes the sorted source / weight, covered by the
            group count GEMM2 waits for. Holes are a suffix and keep their place, so
            the real-tile tags stay valid. The BM32 body keeps the arrival order."""
            sg_n = _job_id(job) % fx.Int32(GNB)
            sg_row0 = (_job_id(job) // fx.Int32(GNB)) * fx.Int32(bm)
            sg_lo = fx.Int32(node * GPUS_PER_NODE * MAX_TOKENS)
            sg_hi = sg_lo + fx.Int32(GPUS_PER_NODE * MAX_TOKENS)
            if wave == fx.Int32(0):
                rounds = []
                sg_cnt = fx.Int32(
                    comm.load_i32_global_system_relaxed(
                        local_addr("tile_row_done")
                        + fx.Int64(sg_row0 // fx.Int32(BM) + fx.Int32(1)) * fx.Int64(4)
                    )
                ).shrui(fx.Int32(8))
                for rd in range_constexpr((bm + 63) // 64):
                    i = lane + fx.Int32(rd * 64)
                    live = i < fx.Int32(bm)
                    row = sg_row0 + live.select(i, fx.Int32(0))
                    rounds.append(
                        (
                            i,
                            live,
                            comm.load_i32_published(local_addr("tile_row_source"), row),
                            comm.load_i32_published(local_addr("tile_row_input"), row),
                            comm.load_i32_published(local_addr("tile_row_weight"), row),
                        )
                    )
                sg_cnt = (sg_cnt == fx.Int32(0)).select(fx.Int32(bm), sg_cnt)
                keyed = []
                total = fx.Int32(0)
                for i, live, src, inp, wt in rounds:
                    tok = src & fx.Int32(0xFFFFFF)
                    valid = live & (i < sg_cnt)
                    src = valid.select(src, fx.Int32(INVALID_SOURCE))
                    rem = valid & ((tok < sg_lo) | (tok >= sg_hi))
                    bal = fx.Int64(_mlir_rocdl.ballot(T.i64, rem.ir_value()))
                    below = fx.Int32(
                        _mlir_rocdl.mbcnt_lo(
                            T.i32, fx.Int32(bal).ir_value(), fx.Int32(0).ir_value()
                        )
                    )
                    below = total + fx.Int32(
                        _mlir_rocdl.mbcnt_hi(
                            T.i32,
                            fx.Int32(bal >> fx.Int64(32)).ir_value(),
                            below.ir_value(),
                        )
                    )
                    total = total + fx.Int32(fx.ctpop(bal))
                    keyed.append((i, live, src, inp, wt, valid, rem, below))
                for i, live, src, inp, wt, valid, rem, below in keyed:
                    pos = i
                    if const_expr(bm != BM):
                        pos = rem.select(below, valid.select(total + i - below, i))
                    if live:
                        fx.ptr_store(inp, _sort_lds(pos))
                        if sg_n == fx.Int32(0):
                            for name, value in (
                                ("tile_row_source_sorted", src),
                                ("tile_row_weight_sorted", wt),
                            ):
                                buffer_ops.buffer_store(
                                    value,
                                    buffer_ops.create_buffer_resource_from_addr(
                                        local_addr(name)
                                    ),
                                    sg_row0 + pos,
                                    cache_modifier=_WT_META,
                                )
            gpu.barrier()
            return lambda idx: fx.Int32(fx.ptr_load(_sort_lds(idx - sg_row0)))

        def _run_gemm1_body(job, bm, eids_addr, row_tile=None):
            mind_fn = None
            if const_expr(remote_order):
                # The 64-row body sorts its whole group: GEMM2 may read the holes.
                mind_fn = _sort_group_rows(job, bm if row_tile is None else GBM)
            job_lane = lane
            if const_expr(remat_job_lane or quarter):
                job_lane = fx.Int32(
                    _llvm_d.inline_asm(
                        T.i32,
                        [tx.ir_value()],
                        "",
                        "=v,0",
                        has_side_effects=True,
                    )
                ) & fx.Int32(63)
            if const_expr(eids_addr is None):
                eids_addr = (
                    local_addr("tile_expert_group")
                    if G > 1 and bm == GBM
                    else local_addr("tile_expert")
                )
            _gemm1_body(
                lds_raw,
                local_addr("grouped_input_q"),
                local_addr("grouped_input_scale"),
                w1q,
                w1scale,
                eids_addr,
                local_addr("tile_row_input"),
                local_addr("h1_output_q"),
                local_addr("h1_output_scale"),
                job,
                job_lane,
                wave,
                fx.Int32(layout.input_capacity),
                BM=bm,
                BN=BN,
                BK=BK,
                K=HIDDEN,
                N_OUT=2 * INTER,
                NE=LOCAL_EXPERTS,
                act=activation,
                swiglu_limit=swiglu_limit,
                situ_beta=situ_beta,
                situ_linear_beta=situ_linear_beta,
                aqin_row_base=INPUT_ROW_BASE,
                aqout_row_base=H1_ROW_BASE,
                a_dtype=A_DTYPE,
                b_pf=gemm1_b_pf,
                b_spread=gemm1_b_spread,
                b_cm=gemm1_b_cm,
                lane_remat=PAD_SKIP and bm != GBM,
                a_group_ahead=g1_ahead
                and A_DTYPE == "fp8"
                and not gemm1_b_spread
                and bm in (96, 128),
                mind_fn=mind_fn,
                row_tile=row_tile,
            )

        def _job_id(job):
            # PAD_SKIP: strip the padding-tile tag (see _rq_take).
            if const_expr(PAD_SKIP or quarter):
                return job & fx.Int32((1 << PSK_SHIFT) - 1)
            return job

        def _gr_count_issue(job, inc):
            # One count per GEMM1 job (tx 0, after the CTA barrier that follows
            # every wave's vmcnt(0)); returns the old count (waited at first use).
            gr_g = _job_id(job) // fx.Int32(GNB)
            return comm.atomic_add_agent_deferred(
                local_addr("h1_grp_sync") + fx.Int64(gr_g) * fx.Int64(4), inc
            )

        def _gr_count_finish(job, gr_old):
            # The group's last job publishes the generation.
            gr_g = _job_id(job) // fx.Int32(GNB)
            gr_sync = local_addr("h1_grp_sync")
            if gr_old == fx.Int32(GNB - 1):
                # Relaxed: the other jobs' h1 stores retired write-through
                # before their counts; no L2 write-back is needed.
                comm.store_i32_global_system_relaxed(
                    gr_sync + fx.Int64(gr_g) * fx.Int64(4), fx.Int32(0)
                )
                comm.store_i32_global_system_relaxed(
                    gr_sync + fx.Int64(gr_g + fx.Int32(GR_N)) * fx.Int64(4),
                    fx.Int32(generation),
                )

        # GMM1 consumers.
        # Originally only 120 tickets >= ESSENTIAL_CTAS computed GMM1. Eight comm and
        # 128 producer CTAs exited after their work, leaving 136/256 CTAs idle throughout
        # GMM1. All CTAs already crossed the same EOS gate,
        # so allowing them all to compute preserves ordering. The closed-form
        # (consumer_index, consumer_count) bookkeeping already supports this mapping.
        is_compute = ticket >= fx.Int32(COMPUTE_FIRST)
        for _xt in _XC:
            is_compute = is_compute | (ticket == fx.Int32(_xt))
        if is_compute:
            if const_expr(not split_local):
                _rq_pad_tails()
            if const_expr(shared_pre is not None):
                shared_pre(lds_raw, generation)
            # Claim job j and queue entry q=j//GNB. Wait for its generation marker, or
            # exit once global sealing confirms q exceeds the total groups. The mailbox
            # follows GMM1 LDS without overlapping the A ring.
            rq_box = fx.add_offset(fx.recast_iter(fx.Int32, lds_raw), NC_MBOX_DW)
            rq_view = fx.make_view(rq_box, fx.make_layout(1, 1))
            rq_qa = local_addr("gmm1_ready_q")
            rq_ha = local_addr("gmm1_job_head") + fx.Int64(9 * 4)
            rq_go = fx.Int32(1) == fx.Int32(1)

            if const_expr(
                warm_keys
                and worker_blocks > WARM_FIRST
                and INTER >= 128
                and INTER % 128 == 0
            ):
                _wk_hnb = INTER // 128
                _wk_slb = 4 * HIDDEN
                _wk_lim = min(int(warm_keys), LOCAL_EXPERTS * _wk_hnb) * 34
                _wk_nb = (_wk_slb + THREADS * 16 - 1) // (THREADS * 16)
                if ticket >= fx.Int32(WARM_FIRST):
                    byte_lane = fx.Int32(
                        _llvm_d.inline_asm(
                            T.i32,
                            [tx.ir_value()],
                            "v_lshlrev_b32 $0, 4, $1",
                            "=v,v",
                            has_side_effects=True,
                        )
                    )
                    slab = ticket - fx.Int32(WARM_FIRST)
                    while slab < fx.Int32(_wk_lim):
                        gpu.barrier()
                        if tx == fx.Int32(0):
                            tag = fx.Int64(
                                comm.load_i64_global_system_relaxed(rq_qa)
                            ) >> fx.Int64(32)
                            eos = fx.Int64(
                                comm.load_i64_global_system_relaxed(
                                    local_addr("h1_queue_eos")
                                )
                            )
                            stop = ((tag == generation) | (eos >= generation)).select(
                                fx.Int32(1), fx.Int32(0)
                            )
                            fx.ptr_store(Vec.from_elements([stop], fx.Int32), rq_box)
                        gpu.barrier()
                        proceed = fx.Int32(Vec(rq_view.load())[0]) == fx.Int32(0)
                        if proceed:
                            key = slab // fx.Int32(34)
                            part = slab % fx.Int32(17)
                            half = slab // fx.Int32(17) % fx.Int32(2)
                            tile = (
                                key // fx.Int32(_wk_hnb) * fx.Int32(2 * _wk_hnb)
                                + half * fx.Int32(_wk_hnb)
                                + key % fx.Int32(_wk_hnb)
                            )
                            sc_base = w1scale + fx.Int64(tile * fx.Int32(_wk_slb))
                            base = (part == fx.Int32(16)).select(
                                sc_base,
                                w1q
                                + fx.Int64(
                                    (tile * fx.Int32(16) + part) * fx.Int32(_wk_slb)
                                ),
                            )
                            for batch in range_constexpr(_wk_nb):
                                if byte_lane < fx.Int32(_wk_slb - batch * THREADS * 16):
                                    stripe = base + fx.Int64(batch * THREADS * 16)
                                    _llvm_d.inline_asm(
                                        T.vec(4, T.i32),
                                        [byte_lane.ir_value(), stripe.ir_value()],
                                        "global_load_dwordx4 $0, $1, $2\n\ts_waitcnt vmcnt(0)",
                                        "=v,v,s",
                                        has_side_effects=True,
                                    )
                        slab = proceed.select(
                            slab + fx.Int32(worker_blocks - WARM_FIRST),
                            fx.Int32(_wk_lim),
                        )

            def _rq_take(rq_j, xn=None):
                # Thread 0: wait until claimed job rq_j's queue entry is
                # published (returns the job) or EOS shows it is past the end
                # (returns -1); acquires the entry's payload. xn=(first n-block,
                # n-blocks) (gemm1_xcd_n): the head walks only those n-blocks of
                # every entry.
                if const_expr(xn is None):
                    rq_q = rq_j // fx.Int32(GNB)
                else:
                    rq_q = rq_j // xn[1]
                rq_valid = rq_q < fx.Int32(GR_N)
                rq_safe_q = rq_valid.select(rq_q, fx.Int32(0))
                rq_ea = rq_qa + fx.Int64(rq_safe_q) * fx.Int64(8)
                # 0: waiting; 1: entry published; 3: global sealing observed (recheck after acquire).
                rq_v = _rq_entry(rq_ea, rq_valid)
                rq_e = fx.Int64(
                    comm.load_i64_global_system_relaxed(local_addr("h1_queue_eos"))
                )
                rq_st = ((rq_v >> fx.Int64(32)) == fx.Int64(generation)).select(
                    fx.Int32(1),
                    (rq_e >= fx.Int64(generation)).select(fx.Int32(3), fx.Int32(0)),
                )
                ktrace.range_push("wait:s1 g1 queue", rq_q)
                while rq_st == fx.Int32(0):
                    _mlir_rocdl.s_sleep(16)
                    rq_v = _rq_entry(rq_ea, rq_valid)
                    rq_e = fx.Int64(
                        comm.load_i64_global_system_relaxed(local_addr("h1_queue_eos"))
                    )
                    rq_st = ((rq_v >> fx.Int64(32)) == fx.Int64(generation)).select(
                        fx.Int32(1),
                        (rq_e >= fx.Int64(generation)).select(fx.Int32(3), fx.Int32(0)),
                    )
                ktrace.range_pop()
                # Only EOS-based termination needs the final allocation
                # count here. A ready entry is generation tagged; the
                # payload/metadata acquire remains below before GMM1.
                rq_in = rq_st == fx.Int32(1)
                if rq_st == fx.Int32(3):
                    _acquire_fence()
                    if const_expr(merge_small_source_tails):
                        rq_tot = fx.Int32(_pl32(local_addr("num_valid"))) // fx.Int32(
                            GBM
                        )
                    else:
                        rq_tot = fx.Int32(_pl32(local_addr("tile_alloc"))) // fx.Int32(
                            G
                        )
                    rq_in = rq_q < rq_tot
                # A successful generation-tagged read already owns this
                # entry. Only EOS needs the final allocation count; an
                # in-range EOS claim still waits for queue publication.
                rq_w = (rq_v >> fx.Int64(32)) != fx.Int64(generation)
                rq_w = rq_w & rq_in
                ktrace.range_push("wait:s1 g1 queue entry", rq_q)
                while rq_w:
                    _mlir_rocdl.s_sleep(16)
                    rq_v = _rq_entry(rq_ea, rq_valid)
                    rq_w = (rq_v >> fx.Int64(32)) != fx.Int64(generation)
                ktrace.range_pop()
                _acquire_fence()
                rq_low = fx.Int32(rq_v & fx.Int64(0xFFFFFFFF))
                if const_expr(PAD_SKIP):
                    # Job = group*GNB + n; the group's padding-tile tag
                    # (_rq_pad_tails) rides above bit PSK_SHIFT of the job.
                    rq_tag = rq_low.shrui(fx.Int32(PSK_SHIFT)) << fx.Int32(PSK_SHIFT)
                    rq_low = rq_low & fx.Int32((1 << PSK_SHIFT) - 1)
                    if const_expr(  # noqa: SIM102
                        (dispatch_rows or RM) and PSK_BM32 and G >= 2
                    ):
                        # Tag G-1 (one real tile: the BM32 body) is a PSK_BM32 job.
                        if rq_in & (rq_tag == fx.Int32(0)):
                            short = fx.Int32(
                                comm.load_i32_global_system_relaxed(
                                    local_addr("tile_row_done")
                                    + fx.Int64(rq_low * fx.Int32(G) + fx.Int32(1))
                                    * fx.Int64(4)
                                )
                            )
                            rq_tag = short << fx.Int32(PSK_SHIFT)
                if const_expr(xn is None):
                    rq_res = rq_low * fx.Int32(GNB) + rq_j - rq_q * fx.Int32(GNB)
                else:
                    rq_res = rq_low * fx.Int32(GNB) + xn[0] + rq_j - rq_q * xn[1]
                if const_expr(PAD_SKIP):
                    rq_res = rq_res | rq_tag
                if const_expr(quarter):  # noqa: SIM102
                    if rq_in:
                        sample = fx.Int32(
                            comm.load_i32_global_system_relaxed(
                                local_addr("tile_row_source")
                                + fx.Int64(rq_low * fx.Int32(BM) + fx.Int32(16))
                                * fx.Int64(4)
                            )
                        )
                        rq_res = rq_res | (sample == fx.Int32(INVALID_SOURCE)).select(
                            fx.Int32(1 << PSK_SHIFT), fx.Int32(0)
                        )
                return rq_in.select(rq_res, fx.Int32(-1))

            if const_expr(gemm1_xcd_n):
                # gemm1_xcd_n: own XCD's head first, then the next XCDs'.
                rq_xh = local_addr("gmm1_job_head") + fx.Int64(XN_HEAD * 4)
                xn_own = hw_xcc_id() & fx.Int32(7)

                def _xn_span(xn_x):
                    xn_lo = (xn_x * fx.Int32(GNB)) >> fx.Int32(3)
                    return (
                        xn_lo,
                        ((xn_x + fx.Int32(1)) * fx.Int32(GNB) >> fx.Int32(3)) - xn_lo,
                    )

                rq_ha = rq_xh + fx.Int64(xn_own) * fx.Int64(4)

            def _rq_next(rq_j):
                # rq_j: the job claimed on rq_ha.
                if const_expr(not gemm1_xcd_n):
                    return _rq_take(rq_j)
                xn_job = _rq_take(rq_j, _xn_span(xn_own))
                xn_i = fx.Int32(1)
                while (xn_job < fx.Int32(0)) & (xn_i < fx.Int32(8)):
                    xn_x = (xn_own + xn_i) & fx.Int32(7)
                    xn_job = _rq_take(
                        fx.Int32(
                            comm.atomic_add_agent(
                                rq_xh + fx.Int64(xn_x) * fx.Int64(4), fx.Int32(1)
                            )
                        ),
                        _xn_span(xn_x),
                    )
                    xn_i = xn_i + fx.Int32(1)
                return xn_job

            def _rq_claim(prev_job):
                gpu.barrier()
                if tx == fx.Int32(0):
                    # The previous job's group count and this claim go out
                    # together: one atomic round trip at the job boundary.
                    # No branch between the two atomics (a branch made LLVM wait
                    # for the first before issuing the second): with no previous
                    # job the count adds 0 to group 0's word.
                    gr_has = prev_job >= fx.Int32(0)
                    gr_job = gr_has.select(prev_job, fx.Int32(0))
                    gr_old = _gr_count_issue(
                        gr_job, gr_has.select(fx.Int32(1), fx.Int32(0))
                    )
                    rq_j = comm.atomic_add_agent_deferred(rq_ha, fx.Int32(1))
                    rocdl.sched_barrier(0)
                    rq_j = fx.Int32(rocdl.readfirstlane(T.i32, rq_j.ir_value()))
                    if gr_has:
                        _gr_count_finish(gr_job, gr_old)
                    fx.ptr_store(Vec.from_elements([_rq_next(rq_j)], fx.Int32), rq_box)
                gpu.barrier()
                rq_job = fx.Int32(
                    rocdl.readfirstlane(T.i32, fx.Int32(Vec(rq_view.load())[0]))
                )
                return rq_job

            rq_prev = fx.Int32(-1)
            while rq_go:
                rq_job = _rq_claim(rq_prev)
                rq_has = rq_job >= fx.Int32(0)
                if rq_has:
                    _run_gemm1_job(rq_job)
                rq_go = rq_has
                rq_prev = rq_job
            ktrace.range_push("wait:s1 final eos")
            if tx == fx.Int32(0):
                # In the fused path, 248 CTAs wait here after fanout for global sealing.
                # Back off polling to avoid competing with active fanout and credit CTAs for memory.
                if const_expr(gen_lds):
                    comm.spin_until_ge_i64_sleep_relaxed(
                        local_addr("h1_queue_eos"), generation, 127
                    )
                else:
                    _sleep_t0(local_addr("h1_queue_eos"), generation, 127)
            if const_expr(gen_lds):
                # Single kernel: the hand-off's per-XCD invalidate is the acquire;
                # a per-CTA one here invalidates each XCD's L2 ~31 times.
                gpu.barrier()
            else:
                _cta_acquire()
            ktrace.range_pop()
        if const_expr(gen_lds):
            # Compute CTAs passed the EOS spin above.
            eos_seen = is_compute.select(fx.Int64(1), fx.Int64(0))
            # Single fused kernel: hand generation and EOS-passed to Stage2
            # through LDS words 0/1 instead of reloading the global words there.
            if tx == fx.Int32(0):
                fx.ptr_store(
                    Vec.from_elements([generation, eos_seen], fx.Int64),
                    fx.recast_iter(fx.Int64, lds_raw),
                )
                nc_e = fx.Int32(-1)
                for _i, _t in enumerate(_NC_BASE):
                    nc_e = (ticket == fx.Int32(_t)).select(fx.Int32(_i), nc_e)
                # i32 words 4/5: this CTA's index among the GMM1-skipping CTAs
                # (-1: it ran GMM1) and their count.
                fx.ptr_store(
                    Vec.from_elements([nc_e, fx.Int32(N_NONCOMPUTE)], fx.Int32),
                    fx.add_offset(fx.recast_iter(fx.Int32, lds_raw), 4),
                )
        ktrace.range_pop()

    # No standalone Stage1 launch: single_kernel.compile_single_kernel inlines
    # s1_body into the one fused kernel; this namespace carries what it needs.
    stage1 = SimpleNamespace()
    stage1.kernel_key = kernel_key
    stage1.kernel_tags = kernel_tags
    stage1.body = s1_body
    stage1.assigned_qp_geometry = split_chunked64 and (
        RAIL_QPS,
        DCT_SEG,
        DCT,
        _GB_NB,
        F2S,
    ) == (4, 256, 128, 64, 8)
    stage1.lds_bytes = int(lds_alloc_bytes)
    stage1.threads = THREADS
    stage1.grid = int(worker_blocks)
    # Single fused kernel: where GEMM2 finds the tables-final gate and the
    # per-group h1 completion words (window byte offsets, parity-0 + plane).
    stage1.group_sync = {
        "eos_off": off("h1_queue_eos"),
        "eos_plane": plane("h1_queue_eos"),
        "sync_off": off("h1_grp_sync") + 4 * GR_N,
        "sync_plane": plane("h1_grp_sync"),
        "gemm1_tile_m": GBM,
    }
    stage1.xcd_inv_off = int(off("xcd_l2_inv"))
    stage1.buffer_regions = buffer_regions
    stage1.group_sync_tail = 4 * GR_N
    # CTAs that run GMM1 (and the fused shared experts' "pre" drain).
    stage1.compute_ctas = int(worker_blocks) - N_NONCOMPUTE
    stage1.internode_only = RM
    stage1.rm_compact = RM_COMPACT
    stage1.row_done = (
        (off("tile_row_done"), plane("tile_row_done")) if remote_order else None
    )
    # The host's pre-compile estimate (mega_moe_internode.py's qp_local_geom) cannot
    # know DCT (data-dependent) or re-derive this file's full condition; it must be
    # narrowed to the actual value before return_rows_meta/dispatch_rows is decided,
    # or a stale generic-fan2 read can land on data from an earlier generation.
    stage1.fan2_qp_local = fan2_qp_local
    return stage1


__all__ = ["compile_stage1"]
