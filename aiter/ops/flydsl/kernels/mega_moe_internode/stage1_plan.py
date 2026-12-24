# SPDX-License-Identifier: MIT
"""Compile-time Stage1 dispatch geometry and persistent CTA roles.

Only Python constants cross this boundary. Window addresses, generation and
per-lane offsets are still formed by the device code at their use sites.
"""

from dataclasses import dataclass

# One resident 8-wave CTA per CU. Ticket 0 handles CCO and rail credits.
WORKER_BLOCKS = 256
CCO_TICKET = 0
WAVES = 8
THREADS = 64 * WAVES


@dataclass(frozen=True)
class DispatchPlan:
    fanout_ctas_per_dest: int
    rail_qps: int
    remote_shards: int
    batch_tokens: int
    segment_tokens: int
    chunk_tokens: int
    post_bounds: tuple[int, ...]
    split_chunked64: bool

    @property
    def assigned_qp_geometry(self) -> bool:
        return self.split_chunked64 and (
            self.rail_qps,
            self.segment_tokens,
            self.chunk_tokens,
            self.batch_tokens,
            self.remote_shards,
        ) == (4, 256, 128, 64, 8)


def build_dispatch_plan(
    layout, *, split_local: bool, fanout_ctas_per_dest: int, dispatch_split: tuple = ()
) -> DispatchPlan:
    """Resolve token batches, QP segments and the cumulative progress protocol."""
    width = int(layout.gpus_per_node)
    shards = int(fanout_ctas_per_dest)
    tokens = int(layout.max_tokens)
    if shards < 2:
        raise ValueError(
            "fanout_ctas_per_dest must be >= 2 (T0 does not take a fanout shard)"
        )
    if width * shards > WORKER_BLOCKS:
        raise ValueError(
            f"fanout_ctas_per_dest must satisfy 1 <= GPUS_PER_NODE*shards <= {WORKER_BLOCKS}"
        )
    # Each poster borrows a nonzero destination's first shard. Keep one
    # destination for T0 even on a four-GPU logical node.
    qps = min(4, width - 1)
    if int(layout.num_qp) < qps:
        raise ValueError("rail_qps must be <= num_qp")
    remote = 1 << ((shards - 1).bit_length() - 1) if split_local else 0
    # One CTA batch fits a tile group and covers at most the tokens of the
    # shortest fanout stride. Round to whole waves for payload staging.
    rows = int(layout.gemm1_tile_m)
    stride = max(1, shards - 2)
    if remote:
        stride = min(stride, remote)
    needed = -(-tokens // stride)
    max_waves = min(THREADS // int(layout.topk), rows) // WAVES
    batch = min(max_waves, -(-needed // WAVES)) * WAVES
    segment = -(-tokens // qps)
    single_chunk = int(layout.world_size) // width == 2 and layout.dispatch_chunks == 1
    split64 = (
        single_chunk
        and width == 8
        and split_local
        and 128 <= segment <= 256
        and layout.topk <= 8
        and shards > qps
        and rows >= 64
    )
    minimum, maximum = 128, 256
    bounds = ()
    if split64:
        batch = minimum = 64
    elif (
        dispatch_split
        and not split_local
        and single_chunk
        and width == 8
        and int(dispatch_split[1]) <= batch
    ):
        # Small leading posts let fan2 start while the NIC sends the rest.
        # Each non-final post rings its own doorbell to preserve WQE order.
        maximum = int(dispatch_split[0])
        batch = minimum = int(dispatch_split[1])
        bounds = tuple(map(int, dispatch_split[2:]))

    # Split only if at least two whole chunks fit and each holds whole
    # batches. Otherwise keep one transfer and plain generation per QP.
    chunk = 0
    if single_chunk and batch >= minimum:
        size = maximum
        while size >= batch and (size > segment // 2 or size % batch):
            size //= 2
        if size >= batch:
            chunk = size
            segment = -(-segment // chunk) * chunk
            # Two WQEs per chunk plus final ready words. The deferred doorbell
            # must stay within half of MORI's 128-entry send queue.
            wqes = 2 * (segment // chunk) + -(-int(layout.num_qp) // qps)
            if wqes > 64:
                raise ValueError(
                    f"chunked dispatch posts {wqes} WQEs per QP before one doorbell (limit 64)"
                )
    return DispatchPlan(shards, qps, remote, batch, segment, chunk, bounds, split64)


@dataclass(frozen=True)
class Stage1Tickets:
    compute_first: int
    warm_first: int
    extra_consumers: tuple[int, ...]
    noncompute: tuple[int, ...]
    local_seal_shard: int
    spare: int
    separate_sealer: bool


def stage1_tickets(layout, dispatch: DispatchPlan, *, local_rank: int) -> Stage1Tickets:
    """Assign fanout, local sealing, GEMM1 and early SDMA planning roles."""
    width = int(layout.gpus_per_node)
    fanout_ctas_per_dest = dispatch.fanout_ctas_per_dest
    essential = width + min(128, int(layout.max_tokens))
    compute = min(8, essential)
    warm = max(essential, width * fanout_ctas_per_dest)
    remote = dispatch.remote_shards
    # Split rows let the early tickets rejoin GEMM1 except T0 and the
    # finisher. The remaining tickets can plan SDMA while GEMM1 runs.
    extra = tuple(t for t in range(1, compute) if remote and t != local_rank)
    noncompute = tuple(t for t in range(compute) if t not in extra)
    # T0 and tickets 1..rail_qps skip their first shard. Place local
    # sealing outside the remote fanout pool when a spare shard exists.
    shard = remote + int(local_rank <= dispatch.rail_qps)
    if not remote or shard >= fanout_ctas_per_dest:
        shard = 1
    spare = max(warm, compute + 1)
    separate = (
        layout.gemm1_tile_m // layout.block_m == 3
        and not remote
        and local_rank == CCO_TICKET
        and WORKER_BLOCKS - 1 > spare
    )
    return Stage1Tickets(compute, warm, extra, noncompute, shard, spare, separate)


@dataclass(frozen=True)
class RouteBatch:
    """LDS dword offsets and per-wave payload limits for one fanout batch."""

    lanes: int
    counts: int
    bases: int
    hits: int
    physical: int
    owned_group: int
    owned_base: int
    rows_per_wave: int
    loads_per_row: int
    ahead: int

    # Arrival tickets have been read. Reuse a word in their reserved prefix.
    accept = 4

    @property
    def chunk_ahead(self) -> int:
        # Chunked fanout keeps the batch-loop state live across payload loads.
        return min(self.ahead, 2)


def route_batch(layout, tokens: int, payload_rows: int) -> RouteBatch:
    """Lay out counts, reservations, hits and the two group maps in shared LDS."""
    experts = int(layout.local_experts)
    lanes = tokens * int(layout.topk)
    assert tokens >= WAVES and tokens % WAVES == 0 and lanes <= THREADS
    assert experts + tokens <= THREADS, "P0 clears hits after the expert counts"
    assert tokens <= layout.gemm1_tile_m, "token batch must fit one tile group"
    assert layout.wire.payload_bytes % 16 == 0
    assert (
        layout.region("grouped_input_scale").nbytes // layout.parity_depth
        == int(layout.input_capacity) * layout.wire.scale_bytes
    ), "input scales must fit the grouped_input_scale region"

    counts = 16
    bases = counts + experts
    hits = bases + experts
    physical = hits + tokens
    # First and last group for each expert, then P2's own group ID and base.
    owned_group = physical + 2 * experts
    owned_base = owned_group + experts
    rows = tokens // WAVES
    # A wave moves 64 lanes of four dwords per load.
    loads = (layout.wire.payload_bytes // 16 + 63) // 64
    return RouteBatch(
        lanes,
        counts,
        bases,
        hits,
        physical,
        owned_group,
        owned_base,
        rows,
        loads,
        min(payload_rows or 3, rows),
    )
