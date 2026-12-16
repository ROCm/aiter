"""Stream-ordered peer gather with reusable per-rank staging buffers."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx

from . import communication_ops_utils as comm


@cache
def build_peer_gather(device, rank, world, rank_major=False):
    """Publish staged data, read it on every peer, then release the storage."""
    @flyc.kernel
    def stage_peer_input(data: fx.Tensor, peers: fx.Tensor, size: fx.Int32):
        index = fx.block_idx.x * 256 + fx.thread_idx.x
        if index < size:
            comm.store_i32_global(peers[rank] + 128 + fx.Int64(index) * 4, data[index])

    @flyc.kernel
    def peer_barrier(peers: fx.Tensor, epoch: fx.Tensor):
        lane = fx.thread_idx.x
        generation = epoch[0] + fx.Int64(1)
        if lane < world:
            comm.store_i64_global_system(peers[lane] + rank * 8, generation)
        fx.barrier()
        if lane < world:
            comm.spin_until_ge_i64(peers[rank] + fx.Int64(lane) * 8, generation)
            comm.fence_acquire(fx.rocdl.SyncScope.OneAs)
        fx.barrier()
        if lane == 0:
            epoch[0] = generation

    @flyc.kernel
    def gather_peer_rows(
        peers: fx.Tensor, output: fx.Tensor, size: fx.Int32, width: fx.Int32,
    ):
        index = fx.block_idx.x * 256 + fx.thread_idx.x
        source = fx.block_idx.y
        if index < size:
            if fx.const_expr(rank_major):
                target = source * size + index
            else:
                target = (index // width * world + source) * width + index % width
            output[target] = comm.load_i32_system(peers[source] + 128, index)

    @flyc.jit
    def launch(
        data: fx.Tensor, peers: fx.Tensor, epoch: fx.Tensor, output: fx.Tensor,
        size: fx.Int32, width: fx.Int32, stream: fx.Stream,
    ):
        blocks = (size + 255) // 256
        stage_peer_input(data, peers, size).launch(
            grid=(blocks, 1, 1), block=(256, 1, 1), stream=stream
        )
        peer_barrier(peers, epoch).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
        gather_peer_rows(peers, output, size, width).launch(
            grid=(blocks, world, 1), block=(256, 1, 1), stream=stream
        )
        peer_barrier(peers, epoch).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    return launch
