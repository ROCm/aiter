# SPDX-License-Identifier: MIT
"""FlyDSL port of aiter main's exact 2-stage custom all-reduce (cross_device_reduce_2stage, csrc/include/
custom_all_reduce.cuh), TP8 bf16, with a free launch geometry: NWG workgroups x NWAVES waves.

Same algorithm as the HIP kernel:
  start_sync   per-workgroup flags: thread i < 8 writes this block's flag into peer i's start[block][rank] and waits
               for start[block][i] from every peer.
  stage 1      reduce-scatter of this rank's part. A block of THREADS threads covers TNUM = THREADS / 8 packs (16 B =
               8 bf16) per step: thread t loads pack (lane = t % TNUM) of rank (t / TNUM)'s input into LDS; the first
               TNUM threads add the 8 packs in rank order 0..7 in fp32, round to bf16 and store into this rank's tmp.
  end_sync     same as start, release / acquire at system scope.
  stage 2      all-gather: thread t copies pack lane of rank ((t / TNUM) + rank) % 8's tmp into the output.
The input is first copied into this rank's registered input buffer (as main does on the eager path).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as C
from aiter.ops.flydsl.kernels.comm.transport import (
    _buffer_load,
    _buffer_ptr,
    _to_sgpr_i64,
    atom_bf16_to_f32,
    atom_f32_to_bf16,
)
from aiter.ops.flydsl.kernels.tensor_shim import buf_base_i64, current_stream_arg

WORLD = 8
WAVE = 64
NB = 1024  # signal slots per rank (max workgroups)
START_OFF, END_OFF, CNT_OFF = 0, NB * WORLD, 2 * NB * WORLD
GBAR_OFF = 2 * NB * WORLD + NB  # grid-barrier counter of the fused kernel
# per-row ready flags of the fused kernel's pipe mode: [slot][owner rank][owned row], pushed by the owner
ROWF_OFF, ROWF_SLOTS, ROWF_ROWS = GBAR_OFF + 64, 16, 4096
# per-slot "reduce-scatter done" arrival counters of the fused kernel's sync1 mode
DONE_OFF = ROWF_OFF + ROWF_SLOTS * WORLD * ROWF_ROWS
# per-logical-row "gathered" flags of the fused kernel's ag mode: [slot][row], set by a local copier workgroup
AGF_OFF, AGF_SLOTS, AGF_ROWS = DONE_OFF + 64, 16, 16384
# per-(reduce-scatter workgroup, part, source rank) copy-in ready flags of the fused kernel's cpin mode
CPF_OFF, CPF_WGS, CPF_Q = AGF_OFF + AGF_SLOTS * AGF_ROWS, 512, 16
# cpq (in-kernel chunked copy-in): per-slot call epoch, per-(slot, chunk) local arrival counters, per-(slot, chunk,
# source rank) chunk-ready flags pushed by the source's last copier
CHE_OFF = CPF_OFF + CPF_WGS * CPF_Q * WORLD
CHQ_MAX = 16
CHC_OFF = CHE_OFF + 64
CHF_OFF = CHC_OFF + 64 * CHQ_MAX
# own (per-owner readiness instead of the end sync + grid barrier): per-slot call counter, per-(slot, chunk, source
# rank) chunk-ready flags of own's cpq, per-(slot, owner rank, reduce-scatter workgroup) "reduce-scatter done" flags
# pushed by the owner, per-(slot, bpre helper) "bank partials done" flags
OWN_RS, OWN_H = 256, 1024
OWN_SLOTS = 256  # slots of the own=2/4 counters (own=1/3's flag arrays: 64)
SCNT_OFF = CHF_OFF + 64 * CHQ_MAX * WORLD
OCHF_OFF = SCNT_OFF + OWN_SLOTS
OWNF_OFF = OCHF_OFF + OWN_SLOTS * CHQ_MAX * WORLD
HF_OFF = OWNF_OFF + 64 * WORLD * OWN_RS
# gs (gather stream on top of own): per-(slot, copier workgroup) progress word epoch * 1024 + chunks done
GP_OFF = HF_OFF + 64 * OWN_H
# ts (diagnostic): per-workgroup s_memrealtime stamps of the fused kernel, [workgroup][8 events] i64 (word offset even)
TS_OFF, TS_EV = GP_OFF + 64 * OWN_RS, 8
# own=2: per-(slot, owner rank) reduce-scatter arrival counters (remote atomics by the owner's reduce-scatter
# workgroups), per-slot helper arrival counter, per-(slot, chunk) gs copier arrival counters
OCNT_OFF = TS_OFF + NB * TS_EV * 2
HCNT_OFF = OCNT_OFF + OWN_SLOTS * WORLD
GCNT_OFF, GCNT_Q = HCNT_OFF + OWN_SLOTS, 1024
# gsd: per-slot work-grab counter of the gs copiers (dynamic chunk items)
GRAB_OFF = GCNT_OFF + OWN_SLOTS * GCNT_Q
# rsd: per-slot work-grab counter of the reduce-scatter workgroups (dynamic iteration items)
RGRAB_OFF = GRAB_OFF + OWN_SLOTS
# own's cpq chunk arrival counters (own slots; reset by the last copier of a chunk)
OCHC_OFF = RGRAB_OFF + OWN_SLOTS
# ovl: per-(slot, owner rank) threshold arrival counters on every rank (remote atomics: a reduce-scatter workgroup of
# the owner adds 1 once all its items below the last ovl chunks are complete)
ATH_OFF = OCHC_OFF + OWN_SLOTS * CHQ_MAX
# pm (production form of own=2/4's dynamic-work counters): two banks per slot of the gsd / rsd grab counters and the
# gs per-chunk counters, picked by the call epoch's parity; call e zeroes bank (e + 1) % 2 (last used by call e - 1,
# finished on this rank), so every call counts from zero whatever its M
PGRAB_OFF = ATH_OFF + OWN_SLOTS * WORLD
PRGRAB_OFF = PGRAB_OFF + OWN_SLOTS * 2
PGCNT_OFF = PRGRAB_OFF + OWN_SLOTS * 2
# p2d (dynamic phase-2 rows of the fused kernel): per-slot (grab counter, done counter), local, zeroed by the last
# workgroup of every call
P2D_OFF = PGCNT_OFF + OWN_SLOTS * 2 * GCNT_Q
FLAG_WORDS = P2D_OFF + 64 * 2


def _ld16(base_i64, pack):
    """16-byte global load of pack index *pack* (i32) from base."""
    return fx.generic_load(C._ptr_plus(base_i64, pack * fx.Int32(4), 4), count=4)


def _st16(base_i64, pack, vec):
    fx.generic_store(C._ptr_plus(base_i64, pack * fx.Int32(4), 4), vec)


def build(npacks, nwg, nwaves, rank, world=WORLD):
    NPACKS = int(npacks)
    NWG = int(nwg)
    NWAVES = int(nwaves)
    RANK = int(rank)
    WORLD = int(
        world
    )  # TP size; the flag layout keeps the TP8 slots (bid * WORLD + rank < NB * 8)
    THREADS = NWAVES * WAVE
    TNUM = THREADS // WORLD
    PART = NPACKS // WORLD
    START = RANK * PART
    END = START + PART
    assert NPACKS % WORLD == 0, "packs must split evenly over the ranks"
    STRIDE = NWG * TNUM
    ITER = (PART + STRIDE - 1) // STRIDE  # uniform trip count per block, tail masked

    @fx.struct
    class Shared:
        stage: fx.Array[fx.Int32, THREADS * 4, 16]

    @flyc.kernel(
        name=f"ar2s_fly_n{NPACKS}_g{NWG}_w{NWAVES}_r{RANK}"
        + (f"_W{WORLD}" if WORLD != 8 else ""),
        known_block_size=[THREADS, 1, 1],
    )
    def ar2s_kernel(
        in_tab: fx.Tensor, tmp_tab: fx.Tensor, flag_tab: fx.Tensor, out_ptr: fx.Tensor
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        warp_id = tid // fx.Int32(TNUM)
        lane = tid % fx.Int32(TNUM)
        sh = fx.SharedAllocator().allocate(Shared).peek().stage.ptr

        it_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(in_tab)), T.i64, 8)
        tt_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(tmp_tab)), T.i64, 8)
        ft_tab = _buffer_ptr(_to_sgpr_i64(buf_base_i64(flag_tab)), T.i64, 8)
        out_base = buf_base_i64(out_ptr)

        my_flags = _buffer_load(ft_tab, fx.Int32(RANK), 1, fx.Int64)[0]
        my_tmp = _buffer_load(tt_tab, fx.Int32(RANK), 1, fx.Int64)[0]
        peer_sel = (tid < fx.Int32(WORLD)).select(tid, fx.Int32(0))
        peer_flags = _buffer_load(ft_tab, peer_sel, 1, fx.Int64)[0]
        src_in = _buffer_load(it_tab, warp_id, 1, fx.Int64)[
            0
        ]  # stage 1: rank warp_id's input
        g_rank = (warp_id + fx.Int32(RANK)) % fx.Int32(WORLD)
        src_tmp = _buffer_load(tt_tab, g_rank, 1, fx.Int64)[
            0
        ]  # stage 2: rank g_rank's tmp

        cnt_addr = my_flags + ((fx.Int32(CNT_OFF) + bid) * fx.Int32(4)).to(fx.Int64)
        flag = C.load_i32_global_system(cnt_addr) + fx.Int32(1)

        # start_sync
        if tid < fx.Int32(WORLD):
            C.store_i32_global_system_monotonic(
                peer_flags
                + (
                    (fx.Int32(START_OFF) + bid * fx.Int32(WORLD) + fx.Int32(RANK))
                    * fx.Int32(4)
                ).to(fx.Int64),
                flag,
            )
            C.spin_until_ge_i32_system(
                my_flags
                + (
                    (fx.Int32(START_OFF) + bid * fx.Int32(WORLD) + tid) * fx.Int32(4)
                ).to(fx.Int64),
                flag,
            )
        rocdl.s_barrier()

        # stage 1: reduce-scatter into this rank's tmp
        it = fx.Int32(0)
        while it < fx.Int32(ITER):
            idx = fx.Int32(START) + bid * fx.Int32(TNUM) + lane + it * fx.Int32(STRIDE)
            live = idx < fx.Int32(END)
            v = _ld16(src_in, live.select(idx, fx.Int32(START)))
            for e in range_constexpr(4):
                fx.ptr_store(v[e], sh + fx.Int64(tid * fx.Int32(4) + fx.Int32(e)))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            if warp_id == fx.Int32(0):
                acc = atom_bf16_to_f32(
                    fx.Vector.from_elements(
                        [
                            fx.Int32(sh[lane * fx.Int32(4) + fx.Int32(e)])
                            for e in range_constexpr(4)
                        ],
                        fx.Int32,
                    )
                )
                for r in range_constexpr(1, WORLD):
                    base = (fx.Int32(r * TNUM) + lane) * fx.Int32(4)
                    acc = acc + atom_bf16_to_f32(
                        fx.Vector.from_elements(
                            [
                                fx.Int32(sh[base + fx.Int32(e)])
                                for e in range_constexpr(4)
                            ],
                            fx.Int32,
                        )
                    )
                if live:
                    _st16(my_tmp, idx - fx.Int32(START), atom_f32_to_bf16(acc))
            rocdl.s_waitcnt(lgkmcnt=0)
            rocdl.s_barrier()
            it = it + fx.Int32(1)

        # end_sync: release this block's tmp writes, acquire the peers'
        rocdl.s_waitcnt(vmcnt=0)
        rocdl.s_barrier()
        flag2 = flag + fx.Int32(1)
        if tid < fx.Int32(WORLD):
            C.store_i32_global_system_release(
                peer_flags
                + (
                    (fx.Int32(END_OFF) + bid * fx.Int32(WORLD) + fx.Int32(RANK))
                    * fx.Int32(4)
                ).to(fx.Int64),
                flag2,
            )
            C.spin_until_ge_i32_system(
                my_flags
                + ((fx.Int32(END_OFF) + bid * fx.Int32(WORLD) + tid) * fx.Int32(4)).to(
                    fx.Int64
                ),
                flag2,
                acquire=True,
            )
        rocdl.s_barrier()
        if tid == fx.Int32(0):
            C.store_i32_global_system_monotonic(cnt_addr, flag2)

        # stage 2: all-gather
        it2 = fx.Int32(0)
        while it2 < fx.Int32(ITER):
            idx = bid * fx.Int32(TNUM) + lane + it2 * fx.Int32(STRIDE)
            if idx < fx.Int32(PART):
                _st16(out_base, g_rank * fx.Int32(PART) + idx, _ld16(src_tmp, idx))
            it2 = it2 + fx.Int32(1)

    @flyc.jit
    def launch(
        in_tab,
        tmp_tab,
        flag_tab,
        out_ptr,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        ar2s_kernel(in_tab, tmp_tab, flag_tab, out_ptr).launch(
            grid=(fx.Int64(NWG), 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    return launch


class FlyAR2Stage:
    """IPC buffers (registered input, tmp, flags) on a symmetric heap and the launch, one per (group, max size)."""

    def __init__(
        self, group, device, rank, max_numel, world=WORLD, data_mem="finegrained"
    ):
        from aiter.ops.flydsl.communication_ops_host_utils import IpcSymmetricHeap

        self.rank = int(rank)
        self.device = device
        self.max_numel = int(max_numel)
        self.world = int(world)
        assert 2 <= self.world <= WORLD, "the flag layout has TP8 slots"
        from aiter.ops.flydsl.ipc_heap import IpcHeap

        def heap(memory):
            return IpcSymmetricHeap(
                rank=rank,
                world_size=self.world,
                device=device,
                group=group,
                memory=memory,
            )

        if data_mem in ("coarse_in", "coarse"):
            # hipDeviceMallocDefault (coarse-grained, L2-cached) input buffer, as production CA's torch.empty input
            # pool; the tmp too ("coarse") or uncached like CA's meta buffer that holds its tmp ("coarse_in")
            self.heap_data = heap("finegrained")
            self.heap_data._flags = IpcHeap._HIP_DEVICE_MALLOC_DEFAULT
            self.heap_tmp = self.heap_data if data_mem == "coarse" else heap("uncached")
        else:
            self.heap_data = heap(data_mem)
            self.heap_tmp = self.heap_data
        self.heap_flag = heap("uncached")
        self.inbuf = self.heap_data.create_tensor((self.max_numel,), torch.bfloat16)
        self.tmp = self.heap_tmp.create_tensor(
            (self.max_numel // self.world + 64,), torch.bfloat16
        )
        self.flags = self.heap_flag.create_tensor((FLAG_WORDS,), torch.int32)
        self.flags.zero_()
        torch.cuda.synchronize(device)
        self._heaps = (
            [self.heap_data]
            + ([self.heap_tmp] if self.heap_tmp is not self.heap_data else [])
            + [self.heap_flag]
        )
        for h in self._heaps:
            h.publish()
        self.in_tab = self.heap_data.p2p_table(self.inbuf)
        self.tmp_tab = self.heap_tmp.p2p_table(self.tmp)
        self.flag_tab = self.heap_flag.p2p_table(self.flags)
        self._launch = {}

    def all_reduce(self, inp, out, nwg, nwaves):
        n = inp.numel()
        assert (
            n <= self.max_numel
            and n % (self.world * 8) == 0
            and inp.dtype == torch.bfloat16
        )
        self.inbuf[:n].copy_(inp.view(-1))  # copy-in, as main's eager path
        key = (n, int(nwg), int(nwaves))
        args = (
            self.in_tab,
            self.tmp_tab,
            self.flag_tab,
            out,
            current_stream_arg(inp.device),
        )
        if (cf := self._launch.get(key)) is None:
            # compile once per geometry: a plain call of a @flyc.jit function re-traces it (ms of host time)
            cf = flyc.compile(build(n // 8, nwg, nwaves, self.rank, self.world), *args)
            self._launch[key] = cf
        else:
            cf(*args)
        return out

    def close(self):
        for h in self._heaps:
            h.close()
