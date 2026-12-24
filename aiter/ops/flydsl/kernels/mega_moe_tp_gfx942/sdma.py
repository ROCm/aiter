# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# ruff: noqa: I001
# fmt: off

import ctypes
import fcntl
import os
import struct

import flydsl.expr as fx
import torch
from flydsl.expr import rocdl

from .common import _DROP, SYS, _ld64, _load, _loop, _rsrc, _uniform
from .common import _store as _raw_store


RING_BYTES = 1 << 16
PAGE_BYTES = 4096
WPTR, RPTR, DONE = 0, 64, 128
DESC_BYTES = 32
SLOT = 32
NOP = 0


def _i32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >> 31 else v


def _lo(a):
    return _i32(a) if isinstance(a, int) else fx.Int32(fx.Int64(a))


def _hi(a):
    return _i32(a >> 32) if isinstance(a, int) else fx.Int32(fx.Int64(a) >> 32)


def copy_linear(src, dst, nbytes):
    return [1, fx.Int32(nbytes) - 1, 0, _lo(src), _hi(src), _lo(dst), _hi(dst)]


def fence(addr, value):
    return [5, _lo(addr), _hi(addr), value]


def poll(addr, value):
    return [_i32(8 | (3 << 28) | (1 << 31)), _lo(addr), _hi(addr), value, _i32(0xFFFFFFFF), 4 | (0xFFF << 16)]


def nops(n):
    return [NOP] * n


def _store(rsrc, words, voffset):
    _raw_store(rsrc, [fx.Uint32(fx.Int32(w)) for w in words], voffset, SYS)


def _w64(v):
    v = fx.Int64(v)
    return [fx.Int32(v), fx.Int32(v >> 32)]


class Ring:
    def __init__(self, desc, q, lane, nq):
        table = _rsrc(desc, nq * DESC_BYTES)
        row = fx.Int32(q) * DESC_BYTES
        self.page_address = _ld64(table, row + 8)
        self.ring = _rsrc(_ld64(table, row), RING_BYTES)
        self.page = _rsrc(self.page_address, PAGE_BYTES)
        self.bell = _rsrc(_ld64(table, row + 16), 8)
        self.done_address = self.page_address + DONE
        self.lane = lane

    def wptr(self):
        return _ld64(self.page, WPTR, SYS)

    def done(self):
        return fx.Int32(_uniform(_load(self.page, DONE, 0, 1, aux=SYS)[0]))

    def place(self, wptr, nbytes):
        start = fx.Int32(wptr) & (RING_BYTES - 1)
        wraps = (start + nbytes) > RING_BYTES
        pad = wraps.select(RING_BYTES - start, fx.Int32(0))
        return wraps.select(fx.Int32(0), start), pad, wptr + fx.Int64(pad + nbytes)

    def pad(self, wptr, pad):
        start = fx.Int32(wptr) & (RING_BYTES - 1)
        _loop(self.lane, pad >> 4, 64, lambda i: _store(self.ring, nops(4), start + i * 16))

    def store(self, offset, words, live=None):
        assert len(words) % 4 == 0, len(words)
        for i in range(0, len(words), 4):
            at = offset + 4 * i
            _store(self.ring, words[i : i + 4], at if live is None else live.select(at, fx.Int32(_DROP)))

    def commit(self, new_wptr):
        first = self.lane == 0
        rocdl.s_waitcnt(vmcnt=0)
        _store(self.page, _w64(new_wptr), first.select(fx.Int32(WPTR), fx.Int32(_DROP)))
        rocdl.s_waitcnt(vmcnt=0)
        _store(self.bell, _w64(new_wptr), first.select(fx.Int32(0), fx.Int32(_DROP)))
        rocdl.s_waitcnt(vmcnt=0)


_KFD_CREATE_QUEUE = (3 << 30) | (96 << 16) | (0x4B << 8) | 0x02
_KFD_DESTROY_QUEUE = (3 << 30) | (8 << 16) | (0x4B << 8) | 0x03
_CQ_FMT = "<QQQQIIIIIIQQQIIII"
_QUEUE_TYPE_SDMA_BY_ENG_ID = 4
_TOPOLOGY = "/sys/class/kfd/kfd/topology/nodes"
_POOL_EXECUTABLE, _POOL_UNCACHED = 1 << 2, 1 << 3
_AGENT_INFO_DEVICE, _AGENT_INFO_BDFID, _AGENT_INFO_DOMAIN = 17, 0xA006, 0xA00F

_AGENT_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
_POOL_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p)
_LIBS = {}


def _runtime(name, sonames):
    lib = _LIBS.get(name)
    if lib is None:
        for soname in sonames:
            try:
                lib = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError(f"SDMA queues: {name} runtime not loaded in this process")
        _LIBS[name] = lib
    return lib


def _hip():
    return _runtime("hip", ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"))


def _hsa():
    hsa = _runtime("hsa", ("libhsa-runtime64.so.1", "libhsa-runtime64.so"))
    if getattr(hsa, "_sdma_typed", False):
        return hsa
    hsa._sdma_typed = True
    hsa.hsa_iterate_agents.argtypes = [_AGENT_CB, ctypes.c_void_p]
    hsa.hsa_agent_get_info.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p]
    hsa.hsa_amd_agent_iterate_memory_pools.argtypes = [ctypes.c_uint64, _POOL_CB, ctypes.c_void_p]
    hsa.hsa_amd_memory_pool_get_info.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p]
    hsa.hsa_amd_memory_pool_allocate.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    hsa.hsa_amd_memory_pool_free.argtypes = [ctypes.c_void_p]
    hsa.hsa_amd_memory_fill.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_size_t]
    return hsa


def _check_hsa(what, status):
    if status != 0:
        raise RuntimeError(f"SDMA queues: {what} failed (hsa_status {status:#x})")


def _kfd_fd():
    for name in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{name}") == "/dev/kfd":
                return int(name)
        except OSError:
            continue
    raise RuntimeError("SDMA queues: no /dev/kfd descriptor in this process")


def _bdf(index):
    buf = ctypes.create_string_buffer(64)
    hip = _hip()
    hip.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    if hip.hipDeviceGetPCIBusId(buf, 64, index) != 0:
        raise RuntimeError(f"SDMA queues: hipDeviceGetPCIBusId({index}) failed")
    dom, bus, rest = buf.value.decode().split(":")
    dev, fn = rest.split(".")
    return int(dom, 16), (int(bus, 16) << 8) | (int(dev, 16) << 3) | int(fn, 16)


def _props(path):
    props = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                try:
                    props[parts[0]] = int(parts[1])
                except ValueError:
                    pass
    return props


def _nodes():
    out = {}
    for n in os.listdir(_TOPOLOGY):
        try:
            with open(f"{_TOPOLOGY}/{n}/gpu_id") as f:
                gpu_id = int(f.read().strip() or 0)
            if gpu_id:
                out[gpu_id] = (n, _props(f"{_TOPOLOGY}/{n}/properties"))
        except (OSError, ValueError):
            continue
    return out


def kfd_gpu_id(device_index):
    key = _bdf(device_index)
    for gpu_id, (_, props) in _nodes().items():
        if (props.get("domain", 0), props.get("location_id")) == key:
            return gpu_id
    raise RuntimeError(f"SDMA queues: no KFD node at PCI location {key}")


def recommended(gpu_id, peer_gpu_id):
    nodes = _nodes()
    if gpu_id not in nodes or peer_gpu_id not in nodes:
        return []
    src, props = nodes[gpu_id]
    dst = nodes[peer_gpu_id][0]
    links = f"{_TOPOLOGY}/{src}/io_links"
    for link in sorted(os.listdir(links)):
        try:
            lp = _props(f"{links}/{link}/properties")
        except (OSError, ValueError):
            continue
        if str(lp.get("node_to")) == dst:
            mask = lp.get("recommended_sdma_engine_id_mask", 0)
            top = 2 + props.get("num_sdma_xgmi_engines", 0)
            return [e for e in range(2, top) if mask >> e & 1]
    return []


def push_engines(gpu_id, peer_gpu_ids, engines=None):
    used = []
    if engines:
        for peer in peer_gpu_ids:
            rec = [e for e in recommended(gpu_id, peer) if e in engines]
            used.append(min(rec + list(engines), key=lambda e: (used.count(e), e not in rec)))
        return used
    xgmi = _nodes()[gpu_id][1].get("num_sdma_xgmi_engines", 0)
    for peer in peer_gpu_ids:
        rec = [e for e in recommended(gpu_id, peer) if e not in used]
        free = [e for e in range(2, 2 + xgmi) if e not in used]
        if not rec and not free:
            raise RuntimeError(f"SDMA queues: no xGMI engine left for gpu {gpu_id} -> {peer}")
        used.append(rec[0] if rec else free[0])
    return used


def _agent_pool(key):
    hsa, agents, pools = _hsa(), [], []

    def visit_agent(agent, _data):
        kind, bdf, dom = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
        if hsa.hsa_agent_get_info(agent, _AGENT_INFO_DEVICE, ctypes.byref(kind)) == 0 and kind.value == 1:
            hsa.hsa_agent_get_info(agent, _AGENT_INFO_BDFID, ctypes.byref(bdf))
            hsa.hsa_agent_get_info(agent, _AGENT_INFO_DOMAIN, ctypes.byref(dom))
            if (dom.value, bdf.value) == key:
                agents.append(agent)
        return 0

    def visit_pool(pool, _data):
        segment, flags, alloc = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_bool()
        hsa.hsa_amd_memory_pool_get_info(pool, 0, ctypes.byref(segment))
        hsa.hsa_amd_memory_pool_get_info(pool, 1, ctypes.byref(flags))
        hsa.hsa_amd_memory_pool_get_info(pool, 5, ctypes.byref(alloc))
        if segment.value == 0 and flags.value & 4 and alloc.value:
            pools.append(pool)
        return 0

    agent_cb, pool_cb = _AGENT_CB(visit_agent), _POOL_CB(visit_pool)
    _check_hsa("hsa_iterate_agents", hsa.hsa_iterate_agents(agent_cb, None))
    if not agents:
        raise RuntimeError(f"SDMA queues: no HSA agent at PCI location {key}")
    _check_hsa("hsa_amd_agent_iterate_memory_pools", hsa.hsa_amd_agent_iterate_memory_pools(agents[0], pool_cb, None))
    if not pools:
        raise RuntimeError("SDMA queues: no coarse-grained VRAM pool")
    return agents[0], pools[0]


def _mapping_at(offset):
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 6 and parts[5] == "/dev/kfd" and int(parts[2], 16) == offset:
                return int(parts[0].split("-")[0], 16)
    return 0


class _Queue:
    def __init__(self, kfd, gpu_id, pool, engine):
        hsa = _hsa()
        self.kfd, self.engine, self.ring, self.page, self.qid = kfd, engine, None, None, None
        try:
            self.ring = self._alloc(hsa, pool, RING_BYTES)
            self.page = self._alloc(hsa, pool, PAGE_BYTES)
            fields = (self.ring, self.page + WPTR, self.page + RPTR, 0, RING_BYTES, gpu_id)
            fields += (_QUEUE_TYPE_SDMA_BY_ENG_ID, 100, 15, 0, 0, 0, 0, 0, 0, engine, 0)
            args = bytearray(struct.pack(_CQ_FMT, *fields))
            fcntl.ioctl(kfd, _KFD_CREATE_QUEUE, args, True)
            fields = struct.unpack(_CQ_FMT, args)
            self.qid = fields[9]
            offset = fields[3]
            frame = _mapping_at(offset & ~0x1FFF)
            if not frame:
                raise RuntimeError(
                    f"SDMA queues: doorbell page {offset & ~0x1FFF:#x} not mapped (no ROCr queue on the device yet)"
                )
            self.doorbell = frame + (offset & 0x1FFF)
        except Exception:
            self.destroy()
            raise

    @staticmethod
    def _alloc(hsa, pool, nbytes):
        ptr = ctypes.c_void_p()
        flags = _POOL_EXECUTABLE | _POOL_UNCACHED
        status = hsa.hsa_amd_memory_pool_allocate(pool, nbytes, flags, ctypes.byref(ptr))
        _check_hsa("hsa_amd_memory_pool_allocate", status)
        _check_hsa("hsa_amd_memory_fill", hsa.hsa_amd_memory_fill(ptr, 0, nbytes // 4))
        return ptr.value

    def destroy(self):
        hsa = _hsa()
        if self.qid is not None:
            fcntl.ioctl(self.kfd, _KFD_DESTROY_QUEUE, bytearray(struct.pack("<II", self.qid, 0)), True)
            self.qid = None
        for name in ("ring", "page"):
            ptr = getattr(self, name)
            if ptr:
                hsa.hsa_amd_memory_pool_free(ctypes.c_void_p(ptr))
                setattr(self, name, None)


class SdmaQueues:
    def __init__(self, device, engines):
        self.device, self.engines = device, list(engines)
        torch.empty(1, device=device).fill_(0)
        torch.cuda.synchronize(device)
        key = _bdf(device.index)
        _, self.pool = _agent_pool(key)
        self.kfd = _kfd_fd()
        self.queues = []
        self.desc = torch.zeros(max(1, len(self.engines)), DESC_BYTES // 8, dtype=torch.int64, device=device)
        try:
            gpu_id = kfd_gpu_id(device.index)
            for e in self.engines:
                self.queues.append(_Queue(self.kfd, gpu_id, self.pool, e))
        except Exception:
            self.close()
            raise
        rows = [[q.ring, q.page, q.doorbell, q.engine] for q in self.queues]
        self.desc.copy_(torch.tensor(rows, dtype=torch.int64))
        torch.cuda.synchronize(device)

    def close(self):
        queues, self.queues = self.queues, []
        for q in queues:
            q.destroy()
