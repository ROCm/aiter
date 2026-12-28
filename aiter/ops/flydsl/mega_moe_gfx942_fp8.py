# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MegaMoEGfx942Fp8: the expert-parallel (EP 2 / 4 / 8) fp8 block-scale MoE layer of the
Qwen3 / Qwen3.5 / Qwen3-Next families as ONE FlyDSL kernel launch per rank on gfx942
(MI300X / MI325X; other 8-XCD parts such as MI308X by CU count).

One persistent launch (8 XCDs x CUs-per-XCD blocks x 256 threads, one block per CU) runs
the whole routed-expert layer on each EP rank: per-1x128 fp8 activation quant, P2P
dispatch over the mori shmem heap, a deterministic device-side work plan from the
per-expert row counts (one static unit per block, then a dynamic ticket pool; experts
with many rows are cut into smaller row tiles when the machine would otherwise idle, so
hot experts spread over the whole GPU), GEMM1 + SiLU*up and GEMM2 on fp8 MFMA 16x16x32
with 128x128 block-scale weights, and an int8 (+ fp32 scale per 16 features) P2P combine
summed in top-k order. All flags and counters are epoch-tagged and compared wrap-safely:
CUDA-graph capturable, no host synchronisation, bit-identical across calls and replays.

Configurations (SiLU, fp8 e4m3fnuz weights with 128x128 block scales; each rank may pass
a different token count, 0 included, up to max_tok_per_rank <= 512):

    model               hidden  inter  experts  top-k  EP 8, <= 128 tokens  otherwise
    Qwen3-235B-A22B       4096   1536      128      8  q3                   ag35
    Qwen3-30B-A3B         2048    768      128      8  q3                   ag35
    Qwen3.5-35B-A3B       2048    512      256      8  ag35                 ag35
    Qwen3.5-122B-A10B     3072   1024      256      8  ag35                 ag35
    Qwen3.5-397B-A17B     4096   1024      512     10  fly35                ag35
    Qwen3-Next-80B-A3B    2048    512      512     10  ag35                 ag35

(q3: kernels/mega_moe_gfx942_fp8.py, ag35: kernels/mega_moe_gfx942_fp8_ag35.py, fly35:
kernels/mega_moe_gfx942_fp8_fly35.py; "otherwise" is EP 2 / 4, or more than 128 tokens.)

The kernel is chosen by geometry, not by model name: any geometry the ag35 family
supports runs (hidden a multiple of 512 up to 4096, inter a multiple of 256 in [512,
1536], experts / EP a power of two up to 256, even top-k <= 10), e.g. Qwen3-VL and
Qwen3-Coder-30B share Qwen3-30B's. The token capacity is fixed per instance (128 or 512
by max_tok_per_rank): every rank must run the same kernel. (Qwen3.5's / Qwen3-Next's
shared expert is a separate dense MLP, outside this operator.) topk_ids is int32 [M,
topk]; an id outside [0, experts) is a masked slot that contributes nothing; the valid
ids of a row must be distinct (as a router's top-k: mask padded rows with an
out-of-range id rather than repeating one expert). topk_weights is fp32 [M, topk].

    moe = MegaMoEGfx942Fp8(
        rank=rank, world_size=8, model_dim=4096, inter_dim=1024, experts=512, topk=10
    )
    # once per layer (kernel weight layout)
    packed = moe.prepare_weights(w1, w1_scale, w2, w2_scale)
    # cheap, also inside a CUDA graph capture
    moe.bind_layer(layer_id, *packed)
    # bf16 [M, model_dim], valid until the next call
    out = moe(x, topk_weights, topk_ids)
"""

from __future__ import annotations

import ctypes
import functools
import os
from dataclasses import dataclass
from types import ModuleType

import torch

from aiter.aot.flydsl.aot_launch import aot_factory

FP8 = torch.float8_e4m3fnuz
WORLD_SIZES = (2, 4, 8)
MAX_TOK_PER_RANK = 512
# token capacities a kernel is built for (layout constant); the smallest that fits is
# used
_MAXT = (
    128,
    512,
)

# Known Qwen MoE routed-expert geometries (model_dim, inter_dim, experts, topk). The
# operator does not look the model up: any geometry a kernel family supports runs (e.g.
# Qwen3-VL / Qwen3-Coder-30B share Qwen3-30B's); this table names them in errors, the
# AOT prebuild and the tests.
MODELS = {
    "Qwen3-235B-A22B": (4096, 1536, 128, 8),
    "Qwen3-30B-A3B": (2048, 768, 128, 8),
    "Qwen3.5-35B-A3B": (2048, 512, 256, 8),
    "Qwen3.5-122B-A10B": (3072, 1024, 256, 8),
    "Qwen3.5-397B-A17B": (4096, 1024, 512, 10),
    "Qwen3-Next-80B-A3B": (2048, 512, 512, 10),
}


@dataclass(frozen=True)
class _Config:
    """One compiled kernel: family + compile-time geometry, EP size, token capacity and
    CUs per XCD."""

    kernel: str  # "q3" | "ag35" | "fly35"
    model_dim: int
    inter_dim: int
    experts: int
    topk: int
    world: int = 8
    maxt: int = 128
    nb: int = 38

    @property
    def n_local(self) -> int:
        return self.experts // self.world

    @property
    def model(self) -> str:
        key = (self.model_dim, self.inter_dim, self.experts, self.topk)
        return next((m for m, v in MODELS.items() if v == key), "custom")

    def build_args(self) -> tuple:
        if self.kernel == "ag35":
            return (
                self.model_dim,
                self.inter_dim,
                self.n_local,
                self.topk,
                self.experts,
                self.world,
                self.maxt,
                self.nb,
            )
        if self.kernel == "q3":
            return (self.model_dim, self.inter_dim)
        return (self.model_dim, self.inter_dim, self.experts, self.topk)

    def layout(self) -> object:
        k = _module(self.kernel)
        if self.kernel == "ag35":
            return k.Layout(*self.build_args())
        return k  # module-level layout (EP 8, 128 tokens, 38 CUs per XCD)


def _legacy(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    world: int,
    maxt: int,
    nb: int,
) -> bool:
    return (world, maxt, nb) == (8, 128, 38)


def _select(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    world: int,
    maxt: int,
    nb: int,
    kernel: str | None = None,
) -> _Config | None:
    """The kernel family for a geometry / EP size / capacity / device (kernel: "ag35"
    forces the generic family, e.g. so a decode and a larger capacity share one
    prepared-weight layout), or None.
    """
    a = (model_dim, inter_dim, experts, topk, world, maxt, nb)
    if experts % world:
        return None
    if kernel == "ag35":
        ok = _module("ag35").supports(
            model_dim, inter_dim, experts // world, topk, experts, world, maxt, nb
        )
        return _Config("ag35", *a) if ok else None
    if _legacy(*a) and (model_dim, inter_dim, experts, topk) in (
        MODELS["Qwen3-235B-A22B"],
        MODELS["Qwen3-30B-A3B"],
    ):
        return _Config("q3", *a)
    if (
        _legacy(*a)
        and (model_dim, inter_dim, experts, topk) == MODELS["Qwen3.5-397B-A17B"]
    ):
        return _Config("fly35", *a)
    if _module("ag35").supports(
        model_dim, inter_dim, experts // world, topk, experts, world, maxt, nb
    ):
        return _Config("ag35", *a)
    return None


def _module(kernel: str) -> ModuleType:
    if kernel == "q3":
        from .kernels import mega_moe_gfx942_fp8 as m
    elif kernel == "ag35":
        from .kernels import mega_moe_gfx942_fp8_ag35 as m
    else:
        from .kernels import mega_moe_gfx942_fp8_fly35 as m
    return m


@aot_factory("mega_moe_gfx942_fp8")
@functools.cache
def _launcher(kernel: str, build_args: tuple, device: torch.device) -> object:
    """The FlyDSL launcher of one configuration (kernel family + compile-time
    arguments) on one device, through the AOT cache. A JIT launcher keeps the compiled
    function of the device it first ran on, so each device gets its own; on disk the
    AOT cache keys a device by its type only, so every GPU shares one entry."""
    return _module(kernel).build(*build_args)


def _launch_args(
    cfg: _Config, ptrs: tuple[int, ...], m: int, rank: int, peers: int, loc: int
) -> list[int]:
    args = [*ptrs, int(m), int(rank), int(peers), int(loc)]
    if cfg.kernel == "q3":
        args.append(0)  # no phase-timestamp buffer
    return args


def _launch(
    cfg: _Config,
    device: torch.device,
    ptrs: tuple[int, ...],
    m: int,
    rank: int,
    peers: int,
    loc: int,
    stream: object,
) -> None:
    from .kernels.tensor_shim import _run_compiled

    args = _launch_args(cfg, ptrs, m, rank, peers, loc)
    _run_compiled(_launcher.lazy(cfg.kernel, cfg.build_args(), device), *args, stream)


def precompile(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    world_size: int = 8,
    max_tok_per_rank: int = 128,
    nb: int = 38,
) -> None:
    """Compile the kernel of one configuration without launching it (an AOT prebuild
    also persists it): the launch arguments are runtime values, so placeholder pointers
    do. Used by the AOT replay (aiter/aot/flydsl/mega_moe_gfx942_fp8.py)."""
    from .kernels.tensor_shim import _preload_compiled, current_stream_arg

    cfg = _config(model_dim, inter_dim, experts, topk, world_size, max_tok_per_rank, nb)
    args = _launch_args(cfg, (0,) * 8, 0, 0, 0, 0)
    # _preload_compiled never dispatches: in a prebuild (COMPILE_ONLY) it is
    # _run_compiled, elsewhere a compile-only preload, so the placeholder pointers are
    # never launched on
    device = torch.device("cuda", torch.cuda.current_device())
    _preload_compiled(
        _launcher.lazy(cfg.kernel, cfg.build_args(), device),
        *args,
        current_stream_arg(),
    )


def _config(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    world: int,
    mtpr: int,
    nb: int,
    kernel: str | None = None,
) -> _Config:
    if kernel not in (None, "ag35"):
        raise ValueError(
            f"kernel={kernel!r}: only None (automatic) or 'ag35' can be requested"
        )
    maxt = next((t for t in _MAXT if mtpr <= t), None)
    cfg = None
    if maxt is not None and world in WORLD_SIZES:
        cfg = _select(
            int(model_dim),
            int(inter_dim),
            int(experts),
            int(topk),
            world,
            maxt,
            nb,
            kernel,
        )
    if cfg is None:
        raise ValueError(
            f"MegaMoEGfx942Fp8: unsupported configuration model_dim={model_dim} "
            f"inter_dim={inter_dim} "
            f"experts={experts} topk={topk} world_size={world} max_tok_per_rank={mtpr} "
            f"({nb} CUs per XCD); "
            "known models: " + ", ".join(f"{m} {v}" for m, v in MODELS.items())
        )
    return cfg


# hipExtMallocWithFlags(hipDeviceMallocUncached): how mori allocates its default
# (static, uncached) symmetric heap
_HIP_DEVICE_MALLOC_UNCACHED = 0x3


class _HipPointerAttribute(ctypes.Structure):  # hipPointerAttribute_t
    _fields_ = [
        ("type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("devicePointer", ctypes.c_void_p),
        ("hostPointer", ctypes.c_void_p),
        ("isManaged", ctypes.c_int),
        ("allocationFlags", ctypes.c_uint),
    ]


def _allocation_flags(ptr: int) -> int | None:
    """hipExtMallocWithFlags flags of the allocation that holds ptr
    (hipPointerGetAttributes), None if HIP has no record of it."""
    from aiter.ops.flydsl.ipc_heap import IpcHeap

    hip = IpcHeap._load_hip()  # the runtime torch loaded
    hip.hipPointerGetAttributes.restype = ctypes.c_int
    hip.hipPointerGetAttributes.argtypes = [
        ctypes.POINTER(_HipPointerAttribute),
        ctypes.c_void_p,
    ]
    attr = _HipPointerAttribute()
    if hip.hipPointerGetAttributes(ctypes.byref(attr), ctypes.c_void_p(ptr)) != 0:
        return None
    return int(attr.allocationFlags)


def _capturing(stream: torch.cuda.Stream) -> bool:
    """Whether stream (of the current device) or the current stream is capturing a CUDA
    graph."""
    if torch.cuda.is_current_stream_capturing():
        return True
    if stream == torch.cuda.current_stream():
        return False
    with torch.cuda.stream(stream):
        return torch.cuda.is_current_stream_capturing()


def _probe_xcc(out: torch.Tensor, n: int) -> None:
    """out[b] = XCC index of workgroup b of an n-workgroup launch (n <= out.numel(), on
    the current stream)."""
    q3 = _module("q3")
    q3.xcc_probe_launch(
        out.data_ptr(), int(n), q3.fx.Stream(torch.cuda.current_stream().cuda_stream)
    )


# ----------------------------------------------------------------------------- weight
# layouts (host, once per layer)
def _shuffle_w1_96(w1: torch.Tensor) -> torch.Tensor:
    """[NL, 2I, H] fp8 -> per (expert, CTA slice s of 96 gate + 96 up features, k-block,
    wave, tile, v, lane) 16-byte chunks (GEMM1 stream of the Qwen3 and 397B kernels)."""
    ne, n2, h = w1.shape
    inter, nc, kb = n2 // 2, n2 // 192, h // 128
    s = torch.arange(nc).view(nc, 1, 1, 1)
    w = torch.arange(4).view(1, 4, 1, 1)
    i = torch.arange(16).view(1, 1, 1, 16)
    fb = 96 * s + 24 * w
    r0 = (fb + i).expand(nc, 4, 1, 16)
    r1 = (inter + fb + i).expand(nc, 4, 1, 16)
    r2 = torch.where(i < 8, fb + 16 + i, inter + fb + 16 + (i - 8)).expand(nc, 4, 1, 16)
    idx = torch.cat([r0, r1, r2], dim=2).reshape(-1).to(w1.device)
    u = w1.view(torch.uint8)[:, idx]
    u = u.view(ne, nc, 4, 3, 16, kb, 4, 2, 16)  # e s w t i kb q v b
    return (
        u.permute(0, 1, 5, 2, 3, 7, 6, 4, 8).contiguous().view(-1)
    )  # e s kb w t v q i b


def _shuffle_w1_64(w1: torch.Tensor) -> torch.Tensor:
    """[NL, 2I, H] fp8 -> per (expert, slice s of 64 gate + 64 up features, k-block,
    wave, tile, v, lane) 16-byte chunks (GEMM1 stream of the 35B / 122B kernel)."""
    ne, n2, h = w1.shape
    inter, nc, kb = n2 // 2, n2 // 128, h // 128
    s = torch.arange(nc).view(nc, 1, 1, 1)
    w = torch.arange(4).view(1, 4, 1, 1)
    i = torch.arange(16).view(1, 1, 1, 16)
    fb = 64 * s + 16 * w
    r0 = (fb + i).expand(nc, 4, 1, 16)
    r1 = (inter + fb + i).expand(nc, 4, 1, 16)
    idx = torch.cat([r0, r1], dim=2).reshape(-1).to(w1.device)
    u = w1.view(torch.uint8)[:, idx]
    u = u.view(ne, nc, 4, 2, 16, kb, 4, 2, 16)  # e s w t i kb q v b
    return (
        u.permute(0, 1, 5, 2, 3, 7, 6, 4, 8).contiguous().view(-1)
    )  # e s kb w t v q i b


def _shuffle_w2(w2: torch.Tensor) -> torch.Tensor:
    """[NL, H, I] fp8 -> per (expert, slice s of 256 outputs, k-step 64, wave, tile,
    lane) 16-byte chunks; lane q's 16 bytes are k = 8q..8q+7 and 32+8q..32+8q+7 of the
    k-step (MFMA 16x16x32 operand order).
    """
    ne, h, inter = w2.shape
    u = w2.view(torch.uint8).view(
        ne, h // 256, 4, 4, 16, inter // 64, 2, 4, 8
    )  # e s w t i ks h q bb
    return (
        u.permute(0, 1, 5, 2, 3, 7, 4, 6, 8).contiguous().view(-1)
    )  # e s ks w t q i h bb


def _pad_inter(
    w1: torch.Tensor, s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, ip: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad INTER to ip (zero weights, unit scales: padded features give act = 0) for the
    397B kernel, whose GEMM1 slices are 96 features and whose GEMM2 k-loop runs in
    groups of 384."""
    ne, n2, h = w1.shape
    i = n2 // 2
    u1 = w1.view(torch.uint8)
    p1 = torch.zeros(ne, 2 * ip, h, dtype=torch.uint8, device=w1.device)
    p1[:, :i] = u1[:, :i]
    p1[:, ip : ip + i] = u1[:, i:]
    kb, ib, ipb = h // 128, i // 128, ip // 128
    q1 = torch.ones(ne, 2 * ipb, kb, dtype=torch.float32, device=w1.device)
    q1[:, :ib] = s1[:, :ib]
    q1[:, ipb : ipb + ib] = s1[:, ib:]
    p2 = torch.zeros(ne, h, ip, dtype=torch.uint8, device=w1.device)
    p2[:, :, :i] = w2.view(torch.uint8)
    q2 = torch.ones(ne, h // 128, ipb, dtype=torch.float32, device=w1.device)
    q2[:, :, :ib] = s2
    return p1.view(FP8), q1, p2.view(FP8), q2


def _padded_inter(cfg: _Config) -> int:
    """INTER of cfg's prepared weights (the 397B kernel pads it)."""
    if cfg.kernel == "fly35":
        return _module("fly35").padded_inter(
            cfg.model_dim, cfg.inter_dim, cfg.experts, cfg.topk
        )
    return cfg.inter_dim


# The attribute _prepare sets on the w1 and w2 streams it returns: their layout, (kernel
# family, padded inter). The q3 and ag35 layouts of one geometry have the same sizes, so
# only this tells them apart in bind_weights.
_LAYOUT_ATTR = "_mega_moe_gfx942_fp8_layout"


def _layout_tag(cfg: _Config) -> tuple[str, int]:
    return cfg.kernel, _padded_inter(cfg)


def _packed_spec(cfg: _Config) -> tuple[int, int, tuple, tuple]:
    """(numel of the w1 / w2 streams, w1_scale shape, w2_scale shape) of prepared
    weights."""
    nl, h, i = cfg.n_local, cfg.model_dim, _padded_inter(cfg)
    return (
        nl * 2 * i * h,
        nl * h * i,
        (nl, 2 * i // 128, h // 128),
        (nl, h // 128, i // 128),
    )


def _prepare(
    cfg: _Config,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nl, h, i = cfg.n_local, cfg.model_dim, cfg.inter_dim
    for name, t, shape, dt in (
        ("w1", w1, (nl, 2 * i, h), FP8),
        ("w1_scale", w1_scale, (nl, 2 * i // 128, h // 128), torch.float32),
        ("w2", w2, (nl, h, i), FP8),
        ("w2_scale", w2_scale, (nl, h // 128, i // 128), torch.float32),
    ):
        if tuple(t.shape) != shape or t.dtype != dt or not t.is_cuda:
            raise ValueError(
                f"{name} must be a CUDA {dt} tensor of shape {shape}, got {t.dtype} "
                f"{tuple(t.shape)}"
            )
    w1, w1_scale, w2, w2_scale = (t.contiguous() for t in (w1, w1_scale, w2, w2_scale))
    # GEMM2 keeps its accumulator in the current k-block's w2 scale and rescales it by
    # the ratio of consecutive block scales. Checkpoints hold blocks with scales down to
    # ~1e-30 next to normal ones (ratios ~1e26 overflow fp32): a block 2^24 below the
    # largest scale of its row contributes below bf16 precision, so floor it there.
    w2_scale = torch.maximum(
        w2_scale, w2_scale.amax(dim=-1, keepdim=True) * 2.0**-24
    ).clamp_min(1e-30)
    if cfg.kernel == "ag35":
        packed = (_shuffle_w1_64(w1), w1_scale, _shuffle_w2(w2), w2_scale)
    else:
        if cfg.kernel == "fly35":
            w1, w1_scale, w2, w2_scale = _pad_inter(
                w1, w1_scale, w2, w2_scale, _padded_inter(cfg)
            )
        packed = (
            _shuffle_w1_96(w1),
            w1_scale.contiguous(),
            _shuffle_w2(w2),
            w2_scale.contiguous(),
        )
    # the streams are new tensors: tag them with their layout for bind_weights
    for t in (packed[0], packed[2]):
        setattr(t, _LAYOUT_ATTR, _layout_tag(cfg))
    return packed


def prepare_weights(
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    experts: int,
    topk: int,
    max_tok_per_rank: int = 128,
    nb: int | None = None,
    kernel: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """This rank's experts in the kernel layout: (w1 stream, w1_scale, w2 stream,
    w2_scale).

    w1 [NL, 2*inter, hidden] (gate | up) and w2 [NL, hidden, inter] are fp8 e4m3fnuz
    with fp32 128x128 block scales w1_scale [NL, 2*inter/128, hidden/128] and w2_scale
    [NL, hidden/128, inter/128] (w ~= q * scale); NL = experts / world_size (the EP size
    follows from NL). The layout depends on the kernel the operator picks, so pass the
    operator's experts / topk / max_tok_per_rank (or use
    MegaMoEGfx942Fp8.prepare_weights). The w1 and w2 streams carry their layout (an
    attribute), so an operator of another layout refuses to bind them. Run it once per
    layer, outside graphs; the result must stay alive while it is bound.
    """
    nl, n2, h = w1.shape
    if nl <= 0 or experts % nl:
        raise ValueError(f"prepare_weights: {nl} local experts do not divide {experts}")
    cfg = _config(
        h,
        n2 // 2,
        experts,
        topk,
        experts // nl,
        max_tok_per_rank,
        nb or _nb(),
        kernel,
    )
    return _prepare(cfg, w1, w1_scale, w2, w2_scale)


def weight_layout(
    model_dim: int,
    inter_dim: int,
    experts: int,
    topk: int,
    world_size: int,
    max_tok_per_rank: int = 128,
    nb: int | None = None,
    kernel: str | None = None,
) -> str:
    """Name of the prepared-weight layout an operator of this configuration binds (the
    kernel family): instances whose layouts match can bind the same prepare_weights()
    result (e.g. a decode and a larger capacity).
    """
    return _config(
        model_dim,
        inter_dim,
        experts,
        topk,
        world_size,
        max_tok_per_rank,
        nb or _nb(),
        kernel,
    ).kernel


def _nb(device: torch.device | int | None = None) -> int:
    """CUs per XCD of the device (8 XCDs on the supported gfx942 parts), from its
    physical CU count: the kernels run one block per CU, so CU_NUM (which
    get_cu_num_device honours) must not change the grid or the kernel family. The
    operator's nb argument is the hook for a smaller grid."""
    from aiter.jit.utils.chip_info import torch_processor_count_to_cu

    if device is None:
        index = torch.cuda.current_device()
    else:
        device = torch.device("cuda", device) if isinstance(device, int) else device
        index = torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
    props = torch.cuda.get_device_properties(index)
    cus = torch_processor_count_to_cu(props.gcnArchName, props.multi_processor_count)
    return cus // 8 if cus % 8 == 0 else 0


def is_supported(world_size: int = 8, device: torch.device | int | None = None) -> bool:
    """Whether this device and EP size can run the operator (gfx942 with 8 XCDs, EP 2 /
    4 / 8)."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if world_size not in WORLD_SIZES or get_gfx_runtime() != "gfx942":
        return False
    return 1 <= _nb(device) <= 38


class MegaMoEGfx942Fp8:
    """EP 2 / 4 / 8 fp8 block-scale MoE layer (Qwen3 / Qwen3.5 / Qwen3-Next routed
    experts), one FlyDSL kernel launch per rank (gfx942); see the module docstring for
    the supported configurations.
    """

    MAX_TOK_PER_RANK = MAX_TOK_PER_RANK

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        model_dim: int = 4096,
        inter_dim: int = 1536,
        experts: int = 128,
        topk: int = 8,
        max_tok_per_rank: int = 128,
        activation: str = "silu",
        nb: int | None = None,
        kernel: str | None = None,
    ):
        import mori.shmem as ms

        # every refusal happens before the first collective (shmem_barrier_all:
        # shmem_malloc on mori's static heap is rank-local) and depends only on the
        # configuration, so every rank refuses alike and none is left waiting
        if activation != "silu":
            raise ValueError(
                f"MegaMoEGfx942Fp8 implements SiLU(gate) * up only, got "
                f"activation={activation!r}"
            )
        if world_size not in WORLD_SIZES:
            raise ValueError(
                f"MegaMoEGfx942Fp8 supports EP {WORLD_SIZES}, got "
                f"world_size={world_size}"
            )
        if not 1 <= max_tok_per_rank <= MAX_TOK_PER_RANK:
            raise ValueError(
                f"max_tok_per_rank={max_tok_per_rank} must be in [1, "
                f"{MAX_TOK_PER_RANK}]"
            )
        if not is_supported(world_size):
            raise RuntimeError(
                "MegaMoEGfx942Fp8 needs gfx942 with 8 XCDs (MI300X / MI325X / MI308X: "
                "one persistent block per CU)"
            )
        # The cross-rank flags are relaxed system-scope atomics with no release /
        # acquire fence (a system-scope release on gfx942 writes back the whole L2).
        # That is correct only on an uncached symmetric heap, where P2P stores and loads
        # bypass L2 (see ld_sys in kernels/mega_moe_gfx942_fp8.py): mori's default
        # static heap. The settings that give another heap are refused here, as mori
        # spells them (init.cpp; other spellings fall back to the default): heap type
        # normal, and the isolation / VMM modes, whose heaps are not uncached or cannot
        # be checked (a VMM heap reports no allocation flags). The heap's own allocation
        # flags are checked after shmem_malloc.
        heap_type = os.environ.get("MORI_SHMEM_HEAP_TYPE", "")
        shmem_mode = os.environ.get("MORI_SHMEM_MODE", "")
        if heap_type in ("normal", "NORMAL") or shmem_mode in (
            "isolation",
            "ISOLATION",
            "vmm_heap",
            "VMM_HEAP",
        ):
            raise RuntimeError(
                "MegaMoEGfx942Fp8 needs mori's default uncached static heap, got "
                f"MORI_SHMEM_HEAP_TYPE={heap_type or '(unset)'} "
                f"MORI_SHMEM_MODE={shmem_mode or '(unset)'}"
            )
        # nb (CUs per XCD used by the launch) defaults to the device's; a smaller value
        # is a test hook (it runs the grid of a smaller part, e.g. 10 for MI308X)
        dev_nb = _nb()
        nb = dev_nb if nb is None else int(nb)
        if not 1 <= nb <= dev_nb:
            raise ValueError(f"nb={nb} must be in [1, {dev_nb}]")
        # kernel="ag35" picks the generic family even where a tuned EP8 decode kernel
        # exists: instances of different capacities then share one prepared-weight
        # layout (one copy of the experts in memory)
        cfg = self.config = _config(
            model_dim,
            inter_dim,
            experts,
            topk,
            int(world_size),
            max_tok_per_rank,
            nb,
            kernel,
        )
        self.geometry = cfg  # model_dim / inter_dim / experts / topk / n_local
        self._k = _module(cfg.kernel)
        lay = self._lay = cfg.layout()
        self.rank, self.world_size = int(rank), int(world_size)
        self.mtpr = int(max_tok_per_rank)
        dev = self.device = torch.device("cuda", torch.cuda.current_device())
        # The kernels need workgroups b and b' with b % 8 == b' % 8 to share an XCD
        # (XCD-local L2 handoffs): the dispatcher hands workgroups to the 8 XCDs
        # round-robin. The first XCD depends on the launches before (the round-robin
        # continues across kernels), so the check accepts any rotation of b % 8. The
        # mapping is set by the hardware and the compute partition mode, which do not
        # change while the process runs, so one probe covers every launch; another
        # mapping (e.g. a DPX partition's 4 XCDs) would hang the XCD-local joins and is
        # refused here.
        nblk = 8 * nb
        xcc = torch.full((nblk,), -1, dtype=torch.int32, device=dev)
        _probe_xcc(xcc, nblk)
        torch.cuda.synchronize()
        rr = torch.arange(nblk, dtype=torch.int32, device=dev)
        if not torch.equal(xcc, (rr + xcc[0]) % 8):
            raise RuntimeError(
                f"workgroup -> XCD mapping is not round-robin: {xcc[:16].tolist()}"
            )
        # Cross-rank buffers (receive slots, entries, counts, combine slots, flags) in
        # the symmetric heap; per-rank scratch (activations, row lists, pool counters,
        # epochs) in a local buffer. Both start at epoch 0.
        self._heap_ptr = ms.shmem_malloc(lay.HEAP_BYTES)
        if not self._heap_ptr:
            raise RuntimeError(
                f"mori shmem_malloc({lay.HEAP_BYTES}) failed; raise "
                f"MORI_SHMEM_HEAP_SIZE"
            )
        # Any failure from here on frees the heap before it propagates (every refusal
        # below happens on every rank alike, before the barrier).
        try:
            # Every rank checks its own heap, which its peers map: an uncached
            # allocation is uncached in every mapping.
            flags = _allocation_flags(self._heap_ptr)
            if flags != _HIP_DEVICE_MALLOC_UNCACHED:
                got = (
                    "HIP has no record of the heap (hipPointerGetAttributes "
                    "failed), so it cannot be checked"
                    if flags is None
                    else f"its allocation flags are {flags:#x}"
                )
                raise RuntimeError(
                    f"MegaMoEGfx942Fp8 needs mori's uncached symmetric heap "
                    f"(hipDeviceMallocUncached); {got}: use "
                    "mori's default static heap (unset MORI_SHMEM_MODE and "
                    "MORI_SHMEM_HEAP_TYPE)"
                )
            self._heap = torch.as_tensor(
                ms.MoriShmemBuffer(self._heap_ptr, lay.HEAP_BYTES, torch.uint8),
                device=dev,
            )
            self._heap.zero_()
            torch.cuda.synchronize()
            peers = [
                (
                    self._heap_ptr
                    if p == self.rank
                    else ms.shmem_ptr_p2p(self._heap_ptr, self.rank, p)
                )
                for p in range(self.world_size)
            ]
            if not all(peers):
                raise RuntimeError(
                    "mori shmem_ptr_p2p returned 0: the EP ranks must share one node "
                    "with P2P access"
                )
            self._peers = torch.tensor(peers, dtype=torch.int64, device=dev)
            self._loc = torch.zeros(lay.LOC_BYTES, dtype=torch.uint8, device=dev)
            self._out = torch.empty(
                self.mtpr, cfg.model_dim, dtype=torch.bfloat16, device=dev
            )
            self._bound = None
            # the stream of the last eager launch and an event recorded after it
            # (forward)
            self._last_stream = None
            self._last_launch = torch.cuda.Event()
            ms.shmem_barrier_all()
            torch.cuda.synchronize()
        except BaseException:
            self._heap = None
            ms.shmem_free(self._heap_ptr)
            self._heap_ptr = 0
            raise

    # ---------------------------------------------------------------- weights
    def prepare_weights(
        self,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """This layer's weights in this instance's kernel layout (see the module-level
        prepare_weights)."""
        return _prepare(self.config, w1, w1_scale, w2, w2_scale)

    def bind_weights(
        self,
        w1p: torch.Tensor,
        w1_scale: torch.Tensor,
        w2p: torch.Tensor,
        w2_scale: torch.Tensor,
    ) -> None:
        """Bind prepared weights. Keeps references only: no copy, no launch, so it may
        be called between calls inside a CUDA graph capture. Every check runs before the
        binding changes: a refused call leaves the previous weights bound.

        The w1 / w2 streams prepare_weights() returns carry their layout, and streams
        prepared for another layout are refused (the q3 and ag35 layouts of one
        geometry have the same sizes: e.g. the module-level prepare_weights() at its
        default max_tok_per_rank=128 picks q3 for Qwen3-235B EP 8, an operator with
        max_tok_per_rank=512 runs ag35). A stream without the tag (prepared before it
        existed, or a view or copy, which drops it) is accepted unchecked, as before.
        """
        self._check_open()
        n1, n2, s1, s2 = _packed_spec(self.config)
        spec = (
            ("w1", w1p, (n1,), torch.uint8),
            ("w1_scale", w1_scale, s1, torch.float32),
            ("w2", w2p, (n2,), torch.uint8),
            ("w2_scale", w2_scale, s2, torch.float32),
        )
        for name, t, shape, dt in spec:
            # the kernel keeps raw pointers: a strided tensor (or a temporary contiguous
            # copy that a captured graph would outlive) cannot be bound
            if not isinstance(t, torch.Tensor) or not t.is_contiguous():
                raise ValueError(
                    f"bind_weights: {name} must be a contiguous tensor (use "
                    f"prepare_weights())"
                )
            if tuple(t.shape) != shape or t.dtype != dt or t.device != self.device:
                raise ValueError(
                    f"bind_weights: {name} is {tuple(t.shape)} {t.dtype} on "
                    f"{t.device}, expected {shape} {dt} "
                    f"on {self.device} (use prepare_weights())"
                )
        want = _layout_tag(self.config)
        for name, t in (("w1", w1p), ("w2", w2p)):
            got = getattr(t, _LAYOUT_ATTR, None)
            if got is not None and tuple(got) != want:
                raise ValueError(
                    f"bind_weights: {name} was prepared for the {got[0]} layout (inter "
                    f"{got[1]}), this operator runs {want[0]} (inter {want[1]}): use "
                    "its prepare_weights(), or the module-level one with its "
                    "max_tok_per_rank / nb / kernel"
                )
        self._bound = (w1p, w1_scale, w2p, w2_scale)

    def bind_layer(
        self,
        layer_slot: int,
        w1p: torch.Tensor,
        w1_scale: torch.Tensor,
        w2p: torch.Tensor,
        w2_scale: torch.Tensor,
    ) -> None:
        """Bind a layer's prepared weights. The protocol state is shared by all layers
        (one call in flight per instance), so the slot only names the layer; it is
        accepted for API parity with MegaMoEV2.
        """
        del layer_slot
        self.bind_weights(w1p, w1_scale, w2p, w2_scale)

    # ---------------------------------------------------------------- forward
    def __call__(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        return self.forward(x, topk_weights, topk_ids, stream=stream)

    def forward(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """bf16 [M, model_dim] for this rank's M tokens (a view of an operator buffer,
        valid until the next call).

        Every EP rank must call it once per layer (with its own M, possibly 0): the
        ranks exchange tokens.

        The calls of one operator share its protocol state and output, so they must not
        overlap: an eager call on another stream than the previous eager call's waits
        for that launch (not for work queued after it: order a reader of the previous
        output on another stream yourself). Inside a CUDA graph capture nothing is
        recorded or waited on: ordering captured calls against each other, eager calls
        and replays is the caller's job (capture them on one stream).
        """
        g = self.geometry
        self._check_open()
        if self._bound is None:
            raise RuntimeError(
                "no weights bound: call bind_layer()/bind_weights() first"
            )
        m = int(x.shape[0])
        if m > self.mtpr:
            raise ValueError(f"{m} tokens exceed max_tok_per_rank={self.mtpr}")
        if (
            x.dtype != torch.bfloat16
            or tuple(x.shape[1:]) != (g.model_dim,)
            or not x.is_contiguous()
        ):
            raise ValueError(f"x must be contiguous bf16 [M, {g.model_dim}]")
        if (
            topk_ids.dtype != torch.int32
            or tuple(topk_ids.shape) != (m, g.topk)
            or not topk_ids.is_contiguous()
        ):
            raise ValueError(f"topk_ids must be contiguous int32 [M, {g.topk}]")
        if (
            topk_weights.dtype != torch.float32
            or tuple(topk_weights.shape) != (m, g.topk)
            or not topk_weights.is_contiguous()
        ):
            raise ValueError(f"topk_weights must be contiguous fp32 [M, {g.topk}]")
        w1p, w1s, w2p, w2s = self._bound
        # raw pointers go to the kernel: every tensor must live on this operator's
        # device
        for name, t in (
            ("x", x),
            ("topk_ids", topk_ids),
            ("topk_weights", topk_weights),
            ("w1", w1p),
            ("w2", w2p),
        ):
            if t.device != self.device:
                raise ValueError(
                    f"{name} is on {t.device}, the operator runs on {self.device}"
                )
        s = stream if stream is not None else torch.cuda.current_stream(self.device)
        if s.device != self.device:
            raise ValueError(
                f"stream is on {s.device}, the operator runs on {self.device}"
            )
        ptrs = (x, topk_ids, topk_weights, self._out, w1p, w1s, w2p, w2s)
        args = (
            self.config,
            self.device,
            tuple(t.data_ptr() for t in ptrs),
            m,
            self.rank,
            self._peers.data_ptr(),
            self._loc.data_ptr(),
            self._k.fx.Stream(s.cuda_stream),
        )
        if torch.cuda.current_device() == self.device.index:
            self._launch_after_last(s, args)
        else:  # the kernel module is loaded for the current device
            with torch.cuda.device(self.device):
                self._launch_after_last(s, args)
        return self._out[:m]

    def _launch_after_last(self, s: torch.cuda.Stream, args: tuple) -> None:
        """_launch on s, after the last eager launch if that ran on another stream (on
        this operator's device)."""
        if _capturing(s):
            _launch(*args)
            return
        if self._last_stream is not None and self._last_stream != s:
            s.wait_event(self._last_launch)
        _launch(*args)
        self._last_launch.record(s)
        self._last_stream = s

    def _check_open(self) -> None:
        if not self._heap_ptr:
            raise RuntimeError(
                "MegaMoEGfx942Fp8 is closed: its symmetric heap is freed"
            )

    def close(self) -> None:
        """Free the symmetric heap (collective: every rank must call it; no call may be
        in flight). The operator is unusable afterwards: forward() and bind_weights()
        raise."""
        import mori.shmem as ms

        if self._heap_ptr:
            torch.cuda.synchronize()
            ms.shmem_barrier_all()
            # drop every reference into the heap or tied to it before freeing it
            self._heap = self._peers = self._out = self._bound = None
            self._last_stream = None
            ms.shmem_free(self._heap_ptr)
            self._heap_ptr = 0
