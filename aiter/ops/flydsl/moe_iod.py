# SPDX-License-Identifier: MIT
"""Opt-in, single-copy gfx950 locality placement for FlyDSL MoE.

Kimi K3.1: use AITER_FLYDSL_IOD_PLACE=1 and the kimik3_a8w4_tuned_fmoe.csv
table. After initializing the runtime queues, on the intended replay stream:

    w1 = pack_moe_weight_(w1, stage=1, tile_n=128, scale=s1)
    if isinstance(w1, PlacedMoEWeight):
        w2 = pack_moe_weight_(w2, stage=2, tile_n=256)
    y = fused_moe_iod(x, w1, w2, topk_weights, topk_ids,
                      w1_scale=s1, w2_scale=s2, expert_mask=mask)

Start with exclusively owned, GUI-shuffled MXFP4 W1 and shuffled W2.
By default scales keep their original layout. For native EP8/TP8 W13, pass
scale=s1 at pack time to place it independently. Both tensors must be
exclusively owned; use the same scale for all subsequent calls. For native
W13 BN128 and EP8 W2 BN256 the default is K4_N2. TP8 W2 uses the
native V2 mapping. Pass panel_k=0 to disable panel interleaving.
Only pack W2 for native EP8 and
TP8 buckets using only FlyDSL V2 GEMM2 (16..1024 tokens in the
tested CSV) after W1 placement succeeds. Pass reduction=True to fused_moe_iod for
fixed-order BF16 route reduction instead of BF16 atomic adds.
This experimental layout is incompatible
with OPUS, including the 2048-token bucket. Pass intermediate_pad=128 only
for the 512-wide TP8 shard with a 384-wide logical FFN. Pack once, before
capture, and keep the wrapper alive. Non-FlyDSL stage-1 buckets are not
supported. Do not pass the underlying storage to another backend or repack it.

Placement defaults to reading HW_REG_XCC_ID in each GEMM. Set
AITER_FLYDSL_IOD_RUNTIME_XCC=0 before packing for fixed queue rotation.
Only use on full gfx950 devices with paired dispatch: workgroups i and i+4
in each complete group of eight must execute on opposite IODs. The packing
probe checks this on both streams, not on future launches.

The low-level mixed stage1/2 launchers also accept individually placed
weights. See op_tests/flydsl_tests/bench_kimi_iod.py for reproducible A/B runs.
"""

from dataclasses import dataclass, replace
from functools import cache, partial
import os
import warnings
import weakref

RUN = 8192
PAGE = 2 << 20
PAIRS = PAGE // (2 * RUN)
# The rotation specialization key also distinguishes the runtime reader
# from disabled (-1) and the eight fixed rotations (0..7), including in AOT.
RUNTIME_XCC = 8
# Distinct packing and JIT cache key, not a K step count: N2 x K4.
K4_N2 = 24


def _plan(phases, first_pair, experts, runs, tile_runs, parity, panel_k=0):
    """Interleave adjacent N tiles into 8 KiB pairs, including across pages.

    The first run of each pair is on parity[pair_in_page] XOR page_phase.
    Both terms come from this allocation's probe. Only B is moved.
    """
    import torch

    if runs % (2 * tile_runs):
        raise ValueError("IOD needs complete tile pairs")
    i = torch.arange(runs, device=phases.device)
    pair = i // (2 * tile_runs) * tile_runs + i % tile_runs
    if panel_k == K4_N2 and tile_runs == 48:
        # EP8 W2: two 128-row halves of one BN256 column on each IOD.
        # Interleave them every four K steps, without crossing experts.
        half, step = (pair // 24) % 2, pair % 24
        pair = (pair // 48) * 48 + (step // 4) * 8 + half * 4 + step % 4
    elif panel_k == K4_N2:
        if tile_runs != 28 or runs % (4 * 28):
            raise ValueError("wave K4 requires two complete W13 column pairs")
        # Keep each wave's four 128-wide K steps together in one 8 KiB run.
        # [column, wave, K/4] -> [column/2, K/4, wave, column%2].
        col, wave, block = pair // 28, (pair % 28) // 7, pair % 7
        pair = (col // 2) * 56 + block * 8 + wave * 2 + col % 2
    elif panel_k:
        steps = 24 if tile_runs == 48 else 28
        if panel_k not in (4, 8) or tile_runs not in (28, 48) or runs % (16 * steps):
            raise ValueError(
                "Kimi panels require complete groups of eight column pairs"
            )
        # A W2 BN256 tile has two consecutive 128-row groups on one domain.
        col, step = pair // steps, pair % steps
        # Transpose 2 or 3 bits. A full K8 panel holds 64 pairs. The final
        # four steps use only 32 pairs, compacted in column order.
        base = (col // 8) * (8 * steps)
        if panel_k == 8:
            width = torch.where(step < 24, 8, 4)
            pair = base + (step // 8) * 64 + (col % 8) * width + step % 8
        else:
            pair = base + (col % 4) * 8 + (col & 4) + (step // 4) * 32 + step % 4
    expert = torch.arange(experts, device=phases.device)[:, None]
    absolute = first_pair + expert * (runs // 2) + pair
    home = phases[absolute // PAIRS] ^ parity[absolute % PAIRS]
    return (2 * pair + ((i // tile_runs % 2) ^ home)).int()


_OFFSETS = (0, 1, 2, 4, 8, 16, 32, 64, 3, 10, 21, 43, 59, 78, 103, 127)


def _phase(times, xccs, offsets):
    """Infer page phases and the within-page XOR using measured XCCs.

    times: [pass,page,pair,even/odd,block]. Like aiter PR 9939 we compare
    cold loads, remove the prober's domain, and vote per page. Unlike
    gfx1250, neither the within-page XOR nor the launch rotation is given.
    Assume only that toggling bit 13 swaps homes and XCCs split 4+4.
    Reject inconsistent line, class, offset or held-out stream evidence.
    """
    import torch

    if not torch.equal(
        xccs.sort(-1).values, torch.arange(8, device="cpu").expand_as(xccs)
    ):
        return None
    even, odd = times.float().unbind(3)
    # +1 means odd fast. Remove the measured domain for EACH launch, not
    # the position of this prober in the grid. Ties supply no evidence.
    domain = xccs[:, None, None, :] // 4
    votes = (even - odd).sign() * (1 - 2 * domain)
    full = (offsets == torch.tensor(_OFFSETS, device="cpu")).all(1)
    if not full.any():
        return None
    # Comparing pair 0 with each one-hot offset cancels the unknown page
    # phase. Fit address bits 14..20 on stream 0 only.
    train = votes[:3, full, :8].mean((0, 3))
    flips = (train[:, :1] * train[:, 1:]).sign().mean(0)
    if (flips.abs() < 0.8).any():
        return None
    bits = torch.arange(7, device="cpu")
    parity = (
        ((torch.arange(PAIRS, device="cpu")[:, None] >> bits) & 1) * (flips < 0)
    ).sum(1) % 2
    corrected = votes * (1 - 2 * parity[offsets][None, :, :, None])
    # Estimate every page separately. Validate on the remaining positions
    # and fresh lines on a second stream; do not silently guess a weak page.
    estimate = corrected[:3, :, :8].mean((0, 2, 3))
    if (estimate.abs() < 0.5).any():
        return None
    agreement = corrected * estimate.sign()[None, :, None, None]
    held = agreement[3:]
    if (
        (held.mean((0, 2, 3)) < 0.5).any()
        or (held.mean((1, 2)) < 0.8).any()
        or (held[:, full].mean((0, 1, 3)) < 0.65).any()
    ):
        return None
    return (estimate > 0).long(), parity


def _schedule(xccs):
    """Verify a cyclic XCC assignment; the kernel uses a constant rotation."""
    import torch

    rotation = int(xccs[0, 0])
    expected = (torch.arange(8, device="cpu") + rotation) % 8
    if not torch.equal(xccs, expected.expand_as(xccs)):
        return None
    return rotation


def _paired_xccs(xccs):
    """A changing rotation is fine; each pair must still cover both sides."""
    return bool(((xccs[:, :4] // 4) != (xccs[:, 4:] // 4)).all())


@cache
def _validation_stream(device):
    import torch

    return torch.cuda.Stream(device=device)


def _replay_rotation(device):
    """Measure the actual target queue after HIP's lazy graph setup."""
    import torch

    current = torch.cuda.current_stream(device)
    capture = (
        current
        if current != torch.cuda.default_stream(device)
        else _validation_stream(device)
    )
    xccs = torch.empty(8, device=device, dtype=torch.int32)
    graph = torch.cuda.CUDAGraph()
    probe = _probe_module()
    with torch.cuda.graph(graph, stream=capture):
        # Zero stripes: only read HW_REG_XCC_ID, no weight memory access.
        err = probe(None, None, xccs.data_ptr(), 0, 0, capture.cuda_stream)
        if err:
            raise RuntimeError(f"MoE queue calibration failed: HIP {err}")
    graph.replay()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(3):
        graph.replay()
        samples.append(xccs.cpu())
    return _schedule(torch.stack(samples))


@cache
def _probe_module():
    import ctypes
    import subprocess
    import tempfile
    from pathlib import Path

    src = r"""
#include <hip/hip_runtime.h>

// Each workgroup samples distinct 128-byte lines across the entire stripe.
// Only timing affects placement; correctness never depends on launch order.
__global__ void measure(const uint8_t* w, const int* pairs, int* out,
                        int stripes, int pass_id) {
    if (threadIdx.x != 0) return;
    int b = blockIdx.x;
    unsigned xcc;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID, 0, 4)" : "=s"(xcc));
    out[stripes * 8 + b] = xcc;
    for (int i = 0; i < stripes; ++i) {
        int64_t run = int64_t(pairs[i/2]) * 2 + i%2;
        // 64 lines per run; never share a line across passes or probers.
        int line = pass_id * 8 + b;
        auto ptr = (const volatile uint32_t*)(w + run*8192 + line*128);
        asm volatile("s_waitcnt vmcnt(0)" :: "v"(ptr) : "memory");
        auto t = clock64();
        asm volatile("" ::: "memory");
        uint32_t value = *ptr;
        asm volatile("s_waitcnt vmcnt(0)" :: "v"(value) : "memory");
        out[i * 8 + b] = int(clock64() - t);
    }
}
extern "C" int probe(const uint8_t* w, const int* pairs, int* out,
                     int stripes, int pass_id, hipStream_t stream) {
    measure<<<8, 256, 0, stream>>>(w, pairs, out, stripes, pass_id);
    return int(hipGetLastError());
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "probe.hip"
        path.write_text(src)
        so = path.with_suffix(".so")
        proc = subprocess.run(
            [
                "hipcc",
                "-O3",
                "--offload-arch=gfx950",
                "-fPIC",
                "-shared",
                path,
                "-o",
                so,
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        probe = ctypes.CDLL(str(so)).probe
        ptr = ctypes.c_void_p
        probe.argtypes = [ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr]
        probe.restype = ctypes.c_int
        return probe


def _measure(raw):
    import torch

    launch = _probe_module()

    def probe(raw, pairs, timings, i):
        err = launch(
            raw.data_ptr(),
            pairs.data_ptr(),
            timings.data_ptr(),
            timings.size(0) - 1,
            i,
            torch.cuda.current_stream(raw.device).cuda_stream,
        )
        if err:
            raise RuntimeError(f"MoE IOD probe failed with HIP error {err}")

    first = (raw.data_ptr() % PAGE) // (2 * RUN)
    count = raw.numel() // (2 * RUN)
    pages = (first + count + PAIRS - 1) // PAIRS
    base = torch.arange(pages, device="cpu")[:, None] * PAIRS - first
    start = base.clamp_min(0)
    last = (base + PAIRS - 1).clamp_max(count - 1)
    # Keep the actual page-relative offsets for partial boundary pages.
    pairs = start + torch.arange(len(_OFFSETS), device="cpu") * (last - start) // (
        len(_OFFSETS) - 1
    )
    pairs = torch.where(
        last - start == PAIRS - 1, base + torch.tensor(_OFFSETS, device="cpu"), pairs
    )
    offsets = pairs - base
    pairs = pairs.to(device=raw.device, dtype=torch.int32)
    timings = torch.empty(
        (pairs.numel() * 2 + 1, 8), device=raw.device, dtype=torch.int32
    )
    eviction = torch.empty(512 << 20, device=raw.device, dtype=torch.uint8)
    probe(raw, pairs, timings, 0)
    passes = []
    mappings = []
    current = torch.cuda.current_stream(raw.device)
    alternate = _validation_stream(raw.device)
    for i in range(6):
        stream = current if i < 3 else alternate
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            eviction.sum(dtype=torch.int32)
            probe(raw, pairs, timings, i + 1)
            result = timings.cpu()
        mappings.append(result[-1])
        passes.append(result[:-1].view(pages, -1, 2, 8))
    xccs = torch.stack(mappings)
    fit = _phase(torch.stack(passes), xccs, offsets)
    if fit is None:
        return None
    if os.getenv("AITER_FLYDSL_IOD_RUNTIME_XCC", "1") == "1":
        # _phase already verified that each row is a permutation of 0..7.
        if not _paired_xccs(xccs):
            return None
        return *fit, RUNTIME_XCC
    # The two timing queues need not have the same rotation. Initializing
    # graph replay can change it yet again, even on the original queue.
    rotation = _replay_rotation(raw.device)
    if rotation is None:
        return None
    return *fit, rotation


@dataclass(frozen=True)
class PlacedMoEWeight:
    weight: object
    blocks: object
    address: int
    shape: tuple
    stage: int
    gate_mode: str
    b_dtype: str
    tile_n: int
    rotation: int
    intermediate_pad: int = 0
    panel_k: int = 0
    placed_scale: object = None
    m_strip: int = 0

    def stage1_options(self, scale):
        if self.placed_scale is not None and (
            scale is None
            or scale.data_ptr() != self.placed_scale.data_ptr()
            or scale.device != self.device
            or not scale.is_contiguous()
            or scale.numel() * scale.element_size()
            != self.shape[0] * self.shape[1] * 112
        ):
            raise ValueError("expected the original IOD-placed W13 scale")
        if self.m_strip not in (0, 1, 2, 4, 8):
            raise ValueError("unsupported IOD M strip")
        return dict(
            iod_panel_k=self.panel_k,
            iod_scale=self.placed_scale is not None,
            iod_strip=self.m_strip,
        )

    @property
    def dtype(self):
        return self.weight.dtype

    @property
    def device(self):
        return self.weight.device

    @property
    def gate_up_interleave(self):
        return self.gate_mode == "interleave"

    is_shuffled = True

    def unpack_args(self, stage, gate_mode, a_dtype, b_dtype, bias, device, k, tile_n):
        w = self.weight
        if (
            stage != self.stage
            or gate_mode != self.gate_mode
            or a_dtype != "fp8"
            or tile_n != self.tile_n
            or b_dtype != self.b_dtype
            or bias is not None
            or w.device != device
            or w.data_ptr() != self.address
            or tuple(w.shape) != self.shape
            or not w.is_contiguous()
            or w.size(2) * (2 if b_dtype == "fp4" else 1) != k
        ):
            raise ValueError("incompatible or relocated IOD MoE weight")
        return w, self.blocks


# Do not put the cache on a tensor: that would serialize the device-specific
# layout in a checkpoint. Tensor equality is elementwise, so key by identity
# and verify the weak references before reuse (including after id recycling).
_kimi_cache = {}


def _aligned_copy(t):
    """The caching allocator may hand out a slice not aligned to an IOD pair."""
    import torch

    alignment = 2 * RUN
    buf = torch.empty(t.nbytes + alignment - 1, dtype=torch.uint8, device=t.device)
    offset = -buf.data_ptr() % alignment
    return buf.narrow(0, offset, t.nbytes).view(t.dtype).view_as(t).copy_(t)


def _pack_copy(t, stage, scale=None):
    # Noise can invalidate a phase vote. A declined probe is non-destructive,
    # so repeat calibration on the same addresses, never a timed dispatch.
    raw = _aligned_copy(t)
    for _ in range(3):
        result = pack_moe_weight_(raw, stage=stage, tile_n=128 * stage, scale=scale)
        if isinstance(result, PlacedMoEWeight):
            return result
    return None


def _cached_kimi_pair(w1, w2, scale):
    import torch

    sources = (w1, w2, scale)
    # Inference tensors have no mutation counter. Use explicit packing for
    # those, rather than risk silently serving an old copy after an update.
    if any(t.is_inference() for t in sources):
        return None
    key = tuple(map(id, sources))
    versions = tuple((t.data_ptr(), t._version) for t in sources)
    stream = torch.cuda.current_stream(w1.device)
    entry = _kimi_cache.get(key)
    if entry is not None:
        refs, previous, pair, owner, ready = entry
        if previous == versions and all(r() is t for r, t in zip(refs, sources)):
            if stream == owner:
                return pair
            stream.wait_event(ready)
            for buf in (
                pair[0].weight,
                pair[0].blocks,
                pair[1].weight,
                pair[1].blocks,
                pair[2],
            ):
                buf.record_stream(stream)
            return pair
    if torch.cuda.is_current_stream_capturing():
        return None

    def release(ref):
        current = _kimi_cache.get(key)
        if current is not None and any(r is ref for r in current[0]):
            _kimi_cache.pop(key, None)

    # Pack into private allocations. A failed second probe must not leave
    # a partially converted first projection visible to the caller.
    packed_scale = _aligned_copy(scale)
    first = _pack_copy(w1, 1, packed_scale)
    if first is None:
        return None
    second = _pack_copy(w2, 2)
    if second is None:
        return None
    pair = (first, second, packed_scale)
    refs = tuple(weakref.ref(t, release) for t in sources)
    _kimi_cache[key] = refs, versions, pair, stream, stream.record_event()
    return pair


def maybe_place_kimi(w1, w2, s1, s2, metadata, ep):
    """Opt-in native Kimi pair, or the unmodified public fused_moe operands."""
    import torch

    plain = (w1, w2, s1)
    e, k = (112, 3072) if ep else (896, 384)
    kw = getattr(metadata.stage2, "keywords", None) or {}
    name = kw.get("kernelName2") or kw.get("kernelName", "")
    if (
        w1.shape != (e, 2 * k, 1792)
        or w2.shape != (e, 3584, k // 2)
        or w1.dtype != w2.dtype
        or not getattr(w1, "gate_up_interleave", False)
        or not getattr(w2, "is_shuffled", False)
        or s1 is None
        or s2 is None
        or s1.element_size() != 1
        or s2.element_size() != 1
        or s1.numel() != e * 2 * k * 112
        or not all(
            t.device == w1.device and t.is_contiguous() for t in (w1, w2, s1, s2)
        )
        or not name.startswith("flydsl_moe2_layout_afp8_wfp4_bf16_")
        or "_atomic" not in name
        or not w1.is_cuda
        or not torch.version.hip
        or os.getenv("AITER_FLYDSL_IOD_RUNTIME_XCC", "1") != "1"
        or not torch.cuda.get_device_properties(w1.device).gcnArchName.startswith(
            "gfx950"
        )
    ):
        return plain
    with torch.cuda.device(w1.device):
        return _cached_kimi_pair(w1, w2, s1) or plain


def fused_moe_iod(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    *,
    w1_scale,
    w2_scale,
    expert_mask=None,
    intermediate_pad=0,
    reduction=False,
):
    """Kimi SiTUv2 A8W4 with a placed GUI W1 and optionally placed V2 W2.

    Reuse the normal sorter, quantizer, tuned dispatch and V2 down-projection.
    By default a plain W1 runs the unmodified baseline.
    Set reduction=True for a BF16 row per route and fixed-order FP32 top-k
    summation, including on the plain baseline. This needs M*topk*H*2 bytes.
    Never pass a placed weight to a backend that does not know its layout.
    """
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import (
        _flydsl_stage1_wrapper,
        _flydsl_v2_stage2_wrapper,
        _fused_moe_impl,
        _mxfp4_a4w4_stage1_fw,
    )

    if reduction:
        from .moe_common import _flydsl_stage2_fp8_enabled, _mxfp4_intermediate_enabled

        if _flydsl_stage2_fp8_enabled() or _mxfp4_intermediate_enabled():
            raise ValueError("IOD reduction requires uncompressed BF16 route rows")

    def require_flydsl(meta):
        if (
            meta.run_1stage
            or meta.full_impl is not None
            or getattr(meta.stage1, "func", meta.stage1)
            not in (_flydsl_stage1_wrapper, _mxfp4_a4w4_stage1_fw)
        ):
            raise ValueError("expected a two-stage FlyDSL A8W4 configuration")
        # The EP8 512-token CSV row pairs BM128 with BN256. At the placed
        # BN128 width, BM64 avoids doubling the number of idle padded rows.
        # Change both kernels and the sorter together, before any sorting.
        if (
            placed
            and w1.shape == (112, 6144, 1792)
            and w1.tile_n == 128
            and expert_mask is not None
            and 256 < hidden_states.shape[0] <= 512
            and meta.block_m == 128
            and getattr(meta.stage1, "func", None) is _flydsl_stage1_wrapper
            and getattr(meta.stage2, "func", None) is _flydsl_v2_stage2_wrapper
            and meta.stage1.keywords["kernelName"]
            == "flydsl_moe1_afp8_wfp4_bf16_t128x256x256_w4_gui_fp8"
            and meta.stage2.keywords["kernelName"]
            == "flydsl_moe2_layout_afp8_wfp4_bf16_t128x256x128_atomic_nt_sbm128"
        ):
            meta = replace(
                meta,
                block_m=64,
                stage1=partial(
                    meta.stage1,
                    kernelName="flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w3_gui_fp8",
                ),
                stage2=partial(
                    meta.stage2,
                    kernelName="flydsl_moe2_layout_afp8_wfp4_bf16_t64x256x256_atomic_nt_sbm64",
                ),
            )
        if isinstance(w2, PlacedMoEWeight) or reduction:
            from aiter.moev2.segments.mxmoe import _mxfp4_a4w4_stage2_fw

            fn = getattr(meta.stage2, "func", None)
            if fn not in (_mxfp4_a4w4_stage2_fw, _flydsl_v2_stage2_wrapper):
                raise ValueError("IOD requires FlyDSL V2, not OPUS or native MXMOE")
            key = "kernelName2" if fn is _mxfp4_a4w4_stage2_fw else "kernelName"
            name = meta.stage2.keywords.get(key, "")
            if not name.startswith("flydsl_moe2_layout_afp8_wfp4_bf16_") or (
                "_atomic" not in name and not (reduction and "_reduce" in name)
            ):
                raise ValueError("expected FlyDSL V2 BF16 A8W4 GEMM2")
            if reduction:
                # Select before sorting so the existing V2 wrapper owns scratch,
                # EP masking, and reduction. Do not mutate cached metadata.
                meta = replace(
                    meta,
                    stage2=partial(
                        meta.stage2, **{key: name.replace("_atomic", "_reduce", 1)}
                    ),
                )
        return meta

    placed = isinstance(w1, PlacedMoEWeight)
    if placed and (
        w1.stage != 1 or not w1.gate_up_interleave or w1.dtype != dtypes.fp4x2
    ):
        raise ValueError("expected interleaved MXFP4 W1")
    if isinstance(w2, PlacedMoEWeight):
        e, k = (112, 3072) if expert_mask is not None else (896, 384)
        if (
            not placed
            or intermediate_pad
            or w1.shape != (e, 2 * k, 1792)
            or w2.shape != (e, 3584, k // 2)
            or w2.stage != 2
            or w2.tile_n != 256
            or w2.dtype != dtypes.fp4x2
        ):
            raise ValueError("expected paired native Kimi W1 and V2 BN256 W2")
    if placed and intermediate_pad:
        if intermediate_pad != 128 or w1.shape != (896, 1024, 1792):
            raise ValueError("only Kimi TP8 384+128 padding is supported")
        w1 = replace(w1, intermediate_pad=intermediate_pad)
    return _fused_moe_impl(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        expert_mask=expert_mask,
        activation=ActivationType.Situv2.value,
        quant_type=QuantType.per_1x32.value,
        quant_dtype_a=dtypes.fp8,
        gate_mode="interleave",
        beta=4.0,
        linear_beta=25.0,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        intermediate_pad=intermediate_pad,
        _metadata_transform=require_flydsl if placed or reduction else None,
    )


def pack_moe_weight_(
    weight,
    *,
    stage,
    tile_n,
    b_dtype="fp4",
    gate_mode="interleave",
    panel_k=None,
    scale=None,
    m_strip=0,
):
    """Opt-in, destructive placement; disabled or inconclusive returns input unchanged.

    W1 fixes the launch N tile; W2 must match the requested tile. In fixed
    rotation mode, pack on the target stream for locality. Runtime XCC
    mode requires paired dispatch (see module docstring).
    Keep the returned object alive across all HIP graph replays.
    For native Kimi W13 and EP8 V2 W2, panel_k=4 or 8 transposes 8-column panels.
    Auto selects K4_N2 on native GUI W13 BN128 and EP8 W2 BN256, else 0.
    On both W13 and V2 W2 (including TP8), scale optionally
    places the supplied shuffled scale IN PLACE, and m_strip overrides the
    default schedule. A declined probe leaves both input tensors unchanged.
    """
    if os.getenv("AITER_FLYDSL_IOD_PLACE") != "1":
        return weight
    import torch
    from aiter.jit.utils.chip_info import get_num_xcds

    if stage not in (1, 2) or b_dtype != "fp4":
        raise ValueError("expected stage 1/2 and fp4 B")
    if stage == 2:
        gate_mode = ""
    elif gate_mode not in ("interleave", "separated"):
        raise ValueError("unsupported gate mode")
    if not weight.is_cuda or not torch.version.hip:
        return weight
    with torch.cuda.device(weight.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("place MoE weights before graph capture")
        if (
            torch.cuda.get_device_properties(weight.device).gcnArchName.split(":")[0]
            != "gfx950"
            or get_num_xcds(device_index=weight.device.index) != 8
        ):
            return weight
        experts, rows, cols = weight.shape
        if panel_k is None:
            native_w1 = (
                stage == 1
                and gate_mode == "interleave"
                and tile_n == 128
                and weight.shape in ((112, 6144, 1792), (896, 768, 1792))
            )
            ep_w2 = stage == 2 and tile_n == 256 and weight.shape == (112, 3584, 1536)
            panel_k = K4_N2 if native_w1 or ep_w2 else 0
        if stage == 2 and (panel_k or scale is not None or m_strip):
            if (
                tile_n != 256
                or m_strip
                or panel_k not in (0, 4, 8, K4_N2)
                or (experts, rows, cols) not in ((112, 3584, 1536), (896, 3584, 192))
                or (cols == 192 and panel_k)
            ):
                raise ValueError("V2 W2 requires native Kimi BN256; panels require EP8")
        elif panel_k or scale is not None or m_strip:
            if (
                stage != 1
                or panel_k not in (0, 4, 8, K4_N2)
                or gate_mode != "interleave"
                or tile_n != 128
                or (experts, rows, cols) not in ((112, 6144, 1792), (896, 768, 1792))
                or m_strip not in (0, 1, 2, 4, 8)
            ):
                raise ValueError("panel options require native Kimi GUI W13 BN128")
        if scale is not None:
            if (
                scale.device != weight.device
                or not scale.is_contiguous()
                or scale.element_size() != 1
                or scale.requires_grad
                or scale.numel() != experts * rows * ((cols + 127) // 128) * 8
                or scale.untyped_storage().data_ptr()
                == weight.untyped_storage().data_ptr()
            ):
                raise ValueError("expected a separate contiguous shuffled weight scale")
            if scale.data_ptr() % (2 * RUN):
                return weight
        separated = gate_mode == "separated"
        if (
            not weight.is_contiguous()
            or weight.element_size() != 1
            or weight.requires_grad
            or not experts
            or not rows
            or tile_n not in (128, 256)
            or rows % ((4 if separated else 2) * tile_n)
            or not cols
            or (tile_n * cols) % RUN
            or cols % 64
            or cols > 2048
            or weight.data_ptr() % (2 * RUN)
        ):
            return weight
        # TP8 has three pairs per expert, so transpose eight local experts
        # together. The GPU reader uses the same 24-pair group as EP8.
        batch = 8 if panel_k and rows == 768 else 1
        if panel_k in (4, 8) and stage == 2:
            # Seven BN256 pairs per expert: four experts fill 56 column pairs.
            batch = 4
        raw = weight.view(torch.uint8).view(experts // batch, -1, RUN)
        try:
            if scale is not None:
                scale_fit = _measure(scale.view(torch.uint8))
                if scale_fit is None:
                    return weight
            measured = _measure(raw)
        except (OSError, RuntimeError) as exc:
            warnings.warn(f"MoE IOD probe unavailable; keeping plain weights: {exc}")
            return weight
        if measured is None:
            return weight
        phases, parity, rotation = measured
        first = weight.data_ptr() % PAGE // (2 * RUN)
        plan = _plan(
            phases.to(weight.device),
            first,
            raw.size(0),
            raw.size(1),
            tile_n * cols // RUN,
            parity.to(weight.device),
            panel_k,
        )
        if scale is not None:
            packed, high = _scale_plan(
                scale, *scale_fit[:2], w2_steps=cols // 64 if stage == 2 else 0
            )
        result = _place(
            weight, raw, plan, rotation, stage, gate_mode, b_dtype, tile_n, panel_k
        )
        if scale is not None:
            scale.view(torch.uint8).copy_(packed.view_as(scale))
            result.blocks.bitwise_or_(high)
        return replace(
            result,
            placed_scale=scale.detach() if scale is not None else None,
            m_strip=m_strip,
        )


def _scale_plan(scale, phases, parity, w2_steps=0):
    """Pair shuffled scales by their own page phases, without extra padding."""
    import torch

    # EP W2: each 256-row tile is 24 KiB. TP W2: two 4 KiB tiles per stripe.
    # W13: four 14 KiB tiles per domain occupy seven stripes.
    group, tile_bytes = {0: (4, 14336), 24: (1, 24576), 3: (2, 4096)}[w2_steps]
    src = scale.view(torch.uint8).view(-1, group, 2, tile_bytes)
    n = group * tile_bytes // RUN
    pairs = torch.arange(src.size(0) * n, device=scale.device)
    absolute = pairs + scale.data_ptr() % PAGE // (2 * RUN)
    home = (
        phases.to(scale.device)[absolute // PAIRS]
        ^ parity.to(scale.device)[absolute % PAIRS]
    )
    order = pairs[:, None] * 2 + (home[:, None] ^ torch.arange(2, device=scale.device))
    packed = torch.empty_like(src).view(-1, RUN)
    stripes = src.transpose(1, 2).reshape(-1, 2, n, RUN).transpose(1, 2)
    packed.index_copy_(0, order.flatten(), stripes.reshape(-1, RUN))
    if w2_steps:
        sides = order.view(-1, n, 2).transpose(1, 2) & 1
        high = (sides << torch.arange(24, 24 + n, device=scale.device)).sum(-1).int()
        # Both 128-row halves use the same scale mask for a BN256 tile.
        high = high[:, None, :, None].expand(-1, group, 2, 2)
        return packed, high.reshape(-1)
    # Up to three stripes overlap a tile. Reuse spare bits of the 28-bit
    # weight mask; a non-overlapping final stripe is never read.
    start = pairs.new_tensor([0, 1, 3, 5])
    idx = (start[:, None] + torch.arange(3, device=scale.device)).clamp_max(6)
    sides = order.view(-1, 7, 2)[:, idx, :].transpose(2, 3) & 1
    high = (sides << torch.arange(28, 31, device=scale.device)).sum(-1).int()
    return packed, high.flatten()


def _place(weight, raw, plan, rotation, stage, gate_mode, b_dtype, tile_n, panel_k=0):
    import torch

    # One 32x512 (or 128x128) MXFP4 stripe is exactly 8 KiB. Pack the physical
    # bit 13 of every stripe into one word per 128 rows, including page splits.
    steps = weight.size(2) // 64
    shifts = torch.arange(steps, device=weight.device)
    blocks = ((plan.view(-1, steps).long() & 1) << shifts).sum(-1).int()
    destinations = plan.long()
    scratch = torch.empty_like(raw[0])
    for e in range(len(plan)):
        # A BN128 W1 wave consumes 32 rows. Group its four K steps so
        # consecutive loads stay within one local stripe.
        if (
            stage == 1
            and panel_k in (0, K4_N2)
            and steps % 4 == 0
            and tile_n == 128
        ):
            scratch.view(-1, steps // 4, 4, 2, 1024).copy_(
                raw[e].view(-1, 2, steps // 4, 4, 1024).permute(0, 2, 3, 1, 4)
            )
        else:
            scratch.view(-1, steps, 8, 1024).copy_(
                raw[e].view(-1, 8, steps, 1024).transpose(1, 2)
            )
        raw[e].index_copy_(0, destinations[e], scratch)
    return PlacedMoEWeight(
        weight,
        blocks,
        weight.data_ptr(),
        tuple(weight.shape),
        stage,
        gate_mode,
        b_dtype,
        tile_n,
        rotation,
        panel_k=panel_k,
    )
