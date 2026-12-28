# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""HIP delayed Mega-mHC with BF16 or fused MXFP8 output in a single launch."""

import os
import threading
from dataclasses import dataclass
from functools import cache

import torch
import triton
import triton.language as tl
from torch import Tensor

from .. import logger
from ..jit.core import compile_ops
from ..jit.utils.asm_guard import is_gfx1250_asm_supported
from ..jit.utils.chip_info import get_gfx_runtime

__all__ = [
    "MEGA_MHC_RES_KS",
    "MegaMHCWorkspace",
    "mega_mhc",
    "mega_mhc_post_shuffled",
    "mega_mhc_res_preshuffle_supported",
    "mega_mhc_res_repeat",
    "mega_mhc_res_shuffle",
    "mega_mhc_res_unshuffle",
    "mega_mhc_shuffle_fn",
    "precompile_mega_mhc_post_shuffled",
    "prepare_mega_mhc",
]


_STREAM_HIDDEN_SIZES = (5120, 7168)

_STREAM_VARIANTS = (
    "decode4",
    "decode_small",
    "decode8",
    "small16",
    "small128",
    "small",
    "mid256",
    "mid384",
    "mid512",
    "mid1024",
    "mid2048",
    "large",
    "tail",
    "generic",
    # gfx1250: IDs 14.. select the kernels in csrc/kernels/mega_mhc_gfx1250.cu.
    "gfx1250_split32",
    "gfx1250_split16",
    "gfx1250_split8",
    "gfx1250_split4",
    "gfx1250_split2",
    "gfx1250_large",
    "gfx1250_split5",
    "gfx1250_split10",
    "gfx1250_split14",
    "gfx1250_split3",
    "mid768",  # gfx950, H=5120, T=513..768: five column splits.
    "post192",  # gfx950, H=5120, T=129..256: register-local post-mix, ten waves.
    # gfx950, H=5120, post + pre calls of the small variants (T=9..128): one
    # workgroup a token row writes residual_out and the layer input, the split
    # tiles only reduce the gates. Chosen per call; same workspace and outputs.
    "small_m",
)

_SMALL_M_VARIANTS = frozenset(("small16", "small128", "small"))

_DISTRIBUTED_VARIANTS = frozenset(
    (
        "decode_small",
        "decode4",
        "decode8",
        "small",
        "small16",
        "small128",
        "mid256",
        "mid384",
        "mid512",
        "mid1024",
        "mid2048",
        "mid768",
        "post192",
        "gfx1250_split32",
        "gfx1250_split16",
        "gfx1250_split8",
        "gfx1250_split4",
        "gfx1250_split2",
        "gfx1250_split5",
        "gfx1250_split10",
        "gfx1250_split14",
        "gfx1250_split3",
    )
)

# Counters carry generation tags and partials are compact [split, T, 32].
# gfx1250_large uses them for the split tiles of a partial final CU round.
_TAGGED_VARIANTS = _DISTRIBUTED_VARIANTS | {"gfx1250_large"}

# Largest split first; each token tile and split gets its own CU.
_GFX1250_SPLITS = (32, 16, 8, 4, 2)

# On 256 CUs, (split, most token tiles) per hidden size from a gfx1250 sweep
# of all split counts that divide H / 32. Splits 10 and 14 fill up to 240 and
# 252 CUs where 16 or 8 would leave a third idle; clusters of 5 (three per
# 16-WGP shader engine) hold up to 48 tiles. Split 3 deals 128-column units
# (1792/1664/1664 for H = 5120) and fills up to 240 CUs from 65 to 80 tiles;
# 81..128 tiles stay on split 2.
_GFX1250_SPLIT_TABLE = {
    5120: ((32, 8), (10, 24), (8, 32), (5, 48), (4, 64), (3, 80), (2, 128)),
    7168: ((32, 8), (14, 18), (8, 32), (4, 64), (2, 128)),
}


def _select_stream_variant(tokens, hidden=5120):
    if tokens == 0:
        return "generic", 1
    # H=5120 specializations: post192 replaces mid256 over 9..16 token tiles
    # (no-post shares mid256's kernel), and mid768 replaces mid1024 over
    # 33..48 tiles, where five splits keep the grid within 240 CUs.
    if 128 < tokens <= 256 and hidden == 5120:
        return "post192", 16
    if 512 < tokens <= 768 and hidden == 5120:
        return "mid768", 5
    if tokens == 4:
        return "decode4", 32
    if tokens < 4:
        return "decode_small", 32
    if tokens <= 8:
        return "decode8", 32
    if tokens == 16:
        return "small16", 32
    if tokens == 128:
        return "small128", 32
    if tokens <= 128:
        return "small", 32
    for limit, split in ((256, 16), (384, 10), (512, 8), (1024, 4), (2048, 2)):
        if tokens <= limit:
            if limit == 384 and hidden != 5120:
                split = 8
            return f"mid{limit}", split
    # One to eight tiles past whole rounds of 256 CUs: split them over H.
    if tokens > 4096 and 1 <= (tokens + 15) // 16 % 256 <= 8:
        return "tail", 1
    return "large", 1


def _select_gfx1250_variant(tokens, cu, hidden=5120):
    if tokens == 0:
        return "generic", 1
    blocks = (tokens + 15) // 16
    table = _GFX1250_SPLIT_TABLE.get(hidden) if cu == 256 else None
    if table is not None:
        for split, most in table:
            if blocks <= most:
                return f"gfx1250_split{split}", split
        return "gfx1250_large", 1
    for split in _GFX1250_SPLITS:
        if blocks * split <= cu:
            return f"gfx1250_split{split}", split
    return "gfx1250_large", 1


# gfx1250 H=5120 asm kernels (hsa/gfx1250/mega_mhc), on by default on the
# validated 256-CU configuration; AITER_MEGA_MHC_ASM=0 keeps the HIP kernels.
# Per output: (token tile, largest T).
# Tiles 16/32 are one cluster of 16 split workgroups per tile, up to the T
# whose grid fills 256 CUs once (a second round costs 4-7 us); tile 64 is the
# persistent 16-cluster kernel and takes any T, except without post-mix, where
# the HIP kernels are faster from four 1024-token rounds (T > 3072) on.
_ASM_PS_NO_POST_MAX = 3072
# The HIP split-3 kernels (65..80 token tiles) beat PS's partial second round.
_ASM_PS_HIP_RANGE = (1025, 1280)
_ASM_TILES = {
    "bf16": ((16, 256), (32, 512), (64, None)),
    "mxfp8": ((16, 256), (32, 512), (64, None)),
}
# Collapse mode 2: the collapse reads the BF16-rounded updated residual, the
# RMS sum of squares the unrounded FP32 values.
_ASM_CS = 2
_ASM_SPLITS = 16
# The asm grids were validated on 256 CUs (16 shader engines of 16 CUs).
_ASM_CUS = 256


# Complete MXFP8/post R36 scopes: 116 signatures, 119 execution modes.
# Default dispatch follows the requested 15% -> 3% -> 0% coverage policy.
_FLYDSL_MXFP8_POST_PS_TOKENS = frozenset({
    640, 768, 896, 1024, 1408, 1536, 1792, 1920,
    2048, 2176, 2304, 2560, 2688, 2816, 2944, 3072,
    3200, 3456, 3584, 3712, 3840, 3968, 4096, 4224,
    4352, 4480, 4608, 4736, 4864, 4992, 5120, 5248,
    5376, 5504, 5632, 5760, 5888, 6016, 6144, 6272,
    6400, 6528, 6656, 6784, 6912, 7040, 7296, 7424,
    7552, 7680, 7808, 7936, 8064, 8192, 8320, 8448,
    8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472,
    9600, 9728, 9856, 9984, 10112, 10240, 10368, 10496,
    10624, 10752, 11008, 11136, 11264, 11392, 11520, 11648,
    11776, 11904, 12032, 12160, 12288, 12416, 12544, 12800,
    12928, 13056, 13184, 13312, 13440, 13568, 13696, 13824,
    13952, 14080, 14208, 14336, 14464, 14592, 14720, 14848,
    14976, 15104, 15232, 15360, 15488, 15616, 15744, 15872,
    16000, 16128, 16256, 16384,
})

# Complete BF16/post R12 scopes: all 119 measured modes are within 3%.
# This round uses the requested 15% -> 3% -> 0% coverage policy.
_FLYDSL_BF16_POST_PS_TOKENS = frozenset({
    640, 768, 896, 1024, 1408, 1536, 1792, 1920,
    2048, 2176, 2304, 2560, 2688, 2816, 2944, 3072,
    3200, 3456, 3584, 3712, 3840, 3968, 4096, 4224,
    4352, 4480, 4608, 4736, 4864, 4992, 5120, 5248,
    5376, 5504, 5632, 5760, 5888, 6016, 6144, 6272,
    6400, 6528, 6656, 6784, 6912, 7040, 7296, 7424,
    7552, 7680, 7808, 7936, 8064, 8192, 8320, 8448,
    8576, 8704, 8832, 8960, 9088, 9216, 9344, 9472,
    9600, 9728, 9856, 9984, 10112, 10240, 10368, 10496,
    10624, 10752, 11008, 11136, 11264, 11392, 11520, 11648,
    11776, 11904, 12032, 12160, 12288, 12416, 12544, 12800,
    12928, 13056, 13184, 13312, 13440, 13568, 13696, 13824,
    13952, 14080, 14208, 14336, 14464, 14592, 14720, 14848,
    14976, 15104, 15232, 15360, 15488, 15616, 15744, 15872,
    16000, 16128, 16256, 16384,
})


@cache
def _device_cus(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


@cache
def _flydsl_split3_device_supported(index):
    """The accepted complete split3 kernels use the observed CU256/XCC8 map."""
    from ..jit.utils.chip_info import get_num_xcds

    return _device_cus(index) == 256 and get_num_xcds(default=None) == 8


def _asm_enabled(arch, hidden):
    """Whether the current device may run the asm kernels at all."""
    return (
        arch == "gfx1250"
        and hidden == 5120
        and os.environ.get("AITER_MEGA_MHC_ASM", "1") != "0"
        and all(
            os.environ.get(name) is None
            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
        )
        and is_gfx1250_asm_supported()
        and _device_cus(torch.cuda.current_device()) == _ASM_CUS
    )


def _asm_partial_words(tokens):
    """FP32 partials of every asm kernel: [16][T][32], then SQC's [16][T]."""
    return _ASM_SPLITS * tokens * 33


def _select_asm_tile(tokens, out_dtype):
    for tile, most in _ASM_TILES[out_dtype]:
        if most is None or tokens <= most:
            return tile
    return None


def _asm_scratch_tokens(tokens):
    """Whether some (post, pre, output) call with this T can run an asm kernel."""
    tile = _select_asm_tile(tokens, "mxfp8")
    return tile is not None and not (
        tile == 64 and _ASM_PS_HIP_RANGE[0] <= tokens <= _ASM_PS_HIP_RANGE[1]
    )


@compile_ops("module_mega_mhc_asm", fc_name="mega_mhc_asm_available", ffi_type="ctypes")


def _mega_mhc_gfx1250_asm_available(
    tile_tokens: int,
    mxfp8: bool,
    scale_row_major: bool,
    has_post: bool,
    identity_pre: bool,
    cs: int,
) -> int: ...


@cache
def _asm_available(tile_tokens, mxfp8, scale_row_major, has_post, identity_pre):
    try:
        return bool(
            _mega_mhc_gfx1250_asm_available(
                tile_tokens, mxfp8, scale_row_major, has_post, identity_pre, _ASM_CS
            )
        )
    except Exception as e:  # noqa: BLE001
        # A module that cannot build or load must not break the default path.
        logger.warning("mega_mhc asm kernels unavailable, using HIP: %s", e)
        return False


def _asm_tile(
    arch,
    tokens,
    hidden,
    out_dtype,
    has_post,
    identity_pre,
    scale_row_major=False,
    res_preshuffle=False,
    sinkhorn_repeat=20,
):
    """Token tile of the asm kernel a mega_mhc call runs, None for HIP."""
    if (
        not tokens
        or res_preshuffle
        or sinkhorn_repeat != 20
        or not _asm_enabled(arch, hidden)
    ):
        return None
    tile = _select_asm_tile(tokens, out_dtype)
    if tile == 64 and (
        (not has_post and tokens > _ASM_PS_NO_POST_MAX)
        or _ASM_PS_HIP_RANGE[0] <= tokens <= _ASM_PS_HIP_RANGE[1]
    ):
        return None
    mxfp8 = out_dtype == "mxfp8"
    if tile is None or not _asm_available(
        tile, mxfp8, mxfp8 and scale_row_major, has_post, identity_pre
    ):
        return None
    return tile


@compile_ops("module_mega_mhc_asm", fc_name="mega_mhc_asm", ffi_type="ctypes")


def _mega_mhc_gfx1250_asm_launch(
    residual_out: Tensor,
    post_out: Tensor,
    comb_out: Tensor,
    layer_input: Tensor,
    quant_out: Tensor | None,
    quant_scale: Tensor | None,
    next_pre: Tensor,
    residual: Tensor,
    fn_packed: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    pre_mix: Tensor | None,
    sublayer_out: Tensor | None,
    post_mix: Tensor | None,
    comb_mix: Tensor | None,
    norm_weight: Tensor,
    partials: Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult: float,
    norm_eps: float,
    sinkhorn_repeat: int,
    tile_tokens: int,
    mxfp8: bool,
    scale_row_major: bool,
    has_post: bool,
    identity_pre: bool,
    cs: int,
) -> None: ...


def mega_mhc_shuffle_fn(fn):
    """[H/32, stream, operand, lane, 8] BF16; the last operand packs hi/lo.

    The first 16 projection rows use two operands; rows 16..23 use the two
    halves of one operand. This reduces four MFMA instructions to three.
    """
    if not fn.is_cuda or fn.dtype != torch.float32 or fn.ndim != 2:
        raise ValueError("fn must be a GPU FP32 matrix")
    if fn.shape[0] != 24 or fn.shape[1] % 128 or not fn.is_contiguous():
        raise ValueError("fn must be contiguous (24, 4*H), H divisible by 32")
    with torch.no_grad():
        hidden = fn.shape[1] // 4
        hi = fn.to(torch.bfloat16)
        lo = (fn - hi.float()).to(torch.bfloat16)
        hi = hi.view(24, 4, hidden)
        lo = lo.view(24, 4, hidden)
        operands = torch.stack([hi[:16], lo[:16], torch.cat([hi[16:], lo[16:]])])
        return (
            operands.view(3, 16, 4, hidden // 32, 4, 8)
            .permute(3, 2, 0, 4, 1, 5)
            .contiguous()
            .view(torch.int32)
        )


@cache
def _native_launcher(hidden):
    # Fixed names share the same JSON recipes between JIT and wheel prebuilds.
    suffix = f"h{hidden}" if hidden else "generic"

    def launch(
        residual_out: Tensor,
        post_out: Tensor,
        comb_out: Tensor,
        layer_input: Tensor,
        quant_out: Tensor,
        quant_scale: Tensor,
        next_pre: Tensor,
        residual: Tensor,
        fn_packed: Tensor,
        hc_scale: Tensor,
        hc_base: Tensor,
        pre_mix: Tensor,
        sublayer_out: Tensor,
        post_mix: Tensor,
        comb_mix: Tensor,
        norm_weight: Tensor,
        partials: Tensor,
        counters: Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult: float,
        norm_eps: float,
        sinkhorn_repeat: int,
        split_k: int,
        has_post: bool,
        identity_pre: bool,
        variant: int,
        mxfp8: bool,
        res_preshuffle: bool,
        scale_row_major: bool,
    ) -> None: ...

    launch.__name__ = f"_mega_mhc_stream_{suffix}"
    launch.__qualname__ = launch.__name__
    return compile_ops(
        f"module_mega_mhc_stream_{suffix}",
        fc_name="mega_mhc_bf16",
        develop=True,
    )(launch)


@dataclass(frozen=True)
class MegaMHCWorkspace:
    """Scratch and dispatch configuration for one shape on one device/stream.

    Contains no weights; serial calls with different packs can share it.
    Explicitly prepared workspaces own private buffers. Keep them alive for any
    graph capturing them and reuse only on their preparation device/stream.
    For automatic tuning, split_k records scratch capacity: post kernels may
    use fewer splits. The same workspace supports both post and no-post calls.
    """

    partials: Tensor
    counters: Tensor
    tokens: int
    hidden: int
    split_k: int
    stream: int
    variant: str = "generic"
    generic_partials: Tensor | None = None
    generic_counters: Tensor | None = None
    # FP32 partials for the gfx1250 asm kernels; None when they are off.
    asm_partials: Tensor | None = None


def _require_tensor(x, name, shape, dtype, device):
    if not isinstance(x, Tensor) or x.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if x.dtype != dtype or x.device != device or not x.is_contiguous():
        raise ValueError(f"{name} must be contiguous {dtype} on {device}")


class _Scratch:
    """Weight-independent scratch shared by serial calls on one device/stream.

    Kernels re-arm counters themselves. Only allocation/growth clears them.
    Keep replaced buffers alive for captured graphs; geometric growth bounds
    retained storage. Graphs using the same scratch must also replay serially.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.buffers = {}
        self.retired = []

    def get(self, device, n_partials, n_counters):
        key = (device, torch.cuda.current_stream(device).cuda_stream)
        with self.lock:
            part, cnt = self.buffers.get(key, (None, None))
            grow_part = part is None or part.numel() < n_partials
            grow_cnt = cnt is None or cnt.shape[1] < n_counters
            if (grow_part or grow_cnt) and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Warm up Mega-MHC scratch on the capture stream before capture"
                )
            if grow_part:
                capacity = max(n_partials, 32 if part is None else 2 * part.numel())
                if part is not None:
                    self.retired.append(part)
                part = torch.empty(capacity, device=device, dtype=torch.float32)
            if grow_cnt:
                capacity = max(n_counters, 32 if cnt is None else 2 * cnt.shape[1])
                if cnt is not None:
                    self.retired.append(cnt)
                # Generic and generation-tagged protocols need separate counters.
                cnt = torch.zeros((2, capacity), device=device, dtype=torch.int32)
            self.buffers[key] = (part, cnt)
            return part[:n_partials], cnt[0, :n_counters], cnt[1, :n_counters]


_SCRATCH = _Scratch()


def prepare_mega_mhc(
    device: torch.device,
    tokens: int,
    hidden: int,
    *,
    split_k: int | None = None,
):
    """Prepare private scratch from dimensions on the current stream of device.

    H=5120/7168 on gfx950 and gfx1250 uses the tuned stream kernels.
    Explicit split_k, other H and gfx942 select the portable generic kernel
    with the same weight layout. The workspace also supports non-default
    Sinkhorn repeats via the generic path. It never receives or stores
    weights. Prepare before graph capture; pass the packed weight separately
    to each mega_mhc call.
    """
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare_mega_mhc must run before graph capture")
        return _prepare_scratch(device, tokens, hidden, split_k, reuse_scratch=False)


def _prepare_scratch(device, tokens, hidden, split_k=None, *, reuse_scratch=True):
    """Select the kernel and obtain its buffers from dimensions only."""
    if (
        not isinstance(tokens, int)
        or tokens < 0
        or tokens > (2**31 - 1) // 32
        or not 0 < hidden <= 65536
        or hidden % 32
    ):
        raise ValueError("unsupported T or H")
    with torch.cuda.device(device):
        arch = get_gfx_runtime()
        if arch not in ("gfx950", "gfx942", "gfx1250"):
            raise RuntimeError(
                f"mega_mhc requires gfx950, gfx942 or gfx1250, got {arch}"
            )
        blocks = (tokens + 15) // 16
        cu = torch.cuda.get_device_properties(device).multi_processor_count
        asm_words = (
            _asm_partial_words(tokens)
            if split_k is None
            and _asm_enabled(arch, hidden)
            and _asm_scratch_tokens(tokens)
            else 0
        )
        if arch == "gfx950" and hidden in _STREAM_HIDDEN_SIZES:
            variant, selected_split = _select_stream_variant(tokens, hidden)
        elif arch == "gfx1250" and hidden in _STREAM_HIDDEN_SIZES:
            variant, selected_split = _select_gfx1250_variant(tokens, cu, hidden)
        else:
            variant = "generic"
            selected_split = max(
                k
                for k in range(1, 21)
                if hidden % (32 * k) == 0 and (k == 1 or max(blocks, 1) * k <= cu)
            )
        if split_k is not None:
            variant, selected_split = "generic", split_k
        distributed = variant in _DISTRIBUTED_VARIANTS
        masked = any(
            os.environ.get(name) is not None
            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
        )
        if distributed and (masked or (arch != "gfx1250" and cu < 256)):
            variant, selected_split, distributed = "generic", 1, False
        tagged = variant in _TAGGED_VARIANTS
        split_k = selected_split
        # Split 3 deals whole 128-column units (ragged for H = 5120).
        if (
            not isinstance(split_k, int)
            or not 1 <= split_k <= 32
            or (
                hidden % 128 if variant == "gfx1250_split3" else hidden % (32 * split_k)
            )
        ):
            raise ValueError("split_k must be 1..32 and H divisible by 32*split_k")
        # The distributed kernels have a bounded wait and handoff path;
        # still keep the tuned grid at no more than one WG per CU.
        if distributed and (
            blocks * split_k > cu
            if arch == "gfx1250"
            else ((blocks + 7) // 8) * split_k > 32
        ):
            raise ValueError("distributed split grid exceeds one workgroup per CU")
        hip_words = split_k * blocks * 16 * 32
        # The HIP and asm kernels share one partial buffer: a call runs one of them.
        if reuse_scratch:
            storage, generic_counters, distributed_counters = _SCRATCH.get(
                device, max(hip_words, asm_words), blocks * 32
            )
            counters = distributed_counters if tagged else generic_counters
        else:
            storage = torch.empty(
                max(hip_words, asm_words), device=device, dtype=torch.float32
            )
            # Initialize both protocols in one operation for a private workspace.
            counter_storage = torch.zeros(
                (2 if tagged else 1, blocks * 32),
                device=device,
                dtype=torch.int32,
            )
            counters = counter_storage[0]
            generic_counters = counter_storage[1] if tagged else counters
        generic_partials = storage[:hip_words].view(split_k, blocks, 16, 32)
        partials = (
            generic_partials.view(-1)[: split_k * tokens * 32]
            if tagged
            else generic_partials
        )
        return MegaMHCWorkspace(
            partials,
            counters,
            tokens,
            hidden,
            split_k,
            torch.cuda.current_stream(device).cuda_stream,
            variant,
            generic_partials,
            generic_counters,
            storage[:asm_words] if asm_words else None,
        )


def _counter_state_ok(workspace):
    """Synchronizing diagnostic for tests; never call during graph capture."""
    counters = workspace.counters
    if workspace.variant in _TAGGED_VARIANTS:
        counters = counters.view(-1, 32)
        generation = (counters[:, 0].to(torch.int64) & 0xFFFFFFFF) >> 8
        idle = (
            not bool((counters[:, 0] & 255).count_nonzero().item())
            and not bool(counters[:, 2].count_nonzero().item())
            and torch.equal(counters[:, 3].to(torch.int64), generation)
            and not bool(counters[:, 4:].count_nonzero().item())
        )
    else:
        idle = not bool(counters.count_nonzero().item())
    return idle and (
        workspace.generic_counters is None
        or not bool(workspace.generic_counters.count_nonzero().item())
    )


def mega_mhc(
    residual: Tensor,
    fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: Tensor | None,
    sublayer_out: Tensor | None = None,
    post_layer_mix: Tensor | None = None,
    comb_res_mix: Tensor | None = None,
    norm_weight: Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    residual_out: Tensor | None = None,
    workspace: MegaMHCWorkspace | None = None,
    w_preshuffle_bf16: bool = False,
    out_dtype: str = "bf16",
    res_preshuffle: bool = False,
    scale_row_major: bool = False,
):
    """Delayed post/pre/RMSNorm seam, returning (R, post, comb, norm, next_pre).

    Same BF16 semantics as mhc_fused_post_pre_delayed_rmsnorm. pre_mix=None
    specializes to stream 0; sublayer_out=None skips post-mix. RMS/gates and
    MFMA accumulation use FP32; activation/weight operands use BF16 hi/lo.

    Pack fn once after loading with mega_mhc_shuffle_fn and pass
    w_preshuffle_bf16=True. The wrapper reuses weight-independent scratch per
    device/stream and launches one HIP kernel after warmup. Warm up on the
    capture stream with sufficient scratch capacity before graph capture.
    Calls and graphs sharing that scratch must execute serially. The read-only
    pack can be shared across streams after the loading stream has finished.
    Pass an explicit workspace to own private scratch instead.

    w_preshuffle_bf16=False takes the raw FP32 fn (24, 4*H) instead. On gfx942
    with H=5120, post-mix and BF16 output it runs the ASM seam kernels
    (aiter.mhc_fused_post_pre_delayed) and aiter.rms_norm, writing into
    residual_out; workspace is unused there. The norm then rounds the layer
    input to BF16 before RMSNorm, so it can differ by one BF16 ulp. Elsewhere
    fn is packed with mega_mhc_shuffle_fn on every call before the HIP kernel;
    pack once and pass w_preshuffle_bf16=True to avoid that cost.
    H=5120/7168 on gfx950 and gfx1250 uses stream dispatch for Sinkhorn=20;
    other positive repeat counts use the generic stream kernel with the same
    pack.

    On gfx1250 B0+ with 256 CUs and no CU mask, H=5120, Sinkhorn=20 and the
    plain residual layout run the asm kernels of hsa/gfx1250/mega_mhc by
    default, for BF16 and both MXFP8 scale layouts, when the (post, pre,
    output) specialization is shipped and T is in their range (see
    hsa/gfx1250/mega_mhc/README.md). Other calls and other GPUs keep the HIP
    kernels, as does AITER_MEGA_MHC_ASM=0. Set the variable before preparing
    the workspace, which sizes the partials for the asm kernels. They use the
    same pack; the collapse reads the updated residual rounded to BF16 and the
    RMS sum of squares the unrounded FP32 values, so results are not bitwise
    equal to the HIP kernels.

    out_dtype="mxfp8" (gfx950 and gfx1250) returns (norm, q, e8m0) in place of
    norm: the BF16 norm (T, H), float8_e4m3fn q (T, H) and uint8 E8M0 exponent
    bytes, one per group of 32 columns. The call is the same on both
    architectures. The exponent bytes use the layout of each architecture's
    MXFP8 GEMM:

    * gfx950: (T, H/32), row-major.
    * gfx1250: (pad32(T), H/32) in the gfx1250 MXFP8 GEMM A-scale layout, that
      is the bytes of aiter.ops.shuffle.shuffle_mxfp8fp4_scale. Padding rows
      hold 0x7F. H must be divisible by 128.

    scale_row_major=True makes gfx1250 write the gfx950 layout, (T, H/32)
    row-major with no padding rows, for consumers that read row-major A-scales,
    such as the group32 GEMM with 32x32 weight scales. gfx950 already writes it.

    Quantization uses the rounded BF16 norm and group32 power-of-two scales,
    ceil_pow2(max(amax, 1e-10) / 448), matching FlyDSL Mega-MHC. Reinterpret
    the scale bytes with .view(torch.float8_e8m0fnu) for consumers that require
    E8M0. The same workspace supports both output modes, including graph replay.

    res_preshuffle=True (gfx1250 only): residual and the returned residual are
    in the aiter.ops.mhc.mhc_res_shuffle layout with ks=32, that is
    resS[k // 32][stream][token][k % 32] in the same (T, 4, H) shape.
    sublayer_out and the layer input stay plain.
    """
    if not residual.is_cuda or residual.ndim != 3 or residual.shape[1] != 4:
        raise ValueError("residual must be a GPU (T, 4, H) tensor")
    t, _, h = residual.shape
    device = residual.device
    if out_dtype not in ("bf16", "mxfp8"):
        raise ValueError("out_dtype must be 'bf16' or 'mxfp8'")
    _require_tensor(residual, "residual", (t, 4, h), torch.bfloat16, device)
    if w_preshuffle_bf16:
        _require_tensor(fn, "fn", (h // 32, 4, 3, 4, 16, 4), torch.int32, device)
    else:
        _require_tensor(fn, "fn", (24, 4 * h), torch.float32, device)
    _require_tensor(hc_scale, "hc_scale", (3,), torch.float32, device)
    _require_tensor(hc_base, "hc_base", (24,), torch.float32, device)
    _require_tensor(norm_weight, "norm_weight", (h,), torch.bfloat16, device)
    if h <= 0 or h % 32 or h > 65536:
        raise ValueError("H must be a positive multiple of 32, at most 65536")
    if pre_mix is not None:
        _require_tensor(pre_mix, "pre_mix", (t, 4), torch.float32, device)
    has_post = sublayer_out is not None
    if has_post:
        _require_tensor(sublayer_out, "sublayer_out", (t, h), torch.bfloat16, device)
        if post_layer_mix is None or post_layer_mix.shape not in ((t, 4), (t, 4, 1)):
            raise ValueError("post_layer_mix must be (T, 4) or (T, 4, 1)")
        _require_tensor(
            post_layer_mix,
            "post_layer_mix",
            post_layer_mix.shape,
            torch.float32,
            device,
        )
        _require_tensor(comb_res_mix, "comb_res_mix", (t, 4, 4), torch.float32, device)
        if residual_out is None:
            residual_out = torch.empty_like(residual)
        _require_tensor(
            residual_out, "residual_out", residual.shape, torch.bfloat16, device
        )
        if (
            t
            and residual_out.untyped_storage().data_ptr()
            == residual.untyped_storage().data_ptr()
        ):
            raise ValueError("residual_out must not share storage with residual")
    else:
        if (
            residual_out is not None
            or post_layer_mix is not None
            or comb_res_mix is not None
        ):
            raise ValueError(
                "no_post requires residual_out/post_layer_mix/comb_res_mix=None"
            )
        residual_out = residual
    with torch.cuda.device(device):
        arch = get_gfx_runtime()
        if out_dtype == "mxfp8" and arch not in ("gfx950", "gfx1250"):
            raise RuntimeError("Mega-MHC mxfp8 requires gfx950 or gfx1250")
        if out_dtype == "mxfp8" and arch == "gfx1250" and h % 128:
            raise ValueError("Mega-MHC mxfp8 on gfx1250 requires H divisible by 128")
        if res_preshuffle and arch != "gfx1250":
            raise RuntimeError("Mega-MHC res_preshuffle requires gfx1250")
        # Complete FlyDSL API NS32 replacement for the five captured N512 modes.
        # Public validation, native scratch and the raw29 lower interface remain.
        # R03 has only a captured graph mode; its ordinary eager call stays native.
        flydsl_ns32_api_b = (
            os.environ.get("AITER_FLYDSL_MHC_WAVE32", "1") != "0"
            and arch == "gfx1250" and t == 512 and h == 5120
            and workspace is None and w_preshuffle_bf16 is True
            and res_preshuffle is False and pre_mix is not None
            and type(sinkhorn_repeat) is int and sinkhorn_repeat == 20
            and _ASM_CS == 2
            and rms_eps == norm_eps == 1e-20
            and hc_pre_eps == hc_sinkhorn_eps == 1e-6
            and hc_post_mult_value == 2.0
            and ((has_post and out_dtype == "bf16" and scale_row_major is False)
                 or (out_dtype == "mxfp8" and scale_row_major is True))
            and type(residual).__name__ != "FakeTensor"
            and not torch.compiler.is_compiling() and not torch.jit.is_tracing()
            and (has_post or torch.cuda.is_current_stream_capturing())
            and _asm_tile(arch, t, h, out_dtype, has_post, False,
                          scale_row_major, res_preshuffle, sinkhorn_repeat) == 32
        )
        # Complete historical HIP30, including the three former aggregate rows.
        from .flydsl.mhc_hip_contract import supports_metadata as _hip_contract_scope
        from .flydsl.main_contract_device import device_attributes as _hip_contract_attributes
        _hip_xccs, _hip_cus, _ = _hip_contract_attributes(device.index) if arch == "gfx1250" and not flydsl_ns32_api_b else (0, 0, 0)
        use_flydsl_hip_contract = not flydsl_ns32_api_b and _hip_contract_scope(
            rows=t, hidden=h, arch=arch, cus=_hip_cus, xccs=_hip_xccs,
            has_post=has_post, identity_pre=pre_mix is None,
            mxfp8=out_dtype == "mxfp8", scale_row_major=scale_row_major,
            res_preshuffle=res_preshuffle, sinkhorn_repeat=sinkhorn_repeat,
            w_preshuffle_bf16=w_preshuffle_bf16,
        ) and type(residual).__name__ != "FakeTensor"
        # Captured NS16 calls use one complete main ASM29 entry. Preserve
        # original validation, native scratch, output allocation and raw lower.
        # This scope is also valid during replay after ordinary warmup.
        flydsl_ns16_main = (
            os.environ.get("AITER_FLYDSL_MHC_WAVE32", "1") != "0"
            and arch == "gfx1250" and h == 5120 and 0 < t <= 256
            and sinkhorn_repeat == 20 and pre_mix is not None
            and w_preshuffle_bf16 is True and res_preshuffle is False
            and ((has_post and out_dtype == "bf16")
                 or (out_dtype == "mxfp8" and scale_row_major is True))
            and type(residual).__name__ != "FakeTensor"
            and _asm_tile(arch, t, h, out_dtype, has_post, False,
                          scale_row_major, res_preshuffle, sinkhorn_repeat) == 16
        )

        # Select the two accepted eager MXFP8/nopost split3 signatures.
        # Keep the original public checks, output allocation and raw31 call.
        flydsl_split3_nopost = False
        if (
            not has_post and out_dtype == "mxfp8" and scale_row_major is True
            and (
                os.environ.get("AITER_FLYDSL_MHC_WAVE32", "1") == "1"
                and arch == "gfx1250" and workspace is None
                and w_preshuffle_bf16 is True and not res_preshuffle
                and t in (1152, 1280) and h == 5120 and sinkhorn_repeat == 20
                and pre_mix is not None
                and rms_eps == norm_eps == 1e-20
                and hc_pre_eps == hc_sinkhorn_eps == 1e-6
                and hc_post_mult_value == 2.0
                and type(residual).__name__ != "FakeTensor"
                and not torch.compiler.is_compiling() and not torch.jit.is_tracing()
                and not torch.cuda.is_current_stream_capturing()
                and all(os.environ.get(name) is None
                        for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"))
                and _flydsl_split3_device_supported(device.index)
            )
            and type(sinkhorn_repeat) is int
            and all(type(tensor).__name__ != "FakeTensor" for tensor in (
                residual, fn, hc_scale, hc_base, pre_mix, norm_weight,
            ))
        ):
            from .flydsl.mhc_pre_hip_split3 import supports_mhc_pre_hip_split3

            flydsl_split3_nopost = supports_mhc_pre_hip_split3(
                residual, pre_mix, sinkhorn_repeat, has_post, pre_mix is None,
                True, res_preshuffle, scale_row_major,
            )

        # Select the four accepted complete BF16/MXFP8 post modes.
        # Keep original validation, outputs, scratch and raw31 call.
        # The default scope is enabled without tuning environment flags.
        flydsl_split3_post = False
        flydsl_split3_bf16_post = False
        if (
            os.environ.get("AITER_FLYDSL_MHC_WAVE32", "1") == "1"
            and arch == "gfx1250" and workspace is None
            and w_preshuffle_bf16 is True and not res_preshuffle
            and t in (1152, 1280) and h == 5120 and sinkhorn_repeat == 20
            and pre_mix is not None
            and rms_eps == norm_eps == 1e-20
            and hc_pre_eps == hc_sinkhorn_eps == 1e-6
            and hc_post_mult_value == 2.0
            and type(residual).__name__ != "FakeTensor"
            and not torch.compiler.is_compiling() and not torch.jit.is_tracing()
            and not torch.cuda.is_current_stream_capturing()
            and all(os.environ.get(name) is None
                    for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"))
            and _flydsl_split3_device_supported(device.index)
        ):
            if has_post and out_dtype == "mxfp8" and scale_row_major is True:
                # The original public checks above already validate every
                # input's shape, dtype, device, contiguity and residual alias.
                # Retain the exact post specialization's remaining restrictions.
                flydsl_split3_post = (
                    type(sinkhorn_repeat) is int and res_preshuffle is False
                    and tuple(post_layer_mix.shape) == (t, 4)
                    and all(type(tensor).__name__ != "FakeTensor" for tensor in (
                        residual, fn, hc_scale, hc_base, pre_mix, sublayer_out,
                        post_layer_mix, comb_res_mix, norm_weight,
                    ))
                )
            elif has_post and out_dtype == "bf16" and scale_row_major is False:
                from .flydsl.mhc_pre_hip_bf16_post import supports_mhc_pre_hip_bf16_post

                flydsl_split3_bf16_post = (
                    tuple(post_layer_mix.shape) == (t, 4)
                    and supports_mhc_pre_hip_bf16_post(
                        residual, pre_mix, sinkhorn_repeat, has_post,
                        pre_mix is None, False, res_preshuffle, scale_row_major,
                    )
                )

        use_native_three = (
            not use_flydsl_hip_contract
            and arch == "gfx1250"
            and t in (9728, 11008, 13568)
            and h == 5120
            and sinkhorn_repeat == 20
            and out_dtype == "mxfp8"
            and scale_row_major
            and not has_post
            and pre_mix is not None
            and w_preshuffle_bf16
            and not res_preshuffle
            and workspace is None
            and os.environ.get("HSA_CU_MASK") is None
            and os.environ.get("ROC_GLOBAL_CU_MASK") is None
            and _device_cus(device.index) == 256
            and not torch.cuda.is_current_stream_capturing()
        )
        use_full_main = (
            not flydsl_ns32_api_b
            and not use_flydsl_hip_contract
            and arch == "gfx1250"
            and 384 <= t <= 16384 and t % 128 == 0
            and h == 5120 and sinkhorn_repeat == 20
            and pre_mix is not None and w_preshuffle_bf16
            and not res_preshuffle
            and (out_dtype == "bf16" or scale_row_major)
            and (workspace is None or (
                workspace.variant in ("gfx1250_split3", "gfx1250_large")
                and workspace.partials.is_contiguous()
                and workspace.partials.storage_offset() == 0
                and (workspace.asm_partials is None
                     or workspace.asm_partials.storage_offset() == 0)
            ))
            and not use_native_three
            and os.environ.get("HSA_CU_MASK") is None
            and os.environ.get("ROC_GLOBAL_CU_MASK") is None
            and _device_cus(device.index) == 256
        )
        # Select only the 97 accepted eager MXFP8/nopost HIP-large signatures.
        # Preserve the current native_three and full_main eligibility.
        use_flydsl_hip_large97 = False
        if (
            use_full_main
            and (
                (
                    not has_post and out_dtype == "mxfp8" and t >= 3200 and h == 5120
                    and os.environ.get("AITER_FLYDSL_MHC_WAVE32", "1") == "1"
                    and arch == "gfx1250" and workspace is None
                    and w_preshuffle_bf16 is True and not res_preshuffle
                    and scale_row_major is True and pre_mix is not None
                    and norm_weight is not None and sinkhorn_repeat == 20
                    and rms_eps == norm_eps == 1e-20
                    and hc_pre_eps == hc_sinkhorn_eps == 1e-6
                    and hc_post_mult_value == 2.0
                    and type(residual).__name__ != "FakeTensor"
                    and not torch.compiler.is_compiling() and not torch.jit.is_tracing()
                    and all(os.environ.get(name) is None
                            for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"))
                )
                and type(sinkhorn_repeat) is int
                and all(
                    type(tensor).__name__ != "FakeTensor"
                    and "fake_tensor" not in type(tensor).__module__
                    for tensor in (residual, fn, hc_scale, hc_base, pre_mix, norm_weight)
                )
            )
        ):
            from .flydsl.mhc_pre_hip_large import (
                ACTIVE97_ROWS, cached_device_scope,
                supports_mhc_pre_hip_large_metadata,
            )

            if t in ACTIVE97_ROWS:
                capturing = torch.cuda.is_current_stream_capturing()
                large_arch, large_cus = cached_device_scope(device.index)
                use_flydsl_hip_large97 = supports_mhc_pre_hip_large_metadata(
                    rows=t, hc=4, hidden=h, arch=large_arch,
                    compute_units=large_cus, actual_capture_active=capturing,
                    current_device_is_target=(torch.cuda.current_device() == device.index),
                    workspace_is_none=True, w_preshuffle_bf16=True,
                    explicit_pre_mix=True, explicit_norm_weight=True,
                    has_post=has_post, identity_pre=False, mxfp8=True,
                    res_preshuffle=res_preshuffle, scale_row_major=scale_row_major,
                    sinkhorn_repeat=sinkhorn_repeat, rms_eps=rms_eps,
                    hc_pre_eps=hc_pre_eps, hc_sinkhorn_eps=hc_sinkhorn_eps,
                    hc_post_mult=hc_post_mult_value, norm_eps=norm_eps,
                )

        if (
            os.getenv("AITER_FLYDSL_MHC_WAVE32") == "1"
            and not flydsl_ns32_api_b
            and not flydsl_ns16_main
            and not use_native_three
            and not use_full_main
            and not use_flydsl_hip_contract
            and not (flydsl_split3_post or flydsl_split3_bf16_post)
            and arch == "gfx1250"
            and not res_preshuffle
            and w_preshuffle_bf16
            and pre_mix is not None
            and workspace is None
            and t > 0
            and h % 256 == 0
            and h <= 8192
            and 1 <= sinkhorn_repeat <= 32
            and (out_dtype == "bf16" or scale_row_major)
        ):
            from .flydsl.kernels.mhc_wave32 import build_mhc
            from .flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg
            from .flydsl.mhc_post import try_post

            use_pre_decode = (
                h == 5120
                and sinkhorn_repeat == 20
                and t in (1, 2, 4, 8, 16, 32, 48, 64, 128, 256)
            )
            fuse_post = (
                has_post and (0 < t <= 64 or use_pre_decode) and h % 1024 == 0
                and not any(torch._C._overlaps(residual_out, operand) for operand in (
                    sublayer_out, post_layer_mix, comb_res_mix
                ))
            )
            if has_post and not fuse_post and not try_post(
                residual_out, sublayer_out, residual, post_layer_mix.view(t, 4, 1), comb_res_mix
            ):
                raise ValueError("Unsupported mHC post layout")
            if use_pre_decode:
                from .flydsl.mhc_pre_decode import run_pre_decode

                return run_pre_decode(
                    residual,
                    fn,
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                    pre_mix,
                    norm_weight,
                    norm_eps,
                    residual_out,
                    sublayer_out,
                    post_layer_mix,
                    comb_res_mix,
                    fuse_post,
                    out_dtype == "mxfp8",
                )
            sums = hc_base.new_empty((t, 25))
            splits = 128 if fuse_post else (32 if t > 16 else 0)
            prefill = has_post and out_dtype == "bf16" and h % 1024 == 0 and t >= 512
            if prefill:
                splits = 64 if t <= 1024 else (32 if t < 4096 else 16)
            parts = hc_base.new_empty((t, splits, 33)) if splits else sums
            gates = hc_base.new_empty((t, 4))
            matrix = hc_base.new_empty((t, 16))
            next_pre = hc_base.new_empty((t, 4))
            norm = residual.new_empty((t, h))
            quantize = out_dtype == "mxfp8"
            quant = norm.new_empty((t, h), dtype=torch.float8_e4m3fn) if quantize else norm
            scales = norm.new_empty((t, h // 32), dtype=torch.uint8) if quantize else norm
            _run_compiled(
                build_mhc(
                    device.index, h, sinkhorn_repeat, quantize, fuse_post, splits, prefill
                ), residual_out,
                fn.view(torch.bfloat16), sums, hc_scale, hc_base, gates, matrix,
                next_pre, pre_mix, norm_weight, norm, quant, scales, float(rms_eps),
                float(hc_pre_eps), float(hc_sinkhorn_eps), float(hc_post_mult_value),
                float(norm_eps), parts, t, residual, sublayer_out if fuse_post else norm,
                post_layer_mix.view(t, 4) if fuse_post else gates,
                comb_res_mix if fuse_post else matrix.view(t, 4, 4), current_stream_arg(device),
            )
            layer_input = (norm, quant, scales) if quantize else norm
            return residual_out, gates.unsqueeze(-1), matrix.view(t, 4, 4), layer_input, next_pre
        if not w_preshuffle_bf16:
            from .mhc import mhc_fused_post_pre_delayed_asm_supported

            if (
                has_post
                and out_dtype == "bf16"
                and mhc_fused_post_pre_delayed_asm_supported(h, 4, arch)
            ):
                return _mega_mhc_asm(
                    residual,
                    fn,
                    hc_scale,
                    hc_base,
                    rms_eps,
                    hc_pre_eps,
                    hc_sinkhorn_eps,
                    hc_post_mult_value,
                    sinkhorn_repeat,
                    pre_mix,
                    sublayer_out,
                    post_layer_mix,
                    comb_res_mix,
                    norm_weight,
                    norm_eps,
                    residual_out,
                )
            fn = mega_mhc_shuffle_fn(fn)
        if workspace is None:
            scratch = _prepare_scratch(device, t, h)
        else:
            if workspace.partials.device != device or (
                workspace.tokens,
                workspace.hidden,
            ) != (t, h):
                raise ValueError("workspace must match residual device and (T, H)")
            if workspace.stream != torch.cuda.current_stream(device).cuda_stream:
                raise ValueError("prepare a separate workspace on the current stream")
            scratch = workspace
        post_out = torch.empty((t, 4, 1), device=device, dtype=torch.float32)
        comb_out = torch.empty((t, 4, 4), device=device, dtype=torch.float32)
        norm = torch.empty((t, h), device=device, dtype=torch.bfloat16)
        next_pre = torch.empty((t, 4), device=device, dtype=torch.float32)
        dummy = hc_base
        quant_out, quant_scale = dummy, dummy
        layer_input = norm
        if out_dtype == "mxfp8":
            quant_out = torch.empty((t, h), device=device, dtype=torch.float8_e4m3fn)
            # gfx1250 pads rows to 32 for the m32k4 GEMM A-scale layout.
            m32k4 = arch == "gfx1250" and not scale_row_major
            scale_rows = (t + 31) // 32 * 32 if m32k4 else t
            quant_scale = torch.empty(
                (scale_rows, h // 32), device=device, dtype=torch.uint8
            )
            layer_input = (norm, quant_out, quant_scale)
        tile = (
            _asm_tile(
                arch,
                t,
                h,
                out_dtype,
                has_post,
                pre_mix is None,
                scale_row_major,
                res_preshuffle,
                sinkhorn_repeat,
            )
            if scratch.asm_partials is not None
            and not (flydsl_split3_post or flydsl_split3_bf16_post)
            and not use_flydsl_hip_large97
            and not flydsl_split3_nopost
            and not use_flydsl_hip_contract
            else None
        )
        if tile is not None:
            mxfp8 = out_dtype == "mxfp8"
            if (
                tile == 64 and mxfp8 and not has_post and pre_mix is not None
                and scale_row_major is True and _ASM_CS == 2
                and type(residual).__name__ != "FakeTensor"
            ):
                from .flydsl.mhc_pre_ps_nopost_api import (
                    supports_mhc_pre_ps_nopost_api, main_asm_packed_launch,
                )
                if supports_mhc_pre_ps_nopost_api(
                    rows=t, tile_tokens=tile, partial_words=scratch.asm_partials.numel(),
                ):
                    launch_asm = main_asm_packed_launch
                else:
                    launch_asm = _mega_mhc_gfx1250_asm_launch
            elif tile == 32 and flydsl_ns32_api_b:
                from .flydsl.mhc_ns32_api_b import main_api29_launch as launch_asm
            elif tile == 32:
                # Removed copied-ASM NS32 modules are never a fallback.
                launch_asm = _mega_mhc_gfx1250_asm_launch
            elif tile == 16 and flydsl_ns16_main:
                from .flydsl.mhc_ns16_main_abi import main_asm_launch as launch_asm
            elif (
                use_full_main and has_post and mxfp8
                and scale_row_major is True and _ASM_CS == 2
                and type(residual).__name__ != "FakeTensor"
                and _flydsl_split3_device_supported(device.index)
                and tile == 64 and t in _FLYDSL_MXFP8_POST_PS_TOKENS
            ):
                from .flydsl.mhc_ps_mxfp8_full import main_asm_physical29_launch as launch_asm
            elif (
                use_full_main and has_post and not mxfp8
                and scale_row_major is False and _ASM_CS == 2
                and type(residual).__name__ != "FakeTensor"
                and tile == 64 and t in _FLYDSL_BF16_POST_PS_TOKENS
            ):
                from .flydsl.mhc_pre_ps_bf16_post import main_asm_packed_launch

                launch_asm = main_asm_packed_launch
            elif use_full_main:
                from .flydsl.mhc_full_main import main_asm_packed_launch

                launch_asm = main_asm_packed_launch
                if (
                    out_dtype == "mxfp8" and not has_post and workspace is None
                    and os.environ.get("AITER_FLYDSL_MHC_WAVE32", "1") == "1"
                    and rms_eps == norm_eps == 1e-20
                    and hc_pre_eps == hc_sinkhorn_eps == 1e-6
                    and hc_post_mult_value == 2.0
                    and type(residual).__name__ != "FakeTensor"
                    and not torch.compiler.is_compiling() and not torch.jit.is_tracing()
                    and _flydsl_split3_device_supported(device.index)
                ):
                    from .flydsl.mhc_pre_asm import (
                        supports_mhc_pre_asm,
                        main_asm_packed_launch as launch_nopost_asm,
                    )
                    if supports_mhc_pre_asm(
                        rows=t, tile_tokens=tile, partial_words=scratch.asm_partials.numel(),
                    ):
                        launch_asm = launch_nopost_asm
            else:
                launch_asm = _mega_mhc_gfx1250_asm_launch
            launch_asm(
                residual_out,
                post_out,
                comb_out,
                norm,
                quant_out if mxfp8 else None,
                quant_scale if mxfp8 else None,
                next_pre,
                residual,
                fn,
                hc_scale,
                hc_base,
                pre_mix,
                sublayer_out,
                post_layer_mix,
                comb_res_mix,
                norm_weight,
                scratch.asm_partials,
                rms_eps,
                hc_pre_eps,
                hc_sinkhorn_eps,
                hc_post_mult_value,
                norm_eps,
                sinkhorn_repeat,
                tile,
                mxfp8,
                mxfp8 and scale_row_major,
                has_post,
                pre_mix is None,
                _ASM_CS,
            )
            return residual_out, post_out, comb_out, layer_input, next_pre
        partials, counters = scratch.partials, scratch.counters
        variant = scratch.variant
        split_k = scratch.split_k
        if sinkhorn_repeat != 20:
            variant = "generic"
            partials, counters = (
                scratch.generic_partials,
                scratch.generic_counters,
            )
            # The generic kernel needs a split that divides H / 32; split 3
            # scratch holds more than two splits.
            if h % (32 * split_k):
                split_k = 2
                partials = partials[:split_k]
        elif res_preshuffle and variant == "gfx1250_split3":
            # The shuffled residual has no ragged split; split 2 fits the same
            # tagged scratch and one workgroup per CU.
            variant, split_k = "gfx1250_split2", 2
            partials = partials[: split_k * t * 32]
        if (
            variant in _SMALL_M_VARIANTS
            and has_post
            and pre_mix is not None
            and h == 5120
            and arch == "gfx950"
        ):
            variant = "small_m"
        if use_flydsl_hip_large97:
            if variant != "gfx1250_large" or split_k != 1:
                raise RuntimeError("Mega-MHC complete FlyDSL leaf requires the native HIP-large dispatch")
            from .flydsl.mhc_pre_hip_large import main_hip_packed_launch_prevalidated as launch
        elif flydsl_split3_nopost:
            if variant != "gfx1250_split3" or split_k != 3:
                raise RuntimeError("Mega-MHC complete FlyDSL leaf requires the native split3 dispatch")
            from .flydsl.mhc_pre_hip_split3 import main_hip_packed_launch as launch
        elif flydsl_split3_post or flydsl_split3_bf16_post:
            if variant != "gfx1250_split3" or split_k != 3:
                raise RuntimeError("Mega-MHC complete FlyDSL leaf requires the native split3 dispatch")
            if flydsl_split3_post:
                from .flydsl.mhc_hip_split3 import _main_hip_packed_launch_prevalidated as launch
            else:
                from .flydsl.mhc_pre_hip_bf16_post import main_hip_packed_launch as launch
        elif use_native_three:
            from .flydsl.mhc_native_three import launch_main_hip

            launch = launch_main_hip
        elif use_full_main:
            from .flydsl.mhc_full_main import main_hip_packed_launch

            launch = main_hip_packed_launch
        else:
            launch = _native_launcher(h if h in _STREAM_HIDDEN_SIZES else 0)
        if use_flydsl_hip_contract:
            from .flydsl.mhc_hip_contract import main_hip_contract_launch
            launch = main_hip_contract_launch
        launch(
            residual_out,
            post_out,
            comb_out,
            norm,
            quant_out,
            quant_scale,
            next_pre,
            residual,
            fn,
            hc_scale,
            hc_base,
            pre_mix if pre_mix is not None else dummy,
            sublayer_out if has_post else residual,
            post_layer_mix if has_post else dummy,
            comb_res_mix if has_post else dummy,
            norm_weight,
            partials,
            counters,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            norm_eps,
            sinkhorn_repeat,
            split_k,
            has_post,
            pre_mix is None,
            _STREAM_VARIANTS.index(variant),
            out_dtype == "mxfp8",
            res_preshuffle,
            scale_row_major,
        )
    return residual_out, post_out, comb_out, layer_input, next_pre


def _mega_mhc_asm(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    pre_mix,
    sublayer_out,
    post_layer_mix,
    comb_res_mix,
    norm_weight,
    norm_eps,
    residual_out,
):
    """gfx942 H=5120 path of mega_mhc: ASM seam kernels, then aiter.rms_norm."""
    from .mhc import _mhc_seam_asm_launch
    from .rmsnorm import rms_norm

    t, _, h = residual.shape
    device = residual.device
    post_out = torch.empty((t, 4, 1), device=device, dtype=torch.float32)
    comb_out = torch.empty((t, 4, 4), device=device, dtype=torch.float32)
    next_pre = torch.empty((t, 4), device=device, dtype=torch.float32)
    if not t:
        norm = torch.empty((0, h), device=device, dtype=torch.bfloat16)
        return residual_out, post_out, comb_out, norm, next_pre
    layer_input = torch.empty((t, h), device=device, dtype=torch.bfloat16)
    _mhc_seam_asm_launch(
        residual_out,
        layer_input,
        post_out,
        comb_out,
        next_pre,
        residual,
        sublayer_out,
        post_layer_mix.view(t, 4),
        comb_res_mix,
        pre_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
    )
    norm = rms_norm(layer_input, norm_weight, norm_eps)
    return residual_out, post_out, comb_out, norm, next_pre


# ---------------------------------------------------------------------------
# Carrying the residual in the res_preshuffle layout between Mega-MHC calls.
#
# mega_mhc(res_preshuffle=True) reads and returns the residual as
# resS[k // MEGA_MHC_RES_KS][stream][token][k % MEGA_MHC_RES_KS], same
# (T, hc, H) shape. A model that keeps its residual in that layout from the
# embedding to the end of the stack needs to enter it (repeat), leave it
# (unshuffle), and, where a sublayer's post cannot fold into the next
# mega_mhc call, apply the post in place of mhc_post (mega_mhc_post_shuffled).
# Unlike aiter.ops.mhc's mhc_res_* helpers these never pick the block width
# or the layout from the row count: the caller decides, and every helper
# here takes and returns the layout mega_mhc reads, for any rows.
# ---------------------------------------------------------------------------

#: Block width of the residual layout mega_mhc(res_preshuffle=True) reads.
MEGA_MHC_RES_KS = 32


@cache
def _res_layout_ops():
    try:
        from .mhc import (
            mhc_res_repeat_flydsl,
            mhc_res_shuffle_flydsl,
            mhc_res_unshuffle_flydsl,
        )
    except ImportError:
        return None
    return mhc_res_repeat_flydsl, mhc_res_shuffle_flydsl, mhc_res_unshuffle_flydsl


@cache
def mega_mhc_res_preshuffle_supported() -> bool:
    """Whether mega_mhc(res_preshuffle=True) and the helpers below run here."""
    return get_gfx_runtime() == "gfx1250" and _res_layout_ops() is not None


def _res_rows(residual: Tensor) -> Tensor:
    hc, hidden = residual.shape[-2:]
    return residual.reshape(-1, hc, hidden).contiguous()


def mega_mhc_res_shuffle(residual: Tensor) -> Tensor:
    """Plain (..., hc, H) residual -> the res_preshuffle layout, same shape."""
    return _res_layout_ops()[1](_res_rows(residual), MEGA_MHC_RES_KS).view_as(residual)


def mega_mhc_res_unshuffle(residual: Tensor) -> Tensor:
    """res_preshuffle-layout (..., hc, H) residual -> the plain layout."""
    return _res_layout_ops()[2](_res_rows(residual), MEGA_MHC_RES_KS).view_as(residual)


def mega_mhc_res_repeat(hidden_states: Tensor, hc_mult: int) -> Tensor:
    """(..., H) hidden states -> the (..., hc_mult, H) residual of hc_mult
    copies, written straight in the res_preshuffle layout."""
    dim = hidden_states.shape[-1]
    rows = hidden_states.reshape(-1, dim).contiguous()
    return _res_layout_ops()[0](rows, hc_mult, MEGA_MHC_RES_KS).view(
        *hidden_states.shape[:-1], hc_mult, dim
    )


# `num_tokens` only scales strides that are multiples of KS, so specializing on
# its value buys nothing: one compile per launch config, whatever the rows.
@triton.jit(do_not_specialize=["num_tokens"])
def _mega_mhc_post_shuffled_kernel(
    x_ptr,
    res_ptr,
    post_ptr,
    comb_ptr,
    out_ptr,
    num_tokens,
    DIM: tl.constexpr,
    TB: tl.constexpr,
    CH: tl.constexpr,
    KS: tl.constexpr,
):
    # hc = 4. One program: TB tokens x CH columns, all four streams, so each
    # stream's rows are TB * KS contiguous elements per KS block.
    tok = (tl.program_id(0) * TB + tl.arange(0, TB)).to(tl.int64)
    col = tl.program_id(1) * CH + tl.arange(0, CH)
    tlive = tok < num_tokens
    live = tlive[:, None] & (col < DIM)[None, :]
    x = tl.load(x_ptr + tok[:, None] * DIM + col[None, :], live, 0).to(tl.float32)
    base = (
        (col // KS)[None, :] * (4 * num_tokens * KS)
        + tok[:, None] * KS
        + (col % KS)[None, :]
    )
    stream = num_tokens * KS
    r0 = tl.load(res_ptr + base, live, 0).to(tl.float32)
    r1 = tl.load(res_ptr + base + stream, live, 0).to(tl.float32)
    r2 = tl.load(res_ptr + base + 2 * stream, live, 0).to(tl.float32)
    r3 = tl.load(res_ptr + base + 3 * stream, live, 0).to(tl.float32)
    for b in tl.static_range(4):
        # comb_res_mix[token, input_stream, output_stream]
        c0 = tl.load(comb_ptr + tok * 16 + 0 * 4 + b, tlive, 0)[:, None]
        c1 = tl.load(comb_ptr + tok * 16 + 1 * 4 + b, tlive, 0)[:, None]
        c2 = tl.load(comb_ptr + tok * 16 + 2 * 4 + b, tlive, 0)[:, None]
        c3 = tl.load(comb_ptr + tok * 16 + 3 * 4 + b, tlive, 0)[:, None]
        p = tl.load(post_ptr + tok * 4 + b, tlive, 0)[:, None]
        mixed = c0 * r0 + c1 * r1 + c2 * r2 + c3 * r3
        out = mixed + p * x
        tl.store(out_ptr + base + b * stream, out, live)


# (rows upper bound, (TB, CH, num_warps)), from a gfx1250 H=5120 sweep: small
# tiles while the grid still fills the device, then taller token tiles, whose
# TB * KS contiguous elements per KS block keep the loads and stores long.
_POST_SHUFFLED_LAUNCH = (
    (256, (8, 128, 4)),
    (512, (8, 64, 4)),
    (None, (32, 64, 2)),
)


def _post_shuffled_launch(rows: int):
    for bound, config in _POST_SHUFFLED_LAUNCH:
        if bound is None or rows <= bound:
            return config


def _launch_post_shuffled(x, residual, post_mix, combination, out, rows, config):
    tb, ch, warps = config
    hidden = residual.shape[-1]
    _mega_mhc_post_shuffled_kernel[(triton.cdiv(rows, tb), triton.cdiv(hidden, ch))](
        x,
        residual,
        post_mix,
        combination,
        out,
        rows,
        DIM=hidden,
        TB=tb,
        CH=ch,
        KS=MEGA_MHC_RES_KS,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def mega_mhc_post_shuffled(
    sublayer_out: Tensor,
    residual: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
) -> Tensor:
    """mhc_post on a res_preshuffle-layout residual, returning that layout.

    new[t, b] = sum_a comb_res_mix[t, a, b] * residual[t, a]
                + post_layer_mix[t, b] * sublayer_out[t], FP32 then BF16,
    with residual and the result as (..., 4, H) in the res_preshuffle layout
    and sublayer_out (..., H) plain. For a post that cannot fold into the
    next mega_mhc call (e.g. a module that reads the residual in between).
    """
    hc, hidden = residual.shape[-2:]
    if hc != 4 or hidden % MEGA_MHC_RES_KS:
        raise ValueError(
            f"mega_mhc_post_shuffled needs hc=4 and H % {MEGA_MHC_RES_KS} == 0"
        )
    rows = residual.numel() // (hc * hidden)
    out = torch.empty_like(residual)
    if rows:
        _launch_post_shuffled(
            sublayer_out.reshape(rows, hidden).contiguous(),
            residual.contiguous(),
            post_layer_mix.reshape(rows, hc).float().contiguous(),
            comb_res_mix.reshape(rows, hc, hc).float().contiguous(),
            out,
            rows,
            _post_shuffled_launch(rows),
        )
    return out


def precompile_mega_mhc_post_shuffled(hidden: int, device) -> None:
    """Compile every launch config of mega_mhc_post_shuffled on one dummy row,
    so no step pays a Triton compile (`num_tokens` is not specialized: one
    compile per config, whatever the rows). Call before graph capture."""
    x = torch.zeros(1, hidden, dtype=torch.bfloat16, device=device)
    residual = torch.zeros(1, 4, hidden, dtype=torch.bfloat16, device=device)
    post_mix = torch.zeros(1, 4, dtype=torch.float32, device=device)
    combination = torch.zeros(1, 4, 4, dtype=torch.float32, device=device)
    out = torch.empty_like(residual)
    for _, config in _POST_SHUFFLED_LAUNCH:
        _launch_post_shuffled(x, residual, post_mix, combination, out, 1, config)
