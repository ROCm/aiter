# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""HIP delayed Mega-mHC with BF16 or fused MXFP8 output in a single launch."""

import operator
import os
import threading
from dataclasses import dataclass, replace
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
    "MEGA_MHC_OUT_DTYPES",
    "MEGA_MHC_RES_KS",
    "MegaMHCWorkspace",
    "mega_mhc",
    "mega_mhc_gfx942_rows_supported",
    "mega_mhc_pack_rows_fn",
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

#: The out_dtype values mega_mhc takes ("fp8_per_token": gfx942 ASM seam only).
MEGA_MHC_OUT_DTYPES = ("bf16", "mxfp8", "fp8_per_token")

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
    # Unselected since row segments (_segment_rows); the ID stays so later IDs
    # are unchanged.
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
    # gfx950, H=5120, T=577..640 (37..40 token tiles): six ragged splits of whole
    # 128-column units (896 columns for splits 0..3, 768 for 4..5). At most five
    # tiles per XCD use 30 of its 32 CUs instead of mid768's 25.
    "mid640",
    # gfx950, H=5120/7168, T=513..576 (33..36 token tiles): seven splits of each
    # tile (ragged 768/640 columns at H=5120, 1024 at H=7168), spread over all
    # XCDs (231..252 CUs); the partials go through agent-scope (sc1) accesses.
    "mid576",
    # gfx950, H=5120/7168, T=1025..1360 (65..85 token tiles): three ragged
    # splits a tile over all XCDs instead of mid2048's two.
    "mid1360",
)

# Splits of a token tile on different XCDs: workgroup b is split b % K of
# tile b // K, so the grid only needs tiles * K <= CUs.
_CROSS_XCD_VARIANTS = frozenset(("mid576", "mid1360"))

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
        "mid640",
        "mid576",
        "mid1360",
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
    # 33..48 tiles, where five splits keep the grid within 240 CUs. Up to 40
    # tiles (five per XCD), mid640's six ragged splits use 30 CUs per XCD;
    # up to 36 tiles, mid576 spreads seven splits a tile over all XCDs (both
    # hidden sizes), as mid1360 spreads three over 65..85 tiles.
    if 128 < tokens <= 256 and hidden == 5120:
        return "post192", 16
    if 512 < tokens <= 576:
        return "mid576", 7
    if 1024 < tokens <= 1360:
        return "mid1360", 3
    if 512 < tokens <= 640 and hidden == 5120:
        return "mid640", 6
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
    # One to eight tiles past whole rounds of 256 CUs (the old "tail" variant)
    # always take a row segment in mega_mhc (_segment_rows), and every path
    # without segments uses generic, so no tail selection remains.
    return "large", 1


def _segment_rows(tokens, hidden, has_post):
    """gfx950 row segments for one call, or None to run T whole.

    Past 2048 tokens the stream kernels leave CUs idle: mid2048 holds at most
    128 tiles x 2 splits, and `large` runs one tile a CU, so a partial last
    round of 256 tiles runs sparse. Rows are independent, so whole rounds
    (4096 rows of `large`, or 2048 of mid2048 under 4096) run as one launch and
    the rest as a second, on the variant its own row count selects. Measured
    on MI355X against the single launch: a rest of up to 2048 rows wins
    (H=5120 T=4352: -41% post, -26% no-post; T=6144: -17% / -5%; T=14336:
    -4% / -11%); a longer rest ties or loses, as does a rest over 1024 under
    4096 (T=3072: -7% / -15%; T=3584: +5% / +1%). H=7168 post loses at
    T=3072 and with a 2048-row rest from 8192 on.
    """
    if hidden not in _STREAM_HIDDEN_SIZES or tokens <= 2048:
        return None
    if tokens < 4096:
        if hidden == 7168 and has_post:
            return None
        body, limit = 2048, 1024
    else:
        body = tokens // 4096 * 4096
        limit = 1024 if hidden == 7168 and has_post and tokens >= 8192 else 2048
    rest = tokens - body
    if not 0 < rest <= limit:
        return None
    return body, rest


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


@cache
def _device_cus(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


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
def _precompile_stream_h5120():
    """Load the torch-excluded HIP fallback without launching a dummy kernel."""
    from ..jit import core

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("precompile Mega-MHC before graph capture")
    name = "module_mega_mhc_stream_h5120"
    try:
        core.get_module(name)
    except ModuleNotFoundError:
        # Same locked, arch-aware build as other torch-excluded extensions.
        core.build_ctypes_module(name)
        core.get_module(name)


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


# gfx942 prefill rows path (csrc/kernels/mega_mhc_rows_gfx942.cu): a row kernel,
# one hipBLASLt GEMM of the updated residual against the hi/lo pack of fn, and a
# gate kernel. Measured and checked at H=5120 only. Default dispatch is limited
# to unmasked 80-CU gfx942 (MI308X), where the rows path beats the ASM seam
# from 4096 tokens with a prebuilt rows_pack, from 6144 tokens without
# rows_pack (per-call packing costs ~22 us, ~2% slower than the ASM seam at
# 4096), and beats the generic stream kernel without post-mix from 512 to 4096
# tokens measured (threshold 1024). On 304-CU gfx942 (MI300X/MI325X), the ASM
# seam scales faster with CUs and beats the rows path in post-mix even with
# rows_pack, so non-80-CU and CU-masked gfx942 devices keep the fallback unless
# AITER_MEGA_MHC_GFX942_ROWS=1 opts in; AITER_MEGA_MHC_GFX942_ROWS=0 disables
# it everywhere.
_ROWS_GFX942_HIDDEN = 5120
_ROWS_GFX942_DEFAULT_CUS = 80
_ROWS_GFX942_POST_MIN_TOKENS = 4096
_ROWS_GFX942_POST_NO_PACK_MIN_TOKENS = 6144
_ROWS_GFX942_NO_POST_MIN_TOKENS = 1024
# hipBLASLt on gfx942, K = 4 * H = 20480: the padded (T, 64) product wins below
# this many rows, the transposed (48, T) one (fn rows as M) from here on.
_ROWS_GFX942_TRANSPOSED_MIN_TOKENS = 12288
_ROWS_GFX942_PACK_ROWS = 64


def _current_device_cus() -> int | None:
    if not torch.cuda.is_available():
        return None
    return _device_cus(torch.cuda.current_device())


def mega_mhc_gfx942_rows_supported(
    hidden_size: int,
    hc_mult: int = 4,
    arch: str | None = None,
    cu_count: int | None = None,
) -> bool:
    """Whether the gfx942 prefill rows path of mega_mhc can run.

    True on gfx942 for H=5120 and hc_mult=4 when AITER_MEGA_MHC_GFX942_ROWS=1,
    or when the variable is unset/empty on an unmasked 80-CU gfx942 device
    (MI308X). False when AITER_MEGA_MHC_GFX942_ROWS=0, on other architectures
    or shapes, or by default on other CU counts (such as 304-CU MI300X/MI325X)
    and CU-masked devices. arch and cu_count default to the current device's.
    """
    if arch is None:
        arch = get_gfx_runtime()
    if arch != "gfx942" or hc_mult != 4 or hidden_size != _ROWS_GFX942_HIDDEN:
        return False
    env = os.environ.get("AITER_MEGA_MHC_GFX942_ROWS")
    if env == "0":
        return False
    if env == "1":
        return True
    if any(
        os.environ.get(name) is not None
        for name in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")
    ):
        return False
    if cu_count is None:
        cu_count = _current_device_cus()
    return cu_count == _ROWS_GFX942_DEFAULT_CUS


def _rows_pack_values(fn):
    hi = fn.to(torch.bfloat16)
    lo = (fn - hi.float()).to(torch.bfloat16)
    pad = hi.new_zeros(_ROWS_GFX942_PACK_ROWS - 2 * fn.shape[0], fn.shape[1])
    return torch.cat([hi, lo, pad], 0)


def mega_mhc_pack_rows_fn(fn: Tensor, out: Tensor | None = None) -> Tensor:
    """(64, 4*H) BF16 pack of fn for the gfx942 rows path: hi, lo, zero rows.

    fn is a contiguous GPU FP32 (24, 4*H) matrix with H divisible by 32. Rows
    0..23 hold fn rounded to BF16, rows 24..47 the BF16 rounding of the
    remainder, and rows 48..63 zeros. Pass the pack as mega_mhc(rows_pack=...)
    to pack once after loading weights.

    With out, the pack is written to out in place and out is returned. Call it
    again after fn changes (for example fn.data.copy_(new_fn)): a captured CUDA
    graph reads the pack at its address.
    """
    if not isinstance(fn, Tensor) or not fn.is_cuda or fn.dtype != torch.float32:
        raise ValueError("fn must be a GPU FP32 matrix")
    if (
        fn.ndim != 2
        or fn.shape[0] != 24
        or fn.shape[1] <= 0
        or fn.shape[1] % 128
        or not fn.is_contiguous()
    ):
        raise ValueError("fn must be contiguous (24, 4*H), H divisible by 32")
    shape = (_ROWS_GFX942_PACK_ROWS, fn.shape[1])
    if out is not None:
        _require_tensor(out, "out", shape, torch.bfloat16, fn.device)
    with torch.no_grad():
        pack = _rows_pack_values(fn)
        if out is None:
            return pack
        out.copy_(pack)
        return out


@cache
def _rows_launchers():
    """(row pass, gate pass) of the gfx942 rows path; builds the module once."""

    def _mega_mhc_rows_gfx942_phase1(
        residual_out: Tensor,
        layer_input: Tensor,
        sq: Tensor,
        residual: Tensor,
        sublayer_out: Tensor,
        post_mix: Tensor,
        comb_mix: Tensor,
        pre_mix: Tensor,
        norm_weight: Tensor,
        norm_eps: float,
        has_post: bool,
        identity_pre: bool,
    ) -> None: ...

    def _mega_mhc_rows_gfx942_gates(
        next_pre: Tensor,
        post_out: Tensor,
        comb_out: Tensor,
        dots: Tensor,
        sq: Tensor,
        hc_scale: Tensor,
        hc_base: Tensor,
        hidden: int,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult: float,
        sinkhorn_repeat: int,
        transposed: bool,
    ) -> None: ...

    return tuple(
        compile_ops(
            "module_mega_mhc_rows_gfx942",
            fc_name=f"mega_mhc_rows_gfx942_{name}",
            develop=True,
        )(fn)
        for name, fn in (
            ("phase1", _mega_mhc_rows_gfx942_phase1),
            ("gates", _mega_mhc_rows_gfx942_gates),
        )
    )


@cache
def _rows_mm_available():
    """Whether this torch build has the mm overload with an out_dtype argument.

    A metadata check, so it is safe during graph capture. Builds without it
    keep the ASM seam and the stream kernels.
    """
    return hasattr(torch.ops.aten.mm, "dtype")


def _rows_mm(a, b):
    return torch.mm(a, b, out_dtype=torch.float32)


def _rows_aligned(*tensors):
    return all(t.data_ptr() % 16 == 0 for t in tensors)


def _mega_mhc_rows_gfx942(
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
    rows_pack,
):
    """gfx942 prefill path of mega_mhc: row kernel, hipBLASLt GEMM, gate kernel."""
    t, _, h = residual.shape
    device = residual.device
    has_post = sublayer_out is not None
    identity_pre = pre_mix is None
    row_pass, gate_pass = _rows_launchers()
    if rows_pack is None:
        rows_pack = mega_mhc_pack_rows_fn(fn)
    layer_input = torch.empty((t, h), device=device, dtype=torch.bfloat16)
    sq = torch.empty((t, 2), device=device, dtype=torch.float32)
    post_out = torch.empty((t, 4, 1), device=device, dtype=torch.float32)
    comb_out = torch.empty((t, 4, 4), device=device, dtype=torch.float32)
    next_pre = torch.empty((t, 4), device=device, dtype=torch.float32)
    # Inputs a mode does not read are placeholders.
    row_pass(
        residual_out,
        layer_input,
        sq,
        residual,
        sublayer_out if has_post else residual,
        post_layer_mix if has_post else hc_base,
        comb_res_mix if has_post else hc_base,
        hc_base if identity_pre else pre_mix,
        norm_weight,
        norm_eps,
        has_post,
        identity_pre,
    )
    copies = residual_out.view(t, 4 * h)
    transposed = t >= _ROWS_GFX942_TRANSPOSED_MIN_TOKENS
    if transposed:
        dots = _rows_mm(rows_pack[: 2 * 24], copies.t())
    else:
        dots = _rows_mm(copies, rows_pack.t())
    gate_pass(
        next_pre,
        post_out,
        comb_out,
        dots,
        sq,
        hc_scale,
        hc_base,
        h,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        transposed,
    )
    return residual_out, post_out, comb_out, layer_input, next_pre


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
    # gfx950 row segments (see _segment_rows): (has_post, ((rows, workspace),
    # ...)) pairs, each segment a view of the same storage; None runs T whole.
    segments: tuple | None = None


def _require_tensor(x, name, shape, dtype, device):
    if not isinstance(x, Tensor) or x.shape != shape:
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if x.dtype != dtype or x.device != device or not x.is_contiguous():
        raise ValueError(f"{name} must be contiguous {dtype} on {device}")


# Bound cached (dev_idx, stream, T, H, asm_flag) workspace plans across
# dynamic prefill batch buckets on multi-stream and multi-GPU workers.
_WS_CACHE_MAX = 512


def _resolve_device_index(device) -> int:
    if isinstance(device, str):
        device = torch.device(device)
    if isinstance(device, int) and not isinstance(device, bool):
        if device < 0:
            raise ValueError(f"unsupported device index: {device}")
        index = device
    elif device is None:
        index = None
    elif isinstance(device, torch.device) and device.type == "cuda":
        index = device.index
    else:
        raise ValueError(f"mega_mhc requires a CUDA device, got {device!r}")
    return torch.cuda.current_device() if index is None else index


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
        self.ws_cache = {}
        self._generations = {}

    def get_cached(self, cache_key):
        with self.lock:
            return self.ws_cache.get(cache_key)

    def put_cached(self, cache_key, ws, expected_gen):
        buf_key = cache_key[:2]
        with self.lock:
            if self._generations.get(buf_key, 0) != expected_gen:
                return
            if cache_key not in self.ws_cache and len(self.ws_cache) >= _WS_CACHE_MAX:
                self.ws_cache.clear()
            self.ws_cache[cache_key] = ws

    def get(self, device, n_partials, n_counters):
        dev_idx = _resolve_device_index(device)
        cuda_device = torch.device("cuda", dev_idx)
        key = (dev_idx, torch.cuda.current_stream(device).cuda_stream)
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
                part = torch.empty(capacity, device=cuda_device, dtype=torch.float32)
            if grow_cnt:
                capacity = max(n_counters, 32 if cnt is None else 2 * cnt.shape[1])
                if cnt is not None:
                    self.retired.append(cnt)
                # Generic and generation-tagged protocols need separate counters.
                cnt = torch.zeros((2, capacity), device=cuda_device, dtype=torch.int32)
            if grow_part or grow_cnt:
                gen = self._generations.get(key, 0) + 1
                self._generations[key] = gen
                if self.ws_cache:
                    for ck in [k for k in self.ws_cache if k[:2] == key]:
                        del self.ws_cache[ck]
            else:
                gen = self._generations.get(key, 0)
            self.buffers[key] = (part, cnt)
            return part[:n_partials], cnt[0, :n_counters], cnt[1, :n_counters], gen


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
    masked = (
        os.environ.get("HSA_CU_MASK") is not None
        or os.environ.get("ROC_GLOBAL_CU_MASK") is not None
    )
    can_cache = reuse_scratch and split_k is None and not masked
    dev_idx = _resolve_device_index(device)
    cache_key = None
    if can_cache:
        s_ptr = torch.cuda.current_stream(device).cuda_stream
        asm_flag = os.environ.get("AITER_MEGA_MHC_ASM", "1") != "0"
        cache_key = (dev_idx, s_ptr, tokens, hidden, asm_flag)
        cached_ws = _SCRATCH.get_cached(cache_key)
        if cached_ws is not None:
            return cached_ws
    cuda_device = torch.device("cuda", dev_idx)
    with torch.cuda.device(device):
        arch = get_gfx_runtime()
        if arch not in ("gfx950", "gfx942", "gfx1250"):
            raise RuntimeError(
                f"mega_mhc requires gfx950, gfx942 or gfx1250, got {arch}"
            )
        cu = _device_cus(dev_idx)
        asm_words = (
            _asm_partial_words(tokens)
            if split_k is None
            and _asm_enabled(arch, hidden)
            and _asm_scratch_tokens(tokens)
            else 0
        )
        variant, split_k = _select_variant(arch, cu, masked, tokens, hidden, split_k)
        # gfx950 stream kernels: row segments per post mode (_segment_rows),
        # each on its own variant over the same storage.
        plans = {}
        if (
            arch == "gfx950"
            and hidden in _STREAM_HIDDEN_SIZES
            and variant != "generic"
            and (variant, split_k) == _select_stream_variant(tokens, hidden)
        ):
            for has_post in (False, True):
                rows = _segment_rows(tokens, hidden, has_post)
                if rows is not None:
                    plans[has_post] = rows
        shapes = [(tokens, variant, split_k)] + [
            (n, *_select_variant(arch, cu, masked, n, hidden, None))
            for n in sorted({n for rows in plans.values() for n in rows})
        ]
        hip_words = max(k * ((n + 15) // 16) * 16 * 32 for n, _, k in shapes)
        n_counters = max((n + 15) // 16 * 32 for n, _, _ in shapes)
        tagged = any(v in _TAGGED_VARIANTS for _, v, _ in shapes)
        # The HIP and asm kernels share one partial buffer: a call runs one of
        # them, and segments run one after another.
        if reuse_scratch:
            storage, generic_counters, distributed_counters, scratch_gen = _SCRATCH.get(
                device, max(hip_words, asm_words), n_counters
            )
        else:
            storage = torch.empty(
                max(hip_words, asm_words), device=cuda_device, dtype=torch.float32
            )
            # Initialize both protocols in one operation for a private workspace.
            counter_storage = torch.zeros(
                (2 if tagged else 1, n_counters),
                device=cuda_device,
                dtype=torch.int32,
            )
            distributed_counters = counter_storage[0]
            generic_counters = counter_storage[1] if tagged else counter_storage[0]
        stream = torch.cuda.current_stream(device).cuda_stream
        views = {
            (n, v, k): _workspace_view(
                storage, distributed_counters, generic_counters, n, hidden, k, v, stream
            )
            for n, v, k in shapes
        }
        by_rows = {n: views[(n, v, k)] for n, v, k in shapes[1:]}
        ws = replace(
            views[shapes[0]],
            asm_partials=storage[:asm_words] if asm_words else None,
            segments=tuple(
                (has_post, tuple((n, by_rows[n]) for n in rows))
                for has_post, rows in plans.items()
            )
            or None,
        )
        if cache_key is not None:
            _SCRATCH.put_cached(cache_key, ws, scratch_gen)
        return ws


def _select_variant(arch, cu, masked, tokens, hidden, split_k):
    """(variant, split_k) for T rows, after the residency and divisibility checks."""
    blocks = (tokens + 15) // 16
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
    if distributed and (masked or (arch != "gfx1250" and cu < 256)):
        variant, selected_split, distributed = "generic", 1, False
    split_k = selected_split
    # gfx1250_split3 and mid640 deal whole 128-column units (ragged for H = 5120).
    if (
        not isinstance(split_k, int)
        or not 1 <= split_k <= 32
        or (
            hidden % 128
            if variant in ("gfx1250_split3", "mid640", "mid576", "mid1360")
            else hidden % (32 * split_k)
        )
    ):
        raise ValueError("split_k must be 1..32 and H divisible by 32*split_k")
    # The distributed kernels have a bounded wait and handoff path;
    # still keep the tuned grid at no more than one WG per CU.
    if distributed and (
        blocks * split_k > cu
        if arch == "gfx1250" or variant in _CROSS_XCD_VARIANTS
        else ((blocks + 7) // 8) * split_k > 32
    ):
        raise ValueError("distributed split grid exceeds one workgroup per CU")
    return variant, split_k


def _workspace_view(
    storage,
    distributed_counters,
    generic_counters,
    tokens,
    hidden,
    split_k,
    variant,
    stream,
):
    """A workspace over (a prefix of) shared storage and counters for T rows."""
    blocks = (tokens + 15) // 16
    tagged = variant in _TAGGED_VARIANTS
    generic_partials = storage[: split_k * blocks * 16 * 32].view(
        split_k, blocks, 16, 32
    )
    generic = generic_counters[: blocks * 32]
    return MegaMHCWorkspace(
        (
            generic_partials.view(-1)[: split_k * tokens * 32]
            if tagged
            else generic_partials
        ),
        distributed_counters[: blocks * 32] if tagged else generic,
        tokens,
        hidden,
        split_k,
        stream,
        variant,
        generic_partials,
        generic,
    )


def _whole(x):
    return x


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
    return (
        idle
        and (
            workspace.generic_counters is None
            or not bool(workspace.generic_counters.count_nonzero().item())
        )
        and all(
            _counter_state_ok(part)
            for _, parts in workspace.segments or ()
            for _, part in parts
        )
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
    rows_pack: Tensor | None = None,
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
    residual_out, whenever the rows path described below does not run;
    workspace is unused there. The norm then rounds the layer input to BF16
    before RMSNorm, so it can differ by one BF16 ulp. Elsewhere
    fn is packed with mega_mhc_shuffle_fn on every call before the HIP kernel;
    pack once and pass w_preshuffle_bf16=True to avoid that cost.

    On unmasked 80-CU gfx942 (MI308X) by default, or on any gfx942 with
    AITER_MEGA_MHC_GFX942_ROWS=1, with H=5120, BF16 output and
    w_preshuffle_bf16=False, every post/pre mode runs the rows path instead
    from T >= 4096 with rows_pack, T >= 6144 with post-mix and no rows_pack,
    and T >= 1024 without post-mix (see mega_mhc_gfx942_rows_supported): a row
    kernel, one hipBLASLt GEMM against the hi/lo pack of fn, and a gate kernel.
    It needs raw FP32 fn and Sinkhorn repeat >= 1, and ignores workspace. It
    takes the pack from rows_pack, a (64, 4*H) BF16 tensor built once with
    mega_mhc_pack_rows_fn; without rows_pack it packs fn on every call, which
    is why post-mix needs more tokens before it beats the ASM seam.
    w_preshuffle_bf16=True opts out of the rows path. It also needs a torch
    build whose mm takes out_dtype. Other gfx942 CU counts (such as 304-CU
    MI300X/MI325X, where the ASM seam scales better with CUs), CU-masked
    devices, fewer tokens, and AITER_MEGA_MHC_GFX942_ROWS=0 keep the ASM seam
    (post-mix) or the generic stream kernel (no post-mix). Results are not
    bitwise equal to the ASM seam.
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

    out_dtype="fp8_per_token" (gfx942 ASM seam only: raw FP32 fn, post-mix,
    H=5120) returns (q, scale) in place of norm: the RMSNorm quantized per row
    by aiter's rmsnorm_quant, q the FP8 (T, H) values (aiter dtypes.fp8) and
    scale the FP32 (T, 1) per-row scale max(amax, 1e-10) / FP8 max, the pair a per-token
    FP8 GEMM reads. No BF16 norm is written. It quantizes the FP32 norm, where
    norm + dynamic_per_token_scaled_quant would quantize its BF16 rounding.

    res_preshuffle=True (gfx1250 only): residual and the returned residual are
    in the aiter.ops.mhc.mhc_res_shuffle layout with ks=32, that is
    resS[k // 32][stream][token][k % 32] in the same (T, 4, H) shape.
    sublayer_out and the layer input stay plain.
    """
    if not residual.is_cuda or residual.ndim != 3 or residual.shape[1] != 4:
        raise ValueError("residual must be a GPU (T, 4, H) tensor")
    t, _, h = residual.shape
    device = residual.device
    if out_dtype not in MEGA_MHC_OUT_DTYPES:
        raise ValueError("out_dtype must be 'bf16', 'mxfp8' or 'fp8_per_token'")
    _require_tensor(residual, "residual", (t, 4, h), torch.bfloat16, device)
    if w_preshuffle_bf16:
        _require_tensor(fn, "fn", (h // 32, 4, 3, 4, 16, 4), torch.int32, device)
    else:
        _require_tensor(fn, "fn", (24, 4 * h), torch.float32, device)
    if rows_pack is not None:
        _require_tensor(
            rows_pack,
            "rows_pack",
            (_ROWS_GFX942_PACK_ROWS, 4 * h),
            torch.bfloat16,
            device,
        )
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
        if not w_preshuffle_bf16:
            if not has_post:
                rows_min_tokens = _ROWS_GFX942_NO_POST_MIN_TOKENS
            elif rows_pack is not None:
                rows_min_tokens = _ROWS_GFX942_POST_MIN_TOKENS
            else:
                rows_min_tokens = _ROWS_GFX942_POST_NO_PACK_MIN_TOKENS
            # The rows path runs on gfx942 only, where the checks above leave
            # out_dtype == "bf16" and res_preshuffle False.
            if (
                t >= rows_min_tokens
                and sinkhorn_repeat >= 1
                and mega_mhc_gfx942_rows_supported(h, 4, arch)
                and _rows_mm_available()
                and _rows_aligned(
                    residual,
                    norm_weight,
                    *((sublayer_out, residual_out) if has_post else ()),
                )
            ):
                return _mega_mhc_rows_gfx942(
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
                    rows_pack,
                )
            from .mhc import mhc_fused_post_pre_delayed_asm_supported

            if (
                has_post
                and out_dtype in ("bf16", "fp8_per_token")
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
                    per_token=out_dtype == "fp8_per_token",
                )
        if out_dtype == "fp8_per_token":
            raise RuntimeError(
                "Mega-MHC fp8_per_token requires the gfx942 ASM seam: raw FP32 fn, "
                "post-mix and an ASM-supported H"
            )
        if not w_preshuffle_bf16:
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
            else None
        )
        if tile is not None:
            mxfp8 = out_dtype == "mxfp8"
            _mega_mhc_gfx1250_asm_launch(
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
        # Row segments (_segment_rows) launch one after another on this stream,
        # each on its own variant and view of the shared scratch.
        segments = ((t, scratch),)
        if sinkhorn_repeat == 20 and not res_preshuffle and scratch.segments:
            segments = dict(scratch.segments).get(has_post, segments)
        launch = _native_launcher(h if h in _STREAM_HIDDEN_SIZES else 0)
        mxfp8 = out_dtype == "mxfp8"
        whole = len(segments) == 1
        lo = 0
        for rows, part in segments:
            # Whole tensors for one segment; row slices (views) otherwise.
            cut = _whole if whole else operator.itemgetter(slice(lo, lo + rows))
            lo += rows
            partials, counters = part.partials, part.counters
            variant = part.variant
            split_k = part.split_k
            if sinkhorn_repeat != 20:
                variant = "generic"
                partials, counters = (
                    part.generic_partials,
                    part.generic_counters,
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
                partials = partials[: split_k * rows * 32]
            if (
                variant in _SMALL_M_VARIANTS
                and has_post
                and pre_mix is not None
                and h == 5120
                and arch == "gfx950"
            ):
                variant = "small_m"
            launch(
                cut(residual_out),
                cut(post_out),
                cut(comb_out),
                cut(norm),
                cut(quant_out) if mxfp8 else quant_out,
                cut(quant_scale) if mxfp8 else quant_scale,
                cut(next_pre),
                cut(residual),
                fn,
                hc_scale,
                hc_base,
                cut(pre_mix) if pre_mix is not None else dummy,
                cut(sublayer_out) if has_post else cut(residual),
                cut(post_layer_mix) if has_post else dummy,
                cut(comb_res_mix) if has_post else dummy,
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
                mxfp8,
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
    per_token=False,
):
    """gfx942 H=5120 path of mega_mhc: ASM seam kernels, then aiter.rms_norm
    (or rmsnorm_quant's per-row FP8 with ``per_token``)."""
    from ..utility import dtypes
    from .mhc import _mhc_seam_asm_launch
    from .rmsnorm import rms_norm, rmsnorm_quant

    t, _, h = residual.shape
    device = residual.device
    post_out = torch.empty((t, 4, 1), device=device, dtype=torch.float32)
    comb_out = torch.empty((t, 4, 4), device=device, dtype=torch.float32)
    next_pre = torch.empty((t, 4), device=device, dtype=torch.float32)
    if per_token:
        quant = torch.empty((t, h), device=device, dtype=dtypes.fp8)
        scale = torch.empty((t, 1), device=device, dtype=torch.float32)
    if not t:
        norm = (
            (quant, scale)
            if per_token
            else torch.empty((0, h), device=device, dtype=torch.bfloat16)
        )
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
    if per_token:
        rmsnorm_quant(quant, layer_input, scale, norm_weight, norm_eps)
        return residual_out, post_out, comb_out, (quant, scale), next_pre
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
