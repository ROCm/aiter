# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""OPUS kernel registrations shared by selection and code generation."""

import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from itertools import chain, product


def base_gfx_arch(gfx: str) -> str:
    """Kernel-family base arch for ``gfx`` (gfx1250-strict -> gfx1250; identity otherwise).

    A local copy of ``aiter.jit.utils.build_targets.base_gfx_arch``: these Opus
    codegen scripts run standalone from a staging tree (e.g. ``aiter_meta/``)
    where the aiter package is not importable, so the helper is duplicated here.
    Keep the two in sync. Used only to select shared gfx1250 kernel definitions;
    build targets, caches, and prebuilt ``.co`` paths stay keyed by the exact
    target.
    """
    return "gfx1250" if gfx == "gfx1250-strict" else gfx


_A16W16_CO_TAGS = frozenset(
    {"a16w16_4wave_co", "a16w16_4wave_wl_co", "a16w16_4wave_wlr_co"}
)
# gfx950 MXFP8 x MXFP8 with 1x32 e8m0 scales: two families of one pre-compiled
# 2x2 pipeline (.co).
#   a8w8_mxfp8: plain operands; a kid carries one image per layout,
#     <name>_<nt|nn|tt|tn>.co, its launcher picks one from the tensor strides
#     (image index = A_T * 2 + B_T: A stored [K, M] / B stored [K, N]).
#   a8w8_mxfp8_bpreshuffle: NT with B = shuffle_weight(w, layout=(16, 16)); one
#     image <name>.co.
A8W8_MXFP8_TAGS = frozenset({"a8w8_mxfp8_co"})
A8W8_MXFP8_BPRESHUFFLE_TAGS = frozenset({"a8w8_mxfp8_bpreshuffle_co"})
A8W8_MXFP8_LAYOUTS = ("nt", "nn", "tt", "tn")
# a8w8_mxfp8_co variant -> traits MODE (0 persistent, 1 one tile per block,
# 2 split-K); "nob" is one tile per block without M/N boundary handling.
A8W8_MXFP8_CO_MODE = {"": 0, "np": 1, "sk": 2, "nob": 1}
# gfx950 MXFP4 x MXFP4 NT (a4w4 family): the 2x2 pipeline is pre-compiled
# (.co, gen_co/gfx950/a4w4_bpreshuffle/), the 1x4 small-tile pipeline is built by the JIT.
_A4W4_BPRESHUFFLE_CO_TAGS = frozenset({"a4w4_mxfp4_nt_bpreshuffle_co"})
A4W4_BPRESHUFFLE_TAGS = frozenset(
    {*_A4W4_BPRESHUFFLE_CO_TAGS, "a4w4_mxfp4_nt_bpreshuffle_small"}
)
# gfx950 MXFP4 x MXFP4 NT with row-major inputs (a4w4 family): the 2x2
# pipeline is pre-compiled (.co, gen_co/gfx950/a4w4/), the small-tile pipeline is
# built by the JIT.
_A4W4_CO_TAGS = frozenset({"a4w4_mxfp4_nt_co"})
A4W4_TAGS = frozenset({*_A4W4_CO_TAGS, "a4w4_mxfp4_nt_small"})
# gfx950 a16w16 4-wave family: device code pre-built offline,
# host launchers JIT-built. a16w16_4wave is the direct launcher, a16w16_4wave_ws
# the fp32 split-K workspace + reduce launcher.
_A16W16_4WAVE_GFX950_TAGS = frozenset({"a16w16_4wave", "a16w16_4wave_ws"})

# Legacy cache policy = traits default for split-barrier & persistent a16w16 (see
# opus_gemm_traits_a16w16_gfx950.cuh).
_LEGACY_CACHECTL = (0, 17)

_GFX942_KERNEL_NAME_TAGS = {
    "a16w16_kbuf1_sk": "splitk_legacy",
    "a16w16_kbuf2v_sk": "splitk_p1",
    "a16w16_kbuf2v_bk128_sk": "splitk_p1_bk128",
    "a16w16_em3en4_lds1_pgr2_sk": "splitk_em3en4_lds1_pgr2",
    "a16w16_wave_k_coop": "wkc",
    "a16w16_wave_k_coop_accum": "wkc_accum",
    "a16w16_kbuf2v": "p1",
    "a16w16_kbuf2v_bk128": "p1_bk128",
    "a16w16_quad_mfma32_kbuf1": "quad_mfma32",
    "a16w16_quad_mfma32_kbuf1_sk": "splitk_quad_mfma32_bf16ws",
}


_SF_SHUF_SUB_HEADER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "include",
    "gfx950",
    "opus_gemm_traits_a8w8_scale_gfx950.cuh",
)
_SF_SHUF_SUB_CACHE: list[int] = []


def _opus_sf_shuf_sub() -> int:
    """``OPUS_SF_SHUF_SUB_VALUE``, parsed from the traits header.

    One source of truth for the A-scale layout's ``sub``. The host picks which
    ``shuffle_scale_a(x, K, sub)`` to feed a kid and the kernel decides how to
    read it; if those two numbers disagree the kid does not fail, it returns
    wrong numbers -- so this is parsed rather than restated. Raises if the
    #define is absent, because a default here would resurrect exactly the
    silent divergence it exists to prevent.
    """
    if not _SF_SHUF_SUB_CACHE:
        import re

        with open(_SF_SHUF_SUB_HEADER) as f:
            m = re.search(
                r"^#define\s+OPUS_SF_SHUF_SUB_VALUE\s+(\d+)\s*$",
                f.read(),
                re.MULTILINE,
            )
        if not m:
            raise RuntimeError(
                f"OPUS_SF_SHUF_SUB_VALUE not found in {_SF_SHUF_SUB_HEADER}; "
                "the A-scale layout is undefined and any shuffled kid handed a "
                "guessed sub would return wrong numbers silently"
            )
        _SF_SHUF_SUB_CACHE.append(int(m.group(1)))
    return _SF_SHUF_SUB_CACHE[0]


@dataclass
class OpusGemmInstance:
    BLOCK_SIZE: int
    B_M: int
    B_N: int
    B_K: int
    T_M: int
    T_N: int
    W_M: int
    W_N: int
    W_K: int
    VEC_A: int
    VEC_B: int
    VEC_C: int
    GROUP_M: int
    GROUP_N: int
    GROUP_K: int
    kernel_tag: str
    output_dtypes: list[str] = field(default_factory=lambda: ["fp32_t"])
    # Flatmm-only. Defaults to 2 (match existing behavior for non-flatmm kernels).
    # Only emitted in the generated instance name when kernel_tag == "a16w16_flatmm".
    WG_PER_CU: int = 2
    # Compile-time OOB (out-of-bounds) tail handling.
    has_oob: bool = True
    # Cache policy for A/B loads (CDNA4 ISA Table 49). -1 = use traits default.
    # 0=LRU, 1=SC0(LLC Evict), 17=SC0+SC1(L2 Bypass).
    cachectl_a: int = -1
    cachectl_b: int = -1
    # 4g_safe variant flag. True = use the *_4g_safe_gfx950.cuh pipeline
    # header (per-WG-tight buffer-resource sizing -- safe for tensors
    # whose full extent exceeds 4 GiB). False = use the legacy header
    # (full row/col-band BR sizing which wraps at 4 GiB). Same Traits
    # struct and kargs struct either way; only the pipeline body and
    # kernel symbol differ. The kid families that set this to True live
    # under SPLITK_4G_SAFE_KIDS / NON_SPLITK_4G_SAFE_KIDS.
    is_4g_safe: bool = False

    # Optional arch prefix (e.g.
    arch_prefix: str = ""
    # Optional generated name tag override for same-pipeline variants.
    name_tag: str = ""
    # Physical workspace storage dtype for this exact kid. External-workspace
    # kids must declare it explicitly; non-workspace kids leave it unset.
    # The launch-dispatch host specialization remains fp32 independently.
    splitk_workspace_dtype: str | None = None

    # gfx1250 cluster/TDM split-K consumer tiling: "tileN" (split N) or
    # "tileM" (split M). Only consumed by the a16w16_cluster_tdm_splitk_ws tag.
    ctdm_layout: str = "tileN"

    # gfx1250 cluster_tdm_splitk_ws prefetch depth P (== LDS slots == in-flight
    # TDM count; producer keeps exactly this many TDMs in flight). 2 or 3.
    num_slots: int = 3
    # gfx1250 cluster_tdm_splitk_ws target WG/CU co-residency (1 or 2). 1 is
    # enforced via LDS padding in the traits; chosen by _ctdm_pick_configs() so
    # two WGs never oversubscribe a SIMD-pair's 256-request direct-copy budget.
    wg_per_cu: int = 2

    # gfx1250 clusterlaunch (multicast) cluster geometry: WGs per cluster in M/N
    # (__cluster_dims__(cluster_wg_m, cluster_wg_n, 1)). Only consumed by the
    # a16w16_clusterlaunch_tdm_splitk_ws tag; ignored by every other pipeline.
    cluster_wg_m: int = 4
    cluster_wg_n: int = 4

    # gfx950 a8w8 MXFP8 BMM compile-time axes.  BMM instances live in the
    # canonical local kid registry, but their generated symbols share the
    # ``opus_bmm`` root and a uniform exact-kid launcher signature.
    direct_only: bool = False
    prefetch_scale: bool = False
    fused_reduce: bool = False
    preload_sf: bool = False
    # a8w8_mxscale BMM wave8 families only: the A scale panel arrives M-packed
    # from the host (shuffle_scale_mxsk_mpack) and is read straight from global,
    # so there is no panel to stage. Maps to the wave8 kernel's trailing
    # `bool SFA_MPACK_GLOBAL`; see needs_mpacked_sfa for the caller's side of it.
    mpack_sfa: bool = False
    # a8w8_mxscale BMM wave8 families and flatmm-splitK: both scale panels arrive
    # in the reference kernel's layout (shuffle_scale_a / _b) and are read from
    # global one dword per (M subtile pair, K tile pair). Maps to the trailing
    # `bool SHUFFLE_SCALE` of either kernel; see needs_shuffle_scale for the
    # caller's side. Mutually exclusive with preload_sf, which it replaces.
    shuffle_scale: bool = False
    # a8w8_mxscale BMM wave8 families and flatmm-splitK: stage the shuffled scale
    # words through the LDS panel instead of reading them from global on every K
    # tile. Requires shuffle_scale. Maps to the kernel's trailing
    # `bool SF_SHUF_IN_LDS`; see the _sfshuf_lds name suffix.
    # The panel does not fit every tile and the kernel static_asserts rather than
    # degrading, so an ill-fitting kid is a build error rather than a mislabelled
    # reg build.
    sf_shuf_in_lds: bool = False
    # a8w8_mxscale BMM wave8 families only: band height in M tiles for the L2
    # rasterization of the workgroup -> tile map, 0 for the plain linear map. Maps
    # to the wave8 kernel's trailing `int XCD_WGM`.
    xcd_wgm: int = 0
    # a8w8_mxscale BMM wave1 only: register ring depth in K tiles, 0 for the
    # traits' VGPR-budget default. Maps to the wave1 traits' trailing `int RING_`.
    wave1_ring: int = 0
    # Compact BMM: issue future B before current LDS reads, then issue A.
    early_b: bool = False
    # a8w8_mxscale BMM specialized-pipeline axis (minterleave / mouter /
    # mouter_tunable / wave4m2_selfload families). Maps to the kernel's trailing
    # `bool SKIP_SCALE_WAIT` template param: skip the s_waitcnt on the per-K-tile
    # scale load (the scale is issued a tile ahead), trading a correctness margin
    # for pipeline overlap. Drives both the launcher body and the device
    # instantiation set for the kid.
    # Optional override for the D_OUT=void split-K specialization.  None keeps
    # the direct-output specialization's preload_sf setting; False lets an
    # exact kid retain its tuned splitK=1 preload while using the equivalent
    # lower-register-pressure path for FP32 workspace partials.
    workspace_preload_sf: bool | None = None
    skip_scale_wait: bool = False
    pack_scale_on_demand: bool = False
    preload_sf_lds: bool = False
    # The A scale panel alone (pipeline family). For GROUP_N=1, whose B panel
    # is B_N rows and does not fit beside the A panel.
    preload_sfa_lds: bool = False
    # Pipeline family: slide the B scale panel with the A window instead of
    # holding the whole K, which lifts the preload K ceiling.
    sf_long_k: bool = False
    name_root: str = "opus_gemm"

    # gfx1250 fused single-kernel split-K. SplitK and the N-direction cluster
    # peer count are compile-time kernel properties. The partial storage dtype
    # deliberately uses the shared splitk_workspace_dtype field above so every
    # external-workspace kid has one exact-kid dtype source of truth.
    fuse_split_k: int = 0
    # Historical field name retained for #4246/tuned-config compatibility; in
    # the current N-direction pipeline this is the number of N-tile peers.
    fuse_m_cluster: int = 1

    # Pre-compiled (.co) family metadata. These fields participate in the
    # stable symbol/image name and are otherwise consumed only by gfx1250
    # CO code generation.
    co_num_vgpr: int = 0
    co_min_waves_per_eu: int = 1
    co_device_flags: tuple = ()
    co_variant: str = ""
    co_dtypes: tuple = ("bf16_t", "bf16_t", "bf16_t", "fp32_t")
    co_wave_layout: tuple = (4, 1)

    # Optional logical-M limit imposed by this exact kernel's launch geometry.
    max_m: int | None = None

    max_tensor_bytes: int | None = None
    pad_m: bool = False
    max_k: int | None = None
    bpreshuffle_co: dict | None = None
    bpreshuffle_entry: dict | None = None

    @property
    def name(self) -> str:
        if self.bpreshuffle_entry is not None:
            return _bpreshuffle_name(
                "opus_gemm_gfx950_" + self.bpreshuffle_entry["config_name"]
            )
        if self.bpreshuffle_co is not None:
            return self.bpreshuffle_co["name"]
        parts = [
            self.name_root,
            "x".join(map(str, [self.BLOCK_SIZE, self.B_M, self.B_N, self.B_K])),
            "x".join(map(str, [self.T_M, self.T_N])),
            "x".join(map(str, [self.W_M, self.W_N, self.W_K])),
            "x".join(map(str, [self.GROUP_M, self.GROUP_N, self.GROUP_K])),
        ]
        if self.arch_prefix:
            parts.insert(1, self.arch_prefix)
        # tag inserts shift right by one slot when arch_prefix is set
        tag_at = 1 + (1 if self.arch_prefix else 0)
        if self.kernel_tag == "a8w8_mxscale_bmm_flatmm_splitk":
            # opus_bmm_a8w8_mxscale_flatmm_splitk_<geom>_wgpcu{N}[_selfload]
            #     [_scaleprefetch][_sfpreload][_sfshuf]
            parts.insert(tag_at, "a8w8_mxscale_flatmm_splitk")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.direct_only:
                parts.append("selfload")
            if self.prefetch_scale:
                parts.append("scaleprefetch")
            if self.preload_sf:
                parts.append("sfpreload")
            # Same trap as the bdirect branch below, and this one was live: the
            # flatmm split-K kernel has implemented SHUFFLE_SCALE all along and the
            # codegen spells it on every kid of that kernel, but no suffix here
            # meant a shuffle_scale kid would have deduplicated onto its plain
            # sibling and been emitted as the plain one -- measuring as "the layout
            # makes no difference" with nothing raised.
            if self.shuffle_scale:
                parts.append("sfshuf")
        elif self.kernel_tag in (
            "a8w8_mxscale_bmm_bpreshuffle_bdirect",
            "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen",
        ):
            # opus_bmm_a8w8_mxscale_bpreshuffle_bdirect[_tilen]_<geom>_wgpcu{N}
            #     [_scaleprefetch][_sfpreload]
            # The two flag suffixes matter: instances are deduplicated by name, so
            # a tile that differs only by a bool would otherwise silently collapse
            # onto its plain sibling and never be emitted.
            #
            # tilen shows in the T_MxT_N geom field as well (1x2 vs 2x1), so the
            # tag token is belt and braces -- but the geom field is name-only and
            # supplied by the factory, and this is the one that tracks the traits
            # struct actually instantiated.
            parts.insert(
                tag_at,
                (
                    "a8w8_mxscale_bpreshuffle_bdirect_tilen"
                    if self.kernel_tag.endswith("_tilen")
                    else "a8w8_mxscale_bpreshuffle_bdirect"
                ),
            )
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.prefetch_scale:
                parts.append("scaleprefetch")
            if self.preload_sf:
                parts.append("sfpreload")
            if self.shuffle_scale:
                # "sfshuf_lds" rather than a separate token, so the reg/lds pair of
                # one kid differs in exactly this suffix and nothing else. Same
                # rule as the wave8 families below -- and the same reason as the
                # dedup note above: without it the panel kid hashes to the reg
                # kid's filename, is never emitted, and the tuner ranks one kernel
                # against itself while reporting that the panel changed nothing.
                parts.append("sfshuf_lds" if self.sf_shuf_in_lds else "sfshuf")
        elif self.kernel_tag == "a8w8_mxscale_bmm_bpreshuffle_allwave":
            # opus_bmm_a8w8_mxscale_bpreshuffle_allwave_<geom>_wgpcu{N}_sfpreload
            parts.insert(tag_at, "a8w8_mxscale_bpreshuffle_allwave")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.preload_sf:
                parts.append("sfpreload")
        elif self.kernel_tag == "a8w8_mxscale_bmm_bpreshuffle_blds":
            # opus_bmm_a8w8_mxscale_bpreshuffle_blds_<geom>_wgpcu{N}
            #     [_scaleprefetch][_sfpreload]
            parts.insert(tag_at, "a8w8_mxscale_bpreshuffle_blds")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.prefetch_scale:
                parts.append("scaleprefetch")
            if self.preload_sf:
                parts.append("sfpreload")
            if self.shuffle_scale:
                parts.append("sfshuf_lds" if self.sf_shuf_in_lds else "sfshuf")
        elif self.kernel_tag == "a8w8_mxscale_bmm_bpreshuffle_wave8n4":
            # opus_bmm_a8w8_mxscale_bpreshuffle_wave8n4_<geom>_wgpcu{N}_sfpreload
            #     [_xcd{N}][_sfgmpack][_sfshuf]
            parts.insert(tag_at, "a8w8_mxscale_bpreshuffle_wave8n4")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.preload_sf:
                parts.append("sfpreload")
            if self.xcd_wgm:
                parts.append(f"xcd{self.xcd_wgm}")
            if self.mpack_sfa:
                parts.append("sfgmpack")
            if self.shuffle_scale:
                # "sfshuf_lds" rather than a separate token, so the reg/lds pair of
                # one kid differs in exactly this suffix and nothing else.
                parts.append("sfshuf_lds" if self.sf_shuf_in_lds else "sfshuf")
        elif self.kernel_tag in (
            "a8w8_mxscale_bmm_bpreshuffle_wavetm1",
            "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds",
        ):
            # opus_bmm_a8w8_mxscale_bpreshuffle_wavetm1[_blds]_<geom>_wgpcu{N}_sfpreload
            #     [_xcd{N}][_sfgmpack]
            parts.insert(
                tag_at, self.kernel_tag.replace("a8w8_mxscale_bmm_", "a8w8_mxscale_")
            )
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.preload_sf:
                parts.append("sfpreload")
            if self.xcd_wgm:
                parts.append(f"xcd{self.xcd_wgm}")
            if self.mpack_sfa:
                parts.append("sfgmpack")
            if self.shuffle_scale:
                parts.append("sfshuf_lds" if self.sf_shuf_in_lds else "sfshuf")
        elif self.kernel_tag in _BMM_COMPACT_TAGS:
            parts.insert(
                tag_at, self.kernel_tag.replace("a8w8_mxscale_bmm_", "a8w8_mxscale_")
            )
            parts.append(f"buf{self.num_slots}")
            if self.early_b:
                parts.append("earlyb")
        elif self.kernel_tag == "a8w8_mxscale_bmm_bpreshuffle_wave1":
            # opus_bmm_a8w8_mxscale_bpreshuffle_wave1_<geom>_wgpcu{N}
            parts.insert(tag_at, "a8w8_mxscale_bpreshuffle_wave1")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.wave1_ring:
                parts.append(f"ring{self.wave1_ring}")
        elif self.kernel_tag == "a8w8_mxscale_bmm_minterleave":
            parts.insert(tag_at, "a8w8_mxscale_flatmm_minterleave")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.skip_scale_wait:
                parts.append("skip_scale_wait")
        elif self.kernel_tag == "a8w8_mxscale_bmm_fused":
            parts.insert(tag_at, "a8w8_mxscale_flatmm_fused")
            parts.append(f"wgpcu{self.WG_PER_CU}")
        elif self.kernel_tag == "a8w8_mxscale_bmm_pipeline":
            parts.insert(tag_at, "a8w8_mxscale_pipeline")
            if self.preload_sf_lds:
                parts.append("preload_sf")
            elif self.preload_sfa_lds:
                parts.append("preload_sfa")
            if self.sf_long_k:
                parts.append("longk")
        elif self.kernel_tag == "a8w8_mxscale_bmm_pipeline_bpreshuffle":
            # opus_bmm_a8w8_mxscale_pipeline_bpreshuffle_<geom>[_preload_sf].
            # Without this branch the tag fell through to the bare default, so
            # kid31 was named opus_bmm_<geom> alone: it advertised neither the
            # preshuffled B its caller must pass nor the scale preload, on a
            # codegen that deduplicates instances by name.
            parts.insert(tag_at, "a8w8_mxscale_pipeline_bpreshuffle")
            if self.preload_sf_lds:
                parts.append("preload_sf")
        elif self.kernel_tag == "a8w8_mxscale_bmm_mouter":
            parts.insert(tag_at, "a8w8_mxscale_flatmm_mouter")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.skip_scale_wait:
                parts.append("ssw")
        elif self.kernel_tag == "a8w8_mxscale_bmm_mouter_tunable":
            parts.insert(tag_at, "a8w8_mxscale_flatmm_mouter_tunable")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.skip_scale_wait:
                parts.append("ssw")
        elif self.kernel_tag == "a8w8_mxscale_bmm_wave8n2":
            parts.insert(tag_at, "a8w8_mxscale_flatmm_wave8n2")
            parts.append(f"wgpcu{self.WG_PER_CU}")
        elif self.kernel_tag == "a8w8_mxscale_bmm_wave4m2_selfload":
            parts.insert(tag_at, "a8w8_mxscale_flatmm_wave4m2_selfload")
            parts.append(f"wgpcu{self.WG_PER_CU}")
            if self.skip_scale_wait:
                parts.append("ssw")
            if self.pack_scale_on_demand:
                parts.append("psod")
        elif self.kernel_tag == "a16w16_flatmm":
            parts.insert(tag_at, "flatmm")
            parts.append(f"wgpcu{self.WG_PER_CU}")
        elif self.kernel_tag == "a16w16_flatmm_splitk":
            parts.insert(tag_at, "flatmm_splitk")
            parts.append(f"wgpcu{self.WG_PER_CU}")
        elif self.kernel_tag == "a16w16_persistent":
            parts.insert(tag_at, "persistent")
        elif self.kernel_tag == "a16w16_mono_tile":
            parts.insert(tag_at, "mono_tile")
        elif self.kernel_tag == "a16w16_cluster_tdm_splitk_ws":
            # gfx1250 typed-workspace split-K with a separate reduce kernel.
            # Name it opus_gemm_gfx1250_splitk_* (note the "splitk_" segment) so
            # the reduce-TU arch detection in gen_instances.py -- which keys on
            # "opus_gemm_<arch>_splitk_" -- buckets it like the gfx942 splitk kids.
            # The T_M x T_N segment (1x2 for tileN, 2x1 for tileM) keeps the name
            # unique between the two consumer-tiling layouts.
            parts.insert(tag_at, "splitk_cluster_tdm_ws")
            # Prefetch depth P and WG/CU occupancy make each (tile, P, wg) symbol
            # unique (the producer + LDS-pad differ by these).
            parts.append(f"p{self.num_slots}w{self.wg_per_cu}")
        elif self.kernel_tag == "a16w16_clusterlaunch_tdm_splitk_ws":
            # gfx1250 CLUSTER-LAUNCH (multicast) split-K. Same "splitk_" segment so
            # the reduce-TU arch detection (keys on "opus_gemm_<arch>_splitk_")
            # buckets it like the other gfx1250 splitk kids. The cluster geometry
            # cCWMxCWN plus pPwW keep each (tile, cluster, P, wg) symbol unique.
            parts.insert(tag_at, "splitk_clusterlaunch_tdm_ws")
            parts.append(f"c{self.cluster_wg_m}x{self.cluster_wg_n}")
            parts.append(f"p{self.num_slots}w{self.wg_per_cu}")
        elif self.kernel_tag == "a16w16_clusterlaunch_tdm_splitk_fuse":
            # Keep "splitk_" out of this visible segment: fused kids do not
            # need a separate reduce-kernel TU. The historical fuse_m_cluster
            # field is an N-peer count, hence the n{} spelling.
            parts.insert(tag_at, "skfuse")
            parts.append(f"n{self.fuse_m_cluster}s{self.fuse_split_k}")
            parts.append(
                "wsf32" if self.splitk_workspace_dtype == "fp32_t" else "wsbf16"
            )
            parts.append(f"p{self.num_slots}w{self.wg_per_cu}")
        elif self.kernel_tag in (
            _A4W4_CO_TAGS
            | _A4W4_BPRESHUFFLE_CO_TAGS
            | A8W8_MXFP8_TAGS
            | A8W8_MXFP8_BPRESHUFFLE_TAGS
        ):
            # Same name identity as the gfx1250 CO families (launcher symbol ==
            # ELF entry point == .co filename):
            # opus_gemm_gfx950_a4w4_mxfp4_nt[_bpreshuffle]_co_{B_M}x{B_N}x{B_K}[_{variant}].
            # Likewise a8w8_mxfp8[_bpreshuffle]_co (a8w8_mxfp8 images add _<layout>).
            return "_".join(
                [
                    self.name_root,
                    self.arch_prefix,
                    self.kernel_tag,
                    "x".join(map(str, [self.B_M, self.B_N, self.B_K])),
                    *([self.co_variant] if self.co_variant else []),
                ]
            )
        elif self.kernel_tag in _A16W16_CO_TAGS:
            # The host launcher symbol, ELF entry point and .co filename must
            # remain identical. Encode every device configuration axis that
            # can distinguish two pre-built images in this stable name.
            parts.insert(
                tag_at,
                {
                    "a16w16_4wave_wl_co": "4wave_wl_co",
                    "a16w16_4wave_wlr_co": "4wave_wlr_co",
                }.get(self.kernel_tag, "4wave_co"),
            )
            # Wave layout only shows up for the families that can vary it, so the
            # 4wave_co names already on disk are untouched.
            if self.kernel_tag in ("a16w16_4wave_wl_co", "a16w16_4wave_wlr_co"):
                parts.append(f"w{self.co_wave_layout[0]}x{self.co_wave_layout[1]}")
            parts.append(f"c{self.cluster_wg_m}x{self.cluster_wg_n}")
            parts.append(f"p{self.num_slots}")
            parts.append(f"v{self.co_num_vgpr}w{self.co_min_waves_per_eu}")
            if self.co_variant:
                parts.append(self.co_variant)
        elif self.name_tag:
            parts.insert(tag_at, self.name_tag)
        elif self.kernel_tag in _GFX942_KERNEL_NAME_TAGS:
            name_tag = _GFX942_KERNEL_NAME_TAGS[self.kernel_tag]
            parts.insert(tag_at, name_tag)
        if not self.has_oob:
            parts.append("nooob")
        if self.is_4g_safe:
            parts.append("4g_safe")
        # Legacy cache policy = traits default for split-barrier & persistent a16w16: CACHECTL_A=0
        # (LRU), CACHECTL_B=17 (BYPASS_L2).
        if (self.cachectl_a, self.cachectl_b) != _LEGACY_CACHECTL and (
            self.cachectl_a >= 0 or self.cachectl_b >= 0
        ):
            parts.append(f"cA{self.cachectl_a}cB{self.cachectl_b}")
        return "_".join(parts)

    @property
    def m_align(self) -> int:
        """M multiple enforced by the generated launcher (1 means tail-safe)."""
        mult = _BMM_M_ALIGN_TILES.get(self.kernel_tag)
        if mult is not None:
            return self.B_M * mult if mult else 1
        return 1 if self.has_oob else self.B_M

    @property
    def needs_preshuffled_b(self) -> bool:
        """Whether this kid reads B from shuffle_weight(w, layout=(16, 16)).

        Read it from here for the same reason as m_align: a caller that hands a
        row-major B to one of these kids gets no error, just a wrong answer, so
        a hand-maintained second list of "the preshuffled ones" fails silently.
        The m_align guard did exactly that -- it fed every kid the plain weight
        and reported ~1.47 relative error for all 15 of them.
        """
        return "bpreshuffle" in self.kernel_tag

    @property
    def needs_mpacked_sfa(self) -> tuple[int, int] | None:
        """(B_M, SFA_MB) for shuffle_scale_mxsk_mpack, or None for a plain A scale.

        Same silent-wrong-answer hazard as needs_preshuffled_b: the layout is a
        permutation of the same byte count, so a kid handed the plain (M, K/128)
        scale runs and returns wrong numbers. SFA_MB = T_M*W_M is the row block one
        M subtile steps over, which is what the packing folds into the low axis.
        """
        if not self.mpack_sfa:
            return None
        return self.B_M, self.T_M * self.W_M

    @property
    def needs_shuffle_scale(self) -> int | None:
        """shuffle_scale_a's ``sub``, or None for a plain A scale.

        sub is the row distance between the two M subtiles a dword pairs. It is a
        property of the *layout*, not of this kid's wave grid: the quantize kernel
        emits the A scale once per launch, so a deployment holds exactly one sub
        and every kid must read that one. The value is READ FROM THE HEADER
        (``_opus_sf_shuf_sub()``) rather than restated here -- if the host's sub
        and the kernel's disagree the kid does not fail, it returns plausible
        wrong numbers.

        Same silent-wrong-answer hazard as needs_mpacked_sfa: a kid handed the
        plain panels runs and returns wrong numbers. The A panel goes in with
        stride(1) as the per-batch slab and stride(0) zeroed; the kernel derives
        every other term, including the K block pair count, from the problem shape.

        The two pipelines assert their own tile against this sub, so a kid whose
        grid cannot read it fails to compile.
        """
        if not self.shuffle_scale:
            return None
        return _opus_sf_shuf_sub()


# gfx950 a16w16 tags with a masked K tail. The 4-wave kernels bound their loads
# at K. The other pipelines zero the register fragments in the last K tile
# (opus_gemm_k_tail_mask_gfx950.cuh).
A16W16_K_TAIL_MASKED_TAGS = _A16W16_4WAVE_GFX950_TAGS | frozenset(
    {"a16w16", "a16w16_persistent", "a16w16_mono_tile", "a16w16_flatmm_splitk"}
)

# gfx950 a16w16 tags whose hand-scheduled pipelines consume K tiles in pairs
# (main loop of two tiles plus two epilogue tiles), so ceil(K / B_K) must be
# even and at least 2. This is independent of K % B_K.
A16W16_PAIRED_K_TILE_TAGS = frozenset(
    {"a16w16", "a16w16_persistent", "a16w16_mono_tile"}
)


# A gfx950 kid carries an empty ``arch_prefix`` (the legacy registry) or
# ``"gfx950"`` (kernels that spell the architecture, such as the 4-wave kids).
# gfx942 and gfx1250 kids carry their own prefix.
_GFX950_ARCH_PREFIXES = frozenset({"", "gfx950"})


def a16w16_requires_k_aligned(instance: OpusGemmInstance) -> bool:
    """Whether a gfx950 kid is only correct when K is a multiple of its B_K.

    True for every gfx950 kid (either ``arch_prefix`` spelling) whose pipeline
    does not mask the K tail, so a new kernel family is alignment-required until
    its tag is added to ``A16W16_K_TAIL_MASKED_TAGS``. gfx942 and gfx1250 kids are
    not covered by this rule.
    """
    return (
        instance.arch_prefix in _GFX950_ARCH_PREFIXES
        and instance.kernel_tag not in A16W16_K_TAIL_MASKED_TAGS
    )


def a16w16_requires_even_k_tiles(instance: OpusGemmInstance) -> bool:
    """Whether a gfx950 kid needs an even ceil(K / B_K) of at least 2."""
    return (
        instance.arch_prefix in _GFX950_ARCH_PREFIXES
        and instance.kernel_tag in A16W16_PAIRED_K_TILE_TAGS
    )


def a16w16_flatmm_prefetch_k_iter(instance: OpusGemmInstance) -> int:
    """Mirror gfx950 ``Traits::prefetch_k_iter`` for host-side planning.

    The exact launcher and both GEMM/BMM tuning paths must agree on the
    minimum number of K tiles a flatmm instance can consume. Keep this
    scalar-only calculation next to the canonical instance metadata so the
    runtime launch plan and tuner do not drift.
    """
    sizeof_da = 2  # BF16
    load_group_m = 64 if instance.W_M >= 32 else 32
    load_group_n = 64 if instance.W_N >= 32 else 32
    load_group_k = instance.W_K * 2
    num_m = instance.B_M // load_group_m
    num_n = instance.B_N // load_group_n
    num_k = instance.B_K // load_group_k
    smem_linear = 64 * 16 // sizeof_da  # WARP_SIZE=64
    smem_sub = smem_linear // load_group_k
    slots = load_group_m // smem_sub
    padding = 16 // sizeof_da if instance.W_M >= 32 else 2 * 16 // sizeof_da
    per_group_load = slots * (smem_linear + padding) * sizeof_da
    per_iter = (num_m + num_n) * num_k * per_group_load
    lds_total = 163840
    return max(
        1,
        (lds_total // max(instance.WG_PER_CU, 1)) // max(per_iter, 1),
    )


def a8w8_mxscale_flatmm_prefetch_k_iter(instance: OpusGemmInstance) -> int:
    """Mirror gfx950 MXFP8 flatmm ``Traits::prefetch_k_iter``."""
    if instance.kernel_tag == "a8w8_mxscale_bmm_bpreshuffle_wave1":
        return 1  # the wave1 traits' per-split floor: its ring pads past the end
    sizeof_da = 1  # FP8
    is_tile_n = instance.B_M == 16
    load_group_m = 16 if is_tile_n else 32
    load_group_n = 16 if is_tile_n else 32
    load_group_k = instance.W_K
    num_m = instance.B_M // load_group_m
    num_n = instance.B_N // load_group_n
    num_k = instance.B_K // load_group_k
    smem_linear = 64 * 16 // sizeof_da  # WARP_SIZE=64
    smem_sub = smem_linear // load_group_k
    slots = load_group_m // smem_sub
    padding = 2 * 16 // sizeof_da
    per_group_load = slots * (smem_linear + padding) * sizeof_da
    per_iter = (num_m + num_n) * num_k * per_group_load
    lds_total = 163840
    return max(
        1,
        (lds_total // max(instance.WG_PER_CU, 1)) // max(per_iter, 1),
    )


_BMM_COMPACT_TAGS = (
    "a8w8_mxscale_bmm_bpreshuffle_compact",
    "a8w8_mxscale_bmm_compact",
)

_BMM_M_ALIGN_TILES = {
    "a8w8_mxscale_bmm_flatmm_splitk": 0,
    "a8w8_mxscale_bmm_bpreshuffle_bdirect": 0,
    "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen": 0,
    "a8w8_mxscale_bmm_bpreshuffle_blds": 0,
    "a8w8_mxscale_bmm_bpreshuffle_allwave": 0,
    "a8w8_mxscale_bmm_bpreshuffle_wave8n4": 0,
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1": 0,
    "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds": 0,
    "a8w8_mxscale_bmm_bpreshuffle_wave1": 0,
    "a8w8_mxscale_bmm_bpreshuffle_compact": 0,
    "a8w8_mxscale_bmm_compact": 0,
    "a8w8_mxscale_bmm_pipeline": 0,
    "a8w8_mxscale_bmm_pipeline_bpreshuffle": 0,
    "a8w8_mxscale_bmm_fused": 0,
    "a8w8_mxscale_bmm_minterleave": 2,
    "a8w8_mxscale_bmm_wave4m2_selfload": 2,
    "a8w8_mxscale_bmm_wave8n2": 1,
    "a8w8_mxscale_bmm_mouter": 1,
    "a8w8_mxscale_bmm_mouter_tunable": 1,
}

# GROUP_N=GROUP_K=32 counterparts use the base local kid plus this stride.
MX32_KID_STRIDE = 1000


def _a16w16(bs, bm, bn, bk, tn, wm, wn, wk, has_oob=True, cachectl_a=0, cachectl_b=17):
    """Factory for a16w16 split-barrier kid instances.

    cachectl_a / cachectl_b default to (0, 17) = (LRU, BYPASS_L2), which
    matches the traits-default cache policy for the split-barrier pipeline
    (see opus_gemm_a16w16_traits_gfx950 in
    csrc/opus_gemm/include/gfx950/opus_gemm_traits_a16w16_gfx950.cuh).
    This is the "legacy" policy used by KID 0..5 and 46..51 -- the
    `_LEGACY_CACHECTL` special-case in OpusGemmInstance.name keeps these
    kids emitting the bare `..._0x0x0` symbol (no `_cA0cB17` suffix) so
    the Python policy and OPUS tuned CSV stay bit-compatible.
    """
    vec = 16 // 2  # VEC_A = VEC_B = 8 for bf16
    inst = OpusGemmInstance(
        bs,
        bm,
        bn,
        bk,
        2,
        tn,
        wm,
        wn,
        wk,
        vec,
        vec,
        4,
        0,
        0,
        0,
        "a16w16",
        ["fp32_t", "bf16_t"],
        has_oob=has_oob,
    )
    inst.cachectl_a = cachectl_a
    inst.cachectl_b = cachectl_b
    return inst


def _a16w16_flatmm_splitk(bm, bn, bk, wg_per_cu, has_oob=True):
    vec = 16 // 2  # VEC_A = VEC_B = 8 for bf16
    return OpusGemmInstance(
        256,
        bm,
        bn,
        bk,
        2,
        1,  # T_M, T_N
        16,
        16,
        32,  # MFMA 16x16x32
        vec,
        vec,
        4,  # VEC
        0,
        0,
        0,  # GROUP (unused)
        "a16w16_flatmm_splitk",
        ["fp32_t"],
        wg_per_cu,
        has_oob=has_oob,
        splitk_workspace_dtype="fp32_t",
    )


def _a16w16_flatmm(bm, bn, bk, wg_per_cu):
    # Flatmm locked config (per gcnasm/opus_fmm/INTEGRATION.md): BLOCK_SIZE=256, T_M=2, T_N=1,
    # MFMA=(16,16,32), VEC=(8,8,4), HAS_BIAS...
    vec = 16 // 2  # VEC_A = VEC_B = 8 for bf16
    return OpusGemmInstance(
        256,
        bm,
        bn,
        bk,
        2,
        1,  # T_M, T_N (T_N hardcoded to 1 for the warp-spec pipeline)
        16,
        16,
        32,  # MFMA 16x16x32
        vec,
        vec,
        4,  # VEC
        0,
        0,
        0,  # GROUP (unused)
        "a16w16_flatmm",
        ["bf16_t", "fp32_t"],
        wg_per_cu,
    )


# fmt: off
# --- per-pipeline kernel instance lists ---
a8w8_scale_kernels_list = {
    0: OpusGemmInstance(512, 256, 256, 128, 4, 2, 16, 16, 128, 16, 16, 4, 1, 128, 128, "a8w8_scale", ["fp32_t"]),
}


def _a8w8_mxscale_bmm_flatmm_splitk(
    bm, bn, bk, wg_per_cu, direct_only=False, prefetch_scale=False, preload_sf=False,
    shuffle_scale=False,
    quant_block=128,
    group_n=None,
):
    # quant_block is GROUP_N and GROUP_K together: A and B quantise on the same
    # block, either DSv4's 128 or MX's 32. GROUP_M stays 1 (per token) for both.
    # group_n=1 overrides GROUP_N for per-row K32 weight scales.
    t_m, t_n = (1, 2) if bm == 16 else (2, 1)
    group_n = quant_block if group_n is None else group_n
    assert group_n == quant_block or (group_n == 1 and quant_block == 32)
    assert group_n != 1 or not shuffle_scale, "shuffle_scale is per N block"
    inst = OpusGemmInstance(
        256, bm, bn, bk, t_m, t_n, 16, 16, 128, 16, 16, 4,
        1, group_n, quant_block, "a8w8_mxscale_bmm_flatmm_splitk", ["fp32_t"],
        wg_per_cu, splitk_workspace_dtype="fp32_t",
    )
    inst.name_root = "opus_bmm"
    inst.direct_only = direct_only
    inst.prefetch_scale = prefetch_scale
    inst.preload_sf = preload_sf
    # The kernel's static_asserts: the shuffle_scale dword pairs adjacent M
    # subtiles and spans at most two K blocks, and it replaces the LDS panels
    # rather than filling them. SFA_MB = T_M*W_M = 32 for this family.
    if shuffle_scale:
        assert not preload_sf, "shuffle_scale replaces the LDS scale panels"
        assert bm % 64 == 0, f"B_M={bm}: shuffle_scale needs COM_REP_M even"
        assert bk // 128 <= 2, f"B_K={bk}: shuffle_scale spans at most two K blocks"
    inst.shuffle_scale = shuffle_scale
    return inst


_BMM_MXSCALE_SPLITK_TILES = {
    67: (16,  32, 256, 2, False, False),
    68: (16,  32, 256, 2, False, True),
    69: (16,  32, 128, 2, False, False),
    70: (16,  32, 256, 4, False, False),
    66: (16,  32, 512, 2, False, False),
    65: (16,  64, 256, 2, False, False),
    64: (16, 128, 256, 1, False, False),
    63: (16,  32, 512, 2, False, True),
    72: (32,  32, 256, 2, False, True),
    74: (32,  32, 128, 2, False, True),
    71: (64,  32, 256, 2, False, False),
    73: (64,  32, 256, 1, False, False),
    140: (32,  64, 256, 2, False, False),
    141: (32,  64, 256, 1, False, False),
    142: (32,  64, 256, 2, True,  False),
    143: (64,  64, 128, 2, False, False),
    144: (64,  64, 128, 2, False, True),
    4: (128, 128, 128, 1, False, False),
    8: (128, 128, 128, 1, False, True),
    9: (64,  128, 256, 1, False, False),
    10: (128, 64,  256, 1, False, False),
    62: (32, 256, 128, 1, False, False),
    2:  (64, 128, 128, 2, False, False),
    0:   (32, 128, 128, 2, False, False),
    1:  (32, 128, 128, 2, False, False),
}
_bmm_flatmm_local = {
    kid: _a8w8_mxscale_bmm_flatmm_splitk(bm, bn, bk, wg, direct, prefetch)
    for kid, (bm, bn, bk, wg, direct, prefetch) in _BMM_MXSCALE_SPLITK_TILES.items()
}
_BMM_MXSCALE_SPLITK_PRELOAD_TILES = {
    75: (64, 32, 256, 2),
    76: (128, 128, 128, 1),
    77: (128, 64, 256, 1),
    78: (64, 128, 256, 1),
}
_bmm_flatmm_local.update({
    kid: _a8w8_mxscale_bmm_flatmm_splitk(bm, bn, bk, wg, preload_sf=True)
    for kid, (bm, bn, bk, wg) in _BMM_MXSCALE_SPLITK_PRELOAD_TILES.items()
})


# Preshuffled-weight MXFP8 BMM kernel registrations.


def _a8w8_mxscale_bmm_bpreshuffle_bdirect(bm, bn, bk, wg_per_cu, prefetch_scale=False,
                                          preload_sf=False, shuffle_scale=False,
                                          tilen=False, sf_shuf_in_lds=False,
                                          quant_block=128):
    """Preshuffled B bypassing LDS, on the flatmm producer/consumer split.

    Same kernel, launcher and tile geometry as the plain flatmm split-K family
    (BLOCK_SIZE=256, MFMA 16x16x128, VEC=(16,16,4), GROUP=(1,128,128)); the
    traits alias flips the B layout, the MFMA scale_op_sel byte select and B's
    path. The 16x16 preshuffle order already IS the mfma_16x16x128 B fragment
    order, so the consumer waves buffer_load B straight into their MFMA registers
    and the producer waves stage A only. Callers pass shuffle_weight(w, (16, 16)).
    """
    # Same tileN/tileM naming rule as the plain flatmm split-K family: the real
    # T_M/T_N comes from B_M in the traits, these only drive the symbol name.
    # tilen forces the B_M == 16 grid onto a wider tile, so the name has to follow
    # the traits rather than B_M.
    t_m, t_n = (1, 2) if (bm == 16 or tilen) else (2, 1)
    inst = OpusGemmInstance(
        256,            # BLOCK_SIZE
        bm, bn, bk,     # BLOCK tile
        t_m, t_n,       # T_M, T_N (4-wave warp-spec; tileN=1,2 / tileM=2,1)
        16, 16, 128,    # W_M, W_N, W_K (MFMA 16x16x128 fp8) -- name only
        16, 16, 4,      # VEC_A, VEC_B, VEC_C
        # GROUP_M=1 (per-token); GROUP_N=GROUP_K=quant_block, DSv4's 128 or MX's
        # 32. The traits this family derives from carry the 32 path, so the only
        # thing that made these 128-only was the literal.
        1, quant_block, quant_block,
        ("a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen" if tilen
         else "a8w8_mxscale_bmm_bpreshuffle_bdirect"),
        ["fp32_t"],     # single fp32 host stub; body branches on Y.dtype()
        wg_per_cu,
    )
    inst.name_root = "opus_bmm"
    inst.prefetch_scale = prefetch_scale
    inst.preload_sf = preload_sf
    inst.shuffle_scale = shuffle_scale
    # The shuffled layout's own LDS scale panel. Distinct from preload_sf, which
    # stages the *plain* panel and is mutually exclusive with shuffle_scale in
    # this pipeline (both fill the same LDS, with different addressing) -- so a
    # panel kid here reads preload_sf False and sf_shuf_in_lds True, where a wave8
    # panel kid carries both.
    assert not sf_shuf_in_lds or shuffle_scale, (
        "sf_shuf_in_lds stages the shuffled scale words; it means nothing without "
        "shuffle_scale"
    )
    assert not (sf_shuf_in_lds and preload_sf), (
        "the plain and shuffled scale panels are alternative fills of the same "
        "LDS; the pipeline static_asserts they never coexist"
    )
    inst.sf_shuf_in_lds = sf_shuf_in_lds
    return inst


# bdirect tiles use producer waves for A and consumer waves for direct B loads.
# Scale-panel variants preload E8M0 scales; the small-M tiles retain the
# producer/consumer split with a 16-row output tile.
_BMM_MXSCALE_BPRESHUFFLE_BDIRECT_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU)
    28: (16, 32, 512, 2),
    26: (16, 32, 256, 2),
    # kid24 omits the scale panels used by kid25.
    24: (64, 32, 256, 2),
}
_bmm_bpre_bdirect_local = {
    kid: _a8w8_mxscale_bmm_bpreshuffle_bdirect(bm, bn, bk, wg)
    for kid, (bm, bn, bk, wg) in _BMM_MXSCALE_BPRESHUFFLE_BDIRECT_TILES.items()
}
# Plain-scale panel variant of the BM16 tile. COM_REP_M=1 lets the panel
# use the caller's row-major scale layout directly.
_bmm_bpre_bdirect_local[89] = (
    _a8w8_mxscale_bmm_bpreshuffle_bdirect(
        16, 32, 512, 2, prefetch_scale=False, preload_sf=True
    )
)

_BMM_MXSCALE_BPRESHUFFLE_BDIRECT_PRELOAD_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU)
    25: (64, 32, 256, 2),
    # 128x128x128 bdirect tile with preloaded scale panels.
    29: (128, 128, 128, 1),
}
# Larger B_K=256 tiles require additional staging and fragment registers.
# This family uses B_K=128 for its wider tiles to stay within those budgets.
_bmm_bpre_bdirect_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_bdirect(bm, bn, bk, wg, preload_sf=True)
    for kid, (bm, bn, bk, wg)
    in _BMM_MXSCALE_BPRESHUFFLE_BDIRECT_PRELOAD_TILES.items()
})


def _a8w8_mxscale_bmm_bpreshuffle_blds(bm, bn, bk, wg_per_cu, prefetch_scale=False,
                                       preload_sf=False, shuffle_scale=False,
                                       sf_shuf_in_lds=False, quant_block=128):
    """Preshuffled B staged through LDS by producer waves.

    Consumers read their MFMA fragments from LDS. The tile geometry matches
    the plain flatmm family; the traits select B's byte order and scale_op_sel.
    Callers pass shuffle_weight(w, (16, 16))."""
    t_m, t_n = (1, 2) if bm == 16 else (2, 1)
    inst = OpusGemmInstance(
        256,            # BLOCK_SIZE
        bm, bn, bk,     # BLOCK tile
        t_m, t_n,       # T_M, T_N
        16, 16, 128,    # W_M, W_N, W_K (MFMA 16x16x128 fp8) -- name only
        16, 16, 4,      # VEC_A, VEC_B, VEC_C
        # GROUP_M=1 (per-token); GROUP_N=GROUP_K=quant_block, 128 or MX's 32.
        1, quant_block, quant_block,
        "a8w8_mxscale_bmm_bpreshuffle_blds",
        ["fp32_t"],
        wg_per_cu,
    )
    inst.name_root = "opus_bmm"
    inst.prefetch_scale = prefetch_scale
    inst.preload_sf = preload_sf
    inst.shuffle_scale = shuffle_scale
    assert not (shuffle_scale and preload_sf), (
        "preload_sf stages the *plain* scale panel and reads it with the plain "
        "layout's addressing; the two flags are mutually exclusive (static_assert "
        "in opus_gemm_pipeline_a8w8_mxscale_flatmm_splitk_gfx950.cuh). A shuffled "
        "kid that wants an LDS panel asks for sf_shuf_in_lds instead."
    )
    assert not sf_shuf_in_lds or shuffle_scale, (
        "sf_shuf_in_lds stages the shuffled scale words; it means nothing without "
        "shuffle_scale"
    )
    inst.sf_shuf_in_lds = sf_shuf_in_lds
    return inst


# Map each plain flatmm tile to its preshuffled-B/LDS counterpart.
# Keep explicit IDs so existing tuned configurations remain valid.
_BMM_MXSCALE_BPRESHUFFLE_BLDS_TWIN_OF = {
    72: 35,
    144: 36,
    75: 37,
    76: 38,
    77: 39,
    1: 60,
    2: 61,
    4: 40,
    8: 41,
    9: 42,
    10: 43,
    62: 44,
    63: 45,
    64: 46,
    65: 47,
    66: 48,
    67: 49,
    68: 50,
    69: 51,
    70: 52,
    71: 53,
    73: 54,
    74: 55,
    78: 56,
    140: 57,
    141: 58,
    143: 59,
}
_bmm_bpre_blds_local = {
    twin: _a8w8_mxscale_bmm_bpreshuffle_blds(
        plain.B_M, plain.B_N, plain.B_K, plain.WG_PER_CU,
        prefetch_scale=plain.prefetch_scale,
        preload_sf=plain.preload_sf,
    )
    for plain, twin in (
        # The twin map uses this family's local kid numbers.
        (_bmm_flatmm_local[plain_kid], twin_kid)
        for plain_kid, twin_kid in _BMM_MXSCALE_BPRESHUFFLE_BLDS_TWIN_OF.items()
    )
}

# Plain-scale panel variant of the BM16 tile with prefetched A scales.
# COM_REP_M=1 allows direct panel loads from the caller's scale layout.
_bmm_bpre_blds_local[88] = (
    _a8w8_mxscale_bmm_bpreshuffle_blds(
        32, 32, 256, 2, prefetch_scale=False, preload_sf=True
    )
)

# kid142 is the DIRECT_ONLY persistent schedule, which carries its own B staging
# and rejects the flags this family sets. kid0 is the heuristic default and an
# alias of kid1's geometry, whose preshuffled twin covers its tile.
_BLDS_NO_TWIN = {0, 142}
_blds_untwinned = sorted(
    kid
    for kid in _bmm_flatmm_local
    if kid not in _BMM_MXSCALE_BPRESHUFFLE_BLDS_TWIN_OF and kid not in _BLDS_NO_TWIN
)
assert not _blds_untwinned, (
    f"plain flatmm kids {_blds_untwinned} have no preshuffled-B twin. A preshuffled "
    "deployment cannot dispatch a row-major kid, so any cell one of these wins is a "
    "cell preshuffling B costs performance on. Add an id to "
    "_BMM_MXSCALE_BPRESHUFFLE_BLDS_TWIN_OF, or to _BLDS_NO_TWIN with the reason."
)

# Small tiles compatible with the shuffled-scale layout.
# Each shuffled-scale variant retains its plain counterpart's geometry.
_BMM_MXSCALE_BPRESHUFFLE_BLDS_SHUFFLE_SCALE_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU, prefetch_scale)   plain winner it answers
    270: (16, 32, 256, 4, False),   # kid52
    271: (32, 32, 256, 2, True),    # kid35
    # kid272 wins nothing, and neither does its plain twin kid47. Kept only so
    # kid47's tile stays expressible under the wholesale switch; retire together.
    272: (16, 64, 256, 2, False),   # kid47
    # kid48 is the same tile without prefetch and deliberately gets no twin: it
    # wins nothing, so a twin would measure a kid the tuner never picks.
    274: (16, 32, 512, 2, True),    # kid45
}
_bmm_bpre_blds_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_blds(bm, bn, bk, wg, prefetch_scale=pf,
                                            shuffle_scale=True)
    for kid, (bm, bn, bk, wg, pf)
    in _BMM_MXSCALE_BPRESHUFFLE_BLDS_SHUFFLE_SCALE_TILES.items()
})

# blds variant with an LDS shuffled-scale panel.
# The registered BM32 tile fully consumes each packed scale word.
_BMM_MXSCALE_BPRESHUFFLE_BLDS_SHUFFLE_PANEL_TILES = {
    276: (32, 32, 256, 2, True),    # kid271 + panel
}
_bmm_bpre_blds_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_blds(bm, bn, bk, wg, prefetch_scale=pf,
                                            shuffle_scale=True, sf_shuf_in_lds=True)
    for kid, (bm, bn, bk, wg, pf)
    in _BMM_MXSCALE_BPRESHUFFLE_BLDS_SHUFFLE_PANEL_TILES.items()
})

# The shuffled-scale bdirect twins. A shuffled kid reads its A scale as packed
# dwords instead of per-subtile bytes, so it replaces the plain LDS scale panel
# rather than filling it -- one twin therefore answers both the panelled and the
# un-panelled member of a plain pair (kid248 stands against kid24 and kid25).
#
# Flags track the plain twin; the per-kid comment names it.
_BMM_MXSCALE_BPRESHUFFLE_BDIRECT_SHUFFLE_SCALE_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU, prefetch_scale)     twin of
    248: (64, 32, 256, 2, False),    # kid24 / kid25
    249: (128, 128, 128, 1, False),  # kid29
    # ... and the same two tiles with the scale load hoisted ahead of the LDS wait.
    # PREFETCH_SCALE is only testable here: the wave8n4/wavetm1 pipeline
    # static_asserts !PREFETCH_SCALE.
    250: (64, 32, 256, 2, True),     # kid248 + prefetch
    251: (128, 128, 128, 1, True),   # kid249 + prefetch
    269: (16, 32, 256, 2, False),    # kid26
    # B_K=512, i.e. COM_REP_K=4, which spends two A-scale dwords along K
    # (SF_GEOM::KD). prefetch_scale is off because kid28 does not have it and
    # SF_PREFETCH is gated on COM_REP_K==1 anyway, so it would be inert.
    273: (16, 32, 512, 2, False),    # kid28
}
_bmm_bpre_bdirect_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_bdirect(bm, bn, bk, wg, prefetch_scale=pf,
                                               shuffle_scale=True)
    for kid, (bm, bn, bk, wg, pf)
    in _BMM_MXSCALE_BPRESHUFFLE_BDIRECT_SHUFFLE_SCALE_TILES.items()
})

# Shuffled-scale variants with an LDS panel. The prologue stages scales
# once so the K loop reads the panel from LDS. SF_SHUF_IN_LDS and
# SUBTILE_TILE remain separate registered traits.
_BMM_MXSCALE_BPRESHUFFLE_BDIRECT_SHUFFLE_PANEL_TILES = {
    275: (16, 32, 512, 2, False),    # kid273 + panel
}
_bmm_bpre_bdirect_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_bdirect(bm, bn, bk, wg, prefetch_scale=pf,
                                               shuffle_scale=True, sf_shuf_in_lds=True)
    for kid, (bm, bn, bk, wg, pf)
    in _BMM_MXSCALE_BPRESHUFFLE_BDIRECT_SHUFFLE_PANEL_TILES.items()
})

# Paired plain-panel and shuffled-scale bdirect configurations.
# B_M=128 uses B_K=128 to satisfy the minimum prefetch depth.
_BMM_MXSCALE_BPRESHUFFLE_BDIRECT_ISOLATE = {
    #    (B_M, B_N, B_K, WG_PER_CU)   term moved, and what it moves
    (79, 252): (64,  32,  128, 2),   # B_K  256->128: COM_REP_K 2->1
    (80, 253): (128, 32,  128, 2),   # B_M   64->128: COM_REP_M 2->4, vs (336,337)
    (81, 254): (64,  32,  256, 1),   # WG_PER_CU 2->1: occupancy only, geometry fixed
    # (344, 345): (64, 128, 256, 1) -- B_N 32->128, vs (342,343). Unwired, see below.
}
# The 64x128x256 bdirect variants are not instantiated because of register
# pressure. LDS feasibility alone does not establish register feasibility.
for (_plain_kid, _shuf_kid), (_bm, _bn, _bk, _wg) in (
    _BMM_MXSCALE_BPRESHUFFLE_BDIRECT_ISOLATE.items()
):
    _bmm_bpre_bdirect_local[_plain_kid] = (
        _a8w8_mxscale_bmm_bpreshuffle_bdirect(_bm, _bn, _bk, _wg, preload_sf=True)
    )
    _bmm_bpre_bdirect_local[_shuf_kid] = (
        _a8w8_mxscale_bmm_bpreshuffle_bdirect(_bm, _bn, _bk, _wg, prefetch_scale=True,
                                              shuffle_scale=True)
    )


# bdirect variants with the T_M=1, T_N=2 consumer grid at B_M > 16.
# These remain registered but are excluded from the default tuning policy.
_BMM_MXSCALE_BPRESHUFFLE_BDIRECT_TILEN_TILES = {
    #    (B_M, B_N, B_K, WG_PER_CU, preload_sf)   corresponding shuffled-scale ID
    85: (64, 32, 256, 1, True),    # kid81 (wg1 + panels)
    86: (64, 32, 256, 2, True),    # kid25 (wg2 + panels), the family's m<=256 winner
    87: (64, 32, 256, 2, False),   # kid24 (wg2, no panels), owns the K=1024 end
}
_bmm_bpre_bdirect_tilen_local = {
    kid: _a8w8_mxscale_bmm_bpreshuffle_bdirect(bm, bn, bk, wg, preload_sf=pre,
                                               tilen=True)
    for kid, (bm, bn, bk, wg, pre)
    in _BMM_MXSCALE_BPRESHUFFLE_BDIRECT_TILEN_TILES.items()
}


def _a8w8_mxscale_bmm_bpreshuffle_allwave(bm, bn, bk, wg_per_cu, quant_block=128):
    """Four compute waves on a 2x2 grid, with both A and preshuffled B in LDS.

    All waves stage operands into the ring and perform MFMA."""
    inst = OpusGemmInstance(
        256,            # BLOCK_SIZE (4 waves)
        bm, bn, bk,     # BLOCK tile
        2, 2,           # T_M, T_N (name only; ALL_WAVE derives the 2x2 grid)
        16, 16, 128,    # W_M, W_N, W_K (MFMA 16x16x128 fp8) -- name only
        16, 16, 4,      # VEC_A, VEC_B, VEC_C
        1, quant_block, quant_block,  # GROUP_M=1 (per-token), GROUP_N=GROUP_K
        "a8w8_mxscale_bmm_bpreshuffle_allwave",
        ["fp32_t"],
        wg_per_cu,
    )
    inst.name_root = "opus_bmm"
    inst.preload_sf = True
    return inst


# A and B both staged means twice the LDS per ring slot: 64x64x256 at two
# workgroups a CU and 128x128x256 at one leave fewer than the three slots the
# pipeline needs, so neither is here.
_BMM_MXSCALE_BPRESHUFFLE_ALLWAVE_TILES = {
    #    (B_M, B_N, B_K, WG_PER_CU)
    100: (64, 64, 256, 1),
    101: (64, 64, 128, 2),
    102: (64, 128, 256, 1),
    103: (64, 128, 128, 2),
    104: (128, 64, 256, 1),
    105: (128, 128, 128, 1),
    106: (128, 64, 128, 2),
}
_bmm_bpre_allwave_local = {
    kid: _a8w8_mxscale_bmm_bpreshuffle_allwave(bm, bn, bk, wg)
    for kid, (bm, bn, bk, wg) in _BMM_MXSCALE_BPRESHUFFLE_ALLWAVE_TILES.items()
}
# No GROUP_K=32 twins yet: the all-wave traits cap B_N at GROUP_N, which at 32
# rejects every tile here.


# Derive GROUP_N=GROUP_K=32 variants from existing plain-scale instances.
# Geometry and scheduling stay aligned with their group128 counterparts.
# Shuffled-scale variants require a different producer layout and are excluded.
def _mx32_twins(local, ctor, skip=frozenset(), **ctor_kwargs):
    """{mirror + MX32_KID_STRIDE: the same tile at quant_block=32}.

    `skip` holds mirrors whose twin clang 22 cannot compile, the same defect
    _MX32_CLANG_REGCLASS_SKIP covers for the split-K family, plus any whose twin
    is held out for returning wrong answers.
    """
    twins = {}
    for kid, inst in local.items():
        if kid in skip:
            continue
        if inst.shuffle_scale or getattr(inst, "sf_shuf_in_lds", False):
            continue
        twins[kid + MX32_KID_STRIDE] = ctor(
            inst.B_M, inst.B_N, inst.B_K, inst.WG_PER_CU,
            prefetch_scale=inst.prefetch_scale,
            preload_sf=inst.preload_sf,
            quant_block=32,
            **ctor_kwargs,
        )
    return twins


_bmm_bpre_bdirect_local.update(
    _mx32_twins(_bmm_bpre_bdirect_local, _a8w8_mxscale_bmm_bpreshuffle_bdirect)
)
_bmm_bpre_blds_local.update(
    # Exclude group32 variants affected by ROCm 7.2.4 clang-22 register
    # allocation defects: kid44 fails register-class validation, while
    # kids40/41 can reload an incomplete spilled MFMA accumulator.
    _mx32_twins(_bmm_bpre_blds_local, _a8w8_mxscale_bmm_bpreshuffle_blds,
                skip=frozenset({44, 40, 41}))
)
_bmm_bpre_bdirect_tilen_local.update(
    _mx32_twins(_bmm_bpre_bdirect_tilen_local,
                _a8w8_mxscale_bmm_bpreshuffle_bdirect, tilen=True)
)


def _a8w8_mxscale_bmm_bpreshuffle_wave8n4(bm, bn, bk, wg_per_cu, xcd_wgm=0,
                                          mpack_sfa=False, shuffle_scale=False,
                                          sf_shuf_in_lds=False, quant_block=128):
    """Eight compute waves on a 2x4 grid with preshuffled B loaded directly.

    SCALE_OPSEL requires COM_REP_M = B_M/(W_M*T_M) to be a multiple of four.
    Eight waves distribute the accumulator and fragment register footprint.
    Only A is staged in LDS; B loads are consumed one N repeat at a time."""
    inst = OpusGemmInstance(
        512,            # BLOCK_SIZE (8 waves)
        bm, bn, bk,     # BLOCK tile
        2, 4,           # T_M, T_N (name only; traits derive the real 2x4 grid)
        16, 16, 128,    # W_M, W_N, W_K (MFMA 16x16x128 fp8) -- name only
        16, 16, 4,      # VEC_A, VEC_B, VEC_C
        1, quant_block, quant_block,  # GROUP_M=1 (per-token), GROUP_N=GROUP_K
        "a8w8_mxscale_bmm_bpreshuffle_wave8n4",
        ["fp32_t"],     # single fp32 host stub; body branches on Y.dtype()
        wg_per_cu,
    )
    inst.name_root = "opus_bmm"
    inst.preload_sf = True
    inst.xcd_wgm = xcd_wgm
    inst.mpack_sfa = mpack_sfa
    inst.shuffle_scale = shuffle_scale
    assert not sf_shuf_in_lds or shuffle_scale, (
        "sf_shuf_in_lds stages the shuffled scale words; it means nothing without "
        "shuffle_scale"
    )
    inst.sf_shuf_in_lds = sf_shuf_in_lds
    return inst


_BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU)
    30: (256, 256, 128, 1),
    # Half-M tile satisfying the SCALE_OPSEL COM_REP_M alignment.
    23: (128, 256, 128, 1),
    # 128x128 tile with the wave8n4 schedule.
    27: (128, 64,  256, 1),
    # 128x128 wave8n4 variants at two K tile depths.
    83: (128, 128, 256, 1),
    84: (128, 128, 128, 1),
}
_bmm_bpre_wave8n4_local = {
    kid: _a8w8_mxscale_bmm_bpreshuffle_wave8n4(bm, bn, bk, wg)
    for kid, (bm, bn, bk, wg) in _BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_TILES.items()
}

# wave8n4 variants with XCD-aware banded workgroup mapping.
# XCD_WGM selects the M-band height; zero keeps the linear tile order.
_BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_XCD_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU, XCD_WGM)     twin of
    82: (256, 256, 128, 1, 4),               # kid30 + FlyDSL's band height
    # Apply band height 4 to the additional 2x4 tiles.
    90: (128, 64,  256, 1, 4),               # kid27 + band 4
    91: (128, 128, 256, 1, 4),               # kid83 + band 4
    # 347: (256, 256, 128, 1, 2),             # kid30 + half of it; noise, see above
}
_bmm_bpre_wave8n4_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wave8n4(bm, bn, bk, wg, xcd_wgm=wgm)
    for kid, (bm, bn, bk, wg, wgm)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_XCD_TILES.items()
})

# Shuffled-scale counterparts of the wave8n4 tiles.
# The scale layout is fixed by its producer; every selected kernel must
# consume that same layout. This wave grid uses SHUF_SUB=32 to pair
# M subtiles in each packed scale word.
_BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_SHUFFLE_SCALE_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU)     twin of
    245: (256, 256, 128, 1),         # kid30
    246: (128, 256, 128, 1),         # kid23
    247: (128, 64,  256, 1),         # kid27 -- also the only COM_REP_K=2 shuffled kid
}
_bmm_bpre_wave8n4_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wave8n4(bm, bn, bk, wg, shuffle_scale=True)
    for kid, (bm, bn, bk, wg)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_SHUFFLE_SCALE_TILES.items()
})

# Additional wave8n4 shuffled-scale counterparts with matching geometry.
_BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_SHUF_TWIN_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU, XCD_WGM, SF_SHUF_IN_LDS)   twin of
    # -- reg form, the tiles that had no shuffled twin at all --
    255: (256, 256, 128, 1, 4, False),                    # kid82  (15 rows)
    256: (128, 128, 256, 1, 0, False),                    # kid83
    257: (128, 128, 128, 1, 0, False),                    # kid84
    # -- lds form, one per tile above plus one per kid245/246/247 --
    258: (256, 256, 128, 1, 0, True),                     # kid30 / kid245
    259: (128, 256, 128, 1, 0, True),                     # kid23 / kid246
    260: (128, 64,  256, 1, 0, True),                     # kid27 / kid247
    261: (256, 256, 128, 1, 4, True),                     # kid82 / kid255
    262: (128, 128, 256, 1, 0, True),                     # kid83 / kid256
    263: (128, 128, 128, 1, 0, True),                     # kid84 / kid257
}
_bmm_bpre_wave8n4_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wave8n4(bm, bn, bk, wg, xcd_wgm=wgm,
                                               shuffle_scale=True,
                                               sf_shuf_in_lds=lds)
    for kid, (bm, bn, bk, wg, wgm, lds)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVE8N4_SHUF_TWIN_TILES.items()
})

# B_K=256 variants with matched plain and shuffled-scale configurations.


def _a8w8_mxscale_bmm_bpreshuffle_wavetm1(block_size, bm, bn, bk, wg_per_cu,
                                          xcd_wgm=0, mpack_sfa=False,
                                          shuffle_scale=False, sf_shuf_in_lds=False,
                                          quant_block=128, blds=False):
    """T_M=1 tiles with A fragments retained in registers at B_M=128.

    BLOCK_SIZE selects a 1x8 or 1x4 grid. The blds variant stages B through
    the LDS ring; the direct-B variant loads it into registers."""
    inst = OpusGemmInstance(
        block_size,     # BLOCK_SIZE (512 -> 8 waves / 1x8, 256 -> 4 waves / 1x4)
        bm, bn, bk,     # BLOCK tile
        1, block_size // 64,  # T_M, T_N (name only; traits derive the real grid)
        16, 16, 128,    # W_M, W_N, W_K (MFMA 16x16x128 fp8) -- name only
        16, 16, 4,      # VEC_A, VEC_B, VEC_C
        1, quant_block, quant_block,  # GROUP_M=1 (per-token), GROUP_N=GROUP_K
        "a8w8_mxscale_bmm_bpreshuffle_wavetm1" + ("_blds" if blds else ""),
        ["fp32_t"],     # single fp32 host stub; body branches on Y.dtype()
        wg_per_cu,
    )
    inst.name_root = "opus_bmm"
    inst.preload_sf = True
    inst.xcd_wgm = xcd_wgm
    inst.mpack_sfa = mpack_sfa
    inst.shuffle_scale = shuffle_scale
    assert not sf_shuf_in_lds or shuffle_scale, (
        "sf_shuf_in_lds stages the shuffled scale words; it means nothing without "
        "shuffle_scale"
    )
    inst.sf_shuf_in_lds = sf_shuf_in_lds
    return inst


# T_M=1 tiles. BLOCK_SIZE selects the number of N waves.
# At B_M=128 the A fragments stay in registers; larger tiles use the
# family's LDS streaming schedule.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_TILES = {
    #   (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU)
    32: (512, 128, 256, 128, 1),
    33: (256, 128, 256, 128, 1),
}
_bmm_bpre_wavetm1_local = {
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg)
    for kid, (bs, bm, bn, bk, wg) in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_TILES.items()
}

# wavetm1 variants with XCD-aware workgroup rasterization.
# The mapping groups nearby M tiles into bands to share cache-resident
# operands. XCD_WGM selects the band height.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_XCD_TILES = {
    # (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU, XCD_WGM)
    34: (256, 128, 256, 128, 1, 4),   # kid33 with band height 4
    92: (512, 128, 256, 128, 1, 4),   # = kid32 (1x8) + band 4
}
_bmm_bpre_wavetm1_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg, xcd_wgm=wgm)
    for kid, (bs, bm, bn, bk, wg, wgm)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_XCD_TILES.items()
})

# kid243 uses SFA_MPACK_GLOBAL: the caller supplies the A scale panel
# packed along M instead of having the prologue pack ordinary scales.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_MPACK_TILES = {
    #   (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU, XCD_WGM)
    243: (256, 128, 256, 128, 1, 4),
}
_bmm_bpre_wavetm1_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg, xcd_wgm=wgm,
                                               mpack_sfa=True)
    for kid, (bs, bm, bn, bk, wg, wgm)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_MPACK_TILES.items()
})

# Narrower wavetm1 tiles on the 1x4 compute-wave grid.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_1X4_TILES = {
    #   (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU, XCD_WGM)
    93: (256, 64, 128, 256, 1, 4),
    94: (256, 128, 128, 128, 1, 4),
    95: (256, 64, 256, 128, 1, 4),
    96: (256, 64, 64, 256, 1, 4),
    97: (256, 128, 64, 256, 1, 4),
    98: (256, 128, 128, 256, 1, 4),
    99: (256, 64, 128, 128, 1, 4),
}
_bmm_bpre_wavetm1_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg, xcd_wgm=wgm)
    for kid, (bs, bm, bn, bk, wg, wgm)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_1X4_TILES.items()
})

# The 1x4 tiles at two workgroups per CU.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_1X4_WG2_TILES = {
    #   (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU, XCD_WGM)
    117: (256, 128, 128, 128, 2, 4),
    118: (256, 64, 128, 256, 2, 4),
    119: (256, 64, 256, 128, 2, 4),
}
_bmm_bpre_wavetm1_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg, xcd_wgm=wgm)
    for kid, (bs, bm, bn, bk, wg, wgm)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_1X4_WG2_TILES.items()
})

# The 1x4 tiles with B staged through the LDS ring (wavetm1_blds). kid120 is
# flydsl's b2/m2048 tile, 128x128x128 at four slots; the others are the 1x4
# tiles whose A+B slot still leaves three.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_BLDS_TILES = {
    #   (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU, XCD_WGM)
    120: (256, 128, 128, 128, 1, 4),
    121: (256, 64, 128, 128, 1, 4),
    122: (256, 64, 128, 256, 1, 4),
    123: (256, 128, 256, 128, 1, 4),
    # Two-wave decode tiles using the shared A/B LDS staging schedule.
    # The B-LDS variant also participates in the scale-panel residency budget.
    124: (128, 16, 32, 256, 2, 0),
}
_bmm_bpre_wavetm1_blds_local = {
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg, xcd_wgm=wgm, blds=True)
    for kid, (bs, bm, bn, bk, wg, wgm)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_BLDS_TILES.items()
}

# kid244 reads both scales in the shuffle_scale_a / shuffle_scale_b layout.
# Each scale word packs two M subtiles crossed with two K blocks; B bytes
# are duplicated for the shared scale_op_sel selection. At B_K=128 the
# K loop unrolls by two to select the two K blocks in each word.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_SHUFFLE_SCALE_TILES = {
    #   (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU, XCD_WGM)
    244: (256, 128, 256, 128, 1, 4),
}
_bmm_bpre_wavetm1_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg, xcd_wgm=wgm,
                                               shuffle_scale=True)
    for kid, (bs, bm, bn, bk, wg, wgm)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_SHUFFLE_SCALE_TILES.items()
})

# Matched plain and shuffled-scale wavetm1 configurations.
_BMM_MXSCALE_BPRESHUFFLE_WAVETM1_SHUF_TWIN_TILES = {
    #   (BLOCK_SIZE, B_M, B_N, B_K, WG_PER_CU, XCD_WGM, SF_SHUF_IN_LDS)  twin of
    # -- reg form; kid34's is kid244 above --
    264: (512, 128, 256, 128, 1, 0, False),                          # kid32
    265: (256, 128, 256, 128, 1, 0, False),                          # kid33
    # -- lds form --
    266: (256, 128, 256, 128, 1, 4, True),                           # kid34 / kid244
    267: (512, 128, 256, 128, 1, 0, True),                           # kid32 / kid264
    268: (256, 128, 256, 128, 1, 0, True),                           # kid33 / kid265
}
_bmm_bpre_wavetm1_local.update({
    kid: _a8w8_mxscale_bmm_bpreshuffle_wavetm1(bs, bm, bn, bk, wg, xcd_wgm=wgm,
                                               shuffle_scale=True,
                                               sf_shuf_in_lds=lds)
    for kid, (bs, bm, bn, bk, wg, wgm, lds)
    in _BMM_MXSCALE_BPRESHUFFLE_WAVETM1_SHUF_TWIN_TILES.items()
})

# GROUP_K=32 counterparts of the all-compute direct-B families.
# Construct them from the original instance's traits.
def _mx32_wave8_twins(local, ctor, *lead, skip=frozenset(), **ctor_kwargs):
    # ctor_kwargs is not decoration. This builds the twin from the mirror's
    # *tile* attributes only, so any ctor flag that is not one of those -- blds
    # being the one that exists today -- is silently lost and the twin comes out
    # as a different kernel wearing the twin's id. It has to be passed back in
    # here, by the caller, the same way the mirror's own dict passes it.
    return {
        kid + MX32_KID_STRIDE: ctor(
            *[getattr(inst, a) for a in lead],
            inst.B_M, inst.B_N, inst.B_K, inst.WG_PER_CU,
            xcd_wgm=inst.xcd_wgm, quant_block=32, **ctor_kwargs,
        )
        for kid, inst in local.items()
        if kid not in skip
        and not (inst.shuffle_scale or inst.mpack_sfa or inst.sf_shuf_in_lds)
    }


_bmm_bpre_wave8n4_local.update(
    _mx32_wave8_twins(_bmm_bpre_wave8n4_local, _a8w8_mxscale_bmm_bpreshuffle_wave8n4)
)
_bmm_bpre_wavetm1_local.update(
    # The smaller B_K=128 tiles use the ring path when the whole-split scale
    # panel would exceed their residency budget.
    _mx32_wave8_twins(_bmm_bpre_wavetm1_local, _a8w8_mxscale_bmm_bpreshuffle_wavetm1,
                      "BLOCK_SIZE", skip=frozenset({95, 99, 119}))
)
_bmm_bpre_wavetm1_blds_local.update(
    # GROUP_K=32 counterparts of the wave8n4 tiles.
    _mx32_wave8_twins(_bmm_bpre_wavetm1_blds_local,
                      _a8w8_mxscale_bmm_bpreshuffle_wavetm1,
                      "BLOCK_SIZE", skip=frozenset({123}), blds=True)
)


def _a8w8_mxscale_bmm_bpreshuffle_wave1(bm, bn, bk, wg_per_cu, ring=0, quant_block=128, group_n=None):
    """Single-wave decode kernel with operands loaded directly into registers.

    The pipeline uses no LDS staging or inter-wave barriers."""
    inst = OpusGemmInstance(
        64,             # BLOCK_SIZE: one wave64
        bm, bn, bk,     # BLOCK tile
        1, 1,           # T_M, T_N
        16, 16, 128,    # W_M, W_N, W_K (MFMA 16x16x128 fp8) -- name only
        16, 16, 4,      # VEC_A, VEC_B, VEC_C
        1, quant_block if group_n is None else group_n, quant_block,
        "a8w8_mxscale_bmm_bpreshuffle_wave1",
        ["fp32_t"],     # single fp32 host stub; body branches on Y.dtype()
        wg_per_cu,
    )
    inst.name_root = "opus_bmm"
    inst.wave1_ring = ring
    return inst


# Single-wave decode tiles with several N/K depths and load schedules.
_BMM_MXSCALE_BPRESHUFFLE_WAVE1_TILES = {
    #   (B_M, B_N, B_K, WG_PER_CU)
    107: (16, 32, 256, 2),
    108: (16, 64, 256, 2),
    109: (16, 32, 512, 2),
    110: (32, 32, 256, 2),
    111: (16, 32, 128, 2),
    112: (16, 32, 256, 1),
    # kid112 with the ring pinned shallower (default 4 stages, 192 VGPRs).
    113: (16, 32, 256, 1, 2),
    114: (16, 32, 256, 1, 3),
    # B_N=16 variants increase the number of N tiles per workgroup row.
    115: (16, 16, 256, 2),
    116: (16, 16, 256, 1),
}
_bmm_bpre_wave1_local = {
    kid: _a8w8_mxscale_bmm_bpreshuffle_wave1(*geom)
    for kid, geom in _BMM_MXSCALE_BPRESHUFFLE_WAVE1_TILES.items()
}

# Independent per-N-row K32 scales.
_bmm_bpre_wave1_local.update({
    kid + 124: _a8w8_mxscale_bmm_bpreshuffle_wave1(
        *geom, quant_block=32, group_n=1
    )
    for kid, geom in _BMM_MXSCALE_BPRESHUFFLE_WAVE1_TILES.items()
})
_bmm_bpre_wave1_local[241] = _a8w8_mxscale_bmm_bpreshuffle_wave1(
    16, 16, 128, 2, quant_block=32, group_n=1
)


# Larger per-row K32 tile for shapes with enough output tiles to fill the GPU.
# A two-stage register ring bounds operand storage while each load feeds more
# MFMAs than the decode tiles above.
_bmm_bpre_wave1_local[242] = _a8w8_mxscale_bmm_bpreshuffle_wave1(
    64, 64, 128, 2, 2, quant_block=32, group_n=1
)


# Derive GROUP_N=GROUP_K=32 flatmm variants with kid + MX32_KID_STRIDE.
# Exclude tiles affected by the ROCm 7.2.4 clang-22
# register-class defect at the larger register footprints.
_MX32_CLANG_REGCLASS_SKIP = frozenset({4, 10, 62})
_bmm_flatmm_local.update({
    kid + MX32_KID_STRIDE: _a8w8_mxscale_bmm_flatmm_splitk(
        bm, bn, bk, wg, direct, prefetch, quant_block=32
    )
    for kid, (bm, bn, bk, wg, direct, prefetch) in _BMM_MXSCALE_SPLITK_TILES.items()
    if kid not in _MX32_CLANG_REGCLASS_SKIP
})
# GROUP_K=32 PRELOAD_SF_LDS variants use the bounded scale ring selected
# by SF_USE_RING, instead of allocating a whole-split scale panel.
_bmm_flatmm_local.update({
    kid + MX32_KID_STRIDE: _a8w8_mxscale_bmm_flatmm_splitk(
        bm, bn, bk, wg, preload_sf=True, quant_block=32
    )
    for kid, (bm, bn, bk, wg) in _BMM_MXSCALE_SPLITK_PRELOAD_TILES.items()
})
# Per-row K32 (1x32) variants of every tile with a 32x32 twin, for the
# row-major-weight entry. Add 2000 to each mirror's local id, keeping the
# existing preshuffled 1x32 ids unchanged.
_MX1X32_KID_BASE = 2000
_mx1x32_flatmm = {
    _MX1X32_KID_BASE + kid: _a8w8_mxscale_bmm_flatmm_splitk(
        inst.B_M, inst.B_N, inst.B_K, inst.WG_PER_CU,
        direct_only=inst.direct_only, prefetch_scale=inst.prefetch_scale,
        preload_sf=inst.preload_sf, quant_block=32, group_n=1,
    )
    for kid, inst in _bmm_flatmm_local.items()
    if kid < MX32_KID_STRIDE and kid + MX32_KID_STRIDE in _bmm_flatmm_local
}
assert len(_mx1x32_flatmm) == sum(
    1 for kid in _bmm_flatmm_local
    if kid < MX32_KID_STRIDE and kid + MX32_KID_STRIDE in _bmm_flatmm_local
), "1x32 flatmm kid ids collide"
_bmm_flatmm_local.update(_mx1x32_flatmm)


# ROCm 7.2.4 clang-22 assigns an illegal register class while compiling this
# exact high-pressure PRELOAD_SF_LDS + D_OUT=void specialization after the
# workspace kargs moved to a direct pointer.  Its splitK=1 BF16/FP32 kernels
# keep PRELOAD_SF_LDS; only the split-K workspace specialization uses the
# semantically equivalent non-preload implementation (the same geometry as
# local kid 10).
_bmm_flatmm_local[77].workspace_preload_sf = False


def _a8w8_mxscale_bmm_minterleave(bm, bn, bk, wg_per_cu, skip_scale_wait=False):
    t_m, t_n = (1, 2) if bm == 16 else (2, 1)
    inst = OpusGemmInstance(
        256, bm, bn, bk, t_m, t_n, 16, 16, 128, 16, 16, 4,
        1, 128, 128, "a8w8_mxscale_bmm_minterleave", ["fp32_t"], wg_per_cu,
    )
    inst.name_root = "opus_bmm"
    inst.skip_scale_wait = skip_scale_wait
    return inst


_bmm_minterleave_local = {
    20: _a8w8_mxscale_bmm_minterleave(128, 128, 128, 1, False),
    21: _a8w8_mxscale_bmm_minterleave(128, 128, 128, 1, True),
}


def _a8w8_mxscale_bmm_spec(tag, bm, bn, bk, wg_per_cu, **flags):
    t_m, t_n = (1, 2) if bm == 16 else (2, 1)
    inst = OpusGemmInstance(
        256, bm, bn, bk, t_m, t_n, 16, 16, 128, 16, 16, 4,
        1, 128, 128, tag, ["fp32_t"], wg_per_cu,
        splitk_workspace_dtype=("fp32_t" if tag == "a8w8_mxscale_bmm_fused" else None),
    )
    inst.name_root = "opus_bmm"
    for key, value in flags.items():
        setattr(inst, key, value)
    return inst


_bmm_fused_local = {
    3: _a8w8_mxscale_bmm_spec("a8w8_mxscale_bmm_fused", 32, 128, 128, 2),
}

# pipeline (kids 14/15/151/152/16/17/22): BLOCK_SIZE 512, m{128,256}n{128,256}k128, dual
# bf16/fp32 traits (output dtype baked into the traits tuple), non-splitk scale
# kargs. One of the gemm_a8w8_scale_* kernels selected by flags. The wave
# layout (T_M/T_N/W_*) is derived inside opus_gemm_a8w8_scale_traits_gfx950 from
# BLOCK + <B_M,B_N,B_K>, so only B_M/B_N/B_K matter here (the T_M/T_N passed to
# OpusGemmInstance are cosmetic for this tag).
def _a8w8_mxscale_bmm_pipeline(**flags):
    inst = OpusGemmInstance(
        512, 256, 256, 128, 2, 1, 16, 16, 128, 16, 16, 4,
        1, 128, 128, "a8w8_mxscale_bmm_pipeline", ["fp32_t"], 1,
    )
    inst.name_root = "opus_bmm"
    for key, value in flags.items():
        setattr(inst, key, value)
    return inst


_bmm_pipeline_local = {
    14: _a8w8_mxscale_bmm_pipeline(B_M=128),
    15: _a8w8_mxscale_bmm_pipeline(),
    16: _a8w8_mxscale_bmm_pipeline(preload_sf_lds=True),
    # kid17 uses preloaded scales at the half-M tile.
    17: _a8w8_mxscale_bmm_pipeline(B_M=128, preload_sf_lds=True),
    # kid22 uses preloaded scales with the N tile halved.
    22: _a8w8_mxscale_bmm_pipeline(B_N=128, preload_sf_lds=True),
}


def _a8w8_mxscale_bmm_pipeline_bpreshuffle(**flags):
    """Preshuffled-weight variant of the quadrant-scheduled pipeline.

    The tile, 4x2 wave grid and LDS staging match kid158. The producer's
    B addressing consumes shuffle_weight(w, (16, 16))."""
    inst = OpusGemmInstance(
        512, 256, 256, 128, 2, 1, 16, 16, 128, 16, 16, 4, 1, 128, 128,
        "a8w8_mxscale_bmm_pipeline_bpreshuffle", ["fp32_t"], 1,
    )
    inst.name_root = "opus_bmm"
    for key, val in flags.items():
        setattr(inst, key, val)
    return inst


_bmm_pipeline_bpre_local = {
    # kid31: kid16 (preload_sf_lds) with a preshuffled B.
    31: _a8w8_mxscale_bmm_pipeline_bpreshuffle(preload_sf_lds=True),
}
# MX twin for the pipeline family. This family is where the large-M wins live --
# at g8/m32768 16 measures 2122 TFLOPS and 15 1493, against 1158 for the best
# flatmm kid -- so with no twin here every large-M 32 shape fell back to the
# flatmm 1076 and lost about half. The block size itself is not what costs that:
# the same kernel at 32 gives up only ~13% (76 1158 -> 1076 1004).
#
# 15 (no preload) comes first on purpose. The PRELOAD_SF_LDS variant's B-scale
# panel is sized one byte per thread, and GROUP_N=32 multiplies that by 16, so
# 16's twin needs the panel rebalanced as a separate step; 15 needs only the
# lane-addressed scale the traits already describe.
#
# 15's twin is kept even though it loses to the flatmm 1076: at GROUP_N=32 the
# half-tile spans four B scale groups, and those are rows of the scale matrix
# rather than neighbouring bytes, so its steady-state B fetch is four loads where
# the 128 kid needs one. Staging that panel in LDS is exactly what 16 does, so
# the twin that wins is 1016 and 1015 is the substrate it is built on.
_bmm_pipeline_local.update({
    15 + MX32_KID_STRIDE: _a8w8_mxscale_bmm_pipeline(GROUP_N=32, GROUP_K=32),
    16 + MX32_KID_STRIDE: _a8w8_mxscale_bmm_pipeline(
        preload_sf_lds=True, GROUP_N=32, GROUP_K=32
    ),
})
# 16 and its twin for K > 8192: both scale panels slide, so K is unbounded.
# Separate kids so 16's tuned footprint at K <= 8192 stays as it is.
_bmm_pipeline_local.update({
    154: _a8w8_mxscale_bmm_pipeline(preload_sf_lds=True, sf_long_k=True),
    154 + MX32_KID_STRIDE: _a8w8_mxscale_bmm_pipeline(
        preload_sf_lds=True, sf_long_k=True, GROUP_N=32, GROUP_K=32
    ),
})
# 1x32 pipeline twins use ids 2150-2156, after the flatmm twins. A GROUP_N=1
# B scale is B_N rows, as large as the A one: 2151-2153 preload A only and
# read B per lane from global; 2154-2156 slide a B panel with the A window.
_bmm_pipeline_local.update({
    2150: _a8w8_mxscale_bmm_pipeline(GROUP_N=1, GROUP_K=32),
    2151: _a8w8_mxscale_bmm_pipeline(preload_sfa_lds=True, GROUP_N=1, GROUP_K=32),
    2152: _a8w8_mxscale_bmm_pipeline(
        B_M=128, preload_sfa_lds=True, GROUP_N=1, GROUP_K=32
    ),
    2153: _a8w8_mxscale_bmm_pipeline(
        B_N=128, preload_sfa_lds=True, GROUP_N=1, GROUP_K=32
    ),
    2154: _a8w8_mxscale_bmm_pipeline(preload_sf_lds=True, GROUP_N=1, GROUP_K=32),
    2155: _a8w8_mxscale_bmm_pipeline(
        B_M=128, preload_sf_lds=True, GROUP_N=1, GROUP_K=32
    ),
    2156: _a8w8_mxscale_bmm_pipeline(
        B_N=128, preload_sf_lds=True, GROUP_N=1, GROUP_K=32
    ),
})
_bmm_mouter_local = {
    5: _a8w8_mxscale_bmm_spec("a8w8_mxscale_bmm_mouter", 128, 128, 128, 1),
    12: _a8w8_mxscale_bmm_spec(
        "a8w8_mxscale_bmm_mouter", 128, 128, 128, 1, skip_scale_wait=True
    ),
}
_bmm_mouter_tunable_local = {
    18: _a8w8_mxscale_bmm_spec("a8w8_mxscale_bmm_mouter_tunable", 128, 128, 128, 1),
    19: _a8w8_mxscale_bmm_spec(
        "a8w8_mxscale_bmm_mouter_tunable", 128, 128, 128, 1,
        skip_scale_wait=True,
    ),
}
_bmm_wave8n2_local = {
    6: _a8w8_mxscale_bmm_spec("a8w8_mxscale_bmm_wave8n2", 128, 128, 128, 1),
}
_BMM_WAVE4M2_TILES = {
    7: (False, False),
    11: (True, False),
    13: (True, True),
}
_bmm_wave4m2_local = {
    kid: _a8w8_mxscale_bmm_spec(
        "a8w8_mxscale_bmm_wave4m2_selfload", 128, 128, 128, 1,
        skip_scale_wait=skip, pack_scale_on_demand=pack,
    )
    for kid, (skip, pack) in _BMM_WAVE4M2_TILES.items()
}


# All name-keyed a8w8_mxscale BMM kernel families (gfx950-only). Kept as a tuple
# of the per-family kid-keyed dicts -- NOT merged into one dict, because int kids
# repeat across families and are deduped downstream by launcher NAME (see
# gen_instances.py). Single source of truth for both consumers there: the codegen
# kdict merge and the BMM int-kid tune-lookup emitter.
# Kids that read their scales in a layout the quantiser has to produce -- the
# shuffle_scale words (with or without the LDS panel) and the host M-packed A
# panel. Nothing upstream emits those layouts yet, and no tuned row uses these
# kids, so they stay defined but are not built; set this to True to put all
# of them back into the catalogue, the codegen and the tuner.
BMM_BUILD_RELAID_SCALE_KIDS = False


def _relaid_scale(inst):
    return bool(inst.shuffle_scale or getattr(inst, "sf_shuf_in_lds", False)
                or inst.mpack_sfa)


def _bmm_kernel_table(kernels):
    return {
        kid: inst
        for kid, inst in kernels.items()
        if BMM_BUILD_RELAID_SCALE_KIDS or not _relaid_scale(inst)
    }


a8w8_mxscale_bmm_flatmm_splitk_kernels_list = _bmm_kernel_table(_bmm_flatmm_local)
a8w8_mxscale_bmm_bpreshuffle_bdirect_kernels_list = _bmm_kernel_table(_bmm_bpre_bdirect_local)
a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen_kernels_list = _bmm_kernel_table(_bmm_bpre_bdirect_tilen_local)
a8w8_mxscale_bmm_bpreshuffle_blds_kernels_list = _bmm_kernel_table(_bmm_bpre_blds_local)
a8w8_mxscale_bmm_bpreshuffle_allwave_kernels_list = _bmm_kernel_table(_bmm_bpre_allwave_local)
a8w8_mxscale_bmm_bpreshuffle_wave8n4_kernels_list = _bmm_kernel_table(_bmm_bpre_wave8n4_local)
a8w8_mxscale_bmm_bpreshuffle_wavetm1_kernels_list = _bmm_kernel_table(_bmm_bpre_wavetm1_local)
a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds_kernels_list = _bmm_kernel_table(
    _bmm_bpre_wavetm1_blds_local
)
a8w8_mxscale_bmm_bpreshuffle_wave1_kernels_list = _bmm_kernel_table(_bmm_bpre_wave1_local)
a8w8_mxscale_bmm_pipeline_bpreshuffle_kernels_list = _bmm_kernel_table(_bmm_pipeline_bpre_local)
a8w8_mxscale_bmm_fused_kernels_list = _bmm_kernel_table(_bmm_fused_local)
a8w8_mxscale_bmm_minterleave_kernels_list = _bmm_kernel_table(_bmm_minterleave_local)
a8w8_mxscale_bmm_mouter_kernels_list = _bmm_kernel_table(_bmm_mouter_local)
a8w8_mxscale_bmm_mouter_tunable_kernels_list = _bmm_kernel_table(
    _bmm_mouter_tunable_local
)
a8w8_mxscale_bmm_pipeline_kernels_list = _bmm_kernel_table(_bmm_pipeline_local)
a8w8_mxscale_bmm_wave8n2_kernels_list = _bmm_kernel_table(_bmm_wave8n2_local)
a8w8_mxscale_bmm_wave4m2_selfload_kernels_list = _bmm_kernel_table(
    _bmm_wave4m2_local
)


def _a8w8_mxscale_bmm_bpreshuffle_compact(
    bm, bn, bk, wm, wn, nb, nt, early_b, row_b=False
):
    return OpusGemmInstance(
        wm * wn * 64,
        bm,
        bn,
        bk,
        wm,
        wn,
        16,
        16,
        128,
        16,
        16,
        4,
        1,
        128,
        128,
        "a8w8_mxscale_bmm_compact" if row_b else "a8w8_mxscale_bmm_bpreshuffle_compact",
        ["fp32_t"],
        WG_PER_CU=1,
        cachectl_a=0,
        cachectl_b=2 if nt else 0,
        num_slots=nb,
        early_b=early_b,
        name_root="opus_bmm",
        max_m=2047,
    )


# Explicit local ids keep existing tuned CSVs stable when adding configurations.
# Arguments: BM, BN, BK, WM, WN, LDS slots, non-temporal B, early B prefetch.
_BMM_COMPACT_ARGS = {
    125: (64, 64, 256, 2, 2, 4, True, False),
    126: (96, 64, 256, 2, 2, 3, False, False),
    127: (64, 64, 256, 4, 2, 4, True, False),
    128: (192, 128, 128, 2, 4, 3, False, False),
    129: (256, 128, 128, 4, 2, 3, True, False),
    130: (192, 128, 128, 2, 4, 3, False, True),
    131: (256, 128, 128, 4, 2, 3, True, True),
    132: (16, 32, 512, 1, 2, 3, False, False),
    133: (32, 32, 512, 2, 2, 2, False, False),
    134: (16, 64, 512, 1, 4, 2, False, False),
    135: (16, 64, 256, 1, 4, 3, False, False),
    136: (32, 64, 256, 2, 2, 3, False, False),
    137: (64, 32, 256, 2, 2, 3, False, False),
    138: (64, 64, 128, 2, 2, 3, False, False),
    139: (128, 128, 128, 2, 2, 2, False, False),
}
a8w8_mxscale_bmm_bpreshuffle_compact_kernels_list = _bmm_kernel_table(
    {
        kid: _a8w8_mxscale_bmm_bpreshuffle_compact(*args)
        for kid, args in _BMM_COMPACT_ARGS.items()
    }
)


# Row-major B twins of the compact tiles: same schedule, B staged through LDS
# like A. Local ids 145-153 mirror 125-131, 138, 139.
_BMM_COMPACT_ROW_B_TWINS = {
    145: 125, 146: 126, 147: 127, 148: 128, 149: 129,
    150: 130, 151: 131, 152: 138, 153: 139,
}
a8w8_mxscale_bmm_compact_kernels_list = _bmm_kernel_table(
    {
        local: _a8w8_mxscale_bmm_bpreshuffle_compact(
            *_BMM_COMPACT_ARGS[mirror], row_b=True
        )
        for local, mirror in _BMM_COMPACT_ROW_B_TWINS.items()
    }
)


a8w8_mxscale_bmm_kernel_lists = (
    a8w8_mxscale_bmm_bpreshuffle_compact_kernels_list,
    a8w8_mxscale_bmm_compact_kernels_list,
    a8w8_mxscale_bmm_flatmm_splitk_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_bdirect_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_blds_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_allwave_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_wave8n4_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_wavetm1_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds_kernels_list,
    a8w8_mxscale_bmm_bpreshuffle_wave1_kernels_list,
    a8w8_mxscale_bmm_fused_kernels_list,
    a8w8_mxscale_bmm_minterleave_kernels_list,
    a8w8_mxscale_bmm_mouter_kernels_list,
    a8w8_mxscale_bmm_mouter_tunable_kernels_list,
    a8w8_mxscale_bmm_pipeline_kernels_list,
    a8w8_mxscale_bmm_pipeline_bpreshuffle_kernels_list,
    a8w8_mxscale_bmm_wave8n2_kernels_list,
    a8w8_mxscale_bmm_wave4m2_selfload_kernels_list,
)


a8w8_kernels_list = {
    0: OpusGemmInstance(512, 256, 256, 128, 2, 4, 16, 16, 128, 16, 16, 4, 0, 0, 0, "a8w8", ["fp32_t"]),
}

a16w16_kernels_list = {
    # -- MFMA 16x16x32, T_N=2, BS=256 (2-block/CU capable) --
    # disabled: _a16w16(256, 128, 128, 32,  2, 16, 16, 32),  # disabled: intermittent accuracy (suspected compiler issue with VGPR=104/AGPR=64)
    0:  _a16w16(256, 128, 256, 32,  2, 16, 16, 32),
    1:  _a16w16(256, 256, 128, 32,  2, 16, 16, 32),
    # -- MFMA 16x16x32, T_N=4, BS=512 (1-block/CU) --
    2:  _a16w16(512, 128, 128, 64,  4, 16, 16, 32),
    3:  _a16w16(512, 256, 128, 64,  4, 16, 16, 32),
    4:  _a16w16(512, 128, 256, 64,  4, 16, 16, 32),
    5:  _a16w16(512, 256, 256, 64,  4, 16, 16, 32),  # existing / current default
}

# Removed a16w16_flatmm non-splitk: Rationale: the non-splitk a16w16_flatmm
# pipeline has two latent correctness b...
a16w16_flatmm_kernels_list = {}

# 11 splitk tiles mirroring gcnasm/opus_fmm/flatmm_a16w16_4wave_wasp_splitk.cc -t 0..10 dispatch
# exactly: * 8 WG_PER_CU=2 tiles (...
a16w16_flatmm_splitk_kernels_list = {
    # WG_PER_CU=2, cc tile 0..7
    6: _a16w16_flatmm_splitk( 64,  64,  64, 2),   # cc tile 0: M>=128 sweet spot (default)
    7: _a16w16_flatmm_splitk( 32,  32,  64, 2),   # cc tile 1
    8: _a16w16_flatmm_splitk( 32,  32, 128, 2),   # cc tile 2
    9: _a16w16_flatmm_splitk( 32,  64,  64, 2),   # cc tile 3
    10: _a16w16_flatmm_splitk( 32, 128,  64, 2),   # cc tile 4
    11: _a16w16_flatmm_splitk( 64,  32,  64, 2),   # cc tile 5
    12: _a16w16_flatmm_splitk( 64,  32, 128, 2),   # cc tile 6: recommended for medium M
    13: _a16w16_flatmm_splitk(128,  32,  64, 2),   # cc tile 7
    # WG_PER_CU=1, cc tile 8..10 (160 KB/wg LDS; zero VGPR spill only)
    14: _a16w16_flatmm_splitk( 64,  64, 128, 1),   # cc tile 8: deep K, high compute/load ratio
    15: _a16w16_flatmm_splitk(256,  32,  64, 1),   # cc tile 9: very tall, narrow N
    16: _a16w16_flatmm_splitk( 32, 256,  64, 1),   # cc tile 10: very wide, narrow M
    # Tile coverage extension (kids 17..29): B_M=96 OR B_N=96 lanes for shapes whose M or N is a
    # multiple of 96.
    17: _a16w16_flatmm_splitk( 32,  96,  64, 1),   # pfk=9, VGPR=176/512, AGPR=24
    18: _a16w16_flatmm_splitk( 32,  96,  64, 2),   # pfk=4, VGPR=176/256, AGPR=24
    19: _a16w16_flatmm_splitk( 32,  96, 128, 1),   # pfk=4, VGPR=288/512, AGPR=24
    20: _a16w16_flatmm_splitk( 64,  96,  64, 1),   # pfk=7, VGPR=192/512, AGPR=48
    21: _a16w16_flatmm_splitk( 64,  96,  64, 2),   # pfk=3, VGPR=192/256, AGPR=48
    22: _a16w16_flatmm_splitk( 64,  96, 128, 1),   # pfk=3, VGPR=320/512, AGPR=48
    23: _a16w16_flatmm_splitk( 96,  32,  64, 1),   # pfk=9, VGPR=144/512, AGPR=24
    24: _a16w16_flatmm_splitk( 96,  32,  64, 2),   # pfk=4, VGPR=144/256, AGPR=24
    25: _a16w16_flatmm_splitk( 96,  32, 128, 1),   # pfk=4, VGPR=224/512, AGPR=24
    26: _a16w16_flatmm_splitk( 96,  64,  64, 1),   # pfk=7, VGPR=176/512, AGPR=48
    27: _a16w16_flatmm_splitk( 96,  64,  64, 2),   # pfk=3, VGPR=176/256, AGPR=48
    28: _a16w16_flatmm_splitk( 96,  64, 128, 1),   # pfk=3, VGPR=288/512, AGPR=48
    29: _a16w16_flatmm_splitk( 96,  96,  64, 2),   # pfk=3, VGPR=208/256, AGPR=72  (81% VGPR -- watch)
}

# non-OOB variants: kid + 46, same tile but HAS_OOB=false.
a16w16_kernels_list_nooob = {
    kid + 46: _a16w16(
        inst.BLOCK_SIZE, inst.B_M, inst.B_N, inst.B_K,
        inst.T_N, inst.W_M, inst.W_N, inst.W_K, has_oob=False,
        cachectl_a=inst.cachectl_a, cachectl_b=inst.cachectl_b,
    )
    for kid, inst in a16w16_kernels_list.items()
}

# CPOL variants for a16w16: 3 policies per kid, tuner picks best per shape.
# Explicit local OOB/nooob ranges keep the cache policies disjoint.
_CACHECTL_CONFIGS = [
    # (oob_offset, nooob_offset, cachectl_a, cachectl_b, tag)
    (97, 103, 1, 17, "Mheavy"),
    (140, 109, 17, 1, "Nheavy"),
    (146, 152, 0, 0, "balanced"),
]
a16w16_kernels_list_cpol = {}
for offset, _nooob_offset, ca, cb, _tag in _CACHECTL_CONFIGS:
    for kid, inst in a16w16_kernels_list.items():
        new_inst = _a16w16(
            inst.BLOCK_SIZE, inst.B_M, inst.B_N, inst.B_K,
            inst.T_N, inst.W_M, inst.W_N, inst.W_K,
        )
        new_inst.cachectl_a = ca
        new_inst.cachectl_b = cb
        a16w16_kernels_list_cpol[kid + offset] = new_inst

a16w16_kernels_list_cpol_nooob = {}
for _oob_offset, offset, ca, cb, _tag in _CACHECTL_CONFIGS:
    for kid, inst in a16w16_kernels_list.items():
        new_inst = _a16w16(
            inst.BLOCK_SIZE, inst.B_M, inst.B_N, inst.B_K,
            inst.T_N, inst.W_M, inst.W_N, inst.W_K, has_oob=False,
        )
        new_inst.cachectl_a = ca
        new_inst.cachectl_b = cb
        a16w16_kernels_list_cpol_nooob[kid + offset] = new_inst

a16w16_flatmm_splitk_kernels_list_nooob = {
    kid + 46: _a16w16_flatmm_splitk(
        inst.B_M, inst.B_N, inst.B_K, inst.WG_PER_CU, has_oob=False,
    )
    for kid, inst in a16w16_flatmm_splitk_kernels_list.items()
}

# -- a16w16 persistent (M-outer + N-fast XCD swizzle) ---------------------- Pipeline:
# csrc/opus_gemm/include/gfx950/opus_gemm_pi...


def _a16w16_persistent(bm, bn, bk, has_oob=True,
                       cachectl_a=0, cachectl_b=17):
    vec = 16 // 2  # VEC_A = VEC_B = 8 for bf16
    inst = OpusGemmInstance(
        512,         # BLOCK_SIZE
        bm, bn, bk,  # BLOCK
        2, 4,        # T_M, T_N
        16, 16, 32,  # W_M, W_N, W_K  (MFMA 16x16x32)
        vec, vec, 4, # VEC
        0, 0, 0,     # GROUP (unused for persistent)
        "a16w16_persistent",
        ["bf16_t", "fp32_t"],
        has_oob=has_oob,
    )
    inst.cachectl_a = cachectl_a
    inst.cachectl_b = cachectl_b
    return inst


# 4-tile sweep, all B_K=64.
_PERSISTENT_TILES = [
    # (B_M, B_N, B_K)
    (256, 256, 64),  # tile 0: mouter default; 32Kx2Kx7K best 1208 TFLOPS
    (128, 256, 64),  # tile 1: narrow M
    (256, 128, 64),  # tile 2: narrow N
    (128, 128, 64),  # tile 3: small
]

# Legacy (300..303): cachectl == (0, 17).
a16w16_persistent_kernels_list = {
    30 + i: _a16w16_persistent(bm, bn, bk)
    for i, (bm, bn, bk) in enumerate(_PERSISTENT_TILES)
}

# Cpol variants (304..315): 3 groups x 4 tiles, mirroring _CACHECTL_CONFIGS but with a single
# compact base offset per cpol group.
_PERSISTENT_CPOL_GROUPS = [
    # (base_kid, cachectl_a, cachectl_b)
    (34, 1, 17),   # Mheavy
    (38, 17, 1),   # Nheavy
    (42, 0, 0),    # balanced
]
a16w16_persistent_kernels_list_cpol = {}
for _base, _ca, _cb in _PERSISTENT_CPOL_GROUPS:
    for i, (bm, bn, bk) in enumerate(_PERSISTENT_TILES):
        a16w16_persistent_kernels_list_cpol[_base + i] = _a16w16_persistent(
            bm, bn, bk, cachectl_a=_ca, cachectl_b=_cb
        )

# Nooob mirrors at +1000 for both legacy (1300..1303) and cpol (1304..1315).
# Explicit cachectl inheritance keeps name() consistent with parents.
a16w16_persistent_kernels_list_nooob = {
    kid + 46: _a16w16_persistent(
        inst.B_M, inst.B_N, inst.B_K, has_oob=False,
        cachectl_a=inst.cachectl_a, cachectl_b=inst.cachectl_b,
    )
    for kid, inst in a16w16_persistent_kernels_list.items()
}
a16w16_persistent_kernels_list_cpol_nooob = {
    kid + 46: _a16w16_persistent(
        inst.B_M, inst.B_N, inst.B_K, has_oob=False,
        cachectl_a=inst.cachectl_a, cachectl_b=inst.cachectl_b,
    )
    for kid, inst in a16w16_persistent_kernels_list_cpol.items()
}

# -- a16w16 mono-tile (single-MMA-per-K-iter, 8 waves) ---------------------
#
# Pipeline:
#   csrc/opus_gemm/include/gfx950/opus_gemm_pipeline_a16w16_mono_tile_gfx950.cuh
# Traits:
#   csrc/opus_gemm/include/gfx950/opus_gemm_traits_a16w16_gfx950.cuh
#   :: opus_gemm_a16w16_mono_tile_traits_gfx950
#
# Locks: BLOCK_SIZE=512, T_M=2, T_N=4, T_K=1, W_M=W_N=16, W_K=32 (MFMA
# 16x16x32 BF16), VEC=8. Single v_c accumulator over the full B_M x B_N
# tile per K iter (no quad-subtile, no split barrier). Intrinsically
# non-OOB (launcher enforces M%B_M==N%B_N==0; the K tail is masked in-kernel)
# and HAS_BIAS=false
# (launcher rejects non-empty bias up front). No splitK.
#
# B_M <= 192 hard cap. The 7 tiles below were picked to cover
# (M-bucket x N-bucket) combinations not already served well by the
# persistent / splitk families.


def _a16w16_mono_tile(bm, bn, bk):
    vec = 16 // 2  # VEC_A = VEC_B = 8 for bf16
    return OpusGemmInstance(
        512,         # BLOCK_SIZE (8 waves * 64)
        bm, bn, bk,  # BLOCK
        2, 4,        # T_M, T_N
        16, 16, 32,  # W_M, W_N, W_K  (MFMA 16x16x32)
        vec, vec, vec,  # VEC_A=VEC_B=VEC_C=8
        0, 0, 0,     # GROUP (unused)
        "a16w16_mono_tile",
        ["bf16_t", "fp32_t"],
        has_oob=False,
    )


# 1 mono-tile tiles, local kids 92..96.
#
# B_K=128 tiles (e.g. (64,256,128), (128,128,128)) are intentionally
# excluded: the pipeline uses 2x smem_a + 3x smem_b (A double-buffered,
# B triple-buffered as r0/r1/w), which pushes those tiles to 165-231 KiB
# of LDS -- over gfx950's 160 KiB budget. Re-enable only after the
# pipeline drops B to two slots.
_MONO_TILE_TILES = [
    # (B_M, B_N, B_K)
    (192, 256, 64),   # 92
    (128, 256, 64),   # 93
    (192, 128, 64),   # 94
    (128, 128, 64),   # 95
    ( 64, 128, 64),   # 96
]
a16w16_mono_tile_kernels_list = {
    92 + i: _a16w16_mono_tile(bm, bn, bk)
    for i, (bm, bn, bk) in enumerate(_MONO_TILE_TILES)
}

# -- 4g_safe variants (offset +5000) ---------------------------------------
#
# Per-WG-tight buffer-resource sizing pipelines that handle tensors whose
# full extent exceeds 4 GiB without buffer_inst num_records wrap. Same
# Traits / kargs as their legacy siblings; only the pipeline header and
# kernel symbol differ. See
#   csrc/opus_gemm/include/gfx950/opus_gemm_pipeline_a16w16_4g_safe_gfx950.cuh
#   csrc/opus_gemm/include/gfx950/opus_gemm_pipeline_a16w16_persistent_4g_safe_gfx950.cuh
#   csrc/opus_gemm/include/gfx950/opus_gemm_pipeline_a16w16_mono_tile_4g_safe_gfx950.cuh
#
# Offset choice: +5000 is reserved for legacy 4g_safe variants; cpol variants
# use explicit disjoint offsets rather than an unconditional +1000 mirror.
# 4g_safe kids carry HAS_OOB
# from their parent (M/N tail is absorbed by the per-WG BR num_records, so
# the per-thread predicate is structurally a no-op for valid in-tile threads;
# we still emit both has_oob variants for consistency with the legacy axis).


def _make_4g_safe(inst: "OpusGemmInstance") -> "OpusGemmInstance":
    """Clone an OpusGemmInstance with is_4g_safe=True; everything else
    (kernel_tag, traits, kargs, BLOCK/B_*/T_*/W_*/VEC_*, cachectl, has_oob)
    is inherited verbatim. The codegen dispatch in gen_instances.py reads
    is_4g_safe to pick the 4g_safe pipeline header + kernel symbol."""
    from dataclasses import replace
    return replace(inst, is_4g_safe=True)


a16w16_kernels_list_4g_safe = {
    115 + i: _make_4g_safe(inst)
    for i, inst in enumerate(a16w16_kernels_list.values())
}
a16w16_kernels_list_4g_safe_nooob = {
    125 + i: _make_4g_safe(inst)
    for i, inst in enumerate(a16w16_kernels_list_nooob.values())
}
a16w16_persistent_kernels_list_4g_safe = {
    121 + i: _make_4g_safe(inst)
    for i, inst in enumerate(a16w16_persistent_kernels_list.values())
}
a16w16_persistent_kernels_list_4g_safe_nooob = {
    131 + i: _make_4g_safe(inst)
    for i, inst in enumerate(a16w16_persistent_kernels_list_nooob.values())
}
a16w16_mono_tile_kernels_list_4g_safe = {
    135 + i: _make_4g_safe(inst)
    for i, inst in enumerate(a16w16_mono_tile_kernels_list.values())
}


# -- gfx942 kernel lists ------------------------------------------------

# Split-K launch policy is consumed by both the Python Torch-workspace planner
# and the generated host launcher.  Keep it beside the canonical instances so
# the two sides cannot silently drift and disagree about workspace capacity.
GFX942_MAX_AUTO_SPLIT_K = 16
GFX942_MIN_ITERS_PER_SPLIT = 2
GFX942_QUAD_MFMA32_SPLITK_TAG = "a16w16_quad_mfma32_kbuf1_sk"
GFX942_EVEN_LOOP_SPLITK_TAGS = frozenset(
    {
        "a16w16_kbuf2v_sk",
        "a16w16_kbuf2v_bk128_sk",
        GFX942_QUAD_MFMA32_SPLITK_TAG,
    }
)

# gfx942 bf16-workspace launchers can use the exact-N row-block reducer only
# for these output widths.  Keep the *set* here beside the instance source so
# runtime selection, tuning, and codegen can consume one value.  The detailed
# (VEC, N_VEC, ROWS_PER_BLOCK) reduce configurations remain codegen-owned.
GFX942_BF16WS_EXACT_N = frozenset({64, 128, 256, 384, 512, 1024, 2048})


def _a16w16_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """Factory for gfx942 a16w16 kbuf1-large-tile kid instances (local kid 0,
    MFMA 16x16x16). Same algorithm family as kbuf1 (4-phase, 2 barriers/iter)
    but with a larger tile + BS=512 + inline LDS-staged epilogue.
    """
    vec = 16 // 2  # bf16
    return OpusGemmInstance(
        bs, bm, bn, bk,
        2, tn,            # T_M, T_N
        wm, wn, wk,       # MFMA
        vec, vec, 4,      # VEC
        0, 0, 0,          # GROUP (unused)
        "a16w16_kbuf1_large_tile",
        ["fp32_t", "bf16_t"],
        arch_prefix="gfx942",
    )


def _a16w16_quad_mfma32_gfx942(bs, bm, bn, bk, tm, tn, wm, wn, wk):
    """gfx942 quad MFMA32 path."""
    vec = 16 // 2  # bf16
    return OpusGemmInstance(
        bs, bm, bn, bk,
        tm, tn,
        wm, wn, wk,
        vec, vec, 4,
        0, 0, 0,
        "a16w16_quad_mfma32_kbuf1",
        ["bf16_t"],
        arch_prefix="gfx942",
    )


def _a16w16_quad_mfma32_sk_bf16ws_gfx942(bs, bm, bn, bk, tm, tn, wm, wn, wk, group_m=0):
    """gfx942 quad MFMA32 splitK path with bf16 workspace."""
    vec = 16 // 2  # bf16
    inst = OpusGemmInstance(
        bs, bm, bn, bk,
        tm, tn,
        wm, wn, wk,
        vec, vec, 4,
        group_m, 0, 0,
        "a16w16_quad_mfma32_kbuf1_sk",
        ["fp32_t"],
        arch_prefix="gfx942",
    )
    inst.splitk_workspace_dtype = "bf16_t"
    return inst


def _a16w16_splitk_tag_gfx942(bs, bm, bn, bk, tn, wm, wn, wk, tag):
    """Factory for gfx942 splitK kids that write fp32 workspace + reduce."""
    vec = 16 // 2  # bf16
    return OpusGemmInstance(
        bs, bm, bn, bk,
        2, tn,
        wm, wn, wk,
        vec, vec, 4,
        0, 0, 0,
        tag,
        ["fp32_t"],
        arch_prefix="gfx942",
        splitk_workspace_dtype="fp32_t",
    )


def _a16w16_kbuf1_sk_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """SplitK 4-phase split-barrier, E_M>=2 OK."""
    return _a16w16_splitk_tag_gfx942(
        bs, bm, bn, bk, tn, wm, wn, wk, "a16w16_kbuf1_sk"
    )


def _with_bf16_splitk_workspace(inst, name_tag):
    """Variant marker: same splitK pipeline, bf16 workspace + generated name tag."""
    inst.name_tag = name_tag
    inst.splitk_workspace_dtype = "bf16_t"
    return inst


def _a16w16_kbuf1_sk_bf16ws_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """SplitK 4-phase split-barrier with bf16 workspace."""
    inst = _a16w16_kbuf1_sk_gfx942(bs, bm, bn, bk, tn, wm, wn, wk)
    return _with_bf16_splitk_workspace(inst, "splitk_legacy_bf16ws")


def _a16w16_kbuf2v_bk128_sk_bf16ws_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """SplitK P1 B_K=128 with bf16 workspace."""
    inst = _a16w16_kbuf2v_bk128_sk_gfx942(bs, bm, bn, bk, tn, wm, wn, wk)
    return _with_bf16_splitk_workspace(inst, "splitk_p1_bk128_bf16ws")


# gfx942 P1-family non-splitK factories (siblings of corresponding splitK kids).
def _a16w16_p1_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """Non-splitK P1 (K-dbuf depth=2 + V-dbuf), sibling of 10201."""
    vec = 16 // 2  # bf16
    return OpusGemmInstance(
        bs, bm, bn, bk, 2, tn, wm, wn, wk, vec, vec, 4, 0, 0, 0,
        "a16w16_kbuf2v", ["bf16_t"], arch_prefix="gfx942",
    )


def _a16w16_kbuf2v_bk128_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """Non-splitK P1 + B_K=128 sub-K decomp, sibling of 10203."""
    vec = 16 // 2
    return OpusGemmInstance(
        bs, bm, bn, bk, 2, tn, wm, wn, wk, vec, vec, 4, 0, 0, 0,
        "a16w16_kbuf2v_bk128", ["bf16_t"], arch_prefix="gfx942",
    )


def _a16w16_kbuf2v_sk_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """SplitK P1 (K-dbuf depth=2 + V-dbuf), fp32 workspace + reduce."""
    vec = 16 // 2
    return OpusGemmInstance(
        bs, bm, bn, bk, 2, tn, wm, wn, wk, vec, vec, 4, 0, 0, 0,
        "a16w16_kbuf2v_sk", ["fp32_t"], arch_prefix="gfx942",
        splitk_workspace_dtype="fp32_t",
    )


def _a16w16_kbuf2v_bk128_sk_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """SplitK P1 + B_K=128 sub-K decomp."""
    vec = 16 // 2
    return OpusGemmInstance(
        bs, bm, bn, bk, 2, tn, wm, wn, wk, vec, vec, 4, 0, 0, 0,
        "a16w16_kbuf2v_bk128_sk", ["fp32_t"], arch_prefix="gfx942",
        splitk_workspace_dtype="fp32_t",
    )


def _a16w16_wave_k_coop_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """Wave-K-cooperative small-M/N kid; tn partitions waves over N."""
    vec = 16 // 2
    return OpusGemmInstance(
        bs, bm, bn, bk, 1, tn, wm, wn, wk, vec, vec, 4, 0, 0, 0,
        "a16w16_wave_k_coop", ["bf16_t"], arch_prefix="gfx942",
    )


def _a16w16_wave_k_coop_accum_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """Wave-K-cooperative splitK atomic accumulate path."""
    vec = 16 // 2
    return OpusGemmInstance(
        bs, bm, bn, bk, 1, tn, wm, wn, wk, vec, vec, 4, 0, 0, 0,
        "a16w16_wave_k_coop_accum", ["bf16_t"], arch_prefix="gfx942",
    )


def _a16w16_em3en4_lds1_pgr2_sk_gfx942(bs, bm, bn, bk, tn, wm, wn, wk):
    """SplitK EM3EN4: host 128x96, device 96x128 LDSB1."""
    vec = 16 // 2
    return OpusGemmInstance(
        bs, bm, bn, bk, 2, tn, wm, wn, wk, vec, vec, 4, 0, 0, 0,
        "a16w16_em3en4_lds1_pgr2_sk", ["fp32_t"], arch_prefix="gfx942",
        splitk_workspace_dtype="fp32_t",
    )


def _a8w8_blockscale_bpreshuffle_singlebuf_gfx942(
    bs,
    bm,
    bn,
    bk,
    tm,
    tn,
    wm,
    wn,
    wk,
    vec=8,
):
    """Single-K-buffer gfx942 A8W8 blockscale bpreshuffle tune path."""
    name_tag = "a8w8_bs_bpreshuf_sb_tailm_v16" if vec == 16 else "a8w8_bs_bpreshuf_sb_tailm"
    return OpusGemmInstance(
        bs, bm, bn, bk,
        tm, tn,
        wm, wn, wk,
        vec, vec, 4,
        1, 128, 128,
        "a8w8_blockscale_bpreshuffle_singlebuf",
        ["bf16_t"],
        name_tag=name_tag,
        arch_prefix="gfx942",
        has_oob=True,
    )


# gfx942 kid registry -- per-family flat maps.

gfx942_nosplit_kernels_list = {
    0: _a16w16_gfx942        (512, 128, 128,  64,    4, 16, 16, 16),   # kbuf1_large_tile (4-phase, big tile)
    1: _a16w16_p1_gfx942     (256,  64,  64,  64,    2, 16, 16, 16),   # P1 depth=2 sibling of 10201
    2: _a16w16_kbuf2v_bk128_gfx942(256, 64,  64, 128,    2, 16, 16, 16),   # P1 B_K=128 sibling of 10203
    3: _a16w16_quad_mfma32_gfx942(256, 256, 256, 32, 2, 2, 32, 32, 8), # quad MFMA32 pipeline
    12: _a16w16_wave_k_coop_gfx942(512, 16, 16, 64,    1, 16, 16, 16),  # wave-K-coop 16x16, T_K=8
    13: _a16w16_wave_k_coop_gfx942(512, 16, 32, 32,    1, 16, 16, 16),  # WKC 16x32, B_K=32
    14: _a16w16_wave_k_coop_gfx942(512, 32, 16, 64,    1, 16, 16, 16),  # WKC 32x16, aliased partial
    15: _a16w16_wave_k_coop_gfx942(256, 32, 32, 64,    1, 16, 16, 16),  # WKC 32x32, T_K=4
    16: _a16w16_wave_k_coop_gfx942(512, 16, 32, 64,    1, 16, 16, 16),  # WKC 16x32, B_K=64
    17: _a16w16_wave_k_coop_accum_gfx942(256, 16, 16, 64, 1, 16, 16, 16),  # WKC 16x16 split8 atomic accumulate
    18: _a16w16_wave_k_coop_accum_gfx942(512, 16, 32, 32, 1, 16, 16, 16),  # WKC 16x32 split8 atomic accumulate
    19: _a16w16_wave_k_coop_accum_gfx942(512, 32, 16, 64, 1, 16, 16, 16),  # WKC 32x16 split8 atomic accumulate
    20: _a16w16_wave_k_coop_accum_gfx942(256, 32, 32, 64, 1, 16, 16, 16),  # WKC 32x32 split8 atomic accumulate
    21: _a16w16_wave_k_coop_accum_gfx942(256, 64, 16, 64, 1, 16, 16, 16),  # WKC 64x16 split8 atomic accumulate
}

gfx942_splitk_kernels_list = {
    4: _a16w16_kbuf1_sk_gfx942      (512, 128, 128,  64,    4, 16, 16, 16),                # legacy 4-phase large tile
    5: _a16w16_kbuf2v_sk_gfx942     (256,  64,  64,  64,    2, 16, 16, 16),                # P1 depth=2 + V-dbuf
    6: _a16w16_kbuf2v_bk128_sk_gfx942(256, 64,  64, 128,    2, 16, 16, 16),                # P1 B_K=128 sub-K decomp
    7: _a16w16_em3en4_lds1_pgr2_sk_gfx942 (256, 128,  96, 128,    2, 16, 16, 16),                # EM3EN4 LDS1/PGR2 hipb-orientation (host 128M x 96N)
    8: _a16w16_kbuf1_sk_gfx942      (512,  64, 128,  64,    4, 16, 16, 16),                # legacy 4-phase M64 x N128
    9: _a16w16_kbuf1_sk_bf16ws_gfx942(512, 128, 128,  64,    4, 16, 16, 16),                # legacy 4-phase large tile + bf16 workspace
    10: _a16w16_kbuf2v_bk128_sk_bf16ws_gfx942(256, 64,  64, 128,    2, 16, 16, 16),           # P1 B_K=128 + bf16 workspace
    11: _a16w16_quad_mfma32_sk_bf16ws_gfx942(256, 256, 256, 32, 2, 2, 32, 32, 8, group_m=6),  # 3 bf16 splitK sibling, group-M=6
}

gfx942_a8w8_kernels_list = {
    0: _a8w8_blockscale_bpreshuffle_singlebuf_gfx942(
        512, 128, 128, 128, 4, 2, 16, 16, 32, vec=16),
}
# NOTE: 10402 (a16w16_naive_64x64) was removed -- 32.85us never matched WKC's
# 11.88us on tuned shapes (bf16_tuned_ge...

gfx942_kernels_list = {
    **gfx942_nosplit_kernels_list,
    **gfx942_splitk_kernels_list,
}

# -- gfx1250 kernel lists ----------------------------------------------------
# Both #4246 families are represented: two-stage
# cluster/TDM kids and fused in-cluster-reduce kids.


def _a16w16_cluster_tdm_splitk_ws_gfx1250(bm, bn, bk, layout, num_slots=3, wg_per_cu=2):
    """Factory for the gfx1250 a16w16 cluster/TDM split-K (workspace + reduce) kid.

    Locked geometry from the kernel base
    (demon_gcn/wmma_opus_rdna4/gemm_a16w16_cluster_tdm_splitk_reduce_4wave.cc):
    BLOCK_SIZE=128 (4 waves x 32 = 2 producer + 2 consumer), MFMA 16x16x32,
    NO-CLUSTER (one WG per B_M x B_N tile). The main kernel WMMA-accumulates in
    fp32 and casts each split's partial into the exact kid's typed workspace; a
    separate reduce kernel sums the split slices in fp32, folds bias, and casts
    to the Y dtype. The two-stage families keep partials in fp32 workspace. The
    output_dtypes = ["fp32_t"] token selects the existing host launch-dispatch
    specialization; Y bf16/fp32 remains a runtime decision in the reducer.

    layout: "tileN" (consumers split N; B_N>=32) -> T_M=1, T_N=2;
            "tileM" (consumers split M; B_M>=32) -> T_M=2, T_N=1.
    """
    vec = 16 // 2  # bf16 -> VEC_A = VEC_B = 8
    t_m, t_n = (2, 1) if layout == "tileM" else (1, 2)
    return OpusGemmInstance(
        128,            # BLOCK_SIZE (4 waves x 32 lanes)
        bm, bn, bk,
        t_m, t_n,       # T_M, T_N (encodes the consumer tiling layout)
        16, 16, 32,     # MFMA 16x16x32
        vec, vec, 8,    # VEC_A, VEC_B, VEC_C
        0, 0, 0,        # GROUP (unused)
        "a16w16_cluster_tdm_splitk_ws",
        ["fp32_t"],
        arch_prefix="gfx1250",
        splitk_workspace_dtype="fp32_t",
        # The separate reducer places one logical row in each grid.y block.
        max_m=65535,
        ctdm_layout=layout,
        num_slots=num_slots,
        wg_per_cu=wg_per_cu,
    )


def _ctdm_pick_configs(bm, bn, bk):
    """Resource-feasible (P, wg_per_cu) configs for a gfx1250 cluster_tdm tile.

    Hardware prerequisites (gfx1250, per CU):
      * Direct-copy TDM budget: 256 256-byte requests per SIMD-pair (A and B sit
        on separate pairs). The per-TDM (one B_K slot) request count is
            req = rows * B_K * 2 / 256        (rows = B_M for A, B_N for B)
        2 WG/CU share a pair UNCONTROLLED -> each operand must be < 128; a single
        WG must be < 256. (req == 256 deadlocks the TDM engine -- the original
        32x256x128 hang.)
      * LDS: 320 KB / CU. LDS(P) = P * (B_M + B_N) * (B_K + 8) * 2 bytes.
        2 WG/CU need LDS(P) <= 160 KB; 1 WG/CU needs <= 320 KB.
      * VGPR (1024/SIMD, 512/wave at 2 WG/CU) is not the binding constraint for
        the current tiles and is left to the compiler.

    Returns a list of (num_slots P, wg_per_cu) for P in {3, 2}, picking the max
    feasible wg per P. Empty if the tile cannot run at any P (req >= 256).
    """
    rpr = bk // 128                       # 256B-req rows-multiplier (B_K/128)
    req_a = bm * rpr                       # per-TDM A request count
    req_b = bn * rpr                       # per-TDM B request count
    pitch = bk + 8                         # bf16 padded row pitch
    out = []
    # Prefetch depth P in {3, 2}: the run-ahead producer supports both (lower P
    # = lower LDS, can enable 2 WG/CU when P=3 LDS > 160 KB).
    for P in (3, 2):
        lds = P * (bm + bn) * pitch * 2
        if lds > 320 * 1024:
            continue                       # won't fit even 1 WG/CU
        if req_a < 128 and req_b < 128 and lds <= 160 * 1024:
            out.append((P, 2))             # 2 WG/CU safe
        elif req_a < 256 and req_b < 256:
            out.append((P, 1))             # force 1 WG/CU (LDS-pad in traits)
        # else: req >= 256 on some operand -> not runnable at this P
    return out


# Initial tile set seeded from the feasible no-cluster sweep
# (demon_gcn/wmma_opus_rdna4/instances_full_nocluster_feasible.csv), curated to
# the gfx1250 untuned shapes (small M / large N / large K).
#
# SCOPE (on-hardware validated, see op_tests/test_opus_gfx1250_ws.py -- 156/156):
# both the small-M tileN tiles and the fully generalized M/N tiles are wired:
#   * tileN: B_M==16, B_N>=32 (kExpN = B_N/32; N-wave-split + register-expand).
#   * tileM: B_M>=32 (kExpM = B_M/32) with any B_N (kExpN = B_N/16).
# Two earlier generalization bugs have been FIXED (2026-06):
#   (a) kExpM>1 && kExpN>1 -> NaN at the software-pipeline tail (per-split
#       k_steps%3==2): the sched_group_barrier DS/WMMA counts were hard-coded
#       for the kExpM==kExpN==1 base; now scaled by the register expansion in
#       the traits header (kSchedDsCount / kSchedWmmaCount).
#   (b) tileN with kExpN>1 (B_N>32, kTileN=2) -> wrong values: the B-read
#       N-decomposition order (make_layout_rb_ctdm) disagreed with the C-store
#       order; B now mirrors A (kExpN outer, kTileN=wave_n inner).
# Candidate tiles (B_M, B_N, B_K, layout). Each is expanded across its
# resource-feasible (P, wg_per_cu) configs by _ctdm_pick_configs(); tiles whose
# per-TDM request count hits the 256 direct-copy limit on some operand (e.g.
# 32x256x128, 32x128x256) yield no config and are dropped automatically.
_GFX1250_CTDM_TILES = [
    # -- ORIGINAL 11 tiles: KEEP THIS ORDER (indices 0..10) -- tuned CSVs and
    #    the Python heuristic reference the stable kids derived from these
    #    indices. Do NOT reorder/insert.
    # tileN family (B_M=16)
    (16, 32, 128, "tileN"),
    (16, 32, 256, "tileN"),
    (16, 32, 512, "tileN"),
    (16, 64, 128, "tileN"),
    (16, 128, 128, "tileN"),
    # tileM family (B_M>=32)
    (32, 32, 128, "tileM"),
    (32, 64, 128, "tileM"),
    (32, 128, 128, "tileM"),
    (32, 64, 256, "tileM"),
    (64, 16, 128, "tileM"),
    (64, 64, 128, "tileM"),
    # -- APPENDED (idx 11+): the remaining no-spill tiles from the offline
    #    LDS/VGPR sweep, so the plain (no-cluster) pipeline covers the same tile
    #    set as the clusterlaunch sweep. Layout: B_M==16 -> tileN else tileM.
    #    _ctdm_pick_configs() still drops any tile whose per-TDM direct-copy
    #    request hits the 256-request limit (those deadlock the no-cluster TDM
    #    engine -- they remain available only via the multicast clusterlaunch
    #    variant).
    (16, 64, 256, "tileN"),
    (16, 128, 256, "tileN"),
    (16, 256, 128, "tileN"),
    (32, 32, 256, "tileM"),
    (32, 128, 256, "tileM"),
    (32, 256, 128, "tileM"),
    (64, 32, 128, "tileM"),
    (64, 32, 256, "tileM"),
    (64, 64, 256, "tileM"),
    (64, 128, 128, "tileM"),
    (64, 128, 256, "tileM"),
    (64, 256, 128, "tileM"),
    (128, 32, 128, "tileM"),
    (128, 32, 256, "tileM"),
    (128, 64, 128, "tileM"),
    (128, 64, 256, "tileM"),
    (128, 128, 128, "tileM"),
]

# Kid numbering is stable for tuned CSVs and the Python heuristic:
#   plain (no-cluster) local kids start at 0, ONE P=3 kid per tile (P=2 is
#   dropped -- unvalidated). Tiles the picker rejects (>=256-request TDM
#   direct-copy, now FIXED) fall back to P=3, 1 WG/CU so every no-spill tile still
#   emits a plain kid (LDS(P=3) <= 320 KB for this set).
#
# The consumer kExpN stability guard (previously _GFX1250_MAX_KEXPN=8) is removed.
gfx1250_kernels_list = {}
GFX1250_PLAIN_KID_OF = {}  # (B_M,B_N,B_K) -> kid (P=3; tuner + Python heuristic)
_GFX1250_KID_BASE = 0
_p_kid = _GFX1250_KID_BASE
for _bm, _bn, _bk, _layout in _GFX1250_CTDM_TILES:
    # P=3 only (P=2 kids removed -- not validated); fall back to (P=3, 1 WG/CU)
    # for the high-request tiles the picker drops.
    _cfgs = [c for c in _ctdm_pick_configs(_bm, _bn, _bk) if c[0] == 3] or [(3, 1)]
    for _P, _wg in _cfgs:
        gfx1250_kernels_list[_p_kid] = _a16w16_cluster_tdm_splitk_ws_gfx1250(
            _bm, _bn, _bk, _layout, num_slots=_P, wg_per_cu=_wg
        )
        GFX1250_PLAIN_KID_OF[(_bm, _bn, _bk)] = _p_kid
        _p_kid += 1

GFX1250_BASE_KIDS = frozenset(gfx1250_kernels_list.keys())


# -- gfx1250 CLUSTER-LAUNCH (multicast) variant ------------------------------
# Same 4-wave TDM split-K + typed workspace + reduce kernel, but launched as a
# (cluster_wg_m x cluster_wg_n x 1) workgroup CLUSTER: peers co-reside and share
# A/B TDM loads via CLUSTER_LOAD_ASYNC multicast (named-barrier producer/consumer
# handshake, same as the plain base). The host launcher rounds the grid up to the
# cluster dims; surplus workgroups take the pipeline's uniform tile_oob exit.
# Logical workspace strides use the unrounded tile counts.
def _a16w16_clusterlaunch_tdm_splitk_ws_gfx1250(
    bm, bn, bk, layout, cwm, cwn, num_slots=3, wg_per_cu=2
):
    from dataclasses import replace

    inst = _a16w16_cluster_tdm_splitk_ws_gfx1250(
        bm, bn, bk, layout, num_slots=num_slots, wg_per_cu=wg_per_cu
    )
    return replace(
        inst,
        kernel_tag="a16w16_clusterlaunch_tdm_splitk_ws",
        cluster_wg_m=cwm,
        cluster_wg_n=cwn,
    )


# Full clusterlaunch sweep = {no-spill tile} x {valid cluster dim}.
#
# Tiles: the LDS/VGPR-no-spill (B_M, B_N, B_K, wg_per_cu) set from the offline
# sweep (all P=3). wg_per_cu per tile = 2 WG/CU when the P=3 LDS <= 160 KB AND
# VGPR <= 512 (both 2-WG-co-residency limits hold), else 1 WG/CU. Layout follows
# the base rule: B_M==16 -> tileN (consumers split N), B_M>=32 -> tileM.
#   #  B_M  B_N  B_K  LDS(KB)  VGPR  -> wg
#   (see the agent-provided table; wg derived as above)
_GFX1250_CLUSTERLAUNCH_TILES = [
    # B_M=16 (tileN)
    (16, 32, 128, 2), (16, 32, 256, 2), (16, 64, 128, 2), (16, 64, 256, 2),
    (16, 128, 128, 2), (16, 128, 256, 1), (16, 256, 128, 1),
    # B_M=32 (tileM)
    (32, 32, 128, 2), (32, 32, 256, 2), (32, 64, 128, 2), (32, 64, 256, 2),
    (32, 128, 128, 2), (32, 128, 256, 1), (32, 256, 128, 1),
    # B_M=64 (tileM)
    (64, 32, 128, 2), (64, 32, 256, 2), (64, 64, 128, 2), (64, 64, 256, 1),
    (64, 128, 128, 2), (64, 128, 256, 1), (64, 256, 128, 1),
    # B_M=128 (tileM)
    (128, 32, 128, 2), (128, 32, 256, 1), (128, 64, 128, 2), (128, 64, 256, 1),
    (128, 128, 128, 1),
]
_GFX1250_CLUSTERLAUNCH_P = 3            # all tiles use prefetch depth P=3
# Clusterlaunch local kids follow the plain table.
_GFX1250_CLUSTERLAUNCH_KID_BASE = _p_kid
_GFX1250_MAX_MULTICAST_WG = 5          # TDM multicast fan-out limit (WGs per group)


def _gfx1250_valid_cluster_dims():
    """Valid (cwm, cwn) cluster dims, shared across all clusterlaunch tiles.

    Constraints:
      * cwm in 1..4, cwn in 1..5 (the requested sweep range).
      * Each side <= 5: TDM multicast fans out to at most 5 WGs (A shared by the
        cwn column peers, B by the cwm row peers).
      * cwm*cwn <= 16: the per-cluster workgroup_mask is 16-bit (also drops the
        cwn==5 & cwm==4 corner -> "cwn==5 => cwm<=3").
      * exclude (1,1): a degenerate 1-WG cluster has no multicast peers (self
        mask) and hangs at runtime.
    """
    dims = []
    for cwn in range(1, 6):       # cwn = 1..5
        for cwm in range(1, 5):   # cwm = 1..4
            if cwm == 1 and cwn == 1:
                continue
            if cwm > _GFX1250_MAX_MULTICAST_WG or cwn > _GFX1250_MAX_MULTICAST_WG:
                continue
            if cwm * cwn > 16:
                continue
            dims.append((cwm, cwn))
    return dims


# Deterministic local numbering over (tile outer, then
# cluster dim (cwn outer, cwm inner)). The kExpN stability guard has been removed, so ALL 26
# no-spill tiles are expanded (incl. B_N=256 tileM -> kExpN=16). The multicast
# clusterlaunch path is not bound by the no-cluster 256-request TDM limit, so no
# per-TDM request drop is applied here.
gfx1250_clusterlaunch_kernels_list = {}
GFX1250_CLUSTERLAUNCH_KID_OF = {}   # (B_M,B_N,B_K,cwm,cwn) -> kid (for tuner)
_cl_kid = _GFX1250_CLUSTERLAUNCH_KID_BASE
for _bm, _bn, _bk, _wg in _GFX1250_CLUSTERLAUNCH_TILES:
    _layout = "tileN" if _bm == 16 else "tileM"
    for _cwm, _cwn in _gfx1250_valid_cluster_dims():
        gfx1250_clusterlaunch_kernels_list[_cl_kid] = (
            _a16w16_clusterlaunch_tdm_splitk_ws_gfx1250(
                _bm, _bn, _bk, _layout, _cwm, _cwn,
                num_slots=_GFX1250_CLUSTERLAUNCH_P, wg_per_cu=_wg,
            )
        )
        GFX1250_CLUSTERLAUNCH_KID_OF[(_bm, _bn, _bk, _cwm, _cwn)] = _cl_kid
        _cl_kid += 1

GFX1250_CLUSTERLAUNCH_KIDS = frozenset(gfx1250_clusterlaunch_kernels_list.keys())


# -- gfx1250 FUSED single-kernel split-K -------------------------------
# The first SplitK-1 WGs publish typed partial tiles to caller-owned storage;
# the last WG consumes those tiles after the cluster barrier and writes Y in
# the same kernel. There is no separate reduce launch, but this remains an
# external-workspace family. Workspace is tile-major:
#   [num_tiles_m, num_tiles_n, SplitK-1, B_M, B_N]
# SplitK and the N-peer count are compile-time properties of each exact kid.
#
# The final #4246 decision leaves this family unregistered until its pipeline
# is fixed. The factory, emitter, and device source remain available, but no kid
# is visible to exact dispatch/capability queries.
def _a16w16_splitk_fuse_gfx1250(
    bm,
    bn,
    bk,
    layout,
    split_k,
    n_cluster,
    ws_dtype="bf16_t",
    num_slots=3,
    wg_per_cu=2,
):
    from dataclasses import replace

    inst = _a16w16_cluster_tdm_splitk_ws_gfx1250(
        bm, bn, bk, layout, num_slots=num_slots, wg_per_cu=wg_per_cu
    )
    return replace(
        inst,
        kernel_tag="a16w16_clusterlaunch_tdm_splitk_fuse",
        # The <fp32_t> host token selects the workspace dispatch ABI. The
        # fused launcher chooses the real bf16/fp32 Y type at runtime.
        output_dtypes=["fp32_t"],
        splitk_workspace_dtype=ws_dtype,
        # This family reduces in-kernel, without the separate grid.y launch.
        max_m=None,
        fuse_split_k=split_k,
        # Historical #4246 field name; physically this is an N-peer count.
        fuse_m_cluster=n_cluster,
    )


GFX1250_SPLITK_FUSE_ENABLED = False

gfx1250_splitk_fuse_kernels_list = {}
GFX1250_SPLITK_FUSE_KID_OF = {}

# The bounded LDS ring used by the fused reducer must fit inside the traits'
# shared allocation. These constants mirror the fused pipeline.
_FUSE_REDUCE_RING = 3
_FUSE_NUM_SLOTS = 3


def _fuse_ring_lds_ok(bm, bn, bk, wg, ws_bytes):
    pitch = bk + 8
    seg_ab = _FUSE_NUM_SLOTS * (bm + bn) * pitch * 2
    lds_total = (
        160 * 1024 + 1024 if wg == 1 and seg_ab <= 160 * 1024 else seg_ab
    )
    return _FUSE_REDUCE_RING * bm * bn * ws_bytes <= lds_total


# BF16 storage covers SplitK 2..15; the conservative FP32 family covers 2..8.
# Cluster dims are (SplitK, n_cluster, 1), so SplitK*n_cluster must fit the
# 16-WG cluster budget and each axis stays within its hardware limit.
_FUSE_WS_SWEEP = (("bf16_t", 2, 15), ("fp32_t", 4, 8))
_FUSE_MAX_NCLUSTER = 5


# -- gfx1250 symmetric 4-wave compute, pre-compiled .co ---------------------
# JSON is the single source of truth shared by the offline image builder and
# this host-launcher registry. The device kernels need compiler facilities not
# available in the release JIT toolchain, so gen_instances emits host launchers
# only and loads the matching image at runtime.
CO_KERNELS_JSON = os.path.join(
    os.path.dirname(__file__), "gen_co", "co_kernels_gfx1250.json"
)
# gfx950 a4w4 bpreshuffle .co kernels: own JSON, images in gen_co/<A4W4_BPRESHUFFLE_CO_DIR>/.
A4W4_BPRESHUFFLE_CO_JSON = os.path.join(
    os.path.dirname(__file__), "gen_co", "co_kernels_gfx950_a4w4_bpreshuffle.json"
)
A4W4_BPRESHUFFLE_CO_DIR = "gfx950/a4w4_bpreshuffle"
# The same kids built for fp16 output: <name>_fp16.co next to <name>.co.
A4W4_BPRESHUFFLE_FP16_SUFFIX = "_fp16"
# gfx950 a4w4 (layout="plain") .co kernels: own JSON, images in gen_co/<A4W4_CO_DIR>/.
A4W4_CO_JSON = os.path.join(
    os.path.dirname(__file__), "gen_co", "co_kernels_gfx950_a4w4.json"
)
A4W4_CO_DIR = "gfx950/a4w4"
# Device source of those images, relative to include/ (the stub build_co.py
# compiles includes it; codegen's PIPELINE_HEADER_MAP names it for the tag).
A4W4_CO_PIPELINE_HEADER = "gfx950/opus_gemm_pipeline_a4w4_mxfp4_nt_gfx950.cuh"

_CXX_COMMENT_OR_LITERAL = re.compile(
    r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'""", re.DOTALL
)
_QUOTED_INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def co_source_sha256(header):
    """sha256 of a pipeline's device source: ``header`` (relative to include/) and
    every header it includes by quotes, with comments and whitespace removed so
    that only a code change alters it. The <opus/...> headers are not covered.
    build_co.py records it in build_info.json; op_tests/test_gemm_a4w4.py
    recomputes it, so images older than their headers fail the test.
    """
    import hashlib
    import posixpath  # the relative paths are hashed: "/" on every host, not os.sep

    include = os.path.join(os.path.dirname(os.path.abspath(__file__)), "include")
    texts, todo = {}, [posixpath.normpath(header)]
    while todo:
        rel = todo.pop()
        if rel in texts:
            continue
        with open(os.path.join(include, rel)) as f:
            text = f.read()
        for name in _QUOTED_INCLUDE.findall(text):
            # Quoted includes resolve next to the including file, then in include/.
            beside = posixpath.normpath(posixpath.join(posixpath.dirname(rel), name))
            todo.append(
                beside if os.path.exists(os.path.join(include, beside)) else name
            )
        code = _CXX_COMMENT_OR_LITERAL.sub(
            lambda m: " " if m.group(0).startswith("/") else m.group(0), text
        )
        texts[rel] = "".join(code.split())
    digest = hashlib.sha256()
    for rel in sorted(texts):
        digest.update(f"{rel}\0{texts[rel]}\0".encode())
    return digest.hexdigest()

_CO_DTYPE_BYTES = {
    "bf16_t": 2,
    "fp16_t": 2,
    "fp32_t": 4,
    "fp8_t": 1,
    "bf8_t": 1,
}


def _co_instance_from_json(arch, entry):
    """Convert one JSON record to the exact host/device CO configuration."""
    tag = entry["tag"]
    bm, bn, bk = entry["tile"]
    cwm, cwn = entry["cluster"]
    lb_threads, lb_waves = entry["launch_bounds"]
    dtypes = entry["dtypes"]
    assert lb_threads == entry["block_size"], (
        f"co kid {entry['kid']}: launch_bounds[0]={lb_threads} must equal "
        f"block_size={entry['block_size']}"
    )
    vec_a = 16 // _CO_DTYPE_BYTES[dtypes["a"]]
    vec_b = 16 // _CO_DTYPE_BYTES[dtypes["b"]]
    return OpusGemmInstance(
        entry["block_size"],
        bm,
        bn,
        bk,
        4,
        1,
        16,
        16,
        32,
        vec_a,
        vec_b,
        8,
        0,
        0,
        0,
        tag,
        [dtypes["c"]],
        arch_prefix=arch,
        num_slots=entry["num_slots"],
        cluster_wg_m=cwm,
        cluster_wg_n=cwn,
        co_num_vgpr=entry.get("num_vgpr", 0),
        co_min_waves_per_eu=lb_waves,
        co_device_flags=tuple(entry.get("device_flags", ())),
        co_variant=entry.get("variant", ""),
        co_dtypes=(dtypes["a"], dtypes["b"], dtypes["c"], dtypes["acc"]),
        co_wave_layout=tuple(entry.get("wave_layout", (4, 1))),
    )


def _validate_co_instance(kid, instance):
    """Validate the runtime contract baked into one pre-built image."""
    if instance.arch_prefix != "gfx1250":
        raise ValueError(
            f"CO kid {kid} must target gfx1250, got {instance.arch_prefix!r}"
        )
    if instance.output_dtypes != ["bf16_t"]:
        raise ValueError(f"CO kid {kid} must expose BF16 output only")
    if instance.co_dtypes != (
        "bf16_t",
        "bf16_t",
        "bf16_t",
        "fp32_t",
    ):
        raise ValueError(f"CO kid {kid} has unsupported dtype contract")
    if instance.splitk_workspace_dtype is not None:
        raise ValueError(f"CO kid {kid} must not declare workspace storage")


def _a4w4_co_instance_from_json(arch, entry):
    """Convert one gfx950 a4w4 JSON record to its host-launcher instance."""
    bm, bn, bk = entry["tile"]
    t_m, t_n = entry["wave_layout"]
    lb_threads, lb_waves = entry["launch_bounds"]
    assert lb_threads == entry["block_size"], (
        f"co kid {entry['kid']}: launch_bounds[0]={lb_threads} must equal "
        f"block_size={entry['block_size']}"
    )
    assert entry.get("variant", "") in _A4W4_CO_MODE_OF_TAG[entry["tag"]], entry
    return OpusGemmInstance(
        entry["block_size"],
        bm,
        bn,
        bk,
        t_m,
        t_n,
        16,
        16,
        128,
        16,
        16,
        4,
        1,
        1,
        32,
        entry["tag"],
        ["bf16_t"],
        arch_prefix=arch,
        co_min_waves_per_eu=lb_waves,
        co_device_flags=tuple(entry.get("device_flags", ())),
        co_variant=entry.get("variant", ""),
        co_wave_layout=(t_m, t_n),
    )


# a4w4_mxfp4_nt_bpreshuffle_co variant -> traits MODE (0 persistent, 1 one tile per block,
# 2 split-K).
A4W4_BPRESHUFFLE_CO_MODE = {"": 0, "np": 1, "sk": 2}


def a4w4_bpreshuffle_co_traits_args(instance):
    """``opus_mxfp4_nt_bpreshuffle_traits`` arguments of one a4w4 CO kid (B_M, B_N, MODE)."""
    mode = A4W4_BPRESHUFFLE_CO_MODE[instance.co_variant]
    return f"{instance.B_M}, {instance.B_N}, {mode}"


# a4w4_mxfp4_nt_co variant -> traits MODE (0 persistent, 1 one tile
# per block); "nob" is the persistent kernel without M/N boundary handling.
A4W4_CO_MODE = {"": 0, "np": 1, "nob": 0}


def a4w4_co_traits_args(instance):
    """``opus_mxfp4_nt_traits`` arguments of one a4w4 CO kid (B_M, B_N, MODE, BOUNDARY)."""
    boundary = "false" if instance.co_variant == "nob" else "true"
    mode = A4W4_CO_MODE[instance.co_variant]
    return f"{instance.B_M}, {instance.B_N}, {mode}, {boundary}"


_A4W4_CO_MODE_OF_TAG = {
    **{tag: A4W4_CO_MODE for tag in _A4W4_CO_TAGS},
    **{tag: A4W4_BPRESHUFFLE_CO_MODE for tag in _A4W4_BPRESHUFFLE_CO_TAGS},
}
# Image directory (under gen_co/) of each gfx950 a4w4 .co kernel tag.
_A4W4_CO_DIR_OF_TAG = {
    **{tag: A4W4_CO_DIR for tag in _A4W4_CO_TAGS},
    **{tag: A4W4_BPRESHUFFLE_CO_DIR for tag in _A4W4_BPRESHUFFLE_CO_TAGS},
}

_CO_FAMILY_TAGS = {
    "gfx1250": _A16W16_CO_TAGS,
    "gfx950": _A4W4_CO_TAGS | _A4W4_BPRESHUFFLE_CO_TAGS,
}


def co_image_path(path, instance):
    """Return the pre-built image corresponding to an instance JSON file."""
    sub = _A4W4_CO_DIR_OF_TAG.get(instance.kernel_tag, instance.arch_prefix)
    return os.path.join(os.path.dirname(path), sub, f"{instance.name}.co")


def _load_co_kernels(path, require_image=True, arch="gfx1250"):
    """Load one arch's pre-built CO instances, safely dropping records with no image."""
    if not os.path.exists(path):
        return {}

    import json

    with open(path) as stream:
        document = json.load(stream)

    instances = {}
    seen_names = {}
    missing = []
    for entry_arch, entries in document.items():
        if entry_arch != arch:
            continue
        for entry in entries:
            kid = entry["kid"]
            tag = entry["tag"]
            if tag not in _CO_FAMILY_TAGS[arch]:
                raise ValueError(f"unsupported CO kernel tag {tag!r} for kid {kid}")
            if type(kid) is not int or kid < 0:
                raise ValueError(f"invalid local CO kid {kid}")
            assert kid not in instances, f"duplicate co kid {kid} in {path}"
            if arch == "gfx950":
                instance = _a4w4_co_instance_from_json(arch, entry)
            else:
                instance = _co_instance_from_json(arch, entry)
                _validate_co_instance(kid, instance)
            assert instance.name not in seen_names, (
                f"co kids {seen_names[instance.name]} and {kid} generate the same "
                f"symbol {instance.name!r}"
            )
            seen_names[instance.name] = kid
            if require_image and not os.path.exists(co_image_path(path, instance)):
                missing.append((kid, instance.name))
                continue
            instances[kid] = instance

    if missing:
        preview = ", ".join(f"{kid} ({name}.co)" for kid, name in missing[:5])
        suffix = f", ... and {len(missing) - 5} more" if len(missing) > 5 else ""
        print(
            f"[opus] {len(missing)} pre-compiled (.co) kid(s) dropped -- image "
            f"not found under {os.path.dirname(path)}: {preview}{suffix}. Build "
            "them with csrc/opus_gemm/gen_co/build_co.py.",
            file=sys.stderr,
        )
    return instances


gfx1250_4wave_co_kernels_list = {
    kid: instance
    for kid, instance in _load_co_kernels(CO_KERNELS_JSON).items()
    if instance.kernel_tag in _A16W16_CO_TAGS
}
# The offline builder must see declared records even before their images exist.
gfx1250_4wave_co_kernels_declared = {
    kid: instance
    for kid, instance in _load_co_kernels(
        CO_KERNELS_JSON, require_image=False
    ).items()
    if instance.kernel_tag in _A16W16_CO_TAGS
}

# -- gfx950 a8w8_mxfp8 / a8w8_mxfp8_bpreshuffle (MXFP8 x MXFP8, 1x32 e8m0) ----
# x_scale [M, K/32] / w_scale [N, K/32] row-major e8m0 and bf16 C in every
# layout; K % 256, or on the "np" / persistent kids K % 32 (the scales then carry
# the zeroed 1x32 groups of the last K tile pair, see aiter/ops/opus/gemm_op_a8w8.py).
#   a8w8_mxfp8 (plain): NT A [M, K], B [N, K]; NN B stored [K, N]; TT A stored
#     [K, M]; TN both.  A [K, M] needs M % 16, B [K, N] N % 16.
#   a8w8_mxfp8_bpreshuffle: NT, B = shuffle_weight([N, K], layout=(16, 16)) (aiter
#     gemm_a8w8_mxfp8_bpreshuffle).
# Both families have the same tiles / variants (co_kernels_gfx950_<family>.json;
# B_K 128), a8w8_mxfp8_bpreshuffle as kids 1-16, a8w8_mxfp8 as kids 100-116:
#   100: 256x256 one tile per block without M/N boundary handling ("nob"; a8w8_mxfp8 only);
#   1-6 / 101-106: one tile per block ("np"): 256x256, 256x128, 128x256, 128x128, 192x256, 256x192;
#   7-11 / 107-111: persistent, 12-16 / 112-116: split-K ("sk", fp32 partials summed by
#   splitk_reduce_kernel): 256x128, 128x256, 128x128, 192x256, 256x192 (no persistent /
#   split-K 256x256: register spills / out of registers) -- any M, N % 16.
# The images are built by gen_co/build_co.py --arch gfx950 --family <family>.
A8W8_MXFP8_CO_JSON = os.path.join(
    os.path.dirname(__file__), "gen_co", "co_kernels_gfx950_a8w8_mxfp8.json"
)
A8W8_MXFP8_BPRESHUFFLE_CO_JSON = os.path.join(
    os.path.dirname(__file__), "gen_co", "co_kernels_gfx950_a8w8_mxfp8_bpreshuffle.json"
)
# Image directories under gen_co/gfx950/ (opus_gfx950_co::co_kernel takes
# "<dir>/<name>.co").
A8W8_MXFP8_CO_DIR = "a8w8_mxfp8"
A8W8_MXFP8_BPRESHUFFLE_CO_DIR = "a8w8_mxfp8_bpreshuffle"
# sizeof(opus_gemm_mxfp8_kargs_gfx950): the .co kernel ABI build_co.py checks.
A8W8_MXFP8_KARGS_BYTES = 112


def a8w8_mxfp8_co_images(instance):
    """[(layout, symbol)] of the .co images of one a8w8_mxfp8(_bpreshuffle) kid."""
    if instance.kernel_tag in A8W8_MXFP8_BPRESHUFFLE_TAGS:
        return [("nt", instance.name)]
    return [(layout, f"{instance.name}_{layout}") for layout in A8W8_MXFP8_LAYOUTS]


def a8w8_mxfp8_overlap(instance):
    """Whether the kid's images overlap the last M / N tile (the plain "np"
    kids): M >= B_M / N >= B_N then needs no alignment."""
    return instance.kernel_tag in A8W8_MXFP8_TAGS and instance.co_variant == "np"


def a8w8_mxfp8_co_dir(instance):
    """Image directory under gen_co/gfx950/ of an a8w8_mxfp8(_bpreshuffle) kid."""
    if instance.kernel_tag in A8W8_MXFP8_BPRESHUFFLE_TAGS:
        return A8W8_MXFP8_BPRESHUFFLE_CO_DIR
    return A8W8_MXFP8_CO_DIR


def a8w8_mxfp8_co_traits_args(instance, layout):
    """opus_mxfp8_traits<B_M, B_N, A_T, B_T, MODE, BOUNDARY[, B_SHUF[, OVERLAP]]> arguments of one image."""
    # layout "nt" / "nn" / "tt" / "tn": A_T = A stored [K, M], B_T = B stored [K, N] ("n").
    a_t, b_t = str(layout[0] == "t").lower(), str(layout[1] == "n").lower()
    mode = A8W8_MXFP8_CO_MODE[instance.co_variant]
    boundary = "false" if instance.co_variant == "nob" else "true"
    if a8w8_mxfp8_overlap(instance):
        extra = ", false, true"
    elif instance.kernel_tag in A8W8_MXFP8_BPRESHUFFLE_TAGS:
        extra = ", true"
    else:
        extra = ""
    return f"{instance.B_M}, {instance.B_N}, {a_t}, {b_t}, {mode}, {boundary}{extra}"


def _load_a8w8_mxfp8_co_kernels(json_path, tags, require_image=True):
    """{local kid: OpusGemmInstance} of an a8w8_mxfp8(_bpreshuffle) JSON; with
    require_image, a kid missing any of its images is dropped (it could not launch)."""
    import json

    if not os.path.exists(json_path):
        return {}
    with open(json_path) as stream:
        entries = json.load(stream)["gfx950"]
    root = os.environ.get("OPUS_GEN_CO_DIR") or os.path.dirname(json_path)
    instances, missing = {}, []
    for entry in entries:
        kid = entry["kid"]
        assert type(kid) is int and kid >= 0 and kid not in instances, entry
        assert entry["tag"] in tags, entry
        assert entry.get("variant", "") in A8W8_MXFP8_CO_MODE, entry
        bm, bn, bk = entry["tile"]
        t_m, t_n = entry["wave_layout"]
        lb_threads, lb_waves = entry["launch_bounds"]
        assert lb_threads == entry["block_size"], entry
        instance = OpusGemmInstance(
            entry["block_size"], bm, bn, bk, t_m, t_n, 16, 16, 128, 16, 16, 4, 1, 1, 32,
            entry["tag"], ["bf16_t"], arch_prefix="gfx950",
            co_min_waves_per_eu=lb_waves,
            co_device_flags=tuple(entry.get("device_flags", ())),
            co_variant=entry.get("variant", ""),
            co_wave_layout=(t_m, t_n),
        )
        image_dir = os.path.join(root, "gfx950", a8w8_mxfp8_co_dir(instance))
        if require_image and not all(
            os.path.isfile(os.path.join(image_dir, f"{symbol}.co"))
            for _layout, symbol in a8w8_mxfp8_co_images(instance)
        ):
            missing.append(kid)
            continue
        instances[kid] = instance
    if missing:
        print(
            f"[opus] {os.path.basename(json_path)} kid(s) {missing} dropped -- images not "
            f"found under {image_dir}. Build them with "
            "csrc/opus_gemm/gen_co/build_co.py --arch gfx950 --family <family>.",
            file=sys.stderr,
        )
    return instances


a8w8_mxfp8_kernels_list = _load_a8w8_mxfp8_co_kernels(A8W8_MXFP8_CO_JSON, A8W8_MXFP8_TAGS)
a8w8_mxfp8_co_kernels_declared = _load_a8w8_mxfp8_co_kernels(
    A8W8_MXFP8_CO_JSON, A8W8_MXFP8_TAGS, require_image=False
)
a8w8_mxfp8_bpreshuffle_kernels_list = _load_a8w8_mxfp8_co_kernels(
    A8W8_MXFP8_BPRESHUFFLE_CO_JSON, A8W8_MXFP8_BPRESHUFFLE_TAGS
)
a8w8_mxfp8_bpreshuffle_co_kernels_declared = _load_a8w8_mxfp8_co_kernels(
    A8W8_MXFP8_BPRESHUFFLE_CO_JSON, A8W8_MXFP8_BPRESHUFFLE_TAGS, require_image=False
)


# -- gfx950 a4w4 (MXFP4 x MXFP4 NT, 1x32 e8m0 scales) ------------------------
# Inputs as aiter gemm_a4w4(bpreshuffle=True): A row-major fp4x2, B in the
# shuffle_weight(w, layout=(16, 16)) layout, scales in the e8m0_shuffle layout.
# Kids are local to the a4w4/gfx950/CU namespace:
#   0-5 persistent, 10-15 one tile per block, 21-25 split-K, 30 persistent
#   without M/N boundary handling: pre-compiled 2x2 pipeline (gen_co/gfx950/a4w4_bpreshuffle,
#   co_kernels_gfx950_a4w4_bpreshuffle.json), tiles indexed 256x256, 256x128, 128x256, 128x128,
#   192x256, 256x192;
#   410-416: 1x4 small-tile pipeline (JIT), see A4W4_BPRESHUFFLE_SMALL_CFGS.
a4w4_bpreshuffle_co_kernels_list = _load_co_kernels(A4W4_BPRESHUFFLE_CO_JSON, arch="gfx950")
a4w4_bpreshuffle_co_kernels_declared = _load_co_kernels(
    A4W4_BPRESHUFFLE_CO_JSON, require_image=False, arch="gfx950"
)
# A kid writes fp16 too when its fp16 image is present.
for _instance in a4w4_bpreshuffle_co_kernels_list.values():
    _image = os.path.splitext(co_image_path(A4W4_BPRESHUFFLE_CO_JSON, _instance))[0]
    if os.path.exists(f"{_image}{A4W4_BPRESHUFFLE_FP16_SUFFIX}.co"):
        _instance.output_dtypes.append("fp16_t")

# (B_M, B_N, D, KS): D = ring depth, KS = waves splitting K in the block.
A4W4_BPRESHUFFLE_SMALL_CFGS = {
    410: (32, 64, 6, 1),
    411: (32, 128, 3, 1),
    412: (32, 128, 4, 1),
    413: (64, 128, 4, 1),
    414: (16, 32, 4, 2),
    415: (16, 32, 4, 4),
    416: (16, 64, 4, 1),
}


def _a4w4_bpreshuffle_small(bm, bn, d, ks):
    return OpusGemmInstance(
        256, bm, bn, 256, 1, 4, 16, 16, 128, 16, 16, 4, 1, 1, 32,
        "a4w4_mxfp4_nt_bpreshuffle_small", ["bf16_t", "fp16_t"],
        arch_prefix="gfx950", name_tag=f"a4w4_mxfp4_nt_bpreshuffle_d{d}ks{ks}",
    )


a4w4_bpreshuffle_small_kernels_list = {
    kid: _a4w4_bpreshuffle_small(*cfg) for kid, cfg in A4W4_BPRESHUFFLE_SMALL_CFGS.items()
}
A4W4_BPRESHUFFLE_SMALL_CFG_OF = {
    a4w4_bpreshuffle_small_kernels_list[kid].name: cfg for kid, cfg in A4W4_BPRESHUFFLE_SMALL_CFGS.items()
}
assert not set(a4w4_bpreshuffle_co_kernels_declared) & set(a4w4_bpreshuffle_small_kernels_list)
a4w4_bpreshuffle_kernels_list = {
    **{
        kid: instance
        for kid, instance in a4w4_bpreshuffle_co_kernels_list.items()
        if instance.kernel_tag in A4W4_BPRESHUFFLE_TAGS
    },
    **a4w4_bpreshuffle_small_kernels_list,
}
# -- gfx950 a4w4 (MXFP4 x MXFP4 NT, 1x32 e8m0 scales) --------------
# Plain row-major inputs, the layout of Triton gemm_afp4wfp4: A [M, K/2] and
# B [N, K/2] fp4x2, scales [M, K/32] / [N, K/32] e8m0 (no shuffle_weight, no
# e8m0_shuffle, no padding). Kids are local to the a4w4/gfx950/CU
# namespace:
#   100-105 persistent, 110-115 one tile per block, 130 persistent without M/N
#   boundary handling: pre-compiled 2x2 pipeline (gen_co/gfx950/a4w4,
#   co_kernels_gfx950_a4w4.json), tiles indexed 256x256, 256x128, 128x256, 128x128,
#   192x256, 256x192;
#   500-504: 1x4 small-tile pipeline (JIT), see A4W4_SMALL_CFGS.
a4w4_co_kernels_list = _load_co_kernels(A4W4_CO_JSON, arch="gfx950")
a4w4_co_kernels_declared = _load_co_kernels(
    A4W4_CO_JSON, require_image=False, arch="gfx950"
)

# (B_M, B_N, D, KS): D = LDS ring depth, KS = waves splitting K in the block.
A4W4_SMALL_CFGS = {
    500: (16, 32, 4, 2),
    501: (32, 32, 4, 2),
    502: (32, 64, 4, 1),
    503: (64, 64, 4, 1),
    504: (64, 128, 4, 1),
}


def _a4w4_small(bm, bn, d, ks):
    return OpusGemmInstance(
        256, bm, bn, 256, 1, 4, 16, 16, 128, 16, 16, 4, 1, 1, 32,
        "a4w4_mxfp4_nt_small", ["bf16_t"],
        arch_prefix="gfx950", name_tag=f"a4w4_mxfp4_nt_rm_d{d}ks{ks}",
    )


a4w4_small_kernels_list = {
    kid: _a4w4_small(*cfg) for kid, cfg in A4W4_SMALL_CFGS.items()
}
A4W4_SMALL_CFG_OF = {
    a4w4_small_kernels_list[kid].name: cfg
    for kid, cfg in A4W4_SMALL_CFGS.items()
}
assert not set(a4w4_co_kernels_declared) & set(a4w4_small_kernels_list)
a4w4_kernels_list = {**a4w4_co_kernels_list, **a4w4_small_kernels_list}
assert not set(a4w4_co_kernels_declared) & set(a4w4_bpreshuffle_co_kernels_declared)
assert not set(a4w4_kernels_list) & set(a4w4_bpreshuffle_kernels_list)

GFX1250_SPLITK_FUSE_KID_BASE = max(
    (*gfx1250_kernels_list, *gfx1250_clusterlaunch_kernels_list,
     *gfx1250_4wave_co_kernels_declared), default=-1,
) + 1000
_sf_kid = GFX1250_SPLITK_FUSE_KID_BASE
_fuse_tiles_seen = set()
_fuse_tiles = _GFX1250_CLUSTERLAUNCH_TILES if GFX1250_SPLITK_FUSE_ENABLED else ()
for _bm, _bn, _bk, _wg in _fuse_tiles:
    if (_bm, _bn, _bk) in _fuse_tiles_seen:
        continue
    _fuse_tiles_seen.add((_bm, _bn, _bk))
    _layout = "tileN" if _bm == 16 else "tileM"
    for _ws, _ws_bytes, _sk_hi in _FUSE_WS_SWEEP:
        if not _fuse_ring_lds_ok(_bm, _bn, _bk, _wg, _ws_bytes):
            continue
        for _nc in range(1, _FUSE_MAX_NCLUSTER + 1):
            for _sk in range(2, _sk_hi + 1):
                if _sk * _nc > 16:
                    continue
                gfx1250_splitk_fuse_kernels_list[_sf_kid] = (
                    _a16w16_splitk_fuse_gfx1250(
                        _bm,
                        _bn,
                        _bk,
                        _layout,
                        split_k=_sk,
                        n_cluster=_nc,
                        ws_dtype=_ws,
                        wg_per_cu=_wg,
                    )
                )
                GFX1250_SPLITK_FUSE_KID_OF[
                    (_bm, _bn, _bk, _layout, _sk, _nc, _ws)
                ] = _sf_kid
                _sf_kid += 1

GFX1250_SPLITK_FUSE_KIDS = frozenset(gfx1250_splitk_fuse_kernels_list.keys())
assert bool(GFX1250_SPLITK_FUSE_KIDS) == GFX1250_SPLITK_FUSE_ENABLED

GFX1250_4WAVE_CO_KID_OF = {
    instance.name: kid for kid, instance in gfx1250_4wave_co_kernels_list.items()
}
GFX1250_4WAVE_CO_KIDS = frozenset(gfx1250_4wave_co_kernels_list)

_GFX1250_PRE_CO_KIDS = (
    frozenset(gfx1250_kernels_list)
    | frozenset(gfx1250_clusterlaunch_kernels_list)
    | GFX1250_SPLITK_FUSE_KIDS
)
assert not (GFX1250_4WAVE_CO_KIDS & _GFX1250_PRE_CO_KIDS), (
    "gfx1250 CO kids overlap an existing gfx1250 family"
)

# ---- gfx950 a16w16 4-wave family (pre-built .co device images) ----------
# gen_co/co_kernels_gfx950_a16w16.json lists the kids (kid, tag, tile). Each kid has
# one image per layout, gen_co/<A16W16_CO_DIR>/<name>_<nt|nn|tt|tn>.co, and direct kids one
# more for the TN layout adding into fp32 C, <name>_tn_f32_acc.co (built offline by
# gen_co/build_co.py --arch gfx950 --family a16w16); its launcher picks one from the tensor strides.
A16W16_CO_JSON = os.path.join(
    os.path.dirname(__file__), "gen_co", "co_kernels_gfx950_a16w16.json"
)
A16W16_CO_DIR = "gfx950/a16w16"
A16W16_4WAVE_LAYOUTS = ("nt", "nn", "tt", "tn")  # image index = A_T * 2 + B_T
# Layouts a direct kid is also built for with fp32 C, accumulated: C += the fp32 sums, without
# the rounding to bf16 (TN: a weight gradient added into an fp32 main_grad; into a zeroed C,
# the plain fp32 output). Image <layout>_f32_acc; their indices follow the layouts.
A16W16_4WAVE_FP32_LAYOUTS = ("tn",)
A16W16_4WAVE_FP32_SUFFIX = "_f32_acc"


def _a16w16_4wave_gfx950(tag, bm, bn):
    workspace = tag == "a16w16_4wave_ws"
    return OpusGemmInstance(
        256,
        bm,
        bn,
        64,
        2,
        2,
        16,
        16,
        32,
        8,
        8,
        4,
        0,
        0,
        0,
        tag,
        # The workspace launcher is the <fp32_t> host specialization of the
        # workspace ABI and writes bf16 Y only; the direct launcher writes bf16 Y
        # or (TN, the tn_f32_acc image) adds into fp32 Y.
        ["fp32_t"] if workspace else ["bf16_t", "fp32_t"],
        WG_PER_CU=1 if bm * bn > 128 * 128 else 2,
        arch_prefix="gfx950",
        # "splitk_" keeps the reduce-TU arch detection in gen_instances.py
        # (opus_gemm_<arch>_splitk_) working for the workspace kids.
        name_tag="splitk_4wave_ws" if workspace else "4wave",
        splitk_workspace_dtype="fp32_t" if workspace else None,
        # The reducer runs one grid.y block per output row, including batch.
        max_m=65535 if workspace else None,
    )


def a16w16_4wave_co_images(instance):
    """[(image, symbol)] of the images of one kid: the four layouts (bf16 C), then (direct kids)
    the fp32-C build of each of A16W16_4WAVE_FP32_LAYOUTS."""
    images = A16W16_4WAVE_LAYOUTS
    if instance.kernel_tag == "a16w16_4wave":
        images += tuple(
            layout + A16W16_4WAVE_FP32_SUFFIX for layout in A16W16_4WAVE_FP32_LAYOUTS
        )
    return [(image, f"{instance.name}_{image}") for image in images]


def _a16w16_4wave_images_present(instance) -> bool:
    # Same root as the launcher (opus_co_launch_gfx950.cuh).
    root = os.path.join(
        os.environ.get("OPUS_GEN_CO_DIR") or os.path.dirname(A16W16_CO_JSON),
        A16W16_CO_DIR,
    )
    return all(
        os.path.isfile(os.path.join(root, f"{symbol}.co"))
        for _layout, symbol in a16w16_4wave_co_images(instance)
    )


def _load_a16w16_4wave_gfx950(path):
    if not os.path.exists(path):
        return {}
    import json

    with open(path) as stream:
        entries = json.load(stream)["gfx950"]
    instances = {}
    for entry in entries:
        kid, tag, (bm, bn) = entry["kid"], entry["tag"], entry["tile"]
        assert tag in _A16W16_4WAVE_GFX950_TAGS and kid not in instances, entry
        instances[kid] = _a16w16_4wave_gfx950(tag, bm, bn)
    return instances


# Declared kids; get_registry / get_kernel_instance drop those whose images are
# missing at call time (as for the gfx1250 CO kids).
a16w16_co_kernels_declared = _load_a16w16_4wave_gfx950(A16W16_CO_JSON)
a16w16_co_kernels_list = {
    kid: instance
    for kid, instance in a16w16_co_kernels_declared.items()
    if _a16w16_4wave_images_present(instance)
}
GFX950_A16W16_4WAVE_KIDS = frozenset(a16w16_co_kernels_declared)

# Flatten the eight BMM launcher tags into the same canonical exact-kid
# registry used by every other OPUS family.
a8w8_mxscale_bmm_kernels_list = {
    kid: instance
    for family in a8w8_mxscale_bmm_kernel_lists
    for kid, instance in family.items()
}


# fmt: on


_TAG = "a8w8_blockscale_mxscale_gemm_bpreshuffle"
_INT32_MAX = 2**31 - 1
_UINT32_MAX = 2**32 - 1
_BP_ROOT = "opus_gemm_blockscale_mxscale_bpreshuffle_"
_B_PREFIX = "opus_gemm_bpreshuffle_"
_B_LDS_LIMIT = 160 * 1024
_BPRESHUFFLE_CACHES = ((0, 0), (1, 17), (17, 1))
_M_SMALL_STORE_CACHE_PAIRS = ((0, 2), (1, 2), (17, 2))
GFX950_CO_KERNELS_JSON = os.path.join(
    os.path.dirname(__file__),
    "gen_co",
    "co_kernels_gfx950_a8w8_blockscale_bpreshuffle.json",
)
# MXFP8 NT / NN / TT / TN with plain (not shuffled) A and B: the a8w8_blockscale_mxfp8
# family, with its own CO manifest, kid space and image directory.
GFX950_MXFP8_CO_KERNELS_JSON = os.path.join(
    os.path.dirname(__file__), "gen_co", "co_kernels_gfx950_a8w8_blockscale.json"
)
_MXFP8_TAG = "a8w8_blockscale_mxfp8"
# Manifest -> image directory under gen_co/gfx950/.
_GFX950_CO_IMAGE_DIRS = {
    GFX950_CO_KERNELS_JSON: "a8w8_blockscale_bpreshuffle",
    GFX950_MXFP8_CO_KERNELS_JSON: "a8w8_blockscale_mxfp8",
}
a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list = {}
a8w8_blockscale_mxfp8_kernels_list = {}


# Shared metadata and names


def _bpreshuffle_name(config_name):
    # Omit only these default tail fields; keep geometry and nondefault policies.
    defaults = {"sl0", "sched0", "compact0", "aheadauto", "out0"}
    return "_".join(part for part in config_name.split("_") if part not in defaults)


def _bpreshuffle_cpp_traits(name, args):
    return (
        name
        + "<"
        + ", ".join(
            str(value).lower() if isinstance(value, bool) else str(value)
            for value in args
        )
        + ">"
    )


def _bpreshuffle_jit_name(family, bm, bn, bk, wm, wn, suffix):
    # Same geometry fields and parameter ordering as the CO family names.
    return (
        f"{family}_jit_{64 * wm * wn}x{bm}x{bn}x{bk}_{wm}x{wn}"
        f"_16x16x128_1x128x128_{suffix}"
    )


def _bpreshuffle_config_name(instance, suffix, split):
    parts = [
        f"m{instance.B_M}n{instance.B_N}k{instance.B_K}",
        f"w{instance.T_M}x{instance.T_N}",
        suffix,
    ]
    wg, ca, cb = instance.WG_PER_CU, instance.cachectl_a, instance.cachectl_b
    if wg != 1:
        parts.append(f"wg{wg}")
    if ca or cb:
        parts.append(f"ca{ca}cb{cb}")
    if split != 1:
        parts.append(f"sk{split}")
    return "_".join(parts)


def _bpreshuffle_instance(
    bm,
    bn,
    bk,
    wm,
    wn,
    wg=1,
    ca=0,
    cb=0,
    split=1,
    *,
    entry=None,
    co=None,
    max_k=None,
    max_m=None,
    name_suffix=None,
    tag=_TAG,
):
    """Build a JIT or CO instance with the shared bpreshuffle geometry."""
    instance = OpusGemmInstance(
        co["block_size"] if co is not None else 64 * wm * wn,
        bm,
        bn,
        bk,
        wm,
        wn,
        16,
        16,
        128,
        16,
        16,
        4,
        1,
        128,
        128,
        tag,
        ["bf16_t"],
        WG_PER_CU=wg,
        cachectl_a=ca if co is None else -1,
        cachectl_b=cb if co is None else -1,
        arch_prefix="gfx950",
        direct_only=split == 1,
        pad_m=True,
        has_oob=True,
        max_k=co.get("max_k", 16384) if co is not None else max_k,
        max_m=max_m,
        # Every pipeline offsets Y per tile, so the whole Y has no 32-bit bound.
        max_tensor_bytes=2**63 - 1,
        splitk_workspace_dtype="fp32_t" if split > 1 else None,
        bpreshuffle_co=co,
        bpreshuffle_entry=entry,
    )
    if entry is not None:
        pipeline = entry["pipeline"]
        prefetch = pipeline.startswith("prefetch_")
        header = (
            "b_vgpr"
            if prefetch
            else ("m_repeat" if pipeline == "pingpong_lds" else pipeline)
        )
        header = f"gfx950/opus_gemm_pipeline_a8w8_blockscale_mxscale_bpreshuffle_{header}_gfx950.cuh"
        entry.update(
            kernel=(_BP_ROOT if prefetch else _B_PREFIX)
            + pipeline
            + ("_bulk_panel_kernel" if prefetch else "_kernel"),
            headers=(
                ("gfx950/splitk_reduce_gfx950.cuh", header) if split > 1 else (header,)
            ),
        )
        if name_suffix is not None:
            entry["config_name"] = f"{pipeline}_" + _bpreshuffle_config_name(
                instance, name_suffix, split
            )
    return instance


# CO metadata


def _gfx950_co_image_path(entry):
    root = os.environ.get("OPUS_GEN_CO_DIR") or os.path.dirname(GFX950_CO_KERNELS_JSON)
    return os.path.join(root, "gfx950", entry["image_dir"], entry["image"])


_MXFP8_DIRECTION_PIPELINES = {
    "mxfp8_nt": "NT",
    "mxfp8_nn": "NN",
    "mxfp8_tt": "TT",
    "mxfp8_tn": "TN",
}


def mxfp8_direction(entry):
    """Direction ("NT" / "NN" / "TT" / "TN") of an a8w8_blockscale_mxfp8 CO manifest entry."""
    return _MXFP8_DIRECTION_PIPELINES.get((entry or {}).get("pipeline"))


def _load_gfx950_co_kernels(path, require_image=True):
    with open(path) as stream:
        document = json.load(stream)
    defaults = document.get("defaults", {})
    entries = {}
    for record in document["gfx950"]:
        entry = {**defaults, **record, "image_dir": _GFX950_CO_IMAGE_DIRS[path]}
        kid = entry["kid"]
        if kid in entries:
            raise ValueError(f"Duplicate gfx950 CO kid {kid} in {path}")
        entry.setdefault(
            "block_size", 64 * entry["wave_layout"][0] * entry["wave_layout"][1]
        )
        entry.setdefault("launch_bounds", [entry["block_size"], 1])
        entry["device_flags"] = list(entry["device_flags"])
        entries[kid] = entry
    image_configs = {}
    families = {
        "pin_agpr": "4wave_pin_agpr_co",
        "prefetch_b_vgpr": "b_vgpr_co",
        "prefetch_b_vgpr_overlap": "b_vgpr_overlap_co",
        "mxfp8_nt": "mxfp8_nt_4wave_co",
        "mxfp8_nn": "mxfp8_nn_4wave_co",
        "mxfp8_tt": "mxfp8_tt_4wave_co",
        "mxfp8_tn": "mxfp8_tn_4wave_co",
    }
    for entry in entries.values():
        fields = (
            (entry["block_size"], *entry["tile"]),
            entry["wave_layout"],
            (16, 16, 128),
            (1, 128, 128),
        )
        family = families[entry["pipeline"]]
        name = "_".join(
            ("opus_gemm", "gfx950", family)
            + tuple("x".join(map(str, values)) for values in fields)
        )
        suffix = entry["variant"]
        symbol = name + (f"_{suffix}" if suffix else "")
        entry["symbol"] = symbol
        entry["name"] = _bpreshuffle_name(symbol)
        entry["image"] = entry["name"] + ".co"
        if entry["pipeline"] in ("prefetch_b_vgpr", "prefetch_b_vgpr_overlap"):
            entry["short_symbol"] = symbol + "__short"
            entry["short_max_k"] = min(int(entry["traits"]["args"][6]), 16) * 128
        config = {
            key: value
            for key, value in entry.items()
            if key not in ("kid", "configKey", "pin_variant", "pin_group", "pin_mask")
        }
        if image_configs.setdefault(entry["image"], config) != config:
            raise ValueError(
                f"Different CO configurations share image name {entry['image']}"
            )
    return {
        kid: entry
        for kid, entry in entries.items()
        if not require_image or os.path.isfile(_gfx950_co_image_path(entry))
    }


# Prefetch B pipelines


def _bpreshuffle_b_scale_columns(bm, bn, bk, wn, stages, wg):
    """Choose one bounded scale capacity from the tile's per-CU LDS budget."""
    threads = wn * 64
    alignment = threads * 16
    pitch = ((bm // 16 + 3) // 4) * 64
    for columns in (64, 32, 16, 8, 4):
        scale_bytes = ((bm * columns + alignment - 1) // alignment) * alignment
        lds = stages * bm * bk + scale_bytes + threads * 4
        if (
            pitch * columns <= scale_bytes
            and ((bn + 127) // 128) * (columns // 4) <= threads
            and ((lds + 1279) // 1280 * 1280) * wg <= 160 * 1024
        ):
            return columns
    raise ValueError(f"No runtime scale panel fits {(bm, bn, bk, wn, stages, wg)}")


def _bpreshuffle_jit_configs(
    bm,
    bn,
    wn,
    *,
    block_k=256,
    wgs=(1, 2),
    schedules=((2, 1), (3, 1), (3, 2), (4, 2)),
):
    configs = product(
        schedules,
        wgs,
        _BPRESHUFFLE_CACHES,
        (0, 2),
    )
    for schedule, wg, caches, output in configs:
        stages, ahead = schedule
        ca, cb = caches
        threads = wn * 64
        mr, nr = bm // 16, bn // (wn * 16)
        if (
            block_k not in (128, 256)
            or bm <= 0
            or bm % 16
            or bn <= 0
            or bn > 256
            or wn not in (1, 2, 4, 8)
            or wg not in (1, 2)
            or bn % (wn * 16)
            or (bm * block_k) % (threads * 16)
            or mr * nr * 4 > 256
        ):
            continue
        # Match the traits' packed-scale and per-CU LDS limits using the
        # runtime panel selected for this geometry, independently of K.
        try:
            scale_cols = _bpreshuffle_b_scale_columns(bm, bn, block_k, wn, stages, wg)
        except ValueError:
            continue
        yield bm, bn, wn, stages, ahead, wg, ca, cb, output, scale_cols


# (first kid, BM, BN, WN), with BK=256 and WM=1. Unused geometry groups
# containing ROCm 7.2.4 clang-22 MFMA crashes are removed from these sweeps.
# Fixed group bases preserve the original IDs when a group is removed.
_BPRESHUFFLE_B_VGPR_JIT_GEOMETRIES = (
    (100, 32, 64, 2),
    (148, 32, 64, 4),
    (244, 32, 128, 4),
    (292, 32, 128, 8),
    (340, 48, 64, 2),
    (388, 48, 64, 4),
    (484, 48, 128, 4),
    (532, 64, 64, 2),
    (580, 64, 64, 4),
    (676, 64, 128, 4),
    (724, 64, 128, 8),
    (814, 96, 64, 4),
    (856, 96, 128, 2),
    (898, 96, 128, 4),
    (940, 96, 128, 8),
    (970, 128, 64, 2),
    (1000, 128, 64, 4),
    (1030, 128, 128, 2),
    (1060, 128, 128, 4),
    (1090, 128, 128, 8),
)
_BPRESHUFFLE_B_VGPR_OVERLAP_JIT_GEOMETRIES = (
    (2736, 32, 64, 2),
    (2784, 32, 64, 4),
    (2880, 32, 128, 4),
    (2928, 32, 128, 8),
    (2976, 48, 64, 2),
    (3072, 48, 64, 4),
    (3168, 48, 128, 2),
    (3264, 48, 128, 4),
    (3360, 64, 64, 2),
    (3504, 64, 64, 4),
    (3648, 64, 128, 2),
    (3792, 64, 128, 4),
    (3936, 64, 128, 8),
    (4290, 96, 64, 4),
    (4710, 96, 128, 4),
    (4920, 96, 128, 8),
    (5070, 128, 64, 2),
    (5280, 128, 64, 4),
    (5490, 128, 128, 2),
    (5700, 128, 128, 4),
    (5910, 128, 128, 8),
)


def _bpreshuffle_b_vgpr_jit_configs(*, overlap=False):
    """Generate the retained geometry/schedule groups with their original IDs."""
    geometries = (
        _BPRESHUFFLE_B_VGPR_OVERLAP_JIT_GEOMETRIES
        if overlap
        else _BPRESHUFFLE_B_VGPR_JIT_GEOMETRIES
    )
    for first_kid, bm, bn, wn in geometries:
        # The unused p4 branch for this overlap geometry crashes clang-22.
        schedules = ((2, 1), (3, 1), (3, 2))
        if not (overlap and (bm, bn, wn) == (96, 128, 4)):
            schedules += ((4, 2),)
        configs = _bpreshuffle_jit_configs(bm, bn, wn, schedules=schedules)
        publications = bm // 16 - 1 if overlap else 1
        for offset, config in enumerate(configs):
            yield first_kid + offset * publications, 256, config
    if not overlap:
        configs = _bpreshuffle_jit_configs(128, 256, 4, block_k=128, wgs=(1,))
        for kid, config in enumerate(configs, start=1120):
            yield kid, 128, config


def _bpreshuffle_b_jit_instance(bk, config, publish=None):
    bm, bn, wn, stages, ahead, wg, ca, cb, output, scale_cols = config
    family = "b_vgpr" if publish is None else "b_vgpr_overlap"
    pipeline = "prefetch_" + family
    args = (bm, bn, stages, ahead, cb, True, scale_cols, wn, wg, ca)
    if publish is not None:
        args += (output, bk, False, False, False, publish)
    elif bk == 128:
        args += (output, bk, False, False, False)
    elif output:
        args += (output,)
    entry = {
        "pipeline": pipeline,
        "traits": _bpreshuffle_cpp_traits(_BP_ROOT + pipeline + "_traits", args),
        "config_name": _bpreshuffle_jit_name(
            family,
            bm,
            bn,
            bk,
            1,
            wn,
            f"p{stages}_bd{ahead}_pinA0C0_xcd1_contig0_ca{ca}cb{cb}_wg{wg}"
            f"_pub{0 if publish is None else publish}_sa0_sb0_compact0_aheadauto_out{output}",
        ),
    }
    if publish is not None:
        entry["traits_header"] = (
            "gfx950/opus_gemm_traits_a8w8_blockscale_mxscale_bpreshuffle_b_vgpr_gfx950.cuh"
        )
    return _bpreshuffle_instance(bm, bn, bk, 1, wn, wg, ca, cb, entry=entry)


# Pingpong LDS pipeline


def _bpreshuffle_m_repeat_legal(bm, bn, wm, panel):
    threads = wm * 2 * 64
    if bm % (wm * 16) or bn % 32:
        return False
    em = bm // (wm * 16)
    packs = (em + 3) // 4
    lds = 264 * (bm + bn) + panel * (packs * wm * 64 + 4)
    return not (
        em < 2
        or bn < wm * 2 * 16
        or 64 % (packs * wm * 4)
        or threads % panel
        or lds > 160 * 1024
        or 2 * bm * (bn + 8) > lds
        or bm * bn % (threads * 8)
    )


def _bpreshuffle_m_repeat_jit_configs():
    """Generate guarded and unguarded layouts with their existing parameter ranges."""
    for bm, bn, wm, panel in product(
        (64, 96, 128, 192, 256), (64, 128, 256), (2, 4), (16, 32, 64, 128)
    ):
        if not _bpreshuffle_m_repeat_legal(bm, bn, wm, panel):
            continue
        for gm, caches, fragments in product(
            (0, 4, 8), _BPRESHUFFLE_CACHES, (False, True)
        ):
            yield bm, bn, wm, panel, gm, *caches, fragments, True, 8

    for bm, bn, wm in ((128, 128, 2), (256, 256, 4)):
        for panel in (64, 128, 256):
            if not _bpreshuffle_m_repeat_legal(bm, bn, wm, panel):
                continue
            schedules = ((4, 8), (8, 8), (0, 16), (0, 32))
            if panel == 256:
                schedules = ((0, 8), *schedules)
            for caches, fragments in product(_BPRESHUFFLE_CACHES, (False, True)):
                for gm, gn in schedules:
                    yield bm, bn, wm, panel, gm, *caches, fragments, False, gn

    for bm, bn, wm, panel, policies in (
        (
            128,
            128,
            2,
            64,
            (
                ((0, 0), (False,)),
                ((1, 17), (True,)),
                ((17, 1), (True,)),
            ),
        ),
        (
            192,
            256,
            4,
            64,
            (
                ((0, 0), (False, True)),
                ((1, 17), (False,)),
                ((17, 1), (False, True)),
            ),
        ),
        (
            192,
            256,
            4,
            128,
            (
                ((1, 17), (False, True)),
                ((17, 1), (True,)),
            ),
        ),
        (256, 256, 4, 64, tuple((cache, (True,)) for cache in _BPRESHUFFLE_CACHES)),
    ):
        if not _bpreshuffle_m_repeat_legal(bm, bn, wm, panel):
            raise ValueError(f"Illegal m-repeat geometry {(bm, bn, wm, panel)}")
        for caches, fragment_values in policies:
            for fragments in fragment_values:
                yield bm, bn, wm, panel, 0, *caches, fragments, False, 8


# Direct B pipeline


def _b_ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def _b_round_up(value, alignment):
    return _b_ceil_div(value, alignment) * alignment


def _direct_b_legal(bm, bn, bk, wm, wn, stages, ahead, wg, vec, ca=0, cb=0):
    """Mirror B traits' normal ring, short-K arena and cache-bound scale windows."""
    if (
        wm not in (1, 2)
        or wn not in (1, 2, 4, 8)
        or wm * wn > 8
        or bm <= 0
        or bm % (wm * 16)
        or bn <= 0
        or bn > 256
        or bn % (wn * 16)
        or (bn % 128 if bn >= 128 else 128 % bn)
        or bk not in (128, 256, 512)
        or stages < 2
        or stages > 8
        or not 1 <= ahead < stages
        or wg not in (1, 2)
        or vec not in (1, 4, 16)
        or ca not in (0, 1, 17)
        or cb not in (0, 1, 2, 17)
    ):
        return False
    threads, ks = 64 * wm * wn, bk // 128
    a_bytes, short_a = _b_round_up(bm * bk, threads * 16), bm * bk
    sb_rows = _b_ceil_div(bn, 128)
    tile, schedule, caches = (bm, bn, bk, wm, wn), (stages, ahead, wg), (ca, cb)
    config = tile + schedule + caches + (vec,)
    core = tile + schedule + (vec,)
    uniform = config == (64, 64, 128, 1, 4, 4, 2, 1, 0, 2, 4)
    resident_six = core == (64, 128, 128, 1, 4, 6, 1, 1, 4) and caches in (
        (0, 2),
        (17, 1),
    )
    byte_scale = config == (32, 128, 128, 1, 4, 3, 1, 1, 17, 1, 1)
    wide_scale = (
        config
        in (
            (128, 256, 128, 1, 4, 3, 2, 1, 1, 17, 16),
            (48, 128, 256, 1, 4, 3, 2, 2, 17, 1, 4),
            (96, 128, 256, 1, 4, 2, 1, 2, 0, 0, 16),
        )
        or core
        in (
            (96, 128, 128, 1, 4, 4, 2, 1, 16),
            (64, 128, 256, 1, 8, 3, 1, 1, 4),
        )
        or (
            tile == (64, 128, 256, 1, 4)
            and schedule == (3, 2, 2)
            and caches == (0, 0)
            and vec in (4, 16)
        )
    )
    columns = 64 if bm <= 32 else 32
    while columns * sb_rows > threads:
        columns //= 2
    while columns > 4:
        sa = _b_ceil_div(bm * columns, threads * vec) * threads * max(4, vec)
        if stages * a_bytes + sa + threads * 4 <= 80 * 1024:
            break
        columns //= 2
    if wide_scale:
        columns = 64
    elif uniform or resident_six or byte_scale:
        columns = 8
    sa_bytes = _b_ceil_div(bm * columns, threads * vec) * threads * max(4, vec)
    lds = stages * a_bytes + sa_bytes + threads * 4
    capacity = min(8, max(stages, 72 * 1024 // a_bytes))
    if resident_six or byte_scale:
        capacity = stages
    elif uniform:
        capacity = stages - 1
    elif (
        tile == (64, 128, 128, 1, 4)
        and (stages, ahead) == (3, 1)
        and caches == (0, 0)
        and (wg, vec) in ((1, 4), (2, 16))
    ):
        capacity = 3
    short_columns = 4 if (bm, bn, bk, capacity) == (64, 128, 128, 3) else capacity * ks
    short_sa = _b_ceil_div(bm * short_columns, threads * vec) * threads * max(4, vec)
    sb_bytes = threads * 4
    short_lds = capacity * short_a + short_sa + sb_bytes
    mr, nr = bm // (wm * 16), bn // (wn * 16)
    registers = 4 * mr * nr + 8 * ks * (mr + (ahead + 1) * nr) + 48
    return not (
        columns % ks
        or sb_rows * columns > threads
        or capacity < stages - 1
        or sb_rows * short_columns > threads
        or _b_round_up(lds, 1280) * wg > _B_LDS_LIMIT
        or _b_round_up(short_lds, 1280) * wg > _B_LDS_LIMIT
        or registers > (256 if wg == 2 else 512)
        or 16 * (bn + 8) * 2 > lds
    )


def _direct_b_parameters():
    """Search complete B tiles with queue, occupancy and scale policies bound."""
    for bm, bn, bk in product(
        (32, 48, 64, 80, 96, 128),
        (64, 128, 256),
        (128, 256, 512),
    ):
        if bk == 512 and (bm > 64 or bn != 64):
            continue
        occupancy = bm <= 96 and (bk <= 256 or bm <= 48)
        for stages, ahead in ((2, 1), (3, 1), (3, 2)):
            for wg in (1, 2) if occupancy else (1,):
                vec = 4 if bm <= 32 else 16
                vectors = (vec,)
                if (
                    (bm >= 48 and bn == 128 and bk <= 256)
                    or (wg == 2 and bm <= 64 and bn <= 128 and bk == 256)
                    or (bm <= 32 and bk == 512)
                ):
                    vectors = (4, 16)
                for vec, (ca, cb) in product(vectors, _BPRESHUFFLE_CACHES):
                    yield (bm, bn, bk, 1, 4, stages, ahead, wg, ca, cb, vec, 0, 1)

    for bm, bn, bk in product((32, 48, 64, 96, 128), (32, 64, 128), (128, 256, 512)):
        if bk == 512 and (bm > 48 or bn != 32):
            continue
        for (stages, ahead), (ca, cb) in product(((2, 1), (3, 2)), _BPRESHUFFLE_CACHES):
            vec = 4 if bm <= 32 else 16
            yield (bm, bn, bk, 1, 2, stages, ahead, 1, ca, cb, vec, 0, 1)

    for bm, bn, bk in product((32, 48, 64), (128, 256), (128, 256)):
        for (stages, ahead), wg, (ca, cb) in product(
            ((2, 1), (3, 1), (3, 2)),
            (1, 2),
            _BPRESHUFFLE_CACHES,
        ):
            vectors = (
                (4, 16) if bk == 256 and bn == 128 else ((4,) if bm <= 32 else (16,))
            )
            for vec in vectors:
                yield (bm, bn, bk, 1, 8, stages, ahead, wg, ca, cb, vec, 0, 1)

    for bm, bn, bk in product((16, 32), (16, 32, 64), (128, 256, 512)):
        if bk == 512 and (bm > 16 or bn > 32):
            continue
        for (stages, ahead), wg, (ca, cb) in product(
            ((2, 1), (3, 2)),
            (1, 2),
            _BPRESHUFFLE_CACHES,
        ):
            vec = 16 if bm == 16 and bk == 512 and wg == 2 else 4
            yield (bm, bn, bk, 1, 1, stages, ahead, wg, ca, cb, vec, 0, 1)

    for (bm, bn, bk, wn), split in product(
        (
            (64, 128, 128, 2),
            (64, 128, 128, 4),
            (64, 128, 256, 2),
            (64, 128, 256, 4),
            (64, 256, 128, 2),
            (64, 256, 128, 4),
            (64, 256, 256, 2),
            (64, 256, 256, 4),
            (128, 128, 128, 2),
            (128, 128, 128, 4),
            (128, 128, 256, 2),
            (128, 128, 256, 4),
            (128, 256, 128, 2),
            (128, 256, 128, 4),
            (128, 256, 256, 4),
        ),
        (1, 2, 4),
    ):
        caches = _BPRESHUFFLE_CACHES if split == 1 else ((0, 0),)
        for ca, cb in caches:
            yield (bm, bn, bk, 2, wn, 2, 1, 1, ca, cb, 16, 0, split)

    for bm, bn, bk, split in product(
        (32, 48, 64, 96, 128),
        (64, 128, 256),
        (128, 256),
        (2, 4),
    ):
        vec = 4 if bm <= 32 else 16
        yield (bm, bn, bk, 1, 4, 2, 1, 1, 0, 0, vec, 0, split)

    for bm, bn, bk in product((48, 64, 80, 96), (64, 128), (128, 256, 512)):
        mr, nr = bm // 16, bn // 64
        if mr <= 4 and nr == 1 and bk in (128, 512):
            for ca, cb in _BPRESHUFFLE_CACHES:
                yield (bm, bn, bk, 1, 4, 4, 1, 1, ca, cb, 16, 0, 1)
        if bk == 128 and mr >= 4:
            yield (bm, bn, bk, 1, 4, 4, 2, 1, 1, 1, 16, 0, 1)
            if mr == 4:
                yield (bm, bn, bk, 1, 4, 4, 2, 1, 0, 2, 4, 0, 1)
        if bk <= 256 and mr <= 4:
            for ca, cb in ((0, 2), (17, 1)):
                yield (bm, bn, bk, 1, 4, 6, 1, 1, ca, cb, 4, 0, 1)
        if bk == 128 and mr <= 4:
            for vec, (ca, cb) in product((4, 16), _BPRESHUFFLE_CACHES):
                yield (bm, bn, bk, 1, 2, 4, 3, 1, ca, cb, vec, 0, 1)

    for bm, bn, wg, (stages, ahead) in product(
        (16, 32),
        (128, 256),
        (1, 2),
        ((2, 1), (3, 1)),
    ):
        yield (bm, bn, 128, 1, 4, stages, ahead, wg, 17, 1, 1, 0, 1)


def _direct_b_jit_instances():
    """Generate bounded resource strategies, then apply the C++ traits limits."""
    kid = 6300
    seen = set()
    for args in _direct_b_parameters():
        if args in seen:
            continue
        seen.add(args)
        bm, bn, bk, wm, wn, stages, ahead, wg, ca, cb, vec, _output, split = args
        if not _direct_b_legal(bm, bn, bk, wm, wn, stages, ahead, wg, vec, ca, cb):
            continue
        # The removed 128x256x256 / 2x2 geometry occupied five original IDs.
        if kid == 7789:
            kid = 7794
        entry = {
            "traits": _bpreshuffle_cpp_traits(_B_PREFIX + "direct_b_traits", args),
            "pipeline": "direct_b",
            "pad_n": False,
            "split_k": split,
        }
        yield kid, _bpreshuffle_instance(
            bm,
            bn,
            bk,
            wm,
            wn,
            wg,
            ca,
            cb,
            split,
            entry=entry,
            max_m=1024,
            name_suffix=f"p{stages}_bd{ahead}_sv{vec}",
        )
        kid += 1


# Staged B pipeline


def _staged_b_resources(
    bm, bn, wm, wn, panel, split, bk=128, cache_a=0, cache_b=0, group_m=0
):
    """Mirror the static constants and assertions of the staged B traits."""
    waves, threads = wm * wn, 64 * wm * wn
    if (
        min(bm, bn, wm, wn, panel) <= 0
        or waves > 8
        or bn > 256
        or bk not in (128, 256, 512, 1024)
        or bm % (wm * 16)
        or bn % (wn * 16)
        or threads % panel
        or split not in (1, 2, 4)
        or cache_a not in (0, 1, 17)
        or cache_b not in (0, 1, 2, 17)
        or group_m not in (0, 4)
    ):
        return None
    em, en, ek = bm // (wm * 16), bn // (wn * 16), bk // 128
    half_m = (bm * bk + threads * 16 - 1) // (threads * 16) * threads * 16 // bk
    if half_m * bk % (threads * 16) or bn * bk % (threads * 16):
        return None
    packs = (em + 3) // 4
    if 64 % (packs * wm * 4):
        return None
    a_stage = half_m * bk // 1024 * 1056
    b_stage = bn * bk // 1024 * 1056
    packed_pitch = packs * wm * 16 * 4
    pitch = bm if bm <= 32 and bn <= 128 else packed_pitch
    scale_bytes = panel * (pitch + 4)
    geometry, policy = (bm, bn, bk, wm, wn), (panel, split, cache_a, cache_b, group_m)
    if geometry == (16, 32, 128, 1, 2) and policy == (128, 1, 0, 0, 0):
        stages = 4
    elif (bm, bn, bk) == (32, 64, 128) and (
        8 * (a_stage + b_stage) + scale_bytes <= _B_LDS_LIMIT
    ):
        stages = 8
    else:
        stages = 3 if 3 * (a_stage + b_stage) + scale_bytes <= _B_LDS_LIMIT else 2
    if geometry == (32, 64, 128, 1, 2) and policy == (8, 1, 1, 17, 0):
        resident_limit = 6
    elif bm > 32:
        resident_limit = 8
    elif bk == 1024:
        resident_limit = 2
    elif panel <= 4:
        resident_limit = 3
    elif panel <= 8:
        resident_limit = 8 if bk == 128 else (3 if bk == 256 else 2)
    elif bk == 512 and panel <= 16:
        resident_limit = 3
    else:
        resident_limit = 16 if bk == 128 else (8 if bk == 256 else 4)
    if bm <= 32:
        resident_panels = min(resident_limit, panel // ek)
    elif bm in (64, 96) and (wm, bn, bk, wn, panel) == (2, 64, 128, 2, 4):
        resident_panels = 3
    elif bm == 48 and bn <= 64 and (bk, wm, wn, panel) == (128, 1, 2, 8):
        resident_panels = 6
    else:
        resident_panels = 8
    available_panels = (_B_LDS_LIMIT - scale_bytes) // (a_stage + b_stage)
    resident = min(available_panels, resident_panels)
    output = bm * (bn + 8) * 2 if split == 1 else 0
    static_lds = stages * (a_stage + b_stage) + scale_bytes
    registers = 4 * em * en + ek * (8 * (min(em, 3) + en) + 2 * packs) + 48
    if resident < 2 or max(static_lds, output) > _B_LDS_LIMIT or registers > 512:
        return None
    return threads, em, pitch


def _staged_b_jit_instances():
    """Pair each wave tile with one main scale arena and a few resource profiles."""
    seen = set()

    def profile(geometry, panel, split, caches, group_m, bk):
        bm, bn, wm, wn = geometry
        ca, cb = caches
        key = (bm, bn, wm, wn, panel, split, ca, cb, group_m, bk)
        if (
            key in seen
            or _staged_b_resources(bm, bn, wm, wn, panel, split, bk, ca, cb, group_m)
            is None
        ):
            return
        seen.add(key)
        values = (bm, bn, wm, wn, panel, split, ca, cb, group_m)
        if bk != 128:
            values += (bk,)
        entry = {
            "traits": _bpreshuffle_cpp_traits(_B_PREFIX + "staged_b_traits", values),
            "pipeline": "staged_b",
            "pad_n": False,
            "split_k": split,
        }
        yield _bpreshuffle_instance(
            bm,
            bn,
            bk,
            wm,
            wn,
            1,
            ca,
            cb,
            split,
            entry=entry,
            max_k=split * panel * 128,
            max_m=1024,
            name_suffix=f"sp{panel}" + (f"_gm{group_m}" if group_m else ""),
        )

    wave_tiles = ((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (2, 4), (4, 2))
    for bm, bn, (wm, wn) in product(
        (16, 32, 48, 64, 96, 128, 192, 256), (16, 32, 64, 128, 256), wave_tiles
    ):
        geometry = (bm, bn, wm, wn)
        block_ks = (128,)
        if (
            bm <= 128
            and bn <= 128
            and (wm >= 2 or (bm <= 32 and wm == 1 and wn == 2 and bn <= 64))
        ):
            block_ks += (256,)
        if bm <= 32 and bn <= 64 and wm * wn <= 2:
            block_ks += (512,)
        for bk in block_ks:
            panels = {
                panel: resource
                for panel in (16, 32, 64, 128, 256)
                if (resource := _staged_b_resources(*geometry, panel, 1, bk))
                is not None
            }
            if not panels:
                continue
            main_panel = max(panels)
            threads, em, pitch = panels[main_panel]
            normal_caches = _BPRESHUFFLE_CACHES
            if bk == 512:
                normal_caches = (
                    _BPRESHUFFLE_CACHES + _M_SMALL_STORE_CACHE_PAIRS
                    if bn <= 32
                    else ((0, 0),)
                )
            for caches in normal_caches:
                yield from profile(geometry, main_panel, 1, caches, 0, bk)
            for split in (2, 4):
                yield from profile(geometry, main_panel, split, (0, 0), 0, bk)
            if bk == 128 and wm == 4 and wn == 2 and bm >= 128 and bn <= 128:
                yield from profile(geometry, main_panel, 4, (1, 17), 0, bk)
            if bk == 128 and wm == 4 and wn == 2 and bm >= 128 and bn >= 128:
                yield from profile(geometry, main_panel, 1, (0, 0), 4, bk)

            if (
                (bk == 128 and bm >= 48 and bn >= 64)
                or (bk == 256 and bm >= 128 and bn >= 128)
                or (bk == 512 and bm <= 32 and bn <= 32)
            ):
                yield from profile(geometry, 16, 1, (0, 0), 0, bk)

            if bk == 128 and bm >= 64 and bn >= 64:
                budgets = (16 * 1024,) if wm == 4 else (8 * 1024,)
                middle_caches = ((0, 0), (1, 17))
            elif bk == 256 and bm >= 64:
                budgets = (
                    (8 * 1024, 16 * 1024)
                    if em == 3
                    else ((16 * 1024,) if em == 1 else (8 * 1024,))
                )
                middle_caches = _BPRESHUFFLE_CACHES
            else:
                budgets, middle_caches = (), ()
            for budget in budgets:
                fits = [panel for panel in panels if panel * pitch <= budget]
                if fits:
                    for caches in middle_caches:
                        yield from profile(geometry, fits[-1], 1, caches, 0, bk)
            if bk == 256 and bm <= 32 and wm == wn == 2:
                yield from profile(geometry, threads // 4, 1, (1, 17), 0, bk)

            if bk == 128 and bm <= 96 and bn <= 64 and wm * wn <= 4:
                short_panels = (4, 8) if bm <= 32 else ((4,) if wm >= 2 else (8,))
                for panel in short_panels:
                    caches = _BPRESHUFFLE_CACHES
                    if bm <= 32 and bn <= 32:
                        caches += ((0, 2), (1, 2)) if panel == 4 else ((0, 2),)
                    for pair in caches:
                        yield from profile(geometry, panel, 1, pair, 0, bk)
            elif bk == 256 and bm <= 32 and bn <= 32 and wm * wn <= 2:
                for caches in ((0, 0), (0, 2)):
                    yield from profile(geometry, 8, 1, caches, 0, bk)
            elif bk == 512 and bm <= 32 and bn <= 32 and wm * wn <= 2:
                for caches in ((0, 2), (17, 1), (17, 2)):
                    yield from profile(geometry, 8, 1, caches, 0, bk)

    # Append BK1024 after existing IDs.
    for geometry in (
        (16, 16, 1, 1),
        (16, 32, 1, 1),
        (16, 32, 1, 2),
        (32, 16, 1, 1),
        (32, 32, 1, 2),
    ):
        panel = 64 * geometry[2] * geometry[3]
        for caches in _BPRESHUFFLE_CACHES + _M_SMALL_STORE_CACHE_PAIRS:
            yield from profile(geometry, panel, 1, caches, 0, 1024)


# Kernel registration


def _bpreshuffle_jit_instances():
    for kid, bk, config in _bpreshuffle_b_vgpr_jit_configs():
        yield kid, _bpreshuffle_b_jit_instance(bk, config)
    for kid, (
        bm,
        bn,
        wm,
        panel,
        gm,
        ca,
        cb,
        fragments,
        bounded,
        gn,
    ) in enumerate(_bpreshuffle_m_repeat_jit_configs(), start=1144):
        entry = {
            "pipeline": "pingpong_lds",
            "traits": _bpreshuffle_cpp_traits(
                _B_PREFIX + "pingpong_lds_traits",
                (bm, bn, panel, wm, gm, ca, cb, fragments, bounded, gn),
            ),
            "config_name": _bpreshuffle_jit_name(
                "m_repeat",
                bm,
                bn,
                128,
                wm,
                2,
                f"sp{panel}_gm{gm}_gn{gn}_ca{ca}cb{cb}_frag{int(fragments)}_bound{int(bounded)}",
            ),
            "grid_layout": "n_m",
        }
        yield kid, _bpreshuffle_instance(
            bm, bn, 128, wm, 2, ca=ca, cb=cb, entry=entry, max_k=panel * 128
        )
    for first_kid, bk, config in _bpreshuffle_b_vgpr_jit_configs(overlap=True):
        for publish in range(config[0] // 16 - 1):
            yield first_kid + publish, _bpreshuffle_b_jit_instance(bk, config, publish)


gfx950_co_kernels_declared = _load_gfx950_co_kernels(
    GFX950_CO_KERNELS_JSON, require_image=False
)
gfx950_mxfp8_co_kernels_declared = _load_gfx950_co_kernels(
    GFX950_MXFP8_CO_KERNELS_JSON, require_image=False
)


for _kid, _instance in chain(
    _bpreshuffle_jit_instances(),
    _direct_b_jit_instances(),
    enumerate(_staged_b_jit_instances(), start=7935),
):
    if (
        _kid in gfx950_co_kernels_declared
        or _kid in a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list
    ):
        raise ValueError(f"duplicate gfx950 bpreshuffle kernel ID {_kid}")
    _instance.bpreshuffle_entry["kid"] = _kid
    a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list[_kid] = _instance


for _kid, _entry in gfx950_co_kernels_declared.items():
    if _kid in a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list:
        raise ValueError(f"gfx950 CO ID {_kid} collides with a JIT ID")
    _bm, _bn, _bk = _entry["tile"]
    _wm, _wn = _entry["wave_layout"]
    a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list[_kid] = _bpreshuffle_instance(
        _bm, _bn, _bk, _wm, _wn, wg=2, co=_entry
    )
for _kid, _entry in gfx950_mxfp8_co_kernels_declared.items():
    _bm, _bn, _bk = _entry["tile"]
    _wm, _wn = _entry["wave_layout"]
    a8w8_blockscale_mxfp8_kernels_list[_kid] = _bpreshuffle_instance(
        _bm, _bn, _bk, _wm, _wn, wg=2, co=_entry, tag=_MXFP8_TAG
    )


# Shape support


def bpreshuffle_workspace_bytes(instance, m, n, k):
    split = (instance.bpreshuffle_entry or {}).get("split_k", 1)
    return 4 * split * m * n if split > 1 else 0


# Every buffer view of an any_shape MXFP8 CO stays below this many bytes (VIEW_MAX in
# the pipeline; the generated launcher checks the same extents). It is also the bound
# of M, N and K themselves: INT32_MAX - 255, so that rounding one up to its tile stays
# in 32 bits.
MXFP8_VIEW_MAX = 0x7FFFFF00


def mxfp8_view_extents(instance, m, n, k, stride_a=None, stride_b=None, stride_c=None):
    """What an any_shape MXFP8 CO addresses or counts in 32 bits; each must stay at or
    below MXFP8_VIEW_MAX (the generated launcher checks the same list).

    A, B and C are addressed from 64-bit bases through 32-bit views, so only those
    views are limited and A, B and C may each be 4 GiB or larger. stride_a / stride_b
    are the row pitch of a K-contiguous operand ([M, K] / [N, K], default K) or the
    K-row pitch of one stored [K, M] / [K, N] (default M / N); stride_c is the row
    pitch of the output (default N).

    * M, N and K.
    * A / B: a K-contiguous operand is one view per tile (B_M rows of A, B_N rows of
      B: the half and the K tile ride in the offset), one stored [K, M] / [K, N] a
      view of one K tile (B_K K rows).
    * scaleA [M, ceil(K / 128)] and scaleB [ceil(N / 128), ceil(K / 128)], one view
      each.
    * C: one view per half tile, in BF16 bytes.
    * The tiles of the grid (the GroupM raster numbers them).
    """
    a, b = mxfp8_direction(instance.bpreshuffle_co)
    if stride_a is None:
        stride_a = k if a == "N" else m
    if stride_b is None:
        stride_b = k if b == "T" else n
    if stride_c is None:
        stride_c = n
    k_groups, n_groups = -(-k // 128), -(-n // 128)
    return [
        max(m, n, k),
        (instance.B_M if a == "N" else instance.B_K) * stride_a + 256,
        (instance.B_N if b == "T" else instance.B_K) * stride_b + 256,
        m * k_groups,
        n_groups * k_groups,
        2 * ((instance.B_M - 1) * stride_c + instance.B_N),
        -(-m // instance.B_M) * -(-n // instance.B_N),
    ]


def a8w8_mxscale_bpreshuffle_supports_shape(
    instance, m, n, k, stride_a=None, stride_b=None, stride_c=None
):
    """Whether the kid runs (m, n, k). The strides only matter to an any_shape MXFP8 CO
    (see mxfp8_view_extents), which takes every positive M, N and K."""
    entry = instance.bpreshuffle_entry or {}
    split = entry.get("split_k", 1)
    if instance.bpreshuffle_co is not None and instance.bpreshuffle_co.get("any_shape"):
        return min(m, n, k) > 0 and all(
            extent <= MXFP8_VIEW_MAX
            for extent in mxfp8_view_extents(
                instance, m, n, k, stride_a, stride_b, stride_c
            )
        )
    if (
        min(m, n, k) <= 0
        or m % instance.m_align
        or n % 128
        or k % (split * instance.B_K)
        or n % instance.B_N
        or (instance.max_m is not None and m > instance.max_m)
        or (instance.max_k is not None and k > instance.max_k)
    ):
        return False
    if max(m * k, n * k) > _INT32_MAX:
        return False
    if (
        instance.bpreshuffle_entry is not None
        and 2 * min(m, instance.B_M) * n > _INT32_MAX
    ):
        return False
    if (
        instance.bpreshuffle_co is not None
        and 2 * ((min(m, instance.B_M) - 1) * n + instance.B_N) > _INT32_MAX
    ):
        return False
    if entry.get("pipeline") == "staged_b" and 2 * instance.B_M * n > _INT32_MAX:
        return False
    workspace_bytes = bpreshuffle_workspace_bytes(instance, m, n, k)
    return (
        workspace_bytes <= _UINT32_MAX
        and max(2 * m * n, workspace_bytes) <= instance.max_tensor_bytes
    )


def candidate_kids_for_shape(gfx, m, n, k, outdtype="bf16", *, cu_num):
    if (
        str(gfx).lower().split(":", 1)[0] != "gfx950"
        or canonical_output_dtype(outdtype) != "bf16_t"
    ):
        return []
    return [
        kid
        for kid, instance in sorted(
            get_registry("a8w8_blockscale_bpreshuffle", gfx, cu_num).items()
        )
        if a8w8_mxscale_bpreshuffle_supports_shape(instance, m, n, k)
    ]


# fmt: off

# combined list (used by production gen_instances / dispatch)
gfx950_a16w16_kernels_list = {
    **a16w16_kernels_list,
    **a16w16_kernels_list_nooob,
    **a16w16_kernels_list_cpol,
    **a16w16_kernels_list_cpol_nooob,
    **a16w16_flatmm_kernels_list,
    **a16w16_flatmm_splitk_kernels_list,
    **a16w16_flatmm_splitk_kernels_list_nooob,
    **a16w16_persistent_kernels_list,
    **a16w16_persistent_kernels_list_cpol,
    **a16w16_persistent_kernels_list_nooob,
    **a16w16_persistent_kernels_list_cpol_nooob,
    **a16w16_mono_tile_kernels_list,
    **a16w16_kernels_list_4g_safe,
    **a16w16_kernels_list_4g_safe_nooob,
    **a16w16_persistent_kernels_list_4g_safe,
    **a16w16_persistent_kernels_list_4g_safe_nooob,
    **a16w16_mono_tile_kernels_list_4g_safe,
    # Declared records; get_registry drops kids whose .co images are missing.
    **a16w16_co_kernels_declared,
}

gfx1250_a16w16_kernels_list = {
    **gfx1250_kernels_list,
    **gfx1250_clusterlaunch_kernels_list,
    **gfx1250_splitk_fuse_kernels_list,
    **gfx1250_4wave_co_kernels_declared,
}

KERNEL_REGISTRY = {
    "a16w16": {
        "gfx950": {cu: dict(sorted(gfx950_a16w16_kernels_list.items())) for cu in (128, 256)},
        "gfx942": {cu: dict(sorted(gfx942_kernels_list.items())) for cu in (80, 228, 304)},
        "gfx1250": {cu: dict(sorted(gfx1250_a16w16_kernels_list.items())) for cu in (96, 256)},
    },
    "a8w8": {"gfx950": {cu: dict(a8w8_kernels_list) for cu in (128, 256)}},
    "a8w8_blockscale": {"gfx950": {cu: dict(a8w8_scale_kernels_list) for cu in (128, 256)}},
    "a8w8_mxscale_bmm": {"gfx950": {cu: dict(sorted(a8w8_mxscale_bmm_kernels_list.items())) for cu in (128, 256)}},
    "a8w8_blockscale_bpreshuffle": {
        "gfx942": {cu: dict(gfx942_a8w8_kernels_list) for cu in (80, 228, 304)},
        "gfx950": {cu: dict(sorted(a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list.items())) for cu in (128, 256)},
    },
    "a8w8_blockscale_mxfp8": {"gfx950": {cu: dict(sorted(a8w8_blockscale_mxfp8_kernels_list.items())) for cu in (128, 256)}},
    "a8w8_mxfp8": {"gfx950": {cu: dict(sorted(a8w8_mxfp8_kernels_list.items())) for cu in (128, 256)}},
    "a8w8_mxfp8_bpreshuffle": {
        "gfx950": {cu: dict(sorted(a8w8_mxfp8_bpreshuffle_kernels_list.items())) for cu in (128, 256)}
    },
    # One (CU, local kid) namespace for both layouts, and the same kids in both CU
    # tables, as in every family: the CU key names the table, it does not select
    # kernels. What enables the layout="plain" kids is A4W4_PLAIN_CUS (below), and
    # it enables them on CU256 only.
    "a4w4": {"gfx950": {cu: dict(sorted({**a4w4_bpreshuffle_kernels_list, **a4w4_kernels_list}.items())) for cu in (128, 256)}},
}


# fmt: on

# CU counts of a gfx950 device on which the a4w4 layout="plain" kids (A4W4_TAGS)
# are enabled: a4w4_heuristic_kid (aiter/ops/opus/policy.py) is calibrated on
# CU256 only. The CU tables stay identical, so get_registry lists these kids for
# every CU count; get_registry(enabled_only=True) and get_kernel_instance leave
# them out for any other count (a 128-CU chip, a compute partition). So the
# heuristic selects none of them there, no entry launches one, and codegen emits
# them for the CU256 target only.
A4W4_PLAIN_CUS = frozenset({256})


def kernel_enabled_on(instance, cu_num: int) -> bool:
    """Whether a registered kernel is enabled on a device with ``cu_num`` CUs."""
    return instance.kernel_tag not in A4W4_TAGS or cu_num in A4W4_PLAIN_CUS


# Generated names must identify one configuration. Multiple IDs may alias
# the same configuration, but distinct traits must not share a name.
_name_owner = {}
_name_clashes = []
for _cat in (
    *a8w8_mxscale_bmm_kernel_lists,
    gfx950_a16w16_kernels_list,
    gfx942_kernels_list,
    gfx1250_a16w16_kernels_list,
    a4w4_bpreshuffle_kernels_list,
    a4w4_kernels_list,
    a8w8_blockscale_mxscale_gemm_bpreshuffle_kernels_list,
    a8w8_blockscale_mxfp8_kernels_list,
    a8w8_mxfp8_kernels_list,
    a8w8_mxfp8_bpreshuffle_kernels_list,
):
    for _kid, _inst in _cat.items():
        _sig = repr(asdict(_inst))
        _owner = _name_owner.setdefault(_inst.name, (_kid, _sig))
        if _owner[1] != _sig:
            _name_clashes.append((_owner[0], _kid, _inst.name))
assert not _name_clashes, (
    "these kid pairs differ in configuration yet share one instance name, so only "
    f"one of each pair can be emitted: {_name_clashes}. Whatever distinguishes them "
    "has to appear in OpusGemmInstance.name for their kernel_tag."
)


@dataclass(frozen=True, order=True)
class KernelKey:
    family: str
    gfx: str
    cu_num: int
    kid: int

    def __post_init__(self):
        object.__setattr__(self, "family", self.family.strip().lower())
        object.__setattr__(self, "gfx", self.gfx.split(":", 1)[0].strip().lower())
        if type(self.cu_num) is not int or self.cu_num <= 0:
            raise ValueError("kernel identity requires a positive integer cu_num")
        if type(self.kid) is not int or self.kid < 0:
            raise ValueError("kernel identity requires a non-negative integer kid")

    def encode(self) -> str:
        return f"{self.family}/{self.gfx}/{self.cu_num}/{self.kid}"

    @classmethod
    def decode(cls, value: str) -> "KernelKey":
        family, gfx, cu_num, kid = value.split("/")
        return cls(family, gfx, int(cu_num), int(kid))


def _get_registry_records(family: str, gfx: str, cu_num: int) -> dict[int, object]:
    # gfx1250-strict (A0) shares the gfx1250 kernel family in the registry;
    # callers keep the gfx1250-strict spelling in KernelKey (compile target).
    gfx = base_gfx_arch(gfx)
    tables = KERNEL_REGISTRY.get(family, {}).get(gfx, {})
    if not tables:
        return {}
    if type(cu_num) is not int or cu_num not in tables:
        raise ValueError(f"unregistered OPUS namespace {family}/{gfx}/{cu_num}")
    return tables[cu_num]


def get_registry(
    family: str, gfx: str, cu_num: int, *, enabled_only: bool = False
) -> dict[int, object]:
    """Select available kernels from the family/gfx/CU table.

    ``enabled_only`` leaves out the kernels that are not enabled on a device with
    ``cu_num`` CUs (``kernel_enabled_on``). A heuristic selects from that view and
    codegen emits it; the table itself does not depend on the CU count.
    """
    family = family.strip().lower()
    gfx = gfx.split(":", 1)[0].strip().lower()
    # Fold strict here too so the a16w16 gfx1250 CO-existence filter below applies.
    gfx = base_gfx_arch(gfx)
    records = _get_registry_records(family, gfx, cu_num)
    if enabled_only:
        records = {
            kid: instance
            for kid, instance in records.items()
            if kernel_enabled_on(instance, cu_num)
        }
    if family == "a16w16" and gfx == "gfx1250":
        return {
            kid: instance
            for kid, instance in records.items()
            if instance.kernel_tag not in _A16W16_CO_TAGS
            or os.path.isfile(co_image_path(CO_KERNELS_JSON, instance))
        }
    if family == "a16w16" and gfx == "gfx950":
        return {
            kid: instance
            for kid, instance in records.items()
            if instance.kernel_tag not in _A16W16_4WAVE_GFX950_TAGS
            or _a16w16_4wave_images_present(instance)
        }
    if (
        family in ("a8w8_blockscale_bpreshuffle", "a8w8_blockscale_mxfp8")
        and gfx == "gfx950"
    ):
        return {
            kid: instance
            for kid, instance in records.items()
            if instance.bpreshuffle_co is None
            or os.path.isfile(_gfx950_co_image_path(instance.bpreshuffle_co))
        }
    return records


def parse_integer(value, *, name, minimum=0):
    try:
        number = Decimal(str(value))
        integer = int(number)
        if number != integer or integer < minimum:
            raise ValueError
        return integer
    except (InvalidOperation, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(
            f"invalid {name} {value!r}; expected an integer >= {minimum}"
        ) from exc


def kid_for_name(family: str, gfx: str, cu_num: int, name: str) -> int:
    kid = min(
        (
            kid
            for kid, instance in get_registry(family, gfx, cu_num).items()
            if instance.name == name
        ),
        default=None,
    )
    if kid is None:
        raise ValueError(
            f"kernel symbol {name!r} is absent from {family}/{gfx}/{cu_num}"
        )
    return kid


def default_compiled_keys(gfx: str, cu_num: int) -> set[KernelKey]:
    """Select the A16W16 compile floor from the current CU table."""
    lookup_gfx = base_gfx_arch(gfx)
    defaults = DEFAULT_COMPILED_KIDS_BY_NAMESPACE.get((lookup_gfx, cu_num), ())
    return {
        KernelKey("a16w16", gfx, cu_num, kid)
        for kid in get_registry("a16w16", gfx, cu_num)
        if kid in defaults
    }


def _in_group(name, family, instance):
    if family == "a16w16":
        workspace = instance.splitk_workspace_dtype is not None
        return {
            "SPLITK_KIDS": workspace,
            "NON_SPLITK_KIDS": not workspace,
            "BIAS_AWARE_KIDS": workspace or instance.kernel_tag == "a16w16",
            "GFX1250_4WAVE_CO_KIDS": instance.kernel_tag in _A16W16_CO_TAGS,
            "SPLITK_4G_SAFE_KIDS": workspace and instance.is_4g_safe,
            "NON_SPLITK_4G_SAFE_KIDS": not workspace and instance.is_4g_safe,
            "FOUR_G_SAFE_KIDS": instance.is_4g_safe,
        }.get(name, False)
    return family == "a8w8_mxscale_bmm" and name == "BMM_MXSCALE_KIDS"


def group_kids(name, gfx, family="a16w16", *, cu_num):
    """Derive capability groups from the selected namespace's instances."""
    return frozenset(
        kid
        for kid, instance in get_registry(family, gfx, cu_num).items()
        if _in_group(name, family, instance)
    )


BMM_MXSCALE_WORKSPACE_TAGS = frozenset(
    {
        "a8w8_mxscale_bmm_flatmm_splitk",
        "a8w8_mxscale_bmm_fused",
    }
)
BMM_MXSCALE_WORKSPACE_KIDS = frozenset(
    ("a8w8_mxscale_bmm", "gfx950", kid)
    for kid, instance in a8w8_mxscale_bmm_kernels_list.items()
    if instance.kernel_tag in BMM_MXSCALE_WORKSPACE_TAGS and not instance.direct_only
)

_SUPPORTED_SPLITK_WORKSPACE_DTYPES = frozenset({"bf16_t", "fp32_t"})
for _tables in KERNEL_REGISTRY["a16w16"].values():
    for _workspace_kid, _workspace_instance in next(iter(_tables.values())).items():
        _workspace_dtype = _workspace_instance.splitk_workspace_dtype
        if (
            _workspace_dtype is not None
            and _workspace_dtype not in _SUPPORTED_SPLITK_WORKSPACE_DTYPES
        ):
            raise ValueError(
                f"workspace kid {_workspace_kid} must explicitly declare "
                f"splitk_workspace_dtype, got {_workspace_dtype!r}"
            )

# Exact-id kernels kept in every default build.  The high-level A16 caller-side
# heuristics below the tuned lookup are constrained to these ids; the unified
# public/C++ launch path still receives one already-resolved exact kid.
DEFAULT_COMPILED_KIDS_GFX950 = (
    frozenset(
        {
            # splitk fallback (small M / non-aligned big M)
            6,
            52,  # cc tile 0: (64, 64, 64) WG=2
            12,
            58,  # cc tile 6: (64, 32, 128) WG=2
            14,
            60,  # cc tile 8: (64, 64, 128) WG=1
            # persistent fallback (large M, tile-aligned)
            30,
            76,  # persistent (256, 256, 64)
        }
    )
    | GFX950_A16W16_4WAVE_KIDS
)  # host-only launchers (device code is pre-built)

DEFAULT_COMPILED_KIDS_GFX942 = frozenset(
    {
        # Representative exact-id launchers kept in default gfx942 builds.
        0,  # gfx942 split-barrier    512x128x128x64 16x16x16 (large problem)
        1,  # gfx942 p1               256x64x64x64
        2,  # gfx942 p1_bk128         256x64x64x128
        4,  # gfx942 splitk          512x128x128x64 16x16x16 (N > 128)
        5,  # gfx942 splitk_p1        256x64x64x64  (depth=2 + workspace + reduce)
        6,  # gfx942 splitk_p1_bk128  256x64x64x128 (B_K=128 Option B; dev/bench)
        7,  # gfx942 splitk_em3en4_lds1_pgr2 256x128x96x128 hipb-orientation
        8,  # gfx942 splitk_legacy    512x64x128x64 16x16x16
        9,  # gfx942 splitk_legacy_bf16ws 512x128x128x64
        10,  # gfx942 splitk_p1_bk128_bf16ws 256x64x64x128
        12,  # gfx942 wave_k_coop     512x16x16x64 T_K=8
        13,  # gfx942 wave_k_coop     512x16x32x32 T_K=8
        14,  # gfx942 wave_k_coop     512x32x16x64 T_K=8
        15,  # gfx942 wave_k_coop     256x32x32x64 T_K=4
        16,  # gfx942 wave_k_coop     512x16x32x64 T_K=8
    }
)

# Keep representative plain/clusterlaunch workspace kids and all CO host kids
# in default gfx1250 builds; the tuner compiles other device kids on demand.
DEFAULT_COMPILED_KIDS_GFX1250 = (
    frozenset(
        GFX1250_PLAIN_KID_OF[_t]
        for _t in (
            (16, 32, 128),
            (16, 64, 128),
            (16, 128, 128),
            (32, 32, 128),
            (32, 64, 128),
            (32, 128, 128),
        )
    )
    | frozenset({GFX1250_CLUSTERLAUNCH_KID_OF[(16, 32, 128, 2, 1)]})
    | frozenset(gfx1250_4wave_co_kernels_declared)
)


DEFAULT_COMPILED_KIDS_BY_ARCH = {
    "gfx950": DEFAULT_COMPILED_KIDS_GFX950,
    "gfx942": DEFAULT_COMPILED_KIDS_GFX942,
    "gfx1250": DEFAULT_COMPILED_KIDS_GFX1250,
}


DEFAULT_COMPILED_KIDS = frozenset(
    ("a16w16", gfx, kid)
    for gfx, kids in DEFAULT_COMPILED_KIDS_BY_ARCH.items()
    for kid in kids
)

DEFAULT_COMPILED_KIDS_BY_NAMESPACE = {
    (gfx, cu): DEFAULT_COMPILED_KIDS_BY_ARCH[gfx] & table.keys()
    for gfx, tables in KERNEL_REGISTRY["a16w16"].items()
    for cu, table in tables.items()
}


def default_compiled_kids_for_arch(arches, *, cu_num=None):
    arches = set(arches or OPUS_KERNEL_TAGS_BY_ARCH_FAMILY)
    if cu_num is not None:
        return frozenset(
            (key.family, key.gfx, key.kid)
            for gfx in arches
            for key in default_compiled_keys(gfx, cu_num)
        )
    return frozenset(
        ("a16w16", gfx, kid)
        for gfx in arches
        for kid in DEFAULT_COMPILED_KIDS_BY_ARCH.get(gfx, ())
    )


# Map each architecture and interface to its registered kernel tags.
# An empty set means that the interface exists but has no kernel on that arch.
OPUS_KERNEL_TAGS_BY_ARCH_FAMILY = {
    "gfx950": {
        "a16w16": frozenset(
            {
                "a16w16",
                "a16w16_flatmm",
                "a16w16_flatmm_splitk",
                "a16w16_mono_tile",
                "a16w16_persistent",
                "a16w16_4wave",
                "a16w16_4wave_ws",
            }
        ),
        "a8w8": frozenset({"a8w8"}),
        "a8w8_blockscale": frozenset({"a8w8_scale"}),
        # Keep in step with _A8W8_MXSCALE_BMM_TAGS in aiter/ops/opus/launch_plan.py.
        # They are two hand-maintained copies of the same list and both are
        # consulted, this one first: get_kernel_instance rejects a kid whose tag
        # is missing here before the plan builder ever checks its own copy. A tag
        # added to only one of them therefore looks like "no registered OPUS
        # kernel", which reads as a missing kernel rather than a missing list
        # entry -- that is exactly how all 133 preshuffled rows were dropped
        # while the kids were present in kernels_list the whole time.
        "a8w8_mxscale_bmm": frozenset(
            {
                "a8w8_mxscale_bmm_flatmm_splitk",
                "a8w8_mxscale_bmm_fused",
                "a8w8_mxscale_bmm_minterleave",
                "a8w8_mxscale_bmm_mouter",
                "a8w8_mxscale_bmm_mouter_tunable",
                "a8w8_mxscale_bmm_pipeline",
                "a8w8_mxscale_bmm_wave8n2",
                "a8w8_mxscale_bmm_wave4m2_selfload",
                # The preshuffled-B families: unreachable upstream, where gfx950
                # preshuffle is off, but every row of the preshuffled tuned table
                # names one.
                "a8w8_mxscale_bmm_bpreshuffle_bdirect",
                "a8w8_mxscale_bmm_bpreshuffle_bdirect_tilen",
                "a8w8_mxscale_bmm_bpreshuffle_blds",
                "a8w8_mxscale_bmm_bpreshuffle_allwave",
                "a8w8_mxscale_bmm_bpreshuffle_wave8n4",
                "a8w8_mxscale_bmm_bpreshuffle_wavetm1",
                "a8w8_mxscale_bmm_bpreshuffle_wavetm1_blds",
                "a8w8_mxscale_bmm_bpreshuffle_wave1",
                "a8w8_mxscale_bmm_bpreshuffle_compact",
                "a8w8_mxscale_bmm_pipeline_bpreshuffle",
                "a8w8_mxscale_bmm_compact",
            }
        ),
        "a8w8_blockscale_bpreshuffle": frozenset(
            {"a8w8_blockscale_mxscale_gemm_bpreshuffle"}
        ),
        "a8w8_blockscale_mxfp8": frozenset({"a8w8_blockscale_mxfp8"}),
        "a8w8_mxfp8": A8W8_MXFP8_TAGS,
        "a8w8_mxfp8_bpreshuffle": A8W8_MXFP8_BPRESHUFFLE_TAGS,
        "a4w4": A4W4_TAGS | A4W4_BPRESHUFFLE_TAGS,
    },
    "gfx942": {
        "a16w16": frozenset(
            {
                "a16w16_em3en4_lds1_pgr2_sk",
                "a16w16_kbuf1_large_tile",
                "a16w16_kbuf1_sk",
                "a16w16_kbuf2v",
                "a16w16_kbuf2v_bk128",
                "a16w16_kbuf2v_bk128_sk",
                "a16w16_kbuf2v_sk",
                "a16w16_quad_mfma32_kbuf1",
                "a16w16_quad_mfma32_kbuf1_sk",
                "a16w16_wave_k_coop",
                "a16w16_wave_k_coop_accum",
            }
        ),
        "a8w8": frozenset(),
        "a8w8_blockscale": frozenset(),
        "a8w8_mxscale_bmm": frozenset(),
        "a8w8_blockscale_bpreshuffle": frozenset(
            {"a8w8_blockscale_bpreshuffle_singlebuf"}
        ),
        "a8w8_blockscale_mxfp8": frozenset(),
        "a8w8_mxfp8": frozenset(),
        "a8w8_mxfp8_bpreshuffle": frozenset(),
        "a4w4": frozenset(),
    },
    "gfx1250": {
        "a16w16": frozenset(
            {
                "a16w16_cluster_tdm_splitk_ws",
                "a16w16_clusterlaunch_tdm_splitk_fuse",
                "a16w16_clusterlaunch_tdm_splitk_ws",
                "a16w16_4wave_co",
                "a16w16_4wave_wl_co",
                "a16w16_4wave_wlr_co",
            }
        ),
        "a8w8": frozenset(),
        "a8w8_blockscale": frozenset(),
        "a8w8_mxscale_bmm": frozenset(),
        "a8w8_blockscale_bpreshuffle": frozenset(),
        "a8w8_blockscale_mxfp8": frozenset(),
        "a8w8_mxfp8": frozenset(),
        "a8w8_mxfp8_bpreshuffle": frozenset(),
        "a4w4": frozenset(),
    },
}


def canonical_output_dtype(output_dtype) -> str | None:
    """Normalize supported output dtype names for registry lookup."""
    if output_dtype is None:
        return None
    value = str(output_dtype).strip().lower()
    aliases = {
        "bf16": "bf16_t",
        "bfloat16": "bf16_t",
        "bf16_t": "bf16_t",
        "torch.bfloat16": "bf16_t",
        "fp32": "fp32_t",
        "float": "fp32_t",
        "float32": "fp32_t",
        "fp32_t": "fp32_t",
        "torch.float32": "fp32_t",
    }
    return aliases.get(value, value)


def get_kernel_instance(
    arch: str,
    family: str,
    kid: int,
    output_dtype=None,
    *,
    cu_num: int,
) -> OpusGemmInstance | None:
    """Return a kernel registered for ``(family, arch, cu_num, kid, Y.dtype)``."""
    arch = str(arch).lower().split(":", 1)[0]
    # An AOT replay compiles the whole gfx1250 kernel family for the strict
    # target, so fold strict to gfx1250 to resolve the kid (the product is
    # still emitted for the exact strict arch). At runtime the exact identity
    # is kept, so a non-CO kid under strict is rejected (gfx1250-strict).
    if os.environ.get("AITER_AOT_REPLAY") == "1":
        arch = base_gfx_arch(arch)
    family = str(family).lower()
    family_tags = OPUS_KERNEL_TAGS_BY_ARCH_FAMILY.get(arch, {}).get(family)
    if family_tags is None:
        return None

    try:
        kid = int(kid)
    except (TypeError, ValueError):
        return None

    instance = _get_registry_records(family, arch, cu_num).get(kid)
    if (
        instance is None
        or instance.kernel_tag not in family_tags
        or not kernel_enabled_on(instance, cu_num)
    ):
        return None
    instance_arch = (instance.arch_prefix or "gfx950").lower()
    if instance_arch != arch:
        return None

    dtype = canonical_output_dtype(output_dtype)
    if dtype is not None:
        # Workspace reducers own the final cast, so their host dispatch
        # specialization in ``output_dtypes`` is not the Y dtype contract.
        if family == "a16w16" and instance.splitk_workspace_dtype is not None:
            # The current gfx942 BF16-workspace reducer is exact-N and writes
            # BF16 only; the gfx950 4wave workspace launchers write BF16 only
            # (fp32 Y +=: their direct kids, TN).  Other A16 workspace reducers
            # support BF16/FP32 Y.
            allowed = (
                {"bf16_t"}
                if (arch == "gfx942" and instance.splitk_workspace_dtype == "bf16_t")
                or instance.kernel_tag in _A16W16_4WAVE_GFX950_TAGS
                else {"bf16_t", "fp32_t"}
            )
            output_compatible = dtype in allowed
        elif family == "a8w8_mxscale_bmm":
            output_compatible = dtype in {"bf16_t", "fp32_t"}
        else:
            output_compatible = dtype in instance.output_dtypes
        if not output_compatible:
            return None
    if (
        family == "a16w16"
        and arch == "gfx1250"
        and instance.kernel_tag in _A16W16_CO_TAGS
        and not os.path.isfile(co_image_path(CO_KERNELS_JSON, instance))
    ):
        return None
    if (
        family == "a16w16"
        and instance.kernel_tag in _A16W16_4WAVE_GFX950_TAGS
        and not _a16w16_4wave_images_present(instance)
    ):
        return None
    if (
        family in ("a8w8_blockscale_bpreshuffle", "a8w8_blockscale_mxfp8")
        and arch == "gfx950"
        and instance.bpreshuffle_co is not None
        and not os.path.isfile(_gfx950_co_image_path(instance.bpreshuffle_co))
    ):
        return None
    return instance


def kernel_needs_external_workspace(
    arch: str, family: str, kid: int, *, cu_num: int
) -> bool:
    """Return whether a registered kernel requires caller-owned workspace.

    Unknown logical keys are errors rather than ``False``: treating an unknown
    kid as a non-workspace kernel would let a caller launch it without the
    allocation required for memory safety.  Capability comes from the existing
    selected kernel instance, never from a numeric kid range or tag substring.
    The registry includes all enabled two-stage reducers. If the experimental
    gfx1250 fused family is re-enabled, its first SplitK-1 WGs also publish
    external partial tiles and therefore enter this same capability set.
    """
    instance = get_kernel_instance(arch, family, kid, cu_num=cu_num)
    if instance is None:
        raise KeyError(
            f"unknown OPUS kernel (arch={arch!r}, family={family!r}, kid={kid!r})"
        )
    return instance.splitk_workspace_dtype is not None and not instance.direct_only


def _opus_sidecar_path():
    """Return the on-disk path of the subset-compile sidecar.

    Lives in ``{bd_dir}/`` (one level above the per-module build dir) so
    it survives ``aiter.jit.core.clear_build("module_deepgemm_opus")`` --
    which ``build_module()`` calls when ``AITER_REBUILD == 1`` -- and
    seeds the last successfully compiled set into the next codegen.
    The tuner passes new candidates through ``--extra_kernel_keys``; it does not
    advance this file before compiling. JIT atomically copies the generated
    sidecar back here after installing the .so, independently of source-cache
    publication. Its adjacent ``.receipt`` binds the contents to that binary;
    the tuner requires both to match before skipping a rebuild. Runtime exact
    dispatch resolves the caller-selected kid without reading this file.
    """
    # Import lazily to avoid circular import at module load (aiter imports
    # opus_gemm_common, opus_gemm_common imports aiter.jit.core).
    from aiter.jit.core import bd_dir

    return os.path.join(bd_dir, "compiled_kids_opus.json")
