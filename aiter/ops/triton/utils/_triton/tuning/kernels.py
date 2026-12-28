# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""One function per tunable kernel, registered with @kernel(...), which only carries metadata.

Every kernel function has the same layout: imports -> inputs -> call -> optional should_skip
-> return (call, inputs, should_skip).

  call(config, *inputs)  one launch of the public wrapper. config is a fresh deep copy per
                         launch (the wrappers mutate it), or None, which makes the wrapper use
                         the installed config (that is the baseline). Output resets and derived
                         keys belong here. The tensors are explicit arguments because the
                         benchmark rotates cold copies of them.
  inputs                 the tensors call takes; outputs are preallocated so nothing is
                         allocated per launch.
  should_skip(config)    True for a candidate the kernel would reject: its own asserts, or a
                         buffer count its wrapper clamps so the candidate only repeats another
                         one. None when the kernel has no rule of its own.

K is the logical element count everywhere, as the input generators take it: fp4 tensors hold
K // 2 bytes and the config files of fp4 families are named by the logical K.
torch / aiter / op_tests are imported inside the functions only.

To add a kernel, copy the nearest function below, change its inputs and launch, and register
it with its config family and where its gluon path exists:

    @kernel("GEMM-FOO", gluon_archs=("gfx1250", "gfx1250-strict",), gluon_default_archs=("gfx1250", "gfx1250-strict",))
    def gemm_foo(shape, backend):
        import torch

        from aiter.ops.triton.gemm.basic.gemm_foo import gemm_foo as gemm
        from op_tests.triton_tests.gemm.basic.test_gemm_foo import generate_gemm_foo_inputs

        M, N, K = shape["M"], shape["N"], shape["K"]
        x, w, y = generate_gemm_foo_inputs(M, N, K, torch.bfloat16, output=True)

        def call(config, x, w, y):
            return gemm(x, w, dtype=torch.bfloat16, y=y, config=config, backend=backend)

        def should_skip(config):
            return config["BLOCK_SIZE_K"] % 64 != 0  # whatever the kernel asserts

        return call, (x, w, y), should_skip
"""

import argparse
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

from _utils import cdiv, next_pow2, specialized_filename

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 6)))
KERNELS = {}


@dataclass(frozen=True)
class KernelSpec:
    name: str
    # the kernel function: (shape, backend) -> (call, inputs, should_skip)
    setup: Callable
    # the config family, exactly as the kernel's _get_config passes it
    config_name: str
    # ("B", "M", "N", "K") for batched kernels
    dims: tuple = ("M", "N", "K")
    # bits per element of A and B as they sit in LDS (scales not counted)
    bits: tuple = (16, 16)
    # archs where backend="gluon" can run at all
    gluon_archs: tuple = ()
    # archs where the wrapper picks gluon when no backend is given
    gluon_default_archs: tuple = ()
    # False: the wrapper takes no backend= and picks by arch
    backend_kwarg: bool = True
    # M bounds the kernel's _get_config passes (None: the file's M_BOUNDS or the standard list)
    bounds: tuple | None = None
    # DEFAULT.json keys the gluon wrapper never reads
    gluon_ignored_keys: tuple = ()
    # gluon-only candidate lists, for keys that mean something else there or that the inputs fix
    gluon_candidates: dict = field(default_factory=dict)
    # (config) -> (ctas_m, ctas_n): how the kernel splits BLOCK_SIZE_M/N over a CTA cluster
    cta_split: Callable | None = None
    # True: the gluon wrapper lowers NUM_BUFFERS to the K tiles of one split, down to 1
    clamps_num_buffers: bool = False
    # True: a path without tl.dot takes BLOCK_SIZE_M/N below space.MIN_DOT_TILE
    vector_tiles: bool = False

    def default_backend(self, arch):
        return "gluon" if arch in self.gluon_default_archs else "triton"

    def supports(self, arch, backend):
        if not self.backend_kwarg:
            return backend == self.default_backend(arch)
        return backend == "triton" or arch in self.gluon_archs


def kernel(config_name, **metadata):
    """Register the decorated kernel function under its own name."""

    def register(setup):
        KERNELS[setup.__name__] = KernelSpec(
            setup.__name__, setup, config_name, **metadata
        )
        return setup

    return register


def get_spec(name):
    if name not in KERNELS:
        raise argparse.ArgumentTypeError(
            f"Unknown kernel {name!r}; choose from {list(KERNELS)}"
        )
    return KERNELS[name]


def ensure_repo_on_path():  # op_tests is not an installed package
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)


def check_backend(spec, arch, backend):
    if not spec.supports(arch, backend):
        raise SystemExit(f"{spec.name}: backend '{backend}' is not available on {arch}")


def flops(shape):
    return 2.0 * shape.get("B", 1) * shape["M"] * shape["N"] * shape["K"]


# resolve_installed(cu_num=_DEVICE_CU): what the wrapper's config=None path reads on this device
_DEVICE_CU = object()


def resolve_installed(spec, shape, backend, cu_num=_DEVICE_CU):
    """The installed config for this shape (raw JSON bucket) and is_tuned, through the real loader.

    cu_num is the tree: by default what the wrapper's config=None path reads on this device;
    None the default tree; a CU count its <cu_num>cu/ tree (the --cu-dir install scope).
    """
    from aiter.ops.triton.utils.gemm_config_utils import get_gemm_config

    scope = {} if cu_num is _DEVICE_CU else {"cu_num": cu_num}
    return get_gemm_config(
        spec.config_name,
        shape["M"],
        shape["N"],
        shape["K"],
        bounds=spec.bounds,
        backend=backend,
        B=shape.get("B"),
        **scope,
    )


def installed_baseline(spec, shape, backend, keys, cu_num=None):
    """The installed config of the tree a sweep installs into (cu_num as in resolve_installed)
    -> (config with only the family's keys, is_tuned, dropped keys, explicit). explicit: the
    launch must pass this config, because the wrapper's config=None path reads another tree on
    this device, or keys had to be dropped."""
    installed, is_tuned = resolve_installed(spec, shape, backend, cu_num=cu_num)
    config = {k: v for k, v in installed.items() if k in keys}
    dropped = sorted(k for k in installed if k not in keys)
    explicit = bool(dropped) or installed != resolve_installed(spec, shape, backend)[0]
    return config, is_tuned, dropped, explicit


def seed_table(spec, backend, shape_nk, cu_num=None):
    """(path, table) to install into: this shape's own file, else a new DEFAULT_FALLBACK table,
    both in the tree cu_num picks (space.config_tree): nothing is read from another tree.
    """
    from space import config_tree

    from aiter.ops.triton.utils.config_utils import load_config_json

    config_dir = config_tree(spec, backend, cu_num)
    path = f"{config_dir}/{specialized_filename(spec.config_name, shape_nk)}"
    table = load_config_json(path, required=False)
    if table is not None:
        return path, table
    default_path = f"{config_dir}/DEFAULT.json"
    default = load_config_json(default_path, required=False)
    if default is None:
        raise SystemExit(f"Required config file doesn't exist: {default_path}")
    return default_path, {
        "DEFAULT_FALLBACK": True,
        **{k: v for k, v in default.items() if k == "M_BOUNDS"},
    }


def family_bounds(spec, backend, shape_nk, cu_num=None):
    """The M bounds the loader walks for this shape: the kernel's explicit bounds, else the
    served file's M_BOUNDS (in the tree cu_num picks), else the standard list."""
    from aiter.ops.triton.utils.gemm_config_utils import STANDARD_M_BOUNDS

    if spec.bounds:
        return tuple(spec.bounds)
    return tuple(
        seed_table(spec, backend, shape_nk, cu_num)[1].get("M_BOUNDS")
        or STANDARD_M_BOUNDS
    )


def add_splitk_block_size(config, K):
    """Mutates config: the triton a16w16-style kernels read SPLITK_BLOCK_SIZE, which the JSON lacks.

    Nothing to add for the baseline (config is None: the wrapper loads the installed config).
    """
    if config is not None and "NUM_KSPLIT" in config:
        config["SPLITK_BLOCK_SIZE"] = cdiv(K, config["NUM_KSPLIT"])
    return config


def tdm_store_lds_bytes(cta_m, cta_n, c_bytes):
    """LDS of the C tile that a gfx1250 Gluon TDM store stages: 8 elements of pad per row,
    none for a row above 1 KB (create_tdm_store_layout)."""
    pad = 8 if cta_n * c_bytes <= 1024 else 0
    return cta_m * (cta_n + pad) * c_bytes


def num_ctas_cta_split(config):
    """num_ctas makes BLOCK_SIZE_M/N a cluster tile; each CTA computes its share of it."""
    if config.get("num_ctas", 1) == 1:
        return 1, 1
    from aiter.ops.triton._gluon_kernels.common.utils import cluster_shape

    block_m = config.get("BLOCK_SIZE_M", config.get("BLOCK_M"))
    block_n = config.get("BLOCK_SIZE_N", config.get("BLOCK_N"))
    return cluster_shape(config["num_ctas"], block_m, block_n)


def a8w8_blockscale_gfx1250_skip(config, K, b_preshuffled):
    """What the gfx1250 Gluon A8W8 blockscale wrapper and kernel assert, and what fits one CTA."""
    from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES
    from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params

    # The split-K the wrapper launches: it can lower NUM_KSPLIT and round the splits.
    launched = compute_splitk_params(dict(config), K)
    block_k, num_buffers = launched["BLOCK_SIZE_K"], config["NUM_BUFFERS"]
    if block_k != min(next_pow2(K), 128):
        return True  # the wrapper asserts BLOCK_SIZE_K == GROUP_K, K rounded up to a power of 2
    k_tiles = cdiv(launched["SPLITK_BLOCK_SIZE"], block_k)
    c_bytes = 4 if launched["NUM_KSPLIT"] > 1 else 2  # fp32 split-K partials, else bf16
    block_m, block_n = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    ctas_m, ctas_n = num_ctas_cta_split(config)
    cta_m, cta_n = block_m // ctas_m, block_n // ctas_n
    if config["num_warps"] not in (2, 4, 8):
        return True  # the warp layouts the kernel has
    if cta_m % 16 or cta_n % 16:
        return True  # 16x16 WMMA tiles per CTA; preshuffled B rows are N // 16
    if max(block_m * block_k, block_n * block_k, block_m * block_n) > 1 << 20:
        return True  # Triton's largest tensor
    if config["num_ctas"] > 1 and config["REGISTER_STORE"] == 2:
        return True  # the coalesced store runs on one CTA
    if num_buffers > max(k_tiles + 1, 2):
        return True  # the wrapper clamps it there anyway
    # LDS of one CTA: A rows of BLOCK_K + 8, B rows of BLOCK_K (+ 8 unless preshuffled),
    # its share of the fp32 B scales and, in the loop that keeps both scales in LDS
    # (B as (N, K), or any B in a cluster), its A scales.
    b_row = block_k + (0 if b_preshuffled else 8)
    a_scales_in_lds = not b_preshuffled or config["num_ctas"] > 1
    lds_bytes = num_buffers * (cta_m * (block_k + 8) + cta_n * b_row)
    lds_bytes += 4 * cta_n + (4 * cta_m if a_scales_in_lds else 0)
    if config["REGISTER_STORE"] == 0:
        # The TDM store stages the C tile in LDS.
        lds_bytes = max(lds_bytes, tdm_store_lds_bytes(cta_m, cta_n, c_bytes))
    return lds_bytes > _LDS_CAP_BYTES["gfx1250"]


@kernel(
    "BATCHED_GEMM-A16W16",
    dims=("B", "M", "N", "K"),
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_ignored_keys=("GROUP_SIZE_M", "matrix_instr_nonkdim"),
)
def batched_gemm_bf16(shape, backend):
    import torch

    from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import (
        batched_gemm_bf16 as gemm,
    )
    from op_tests.triton_tests.gemm.batched.test_batched_gemm_bf16 import (
        generate_batched_gemm_a16w16_inputs,
    )

    B, M, N, K = shape["B"], shape["M"], shape["N"], shape["K"]
    # compute_bound takes no bias
    x, w, bias, y = generate_batched_gemm_a16w16_inputs(
        B, M, N, K, torch.bfloat16, output=True, add_bias=False
    )

    def call(config, x, w, bias, y):
        if backend == "triton":
            add_splitk_block_size(config, K)
        return gemm(
            x, w, bias=bias, dtype=torch.bfloat16, YQ=y, config=config, backend=backend
        )

    def should_skip(config):
        if backend != "gluon":
            return False
        block_k = config["BLOCK_SIZE_K"]
        num_buffers = config.get("NUM_BUFFERS", 2)
        k_tiles = cdiv(cdiv(K, config.get("NUM_KSPLIT", 1)), block_k)
        if block_k % 32:
            return True  # 16x16x32 instructions
        if config.get("kernel_type") == "compute_bound":
            ctas_m, ctas_n = config.get("CTAS_M"), config.get("CTAS_N")
            return bool(
                config["BLOCK_SIZE_M"] not in (128, 256)
                or config["BLOCK_SIZE_N"] not in (64, 128, 256)
                or block_k != 128
                or config["num_warps"] != 4
                or ctas_m not in (1, 2, 4)
                or ctas_n not in (1, 2, 4)
                or config.get("NUM_KSPLIT", 1) != 1
                or num_buffers != 2  # the wrapper clamps 2 to 1 for one K tile
                or M % (ctas_m * config["BLOCK_SIZE_M"])
                or N % (ctas_n * config["BLOCK_SIZE_N"])
                or K % block_k
                or config.get("cache_modifier") is not None  # TDM loads ignore it
            )
        ctas_m, ctas_n = config.get("CTAS_M", 1), config.get("CTAS_N", 1)
        if ctas_m * ctas_n > 1 or config.get("FUSED_STORE"):
            return True  # bandwidth_bound has no CTA clusters and no fused store
        if not config.get("BATCH_FIRST", True):
            return True  # bandwidth_bound always puts the batch on grid axis 0
        return num_buffers > k_tiles  # the wrapper clamps it there anyway

    return call, (x, w, bias, y), should_skip


@kernel(
    "FUSED-BF16-BMM-CAT-QUANT-PAD-MLA",
    dims=("B", "M", "N", "K"),
    backend_kwarg=False,
)
def fused_bf16_bmm_cat_quant_pad_mla(shape, backend):
    """B: query heads per rank, N: kv_lora_rank, K: qk_nope_head_dim."""
    import torch

    from aiter.ops.triton.fusions.fused_bf16_bmm_cat_quant_pad_mla import (
        fused_bf16_bmm_cat_quant_pad_mla as fused,
    )
    from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype
    from op_tests.triton_tests.fusions.test_fused_bf16_bmm_cat_quant_pad_mla import (
        fp8_quant_max,
        generate_inputs,
    )

    B, M, N, K = shape["B"], shape["M"], shape["N"], shape["K"]
    q_nope, w_uk_t, q_pe = generate_inputs(M, B, kv_lora=N, d_nope=K)
    q_scale = torch.ones((), dtype=torch.float32, device="cuda")
    # a multiple of 16 heads for the asm MLA decode, and of B for the wrapper
    padded_heads = math.lcm(B, 16)
    out = torch.empty(
        (M, padded_heads, N + q_pe.shape[-1]),
        dtype=get_fp8_e4m3_dtype(),
        device="cuda",
    )
    fp8_max = fp8_quant_max()

    def call(config, q_nope, w_uk_t, q_pe, q_scale, out):
        return fused(
            q_nope,
            w_uk_t,
            q_pe,
            q_scale,
            padded_heads,
            out=out,
            fp8_max=fp8_max,
            config=config,
        )

    def should_skip(config):
        block_sizes = (config[f"BLOCK_SIZE_{d}"] for d in "MNK")
        return min(block_sizes) < 16  # tl.dot needs 16-wide tiles

    return call, (q_nope, w_uk_t, q_pe, q_scale, out), should_skip


@kernel(
    "FUSED-BF16-BMM-ROPE-CAT-QUANT-PAD-CACHE-MLA",
    dims=("B", "M", "N", "K"),
    backend_kwarg=False,
)
def fused_bf16_bmm_rope_cat_quant_pad_cache_mla(shape, backend):
    """B: query heads per rank, N: kv_lora_rank, K: qk_nope_head_dim. GPT-J
    RoPE, as Kimi-K2."""
    import torch

    from aiter.ops.triton.fusions.fused_bf16_bmm_cat_quant_pad_mla import (
        fused_bf16_bmm_rope_cat_quant_pad_cache_mla as fused,
    )
    from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype
    from op_tests.triton_tests.fusions.test_fused_bf16_bmm_cat_quant_pad_mla import (
        fp8_quant_max,
        generate_inputs,
        generate_rope_cache_inputs,
    )

    B, M, N, K = shape["B"], shape["M"], shape["N"], shape["K"]
    q_nope, w_uk_t, q_pe = generate_inputs(M, B, kv_lora=N, d_nope=K)
    kv_c, k_pe, cos_sin_cache, positions, slot_mapping, kv_cache = (
        generate_rope_cache_inputs(M, kv_lora=N)
    )
    fp8 = get_fp8_e4m3_dtype()
    kv_cache = kv_cache.view(fp8)
    q_scale = torch.ones((), dtype=torch.float32, device="cuda")
    k_scale = torch.ones((), dtype=torch.float32, device="cuda")
    # a multiple of 16 heads for the asm MLA decode, and of B for the wrapper
    padded_heads = math.lcm(B, 16)
    out = torch.empty((M, padded_heads, N + q_pe.shape[-1]), dtype=fp8, device="cuda")
    fp8_max = fp8_quant_max()

    # The cache write is idempotent, so the timed calls need no reset.
    def call(config, q_nope, w_uk_t, q_pe, q_scale, out, kv_c, k_pe, kv_cache):
        return fused(
            q_nope,
            w_uk_t,
            q_pe,
            q_scale,
            kv_c,
            k_pe,
            kv_cache,
            slot_mapping,
            k_scale,
            positions,
            cos_sin_cache,
            False,
            padded_heads,
            out=out,
            fp8_max=fp8_max,
            config=config,
        )

    def should_skip(config):
        block_sizes = (config[f"BLOCK_SIZE_{d}"] for d in "MNK")
        return min(block_sizes) < 16  # tl.dot needs 16-wide tiles

    inputs = (q_nope, w_uk_t, q_pe, q_scale, out, kv_c, k_pe, kv_cache)
    return call, inputs, should_skip


@kernel(
    "GEMM-A16W16",
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_ignored_keys=("persistent",),
    cta_split=num_ctas_cta_split,
    clamps_num_buffers=True,
)
def gemm_a16w16(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16 as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w16 import (
        generate_gemm_a16w16_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, bias, _, y = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, output=True, bias=True
    )

    def call(config, x, w, bias, y):
        if backend == "triton":
            add_splitk_block_size(config, K)
        return gemm(
            x, w, bias=bias, dtype=torch.bfloat16, y=y, config=config, backend=backend
        )

    def should_skip(config):
        if backend != "gluon":
            return False
        from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES

        block_m, block_n = config["BLOCK_M"], config["BLOCK_N"]
        block_k, num_buffers = config["BLOCK_K"], config["NUM_BUFFERS"]
        k_tiles = cdiv(K, block_k)
        ctas_m, ctas_n = num_ctas_cta_split(config)
        cta_m, cta_n = block_m // ctas_m, block_n // ctas_n
        if block_k % 32:
            return True  # 16x16x32 instructions
        if config["num_ctas"] > 1 and (cta_m % 16 or cta_n % 16):
            return True  # a cluster gives each CTA whole 16x16 WMMA tiles
        if max(block_m * block_k, block_n * block_k, block_m * block_n) > 1 << 20:
            return True  # Triton's largest tensor
        if config["TDM_FUSION"] and config["num_warps"] < 2:
            return True  # the fused TDM load gives each of its two copies half of the warps
        if config["num_ctas"] > 1 and config["REGISTER_STORE"] == 2:
            return True  # the coalesced store runs on one CTA
        if config["READ_AHEAD"]:
            if k_tiles - 2 < 2:
                return True  # the wrapper runs it as READ_AHEAD 0
            if num_buffers > max(k_tiles - 2, 2):
                return True  # the wrapper clamps it there anyway
        elif num_buffers > max(k_tiles, 2):
            return True  # the wrapper clamps it there anyway (to 1 buffer for 1 K tile)
        # The buffers the wrapper launches with.
        num_buffers = min(num_buffers, k_tiles - 2 if config["READ_AHEAD"] else k_tiles)

        def padded_bytes(buffers, rows, cols, interval, pad):
            # The kernel's PaddedSharedLayout: pad elements after each interval but the last.
            elements = buffers * rows * cols
            return 2 * (elements + pad * (elements // interval - 1))

        # LDS of one CTA. One config file serves all four layouts, so take the worst one:
        # A stored (M, K) or (K, M), B stored (N, K) or (K, N). The wrapper reads an A of
        # one row as (M, K).
        a_bytes = padded_bytes(num_buffers, cta_m, block_k, min(block_k, 512), 8)
        if M > 1:
            a_bytes = max(
                a_bytes,
                padded_bytes(num_buffers, block_k, cta_m, min(cta_m, 512), 8),
            )
        b_bytes = max(
            padded_bytes(num_buffers, cta_n, block_k, min(block_k, 512), 8),
            padded_bytes(num_buffers, block_k, cta_n, min(cta_n, 512), 16),
        )
        lds_bytes = a_bytes + b_bytes
        if config["REGISTER_STORE"] == 0:
            # The C tile reuses the LDS of the A and B tiles.
            lds_bytes = max(lds_bytes, tdm_store_lds_bytes(cta_m, cta_n, 2))
        return lds_bytes > _LDS_CAP_BYTES["gfx1250"]

    return call, (x, w, bias, y), should_skip


@kernel(
    "GEMM-A16W16-PERSISTENT",
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
)
def gemm_a16w16_persistent(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16 as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w16 import (
        generate_gemm_a16w16_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, bias, _, y = generate_gemm_a16w16_inputs(
        M, N, K, torch.bfloat16, output=True, bias=True
    )

    def call(config, x, w, bias, y):
        if backend == "triton":
            add_splitk_block_size(config, K)
        return gemm(
            x,
            w,
            bias=bias,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            backend=backend,
            persistent=True,
        )

    def should_skip(config):
        if backend == "triton":
            return config.get("NUM_KSPLIT", 1) != 1  # the wrapper forces NUM_KSPLIT=1
        block_k = config["BLOCK_K"]
        num_buffers = config.get("NUM_BUFFERS", 2)
        k_tiles = cdiv(cdiv(K, config.get("NUM_KSPLIT", 1)), block_k)
        if block_k % 32:
            return True  # 16x16x32 instructions
        if num_buffers < 2:
            return True  # the wrapper raises it to 2 anyway
        return num_buffers > k_tiles + 1  # the wrapper clamps it there anyway

    return call, (x, w, bias, y), should_skip


@kernel("GEMM-A16W16-ATOMIC", backend_kwarg=False)
def gemm_a16w16_atomic(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w16_atomic import (
        gemm_a16w16_atomic as gemm,
    )
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w16 import (
        generate_gemm_a16w16_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, _, _, y = generate_gemm_a16w16_inputs(M, N, K, torch.bfloat16, output=True)

    def call(config, x, w, y):
        y.zero_()  # the kernel adds its split-K partials into y with atomics
        add_splitk_block_size(config, K)
        return gemm(x, w, dtype=torch.bfloat16, y=y, config=config)

    return call, (x, w, y), None


@kernel("GEMM-A16W32", bits=(16, 48), backend_kwarg=False, vector_tiles=True)
def gemm_a16w32(shape, backend):
    from aiter.ops.triton.gemm.basic.gemm_a16w32 import gemm_a16w32 as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w32 import (
        generate_gemm_a16w32_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    # the bf16x3 kernel keeps three bf16 weight tiles in LDS, hence bits=(16, 48)
    x, w, w_bf16x3, y = generate_gemm_a16w32_inputs(M, N, K, output=True)

    def call(config, x, w, w_bf16x3, y):
        return gemm(x, w, w_bf16x3, y=y, config=config)

    def should_skip(config):
        if config.get("kernel_type") != "bandwidth_bound":
            # tl.dot in the bf16x3 kernel needs blocks of 16 or more in each dimension.
            return min(config[f"BLOCK_SIZE_{d}"] for d in "MNK") < 16
        # The fp32 FMA kernel computes one row of W in each program (BLOCK_SIZE_N 1),
        # with no split-K and no tile swizzle. It keeps a BLOCK_SIZE_M x BLOCK_SIZE_K
        # fp32 sum: at most 256 values per thread of a wave64, as exceeds_registers.
        return (
            config["BLOCK_SIZE_N"] != 1
            or config.get("NUM_KSPLIT", 1) != 1
            or config.get("GROUP_SIZE_M", 1) != 1
            or config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            > 256 * 64 * config["num_warps"]
        )

    return call, (x, w, w_bf16x3, y), should_skip


@kernel("GEMM-A16W16-gated", backend_kwarg=False, bounds=(64, 128, 256, 512, 2048))
def gemm_a16w16_gated(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w16_gated import gemm_a16w16_gated as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w16_gated import (
        generate_gemm_a16w16_gated_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, _, y = generate_gemm_a16w16_gated_inputs(M, N, K, torch.bfloat16, output=True)

    def call(config, x, w, y):
        return gemm(x, w, dtype=torch.bfloat16, y=y, config=config)

    return call, (x, w, y), None


@kernel("GEMM-A16W8_BLOCKSCALE", bits=(16, 8), backend_kwarg=False)
def gemm_a16w8_blockscale(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import (
        gemm_a16w8_blockscale as gemm,
    )
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w8_blockscale import (
        generate_gemm_a16w8_blockscale_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, _, w, w_scale, y = generate_gemm_a16w8_blockscale_inputs(
        M, N, K, 128, 128, dtype=torch.bfloat16, output=True, shuffle=False
    )

    def call(config, x, w, w_scale, y):
        return gemm(
            x, w, w_scale, dtype=torch.bfloat16, y=y, prequant=False, config=config
        )

    def should_skip(config):
        return config["BLOCK_SIZE_K"] != 128  # the scale block is 128 wide

    return call, (x, w, w_scale, y), should_skip


@kernel("GEMM-A16W8_BLOCKSCALE_PRESHUFFLED", bits=(16, 8), backend_kwarg=False)
def gemm_a16w8_blockscale_preshuffle(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w8_blockscale import (
        gemm_a16w8_blockscale_preshuffle as gemm,
    )
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w8_blockscale import (
        generate_gemm_a16w8_blockscale_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, _, w, w_scale, y = generate_gemm_a16w8_blockscale_inputs(
        M, N, K, 128, 128, dtype=torch.bfloat16, output=True, shuffle=True
    )

    def call(config, x, w, w_scale, y):
        return gemm(
            x, w, w_scale, dtype=torch.bfloat16, y=y, prequant=False, config=config
        )

    def should_skip(config):
        return config["BLOCK_SIZE_K"] != 128  # the scale block is 128 wide

    return call, (x, w, w_scale, y), should_skip


@kernel("GEMM-A16WFP4", bits=(16, 4), backend_kwarg=False)
def gemm_a16wfp4(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16wfp4 import gemm_a16wfp4 as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_a16wfp4 import (
        generate_gemm_a16wfp4_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, _, _, w_scales, _, y = generate_gemm_a16wfp4_inputs(
        M,
        N,
        K,
        output=True,
        atomic_add=False,
        dtype=torch.bfloat16,
        layout="TN",
        shuffle=False,
    )

    def call(config, x, w, w_scales, y):
        return gemm(
            x, w, w_scales, atomic_add=False, dtype=torch.bfloat16, y=y, config=config
        )

    return call, (x, w, w_scales, y), None


# The kernel dequantizes the int4 weight tile to 16 bits before it goes to LDS.
@kernel("GEMM-A16W4", bits=(16, 16), backend_kwarg=False)
def gemm_a16w4(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a16w4 import gemm_a16w4 as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_a16w4 import (
        generate_gemm_a16w4_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    # Per-channel scales when K is not a multiple of the group size, as the benchmark does.
    group_size = 128 if K % 128 == 0 else -1
    x, w, w_scales, _, _, _, y, _ = generate_gemm_a16w4_inputs(
        M, N, K, group_size=group_size, dtype=torch.bfloat16, output=True
    )

    def call(config, x, w, w_scales, y):
        return gemm(x, w, w_scales, y=y, config=config)

    def should_skip(config):
        # tl.dot needs blocks of 16 or more in each dimension.
        block = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K")
        return min(config[key] for key in block) < 16

    return call, (x, w, w_scales, y), should_skip


@kernel("GEMM-A8W8", bits=(8, 8), gluon_archs=("gfx950",))
def gemm_a8w8(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8 as gemm
    from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
    from aiter.ops.triton.utils.types import get_fp8_dtypes
    from op_tests.triton_tests.gemm.basic.test_gemm_a8w8 import (
        generate_gemm_a8w8_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    _, fp8 = get_fp8_dtypes()
    x, _, w, x_scale, w_scale, _, y = generate_gemm_a8w8_inputs(
        M, N, K, in_dtype=fp8, out_dtype=torch.bfloat16, layout="TN", output=True
    )

    def call(config, x, w, x_scale, w_scale, y):
        if config is not None and backend == "triton":
            compute_splitk_params(
                config, K
            )  # mutates: derives SPLITK_BLOCK_SIZE, may shrink BK
        return gemm(
            x,
            w,
            x_scale,
            w_scale,
            bias=None,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            backend=backend,
        )

    return call, (x, w, x_scale, w_scale, y), None


@kernel("GEMM-A8W8_PRESHUFFLED", bits=(8, 8))
def gemm_a8w8_preshuffle(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8_preshuffle as gemm
    from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
    from aiter.ops.triton.utils.types import get_fp8_dtypes
    from op_tests.triton_tests.gemm.basic.test_gemm_a8w8 import (
        generate_gemm_a8w8_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    _, fp8 = get_fp8_dtypes()
    x, _, w, x_scale, w_scale, _, y = generate_gemm_a8w8_inputs(
        M,
        N,
        K,
        in_dtype=fp8,
        out_dtype=torch.bfloat16,
        layout="TN",
        output=True,
        shuffle=True,
    )

    def call(config, x, w, x_scale, w_scale, y):
        if config is not None:
            compute_splitk_params(
                config, K
            )  # mutates: derives SPLITK_BLOCK_SIZE, may shrink BK
        return gemm(
            x,
            w,
            x_scale,
            w_scale,
            bias=None,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            backend=backend,
        )

    def should_skip(config):
        return config["BLOCK_SIZE_N"] % 16 != 0 or config["BLOCK_SIZE_K"] % 32 != 0

    return call, (x, w, x_scale, w_scale, y), should_skip


@kernel(
    "GEMM-A8W8_BLOCKSCALE",
    bits=(8, 8),
    gluon_archs=("gfx950", "gfx1250", "gfx1250-strict"),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_candidates={
        "num_stages": [2, 3, 4, 6],  # gfx950 gluon reads it as NUM_STAGES, at least 2
    },
    cta_split=num_ctas_cta_split,
)
def gemm_a8w8_blockscale(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale as gemm,
    )
    from aiter.ops.triton.utils._triton import arch_info
    from op_tests.triton_tests.gemm.basic.test_gemm_a8w8_blockscale import (
        generate_gemm_a8w8_blockscale_inputs,
    )

    arch = arch_info.get_arch()
    M, N, K = shape["M"], shape["N"], shape["K"]
    x, _, w, _, x_scale, w_scale, y = generate_gemm_a8w8_blockscale_inputs(
        M, N, K, 128, 128, dtype=torch.bfloat16, layout="TN", output=True, shuffle=False
    )

    def call(config, x, w, x_scale, w_scale, y):
        return gemm(
            x,
            w,
            x_scale,
            w_scale,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            backend=backend,
        )

    def should_skip(config):
        if config["BLOCK_SIZE_K"] != 128:
            return True  # the scale block is 128 wide
        if (
            backend == "gluon" and arch == "gfx950"
        ):  # that kernel has three fixed tiles, 4 warps
            tile = (config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"])
            return (
                tile not in {(64, 128), (128, 128), (128, 256)}
                or config["num_warps"] != 4
            )
        if backend == "gluon":
            return a8w8_blockscale_gfx1250_skip(config, K, b_preshuffled=False)
        return False

    return call, (x, w, x_scale, w_scale, y), should_skip


@kernel(
    "GEMM-A8W8_BLOCKSCALE_PRESHUFFLED",
    bits=(8, 8),
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_ignored_keys=("kernel_type",),  # gfx1250 has one blockscale kernel
    cta_split=num_ctas_cta_split,
)
def gemm_a8w8_blockscale_preshuffle(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale_preshuffle as gemm,
    )
    from op_tests.triton_tests.gemm.basic.test_gemm_a8w8_blockscale import (
        generate_gemm_a8w8_blockscale_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, _, w, _, x_scale, w_scale, y = generate_gemm_a8w8_blockscale_inputs(
        M, N, K, 128, 128, dtype=torch.bfloat16, layout="TN", output=True, shuffle=True
    )

    def call(config, x, w, x_scale, w_scale, y):
        return gemm(
            x,
            w,
            x_scale,
            w_scale,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            backend=backend,
        )

    def should_skip(config):
        if config["BLOCK_SIZE_K"] != 128:
            return True  # the scale block is 128 wide
        return backend == "gluon" and a8w8_blockscale_gfx1250_skip(
            config, K, b_preshuffled=True
        )

    return call, (x, w, x_scale, w_scale, y), should_skip


@kernel("GEMM-A8W8_PER_TOKEN_SCALE", bits=(8, 8), backend_kwarg=False)
def gemm_a8w8_per_token_scale(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a8w8_per_token_scale import (
        gemm_a8w8_per_token_scale as gemm,
    )
    from op_tests.triton_tests.gemm.basic.test_gemm_a8w8_per_token_scale import (
        generate_gemm_a8w8_per_token_scale_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, x_scale, w_scale, y = generate_gemm_a8w8_per_token_scale_inputs(
        M, N, K, dtype=torch.bfloat16, layout="TN", output=True
    )

    def call(config, x, w, x_scale, w_scale, y):
        return gemm(x, w, x_scale, w_scale, dtype=torch.bfloat16, y=y, config=config)

    return call, (x, w, x_scale, w_scale, y), None


@kernel("GEMM-A8WFP4", bits=(8, 4), backend_kwarg=False)
def gemm_a8wfp4(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_a8wfp4 import gemm_a8wfp4 as gemm
    from aiter.ops.triton.utils.types import get_fp8_dtypes
    from op_tests.triton_tests.gemm.basic.test_gemm_a8wfp4 import (
        generate_gemm_a8wfp4_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    _, fp8 = get_fp8_dtypes()
    x, w, x_scales, w_scales, _, _, y = generate_gemm_a8wfp4_inputs(
        M, N, K, fp8, torch.float16, layout="TN", output=True
    )

    def call(config, x, w, x_scales, w_scales, y):
        add_splitk_block_size(config, K)
        return gemm(x, w, y, x_scales, w_scales, dtype=torch.float16, config=config)

    return call, (x, w, x_scales, w_scales, y), None


@kernel("GEMM-AFP4WFP4", bits=(4, 4), gluon_archs=("gfx950",))
def gemm_afp4wfp4(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4 as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_afp4wfp4 import (
        generate_gemm_afp4wfp4_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, _, w, _, _, x_scales, w_scales, _, y = generate_gemm_afp4wfp4_inputs(
        M,
        N,
        K,
        torch.bfloat16,
        output=True,
        shuffle_scales_fg=False,
        shuffle_weight_fg=False,
    )

    def call(config, x, w, x_scales, w_scales, y):
        return gemm(
            x,
            w,
            x_scales,
            w_scales,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            backend=backend,
        )

    def should_skip(config):
        if backend != "triton":
            return False
        return (
            config["BLOCK_SIZE_K"] < 128
        )  # the triton wrapper raises it to 128 anyway

    return call, (x, w, x_scales, w_scales, y), should_skip


@kernel("GEMM-A16WFP4", bits=(16, 4), backend_kwarg=False)
def gemm_afp4wfp4_pre_quant_atomic(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4_pre_quant_atomic import (
        gemm_afp4wfp4_pre_quant as gemm,
    )
    from op_tests.triton_tests.gemm.basic.test_gemm_a16wfp4 import (
        generate_gemm_a16wfp4_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, _, _, w_scales, _, y = generate_gemm_a16wfp4_inputs(
        M,
        N,
        K,
        output=True,
        atomic_add=True,
        dtype=torch.float32,
        layout="TN",
        shuffle=False,
    )

    def call(config, x, w, w_scales, y):
        y.zero_()  # the kernel adds its split-K partials into y with atomics
        return gemm(x, w, w_scales, dtype=torch.float32, y=y, config=config)

    return call, (x, w, w_scales, y), None


@kernel(
    "GEMM-AFP4WFP4_PRESHUFFLED",
    bits=(4, 4),
    gluon_candidates={"SCALE_MODE": ["n8k0"]},
    cta_split=num_ctas_cta_split,
    clamps_num_buffers=True,
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    backend_kwarg=False,
    bounds=(4, 8, 16, 31, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
)
def gemm_afp4wfp4_preshuffle(shape, backend):
    import torch
    from space import SEARCH_SPACE

    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
        gemm_afp4wfp4_preshuffle as gemm,
    )
    from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES
    from op_tests.triton_tests.gemm.basic.test_gemm_afp4wfp4 import (
        generate_gemm_afp4wfp4_inputs,
    )

    M, N, K = shape["M"], shape["N"], shape["K"]
    # The quant kernels give shuffle_scale (n8k0) scales, the layout callers pass.
    scale_mode = "n8k0"
    x, _, w, _, _, x_scales, w_scales, _, y = generate_gemm_afp4wfp4_inputs(
        M,
        N,
        K,
        torch.bfloat16,
        output=True,
        shuffle_scales_fg=True,
        shuffle_weight_fg=True,
        scale_mode=scale_mode,
    )

    def call(config, x, w, x_scales, w_scales, y):
        return gemm(
            x,
            w,
            x_scales,
            w_scales,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            scale_mode=scale_mode,
        )

    def should_skip(config):
        block_m, block_n, block_k = (
            config["BLOCK_SIZE_M"],
            config["BLOCK_SIZE_N"],
            config["BLOCK_SIZE_K"],
        )
        ctas_m, ctas_n = num_ctas_cta_split(config)
        cta_m, cta_n = (
            block_m // ctas_m,
            block_n // ctas_n,
        )  # one CTA's share of the tile
        if K % 256:
            return True  # the preshuffled scales come in whole 256-wide K chunks
        if (M < 32) != (block_m <= 16):
            return True  # x_scales are un-shuffled below M=32: BLOCK_SIZE_M <= 16 there, >= 32 above
        if M >= 32 and (cta_m < 32 or cta_m % 32):
            return True  # preshuffled scales come in 32-row stripes per CTA
        if cta_n % 32:
            return True  # w_scales come in 32-row stripes per CTA
        if backend == "triton":
            return block_k < 128  # the triton wrapper raises it to 128 anyway
        if block_k % 256:
            return True  # the TDM kernel needs 256-wide K tiles
        if config["num_warps"] not in (2, 4, 8):
            return True  # the only warp layouts the kernel has
        num_ksplit = config["NUM_KSPLIT"]
        if config["num_ctas"] > 1 and config["REGISTER_STORE"] == 2:
            return True  # the coalesced store runs on one CTA

        def launched_split(candidate):
            # (K tiles of one split, splits), rounded as the wrapper does.
            tiles = cdiv(cdiv(K, candidate), block_k)
            return tiles, cdiv(K, tiles * block_k)

        k_tiles, splits = launched_split(num_ksplit)
        if any(
            launched_split(smaller) == (k_tiles, splits)
            for smaller in SEARCH_SPACE["NUM_KSPLIT"]
            if smaller < num_ksplit and K % smaller == 0
        ):
            return True  # a smaller NUM_KSPLIT candidate launches the same kernel
        c_bytes = 4 if splits > 1 else 2  # fp32 split-K partials, else bf16
        if (
            config["REGISTER_STORE"] == 0
            and tdm_store_lds_bytes(cta_m, cta_n, c_bytes) > _LDS_CAP_BYTES["gfx1250"]
        ):
            return True  # the TDM store stages the C tile in LDS
        # The wrapper clamps NUM_BUFFERS to k_tiles; the smallest candidate stays for one K tile.
        return config["NUM_BUFFERS"] > max(k_tiles, 2)

    return call, (x, w, x_scales, w_scales, y), should_skip


@kernel(
    "GEMM-AFP8WFP8_PRESHUFFLED",
    bits=(8, 8),
    gluon_candidates={"SCALE_MODE": ["block"]},
    cta_split=num_ctas_cta_split,
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
)
def gemm_afp8wfp8_preshuffle(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import (
        gemm_afp8wfp8_preshuffle as gemm,
    )
    from aiter.ops.triton.utils._triton.arch_info import _LDS_CAP_BYTES
    from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
    from op_tests.triton_tests.gemm.basic.test_gemm_afp8wfp8 import generate_inputs

    M, N, K = shape["M"], shape["N"], shape["K"]
    # Callers pass block scales (128-element activation groups, 128x128 weight blocks).
    scale_mode = "block"
    x, _, w_kernel, _, x_scales, w_scales = generate_inputs(
        M, N, K, shuffle=True, x_scale_group_size=128
    )
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)

    def call(config, x, w_kernel, x_scales, w_scales, y):
        if config is not None and backend == "triton":
            compute_splitk_params(
                config, K
            )  # mutates: derives SPLITK_BLOCK_SIZE, may shrink BK
        return gemm(
            x,
            w_kernel,
            x_scales,
            w_scales,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            x_scale_group_size=128,
            backend=backend,
            scale_mode=scale_mode,
        )

    def should_skip(config):
        if backend != "gluon":
            return False
        block_m, block_n, block_k = (
            config["BLOCK_SIZE_M"],
            config["BLOCK_SIZE_N"],
            config["BLOCK_SIZE_K"],
        )
        num_buffers = config["NUM_BUFFERS"]
        split_k = cdiv(K, config["NUM_KSPLIT"])
        k_tiles = cdiv(split_k, block_k)
        # The output: fp32 split-K partials, else bf16.
        c_bytes = 4 if config["NUM_KSPLIT"] > 1 else 2
        ctas_m, ctas_n = num_ctas_cta_split(config)
        cta_m, cta_n = (
            block_m // ctas_m,
            block_n // ctas_n,
        )  # one CTA's share of the tile
        if config["num_warps"] not in (2, 4, 8):
            return True  # the only warp layouts the kernel has
        if block_k % 128 or block_k > 1024:
            return True  # 128-wide K tiles; an A row must fit the 1 KB LDS pad interval
        if cta_m % 16 or cta_n % 16:
            return True  # 16x16 WMMA tiles per CTA; the preshuffled B is indexed in N // 16
        if max(block_m * block_k, block_n * block_k, block_m * block_n) > 1 << 20:
            return True  # Triton's largest tensor
        # LDS of one CTA: the A tiles (16 bytes of pad per row), the B tiles, one B-scale
        # slab of the cluster tile and one A-scale slab. Only transposed x_scales use the
        # A-scale slab (up to 32 KiB, else the kernel reads them from memory), but they
        # share this config.
        k_groups = max(1, k_tiles * block_k // 128)
        scale_cols = 1 << (k_groups - 1).bit_length()
        scale_bytes = max(1, block_n // 128) * scale_cols
        if k_groups * cta_m <= 32768:
            scale_bytes += scale_cols * cta_m
        lds_bytes = (
            num_buffers * (cta_m + cta_n) * block_k
            + (num_buffers * cta_m - 1) * 16
            + scale_bytes
        )
        if lds_bytes > _LDS_CAP_BYTES["gfx1250"]:
            return True
        if (
            config["REGISTER_STORE"] == 0
            and tdm_store_lds_bytes(cta_m, cta_n, c_bytes) > _LDS_CAP_BYTES["gfx1250"]
        ):
            return True  # the TDM store stages the C tile in the LDS of the finished input tiles
        if num_buffers < 2:
            return True  # the wrapper raises it to 2 anyway
        if num_buffers > k_tiles + 1:
            return True  # the wrapper clamps it there anyway
        if config["num_ctas"] > 1 and config["REGISTER_STORE"] == 2:
            return True  # the coalesced store runs on one CTA
        return bool(split_k % 128)  # the w_scales come in 128-wide K groups

    return call, (x, w_kernel, x_scales, w_scales, y), should_skip


@kernel("GEMM-AFP8WFP8_A32_W1X32", bits=(8, 8), backend_kwarg=False)
def gemm_afp8wfp8_a32_w1x32(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import gemm_afp8wfp8 as gemm
    from op_tests.triton_tests.gemm.basic.test_gemm_afp8wfp8 import generate_inputs

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, w, _, _, x_scales, _ = generate_inputs(M, N, K, x_scale_group_size=32)
    # MXFP8: one E8M0 weight scale per 1x32 block (the generator makes 128x128)
    w_scales = torch.randint(125, 130, (N, K // 32), dtype=torch.uint8, device=x.device)
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)

    def call(config, x, w, x_scales, w_scales, y):
        return gemm(
            x,
            w,
            x_scales,
            w_scales,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            x_scale_group_size=32,
            w_scale_group_size=(1, 32),
        )

    def should_skip(config):
        if config["BLOCK_SIZE_K"] < 64:
            return True  # the kernel asserts BLOCK_SIZE_K >= 64
        if config["NUM_KSPLIT"] == 1:
            # the split-K reduce keys are unused without split-K
            return config["FUSED_SPLITK"] or config["REDUCE_BLOCK_SIZE_M"] != 32
        return False

    return call, (x, w, x_scales, w_scales, y), should_skip
