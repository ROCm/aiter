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

from _utils import cdiv, specialized_filename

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
    # gluon-only candidate lists, for keys that mean something else there
    gluon_candidates: dict = field(default_factory=dict)
    # (config) -> (ctas_m, ctas_n): how the kernel splits BLOCK_SIZE_M/N over a CTA cluster
    cta_split: Callable | None = None
    # True: a path without tl.dot takes BLOCK_SIZE_M/N below space.MIN_DOT_TILE
    vector_tiles: bool = False
    # bits per element of A, B and C in HBM, for space.bound_class (None: bits and a 16-bit C)
    hbm_bits: tuple | None = None
    # bits of the wider operand of the dot, for the peak in space.bound_class (None: max(bits))
    dot_bits: int | None = None
    # (config, shape, backend) -> the K splits that do work in the wrapper, for space.num_tiles
    # (None: NUM_KSPLIT as given)
    split_count: Callable | None = None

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


def fp4_split_count(config, shape, backend):
    """The K splits that do work in the fp4 wrappers: one when BLOCK_SIZE_K covers K. Triton
    lowers NUM_KSPLIT with get_splitk (on the K bytes). Gluon rounds the split size up to a
    BLOCK_SIZE_K multiple and launches NUM_KSPLIT splits, so the last ones can get no K.
    """
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import get_splitk

    split_k = config.get("NUM_KSPLIT", 1)
    block_k = config["BLOCK_SIZE_K"]
    k_bytes = shape["K"] // 2
    if split_k == 1 or block_k >= 2 * k_bytes:
        return 1
    if backend == "triton":
        return get_splitk(k_bytes, block_k, split_k)[2]
    splitk_block = cdiv(2 * cdiv(k_bytes, split_k), block_k) * block_k
    return cdiv(2 * k_bytes, splitk_block)


def splitk_params_count(config, shape, backend):
    """NUM_KSPLIT after compute_splitk_params, which lowers it until BLOCK_SIZE_K fits a split."""
    from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params

    return compute_splitk_params(dict(config), shape["K"])["NUM_KSPLIT"]


def a16w16_persistent_split_count(config, shape, backend):
    """The persistent wrapper runs one split on triton. On gluon it lowers NUM_KSPLIT as
    compute_splitk_params does, with BLOCK_K."""
    if backend == "triton":
        return 1
    split_config = {
        "NUM_KSPLIT": config.get("NUM_KSPLIT", 1),
        "BLOCK_SIZE_K": config["BLOCK_K"],
    }
    return splitk_params_count(split_config, shape, backend)


def a32_w1x32_split_count(config, shape, backend):
    """The wrapper rounds the split size up to whole K tiles; only the splits that get K run."""
    from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import _split_k_partition

    split_k = config.get("NUM_KSPLIT", 1)
    return _split_k_partition(shape["K"], split_k, config["BLOCK_SIZE_K"])[1]


def triton_splitk_params_count(config, shape, backend):
    """splitk_params_count on the triton path, the only one that calls compute_splitk_params."""
    if backend != "triton":
        return config.get("NUM_KSPLIT", 1)
    return splitk_params_count(config, shape, backend)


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
    hbm_bits=(16, 16, 8),  # an FP8 output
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
    hbm_bits=(16, 16, 8),  # an FP8 output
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
        block_k = config["BLOCK_K"]
        num_buffers = config.get("NUM_BUFFERS", 2)
        k_tiles = cdiv(K, block_k)
        if block_k % 32:
            return True  # 16x16x32 instructions
        if config.get("kernel_type") == "compute_bound":
            if num_buffers < 2 or k_tiles < 4:
                return True  # compute_bound needs a 2-deep pipeline and 4 K tiles
            return num_buffers > k_tiles - 2  # the wrapper clamps it there anyway
        return num_buffers > k_tiles  # the wrapper clamps it there anyway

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
    split_count=a16w16_persistent_split_count,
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


# No arch has a 48-bit peak, so the family keeps the full space: it also holds the fp32 FMA
# kernel, which the rules for a dot do not fit (its tuned configs use 8 warps at a small M).
@kernel(
    "GEMM-A16W32",
    bits=(16, 48),
    hbm_bits=(16, 32, 16),
    backend_kwarg=False,
    vector_tiles=True,
)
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


@kernel(
    "GEMM-A16W16-gated",
    hbm_bits=(16, 16, 8),  # the bf16 output has N // 2 columns
    backend_kwarg=False,
    bounds=(64, 128, 256, 512, 2048),
)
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


@kernel(
    "GEMM-A16W8_BLOCKSCALE",
    bits=(16, 8),
    backend_kwarg=False,
    split_count=splitk_params_count,
)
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


@kernel(
    "GEMM-A16W8_BLOCKSCALE_PRESHUFFLED",
    bits=(16, 8),
    backend_kwarg=False,
    split_count=splitk_params_count,
)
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


# The kernel quantizes the bf16 A tile to fp4 before the dot.
@kernel(
    "GEMM-A16WFP4",
    bits=(16, 4),
    dot_bits=4,
    backend_kwarg=False,
    split_count=fp4_split_count,
)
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
@kernel(
    "GEMM-A16W4",
    bits=(16, 16),
    hbm_bits=(16, 4, 16),
    backend_kwarg=False,
    split_count=splitk_params_count,
)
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


@kernel(
    "GEMM-A8W8",
    bits=(8, 8),
    gluon_archs=("gfx950",),
    split_count=triton_splitk_params_count,
)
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


@kernel("GEMM-A8W8_PRESHUFFLED", bits=(8, 8), split_count=splitk_params_count)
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
        "num_stages": [2, 3, 4, 6]
    },  # gfx950 gluon reads it as NUM_STAGES, at least 2
    split_count=splitk_params_count,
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
    split_count=splitk_params_count,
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
        return config["BLOCK_SIZE_K"] != 128  # the scale block is 128 wide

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

    def should_skip(config):
        if config.get("NUM_KSPLIT", 1) == 1:
            return False
        if M > 128:
            return True  # the wrapper asserts one split
        return M < config["BLOCK_SIZE_M"]  # the wrapper sets one split

    return call, (x, w, x_scales, w_scales, y), should_skip


@kernel(
    "GEMM-AFP4WFP4",
    bits=(4, 4),
    gluon_archs=("gfx950",),
    # the gfx950 gluon layouts are built for 8 warps
    gluon_candidates={"num_warps": [8]},
    split_count=fp4_split_count,
)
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
        if backend == "gluon":
            # the gluon wrapper launches every split, also the ones that get no K
            return fp4_split_count(config, shape, backend) < config["NUM_KSPLIT"]
        return (
            config["BLOCK_SIZE_K"] < 128
        )  # the triton wrapper raises it to 128 anyway

    return call, (x, w, x_scales, w_scales, y), should_skip


@kernel(
    "GEMM-A16WFP4",
    bits=(16, 4),
    hbm_bits=(16, 4, 32),
    dot_bits=4,
    backend_kwarg=False,
)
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

    def should_skip(config):
        # the atomic path gives every split the whole K, so only the first split does work
        return config.get("NUM_KSPLIT", 1) > 1

    return call, (x, w, w_scales, y), should_skip


def mxfp4_cta_split(config):
    """num_ctas makes BLOCK_SIZE_M/N a cluster tile; each CTA computes its share of it."""
    if config.get("num_ctas", 1) == 1:
        return 1, 1
    from aiter.ops.triton._gluon_kernels.gfx1250.gemm.basic.gemm_mxfp4 import (
        cluster_shape,
    )

    return cluster_shape(
        config["num_ctas"], config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    )


@kernel(
    "GEMM-AFP4WFP4_PRESHUFFLED",
    bits=(4, 4),
    cta_split=mxfp4_cta_split,
    split_count=fp4_split_count,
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

    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import (
        gemm_afp4wfp4_preshuffle as gemm,
    )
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
        shuffle_scales_fg=True,
        shuffle_weight_fg=True,
    )

    def call(config, x, w, x_scales, w_scales, y):
        return gemm(x, w, x_scales, w_scales, dtype=torch.bfloat16, y=y, config=config)

    def should_skip(config):
        block_m, block_n, block_k = (
            config["BLOCK_SIZE_M"],
            config["BLOCK_SIZE_N"],
            config["BLOCK_SIZE_K"],
        )
        ctas_m, ctas_n = mxfp4_cta_split(config)
        cta_m, cta_n = (
            block_m // ctas_m,
            block_n // ctas_n,
        )  # one CTA's share of the tile
        if (M < 32) != (block_m <= 16):
            return True  # x_scales are un-shuffled below M=32: BLOCK_SIZE_M <= 16 there, >= 32 above
        if M >= 32 and (cta_m < 32 or cta_m % 32):
            return True  # preshuffled scales come in 32-row stripes per CTA
        if cta_n % 32:
            return True  # w_scales come in 32-row stripes per CTA
        if backend == "triton":
            return block_k < 128  # the triton wrapper raises it to 128 anyway
        if block_k % 256 or K % block_k:
            return True  # the TDM kernel needs 256-wide K tiles that divide K
        if config["num_warps"] not in (2, 4, 8):
            return True  # the only warp layouts the kernel has
        k_tiles = K // block_k
        return config["NUM_BUFFERS"] > k_tiles  # the wrapper clamps it there anyway

    return call, (x, w, x_scales, w_scales, y), should_skip


@kernel(
    "GEMM-AFP8WFP8_PRESHUFFLED",
    bits=(8, 8),
    gluon_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    gluon_default_archs=(
        "gfx1250",
        "gfx1250-strict",
    ),
    split_count=triton_splitk_params_count,
)
def gemm_afp8wfp8_preshuffle(shape, backend):
    import torch

    from aiter.ops.triton.gemm.basic.gemm_afp8wfp8 import (
        gemm_afp8wfp8_preshuffle as gemm,
    )
    from aiter.ops.triton.utils.gemm_config_utils import compute_splitk_params
    from op_tests.triton_tests.gemm.basic.test_gemm_afp8wfp8 import generate_inputs

    M, N, K = shape["M"], shape["N"], shape["K"]
    x, _, w_kernel, _, x_scales_kernel, w_scales = generate_inputs(
        M, N, K, shuffle=True, x_scale_group_size=128
    )
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)

    def call(config, x, w_kernel, x_scales_kernel, w_scales, y):
        if config is not None and backend == "triton":
            compute_splitk_params(
                config, K
            )  # mutates: derives SPLITK_BLOCK_SIZE, may shrink BK
        return gemm(
            x,
            w_kernel,
            x_scales_kernel,
            w_scales,
            dtype=torch.bfloat16,
            y=y,
            config=config,
            x_scale_group_size=128,
            backend=backend,
        )

    def should_skip(config):
        if backend != "gluon":
            return False
        block_k = config["BLOCK_SIZE_K"]
        num_buffers = config["NUM_BUFFERS"]
        k_tiles = cdiv(cdiv(K, config.get("NUM_KSPLIT", 1)), block_k)
        if block_k % 128:
            return True  # 128-wide K tiles
        if config["BLOCK_SIZE_N"] % 16:
            return True  # the preshuffled B descriptor is indexed in N // 16
        if num_buffers < 2:
            return True  # the wrapper raises it to 2 anyway
        if num_buffers > k_tiles + 1:
            return True  # the wrapper clamps it there anyway
        clusters = config.get("CTAS_M", 1) * config.get("CTAS_N", 1) > 1
        return (
            clusters and config.get("kernel_type") != "bandwidth_bound"
        )  # clusters only there

    return call, (x, w_kernel, x_scales_kernel, w_scales, y), should_skip


@kernel(
    "GEMM-AFP8WFP8_A32_W1X32",
    bits=(8, 8),
    backend_kwarg=False,
    split_count=a32_w1x32_split_count,
)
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
