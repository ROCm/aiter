# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aiter.ops.triton._triton_kernels.attention.mla_nvfp4_prefill_update_cache import (
    _mla_nvfp4_prefill_update_cache_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.logger import AiterTritonLogger

_LOGGER = AiterTritonLogger()

_SUPPORTED_ARCHS = ("gfx1250", "gfx1250-strict")
_CONFIG_NAME = "MLA_NVFP4_PREFILL_UPDATE_CACHE"
# R1 MLA latent: KV LoRA rank and RoPE dim. Page64 cache: 4 tiles of 16 tokens.
NOPE = 512
ROPE = 64
TILE = 16
NOPE_PAGE_BYTES = 16384
AUX_PAGE_BYTES = 8192


def _get_config() -> dict:
    cfg_dir = resolve_config_dir("attention", _CONFIG_NAME, backend="triton")
    return dict(load_config_json(f"{cfg_dir}/DEFAULT.json")["any"])


def mla_nvfp4_prefill_update_cache(
    k_nope: torch.Tensor,
    k_rope: torch.Tensor,
    gather: torch.Tensor,
    page_ids: torch.Tensor,
    tile_ids: torch.Tensor,
    valid_tokens: torch.Tensor,
    kv_nope: torch.Tensor,
    kv_aux: torch.Tensor,
) -> None:
    """Quantize the tiles of a prefill step into the R1 NVFP4 MLA page64
    cache, in one launch. The tile rows come straight from the latent.

    The bytes are those of ``aiter.ops.mla_nvfp4.mla_nvfp4_update_cache`` on
    the BF16 tiles ``cat(k_nope, k_rope, dim=-1)[gather].view(T, 16, 576)``.
    This op does not make those tiles.

    Args:
        k_nope (torch.Tensor): ``(N, 512)`` BF16, the latent of the step's N
            tokens. The last dim must have unit stride.
        k_rope (torch.Tensor): ``(N, 64)`` BF16, the RoPE part after RoPE.
            The last dim must have unit stride.
        gather (torch.Tensor): ``(T * 16,)`` int32 or int64, contiguous. Row
            ``r`` of tile ``t`` is token ``gather[t * 16 + r]``. Rows at or
            past ``valid_tokens[t]`` are not read.
        page_ids (torch.Tensor): ``(T,)`` int32, contiguous. The physical page
            of each tile. A tile with page -1 writes nothing.
        tile_ids (torch.Tensor): ``(T,)`` int32, contiguous, 0..3. The tile in
            its page.
        valid_tokens (torch.Tensor): ``(T,)`` int32, contiguous, 0..16. The
            rows of each tile, from row 0.
        kv_nope (torch.Tensor): ``(P, 16384)`` uint8, contiguous. One layer of
            the cache.
        kv_aux (torch.Tensor): ``(P, 8192)`` uint8, contiguous. The AUX plane
            of the same layer, in the N16 layout.

    Returns:
        None. The op writes the tiles into ``kv_nope`` and ``kv_aux``.

    Each (page, tile) must occur one time only. The caller must make sure that
    the page ids are in the cache. gfx1250 only, the arch of the NVFP4 MLA
    decoder. Graph-safe.
    """
    tiles = page_ids.numel()
    _LOGGER.info(
        "MLA_NVFP4_PREFILL_UPDATE_CACHE: k_nope=%s tiles=%d",
        tuple(k_nope.shape),
        tiles,
    )
    if k_nope.dtype != torch.bfloat16 or k_rope.dtype != torch.bfloat16:
        raise ValueError("k_nope and k_rope must be BF16")
    if (
        k_nope.dim() != 2
        or k_nope.shape[1] != NOPE
        or k_rope.shape != (k_nope.shape[0], ROPE)
    ):
        raise ValueError(
            f"k_nope must be (N, {NOPE}) and k_rope (N, {ROPE}), got "
            f"{tuple(k_nope.shape)} and {tuple(k_rope.shape)}"
        )
    if k_nope.stride(-1) != 1 or k_rope.stride(-1) != 1:
        raise ValueError("k_nope and k_rope need a unit inner stride")
    if get_arch() not in _SUPPORTED_ARCHS:
        raise ValueError(f"needs one of {_SUPPORTED_ARCHS}, got '{get_arch()}'")
    plan = (page_ids, tile_ids, valid_tokens)
    if any(t.shape != (tiles,) for t in plan) or gather.shape != (tiles * TILE,):
        raise ValueError(
            f"page_ids, tile_ids and valid_tokens must be ({tiles},) and gather "
            f"({tiles * TILE},), got {[tuple(t.shape) for t in (*plan, gather)]}"
        )
    if any(t.dtype != torch.int32 for t in plan) or gather.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            "page_ids, tile_ids and valid_tokens must be int32, gather int32 or int64"
        )
    if (
        kv_nope.dim() != 2
        or kv_nope.shape[1] != NOPE_PAGE_BYTES
        or kv_aux.shape != (kv_nope.shape[0], AUX_PAGE_BYTES)
        or kv_nope.dtype != torch.uint8
        or kv_aux.dtype != torch.uint8
    ):
        raise ValueError(
            f"kv_nope must be uint8 (P, {NOPE_PAGE_BYTES}) and kv_aux uint8 "
            f"(P, {AUX_PAGE_BYTES})"
        )
    if not all(t.is_contiguous() for t in (gather, *plan, kv_nope, kv_aux)):
        raise ValueError("the plan, kv_nope and kv_aux must be contiguous")
    tensors = (k_nope, k_rope, gather, *plan, kv_nope, kv_aux)
    if not k_nope.is_cuda or any(t.device != k_nope.device for t in tensors):
        raise ValueError("all tensors must be on one GPU")
    if tiles == 0:
        return

    config = _get_config()
    with torch.cuda.device(k_nope.device):
        _mla_nvfp4_prefill_update_cache_kernel[(tiles,)](
            k_nope,
            k_rope,
            gather,
            page_ids,
            tile_ids,
            valid_tokens,
            kv_nope,
            kv_aux,
            k_nope.stride(0),
            k_rope.stride(0),
            TILE=TILE,
            NOPE=NOPE,
            ROPE=ROPE,
            NOPE_PAGE_BYTES=NOPE_PAGE_BYTES,
            AUX_PAGE_BYTES=AUX_PAGE_BYTES,
            BLOCK_C=config["BLOCK_C"],
            num_warps=config["num_warps"],
        )
