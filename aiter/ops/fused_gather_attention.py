# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Sequence-parallel attention with the K/V all-gather fused into MHA v4, on a 2D grid of nodes
(Attention2D).

The ranks of the group form an M x node_size grid. A node is a K/V group: `node_size`
consecutive ranks on one host (default: the ranks of each host) that all-gather K/V. A Q group
is the M ranks with the same index in each node, which exchange Q chunks and partial outputs.
Each rank thus attends M Q chunks to node_size K/V chunks, 1/(M * node_size) of the scores, and
sends (node_size - 1) K/V chunks and 2 (M - 1) Q-sized chunks, so communication shrinks with
the square root of the ranks on a square grid. Within a node, each call writes the local K/V chunk into slot 0 of an SDMA receive
buffer and puts it to every node peer. It attends to the own chunk with the stock MHA v4 kernel
and to the remote chunks with its ARRIVAL_WAIT build, whose workgroups wait for their head's
chunks to land, and merges the partial results by LSE.

The quantized recipes quantize Q, K and V per call and move them quantized: each head's parts
(data, and E8M0 scales where they are per token or per tile) are one put each, into receive
buffers that the ARRIVAL_WAIT build reads as one sequence. E8M0 scales are per 32 elements of a
token or of a 32-token block within a 128-token tile, so a chunk quantized alone equals its
slice of the whole sequence quantized at once, and they need no agreeing between ranks.
Per-tensor and per-channel scales do: each call agrees on them with an all-reduce of the amaxes
over the group (see _QuantOperands).

With M > 1 nodes, each rank also sends its Q chunk to the other ranks of its Q group, attends
the visiting Q chunks to its own node's K/V and sends each partial O and LSE back, so K/V never
leaves a node. The Q group's puts are SDMA when the group is on one host and RDMA (MORI GDA)
when it spans hosts. The visiting Q's launch waits per head for its Q, and
the final merge waits for the returning partials.

Calls alternate between two K/V receive buffers, which makes a barrier unnecessary: a peer puts
into this rank's buffer b again only at call n+2, after its call n+1 attention, which needed
this rank's call n+1 put, which starts after this rank's call n attention has read buffer b.
The Q group's buffers need one copy: a peer's call n+1 Q lands after its call n merge, which
needed this rank's call n partial, sent after the visiting Q was read; its call n+1 partial
lands after its visiting launches, which needed this rank's call n+1 Q, sent after this rank's
call n merge.
"""

import csv
import ctypes
import functools
import math
import os
import socket
import struct

import torch
import torch.distributed as dist
import triton

from aiter import dtypes
from aiter.jit.core import AITER_ROOT_DIR
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.communication import SdmaComm
from aiter.ops.flydsl.arrival_comm import (
    RdmaExchange,
    SdmaExchange,
    SdmaGather,
    SdmaPieceGather,
)
from aiter.ops.flydsl.kernels.comm.arrival_put import PAD_BYTES
from aiter.ops.triton._triton_kernels.attention.k_smoothing import (
    _k_mean_kernel,
    _k_stats_kernel,
)
from aiter.ops.triton.attention.utils import copy_heads, lse_merge

__all__ = ["RECIPES", "FusedGatherAttention", "reserve_sdma_queues"]  # noqa: F822

# Kernarg of the dense MHA v4 rows (16-byte slots, as aiter's populate_dense_kernarg and
# set_lse_kernarg fill them), then the four slots of the ARRIVAL_WAIT builds and the two that
# the block-scaled ones add for their head-major Q / K scales.
_FIELDS = (
    "ptr_o",
    "ptr_q",
    "ptr_k",
    "ptr_v",
    "ptr_lse",
    "scalar",
    "s_seq_len",
    "s_Seqs",
    "s_Ts",
    "s_Hs",
    "s_Bs",
    "s_gqa",
    "s_k_Seqs",
    "s_k_Hs",
    "s_k_Bs",
    "s_opt",
    "s_lse",
    "s_kv_seq_len",
    "s_qk_head_dim",
    "s_v_head_dim",
    "s_q_head_num",
    "s_v_Seqs",
    "s_v_Hs",
    "s_v_Bs",
    "s_o_Seqs",
    "s_o_Hs",
    "s_o_Bs",
    "ptr_qseq",
    "ptr_kseq",
    "s_lse_Hs",
    "ptr_qseq_padding",
    "ptr_kseq_padding",
    "ptr_q_descale",
    "ptr_k_descale",
    "ptr_v_descale",
    "s_descale_q_Bs",
    "s_descale_q_Hs",
    "s_descale_k_Bs",
    "s_descale_k_Hs",
    "s_descale_v_Bs",
    "s_descale_v_Hs",
    "ptr_wait_addrs",
    "s_wait_base",
    "s_wait_peers",
    "ptr_wait_err",
    "s_q_scale_row",
    "s_k_scale_row",
)
_OFF = {name: 16 * i for i, name in enumerate(_FIELDS)}
_DENSE_KERNARG = 656
# The hd128 MHA v4 rows run 8 waves per workgroup.
_WORKGROUP = 512

# Recipe -> the manifest columns of its dense row: q/k/v formats, v_pack, q/k/v scale modes.
# Format 3 stands for the GPU's native FP8 E4M3 (see _FP8_FORMAT).
_ROWS = {
    "bf16": ("2", "2", "2", "0", "0", "0", "0"),
    "fp8": ("3", "3", "3", "0", "1", "1", "1"),
    "i8fp8": ("10", "10", "3", "0", "1", "1", "1"),
    "mxfp8": ("3", "3", "3", "0", "5", "5", "1"),
    "mxfp6": ("7", "7", "7", "1", "5", "5", "5"),
    "mxfp4": ("9", "9", "9", "1", "5", "5", "5"),
    "bf16fp8": ("2", "2", "3", "0", "0", "0", "1"),
    "f8f6": ("3", "3", "7", "1", "1", "1", "5"),
    "f6f8": ("7", "7", "3", "0", "5", "5", "4"),
    "f6f4": ("7", "7", "9", "1", "5", "5", "5"),
}

# The manifests' FP8 E4M3 format by GPU: gfx942's is FNUZ.
_FP8_FORMAT = {"gfx942": "4"}

# Quantized recipe -> how it quantizes Q, K and V, as aiter's MHA v4 does. Q and K: "bf16"
# (none); "fp8r", Hadamard-rotated FP8 with a per-tensor scale; "int8", per-tensor;
# "mx8" / "mx6" / "mx4", rotated MXFP8 / MXFP6 / MXFP4 with E8M0 scales per 32 elements.
# V: "fp8", per-tensor; "fp8c", one scale per channel; "mx6" / "mx4", packed for the FP6-P
# rows with E8M0 scale images per 128-token tile.
_CODECS = {
    "fp8": ("fp8r", "fp8r", "fp8"),
    "i8fp8": ("int8", "int8", "fp8"),
    "mxfp8": ("mx8", "mx8", "fp8"),
    "mxfp6": ("mx6", "mx6", "mx6"),
    "mxfp4": ("mx4", "mx4", "mx4"),
    "bf16fp8": ("bf16", "bf16", "fp8"),
    "f8f6": ("fp8r", "fp8r", "mx6"),
    "f6f8": ("mx6", "mx6", "fp8c"),
    "f6f4": ("mx6", "mx6", "mx4"),
}
# The K/V codecs laid out per 128-token tile.
_TILED = ("mx6", "mx4")
# The K and V codecs whose scales are per tensor or per channel.
_UNTILED_K = ("bf16", "fp8r", "int8")
_UNTILED_V = ("fp8", "fp8c")
# Bytes per token and head of a Q codec, and of a K codec's plain token-major layout.
_ROW_BYTES = {"bf16": 256, "fp8r": 128, "int8": 128, "mx8": 128, "mx6": 96, "mx4": 64}

_HIP = None


def _hip():
    """The HIP runtime that torch uses (ctypes): module load and launch."""
    global _HIP
    if _HIP is None:
        torch.cuda.init()
        with open("/proc/self/maps") as maps:
            path = next(line.split()[-1] for line in maps if "libamdhip64" in line)
        lib = ctypes.CDLL(path)
        lib.hipModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        lib.hipModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        lib.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        _HIP = lib
    return _HIP


def _check(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed with hipError {rc}")


def _manifest(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def _asm_dir(gfx):
    return os.path.join(
        os.environ.get("AITER_ASM_DIR", os.path.join(AITER_ROOT_DIR, "hsa")), gfx
    )


def _formats(recipe, gfx):
    fp8 = _FP8_FORMAT.get(gfx, "3")
    q, k, v, *rest = _ROWS[recipe]
    return (*(fp8 if f == "3" else f for f in (q, k, v)), *rest)


def __getattr__(name):
    # RECIPES: the recipes FusedGatherAttention takes on this GPU. Computed on first use, so
    # importing the module needs no GPU.
    if name == "RECIPES":
        return _recipes()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.cache
def _recipes():
    """The recipes with an ARRIVAL_WAIT row on this GPU."""
    gfx = get_gfx_runtime()
    csv = os.path.join(_asm_dir(gfx), "fmha_v4_fwd_arrival", "fmha_v4_fwd_arrival.csv")
    try:
        rows = _manifest(csv)
    except FileNotFoundError:
        rows = []
    keys = ("q_format", "k_format", "v_format")
    keys += ("q_scale_mode", "k_scale_mode", "v_scale_mode")
    have = {tuple(r[k] for k in keys) for r in rows}
    recipes = []
    for recipe in _ROWS:
        q, k, v, _, q_mode, k_mode, v_mode = _formats(recipe, gfx)
        if (q, k, v, q_mode, k_mode, v_mode) in have:
            recipes.append(recipe)
    return tuple(recipes)


def _code_objects(recipe, head_dim):
    """((path, symbol, ts_qo, kernarg bytes) of the dense MHA v4 row, the same of its
    ARRIVAL_WAIT build, arrival queues, puts per head) for this GPU."""
    gfx = get_gfx_runtime()
    asm = _asm_dir(gfx)
    q, k, v, v_pack, q_mode, k_mode, v_mode = _formats(recipe, gfx)
    want = {
        "q_format": q,
        "k_format": k,
        "v_format": v,
        "o_format": "2",
        "q_scale_mode": q_mode,
        "k_scale_mode": k_mode,
        "v_scale_mode": v_mode,
        "hdim_q": str(head_dim),
        "hdim_v": str(head_dim),
    }
    try:
        rows = _manifest(
            os.path.join(asm, "fmha_v4_fwd_arrival", "fmha_v4_fwd_arrival.csv")
        )
    except FileNotFoundError as error:
        raise ValueError(f"no ARRIVAL_WAIT MHA v4 build for {gfx}") from error
    arrival = next((r for r in rows if all(r[k] == v for k, v in want.items())), None)
    if arrival is None:
        raise ValueError(
            f"no ARRIVAL_WAIT MHA v4 row for {recipe} hd{head_dim} on {gfx}"
        )
    geometry = {k: arrival[k] for k in ("ts_qo", "ts_kv")}
    dense = {
        "mode": "0",
        "v_pack": v_pack,
        "o_scale_mode": "0",
        **want,
        **geometry,
    }
    base = next(
        (
            r
            for r in _manifest(os.path.join(asm, "fmha_v4_fwd", "fmha_v4_fwd.csv"))
            if all(r[k] == v for k, v in dense.items())
        ),
        None,
    )
    if base is None:
        raise ValueError(
            f"no dense MHA v4 row pairs with {arrival['co_name']} on {gfx}"
        )
    return (
        (
            os.path.join(asm, "fmha_v4_fwd", base["co_name"]),
            base["knl_name"],
            int(base["ts_qo"]),
            _DENSE_KERNARG,
        ),
        (
            os.path.join(asm, "fmha_v4_fwd_arrival", arrival["co_name"]),
            arrival["knl_name"],
            int(arrival["ts_qo"]),
            int(arrival["kernarg_size"]),
        ),
        int(arrival["arrival_nq"]),
        int(arrival["arrival_puts"]),
    )


def _bstride(t, dim):
    return t.stride(dim) * t.element_size()


def _bshd(t):
    """[H, S, D] (any strides) -> the [1, S, H, D] view that the kernels address."""
    return t.permute(1, 0, 2).unsqueeze(0)


def _parts(o):
    """[K, H, S, D] partials -> the [K, S, H, D] view that lse_merge takes."""
    return o.permute(0, 2, 1, 3)


class _AsmFmha:
    """Direct launcher for a dense hd128 MHA v4 row, from strided BSHD views, so that a slot
    range of a receive buffer needs no copy. A kernarg longer than the dense one is an
    ARRIVAL_WAIT build's.
    """

    def __init__(self, path, symbol, tile_q, kernarg=_DENSE_KERNARG):
        hip = _hip()
        self.module = ctypes.c_void_p()
        _check(
            hip.hipModuleLoad(ctypes.byref(self.module), path.encode()),
            f"hipModuleLoad({path})",
        )
        self.fn = ctypes.c_void_p()
        _check(
            hip.hipModuleGetFunction(
                ctypes.byref(self.fn), self.module, symbol.encode()
            ),
            f"hipModuleGetFunction({symbol})",
        )
        self.tile_q, self.arrival = tile_q, kernarg > _DENSE_KERNARG
        self.size = kernarg
        self._size_c = ctypes.c_size_t(self.size)

    def __call__(
        self,
        q,
        k,
        v,
        out,
        lse,
        softmax_scale=None,
        wait_addrs=None,
        wait_base=0,
        wait_peers=0,
        wait_err=None,
        head_dim=None,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        seqlens_k=None,
    ):
        """q, k, v, out: [1, S, H, D] views with unit last stride (packed bytes for a
        block-scaled row, whose logical head_dim is then passed); lse: contiguous FP32
        [1, H, Sq], or None. q_scale, k_scale: FP32 [1] per-tensor scales, or [1, S, H, 4]
        E8M0 views, which a stock row reads token-major whatever their strides and an
        ARRIVAL_WAIT build at their strides; v_scale: FP32 [1], or the [1, H, tiles * 512]
        image. seqlens_k: int32 [1], the keys to attend of the k.shape[1] that lay out the
        scales."""
        _, sq, h, d = q.shape
        d = head_dim or d
        buf = bytearray(self.size)

        def put(name, fmt, val):
            struct.pack_into(fmt, buf, _OFF[name], val)

        for name, t in (("ptr_o", out), ("ptr_q", q), ("ptr_k", k), ("ptr_v", v)):
            put(name, "<Q", t.data_ptr())
        put(
            "scalar",
            "<f",
            softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(d),
        )
        put("s_seq_len", "<I", sq)
        put("s_Seqs", "<I", _bstride(q, 1))
        put("s_Ts", "<I", self.tile_q * _bstride(q, 1))
        put("s_Hs", "<I", _bstride(q, 2))
        put("s_Bs", "<I", _bstride(q, 0))
        put("s_gqa", "<I", 1)
        put("s_k_Seqs", "<I", _bstride(k, 1))
        put("s_k_Hs", "<I", _bstride(k, 2))
        put("s_k_Bs", "<I", _bstride(k, 0))
        put("s_opt", "<I", 5)
        put("s_kv_seq_len", "<I", k.shape[1])
        put("s_qk_head_dim", "<I", d)
        put("s_v_head_dim", "<I", d)
        put("s_q_head_num", "<I", h)
        put("s_v_Seqs", "<I", _bstride(v, 1))
        put("s_v_Hs", "<I", _bstride(v, 2))
        put("s_v_Bs", "<I", _bstride(v, 0))
        put("s_o_Seqs", "<I", _bstride(out, 1))
        put("s_o_Hs", "<I", _bstride(out, 2))
        put("s_o_Bs", "<I", _bstride(out, 0))
        if lse is not None:
            put("ptr_lse", "<Q", lse.data_ptr())
            put("s_lse", "<I", 1)
            put("s_lse_Hs", "<I", _bstride(lse, 1))
        for prefix, scale in (("q", q_scale), ("k", k_scale), ("v", v_scale)):
            if scale is not None:
                put(f"ptr_{prefix}_descale", "<Q", scale.data_ptr())
                if scale.dim() == 1:
                    continue
                put(f"s_descale_{prefix}_Bs", "<I", _bstride(scale, 0))
                put(
                    f"s_descale_{prefix}_Hs",
                    "<I",
                    _bstride(scale, 2 if prefix != "v" else 1),
                )
                if prefix != "v" and self.size > _OFF[f"s_{prefix}_scale_row"]:
                    put(f"s_{prefix}_scale_row", "<I", _bstride(scale, 1))
        if seqlens_k is not None:
            put("ptr_kseq", "<Q", seqlens_k.data_ptr())
        if self.arrival:
            put("ptr_wait_addrs", "<Q", wait_addrs.data_ptr())
            put("s_wait_base", "<I", wait_base & 0xFFFFFFFF)
            put("s_wait_peers", "<I", wait_peers)
            put("ptr_wait_err", "<Q", wait_err.data_ptr())
        raw = (ctypes.c_char * self.size).from_buffer(buf)
        extra = (ctypes.c_void_p * 5)(
            1, ctypes.addressof(raw), 2, ctypes.addressof(self._size_c), 3
        )
        stream = torch.cuda.current_stream().cuda_stream
        _check(
            _hip().hipModuleLaunchKernel(
                self.fn,
                (sq + self.tile_q - 1) // self.tile_q,
                h,
                1,
                _WORKGROUP,
                1,
                1,
                0,
                stream,
                None,
                extra,
            ),
            "hipModuleLaunchKernel",
        )


def _bytes(t):
    return t if t.dtype == torch.uint8 else t.view(torch.uint8)


class _QuantOperands:
    """The operands of a quantized recipe as the fused gather moves them, per the recipe's
    _CODECS. `parts` lists (name, bytes per head of the own chunk, slack after the region) of
    the K/V parts: per head, every part is one contiguous range of its send region and one put,
    into slot s of its receive region, and the ARRIVAL_WAIT build reads a receive region as one
    sequence.

    MXFP6 and MXFP4 K or V are quantized straight into the send regions, in the layouts the
    stock row reads. Their scales are per 32 elements of a token or of a 32-token block within
    a 128-token tile, so a chunk quantized alone equals its slice of the whole sequence
    quantized at once. That needs local_seq to be a multiple of the tile, since the V scale
    images are per tile and the build derives their head stride from the key length. The other
    K/V codecs write token-major scratch, which the stock row reads for the own chunk, and
    stage() copies it head-major into the send regions on the side stream, as it does MXFP4's
    token-major K scales.

    A per-tensor or per-channel scale has to be the same on every rank whose chunks one launch
    reads, so each call all-reduces the local amaxes over the group, and every rank derives the
    same scales: they never travel. A quantized K is smoothed first as aiter's MHA v4 does
    (mha_v4._k_mean), less a per-head mean where the keys share a large component, with one mean
    for the whole group (_k_mean), so every score of a query shifts by one constant and the
    partial results merge unchanged. Q is quantized into scratch (the MX codecs fold
    sm_scale * log2(e) in, as the rows expect) and copied head-major into the Q exchange when
    the grid has more than one node, with its E8M0 scales if it has them.
    """

    _TILE = 128
    _SLACK = 256
    # aiter's K smoothing: rows sampled over the whole sequence, and the gate on the mean's norm
    # against the rows' RMS norm (mha_v4._K_SMOOTH_SAMPLE_ROWS / _K_SMOOTH_MIN_COMMON).
    _SMOOTH_ROWS = 2048
    _SMOOTH_MIN_COMMON = 0.85

    def __init__(self, recipe, heads, local_seq, ranks, world, group, dev):
        from aiter.ops import mha_v4_quant as mq
        from aiter.ops.triton.quant.mxfp6_fmha_pack import (
            FP6_K_BUFFER_SLACK_BYTES,
            FP6_K_TILE_BYTES,
            fp6_k_raw_buffer_sizes,
        )

        qc, kc, vc = self.codecs = _CODECS[recipe]
        if (kc in _TILED or vc in _TILED) and local_seq % self._TILE:
            raise ValueError(
                f"{recipe} needs local_seq to be a multiple of {self._TILE}, not {local_seq}"
            )
        self.recipe, self.mq, self.group = recipe, mq, group
        H, SL = heads, local_seq
        self.H, self.SL, self.n, self.world = H, SL, ranks - 1, world
        T = SL // self._TILE
        self.q_row = _ROW_BYTES[qc]
        self.scale_travels = qc in ("mx8", "mx6", "mx4")
        if kc == "mx6":
            self.k_row = FP6_K_TILE_BYTES // self._TILE
            parts = [("k", T * FP6_K_TILE_BYTES, FP6_K_BUFFER_SLACK_BYTES)]
        elif kc == "mx4":
            self.k_row = 64
            parts = [("k", T * 8192, 2 * 8192), ("ks", SL * 4, 1024)]
        else:
            self.k_row = _ROW_BYTES[kc]
            parts = [("k", SL * self.k_row, self._SLACK)]
            if kc == "mx8":
                parts.append(("ks", SL * 4, self._SLACK))
        if vc == "mx6":
            self.v_row = mq.MHA_V4_MXFP6_V_PACKED_ROW_BYTES
            parts += [
                (
                    "v",
                    T * mq.MHA_V4_MXFP6_V_TILE_BYTES,
                    mq.MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES,
                ),
                ("vs", T * 512, mq.MHA_V4_MXFP6_FP6_P_V_SCALE_SLACK_BYTES),
            ]
        elif vc == "mx4":
            self.v_row = mq.MHA_V4_MXFP4_V_PACKED_ROW_BYTES
            parts += [
                (
                    "v",
                    T * mq.MHA_V4_MXFP4_TILE_BYTES,
                    mq.MHA_V4_MXFP4_V_BUFFER_SLACK_BYTES,
                ),
                ("vs", T * 512, mq.MHA_V4_MXFP4_V_SCALE_SLACK_BYTES),
            ]
        else:
            self.v_row = 128
            parts.append(("v", SL * 128, self._SLACK))
        self.parts = parts
        self.own = {name: per_head for name, per_head, _ in parts}
        if qc in ("mx6", "mx4"):
            self.q_data = torch.empty(
                1, SL, H, self.q_row, dtype=torch.uint8, device=dev
            )
            self.q_scale = mq.query_block_scale(self.q_data, 1, SL, H, 4)
        if kc == "mx4":
            self.k_scale = mq.block_scale_storage(
                torch.empty(0, device=dev),
                1,
                SL,
                H,
                4,
                mq.MHA_V4_KV_TILE_ROWS,
                lookahead_rows=mq.MHA_V4_KV_SCALE_LOOKAHEAD_ROWS,
                extra=mq.MHA_V4_MXFP4_K_SCALE_SLACK_BYTES,
            )
        elif kc == "mx6":
            # The K producer also writes token-major scales, which no MXFP6 row reads.
            self._k_scale_tok = torch.empty(
                fp6_k_raw_buffer_sizes(1, SL, H)[1], dtype=torch.uint8, device=dev
            )
        # Token-major [1, SL, H, row] tensors that stage() copies head-major, and the K and V
        # scales of the launches when they are not in the receive regions.
        self._staged, self._ks, self._vs = {}, None, None

    def regions(self):
        """{region: bytes} of one gather buffer."""
        out = {}
        for name, per_head, slack in self.parts:
            out[f"{name}_send"] = self.H * per_head + slack
            out[f"{name}_recv"] = self.H * self.n * per_head + slack
        return out

    def pieces(self, off):
        """One put per part and head, into slot s of the part's receive region."""
        return [
            (
                off[f"{name}_send"],
                per_head,
                0,
                off[f"{name}_recv"],
                self.n * per_head,
                per_head,
                per_head,
            )
            for name, per_head, _ in self.parts
        ]

    def _amax(self, x, valid):
        """The amax of the first `valid` tokens of x, as a [1] tensor."""
        mq = self.mq
        x = x[:, :valid]
        blocks = triton.cdiv(x.numel(), mq.MHA_V4_PER_TENSOR_BLOCK_SIZE)
        partial = x.new_empty((blocks,), dtype=torch.float32)
        mq.mha_v4_per_tensor_amax_kernel[(blocks,)](
            x,
            partial,
            x.numel(),
            BLOCK_SIZE=mq.MHA_V4_PER_TENSOR_BLOCK_SIZE,
            num_warps=8,
        )
        return partial.amax().view(1)

    def _rotated(self, x, valid, mean=None):
        """(x less `mean`, Hadamard-rotated per 128-element row, the amax of its first `valid`
        tokens)."""
        mq = self.mq
        out = torch.empty_like(x)
        if valid < x.shape[1]:
            mq.rotate_activation_hd128(out, x, mean)
            return out, self._amax(out, valid)
        rows = x.numel() // 128
        partial = x.new_empty(
            (triton.cdiv(rows, mq.MHA_V4_ROTATE_ROWS_PER_BLOCK),), dtype=torch.float32
        )
        mq.rotate_activation_hd128(out, x, mean, partial)
        return out, partial.amax().view(1)

    def _k_stats(self, k, valid):
        """This rank's share of the K smoothing statistics: per head, the sum of the sampled
        rows of its first `valid` tokens and of their squared norms, then the sample count.
        """
        stride = max(1, self.world * self.SL // self._SMOOTH_ROWS)
        stats = torch.empty(self.H * 129 + 1, dtype=torch.float32, device=k.device)
        _k_stats_kernel[(self.H,)](
            k,
            stats,
            -(-valid // stride),
            stride * k.stride(1),
            k.stride(2),
            self.H,
            BLOCK_R=32,
            HEAD_DIM=128,
        )
        return stats

    def _k_mean(self, stats):
        """aiter's gated K smoothing mean [1, H, 128] from the group's summed _k_stats: per
        head, the sample mean where its squared norm exceeds _SMOOTH_MIN_COMMON**2 times the
        mean squared row norm, else zeros."""
        mean = torch.empty(1, self.H, 128, dtype=torch.float32, device=stats.device)
        _k_mean_kernel[(self.H,)](
            stats, mean, self.H, self._SMOOTH_MIN_COMMON**2, HEAD_DIM=128
        )
        return mean

    def _channel_amax(self, x, valid):
        """The per-channel amax [H * 128] of the first `valid` tokens of x, as quantize_v_fp8
        reduces it."""
        mq, block = self.mq, 256
        blocks = triton.cdiv(valid, block)
        partial = x.new_empty((self.H, blocks, 128), dtype=torch.float32)
        mq.sage_quant_v_amax_partial_kernel[(self.H * blocks,)](
            x,
            partial,
            *x.stride(),
            valid,
            self.H,
            blocks,
            D=128,
            BLOCK_K=block,
            num_warps=8,
        )
        return partial.amax(dim=1).flatten()

    def _channel_quant(self, x, amax):
        """x to FP8 with quantize_v_fp8's per-channel scales [1, H, 128] from `amax`."""
        mq, fp8 = self.mq, dtypes.fp8
        scale = (amax.clamp_min(1e-12) * (1.0 / torch.finfo(fp8).max)).view(
            1, self.H, 128
        )
        out = torch.empty_like(x, dtype=fp8)
        blocks = triton.cdiv(self.SL, 64)
        mq.sage_quant_v_kernel[(self.H * blocks,)](
            x,
            out,
            scale,
            x.stride(0),
            x.stride(2),
            x.stride(1),
            x.stride(3),
            out.stride(0),
            out.stride(2),
            out.stride(1),
            out.stride(3),
            scale.stride(0),
            scale.stride(1),
            1,
            self.H,
            blocks,
            self.SL,
            D=128,
            BLK_K=64,
            num_stages=3,
            num_warps=8,
        )
        return out, scale

    def quantize(self, q, k, v, softmax_scale, region, valid=None):
        """q, k, v: bf16 [1, SL, H, 128] contiguous -> (Q, Q scale or scales or None); K/V go
        to the send regions of `region` (a name -> uint8 view lookup) or to staging. Collective
        when K is quantized or a scale is agreed. The K mean and the amaxes cover the first
        `valid` tokens (default: all), so padding sets neither."""
        mq, H = self.mq, self.H
        qc, kc, vc = self.codecs
        valid = self.SL if valid is None else valid
        mult = mq.mha_v4_q_multiplier(softmax_scale)
        out = {}
        means = {}
        stats_done = None
        if kc != "bf16":
            stats = self._k_stats(k, valid)
            stats_done = dist.all_reduce(stats, group=self.group, async_op=True)
        # Q and the block-scaled V do not depend on the K mean: they quantize while the K
        # statistics are summed.
        if qc == "mx8":
            out["q"] = mq.quantize_mxfp8_q(q, mult)
        elif qc in ("mx6", "mx4"):
            quant = (
                mq.rotate_activation_mxfp4_quant
                if qc == "mx4"
                else mq.rotate_activation_mxfp6_quant
            )
            quant(self.q_data, self.q_scale, q, mult)
            out["q"] = (self.q_data, self.q_scale)
        if vc in _TILED:
            quant = (
                mq._quantize_v_mxfp4_fp6_p_hip
                if vc == "mx4"
                else mq._quantize_v_mxfp6_fp6_p_hip
            )
            slack = (
                mq.MHA_V4_MXFP4_V_BUFFER_SLACK_BYTES
                if vc == "mx4"
                else mq.MHA_V4_MXFP6_V_BUFFER_SLACK_BYTES
            )
            quant(
                region("v_send")[: H * self.own["v"] + slack],
                region("vs_send")[: H * self.own["vs"]],
                v,
            )
        # (operand, codec, input, local amax) of the scales that the group agrees on
        agreed = []
        for name, codec, x in (("q", qc, q), ("v", vc, v)):
            if codec == "fp8r":
                agreed.append((name, codec, *self._rotated(x, valid)))
            elif codec in ("int8", "fp8"):
                agreed.append((name, codec, x, self._amax(x, valid)))
            elif codec == "fp8c":
                agreed.append((name, codec, x, self._channel_amax(x, valid)))
            elif codec == "bf16":
                out[name] = (x, None)
        if stats_done is not None:
            stats_done.wait()
            means["k"] = self._k_mean(stats)
            if kc == "int8":
                # Any mean keeps the scores' softmax, as long as every rank takes the same
                # one; every rank rounds the same mean to bf16.
                k = k - means["k"].unsqueeze(1).to(k.dtype)
                means["k"] = None
        mean = means.get("k")
        if kc == "fp8r":
            agreed.insert(1, ("k", kc, *self._rotated(k, valid, mean)))
        elif kc in ("int8", "fp8"):
            agreed.insert(1, ("k", kc, k, self._amax(k, valid)))
        elif kc == "fp8c":
            agreed.insert(1, ("k", kc, k, self._channel_amax(k, valid)))
        elif kc == "bf16":
            out["k"] = (k, None)
        if kc == "mx8":
            out["k"] = mq.quantize_mxfp8_k(k, mean)
        elif kc == "mx6":
            mq.rotate_activation_mxfp6_quant_k(
                region("k_send"), self._k_scale_tok, k, mean
            )
        elif kc == "mx4":
            mq.rotate_activation_mxfp4_quant_k(region("k_send"), self.k_scale, k, mean)
            self._staged["ks"] = self.k_scale
        if agreed:
            amax = torch.cat([a for *_, a in agreed])
            dist.all_reduce(amax, op=dist.ReduceOp.MAX, group=self.group)
            fp8, at = dtypes.fp8, 0
            for name, codec, x, local in agreed:
                a, at = amax[at : at + local.numel()], at + local.numel()
                if codec == "fp8c":
                    out[name] = self._channel_quant(x, a)
                elif codec == "int8":
                    out[name] = mq._quantize_per_tensor(x, torch.int8, 127.0, 1.0, a)
                else:
                    out[name] = mq._quantize_per_tensor(
                        x, fp8, torch.finfo(fp8).max, 1.0, a
                    )
        if "k" in out:
            self._staged["k"], self._ks = out["k"]
            if kc == "mx8":
                self._staged["ks"] = self._ks
        if "v" in out:
            self._staged["v"], self._vs = out["v"]
        return out["q"]

    def stage(self, region):
        """Copy the staged parts head-major into their send regions (side stream)."""
        side = torch.cuda.current_stream()
        for name, x in self._staged.items():
            x = _bytes(x)
            row = x.shape[-1]
            copy_heads(
                region(f"{name}_send")[: self.H * self.SL * row].view(
                    self.H, self.SL, row
                ),
                x[0].transpose(0, 1),
            )
            x.record_stream(side)

    def _kv(self, region, side, tokens):
        """(K, K scales, V, V scales) of the send or receive regions over `tokens` tokens,
        with the scales that are not in the regions."""
        H = self.H

        def view(name, row, width=None):
            head = tokens * self.own[name] // self.SL
            return torch.as_strided(
                region(f"{name}_{side}"),
                (1, tokens, H, width or row),
                (H * head, row, head, 1),
            )

        ks = view("ks", 4) if "ks" in self.own else self._ks
        vs = self._vs
        if "vs" in self.own:
            per_head = tokens * self.own["vs"] // self.SL
            vs = region(f"vs_{side}")[: H * per_head].view(1, H, per_head)
        return view("k", self.k_row), ks, view("v", self.v_row, 128), vs

    def own_kv(self, region):
        """The own chunk for the stock row, which reads E8M0 K scales token-major."""
        k, _, v, vs = self._kv(region, "send", self.SL)
        _, kc, vc = self.codecs
        if kc not in _TILED:
            k = self._staged["k"]
        ks = self.k_scale if kc == "mx4" else self._ks
        if vc not in _TILED:
            v = self._staged["v"]
        return k, ks, v, vs

    def remote_kv(self, region):
        return self._kv(region, "recv", self.n * self.SL)


def _grid_groups(group, node_size):
    """(node group, Q group, node index, index in node) of `group` split into nodes of
    `node_size` consecutive ranks; each rank creates only the two groups it is in."""
    ranks = (
        dist.get_process_group_ranks(group)
        if group is not None
        else list(range(dist.get_world_size()))
    )
    me = dist.get_rank(group)
    node, local = divmod(me, node_size)
    node_g = dist.new_group(
        ranks[node * node_size : (node + 1) * node_size], use_local_synchronization=True
    )
    q_g = dist.new_group(ranks[local::node_size], use_local_synchronization=True)
    return node_g, q_g, node, local


def _hosts(group):
    hosts = [None] * dist.get_world_size(group)
    dist.all_gather_object(hosts, socket.gethostname(), group=group)
    return hosts


def _ranks_per_host(group):
    """The number of ranks of `group` on each host; they must be equal, consecutive blocks."""
    hosts = _hosts(group)
    size = hosts.count(hosts[0])
    if (
        any(hosts[i] != hosts[i - i % size] for i in range(len(hosts)))
        or len(hosts) % size
    ):
        raise ValueError(
            "the group's ranks do not form equal consecutive blocks per host; pass node_size"
        )
    return size


def _in_turns(turns, mine, make, group, what):
    """make() in turn `mine` of `turns`, with every rank of `group` in step between turns. If it
    raises on some ranks, they re-raise and every other rank raises RuntimeError, where a plain
    barrier would leave the others waiting."""
    built, cause = None, None
    for turn in range(turns):
        if turn == mine:
            try:
                built = make()
            except Exception as exc:  # noqa: BLE001 (re-raised once every rank knows)
                cause = exc
        errs = [None] * dist.get_world_size(group)
        dist.all_gather_object(errs, repr(cause) if cause else "", group=group)
        if cause is not None:
            raise cause
        bad = {r: e for r, e in enumerate(errs) if e}
        if bad:
            raise RuntimeError(f"{what} setup failed on ranks {bad}")
    return built


_RESERVED = []


def reserve_sdma_queues(group=None, num_queues=8, node_size=None, cross_transport=None):
    """Create now the SDMA queues that a FusedGatherAttention over `group` will use. Collective
    over `group`; the arguments are the constructor's.

    MORI connects `num_queues` queues to every rank of a group, this rank included, and puts all
    the loopback ones on SDMA engine 0, which holds 8 queues on gfx942 and gfx950. ROCr also opens queues
    there, for host copies on side streams (a broadcast weight load makes them), and once it
    has, a later gather fails in hsaKmtCreateQueueExt (out of resources). Queues belong to the
    process and later communicators reuse them, so calling this before such copies, right after
    the process groups exist, avoids the failure; ROCr copes with a full engine.
    """

    def reserve(g):
        sd = SdmaComm(group=g, num_queues=num_queues)
        sd.reserve("pad", PAD_BYTES)
        _RESERVED.append(sd.commit())

    world = dist.get_world_size(group)
    node_size = node_size or _ranks_per_host(group)
    M = world // node_size
    if M == 1:
        reserve(group)
        return
    kv_group, q_group, node, local = _grid_groups(group, node_size)
    cross = cross_transport or os.environ.get("AITER_FUSED_GATHER_CROSS")
    if not cross:
        cross = "sdma" if len(set(_hosts(q_group))) == 1 else "rdma"
    # One group at a time, as in FusedGatherAttention: MORI's bootstrap roots, set up at the
    # same time on one host, can pick the same port.
    for b in range(M):
        if b == node:
            reserve(kv_group)
        dist.barrier(group=group)
    if cross == "sdma":
        for c in range(node_size):
            if c == local:
                reserve(q_group)
            dist.barrier(group=group)


class FusedGatherAttention:
    """
    Sequence-parallel attention over the ranks of `group`, with the K/V all-gather fused into
    MHA v4. Each rank holds one chunk of `local_seq` tokens of Q, K and V; a call attends its
    Q chunk to the K/V chunks of all ranks. Construction and calls are collective.

    heads, local_seq, head_dim: the per-rank chunk [heads, local_seq, head_dim].
    group: the process group (default: the world).
    num_queues: puts in flight per peer. The ARRIVAL_WAIT build fixes it (8).
    node_size: the K/V group size: ranks per node of the grid, consecutive in the group and on
        one host, at least 2 (default: the group's ranks per host). A smaller node emulates
        more hosts.
    cross_transport: "sdma" or "rdma" for the Q group's puts between nodes. Default:
        AITER_FUSED_GATHER_CROSS, else SDMA when the Q group shares a host and RDMA otherwise.
    recipe: "bf16", or a recipe of aiter's MHA v4 to quantize Q, K and V per call and move
        them quantized; the inputs stay bf16. "mxfp6" / "mxfp4": Hadamard-rotated Q and K,
        E8M0 scales per 32 elements. "mxfp8": the same for Q and K, FP8 V with a per-tensor
        scale. "fp8": rotated Q and K, all FP8 with per-tensor scales. "i8fp8": INT8 Q and
        K, FP8 V, per-tensor scales. "bf16fp8": BF16 Q and K, FP8 V. "f8f6": FP8 Q and K as
        "fp8", MXFP6 V. "f6f8": MXFP6 Q and K, FP8 V with per-channel scales. "f6f4": MXFP6 Q
        and K, MXFP4 V. With MXFP6 or MXFP4 K or V, local_seq must be a multiple of 128. The
        per-tensor and per-channel scales come from an all-reduce of the amaxes over the group
        in each call. RECIPES lists the recipes this GPU has: all of them on gfx950, and on
        gfx942 bf16, fp8, i8fp8 and bf16fp8, whose FP8 is E4M3 FNUZ.

    Limits: gfx942 and gfx950, head_dim 128, no causal mask. The SDMA puts need MORI_ENABLE_SDMA=1
    and HSA_ENABLE_IPC_MODE_LEGACY=1; RDMA needs RDMA NICs.
    """

    def __init__(
        self,
        heads,
        local_seq,
        group=None,
        head_dim=128,
        num_queues=8,
        node_size=None,
        cross_transport=None,
        dtype=torch.bfloat16,
        recipe="bf16",
    ):
        if dtype != torch.bfloat16:
            raise ValueError(f"inputs must be bf16, not {dtype}")
        if recipe not in _ROWS:
            raise ValueError(f"recipe must be one of {sorted(_ROWS)}, not {recipe!r}")
        if recipe not in _recipes():
            raise ValueError(
                f"recipe {recipe!r} has no ARRIVAL_WAIT build on {get_gfx_runtime()}"
            )
        self.recipe = recipe
        base_row, wait_row, nq, puts = _code_objects(recipe, head_dim)
        if num_queues != nq:
            raise ValueError(
                f"the ARRIVAL_WAIT build waits on {nq} queues, not {num_queues}"
            )
        world = dist.get_world_size(group)
        node_size = node_size or _ranks_per_host(group)
        if node_size < 2:
            raise ValueError(
                f"node_size {node_size}: a node all-gathers K/V over SDMA and needs at least 2 ranks"
            )
        if world % node_size:
            raise ValueError(f"{world} ranks do not split into nodes of {node_size}")
        self.M = world // node_size
        self.world = world
        kv_group = group
        if self.M > 1:
            kv_group, q_group, self.node, local = _grid_groups(group, node_size)
            if len(set(_hosts(kv_group))) != 1:
                raise ValueError(f"a node of {node_size} ranks spans hosts")
            cross = cross_transport or os.environ.get("AITER_FUSED_GATHER_CROSS")
            if not cross:
                cross = "sdma" if len(set(_hosts(q_group))) == 1 else "rdma"
            if cross not in ("sdma", "rdma"):
                raise ValueError(f"cross_transport must be sdma or rdma, got {cross}")
            self.cross = cross
        self.quant = None
        if recipe != "bf16":
            self.quant = _QuantOperands(
                recipe,
                heads,
                local_seq,
                node_size,
                world,
                group,
                torch.device("cuda", torch.cuda.current_device()),
            )

        def make_gather():
            if self.quant is None:
                return SdmaGather(
                    heads,
                    local_seq,
                    head_dim=head_dim,
                    num_queues=num_queues,
                    group=kv_group,
                    dtype=dtype,
                    buffers=2,
                )
            fr = SdmaPieceGather(
                heads,
                self.quant.regions(),
                self.quant.pieces,
                num_queues=num_queues,
                group=kv_group,
                buffers=2,
                name=f"{recipe}_h{heads}_s{local_seq}",
            )
            fr.SL, fr.S = local_seq, node_size * local_seq
            return fr

        # One group at a time: MORI's bootstrap roots, set up at the same time on one host, can
        # pick the same port.
        if self.M == 1:
            fr = self.fr = make_gather()
        else:
            fr = self.fr = _in_turns(
                self.M, self.node, make_gather, group, "K/V gather"
            )
        if fr.puts_per_queue != puts * -(-heads // num_queues):
            raise RuntimeError(
                f"the gather puts {fr.puts_per_queue} times per queue but the ARRIVAL_WAIT "
                f"build counts {puts} puts per head"
            )
        self.base = _AsmFmha(*base_row)
        self.waitk = _AsmFmha(*wait_row)
        self.head_dim = head_dim
        self._seqlens = {}
        self.side = torch.cuda.Stream(priority=-1)
        if self.M == 1:
            self.o_part = torch.empty(
                2, heads, local_seq, head_dim, dtype=dtype, device=fr.dev
            )
            self.lse_part = torch.empty(
                2, heads, local_seq, dtype=torch.float32, device=fr.dev
            )
            self.o4 = [_bshd(self.o_part[j]) for j in range(2)]
            self.l3 = [self.lse_part[j].unsqueeze(0) for j in range(2)]
            return
        Exchange = SdmaExchange if self.cross == "sdma" else RdmaExchange
        q_parts = None
        if self.quant is not None:
            q_parts = (("q", self.quant.q_row, torch.uint8),)
            if self.quant.scale_travels:
                q_parts += (("qs", 4, torch.uint8),)
        self.ex = _in_turns(
            node_size,
            local,
            lambda: Exchange(
                heads,
                local_seq,
                head_dim=head_dim,
                num_queues=num_queues,
                group=q_group,
                q_parts=q_parts,
                puts=puts,
            ),
            group,
            f"{self.cross} Q exchange",
        )
        ex, n_rem = self.ex, self.M - 1
        self.o4 = [_bshd(ex.all_o[j]) for j in range(2)]
        self.l3 = [ex.all_lse[j].unsqueeze(0) for j in range(2)]
        # The visiting Q chunks, attended as one sequence, and its two partials.
        self.qr4 = _bshd(ex.q_recv)
        self.qsr4 = None
        if self.quant is not None and self.quant.scale_travels:
            self.qsr4 = _bshd(ex.qs_recv)
        self.rq_o = torch.empty(
            2, heads, n_rem * local_seq, head_dim, dtype=dtype, device=fr.dev
        )
        self.rq_lse = torch.empty(
            2, heads, n_rem * local_seq, dtype=torch.float32, device=fr.dev
        )
        self.ro4 = [_bshd(self.rq_o[j]) for j in range(2)]
        self.rl3 = [self.rq_lse[j].unsqueeze(0) for j in range(2)]

    def next_k(self):
        """The contiguous [H, R*SL, D] K buffer that the next call uses. Its slot 0 (tokens
        [0, SL) of every head) takes the local K when the caller writes it in place."""
        if self.quant is not None:
            raise ValueError(f"the {self.recipe} recipe quantizes K itself; pass k")
        return self.fr.k_recv

    def _ends(self, valid_kv_len):
        """(own chunk end, remote segment end). Trailing padding lies in the group's last
        chunk, which is the own segment on the last rank and ends the remote segment on the
        rest of its node, so masking it is shortening that segment."""
        fr, SL = self.fr, self.fr.SL
        pad = 0 if valid_kv_len is None else self.world * SL - valid_kv_len
        if not 0 <= pad < SL:
            raise ValueError(
                f"padding {pad} must lie within the last rank's {SL} tokens"
            )
        if self.M > 1 and self.node != self.M - 1:
            pad = 0
        last = fr.rank == fr.R - 1
        return (SL - pad if last else SL), (fr.S - SL if last else fr.S - SL - pad)

    def _segments(self, valid_kv_len):
        """(own chunk length, remote K/V views)."""
        fr, SL = self.fr, self.fr.SL
        own_end, rem_end = self._ends(valid_kv_len)
        return own_end, (
            _bshd(fr.k_recv[:, SL : SL + rem_end]),
            _bshd(fr.v_recv[:, SL : SL + rem_end]),
        )

    def _key_lengths(self, end, full):
        """None for a full segment, else an int32 [1] device tensor holding `end`."""
        if end == full:
            return None
        if end not in self._seqlens:
            self._seqlens[end] = torch.tensor(
                [end], dtype=torch.int32, device=self.fr.dev
            )
        return self._seqlens[end]

    def __call__(
        self, q, k, v, out, softmax_scale=None, valid_kv_len=None, token_major=False
    ):
        """
        Attend q to the K/V chunks of every rank in the group and write the result to out.

        q, k, v: [heads, local_seq, head_dim] with unit last stride and any other strides.
            k=None when the caller already wrote K into slot 0 of `next_k()`.
        out: contiguous [heads, local_seq, head_dim], or [local_seq, heads, head_dim] with
            token_major.
        valid_kv_len: the number of real tokens over all ranks (default: all). The padding
            after them must lie in the last rank's chunk.
        Returns out.
        """
        if self.quant is not None:
            if k is None:
                raise ValueError(f"the {self.recipe} recipe quantizes K itself; pass k")
            return self._call_quant(
                q, k, v, out, softmax_scale, valid_kv_len, token_major
            )
        fr = self.fr
        own_end, seg = self._segments(valid_kv_len)
        main = torch.cuda.current_stream()
        # Only the puts need Q and K/V head-major in the send buffers: stage and put them on
        # the side stream while the own chunk is attended from the inputs directly.
        self.side.wait_stream(main)
        before = fr.sig_base
        with torch.cuda.stream(self.side):
            if self.M > 1:
                copy_heads(self.ex.q_send, q)
                q.record_stream(self.side)
                q_base = self.ex.put_q()
            if k is not None:
                copy_heads(fr.own_k(), k)
                k.record_stream(self.side)
            copy_heads(fr.own_v(), v)
            v.record_stream(self.side)
            fr.put()
        k_own = _bshd(k if k is not None else fr.own_k())[:, :own_end]
        v_own = _bshd(v)[:, :own_end]
        q4 = _bshd(q)
        wait = {
            "wait_addrs": fr.wait_addrs,
            "wait_base": before,
            "wait_peers": fr.R - 1,
            "wait_err": fr.err,
        }
        self.base(q4, k_own, v_own, self.o4[0], self.l3[0], softmax_scale=softmax_scale)
        # The waiting workgroups of the remote launch must not keep this rank's put from issuing.
        main.wait_stream(self.side)
        if self.M > 1:
            # The visiting Q goes first: its launch on the own chunk needs no remote K/V, which
            # covers that arrival, and the own Q's remote launch then covers the partials' return.
            ex = self.ex
            self.waitk(
                self.qr4,
                k_own,
                v_own,
                self.ro4[0],
                self.rl3[0],
                softmax_scale=softmax_scale,
                wait_addrs=ex.wait_addrs,
                wait_base=q_base,
                wait_peers=self.M - 1,
                wait_err=fr.err,
            )
            self.waitk(
                self.qr4,
                *seg,
                self.ro4[1],
                self.rl3[1],
                softmax_scale=softmax_scale,
                **wait,
            )
            lse_merge(
                _parts(self.rq_o),
                self.rq_lse,
                _bshd(ex.send_o),
                ex.send_lse.unsqueeze(0),
            )
            o_target = ex.put_o()
        self.waitk(
            q4, *seg, self.o4[1], self.l3[1], softmax_scale=softmax_scale, **wait
        )
        out4 = out.unsqueeze(0) if token_major else _bshd(out)
        if self.M > 1:
            lse_merge(
                _parts(ex.all_o),
                ex.all_lse,
                out4,
                wait=(ex.wait_addrs, o_target, fr.err),
            )
        else:
            lse_merge(_parts(self.o_part), self.lse_part, out4)
        fr.flip()
        return out

    def _call_quant(self, q, k, v, out, softmax_scale, valid_kv_len, token_major):
        """__call__ for a quantized recipe: quantize, then the same schedule, with padding
        masked by per-launch key lengths, because MX scale images are laid out by the full
        segment length."""
        fr, ops, SL = self.fr, self.quant, self.fr.SL
        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(self.head_dim)
        own_end, rem_end = self._ends(valid_kv_len)
        own_len = self._key_lengths(own_end, SL)
        rem_len = self._key_lengths(rem_end, fr.S - SL)
        q4, q_scale = ops.quantize(
            _bshd(q).contiguous(),
            _bshd(k).contiguous(),
            _bshd(v).contiguous(),
            softmax_scale,
            fr.region,
            own_end,
        )
        main = torch.cuda.current_stream()
        self.side.wait_stream(main)
        before = fr.sig_base
        with torch.cuda.stream(self.side):
            if self.M > 1:
                self.ex.q_send.copy_(_bytes(q4)[0].permute(1, 0, 2))
                if ops.scale_travels:
                    self.ex.qs_send.copy_(q_scale[0].permute(1, 0, 2))
                q_base = self.ex.put_q()
            ops.stage(fr.region)
            fr.put()
        k_own, ks_own, v_own, vs_own = ops.own_kv(fr.region)
        k_rem, ks_rem, v_rem, vs_rem = ops.remote_kv(fr.region)
        if ops.codecs[1] in _UNTILED_K and ops.codecs[2] in _UNTILED_V:
            # No scale indexes tokens, so shorter views mask the padding; gfx942's FP8 rows
            # have no per-batch key lengths.
            k_own, v_own = k_own[:, :own_end], v_own[:, :own_end]
            k_rem, v_rem = k_rem[:, :rem_end], v_rem[:, :rem_end]
            own_len = rem_len = None
        d = self.head_dim
        own = {
            "head_dim": d,
            "k_scale": ks_own,
            "v_scale": vs_own,
            "seqlens_k": own_len,
        }
        rem = {
            "head_dim": d,
            "k_scale": ks_rem,
            "v_scale": vs_rem,
            "seqlens_k": rem_len,
        }
        wait = {
            "wait_addrs": fr.wait_addrs,
            "wait_base": before,
            "wait_peers": fr.R - 1,
            "wait_err": fr.err,
        }
        self.base(q4, k_own, v_own, self.o4[0], self.l3[0], q_scale=q_scale, **own)
        main.wait_stream(self.side)
        if self.M > 1:
            ex = self.ex
            visiting_scale = self.qsr4 if ops.scale_travels else q_scale
            self.waitk(
                self.qr4,
                k_own,
                v_own,
                self.ro4[0],
                self.rl3[0],
                q_scale=visiting_scale,
                wait_addrs=ex.wait_addrs,
                wait_base=q_base,
                wait_peers=self.M - 1,
                wait_err=fr.err,
                **own,
            )
            self.waitk(
                self.qr4,
                k_rem,
                v_rem,
                self.ro4[1],
                self.rl3[1],
                q_scale=visiting_scale,
                **rem,
                **wait,
            )
            lse_merge(
                _parts(self.rq_o),
                self.rq_lse,
                _bshd(ex.send_o),
                ex.send_lse.unsqueeze(0),
            )
            o_target = ex.put_o()
        self.waitk(
            q4, k_rem, v_rem, self.o4[1], self.l3[1], q_scale=q_scale, **rem, **wait
        )
        out4 = out.unsqueeze(0) if token_major else _bshd(out)
        if self.M > 1:
            lse_merge(
                _parts(ex.all_o),
                ex.all_lse,
                out4,
                wait=(ex.wait_addrs, o_target, fr.err),
            )
        else:
            lse_merge(_parts(self.o_part), self.lse_part, out4)
        fr.flip()
        return out

    def timed_out(self):
        """True if an arrival wait has timed out since construction (the result is then wrong)."""
        return bool(self.fr.err.item())

    def close(self):
        """Collective: free the communicators and buffers."""
        if self.M > 1:
            self.ex.close()
        self.fr.close()
