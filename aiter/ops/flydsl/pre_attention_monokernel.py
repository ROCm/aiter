# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The pre-attention monokernel: the self-attention input op under Ulysses parallelism.

One persistent kernel per call computes the fused Q/K/V projection, applies the model's Q/K
prep (``PrepSpec``), quantizes Q, K and V into an Attention A2A profile and sends the
all-to-all as SDMA copies from inside the kernel. Each rank receives, byte for byte, the
packed MHA-v4 buffers that ``AttentionA2AIntraNodeOp(return_packed=True, hadamard=False)``
returns for the same profile when it is given the prepped projections, so the MHA path is
unchanged. The op's own Hadamard (``hadamard=True``) is the Sylvester-order WHT, a different
rotation from the prep's DPP-ordered one, so a default op does not give the same bytes.

The projection's GEMM hosts the transport as hooks (``kernels/gemm_hooks.py``,
``kernels/pre_attention_monokernel_hooks.py``). ``gemm`` picks the host: the INT8 4-wave
GEMM (``"int8"``), the MXFP6 A6W6 4-wave GEMM (``"a6w6"``) or the MXFP4 A4W4 4-wave GEMM
(``"a4w4"``).
"""

import hashlib
import os
import warnings

import flydsl.expr as fx
import torch
import torch.distributed as dist

from aiter.jit.utils.chip_info import get_cdna4_num_xcds, get_cu_num, get_gfx_runtime
from aiter.utility import dtypes

from . import attention_a2a_intranode, pre_attention_monokernel_layout
from .attention_a2a_intranode import PackedRoleResult
from .attention_a2a_profiles import AttentionA2AProfile, attention_a2a_profile
from .communication_ops_host_utils import _vote
from .kernels import (
    attention_a2a_intranode_kernel,
    gemm_a4w4_4wave_host,
    gemm_a6w6_4wave_host,
    gemm_a8w8_int8_4wave,
)

# Callers pack the fused weight for gemm="a6w6" and gemm="a4w4" in this row order.
from .kernels.gemm_a6w6_4wave_host import host_weight_order  # noqa: F401
from .kernels.gemm_hooks import GemmHooks
from .kernels.qk_prep import HEAD_DIM, Hadamard, PrepSpec
from .kernels.tensor_shim import _compile_only
from .pre_attention_monokernel_layout import role_layouts

# The host GEMMs by name; each host's own block sizes set the session's block counts.
HOSTS = {
    "int8": gemm_a8w8_int8_4wave,
    "a6w6": gemm_a6w6_4wave_host,
    "a4w4": gemm_a4w4_4wave_host,
}
GEMMS = tuple(HOSTS)
# A CU mask can leave workgroups of the persistent kernel without a CU.
_CU_MASK_ENV = ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK")


def _resolve_profile(profile):
    return attention_a2a_profile(profile) if isinstance(profile, str) else profile


def pre_attention_monokernel_unsupported(
    *, world_size, rows, K, heads, profile, gemm, prep=None, valid_kv_len=None
):
    """Why the monokernel cannot run this configuration, or None when it can.

    ``rows`` are the tokens per rank, ``heads`` the heads of one role before the exchange,
    ``K`` the projection's input width, ``gemm`` the host GEMM. Callers fall back to the
    unfused path on a reason.

    Precondition: the ``world_size`` ranks are on one node. This function cannot see the
    group; the constructor checks that every rank reaches every peer by load/store.
    """
    if gemm not in GEMMS:
        return f"gemm must be one of {GEMMS}, got {gemm!r}"
    if get_gfx_runtime() != "gfx950":
        return f"needs gfx950, got {get_gfx_runtime()}"
    from ..communication import _mori_env

    try:
        # As the session finds it, also through AITER_MORI_PATH.
        with _mori_env():
            import mori.cco  # noqa: F401
    except ImportError:
        return "needs MORI with CCO"
    try:
        profile = _resolve_profile(profile)
    except ValueError as error:
        return str(error)
    if not isinstance(profile, AttentionA2AProfile):
        return f"profile must be a name or an AttentionA2AProfile, got {profile!r}"
    if prep is not None and not isinstance(prep, PrepSpec):
        return f"prep must be a PrepSpec, got {prep!r}"
    if prep is not None and profile.hadamard and not prep.hadamard:
        return f"profile {profile.name} needs the prep's Q/K Hadamard"
    if (
        prep is not None
        and prep.hadamard
        and Hadamard.gain not in prep.gains().values()
    ):
        return (
            "a Hadamard prep needs a column op before it, such as a norm's weight, to "
            "take its 128 ** -0.5 gain"
        )
    if world_size not in (2, 4, 8):
        return f"world_size must be 2, 4 or 8, got {world_size}"
    masked = [name for name in _CU_MASK_ENV if os.environ.get(name)]
    if masked:
        return f"a CU mask is set ({', '.join(masked)}): residency is unknown"
    from ..communication import sdma_env_refusal

    refusal = sdma_env_refusal()
    if refusal is not None:
        return refusal
    if heads % world_size:
        return f"{heads} heads do not split over {world_size} ranks"
    host = HOSTS[gemm]
    if heads * HEAD_DIM % host.BLOCK_N:
        return f"heads * {HEAD_DIM} must be a multiple of {host.BLOCK_N}"
    if gemm == "int8" and K % (2 * host.BLOCK_K):
        return f"K must be a multiple of {2 * host.BLOCK_K}, got {K}"
    if gemm == "a4w4" and K % host.BLOCK_K:
        return f"K must be a multiple of {host.BLOCK_K}, got {K}"
    if K <= 0:
        return f"K must be positive, got {K}"
    if rows <= 0 or rows % profile.pad_multiple:
        return f"rows per rank must be a positive multiple of {profile.pad_multiple}"
    n = 3 * heads * HEAD_DIM
    if gemm == "a6w6":
        from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

        a_bytes, b_bytes = (
            mxfp6_gemm_pack_size(rows, K)[0],
            mxfp6_gemm_pack_size(n, K)[0],
        )
    elif gemm == "a4w4":
        a_bytes, b_bytes = rows * K // 2, n * K // 2
    else:
        a_bytes, b_bytes = rows * K, n * K
    for what, nbytes in (
        ("activations", a_bytes),
        ("fused weight", b_bytes),
        ("fused projection", rows * n * 2),
    ):
        # The host GEMMs' byte offsets are signed 32-bit, as their standalone ops check.
        if nbytes >= 2**31:
            return (
                f"the {what} take {nbytes} bytes; the host GEMM addresses below 2**31"
            )
    workgroups, xcds = get_cu_num(), get_cdna4_num_xcds()
    if workgroups % xcds:
        return f"{workgroups} CUs do not split over {xcds} XCDs"
    seq_full = rows * world_size
    if valid_kv_len is not None and valid_kv_len != seq_full:
        if not profile.direct_kv_output:
            return f"valid_kv_len needs a profile with direct K/V output, not {profile.name}"
        if not seq_full - rows < valid_kv_len <= seq_full:
            return "valid_kv_len must leave padding only in the last rank's rows"
    try:
        role_layouts(profile, 0, world_size, rows, heads, valid_kv_len)
    except ValueError as error:
        return str(error)
    return None


def _source_key():
    """Digest of the code the hooks are built from, so changed hooks get new binaries."""
    from .kernels import pre_attention_monokernel_hooks, pre_attention_monokernel_quant

    digest = hashlib.sha1(usedforsecurity=False)
    for module in (
        pre_attention_monokernel_hooks,
        pre_attention_monokernel_quant,
        pre_attention_monokernel_layout,
        attention_a2a_intranode,
        attention_a2a_intranode_kernel,
    ):
        with open(module.__file__, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()[:8]


class PreAttentionMonokernel:
    """The monokernel on one rank of a Ulysses group, for one shape and profile.

    Owns the MORI CCO communicator and window (each role's receive buffers, double-buffered
    by call parity, and the control words), the cached staging buffer, the aux buffer and
    the projection scratch. Every rank of ``group`` constructs it with the same arguments
    and calls it in the same order on one stream. The group must be on one node; the
    constructor checks that MORI reaches every peer by load/store. A rank that fails to set
    up the session, or to check or compile its first call, makes every rank raise: no rank
    waits on a peer that gave up.

    Residency (the ``gemm_hooks`` contract): every workgroup of a call stays resident, one
    per CU, until the call ends, because the hooks spin on other workgroups' counters and on
    the peers. The caller runs no kernel beside a call, on this GPU or a peer's, that takes
    CUs from it; a CU mask (``HSA_CU_MASK``, ``ROC_GLOBAL_CU_MASK``) is refused. A violation
    hangs the call, as the spin waits have no timeout. A call cannot be captured in a CUDA
    graph: the generation that orders the counters and the receive parity advance on the
    host.

    ``rows``: tokens per rank. ``heads``: heads of each role before the exchange, 128
    channels each. ``K``: input width of the projection. ``profile``: an Attention A2A
    profile, by name or ``AttentionA2AProfile``. ``prep``: the Q/K prep, a ``PrepSpec``;
    its ``hadamard`` is on where the profile's is, and may be on where it is not
    (``int8-e4m3``): Q and K pass the same rotation, which leaves the scores unchanged,
    and the quantization takes the rotated values. ``valid_kv_len``: global tokens
    before the sequence padding, trimming K/V for profiles with direct K/V output.
    ``gemm``: the host GEMM, ``"int8"``, ``"a6w6"`` or ``"a4w4"``.
    """

    def __init__(
        self,
        *,
        rank,
        world_size,
        rows,
        K,
        heads,
        profile,
        group,
        gemm,
        prep,
        valid_kv_len=None,
        softmax_scale=None,
    ):
        from ..communication import SdmaWindow
        from .kernels.pre_attention_monokernel_hooks import FACTORS, Plan, make_hooks

        self.profile = _resolve_profile(profile)
        if not isinstance(prep, PrepSpec):
            raise TypeError(f"prep must be a PrepSpec, got {prep!r}")
        self.prep = prep
        reason = pre_attention_monokernel_unsupported(
            world_size=world_size,
            rows=rows,
            K=K,
            heads=heads,
            profile=self.profile,
            prep=self.prep,
            valid_kv_len=valid_kv_len,
            gemm=gemm,
        )
        if reason is not None:
            raise ValueError(f"pre-attention monokernel: {reason}")
        self.gemm = gemm
        if group is None or group.size() != world_size or dist.get_rank(group) != rank:
            raise ValueError(
                "group must be the Ulysses process group, with size world_size and this "
                "process at rank"
            )
        self._factors_at = FACTORS
        self.rank, self.world_size, self.rows, self.K = rank, world_size, rows, K
        self.role_cols = heads * HEAD_DIM
        self.heads_local = heads // world_size
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.layouts = role_layouts(
            self.profile, rank, world_size, rows, heads, valid_kv_len, softmax_scale
        )
        workgroups, xcds = get_cu_num(), get_cdna4_num_xcds()
        self.workgroups, self.xcds = workgroups, xcds
        self.plan = plan = Plan(self.layouts, world_size, rows, heads, workgroups)
        config = (
            rows,
            K,
            heads,
            self.profile.name,
            self.prep,
            valid_kv_len,
            softmax_scale,
            workgroups,
            xcds,
            gemm,
        )
        configs = [None] * world_size
        dist.all_gather_object(configs, config, group=group)
        if any(c != configs[0] for c in configs):
            raise ValueError(
                f"ranks disagree on the monokernel configuration: {configs}"
            )

        self.group = group
        self._compiled = None
        self.sdma = None
        # A construction that fails from here on releases this rank's communicator.
        try:
            # Every rank learns whether every rank got through before the barrier: a rank
            # that failed past MORI's collective setup must not be awaited there.
            error = None
            try:
                self.sdma = SdmaWindow(
                    group=group,
                    rank=rank,
                    world_size=world_size,
                    nbytes=plan.window_bytes,
                    owner="pre-attention monokernel",
                )
                self.bytes = self.sdma.bytes
                # Each receive buffer is a tensor of its own, as the A2A op's are: consumers
                # address a packed buffer from the start of its storage. One set per call
                # parity.
                buffer = self.sdma.buffer

                self._payloads = [
                    [
                        buffer(
                            p * plan.parity_bytes + plan.recv_payload[role],
                            layout.payload_bytes,
                        )
                        for role, layout in enumerate(self.layouts)
                    ]
                    for p in range(2)
                ]
                self._scales = [
                    [
                        buffer(
                            p * plan.parity_bytes + plan.recv_scale[role],
                            layout.scale_bytes,
                        )
                        for role, layout in enumerate(self.layouts)
                    ]
                    for p in range(2)
                ]
                self.generation = 0
                self.staging = torch.zeros(
                    plan.staging_bytes, dtype=torch.uint8, device=self.device
                )
                self.aux = torch.zeros(
                    plan.aux_bytes // 4, dtype=torch.float32, device=self.device
                )
                self.planar = torch.empty(
                    3 * rows * self.role_cols, dtype=torch.bfloat16, device=self.device
                )
                self.partials = torch.empty(
                    2 * rows * 3 * heads, dtype=torch.float32, device=self.device
                )

                kernels = HOSTS[gemm]
                self.blocks_per_role = blocks_per_role = -(-rows // kernels.BLOCK_M) * (
                    self.role_cols // kernels.BLOCK_N
                )
                role_hook, first_block_hook, tile_hook = make_hooks(
                    rank,
                    world_size,
                    rows,
                    self.role_cols,
                    self.layouts,
                    plan,
                    blocks_per_role,
                    workgroups,
                    xcds,
                    row_factor=self.prep.row_factor,
                    head_dim=HEAD_DIM,
                )
                # Everything the hooks were built from that the GEMM's name does not
                # cover; the prep's tags, the row-factor op's among them, are in the
                # GEMM's name.
                key = (
                    f"pam{_source_key()}{self.profile.name.replace('-', '')}m{rows}"
                    f"k{self.layouts[1].sequence}r{rank}w{world_size}c{workgroups}x{xcds}"
                    + (f"s{softmax_scale:g}" if softmax_scale is not None else "")
                )
                host = {
                    "xcd_swizzle": 8,
                    "num_cu": workgroups,
                    "num_xcds": xcds,
                    "prep": self.prep,
                    "roles": 3,
                    "role_cols": self.role_cols,
                    "hooks": GemmHooks(
                        tile=tile_hook,
                        first_block=first_block_hook,
                        role_end=role_hook,
                        key=key,
                    ),
                    "col_amax_offset": (
                        plan.vpc if self.layouts[2].scale == "channel" else None
                    ),
                }
                if gemm == "a6w6":
                    self.launch = kernels.compile_a6w6_host_4w(
                        K=-(-K // kernels.BLOCK_K) * kernels.BLOCK_K, **host
                    )
                elif gemm == "a4w4":
                    self.launch = kernels.compile_a4w4_host_4w(K=K, **host)
                else:
                    self.launch = kernels.compile_int8_gemm_4w(K=K, **host)
                torch.cuda.synchronize()
            except Exception as exc:  # noqa: BLE001
                error = exc
            _vote(group, error, action="set up the pre-attention monokernel")
            self.sdma.barrier()
        except BaseException:
            self._release()
            raise

    def __call__(self, x_q, x_scale, weight, columns, tables=None, weight_scale=None):
        """One call; returns the packed (payload, scale) of Q, K and V.

        INT8 host: ``x_q``: INT8 ``[rows, K]`` activations, ``x_scale``: their FP32 row
        scales. ``weight``: the fused Q/K/V INT8 weight ``[3 * heads * 128, K]``,
        preshuffled with ``shuffle_weight(layout=(16, 16))``.

        A6W6 host: ``x_q`` and ``x_scale``: the activations as ``quant_mxfp6_gemm`` packs
        them. ``weight`` and ``weight_scale``: the fused Q/K/V weight's rows in the host
        layout (``w[host_weight_order(3 * heads * 128)]``), packed the same way.

        A4W4 host: ``x_q`` and ``x_scale``: the activations' MXFP4 codes ``[rows, K / 2]``
        and shuffled E8M0 scales ``[pad256(rows), K / 32]``, as
        ``get_hip_quant(QuantType.per_1x32)(x, shuffle=True)`` returns them (or their
        bytes). ``weight`` and ``weight_scale``: the fused Q/K/V weight's rows in the host
        layout, quantized the same way, the codes then ``shuffle_weight(layout=(16, 16))``.

        ``columns``: FP32 per column of the fused weight, as ``prep.pack_columns`` packs
        them: the INT8 host's column scales (the MX hosts take none: ``scales=None``),
        then the biases (``prep.bias``), then the prep's column vectors (V's are unused).
        ``tables``: the prep's FP32 tables, ``[rows, prep.table_width]``, as
        ``prep.pack_tables`` packs them (with tables).

        The results alias this call's half of the receive buffers, which a peer refills two
        calls later; consumers run on this stream before then. A call that raises before
        its launch (a closed session, an operand or the current stream on another device, a
        failed first compile) leaves the session as it was.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "pre-attention monokernel: a call cannot be captured in a CUDA graph, as "
                "its generation and receive parity advance on the host"
            )
        sdma = getattr(self, "sdma", None)
        if sdma is None or sdma.comm is None:
            raise RuntimeError("pre-attention monokernel: the session is closed")
        generation = self.generation + 1
        operands = (x_q, x_scale, weight, columns, tables, weight_scale)
        if self._compiled is None:
            # A call waits on every peer: no rank launches the first call before every
            # rank has checked it and compiled.
            error = None
            try:
                args = self._launch_args(generation, *operands)
                compiled = _compile_only(self.launch, *args)
            except Exception as exc:  # noqa: BLE001
                error = exc
            _vote(
                self.group,
                error,
                action="prepare the pre-attention monokernel's first call",
            )
            self._compiled = compiled
        else:
            args = self._launch_args(generation, *operands)
        self._compiled(*args)
        # Only a launched call moves the generation, and with it the receive parity, on.
        self.generation = generation
        return tuple(PackedRoleResult(self.payload(r), self.scale(r)) for r in range(3))

    def _launch_args(
        self, generation, x_q, x_scale, weight, columns, tables, weight_scale
    ):
        """The kernel's arguments for a call at ``generation``, after checking the
        operands and the current stream."""
        rows, n = self.rows, 3 * self.role_cols
        prep = self.prep
        column_sets = (self.gemm == "int8") + prep.bias + len(prep.columns)
        if self.gemm == "a4w4":
            # The quantizer's dtypes, or their bytes; the shuffled scales pad rows to 256.
            codes, e8m0 = (dtypes.fp4x2, torch.uint8), (dtypes.fp8_e8m0, torch.uint8)
            operands = (
                ("x_q", x_q, codes, rows * self.K // 2),
                ("x_scale", x_scale, e8m0, -(-rows // 256) * 256 * self.K // 32),
                ("weight", weight, codes, n * self.K // 2),
                ("weight_scale", weight_scale, e8m0, n * self.K // 32),
            )
        elif self.gemm == "a6w6":
            from aiter.ops.gemm_op_a6w6 import mxfp6_gemm_pack_size

            x_sizes = mxfp6_gemm_pack_size(rows, self.K)
            w_sizes = mxfp6_gemm_pack_size(n, self.K)
            operands = (
                ("x_q", x_q, torch.uint8, x_sizes[0]),
                ("x_scale", x_scale, torch.uint8, x_sizes[1]),
                ("weight", weight, torch.uint8, w_sizes[0]),
                ("weight_scale", weight_scale, torch.uint8, w_sizes[1]),
            )
        else:
            operands = (
                ("x_q", x_q, torch.int8, rows * self.K),
                ("x_scale", x_scale, torch.float32, rows),
                ("weight", weight, torch.int8, n * self.K),
            )
        for name, tensor, dtype, numel in (
            operands
            + (
                (("columns", columns, torch.float32, column_sets * n),)
                if column_sets
                else ()
            )
            + (
                (("tables", tables, torch.float32, rows * prep.table_width),)
                if prep.tables
                else ()
            )
        ):
            allowed = tuple(
                dict.fromkeys(dtype if isinstance(dtype, tuple) else (dtype,))
            )
            if (
                tensor is None
                or tensor.dtype not in allowed
                or tensor.numel() != numel
                or not tensor.is_contiguous()
                or tensor.device != self.device
            ):
                raise ValueError(
                    f"{name} must be a contiguous {' or '.join(map(str, allowed))} "
                    f"tensor of {numel} elements on {self.device}"
                )
        # The kernel reads no operand it has nothing for; any tensor serves.
        if not column_sets:
            columns = self.partials
        if not prep.tables:
            tables = columns
        stream = torch.cuda.current_stream()
        if stream.device != self.device:
            raise ValueError(
                f"pre-attention monokernel: the current stream is on {stream.device}, "
                f"the session on {self.device}"
            )
        if self.gemm == "a4w4":
            # FlyDSL takes no FP4 or E8M0 tensors.
            x_q, x_scale, weight, weight_scale = (
                t.view(torch.uint8) for t in (x_q, x_scale, weight, weight_scale)
            )
        scales = (x_scale.view(-1),) + (
            (weight_scale.view(-1),) if self.gemm != "int8" else ()
        )
        return (
            x_q.view(-1),
            weight.view(-1),
            self.planar,
            *scales,
            columns.view(-1),
            tables.view(-1),
            self.partials,
            self.aux.data_ptr(),
            self.planar.data_ptr(),
            self.partials.data_ptr(),
            self.staging.data_ptr(),
            self.sdma.dev_comm.ptr,
            self.sdma.win.handle,
            generation,
            rows,
            n,
            fx.Stream(stream),
        )

    def payload(self, role):
        """The role's receive payload of the last call, the A2A op's packed bytes."""
        return self._payloads[self.generation % 2][role]

    def scale_storage(self, role):
        """The role's receive scale storage of the last call, with the consumer padding."""
        return self._scales[self.generation % 2][role]

    def scale(self, role):
        """The role's scale as the A2A op's packed result exposes it: FP32 [1] per tensor,
        FP32 [1, heads_local, 128] per channel, else the E8M0 bytes."""
        layout = self.layouts[role]
        view = self.scale_storage(role)[: layout.scale_view_bytes]
        if layout.scale == "tensor":
            return view.view(torch.float32)
        if layout.scale == "channel":
            return view.view(torch.float32).view(1, self.heads_local, HEAD_DIM)
        return view

    def projection(self, role):
        """The role's BF16 projection of the last call, after the prep, ``[rows, heads * 128]``."""
        return self.planar.view(3, self.rows, self.role_cols)[role]

    def factors(self, role):
        """The row factors of Q (0) or K (1) of the last call, FP32 [rows], for a prep with
        a row-factor op."""
        start = self._factors_at // 4 + role * self.rows
        return self.aux[start : start + self.rows]

    def _skip_calls(self, calls):
        """For tests: the state ``calls`` more calls would leave, without running them, so
        that the next calls reach the counters' 32-bit wrap. It moves the generation and
        every counter on; the peers' generation words need not move, as a call waits for
        its own generation. Every rank calls it between the same two calls."""
        from .kernels.pre_attention_monokernel_hooks import (
            AMAXED,
            COUNTERS,
            DONE,
            FLUSHED,
            PC_COUNT,
            READY,
        )

        torch.cuda.synchronize()
        ctl = self.bytes[self.plan.ctl :].view(torch.int32)
        aux = self.aux.view(torch.int32)
        counters = [(aux, role, self.blocks_per_role) for role in range(3)]
        for role in range(3):
            at = (COUNTERS + role * 16) // 4
            counters += [
                (ctl, at + AMAXED // 4, self.workgroups),
                (ctl, at + DONE // 4, self.workgroups),
                (ctl, at + FLUSHED // 4, self.xcds),
                (ctl, at + READY // 4, 1),
            ]
        counters.append((ctl, PC_COUNT // 4, self.workgroups))
        for words, at, per_call in counters:
            value = (int(words[at]) + calls * per_call) % 2**32
            words[at] = value - 2**32 if value >= 2**31 else value
        torch.cuda.synchronize()
        self.generation += calls

    def close(self):
        """Collective: every rank calls it after its last call. The session is unusable
        after it; a second call does nothing."""
        sdma = getattr(self, "sdma", None)
        if sdma is not None:
            sdma.close()

    def _release(self):
        """This rank's communicator and what it holds, without meeting the other ranks."""
        sdma = getattr(self, "sdma", None)
        if sdma is not None:
            sdma.release()

    def __del__(self):
        sdma = getattr(self, "sdma", None)
        if sdma is not None and sdma.comm is not None:
            warnings.warn(
                "PreAttentionMonokernel was not closed; its communicator, window and SDMA "
                "queue leak. Call close() on every rank.",
                ResourceWarning,
                stacklevel=2,
            )
