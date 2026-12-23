# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Routed-only inference ABI for the EP4 four-stage shared-expert pipeline.

The caller supplies the EP group's host token counts and registers each layer's
separate native-MXFP8 shared weights during eager warmup. No ATOM import is
required. Fixed-capacity staging preserves all addresses and peer-plane strides;
host execution widths and valid routing bound each graph's work and communication.
"""

from contextlib import contextmanager
from dataclasses import replace

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .uniq_compile import prewarm_compiled_runtime
from flydsl.utils import env

from aiter.ops.flydsl.uniq_execution import ExecutionConfiguration
from aiter.ops.flydsl.kernels.tensor_shim import (
    _compile_and_keep, _run_compiled, current_stream_arg, ptr_arg,
)
from aiter.ops.flydsl.kernels.uniq_comm.inference_staging import build_inference_staging


def inference_shared_geometry(recipe, geometry):
    """Return the private shared-slot geometry without changing the public ABI."""
    if (
        geometry.world_size, geometry.model_dim, geometry.inter_dim,
        geometry.experts, geometry.topk, geometry.shared_experts_per_rank,
    ) != (4, 5120, 2304, 384, 6, 0):
        return None
    if not 4096 <= geometry.max_tokens_per_rank <= 32768:
        return None
    from aiter.ops.flydsl.uniq_moe_gfx1250 import supports_unique_comm

    private = replace(geometry, experts=388, topk=7, shared_experts_per_rank=1)
    unclamped = replace(recipe, compute=replace(recipe.compute, swiglu_limit=0.0))
    return private if supports_unique_comm(unclamped, private) else None


def shared_step_uses_four_stage(token_counts, world, capacity):
    """Choose one protocol for the whole EP group from host metadata only."""
    if token_counts is None:
        return False
    if not isinstance(token_counts, (tuple, list)) or len(token_counts) != world:
        raise ValueError("shared execution needs one host token count per EP rank")
    if any(type(n) is not int or not 0 <= n <= capacity for n in token_counts):
        raise ValueError("EP token counts must be host ints within the arena capacity")
    return max(token_counts) >= 4096


def _tensor_key(tensor):
    return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
            tensor.dtype, tensor.device)


def _unshuffle_native_weight(weight):
    """Invert shuffle_weight(layout=(16, 16)) on a one-byte FP8 matrix."""
    n, k = weight.shape
    return weight.view(torch.uint8).view(n // 16, k // 32, 2, 16, 16).permute(
        0, 3, 1, 2, 4).contiguous().view(n, k)


def _expand_block_scales(scale, rows, columns):
    """Expand ATOM's compact row-major 32x32 E8M0 weight scales."""
    # LinearBase keeps native group_rows=32 scales in checkpoint order. Only
    # native group_rows=1 scales are preshuffled during its post-load step.
    if tuple(scale.shape) != (rows, columns):
        raise ValueError(
            f"Shared 32x32 scales must be row-major {(rows, columns)}, "
            f"got {tuple(scale.shape)}"
        )
    # The native GEMM reads one scale per output row and 32 K values.
    # Each checkpoint 32x32 scale therefore applies to 32 consecutive rows.
    return scale.view(torch.uint8).repeat_interleave(32, dim=0).contiguous()


def unpack_atom_shared_weights(weights, hidden, inter, device):
    """Decode the two post-load ATOM shared linears, without changing them."""
    if len(weights) != 4:
        raise ValueError("Shared weights must be (w13, w2, w13_scale, w2_scale)")
    w1, w2, s1, s2 = weights
    weight_dtypes = (torch.uint8, torch.float8_e4m3fn)
    scale_dtypes = (torch.uint8,) + tuple(
        getattr(torch, name) for name in ("float8_e8m0fnu",) if hasattr(torch, name))
    if w1.dtype not in weight_dtypes or w2.dtype not in weight_dtypes:
        raise ValueError("Shared weights must use the native E4M3FN MXFP8 format")
    if s1.dtype not in scale_dtypes or s2.dtype not in scale_dtypes:
        raise ValueError("Shared block scales must use E8M0 bytes")
    if tuple(w1.shape) != (2 * inter, hidden) or tuple(w2.shape) != (hidden, inter):
        raise ValueError("Shared expert must be unsharded with the model's full width")
    if any(t.device != device or t.element_size() != 1 or not t.is_contiguous()
           for t in weights):
        raise ValueError("Shared FP8 weights and E8M0 scales must be contiguous on the launch device")
    if s1.ndim != 2 or s2.ndim != 2:
        raise ValueError("Shared block scales must be two-dimensional")
    return (
        _unshuffle_native_weight(w1),
        _unshuffle_native_weight(w2),
        _expand_block_scales(s1, 2 * inter // 32, hidden // 32),
        _expand_block_scales(s2, hidden // 32, inter // 32),
    )


class InferenceSharedPipeline:
    """One communication instance, fixed staging and per-layer shared bindings."""

    def __init__(self, operator, geometry):
        self.operator, self.geometry = operator, geometry
        if operator._plans:
            raise ValueError("Configure masked inference input before precompilation")
        operator._inference_input_mask = True
        self.bindings = {}
        self.active = None
        self.active_counts = None
        self.active_configuration = None
        self.configured = False
        capacity, k, hidden = operator.tokens, operator.route_k, operator.hidden
        self.x = torch.empty((capacity, hidden), dtype=torch.bfloat16, device=operator.device)
        self.ids = torch.empty((capacity, k + 1), dtype=torch.int32, device=operator.device)
        self.weights = torch.empty((capacity, k + 1), dtype=torch.float32, device=operator.device)
        self._staging = build_inference_staging(
            hidden=hidden, experts=operator.experts, route_k=k, rank=geometry.rank)
        pb = flyc.from_c_void_p(fx.BFloat16, 0)
        pf = flyc.from_c_void_p(fx.Float32, 0)
        pi = flyc.from_c_void_p(fx.Int32, 0)
        # Width zero takes the launcher's empty branch. Startup retains a
        # compiled handle without dispatching or dereferencing placeholders.
        with torch.cuda.device(operator.device):
            handle = _compile_and_keep(self._staging, pb, pf, pi, pb, pf, pi, 0, fx.Stream(None))
            prewarm_compiled_runtime(handle)
        if handle is not None:
            self._staging._cf = handle
        elif not env.compile.compile_only:
            raise RuntimeError("Inference staging precompile returned no executable handle")

    def runs(self, token_counts):
        return shared_step_uses_four_stage(
            token_counts, self.geometry.world_size, self.operator.tokens)

    def bind(self, routed_w1, shared_weights, *, routed_weights=None):
        """Register a layer and precompile all intervals in server warmup."""
        key = _tensor_key(routed_w1)
        source_key = tuple(_tensor_key(t) for t in shared_weights)
        cached = self.bindings.get(key)
        if cached is not None and cached[0] == source_key:
            if routed_weights is not None:
                self._prewarm(routed_w1, routed_weights)
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Register every layer's shared weights in eager warmup before capture")
        raw = unpack_atom_shared_weights(
            shared_weights, self.operator.hidden, self.operator.inter, self.operator.device)
        native = self.operator.prepare_native_shared_weights(raw)
        if not self.configured:
            self.operator.configure_shared_expert(
                compute_type="a8w8", fuse_dispatch=True, weights=raw, native_weights=native)
            self.configured = True
        # Retain originals as well: pointer reuse must not alias another layer.
        self.bindings[key] = (source_key, raw, native, routed_w1, tuple(shared_weights))
        if routed_weights is not None:
            self._prewarm(routed_w1, routed_weights)

    def _prewarm(self, routed_w1, routed_weights):
        if len(routed_weights) != 4 or _tensor_key(routed_weights[0]) != _tensor_key(routed_w1):
            raise ValueError("Prewarm routed weights must belong to the registered layer")
        self.operator.prewarm_inference(routed_weights)

    @contextmanager
    def use(self, routed_w1, token_counts):
        """Scope the owned shared contribution to one opaque MoE invocation."""
        if not self.runs(token_counts):
            raise ValueError("This EP step must use the existing small-token S1F path")
        key = _tensor_key(routed_w1)
        if key not in self.bindings:
            raise RuntimeError("Shared weights were not registered for this routed layer")
        if self.active is not None:
            raise RuntimeError("A shared MegaMoE instance cannot execute overlapping MoE invocations")
        counts = tuple(token_counts)
        configuration = ExecutionConfiguration.for_execution(
            self.operator.tokens, self.operator.hidden, max(counts))
        self.active = key
        self.active_counts = counts
        self.active_configuration = configuration
        try:
            yield
        finally:
            self.active = None
            self.active_counts = None
            self.active_configuration = None

    def stage_inputs(self, x, weights, ids):
        """Map routed ids into private shared slots and preserve all -1 sentinels."""
        n, k = x.shape[0], self.operator.route_k
        if n > self.operator.tokens or tuple(x.shape) != (n, self.operator.hidden):
            raise ValueError("Inference input exceeds the fixed shared arena capacity")
        if tuple(ids.shape) != (n, k) or tuple(weights.shape) != (n, k):
            raise ValueError("Inference routed metadata has the wrong shape")
        if any(t.device != self.operator.device for t in (x, ids, weights)):
            raise ValueError("Inference inputs must be on the shared pipeline device")
        if (x.dtype != torch.bfloat16 or ids.dtype != torch.int32 or weights.dtype != torch.float32
                or not all(t.is_contiguous() for t in (x, ids, weights))):
            raise ValueError("Inference inputs must be contiguous BF16/Int32/FP32 tensors")
        if self.active_counts is not None and self.active_counts[self.geometry.rank] != n:
            raise ValueError("Input width differs from the EP group's host execution width")
        # The graph's prefix is completely overwritten. Unused capacity is
        # never read by quant, route, shared GEMM, scatter or final combine.
        _run_compiled(self._staging,
            ptr_arg(x, fx.BFloat16), ptr_arg(weights, fx.Float32), ptr_arg(ids, fx.Int32),
            ptr_arg(self.x, fx.BFloat16), ptr_arg(self.weights, fx.Float32), ptr_arg(self.ids, fx.Int32),
            n, current_stream_arg())

    def forward(self, x, weights, ids, *, w1, w2, w1_scale, w2_scale):
        # The ATOM caller already orders routed and shared inputs. Keep every
        # stage on that queue, matching S1F's graph/eager stream ownership.
        return self._forward(x, weights, ids, w1=w1, w2=w2,
                             w1_scale=w1_scale, w2_scale=w2_scale)

    def _forward(self, x, weights, ids, *, w1, w2, w1_scale, w2_scale):
        if self.active != _tensor_key(w1):
            raise RuntimeError("Integrated shared execution was scoped to a different layer")
        _, raw, native, *_ = self.bindings[self.active]
        self.operator._shared_weights = raw
        self.operator._shared_native_weights = native
        # Quant reads the caller's contiguous BF16 input directly.
        # The same stream orders metadata publication and every consumer.
        # Fixed-capacity routed buffers and all -1 sentinels are retained.
        self.stage_inputs(x, weights, ids)
        n = x.shape[0]
        output = self.operator.forward(
            x, self.weights[:n], self.ids[:n],
            w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale,
            token_counts=self.active_counts, configuration=self.active_configuration)
        return output
