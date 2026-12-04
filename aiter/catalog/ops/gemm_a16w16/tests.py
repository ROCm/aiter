# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Operation tests for ``aiter.tuned_gemm.gemm_a16w16``."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from aiter import dtypes
from aiter.catalog.ops.gemm_a16w16.api import GemmA16W16_Input, gemm_a16w16_op
from aiter.catalog.ops.gemm_a16w16.kernels import FlyDslHgemmConfig
from aiter.catalog.registry import KernelEntry, OperationEntry, Unsupported
from aiter.catalog.testing import standard_tests as st
from aiter.catalog.testing.signatures import KernelTest, VerifyOutputs
from aiter.catalog.testing.tensors import clone
from aiter.ops.shuffle import shuffle_weight


@dataclass(frozen=True)
class GemmA16W16_Case:
    # The leading dimensions of A, whose product is M.
    m: tuple[int, ...]
    n: int
    k: int
    dtype: str = "bfloat16"
    otype: str | None = None
    bias: bool = False
    preshuffled_b: bool = False
    scaled: bool = False

    def make_input(self, *, seed: int, device: str) -> GemmA16W16_Input:
        dtype = dtypes.fp8 if self.dtype == "fp8" else getattr(torch, self.dtype)
        otype = getattr(torch, self.otype) if self.otype else None
        g = torch.Generator(device=device).manual_seed(seed)
        A = torch.randn((*self.m, self.k), generator=g, device=device).to(dtype)
        # Scaled so every output element is about unit size whatever K is,
        # which lets one absolute tolerance serve every case.
        B = torch.randn((self.n, self.k), generator=g, device=device)
        B = (B / self.k**0.5).to(dtype)
        if self.preshuffled_b:
            B = shuffle_weight(B, layout=(16, 16))
        bias = None
        if self.bias:
            bias_dtype = otype if self.dtype == "fp8" else dtype
            bias = torch.randn(self.n, generator=g, device=device).to(bias_dtype)
        scale_a = scale_b = None
        if self.scaled:
            scale_a, scale_b = 0.5 + torch.rand(2, 1, generator=g, device=device)
        return GemmA16W16_Input(A, B, bias, otype, scale_a, scale_b)


C = GemmA16W16_Case
cases = (
    C((1,), 4096, 4096),
    C((7,), 4096, 4096, bias=True),
    C((37,), 2560, 4096),
    C((128,), 1280, 8192, dtype="float16"),
    C((256,), 4096, 4096, bias=True),
    C((64,), 2048, 4096, otype="float32"),
    C((2, 16), 2048, 4096),
    C((7,), 4096, 4096, preshuffled_b=True),
    C((300,), 3072, 4096, preshuffled_b=True),
    # The band-stream policy serves only these N and K, on 256 CUs.
    C((64,), 18432, 1536),
    C((4096,), 4096, 4096),
    # A K that is no multiple of the kernels' K tiles.
    C((16,), 1024, 1000),
    C((32,), 4096, 4096, scaled=True),
    C((32,), 4096, 4096, dtype="fp8", otype="bfloat16", scaled=True),
)


# By output dtype: the absolute and relative tolerance of every element, and of
# the error's root mean square relative to the reference's. Kernel and
# reference both accumulate in fp32, so a 16-bit output differs from the
# rounded reference by about two of its ulps, 2**-7 relative for bf16 and
# 2**-10 for fp16. Split-K adds up to nine partial sums into a 16-bit output
# with atomics, each add rounding at the magnitude of the partial sums, a few
# units here by construction, so an output near zero can be off by several
# ulps of those; the absolute term allows that, and the RMS bound, a few times
# what split-K reaches, still catches a lost or doubled K partition.
_TOLERANCES = {
    torch.bfloat16: (0.1, 1.6e-2, 1e-2),
    torch.float16: (1.25e-2, 2e-3, 1.25e-3),
    torch.float32: (1e-4, 1e-4, 1e-5),
}


def compare_outputs(
    case: GemmA16W16_Case,
    op_input: GemmA16W16_Input,
    actual: torch.Tensor,
    expected: torch.Tensor,
) -> None:
    atol, rtol, rms = _TOLERANCES[expected.dtype]
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    error = (actual.float() - expected.float()).pow(2).mean().sqrt()
    relative = (error / expected.float().pow(2).mean().sqrt()).item()
    assert relative <= rms, f"relative RMS error {relative:.3g} exceeds {rms:g}"


def _unsplit_k(test: KernelTest) -> KernelTest:
    """``test``, which compares launches bit for bit, on instances that do not split K.

    Split-K adds its partial sums with atomics in no fixed order, so two
    launches may round differently.
    """

    def unsplit_k(
        kernel: KernelEntry,
        instance: FlyDslHgemmConfig,
        case,
        op_input,
        verify_outputs: VerifyOutputs,
    ) -> None:
        if instance.split_k > 1:
            raise Unsupported("split-K sums with atomics, in no fixed order")
        test(kernel, instance, case, op_input, verify_outputs)

    unsplit_k.__name__ = test.__name__
    return unsplit_k


def compiles_without_graph_breaks(
    op: OperationEntry, case, op_input, verify_outputs: VerifyOutputs
) -> None:
    """``torch.compile(fullgraph=True)`` of the op gives a right result.

    Judged against the reference rather than bit for bit against eager:
    dispatch picks split-K kernels for some shapes.
    """
    torch._dynamo.reset()
    compiled = torch.compile(op.run, fullgraph=True)
    verify_outputs(op_input, compiled(clone(op_input)))


gemm_a16w16_tests = gemm_a16w16_op.operation_tests(
    cases=cases,
    compare_outputs=compare_outputs,
    kernel_tests=[
        st.matches_reference,
        st.leaves_inputs_unchanged,
        st.does_not_alias_inputs,
        _unsplit_k(st.is_deterministic),
        st.graph_capture,
        _unsplit_k(st.on_side_stream),
    ],
    op_tests=[
        st.op_matches_reference,
        st.op_graph_capture,
        st.fake_matches_real,
        compiles_without_graph_breaks,
    ],
    max_instances=3,
)
