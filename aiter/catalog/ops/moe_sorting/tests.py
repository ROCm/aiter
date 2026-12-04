# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Operation tests for ``aiter.fused_moe.moe_sorting``."""

from __future__ import annotations

import unittest
from dataclasses import dataclass, fields
from typing import Literal

import torch

from aiter.catalog.ops.moe_sorting.api import (
    MoeSorting_Input,
    MoeSorting_Output,
    moe_sorting_op,
)
from aiter.catalog.registry import KernelEntry, OperationEntry
from aiter.catalog.testing import standard_tests as st
from aiter.catalog.testing.signatures import VerifyOutputs
from aiter.catalog.testing.tensors import equal
from aiter.moev2.execute.metadata import AsmMoeMode

Routing = Literal["random", "skewed", "one_expert_set", "mixed", "all_empty"]


@dataclass(frozen=True)
class MoeSorting_Case:
    tokens: int
    experts: int
    topk: int
    block_size: int = 32
    model_dim: int = 4096
    routing: Routing = "random"
    expert_mask: bool = False
    # Rows of topk_ids past this many are padding the sort must ignore.
    local_tokens: int | None = None
    dispatch_policy: int = 0
    local_ids: bool = False
    accumulate: bool = True
    flat: AsmMoeMode = AsmMoeMode.SORTED
    output_aux: bool | str = False
    output: bool = False
    unordered: bool = False

    def __str__(self) -> str:
        parts = [f"M{self.tokens}-E{self.experts}-k{self.topk}-bs{self.block_size}"]
        for f in fields(self)[4:]:
            value = getattr(self, f.name)
            if value != f.default:
                parts.append(f"{f.name}={value}")
        return "-".join(parts)

    def make_input(self, *, seed: int, device: str) -> MoeSorting_Input:
        g = torch.Generator(device=device).manual_seed(seed)
        M, E, topk = self.tokens, self.experts, self.topk
        scores = torch.rand(M, E, generator=g, device=device)
        if self.routing == "skewed":
            scores[:, :8] += 2.0
        elif self.routing == "one_expert_set":
            scores[:] = torch.rand(1, E, generator=g, device=device)
        topk_ids = scores.topk(topk, dim=1).indices.to(torch.int32)
        topk_weights = torch.rand(M, topk, generator=g, device=device)
        if self.routing in ("mixed", "all_empty"):
            dropped = torch.ones_like(topk_ids, dtype=torch.bool)
            if self.routing == "mixed":
                dropped = torch.arange(M * topk, device=device).view(M, topk) % 2 == 1
            topk_ids.masked_fill_(dropped, -1)
            topk_weights.masked_fill_(dropped, 0.0)

        expert_mask = None
        if self.expert_mask:
            expert_mask = torch.randint(
                0, 2, (E,), generator=g, dtype=torch.int32, device=device
            )
        num_local_tokens = None
        if self.local_tokens is not None:
            # Other seeds sort fewer rows, so a graph captured on seed 0 and
            # replayed on another sees a different device-side count.
            n = self.local_tokens if seed == 0 else max(1, self.local_tokens // 2)
            num_local_tokens = torch.tensor([n], dtype=torch.int32, device=device)
        output = None
        if self.output:
            output = torch.full((M, self.model_dim), 7.0, device=device).bfloat16()

        return MoeSorting_Input(
            topk_ids,
            topk_weights,
            E,
            self.model_dim,
            torch.bfloat16,
            self.block_size,
            expert_mask,
            num_local_tokens,
            self.dispatch_policy,
            self.local_ids,
            self.accumulate,
            self.flat,
            self.output_aux,
            output,
            self.unordered,
        )


C = MoeSorting_Case
cases = (
    C(1, 32, 5),
    C(7, 256, 8),
    C(31, 40, 6),
    C(64, 385, 7),
    C(512, 256, 8),
    C(4096, 385, 7, model_dim=1024),
    C(16384, 256, 6, model_dim=1024),
    C(128, 256, 8, block_size=16),
    C(100, 256, 8, block_size=64),
    C(100, 256, 8, block_size=128),
    C(64, 256, 8, expert_mask=True),
    C(2048, 385, 7, expert_mask=True, model_dim=1024),
    # Dropped routes (id -1), on the one-shot and multi-phase paths.
    C(8, 256, 6, routing="mixed"),
    C(8, 256, 6, routing="mixed", expert_mask=True),
    C(2048, 256, 6, routing="mixed"),
    C(2048, 256, 6, routing="all_empty"),
    C(16384, 256, 6, routing="mixed", model_dim=1024),
    C(2048, 256, 6, routing="mixed", expert_mask=True, local_tokens=1024),
    C(128, 256, 8, local_tokens=100),
    C(1024, 385, 7, local_tokens=1000, expert_mask=True, model_dim=1024),
    C(64, 256, 8, accumulate=False),
    C(64, 256, 8, accumulate=False, expert_mask=True),
    C(64, 256, 8, output=True),
    C(8, 256, 8, dispatch_policy=1),
    C(1024, 256, 8, dispatch_policy=2, model_dim=1024),
    C(3, 6, 3, block_size=8, model_dim=16, local_ids=True, expert_mask=True),
    C(8, 256, 8, local_ids=True),
    C(1, 385, 7, local_ids=True),
    C(7, 32, 5, output_aux="opus"),
    C(8, 256, 8, block_size=64, output_aux="opus"),
    C(1, 385, 7, block_size=128, output_aux="opus"),
    # Few routes per expert at block_size 16: the auxiliary sort leaves OPUS.
    C(4, 256, 8, block_size=16, model_dim=7168, output_aux="opus"),
    C(64, 256, 8, model_dim=7168, output_aux=True),
    C(32, 896, 16, block_size=16, model_dim=3584, output_aux=True, local_tokens=29),
    C(32, 896, 16, block_size=16, model_dim=3584, output_aux=True, routing="mixed"),
    C(48, 128, 4, accumulate=False, unordered=True),
    C(300, 128, 3, block_size=16, accumulate=False, unordered=True),
    C(512, 128, 8, block_size=64, accumulate=False, unordered=True, routing="skewed"),
    C(64, 128, 1, accumulate=False, unordered=True, routing="one_expert_set"),
    C(64, 128, 8, flat=AsmMoeMode.NO_SORT),
)


def compare_outputs(
    case: MoeSorting_Case,
    op_input: MoeSorting_Input,
    actual: MoeSorting_Output,
    expected: MoeSorting_Output,
) -> None:
    assert len(actual) == len(expected), f"{len(actual)} outputs, not {len(expected)}"
    if case.flat.requires_host_sort:
        ids, _, eids, _, moe_buf = actual[:5]
        ref_ids, _, ref_eids, _, ref_buf = expected[:5]
        # The auxiliary sort sizes its outputs for the experts that can be active.
        if case.output_aux:
            assert ids.numel() == eids.numel() * case.block_size
        else:
            assert ids.shape == ref_ids.shape and eids.shape == ref_eids.shape, (
                f"capacity {tuple(ids.shape)}, {tuple(eids.shape)}, not "
                f"{tuple(ref_ids.shape)}, {tuple(ref_eids.shape)}"
            )
        assert moe_buf.shape == ref_buf.shape and moe_buf.dtype == ref_buf.dtype
    assert torch.equal(
        actual[3], expected[3]
    ), f"num_valid_ids {actual[3].tolist()}, expected {expected[3].tolist()}"

    canonical = moe_sorting_op.canonical_outputs
    got, want = canonical(op_input, actual), canonical(op_input, expected)
    wrong = [name for name in want if not equal(got[name], want[name])]
    assert not wrong, f"{', '.join(wrong)} differ from the reference"


def _no_output(case: MoeSorting_Case) -> None:
    if case.output:
        raise unittest.SkipTest("moe_buf is the caller's output")


def leaves_inputs_unchanged(
    kernel: KernelEntry, instance, case, op_input, verify_outputs: VerifyOutputs
) -> None:
    _no_output(case)
    st.leaves_inputs_unchanged(kernel, instance, case, op_input, verify_outputs)


def does_not_alias_inputs(
    kernel: KernelEntry, instance, case, op_input, verify_outputs: VerifyOutputs
) -> None:
    _no_output(case)
    st.does_not_alias_inputs(kernel, instance, case, op_input, verify_outputs)


def op_graph_capture(
    op: OperationEntry, case, op_input, verify_outputs: VerifyOutputs
) -> None:
    if not case.flat.requires_host_sort:
        raise unittest.SkipTest("without a host sort the outputs are the inputs")
    st.op_graph_capture(op, case, op_input, verify_outputs)


moe_sorting_tests = moe_sorting_op.operation_tests(
    cases=cases,
    compare_outputs=compare_outputs,
    kernel_tests=[
        st.matches_reference,
        leaves_inputs_unchanged,
        does_not_alias_inputs,
        st.is_deterministic,
        st.graph_capture,
        st.on_side_stream,
    ],
    op_tests=[
        st.op_matches_reference,
        op_graph_capture,
    ],
)
