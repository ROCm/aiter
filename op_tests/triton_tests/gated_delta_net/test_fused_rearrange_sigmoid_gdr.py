# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aiter.ops.triton.gated_delta_net import fused_rearrange_sigmoid_gated_delta_rule
from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
    _defer_spec_state_config,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch

cuda_ok = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA/HIP device required"
)


def _requires_defer_spec_state_table():
    # The deferred mode runs only on an arch with its launch table; elsewhere
    # the wrapper raises.
    if _defer_spec_state_config() is None:
        pytest.skip(f"no defer_spec_state launch table for {get_arch()}")


def _softplus(x: torch.Tensor, beta: float, threshold: float) -> torch.Tensor:
    return torch.where(
        beta * x <= threshold,
        (1.0 / beta) * torch.log1p(torch.exp(beta * x)),
        x,
    )


def ref_fused_rearrange_sigmoid_gdr(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    qkv: torch.Tensor,
    key_dim: int,
    value_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    beta: float,
    threshold: float,
    scale: float,
    initial_state: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Float reference for decode path (B=1, one sequence), including GQA (HV >= H).

    For KDA, pass ``a`` as [T, HV, K] and ``dt_bias`` as [HV, K].
    """
    T = qkv.shape[0]
    H = key_dim // head_k_dim
    HV = value_dim // head_v_dim
    K = head_k_dim
    V = head_v_dim
    if HV % H != 0:
        raise ValueError(f"reference expects HV divisible by H, got H={H}, HV={HV}")
    group = HV // H
    B = 1
    o = torch.empty(B, T, HV, V, dtype=torch.float32, device=qkv.device)
    h_state = torch.zeros(HV, V, K, dtype=torch.float32, device=qkv.device)
    if initial_state is not None:
        h_state = initial_state[0].to(torch.float32).clone()

    for t in range(T):
        row = qkv[t]
        for hv in range(HV):
            i_h = hv // group
            q_vec = row[i_h * K : (i_h + 1) * K].float()
            k_vec = row[H * K + i_h * K : H * K + (i_h + 1) * K].float()
            v_vec = row[2 * H * K + hv * V : 2 * H * K + (hv + 1) * V].float()
            b_gate = b[t, hv].float()
            x = a[t, hv].float() + dt_bias[hv].float()
            sp = _softplus(x, beta, threshold)
            g = -torch.exp(A_log[hv].float()) * sp
            beta_out = torch.sigmoid(b_gate)
            if use_qk_l2norm_in_kernel:
                q_vec = q_vec * torch.rsqrt((q_vec * q_vec).sum() + 1e-6)
                k_vec = k_vec * torch.rsqrt((k_vec * k_vec).sum() + 1e-6)
            q_vec = q_vec * scale
            h_sub = h_state[hv]
            h_sub = h_sub * torch.exp(g)
            v_adj = v_vec - (h_sub * k_vec.unsqueeze(0)).sum(dim=-1)
            v_adj = v_adj * beta_out
            h_sub = h_sub + v_adj.unsqueeze(-1) * k_vec.unsqueeze(0)
            out_vec = (h_sub * q_vec.unsqueeze(0)).sum(dim=-1)
            o[0, t, hv] = out_vec
            h_state[hv] = h_sub
    return o, h_state.unsqueeze(0)


# Shapes aligned with ``test_gated_delta_rule.test_fused_recurrent``; dtypes are
# half-precision only — long packed ``T`` with float32 activations tends to blow
# up the recurrent reference / kernel without tighter dynamic-range clamps.
# Each row ends with ``use_qk_l2norm_in_kernel`` (True for stable long-T sweep).
# One small bf16 row uses False to cover the no–L2-norm path (replaces former ``basic``).
_FUSED_GDR_SWEEP = [
    (63, 1, 1, 64, 1, 1, torch.float16, True),
    (500, 4, 4, 60, 1, 1, torch.float16, True),
    (1000, 2, 8, 128, 1, 0.1, torch.float16, True),
    (1024, 2, 2, 128, 0.1, 1, torch.float16, True),
    (1024, 3, 3, 128, 1, 10, torch.float16, True),
    (2048, 4, 4, 64, 0.1, 1, torch.float16, True),
    (1024, 4, 4, 128, 1, 0.1, torch.float16, True),
    (1024, 4, 8, 128, 1, 10, torch.float16, True),
    (1024, 4, 4, 128, 1, 0.1, torch.bfloat16, True),
    (1024, 4, 8, 128, 1, 1, torch.bfloat16, True),
    (2048, 4, 8, 64, 0.1, 1, torch.bfloat16, True),
    (8, 4, 4, 16, 16**-0.5, 1, torch.bfloat16, False),
]


@cuda_ok
@pytest.mark.parametrize(
    (
        "T",
        "H",
        "HV",
        "D",
        "scale",
        "gate_logit_normalizer",
        "dtype",
        "use_qk_l2norm_in_kernel",
    ),
    [
        pytest.param(
            *row,
            id="T{}-H{}-HV{}-D{}-scale{}-gate_logit_normalizer{}-{}-l2{}".format(*row),
        )
        for row in _FUSED_GDR_SWEEP
    ],
)
def test_fused_rearrange_sigmoid_gdr_sweep(
    T: int,
    H: int,
    HV: int,
    D: int,
    scale: float,
    gate_logit_normalizer: float,
    dtype: torch.dtype,
    use_qk_l2norm_in_kernel: bool,
):
    """Shape/dtype sweep aligned with ``test_gated_delta_rule.test_fused_recurrent``."""
    if HV % H != 0:
        pytest.skip("reference/kernel GQA mapping needs HV divisible by H")
    device = "cuda"
    K = V = D
    key_dim = H * K
    value_dim = HV * V

    if use_qk_l2norm_in_kernel:
        torch.manual_seed(42)
        qkv = torch.randn(T, key_dim * 2 + value_dim, device=device, dtype=dtype) * 0.05
        A_log = (
            torch.randn(HV, device=device, dtype=torch.float32).clamp(-2.0, 0.5) * 0.02
        )
        a = (torch.randn(T, HV, device=device, dtype=dtype) * 0.05).clamp(-1.0, 1.0)
        a = a / gate_logit_normalizer
        b_gate = (torch.randn(T, HV, device=device, dtype=dtype) * 0.05).clamp(
            -1.0, 1.0
        )
        dt_bias = (torch.randn(HV, device=device, dtype=dtype) * 0.005).clamp(-0.5, 0.5)
        initial = torch.randn(1, HV, V, K, device=device, dtype=dtype) * 0.05
    else:
        torch.manual_seed(0)
        qkv = torch.randn(T, key_dim * 2 + value_dim, device=device, dtype=dtype)
        A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.02
        a = torch.randn(T, HV, device=device, dtype=dtype) * 0.1
        a = a / gate_logit_normalizer
        b_gate = torch.randn(T, HV, device=device, dtype=dtype) * 0.1
        dt_bias = torch.randn(HV, device=device, dtype=dtype) * 0.01
        initial = torch.randn(1, HV, V, K, device=device, dtype=dtype)

    o_ref, h_ref = ref_fused_rearrange_sigmoid_gdr(
        A_log,
        a,
        b_gate,
        dt_bias,
        qkv,
        key_dim,
        value_dim,
        K,
        V,
        1.0,
        20.0,
        scale,
        initial,
        use_qk_l2norm_in_kernel,
    )

    core = torch.empty(T, HV, V, device=device, dtype=dtype)
    o_tr, h_tr = fused_rearrange_sigmoid_gated_delta_rule(
        A_log,
        a,
        b_gate,
        dt_bias,
        qkv,
        key_dim,
        value_dim,
        K,
        V,
        beta=1.0,
        threshold=20.0,
        scale=scale,
        initial_state=initial,
        inplace_final_state=False,
        cu_seqlens=None,
        ssm_state_indices=None,
        num_accepted_tokens=None,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        is_kda=False,
        core_attn_out=core,
    )

    if dtype == torch.bfloat16:
        rtol, atol = 0.05, 0.1
    elif dtype == torch.float16:
        rtol, atol = 0.03, 0.08
    else:
        rtol, atol = 0.02, 0.05

    if use_qk_l2norm_in_kernel:
        assert torch.isfinite(o_tr.float()).all(), "non-finite Triton output"
        assert torch.isfinite(h_tr.float()).all(), "non-finite Triton final_state"
    torch.testing.assert_close(o_tr.float(), o_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(h_tr[-1].float(), h_ref[0], rtol=rtol, atol=atol)


@cuda_ok
def test_fused_rearrange_sigmoid_gdr_kda():
    # KDA has one gate logit per (token, value head, key channel). T >= 2 so the
    # tokens after the first read their own gate row.
    T, H, HV, D, dtype = 4, 2, 4, 64, torch.bfloat16
    device = "cuda"
    K = V = D
    scale = K**-0.5
    torch.manual_seed(0)
    qkv = torch.randn(T, 2 * H * K + HV * V, device=device, dtype=dtype)
    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.5
    a = torch.randn(T, HV, K, device=device, dtype=dtype)
    b_gate = torch.randn(T, HV, device=device, dtype=dtype)
    dt_bias = torch.randn(HV, K, device=device, dtype=dtype) * 0.5
    initial = torch.randn(1, HV, V, K, device=device, dtype=dtype)

    o_ref, h_ref = ref_fused_rearrange_sigmoid_gdr(
        A_log,
        a,
        b_gate,
        dt_bias,
        qkv,
        H * K,
        HV * V,
        K,
        V,
        1.0,
        20.0,
        scale,
        initial,
        True,
    )
    o_tr, h_tr = fused_rearrange_sigmoid_gated_delta_rule(
        A_log,
        a.view(T, HV * K),
        b_gate,
        dt_bias,
        qkv,
        H * K,
        HV * V,
        K,
        V,
        scale=scale,
        initial_state=initial,
        inplace_final_state=False,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
    )

    torch.testing.assert_close(o_tr.float(), o_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(h_tr[-1].float(), h_ref[0], rtol=1e-2, atol=1e-2)


def _replay_schedule(n_seq: int, max_t: int) -> list[tuple[list[int], list[int]]]:
    """Per-step ``(tokens per sequence, num_accepted_tokens)`` lists.

    Each step's accepted counts refer to the previous step's tokens. Over the
    steps, every sequence slot replays every case ``(T, accepted)`` with
    ``1 <= accepted <= T <= max_t``: no replay (``accepted == 1``), every
    partial replay, and the full accept (``accepted == T``). A batch gets
    different cases per sequence, so accept counts are mixed within a step.
    """
    cases = [(t, acc) for t in range(1, max_t + 1) for acc in range(1, t + 1)]
    steps, acc = [], [1] * n_seq
    for step in range(len(cases) + 1):
        cur = [cases[(step + i) % len(cases)] for i in range(n_seq)]
        steps.append(([t for t, _ in cur], acc))
        acc = [a for _, a in cur]
    return steps


def _ref_token_states(
    inputs: dict, start: int, num_tokens: int, state: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """PyTorch reference of one sequence: outputs [T, HV, V] and the state
    [HV, V, K] after each of its tokens, from ``state``."""
    K, V = inputs["head_k_dim"], inputs["head_v_dim"]
    outs, states = [], []
    for t in range(start, start + num_tokens):
        o, state = ref_fused_rearrange_sigmoid_gdr(
            inputs["A_log"],
            inputs["a"][t : t + 1],
            inputs["b"][t : t + 1],
            inputs["dt_bias"],
            inputs["qkv"][t : t + 1],
            inputs["key_dim"],
            inputs["value_dim"],
            K,
            V,
            1.0,
            20.0,
            K**-0.5,
            state,
            inputs["use_qk_l2norm_in_kernel"],
        )
        outs.append(o[0, 0])
        states.append(state[0])
    return torch.stack(outs), states


@cuda_ok
# N == 1 and N > 1 can launch with different num_warps; with max_t = 8 both
# replay every count from 0 to 7 records.
@pytest.mark.parametrize("N, max_t", [(1, 8), (3, 8)])
def test_fused_rearrange_sigmoid_gdr_defer_spec_state(N: int, max_t: int):
    # Every sequence replays every (T, accepted) case of _replay_schedule. The
    # outputs of each step match the reference only if the replay gives the
    # state after the accepted tokens of the previous step.
    _requires_defer_spec_state_table()
    device = "cuda"
    H, HV, K, V, dtype = 2, 6, 128, 128, torch.bfloat16
    key_dim, value_dim = H * K, HV * V
    schedule = _replay_schedule(N, max_t)
    all_cases = {(t, acc) for t in range(1, max_t + 1) for acc in range(1, t + 1)}
    for i in range(N):
        replayed = {
            (schedule[s][0][i], schedule[s + 1][1][i]) for s in range(len(schedule) - 1)
        }
        assert replayed == all_cases
    torch.manual_seed(0)
    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32)
    state = 0.1 * torch.randn(
        1 + N * max_t, HV, V, K, device=device, dtype=torch.float32
    )
    idx = 1 + torch.randperm(N * max_t, device=device).view(N, max_t).int()
    # Reference state of each sequence after its accepted tokens, and the
    # reference states after each token of the previous step.
    ref_state = [state[idx[i, 0]].clone().unsqueeze(0) for i in range(N)]
    prev_states = [None] * N
    for t_list, acc in schedule:
        num_tokens = sum(t_list)
        cu = torch.tensor([0] + t_list, device=device).cumsum(0).int()
        # A slice of a wider buffer, as the spec rows of a packed projection.
        qkv = torch.randn(
            num_tokens, 2 * key_dim + value_dim + 64, device=device, dtype=dtype
        )[:, : 2 * key_dim + value_dim]
        inputs = {
            "A_log": A_log,
            "a": torch.randn(num_tokens, HV, device=device, dtype=dtype),
            "b": torch.randn(num_tokens, HV, device=device, dtype=dtype),
            "dt_bias": dt_bias,
            "qkv": qkv,
            "key_dim": key_dim,
            "value_dim": value_dim,
            "head_k_dim": K,
            "head_v_dim": V,
            "cu_seqlens": cu,
            "ssm_state_indices": idx,
            "num_accepted_tokens": torch.tensor(acc, device=device, dtype=torch.int32),
            "use_qk_l2norm_in_kernel": True,
        }
        o_defer, _ = fused_rearrange_sigmoid_gated_delta_rule(
            initial_state=state, defer_spec_state=True, **inputs
        )
        o_ref = torch.empty(num_tokens, HV, V, device=device, dtype=torch.float32)
        for i in range(N):
            if prev_states[i] is not None:
                ref_state[i] = prev_states[i][acc[i] - 1].unsqueeze(0)
            start = int(cu[i])
            o_ref[start : start + t_list[i]], prev_states[i] = _ref_token_states(
                inputs, start, t_list[i], ref_state[i]
            )
            # Slot 0 holds the state after the sequence's first token.
            torch.testing.assert_close(
                state[idx[i, 0]], prev_states[i][0], rtol=1e-3, atol=1e-4
            )
        torch.testing.assert_close(
            o_defer.float().view(num_tokens, HV, V), o_ref, rtol=1e-2, atol=1e-3
        )


def _defer_inputs(
    num_tokens: int, idx: torch.Tensor, acc: list[int], H: int = 2, HV: int = 6
) -> dict:
    device = "cuda"
    K, V, dtype = 128, 128, torch.bfloat16
    key_dim, value_dim = H * K, HV * V
    return {
        "A_log": torch.randn(HV, device=device, dtype=torch.float32) * 0.5,
        "a": torch.randn(num_tokens, HV, device=device, dtype=dtype),
        "b": torch.randn(num_tokens, HV, device=device, dtype=dtype),
        "dt_bias": torch.randn(HV, device=device, dtype=torch.float32),
        "qkv": torch.randn(
            num_tokens, 2 * key_dim + value_dim, device=device, dtype=dtype
        ),
        "key_dim": key_dim,
        "value_dim": value_dim,
        "head_k_dim": K,
        "head_v_dim": V,
        "cu_seqlens": torch.tensor([0, num_tokens], device=device, dtype=torch.int32),
        "ssm_state_indices": idx,
        "num_accepted_tokens": torch.tensor(acc, device=device, dtype=torch.int32),
        "use_qk_l2norm_in_kernel": True,
    }


@cuda_ok
def test_fused_rearrange_sigmoid_gdr_defer_spec_state_record_slot():
    # A row whose record slot is -1 keeps no records; nothing outside the
    # state pool (here the slot just before it) is written.
    _requires_defer_spec_state_table()
    torch.manual_seed(0)
    HV, V = 6, 128
    pool = 0.1 * torch.randn(4, HV, V, 128, device="cuda", dtype=torch.float32)
    canary = pool[0].clone()
    state = pool[1:]
    idx = torch.tensor([[1, -1]], device="cuda", dtype=torch.int32)
    ref_state = state[1].clone().unsqueeze(0)
    for _ in range(2):
        inputs = _defer_inputs(2, idx, [1])
        o_defer, _ = fused_rearrange_sigmoid_gated_delta_rule(
            initial_state=state, defer_spec_state=True, **inputs
        )
        o_ref, ref_states = _ref_token_states(inputs, 0, 2, ref_state)
        torch.testing.assert_close(
            o_defer.float().view(2, HV, V), o_ref, rtol=1e-2, atol=1e-3
        )
        torch.testing.assert_close(state[1], ref_states[0], rtol=1e-3, atol=1e-4)
        # One accepted token: the next step starts from the first token's state.
        ref_state = ref_states[0].unsqueeze(0)
    torch.testing.assert_close(pool[0], canary, rtol=0, atol=0)


@cuda_ok
def test_fused_rearrange_sigmoid_gdr_defer_spec_state_record_capacity():
    # 16 tokens of one sequence with a 2-column index row: the record slot holds
    # one record (1,168 floats per head), but 15 records need 17,520 floats.
    # The kernel drops the records past the slot, so the slot after the record
    # slot is not written.
    _requires_defer_spec_state_table()
    torch.manual_seed(0)
    pool = 0.1 * torch.randn(4, 1, 128, 128, device="cuda", dtype=torch.float32)
    canary = pool[3].clone()
    idx = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    inputs = _defer_inputs(16, idx, [1], H=1, HV=1)
    for acc in ([1], [16]):
        inputs["num_accepted_tokens"] = torch.tensor(acc, device="cuda").int()
        fused_rearrange_sigmoid_gated_delta_rule(
            initial_state=pool, defer_spec_state=True, **inputs
        )
    torch.testing.assert_close(pool[3], canary, rtol=0, atol=0)
