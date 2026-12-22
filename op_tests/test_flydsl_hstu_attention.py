# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL HSTU forward and backward correctness and performance.

With no arguments, run both matrices. Use the backward subcommand for
backward-only CLI options. Existing flags select the forward matrix.
"""

import argparse
import csv
import itertools
import sys

import pandas as pd
import pytest
import torch
from flydsl.runtime.device import get_rocm_arch

import aiter
import aiter.ops.flydsl.hstu_attention as hstu_kernels
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.hstu_attention import (
    _validate_bwd_inputs,
    _validate_inputs,
    flydsl_hstu_attention,
    flydsl_hstu_attention_bwd,
    flydsl_hstu_attention_fwd,
)
from aiter.ops.flydsl.kernels.hstu.hstu_attention_bwd import validate_hstu_attention_bwd
from aiter.test_common import assertAllclose, benchmark, run_perftest

_DEFAULT_DEVICE = torch.device("cuda")


def _load_torch_hstu_reference():
    """Import the triton-side torch reference under either import root."""

    try:
        from triton_tests.utils.hstu_attention_ref import torch_hstu_attention
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if not (
            missing == "triton_tests"
            or missing.startswith(("triton_tests.", "op_tests."))
            or missing == "op_tests"
        ):
            raise

        import sys
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from op_tests.triton_tests.utils.hstu_attention_ref import torch_hstu_attention

    return torch_hstu_attention


def _generate_sparse_seq_len(
    size: int,
    max_seq_len: int,
    sparsity: float,
    device: torch.device,
) -> torch.Tensor:
    torch.manual_seed(1)

    if sparsity == 0.0:
        return torch.zeros(size=(size,), device=device, dtype=torch.int)
    elif sparsity == 1.0:
        return torch.ones(size=(size,), device=device, dtype=torch.int) * max_seq_len
    elif sparsity >= 0.5:
        min_seq_len = int((2 * sparsity - 1.0) * max_seq_len)
    else:
        min_seq_len = 0
        max_seq_len = int(2 * sparsity * max_seq_len)

    return torch.randint(
        low=min_seq_len,
        high=max_seq_len,
        size=(size,),
        device=device,
        dtype=torch.int,
    )


def _apply_sl(lengths: torch.Tensor, alpha: float, max_seq_len: int) -> torch.Tensor:
    threshold = int(max_seq_len ** (alpha / 2.0))
    no_sample_prob = (max_seq_len**alpha) / torch.pow(lengths, 2)
    users_to_sample = torch.logical_and(
        lengths > threshold,
        torch.rand_like(no_sample_prob) < 1 - no_sample_prob,
    )
    return torch.where(users_to_sample, threshold, lengths)


def generate_hstu_attn_inputs(
    batch_size: int,
    max_seq_len: int,
    sparsity: float,
    heads: int,
    attn_dim: int,
    hidden_dim: int,
    target_size: int,
    dtype: torch.dtype,
    device: torch.device = _DEFAULT_DEVICE,
    seed: int = 1001,
    sl_alpha: float = 2.0,
):
    torch.manual_seed(seed)

    lengths = _generate_sparse_seq_len(batch_size, max_seq_len, sparsity, device)
    if sl_alpha > 0:
        lengths = _apply_sl(lengths, sl_alpha, max_seq_len=max_seq_len)

    num_targets = None
    if target_size > 0:
        num_targets = torch.randint(
            1,
            target_size + 1,
            (batch_size,),
            device=lengths.device,
            dtype=lengths.dtype,
        )
        num_targets = torch.where(num_targets > lengths, lengths, num_targets)

    seq_offsets = torch.zeros((batch_size + 1,), dtype=torch.int64, device=device)
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)
    total_len = int(seq_offsets[-1].item())

    x = torch.empty(
        (total_len, heads, attn_dim * 2 + hidden_dim),
        dtype=dtype,
        device=device,
    ).uniform_(-0.01, 0.01)
    q, k, v = torch.split(x, [attn_dim, attn_dim, hidden_dim], dim=-1)

    return q.contiguous(), k.contiguous(), v.contiguous(), seq_offsets, num_targets


# Validated on gfx942 and gfx950
HSTU_SUPPORTED_GFX = ["gfx942", "gfx950"]


def _hstu_fwd_flops(
    seq_offsets: torch.Tensor, heads: int, attn_dim: int, hidden_dim: int
) -> float:
    """Lower-triangular mask: no x2 factor on matmul FLOPs."""
    total_flops = 0.0
    seq_num = seq_offsets.shape[0] - 1
    for i in range(seq_num):
        length = int(seq_offsets[i + 1].item() - seq_offsets[i].item())
        total_flops += length * length * (attn_dim + hidden_dim) * heads
    return total_flops


def _hstu_fwd_bytes(
    seq_offsets: torch.Tensor,
    heads: int,
    attn_dim: int,
    hidden_dim: int,
    elem_size: int,
) -> int:
    seq_num = seq_offsets.shape[0] - 1
    total_bytes = 0
    for i in range(seq_num):
        length = int(seq_offsets[i + 1].item() - seq_offsets[i].item())
        total_bytes += length * (attn_dim + length + hidden_dim) * heads * elem_size
    return total_bytes


# Padded torch ref builds [B, H, N, N]; skip it above this size in perf sweeps.
_REF_MAX_QK_BYTES = 8 * 1024**3


def _padded_qk_bytes(batch_size, max_seq_len, num_heads, elem_size) -> int:
    return batch_size * num_heads * max_seq_len * max_seq_len * elem_size


@pytest.mark.skip(
    reason="perf sweep: run via python op_tests/test_flydsl_hstu_attention.py"
)
@benchmark()
def test_flydsl_hstu_attention_perf(
    batch_size,
    max_seq_len,
    sparsity,
    num_heads,
    head_dim,
    hidden_dim,
    target_size,
    dtype,
    max_attn_len=0,
    contextual_seq_len=0,
    causal=True,
    seed=1001,
):
    torch_hstu_attention = _load_torch_hstu_reference()

    torch.cuda.empty_cache()
    device = torch.device("cuda")
    alpha = 1.0 / head_dim * 10000

    q, k, v, seq_offsets, num_targets = generate_hstu_attn_inputs(
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        sparsity=sparsity,
        heads=num_heads,
        attn_dim=head_dim,
        hidden_dim=hidden_dim,
        target_size=target_size,
        dtype=dtype,
        device=device,
        seed=seed,
    )

    def flydsl_attn():
        return flydsl_hstu_attention_fwd(
            max_seq_len,
            alpha,
            q,
            k,
            v,
            seq_offsets,
            causal,
            num_targets,
            max_attn_len,
            contextual_seq_len,
        )

    out, us = run_perftest(flydsl_attn)
    qk_bytes = _padded_qk_bytes(batch_size, max_seq_len, num_heads, q.element_size())
    if qk_bytes <= _REF_MAX_QK_BYTES:
        out_ref = (
            torch_hstu_attention(
                max_seq_len,
                alpha,
                q,
                k,
                v,
                seq_offsets,
                causal,
                dropout_pr=0.0,
                training=False,
                num_targets=num_targets,
                max_attn_len=max_attn_len,
                contextual_seq_len=contextual_seq_len,
                min_full_attn_seq_len=0,
            )
            * max_seq_len
        )
        err = assertAllclose(
            out_ref,
            out * max_seq_len,
            rtol=0,
            atol=1e-3,
            msg="flydsl_hstu_attention_fwd",
        )
    else:
        # Production shapes OOM the dense padded ref; correctness is covered by
        # the parametrized pytest cases at smaller max_seq_len.
        err = float("nan")

    flops = _hstu_fwd_flops(seq_offsets, num_heads, head_dim, hidden_dim)
    nbytes = _hstu_fwd_bytes(
        seq_offsets, num_heads, head_dim, hidden_dim, q.element_size()
    )
    return {
        "gfx": get_gfx_runtime(),
        "flydsl us": round(us, 3),
        "flydsl TFLOPS": round(flops / us / 1e6, 1),
        "flydsl TB/s": round(nbytes / us / 1e6, 3),
        "flydsl err": err,
    }


@pytest.mark.parametrize(
    "batch_size,max_seq_len,sparsity,"
    "max_attn_len,contextual_seq_len,target_size,"
    "attn_dim,hidden_dim,causal",
    [
        # Tiny smoke test
        (1, 64, 1.0, 0, 0, 0, 128, 128, True),
        # causal
        (4, 512, 0.5, 0, 0, 0, 128, 128, True),
        # target_size > 0
        (4, 512, 0.5, 0, 0, 20, 128, 128, True),
        # max_attn_len > 0
        (4, 512, 0.5, 64, 0, 0, 128, 128, True),
        # contextual_seq_len > 0 (causal only)
        (4, 512, 0.5, 0, 64, 0, 128, 128, True),
        # symmetric and dims %64 != 0
        (4, 512, 0.5, 0, 0, 0, 96, 96, True),
        # not symmetric
        (4, 512, 0.5, 0, 0, 0, 128, 64, True),
        # not symmetric and dims %64 != 0
        (4, 512, 0.5, 0, 0, 0, 96, 192, True),
        # batch*heads (3*4=12) not divisible by NUM_GRID_GROUPS
        (3, 512, 0.5, 0, 0, 0, 128, 128, True),
        # non-causal
        # full bidirectional attention
        (4, 512, 0.5, 0, 0, 0, 128, 128, False),
        # non-causal + targets (abs(dist) over target-clamped ids — interaction untested elsewhere)
        (4, 512, 0.5, 0, 0, 20, 128, 128, False),
        # non-causal symmetric window (|q - col| <= max_attn_len)
        (4, 512, 0.5, 64, 0, 0, 128, 128, False),
        # non-causal + contextual + symmetric window (contextual OR reopens row 0 to prefix)
        (4, 512, 0.5, 64, 64, 0, 128, 128, False),
    ],
)
def test_flydsl_hstu_attention(
    batch_size: int,
    max_seq_len: int,
    sparsity: float,
    max_attn_len: int,
    contextual_seq_len: int,
    target_size: int,
    attn_dim: int,
    hidden_dim: int,
    causal: bool,
    heads: int = 4,
    dtype=torch.bfloat16,
):
    # The torch reference lives on the triton side; import it lazily so that
    # merely importing this module stays triton-free for pytest collection.
    torch_hstu_attention = _load_torch_hstu_reference()

    torch.cuda.empty_cache()

    alpha = 1.0 / attn_dim * 10000

    q, k, v, seq_offsets, num_targets = generate_hstu_attn_inputs(
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        sparsity=sparsity,
        heads=heads,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        target_size=target_size,
        dtype=dtype,
        device=torch.device("cuda"),
    )

    def flydsl_attn():
        return flydsl_hstu_attention_fwd(
            max_seq_len,
            alpha,
            q,
            k,
            v,
            seq_offsets,
            causal,
            num_targets,
            max_attn_len,
            contextual_seq_len,
        )

    def torch_attn():
        return torch_hstu_attention(
            max_seq_len,
            alpha,
            q,
            k,
            v,
            seq_offsets,
            causal,
            dropout_pr=0.0,
            training=False,
            num_targets=num_targets,
            max_attn_len=max_attn_len,
            contextual_seq_len=contextual_seq_len,
            min_full_attn_seq_len=0,
        )

    out = flydsl_attn() * max_seq_len
    out_ref = torch_attn() * max_seq_len
    torch.testing.assert_close(out, out_ref, atol=1e-3, rtol=0)


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA device"
)


def _qkv(batch=2, tokens=8, heads=4, attn_dim=128, hidden_dim=128, device="cuda"):
    q = torch.zeros((tokens, heads, attn_dim), dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros((tokens, heads, hidden_dim), dtype=torch.bfloat16, device=device)
    seq_offsets = torch.zeros(batch + 1, dtype=torch.int64, device=device)
    return q, k, v, seq_offsets


@requires_cuda
def test_validate_inputs_ok():
    q, k, v, seq_offsets = _qkv(batch=2, heads=4, attn_dim=128, hidden_dim=96)
    batch, num_heads, head_dim, hidden_dim, dtype_str = _validate_inputs(
        q, k, v, seq_offsets, None, max_seq_len=8
    )

    actual = (batch, num_heads, head_dim, hidden_dim, dtype_str)
    expected = (2, 4, 128, 96, "bf16")
    assert actual == expected


def test_validate_inputs_rejects_cpu_tensors():
    q, k, v, seq_offsets = _qkv(device="cpu")
    with pytest.raises(ValueError):
        _validate_inputs(q, k, v, seq_offsets, None, max_seq_len=8)


@requires_cuda
def test_validate_inputs_rejects_qk_shape_mismatch():
    q, k, v, seq_offsets = _qkv()
    k = torch.zeros(
        (q.shape[0], q.shape[1], q.shape[2] + 8), dtype=q.dtype, device=q.device
    )
    with pytest.raises(ValueError):
        _validate_inputs(q, k, v, seq_offsets, None, max_seq_len=8)


@requires_cuda
def test_validate_inputs_rejects_wrong_rank():
    q, k, v, seq_offsets = _qkv()
    with pytest.raises(ValueError):
        _validate_inputs(q.reshape(-1), k, v, seq_offsets, None, max_seq_len=8)


@requires_cuda
def test_validate_inputs_rejects_dtype_mismatch():
    q, k, v, seq_offsets = _qkv()
    v = v.to(torch.float16)
    with pytest.raises(ValueError):
        _validate_inputs(q, k, v, seq_offsets, None, max_seq_len=8)


@requires_cuda
def test_validate_inputs_rejects_num_targets_length_mismatch():
    q, k, v, seq_offsets = _qkv(batch=2)
    num_targets = torch.zeros(3, dtype=torch.int64, device=q.device)  # != batch
    with pytest.raises(ValueError):
        _validate_inputs(q, k, v, seq_offsets, num_targets, max_seq_len=8)


# --------------------------------------------------------------------------- #
# Tuned CSV loading
# --------------------------------------------------------------------------- #


def _row(**overrides) -> dict:
    row = {
        "arch": get_rocm_arch(),
        "dtype": "bf16",
        "num_heads": 4,
        "head_dim": 128,
        "hidden_dim": 128,
        "batch": 256,
        "max_seq_len": 1024,
        "has_window": "False",
        "has_contextual": "False",
        "has_targets": "False",
        "duration": 1.0,
        "block_m": 128,
        "block_n": 64,
        "num_waves": 4,
        "waves_per_eu": 2,
    }
    row.update(overrides)
    return row


def _write_csv(path, rows, *, fieldnames=hstu_kernels._CSV_COLUMNS) -> str:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return str(path)


def test_tuned_csv_is_picked_up(tmp_path):
    path = _write_csv(tmp_path / "tuned.csv", [_row()])

    config_map = hstu_kernels._tuned_config_map(path)

    assert len(config_map) == 1
    (config,) = config_map.values()
    assert config == {"block_m": 128, "block_n": 64, "num_waves": 4, "waves_per_eu": 2}


def test_tuned_csv_missing_file_returns_empty(tmp_path):
    assert hstu_kernels._tuned_config_map(str(tmp_path / "does_not_exist.csv")) == {}


def test_tuned_csv_best_duration_wins(tmp_path):
    path = _write_csv(
        tmp_path / "tuned.csv",
        [
            _row(duration=5.0, block_m=64),
            _row(duration=1.0, block_m=256),
        ],
    )

    config_map = hstu_kernels._tuned_config_map(path)

    (config,) = config_map.values()
    assert config["block_m"] == 256


def main_forward(argv=None):
    if get_gfx_runtime() not in HSTU_SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl_hstu_attention unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL HSTU attention perf sweep",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16, dtypes.fp16],
        help="dtype sweep (bf16, fp16)",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[120],
        help="batch_size sweep",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        nargs="*",
        default=[16384],
        help="max_seq_len sweep",
    )
    parser.add_argument(
        "--sparsity",
        type=float,
        nargs="*",
        default=[0.475],
        help="sparsity sweep",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        nargs="*",
        default=[4],
        help="num_heads sweep",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        nargs="*",
        default=[64],
        help="head_dim (attn_dim) sweep",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        nargs="*",
        default=[0],
        help="hidden_dim sweep (0 -> head_dim)",
    )
    parser.add_argument(
        "--max-attn-len",
        type=int,
        nargs="*",
        default=[0],
        help="max_attn_len sweep",
    )
    parser.add_argument(
        "--contextual-seq-len",
        type=int,
        nargs="*",
        default=[0],
        help="contextual_seq_len sweep",
    )
    parser.add_argument(
        "--target-size",
        type=int,
        nargs="*",
        default=[300],
        help="target_size sweep",
    )
    args = parser.parse_args(argv)

    rows = []
    for (
        dtype,
        batch_size,
        max_seq_len,
        sparsity,
        num_heads,
        head_dim,
        hidden_dim,
        max_attn_len,
        contextual_seq_len,
        target_size,
    ) in itertools.product(
        args.dtype,
        args.batch,
        args.max_seq_len,
        args.sparsity,
        args.num_heads,
        args.head_dim,
        args.hidden_dim,
        args.max_attn_len,
        args.contextual_seq_len,
        args.target_size,
    ):
        rows.append(
            test_flydsl_hstu_attention_perf(
                batch_size,
                max_seq_len,
                sparsity,
                num_heads,
                head_dim,
                hidden_dim or head_dim,
                target_size,
                dtype,
                max_attn_len=max_attn_len,
                contextual_seq_len=contextual_seq_len,
            )
        )
    aiter.logger.info(
        "flydsl_hstu_attention summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


# --------------------------------------------------------------------------- #
# Reference gradient oracle
# --------------------------------------------------------------------------- #


def hstu_bwd_reference(
    N,
    alpha,
    q,
    k,
    v,
    seq_offsets,
    causal,
    num_targets,
    max_attn_len,
    contextual_seq_len,
    dout,
):
    """Ground-truth (dq, dk, dv) via autograd on the torch reference.

    Computed in fp32 for a clean oracle; the FlyDSL kernel runs in {f16,bf16}.
    """
    torch_hstu_attention = _load_torch_hstu_reference()

    qf = q.detach().float().requires_grad_(True)
    kf = k.detach().float().requires_grad_(True)
    vf = v.detach().float().requires_grad_(True)

    out = torch_hstu_attention(
        N,
        alpha,
        qf,
        kf,
        vf,
        seq_offsets,
        causal,
        dropout_pr=0.0,
        training=False,
        num_targets=num_targets,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        min_full_attn_seq_len=0,
    )
    dq, dk, dv = torch.autograd.grad(out, (qf, kf, vf), grad_outputs=dout.float())
    return dq, dk, dv


def hstu_bwd_reference_causal_dense(N, alpha, q, k, v, seq_offsets, dout):
    """Causal-only dense oracle that supports attn_dim != hidden_dim.

    The vendored torch_hstu_attention reshapes v with q's head_dim, so it only works
    when attn_dim == hidden_dim. This hand-rolled per-sequence reference avoids that
    and is used for the asymmetric-dim tests.
    """
    import torch.nn.functional as F

    qf = q.detach().float().requires_grad_(True)
    kf = k.detach().float().requires_grad_(True)
    vf = v.detach().float().requires_grad_(True)

    offs = seq_offsets.tolist()
    outs = []
    for b in range(len(offs) - 1):
        s, e = offs[b], offs[b + 1]
        n = e - s
        if n == 0:
            continue
        Q, K, V = qf[s:e], kf[s:e], vf[s:e]  # (n, H, d)
        scores = torch.einsum("xha,yha->hxy", Q, K) * alpha
        attn = F.silu(scores) / N
        mask = torch.tril(
            torch.ones(n, n, device=q.device)
        )  # i >= j (causal + diagonal)
        attn = attn * mask.unsqueeze(0)
        outs.append(torch.einsum("hxy,yhv->xhv", attn, V))  # (n, H, dv)

    out = torch.cat(outs, dim=0)
    return torch.autograd.grad(out, (qf, kf, vf), grad_outputs=dout.float())


# --------------------------------------------------------------------------- #
# Gradient comparison
# --------------------------------------------------------------------------- #
TOL_DV = 2e-2
TOL_DQK = 3e-2


def assert_grad_close(name, got, ref, tol):
    """Compare a kernel gradient to the fp32 oracle, atol scaled to the oracle."""
    torch.testing.assert_close(
        got.float(),
        ref,
        atol=tol * ref.abs().max().item(),
        rtol=tol,
        msg=lambda generated: f"{name}: {generated}",
    )


def assert_grads_close(dq, dk, dv, dq_ref, dk_ref, dv_ref):
    assert_grad_close("dv", dv, dv_ref, TOL_DV)
    assert_grad_close("dk", dk, dk_ref, TOL_DQK)
    assert_grad_close("dq", dq, dq_ref, TOL_DQK)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "attn_dim,hidden_dim",
    # (96, 128) is the non-64-aligned attn_dim case: the kernel rounds the Q/K LDS
    # stride up to 128, so the padded columns exercise both DMAs' source clamps.
    # (96, 96) and (128, 192) additionally have a hidden_dim the default tile cannot
    # serve, so they only build via the fallback's candidate search.
    [(128, 64), (64, 128), (128, 256), (96, 128), (96, 96), (128, 192)],
)
def test_flydsl_bwd_asymmetric_dims(attn_dim, hidden_dim, dtype):
    batch, heads, max_seq_len = 16, 2, 512
    alpha = 1.0 / attn_dim * 10000

    q, k, v, seq_offsets, num_targets = generate_hstu_attn_inputs(
        batch_size=batch,
        max_seq_len=max_seq_len,
        sparsity=0.5,
        heads=heads,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        target_size=0,
        dtype=dtype,
        device=torch.device("cuda"),
    )
    dout = torch.randn_like(v)

    dq_ref, dk_ref, dv_ref = hstu_bwd_reference_causal_dense(
        max_seq_len, alpha, q, k, v, seq_offsets, dout
    )
    dq, dk, dv = flydsl_hstu_attention_bwd(
        max_seq_len, alpha, q, k, v, dout, seq_offsets, True, num_targets, 0, 0
    )
    assert_grads_close(dq, dk, dv, dq_ref, dk_ref, dv_ref)


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "max_attn_len,contextual_seq_len,target_size",
    [
        (0, 0, 20),  # num_targets
        (64, 0, 0),  # sliding window
        (0, 64, 0),  # contextual prefix
        (64, 0, 20),  # window + targets
        # semi_local_fig: window well below seq_len + targets. Exercises the
        # dV/dK targets-aware n_q_tiles cap -- KV tiles far from the target tail get
        # their query sweep capped, while tiles inside the window of max_id must
        # reopen to seq_len so the (raw-position-distant, id-clamped) target queries
        # still contribute. A raw-position-only cap would drop them.
        (256, 0, 20),  # semi_local_fig (window << seq + targets)
        (128, 0, 20),
    ],
)
def test_flydsl_bwd_variants(max_attn_len, contextual_seq_len, target_size, dtype):
    batch, heads, attn_dim, hidden_dim, max_seq_len = 32, 4, 128, 128, 512
    alpha = 1.0 / attn_dim * 10000

    q, k, v, seq_offsets, num_targets = generate_hstu_attn_inputs(
        batch_size=batch,
        max_seq_len=max_seq_len,
        sparsity=0.5,
        heads=heads,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        target_size=target_size,
        dtype=dtype,
        device=torch.device("cuda"),
    )
    dout = torch.randn_like(v)

    dq_ref, dk_ref, dv_ref = hstu_bwd_reference(
        max_seq_len,
        alpha,
        q,
        k,
        v,
        seq_offsets,
        True,
        num_targets,
        max_attn_len,
        contextual_seq_len,
        dout,
    )
    dq, dk, dv = flydsl_hstu_attention_bwd(
        max_seq_len,
        alpha,
        q,
        k,
        v,
        dout,
        seq_offsets,
        True,
        num_targets,
        max_attn_len,
        contextual_seq_len,
    )
    assert_grads_close(dq, dk, dv, dq_ref, dk_ref, dv_ref)


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


def _qkv_do(batch=2, tokens=8, heads=4, attn_dim=128, hidden_dim=128, device="cuda"):
    q = torch.zeros((tokens, heads, attn_dim), dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros((tokens, heads, hidden_dim), dtype=torch.bfloat16, device=device)
    dout = torch.zeros_like(v)
    seq_offsets = torch.zeros(batch + 1, dtype=torch.int64, device=device)
    return q, k, v, dout, seq_offsets


@requires_cuda
def test_validate_bwd_inputs_ok():
    q, k, v, dout, seq_offsets = _qkv_do(batch=2, heads=4, attn_dim=128, hidden_dim=96)
    actual = _validate_bwd_inputs(q, k, v, dout, seq_offsets, None, max_seq_len=8)
    assert actual == (2, 4, 128, 96, "bf16")


@requires_cuda
def test_validate_bwd_inputs_rejects_dout_shape_mismatch():
    q, k, v, dout, seq_offsets = _qkv_do()
    dout = torch.zeros(
        (v.shape[0], v.shape[1], v.shape[2] + 16), dtype=v.dtype, device=v.device
    )
    with pytest.raises(ValueError):
        _validate_bwd_inputs(q, k, v, dout, seq_offsets, None, max_seq_len=8)


@requires_cuda
def test_validate_bwd_inputs_rejects_dout_dtype_mismatch():
    q, k, v, dout, seq_offsets = _qkv_do()
    dout = dout.to(torch.float16)
    with pytest.raises(ValueError):
        _validate_bwd_inputs(q, k, v, dout, seq_offsets, None, max_seq_len=8)


def test_validate_bwd_inputs_rejects_cpu_tensors():
    q, k, v, dout, seq_offsets = _qkv_do(device="cpu")
    with pytest.raises(ValueError):
        _validate_bwd_inputs(q, k, v, dout, seq_offsets, None, max_seq_len=8)


# --------------------------------------------------------------------------- #
# Dense causal correctness across problem shapes
# --------------------------------------------------------------------------- #


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "batch,heads,attn_dim,hidden_dim,max_seq_len",
    [
        (8, 1, 64, 64, 256),  # single/few tiles
        (8, 4, 64, 64, 512),  # multi-tile
        (16, 2, 128, 128, 1024),  # larger, multi-tile
        (3, 4, 64, 64, 256),  # batch*heads=12: grid pads the last group
        (5, 1, 64, 64, 256),  # batch*heads=5 < NUM_GRID_GROUPS: mostly padding
    ],
)
def test_flydsl_bwd_dense_causal_shapes(
    batch, heads, attn_dim, hidden_dim, max_seq_len, dtype
):
    alpha = 1.0 / attn_dim * 10000

    q, k, v, seq_offsets, num_targets = generate_hstu_attn_inputs(
        batch_size=batch,
        max_seq_len=max_seq_len,
        sparsity=0.5,
        heads=heads,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        target_size=0,
        dtype=dtype,
        device=torch.device("cuda"),
    )
    dout = torch.randn_like(v)

    dq_ref, dk_ref, dv_ref = hstu_bwd_reference(
        max_seq_len, alpha, q, k, v, seq_offsets, True, num_targets, 0, 0, dout
    )
    dq, dk, dv = flydsl_hstu_attention_bwd(
        max_seq_len, alpha, q, k, v, dout, seq_offsets, True, num_targets, 0, 0
    )
    assert_grads_close(dq, dk, dv, dq_ref, dk_ref, dv_ref)


# --------------------------------------------------------------------------- #
# Tiling / block-size overrides
# --------------------------------------------------------------------------- #


@requires_cuda
@pytest.mark.parametrize(
    "block_m,block_n,num_waves,waves_per_eu",
    [
        (64, 32, 4, 0),  # default
        (128, 32, 4, 0),
        (128, 64, 4, 0),
        (192, 32, 4, 0),  # tuned dV/dK pick at N=2048
        (128, 32, 4, 2),  # tuned dQ pick (forced-occupancy, small scratch spill)
        (64, 32, 2, 0),
    ],
)
def test_flydsl_bwd_block_size_overrides(block_m, block_n, num_waves, waves_per_eu):
    """Grads stay correct across explicit tile configs (tiling independence)."""
    batch, heads, attn_dim, hidden_dim, max_seq_len = 16, 2, 128, 128, 1024
    alpha = 1.0 / attn_dim * 10000

    q, k, v, seq_offsets, num_targets = generate_hstu_attn_inputs(
        batch_size=batch,
        max_seq_len=max_seq_len,
        sparsity=0.5,
        heads=heads,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        target_size=0,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
    )
    dout = torch.randn_like(v)

    dq_ref, dk_ref, dv_ref = hstu_bwd_reference(
        max_seq_len, alpha, q, k, v, seq_offsets, True, num_targets, 0, 0, dout
    )
    dq, dk, dv = flydsl_hstu_attention_bwd(
        max_seq_len,
        alpha,
        q,
        k,
        v,
        dout,
        seq_offsets,
        True,
        num_targets,
        0,
        0,
        block_m=block_m,
        block_n=block_n,
        num_waves=num_waves,
        waves_per_eu=waves_per_eu,
    )
    assert_grads_close(dq, dk, dv, dq_ref, dk_ref, dv_ref)


# --------------------------------------------------------------------------- #
# Untuned fallback config
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
@pytest.mark.parametrize("kernel", ["dvdk", "dq"])
@pytest.mark.parametrize("head_dim", [64, 96, 128])
@pytest.mark.parametrize("hidden_dim", [64, 96, 128, 192, 256])
def test_bwd_default_config_validates(arch, kernel, head_dim, hidden_dim):
    """The untuned fallback must never hand back a config the kernel rejects.

    hidden_dim 96/192 do not divide the dO/V DMA pass at the default wave count, and
    on gfx950 the wider dwordx4 pass rules out more of the space still -- both are
    only reachable through the fallback's candidate search. Arch-parametrized so the
    gfx950 geometry is covered from a gfx942 host.
    """
    config = hstu_kernels._get_bwd_default_config(
        kernel, head_dim=head_dim, hidden_dim=hidden_dim, arch=arch
    )
    validate_hstu_attention_bwd(
        1,
        head_dim,
        hidden_dim,
        True,
        0,
        0,
        False,
        1.0,
        "bf16",
        512,
        arch=arch,
        **config,
    )


def test_bwd_validation_honors_arch_argument():
    """Tile checks must follow the requested arch, not the local device.

    gfx950's dwordx4 DMA gives a 4x wider pass, so hidden_dim=16 at the default tile
    is fine on gfx942 and invalid on gfx950. If the arch argument were dropped, this
    would agree with whichever device happens to be running the suite.
    """
    config = {"block_m": 128, "block_n": 32, "num_waves": 4, "waves_per_eu": 0}
    args = (1, 128, 16, True, 0, 0, False, 1.0, "bf16", 512)
    validate_hstu_attention_bwd(*args, arch="gfx942", **config)
    with pytest.raises(ValueError, match="dO DMA tile"):
        validate_hstu_attention_bwd(*args, arch="gfx950", **config)


# --------------------------------------------------------------------------- #
# Backward tuned-CSV loading
# --------------------------------------------------------------------------- #


def _bwd_row(**overrides) -> dict:
    row = _row(kernel="dvdk", duration_us=1.0)
    del row["duration"]
    row.update(overrides)
    return row


def _write_bwd_csv(path, rows) -> str:
    return _write_csv(path, rows, fieldnames=hstu_kernels._BWD_CSV_COLUMNS)


def test_bwd_tuned_csv_is_picked_up(tmp_path):
    path = _write_bwd_csv(tmp_path / "tuned_bwd.csv", [_bwd_row()])

    config_map = hstu_kernels._bwd_tuned_config_map(path)

    assert len(config_map) == 1
    (config,) = config_map.values()
    assert config == {"block_m": 128, "block_n": 64, "num_waves": 4, "waves_per_eu": 2}


def test_bwd_tuned_csv_missing_file_returns_empty(tmp_path):
    assert hstu_kernels._bwd_tuned_config_map(str(tmp_path / "nope.csv")) == {}


def test_bwd_tuned_csv_best_duration_wins(tmp_path):
    path = _write_bwd_csv(
        tmp_path / "tuned_bwd.csv",
        [
            _bwd_row(duration_us=5.0, block_m=64),
            _bwd_row(duration_us=1.0, block_m=256),
        ],
    )

    config_map = hstu_kernels._bwd_tuned_config_map(path)

    (config,) = config_map.values()
    assert config["block_m"] == 256


def test_bwd_tuned_csv_per_kernel_configs(tmp_path):
    """The fused dV+dK kernel and dQ each resolve independent tuned configs for the
    same problem."""
    path = _write_bwd_csv(
        tmp_path / "tuned_bwd.csv",
        [
            _bwd_row(
                kernel="dvdk", block_m=96, block_n=16, num_waves=2, waves_per_eu=0
            ),
            _bwd_row(kernel="dq", block_m=128, block_n=32, num_waves=4, waves_per_eu=2),
        ],
    )

    config_map = hstu_kernels._bwd_tuned_config_map(path)

    assert len(config_map) == 2
    # Keys are (problem_key, kernel); pull each kernel's config.
    by_kernel = {kern: cfg for (_, kern), cfg in config_map.items()}
    assert by_kernel["dvdk"] == {
        "block_m": 96,
        "block_n": 16,
        "num_waves": 2,
        "waves_per_eu": 0,
    }
    assert by_kernel["dq"] == {
        "block_m": 128,
        "block_n": 32,
        "num_waves": 4,
        "waves_per_eu": 2,
    }


# --------------------------------------------------------------------------- #
# End-to-end autograd integration
#
# Scope is the autograd wiring, not a second numerics sweep: the gradient values
# themselves are covered by the direct flydsl_hstu_attention_bwd tests above,
# which pin failures to the kernel without involving the FlyDSL forward. What
# only this path can catch is FlydslHstuAttention dropping or mangling state on
# the ctx round-trip, so each case below turns on one masking argument that
# forward has to hand back to backward.
# --------------------------------------------------------------------------- #


@requires_cuda
@pytest.mark.parametrize(
    "max_attn_len,contextual_seq_len,target_size",
    [
        (0, 0, 20),  # num_targets forwarded
        (64, 0, 0),  # max_attn_len forwarded
        (0, 64, 0),  # contextual_seq_len forwarded
    ],
)
def test_flydsl_autograd_end_to_end(max_attn_len, contextual_seq_len, target_size):
    """FlydslHstuAttention.apply is drop-in differentiable: .grad after .backward()
    matches torch.autograd.grad on the torch reference."""
    dtype = torch.bfloat16
    batch, heads, attn_dim, hidden_dim, max_seq_len = 32, 4, 128, 128, 512
    alpha = 1.0 / attn_dim * 10000

    q, k, v, seq_offsets, num_targets = generate_hstu_attn_inputs(
        batch_size=batch,
        max_seq_len=max_seq_len,
        sparsity=0.5,
        heads=heads,
        attn_dim=attn_dim,
        hidden_dim=hidden_dim,
        target_size=target_size,
        dtype=dtype,
        device=torch.device("cuda"),
    )
    dout = torch.randn_like(v)

    dq_ref, dk_ref, dv_ref = hstu_bwd_reference(
        max_seq_len,
        alpha,
        q,
        k,
        v,
        seq_offsets,
        True,
        num_targets,
        max_attn_len,
        contextual_seq_len,
        dout,
    )

    qd = q.detach().clone().requires_grad_(True)
    kd = k.detach().clone().requires_grad_(True)
    vd = v.detach().clone().requires_grad_(True)

    out = flydsl_hstu_attention(
        max_seq_len,
        alpha,
        qd,
        kd,
        vd,
        seq_offsets,
        True,
        num_targets,
        max_attn_len,
        contextual_seq_len,
    )
    assert out.requires_grad
    out.backward(dout)

    assert_grads_close(qd.grad, kd.grad, vd.grad, dq_ref, dk_ref, dv_ref)


@requires_cuda
def test_flydsl_autograd_rejects_non_causal():
    """causal=False must fail in forward, not later inside .backward()."""
    q, k, v, seq_offsets, _ = generate_hstu_attn_inputs(
        batch_size=8,
        max_seq_len=256,
        sparsity=0.5,
        heads=4,
        attn_dim=64,
        hidden_dim=64,
        target_size=0,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
    )

    with pytest.raises(ValueError, match="causal"):
        flydsl_hstu_attention(
            256, 1.0 / 64 * 10000, q, k, v, seq_offsets, False, None, 0, 0
        )


# --------------------------------------------------------------------------- #
# Perf + correctness sweep (script entry point)
#
# Run via ``python op_tests/test_flydsl_hstu_attention.py backward ...`` -- times the
# flydsl bwd wrapper (which dispatches internally, covering every supported gfx9
# arch) and checks (dq, dk, dv) against the fp32 autograd oracle above. Excluded
# from pytest collection (``__test__ = False``) because the sweep entry is driven
# by ``main()``/argparse rather than fixtures.
# --------------------------------------------------------------------------- #

# The flydsl bwd wrapper dispatches internally; validated on the gfx9 family.

# Realistic jagged length distribution for perf (uniform[1,N]*SPARSITY). The pytest
# suite's generator applies aggressive length sampling that collapses sequences to
# ~2 tokens (great for mask edge-cases, useless for a perf table), so we build our
# own realistic lengths here — matching the perf benches.
SPARSITY = 0.5

# The oracle pads to dense [B, H, N, N] fp32 scores, so its footprint grows with N^2
# and blows past device memory long before the kernel does (n=16384 at b=120/h=4 asks
# for 480 GiB). Autograd retains roughly this many of those tensors across the einsum
# / silu / mask chain, plus one [B, N, N] mask.
_ORACLE_DENSE_COPIES = 4
# Leave room for the kernel's own inputs and workspace alongside the oracle.
_ORACLE_MEM_HEADROOM = 0.7
# Set from --no-ref: report timings only, leaving the err column empty.
_SKIP_REFERENCE = False


def _oracle_bytes(b, h, n):
    """Estimated peak device bytes for the dense fp32 autograd oracle."""
    fp32 = 4
    return _ORACLE_DENSE_COPIES * b * h * n * n * fp32 + b * n * n * fp32


def _oracle_fits(b, h, n):
    if _SKIP_REFERENCE:
        return False
    free, _total = torch.cuda.mem_get_info()
    return _oracle_bytes(b, h, n) <= free * _ORACLE_MEM_HEADROOM


# label -> (max_attn_len, contextual_seq_len, target_size)
MASKS = {
    "causal": (0, 0, 0),
    "hstu": (0, 0, 20),
}


def _build_inputs(b, h, d, n, target_size, dtype, seed=1001):
    """(q, k, v, seq_offsets, num_targets) with realistic jagged lengths; attn_dim ==
    hidden_dim == d (the torch oracle requires them equal)."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(seed)
    lengths = torch.randint(1, n + 1, (b,), device=dev, generator=g)
    lengths = (lengths.float() * SPARSITY).clamp(min=1.0).to(torch.int64)
    seq_offsets = torch.zeros(b + 1, dtype=torch.int64, device=dev)
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)
    total = int(seq_offsets[-1].item())
    x = torch.empty((total, h, 2 * d + d), dtype=dtype, device=dev).uniform_(
        -0.01, 0.01
    )
    q, k, v = torch.split(x, [d, d, d], dim=-1)
    num_targets = None
    if target_size > 0:
        num_targets = torch.randint(1, target_size + 1, (b,), device=dev, generator=g)
        num_targets = torch.minimum(num_targets, lengths).to(torch.int32)
    return q.contiguous(), k.contiguous(), v.contiguous(), seq_offsets, num_targets


@benchmark()
def test_flydsl_hstu_bwd(b, h, n, d, dtype, mask):
    """One (batch, heads, seq_len, head_dim, dtype, mask) case: time the flydsl bwd
    and check (dq, dk, dv) against the torch autograd oracle in fp32."""
    max_attn_len, contextual_seq_len, target_size = MASKS[mask]
    alpha = 1.0 / d * 10000  # matches the pytest suite's alpha/tolerance regime

    q, k, v, seq_offsets, num_targets = _build_inputs(b, h, d, n, target_size, dtype)
    dout = torch.randn_like(v)

    (dq, dk, dv), us = run_perftest(
        flydsl_hstu_attention_bwd,
        n,
        alpha,
        q,
        k,
        v,
        dout,
        seq_offsets,
        True,
        num_targets,
        max_attn_len,
        contextual_seq_len,
    )

    msg = f"{mask} B{b}H{h}N{n}d{d}"

    # Tolerances scale with the oracle's peak, matching the pytest suite: these
    # gradients run ~1e-3, so a fixed atol would exceed the data and pass on
    # all-zero output. dQ/dK carry the extra dA/dS reductions, so they accumulate
    # more bf16/fast-math error than dV.
    def _check(got, ref, tol, name):
        ref_f32 = ref.to(dtypes.fp32)
        scale = ref_f32.abs().max().item()
        return assertAllclose(
            got.to(dtypes.fp32),
            ref_f32,
            rtol=tol,
            atol=tol * scale,
            msg=f"{msg}: {name}",
        )

    # Reference only (fp32 autograd oracle): compared, never timed / tabled. Skipped
    # when it would not fit, the pytest suite owns correctness at sizes where the oracle
    # is affordable.
    if _oracle_fits(b, h, n):
        dq_ref, dk_ref, dv_ref = hstu_bwd_reference(
            n,
            alpha,
            q,
            k,
            v,
            seq_offsets,
            True,
            num_targets,
            max_attn_len,
            contextual_seq_len,
            dout,
        )
        err = max(
            _check(dv, dv_ref, TOL_DV, "dv"),
            _check(dk, dk_ref, TOL_DQK, "dk"),
            _check(dq, dq_ref, TOL_DQK, "dq"),
        )
    else:
        err = float("nan")
        aiter.logger.warning(
            "%s: skipping fp32 oracle (needs ~%.0f GiB); perf only",
            msg,
            _oracle_bytes(b, h, n) / 1024**3,
        )

    # Roofline. Causal pairs per sequence = L*(L+1)/2; bwd = 3*f1 + 2*f2 with
    # f1 = 2*attn_dim (S recompute / dK / dQ share the attn-dim contraction),
    # f2 = 2*hidden_dim (dA=dO*V^T and dV share the hidden-dim contraction); ad=hd=d.
    lengths = (seq_offsets[1:] - seq_offsets[:-1]).to(torch.float64)
    pairs = float((lengths * (lengths + 1) / 2).sum().item()) * h
    total = int(seq_offsets[-1].item())
    flops = (3 * 2 * d + 2 * 2 * d) * pairs
    # DRAM traffic: read q,k (attn_dim) + v,dO (hidden_dim); write dq,dk (attn_dim) +
    # dv (hidden_dim) -> (4*ad + 3*hd) elems/token = 7*d when ad=hd=d.
    nbytes = total * h * (4 * d + 3 * d) * q.element_size()

    return {
        "gfx": get_gfx_runtime(),
        "us": us,
        "TFLOPS": flops / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
    }


# Script-only perf entry point: driven by main()/argparse, not pytest fixtures.
test_flydsl_hstu_bwd.__test__ = False


def main_backward(argv=None):
    # Whole-op arch gate lives here (an in-fn return from @benchmark would still
    # emit an args-only NaN row). Positive allow-list so an unknown card skips.
    if get_gfx_runtime() not in HSTU_SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl hstu attention bwd unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16],
        help="""Data types to sweep (one table each).
        e.g.: -d bf16 fp16""",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[120],
        help="""Batch sizes.
        e.g.: -b 120 1024""",
    )
    parser.add_argument(
        "-s",
        "--seqlen",
        type=int,
        nargs="*",
        default=[512, 1024, 2048],
        help="""Max sequence lengths.
        e.g.: -s 512 1024 2048""",
    )
    parser.add_argument(
        "-H",
        "--heads",
        type=int,
        nargs="*",
        default=[4, 8],
        help="""Head counts.
        e.g.: -H 4 8""",
    )
    parser.add_argument(
        "--head-dim",
        type=int,
        nargs="*",
        default=[64, 128],
        help="""Head dim (attn_dim == hidden_dim; the torch oracle requires them equal).
        e.g.: --head-dim 64 128""",
    )
    parser.add_argument(
        "--mask",
        type=str,
        nargs="*",
        default=list(MASKS),
        choices=list(MASKS),
        help="""Mask presets to sweep.
        e.g.: --mask causal hstu""",
    )
    parser.add_argument(
        "--no-ref",
        action="store_true",
        help="""Skip the fp32 autograd oracle everywhere (perf only, err column empty).
        It is skipped automatically for cases whose dense [B, H, N, N] scores would
        not fit in device memory.""",
    )
    args = parser.parse_args(argv)

    global _SKIP_REFERENCE
    _SKIP_REFERENCE = args.no_ref

    for dtype in args.dtype:  # one table per dtype
        df = []
        for mask, b, h, n, d in itertools.product(
            args.mask, args.batch, args.heads, args.seqlen, args.head_dim
        ):
            df.append(test_flydsl_hstu_bwd(b, h, n, d, dtype, mask))
        df = pd.DataFrame(df)
        aiter.logger.info(
            "flydsl hstu bwd summary [%s] (markdown):\n%s",
            dtype,
            df.to_markdown(index=False),
        )


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["backward"]:
        with torch.device("cuda"):
            main_backward(args[1:])
    else:
        main_forward(args)
        if not args:
            # The backward oracle uses free device memory to decide if it fits.
            torch.cuda.empty_cache()
            with torch.device("cuda"):
                main_backward([])
