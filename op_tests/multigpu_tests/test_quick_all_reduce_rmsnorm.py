# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Quick all-reduce fused with residual add + RMSNorm (qr_all_reduce_rmsnorm,
FP regime) on 2 GPUs against a torch reference, in fp16 and bf16.

Arguments: none. The run (script or pytest) starts one 2-rank process group with one
quick-reduce handle and makes one call per dtype in it (fp16, then bf16), the way the
communicator reuses one handle for every call. There is no --full: this is the whole
test.

    python3 op_tests/multigpu_tests/test_quick_all_reduce_rmsnorm.py
"""

import multiprocessing as mp

import pytest
import torch
import torch.distributed as dist

import aiter as ops
from aiter.dist.device_communicators.quick_all_reduce import qr_exchange_handles
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port


def _rmsnorm_reference(
    allreduced: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual_out = allreduced + residual
    variance = residual_out.float().pow(2).mean(dim=-1, keepdim=True)
    out = residual_out.float() * torch.rsqrt(variance + eps) * weight.float()
    return out.to(allreduced.dtype), residual_out.to(allreduced.dtype)


def _qr_rmsnorm_worker(
    rank: int,
    world_size: int,
    cases: list[tuple],
    eps: float,
    distributed_init_method: str,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """``cases``: ``(inputs, residuals, weight)`` per dtype, all on one process
    group and one quick-reduce handle. Returns ``(out, residual_out)`` per case."""
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    ptr = None
    try:
        dist.init_process_group(
            backend="nccl",
            init_method=distributed_init_method,
            rank=rank,
            world_size=world_size,
        )
        group = dist.new_group(list(range(world_size)), backend="nccl")

        ptr = ops.init_custom_qr(rank, world_size, None)
        qr_exchange_handles(ptr, world_size, group)

        results = []
        for inputs, residuals, weight in cases:
            inp = inputs[rank].to(device)
            residual = residuals[rank].to(device)
            weight = weight.to(device)
            out = torch.empty_like(inp)
            residual_out = torch.empty_like(residual)

            # Align ranks before launching the custom IPC kernel.
            dist.all_reduce(torch.zeros(1, device=device), group=group)
            torch.cuda.synchronize()

            ops.qr_all_reduce_rmsnorm(
                ptr,
                inp,
                residual,
                residual_out,
                out,
                weight,
                eps,
                inp.shape[-1],
                0,  # QuickReduceRegime.FP
                False,
            )
            torch.cuda.synchronize()
            results.append((out.cpu(), residual_out.cpu()))
        return results
    finally:
        if ptr is not None:
            ops.qr_destroy(ptr)
        if dist.is_initialized():
            dist.destroy_process_group()
        torch.cuda.empty_cache()


DTYPES = (torch.float16, torch.bfloat16)


def run_qr_all_reduce_rmsnorm(dtypes=DTYPES):
    """Every dtype in one 2-rank process group; an AssertionError names each
    dtype whose output is off the reference."""
    world_size = 2
    hidden_dim = 4096
    tokens = 256
    eps = 1e-6

    cases, all_refs = [], []
    for dtype in dtypes:
        generator = torch.Generator().manual_seed(1234)
        inputs = [
            torch.randn((tokens, hidden_dim), dtype=dtype, generator=generator) * 0.1
            for _ in range(world_size)
        ]
        residuals = [
            torch.randn((tokens, hidden_dim), dtype=dtype, generator=generator) * 0.1
            for _ in range(world_size)
        ]
        weight = torch.randn((hidden_dim,), dtype=dtype, generator=generator) * 0.1

        allreduced = torch.stack(inputs).sum(dim=0)
        all_refs.append(
            [
                _rmsnorm_reference(allreduced, residuals[rank], weight, eps)
                for rank in range(world_size)
            ]
        )
        cases.append((inputs, residuals, weight))

    distributed_init_method = get_distributed_init_method(get_ip(), get_open_port())
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=world_size) as pool:
        rets = [
            pool.apply_async(
                _qr_rmsnorm_worker,
                args=(rank, world_size, cases, eps, distributed_init_method),
            )
            for rank in range(world_size)
        ]
        per_rank = [ret.get(timeout=120 * len(dtypes)) for ret in rets]

    failures = []
    for i, (dtype, refs) in enumerate(zip(dtypes, all_refs)):
        rtol = 5e-3 if dtype == torch.float16 else 4e-2
        atol = 5e-3 if dtype == torch.float16 else 4e-2
        for rank, ((out, residual_out), (ref_out, ref_residual_out)) in enumerate(
            zip((r[i] for r in per_rank), refs)
        ):
            for name, got, want in (
                ("residual_out", residual_out, ref_residual_out),
                ("out", out, ref_out),
            ):
                try:
                    torch.testing.assert_close(
                        got.float(), want.float(), rtol=rtol, atol=atol
                    )
                except AssertionError as e:
                    failures.append(f"{dtype} rank {rank} {name}: {e}")
    assert not failures, "\n".join(failures)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires at least 2 GPUs")
def test_qr_all_reduce_rmsnorm_matches_torch_reference():
    run_qr_all_reduce_rmsnorm()


if __name__ == "__main__":
    if torch.cuda.device_count() < 2:
        print("SKIP test_quick_all_reduce_rmsnorm: requires at least 2 GPUs")
    else:
        run_qr_all_reduce_rmsnorm()
        print("test_quick_all_reduce_rmsnorm: fp16 and bf16 PASSED")
