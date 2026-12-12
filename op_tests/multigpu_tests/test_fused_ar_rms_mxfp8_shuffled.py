# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``tensor_model_parallel_fused_allreduce_rmsnorm_quant(..., quant_type="mxfp8",
shuffle=True)`` through the public route: the bytes of the same call without
``shuffle``, laid out as the preshuffled GEMM operand (codes
``shuffle_weight(layout=(16, 16))`` of the rows padded to 16, scales
``shuffle_scale_a16w4`` of the rows padded to 32; only the real rows' bytes are
compared, the padding rows are not written). Eager calls, the route that ends in
the separate relayout; the pull AR's in-launch shuffled output is checked by
``test_flydsl_pull_allreduce_rmsnorm.py``. A hidden size that is not a multiple
of 256 is refused.

    python op_tests/multigpu_tests/test_fused_ar_rms_mxfp8_shuffled.py [-t 4]
"""

import argparse
import os
from multiprocessing import Pool, freeze_support, set_start_method

import torch
import torch.distributed as dist

from aiter import dtypes
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.jit.utils.chip_info import get_gfx_runtime

set_start_method("spawn", force=True)

# OCP MXFP8 (E4M3 codes, E8M0 scales) in the preshuffled operand layout of the
# gfx950 GEMMs that consume it; the only arch this route is validated on.
SUPPORTED_GFX = ("gfx950",)
SHAPES = [(1, 6144), (8, 6144), (17, 6144), (33, 4096), (64, 6144)]


def _shuffled(q, s, rows, hidden, device):
    """row-major (codes, scales) -> the preshuffled operand of the zero-padded
    rows, and the masks of the bytes of rows < ``rows``"""
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight

    r16, r32 = -(-rows // 16) * 16, -(-rows // 32) * 32
    qp = torch.zeros(r16, hidden, dtype=torch.uint8, device=device)
    qp[:rows] = q.view(torch.uint8)
    sp = torch.zeros(r32, hidden // 32, dtype=torch.uint8, device=device)
    sp[:rows] = s.view(torch.uint8)
    qm, sm = torch.zeros_like(qp), torch.zeros_like(sp)
    qm[:rows], sm[:rows] = 1, 1

    def sq(t):
        return shuffle_weight(t.view(dtypes.fp8), layout=(16, 16)).view(torch.uint8)

    def ss(t):
        return shuffle_scale_a16w4(t.view(dtypes.fp8_e8m0), 1, False).view(torch.uint8)

    return (sq(qp), ss(sp)), (sq(qm).bool(), ss(sm).bool())


def _worker(tp_size, rank, init_method):
    from aiter.dist.communication_op import (
        tensor_model_parallel_fused_allreduce_rmsnorm_quant as fused,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp_size, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp_size, 1)
    dist.all_reduce(torch.zeros(1, device=device), group=get_tp_group().device_group)
    bad = []
    for i, (rows, hidden) in enumerate(SHAPES):
        gen = torch.Generator(device="cuda").manual_seed(i)
        x = torch.randn(
            rows, hidden, dtype=torch.bfloat16, device=device, generator=gen
        )
        res = torch.randn_like(x)
        w = torch.randn(hidden, dtype=torch.bfloat16, device=device, generator=gen)
        kw = {"quant_type": "mxfp8", "gemma_norm": True}
        q, r, s = fused(x, res, w, 1e-6, **kw)
        sq, sr, ssc = fused(x, res, w, 1e-6, shuffle=True, **kw)
        torch.cuda.synchronize()
        (wq, ws), (mq, ms) = _shuffled(q, s, rows, hidden, device)
        if sq.shape != wq.shape or ssc.shape != ws.shape:
            bad.append((rows, hidden, "shape", tuple(sq.shape), tuple(ssc.shape)))
            continue
        for name, got, want, mask in (("codes", sq, wq, mq), ("scales", ssc, ws, ms)):
            g = got.view(torch.uint8).reshape(-1)[mask.reshape(-1)]
            if not torch.equal(g, want.reshape(-1)[mask.reshape(-1)]):
                bad.append((rows, hidden, name))
        if not torch.equal(sr, r):
            bad.append((rows, hidden, "residual"))
    x = torch.zeros(4, 2880, dtype=torch.bfloat16, device=device)
    try:
        fused(x, x, x[0], 1e-6, quant_type="mxfp8", gemma_norm=True, shuffle=True)
        bad.append((4, 2880, "not refused"))
    except ValueError:
        pass
    torch.cuda.synchronize()
    get_tp_group().barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    return bad


def run(tp_size):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(get_open_port())
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp_size) as pool:
        futs = [
            pool.apply_async(_worker, args=(tp_size, rank, init_method))
            for rank in range(tp_size)
        ]
        bad = [f.get() for f in futs]
    assert not any(bad), bad
    print(f"tp{tp_size}: mxfp8 shuffle=True matches the relaid-out row-major bytes")


if __name__ == "__main__":
    freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--tp", type=int, default=4)
    args = parser.parse_args()
    if torch.cuda.device_count() < args.tp:
        print(f"skip: needs {args.tp} GPUs")
    elif get_gfx_runtime() not in SUPPORTED_GFX:
        print(f"skip: validated on {SUPPORTED_GFX}, not {get_gfx_runtime()}")
    else:
        run(args.tp)
