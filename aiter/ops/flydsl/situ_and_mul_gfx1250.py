"""SiTU gated activation on gfx1250: out = BF16(4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)) for x = [g | u] BF16 rows,
every output bit equal to torch.compile of that FP32 formula (the kernel: kernels/situ_and_mul_gfx1250.py).
No host syncs: safe to capture in a CUDA graph."""

import flydsl.expr as fx
import torch

from .kernels.situ_and_mul_gfx1250 import NUM_THREADS, build_situ_and_mul
from .kernels.tensor_shim import _run_compiled, ptr_arg

BETA, LINEAR_BETA = 4.0, 25.0

_launchers = {}
# launch arguments of captured launches stay alive while their graph can replay
_keep = []


def situ_and_mul_gfx1250(x, out=None, *, beta=4.0, linear_beta=25.0, interleaved=False):
    """x [M, 2 d] BF16 -> out [M, d] BF16: gate_out = beta tanh(g / beta) sigmoid(g), up_out = linear_beta tanh(u / linear_beta),
    out = BF16(gate_out * up_out), with g = x[:, :d] and u = x[:, d:], or with interleaved=True the [gate 16, up 16] blocks of a
    gate_up projection whose weights are interleaved that way. Supported: beta=4.0, linear_beta=25.0, d a multiple of 16,
    contiguous x and out. Returns out."""
    if float(beta) != BETA or float(linear_beta) != LINEAR_BETA:
        raise ValueError(
            f"situ_and_mul_gfx1250 supports beta={BETA}, linear_beta={LINEAR_BETA}, got {beta}, {linear_beta}"
        )
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] % 32 != 0:
        raise ValueError(
            f"x must be [M, 2 d] bf16 with d a multiple of 16, got {x.dtype} {tuple(x.shape)}"
        )
    M, d = x.shape[0], x.shape[1] // 2
    if out is None:
        out = torch.empty((M, d), dtype=torch.bfloat16, device=x.device)
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (M, d):
        raise ValueError(
            f"out must be [{M}, {d}] bf16, got {out.dtype} {tuple(out.shape)}"
        )
    if not x.is_contiguous() or not out.is_contiguous():
        raise ValueError("situ_and_mul_gfx1250 needs contiguous x and out")
    if M == 0:
        return out
    n_chunks = M * (d // 8)
    # enough workgroups for every CU before a thread takes more chunks
    unroll = (
        4
        if n_chunks >= 2048 * NUM_THREADS * 4
        else 2 if n_chunks >= 1024 * NUM_THREADS * 2 else 1
    )
    n_wg = -(-n_chunks // (NUM_THREADS * unroll))
    key = (x.device.index, d, unroll, bool(interleaved))
    launch = _launchers.get(key)
    if launch is None:
        launch = _launchers[key] = build_situ_and_mul(d, unroll, bool(interleaved))
    args = (
        ptr_arg(x),
        ptr_arg(out),
        n_chunks,
        n_wg,
        fx.Stream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    _run_compiled(launch, *args)
    if torch.cuda.is_current_stream_capturing():
        _keep.append(args)
    return out
