"""FlyDSL launchers for contiguous BF16 gate/up activations."""

from functools import lru_cache

import torch

from .kernels.swiglu_and_mul import build_swiglu_and_mul_module
from .kernels.tensor_shim import _run_compiled, ptr_arg


@lru_cache(maxsize=128)
def _silu_launcher(device, width, limit):
    return build_swiglu_and_mul_module(width, silu_limit=limit)


def silu_and_mul(out: torch.Tensor, input: torch.Tensor, limit: float) -> None:
    """Launch on flattened rows of [gate | up] using the caller's stream."""
    width = out.size(-1)
    with torch.cuda.device(input.device):
        _run_compiled(
            _silu_launcher(input.device, width, float(limit)),
            ptr_arg(input),
            ptr_arg(out),
            out.numel() // width,
            torch.cuda.current_stream(),
        )
