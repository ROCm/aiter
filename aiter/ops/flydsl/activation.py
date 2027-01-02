"""FlyDSL launchers for contiguous BF16 gate/up activations."""

from functools import lru_cache

import torch

from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg


@lru_cache(maxsize=128)
def _silu_launcher(device, width, limit, pack):
    from .kernels.swiglu_and_mul import build_swiglu_and_mul_module

    return build_swiglu_and_mul_module.lazy(
        width, silu_limit=limit, pack=pack, device=device
    )


def silu_and_mul(out: torch.Tensor, input: torch.Tensor, limit: float) -> None:
    """Launch on flattened rows of [gate | up] using the caller's stream."""
    if input.device.index == torch.cuda.current_device():
        _launch_silu(out, input, limit)
    else:
        # The first compile/load uses the current device even with an explicit
        # stream. Keep that device guard off the usual same-device hot path.
        with torch.cuda.device(input.device):
            _launch_silu(out, input, limit)


def _launch_silu(out, input, limit):
    width = out.size(-1)
    rows = out.numel() // width
    min_rows = 256 if width > 768 else 64
    packed = 256 <= width <= 1024 and width % 256 == 64
    pack = 4 if packed and rows >= min_rows and rows % 4 == 0 else 1
    _run_compiled(
        _silu_launcher(input.device, width, float(limit), pack),
        ptr_arg(input),
        ptr_arg(out),
        rows,
        current_stream_arg(input.device),
    )
