from collections.abc import Callable

import torch
import torch.nn.functional as F

from op_tests.triton_tests.utils.types import str_to_torch_dtype


def generate_ff_inputs(
    batch,
    hidden_dim,
    intermediate_dim,
    dtype,
    layout="TN",
    gating=False,
    output=True,
    y_init="empty",
):
    if isinstance(dtype, str):
        dtype = str_to_torch_dtype[dtype]

    # TN is default layout
    if layout[0] == "T":
        x = torch.randn((batch, hidden_dim), dtype=dtype, device="cuda")
    else:
        x = torch.randn((hidden_dim, batch), dtype=dtype, device="cuda").T

    if layout[1] == "T":
        if gating:
            w1 = torch.randn(
                (hidden_dim, intermediate_dim * 2), dtype=dtype, device="cuda"
            ).T
        else:
            w1 = torch.randn(
                (hidden_dim, intermediate_dim), dtype=dtype, device="cuda"
            ).T
        w2 = torch.randn((intermediate_dim, hidden_dim), dtype=dtype, device="cuda")
    else:
        if gating:
            w1 = torch.randn(
                (intermediate_dim * 2, hidden_dim), dtype=dtype, device="cuda"
            )
        else:
            w1 = torch.randn((intermediate_dim, hidden_dim), dtype=dtype, device="cuda")
        w2 = torch.randn((hidden_dim, intermediate_dim), dtype=dtype, device="cuda").T

    w1 = w1 / (intermediate_dim**0.5)  # scale down output variance
    w2 = w2 / (hidden_dim**0.5)

    intermediate = None
    y = None
    if output:
        if y_init == "empty":
            intermediate = torch.empty(
                (batch, intermediate_dim), dtype=dtype, device="cuda"
            )
            y = torch.empty((batch, hidden_dim), dtype=dtype, device="cuda")
        elif y_init == "zeros":
            intermediate = torch.zeros(
                (batch, intermediate_dim), dtype=dtype, device="cuda"
            )
            y = torch.zeros((batch, hidden_dim), dtype=dtype, device="cuda")
        else:
            raise ValueError(f"Unsupported y_init value: {y_init}")

    out_dtype = dtype

    return x, w1, w2, out_dtype, intermediate, y


def _torch_activation(h, activation):
    # "gelu" is the erf GELU of the kernels (_gelu in common/activation.py);
    # "gelu_tanh" is the tanh approximation.
    if activation == "gelu":
        return F.gelu(h)
    if activation == "gelu_tanh":
        return F.gelu(h, approximate="tanh")
    if activation == "silu" or activation == "silu_exp2":
        return F.silu(h)
    if activation == "relu":
        return F.relu(h)
    if activation is None:
        return h
    raise RuntimeError(f"Unsupported activation: {activation}")


def ff_ungated_test(
    fn: Callable,
    batch: int,
    hidden_dim: int,
    intermediate_dim: int,
    dtype,
    output,
    activation,
    y_init="empty",
    b_up=None,
    b_down=None,
    config=None,
):
    x, w1, w2, out_dtype, _, y = generate_ff_inputs(
        batch,
        hidden_dim,
        intermediate_dim,
        dtype,
        gating=False,
        output=output,
        y_init=y_init,
    )
    if b_up is None and b_down is None:
        torch_out = _torch_activation(F.linear(x, w1, bias=None), activation) @ w2
    else:
        # As the kernel does: fp32 products, the biases added in fp32, the
        # activation rounded once to the input dtype.
        h = F.linear(x.float(), w1.float(), None if b_up is None else b_up.float())
        h = _torch_activation(h, activation).to(x.dtype).float()
        torch_out = h @ w2.float()
        if b_down is not None:
            torch_out = torch_out + b_down.float()
        torch_out = torch_out.to(x.dtype)

    # Only the fused ungated kernel takes biases and a config.
    kwargs = {"activation": activation}
    if b_up is not None:
        kwargs["b_up"] = b_up
    if b_down is not None:
        kwargs["b_down"] = b_down
    if config is not None:
        kwargs["config"] = config
    if output:
        kwargs["y"] = y
    triton_out = fn(x, w1, w2, out_dtype, **kwargs)

    torch.testing.assert_close(triton_out, torch_out, atol=5e-2, rtol=5e-2)


def ff_gated_test(
    fn: Callable,
    batch: int,
    hidden_dim: int,
    intermediate_dim: int,
    dtype,
    output,
    activation,
    y_init: str,
):
    x, w1, w2, out_dtype, _, y = generate_ff_inputs(
        batch,
        hidden_dim,
        intermediate_dim,
        dtype,
        gating=True,
        output=output,
        y_init=y_init,
    )
    torch_out = F.linear(x, w1, bias=None)
    gating = _torch_activation(torch_out[:, :intermediate_dim], activation)
    torch_y = torch_out[:, intermediate_dim:]
    torch_intermediate = gating * torch_y
    torch_out = torch_intermediate @ w2

    if output:
        triton_out = fn(
            x,
            w1,
            w2,
            out_dtype,
            y=y,
            activation=activation,
        )
    else:
        triton_out = fn(
            x,
            w1,
            w2,
            out_dtype,
            activation=activation,
        )

    """
    Note: There's a small distinction between Triton and Torch's implementations of silu
    (due to tl.sigmoid() vs torch.sigmoid()). The gated outputs can differ by as much as 3%.
    The bf16 output is accumulated with atomic adds, whose order changes the rounding.
    """
    atol = 2e-1 if dtype == torch.bfloat16 else 1e-1
    torch.testing.assert_close(triton_out, torch_out, atol=atol, rtol=1e-1)
