import pytest
import torch

from aiter.ops.triton.attention.hstu_attention import (
    _AttentionFunction,
)
from op_tests.triton_tests.utils.hstu_attention_ref import (
    torch_hstu_attention,
)


def switch_to_contiguous_if_needed(x: torch.Tensor) -> torch.Tensor:
    if not torch.jit.is_scripting() and torch.compiler.is_compiling():
        # Tell Dynamo this data-dependent value is in the range (0, 10**9)
        torch._check(x.size(0) > 0)
        torch._check(x.size(0) < 10**9)
    if x.stride(-1) == 1:
        return x
    return x.contiguous()


# generate inputs
def generate_sparse_seq_len(
    size: int,
    max_seq_len: int,
    sparsity: float,
    device: torch.device,
) -> torch.Tensor:
    torch.manual_seed(1)  # for reproducibility

    if sparsity == 0.0:
        return torch.zeros(size=(size,), device=device, dtype=torch.int)
    elif sparsity == 1.0:
        return torch.ones(size=(size,), device=device, dtype=torch.int) * max_seq_len
    elif sparsity >= 0.5:
        min_seq_len: int = int((2 * sparsity - 1.0) * max_seq_len)
        max_seq_len: int = max_seq_len  # noqa: PLW0127
    else:
        min_seq_len: int = 0
        max_seq_len: int = int(2 * sparsity * max_seq_len)

    return torch.randint(
        low=min_seq_len,
        high=max_seq_len,
        size=(size,),
        device=device,
        dtype=torch.int,
    )


def apply_SL(
    lengths: torch.Tensor,
    alpha: float,
    max_seq_len: int,
) -> torch.Tensor:
    threshold = int(max_seq_len ** (alpha / 2.0))
    no_sample_prob = (max_seq_len**alpha) / torch.pow(lengths, 2).to(torch.float32)
    users_to_sample = torch.logical_and(
        lengths > threshold,
        torch.rand_like(no_sample_prob) < 1 - no_sample_prob,
    )
    lengths = torch.where(users_to_sample, threshold, lengths)
    return lengths


def sanity_check_attention(
    max_seq_len: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    invalid_attn_mask_type: str,
    dropout_pr: float,
    seq2_offsets: torch.Tensor | None = None,
    attn_bias: torch.Tensor | None = None,
    max_attn_len: int | None = None,
    contextual_seq_len: int = 0,
) -> None:
    _, H, _ = q.shape
    torch._assert(max_seq_len > 0, "max_seq_len must be larger than 0")
    torch._assert(q.dim() == 3, "q must be 3-D")
    torch._assert(k.shape == q.shape, "k must be the same shape as q")
    torch._assert(v.dim() == 3, "v must be 3-D")
    torch._assert(v.shape[0] == q.shape[0], "wrong v shape[0]")
    torch._assert(v.shape[1] == H, "wrong v shape[1]")
    if attn_bias is not None:
        assert seq2_offsets is not None
        torch._assert(attn_bias.dim() == 1, "attn_bias must be 1-D")
        torch._assert(
            seq2_offsets is not None,
            "must have seq2_offsets when using attn_bias",
        )
        torch._assert(seq2_offsets.dim() == 1, "seq2_offsets must be 1-D")
    if max_attn_len is not None:
        torch._assert(max_attn_len > 0, "max_attn_len must be larger than 0")
    if invalid_attn_mask_type != "lower_triangular":
        torch._assert(
            contextual_seq_len == 0,
            "user context mask not supported on non-lower triangular mask",
        )
    torch._assert(q.is_cuda, "q must be CUDA tensor")
    torch._assert(k.is_cuda, "k must be CUDA tensor")
    torch._assert(v.is_cuda, "v must be CUDA tensor")
    torch._assert(seq_offsets.is_cuda, "seq_offsets must be CUDA tensor")
    if attn_bias is not None:
        torch._assert(attn_bias.is_cuda, "attn_bias must be CUDA tensor")
        assert seq2_offsets is not None
        torch._assert(seq2_offsets.is_cuda, "seq2_offsets must be CUDA tensor")
    torch._assert(dropout_pr < 1e-6, "dropout for triton path not implemented")


# calculate flops of the hstu attention
# lower trigualar mask, so no need to multiple by 2
# for flops calculation
def get_flops(seq_offsets: torch.Tensor, heads: int, attn_dim: int, hidden_dim: int):
    total_flops = 0.0
    seq_num = seq_offsets.shape[0] - 1
    for i in range(seq_num):
        len = seq_offsets[i + 1] - seq_offsets[i]
        flops = len * len * (attn_dim + hidden_dim) * heads
        total_flops += flops

    return total_flops


def get_bytes(
    seq_offsets: torch.Tensor,
    heads: int,
    attn_dim: int,
    hidden_dim: int,
    elem_size: int,
):

    seq_num = seq_offsets.shape[0] - 1
    total_bytes = 0
    for i in range(seq_num):
        len = seq_offsets[i + 1] - seq_offsets[i]
        bytes = len * (attn_dim + len + hidden_dim) * heads * elem_size
        total_bytes += bytes

    return total_bytes


@pytest.mark.parametrize(
    "batch_size, max_seq_len, sparsity", [(512, 3072, 0.366), (512, 512, 0.97)]
)
def test_hstu_attention(
    batch_size: int,
    max_seq_len: int,  # for repro
    sparsity: float,  # for repro
):
    torch.cuda.empty_cache()  # Helps avoid hangs in large tests

    dropout_pr = 0.0
    heads: int = 4
    attn_dim: int = 128
    hidden_dim: int = 128
    target_size: int = 20
    sl_alpha: float = 2.0

    # In prod, BF16 is used by HSTU attention
    dtype = torch.bfloat16
    invalid_attn_mask_type = "lower_triangular"
    causal = True
    alpha = 1.0 / attn_dim * 10000

    # generate inputs
    torch.manual_seed(1001)  # for reproducibility
    lengths = generate_sparse_seq_len(
        size=batch_size,
        max_seq_len=max_seq_len,
        sparsity=sparsity,
        device=torch.device("cuda"),
    )
    lengths = apply_SL(lengths, sl_alpha, max_seq_len=max_seq_len)
    num_targets = torch.randint(
        1,
        target_size + 1,
        (batch_size,),
        device=lengths.device,
        dtype=lengths.dtype,
    )
    num_targets = torch.where(num_targets > lengths, lengths, num_targets)
    seq_offsets = torch.zeros(
        (batch_size + 1,), dtype=torch.int64, device=torch.device("cuda")
    )
    seq_offsets[1:] = torch.cumsum(lengths, dim=0)
    L = int(seq_offsets[-1].item())
    x = torch.empty(
        (L, heads, attn_dim * 2 + hidden_dim),
        dtype=dtype,
        device=torch.device("cuda"),
    ).uniform_(-0.01, 0.01)
    q, k, v = torch.split(x, [attn_dim, attn_dim, hidden_dim], dim=-1)

    q = switch_to_contiguous_if_needed(q)
    k = switch_to_contiguous_if_needed(k)
    v = switch_to_contiguous_if_needed(v)

    sanity_check_attention(
        max_seq_len=max_seq_len,
        q=q,
        k=k,
        v=v,
        seq_offsets=seq_offsets,
        invalid_attn_mask_type=invalid_attn_mask_type,
        dropout_pr=dropout_pr,
        attn_bias=None,
        max_attn_len=None,
        contextual_seq_len=0,
    )

    def triton_attn():
        return _AttentionFunction.apply(
            max_seq_len,
            alpha,
            q,
            k,
            v,
            seq_offsets,
            causal,
            num_targets,
            0,  # max_attn_len,
            0,  # contextual_seq_len
            True,  # sort_by_length,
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
            max_attn_len=0,
            contextual_seq_len=0,
            min_full_attn_seq_len=0,
        )

    out = triton_attn() * max_seq_len
    out_ref = torch_attn() * max_seq_len
    torch.testing.assert_close(out, out_ref, atol=1e-3, rtol=0)


def _make_jagged(Z, N, H, DimQ, DimV, dtype, seed=0):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    lengths = torch.randint(1, N + 1, (Z,), device=dev, dtype=torch.int32)
    seq_offsets = torch.zeros(Z + 1, dtype=torch.int64, device=dev)
    seq_offsets[1:] = torch.cumsum(lengths, 0)
    L = int(seq_offsets[-1])
    q = torch.empty(L, H, DimQ, dtype=dtype, device=dev).uniform_(-1, 1)
    k = torch.empty(L, H, DimQ, dtype=dtype, device=dev).uniform_(-1, 1)
    v = torch.empty(L, H, DimV, dtype=dtype, device=dev).uniform_(-1, 1)
    return lengths, seq_offsets, q, k, v


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize(
    "causal, has_targets, contextual_seq_len, max_attn_len",
    [
        (True, False, 0, 0),
        (True, True, 0, 0),
        (True, True, 5, 40),
        (False, False, 0, 0),
        (False, False, 0, 40),
    ],
)
def test_hstu_attention_masks_and_dtypes(
    dtype, head_dim, causal, has_targets, contextual_seq_len, max_attn_len
):
    Z, N, H = 5, 200, 2
    alpha = 0.1
    lengths, seq_offsets, q, k, v = _make_jagged(Z, N, H, head_dim, head_dim, dtype)
    num_targets = None
    if has_targets:
        num_targets = torch.clamp(
            torch.randint(1, 8, (Z,), device=lengths.device, dtype=torch.int32),
            max=lengths,
        )

    out = _AttentionFunction.apply(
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
        True,
    )
    out_ref = torch_hstu_attention(
        N,
        alpha,
        q.float(),
        k.float(),
        v.float(),
        seq_offsets,
        causal,
        dropout_pr=0.0,
        training=False,
        num_targets=num_targets,
        max_attn_len=max_attn_len,
        contextual_seq_len=contextual_seq_len,
        min_full_attn_seq_len=0,
    )
    scale = out_ref.abs().max().item()
    err = (out.float() - out_ref).abs().max().item()
    assert err <= 2e-2 * max(scale, 1.0)


@pytest.fixture
def gfx1250(monkeypatch):
    from aiter.ops.triton.attention import hstu_attention as mod

    monkeypatch.setattr(mod, "get_arch", lambda: "gfx1250")
    monkeypatch.delenv("AITER_HSTU_FWD_GLUON", raising=False)
    return mod


def _qkv(dtype=torch.bfloat16, dq=128, dv=128):
    _, _, q, k, v = _make_jagged(2, 16, 4, dq, dv, dtype)
    return q, k, v


def test_gluon_dispatch_supported(gfx1250):
    q, k, v = _qkv()
    assert gfx1250._use_gluon_fwd(q, k, v, None)


def test_gluon_dispatch_other_arch(gfx1250, monkeypatch):
    q, k, v = _qkv()
    for arch in ("gfx942", "gfx950", "gfx1250-strict"):
        monkeypatch.setattr(gfx1250, "get_arch", lambda arch=arch: arch)
        assert not gfx1250._use_gluon_fwd(q, k, v, None)


def test_gluon_dispatch_config_and_env_fallback(gfx1250, monkeypatch):
    q, k, v = _qkv()
    assert not gfx1250._use_gluon_fwd(q, k, v, {"BLOCK_M": 64, "BLOCK_N": 64})
    monkeypatch.setenv("AITER_HSTU_FWD_GLUON", "0")
    assert not gfx1250._use_gluon_fwd(q, k, v, None)


def test_gluon_dispatch_unsupported_inputs(gfx1250):
    q, k, v = _qkv(torch.float32)
    assert not gfx1250._use_gluon_fwd(q, k, v, None)
    q, k, v = _qkv(dq=48, dv=48)
    assert not gfx1250._use_gluon_fwd(q, k, v, None)
    q, k, v = _qkv(dq=1024, dv=1024)
    assert not gfx1250._use_gluon_fwd(q, k, v, None)


def test_gluon_dispatch_misaligned_kv(gfx1250):
    # Odd row pitch, and a one-element base offset, both break 16B TDM alignment.
    q, k, v = _qkv()
    buf = torch.empty(q.shape[0], q.shape[1], 129, dtype=q.dtype, device=q.device)
    assert not gfx1250._use_gluon_fwd(q, buf[..., :128], v, None)
    flat = torch.empty(k.numel() + 1, dtype=k.dtype, device=k.device)
    shifted = flat[1:].view_as(k)
    assert not gfx1250._use_gluon_fwd(q, shifted, v, None)
