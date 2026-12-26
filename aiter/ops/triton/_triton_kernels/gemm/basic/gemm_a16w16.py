import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import (
    pid_grid,
    remap_xcd,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.gemm_config_utils import (
    compute_splitk_params,
    get_gemm_config,
)

# The finite maxima of torch.float16, torch.bfloat16 and torch.float32; this
# module stays torch-free.
_FP16_MAX = tl.constexpr(65504.0)
_BF16_MAX = tl.constexpr(3.3895313892515355e38)
_FP32_MAX = tl.constexpr(3.4028234663852886e38)

_REPR_KEYS = [
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "NUM_KSPLIT",
    "SPLITK_BLOCK_SIZE",
    "EVEN_K",
    "EVEN_MN",
    "cache_modifier",
    "activation",
    "use_activation",
    "ADD_BIAS",
    "SKIP_REDUCE",
    "ROUND_BEFORE_ACT",
]
_gemm_a16w16_repr = make_kernel_repr("_gemm_a16_w16_kernel", _REPR_KEYS)
_gemm_a16w16_load_b_nk_repr = make_kernel_repr(
    "_gemm_a16_w16_load_b_nk_kernel", [*_REPR_KEYS, "EVEN_N"]
)

_EVEN_HEURISTICS = {
    "EVEN_K": lambda args: (args["K"] % (args["SPLITK_BLOCK_SIZE"]) == 0)
    and (args["SPLITK_BLOCK_SIZE"] % args["BLOCK_SIZE_K"] == 0),
    "EVEN_MN": lambda args: (args["M"] % args["BLOCK_SIZE_M"] == 0)
    and (args["N"] % args["BLOCK_SIZE_N"] == 0),
}


@triton.jit
def _gemm_a16_w16_body(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
    cache_modifier: tl.constexpr,
    activation: tl.constexpr,
    use_activation: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    SKIP_REDUCE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    ROUND_BEFORE_ACT: tl.constexpr,
    LOAD_B_NK: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """The matmul C = A x B of the two kernels below.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)

    LOAD_B_NK loads the tile of B as [N, K], the order in which a row-major weight is
    stored, and transposes it in registers. This is faster for few rows of A against a
    large weight, where the read of B sets the run time. Only this mode reads EVEN_N, which
    says that BLOCK_SIZE_N divides N.
    """

    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_ck > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)

    # -----------------------------------------------------------
    # Map program ids `pid` to the block of C it should compute.
    # This is done in a grouped ordering to promote L2 data reuse.
    pid_unified = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_unified = remap_xcd(
        pid_unified, num_pid_m * num_pid_n * NUM_KSPLIT, NUM_XCDS=NUM_XCDS
    )
    pid_k = pid_unified % NUM_KSPLIT
    pid = pid_unified // NUM_KSPLIT

    if NUM_KSPLIT == 1:
        pid_m, pid_n = pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)
    else:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)
    tl.assume(pid_k >= 0)

    split_k_start = pid_k * SPLITK_BLOCK_SIZE
    if split_k_start < K:
        # Create pointers for first block of A and B input matrices
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        offs_k_split = split_k_start + offs_k
        if EVEN_MN:
            offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
            offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        else:
            offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
            offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N

        a_ptrs = a_ptr + (
            offs_am[:, None] * stride_am + offs_k_split[None, :] * stride_ak
        )
        b_ptrs = b_ptr + (
            offs_k_split[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        )

        if LOAD_B_NK:
            # The base is 64-bit: a row of a large B with padded rows can start past int32.
            offs_n = tl.arange(0, BLOCK_SIZE_N)
            b_tile_ptr = b_ptr + pid_n.to(tl.int64) * BLOCK_SIZE_N * stride_bn

        acc_dtype = tl.float32 if c_ptr.type.element_ty != tl.int8 else tl.int32
        if ADD_BIAS:
            if NUM_KSPLIT == 1 or (SKIP_REDUCE and pid_k == 0):
                accumulator = tl.load(bias_ptr + offs_bn).to(dtype=acc_dtype)
                accumulator = tl.broadcast_to(
                    accumulator[None, :], (BLOCK_SIZE_M, BLOCK_SIZE_N)
                )
            else:
                accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        else:
            accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)

        split_k_end = tl.minimum(split_k_start + SPLITK_BLOCK_SIZE, K)
        k_span = split_k_end - split_k_start
        num_k_iter = tl.cdiv(k_span, BLOCK_SIZE_K)

        for k in range(num_k_iter):
            # Load the next block of A and B, generate a mask by checking the K dimension.
            # If it is out of bounds, set it to 0.
            if LOAD_B_NK:
                # New offsets in each step are faster here than pointers that advance.
                offs_ks = offs_k_split + k * BLOCK_SIZE_K
                k_mask = offs_k[None, :] < k_span - k * BLOCK_SIZE_K
                a_ptrs_k = a_ptr + (
                    offs_am[:, None] * stride_am + offs_ks[None, :] * stride_ak
                )
                b_ptrs_nk = b_tile_ptr + (
                    offs_n[:, None] * stride_bn + offs_ks[None, :] * stride_bk
                )
                if EVEN_K:
                    a = tl.load(a_ptrs_k)
                else:
                    a = tl.load(a_ptrs_k, mask=k_mask, other=0.0)
                if EVEN_K and EVEN_N:
                    b = tl.load(b_ptrs_nk, cache_modifier=cache_modifier)
                else:
                    b = tl.load(
                        b_ptrs_nk,
                        mask=k_mask & (offs_n[:, None] < N - pid_n * BLOCK_SIZE_N),
                        other=0.0,
                        cache_modifier=cache_modifier,
                    )
                b = tl.trans(b)
            elif EVEN_K:
                a = tl.load(a_ptrs)
                b = tl.load(b_ptrs, cache_modifier=cache_modifier)
            else:
                a = tl.load(
                    a_ptrs, mask=offs_k[None, :] < k_span - k * BLOCK_SIZE_K, other=0.0
                )
                b = tl.load(
                    b_ptrs,
                    mask=offs_k[:, None] < k_span - k * BLOCK_SIZE_K,
                    other=0.0,
                    cache_modifier=cache_modifier,
                )
            accumulator = tl.dot(a, b, acc=accumulator)
            if not LOAD_B_NK:
                # Advance the ptrs to the next K block.
                a_ptrs += BLOCK_SIZE_K * stride_ak
                b_ptrs += BLOCK_SIZE_K * stride_bk

        if use_activation and NUM_KSPLIT == 1:
            # Cast to the 16-bit output type to reduce the gfx1151 epilogue spills.
            # Bound only finite values below the type minimum; -inf still gives NaN.
            if ROUND_BEFORE_ACT and (
                c_ptr.type.element_ty == tl.float16
                or c_ptr.type.element_ty == tl.bfloat16
            ):
                min_finite: tl.constexpr = (
                    -_FP16_MAX if c_ptr.type.element_ty == tl.float16 else -_BF16_MAX
                )
                accumulator = tl.where(
                    (accumulator < min_finite) & (accumulator >= -_FP32_MAX),
                    min_finite,
                    accumulator,
                )
                accumulator = accumulator.to(c_ptr.type.element_ty).to(tl.float32)
            accumulator = activation(accumulator)

        # Write back the block of the output matrix C with masks.
        c = accumulator.to(c_ptr.type.element_ty)
        offs_cm = pid_m.to(tl.int64) * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n.to(tl.int64) * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = (
            c_ptr
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
            + pid_k.to(tl.int64) * stride_ck
        )
        if EVEN_MN:
            tl.store(c_ptrs, c)
        elif LOAD_B_NK and EVEN_N:
            tl.store(c_ptrs, c, mask=offs_cm[:, None] < M)
        else:
            c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
            tl.store(c_ptrs, c, mask=c_mask)


@triton.heuristics(_EVEN_HEURISTICS)
@triton.jit(
    repr=_gemm_a16w16_repr,
    do_not_specialize=["M", "N"],
)
def _gemm_a16_w16_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
    cache_modifier: tl.constexpr,
    activation: tl.constexpr,
    use_activation: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    SKIP_REDUCE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    ROUND_BEFORE_ACT: tl.constexpr,
):
    """Kernel for computing the matmul C = A x B.
    A has shape (M, K), B has shape (K, N) and C has shape (M, N)
    """
    _gemm_a16_w16_body(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_ck,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        NUM_KSPLIT=NUM_KSPLIT,
        SPLITK_BLOCK_SIZE=SPLITK_BLOCK_SIZE,
        EVEN_K=EVEN_K,
        EVEN_MN=EVEN_MN,
        cache_modifier=cache_modifier,
        activation=activation,
        use_activation=use_activation,
        ADD_BIAS=ADD_BIAS,
        SKIP_REDUCE=SKIP_REDUCE,
        NUM_XCDS=NUM_XCDS,
        ROUND_BEFORE_ACT=ROUND_BEFORE_ACT,
        LOAD_B_NK=False,
        EVEN_N=False,
    )


@triton.heuristics(_EVEN_HEURISTICS)
@triton.jit(
    repr=_gemm_a16w16_load_b_nk_repr,
    do_not_specialize=["M", "N"],
)
def _gemm_a16_w16_load_b_nk_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_ck,
    stride_cm,
    stride_cn,
    # Meta-parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_KSPLIT: tl.constexpr,
    SPLITK_BLOCK_SIZE: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_MN: tl.constexpr,
    cache_modifier: tl.constexpr,
    activation: tl.constexpr,
    use_activation: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    SKIP_REDUCE: tl.constexpr,
    NUM_XCDS: tl.constexpr,
    ROUND_BEFORE_ACT: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """_gemm_a16_w16_kernel with LOAD_B_NK. It is a separate kernel because each parameter
    of a kernel costs host time at each launch, even one that is off.
    """
    _gemm_a16_w16_body(
        a_ptr,
        b_ptr,
        bias_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_ck,
        stride_cm,
        stride_cn,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_K=BLOCK_SIZE_K,
        GROUP_SIZE_M=GROUP_SIZE_M,
        NUM_KSPLIT=NUM_KSPLIT,
        SPLITK_BLOCK_SIZE=SPLITK_BLOCK_SIZE,
        EVEN_K=EVEN_K,
        EVEN_MN=EVEN_MN,
        cache_modifier=cache_modifier,
        activation=activation,
        use_activation=use_activation,
        ADD_BIAS=ADD_BIAS,
        SKIP_REDUCE=SKIP_REDUCE,
        NUM_XCDS=NUM_XCDS,
        ROUND_BEFORE_ACT=ROUND_BEFORE_ACT,
        LOAD_B_NK=True,
        EVEN_N=EVEN_N,
    )


def _get_config(
    M: int,
    N: int,
    K: int,
):
    config, is_tuned = get_gemm_config("GEMM-A16W16", M, N, K, backend="triton")
    return compute_splitk_params(config, K), is_tuned
