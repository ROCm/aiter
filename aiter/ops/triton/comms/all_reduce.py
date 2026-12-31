import ctypes
from datetime import timedelta

import torch
import torch.distributed as dist
import triton

from aiter.ops.triton._gluon_kernels.gfx1250.comms.all_reduce import (
    _all_reduce_kernel,
    _all_reduce_rmsnorm_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.logger import AiterTritonLogger
from aiter.utility.dtypes import fp8_e8m0

_LOGGER = AiterTritonLogger()

_LINES = 64  # lines of a chunk: 2 for each lane of one wave
_MAXIT = 20_000_000  # poll limit, some seconds: a peer can still be compiling
_PROGRAMS = 2048  # receivers: more polling receivers can fill the GPU
_POOLS = {}  # the IPC pool of each inbox, by its address: the pool owns the inbox


def norm_waves(hidden: int) -> int:
    """The waves of an all_reduce_rmsnorm_per_token_quant program for rows of hidden
    values, 2 chunks a wave, or 0 if it does not support hidden. Hidden 6144 is 8
    waves, as the 8 waves of add_rmsnorm_quant_kernel<256, 24>, so that the results
    have the same bits.
    """
    waves = triton.next_power_of_2(triton.cdiv(hidden, 12 * _LINES))
    return waves if hidden > 0 and hidden % 8 == 0 and waves <= 32 else 0


def norm_fits(tokens: int, hidden: int, calls: torch.Tensor) -> bool:
    """Whether all_reduce_rmsnorm_per_token_quant takes tokens rows of hidden values
    on the inboxes of these calls: a row is whole chunks, its last one partial."""
    chunks = (calls.numel() - 1) // 2
    return (
        norm_waves(hidden) > 0
        and 0 < tokens * triton.cdiv(hidden, 6 * _LINES) <= chunks
    )


def all_reduce_init(group, max_bytes):
    """
    Allocates the inbox of this rank and maps the inboxes of the 4 ranks of
    ``group``, for tensors of at most ``max_bytes``. All ranks must call it.
    Needs ROCm 7.14 or later: the inboxes are shared with hipIpc.

    Returns:
        tuple: The inbox addresses of ranks 0 to 3, and the int32 call counters
        of this rank. calls[-1] counts the polls that timed out.
    """
    from aiter.dist.device_communicators.custom_all_reduce import (
        IPCBufferPool,
        _loaded_hip_runtime,
        _should_use_vmm,
    )

    assert (
        get_arch() in ("gfx1250", "gfx1250-strict") and dist.get_world_size(group) == 4
    )
    assert not _should_use_vmm(True), "needs ROCm 7.14 or later for hipIpc"
    # A chunk of 64 lines of 16 bytes and 2 call counters for each 512 bytes of x.
    chunks = triton.cdiv(max_bytes, 8 * _LINES)
    size = 2 * 4 * chunks * _LINES * 16  # 2 banks x 4 senders
    device = torch.device("cuda", torch.cuda.current_device())
    pool = IPCBufferPool(device, group)
    # Cached memory (hipMalloc): the polls are slower on uncached memory.
    inbox = pool.create("inbox", size, raw_cached=True)
    err = _loaded_hip_runtime().hipMemset(
        ctypes.c_void_p(inbox.data_ptr), 0, ctypes.c_size_t(size)
    )
    assert err == 0, f"hipMemset failed: {err}"  # 0 is never a tag
    torch.cuda.synchronize()
    inboxes = tuple(pool.open_peer_buffers("inbox"))
    _POOLS[inboxes[dist.get_rank(group)]] = pool
    calls = torch.zeros(2 * chunks + 1, dtype=torch.int32, device=device)
    return inboxes, calls


def all_reduce_free(group, inboxes):
    """Unmaps the peer inboxes and frees the inbox of this rank. All ranks must
    call it."""
    pool = _POOLS.pop(inboxes[dist.get_rank(group)])
    torch.cuda.synchronize()
    dist.barrier(group=group)
    pool.close_peer_buffers()
    dist.barrier(group=group)  # no peer uses the inbox of this rank now
    pool.close()


def _teardown_barrier(group, device):
    # As CustomAllreduce._sync_peers_before_free: skipped once the group is gone,
    # and nothing raises, so that the rest of a teardown runs. Rank 0 waits 60 s at
    # most; the other ranks wait for rank 0, up to the group's timeout.
    # torch.cuda.synchronize is not bounded: it can hang if a peer died in the
    # middle of a collective. The group must be gloo (cpu_group). Returns whether
    # the group is still there: then this rank entered the barrier, also when its
    # sync failed, so that the ranks stay in step for the next one.
    try:
        if not dist.is_initialized():
            return False
        dist.get_rank(group)  # raises once the group is destroyed
    except Exception as e:  # noqa: BLE001 - a teardown never raises
        _LOGGER.warning("Gluon all-reduce: no teardown barrier (%s)", e)
        return False
    try:
        torch.cuda.synchronize(device)
    except Exception as e:  # noqa: BLE001 - a teardown never raises
        _LOGGER.warning("Gluon all-reduce: no teardown sync (%s)", e)
    try:
        dist.monitored_barrier(group, timeout=timedelta(seconds=60))
    except Exception as e:  # noqa: BLE001 - a teardown never raises
        _LOGGER.warning("Gluon all-reduce: teardown barrier failed (%s)", e)
    return True


def all_reduce_close(group, inboxes):
    """
    all_reduce_free for a teardown, such as a communicator's destroy(): the
    barriers are monitored barriers (60 s on rank 0) and are skipped once ``group``
    is gone, nothing but freeing the inbox raises, and a peer inbox that does not
    unmap is logged. The inbox of this rank is freed in every case. All ranks
    should call it. A second call does nothing.

    Args:
        group: The group that ``all_reduce_init`` was given.
        inboxes: The inbox addresses that ``all_reduce_init`` returned.
    """
    pool = next((_POOLS.pop(a) for a in inboxes if a in _POOLS), None)
    if pool is None:
        return
    group_lives = _teardown_barrier(group, pool._device)
    try:
        pool.close_peer_buffers()
    except (OSError, RuntimeError) as e:
        _LOGGER.warning("Gluon all-reduce: a peer inbox is still mapped (%s)", e)
    if group_lives:
        _teardown_barrier(group, pool._device)  # no peer uses this rank's inbox now
    pool.close()


def all_reduce(x: torch.Tensor, group, inboxes, calls) -> torch.Tensor:
    """
    Returns the sum of the bf16 tensor x over the 4 ranks of ``group`` on gfx1250,
    with one kernel launch. All ranks get the same bits. All ranks must make the
    same calls in the same order. HIP graphs are supported.

    Args:
        x (torch.Tensor): Contiguous bf16, 16-byte aligned, a multiple of 4
            values and at most max_bytes.
        inboxes, calls: The result of ``all_reduce_init``. If a poll times out,
            the sum is wrong and calls[-1] is more than 0.
    """
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.numel() % 4 == 0
    chunks = (calls.numel() - 1) // 2
    n = x.numel()
    assert x.data_ptr() % 16 == 0 and n <= 6 * _LINES * chunks

    _LOGGER.info("ALL_REDUCE [gluon]: x=%s", x.shape)

    y = torch.empty_like(x)
    num_chunks = triton.cdiv(n, 6 * _LINES)  # 6 values a line
    programs = min(num_chunks, _PROGRAMS)
    _all_reduce_kernel[(num_chunks + programs,)](
        x,
        y,
        inboxes,
        calls,
        calls[-1:],
        n,
        programs,
        RANK=dist.get_rank(group),
        LINES=_LINES,
        SLOT=4 * _LINES * chunks,
        MAXIT=_MAXIT,
        num_warps=1,
    )
    return y


def all_reduce_rmsnorm_per_token_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    gemma: bool,
    quant: bool,
    group,
    inboxes,
    calls,
):
    """
    Returns RMSNorm(residual_out) and residual_out = all_reduce(x) + residual over
    the 4 ranks of ``group`` on gfx1250, with one kernel launch.
    For hidden 6144, the bits are those of ``all_reduce`` followed by
    ``aiter.add_rmsnorm`` (and with quant the per-token quant of
    ``aiter.get_hip_quant``), for finite values that are not fp32 subnormals; other
    sizes add the squares in another order. All ranks must make the same calls in
    the same order.
    HIP graphs are supported.

    Unlike ``all_reduce_rmsnorm_quant`` (a power-of-2 hidden, one scale for each 128
    values, inboxes for one hidden size), it takes any hidden in norm_waves, one
    scale a row, and the inboxes of ``all_reduce``.

    Args:
        x, residual (torch.Tensor): Contiguous bf16 (tokens, hidden) that
            norm_fits: hidden is a multiple of 8, at most 24576.
        weight (torch.Tensor): Contiguous bf16 (hidden,). With gemma, the norm uses
            1 + weight.
        eps (float): The epsilon of the norm. Each value compiles a kernel.
        quant (bool): Return out as per-token FP8 (float8_e4m3fn) and also its fp32
            scale of shape (tokens, 1). Else out is bf16.
        inboxes, calls: The result of ``all_reduce_init``, shared with ``all_reduce``.

    Returns:
        tuple: (out, residual_out), or (out, residual_out, scale) with quant. If a
        poll times out, the results are wrong and calls[-1] is more than 0.
    """
    tokens, hidden = x.shape
    assert norm_fits(tokens, hidden, calls)
    assert x.dtype == residual.dtype == weight.dtype == torch.bfloat16
    assert residual.shape == x.shape and weight.shape == (hidden,)
    assert x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()
    # The loads are 16-byte: a rank copies an operand that is not aligned, so that
    # every rank still takes this kernel.
    x, residual, weight = (
        t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, residual, weight)
    )
    waves = norm_waves(hidden)
    chunks = (calls.numel() - 1) // 2
    num_chunks = tokens * triton.cdiv(hidden, 6 * _LINES)  # whole chunks a row

    _LOGGER.info(
        "ALL_REDUCE_RMSNORM_PER_TOKEN_QUANT [gluon]: x=%s quant=%s", x.shape, quant
    )

    residual_out = torch.empty_like(x)
    if quant:
        out = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
        scale = torch.empty((tokens, 1), dtype=torch.float32, device=x.device)
    else:
        out = torch.empty_like(x)
        scale = residual_out  # not used without quant
    _all_reduce_rmsnorm_kernel[(triton.cdiv(num_chunks, waves) + tokens,)](
        x,
        residual_out,
        inboxes,
        calls,
        calls[-1:],
        tokens,
        residual,
        weight,
        out,
        scale,
        RANK=dist.get_rank(group),
        LINES=_LINES,
        SLOT=4 * _LINES * chunks,
        MAXIT=_MAXIT,
        QUANT=bool(quant),
        HIDDEN=hidden,
        GEMMA=bool(gemma),
        EPS=float(eps),
        num_warps=waves,
        # No fma: the HIP kernel rounds each square before it adds it.
        enable_fp_fusion=False,
    )
    if quant:
        return out, residual_out, scale
    return out, residual_out


def all_reduce_rmsnorm_mxfp8_quant(
    x, residual, weight, eps, gemma, group, inboxes, calls
):
    """
    all_reduce_rmsnorm_per_token_quant with out as E4M3 and a row-major group-32
    E8M0 scale of shape (tokens, hidden // 32): the bytes of its bf16 out through
    ``per_1x32_mx_quant_hip(quant_dtype=fp8, scale_type=fp8_e8m0)``. hidden is a
    multiple of 32. Returns (out, residual_out, scale).
    """
    tokens, hidden = x.shape
    assert hidden % 32 == 0 and norm_fits(tokens, hidden, calls)
    assert x.dtype == residual.dtype == weight.dtype == torch.bfloat16
    assert residual.shape == x.shape and weight.shape == (hidden,)
    assert x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()
    x, residual, weight = (
        t if t.data_ptr() % 16 == 0 else t.clone() for t in (x, residual, weight)
    )
    waves = norm_waves(hidden)
    chunks = (calls.numel() - 1) // 2
    num_chunks = tokens * triton.cdiv(hidden, 6 * _LINES)  # whole chunks a row

    _LOGGER.info("ALL_REDUCE_RMSNORM_MXFP8_QUANT [gluon]: x=%s", x.shape)

    residual_out = torch.empty_like(x)
    out = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=x.device)
    _all_reduce_rmsnorm_kernel[(triton.cdiv(num_chunks, waves) + tokens,)](
        x,
        residual_out,
        inboxes,
        calls,
        calls[-1:],
        tokens,
        residual,
        weight,
        out,
        scale,
        RANK=dist.get_rank(group),
        LINES=_LINES,
        SLOT=4 * _LINES * chunks,
        MAXIT=_MAXIT,
        QUANT=2,
        HIDDEN=hidden,
        GEMMA=bool(gemma),
        EPS=float(eps),
        num_warps=waves,
        enable_fp_fusion=False,
    )
    return out, residual_out, scale.view(fp8_e8m0)
