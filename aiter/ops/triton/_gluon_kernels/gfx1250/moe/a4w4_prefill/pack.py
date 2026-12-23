# SPDX-License-Identifier: MIT
"""Standalone Gluon input pack and FP32 W13 reference, Kimi TP4."""
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from .kernels import _kimi_roundup_fp4, _situ

@gluon.jit
def _pack(X, Q, S, M, D: gl.constexpr, SITU: gl.constexpr, NATIVE: gl.constexpr):
    BM: gl.constexpr = 4
    BN: gl.constexpr = 256
    IN: gl.constexpr = 512 if SITU else 256
    gl.static_assert(D % BN == 0)
    block: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    m = gl.program_id(0) * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, block))
    n = gl.program_id(1) * IN + gl.arange(0, IN, layout=gl.SliceLayout(0, block))
    src = gl.load(X + m[:, None] * (2 * D if SITU else D) + n[None, :],
                  mask=m[:, None] < M, other=0.0).to(gl.float32)
    if SITU:
        y = gl.convert_layout(_situ(src, 4.0, 25.0), block)
    else:
        y = src
    packed, scales = _kimi_roundup_fp4(y, BM, BN, NATIVE)
    pm = gl.program_id(0) * BM + gl.arange(0, BM)
    pn = gl.program_id(1) * (BN // 2) + gl.arange(0, BN // 2)
    gl.store(Q + pm[:, None] * (D // 2) + pn[None, :], packed, mask=pm[:, None] < M)
    sm = gl.program_id(0) * BM + gl.arange(0, BM)
    sn = gl.program_id(1) * (BN // 32) + gl.arange(0, BN // 32)
    gl.store(S + sm[:, None] * (D // 32) + sn[None, :], scales, mask=sm[:, None] < M)

def pack(x, *, situ=False, native=True):
    rows,width=x.shape
    assert x.is_cuda and x.is_contiguous() and rows>0 and rows*width < 2**31
    if situ:
        assert x.dtype==torch.float32 and width==1536
    else:
        assert x.dtype==torch.bfloat16 and width==3584
    d=width//2 if situ else width
    q=torch.empty((rows,d//2),device=x.device,dtype=torch.uint8)
    s=torch.empty((rows,d//32),device=x.device,dtype=torch.uint8)
    _pack[((rows+3)//4,d//256)](x,q,s,rows,d,situ,native,num_warps=4)
    return q,s
