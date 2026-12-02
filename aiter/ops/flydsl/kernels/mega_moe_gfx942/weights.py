# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Weights of MegaMoEGfx942: the standard aiter a16w4 preshuffle -> the fd2 form the
kernels read, once per layer at load time (no rank communication).

Input, this rank's E experts of one layer:
  w1        [E, 2I, H/2]  fp4x2 / uint8, rows [gate (I); up (I)], preshuffled with
                          ``shuffle_weight_a16w4(w1, 16, False)``
  w2        [E, H, I/2]   fp4x2 / uint8, ``shuffle_weight_a16w4(w2, 16, False)``
  w*_scale  e8m0 per 1x32 K group, ``shuffle_scale_a16w4(s, E, False)``
Output, still four tensors (``prepare_weights``):
  w1, w2    the nibbles k0..k7 of each dword as bytes (k_j | k_{j+4} << 4), -0 -> +0
  w*_scale  per 32-K group min(channel max code - group code, 11) * 8, followed by the
            per-output-channel max e8m0 codes (int32 [E, 2I] / [E, H]; ``tail_exp``)
The kernels' FP8 operands are then exactly the input's MXFP4 values: a group within
2^11 of its output channel's largest scale decodes exactly, and the decode flushes a
group further below to 0, so such a group must hold only zeros (ValueError otherwise).
A NaN scale (0xFF) is refused as well: the fd2 form has no NaN.
"""

import torch


def _fast_decode(w_u8):
    """Preshuffled W bytes -> the fd2 nibble order: per dword the nibbles k0..k7 as bytes
    (k_j | k_{j+4} << 4), and -0 (0x8) -> +0."""
    b = w_u8.reshape(-1, 4)
    nib = torch.stack([b & 0xF, b >> 4], dim=-1).reshape(-1, 8)  # k0..k7
    nib.masked_fill_(nib == 8, 0)
    return (nib[:, :4] | (nib[:, 4:] << 4)).contiguous().view(-1)


def _predelta(w_u8, scale_u8):
    """-> (fd2 scales, int32 per-output-channel max e8m0 code ``max_code``) from the
    standard preshuffled W / e8m0 scale bytes: scale byte -> min(max_code - code, 11) * 8.
    The kernels decode a group with max_code - code > 11 to 0, so its W must be all zero
    (ValueError otherwise).

    W bytes are (N/16, K/128, klane 4, nlane 16, 16 B): 16 B = the 32-K group
    kg = k128*4 + klane of column n = n16*16 + nlane. Scale bytes are (N/32, K/256,
    klane 4, nlane 16, kpack 2, npack 2): column n32*32 + npack*16 + nlane, group
    k256*8 + kpack*4 + klane."""
    NT = w_u8.shape[0] * w_u8.shape[1]  # all experts' output channels
    K = w_u8.numel() * 2 // NT
    G = K // 32
    assert K % 256 == 0 and NT % 32 == 0 and scale_u8.numel() == NT * G
    s6 = scale_u8.reshape(NT // 32, K // 256, 4, 16, 2, 2)
    code = s6.permute(0, 5, 3, 1, 4, 2).reshape(NT, G).to(torch.int32)
    max_code = code.amax(-1, keepdim=True)
    diff = max_code - code
    d8 = (diff.clamp(max=11) * 8).to(torch.uint8)
    s = d8.view(NT // 32, 2, 16, K // 256, 2, 4).permute(0, 3, 5, 2, 4, 1)
    flushed = (diff > 11).view(NT // 16, 16, K // 128, 4).permute(0, 2, 3, 1)
    groups = w_u8.reshape(NT // 16, K // 128, 4, 16, 16)[flushed]
    lost = int((groups & 0x77).ne(0).any(-1).sum())  # nonzero FP4 magnitudes
    if lost:
        raise ValueError(
            f"{lost} 32-K groups hold nonzero weights more than 11 binades below their "
            "output channel's largest scale; the kernels' FP8 decode would flush them"
        )
    return s.contiguous().view(-1), max_code.view(-1)


def prepare_weights(w1, w1_scale, w2, w2_scale):
    """One layer's experts in the standard preshuffle -> ``(w1, w1_scale, w2, w2_scale)``
    in fd2 form (see the module docstring). w1 [E, 2I, H/2], w2 [E, H, I/2]."""
    E, n2, hk = w1.shape
    if w2.shape[0] != E or w2.shape[1] != hk * 2 or w2.shape[2] * 2 != n2 // 2:
        raise ValueError(f"w1 {tuple(w1.shape)} and w2 {tuple(w2.shape)} do not match")
    out = []
    for w, s in ((w1, w1_scale), (w2, w2_scale)):
        # The fd2 form is built where the kernels read it: on W's GPU.
        if w.device.type != "cuda" or s.device != w.device:
            raise ValueError(
                f"W on {w.device}, its scales on {s.device}: expected one GPU"
            )
        w_u8 = w.contiguous().view(torch.uint8)
        s_u8 = s.contiguous().view(torch.uint8).view(-1)
        rows, k = w_u8.shape[0] * w_u8.shape[1], w_u8.shape[2] * 2
        if rows % 32 or k % 256 or s_u8.numel() != rows * k // 32:
            raise ValueError(
                f"W {tuple(w.shape)} with {s_u8.numel()} scale bytes: expected N a "
                "multiple of 32, K of 256, and one e8m0 byte per 32 K values"
            )
        # e8m0 0xFF is NaN: the fd2 form has no NaN, so it would come out finite.
        if bool((s_u8 == 0xFF).any()):
            raise ValueError("an e8m0 scale is 0xFF (NaN): expected finite scales")
        s_u8, exp = _predelta(w_u8, s_u8)
        tail = exp.view(torch.uint8)
        out += [_fast_decode(w_u8).view(w_u8.shape), torch.cat([s_u8, tail])]
    return tuple(out)


def tail_exp(w, scale):
    """The int32 [E, N] per-channel exponents at the tail of the fd2 ``scale`` of ``w``."""
    experts, channels = w.shape[:2]
    tail = experts * channels * 4
    return scale.view(torch.uint8)[-tail:].view(torch.int32).view(experts, channels)
