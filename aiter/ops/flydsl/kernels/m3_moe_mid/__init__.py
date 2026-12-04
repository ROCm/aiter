# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3.1 TP4 MoE kernels for 449-512 rows (``aiter.ops.flydsl.fused_moe_m3_mid``): the split-K router GEMM,
the top-4 with the MXFP4 + MXFP8 input quant, the routing sort with the sorted scale tiles, and the persistent launch
of the routed MXFP4 GEMM1 + GEMM2 with the MXFP8 shared expert.

Ported from amd-kernels (``moe/mxfp4_h6144_i768_e128_top4``, Apache-2.0, "Copyright contributors to the amd-kernels
project"); files keep their upstream headers. Changes: imports point at aiter (``buffer_ops``), compiled handles are
kept per device (``common/launch.py``), GEMM1 reads the routed W13 in place in aiter's GGUU (16, 16) preshuffle
(``w13_gguu``), and only the hosts and variants of these rows are kept.
"""
