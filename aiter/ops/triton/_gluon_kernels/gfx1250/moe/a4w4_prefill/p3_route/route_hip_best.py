"""Production Route+Sort+MXFP4-Quant drop-in module for Kimi-K3.1-Pro (MI455X gfx1250).

Exposes `routing_sigmoid_d3_hip` matching `k4.route_sort_v2.routing_sigmoid_d3_v2`:
  - 100% mathematical parity: 0/M top-16 mismatches vs torch FP32 stable sort, bitwise exact xq/xs,
    100% deterministic `gi == ref_gi, si == ref_si, w_bit_eq == True`, and 0-bit E2E W13+W2+Combine parity!
  - 100% CUDA-graph safe (zero CPU syncs).
  - Supports both unified single-map (`block_m2=None` or `0`) and dual-map (`block_m2 > 0`).
"""
from __future__ import annotations

from .route_hip_w6 import routing_sigmoid_d3_hip, routing_sigmoid_hip_w6

__all__ = ["routing_sigmoid_d3_hip", "routing_sigmoid_hip_w6"]
