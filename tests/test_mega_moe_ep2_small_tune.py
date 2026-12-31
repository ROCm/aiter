# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Config-table checks of the EP2 DeepSeek-V4.1-Flash small-input MegaMoE tune (no GPU, no torch).

- A8W4 decode buckets: g2_steal, g2_cut_last, head_uniform and num_dispatch_cu 32 on 16-64; buckets <= 8 and
  >= 128 keep the base tune.
- A4W4 does not take the A8W4 decode knobs (measured for A8W4 only).
- Every small-input config that sets g2_steal / g2_cut_last satisfies the kernel's asserts
  (mega_moe_small_m.py: no early_k, n_major 2, en_order bit 2, arrive, pair_gate or sh_g2_pre).
- No other layout sets g2_steal / g2_cut_last.

    python3 tests/test_mega_moe_ep2_small_tune.py   (or pytest)
"""

import importlib.util
import os

_CFG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "aiter",
    "ops",
    "flydsl",
    "kernels",
    "mega_moe",
    "mega_moe_config.py",
)


def _load():
    spec = importlib.util.spec_from_file_location("_mega_moe_config_under_test", _CFG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load()
EP2 = {"world_size": 2, "experts_per_rank": 192, "model_dim": 5120, "inter_dim": 2304}
SMALL_CAP = 256


def _small_buckets(cap):
    return [b for b in M.FUSED_TOKEN_BUCKETS if b <= cap]


def _ep2(bucket, quant):
    return M.select_fused_config(bucket, SMALL_CAP, quant=quant, **EP2)


def test_ep2_a8w4_decode_knobs():
    for b in _small_buckets(SMALL_CAP):
        c = _ep2(b, "a8w4")
        steal = 16 <= b <= 64
        assert c.gemm2_knobs.g2_steal == steal, b
        assert c.gemm2_knobs.g2_cut_last == steal, b
        assert c.gemm1_knobs.head_uniform == (b == 1 or steal), b
        assert c.gemm1.num_dispatch_cu == (32 if 16 <= b <= 64 else 96), b


def test_ep2_a4w4_keeps_its_tune():
    for b in _small_buckets(SMALL_CAP):
        c = _ep2(b, "a4w4")
        assert not c.gemm2_knobs.g2_steal and not c.gemm2_knobs.g2_cut_last, b
        assert c.gemm1.num_dispatch_cu == 96, b
        assert c.gemm1_knobs.head_uniform == (b == 1), b


def _assert_steal_ok(c, where):
    k1, k2 = c.gemm1_knobs, c.gemm2_knobs
    if k2.g2_steal or k2.g2_cut_last:
        assert k2.early_k == 0, where
        assert k1.n_major != 2, where
        assert not (k1.en_order & 2), where
        assert not (k1.arrive or k1.pair_gate or k1.sh_g2_pre), where


def test_steal_knobs_only_where_allowed():
    layouts = [getattr(M, n) for n in dir(M) if n.endswith("_LAYOUT")]
    for layout in layouts:
        world, epr, dim, inter = layout[:4]
        for quant in M.FUSED_QUANTS:
            for cap in (256, M.SMALL_M_MAX_MTPR):
                for b in _small_buckets(cap):
                    try:
                        c = M.select_fused_config(
                            b,
                            cap,
                            world_size=world,
                            experts_per_rank=epr,
                            model_dim=dim,
                            inter_dim=inter,
                            quant=quant,
                        )
                    except (ValueError, AssertionError, KeyError):
                        continue
                    where = (layout, quant, cap, b)
                    _assert_steal_ok(c, where)
                    if layout != M.V41_FLASH_EP2_LAYOUT or quant != "a8w4":
                        assert not c.gemm2_knobs.g2_steal, where
                        assert not c.gemm2_knobs.g2_cut_last, where


if __name__ == "__main__":
    test_ep2_a8w4_decode_knobs()
    test_ep2_a4w4_keeps_its_tune()
    test_steal_knobs_only_where_allowed()
    print("ok")
