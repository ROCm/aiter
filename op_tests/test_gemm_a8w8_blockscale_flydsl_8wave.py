# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gfx950 FlyDSL 8-wave blockscale GEMM: every tile, ScaleA layout, launch
ABI and epilogue the launch path picks, against a torch reference.

``test_gemm_a8w8_blockscale.py`` sweeps the model shapes; they reach only part
of the kernel variants. Here each case names the variant it must reach
(``_pick_8wave_tile`` and the compile arguments are asserted), runs it on the
first-call path and on the cached one, and repeats it with the tensor forms
the launch path accepts. The pick and the LDS capacity rules are also checked
without a GPU.
"""

import pytest
import torch

import aiter
from aiter.ops import gemm_op_a8w8 as gemm_mod
from aiter.ops.flydsl import gemm_a8w8_blockscale as wrapper
from aiter.ops.flydsl.gemm_tune import flydsl_gemm_a8w8_blockscale_common as common
from aiter.ops.shuffle import shuffle_weight

needs_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available() or gemm_mod.get_gfx() != "gfx950",
    reason="the FlyDSL 8-wave blockscale kernel runs on gfx950 only",
)

KERNEL = {
    ki.preshuffle_b: ki.name for ki in common.kernels_list.values() if ki.waves == 8
}
SENTINEL = 777.0
# Largest |error| over largest |reference|: BF16 rounding of a sum of K FP8
# products stays below 4e-3 on these shapes.
TOLERANCE = 1e-2

# (preshuffled B, M, N, K) -> (tile rows, tile columns, direct C store), one
# case per branch of the pick and per kernel path behind it.
PICKS = {
    # K == 256: 256x256 on a small grid, 128x256 from 64 workgroups, 192x256
    # from 1792
    (0, 100, 512, 256): (256, 256, False),
    (0, 900, 4104, 256): (128, 256, False),
    (1, 8200, 7184, 256): (192, 256, False),
    # at most 256 128-row workgroups: 128x256, and 128x128 while that fits too
    (0, 1000, 4104, 2048): (128, 256, False),
    (0, 257, 1032, 1280): (128, 128, False),  # K tiles % 4 == 2: ring tail
    (1, 257, 1040, 768): (128, 128, False),  # ring tail, preshuffled B
    (0, 1000, 1992, 6912): (128, 128, False),  # largest ScaleA block
    (0, 300, 520, 7424): (128, 128, False),  # ScaleA windows + ring tail
    (0, 1, 520, 7424): (128, 128, False),  # M == 1: column ScaleA
    (0, 1, 2824, 4096): (128, 128, False),  # M == 1 past the 256-row block
    # one row of tiles on a grid wider than 256 workgroups
    (0, 120, 65800, 1024): (128, 256, False),
    # three rounds of 128x256 instead of two of 256x256
    (0, 200, 65800, 4096): (128, 256, False),
    # 192x256 at equal rounds (N tail through the row store)
    (1, 3000, 2832, 1024): (192, 256, False),
    (0, 3000, 2824, 4096): (192, 256, False),  # tensor launch, ScaleA block
    (0, 3000, 2824, 7680): (192, 256, False),  # ScaleA transpose copy
    # 256x256 (M and N tails through the row store)
    (0, 5000, 5128, 1024): (256, 256, False),
    (1, 5000, 5136, 1024): (256, 256, False),
    (0, 5000, 5128, 3584): (256, 256, False),  # tensor launch, ScaleA copy
    # few rows or columns stored: direct store
    (1, 24, 1040, 512): (256, 256, True),
    (0, 1, 8192, 512): (256, 256, True),
    (1, 80, 528, 512): (256, 256, True),
    (1, 81, 512, 512): (256, 256, False),
    (1, 81, 528, 512): (256, 256, True),  # N tail: see below
    (1, 64000, 16, 768): (256, 256, True),
    (1, 33000, 96, 768): (192, 256, True),
    # a last column of tiles that is not full: direct store while the block
    # a workgroup stores is at most 256 x 96 elements ...
    (1, 127, 128, 512): (256, 256, True),
    (1, 192, 128, 512): (256, 256, True),
    (1, 193, 128, 512): (256, 256, False),
    (1, 128, 192, 512): (256, 256, True),
    (1, 129, 192, 512): (256, 256, False),
    (1, 5000, 160, 512): (256, 256, False),
    (1, 20000, 224, 512): (256, 256, False),
    (0, 33000, 128, 1024): (192, 256, False),
    # ... or twice that with N % 32 != 0 on at most 128 workgroups
    (0, 160, 248, 768): (256, 256, True),
    (1, 204, 240, 512): (256, 256, True),
    (1, 205, 240, 512): (256, 256, False),
    (1, 8000, 112, 256): (256, 256, True),
    (0, 5000, 152, 768): (256, 256, True),
    (0, 5000, 184, 512): (256, 256, True),
    (1, 20000, 176, 512): (256, 256, True),
    (0, 5000, 200, 512): (256, 256, False),
    (0, 32768, 152, 768): (256, 256, True),
    (0, 33000, 152, 1024): (192, 256, False),
    (0, 33000, 104, 1024): (192, 256, False),
    (1, 100, 368, 512): (256, 256, True),
    (0, 128, 8296, 768): (256, 256, True),
    (1, 96, 33008, 512): (256, 256, True),
    (1, 192, 368, 512): (256, 256, True),
    (1, 193, 368, 512): (256, 256, False),
    (0, 1000, 1000, 512): (256, 256, False),
    # on the boundary behind full columns: staged, as with full columns
    (1, 127, 256, 512): (256, 256, False),
    (1, 100, 384, 512): (256, 256, False),
    (1, 100, 288, 512): (256, 256, False),
}


@pytest.mark.parametrize("shape", PICKS, ids=lambda s: "ps{}-{}x{}x{}".format(*s))
def test_tile_pick(shape):
    ps, M, N, K = shape
    assert wrapper._pick_8wave_tile(M, N, K, bool(ps)) == PICKS[shape]


def test_tile_pick_invariants():
    for ps in (False, True):
        for K in (256, 512, 768, 1024, 2048, 4096, 7168):
            for N in (
                16,
                96,
                104,
                128,
                176,
                192,
                248,
                256,
                368,
                384,
                2048,
                7168,
                8296,
                66000,
            ):
                for M in (1, 32, 80, 81, 128, 129, 192, 193, 256, 257, 4096, 70000):
                    tile_m, tile_n, direct = wrapper._pick_8wave_tile(M, N, K, ps)
                    assert (tile_m, tile_n) in (
                        (256, 256),
                        (192, 256),
                        (128, 256),
                        (128, 128),
                    )
                    # the 192-row tile needs a second half; only the tiles
                    # with the staged store have a direct variant
                    assert tile_m != 192 or M > 128
                    assert not direct or tile_m > 128
                    grid = -(-M // tile_m) * -(-N // tile_n)
                    full = -(-M // 256) * -(-N // 256)
                    rounds = -(-grid // 256), -(-full // 256)
                    if K != 256:
                        # a sub-tile adds no round over the 256 compute
                        # units, but for three short ones instead of two
                        assert rounds[0] <= rounds[1] or (
                            rounds == (3, 2) and tile_m == 128 and K >= 4096
                        )
                    staged_tile = tile_m > 128
                    block = min(M, 256) * min(N, 256)
                    if M <= 80 or N <= 96:
                        # few rows or columns stored
                        assert direct is staged_tile
                    elif N % 32 == 0 and N >= 256:
                        # full columns, or a last one that ends on a 64-byte
                        # boundary behind them
                        assert not direct
                    else:
                        # twice the block with N % 32 != 0 on at most half
                        # of the 256 compute units
                        double = N % 32 != 0 and grid <= 128
                        limit = 256 * 96 * (2 if double else 1)
                        assert direct is (staged_tile and block <= limit)


def test_scale_a_lds_rules():
    for tile in ((256, 256), (192, 256), (128, 256), (128, 128)):
        max_k = common.SCALE_A_ROW_MAJOR_MAX_K[tile]
        assert common.scale_a_block_fits(max_k, *tile)
        assert not common.scale_a_block_fits(max_k + 256, *tile)
        for K in range(256, max_k + 1, 256):
            stride, size = common.scale_a_block(K, tile[0])
            # 16 rows of one LDS read land in 16 different banks
            assert stride >= K // 128 and stride % 4 == 2
            assert size % 512 == 0 and size >= tile[0] * stride
            assert (
                common.ab_lds_slots(*tile) * common.AB_SLOT_BYTES + size * 4
                <= common.LDS_BYTES
            )
    assert common.SCALE_A_ROW_MAJOR_MAX_K == {
        (256, 256): 3328,
        (192, 256): 7424,
        (128, 256): 15104,
        (128, 128): 6912,
    }
    tiles, stride, size = common.scale_a_window()
    assert tiles % 4 == 0 and tiles & (tiles - 1) == 0 and stride % 4 == 2
    assert (
        common.ab_lds_slots(128, 128) * common.AB_SLOT_BYTES + 2 * size * 4
        <= common.LDS_BYTES
    )


def make_inputs(ps, M, N, K):
    gen = torch.Generator(device="cpu").manual_seed(M * 31 + N * 7 + K + ps)
    x = (torch.randn(M, K, generator=gen) * 0.5).cuda().to(torch.float8_e4m3fn)
    w = (torch.randn(N, K, generator=gen) * 0.5).cuda().to(torch.float8_e4m3fn)
    x_scale = (torch.rand(M, K // 128, generator=gen) + 0.5).cuda()
    w_scale = (torch.rand((N + 127) // 128, K // 128, generator=gen) + 0.5).cuda()
    x_f = (x.float().view(M, K // 128, 128) * x_scale.view(M, K // 128, 1)).view(M, K)
    w_f = w.float() * w_scale.repeat_interleave(128, 0)[:N].repeat_interleave(128, 1)
    ref = x_f @ w_f.T
    if ps:
        # the bytes are column-major [K/128, M], shaped (M, K/128)
        w = shuffle_weight(w, layout=(16, 16)).contiguous()
        x_scale = x_scale.T.contiguous().view(M, K // 128)
    return x, w, x_scale, w_scale, ref


def launch(ps, x, w, x_scale, w_scale, dtype=torch.bfloat16):
    """Run the tuned-row entry into the middle of a sentinel buffer."""
    M, N = x.shape[0], w.shape[0]
    big = torch.full((M + 4, N), SENTINEL, dtype=dtype, device="cuda")
    out = big[2 : 2 + M]
    gemm_mod.gemm_a8w8_blockscale_flydsl(
        x, w, x_scale, w_scale, out, {"kernelName": KERNEL[bool(ps)]}, bool(ps)
    )
    torch.cuda.synchronize()
    assert bool((big[:2] == SENTINEL).all()), "wrote before the first row"
    assert bool((big[2 + M :] == SENTINEL).all()), "wrote past the last row"
    return out


def rel_err(out, ref):
    return ((out.float() - ref).abs().max() / ref.abs().max()).item()


@pytest.fixture
def compiled(monkeypatch):
    """The compile arguments after the output dtype of each launcher asked."""
    asked = []
    lazy = wrapper._compile_gemm.lazy

    def spy(*args):
        asked.append(args[5:])
        return lazy(*args)

    monkeypatch.setattr(wrapper._compile_gemm, "lazy", spy)
    return asked


@needs_gfx950
@pytest.mark.parametrize("shape", PICKS, ids=lambda s: "ps{}-{}x{}x{}".format(*s))
def test_matches_reference(shape, compiled):
    ps, M, N, K = shape
    x, w, x_scale, w_scale, ref = make_inputs(ps, M, N, K)
    tile_m, tile_n, direct = PICKS[shape]

    first = launch(ps, x, w, x_scale, w_scale)
    assert rel_err(first, ref) < TOLERANCE
    # the launcher is the variant this case stands for
    variant = compiled[-1] + (False, None, 256, 256, False, False)[len(compiled[-1]) :]
    assert variant[2:4] == (tile_m, tile_n) and variant[5] is direct
    ki = common.kernels_by_name[KERNEL[bool(ps)]]
    row_major = common.scale_a_row_major(ki, K, tile_m, tile_n)
    column = M == 1 and row_major and not common.scale_a_row_major(ki, K)
    assert variant[4] is column
    in_place = bool(ps) or (row_major and not column)
    key = (KERNEL[bool(ps)], N, K, torch.bfloat16, x.device, M)
    assert (key in wrapper._EIGHT_WAVE_LAUNCHES) is in_place

    def same(tag, *tensors):
        out = launch(ps, *tensors)
        assert torch.equal(out, first), f"{tag}: differs from the first launch"

    same("repeat", x, w, x_scale, w_scale)
    same("uint8", x.view(torch.uint8), w.view(torch.uint8), x_scale, w_scale)
    same("int8", x.view(torch.int8), w.view(torch.int8), x_scale, w_scale)
    same("flat x_scale", x, w, x_scale.reshape(-1), w_scale)
    x_strided = x.view(torch.uint8).repeat_interleave(2, 1)[:, ::2]
    assert not x_strided.is_contiguous()
    same("non-contiguous XQ", x_strided.view(torch.float8_e4m3fn), w, x_scale, w_scale)
    if ps:
        # sglang's (M, K/128) view with stride (1, M) of the [K/128, M] bytes
        strided = torch.as_strided(x_scale.view(K // 128, M), (M, K // 128), (1, M))
        same("strided x_scale", x, w, strided, w_scale)
    else:
        same(
            "non-contiguous x_scale",
            x,
            w,
            x_scale.repeat_interleave(2, 1)[:, ::2],
            w_scale,
        )
    same("repeat after refusals", x, w, x_scale, w_scale)

    # an Out view with a column stride: the gaps stay untouched
    wide = torch.full((M, 2 * N), SENTINEL, dtype=torch.bfloat16, device="cuda")
    gemm_mod.gemm_a8w8_blockscale_flydsl(
        x, w, x_scale, w_scale, wide[:, ::2], {"kernelName": KERNEL[bool(ps)]}, bool(ps)
    )
    torch.cuda.synchronize()
    assert torch.equal(wide[:, ::2], first)
    assert bool((wide[:, 1::2] == SENTINEL).all())

    # the cached path reads the tensors of the call, not those it first saw
    doubled = launch(ps, x, w, x_scale * 2.0, w_scale)
    assert rel_err(doubled, 2.0 * ref) < TOLERANCE


FP16_SHAPES = [
    (0, 257, 1032, 1280),  # 128x128, address launch
    (1, 3000, 2832, 1024),  # 192x256 row store, address launch
    (1, 24, 1040, 512),  # 256x256 direct store, address launch
    (0, 3000, 2824, 4096),  # 192x256, tensor launch
]


@needs_gfx950
@pytest.mark.parametrize("shape", FP16_SHAPES, ids=lambda s: "ps{}-{}x{}x{}".format(*s))
def test_fp16_output(shape):
    ps, M, N, K = shape
    x, w, x_scale, w_scale, ref = make_inputs(ps, M, N, K)
    first = launch(ps, x, w, x_scale, w_scale, torch.float16)
    assert rel_err(first, ref) < TOLERANCE
    again = launch(ps, x, w, x_scale, w_scale, torch.float16)
    assert torch.equal(again, first)
    # the BF16 launcher of the same shape is another kernel
    bf16 = launch(ps, x, w, x_scale, w_scale)
    assert rel_err(bf16, ref) < TOLERANCE
    assert torch.equal(launch(ps, x, w, x_scale, w_scale, torch.float16), first)


@needs_gfx950
def test_launch_cache_is_dropped_when_full(monkeypatch):
    monkeypatch.setattr(wrapper, "_EIGHT_WAVE_MAX_LAUNCHES", 2)
    wrapper._EIGHT_WAVE_LAUNCHES.clear()
    ps, N, K = 1, 528, 512
    outs = {}
    for M in (81, 82, 83, 81, 82, 83):
        x, w, x_scale, w_scale, ref = make_inputs(ps, M, N, K)
        out = launch(ps, x, w, x_scale, w_scale)
        assert rel_err(out, ref) < TOLERANCE
        assert len(wrapper._EIGHT_WAVE_LAUNCHES) <= 2
        assert torch.equal(outs.setdefault(M, out), out)


@needs_gfx950
def test_graph_replay_follows_inputs():
    ps, M, N, K = 1, 3000, 2832, 1024
    x, w, x_scale, w_scale, ref = make_inputs(ps, M, N, K)
    first = launch(ps, x, w, x_scale, w_scale)
    out = torch.zeros(M, N, dtype=torch.bfloat16, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        aiter.ops.gemm_op_a8w8.gemm_a8w8_blockscale_flydsl(
            x, w, x_scale, w_scale, out, {"kernelName": KERNEL[True]}, True
        )
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)
    x_scale.mul_(2.0)
    graph.replay()
    torch.cuda.synchronize()
    assert rel_err(out, 2.0 * ref) < TOLERANCE


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
