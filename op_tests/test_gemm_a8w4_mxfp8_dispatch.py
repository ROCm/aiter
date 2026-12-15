# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gemm_a8w4_mxfp8's and gemm_a4w8_mxfp8's gfx950 dispatch without a GPU: which kernel a (monkeypatched) tuned
table, a padded M, an unrunnable row or a miss sends the public op to, the launch
parameters that reach the FlyDSL GEMM, and the calls it rejects. The FlyDSL launch is
recorded instead of run, and the tensors live on the CPU; the shipped CSVs are not read.
GPU numerics: op_tests/test_gemm_a8w4_mxscale_preshuffle.py."""

import pytest
import torch

import aiter.ops.flydsl.mxscale_preshuffle_kernels as mk
import aiter.ops.gemm_op_a8w4 as op
from aiter import dtypes
from aiter.ops.flydsl.gemm_tune import flydsl_gemm_mxscale_preshuffle_common as cat
from aiter.ops.shuffle import shuffle_scale, shuffle_weight

ROW = "flydsl_mxpsh_32x64x128_F8_F4_B16_w0_x0_sk1"
# A split K = 2304 does not divide into: the row cannot run (5120, 2304).
UNRUNNABLE = "flydsl_mxpsh_32x512x256_F8_F4_B16_w0_x0_sk7"


def _padded_m(m, n, k, gl):
    """A stand-in for the C++ get_padded_m: 32 rows at level 0, 64 at level 1."""
    step = 32 if gl == 0 else 64
    return -(-m // step) * step


A4W8_ROW = "flydsl_mxpsh_64x64x256_F4_F8_B16_w0_x0_sk1"


def _install(monkeypatch, combo=None):
    """gfx950 with 256 CUs, injected a8w4 / a4w8 tuned tables, and launches recorded
    as (tile_m, tile_n, tile_k, waves_per_eu, xcd_swizzle, split_k, Out, a_dtype,
    b_dtype, A, a_scale); ``combo`` (A, B dtypes), when given, is the only one
    allowed to launch."""
    table = {
        ("gfx950", 256, 32, 4608, 5120): {"libtype": "flydsl", "kernelName": ROW},
        ("gfx950", 256, 32, 5120, 2304): {
            "libtype": "flydsl",
            "kernelName": UNRUNNABLE,
        },
        ("gfx950", 256, 32, 1536, 5120): {"libtype": "asm", "kernelName": ROW},
    }
    a4w8_table = {
        ("gfx950", 256, 64, 4608, 5120): {"libtype": "flydsl", "kernelName": A4W8_ROW},
    }
    launches = []

    def launch(A, B, a_scale, b_scale, Out, **kw):
        if combo is not None:
            assert (kw["a_dtype"], kw["b_dtype"]) == combo
        assert kw["a_scale_layout"] == kw["b_scale_layout"] == "mfma_tile"
        launches.append(
            tuple(
                kw[f]
                for f in (
                    "tile_m",
                    "tile_n",
                    "tile_k",
                    "waves_per_eu",
                    "xcd_swizzle",
                    "split_k",
                )
            )
            + (Out, kw["a_dtype"], kw["b_dtype"], A, a_scale)
        )
        return Out

    def load(tuned_file):
        return a4w8_table if "a4w8" in str(tuned_file) else table

    monkeypatch.setattr(op, "get_gfx_runtime", lambda: "gfx950")
    monkeypatch.setattr(op, "get_cu_num", lambda: 256)
    monkeypatch.setattr(op, "get_padded_m", _padded_m)
    monkeypatch.setattr(op, "warm_up_tuned_shape", lambda *a, **kw: True)
    monkeypatch.setattr(op, "_load_mxscale_tuned", load)
    monkeypatch.setattr(mk, "flydsl_mxscale_preshuffle_gemm", launch)
    op._a8w4_mxscale_kernel_name_gfx950.cache_clear()
    op._a4w8_mxscale_kernel_name_gfx950.cache_clear()
    return launches


@pytest.fixture
def a8w4(monkeypatch):
    """``_install`` for a8w4 launches only."""
    yield _install(monkeypatch, ("fp8", "fp4"))
    op._a8w4_mxscale_kernel_name_gfx950.cache_clear()


@pytest.fixture
def mx(monkeypatch):
    """``_install`` for a8w4 and a4w8 launches."""
    yield _install(monkeypatch)
    op._a8w4_mxscale_kernel_name_gfx950.cache_clear()
    op._a4w8_mxscale_kernel_name_gfx950.cache_clear()


def _operands(m, n, k):
    """Row-major fp8 A, fp4 B and the shuffle_scale'd scale buffers (rows to 256)."""
    cols = -(-k // 256) * 8
    return (
        torch.empty(m, k, dtype=torch.float8_e4m3fn),
        torch.empty(n, k // 2, dtype=torch.uint8),
        torch.empty(-(-m // 256) * 256, cols, dtype=torch.uint8),
        torch.empty(-(-n // 256) * 256, cols, dtype=torch.uint8),
    )


def _params(name, m, n, k):
    return mk.a8w4_launch_params(name, m, n, k)


def test_exact_m_row_runs(a8w4):
    out = op.gemm_a8w4_mxfp8(*_operands(32, 4608, 5120))
    assert a8w4[-1][:6] == _params(ROW, 32, 4608, 5120)
    assert out.shape == (32, 4608) and out.dtype == dtypes.bf16


def test_padded_m_row_runs(a8w4):
    op.gemm_a8w4_mxfp8(*_operands(20, 4608, 5120))
    assert a8w4[-1][:6] == _params(ROW, 20, 4608, 5120)


@pytest.mark.parametrize("m,n,k", [(32, 5120, 2304), (32, 1536, 5120), (1, 4096, 512)])
def test_unusable_or_missing_row_runs_the_heuristic(a8w4, m, n, k):
    """A row that cannot run the shape, a non-FlyDSL row, and no row at all."""
    op.gemm_a8w4_mxfp8(*_operands(m, n, k))
    want = mk.pick_a8w4_kernel_name_gfx950(m, n, k)
    assert want is not None and a8w4[-1][:6] == _params(want, m, n, k)


def test_explicit_kernel_name_bypasses_the_table(a8w4):
    name = "flydsl_mxpsh_64x128x256_F8_F4_B16_w0_x0_sk1"
    op.gemm_a8w4_mxfp8(*_operands(32, 4608, 5120), kernelName=name)
    assert a8w4[-1][:6] == _params(name, 32, 4608, 5120)


def test_splitk_must_agree_with_the_kernel_name(a8w4):
    args = _operands(32, 4608, 5120)
    op.gemm_a8w4_mxfp8(*args, splitk=1)
    with pytest.raises(ValueError, match="disagrees"):
        op.gemm_a8w4_mxfp8(*args, splitk=2)


def test_out_and_dtype(a8w4):
    args = _operands(32, 4608, 5120)
    out = torch.empty(32, 4608, dtype=dtypes.fp16)
    assert op.gemm_a8w4_mxfp8(*args, out=out) is out
    assert a8w4[-1][6] is out
    assert op.gemm_a8w4_mxfp8(*args, dtype=dtypes.fp16).dtype == dtypes.fp16
    empty = torch.empty(0, 4608, dtype=dtypes.bf16)
    assert op.gemm_a8w4_mxfp8(*_operands(0, 4608, 5120), out=empty) is empty


@pytest.mark.parametrize(
    "m,n,k,kw,exc,match",
    [
        (32, 4608, 5120, {"a_preshuffle": True}, NotImplementedError, "row-major A"),
        (32, 4624, 5120, {}, NotImplementedError, "N % 32"),
        (32, 4608, 5120, {"dtype": torch.float32}, NotImplementedError, "dtype"),
        (
            32,
            4608,
            5120,
            {"out": torch.empty(16, 4608, dtype=dtypes.bf16)},
            ValueError,
            "out must be",
        ),
        (
            32,
            4608,
            5120,
            {"kernelName": "flydsl_mxpsh_32x64x128_F8_F8_B16_w0_x0_sk1"},
            ValueError,
            "not an a8w4",
        ),
    ],
)
def test_rejected_calls(a8w4, m, n, k, kw, exc, match):
    with pytest.raises(exc, match=match):
        op.gemm_a8w4_mxfp8(*_operands(m, n, k), **kw)
    assert not a8w4


def test_short_scale_buffer_is_rejected(a8w4):
    a, b, sa, sb = _operands(32, 4608, 5120)
    with pytest.raises(ValueError, match="a_scale holds"):
        op.gemm_a8w4_mxfp8(a, b, sa[:16], sb)
    assert not a8w4


def test_launch_params_are_cached():
    mk.a8w4_launch_params.cache_clear()
    for _ in range(3):
        mk.a8w4_launch_params(ROW, 32, 4608, 5120)
    info = mk.a8w4_launch_params.cache_info()
    assert (info.misses, info.hits) == (1, 2)


def test_a8w4_ids_follow_the_existing_catalog():
    """(fp8, fp4) entries are numbered after every base entry of the combos before
    them (the ones not appended later), so the kernel ids tuned CSVs record keep
    their meaning."""
    base = {i: ki for i, ki in cat.kernels_list.items() if i < cat.KERNEL_ID_BASE_8WAVE}
    appended = set(cat._APPENDED_COMBOS)
    a8w4 = {i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) == ("fp8", "fp4")}
    older = [i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) not in appended]
    assert a8w4 and min(a8w4) > max(older)
    derived = [
        ki
        for ki in cat.kernels_list.values()
        if (ki.a_dtype, ki.b_dtype) == ("fp8", "fp4")
    ]
    assert len(derived) == len(a8w4), "no _fsk / _pf variant of an a8w4 kernel"


def test_a4w8_ids_follow_a8w4():
    """(fp4, fp8) is appended after (fp8, fp4): its ids come after every a8w4 id,
    and it has no _fsk / _pf variant either."""
    base = {i: ki for i, ki in cat.kernels_list.items() if i < cat.KERNEL_ID_BASE_8WAVE}
    a8w4 = [i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) == ("fp8", "fp4")]
    a4w8 = [i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) == ("fp4", "fp8")]
    assert a4w8 and min(a4w8) > max(a8w4)
    assert max(base) == max(a4w8), "a4w8 is the last appended combo"
    derived = [
        ki
        for ki in cat.kernels_list.values()
        if (ki.a_dtype, ki.b_dtype) == ("fp4", "fp8")
    ]
    assert len(derived) == len(a4w8)


# -- DeepGEMM layouts, plain scales, prepare_*_weight, a4w8 --------------------------


def _fp4_t(q):
    """The packed fp4 [C, R // 2] of the transpose of the logical [R, C] q holds
    ([R, C // 2], low nibble = even column), built independently of the op."""
    codes = torch.empty(q.shape[0], 2 * q.shape[1], dtype=torch.uint8)
    codes[:, 0::2], codes[:, 1::2] = q & 0xF, q >> 4
    t = codes.t()
    return (t[:, 0::2] | (t[:, 1::2] << 4)).contiguous()


def _bytes(rows, cols):
    return torch.randint(0, 256, (rows, cols), dtype=torch.uint8)


def _mx_operands(combo, m, n, k, layout="nt", plain=False):
    """(A in the layout, prepared B, ScaleA, prepared ScaleB, logical A bytes, plain
    ScaleA) for a8w4 (fp8 A) or a4w8 (fp4 A)."""
    torch.manual_seed(0)
    a_fp4 = combo == "a4w8"
    a = _bytes(m, k // 2 if a_fp4 else k)
    if layout[0] == "t":
        a_in = _fp4_t(a) if a_fp4 else a.t().contiguous()
    else:
        a_in = a
    if not a_fp4:
        a, a_in = a.view(torch.float8_e4m3fn), a_in.view(torch.float8_e4m3fn)
    b = _bytes(n, k if a_fp4 else k // 2)
    if a_fp4:
        b = b.view(torch.float8_e4m3fn)
    plain_sa = torch.randint(120, 135, (m, k // 32), dtype=torch.uint8)
    sa = plain_sa if plain else shuffle_scale(plain_sa.view(dtypes.fp8_e8m0))
    prepare = op.prepare_a4w8_weight if a_fp4 else op.prepare_a8w4_weight
    sb = torch.randint(120, 135, (n, k // 32), dtype=torch.uint8)
    bp, sbp = prepare(b, sb.view(dtypes.fp8_e8m0), "nt")
    return a_in, bp, sa, sbp, a, plain_sa


def _gemm(combo):
    return op.gemm_a4w8_mxfp8 if combo == "a4w8" else op.gemm_a8w4_mxfp8


@pytest.mark.parametrize("combo", ["a8w4", "a4w8"])
@pytest.mark.parametrize("layout", ["nt", "nn", "tn", "tt"])
def test_layout_routes_a_to_the_nt_launch(mx, combo, layout):
    """Every layout reaches the launch with A as the kernel reads it: the logical
    [M, K] (fp8) / [M, K / 2] (fp4) bytes, row-major."""
    m, n, k = 64, 512, 1024
    a_in, bp, sa, sbp, a, _ = _mx_operands(combo, m, n, k, layout)
    out = _gemm(combo)(a_in, bp, sa, sbp, layout=layout)
    rec = mx[-1]
    assert out.shape == (m, n)
    assert rec[7:9] == (("fp4", "fp8") if combo == "a4w8" else ("fp8", "fp4"))
    assert rec[9].is_contiguous()
    assert torch.equal(rec[9].view(torch.uint8), a.view(torch.uint8))


@pytest.mark.parametrize("combo", ["a8w4", "a4w8"])
def test_plain_scale_is_shuffled_before_launch(mx, combo):
    m, n, k = 77, 512, 1024
    a_in, bp, sa, sbp, _, plain = _mx_operands(combo, m, n, k, plain=True)
    _gemm(combo)(a_in, bp, sa, sbp, a_scale_preshuffled=False)
    want = shuffle_scale(plain.view(dtypes.fp8_e8m0))
    assert torch.equal(mx[-1][10].view(torch.uint8), want.view(torch.uint8))
    with pytest.raises(ValueError, match="plain ScaleA"):
        _gemm(combo)(a_in, bp, sa[:, :-1], sbp, a_scale_preshuffled=False)


@pytest.mark.parametrize("combo", ["a8w4", "a4w8"])
def test_invalid_layout_is_rejected(mx, combo):
    a_in, bp, sa, sbp, _, _ = _mx_operands(combo, 64, 512, 1024)
    with pytest.raises(ValueError, match="layout"):
        _gemm(combo)(a_in, bp, sa, sbp, layout="NT")
    assert not mx


@pytest.mark.parametrize("b_fp4", [True, False])
def test_prepare_weight_matches_across_layouts(b_fp4):
    """A weight given as [K, N] (second layout letter n: nn / tn) prepares to the
    bytes of the same weight given as [N, K] (t: nt / tt); the plain [N, K / 32]
    scale is shuffle_scale'd."""
    n, k = 256, 512
    torch.manual_seed(0)
    b = _bytes(n, k // 2 if b_fp4 else k)
    b_kn = _fp4_t(b) if b_fp4 else b.t().contiguous()
    if not b_fp4:
        b, b_kn = b.view(torch.float8_e4m3fn), b_kn.view(torch.float8_e4m3fn)
    sb = torch.randint(120, 135, (n, k // 32), dtype=torch.uint8).view(dtypes.fp8_e8m0)
    prepare = op.prepare_a8w4_weight if b_fp4 else op.prepare_a4w8_weight
    want_b, want_s = prepare(b, sb, "nt")
    assert torch.equal(
        want_b.view(torch.uint8),
        shuffle_weight(b.view(torch.uint8) if b_fp4 else b, layout=(16, 16)).view(
            torch.uint8
        ),
    )
    assert torch.equal(want_s.view(torch.uint8), shuffle_scale(sb).view(torch.uint8))
    for layout, given in (("tt", b), ("nn", b_kn), ("tn", b_kn)):
        got_b, got_s = prepare(given, sb, layout)
        assert torch.equal(got_b.view(torch.uint8), want_b.view(torch.uint8)), layout
        assert torch.equal(got_s.view(torch.uint8), want_s.view(torch.uint8)), layout
    _, pre_s = prepare(b, want_s, "nt", w_scale_preshuffled=True)
    assert pre_s is want_s


def test_fp4_transpose_keeps_every_code():
    """The op's repack is the transpose of the logical fp4 matrix (as fp4_utils
    unpacks it: low nibble first)."""
    from aiter.utility import fp4_utils

    q = _bytes(64, 96)
    t = op._fp4_transpose_packed(q)
    assert t.shape == (192, 32)
    assert torch.equal(fp4_utils.mxfp4_to_f32(t), fp4_utils.mxfp4_to_f32(q).t())


def test_gfx1250_takes_nt_with_preshuffled_scales_only(a8w4, monkeypatch):
    monkeypatch.setattr(op, "get_gfx_runtime", lambda: "gfx1250")
    a_in, bp, sa, sbp, _, _ = _mx_operands("a8w4", 64, 512, 1024, "tn")
    with pytest.raises(NotImplementedError, match="layout 'nt'"):
        op.gemm_a8w4_mxfp8(a_in, bp, sa, sbp, layout="tn")
    a_in, bp, sa, sbp, _, _ = _mx_operands("a8w4", 64, 512, 1024, plain=True)
    with pytest.raises(NotImplementedError, match="layout 'nt'"):
        op.gemm_a8w4_mxfp8(a_in, bp, sa, sbp, a_scale_preshuffled=False)
    assert not a8w4


def test_a4w8_tuned_row_and_heuristic(mx):
    a_in, bp, sa, sbp, _, _ = _mx_operands("a4w8", 64, 4608, 5120)
    op.gemm_a4w8_mxfp8(a_in, bp, sa, sbp)
    assert mx[-1][:6] == mk.a4w8_launch_params(A4W8_ROW, 64, 4608, 5120)
    a_in, bp, sa, sbp, _, _ = _mx_operands("a4w8", 77, 512, 1024)
    op.gemm_a4w8_mxfp8(a_in, bp, sa, sbp)
    want = mk.pick_a4w8_kernel_name_gfx950(77, 512, 1024)
    assert want is not None and "_F4_F8_" in want
    assert mx[-1][:6] == mk.a4w8_launch_params(want, 77, 512, 1024)


def test_kernel_names_do_not_cross_combos(mx):
    a_in, bp, sa, sbp, _, _ = _mx_operands("a4w8", 64, 512, 1024)
    with pytest.raises(ValueError, match="not an a4w8"):
        op.gemm_a4w8_mxfp8(a_in, bp, sa, sbp, kernelName=ROW)
    a_in, bp, sa, sbp, _, _ = _mx_operands("a8w4", 64, 512, 1024)
    with pytest.raises(ValueError, match="not an a8w4"):
        op.gemm_a8w4_mxfp8(a_in, bp, sa, sbp, kernelName=A4W8_ROW)
    assert not mx


def test_a4w8_off_gfx950_and_empty_m(mx, monkeypatch):
    a_in, bp, sa, sbp, _, _ = _mx_operands("a4w8", 64, 512, 1024)
    empty = torch.empty(0, 512, dtype=dtypes.bf16)
    assert op.gemm_a4w8_mxfp8(a_in[:0], bp, sa, sbp, out=empty) is empty
    monkeypatch.setattr(op, "get_gfx_runtime", lambda: "gfx1250")
    with pytest.raises(NotImplementedError, match="gfx950 only"):
        op.gemm_a4w8_mxfp8(a_in, bp, sa, sbp)
    assert not mx


@pytest.mark.parametrize(
    "combo,which,dtype,match",
    [
        ("a8w4", "A", torch.int8, "A must be fp8"),
        ("a8w4", "B", torch.float8_e4m3fn, "B must be fp4"),
        ("a4w8", "A", torch.float8_e4m3fn, "A must be fp4"),
        ("a4w8", "B", torch.uint8, "B must be fp8"),
        ("a8w4", "ScaleA", torch.float16, "ScaleA must be e8m0"),
    ],
)
def test_operand_dtypes_are_checked(mx, combo, which, dtype, match):
    """The kernels read raw bytes: an operand of another dtype is rejected, not
    read as fp8 / fp4 codes."""
    a_in, bp, sa, sbp, _, _ = _mx_operands(combo, 64, 512, 1024)
    args = {"A": a_in, "B": bp, "ScaleA": sa, "ScaleB": sbp}
    if dtype.itemsize == args[which].element_size():
        args[which] = args[which].view(dtype)
    else:
        args[which] = args[which].view(torch.uint8)[..., ::2].to(dtype)
    with pytest.raises(ValueError, match=match):
        _gemm(combo)(args["A"], args["B"], args["ScaleA"], args["ScaleB"])
    assert not mx


def test_out_on_another_device_is_rejected():
    """Both ops check out with _check_out. (Through the op, a CPU A next to a meta
    out dispatches to the fake, so the check is exercised directly here.)"""
    a = torch.empty(64, 1024, dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="out is on"):
        op._check_out(torch.empty(64, 512, device="meta"), a, 64, 512, "op")
    with pytest.raises(ValueError, match="out must be"):
        op._check_out(torch.empty(64, 256), a, 64, 512, "op")
    op._check_out(torch.empty(64, 512), a, 64, 512, "op")


def test_a4w8_checks_n_and_takes_keywords(mx):
    """N % 32 at the entry (the kernel's B scale bound); the arguments after dtype
    are keyword-only, so a kernelName cannot land in another slot."""
    a_in, bp, sa, sbp, _, _ = _mx_operands("a4w8", 64, 512, 1024)
    with pytest.raises(NotImplementedError, match="N%32"):
        op.gemm_a4w8_mxfp8(
            a_in, torch.empty(528, 1024, dtype=torch.float8_e4m3fn), sa, sbp
        )
    # torch's dispatcher reports the extra positional argument as a RuntimeError.
    with pytest.raises((TypeError, RuntimeError), match="positional"):
        op.gemm_a4w8_mxfp8(a_in, bp, sa, sbp, dtypes.bf16, A4W8_ROW)
    assert not mx


def test_tuned_table_is_read_once_per_file(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text(
        "gfx,cu_num,M,N,K,libtype,kernelId,splitK,us,kernelName,tflops,bw,errRatio\n"
        f"gfx950,256,32,4608,5120,flydsl,0,1,1.0,{ROW},0,0,0\n"
    )
    op._load_mxscale_tuned.cache_clear()
    rows = op._load_mxscale_tuned(str(f))
    assert rows[("gfx950", 256, 32, 4608, 5120)]["kernelName"] == ROW
    assert op._load_mxscale_tuned(str(f)) is rows
    op._load_mxscale_tuned.cache_clear()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
