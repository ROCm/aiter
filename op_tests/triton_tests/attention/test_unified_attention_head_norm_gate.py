# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU checks for the head-norm output-gate epilogue of unified attention.

The wrapper and kernel wiring is checked from the source, and the lane-order
head-RMS helper plus the epilogue and reduce dispatches run on torch. No GPU
and no Triton build are needed.
"""

import ast
import importlib.util
import math
import pathlib
import types

import pytest
import torch

_ROOT = pathlib.Path(__file__).resolve().parents[3]
_WRAPPER = _ROOT / "aiter" / "ops" / "triton" / "attention" / "unified_attention.py"
_KERNEL = (
    _ROOT
    / "aiter"
    / "ops"
    / "triton"
    / "_triton_kernels"
    / "attention"
    / "unified_attention.py"
)
_GLUON_KERNEL = (
    _ROOT
    / "aiter"
    / "ops"
    / "triton"
    / "_gluon_kernels"
    / "gfx950"
    / "attention"
    / "unified_attention.py"
)

_TRITON = types.SimpleNamespace(
    jit=lambda f: f,
    next_power_of_2=lambda x: 1 << (x - 1).bit_length(),
    cdiv=lambda a, b: (a + b - 1) // b,
)


def _functions(path):
    tree = ast.parse(path.read_text())
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _arg_names(fn):
    return [arg.arg for arg in fn.args.args + fn.args.kwonlyargs]


def _default(fn, name):
    args = fn.args.args
    positional = dict(
        zip([arg.arg for arg in args[-len(fn.args.defaults) :]], fn.args.defaults)
    )
    keyword = dict(zip([arg.arg for arg in fn.args.kwonlyargs], fn.args.kw_defaults))
    if name in positional:
        return positional[name]
    return keyword.get(name)


def _calls(fn, name):
    found = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        func = node.func.value if isinstance(node.func, ast.Subscript) else node.func
        if isinstance(func, ast.Name) and func.id == name:
            found.append(node)
    return found


def _is_constexpr(annotation):
    return (
        isinstance(annotation, ast.Attribute)
        and isinstance(annotation.value, ast.Name)
        and annotation.value.id == "tl"
        and annotation.attr == "constexpr"
    )


class _Launcher:
    """Records the grid, arguments and keywords of a Triton kernel launch."""

    def __init__(self, calls):
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def _load_function(path, name, namespace):
    fn = _functions(path)[name]
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(  # noqa: S102 - trusted checkout AST, with test doubles
        compile(module, str(path), "exec"), namespace
    )
    return namespace[name]


class _TorchTL:
    constexpr = object

    @staticmethod
    def reshape(x, shape):
        return x.reshape(tuple(shape))

    @staticmethod
    def arange(start, end):
        return torch.arange(start, end, device="cpu")

    @staticmethod
    def zeros_like(x):
        return torch.zeros_like(x)

    @staticmethod
    def where(cond, x, y):
        return torch.where(cond, x, y)

    @staticmethod
    def sum(x, axis=0):
        return torch.sum(x, dim=axis)

    @staticmethod
    def exp(x):
        return torch.exp(x)

    class math:
        @staticmethod
        def rsqrt(x):
            return torch.rsqrt(x)


def _head_rms_gate_ref(x, gate, eps):
    """head_rms(x) * sigmoid(gate) per head, with the lane-order sum of squares."""
    xf = x.float()
    gf = gate.float()
    sq = xf.pow(2).reshape(*xf.shape[:-1], 2, 16, 2)
    p = ((sq[..., 0, :, 0] + sq[..., 0, :, 1]) + sq[..., 1, :, 0]) + sq[..., 1, :, 1]
    s = p.reshape(*p.shape[:-1], 2, 8).sum(dim=-2)
    s = s.reshape(*s.shape[:-1], 2, 4).sum(dim=-2)
    s = s.reshape(*s.shape[:-1], 2, 2).sum(dim=-2)
    ss = s.sum(dim=-1, keepdim=True)
    inv = torch.rsqrt(ss * (1.0 / xf.shape[-1]) + eps)
    return (xf * inv) * (1.0 / (1.0 + torch.exp(-gf)))


def test_head_rms_gate_matches_lane_order_reference():
    head_rms_gate = _load_function(
        _KERNEL, "_head_rms_gate", {"tl": _TorchTL, "triton": _TRITON}
    )
    torch.manual_seed(0)
    x = torch.randn(4, 32, 64, dtype=torch.bfloat16, device="cpu").float()
    gate = torch.randn(4, 32, 64, dtype=torch.bfloat16, device="cpu").float()
    eps = 1e-6
    ref = _head_rms_gate_ref(x, gate, eps)
    for token in range(x.shape[0]):
        for head in range(x.shape[1]):
            out = head_rms_gate(x[token, head], gate[token, head], eps, 64)
            assert torch.equal(out, ref[token, head])


def test_output_epilogue_runs_head_norm_gate():
    head_calls = []
    row_calls = []
    epilogue = _load_function(
        _WRAPPER,
        "_output_epilogue",
        {
            "triton": _TRITON,
            "attention_output_head_norm_gate": _Launcher(head_calls),
            "attention_output_gate_rows": _Launcher(row_calls),
        },
    )
    out = torch.empty(3, 4, 64, dtype=torch.bfloat16, device="cpu")
    final_out = torch.empty_like(out)
    gate = torch.empty(3, 4 * 64 + 7, dtype=torch.bfloat16, device="cpu")[:, : 4 * 64]
    eps = 1e-6

    epilogue(out, final_out, gate, None, eps)
    assert len(head_calls) == 1 and not row_calls
    grid, args, kwargs = head_calls[0]
    assert grid == (3, 4)
    assert args == (
        final_out,
        out,
        gate,
        out.stride(0),
        gate.stride(0),
        final_out.stride(0),
    )
    assert kwargs["EPS"] == eps
    assert kwargs["num_warps"] == 1

    epilogue(out, final_out, gate, None)
    assert len(head_calls) == 1 and len(row_calls) == 1
    grid, args, kwargs = row_calls[0]
    assert grid == (3, 1)
    assert args[3] is None
    assert kwargs["WIDTH"] == 4 * 64
    assert kwargs["enable_fp_fusion"] is False

    epilogue(out[:0], final_out[:0], gate[:0], None, eps)
    assert len(head_calls) == 1 and len(row_calls) == 1


def test_reduce_segments_triton_passes_gate_norm_eps():
    calls = []

    def config_for(op, params, backend):
        return {"num_warps": 2, "BLOCK_D": 32}

    reduce_triton = _load_function(
        _WRAPPER,
        "_reduce_segments_triton",
        {
            "triton": _TRITON,
            "_UAParams": object,
            "get_unified_attention_config": config_for,
            "reduce_segments": _Launcher(calls),
        },
    )
    gate = torch.empty(3, 4 * 64 + 7, dtype=torch.bfloat16, device="cpu")[:, : 4 * 64]
    params = types.SimpleNamespace(
        head_size=64,
        head_size_v=64,
        num_tokens=3,
        num_query_heads=4,
        out=torch.empty(3, 4, 64, dtype=torch.bfloat16, device="cpu"),
        seqused_k=torch.zeros(2, dtype=torch.int32, device="cpu"),
        num_seqs=2,
        output_scale=None,
        block_table=torch.zeros(2, 8, dtype=torch.int32, device="cpu"),
        cu_seqlens_q=torch.zeros(3, dtype=torch.int32, device="cpu"),
        sliding_window=0,
    )
    eps = 1e-6
    reduce_triton(
        params,
        None,
        None,
        None,
        2,
        64,
        output_gate=gate,
        output_rows=None,
        segm_tiles=None,
        gate_norm_eps=eps,
    )
    assert len(calls) == 1
    grid, _, kwargs = calls[0]
    assert grid == (3, 4, 1)
    assert kwargs["GATE_NORM_EPS"] == eps
    assert kwargs["BLOCK_D"] == 0
    assert kwargs["gate_ptr"] is gate
    assert kwargs["gate_stride_0"] == gate.stride(0)

    reduce_triton(
        params,
        None,
        None,
        None,
        2,
        64,
        output_gate=gate,
        output_rows=None,
        segm_tiles=None,
        gate_norm_eps=0.0,
    )
    assert len(calls) == 2
    grid, _, kwargs = calls[1]
    assert grid == (3, 4, 2)
    assert kwargs["GATE_NORM_EPS"] == 0.0
    assert kwargs["BLOCK_D"] == 32


def test_unified_attention_wires_output_gate_norm_eps():
    src = _WRAPPER.read_text()
    tree = ast.parse(src)
    functions = _functions(_WRAPPER)
    imports = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert "attention_output_head_norm_gate" in imports

    unified = functions["unified_attention"]
    assert "output_gate_norm_eps" in _arg_names(unified)
    assert isinstance(_default(unified, "output_gate_norm_eps"), ast.Constant)
    assert _default(unified, "output_gate_norm_eps").value is None

    epilogue_calls = _calls(unified, "_output_epilogue")
    assert len(epilogue_calls) == 2
    for call in epilogue_calls:
        assert len(call.args) == 5
        assert ast.unparse(call.args[4]) == "output_gate_norm_eps"

    reduce_calls = _calls(unified, "_reduce_segments_triton")
    assert len(reduce_calls) == 1
    reduce_kwargs = {kw.arg: ast.unparse(kw.value) for kw in reduce_calls[0].keywords}
    assert reduce_kwargs["gate_norm_eps"] == "output_gate_norm_eps or 0.0"

    # The option is checked before `epilogue` is derived from the gate and rows,
    # so a norm option without a gate raises instead of being dropped.
    checks = [
        (index, node)
        for index, node in enumerate(unified.body)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "output_gate_norm_eps is not None"
    ]
    assert len(checks) == 1
    check_index, check = checks[0]
    check_calls = _calls(check, "_check_output_gate_norm_eps")
    assert len(check_calls) == 1
    assert [ast.unparse(arg) for arg in check_calls[0].args] == [
        "output_gate_norm_eps",
        "output_gate",
        "output_rows",
        "out.shape[-1]",
    ]
    epilogue_index = next(
        index
        for index, node in enumerate(unified.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "epilogue"
    )
    assert check_index < epilogue_index


def _load_norm_eps_check(arch):
    return _load_function(
        _WRAPPER, "_check_output_gate_norm_eps", {"DEVICE_ARCH": arch}
    )


def test_output_gate_norm_eps_validation():
    check = _load_norm_eps_check("gfx950")
    gate = torch.empty(3, 4 * 64, dtype=torch.bfloat16, device="cpu")
    rows = torch.zeros(3, dtype=torch.int32, device="cpu")

    check(1e-6, gate, None, 64)
    # zero and negative eps would norm in the separate epilogue but not in the split reduce
    for eps in (0.0, -1e-6, math.nan):
        with pytest.raises(ValueError, match="must be positive"):
            check(eps, gate, None, 64)
    with pytest.raises(ValueError, match="needs output_gate"):
        check(1e-6, None, None, 64)
    with pytest.raises(ValueError, match="needs output_gate"):
        check(1e-6, gate, rows, 64)
    with pytest.raises(ValueError, match="needs output_gate"):
        check(1e-6, gate, None, 128)
    with pytest.raises(ValueError, match="gfx950"):
        _load_norm_eps_check("gfx942")(1e-6, gate, None, 64)


def test_public_router_forwards_output_gate_norm_eps():
    router_path = _ROOT / "aiter" / "ops" / "unified_attention.py"
    router = _functions(router_path)["unified_attention"]
    assert "output_gate_norm_eps" in _arg_names(router)
    assert _default(router, "output_gate_norm_eps").value is None

    unsupported = [
        node
        for node in ast.walk(router)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "flydsl_unsupported"
    ]
    assert len(unsupported) == 1
    flagged = {
        ast.literal_eval(pair.elts[0]): ast.unparse(pair.elts[1])
        for pair in ast.walk(unsupported[0].value)
        if isinstance(pair, ast.Tuple)
        and len(pair.elts) == 2
        and isinstance(pair.elts[0], ast.Constant)
    }
    assert flagged["output_gate_norm_eps"] == "output_gate_norm_eps is not None"

    forwarded = [
        call
        for call in _calls(router, "_triton_unified_attention")
        if any(kw.arg == "output_gate_norm_eps" for kw in call.keywords)
    ]
    assert len(forwarded) == 1
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in forwarded[0].keywords}
    assert kwargs["output_gate_norm_eps"] == "output_gate_norm_eps"


def test_kernel_implements_head_norm_gate():
    src = _KERNEL.read_text()
    functions = _functions(_KERNEL)

    head = functions["_head_rms_gate"]
    assert _arg_names(head) == ["o", "g", "EPS", "D"]
    assert _is_constexpr(head.args.args[2].annotation)
    assert _is_constexpr(head.args.args[3].annotation)

    gate = functions["attention_output_head_norm_gate"]
    args = _arg_names(gate)
    assert "EPS" in args
    assert _is_constexpr(gate.args.args[args.index("EPS")].annotation)
    decorator = ast.unparse(gate.decorator_list[0])
    assert decorator.startswith("triton.jit(")
    assert "repr=" in decorator
    gate_src = ast.get_source_segment(src, gate)
    assert "_head_rms_gate(x, g, EPS, 64)" in gate_src
    assert "tl.arange(0, 64)" in gate_src

    reduce_segments = functions["reduce_segments"]
    args = _arg_names(reduce_segments)
    assert "GATE_NORM_EPS" in args
    eps_arg = reduce_segments.args.args[args.index("GATE_NORM_EPS")]
    assert _is_constexpr(eps_arg.annotation)
    assert _default(reduce_segments, "GATE_NORM_EPS").value == 0.0
    body = ast.get_source_segment(src, reduce_segments)
    assert "if GATE_NORM_EPS > 0.0:" in body
    assert "_head_rms_gate(" in body
    assert "V_HEAD_SIZE" in body
    assert "tl.sigmoid(gate.to(tl.float32))" in body


def test_reduce_segments_trace_name_has_gate_norm_eps():
    """The norm epilogue and the gate-only epilogue compile to different kernels, so
    they need different trace names."""
    tree = ast.parse(_KERNEL.read_text())
    repr_call = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "_reduce_segments_repr"
    )
    keys = [key.value for key in repr_call.args[1].elts]
    assert "GATE_NORM_EPS" in keys

    spec = importlib.util.spec_from_file_location(
        "kernel_repr_under_test",
        _ROOT / "aiter" / "ops" / "triton" / "utils" / "_triton" / "kernel_repr.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name = module.make_kernel_repr(repr_call.args[0].value, keys)

    def trace_name(eps):
        constants = dict.fromkeys(keys, 1)
        constants["GATE_NORM_EPS"] = eps
        return name(types.SimpleNamespace(constants=constants))

    assert trace_name(0.0) != trace_name(1e-6)
    assert trace_name(0.0).endswith("GATE_NORM_EPS_0")
    assert trace_name(1e-6) != trace_name(1e-5)


def test_shuffled_fp8_kv_tail_rows_are_zeroed():
    """Both gfx950 kernels zero shuffled-KV fp8 V rows past the sequence."""
    triton_src = _KERNEL.read_text()
    triton_functions = _functions(_KERNEL)
    loop = triton_functions["attention_loop"]
    assert "seq_len" in _arg_names(loop)
    loop_src = ast.get_source_segment(triton_src, loop)
    assert "SHUFFLED_KV_CACHE" in loop_src
    assert "is_fp8()" in loop_src
    assert "seq_offset[:, None] < seq_len" in loop_src
    assert ".to(V.dtype)" in loop_src
    kernel = triton_functions["kernel_unified_attention"]
    loop_calls = _calls(kernel, "attention_loop")
    assert len(loop_calls) == 2
    for call in loop_calls:
        assert ast.unparse(call.args[-1]) == "seq_len"

    gluon_src = _GLUON_KERNEL.read_text()
    gluon_functions = _functions(_GLUON_KERNEL)
    for name in ("attention_loop_single_buffer", "attention_loop_standard"):
        fn = gluon_functions[name]
        assert "seq_len" in _arg_names(fn)
        body = ast.get_source_segment(gluon_src, fn)
        assert "DOT_FP8" in body
        assert "SHUFFLED_KV_CACHE" in body
        assert "logical_row[:, None] < seq_len" in body
        assert "visible_v.to(v.dtype)" in body
    gluon_kernel = gluon_functions["_unified_attention_gluon_kernel"]
    for name in ("attention_loop_single_buffer", "attention_loop_standard"):
        calls = _calls(gluon_kernel, name)
        assert len(calls) == 1
        assert ast.unparse(calls[0].args[-1]) == "seq_len"
