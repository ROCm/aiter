import ast
from pathlib import Path

KERNEL_PATH = (
    Path(__file__).resolve().parents[4]
    / "aiter"
    / "ops"
    / "triton"
    / "_gluon_kernels"
    / "gfx950"
    / "gemm"
    / "basic"
    / "gemm_a8w8_blockscale.py"
)


def test_scale_prefetch_async_copies_are_masked():
    tree = ast.parse(KERNEL_PATH.read_text(encoding="utf-8"))
    prefetch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_prefetch_scales"
    )
    loads = [
        node
        for node in ast.walk(prefetch)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "buffer_load_to_shared"
    ]

    assert len(loads) == 2
    mask_names = [
        next(
            keyword.value.id
            for keyword in load.keywords
            if keyword.arg == "mask" and isinstance(keyword.value, ast.Name)
        )
        for load in loads
    ]
    assert mask_names == ["a_scale_mask", "b_scale_mask"]
