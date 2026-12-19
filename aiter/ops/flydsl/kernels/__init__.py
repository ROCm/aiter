"""FlyDSL MOE kernel builders (stage1, stage2, reduction)."""


def __getattr__(name: str):
    # A MoE kernel module that moved to kernels/moe/, by its old name.
    from .._backward_compat import moved_attribute

    module = moved_attribute(__name__, name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return module
