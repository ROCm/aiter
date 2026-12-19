"""Single source of truth for the preshuffle kernel's compile-time async-copy
checks and the tuner's candidate filter. Import-free so both can share it
without a dependency cycle."""


def async_a_copy_is_partial(
    tile_m: int, tile_n: int, tile_k: int, elem_bytes: int = 1
) -> bool:
    """True when preshuffle_gemm's async A copy would leave part of A unwritten.

    Single source of truth shared by the kernel's compile-time check and the
    tuner filter. The async path issues only whole 16-byte-per-thread rounds
    (``num_a_loads = A_bytes // (threads * 16)``), so any remainder is dropped.
    Thread count mirrors the kernel: 4 waves, or ``tile_n // 16`` when tile_n < 64.
    """
    total_threads = (4 if tile_n >= 64 else tile_n // 16) * 64
    return (tile_m * tile_k * elem_bytes) % (total_threads * 16) != 0


def async_copy_supported_on_arch(arch: str) -> bool:
    """Whether use_async_copy=1 can lower on ``arch``.

    Only gfx950 has the 128-bit ``buffer_load ... lds`` form the async A copy
    needs (CDNA3 is limited to dword); other archs use the sync copy.
    """
    return str(arch).startswith("gfx950")
