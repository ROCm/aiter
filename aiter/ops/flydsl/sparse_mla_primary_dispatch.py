# SPDX-License-Identifier: MIT
"""Complete captured split API families qualified at the current 15% tier.

The r116 comparison covers all 784 captured modes in these complete N/S groups.
N16/S5 uses a three-slot, two-pending KV64 gather pipeline. The primary retains
the main144 interface and normalized partials; reduce remains a separate kernel.
The accepted r152 unsplit pipeline is enabled for its captured N/S range.
The accepted N02 small-S1 template covers N1/2/4/8/16/32/64/128.
Other unsplit scenes retain actual native main; no tuning environment is required.
"""

_ACCEPTED_MAIN144_GROUPS = frozenset(
    (
        (1, 10),
        (2, 10),
        (4, 10),
        (8, 5),
        (16, 5),
        (1, 32),
        (2, 32),
        (4, 32),
        (8, 32),
        (16, 16),
        (32, 8),
    )
)


def main144_default_api_enabled(tokens, num_splits):
    return (tokens, num_splits) in _ACCEPTED_MAIN144_GROUPS


# Complete r152 coverage: 676 captured modes, S1, H64/D512.
_ACCEPTED_MAIN112_TOKENS = frozenset(
    (
        256,
        512,
        768,
        896,
        1024,
        1280,
        1408,
        1536,
        1920,
        2048,
        2176,
        2304,
        2688,
        2944,
        3072,
        3328,
        3456,
        3584,
        3712,
        3840,
        3968,
        4096,
        4224,
        4352,
        4480,
        4608,
        4736,
        5120,
        5248,
        6016,
        6400,
        6656,
        7040,
        7168,
        7296,
        7424,
        7680,
        7936,
        8064,
        8192,
        8448,
        8704,
        8960,
        9088,
        9216,
        9344,
        9600,
        9984,
        10112,
        10240,
        10368,
        10624,
        10752,
        10880,
        11008,
        11136,
        11264,
        11392,
        11520,
        11776,
        11904,
        12288,
        12416,
        12544,
        12672,
        12800,
        13056,
        13440,
        13568,
        13696,
        13952,
        14080,
        14464,
        14592,
        14848,
        14976,
        15232,
        15360,
        15488,
        15616,
        15744,
        15872,
        16000,
        16128,
        16256,
        16384,
    )
)


# N02 r532: all 520 captured graph modes and four eager modes qualified.
_ACCEPTED_MAIN112_SMALL_TOKENS = frozenset((1, 2, 4, 8, 16, 32, 64, 128))


def main112_small_default_api_enabled(tokens, num_splits):
    return num_splits == 1 and tokens in _ACCEPTED_MAIN112_SMALL_TOKENS


def main112_default_api_enabled(tokens, num_splits):
    return num_splits == 1 and (
        tokens in _ACCEPTED_MAIN112_TOKENS or tokens in _ACCEPTED_MAIN112_SMALL_TOKENS
    )
