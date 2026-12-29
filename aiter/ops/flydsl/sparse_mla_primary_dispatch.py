# SPDX-License-Identifier: MIT
"""Complete captured split API families qualified at the current 15% tier.

The r116 comparison covers all 784 captured modes in these complete N/S groups.
N16/S5 uses a three-slot, two-pending KV64 gather pipeline. The primary retains
the main144 interface and normalized partials; reduce remains a separate kernel.
Unsplit scenes use actual native main during API qualification, without copied
instruction text or a required user tuning environment.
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
