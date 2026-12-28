# SPDX-License-Identifier: MIT
"""Default split API range accepted at the task's current 15% benchmark tier.

The independent r62 r5 comparison covers all 328 captured modes in these
complete N/S groups. N4/S10 remains under API qualification after five
captured graph modes exceeded the current 15% tier.
Other groups use the real native main during API qualification; copied native
instruction kernels have been removed. This is an internal default decision,
not a user tuning environment switch or a claim of complete task acceptance.
"""

_ACCEPTED_MAIN144_GROUPS = frozenset(
    (
        (1, 10),
        (2, 10),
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
