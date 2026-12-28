# SPDX-License-Identifier: MIT
"""Complete split API groups qualified at the task's current 15% tier.

The r109 comparison covers all 632 captured modes in these full N/S groups.
Token-local split scheduling and the shared sparse-attention loop retain the
complete main144 primary contract. Other groups use actual native main while
API qualification continues. No copied-ISA fallback or tuning env is required.
"""

_ACCEPTED_MAIN144_GROUPS = frozenset(
    (
        (1, 10),
        (2, 10),
        (4, 10),
        (8, 5),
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
