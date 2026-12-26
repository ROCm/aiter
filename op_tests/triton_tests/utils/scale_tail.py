"""e8m0 scale tensors followed in memory by known bytes, for ragged-K tests."""

import torch


def scales_with_tail(
    scales: torch.Tensor, tail: int, tail_groups: int = 16
) -> torch.Tensor:
    """Return the same [..., rows, groups] scales as a view whose next `tail_groups`
    groups in memory hold `tail` for every row (0xFF is the e8m0 NaN). Only those
    `tail_groups` groups are tail bytes; the default of 16 covers a K block of 512."""
    *lead, rows, groups = scales.shape
    buf = torch.full(
        (*lead, groups + tail_groups, rows),
        tail,
        dtype=torch.uint8,
        device=scales.device,
    )
    buf[..., :groups, :] = scales.transpose(-1, -2)
    return buf[..., :groups, :].transpose(-1, -2)
