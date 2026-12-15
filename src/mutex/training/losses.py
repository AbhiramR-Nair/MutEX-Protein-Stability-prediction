"""Loss functions.

Huber (SmoothL1) rather than MSE, because experimental ΔΔG labels are noisy
and squared error lets a handful of outliers dominate the gradient.

Model 2 adds an antisymmetry regulariser.  The physical constraint is that a
mutation and its reverse must cost equal and opposite free energy, so
``ΔΔG(WT→Mut) + ΔΔG(Mut→WT)`` should be zero.  Penalising the square of that
sum during training is what makes Model 2 physically consistent, rather than
merely well correlated.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class DDGLoss(nn.Module):
    """Huber regression loss plus an optional antisymmetry penalty."""

    def __init__(self, lambda_antisym: float = 0.0, beta: float = 1.0) -> None:
        super().__init__()
        self.lambda_antisym = lambda_antisym
        self.huber = nn.SmoothL1Loss(beta=beta, reduction="mean")

    @property
    def uses_antisymmetry(self) -> bool:
        return self.lambda_antisym > 0.0

    def forward(
        self,
        pred_forward: torch.Tensor,
        target: torch.Tensor,
        pred_reverse: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(total, huber, antisym)`` losses."""
        huber_loss = self.huber(pred_forward, target)

        if not self.uses_antisymmetry or pred_reverse is None:
            zero = torch.zeros((), device=pred_forward.device)
            return huber_loss, huber_loss, zero

        antisym_loss = torch.mean((pred_forward + pred_reverse) ** 2)
        total = huber_loss + self.lambda_antisym * antisym_loss
        return total, huber_loss, antisym_loss
