"""Model 1: the baseline Siamese ΔΔG predictor.

Wild-type and mutant embeddings pass through a shared Light Attention block
and are concatenated before an MLP head.  Antisymmetry is *evaluated* after
training but not enforced during it, which is exactly the limitation Model 2
was built to address.

Architecture (unchanged from the published version):
    [wt_att, mut_att] -> 2*dim -> 512 -> 128 -> 1
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .light_attention import LightAttention


class SiameseDDGPredictor(nn.Module):
    """Baseline predictor over wild-type and mutant embeddings."""

    def __init__(
        self,
        embedding_dim: int,
        attention_kernel: int = 9,
        hidden_dims: List[int] | None = None,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        hidden_dims = list(hidden_dims or [512, 128])
        self.embedding_dim = embedding_dim

        self.attention = LightAttention(
            embedding_dim=embedding_dim, kernel_size=attention_kernel
        )

        layers: List[nn.Module] = []
        current_dim = 2 * embedding_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                ]
            )
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, 1))

        self.regressor = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_in", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(
        self,
        wt_embedding: torch.Tensor,
        mut_embedding: torch.Tensor,
        *_ignored: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ΔΔG(WT→Mut).

        Extra positional arguments are accepted and ignored so that Model 1
        and Model 2 share a call signature in the training loop.
        """
        wt_att = self.attention(wt_embedding.unsqueeze(1))
        mut_att = self.attention(mut_embedding.unsqueeze(1))

        combined = torch.cat([wt_att, mut_att], dim=1)
        return self.regressor(combined).squeeze(-1)

    def predict_antisymmetric(
        self,
        wt_embedding: torch.Tensor,
        mut_embedding: torch.Tensor,
        *_ignored: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the forward and reverse predictions for the antisymmetry check."""
        forward = self.forward(wt_embedding, mut_embedding)
        reverse = self.forward(mut_embedding, wt_embedding)
        return forward, reverse
