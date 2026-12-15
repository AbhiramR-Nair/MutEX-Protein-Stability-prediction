"""Model 2: the physics-aware Siamese ΔΔG predictor (the selected model).

Adds explicit mutation signals on top of Model 1.  The same Light Attention
block is applied to four streams — wild-type, mutant, Δ and |Δ| — and the two
scalar similarity measures are concatenated on.  Antisymmetry is enforced
during training by a regularisation term (see ``training/losses.py``), rather
than only measured afterwards.

Architecture (unchanged from the published version):
    [wt_att, mut_att, Δ_att, |Δ|_att, cos, L2] -> 4*dim + 2 -> 512 -> 256 -> 128 -> 1
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .light_attention import LightAttention


class SiameseDDGPredictorStage2(nn.Module):
    """Physics-aware predictor with explicit Δ features."""

    def __init__(
        self,
        embedding_dim: int,
        attention_kernel: int = 9,
        hidden_dims: List[int] | None = None,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        hidden_dims = list(hidden_dims or [512, 256, 128])
        self.embedding_dim = embedding_dim

        # Shared across all four embedding streams: the Siamese property is
        # what lets the reverse prediction reuse the same weights.
        self.attention = LightAttention(
            embedding_dim=embedding_dim, kernel_size=attention_kernel
        )

        input_dim = 4 * embedding_dim + 2

        # Dropout tapers across depth: heavy regularisation on the wide first
        # layer, light on the narrow last one.
        if len(hidden_dims) == 3:
            dropout_rates = [0.3, 0.2, 0.1]
        else:
            dropout_rates = [dropout_rate] * len(hidden_dims)

        layers: List[nn.Module] = []
        current_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout_rates[i] if i < len(dropout_rates) else 0.1),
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
        delta_embedding: torch.Tensor,
        delta_abs_embedding: torch.Tensor,
        cosine_sim: torch.Tensor,
        l2_dist: torch.Tensor,
    ) -> torch.Tensor:
        """Predict ΔΔG(WT→Mut) from the six input streams."""
        wt_att = self.attention(wt_embedding.unsqueeze(1))
        mut_att = self.attention(mut_embedding.unsqueeze(1))
        delta_att = self.attention(delta_embedding.unsqueeze(1))
        delta_abs_att = self.attention(delta_abs_embedding.unsqueeze(1))

        combined = torch.cat(
            [
                wt_att,
                mut_att,
                delta_att,
                delta_abs_att,
                cosine_sim.unsqueeze(1),
                l2_dist.unsqueeze(1),
            ],
            dim=1,
        )
        return self.regressor(combined).squeeze(-1)

    def predict_antisymmetric(
        self,
        wt_embedding: torch.Tensor,
        mut_embedding: torch.Tensor,
        delta_embedding: torch.Tensor,
        delta_abs_embedding: torch.Tensor,
        cosine_sim: torch.Tensor,
        l2_dist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict both directions of the mutation.

        The reverse of WT→Mut is Mut→WT: swap the two embeddings and negate Δ.
        |Δ|, the cosine and the L2 distance are symmetric, so they stay as they
        are.  A thermodynamically consistent model satisfies
        ``forward ≈ -reverse``.
        """
        forward = self.forward(
            wt_embedding, mut_embedding, delta_embedding,
            delta_abs_embedding, cosine_sim, l2_dist,
        )
        reverse = self.forward(
            mut_embedding, wt_embedding, -delta_embedding,
            delta_abs_embedding, cosine_sim, l2_dist,
        )
        return forward, reverse
