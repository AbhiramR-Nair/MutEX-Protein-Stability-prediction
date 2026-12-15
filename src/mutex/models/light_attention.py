"""Light Attention block.

A single shared 1-D convolution pair that learns which embedding dimensions
matter, gated by a sigmoid.  Unchanged from the published MutEX models: both
Model 1 and Model 2 use this exact block, with weights shared across every
input stream (the Siamese property).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LightAttention(nn.Module):
    """Feature convolution gated by an attention convolution.

    The input is a single-channel sequence of length ``embedding_dim``: the
    convolution slides along the embedding dimension, not along residues.
    """

    def __init__(self, embedding_dim: int, kernel_size: int = 9) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.kernel_size = kernel_size
        self.padding = (kernel_size - 1) // 2

        self.feature_conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=True,
        )
        self.attention_conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=True,
        )

        # Gain 0.5 keeps the gated product in a sane range at initialisation.
        nn.init.xavier_uniform_(self.feature_conv.weight, gain=0.5)
        nn.init.xavier_uniform_(self.attention_conv.weight, gain=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``(batch, 1, embedding_dim)`` in, ``(batch, embedding_dim)`` out."""
        if x.dim() != 3 or x.size(1) != 1:
            raise ValueError(
                f"Expected (batch, 1, embedding_dim), got {tuple(x.shape)}"
            )

        features = self.feature_conv(x)
        attention_weights = torch.sigmoid(self.attention_conv(x))
        attended = features * attention_weights

        return attended.squeeze(1)
