"""Model registry."""

from __future__ import annotations

import torch.nn as nn

from ..config import ModelConfig
from .light_attention import LightAttention
from .model_1 import SiameseDDGPredictor
from .model_2 import SiameseDDGPredictorStage2

__all__ = [
    "LightAttention",
    "SiameseDDGPredictor",
    "SiameseDDGPredictorStage2",
    "build_model",
]

_VARIANTS = {
    "model_1": SiameseDDGPredictor,
    "model_2": SiameseDDGPredictorStage2,
}


def build_model(config: ModelConfig, embedding_dim: int) -> nn.Module:
    """Instantiate the configured model variant at the given embedding dim."""
    variant = config.variant.strip().lower()
    if variant not in _VARIANTS:
        raise KeyError(f"Unknown model variant {config.variant!r}. Available: {sorted(_VARIANTS)}")

    return _VARIANTS[variant](
        embedding_dim=embedding_dim,
        attention_kernel=config.attention_kernel,
        hidden_dims=config.hidden_dims,
        dropout_rate=config.dropout_rate,
    )
