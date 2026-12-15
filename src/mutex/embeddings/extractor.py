"""ESM-2 embedding extraction.

The extractor is model-agnostic: the ESM-2 checkpoint is chosen by its short
name in the config (``8M`` ... ``650M``) and the embedding dimension and layer
indices are read from the loaded model, never hardcoded.

Embeddings are mean-pooled over the last N transformer layers at the mutated
residue, for both the wild-type and the mutant sequence.
"""

from __future__ import annotations

import logging
from typing import List, Sequence

import numpy as np
import torch

from ..config import ESMModelSpec, resolve_esm_model

log = logging.getLogger(__name__)


def resolve_device(preference: str = "auto") -> torch.device:
    """Pick a torch device from a config string."""
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


class ESM2EmbeddingExtractor:
    """Frozen ESM-2 encoder producing per-position, multi-layer embeddings."""

    def __init__(
        self,
        esm_model: str = "8M",
        device: torch.device | str = "auto",
        num_layers_to_average: int = 4,
        legacy_position_offset: bool = False,
    ) -> None:
        import esm  # imported lazily so the package is optional for the CLI

        self.spec: ESMModelSpec = resolve_esm_model(esm_model)
        self.device = (
            resolve_device(device) if isinstance(device, str) else device
        )
        self.legacy_position_offset = legacy_position_offset

        log.info("Loading %s ...", self.spec.esm_name)
        loader = getattr(esm.pretrained, self.spec.esm_name)
        self.model, self.alphabet = loader()
        self.batch_converter = self.alphabet.get_batch_converter()

        self.model = self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        # Read the real dimensions off the model rather than trusting a table.
        self.embedding_dim = int(self.model.embed_dim)
        self.num_layers = int(self.model.num_layers)

        if num_layers_to_average > self.num_layers:
            raise ValueError(
                f"Cannot average {num_layers_to_average} layers: "
                f"{self.spec.esm_name} has {self.num_layers}"
            )
        self.layers_to_extract = list(
            range(self.num_layers - num_layers_to_average + 1, self.num_layers + 1)
        )

        log.info(
            "ESM-2 %s ready: dim=%d, layers averaged=%s, device=%s",
            self.spec.key,
            self.embedding_dim,
            self.layers_to_extract,
            self.device,
        )

    # -- position handling -------------------------------------------------

    def token_index(self, position: int) -> int:
        """Map a 1-indexed residue position to its ESM token index.

        ESM prepends a ``<cls>`` token, so the residue at 1-indexed position
        ``p`` lives at token index ``p``.  The original notebooks used
        ``p + 1``, which embedded the *next* residue; ``legacy_position_offset``
        reproduces that behaviour for comparison with the published results.
        """
        return position + 1 if self.legacy_position_offset else position

    # -- extraction --------------------------------------------------------

    @torch.no_grad()
    def extract_batch_embeddings(
        self,
        sequences: Sequence[str],
        positions: Sequence[int],
    ) -> np.ndarray:
        """Embed a batch of sequences at the given 1-indexed positions."""
        if len(sequences) != len(positions):
            raise ValueError("sequences and positions must be the same length")

        data = [(f"protein_{i}", seq) for i, seq in enumerate(sequences)]
        _, _, batch_tokens = self.batch_converter(data)
        batch_tokens = batch_tokens.to(self.device)

        results = self.model(batch_tokens, repr_layers=self.layers_to_extract)

        # Stack the selected layers once, then index: (layers, batch, tok, dim)
        stacked = torch.stack(
            [results["representations"][layer] for layer in self.layers_to_extract],
            dim=0,
        )
        averaged = stacked.mean(dim=0)  # (batch, tokens, dim)

        out: List[np.ndarray] = []
        for i, position in enumerate(positions):
            idx = self.token_index(int(position))
            if idx < 0 or idx >= averaged.shape[1]:
                raise IndexError(
                    f"Position {position} is outside sequence {i} "
                    f"(length {len(sequences[i])})"
                )
            out.append(averaged[i, idx, :].float().cpu().numpy())

        return np.asarray(out, dtype=np.float32)

    def extract_position_embedding(self, sequence: str, position: int) -> np.ndarray:
        """Embed a single sequence at one 1-indexed position."""
        return self.extract_batch_embeddings([sequence], [position])[0]


def compute_derived_features(wt_emb: np.ndarray, mut_emb: np.ndarray) -> dict:
    """Mutation-specific features derived from a WT/mutant embedding pair.

    ``delta`` carries the direction of the change, ``abs_delta`` its magnitude
    per dimension, and the two scalars summarise how far apart the sequences
    sit in embedding space.
    """
    delta = mut_emb - wt_emb
    abs_delta = np.abs(delta)

    wt_norm = np.linalg.norm(wt_emb)
    mut_norm = np.linalg.norm(mut_emb)
    cosine_sim = float(np.dot(wt_emb, mut_emb) / (wt_norm * mut_norm + 1e-8))
    l2_dist = float(np.linalg.norm(delta))

    return {
        "delta": delta,
        "abs_delta": abs_delta,
        "cosine_similarity": cosine_sim,
        "l2_distance": l2_dist,
    }


def compute_derived_features_batch(
    wt_embs: np.ndarray, mut_embs: np.ndarray
) -> dict:
    """Vectorised version of :func:`compute_derived_features` for a batch."""
    delta = mut_embs - wt_embs
    abs_delta = np.abs(delta)

    wt_norm = np.linalg.norm(wt_embs, axis=1)
    mut_norm = np.linalg.norm(mut_embs, axis=1)
    cosine = np.einsum("ij,ij->i", wt_embs, mut_embs) / (wt_norm * mut_norm + 1e-8)
    l2 = np.linalg.norm(delta, axis=1)

    return {
        "delta": delta.astype(np.float32),
        "abs_delta": abs_delta.astype(np.float32),
        "cosine_similarity": cosine.astype(np.float32),
        "l2_distance": l2.astype(np.float32),
    }
