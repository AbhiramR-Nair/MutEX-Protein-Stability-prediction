"""Model and ESM loading for the Streamlit app.

Everything runs locally: the ESM-2 encoder and the trained predictor are both
loaded into this process. There is no server and no network call at inference
time.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import streamlit as st
import torch

# Allow running the app straight from a checkout without installing the package.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mutex.config import ESM_MODELS, ModelConfig  # noqa: E402
from mutex.embeddings.extractor import (  # noqa: E402
    ESM2EmbeddingExtractor,
    compute_derived_features,
)
from mutex.models import build_model  # noqa: E402

CHECKPOINT_DIR = Path(__file__).resolve().parent


def _install_legacy_unpickle_shim() -> None:
    """Let old notebook checkpoints load.

    The v1 checkpoints were saved from a Colab notebook and pickled a
    ``TrainingConfigStage2`` object defined in ``__main__``.  Unpickling looks
    for that name again, so a placeholder has to exist before ``torch.load``.
    """
    import __main__
    from dataclasses import dataclass

    if hasattr(__main__, "TrainingConfigStage2"):
        return

    @dataclass
    class TrainingConfigStage2:  # noqa: D401 - placeholder for unpickling only
        """Stand-in for the training config stored in v1 checkpoints."""

    __main__.TrainingConfigStage2 = TrainingConfigStage2


def _load_normalisation(checkpoint: Dict, checkpoint_path: Path):
    """Return training-split statistics when the checkpoint needs them."""
    if not checkpoint.get("normalize_embeddings"):
        return None

    esm_key = (checkpoint.get("esm_key") or "").lower()
    candidates = [
        checkpoint_path.parent / "normalization_stats.npz",
        CHECKPOINT_DIR.parent / "data" / "embeddings" / f"esm2_{esm_key}" / "normalization_stats.npz",
    ]
    for candidate in candidates:
        if candidate.exists():
            loaded = np.load(candidate)
            return {key: loaded[key] for key in loaded.files}

    raise FileNotFoundError(
        "This model was trained on normalised embeddings, but "
        "normalization_stats.npz was not found next to the checkpoint or in "
        "data/embeddings/. Copy it beside the checkpoint."
    )


def available_checkpoints() -> List[Path]:
    """Every ``.pt`` file shipped beside the app or produced by a training run."""
    candidates = sorted(CHECKPOINT_DIR.glob("*.pt"))
    results_dir = CHECKPOINT_DIR.parent / "results"
    if results_dir.exists():
        candidates += sorted(results_dir.glob("*/best_model_final.pt"))
    return candidates


@st.cache_resource(show_spinner=False)
def load_predictor(checkpoint_path: str) -> Tuple[torch.nn.Module, Dict]:
    """Load a trained ΔΔG predictor and rebuild its architecture.

    The embedding dimension is read from the checkpoint, so one app works with
    an 8M model (320-dim) or a 650M model (1280-dim) without editing code.
    """
    path = Path(checkpoint_path)
    _install_legacy_unpickle_shim()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if "model_state_dict" not in checkpoint:
        raise ValueError(f"{path.name} does not look like a MutEX checkpoint")

    state = checkpoint["model_state_dict"]
    embedding_dim = checkpoint.get("embedding_dim")
    if embedding_dim is None:
        # Older checkpoints did not record the dimension; infer it from the
        # width of the first regressor layer.
        first_linear = state["regressor.0.weight"].shape[1]
        embedding_dim = (first_linear - 2) // 4

    variant = checkpoint.get("variant", "model_2")
    hidden_dims = checkpoint.get("hidden_dims")
    if hidden_dims is None:
        hidden_dims = [
            tensor.shape[0]
            for name, tensor in state.items()
            if name.startswith("regressor.") and name.endswith(".weight")
        ][:-1]

    model_config = ModelConfig(
        variant=variant,
        attention_kernel=checkpoint.get("attention_kernel", 9),
        hidden_dims=list(hidden_dims),
    )
    model = build_model(model_config, int(embedding_dim))
    model.load_state_dict(state)
    model.eval()

    info = {
        "norm_stats": _load_normalisation(checkpoint, path),
        "embedding_dim": int(embedding_dim),
        "variant": variant,
        "hidden_dims": list(hidden_dims),
        "esm_model": checkpoint.get("esm_model"),
        "esm_key": checkpoint.get("esm_key") or _infer_esm_key(int(embedding_dim)),
        "val_pearson": checkpoint.get("val_pearson"),
        "path": str(path),
    }
    return model, info


def _infer_esm_key(embedding_dim: int) -> str | None:
    """Map an embedding dimension back to the ESM-2 model that produces it."""
    for spec in ESM_MODELS.values():
        if spec.embedding_dim == embedding_dim:
            return spec.key
    return None


@st.cache_resource(show_spinner=False)
def load_extractor(esm_key: str) -> ESM2EmbeddingExtractor:
    """Load an ESM-2 encoder locally (downloads weights once, then caches)."""
    return ESM2EmbeddingExtractor(
        esm_model=esm_key,
        device="cpu",
        num_layers_to_average=4,
        legacy_position_offset=False,
    )


def embed_mutation(
    extractor: ESM2EmbeddingExtractor,
    wt_sequence: str,
    position: int,
    mutant_residue: str,
) -> Dict[str, np.ndarray]:
    """Build the six model inputs for one mutation.

    ``position`` is 1-indexed, matching standard mutation notation.
    """
    idx = position - 1
    mutant_sequence = wt_sequence[:idx] + mutant_residue + wt_sequence[idx + 1 :]

    embeddings = extractor.extract_batch_embeddings(
        [wt_sequence, mutant_sequence], [position, position]
    )
    wt_emb, mut_emb = embeddings[0], embeddings[1]

    features = compute_derived_features(wt_emb, mut_emb)
    return {
        "wt_embedding": wt_emb,
        "mut_embedding": mut_emb,
        "mutant_sequence": mutant_sequence,
        **features,
    }


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    features: Dict[str, np.ndarray],
    norm_stats: Dict[str, np.ndarray] | None = None,
) -> Tuple[float, float]:
    """Return ``(forward_ddg, reverse_ddg)`` for one mutation.

    If the model was trained on normalised embeddings, the same training-split
    statistics are applied here; otherwise the raw embeddings are used, as in
    the published v1 pipeline.
    """

    def as_tensor(array, key: str | None = None) -> torch.Tensor:
        value = np.asarray(array, dtype=np.float32)
        if norm_stats is not None and key is not None:
            value = (value - norm_stats[f"{key}_mean"]) / norm_stats[f"{key}_std"]
        return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).unsqueeze(0)

    wt = as_tensor(features["wt_embedding"], "wt")
    mut = as_tensor(features["mut_embedding"], "mut")
    delta = as_tensor(features["delta"], "delta")
    abs_delta = as_tensor(features["abs_delta"], "abs_delta")
    cosine = torch.tensor([features["cosine_similarity"]], dtype=torch.float32)
    l2 = torch.tensor([features["l2_distance"]], dtype=torch.float32)

    forward, reverse = model.predict_antisymmetric(wt, mut, delta, abs_delta, cosine, l2)
    return float(forward.item()), float(reverse.item())
