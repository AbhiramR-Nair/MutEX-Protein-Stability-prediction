"""Configuration for the MutEX pipeline.

Every stage of the pipeline reads its settings from a single ``MutexConfig``
object, which is loaded from a YAML file in ``configs/``.  Switching the
protein language model from ESM-2 8M to ESM-2 650M is therefore a one-line
change, and no dimension is ever hardcoded: the embedding dimension and layer
count are read from the ESM model registry below.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# ---------------------------------------------------------------------------
# ESM-2 model registry
# ---------------------------------------------------------------------------
# Each entry maps the short name used in configs to the fair-esm loader name,
# its layer count and its embedding dimension.  These are properties of the
# pretrained checkpoints, not choices we are free to make.


@dataclass(frozen=True)
class ESMModelSpec:
    key: str
    esm_name: str
    num_layers: int
    embedding_dim: int


ESM_MODELS: Dict[str, ESMModelSpec] = {
    "8M": ESMModelSpec("8M", "esm2_t6_8M_UR50D", 6, 320),
    "35M": ESMModelSpec("35M", "esm2_t12_35M_UR50D", 12, 480),
    "150M": ESMModelSpec("150M", "esm2_t30_150M_UR50D", 30, 640),
    "650M": ESMModelSpec("650M", "esm2_t33_650M_UR50D", 33, 1280),
}


def resolve_esm_model(key: str) -> ESMModelSpec:
    """Look up an ESM-2 model by its short name (``8M``, ``35M``, ...)."""
    normalised = str(key).strip().upper()
    if normalised not in ESM_MODELS:
        raise KeyError(
            f"Unknown ESM model {key!r}. Available: {sorted(ESM_MODELS)}"
        )
    return ESM_MODELS[normalised]


# ---------------------------------------------------------------------------
# Stage configurations
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Raw data download, cleaning and splitting."""

    # Zenodo record for Tsuboyama et al. 2023 (K50 mega-scale stability data).
    zenodo_record: str = "7992926"
    raw_filename: str = "K50_dG_Dataset1_Dataset2.csv"
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    cleaned_filename: str = "k50_cleaned.csv"

    # Mutations with ddG below this threshold are labelled stabilizing (0).
    stability_threshold: float = 0.0

    # Subsetting.  The full cleaned dataset is ~375k mutations, which is far
    # too slow to embed on a laptop CPU.  ``subset_size`` draws a
    # cluster-balanced sample; set it to null/None for the full dataset.
    subset_size: Optional[int] = 50_000
    subset_seed: int = 42


@dataclass
class EmbeddingConfig:
    """ESM-2 embedding extraction."""

    esm_model: str = "8M"
    # Number of final transformer layers to mean-pool over.
    num_layers_to_average: int = 4
    batch_size: int = 16
    device: str = "auto"  # auto | cpu | cuda
    output_dir: Path = Path("data/embeddings")
    # Rows written per HDF5 flush; also the resume granularity.
    chunk_size: int = 512

    # The cleaned dataset stores 1-indexed mutation positions.  ESM prepends a
    # <cls> token, so the residue at 1-indexed position p sits at token index
    # p.  The original notebooks used ``p + 1``, which embedded the *following*
    # residue.  Set ``legacy_position_offset: true`` only to reproduce the
    # published v1 numbers; new runs should leave it false.
    legacy_position_offset: bool = False


@dataclass
class ModelConfig:
    """Downstream predictor architecture."""

    variant: str = "model_2"  # model_1 | model_2
    attention_kernel: int = 9
    hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    dropout_rate: float = 0.3


@dataclass
class TrainingConfig:
    """Two-phase training schedule, unchanged from the published pipeline."""

    lr_phase1: float = 3e-4
    lr_phase2: float = 1e-5
    epochs_phase1: int = 30
    epochs_phase2: int = 20
    batch_size: int = 128
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    # Weight on the antisymmetry regulariser (Model 2 only).
    lambda_antisym: float = 0.02
    patience_phase1: int = 10
    patience_phase2: int = 7
    min_delta: float = 0.002
    num_workers: int = 0
    seed: int = 42

    # Z-score the embeddings using training-split statistics.  The published
    # v1 runs trained on raw embeddings, so this defaults to false to keep new
    # runs comparable with them; turning it on usually helps convergence.
    normalize_embeddings: bool = False
    device: str = "auto"
    save_dir: Path = Path("results")


@dataclass
class MutexConfig:
    """Top-level configuration object."""

    name: str = "mutex"
    data: DataConfig = field(default_factory=DataConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # -- convenience -------------------------------------------------------

    @property
    def esm(self) -> ESMModelSpec:
        return resolve_esm_model(self.embedding.esm_model)

    @property
    def embedding_dim(self) -> int:
        return self.esm.embedding_dim

    @property
    def cleaned_path(self) -> Path:
        return self.data.processed_dir / self.data.cleaned_filename

    @property
    def raw_path(self) -> Path:
        return self.data.raw_dir / self.data.raw_filename

    @property
    def embedding_dir(self) -> Path:
        """Embeddings are kept per ESM model so runs never overwrite each other."""
        return self.embedding.output_dir / f"esm2_{self.esm.key.lower()}"

    @property
    def run_dir(self) -> Path:
        return self.training.save_dir / f"{self.model.variant}_esm2_{self.esm.key.lower()}"

    def to_dict(self) -> Dict[str, Any]:
        return _stringify(asdict(self))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _stringify(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _stringify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify(v) for v in obj]
    return obj


def _coerce(section_cls, values: Dict[str, Any]):
    """Build a dataclass from a dict, converting Path-typed fields."""
    kwargs: Dict[str, Any] = {}
    annotations = section_cls.__dataclass_fields__
    for key, value in values.items():
        if key not in annotations:
            raise KeyError(f"Unknown option {key!r} for {section_cls.__name__}")
        field_type = annotations[key].type
        if value is not None and "Path" in str(field_type):
            value = Path(value)
        kwargs[key] = value
    return section_cls(**kwargs)


def _load_raw(path: Path, _seen: Optional[set] = None) -> Dict[str, Any]:
    """Read a YAML config, resolving a chain of ``defaults:`` parents."""
    path = Path(path).resolve()
    _seen = _seen or set()
    if path in _seen:
        raise ValueError(f"Circular `defaults` reference at {path}")
    _seen.add(path)

    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("defaults", None)
    if parent:
        base = _load_raw(path.parent / parent, _seen)
        raw = _deep_merge(base, raw)
    return raw


def load_config(path: str | Path) -> MutexConfig:
    """Load a YAML config, applying ``defaults`` inheritance if present."""
    raw = _load_raw(Path(path))

    return MutexConfig(
        name=raw.get("name", "mutex"),
        data=_coerce(DataConfig, raw.get("data", {})),
        embedding=_coerce(EmbeddingConfig, raw.get("embedding", {})),
        model=_coerce(ModelConfig, raw.get("model", {})),
        training=_coerce(TrainingConfig, raw.get("training", {})),
    )


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
