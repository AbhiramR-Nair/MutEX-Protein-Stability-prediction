"""HDF5 embedding store with resumable writes and streaming statistics.

Two changes from the notebook version, both forced by running on a laptop:

* **Resume.** Extraction writes in chunks and records how many rows are done,
  so a run interrupted after six hours picks up where it stopped instead of
  starting over.
* **Streaming normalisation statistics.** The notebook accumulated every
  training embedding in Python lists to compute the mean and standard
  deviation, which costs about 6 GB of RAM at 1280 dimensions.  Running sums
  give identical results in constant memory.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATURE_DATASETS = (
    "wt_embeddings",
    "mut_embeddings",
    "delta_embeddings",
    "abs_delta_embeddings",
)
SCALAR_DATASETS = ("cosine_similarities", "l2_distances", "ddg_values")

STATS_KEYS = ("wt", "mut", "delta", "abs_delta")


class RunningStats:
    """Mean and standard deviation over a stream of row batches."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.count = 0
        self._sum = np.zeros(dim, dtype=np.float64)
        self._sum_sq = np.zeros(dim, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        batch = np.asarray(batch, dtype=np.float64)
        self.count += batch.shape[0]
        self._sum += batch.sum(axis=0)
        self._sum_sq += np.square(batch).sum(axis=0)

    @property
    def mean(self) -> np.ndarray:
        if self.count == 0:
            return np.zeros(self.dim, dtype=np.float32)
        return (self._sum / self.count).astype(np.float32)

    @property
    def std(self) -> np.ndarray:
        if self.count == 0:
            return np.ones(self.dim, dtype=np.float32)
        variance = self._sum_sq / self.count - np.square(self._sum / self.count)
        variance = np.clip(variance, 0.0, None)
        return (np.sqrt(variance) + 1e-8).astype(np.float32)


class EmbeddingWriter:
    """Create or reopen a per-split HDF5 file and append rows to it."""

    def __init__(self, path: Path, n_samples: int, embedding_dim: int) -> None:
        self.path = Path(path)
        self.n_samples = n_samples
        self.embedding_dim = embedding_dim
        self.path.parent.mkdir(parents=True, exist_ok=True)

        self._file = h5py.File(self.path, "a")
        self._ensure_datasets()

    def _ensure_datasets(self) -> None:
        f = self._file
        for name in FEATURE_DATASETS:
            if name not in f:
                f.create_dataset(
                    name,
                    shape=(self.n_samples, self.embedding_dim),
                    dtype="float32",
                    chunks=(min(256, self.n_samples), self.embedding_dim),
                )
        for name in SCALAR_DATASETS:
            if name not in f:
                f.create_dataset(name, shape=(self.n_samples,), dtype="float32")

        if "rows_written" not in f.attrs:
            f.attrs["rows_written"] = 0
        f.attrs["n_samples"] = self.n_samples
        f.attrs["embedding_dim"] = self.embedding_dim

        existing = int(f.attrs["rows_written"])
        if existing:
            log.info("Resuming %s at row %d/%d", self.path.name, existing, self.n_samples)

    @property
    def rows_written(self) -> int:
        return int(self._file.attrs["rows_written"])

    def is_complete(self) -> bool:
        return self.rows_written >= self.n_samples

    def write_chunk(
        self,
        start: int,
        wt: np.ndarray,
        mut: np.ndarray,
        delta: np.ndarray,
        abs_delta: np.ndarray,
        cosine: np.ndarray,
        l2: np.ndarray,
        ddg: np.ndarray,
    ) -> None:
        end = start + len(wt)
        f = self._file
        f["wt_embeddings"][start:end] = wt
        f["mut_embeddings"][start:end] = mut
        f["delta_embeddings"][start:end] = delta
        f["abs_delta_embeddings"][start:end] = abs_delta
        f["cosine_similarities"][start:end] = cosine
        f["l2_distances"][start:end] = l2
        f["ddg_values"][start:end] = ddg

        f.attrs["rows_written"] = max(self.rows_written, end)
        f.flush()

    def write_norm_stats(self, stats: Dict[str, np.ndarray]) -> None:
        f = self._file
        if "norm_stats" in f:
            del f["norm_stats"]
        group = f.create_group("norm_stats")
        for key, value in stats.items():
            group.create_dataset(key, data=value)
        f.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "EmbeddingWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def iter_chunks(df: pd.DataFrame, chunk_size: int, start: int = 0) -> Iterator[Tuple[int, pd.DataFrame]]:
    """Yield ``(start_index, chunk)`` pairs from ``start`` onwards."""
    for begin in range(start, len(df), chunk_size):
        yield begin, df.iloc[begin : begin + chunk_size]


def compute_norm_stats_from_file(path: Path) -> Dict[str, np.ndarray]:
    """Compute streaming mean/std for each feature array in a finished file."""
    stats: Dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        n = int(f.attrs["rows_written"])
        dim = int(f.attrs["embedding_dim"])
        for key, dataset in zip(STATS_KEYS, FEATURE_DATASETS):
            running = RunningStats(dim)
            for begin in range(0, n, 4096):
                running.update(f[dataset][begin : min(begin + 4096, n)])
            stats[f"{key}_mean"] = running.mean
            stats[f"{key}_std"] = running.std
    return stats


def load_norm_stats(embedding_dir: Path) -> Optional[Dict[str, np.ndarray]]:
    """Load the saved training-set normalisation statistics, if present."""
    path = Path(embedding_dir) / "normalization_stats.npz"
    if not path.exists():
        return None
    loaded = np.load(path)
    return {key: loaded[key] for key in loaded.files}


def save_norm_stats(embedding_dir: Path, stats: Dict[str, np.ndarray]) -> Path:
    path = Path(embedding_dir) / "normalization_stats.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **stats)
    return path


def validate_split_file(path: Path) -> Dict[str, float]:
    """Sanity-check a finished embedding file.

    Catches the failure modes that silently ruin training: NaNs, cosine values
    outside [-1, 1], and variance collapse where most delta dimensions are
    identical across samples.
    """
    with h5py.File(path, "r") as f:
        n = int(f.attrs["rows_written"])
        if n == 0:
            raise ValueError(f"{path} contains no rows")

        sample = f["wt_embeddings"][: min(n, 4096)]
        if np.isnan(sample).any():
            raise ValueError(f"{path}: wild-type embeddings contain NaN")

        delta = f["delta_embeddings"][: min(n, 4096)]
        if np.isnan(delta).any():
            raise ValueError(f"{path}: delta embeddings contain NaN")

        cosines = f["cosine_similarities"][:n]
        if not ((cosines >= -1.01).all() and (cosines <= 1.01).all()):
            raise ValueError(f"{path}: cosine similarity outside [-1, 1]")

        delta_std = delta.std(axis=0)
        active = int((delta_std > 1e-6).sum())
        if active / len(delta_std) <= 0.5:
            raise ValueError(
                f"{path}: variance collapse, only {active}/{len(delta_std)} active dims"
            )

        l2 = f["l2_distances"][:n]
        return {
            "n_samples": n,
            "cosine_mean": float(cosines.mean()),
            "cosine_min": float(cosines.min()),
            "cosine_max": float(cosines.max()),
            "l2_mean": float(l2.mean()),
            "active_dims": active,
            "total_dims": int(len(delta_std)),
        }
