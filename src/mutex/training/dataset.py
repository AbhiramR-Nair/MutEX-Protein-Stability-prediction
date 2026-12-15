"""PyTorch dataset over the cached HDF5 embeddings.

Rows are read lazily so the full embedding set never has to fit in RAM, which
matters at 1280 dimensions where the training split alone is several GB.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

REQUIRED_KEYS = (
    "wt_embeddings",
    "mut_embeddings",
    "delta_embeddings",
    "abs_delta_embeddings",
    "cosine_similarities",
    "l2_distances",
    "ddg_values",
)


class MutationEmbeddingDataset(Dataset):
    """Serves ``(wt, mut, delta, abs_delta, cos, l2, ddg)`` tuples.

    Normalisation uses training-split statistics for every split, so no
    validation or test information reaches the inputs.
    """

    def __init__(
        self,
        split: str,
        data_dir: Path,
        norm_stats: Optional[Dict[str, np.ndarray]] = None,
        normalize: bool = True,
    ) -> None:
        self.split = split
        self.h5_path = Path(data_dir) / f"{split}_embeddings.h5"
        self.normalize = normalize
        self.norm_stats = norm_stats
        self._file: Optional[h5py.File] = None

        if not self.h5_path.exists():
            raise FileNotFoundError(
                f"No embeddings for split {split!r} at {self.h5_path}. "
                "Run the `embed` stage first."
            )

        with h5py.File(self.h5_path, "r") as f:
            missing = [k for k in REQUIRED_KEYS if k not in f]
            if missing:
                raise ValueError(f"Missing datasets in {self.h5_path}: {missing}")
            self.n_samples = int(f.attrs.get("rows_written", f["wt_embeddings"].shape[0]))
            self.embedding_dim = int(f["wt_embeddings"].shape[1])

        if self.normalize and self.norm_stats is None:
            raise ValueError(
                f"Normalisation requested for split {split!r} but no training "
                "statistics were supplied."
            )

        log.info(
            "%s: %d samples, dim=%d, normalisation=%s",
            split,
            self.n_samples,
            self.embedding_dim,
            "on" if self.normalize else "off",
        )

    def __len__(self) -> int:
        return self.n_samples

    def _handle(self) -> h5py.File:
        # Opened lazily per worker process: h5py handles are not fork-safe.
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        return self._file

    def _get(self, name: str, key: str, idx: int) -> torch.Tensor:
        value = self._handle()[name][idx].astype(np.float32)
        if self.normalize and self.norm_stats is not None:
            value = (value - self.norm_stats[f"{key}_mean"]) / self.norm_stats[f"{key}_std"]
        return torch.from_numpy(np.ascontiguousarray(value))

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        f = self._handle()
        return (
            self._get("wt_embeddings", "wt", idx),
            self._get("mut_embeddings", "mut", idx),
            self._get("delta_embeddings", "delta", idx),
            self._get("abs_delta_embeddings", "abs_delta", idx),
            torch.tensor(f["cosine_similarities"][idx], dtype=torch.float32),
            torch.tensor(f["l2_distances"][idx], dtype=torch.float32),
            torch.tensor(f["ddg_values"][idx], dtype=torch.float32),
        )

    def stats(self) -> Dict[str, float]:
        with h5py.File(self.h5_path, "r") as f:
            n = self.n_samples
            ddg = f["ddg_values"][:n]
            cos = f["cosine_similarities"][:n]
            l2 = f["l2_distances"][:n]
        return {
            "n_samples": int(n),
            "ddg_mean": float(ddg.mean()),
            "ddg_std": float(ddg.std()),
            "ddg_min": float(ddg.min()),
            "ddg_max": float(ddg.max()),
            "cosine_mean": float(cos.mean()),
            "l2_mean": float(l2.mean()),
        }

    def __del__(self) -> None:
        if getattr(self, "_file", None) is not None:
            try:
                self._file.close()
            except Exception:
                pass
