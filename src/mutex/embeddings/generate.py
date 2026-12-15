"""Drive embedding extraction for every split, resumably."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from ..config import MutexConfig
from .extractor import ESM2EmbeddingExtractor, compute_derived_features_batch
from .store import (
    EmbeddingWriter,
    RunningStats,
    STATS_KEYS,
    iter_chunks,
    compute_norm_stats_from_file,
    save_norm_stats,
    validate_split_file,
)

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def generate_embeddings(config: MutexConfig, df: pd.DataFrame) -> Dict[str, dict]:
    """Extract and cache embeddings for every split in ``df``.

    Safe to re-run: completed splits are skipped and a partially written split
    resumes from its last flushed chunk.
    """
    output_dir = config.embedding_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    extractor = ESM2EmbeddingExtractor(
        esm_model=config.embedding.esm_model,
        device=config.embedding.device,
        num_layers_to_average=config.embedding.num_layers_to_average,
        legacy_position_offset=config.embedding.legacy_position_offset,
    )

    report: Dict[str, dict] = {}

    for split in SPLITS:
        split_df = df[df["split"] == split].reset_index(drop=True)
        if split_df.empty:
            log.warning("Split %s is empty, skipping", split)
            continue

        path = output_dir / f"{split}_embeddings.h5"
        with EmbeddingWriter(path, len(split_df), extractor.embedding_dim) as writer:
            if writer.is_complete():
                log.info("%s already complete (%d rows)", split, writer.rows_written)
            else:
                _extract_split(
                    writer=writer,
                    split=split,
                    split_df=split_df,
                    extractor=extractor,
                    batch_size=config.embedding.batch_size,
                    chunk_size=config.embedding.chunk_size,
                )

        report[split] = validate_split_file(path)
        log.info("%s: %s", split, report[split])

    # Normalisation statistics come from the training split only, so that no
    # information from validation or test leaks into the inputs.
    train_path = output_dir / "train_embeddings.h5"
    if train_path.exists():
        stats = compute_norm_stats_from_file(train_path)
        saved = save_norm_stats(output_dir, stats)
        with EmbeddingWriter(train_path, report["train"]["n_samples"], extractor.embedding_dim) as writer:
            writer.write_norm_stats(stats)
        log.info("Saved training normalisation statistics to %s", saved)

    metadata = {
        "esm_model": extractor.spec.esm_name,
        "esm_key": extractor.spec.key,
        "embedding_dim": extractor.embedding_dim,
        "layers_averaged": extractor.layers_to_extract,
        "legacy_position_offset": extractor.legacy_position_offset,
        "splits": report,
    }
    (output_dir / "embedding_config.json").write_text(json.dumps(metadata, indent=2))
    return report


def _extract_split(
    writer: EmbeddingWriter,
    split: str,
    split_df: pd.DataFrame,
    extractor: ESM2EmbeddingExtractor,
    batch_size: int,
    chunk_size: int,
) -> None:
    """Embed one split, flushing to disk every ``chunk_size`` rows."""
    start_row = writer.rows_written
    remaining = len(split_df) - start_row

    progress = tqdm(
        total=remaining,
        desc=f"{split} embeddings",
        unit="mut",
        initial=0,
    )

    for chunk_start, chunk in iter_chunks(split_df, chunk_size, start=start_row):
        # Batching sequences of similar length cuts padding waste, so sort the
        # chunk before encoding and scatter the results back into the original
        # row order afterwards.  Row order in the HDF5 file then matches the
        # cleaned CSV, which makes error analysis possible later.
        order = np.argsort(chunk["wt_seq"].str.len().to_numpy(), kind="stable")
        ordered = chunk.iloc[order]

        wt_parts, mut_parts = [], []
        for begin in range(0, len(ordered), batch_size):
            batch = ordered.iloc[begin : begin + batch_size]
            positions = batch["pos"].tolist()
            wt_parts.append(extractor.extract_batch_embeddings(batch["wt_seq"].tolist(), positions))
            mut_parts.append(extractor.extract_batch_embeddings(batch["mut_seq"].tolist(), positions))

        inverse = np.argsort(order, kind="stable")
        wt = np.vstack(wt_parts)[inverse]
        mut = np.vstack(mut_parts)[inverse]
        derived = compute_derived_features_batch(wt, mut)

        writer.write_chunk(
            start=chunk_start,
            wt=wt,
            mut=mut,
            delta=derived["delta"],
            abs_delta=derived["abs_delta"],
            cosine=derived["cosine_similarity"],
            l2=derived["l2_distance"],
            ddg=chunk["ddG"].to_numpy(dtype="float32"),
        )
        progress.update(len(chunk))

    progress.close()
