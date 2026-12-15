"""Cluster-level train/val/test splitting and subset sampling.

Splits are made at the *cluster* level, never at the mutation level.  A random
mutation-level split would put homologous proteins in both train and test,
which inflates reported performance by a wide margin and hides the model's
inability to generalise to unseen folds.

The cluster lists below are the ones used for the published v1 results and are
kept verbatim so that new runs remain comparable to them.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd

log = logging.getLogger(__name__)

# Cluster assignments from the published pipeline (~80/10/10 by cluster).
TRAIN_CLUSTERS: List = [
    23, 3, 186, 100, 119, 174, "HHH", 146, 225, "81", "47", 123, 29, 142, 181,
    223, "53", 155, 213, "99", 113, 16, 224, 147, "9", 150, "56", "49", 196,
    107, 226, 232, 169, 191, 163, 127, "EEHEE", 161, "4", 11, 179, 28, "87",
    "73", 112, 120, "50", 104, 128, 168, 231, "59", 109, 38, "76", "96", 199,
    192, "93", 185, "EEHH", 210, "EHEE", 30, "62", 173, 206, "48", 190, "45",
    "74", 205, 27, 158, "97", 208, 215, "72", 166, 152, "89", 101, 194, 139,
    102, 145, "65", "58", "44", "92", 24, "40", 36, "hall", 135, 209, 230,
    "71", 121, "5", 193, "64",
]

VAL_CLUSTERS: List = [34, 164, 20, "7", 15, 149, 105]

TEST_CLUSTERS: List = [
    170, 117, 202, 132, 218, "88", 156, "57", 114, 32, "95", "HEEH", 184, 129,
    "67", "51", "55", 4, 227,
]

SPLITS = ("train", "val", "test")


def _normalise(values) -> set:
    """Cluster ids appear as both ints and strings; compare them as strings."""
    return {str(v).strip() for v in values}


def assign_splits(df: pd.DataFrame, cluster_column: str = "wt_cluster") -> pd.DataFrame:
    """Add a ``split`` column based on the published cluster assignment.

    Clusters not named in any list default to ``train``, matching the original
    behaviour.
    """
    df = df.copy()
    clusters = df[cluster_column].astype(str).str.strip()

    df["split"] = "train"
    df.loc[clusters.isin(_normalise(VAL_CLUSTERS)), "split"] = "val"
    df.loc[clusters.isin(_normalise(TEST_CLUSTERS)), "split"] = "test"

    counts = df["split"].value_counts().to_dict()
    log.info(
        "Split sizes: train=%d val=%d test=%d",
        counts.get("train", 0),
        counts.get("val", 0),
        counts.get("test", 0),
    )
    _warn_on_leakage(df, cluster_column)
    return df


def _warn_on_leakage(df: pd.DataFrame, cluster_column: str) -> None:
    """Assert that no cluster appears in more than one split."""
    per_split = {
        split: set(df.loc[df["split"] == split, cluster_column].astype(str))
        for split in SPLITS
    }
    for a in SPLITS:
        for b in SPLITS:
            if a >= b:
                continue
            overlap = per_split[a] & per_split[b]
            if overlap:
                raise ValueError(
                    f"Cluster leakage between {a} and {b}: {sorted(overlap)[:5]}"
                )


def balanced_subset(
    df: pd.DataFrame,
    n_samples: Optional[int],
    seed: int = 42,
    cluster_column: str = "wt_cluster",
) -> pd.DataFrame:
    """Draw a cluster-balanced subset, preserving the split proportions.

    Embedding the full ~375k mutations takes weeks of laptop CPU time, so the
    default pipeline works on a subset.  Sampling is done per (split, cluster)
    so that every cluster keeps representation and the train/val/test ratio is
    unchanged; ``n_samples=None`` returns the full dataset.

    Each cluster's quota is proportional to its size but floored at one row,
    so small clusters are not sampled out of existence.
    """
    if n_samples is None or n_samples >= len(df):
        log.info("Using the full dataset (%d rows)", len(df))
        return df

    frames = []
    for split in SPLITS:
        split_df = df[df["split"] == split]
        if split_df.empty:
            continue

        # Keep each split's share of the total.
        split_quota = max(1, round(n_samples * len(split_df) / len(df)))
        clusters = split_df.groupby(cluster_column, sort=False)

        allocations: Dict = {}
        for cluster_id, group in clusters:
            share = len(group) / len(split_df)
            allocations[cluster_id] = max(1, int(round(split_quota * share)))

        # Trim or grow proportionally so the quota is met exactly.
        total = sum(allocations.values())
        if total > split_quota:
            # Remove from the largest allocations first, never below 1.
            for cluster_id in sorted(allocations, key=allocations.get, reverse=True):
                if total <= split_quota:
                    break
                reducible = allocations[cluster_id] - 1
                take = min(reducible, total - split_quota)
                allocations[cluster_id] -= take
                total -= take

        for cluster_id, group in clusters:
            take = min(allocations[cluster_id], len(group))
            frames.append(group.sample(n=take, random_state=seed))

    subset = pd.concat(frames).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    log.info(
        "Cluster-balanced subset: %d rows from %d (%d clusters retained)",
        len(subset),
        len(df),
        subset[cluster_column].nunique(),
    )
    return subset


def prepare_splits(
    df: pd.DataFrame,
    subset_size: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign splits, then optionally subsample."""
    df = assign_splits(df)
    df = balanced_subset(df, subset_size, seed=seed)
    return df
