"""K50 dataset cleaning and validation.

This is a direct port of ``notebooks/data_cleaning&validation.ipynb``.  The
logic is unchanged: the only differences are that paths now come from the
config object and the module exposes a single ``clean_dataset`` entry point.

Pipeline:
    1. Load the raw K50 dG dataset
    2. Keep the columns we need
    3. Filter to single-point substitutions
    4. Parse mutation annotations
    5. Reconstruct wild-type sequences
    6. Validate every mutation against both sequences
    7. Classify stability
    8. Standardise column names and export
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

log = logging.getLogger(__name__)

# Mutation strings look like "A123G": wild-type residue, position, mutant residue.
MUTATION_PATTERN = re.compile(r"([A-Za-z]+)(\d+)([A-Za-z]+)")

FEATURES_TO_KEEP = [
    "name",
    "aa_seq",
    "ddG_ML",
    "mut_type",
    "WT_name",
    "WT_cluster",
]

FINAL_COLUMNS = [
    "name",
    "wt_name",
    "wt_cluster",
    "wt_seq",
    "mut_seq",
    "mut_type",
    "wt_res",
    "pos",
    "mut_res",
    "ddG",
    "stability_class",
    "is_valid_mutation",
]


# ---------------------------------------------------------------------------
# Loading and filtering
# ---------------------------------------------------------------------------


def load_k50_dataset(filepath: Path) -> pd.DataFrame:
    """Load the raw K50 CSV, failing loudly if it is missing or empty."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {filepath}. Run `mutex download` first."
        )

    df = pd.read_csv(filepath)
    if df.empty:
        raise ValueError("Loaded dataset is empty")

    log.info("Loaded dataset shape: %s", df.shape)
    return df


def select_features(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    """Keep only the columns needed downstream."""
    missing = set(features) - set(df.columns)
    if missing:
        raise KeyError(f"Missing features in dataset: {missing}")
    return df[features].copy()


def filter_single_point_mutations(df: pd.DataFrame) -> pd.DataFrame:
    """Drop wild-type rows, multi-mutants and indels.

    Wild-type rows carry no mutation, multi-mutants (``A1G:T2A``) are a
    different modelling problem, and indels need different handling than
    substitutions.
    """
    df = df.copy()
    df["mut_type"] = df["mut_type"].astype(str).str.strip()

    not_wt = ~df["mut_type"].str.lower().eq("wt")
    not_multiple = ~df["mut_type"].str.contains(":", na=False)
    not_indel = ~df["mut_type"].str.startswith(("del", "ins"), na=False)

    filtered = df[not_wt & not_multiple & not_indel].copy()
    log.info(
        "Single-point filter: %d -> %d rows (removed %d)",
        len(df),
        len(filtered),
        len(df) - len(filtered),
    )
    return filtered


# ---------------------------------------------------------------------------
# Mutation parsing
# ---------------------------------------------------------------------------


def parse_mutation(mutation_str: str) -> Optional[Tuple[str, int, str]]:
    """Split ``"A123G"`` into ``("A", 123, "G")``; returns None if malformed.

    The returned position is 1-indexed, as written in the annotation.
    """
    match = MUTATION_PATTERN.match(mutation_str)
    if not match:
        return None
    wt_residue, position, mut_residue = match.groups()
    return wt_residue, int(position), mut_residue


def annotate_mutations(df: pd.DataFrame) -> pd.DataFrame:
    """Expand ``mut_type`` into residue/position/residue columns."""
    df = df.copy()
    parsed = df["mut_type"].apply(parse_mutation)

    df = df[parsed.notna()].copy()
    parsed = parsed[parsed.notna()]

    df["wt_residue"] = parsed.apply(lambda x: x[0])
    df["mutation_position"] = parsed.apply(lambda x: x[1])
    df["mutated_residue"] = parsed.apply(lambda x: x[2])

    log.info("Parsed %d mutation annotations", len(df))
    return df


# ---------------------------------------------------------------------------
# Wild-type reconstruction and validation
# ---------------------------------------------------------------------------


def reconstruct_wt_sequence(mutant_seq: str, mutation_str: str) -> Optional[str]:
    """Undo a mutation to recover the wild-type sequence.

    Returns None when the position is out of bounds or the mutant sequence
    does not actually carry the annotated mutant residue, which means the
    annotation cannot be trusted.
    """
    parsed = MUTATION_PATTERN.match(mutation_str)
    if not parsed:
        return None

    wt_residue, position, mut_residue = parsed.groups()
    idx = int(position) - 1  # 1-indexed annotation -> 0-indexed string

    if idx < 0 or idx >= len(mutant_seq):
        return None
    if mutant_seq[idx] != mut_residue:
        return None

    return mutant_seq[:idx] + wt_residue + mutant_seq[idx + 1 :]


def add_wt_sequences(df: pd.DataFrame) -> pd.DataFrame:
    """Add the reconstructed ``WT_sequence`` column."""
    df = df.copy()
    df["WT_sequence"] = df.apply(
        lambda row: reconstruct_wt_sequence(row["aa_seq"], row["mut_type"]),
        axis=1,
    )
    log.info(
        "Reconstructed %d/%d wild-type sequences",
        int(df["WT_sequence"].notna().sum()),
        len(df),
    )
    return df


def validate_mutation(mutant_seq: str, wt_seq: str, mutation_str: str) -> bool:
    """Check the annotation against both sequences.

    Guards against data-entry and alignment errors, which would otherwise
    train the model on corrupted examples.
    """
    parsed = MUTATION_PATTERN.match(mutation_str)
    if not parsed:
        return False

    wt_residue, position, mut_residue = parsed.groups()
    idx = int(position) - 1

    if idx < 0 or idx >= len(mutant_seq):
        return False
    if mutant_seq[idx] != mut_residue:
        return False
    if wt_seq[idx] != wt_residue:
        return False
    return True


def add_validation_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag each row with whether its annotation is self-consistent."""
    df = df.copy()
    df = df[df["WT_sequence"].notna()].copy()
    df["is_valid_mutation"] = df.apply(
        lambda row: validate_mutation(row["aa_seq"], row["WT_sequence"], row["mut_type"]),
        axis=1,
    )
    log.info(
        "Validation: %d valid, %d invalid",
        int(df["is_valid_mutation"].sum()),
        int((~df["is_valid_mutation"]).sum()),
    )
    return df


# ---------------------------------------------------------------------------
# Classification and export
# ---------------------------------------------------------------------------


def classify_stability(df: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """Label mutations stabilizing (0) or destabilizing (1).

    ddG < 0 means the mutation lowers the folded-state free energy, i.e. the
    protein becomes more stable.
    """
    df = df.copy()
    df["ddG"] = df["ddG_ML"]
    df["stability_class"] = (df["ddG"] >= threshold).astype(int)

    counts = df["stability_class"].value_counts().sort_index()
    log.info(
        "Stability classes (threshold=%.2f): stabilizing=%d destabilizing=%d",
        threshold,
        int(counts.get(0, 0)),
        int(counts.get(1, 0)),
    )
    return df


def prepare_final_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Rename and reorder columns into the canonical cleaned schema."""
    df = df.rename(
        columns={
            "aa_seq": "mut_seq",
            "WT_sequence": "wt_seq",
            "WT_cluster": "wt_cluster",
            "WT_name": "wt_name",
            "mutation_position": "pos",
            "mutated_residue": "mut_res",
            "wt_residue": "wt_res",
        }
    )

    missing = set(FINAL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[FINAL_COLUMNS]
    log.info("Final dataset shape: %s", df.shape)
    return df


def clean_dataset(
    raw_path: Path,
    output_path: Path,
    stability_threshold: float = 0.0,
    drop_invalid: bool = True,
) -> pd.DataFrame:
    """Run the whole cleaning pipeline and write the cleaned CSV."""
    df = load_k50_dataset(raw_path)
    df = select_features(df, FEATURES_TO_KEEP)
    df = filter_single_point_mutations(df)
    df = annotate_mutations(df)
    df = add_wt_sequences(df)
    df = add_validation_flags(df)
    df = classify_stability(df, threshold=stability_threshold)
    df = prepare_final_dataset(df)

    if drop_invalid:
        before = len(df)
        df = df[df["is_valid_mutation"]].copy()
        if before != len(df):
            log.info("Dropped %d rows that failed validation", before - len(df))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info("Wrote %d cleaned rows to %s", len(df), output_path)
    return df


def summary_statistics(df: pd.DataFrame) -> dict:
    """Compact summary used by the CLI and the EDA stage."""
    seq_lengths = df["mut_seq"].str.len()
    return {
        "total_mutations": int(len(df)),
        "unique_wt_proteins": int(df["wt_name"].nunique()),
        "unique_clusters": int(df["wt_cluster"].nunique()),
        "stability_counts": df["stability_class"].value_counts().sort_index().to_dict(),
        "ddG_mean": float(df["ddG"].mean()),
        "ddG_std": float(df["ddG"].std()),
        "ddG_min": float(df["ddG"].min()),
        "ddG_max": float(df["ddG"].max()),
        "pos_min": int(df["pos"].min()),
        "pos_max": int(df["pos"].max()),
        "seq_len_min": int(seq_lengths.min()),
        "seq_len_max": int(seq_lengths.max()),
        "seq_len_mean": float(seq_lengths.mean()),
    }
