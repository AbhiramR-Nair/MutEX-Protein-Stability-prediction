"""Mutation parsing, validation and results formatting for the app."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

import pandas as pd

MUTATION_PATTERN = re.compile(r"^([A-Z])(\d+)([A-Z])$")
VALID_RESIDUES = set("ACDEFGHIKLMNPQRSTVWY")


def parse_mutation_code(code: str) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Parse ``"A23V"`` into ``("A", 23, "V")``.

    Returns ``(None, None, None)`` when the code is malformed, so the caller
    can report the problem rather than crash.
    """
    match = MUTATION_PATTERN.match(str(code).strip().upper())
    if not match:
        return None, None, None
    wt_res, position, mut_res = match.groups()
    return wt_res, int(position), mut_res


def validate_mutation(
    sequence: str,
    wt_res: Optional[str],
    position: Optional[int],
    mut_res: Optional[str],
) -> Optional[str]:
    """Return an error message, or None when the mutation is usable."""
    if wt_res is None or position is None or mut_res is None:
        return "Could not read the mutation. Use the format A23V."

    if not sequence:
        return "Enter a wild-type sequence."

    invalid = set(sequence) - VALID_RESIDUES
    if invalid:
        return f"Sequence contains non-standard residues: {sorted(invalid)}"

    if position < 1 or position > len(sequence):
        return f"Position {position} is outside the sequence (length {len(sequence)})."

    actual = sequence[position - 1]
    if actual != wt_res:
        return (
            f"The sequence has {actual} at position {position}, "
            f"but the mutation says {wt_res}."
        )

    if mut_res == wt_res:
        return "The mutant residue is the same as the wild-type residue."

    if mut_res not in VALID_RESIDUES:
        return f"{mut_res} is not a standard amino acid."

    return None


def classify(ddg: float, threshold: float = 0.0) -> str:
    """Label a predicted ΔΔG."""
    return "Stabilizing" if ddg < threshold else "Destabilizing"


def format_results_table(results: List[dict]) -> pd.DataFrame:
    """Turn accumulated predictions into a tidy, downloadable table."""
    rows = []
    for result in results:
        wt_res, position, mut_res = parse_mutation_code(result["mutation"])
        rows.append(
            {
                "Mutation": result["mutation"],
                "WT residue": wt_res,
                "Position": position,
                "Mutant residue": mut_res,
                "Predicted ΔΔG (kcal/mol)": round(result["predicted_ddg"], 4),
                "Reverse ΔΔG (kcal/mol)": round(result["reverse_ddg"], 4),
                "Antisymmetry bias": round(result["antisymmetry_bias"], 4),
                "Effect": result["effect"],
                "Cosine similarity": round(result["cosine_similarity"], 4),
                "L2 distance": round(result["l2_distance"], 4),
                "Sequence length": len(result["sequence"]),
            }
        )
    return pd.DataFrame(rows)
