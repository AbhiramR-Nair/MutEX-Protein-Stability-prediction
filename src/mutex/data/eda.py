"""Exploratory data analysis, as a reproducible script rather than a notebook.

Writes a JSON summary and a set of figures.  The findings that shaped the
pipeline are the ones worth re-checking on every new dataset version: the ddG
distribution and its class imbalance, the near-zero correlation between
sequence length and ddG, and above all the cluster imbalance that makes
cluster-level splitting mandatory.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # headless: no display needed on a laptop or server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def run_eda(df: pd.DataFrame, output_dir: Path) -> Dict:
    """Produce EDA figures and a summary dict."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seq_len = df["mut_seq"].str.len()
    cluster_sizes = df["wt_cluster"].value_counts()

    summary = {
        "n_mutations": int(len(df)),
        "n_wt_proteins": int(df["wt_name"].nunique()),
        "n_clusters": int(df["wt_cluster"].nunique()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "ddG": {
            "mean": float(df["ddG"].mean()),
            "std": float(df["ddG"].std()),
            "min": float(df["ddG"].min()),
            "max": float(df["ddG"].max()),
            "median": float(df["ddG"].median()),
        },
        "stability_class_fractions": (
            df["stability_class"].value_counts(normalize=True).sort_index().round(4).to_dict()
        ),
        "sequence_length": {
            "min": int(seq_len.min()),
            "max": int(seq_len.max()),
            "mean": float(seq_len.mean()),
            "std": float(seq_len.std()),
        },
        "cluster_sizes": {
            "mean": float(cluster_sizes.mean()),
            "median": float(cluster_sizes.median()),
            "max": int(cluster_sizes.max()),
            "min": int(cluster_sizes.min()),
        },
        "corr_seq_len_vs_ddG": float(np.corrcoef(seq_len, df["ddG"])[0, 1]),
        "corr_pos_vs_ddG": float(np.corrcoef(df["pos"], df["ddG"])[0, 1]),
    }

    _plot_overview(df, seq_len, cluster_sizes, output_dir)

    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("EDA summary written to %s", output_dir / "eda_summary.json")
    return summary


def _plot_overview(df, seq_len, cluster_sizes, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("K50 cleaned dataset overview", fontsize=15, fontweight="bold")

    axes[0, 0].hist(df["ddG"], bins=80, color="steelblue", edgecolor="black", alpha=0.8)
    axes[0, 0].axvline(0, color="red", linestyle="--", label="ddG = 0")
    axes[0, 0].set_xlabel("ddG (kcal/mol)")
    axes[0, 0].set_ylabel("count")
    axes[0, 0].set_title("ddG distribution")
    axes[0, 0].legend()

    counts = df["stability_class"].value_counts().sort_index()
    axes[0, 1].bar(
        ["stabilizing", "destabilizing"],
        [counts.get(0, 0), counts.get(1, 0)],
        color=["mediumseagreen", "indianred"],
        edgecolor="black",
    )
    axes[0, 1].set_title("Stability class balance")
    axes[0, 1].set_ylabel("count")

    axes[1, 0].hist(seq_len, bins=40, color="mediumpurple", edgecolor="black", alpha=0.8)
    axes[1, 0].set_xlabel("sequence length (aa)")
    axes[1, 0].set_title("Sequence lengths")

    top = cluster_sizes.head(30)
    axes[1, 1].bar(range(len(top)), top.values, color="darkorange", edgecolor="black")
    axes[1, 1].set_title("30 largest clusters (imbalance drives split strategy)")
    axes[1, 1].set_xlabel("cluster rank")
    axes[1, 1].set_ylabel("mutations")

    plt.tight_layout()
    fig.savefig(output_dir / "eda_overview.png", dpi=130)
    plt.close(fig)
