"""Training and evaluation figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history: Dict[str, list], save_path: Path) -> Path:
    """Loss and validation correlation across both training phases."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    steps = range(1, len(history["epoch"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(steps, history["train_huber"], label="train Huber")
    axes[0].plot(steps, history["val_loss"], label="val loss")
    axes[0].set_xlabel("training step (epochs, both phases)")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(steps, history["train_pearson"], label="train PCC")
    axes[1].plot(steps, history["val_pearson"], label="val PCC")
    axes[1].set_xlabel("training step")
    axes[1].set_title("Pearson correlation")
    axes[1].legend()

    axes[2].plot(steps, history["train_antisym"], color="darkorange")
    axes[2].set_xlabel("training step")
    axes[2].set_title("Antisymmetry penalty")

    # Mark where phase 2 begins.
    phases = np.asarray(history["phase"])
    if (phases == 2).any():
        boundary = int(np.argmax(phases == 2)) + 1
        for ax in axes:
            ax.axvline(boundary, color="grey", linestyle=":", label="phase 2")

    plt.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    return save_path


def plot_evaluation(
    targets: np.ndarray,
    predictions: np.ndarray,
    reverse_predictions: np.ndarray | None,
    results: Dict,
    save_path: Path,
) -> Path:
    """Predicted vs experimental, the antisymmetry check and residuals."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n_panels = 3 if reverse_predictions is not None else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(6.5 * n_panels, 5.5))

    metrics = results.get("test", {})
    errors = np.abs(targets - predictions)
    scatter = axes[0].scatter(
        targets, predictions, c=errors, cmap="viridis", alpha=0.6,
        s=18, edgecolors="black", linewidths=0.3,
    )
    limits = [min(targets.min(), predictions.min()), max(targets.max(), predictions.max())]
    axes[0].plot(limits, limits, "r--", label="perfect prediction")
    axes[0].set_xlabel("experimental ΔΔG (kcal/mol)")
    axes[0].set_ylabel("predicted ΔΔG (kcal/mol)")
    axes[0].set_title("Predicted vs experimental")
    axes[0].text(
        0.05, 0.95,
        f"PCC = {metrics.get('pearson', float('nan')):.3f}\n"
        f"RMSE = {metrics.get('rmse', float('nan')):.3f}\n"
        f"MAE = {metrics.get('mae', float('nan')):.3f}\n"
        f"n = {len(targets)}",
        transform=axes[0].transAxes, va="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
    )
    axes[0].legend(loc="lower right")
    fig.colorbar(scatter, ax=axes[0], label="|error|")

    residuals = targets - predictions
    axes[1].hist(residuals, bins=40, color="steelblue", edgecolor="black", alpha=0.8)
    axes[1].axvline(0, color="green", linestyle="--")
    axes[1].set_xlabel("residual (experimental - predicted)")
    axes[1].set_title("Residual distribution")
    axes[1].text(
        0.05, 0.95,
        f"mean = {residuals.mean():.3f}\nstd = {residuals.std():.3f}\n"
        f"MAE = {np.abs(residuals).mean():.3f}",
        transform=axes[1].transAxes, va="top",
        bbox=dict(boxstyle="round", facecolor="honeydew", alpha=0.8),
    )

    if reverse_predictions is not None:
        anti = results.get("antisymmetry", {})
        bias = np.abs(predictions + reverse_predictions)
        sc = axes[2].scatter(
            predictions, -reverse_predictions, c=bias, cmap="coolwarm",
            alpha=0.6, s=18, edgecolors="black", linewidths=0.3,
        )
        lim = [
            min(predictions.min(), (-reverse_predictions).min()),
            max(predictions.max(), (-reverse_predictions).max()),
        ]
        axes[2].plot(lim, lim, "r--", label="perfect antisymmetry")
        axes[2].set_xlabel("ΔΔG(WT→Mut)")
        axes[2].set_ylabel("-ΔΔG(Mut→WT)")
        axes[2].set_title("Antisymmetry check")
        axes[2].text(
            0.05, 0.95,
            f"PCC = {anti.get('correlation', float('nan')):.3f}\n"
            f"mean bias = {anti.get('mean_bias', float('nan')):.4f}\n"
            f"|bias| = {anti.get('abs_bias', float('nan')):.4f}",
            transform=axes[2].transAxes, va="top",
            bbox=dict(boxstyle="round", facecolor="lightcyan", alpha=0.8),
        )
        axes[2].legend(loc="lower right")
        fig.colorbar(sc, ax=axes[2], label="|forward + reverse|")

    plt.tight_layout()
    fig.savefig(save_path, dpi=130)
    plt.close(fig)
    return save_path
