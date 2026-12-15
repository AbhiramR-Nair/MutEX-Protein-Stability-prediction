"""Evaluation metrics and early stopping."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.stats import pearsonr, spearmanr


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Pearson, Spearman, RMSE, MAE and sign accuracy.

    Sign accuracy asks the practical question: did we get the *direction* of
    the stability change right, stabilizing versus destabilizing?
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    pcc, pcc_pval = pearsonr(y_true, y_pred)
    scc, scc_pval = spearmanr(y_true, y_pred)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))

    true_signs = (y_true < 0).astype(int)
    pred_signs = (y_pred < 0).astype(int)
    accuracy = float(np.mean(true_signs == pred_signs))

    return {
        "pearson": float(pcc),
        "pearson_pval": float(pcc_pval),
        "spearman": float(scc),
        "spearman_pval": float(scc_pval),
        "rmse": rmse,
        "mae": mae,
        "accuracy": accuracy,
    }


def antisymmetry_metrics(
    forward_preds: np.ndarray, reverse_preds: np.ndarray
) -> Dict[str, float]:
    """How close the model comes to ΔΔG(WT→Mut) = -ΔΔG(Mut→WT).

    A thermodynamically consistent model has correlation near 1 and bias near
    0; a model that merely fits the data well can score high on Pearson while
    failing badly here.
    """
    forward_preds = np.asarray(forward_preds, dtype=np.float64)
    reverse_preds = np.asarray(reverse_preds, dtype=np.float64)

    correlation, _ = pearsonr(forward_preds, -reverse_preds)
    residual = forward_preds + reverse_preds

    return {
        "correlation": float(correlation),
        "mean_bias": float(np.mean(residual)),
        "abs_bias": float(np.mean(np.abs(residual))),
    }


class EarlyStopping:
    """Stop when validation Pearson correlation stops improving.

    Correlation rather than loss, because ranking mutations correctly is what
    the model is for.
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.001) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = -np.inf
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch
            return False

        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
            return True
        return False
