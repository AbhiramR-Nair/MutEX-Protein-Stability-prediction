"""Two-phase training loop.

Phase 1 trains at a high learning rate until validation correlation plateaus;
phase 2 reloads the best checkpoint and fine-tunes at a much lower rate.  Both
phases early-stop on validation Pearson correlation.  This schedule is
unchanged from the published pipeline.
"""

from __future__ import annotations

import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..config import MutexConfig
from .losses import DDGLoss
from .metrics import EarlyStopping, antisymmetry_metrics, compute_metrics

log = logging.getLogger(__name__)


def resolve_device(preference: str = "auto") -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def set_seed(seed: int) -> None:
    """Make a run reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_device(batch: Tuple[torch.Tensor, ...], device: torch.device):
    return tuple(t.to(device, non_blocking=True) for t in batch)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: DDGLoss,
    device: torch.device,
    gradient_clip: float,
    scaler: Optional["torch.cuda.amp.GradScaler"] = None,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """One training pass; returns ``(losses, metrics)``."""
    model.train()

    totals = {"total": 0.0, "huber": 0.0, "antisym": 0.0}
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    use_amp = scaler is not None and device.type == "cuda"

    for batch in tqdm(dataloader, desc="Training", leave=False):
        wt, mut, delta, delta_abs, cos, l2, ddg = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            if criterion.uses_antisymmetry:
                pred_fwd, pred_rev = model.predict_antisymmetric(
                    wt, mut, delta, delta_abs, cos, l2
                )
            else:
                pred_fwd = model(wt, mut, delta, delta_abs, cos, l2)
                pred_rev = None

            total_loss, huber_loss, antisym_loss = criterion(pred_fwd, ddg, pred_rev)

        if use_amp:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()

        totals["total"] += float(total_loss.item())
        totals["huber"] += float(huber_loss.item())
        totals["antisym"] += float(antisym_loss.item())
        all_preds.append(pred_fwd.detach().float().cpu().numpy())
        all_targets.append(ddg.detach().float().cpu().numpy())

    n_batches = max(1, len(dataloader))
    losses = {k: v / n_batches for k, v in totals.items()}
    metrics = compute_metrics(np.concatenate(all_targets), np.concatenate(all_preds))
    return losses, metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: DDGLoss,
    device: torch.device,
    collect_antisymmetry: bool = False,
) -> Tuple[float, Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate on a split; optionally also collect reverse predictions."""
    model.eval()

    total_loss = 0.0
    preds: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    reverses: List[np.ndarray] = []

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        wt, mut, delta, delta_abs, cos, l2, ddg = _to_device(batch, device)

        if collect_antisymmetry:
            pred_fwd, pred_rev = model.predict_antisymmetric(
                wt, mut, delta, delta_abs, cos, l2
            )
            reverses.append(pred_rev.float().cpu().numpy())
        else:
            pred_fwd = model(wt, mut, delta, delta_abs, cos, l2)

        loss, _, _ = criterion(pred_fwd, ddg, None)
        total_loss += float(loss.item())
        preds.append(pred_fwd.float().cpu().numpy())
        targets.append(ddg.float().cpu().numpy())

    n_batches = max(1, len(dataloader))
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)

    arrays = {"predictions": y_pred, "targets": y_true}
    if collect_antisymmetry:
        arrays["reverse_predictions"] = np.concatenate(reverses)

    return total_loss / n_batches, compute_metrics(y_true, y_pred), arrays


def _run_phase(
    *,
    phase: int,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: DDGLoss,
    device: torch.device,
    config: MutexConfig,
    epochs: int,
    lr: float,
    patience: int,
    checkpoint_path: Path,
    history: Dict[str, list],
) -> float:
    """Run one training phase; returns the best validation correlation."""
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=config.training.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(2, patience // 3)
    )
    stopper = EarlyStopping(patience=patience, min_delta=config.training.min_delta)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    log.info("Phase %d: lr=%g, up to %d epochs", phase, lr, epochs)

    for epoch in range(1, epochs + 1):
        started = time.time()
        losses, train_metrics = train_epoch(
            model, train_loader, optimizer, criterion, device,
            config.training.gradient_clip, scaler,
        )
        val_loss, val_metrics, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["pearson"])

        history["phase"].append(phase)
        history["epoch"].append(epoch)
        history["train_loss"].append(losses["total"])
        history["train_huber"].append(losses["huber"])
        history["train_antisym"].append(losses["antisym"])
        history["train_pearson"].append(train_metrics["pearson"])
        history["val_loss"].append(val_loss)
        history["val_pearson"].append(val_metrics["pearson"])

        log.info(
            "Phase %d epoch %3d/%d: huber=%.4f antisym=%.4f val_loss=%.4f val_PCC=%.3f (%.1fs)",
            phase, epoch, epochs, losses["huber"], losses["antisym"],
            val_loss, val_metrics["pearson"], time.time() - started,
        )

        improved = val_metrics["pearson"] > stopper.best_score + config.training.min_delta
        should_stop = stopper(val_metrics["pearson"], epoch)

        if improved:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "embedding_dim": model.embedding_dim,
                    "variant": config.model.variant,
                    "esm_model": config.esm.esm_name,
                    "esm_key": config.esm.key,
                    "hidden_dims": config.model.hidden_dims,
                    "attention_kernel": config.model.attention_kernel,
                    "normalize_embeddings": config.training.normalize_embeddings,
                    "epoch": epoch,
                    "phase": phase,
                    "val_pearson": val_metrics["pearson"],
                },
                checkpoint_path,
            )
            log.info("  saved checkpoint (val_PCC=%.3f)", val_metrics["pearson"])

        if should_stop:
            log.info("  early stopping at epoch %d (best epoch %d)", epoch, stopper.best_epoch)
            break

    return stopper.best_score


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: MutexConfig,
) -> Dict[str, list]:
    """Train through both phases and leave the best checkpoint on disk."""
    device = resolve_device(config.training.device)
    set_seed(config.training.seed)

    model = model.to(device)
    uses_antisym = config.model.variant == "model_2" and config.training.lambda_antisym > 0
    criterion = DDGLoss(
        lambda_antisym=config.training.lambda_antisym if uses_antisym else 0.0
    )

    save_dir = config.run_dir
    save_dir.mkdir(parents=True, exist_ok=True)

    history: Dict[str, list] = {
        key: [] for key in (
            "phase", "epoch", "train_loss", "train_huber", "train_antisym",
            "train_pearson", "val_loss", "val_pearson",
        )
    }

    phase1_ckpt = save_dir / "best_model_phase1.pt"
    final_ckpt = save_dir / "best_model_final.pt"

    _run_phase(
        phase=1, model=model, train_loader=train_loader, val_loader=val_loader,
        criterion=criterion, device=device, config=config,
        epochs=config.training.epochs_phase1, lr=config.training.lr_phase1,
        patience=config.training.patience_phase1, checkpoint_path=phase1_ckpt,
        history=history,
    )

    if phase1_ckpt.exists():
        checkpoint = torch.load(phase1_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        log.info("Phase 2 starts from the best phase-1 checkpoint")

    _run_phase(
        phase=2, model=model, train_loader=train_loader, val_loader=val_loader,
        criterion=criterion, device=device, config=config,
        epochs=config.training.epochs_phase2, lr=config.training.lr_phase2,
        patience=config.training.patience_phase2, checkpoint_path=final_ckpt,
        history=history,
    )

    # If phase 2 never improved on phase 1, keep phase 1's weights as final.
    if not final_ckpt.exists() and phase1_ckpt.exists():
        final_ckpt.write_bytes(phase1_ckpt.read_bytes())

    (save_dir / "history.json").write_text(json.dumps(history, indent=2))
    return history
