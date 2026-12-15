"""Final evaluation: metrics, antisymmetry check and a results report."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import MutexConfig
from ..models import build_model
from ..training.dataset import MutationEmbeddingDataset
from ..training.losses import DDGLoss
from ..training.metrics import antisymmetry_metrics
from ..training.trainer import evaluate as evaluate_split
from ..training.trainer import resolve_device
from ..embeddings.store import load_norm_stats

log = logging.getLogger(__name__)


def load_checkpoint(path: Path, device: torch.device):
    """Load a trained checkpoint and rebuild the matching model."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    from ..config import ModelConfig

    model_config = ModelConfig(
        variant=checkpoint.get("variant", "model_2"),
        attention_kernel=checkpoint.get("attention_kernel", 9),
        hidden_dims=checkpoint.get("hidden_dims", [512, 256, 128]),
    )
    model = build_model(model_config, checkpoint["embedding_dim"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def evaluate_run(config: MutexConfig, checkpoint_path: Path | None = None) -> Dict:
    """Evaluate the trained model on all three splits and write results.json."""
    device = resolve_device(config.training.device)
    checkpoint_path = Path(checkpoint_path or config.run_dir / "best_model_final.pt")

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint_path}. Run the `train` stage first."
        )

    model, checkpoint = load_checkpoint(checkpoint_path, device)
    criterion = DDGLoss(lambda_antisym=0.0)
    normalize = bool(checkpoint.get("normalize_embeddings", config.training.normalize_embeddings))
    norm_stats = load_norm_stats(config.embedding_dir) if normalize else None

    results: Dict[str, Dict] = {}
    arrays: Dict[str, np.ndarray] = {}

    for split in ("train", "val", "test"):
        dataset = MutationEmbeddingDataset(
            split, config.embedding_dir, norm_stats=norm_stats, normalize=normalize
        )
        loader = DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.training.num_workers,
        )
        collect = split == "test"
        loss, metrics, split_arrays = evaluate_split(
            model, loader, criterion, device, collect_antisymmetry=collect
        )
        results[split] = {"loss": loss, **metrics}
        log.info(
            "%-5s PCC=%.3f SCC=%.3f RMSE=%.3f MAE=%.3f acc=%.3f",
            split, metrics["pearson"], metrics["spearman"],
            metrics["rmse"], metrics["mae"], metrics["accuracy"],
        )
        if collect:
            arrays = split_arrays

    # The antisymmetry check is the point of Model 2, so it is always reported.
    if "reverse_predictions" in arrays:
        results["antisymmetry"] = antisymmetry_metrics(
            arrays["predictions"], arrays["reverse_predictions"]
        )
        log.info(
            "antisymmetry PCC=%.3f mean bias=%.4f |bias|=%.4f",
            results["antisymmetry"]["correlation"],
            results["antisymmetry"]["mean_bias"],
            results["antisymmetry"]["abs_bias"],
        )

    results["run"] = {
        "variant": config.model.variant,
        "esm_model": checkpoint.get("esm_model", config.esm.esm_name),
        "embedding_dim": int(checkpoint["embedding_dim"]),
        "legacy_position_offset": config.embedding.legacy_position_offset,
        "normalize_embeddings": normalize,
        "checkpoint": str(checkpoint_path),
        "subset_size": config.data.subset_size,
    }

    out_dir = config.run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    np.savez(
        out_dir / "test_predictions.npz",
        **{k: v for k, v in arrays.items()},
    )
    log.info("Wrote results to %s", out_dir / "results.json")

    return {"results": results, "arrays": arrays}


def format_results_table(results: Dict) -> str:
    """Render the metrics as the plain-text table used in the README."""
    lines = [
        "Split | PCC ↑  | SCC ↑  | RMSE ↓ | MAE ↓  | Acc ↑  |",
        "------|--------|--------|--------|--------|--------|",
    ]
    for split in ("train", "val", "test"):
        if split not in results:
            continue
        r = results[split]
        lines.append(
            f"{split:5s} | {r['pearson']:6.3f} | {r['spearman']:6.3f} | "
            f"{r['rmse']:6.3f} | {r['mae']:6.3f} | {r['accuracy']:6.3f} |"
        )
    if "antisymmetry" in results:
        a = results["antisymmetry"]
        lines.append("")
        lines.append(
            f"Antisymmetry: PCC={a['correlation']:.3f}, "
            f"mean bias={a['mean_bias']:.4f}, |bias|={a['abs_bias']:.4f}"
        )
    return "\n".join(lines)
