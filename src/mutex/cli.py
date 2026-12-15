"""MutEX command-line interface.

Every stage of the pipeline is a subcommand, and ``all`` runs them in order:

    mutex --config configs/esm_8m.yaml download
    mutex --config configs/esm_8m.yaml clean
    mutex --config configs/esm_8m.yaml eda
    mutex --config configs/esm_8m.yaml embed
    mutex --config configs/esm_8m.yaml train
    mutex --config configs/esm_8m.yaml evaluate
    mutex --config configs/esm_8m.yaml all

Stages are resumable and safe to re-run: each skips work that is already on
disk unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import ESM_MODELS, MutexConfig, load_config

log = logging.getLogger("mutex")

SPLIT_FILENAME = "k50_splits.csv"


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_download(config: MutexConfig, force: bool = False) -> Path:
    from .data.download import download_k50

    return download_k50(
        record=config.data.zenodo_record,
        filename=config.data.raw_filename,
        raw_dir=config.data.raw_dir,
        force=force,
    )


def stage_clean(config: MutexConfig, force: bool = False) -> pd.DataFrame:
    from .data.cleaning import clean_dataset, summary_statistics

    if config.cleaned_path.exists() and not force:
        log.info("Cleaned dataset already at %s", config.cleaned_path)
        return pd.read_csv(config.cleaned_path)

    df = clean_dataset(
        raw_path=config.raw_path,
        output_path=config.cleaned_path,
        stability_threshold=config.data.stability_threshold,
    )
    log.info("Summary: %s", json.dumps(summary_statistics(df), indent=2))
    return df


def _load_cleaned(config: MutexConfig) -> pd.DataFrame:
    if not config.cleaned_path.exists():
        raise FileNotFoundError(
            f"No cleaned dataset at {config.cleaned_path}. Run `clean` first."
        )
    return pd.read_csv(config.cleaned_path)


def stage_eda(config: MutexConfig, **_) -> dict:
    from .data.eda import run_eda

    df = _load_cleaned(config)
    return run_eda(df, config.data.processed_dir / "eda")


def stage_split(config: MutexConfig, force: bool = False) -> pd.DataFrame:
    """Assign cluster-level splits and apply the configured subset."""
    from .data.splitting import prepare_splits

    path = config.data.processed_dir / SPLIT_FILENAME
    if path.exists() and not force:
        log.info("Split file already at %s", path)
        return pd.read_csv(path)

    df = prepare_splits(
        _load_cleaned(config),
        subset_size=config.data.subset_size,
        seed=config.data.subset_seed,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("Wrote %d split rows to %s", len(df), path)
    return df


def stage_embed(config: MutexConfig, force: bool = False) -> dict:
    from .embeddings.generate import generate_embeddings

    df = stage_split(config, force=False)

    if force:
        for path in config.embedding_dir.glob("*_embeddings.h5"):
            path.unlink()
            log.info("Removed %s", path)

    return generate_embeddings(config, df)


def stage_train(config: MutexConfig, **_) -> dict:
    from torch.utils.data import DataLoader

    from .embeddings.store import load_norm_stats
    from .models import build_model
    from .training.dataset import MutationEmbeddingDataset
    from .training.trainer import train_model
    from .evaluation.plots import plot_training_curves

    normalize = config.training.normalize_embeddings
    norm_stats = load_norm_stats(config.embedding_dir) if normalize else None
    if normalize and norm_stats is None:
        raise FileNotFoundError(
            f"No normalisation statistics in {config.embedding_dir}. Run `embed` first."
        )

    datasets = {
        split: MutationEmbeddingDataset(
            split, config.embedding_dir, norm_stats=norm_stats, normalize=normalize
        )
        for split in ("train", "val")
    }

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=(split == "train"),
            num_workers=config.training.num_workers,
        )
        for split, dataset in datasets.items()
    }

    model = build_model(config.model, datasets["train"].embedding_dim)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("%s: %s parameters", config.model.variant, f"{n_params:,}")

    history = train_model(model, loaders["train"], loaders["val"], config)
    plot_training_curves(history, config.run_dir / "training_curves.png")
    return history


def stage_evaluate(config: MutexConfig, **_) -> dict:
    from .evaluation.evaluate import evaluate_run, format_results_table
    from .evaluation.plots import plot_evaluation

    output = evaluate_run(config)
    results, arrays = output["results"], output["arrays"]

    plot_evaluation(
        targets=arrays["targets"],
        predictions=arrays["predictions"],
        reverse_predictions=arrays.get("reverse_predictions"),
        results=results,
        save_path=config.run_dir / "evaluation_plots.png",
    )

    table = format_results_table(results)
    (config.run_dir / "RESULTS.md").write_text(
        f"# {config.model.variant} on {config.esm.esm_name}\n\n```\n{table}\n```\n"
    )
    print("\n" + table + "\n")
    return results


STAGES = {
    "download": stage_download,
    "clean": stage_clean,
    "eda": stage_eda,
    "split": stage_split,
    "embed": stage_embed,
    "train": stage_train,
    "evaluate": stage_evaluate,
}

ALL_STAGES = ["download", "clean", "eda", "split", "embed", "train", "evaluate"]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mutex",
        description="MutEX protein stability (ΔΔG) prediction pipeline",
    )
    parser.add_argument(
        "stage",
        choices=ALL_STAGES + ["all"],
        help="pipeline stage to run ('all' runs every stage in order)",
    )
    parser.add_argument(
        "--config",
        default="configs/esm_8m.yaml",
        help="path to a YAML config (default: %(default)s)",
    )
    parser.add_argument(
        "--esm-model",
        choices=sorted(ESM_MODELS),
        help="override the ESM-2 model from the config",
    )
    parser.add_argument(
        "--model",
        dest="variant",
        choices=["model_1", "model_2"],
        help="override the model variant from the config",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        help="override the subset size; pass 0 for the full dataset",
    )
    parser.add_argument("--device", help="override the device (cpu, cuda, auto)")
    parser.add_argument(
        "--normalize-embeddings",
        action="store_true",
        help="z-score embeddings with training statistics (off by default, as in v1)",
    )
    parser.add_argument(
        "--force", action="store_true", help="redo work that is already on disk"
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def apply_overrides(config: MutexConfig, args: argparse.Namespace) -> MutexConfig:
    """Let command-line flags win over the config file."""
    if args.esm_model:
        config.embedding.esm_model = args.esm_model
    if args.variant:
        config.model.variant = args.variant
        if args.variant == "model_1" and config.model.hidden_dims == [512, 256, 128]:
            config.model.hidden_dims = [512, 128]
    if args.subset_size is not None:
        config.data.subset_size = None if args.subset_size <= 0 else args.subset_size
    if args.device:
        config.embedding.device = args.device
        config.training.device = args.device
    if args.normalize_embeddings:
        config.training.normalize_embeddings = True
    return config


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)

    config_path = Path(args.config)
    if not config_path.exists():
        log.error("Config not found: %s", config_path)
        return 2

    config = apply_overrides(load_config(config_path), args)

    log.info(
        "Config %s | ESM-2 %s (dim %d) | %s | subset=%s",
        config_path.name,
        config.esm.key,
        config.embedding_dim,
        config.model.variant,
        config.data.subset_size or "full",
    )

    stages = ALL_STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        log.info("=== stage: %s ===", stage)
        STAGES[stage](config, force=args.force)

    log.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
