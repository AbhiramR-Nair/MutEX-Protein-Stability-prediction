# Published v1 results (frozen)

These are the results of the original MutEX training runs, the ones described
in the project README and produced by the notebooks now kept in `notebooks/`.

**This file is a historical record and must not be overwritten.** New runs of
the pipeline write to `results/<variant>_esm2_<size>/` instead.

## Provenance

The source spreadsheet (`Model results.xlsx`) was lost. The numbers below were
recovered from artefacts that survived in the repository and the notebooks:

| Source | What it gave us |
|---|---|
| `app/evaluation_plots_stage2 (1).png` | Model 2 test metrics and antisymmetry, read off the committed figure |
| `notebooks/Model_1.ipynb` stored outputs | Model 1 full results table and antisymmetry |
| `notebooks/model_evaluation.ipynb` stored outputs | the six-variant Model 1 sweep |

The sweep was reconstructed from the per-group `describe()` output in the
evaluation notebook: each (split, hidden-layer) group contained exactly three
models, so the reported min, median and max *are* the three values.

## Model 2 — physics-aware, ESM-2 650M (the selected model)

This is the model shipped as `app/best_model_final.pt`.

| Metric | Test set |
|---|---|
| Pearson (PCC) | **0.718** |
| RMSE | **0.700** kcal/mol |
| MAE | **0.500** kcal/mol |
| n | 39,665 |
| Residual mean | 0.161 |
| Residual std | 0.681 |

Antisymmetry check:

| Metric | Value |
|---|---|
| PCC(forward, −reverse) | **0.812** |
| Mean bias | 0.3149 kcal/mol |
| Mean absolute bias | 0.4025 kcal/mol |

> **Note on the 0.86 figure.** The project README described the antisymmetry
> correlation as "~0.86". The committed evaluation figure for the shipped
> checkpoint shows 0.812. The two presumably come from different runs. 0.812 is
> recorded here because it is the number attached to the checkpoint in the
> repository; the discrepancy is noted rather than resolved.

## Model 1 — baseline, ESM-2 35M, hidden [512, 128]

| Split | PCC | SCC | RMSE | MAE | Accuracy |
|---|---|---|---|---|---|
| Train | 0.921 | 0.901 | 0.388 | 0.271 | 0.872 |
| Validation | 0.650 | 0.649 | 0.888 | 0.668 | 0.800 |
| Test | 0.705 | 0.658 | 0.700 | 0.514 | 0.810 |

Antisymmetry: PCC **0.077**, mean bias 1.1286 kcal/mol, mean absolute bias
1.1530 kcal/mol.

Error stratified by effect size (test set):

| Subset | n | MAE | PCC |
|---|---|---|---|
| \|ΔΔG\| < 0.5 | 18,171 | 0.367 | 0.202 |
| \|ΔΔG\| ≥ 0.5 | 21,494 | 0.638 | 0.660 |
| \|ΔΔG\| < 1.0 | 27,145 | 0.402 | 0.363 |
| \|ΔΔG\| ≥ 1.0 | 12,520 | 0.756 | 0.568 |
| \|ΔΔG\| < 2.0 | 34,898 | 0.456 | 0.550 |
| \|ΔΔG\| ≥ 2.0 | 4,767 | 0.940 | 0.398 |

## Model 1 architecture sweep

Three ESM-2 sizes (8M, 35M, 650M) × two hidden configurations, evaluated on
all three splits plus the antisymmetry check.

Identified individual runs:

| ESM-2 model | Hidden | Split | Loss | PCC | SCC | RMSE | MAE | Accuracy |
|---|---|---|---|---|---|---|---|---|
| 650M | 256/64 | train | 0.071 | 0.920 | 0.907 | 0.390 | 0.267 | 0.875 |
| 650M | 512/128 | train | 0.066 | 0.925 | 0.912 | 0.378 | 0.257 | 0.879 |
| 8M | 512/128 | train | 0.063 | 0.930 | 0.908 | 0.365 | 0.256 | 0.876 |
| 8M | 256/64 | train | 0.076 | 0.915 | 0.890 | 0.402 | 0.284 | 0.863 |
| 35M | 512/128 | train | 0.063 | 0.930 | 0.908 | 0.365 | 0.256 | 0.876 |
| 35M | 256/64 | train | 0.065 | 0.927 | 0.908 | 0.372 | 0.260 | 0.876 |
| 650M | 256/64 | validation | 0.313 | 0.675 | 0.690 | 0.859 | 0.642 | 0.809 |
| 650M | 512/128 | validation | 0.312 | 0.680 | 0.700 | 0.859 | 0.639 | 0.807 |
| 8M | 512/128 | validation | 0.364 | 0.600 | 0.576 | 0.935 | 0.709 | 0.786 |
| 8M | 256/64 | validation | 0.366 | 0.591 | 0.581 | 0.939 | 0.712 | 0.791 |

Ranges across the three models at each hidden size (min / median / max):

| Split | Hidden | PCC | RMSE | MAE | Accuracy |
|---|---|---|---|---|---|
| train | 256/64 | 0.915 / 0.920 / 0.927 | 0.372 / 0.390 / 0.402 | 0.260 / 0.267 / 0.284 | 0.863 / 0.875 / 0.876 |
| train | 512/128 | 0.925 / 0.930 / 0.930 | 0.365 / 0.365 / 0.378 | 0.256 / 0.256 / 0.257 | 0.876 / 0.876 / 0.879 |
| validation | 256/64 | 0.591 / 0.647 / 0.675 | 0.859 / 0.890 / 0.939 | 0.642 / 0.668 / 0.712 | 0.791 / 0.800 / 0.809 |
| validation | 512/128 | 0.600 / 0.600 / 0.680 | 0.735 / 0.859 / 0.935 | 0.639 / 0.709 / 0.709 | 0.786 / 0.786 / 0.807 |
| test | 256/64 | 0.688 / 0.709 / 0.714 | 0.690 / 0.695 / 0.717 | 0.507 / 0.510 / 0.519 | 0.804 / 0.808 / 0.812 |
| test | 512/128 | 0.689 / 0.689 / 0.725 | 0.678 / 0.715 / 0.715 | 0.496 / 0.514 / 0.514 | 0.805 / 0.805 / 0.816 |

Antisymmetry correlation across all six Model 1 variants ranged from **0.063
to 0.19** (mean 0.12 at 256/64, 0.094 at 512/128) — the physical
inconsistency that motivated Model 2.

## Known caveat in the v1 pipeline

The v1 embedding code read token index `pos + 1` for a 1-indexed mutation
position. Because ESM prepends a `<cls>` token, the residue at 1-indexed
position *p* already sits at token index *p*, so v1 embedded the residue
**after** the mutated one. The results above are reported as they were
produced. The rebuilt pipeline fixes this; set
`embedding.legacy_position_offset: true` to reproduce the v1 behaviour.
