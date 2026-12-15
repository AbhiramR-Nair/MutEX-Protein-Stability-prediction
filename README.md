# MutEX: Physics-Aware Protein Stability Prediction

MutEX predicts the change in protein stability (ΔΔG) caused by **single amino
acid mutations**. The goal is not only predictive accuracy but
**thermodynamic consistency**: predictions that obey the antisymmetry of ΔΔG
rather than merely correlating well with experiment.

Everything runs offline on a laptop: a reproducible command-line pipeline and
a local Streamlit app, with no server and no API.

---

## Quick start

```bash
git clone https://github.com/AbhiramR-Nair/MutEX-Protein-Stability-prediction.git
cd MutEX-Protein-Stability-prediction

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .

# Full pipeline with ESM-2 8M on a cluster-balanced 50k subset
mutex --config configs/esm_8m.yaml all

# Then launch the app
streamlit run app/app.py
```

The pipeline stages also run individually, and each is resumable:

```bash
mutex --config configs/esm_8m.yaml download   # fetch K50 from Zenodo
mutex --config configs/esm_8m.yaml clean      # clean and validate
mutex --config configs/esm_8m.yaml eda        # exploratory analysis
mutex --config configs/esm_8m.yaml split      # cluster-level splits + subset
mutex --config configs/esm_8m.yaml embed      # ESM-2 embeddings (the slow one)
mutex --config configs/esm_8m.yaml train      # two-phase training
mutex --config configs/esm_8m.yaml evaluate   # metrics + antisymmetry check
```

Switch protein language model by config or flag — nothing else changes:

```bash
mutex --config configs/esm_650m.yaml all
mutex --config configs/esm_8m.yaml --model model_1 train
mutex --config configs/esm_8m.yaml --subset-size 0 embed   # 0 means full dataset
```

See [`docs/PIPELINE.md`](docs/PIPELINE.md) for what each stage does, the
hardware each ESM size needs, and the configuration reference.

## Repository layout

```
src/mutex/          the pipeline package
  config.py         YAML config + ESM-2 model registry
  data/             download, cleaning, EDA, cluster splitting
  embeddings/       ESM-2 extraction, derived features, HDF5 store
  models/           Light Attention, Model 1, Model 2
  training/         dataset, losses, metrics, two-phase trainer
  evaluation/       metrics, antisymmetry check, plots
  cli.py            the `mutex` command
configs/            one YAML per ESM-2 size
app/                local Streamlit app (no API)
results/published_v1/   the original published results, frozen
notebooks/          the original notebooks, kept for reference
tests/              unit tests
docs/PIPELINE.md    pipeline reference
```

---

## What ΔΔG is, and why antisymmetry matters

ΔG measures how stable a folded protein is; ΔΔG measures how much a mutation
changes that.

- ΔΔG < 0 → stabilizing
- ΔΔG > 0 → destabilizing

If mutation A→B has ΔΔG = +x, the reverse mutation B→A must have ΔΔG = −x.
Many machine-learning predictors violate this while still reporting strong
correlation, which makes their predictions physically meaningless for protein
engineering. **MutEX enforces antisymmetry during training**, through a
regularisation term in the loss rather than as an afterthought.

## Dataset

**Source:** K50 dataset, Tsuboyama et al. (2023), *Mega-scale experimental
analysis of protein folding stability in biology and design*, Nature
620:434–444.

851,552 raw measurements are cleaned to **375,560 validated single-point
mutations**: wild-type rows, multi-mutants and indels are removed, mutation
notation is standardised by regex, wild-type sequences are reconstructed, and
every annotation is validated against both sequences.

Sequences are short — 30 to 72 residues, mean 55.

### Why cluster-level splitting

Random mutation-level splits place homologous proteins in both train and test,
inflating performance by 10–20 points and hiding the model's inability to
generalise to unseen folds. MutEX splits at the cluster level, and the
pipeline asserts that no cluster appears in two splits.

## Models

Both variants share a **Light Attention** block whose weights are shared
across every input stream — the Siamese property that lets one network
evaluate a mutation in both directions.

### Model 1 — baseline

Wild-type and mutant embeddings, concatenated after shared attention, through
`2*dim → 512 → 128 → 1`. Antisymmetry is evaluated after training. Strong
correlation, but physically inconsistent.

### Model 2 — physics-aware (selected)

Adds explicit mutation signals: Δ (mutant − wild-type), |Δ|, cosine
similarity and L2 distance, through `4*dim + 2 → 512 → 256 → 128 → 1`.
Trained with Huber loss plus an antisymmetry penalty on
`ΔΔG(WT→Mut) + ΔΔG(Mut→WT)`.

---

## Published results (v1)

These are the results of the original training runs. They are preserved
verbatim in [`results/published_v1/RESULTS.md`](results/published_v1/RESULTS.md),
which new pipeline runs never overwrite — those write to
`results/<variant>_esm2_<size>/` instead.

### Model 2 — ESM-2 650M, the shipped model

| Metric | Test set |
|---|---|
| Pearson (PCC) | **0.718** |
| RMSE | **0.700** kcal/mol |
| MAE | **0.500** kcal/mol |
| n | 39,665 |

| Antisymmetry | Value |
|---|---|
| PCC(forward, −reverse) | **0.812** |
| Mean bias | 0.3149 kcal/mol |
| Mean absolute bias | 0.4025 kcal/mol |

### Model 1 — ESM-2 35M baseline

| Split | PCC | SCC | RMSE | MAE | Accuracy |
|---|---|---|---|---|---|
| Train | 0.921 | 0.901 | 0.388 | 0.271 | 0.872 |
| Validation | 0.650 | 0.649 | 0.888 | 0.668 | 0.800 |
| Test | 0.705 | 0.658 | 0.700 | 0.514 | 0.810 |

Antisymmetry: PCC **0.077**, mean bias 1.1286 kcal/mol.

**The trade is the whole point.** Model 1 reaches a comparable test
correlation while scoring 0.077 on antisymmetry — its reverse predictions are
essentially unrelated to its forward ones. Model 2 gives up a little raw error
performance and reaches 0.812, making it the only variant whose predictions
are physically meaningful.

Across the six Model 1 variants (three ESM-2 sizes × two hidden
configurations), antisymmetry correlation never exceeded 0.19.

> The source spreadsheet for these runs was lost. The numbers above were
> recovered from the committed evaluation figures and the stored notebook
> outputs; `results/published_v1/RESULTS.md` documents the provenance of each
> one, and notes one discrepancy with an earlier version of this README.

### A caveat in the v1 pipeline

The v1 embedding code read token index `pos + 1` for a 1-indexed mutation
position. Because ESM prepends a `<cls>` token, the residue at position *p*
already sits at token index *p*, so v1 embedded the residue **after** the
mutated one. The results above are reported as they were produced. The
rebuilt pipeline fixes this; `embedding.legacy_position_offset: true`
reproduces the old behaviour for comparison.

---

## The app

```bash
streamlit run app/app.py
```

Runs entirely on your machine — ESM-2 and the trained predictor are both
loaded in-process. The only network access is the one-time ESM-2 weight
download, cached afterwards.

- Single prediction by mutation code (`A23V`) or by picking a position
- Batch prediction from a CSV with `sequence` and `mutation` columns
- Forward and reverse ΔΔG with the antisymmetry bias shown for every prediction
- CSV export

The model picker lists every checkpoint in `app/` and in `results/*/`, and
reads the embedding dimension from the checkpoint, so an 8M model and a 650M
model both work without code changes.

## Hardware

Sequences are short, so throughput rather than VRAM is the constraint.
Embedding the full dataset is 751,120 ESM forward passes.

| Hardware | ESM-2 650M, full dataset |
|---|---|
| Laptop CPU (2 cores) | ~3–4 weeks |
| RTX 3060 12GB | ~2–4 hours |
| RTX 4070 | ~1–2 hours |

Training the head is cheap by comparison (~2.8M parameters, minutes once
embeddings are cached), so plan hardware around the embedding stage. On a
laptop, use `configs/esm_8m.yaml` with the default subset.

## Development

```bash
pip install -e ".[dev]"
pytest
```

---

## Team contributions

- **Data collection, cleaning and EDA:** MS Meenakshi — dataset acquisition
  and validation, cleaning and preprocessing, exploratory analysis and bias
  assessment
- **Embedding extraction and model training:** Abhiram R — PLM embedding
  pipeline, feature engineering, model architecture, physics-aware training
  and evaluation

## Future scope

- Longer and multi-domain proteins
- Multi-point mutation prediction
- Additional thermodynamic constraints

## References

- Tsuboyama, K., et al. (2023). Mega-scale experimental analysis of protein
  folding stability in biology and design. *Nature* 620(7973), 434–444.
  doi:10.1038/s41586-023-06328-6
- Pak, M., Dovidchenko, N., Sharma, S., & Ivankov, D. (2023). The new mega
  dataset combined with a deep neural network makes progress in predicting the
  impact of single mutations on protein stability. *bioRxiv*.
  doi:10.1101/2022.12.31.522396
- Dieckhaus, H., Brocidiacono, M., Randolph, N. Z., & Kuhlman, B. (2024).
  Transfer learning to leverage larger datasets for improved prediction of
  protein stability changes. *PNAS* 121(6), e2314853121.
  doi:10.1073/pnas.2314853121
- Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein
  structure with a language model. *Science* 379(6637), 1123–1130.

## Disclaimer

For research and educational use. Predictions should not inform clinical or
therapeutic decisions without experimental validation.
