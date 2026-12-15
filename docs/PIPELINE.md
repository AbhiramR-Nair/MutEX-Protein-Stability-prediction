# Pipeline reference

Every stage is a subcommand of the `mutex` CLI, driven by one YAML config.
Stages are resumable and safe to re-run; each skips work already on disk
unless you pass `--force`.

```
download  ->  clean  ->  eda  ->  split  ->  embed  ->  train  ->  evaluate
```

```bash
mutex --config configs/esm_8m.yaml all        # everything, in order
mutex --config configs/esm_8m.yaml embed      # or one stage at a time
```

---

## 1. `download`

Fetches the K50 dataset from Zenodo (Tsuboyama et al. 2023) into
`data/raw/`, extracting `K50_dG_Dataset1_Dataset2.csv` from the archive.

If the download fails, put the CSV in `data/raw/` by hand and skip this stage.

## 2. `clean`

Port of `notebooks/data_cleaning&validation.ipynb`, logic unchanged.

1. Keep `name`, `aa_seq`, `ddG_ML`, `mut_type`, `WT_name`, `WT_cluster`
2. Drop wild-type rows, multi-mutants (`A1G:T2A`) and indels
3. Parse `mut_type` with `([A-Za-z]+)(\d+)([A-Za-z]+)` into `wt_res`, `pos`
   (**1-indexed**), `mut_res`
4. Reconstruct `wt_seq` by substituting the wild-type residue back into the
   mutant sequence
5. Validate: the mutant sequence must carry `mut_res` at `pos`, and the
   reconstructed wild-type must carry `wt_res`
6. `ddG = ddG_ML`; `stability_class = (ddG >= 0)`

Output: `data/processed/k50_cleaned.csv`. On the full dataset this is 851,552
raw rows in, ~375,560 validated single-point mutations out.

## 3. `eda`

Writes `data/processed/eda/eda_summary.json` and `eda_overview.png`. The
findings that shape the rest of the pipeline:

- ddG is centred near zero with long tails; destabilizing mutations dominate
- Sequence length barely correlates with ddG (Pearson ≈ 0.05)
- Sequences are short: 30–72 residues, mean 55
- Clusters are badly imbalanced — the largest holds ~38,000 mutations

## 4. `split`

Splits at the **cluster** level, never the mutation level. A random
mutation-level split puts homologous proteins in both train and test and
inflates reported performance by 10–20 points. The cluster lists are the ones
used for the published v1 results, kept verbatim so new runs stay comparable.
The stage asserts that no cluster appears in two splits.

`data.subset_size` then draws a cluster-balanced sample, allocating each
cluster a quota proportional to its size but never below one row, so small
clusters survive. Set it to `null` for the full dataset.

Output: `data/processed/k50_splits.csv`.

## 5. `embed`

For every mutation, ESM-2 embeds the wild-type and mutant sequences at the
mutated position, mean-pooling the last four transformer layers. Four derived
features follow: `delta = mut - wt`, `abs_delta`, the cosine similarity and
the L2 distance.

Output per split: `data/embeddings/esm2_<size>/<split>_embeddings.h5`, plus
`normalization_stats.npz` and `embedding_config.json`.

**Resumable.** Rows are flushed every `chunk_size` and the count is stored in
the file, so an interrupted run continues rather than restarting. Sequences
are length-sorted inside each chunk to cut padding waste, then scattered back
into the original row order.

**Streaming statistics.** Normalisation statistics are computed with running
sums instead of accumulating every embedding in memory — the notebook version
needed about 6 GB of RAM at 1280 dimensions.

**Validation.** Each finished split is checked for NaNs, cosine values outside
[-1, 1], and variance collapse (more than half the delta dimensions constant).

### The position fix

The cleaned dataset stores 1-indexed positions. ESM prepends a `<cls>` token,
so the residue at 1-indexed position *p* sits at token index *p*.

The v1 notebooks read token index `p + 1`, which embedded the residue **after**
the mutated one. The pipeline now reads index `p`. To reproduce v1 behaviour
for comparison, set:

```yaml
embedding:
  legacy_position_offset: true
```

## 6. `train`

Two-phase schedule, unchanged from the published pipeline:

| | Phase 1 | Phase 2 |
|---|---|---|
| Learning rate | 3e-4 | 1e-5 |
| Max epochs | 30 | 20 |
| Patience | 10 | 7 |

AdamW, weight decay 1e-4, batch 128, gradient clipping at 1.0, early stopping
on validation Pearson correlation with `min_delta` 0.002, seed 42. Phase 2
restarts from the best phase-1 checkpoint. Mixed precision is used on CUDA.

Loss is Huber (SmoothL1, beta 1.0) rather than MSE, because experimental ddG
labels are noisy and squared error lets outliers dominate. Model 2 adds
`lambda_antisym * mean((forward + reverse)^2)`.

Outputs in `results/<variant>_esm2_<size>/`: `best_model_phase1.pt`,
`best_model_final.pt`, `history.json`, `training_curves.png`.

### Embedding normalisation

`training.normalize_embeddings` defaults to **false**, matching v1, which
trained on raw embeddings. Turning it on usually helps convergence; the choice
is recorded in the checkpoint so evaluation and the app stay consistent.

## 7. `evaluate`

Metrics on all three splits — Pearson, Spearman, RMSE, MAE and sign accuracy —
plus the antisymmetry check on the test set: correlation between the forward
prediction and the negated reverse prediction, with mean and absolute bias.

Outputs: `results.json`, `RESULTS.md`, `evaluation_plots.png`,
`test_predictions.npz`.

---

## Models

Both share a Light Attention block: a 1-D convolution over the embedding
dimension gated by a sigmoid attention convolution, Xavier-initialised with
gain 0.5. The same block is applied to every input stream — this weight
sharing is what lets the reverse prediction reuse one network.

**Model 1 (baseline)** — `[wt_att, mut_att]` → `2*dim` → 512 → 128 → 1.
Antisymmetry is measured after training but not enforced.

**Model 2 (selected)** — `[wt_att, mut_att, Δ_att, |Δ|_att, cos, L2]` →
`4*dim + 2` → 512 → 256 → 128 → 1, dropout tapering 0.3 → 0.2 → 0.1, Kaiming
initialisation. The antisymmetry regulariser makes it physically consistent
rather than merely well-correlated.

## Switching ESM-2 model

| Config | Model | Dim |
|---|---|---|
| `configs/esm_8m.yaml` | esm2_t6_8M_UR50D | 320 |
| `configs/esm_35m.yaml` | esm2_t12_35M_UR50D | 480 |
| `configs/esm_150m.yaml` | esm2_t30_150M_UR50D | 640 |
| `configs/esm_650m.yaml` | esm2_t33_650M_UR50D | 1280 |
| `configs/esm_650m_full.yaml` | esm2_t33_650M_UR50D, full dataset | 1280 |

Or override at the command line: `mutex --config configs/base.yaml --esm-model 650M embed`.

No dimension is hardcoded anywhere: it is read from the loaded ESM model and
carried through the checkpoint. Each ESM size writes to its own embedding and
results directory, so runs never overwrite each other.

## Compute cost

Sequences are short (30–72 residues), so VRAM is not the constraint —
throughput is. Embedding the full dataset means 751,120 forward passes.

| Hardware | ESM-2 650M, full dataset |
|---|---|
| Laptop CPU (2 cores) | ~3–4 weeks |
| RTX 3060 12GB | ~2–4 hours |
| RTX 4070 | ~1–2 hours |

Training the prediction head costs almost nothing by comparison — it has about
2.8M parameters and runs in minutes once embeddings are cached. Plan hardware
around the embedding stage.

For a laptop: use `configs/esm_8m.yaml` with the default 50,000-mutation
subset. A single prediction in the app is only two forward passes, so the app
can use 650M even where training on it cannot.
