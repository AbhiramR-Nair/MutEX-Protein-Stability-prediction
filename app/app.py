"""MutEX Streamlit app — fully local, no API.

Both the ESM-2 encoder and the trained predictor run in this process, so the
app works offline on a laptop. The only network access is the one-time
download of the ESM-2 weights, which are then cached by `fair-esm`.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import streamlit as st

from model_loader import (
    available_checkpoints,
    embed_mutation,
    load_extractor,
    load_predictor,
    predict,
)
from mutation_utils import (
    classify,
    format_results_table,
    parse_mutation_code,
    validate_mutation,
)

st.set_page_config(
    page_title="MutEX ΔΔG Predictor",
    layout="wide",
    page_icon="🧬",
    initial_sidebar_state="expanded",
)

AMINO_ACIDS = sorted("ACDEFGHIKLMNPQRSTVWY")

if "results" not in st.session_state:
    st.session_state.results = []


# ---------------------------------------------------------------------------
# Sidebar: model selection
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("MutEX")
    st.caption("Protein stability prediction, running entirely on this machine.")

    checkpoints = available_checkpoints()
    if not checkpoints:
        st.error(
            "No model checkpoint found. Train one with "
            "`mutex --config configs/esm_8m.yaml train`, or place a `.pt` file "
            "in the `app/` folder."
        )
        st.stop()

    checkpoint_path = st.selectbox(
        "Trained model",
        options=[str(p) for p in checkpoints],
        format_func=lambda p: Path(p).parent.name + "/" + Path(p).name,
    )

    try:
        model, info = load_predictor(checkpoint_path)
    except Exception as exc:  # surfaced rather than swallowed
        st.error(f"Could not load the checkpoint: {exc}")
        st.stop()

    st.success(f"{info['variant']} loaded ({info['embedding_dim']}-dim)")

    esm_key = info.get("esm_key")
    if esm_key is None:
        st.warning(
            "This checkpoint does not record which ESM-2 model produced its "
            "embeddings. Pick the one it was trained with."
        )
        esm_key = st.selectbox("ESM-2 encoder", ["8M", "35M", "150M", "650M"])
    else:
        st.caption(f"Encoder: ESM-2 {esm_key}")

    if info.get("val_pearson") is not None:
        st.caption(f"Validation PCC at checkpoint: {info['val_pearson']:.3f}")

    st.divider()
    st.caption(
        "The first prediction loads ESM-2 into memory, which takes a moment. "
        "Later predictions are much faster."
    )


def get_extractor():
    """Load the encoder on first use, with a visible spinner."""
    with st.spinner(f"Loading ESM-2 {esm_key} (first run downloads the weights)..."):
        return load_extractor(esm_key)


def run_single(wt_sequence: str, position: int, mutant_residue: str, label: str) -> dict:
    extractor = get_extractor()
    features = embed_mutation(extractor, wt_sequence, position, mutant_residue)
    forward, reverse = predict(model, features, info.get("norm_stats"))

    return {
        "mutation": label,
        "sequence": wt_sequence,
        "mutant_sequence": features["mutant_sequence"],
        "position": position,
        "predicted_ddg": forward,
        "reverse_ddg": reverse,
        "antisymmetry_bias": forward + reverse,
        "cosine_similarity": features["cosine_similarity"],
        "l2_distance": features["l2_distance"],
        "effect": classify(forward),
    }


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("🧬 MutEX — Protein Stability (ΔΔG) Predictor")
st.markdown(
    "Predict the stability change caused by a single amino-acid substitution. "
    "**Negative ΔΔG** means the mutation is stabilizing, **positive** means "
    "destabilizing."
)

tab_predict, tab_results, tab_about = st.tabs(
    ["📝 Predict", "📊 Results", "ℹ️ About"]
)

with tab_predict:
    mode = st.radio(
        "Input method",
        ["Mutation code", "Pick position and residue", "Batch CSV"],
        horizontal=True,
    )

    if mode == "Mutation code":
        sequence = st.text_area(
            "Wild-type sequence",
            height=120,
            placeholder="MKGLWSKSSVIG...",
            help="Single-letter amino-acid codes.",
        ).strip().upper().replace(" ", "").replace("\n", "")
        code = st.text_input(
            "Mutation", placeholder="A23V", help="Wild-type residue, position, mutant residue."
        ).strip().upper()

        if st.button("Predict", type="primary", disabled=not (sequence and code)):
            wt_res, position, mut_res = parse_mutation_code(code)
            error = validate_mutation(sequence, wt_res, position, mut_res)
            if error:
                st.error(error)
            else:
                with st.spinner("Predicting..."):
                    result = run_single(sequence, position, mut_res, code)
                st.session_state.results.append(result)

                st.metric(
                    "Predicted ΔΔG",
                    f"{result['predicted_ddg']:.3f} kcal/mol",
                    delta=result["effect"],
                    delta_color="inverse" if result["effect"] == "Destabilizing" else "normal",
                )
                col1, col2, col3 = st.columns(3)
                col1.metric("Reverse ΔΔG", f"{result['reverse_ddg']:.3f}")
                col2.metric("Antisymmetry bias", f"{result['antisymmetry_bias']:.3f}")
                col3.metric("Cosine similarity", f"{result['cosine_similarity']:.4f}")
                st.caption(
                    "A thermodynamically consistent prediction has a bias near "
                    "zero: the reverse mutation should cost the opposite energy."
                )

    elif mode == "Pick position and residue":
        sequence = st.text_area(
            "Wild-type sequence", height=120
        ).strip().upper().replace(" ", "").replace("\n", "")

        if sequence:
            col1, col2 = st.columns(2)
            position = col1.number_input(
                "Position (1-indexed)", min_value=1, max_value=len(sequence), value=1
            )
            current = sequence[int(position) - 1]
            col1.caption(f"Wild-type residue at {position}: **{current}**")
            mut_res = col2.selectbox(
                "Mutant residue", [a for a in AMINO_ACIDS if a != current]
            )

            if st.button("Predict", type="primary"):
                code = f"{current}{int(position)}{mut_res}"
                with st.spinner("Predicting..."):
                    result = run_single(sequence, int(position), mut_res, code)
                st.session_state.results.append(result)
                st.metric("Predicted ΔΔG", f"{result['predicted_ddg']:.3f} kcal/mol",
                          delta=result["effect"])

    else:  # Batch CSV
        st.markdown(
            "Upload a CSV with a `sequence` column and a `mutation` column "
            "(for example `A23V`)."
        )
        uploaded = st.file_uploader("CSV file", type=["csv"])

        if uploaded is not None:
            batch = pd.read_csv(uploaded)
            missing = {"sequence", "mutation"} - set(batch.columns)
            if missing:
                st.error(f"Missing columns: {sorted(missing)}")
            else:
                st.dataframe(batch.head(), width="stretch")
                if st.button(f"Predict all {len(batch)} mutations", type="primary"):
                    progress = st.progress(0.0)
                    failures = []
                    for i, row in enumerate(batch.itertuples(index=False), start=1):
                        sequence = str(row.sequence).strip().upper()
                        code = str(row.mutation).strip().upper()
                        wt_res, position, mut_res = parse_mutation_code(code)
                        error = validate_mutation(sequence, wt_res, position, mut_res)
                        if error:
                            failures.append(f"{code}: {error}")
                        else:
                            st.session_state.results.append(
                                run_single(sequence, position, mut_res, code)
                            )
                        progress.progress(i / len(batch))

                    progress.empty()
                    st.success(f"Finished {len(batch) - len(failures)} of {len(batch)}.")
                    if failures:
                        with st.expander(f"{len(failures)} rows skipped"):
                            for failure in failures:
                                st.text(failure)

with tab_results:
    if not st.session_state.results:
        st.info("No predictions yet.")
    else:
        table = format_results_table(st.session_state.results)
        st.dataframe(table, width="stretch")

        buffer = io.StringIO()
        table.to_csv(buffer, index=False)
        col1, col2 = st.columns([1, 4])
        col1.download_button(
            "Download CSV",
            buffer.getvalue(),
            file_name="mutex_predictions.csv",
            mime="text/csv",
        )
        if col2.button("Clear results"):
            st.session_state.results = []
            st.rerun()

with tab_about:
    st.markdown(
        f"""
### How this works

1. **ESM-2 {esm_key or ''} embeds** the wild-type and mutant sequences at the
   mutated position, averaging the last four transformer layers.
2. **Derived features** capture the mutation itself: Δ (mutant − wild-type),
   |Δ|, the cosine similarity and the L2 distance between the two embeddings.
3. **A Siamese network** with a shared Light Attention block maps those six
   inputs to a predicted ΔΔG.

### Why antisymmetry matters

If mutating A→B costs +x kcal/mol, then B→A must cost −x. Many stability
predictors fit the data well while violating this, which makes their
predictions physically meaningless. MutEX's Model 2 enforces the constraint
during training, and the app reports the bias for every prediction so you can
see it.

### This model

| Property | Value |
|---|---|
| Variant | `{info['variant']}` |
| Embedding dimension | {info['embedding_dim']} |
| Hidden layers | {info['hidden_dims']} |
| Encoder | ESM-2 {esm_key or 'unknown'} |
| Checkpoint | `{Path(info['path']).name}` |

Published results from the original training runs are in
`results/published_v1/RESULTS.md`.

### Limitations

Single-point substitutions only. The training data (Tsuboyama et al. 2023)
consists of small domains of 30–72 residues, so predictions on long,
multi-domain proteins are extrapolation. For research use; not for clinical
decisions without experimental validation.
"""
    )
