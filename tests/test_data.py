"""Tests for cleaning, splitting and config loading."""

from __future__ import annotations

import pandas as pd
import pytest

from mutex.config import load_config, resolve_esm_model
from mutex.data.cleaning import (
    annotate_mutations,
    classify_stability,
    filter_single_point_mutations,
    parse_mutation,
    reconstruct_wt_sequence,
    validate_mutation,
)
from mutex.data.splitting import assign_splits, balanced_subset


# ---------------------------------------------------------------------------
# Mutation parsing
# ---------------------------------------------------------------------------


def test_parse_mutation_returns_one_indexed_position():
    assert parse_mutation("A123G") == ("A", 123, "G")


def test_parse_mutation_rejects_garbage():
    assert parse_mutation("not-a-mutation") is None


def test_reconstruct_wt_sequence_reverses_the_substitution():
    mutant = "MKGLWSKSSVIG"
    # Position 3 (1-indexed) is G in the mutant and was K in the wild type.
    assert reconstruct_wt_sequence(mutant, "K3G") == "MKKLWSKSSVIG"


def test_reconstruct_rejects_inconsistent_annotation():
    # The mutant has G at position 3, not A, so this annotation is wrong.
    assert reconstruct_wt_sequence("MKGLWSKSSVIG", "K3A") is None


def test_reconstruct_rejects_out_of_range_position():
    assert reconstruct_wt_sequence("MKG", "K9G") is None


def test_validate_mutation_checks_both_sequences():
    wt = "MKKLWSKSSVIG"
    mut = "MKGLWSKSSVIG"
    assert validate_mutation(mut, wt, "K3G") is True
    assert validate_mutation(mut, wt, "K3A") is False
    assert validate_mutation(mut, wt, "A3G") is False


# ---------------------------------------------------------------------------
# Filtering and classification
# ---------------------------------------------------------------------------


def test_filter_drops_wt_multi_and_indels():
    df = pd.DataFrame(
        {"mut_type": ["A1G", "wt", "WT", "A1G:T2A", "del5", "ins3", "T2A"]}
    )
    kept = filter_single_point_mutations(df)
    assert sorted(kept["mut_type"]) == ["A1G", "T2A"]


def test_annotate_mutations_drops_unparseable_rows():
    df = pd.DataFrame({"mut_type": ["A1G", "???"]})
    out = annotate_mutations(df)
    assert len(out) == 1
    assert out.iloc[0]["mutation_position"] == 1


def test_classify_stability_uses_zero_threshold():
    df = pd.DataFrame({"ddG_ML": [-1.5, 0.0, 2.3]})
    out = classify_stability(df)
    assert list(out["stability_class"]) == [0, 1, 1]


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def _split_frame() -> pd.DataFrame:
    # 23 is a train cluster, 34 a validation cluster, 170 a test cluster.
    return pd.DataFrame(
        {
            "wt_cluster": [23, 34, 170, "81", "7", "88"] * 5,
            "ddG": [0.1, -0.2, 0.3, 1.0, -1.0, 0.5] * 5,
        }
    )


def test_assign_splits_matches_published_clusters():
    out = assign_splits(_split_frame())
    by_cluster = out.drop_duplicates("wt_cluster").set_index("wt_cluster")["split"]
    assert by_cluster[23] == "train"
    assert by_cluster[34] == "val"
    assert by_cluster[170] == "test"
    assert by_cluster["7"] == "val"
    assert by_cluster["88"] == "test"


def test_assign_splits_never_leaks_a_cluster_across_splits():
    out = assign_splits(_split_frame())
    per_split = out.groupby("split")["wt_cluster"].apply(set)
    for a in per_split.index:
        for b in per_split.index:
            if a < b:
                assert not per_split[a] & per_split[b]


def test_balanced_subset_keeps_every_cluster_and_shrinks_the_data():
    df = assign_splits(_split_frame())
    subset = balanced_subset(df, n_samples=12, seed=0)
    assert len(subset) < len(df)
    assert subset["wt_cluster"].nunique() == df["wt_cluster"].nunique()


def test_balanced_subset_returns_everything_when_size_is_none():
    df = assign_splits(_split_frame())
    assert len(balanced_subset(df, None)) == len(df)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "key,dim",
    [("8M", 320), ("35M", 480), ("150M", 640), ("650M", 1280)],
)
def test_esm_registry_dimensions(key, dim):
    assert resolve_esm_model(key).embedding_dim == dim


def test_config_inheritance_chains_through_two_parents(tmp_path):
    # esm_650m_full.yaml -> esm_650m.yaml -> base.yaml
    config = load_config("configs/esm_650m_full.yaml")
    assert config.embedding.esm_model == "650M"
    assert config.embedding_dim == 1280
    assert config.data.subset_size is None
    # Inherited from base.yaml, two levels up.
    assert config.training.lambda_antisym == 0.02


def test_config_separates_runs_by_esm_model():
    small = load_config("configs/esm_8m.yaml")
    large = load_config("configs/esm_650m.yaml")
    assert small.embedding_dir != large.embedding_dir
    assert small.run_dir != large.run_dir
