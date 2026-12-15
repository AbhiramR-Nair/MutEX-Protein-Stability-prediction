"""Tests for embedding features, the position fix and the HDF5 store."""

from __future__ import annotations

import numpy as np
import pytest

from mutex.embeddings.extractor import (
    compute_derived_features,
    compute_derived_features_batch,
)
from mutex.embeddings.store import (
    EmbeddingWriter,
    RunningStats,
    compute_norm_stats_from_file,
    validate_split_file,
)


# ---------------------------------------------------------------------------
# Derived features
# ---------------------------------------------------------------------------


def test_derived_features_match_their_definitions():
    wt = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    mut = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    features = compute_derived_features(wt, mut)

    np.testing.assert_allclose(features["delta"], [-1.0, 1.0, 0.0])
    np.testing.assert_allclose(features["abs_delta"], [1.0, 1.0, 0.0])
    assert features["cosine_similarity"] == pytest.approx(0.0, abs=1e-6)
    assert features["l2_distance"] == pytest.approx(np.sqrt(2), rel=1e-5)


def test_identical_embeddings_give_cosine_one_and_zero_distance():
    vec = np.array([0.3, -1.2, 4.0], dtype=np.float32)
    features = compute_derived_features(vec, vec)
    assert features["cosine_similarity"] == pytest.approx(1.0, abs=1e-5)
    assert features["l2_distance"] == pytest.approx(0.0, abs=1e-6)


def test_batch_features_agree_with_the_single_row_version():
    rng = np.random.default_rng(0)
    wt = rng.normal(size=(5, 8)).astype(np.float32)
    mut = rng.normal(size=(5, 8)).astype(np.float32)

    batch = compute_derived_features_batch(wt, mut)
    for i in range(5):
        single = compute_derived_features(wt[i], mut[i])
        np.testing.assert_allclose(batch["delta"][i], single["delta"], rtol=1e-5)
        assert batch["cosine_similarity"][i] == pytest.approx(
            single["cosine_similarity"], rel=1e-4
        )
        assert batch["l2_distance"][i] == pytest.approx(single["l2_distance"], rel=1e-4)


# ---------------------------------------------------------------------------
# The off-by-one fix
# ---------------------------------------------------------------------------


class _StubExtractor:
    """Carries just the attribute ``token_index`` reads, so no ESM weights load."""

    def __init__(self, legacy: bool):
        self.legacy_position_offset = legacy


def test_token_index_maps_one_indexed_position_onto_the_right_token():
    from mutex.embeddings.extractor import ESM2EmbeddingExtractor

    # Call the method unbound so no ESM weights are needed.
    fixed = ESM2EmbeddingExtractor.token_index(
        _StubExtractor(legacy=False), 5
    )
    legacy = ESM2EmbeddingExtractor.token_index(
        _StubExtractor(legacy=True), 5
    )

    # Token 0 is <cls>, so residue 5 (1-indexed) is token 5.
    assert fixed == 5
    # The published pipeline read token 6, i.e. the following residue.
    assert legacy == 6
    assert legacy == fixed + 1


# ---------------------------------------------------------------------------
# Streaming statistics
# ---------------------------------------------------------------------------


def test_running_stats_match_numpy_over_several_batches():
    rng = np.random.default_rng(1)
    data = rng.normal(loc=3.0, scale=2.0, size=(500, 6))

    running = RunningStats(6)
    for begin in range(0, 500, 77):
        running.update(data[begin : begin + 77])

    np.testing.assert_allclose(running.mean, data.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(running.std, data.std(axis=0), rtol=1e-4, atol=1e-6)


def test_running_stats_handle_a_constant_column_without_dividing_by_zero():
    running = RunningStats(2)
    running.update(np.array([[1.0, 5.0], [1.0, 7.0]]))
    assert running.std[0] > 0  # the 1e-8 floor keeps it safe to divide by


# ---------------------------------------------------------------------------
# HDF5 store
# ---------------------------------------------------------------------------


def _write_rows(path, n=20, dim=4, seed=0):
    rng = np.random.default_rng(seed)
    with EmbeddingWriter(path, n, dim) as writer:
        wt = rng.normal(size=(n, dim)).astype(np.float32)
        mut = rng.normal(size=(n, dim)).astype(np.float32)
        delta = mut - wt
        writer.write_chunk(
            0, wt, mut, delta, np.abs(delta),
            rng.uniform(-1, 1, n).astype(np.float32),
            np.linalg.norm(delta, axis=1).astype(np.float32),
            rng.normal(size=n).astype(np.float32),
        )
    return n, dim


def test_writer_records_progress_and_resumes(tmp_path):
    path = tmp_path / "train_embeddings.h5"
    rng = np.random.default_rng(2)

    with EmbeddingWriter(path, 10, 3) as writer:
        assert writer.rows_written == 0
        block = rng.normal(size=(4, 3)).astype(np.float32)
        writer.write_chunk(
            0, block, block, block, block,
            np.zeros(4, np.float32), np.zeros(4, np.float32), np.zeros(4, np.float32),
        )
        assert writer.rows_written == 4
        assert writer.is_complete() is False

    # Reopening the same file picks up where it left off.
    with EmbeddingWriter(path, 10, 3) as writer:
        assert writer.rows_written == 4


def test_validate_split_file_accepts_healthy_embeddings(tmp_path):
    path = tmp_path / "train_embeddings.h5"
    n, dim = _write_rows(path)
    report = validate_split_file(path)
    assert report["n_samples"] == n
    assert report["active_dims"] == dim


def test_validate_split_file_rejects_variance_collapse(tmp_path):
    path = tmp_path / "train_embeddings.h5"
    constant = np.ones((10, 4), dtype=np.float32)
    with EmbeddingWriter(path, 10, 4) as writer:
        writer.write_chunk(
            0, constant, constant, constant, constant,
            np.zeros(10, np.float32), np.zeros(10, np.float32), np.zeros(10, np.float32),
        )
    with pytest.raises(ValueError, match="variance collapse"):
        validate_split_file(path)


def test_norm_stats_from_file_cover_every_feature_array(tmp_path):
    path = tmp_path / "train_embeddings.h5"
    _write_rows(path)
    stats = compute_norm_stats_from_file(path)
    for key in ("wt", "mut", "delta", "abs_delta"):
        assert f"{key}_mean" in stats
        assert f"{key}_std" in stats
        assert (stats[f"{key}_std"] > 0).all()
