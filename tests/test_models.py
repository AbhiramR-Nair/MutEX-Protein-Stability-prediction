"""Tests for the model architectures, loss and metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mutex.config import ModelConfig
from mutex.models import build_model
from mutex.training.losses import DDGLoss
from mutex.training.metrics import EarlyStopping, antisymmetry_metrics, compute_metrics

DIM = 32
BATCH = 8


def _inputs(dim: int = DIM, batch: int = BATCH):
    wt = torch.randn(batch, dim)
    mut = torch.randn(batch, dim)
    delta = mut - wt
    abs_delta = delta.abs()
    cosine = torch.rand(batch) * 2 - 1
    l2 = delta.norm(dim=1)
    return wt, mut, delta, abs_delta, cosine, l2


@pytest.mark.parametrize("variant", ["model_1", "model_2"])
def test_forward_pass_shape(variant):
    config = ModelConfig(variant=variant, hidden_dims=[16, 8])
    model = build_model(config, DIM)
    out = model(*_inputs())
    assert out.shape == (BATCH,)


def test_model_2_input_width_is_four_embeddings_plus_two_scalars():
    model = build_model(ModelConfig(variant="model_2", hidden_dims=[16]), DIM)
    assert model.regressor[0].in_features == 4 * DIM + 2


def test_model_1_input_width_is_two_embeddings():
    model = build_model(ModelConfig(variant="model_1", hidden_dims=[16]), DIM)
    assert model.regressor[0].in_features == 2 * DIM


def test_attention_weights_are_shared_across_streams():
    """The Siamese property: one attention block, applied to every stream."""
    model = build_model(ModelConfig(variant="model_2", hidden_dims=[16]), DIM)
    assert len(list(model.attention.parameters())) == 4  # two convs, weight+bias


def test_reverse_prediction_swaps_inputs_and_negates_delta():
    model = build_model(ModelConfig(variant="model_2", hidden_dims=[16]), DIM).eval()
    wt, mut, delta, abs_delta, cosine, l2 = _inputs()

    with torch.no_grad():
        forward, reverse = model.predict_antisymmetric(
            wt, mut, delta, abs_delta, cosine, l2
        )
        manual = model(mut, wt, -delta, abs_delta, cosine, l2)

    assert torch.allclose(reverse, manual, atol=1e-6)
    assert not torch.allclose(forward, reverse)


def test_model_runs_at_every_supported_esm_dimension():
    for dim in (320, 480, 640, 1280):
        model = build_model(ModelConfig(variant="model_2", hidden_dims=[8]), dim)
        out = model(*_inputs(dim=dim, batch=2))
        assert out.shape == (2,)


def test_build_model_rejects_unknown_variant():
    with pytest.raises(KeyError):
        build_model(ModelConfig(variant="model_9"), DIM)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def test_antisymmetry_penalty_is_zero_for_a_perfectly_antisymmetric_model():
    criterion = DDGLoss(lambda_antisym=0.1)
    pred = torch.tensor([1.0, -2.0, 0.5])
    target = torch.tensor([1.0, -2.0, 0.5])
    total, huber, antisym = criterion(pred, target, -pred)
    assert antisym.item() == pytest.approx(0.0)
    assert total.item() == pytest.approx(huber.item())


def test_antisymmetry_penalty_grows_with_inconsistency():
    criterion = DDGLoss(lambda_antisym=0.1)
    pred = torch.tensor([1.0, 1.0])
    target = torch.tensor([1.0, 1.0])
    _, _, consistent = criterion(pred, target, -pred)
    _, _, inconsistent = criterion(pred, target, pred)
    assert inconsistent.item() > consistent.item()


def test_loss_without_antisymmetry_ignores_the_reverse_prediction():
    criterion = DDGLoss(lambda_antisym=0.0)
    assert criterion.uses_antisymmetry is False
    pred = torch.tensor([1.0, 2.0])
    total, huber, antisym = criterion(pred, torch.tensor([1.0, 2.0]), pred)
    assert antisym.item() == 0.0
    assert total.item() == huber.item()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_metrics_are_perfect_on_an_exact_prediction():
    y = np.array([-1.0, 0.5, 2.0, -3.0])
    metrics = compute_metrics(y, y)
    assert metrics["pearson"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_antisymmetry_metrics_reward_exact_sign_reversal():
    forward = np.array([1.0, -2.0, 0.5, 3.0])
    metrics = antisymmetry_metrics(forward, -forward)
    assert metrics["correlation"] == pytest.approx(1.0)
    assert metrics["mean_bias"] == pytest.approx(0.0)
    assert metrics["abs_bias"] == pytest.approx(0.0)


def test_early_stopping_triggers_after_patience_is_exhausted():
    stopper = EarlyStopping(patience=2, min_delta=0.01)
    assert stopper(0.50, 1) is False
    assert stopper(0.50, 2) is False  # no improvement, 1 of 2
    assert stopper(0.50, 3) is True   # no improvement, 2 of 2
    assert stopper.early_stop is True
    assert stopper.best_epoch == 1
