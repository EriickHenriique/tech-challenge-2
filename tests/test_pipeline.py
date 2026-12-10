"""Testes dos estágios do pipeline DVC (preprocess, train, evaluate)."""

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TunedThresholdClassifierCV

from ecommerce.config import PARAMS_PATH, TARGET_COLUMN
from ecommerce.evaluate import compute_metrics
from ecommerce.params import load_params
from ecommerce.preprocess import split_data
from ecommerce.train import build_model, split_features_target


@pytest.fixture
def toy_df() -> pd.DataFrame:
    """DataFrame pequeno com 20% de classe positiva."""
    return pd.DataFrame({
        "feature": range(100),
        TARGET_COLUMN: [1 if i % 5 == 0 else 0 for i in range(100)],
    })


def test_split_keeps_target_proportion(toy_df):
    train, test = split_data(toy_df, test_size=0.2, seed=42)
    assert len(train) == 80 and len(test) == 20
    assert test[TARGET_COLUMN].mean() == pytest.approx(0.2)


def test_split_is_reproducible(toy_df):
    first, _ = split_data(toy_df, test_size=0.2, seed=42)
    second, _ = split_data(toy_df, test_size=0.2, seed=42)
    assert first.index.equals(second.index)


def test_split_features_target_drops_target(toy_df):
    X, y = split_features_target(toy_df)
    assert TARGET_COLUMN not in X.columns
    assert y.name == TARGET_COLUMN


def test_params_file_has_train_section():
    params = load_params("train", PARAMS_PATH)
    assert {"model", "threshold_scoring"} <= set(params)


def test_build_model_uses_class_weight_and_seed(toy_df):
    _, y = split_features_target(toy_df)
    model = build_model({"n_estimators": 10}, y, seed=7)
    assert isinstance(model, TunedThresholdClassifierCV)
    assert model.estimator.scale_pos_weight == pytest.approx(4.0)
    assert model.estimator.random_state == 7


def test_compute_metrics_returns_expected_keys(toy_df):
    _, y = split_features_target(toy_df)
    X = y.to_frame("feature")  # feature que separa as classes
    model = LogisticRegression().fit(X, y)
    metrics = compute_metrics(model, X, y)
    expected = {"accuracy", "precision", "recall", "f1", "pr_auc",
                "threshold"}
    assert set(metrics) == expected
    assert all(0 <= value <= 1 for value in metrics.values())
