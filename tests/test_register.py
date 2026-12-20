"""Testes do Model Registry: registro, promoção e idempotência."""

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from ecommerce import tracking
from ecommerce.config import TARGET_COLUMN
from ecommerce.register import (
    PROMOTED_TAG,
    get_champion,
    is_better,
    register_latest_model,
)
from ecommerce.train import build_model, log_training, split_features_target

NAME = "modelo-teste"
ALIAS = "champion"


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch) -> None:
    """MLflow isolado em pasta temporária, longe do mlflow.db real."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setattr(tracking, "MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(tracking, "MLFLOW_EXPERIMENT", "teste")
    tracking.setup_tracking()


@pytest.fixture
def toy_df() -> pd.DataFrame:
    """DataFrame pequeno com 20% de classe positiva."""
    return pd.DataFrame({
        "feature": [float(i % 5 == 0) for i in range(100)],
        TARGET_COLUMN: [1 if i % 5 == 0 else 0 for i in range(100)],
    })


def _train_run(df: pd.DataFrame, f1: float, pr_auc: float = 0.5) -> str:
    """Cria um run de treino com métricas de teste; devolve o run_id."""
    X, y = split_features_target(df)
    params = {"model": {"n_estimators": 5}, "threshold_scoring": "f1"}
    model = build_model(params["model"], y).fit(X, y)
    with mlflow.start_run(run_name="treino") as run:
        log_training(model, X, params)
        mlflow.log_metrics({"test_f1": f1, "test_pr_auc": pr_auc})
    return run.info.run_id


def _champion_version() -> str:
    """Versão que está com o alias no momento."""
    return str(get_champion(MlflowClient(), NAME, ALIAS).version)


def test_is_better_uses_tiebreak_and_handles_no_champion():
    assert is_better((0.7, 0.5), None)
    assert is_better((0.7, 0.6), (0.7, 0.5))
    assert not is_better((0.7, 0.5), (0.7, 0.5))
    assert not is_better((0.6, 0.9), (0.7, 0.5))


def test_first_model_becomes_champion(mlflow_tmp, toy_df):
    _train_run(toy_df, f1=0.70)
    version = register_latest_model(NAME, ALIAS)
    assert str(version.version) == "1"
    assert _champion_version() == "1"


def test_worse_model_is_registered_but_not_promoted(mlflow_tmp, toy_df):
    _train_run(toy_df, f1=0.70)
    register_latest_model(NAME, ALIAS)
    _train_run(toy_df, f1=0.60)
    version = register_latest_model(NAME, ALIAS)
    assert str(version.version) == "2"
    assert _champion_version() == "1"
    tags = MlflowClient().get_model_version(NAME, "2").tags
    assert tags[PROMOTED_TAG] == "False"


def test_better_model_takes_the_alias(mlflow_tmp, toy_df):
    _train_run(toy_df, f1=0.70)
    register_latest_model(NAME, ALIAS)
    _train_run(toy_df, f1=0.80)
    register_latest_model(NAME, ALIAS)
    assert _champion_version() == "2"
    champion = mlflow.sklearn.load_model(f"models:/{NAME}@{ALIAS}")
    assert len(champion.predict(toy_df[["feature"]])) == len(toy_df)


def test_same_run_is_not_registered_twice(mlflow_tmp, toy_df):
    _train_run(toy_df, f1=0.70)
    first = register_latest_model(NAME, ALIAS)
    second = register_latest_model(NAME, ALIAS)
    assert str(first.version) == str(second.version) == "1"


def test_register_without_runs_fails_clearly(mlflow_tmp):
    with pytest.raises(RuntimeError, match="Nenhum run"):
        register_latest_model(NAME, ALIAS)
