"""Testes do rastreamento no MLflow (tracking, train e evaluate)."""

import mlflow
import pandas as pd
import pytest

from ecommerce import tracking
from ecommerce.config import TARGET_COLUMN
from ecommerce.evaluate import log_test_metrics
from ecommerce.train import build_model, log_training, split_features_target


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


def _train_and_log(df: pd.DataFrame) -> str:
    """Treina um modelo pequeno e registra o run; devolve o run_id."""
    X, y = split_features_target(df)
    params = {"model": {"n_estimators": 5}, "threshold_scoring": "f1"}
    model = build_model(params["model"], y).fit(X, y)
    with mlflow.start_run(run_name="treino") as run:
        log_training(model, X, params)
    return run.info.run_id


def test_find_latest_run_id_without_runs(mlflow_tmp):
    assert tracking.find_latest_run_id() is None


def test_log_training_records_params_metrics_and_model(mlflow_tmp, toy_df):
    run_id = _train_and_log(toy_df)
    run = mlflow.get_run(run_id)
    assert run.data.tags[tracking.STAGE_TAG] == tracking.CHAMPION_STAGE
    assert run.data.params["n_estimators"] == "5"
    assert {"threshold", "cv_f1_no_limiar"} <= set(run.data.metrics)
    uri = f"runs:/{run_id}/{tracking.MODEL_ARTIFACT_NAME}"
    loaded = mlflow.sklearn.load_model(uri)
    assert len(loaded.predict(toy_df[["feature"]])) == len(toy_df)


def test_log_test_metrics_goes_to_training_run(mlflow_tmp, toy_df):
    run_id = _train_and_log(toy_df)
    log_test_metrics({"f1": 0.7, "pr_auc": 0.8})
    assert tracking.find_latest_run_id() == run_id
    run = mlflow.get_run(run_id)
    assert run.info.run_name == "treino"
    assert run.data.metrics["test_f1"] == pytest.approx(0.7)
    assert run.data.metrics["test_pr_auc"] == pytest.approx(0.8)


def test_log_test_metrics_without_training_run(mlflow_tmp):
    log_test_metrics({"f1": 0.7})
    runs = mlflow.search_runs()
    assert list(runs["tags.mlflow.runName"]) == ["AVALIACAO | teste"]
