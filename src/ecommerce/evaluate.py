"""Estágio `evaluate` do pipeline DVC.

Avalia o modelo treinado no conjunto de teste e grava as métricas em
docs/reports/metrics.json, lidas pelo `dvc metrics show`. As mesmas
métricas vão para o run do treino no MLflow, com o prefixo `test_`.
"""

import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from ecommerce.config import (
    CHAMPION_MODEL_PATH,
    METRICS_PATH,
    PREDICTION_THRESHOLD,
    TEST_DATA_PATH,
)
from ecommerce.logger import get_logger
from ecommerce.tracking import find_latest_run_id, setup_tracking
from ecommerce.train import split_features_target

logger = get_logger(__name__)

# Usado só se o treino ainda não tiver um run no MLflow.
FALLBACK_RUN_NAME = "AVALIACAO | teste"


def compute_metrics(
        model: ClassifierMixin,
        X: pd.DataFrame,
        y: pd.Series) -> dict[str, float]:
    """
    Calcula as métricas de classificação no conjunto informado.

    Args:
        model (ClassifierMixin): Modelo treinado.
        X (pd.DataFrame): Features.
        y (pd.Series): Target verdadeiro.
    Returns:
        dict[str, float]: Métricas arredondadas em 4 casas.
    """
    y_pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "pr_auc": average_precision_score(y, proba),
        "threshold": getattr(model, "best_threshold_", PREDICTION_THRESHOLD),
    }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def save_metrics(metrics: dict[str, float], path: str | Path) -> None:
    """Grava as métricas em JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(metrics, indent=2) + "\n"
    output_path.write_text(content, encoding="utf-8", newline="\n")
    logger.info(f"Métricas salvas em {output_path}: {metrics}")


def log_test_metrics(metrics: dict[str, float]) -> None:
    """
    Grava as métricas de teste no run do treino mais recente.

    Args:
        metrics (dict[str, float]): Métricas do conjunto de teste.
    """
    setup_tracking()
    run_id = find_latest_run_id()
    run_name = None if run_id else FALLBACK_RUN_NAME
    with mlflow.start_run(run_id=run_id, run_name=run_name):
        mlflow.log_metrics(
            {f"test_{name}": value for name, value in metrics.items()})
    logger.info(f"Métricas de teste registradas no MLflow (run {run_id})")


def main() -> None:
    """Executa o estágio: carrega modelo e teste, mede e salva."""
    model = joblib.load(CHAMPION_MODEL_PATH)
    X, y = split_features_target(pd.read_csv(TEST_DATA_PATH))
    metrics = compute_metrics(model, X, y)
    save_metrics(metrics, METRICS_PATH)
    log_test_metrics(metrics)


if __name__ == "__main__":
    main()
