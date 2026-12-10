"""Estágio `evaluate` do pipeline DVC.

Avalia o modelo treinado no conjunto de teste e grava as métricas em
docs/reports/metrics.json, lidas pelo `dvc metrics show`.
"""

import json
from pathlib import Path

import joblib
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
from ecommerce.train import split_features_target

logger = get_logger(__name__)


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


def main() -> None:
    """Executa o estágio: carrega modelo e teste, mede e salva."""
    model = joblib.load(CHAMPION_MODEL_PATH)
    X, y = split_features_target(pd.read_csv(TEST_DATA_PATH))
    save_metrics(compute_metrics(model, X, y), METRICS_PATH)


if __name__ == "__main__":
    main()
