"""Rastreamento de experimentos no MLflow (Tracking).

Funções compartilhadas pelos estágios `train` e `evaluate`: os dois
gravam no mesmo run, que fica com parâmetros, métricas e modelo.
"""

import mlflow

from ecommerce.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI

STAGE_TAG = "etapa"
CHAMPION_STAGE = "campeao"
MODEL_ARTIFACT_NAME = "modelo"


def setup_tracking() -> None:
    """Aponta o MLflow para o backend e o experimento do projeto."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def find_latest_run_id(stage: str = CHAMPION_STAGE) -> str | None:
    """
    Busca o run mais recente de uma etapa no experimento atual.

    Args:
        stage (str): Valor da tag `etapa` (ex.: "campeao").
    Returns:
        str | None: ID do run, ou None se ainda não existe.
    """
    runs = mlflow.search_runs(
        filter_string=f"tags.{STAGE_TAG} = '{stage}'",
        order_by=["start_time DESC"],
        max_results=1)
    return None if runs.empty else str(runs.loc[0, "run_id"])
