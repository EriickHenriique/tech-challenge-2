"""Estágio `register` do pipeline DVC (MLflow Model Registry).

Registra o modelo do run de treino mais recente como nova versão de
REGISTERED_MODEL_NAME e o promove com o alias CHAMPION_ALIAS só se
ele superar o campeão atual no teste (F1, com PR-AUC como desempate,
o mesmo critério do notebook). Um modelo pior fica registrado, mas
não é promovido.
"""

import mlflow
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from ecommerce.config import CHAMPION_ALIAS, REGISTERED_MODEL_NAME
from ecommerce.logger import get_logger
from ecommerce.tracking import (
    MODEL_ARTIFACT_NAME,
    find_latest_run_id,
    setup_tracking,
)

logger = get_logger(__name__)

# Critério do campeão, em ordem: métrica principal e desempate.
RANKING_METRICS = ("test_f1", "test_pr_auc")
PROMOTED_TAG = "promovido"

Score = tuple[float, ...]


def get_run_score(client: MlflowClient, run_id: str) -> Score:
    """
    Lê as métricas de teste de um run na ordem do critério.

    Args:
        client (MlflowClient): Cliente do MLflow.
        run_id (str): ID do run de treino.
    Returns:
        Score: Valores de RANKING_METRICS (-inf quando ausente).
    """
    metrics = client.get_run(run_id).data.metrics
    return tuple(metrics.get(name, float("-inf")) for name in RANKING_METRICS)


def get_champion(
        client: MlflowClient,
        name: str = REGISTERED_MODEL_NAME,
        alias: str = CHAMPION_ALIAS) -> ModelVersion | None:
    """Devolve a versão que tem o alias, ou None se ainda não há."""
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def is_better(challenger: Score, champion: Score | None) -> bool:
    """Compara métrica a métrica; sem campeão, o desafiante vence."""
    return champion is None or challenger > champion


def register_run_model(
        client: MlflowClient,
        run_id: str,
        name: str = REGISTERED_MODEL_NAME) -> ModelVersion:
    """
    Registra o modelo do run, sem duplicar se o run já foi registrado.

    Args:
        client (MlflowClient): Cliente do MLflow.
        run_id (str): ID do run de treino.
        name (str): Nome do modelo no Registry.
    Returns:
        ModelVersion: Versão nova ou a já existente para o run.
    """
    existing = client.search_model_versions(
        f"name = '{name}' and run_id = '{run_id}'")
    if existing:
        logger.info(f"Run {run_id} já registrado (v{existing[0].version})")
        return existing[0]
    model_uri = f"runs:/{run_id}/{MODEL_ARTIFACT_NAME}"
    version = mlflow.register_model(model_uri, name)
    logger.info(f"Modelo registrado: {name} v{version.version}")
    return version


def tag_version(
        client: MlflowClient,
        version: ModelVersion,
        score: Score,
        promoted: bool) -> None:
    """Grava na versão as métricas do critério e se foi promovida."""
    tags = dict(zip(RANKING_METRICS, score))
    tags[PROMOTED_TAG] = promoted
    for key, value in tags.items():
        client.set_model_version_tag(
            version.name, version.version, key, str(value))


def promote_if_better(
        client: MlflowClient,
        version: ModelVersion,
        alias: str = CHAMPION_ALIAS) -> bool:
    """
    Move o alias para a versão se ela superar o campeão atual.

    Args:
        client (MlflowClient): Cliente do MLflow.
        version (ModelVersion): Versão desafiante.
        alias (str): Alias do campeão.
    Returns:
        bool: True se a versão foi promovida.
    """
    score = get_run_score(client, version.run_id)
    champion = get_champion(client, version.name, alias)
    champion_score = (
        get_run_score(client, champion.run_id) if champion else None)
    promoted = is_better(score, champion_score)
    if promoted:
        client.set_registered_model_alias(
            version.name, alias, version.version)
    tag_version(client, version, score, promoted)
    logger.info(
        f"v{version.version} {score} x campeão {champion_score}: "
        f"{'promovida' if promoted else 'não promovida'} a @{alias}")
    return promoted


def register_latest_model(
        name: str = REGISTERED_MODEL_NAME,
        alias: str = CHAMPION_ALIAS) -> ModelVersion:
    """Registra o run de treino mais recente e decide a promoção."""
    run_id = find_latest_run_id()
    if run_id is None:
        raise RuntimeError(
            "Nenhum run de treino no MLflow. Rode `dvc repro --force`.")
    client = MlflowClient()
    version = register_run_model(client, run_id, name)
    promote_if_better(client, version, alias)
    return version


def main() -> None:
    """Executa o estágio: registra e promove o modelo."""
    setup_tracking()
    register_latest_model()


if __name__ == "__main__":
    main()
