"""Estágio `train` do pipeline DVC.

Versão mínima do treino do notebook: treina só o modelo vencedor
(XGBoost tunado + ajuste de limiar por F1), com os hiperparâmetros de
configs/params.yaml, e salva o modelo em models/.
"""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from xgboost import XGBClassifier

from ecommerce.config import (
    CHAMPION_MODEL_PATH,
    CV_FOLDS,
    RANDOM_SEED,
    TARGET_COLUMN,
    TRAIN_DATA_PATH,
)
from ecommerce.logger import get_logger
from ecommerce.params import load_params

logger = get_logger(__name__)


def split_features_target(
        df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa as features (X) do target (y)."""
    return df.drop(columns=TARGET_COLUMN), df[TARGET_COLUMN]


def build_model(
        model_params: dict[str, Any],
        y: pd.Series,
        scoring: str = "f1",
        seed: int = RANDOM_SEED) -> TunedThresholdClassifierCV:
    """
    Monta o XGBoost com peso de classe e ajuste de limiar.

    Args:
        model_params (dict[str, Any]): Hiperparâmetros do XGBoost.
        y (pd.Series): Target do treino, para o peso da classe positiva.
        scoring (str): Métrica usada para escolher o limiar.
        seed (int): Semente do modelo e da validação cruzada.
    Returns:
        TunedThresholdClassifierCV: Modelo ainda não treinado.
    """
    pos_weight = (y == 0).sum() / (y == 1).sum()
    xgb = XGBClassifier(
        **model_params, scale_pos_weight=pos_weight,
        eval_metric="logloss", random_state=seed, n_jobs=1)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return TunedThresholdClassifierCV(
        xgb, scoring=scoring, cv=cv, n_jobs=-1)


def train_model(
        train_path: str | Path,
        params: dict[str, Any]) -> TunedThresholdClassifierCV:
    """Lê o conjunto de treino e treina o modelo."""
    X, y = split_features_target(pd.read_csv(train_path))
    model = build_model(params["model"], y, params["threshold_scoring"])
    logger.info(f"Treinando XGBoost com {X.shape[0]} linhas")
    model.fit(X, y)
    logger.info(f"Limiar escolhido: {model.best_threshold_:.3f}")
    return model


def save_model(model: TunedThresholdClassifierCV, path: str | Path) -> None:
    """Salva o modelo treinado com joblib."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    logger.info(f"Modelo salvo em {output_path}")


def main() -> None:
    """Executa o estágio: treina e salva o modelo."""
    model = train_model(TRAIN_DATA_PATH, load_params("train"))
    save_model(model, CHAMPION_MODEL_PATH)


if __name__ == "__main__":
    main()
