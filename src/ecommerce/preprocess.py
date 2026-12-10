"""Estágio `preprocess` do pipeline DVC.

Lê o CSV bruto, valida e transforma com `load_data` e separa treino e
teste de forma estratificada, salvando os dois em data/processed/.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ecommerce.config import (
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_DATA_PATH,
    TEST_SIZE,
    TRAIN_DATA_PATH,
)
from ecommerce.logger import get_logger
from ecommerce.transform import load_data

logger = get_logger(__name__)


def split_data(
        df: pd.DataFrame,
        test_size: float = TEST_SIZE,
        seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separa treino e teste mantendo a proporção do target.

    Args:
        df (pd.DataFrame): Dados já transformados.
        test_size (float): Fração dos dados reservada para teste.
        seed (int): Semente do sorteio.
    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Treino e teste.
    """
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed,
        stratify=df[TARGET_COLUMN])
    logger.info(f"Split feito: treino {train.shape}, teste {test.shape}")
    return train, test


def save_split(df: pd.DataFrame, path: str | Path) -> None:
    """Salva um conjunto (treino ou teste) em CSV."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # LF fixo: mesmo hash no DVC em Windows, Linux e Docker
    df.to_csv(output_path, index=False, lineterminator="\n")
    logger.info(f"Conjunto salvo em {output_path}")


def main() -> None:
    """Executa o estágio: carrega, separa e salva os conjuntos."""
    df = load_data(RAW_DATA_PATH)
    train, test = split_data(df)
    save_split(train, TRAIN_DATA_PATH)
    save_split(test, TEST_DATA_PATH)


if __name__ == "__main__":
    main()
