import shutil
from pathlib import Path

import kagglehub

from ecommerce.config import (
    KAGGLE_DATASET,
    RAW_DATA_FILENAME,
    RAW_DATA_PATH,
)
from ecommerce.logger import get_logger

logger = get_logger(__name__)


# Configurações do dataset (vêm de ecommerce.config / .env)
DATASET_NAME = KAGGLE_DATASET
OUTPUT = RAW_DATA_PATH
FILENAME = RAW_DATA_FILENAME


# Função para baixar o dataset do Kaggle e salvar em um arquivo CSV
def download_dataset(
        dataset: str = DATASET_NAME,
        output: str | Path = OUTPUT) -> Path:
    """
    Baixa o dataset do Kaggle e salva em um arquivo CSV.

    Args:
        dataset (str): Nome do dataset no Kaggle.
        output (str | Path): Caminho para salvar o arquivo CSV.
    Returns:
        Path: Caminho para o arquivo CSV baixado.
    """

    # Baixa o dataset do KaggleHub e move o arquivo CSV para o caminho.
    dataset_path = Path(
        kagglehub.dataset_download(dataset, force_download=True)
        )

    source_file = dataset_path / FILENAME
    if not source_file.exists():
        logger.error(
            f"Arquivo {FILENAME} não encontrado no dataset {dataset}.")
        raise FileNotFoundError(
            f"Arquivo {FILENAME} não encontrado no dataset {dataset}.")

    # Cria o diretório de saída, se não existir, e move o arquivo CSV.
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_file, output_path)
    logger.info(f"Arquivo {FILENAME} movido para {output_path}.")
    return output_path


# Função principal
def main() -> None:
    """
    Função principal para baixar o dataset.
    """
    try:
        download_dataset()
        logger.info("Download do dataset concluído com sucesso.")
    except Exception as e:
        logger.error(f"Erro ao baixar o dataset: {e}")
        raise


# Executa a função principal se o script for executado diretamente
if __name__ == "__main__":
    main()
