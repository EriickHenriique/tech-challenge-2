"""Configuração central do projeto.

Valores que mudam entre máquinas ou ambientes (caminhos, MLflow,
semente, limiar) vêm de variáveis de ambiente, carregadas do arquivo
`.env` na raiz do projeto. O `.env.example` documenta todas elas; sem
`.env`, valem os padrões abaixo.
"""

import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

# Procura o .env a partir da pasta onde o comando roda. Não sobrescreve
# variáveis já definidas (ex.: no Docker ou na CI).
load_dotenv(find_dotenv(usecwd=True), override=False)


def _env_str(name: str, default: str) -> str:
    """Lê uma variável de ambiente como texto."""
    return os.getenv(name) or default


def _env_int(name: str, default: int) -> int:
    """Lê uma variável de ambiente como inteiro."""
    return int(_env_str(name, str(default)))


def _env_float(name: str, default: float) -> float:
    """Lê uma variável de ambiente como número decimal."""
    return float(_env_str(name, str(default)))


# Reprodutibilidade
RANDOM_SEED = _env_int("RANDOM_SEED", 42)

TARGET_COLUMN = "Revenue"

# Caminhos
PROJECT_ROOT = Path(_env_str("ECOMMERCE_PROJECT_ROOT", str(Path.cwd())))
PROJECT_ROOT = PROJECT_ROOT.resolve()

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "docs" / "reports"

RAW_DATA_FILENAME = "online_shoppers_intention.csv"
RAW_DATA_PATH = DATA_DIR / RAW_DATA_FILENAME
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_logreg.joblib"
CHAMPION_MODEL_PATH = MODELS_DIR / "champion.joblib"

# Saídas do pipeline DVC (dvc.yaml)
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_DATA_PATH = PROCESSED_DATA_DIR / "test.csv"
PARAMS_PATH = PROJECT_ROOT / "configs" / "params.yaml"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# Dataset no Kaggle
KAGGLE_DATASET = _env_str(
    "KAGGLE_DATASET",
    "imakash3011/online-shoppers-purchasing-intention-dataset",
)

# Treino e avaliação
CV_FOLDS = _env_int("CV_FOLDS", 5)
TEST_SIZE = _env_float("TEST_SIZE", 0.2)

# Corte padrão; modelos com ajuste de limiar usam o próprio corte.
PREDICTION_THRESHOLD = _env_float("PREDICTION_THRESHOLD", 0.5)

# MLflow: tracking, experimento e Model Registry.
MLFLOW_TRACKING_URI = _env_str(
    "MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)
MLFLOW_EXPERIMENT = _env_str(
    "MLFLOW_EXPERIMENT", "ecommerce-purchase-intention"
)
REGISTERED_MODEL_NAME = _env_str(
    "REGISTERED_MODEL_NAME", "ecommerce-purchase-intention"
)
CHAMPION_ALIAS = _env_str("CHAMPION_ALIAS", "champion")

# Logs
LOG_LEVEL = _env_str("LOG_LEVEL", "INFO").upper()
