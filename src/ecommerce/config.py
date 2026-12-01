import os
from pathlib import Path

RANDOM_SEED = 42

TARGET_COLUMN = "Revenue"

PROJECT_ROOT = Path(
    os.getenv(
        "ECOMMERCE_PROJECT_ROOT", Path.cwd()
        )
    ).resolve()

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "docs" / "reports"

RAW_DATA_PATH = DATA_DIR / "online_shoppers_intention.csv"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_logreg.joblib"
CHAMPION_MODEL_PATH = MODELS_DIR / "champion.joblib"

CV_FOLDS = 5
TEST_SIZE = 0.2

# Corte padrão; modelos com ajuste de limiar usam o próprio corte.
PREDICTION_THRESHOLD = 0.5

# MLflow: tracking, experimento e Model Registry.
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
)
MLFLOW_EXPERIMENT = "ecommerce-purchase-intention"
REGISTERED_MODEL_NAME = "ecommerce-purchase-intention"
CHAMPION_ALIAS = "champion"
