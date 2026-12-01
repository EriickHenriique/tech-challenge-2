from pathlib import Path

import pandas as pd

from ecommerce.config import DATA_DIR
from ecommerce.logger import get_logger
from ecommerce.schema import EcommerceDataSchema, EcommerceDataTransform

logger = get_logger(__name__)


def validate_rows(df: pd.DataFrame, schema: type) -> None:
    """Valida cada linha do DataFrame com o schema informado."""
    logger.info(
        f"Validando {len(df)} linhas com o contrato {schema.__name__}")
    for row in df.to_dict("records"):
        schema.model_validate(row)
    logger.info(f"Contrato {schema.__name__} validado com sucesso")


def encode_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Mapeia Month e VisitorType para inteiros e converte as colunas
    categóricas e booleanas para int."""
    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "June": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }
    visitor_type_map = {
        "New_Visitor": 0, "Returning_Visitor": 1, "Other": 2,
    }
    int_columns = [
        "OperatingSystems", "Browser", "Region", "TrafficType",
        "Weekend", "Revenue",
    ]

    logger.info("Iniciando encoding das colunas")
    df = df.copy()

    df["Month"] = df["Month"].map(month_map)
    df["VisitorType"] = df["VisitorType"].map(visitor_type_map)
    logger.info("Month e VisitorType mapeados para inteiros")

    for col in ["Month", "VisitorType"]:
        unmapped = int(df[col].isna().sum())
        if unmapped:
            logger.warning(
                f"{unmapped} valores de {col} não foram mapeados")

    df[int_columns] = df[int_columns].astype(int)
    logger.info(f"Colunas convertidas para int: {int_columns}")
    return df


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as novas features definidas no notebook."""
    logger.info("Iniciando criação das features")
    columns_before = set(df.columns)
    df = df.copy()
    df["TotalPages"] = (
        df["Administrative"]
        + df["Informational"]
        + df["ProductRelated"]
    )
    df["TotalDuration"] = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )
    df["ValuePerProduct"] = df["PageValues"] / (df["ProductRelated"] + 1)
    df["PageValuePerDuration"] = (
        df["PageValues"] / (df["TotalDuration"] + 1)
    )
    df["ProductFocusRatio"] = (
        df["ProductRelated"] / (df["TotalPages"] + 1)
    )
    df["ProductTimeRatio"] = (
        df["ProductRelated_Duration"] / (df["ProductRelated"] + 1)
    )
    df["BounceExitDiff"] = df["ExitRates"] + df["BounceRates"]

    new_features = [c for c in df.columns if c not in columns_before]
    logger.info(f"{len(new_features)} features criadas: {new_features}")
    return df


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica as transformações finais do notebook."""
    logger.info(f"Iniciando transformações: {df.shape}")

    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    logger.info(
        f"Duplicatas removidas: {rows_before - len(df)} "
        f"(restam {len(df)} linhas)")

    df = encode_columns(df)
    df = create_features(df)

    logger.info(f"Transformações concluídas: {df.shape}")
    return df


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    """Lê o CSV, valida no contrato de entrada, aplica as
    transformações e valida no contrato final."""
    if path is None:
        path = DATA_DIR / "online_shoppers_intention.csv"

    logger.info(f"Carregando dados de {path}")
    df = pd.read_csv(path)
    logger.info(f"CSV carregado: {df.shape}")

    validate_rows(df, EcommerceDataSchema)

    df = transform_data(df)

    validate_rows(df, EcommerceDataTransform)
    EcommerceDataTransform.check_duplicates(df)

    logger.info(f"Dados prontos para treino: {df.shape}")
    return df
