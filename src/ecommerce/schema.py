from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ecommerce.logger import get_logger

logger = get_logger(__name__)


class EcommerceDataSchema(BaseModel):
    """Schema de dados para o dataset de e-commerce"""

    model_config = ConfigDict(extra="ignore")

    Administrative: int = Field(
        description="Número de páginas administrativas visitadas")
    Administrative_Duration: float = Field(
        description="Tempo total em páginas administrativas")
    Informational: int = Field(
        description="Número de páginas informativas visitadas")
    Informational_Duration: float = Field(
        description="Tempo total em páginas informativas")
    ProductRelated: int = Field(
        description="Número de páginas visitadas relacionadas "
                    "a produtos")
    ProductRelated_Duration: float = Field(
        description="Tempo total em páginas relacionadas com produtos")
    BounceRates: float = Field(
        description="Porcentagem de visitantes que entram no site e"
                    " não realizam nenhuma ação antes de sair")
    ExitRates: float = Field(
        description="Porcentagem de visitantes que saem do site "
                    "a partir de uma página específica")
    PageValues: float = Field(
        description="Valor médio de uma página visitada"
                    " antes de uma transação")
    SpecialDay: float = Field(
        description="Proximidade de um dia especial (ex: feriados, "
                    "Natal, Dia dos Namorados, etc.)")
    Month: str = Field(
        description="Mês de referência")
    OperatingSystems: int = Field(
        description="Sistema operacional do visitante")
    Browser: int = Field(
        description="Navegador utilizado pelo visitante")
    Region: int = Field(
        description="Região geográfica do visitante")
    TrafficType: int = Field(
        description="Tipo de tráfego do visitante")
    VisitorType: str = Field(
        description="Tipo de visitante")
    Weekend: bool = Field(
        description="Indica se o dia é fim de semana")
    Revenue: bool = Field(
        description="Indica se houve receita gerada pelo visitante")

    @model_validator(mode="before")
    @classmethod
    def check_schema(cls, data: Any) -> Any:
        """Confirma se o registro tem todas as colunas do schema."""
        if not isinstance(data, dict):
            return data

        missing = set(cls.model_fields) - set(data)
        if missing:
            logger.error(
                f"Dados não passaram no {cls.__name__}. "
                f"Colunas ausentes: {sorted(missing)}")
            raise ValueError(f"Colunas ausentes: {sorted(missing)}")

        logger.info(f"Dados passaram no {cls.__name__}")
        return data


class EcommerceDataTransform(BaseModel):
    """Schema do dataset de e-commerce após o feature engineering.

    Valida o DataFrame já transformado (mapeamentos, conversões de tipo
    e novas features, conforme o notebook) antes do treino do modelo.
    """

    model_config = ConfigDict(extra="forbid")

    # Colunas originais
    Administrative: int = Field(
        ge=0,
        description="Número de páginas administrativas visitadas")
    Administrative_Duration: float = Field(
        ge=0,
        description="Tempo total em páginas administrativas")
    Informational: int = Field(
        ge=0,
        description="Número de páginas informativas visitadas")
    Informational_Duration: float = Field(
        ge=0,
        description="Tempo total em páginas informativas")
    ProductRelated: int = Field(
        ge=0,
        description="Número de páginas visitadas relacionadas "
                    "a produtos")
    ProductRelated_Duration: float = Field(
        ge=0,
        description="Tempo total em páginas relacionadas com produtos")
    BounceRates: float = Field(
        ge=0, le=1,
        description="Porcentagem de visitantes que entram no site e"
                    " não realizam nenhuma ação antes de sair")
    ExitRates: float = Field(
        ge=0, le=1,
        description="Porcentagem de visitantes que saem do site "
                    "a partir de uma página específica")
    PageValues: float = Field(
        ge=0,
        description="Valor médio de uma página visitada"
                    " antes de uma transação")
    SpecialDay: float = Field(
        ge=0, le=1,
        description="Proximidade de um dia especial (ex: feriados, "
                    "Natal, Dia dos Namorados, etc.)")
    Month: int = Field(
        ge=1, le=12,
        description="Mês de referência mapeado para inteiro "
                    "(Jan=1, ..., Dec=12)")
    OperatingSystems: int = Field(
        description="Sistema operacional do visitante")
    Browser: int = Field(
        description="Navegador utilizado pelo visitante")
    Region: int = Field(
        description="Região geográfica do visitante")
    TrafficType: int = Field(
        description="Tipo de tráfego do visitante")
    VisitorType: int = Field(
        ge=0, le=2,
        description="Tipo de visitante mapeado para inteiro "
                    "(New_Visitor=0, Returning_Visitor=1, Other=2)")
    Weekend: int = Field(
        ge=0, le=1,
        description="Indica se o dia é fim de semana (0 ou 1)")
    Revenue: int = Field(
        ge=0, le=1,
        description="Indica se houve receita gerada pelo visitante "
                    "(0 ou 1)")

    # Features criadas no feature engineering
    TotalPages: int = Field(
        ge=0,
        description="Total de páginas visitadas (Administrative + "
                    "Informational + ProductRelated)")
    TotalDuration: float = Field(
        ge=0,
        description="Tempo total de navegação (soma das durações "
                    "administrativa, informativa e de produtos)")
    ValuePerProduct: float = Field(
        ge=0,
        description="PageValues / (ProductRelated + 1)")
    PageValuePerDuration: float = Field(
        ge=0,
        description="PageValues / (TotalDuration + 1)")
    ProductFocusRatio: float = Field(
        ge=0, le=1,
        description="Proporção de páginas de produto: "
                    "ProductRelated / (TotalPages + 1)")
    ProductTimeRatio: float = Field(
        ge=0,
        description="Tempo médio por página de produto: "
                    "ProductRelated_Duration / (ProductRelated + 1)")
    BounceExitDiff: float = Field(
        ge=0, le=2,
        description="Soma das taxas de saída e rejeição "
                    "(ExitRates + BounceRates)")

    @model_validator(mode="before")
    @classmethod
    def check_schema(cls, data: Any) -> Any:
        """Confirma se o registro transformado tem exatamente as
        colunas esperadas pelo modelo."""
        if not isinstance(data, dict):
            return data

        missing = set(cls.model_fields) - set(data)
        extra = set(data) - set(cls.model_fields)
        if missing or extra:
            logger.error(
                f"Dados não passaram no {cls.__name__}. "
                f"Colunas ausentes: {sorted(missing)}; "
                f"colunas extras: {sorted(extra)}")
            raise ValueError(
                f"Colunas ausentes: {sorted(missing)}; "
                f"colunas extras: {sorted(extra)}")

        logger.info(f"Dados passaram no {cls.__name__}")
        return data

    @classmethod
    def check_duplicates(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Confirma se o DataFrame transformado não tem linhas
        duplicadas."""
        duplicated = int(df.duplicated().sum())
        if duplicated:
            logger.error(
                f"Dados não passaram no {cls.__name__}. "
                f"Linhas duplicadas: {duplicated}")
            raise ValueError(f"Linhas duplicadas: {duplicated}")

        logger.info(f"Sem linhas duplicadas no {cls.__name__}")
        return df
