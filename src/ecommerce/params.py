"""Leitura dos parâmetros do pipeline (configs/params.yaml)."""

from pathlib import Path
from typing import Any

import yaml

from ecommerce.config import PARAMS_PATH


def load_params(
        section: str,
        path: str | Path = PARAMS_PATH) -> dict[str, Any]:
    """
    Lê uma seção do arquivo de parâmetros.

    Args:
        section (str): Nome da seção (ex.: "train").
        path (str | Path): Caminho do params.yaml.
    Returns:
        dict[str, Any]: Parâmetros da seção.
    """
    with open(path, encoding="utf-8") as file:
        params = yaml.safe_load(file)
    return params[section]
