"""Smoke test: o `poetry install` deixa o pacote e as dependências
prontos para importar."""

import importlib

import pytest

MODULES = [
    "ecommerce.config",
    "ecommerce.logger",
    "ecommerce.schema",
    "ecommerce.transform",
    "ecommerce.download_data",
    "ecommerce.params",
    "ecommerce.preprocess",
    "ecommerce.train",
    "ecommerce.evaluate",
    "ecommerce.register",
    "sklearn",
    "pandas",
    "mlflow",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    assert importlib.import_module(module) is not None
