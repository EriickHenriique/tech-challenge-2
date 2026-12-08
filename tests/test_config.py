"""Testes da configuração: padrões, .env e .env.example."""

import importlib
from pathlib import Path

import pytest

import ecommerce.config as config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = PROJECT_ROOT / ".env.example"

ENV_VARS = [
    "RANDOM_SEED",
    "ECOMMERCE_PROJECT_ROOT",
    "MLFLOW_TRACKING_URI",
    "TEST_SIZE",
    "LOG_LEVEL",
]


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """Remove variáveis do ambiente e roda numa pasta sem .env."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    importlib.reload(config)


def test_default_seed_is_42(clean_env):
    reloaded = importlib.reload(config)
    assert reloaded.RANDOM_SEED == 42


def test_env_vars_override_defaults(clean_env, monkeypatch):
    monkeypatch.setenv("RANDOM_SEED", "7")
    monkeypatch.setenv("TEST_SIZE", "0.3")
    monkeypatch.setenv("ECOMMERCE_PROJECT_ROOT", str(clean_env))
    reloaded = importlib.reload(config)
    assert reloaded.RANDOM_SEED == 7
    assert reloaded.TEST_SIZE == pytest.approx(0.3)
    assert reloaded.DATA_DIR == clean_env.resolve() / "data"


def test_dotenv_file_is_loaded(clean_env):
    (clean_env / ".env").write_text("RANDOM_SEED=123\n", encoding="utf-8")
    reloaded = importlib.reload(config)
    assert reloaded.RANDOM_SEED == 123


def test_mlflow_uri_defaults_to_local_sqlite(clean_env):
    reloaded = importlib.reload(config)
    assert reloaded.MLFLOW_TRACKING_URI.startswith("sqlite:///")


def test_env_example_documents_all_variables():
    content = ENV_EXAMPLE.read_text(encoding="utf-8")
    for name in ENV_VARS:
        assert f"{name}=" in content, f"{name} ausente no .env.example"
