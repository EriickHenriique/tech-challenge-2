# syntax=docker/dockerfile:1

# Imagem do pipeline de propensão de compra.
# Dois estágios: o `builder` instala as dependências com o Poetry (a partir
# do poetry.lock); o `runtime` leva só o .venv pronto e o código, sem Poetry.

ARG PYTHON_VERSION=3.13

# ---------- Estágio 1: instala as dependências com o Poetry ----------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV POETRY_VERSION=2.5.3 \
    POETRY_NO_INTERACTION=1 \
    POETRY_VIRTUALENVS_IN_PROJECT=true \
    PIP_NO_CACHE_DIR=1

RUN pip install "poetry==${POETRY_VERSION}"

WORKDIR /app

# Só os arquivos de dependências primeiro: enquanto o lock não mudar, o
# Docker reaproveita esta camada e não reinstala tudo a cada mudança de código.
COPY pyproject.toml poetry.lock poetry.toml ./
RUN poetry install --only main --no-root

# Agora o código: instala o pacote `ecommerce` no .venv
COPY README.md ./
COPY src ./src
RUN poetry install --only main

# ---------- Estágio 2: imagem final, só com o necessário para rodar ----------
FROM python:${PYTHON_VERSION}-slim AS runtime

# libgomp1: OpenMP, exigido pelo LightGBM/XGBoost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Usuário sem privilégios para rodar o pipeline
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ECOMMERCE_PROJECT_ROOT=/app \
    GIT_PYTHON_REFRESH=quiet

COPY --from=builder --chown=appuser:appuser /app/.venv ./.venv
COPY --chown=appuser:appuser . .
RUN chown appuser:appuser /app

USER appuser

# A imagem não leva a pasta .git: o DVC roda em modo "sem SCM".
# Fica no config.local, que não vai para o Git nem altera o .dvc/config.
RUN dvc config --local core.no_scm true \
    && dvc config --local core.autostage false \
    && dvc config --local core.analytics false

# Padrão: baixa o dataset (se não veio por volume) e roda o pipeline do DVC.
# Outros comandos: `docker run --rm <imagem> dvc dag`
CMD ["sh", "-c", "set -e; [ -f data/online_shoppers_intention.csv ] || python -m ecommerce.download_data; dvc repro; dvc metrics show"]
