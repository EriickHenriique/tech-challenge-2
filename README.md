# tech challenge 2 - fiap

Pipeline de ML para prever a propensão de compra de usuários de e-commerce a
partir do comportamento de navegação (dataset *Online Shoppers Purchasing
Intention*, Kaggle).

## Ambiente de desenvolvimento

### Pré-requisitos

- Python **3.13** ou superior
- [Poetry](https://python-poetry.org/) 2.x (ex.: `pipx install poetry`)

### Instalação do zero

```bash
git clone https://github.com/EriickHenriique/tech-challenge-2.git
cd tech-challenge-2
poetry install            # cria o .venv, instala o lock e o pacote `ecommerce`
cp .env.example .env      # opcional: ajuste as variáveis se precisar
poetry run pytest         # confirma que a instalação funcionou
```

O `poetry install` segue as versões exatas do `poetry.lock` e instala o pacote
`ecommerce` (código em `src/`), que pode ser importado sem ajustar o `PYTHONPATH`.

### Configuração (`.env`)

Tudo que muda entre máquinas ou ambientes fica em variáveis de ambiente, lidas
por `src/ecommerce/config.py`. O `.env.example` documenta todas elas, com os
valores padrão. O `.env` real **não** vai para o Git. Variáveis já definidas no
ambiente (Docker, CI) têm prioridade sobre o arquivo.

| Variável | Padrão | Para que serve |
|---|---|---|
| `RANDOM_SEED` | `42` | Semente de split, modelos e validação cruzada |
| `ECOMMERCE_PROJECT_ROOT` | pasta atual | Raiz de `data/`, `models/` e `mlflow.db` |
| `KAGGLE_DATASET` | `imakash3011/online-shoppers-purchasing-intention-dataset` | Dataset baixado pelo `download_data` |
| `CV_FOLDS` / `TEST_SIZE` | `5` / `0.2` | Validação cruzada e tamanho do teste |
| `PREDICTION_THRESHOLD` | `0.5` | Corte padrão de classificação |
| `MLFLOW_TRACKING_URI` | `sqlite:///<raiz>/mlflow.db` | Onde o MLflow grava os runs |
| `MLFLOW_EXPERIMENT` / `REGISTERED_MODEL_NAME` / `CHAMPION_ALIAS` | `ecommerce-purchase-intention` / idem / `champion` | Experimento e Model Registry |
| `LOG_LEVEL` | `INFO` | Nível dos logs (JSON no stdout) |

### Comandos do dia a dia

```bash
poetry run python -m ecommerce.download_data   # baixa o dataset para data/
poetry run pytest                              # roda os testes
poetry run flake8 src tests                    # roda o linter
poetry add <pacote>                            # adiciona dependência
poetry add --group dev <pacote>                # adiciona dependência de desenvolvimento
```

Os arquivos `requirements.txt` e `requirements-dev.txt` são gerados a partir do
lock, para quem não usa Poetry:

```bash
poetry export -f requirements.txt --without-hashes -o requirements.txt
poetry export -f requirements.txt --without-hashes --with dev -o requirements-dev.txt
```

> `poetry export` precisa do plugin: `poetry self add poetry-plugin-export`
> (ou `pipx inject poetry poetry-plugin-export`).
