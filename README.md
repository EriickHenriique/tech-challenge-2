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
poetry run dvc pull       # traz o dataset versionado (ver "Versionamento de dados")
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

## Versionamento de dados (DVC)

O dataset `data/online_shoppers_intention.csv` é versionado pelo
[DVC](https://dvc.org/), não pelo Git. No Git fica só o arquivo
`data/online_shoppers_intention.csv.dvc`, com o hash (md5) e o tamanho da
versão em uso. O CSV em si fica no cache do DVC (`.dvc/cache`) e no remote.

O remote padrão (`local-storage`) é uma pasta **local**, ao lado do
repositório: `../dvc-storage`. O DVC já vem instalado pelo `poetry install`.

### Obter os dados depois de clonar

```bash
poetry run dvc pull      # traz o CSV do remote para data/
```

Sem acesso ao remote (ex.: outra máquina), baixe do Kaggle. Se o arquivo for
o mesmo, o hash bate com o `.dvc` e o `dvc status` não acusa diferença:

```bash
poetry run python -m ecommerce.download_data
poetry run dvc status
```

### Comandos do dia a dia

```bash
poetry run dvc status                                  # dados mudaram em relação ao .dvc?
poetry run dvc add data/online_shoppers_intention.csv  # registra uma nova versão do dataset
poetry run dvc push                                    # envia a versão para o remote
git commit -m "data: ..."                              # o .dvc vai para o Git
git checkout <commit> && poetry run dvc checkout       # volta os dados para a versão daquele commit
```

> O `core.autostage` está ligado: o DVC já faz `git add` nos arquivos `.dvc`
> e `.gitignore` que ele altera.

## Pipeline (DVC)

O `dvc.yaml` define o pipeline em três estágios:

```
dataset (.dvc) → preprocess → train → evaluate
```

| Estágio | Módulo | Lê | Gera |
|---|---|---|---|
| `preprocess` | `ecommerce.preprocess` | CSV bruto | `data/processed/train.csv` e `test.csv` (split estratificado) |
| `train` | `ecommerce.train` | treino + `configs/params.yaml` | `models/champion.joblib` (XGBoost + ajuste de limiar por F1) |
| `evaluate` | `ecommerce.evaluate` | teste + modelo | `docs/reports/metrics.json` |

```bash
poetry run dvc repro          # roda só os estágios cujas entradas mudaram
poetry run dvc dag            # mostra o grafo do pipeline
poetry run dvc metrics show   # métricas do último treino
poetry run dvc push           # envia dados processados e modelo ao remote
```

O estado de cada execução (hash de entradas e saídas) fica no `dvc.lock`, que
vai para o Git. Os hiperparâmetros do modelo ficam em `configs/params.yaml`:
alterar um valor ali faz o `dvc repro` treinar de novo. A semente, o tamanho
do teste e os folds vêm do `.env` (`RANDOM_SEED`, `TEST_SIZE`, `CV_FOLDS`).

> Mudanças só no `.env` não são detectadas pelo DVC. Depois de alterá-lo, use
> `poetry run dvc repro --force`.
