# Propensão de compra em e-commerce

Pipeline de Machine Learning que prevê se uma sessão de navegação em um
e-commerce vai terminar em compra. Projeto do **Tech Challenge da Fase 2** da
Pós-Tech FIAP em Machine Learning Engineering (turma 12MLET).

O foco é a **engenharia** em volta do modelo: código limpo e tipado, ambiente
reprodutível com Poetry, dados e pipeline versionados com DVC, execução em
Docker e experimentos no MLflow.

## Sumário

- [Visão geral](#visão-geral)
- [Rodar em 2 comandos (Docker)](#rodar-em-2-comandos-docker)
- [Arquitetura](#arquitetura)
- [Ambiente de desenvolvimento](#ambiente-de-desenvolvimento)
- [Configuração (`.env`)](#configuração-env)
- [Versionamento de dados (DVC)](#versionamento-de-dados-dvc)
- [Pipeline (DVC)](#pipeline-dvc)
- [Experimentos (MLflow)](#experimentos-mlflow)
- [Docker](#docker)
- [Testes e qualidade de código](#testes-e-qualidade-de-código)
- [Onde está cada requisito](#onde-está-cada-requisito)
- [Equipe](#equipe)

## Visão geral

**Problema.** Uma empresa de e-commerce quer identificar, a partir do
comportamento de navegação, quais sessões têm maior propensão de compra.

**Dados.** [Online Shoppers Purchasing Intention](https://www.kaggle.com/datasets/imakash3011/online-shoppers-purchasing-intention-dataset)
(UCI / Kaggle): 12.330 sessões e 18 colunas (páginas visitadas, tempo em cada
tipo de página, taxas de rejeição e saída, mês, tipo de visitante). O alvo é
`Revenue` (houve compra ou não), com **15,5%** de sessões positivas. Por causa
desse desbalanceamento, as métricas principais são o **F1** e o **PR-AUC** da
classe "comprou", e não a acurácia.

**Modelo.** XGBoost com peso para a classe positiva e limiar de decisão
ajustado por F1 em validação cruzada (`TunedThresholdClassifierCV`, do
Scikit-Learn). Ele foi o vencedor da comparação feita no
[notebook](notebooks/notebook.ipynb) entre Regressão Logística, Árvore de
Decisão, Random Forest, XGBoost e LightGBM.

**Resultado no conjunto de teste** (20% dos dados, split estratificado, seed 42):

| Métrica | Valor |
|---|---|
| F1 | 0,687 |
| PR-AUC | 0,754 |
| Recall | 0,754 |
| Precisão | 0,632 |
| Acurácia | 0,893 |
| Limiar de decisão | 0,648 |

Os valores vêm de [`docs/reports/metrics.json`](docs/reports/metrics.json),
gerado pelo estágio `evaluate` do pipeline.

## Rodar em 2 comandos (Docker)

Só precisa do [Docker](https://docs.docker.com/get-docker/). Não é preciso
instalar Python, Poetry nem DVC.

```bash
docker build -t tech-challenge-2 .
docker run --rm tech-challenge-2
```

O container baixa o dataset, roda o pipeline inteiro
(`preprocess → train → evaluate → register`) e mostra as métricas. Detalhes e variações
na seção [Docker](#docker).

## Arquitetura

```mermaid
flowchart LR
    K[(Kaggle)] -->|download_data| RAW[data/online_shoppers_intention.csv]
    RAW -. hash no Git .- DVCF[arquivo .dvc]
    RAW --> P[preprocess]
    P --> TR[data/processed/train.csv]
    P --> TE[data/processed/test.csv]
    TR --> T[train]
    PARAMS[configs/params.yaml] --> T
    T --> M[models/champion.joblib]
    M --> E[evaluate]
    TE --> E
    E --> MET[docs/reports/metrics.json]
    T -. parâmetros, métricas e modelo .-> ML[(MLflow)]
    E -. métricas de teste .-> ML
    MET --> R[register]
    R -. versão + alias champion .-> REG[(Model Registry)]
```

Os quatro estágios (`preprocess`, `train`, `evaluate`, `register`) são
orquestrados pelo `dvc.yaml`. Cada um é um módulo Python pequeno em `src/ecommerce/`, com funções
puras, type hints e docstrings.

### Estrutura do repositório

```
tech-challenge-2/
├── src/ecommerce/          código do pipeline (pacote instalável)
│   ├── config.py           configuração central, lida do .env
│   ├── logger.py           logs estruturados em JSON
│   ├── download_data.py    baixa o dataset do Kaggle
│   ├── schema.py           contratos de dados (Pydantic)
│   ├── transform.py        validação, encoding e criação de features
│   ├── preprocess.py       estágio 1: transforma e separa treino/teste
│   ├── params.py           leitura do configs/params.yaml
│   ├── tracking.py         conexão com o MLflow (experimento e runs)
│   ├── train.py            estágio 2: treina, salva e registra o modelo
│   ├── evaluate.py         estágio 3: mede e grava as métricas
│   └── register.py         estágio 4: registra e promove o modelo (Registry)
├── tests/                  testes automatizados (pytest)
├── notebooks/              exploração e comparação de modelos
├── configs/params.yaml     hiperparâmetros do modelo
├── data/                   dataset (versionado pelo DVC, fora do Git)
├── models/                 modelo treinado (saída do pipeline)
├── docs/                   métricas e quadro de tarefas do grupo
├── dvc.yaml · dvc.lock     pipeline e estado da última execução
├── Dockerfile · .dockerignore
├── pyproject.toml · poetry.lock
└── .env.example            variáveis de ambiente documentadas
```

## Ambiente de desenvolvimento

### Pré-requisitos

- Python **3.13** ou superior
- [Poetry](https://python-poetry.org/) 2.x (ex.: `pipx install poetry`)

### Instalação do zero

```bash
git clone https://github.com/EriickHenriique/tech-challenge-2.git
cd tech-challenge-2
poetry install                                  # cria o .venv, instala o lock e o pacote `ecommerce`
cp .env.example .env                            # opcional: ajuste as variáveis se precisar
poetry run python -m ecommerce.download_data    # baixa o dataset para data/
poetry run dvc repro                            # roda o pipeline
poetry run dvc metrics show                     # mostra as métricas
poetry run pytest                               # confirma que está tudo funcionando
```

O `poetry install` segue as versões exatas do `poetry.lock` e instala o pacote
`ecommerce` (código em `src/`), que pode ser importado sem ajustar o `PYTHONPATH`.

### Comandos do dia a dia

```bash
poetry run python -m ecommerce.download_data   # baixa o dataset para data/
poetry run dvc repro                           # roda o pipeline
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db   # abre os experimentos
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

## Configuração (`.env`)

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

## Versionamento de dados (DVC)

O dataset `data/online_shoppers_intention.csv` é versionado pelo
[DVC](https://dvc.org/), não pelo Git. No Git fica só o arquivo
`data/online_shoppers_intention.csv.dvc`, com o hash (md5) e o tamanho da
versão em uso. O CSV em si fica no cache do DVC (`.dvc/cache`) e no remote.
O DVC já vem instalado pelo `poetry install`.

### Obter os dados depois de clonar

O remote padrão (`local-storage`) é uma pasta **local**, ao lado do
repositório (`../dvc-storage`). Por isso o `dvc pull` só funciona na máquina
que tem essa pasta. Em qualquer outra, baixe do Kaggle: o arquivo é o mesmo,
o hash bate com o `.dvc` e o `dvc status` não acusa diferença.

```bash
poetry run python -m ecommerce.download_data   # baixa o CSV para data/
poetry run dvc status                          # confere o hash com o .dvc
```

Na máquina que tem o remote:

```bash
poetry run dvc pull      # traz o CSV do remote para data/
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

O `dvc.yaml` define o pipeline em quatro estágios:

```
dataset (.dvc) → preprocess → train → evaluate → register
```

| Estágio | Módulo | Lê | Gera |
|---|---|---|---|
| `preprocess` | `ecommerce.preprocess` | CSV bruto | `data/processed/train.csv` e `test.csv` (split estratificado) |
| `train` | `ecommerce.train` | treino + `configs/params.yaml` | `models/champion.joblib` (XGBoost + ajuste de limiar por F1) |
| `evaluate` | `ecommerce.evaluate` | teste + modelo | `docs/reports/metrics.json` |
| `register` | `ecommerce.register` | run do treino no MLflow | nova versão no Model Registry e, se for a melhor, o alias `champion` |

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

## Experimentos (MLflow)

Cada treino vira um **run** no MLflow, sem comando extra: o tracking roda
dentro do próprio pipeline (`dvc repro`).

| Estágio | O que grava no run |
|---|---|
| `train` | Tags (`etapa=campeao`, `modelo=XGBoost`), hiperparâmetros do `params.yaml`, `scale_pos_weight`, semente e folds, limiar escolhido, F1 da validação cruzada no limiar e o modelo treinado (artefato `modelo`, com exemplo de entrada) |
| `evaluate` | Métricas do conjunto de teste no **mesmo run** do treino, com o prefixo `test_` (`test_f1`, `test_pr_auc`, `test_recall`...) |

Para ver os runs na interface web:

```bash
poetry run dvc repro
poetry run mlflow ui --backend-store-uri sqlite:///mlflow.db
# abra http://127.0.0.1:5000 e entre no experimento ecommerce-purchase-intention
```

Os metadados ficam no banco SQLite `mlflow.db` e os artefatos (modelo) na
pasta `mlruns/`, ambos na raiz do projeto e fora do Git. O endereço do
backend e o nome do experimento vêm do `.env` (`MLFLOW_TRACKING_URI`,
`MLFLOW_EXPERIMENT`).

> O DVC só treina de novo quando dados, código ou parâmetros mudam. Se o
> `dvc repro` responder que está tudo em dia e você quiser um run novo, use
> `poetry run dvc repro --force`.

### Model Registry

O estágio `register` (último do pipeline) publica o modelo no **MLflow Model
Registry** com o nome `ecommerce-purchase-intention` e decide se ele vira o
campeão:

1. Registra o modelo do run de treino mais recente como uma **nova versão**
   (v1, v2, ...). Se o run já tiver sido registrado, reaproveita a versão.
2. Compara o desafiante com a versão que tem o alias **`champion`**, pelo
   `test_f1` e, em caso de empate, pelo `test_pr_auc` (o mesmo critério do
   notebook).
3. Se o desafiante for melhor, ou se ainda não houver campeão, **move o alias
   `champion`** para ele. Senão, a versão fica registrada, mas não é promovida.
4. Grava na versão as tags `test_f1`, `test_pr_auc` e `promovido`.

Para usar o campeão, peça o modelo pelo alias, sem saber o número da versão:

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/ecommerce-purchase-intention@champion")
```

Na interface (`mlflow ui`), as versões e o alias ficam na aba **Models**. O
nome do modelo e o alias vêm do `.env` (`REGISTERED_MODEL_NAME`,
`CHAMPION_ALIAS`).

## Docker

O `Dockerfile` empacota o pipeline inteiro: quem tem só o Docker instalado
roda o projeto sem instalar Python, Poetry ou DVC.

```bash
docker build -t tech-challenge-2 .
docker run --rm tech-challenge-2
```

O `docker run` baixa o dataset do Kaggle, executa o `dvc repro`
(`preprocess → train → evaluate → register`) e mostra as métricas (`dvc metrics show`).

Como a imagem é montada (build em dois estágios):

| Estágio | O que faz |
|---|---|
| `builder` | Instala o Poetry e roda `poetry install --only main`, seguindo o `poetry.lock` |
| `runtime` | Leva só o `.venv` pronto e o código; roda com usuário sem privilégios |

O `.dockerignore` deixa de fora o `.git`, o `.venv`, o cache do DVC, o `.env`,
os dados e os modelos. Por isso a imagem não depende do que existe na máquina
de quem faz o build.

### Variações úteis

```bash
# Usar as variáveis do seu .env (têm prioridade sobre os padrões)
docker run --rm --env-file .env tech-challenge-2

# Guardar o modelo e as métricas na máquina (fora do container)
docker run --rm -v "$(pwd)/models:/app/models" -v "$(pwd)/docs/reports:/app/docs/reports" tech-challenge-2

# Usar o dataset local em vez de baixar do Kaggle
docker run --rm -v "$(pwd)/data/online_shoppers_intention.csv:/app/data/online_shoppers_intention.csv:ro" tech-challenge-2

# Rodar outro comando na imagem
docker run --rm tech-challenge-2 dvc dag

# Rodar o pipeline e abrir a interface do MLflow em http://127.0.0.1:5000
docker run --rm -p 5000:5000 tech-challenge-2 sh -c "python -m ecommerce.download_data && dvc repro && mlflow ui --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0"
```

> A imagem não tem a pasta `.git`, então o DVC roda em modo "sem SCM"
> (`core.no_scm`), configurado no próprio `Dockerfile`. O remote local do DVC
> (`../dvc-storage`) não existe no container; por isso o dataset vem do Kaggle
> e o hash confere com o `.dvc` versionado.

> **Métricas no container:** o split é idêntico ao da máquina local (mesmos
> hashes de `train.csv` e `test.csv` do `dvc.lock`), mas o XGBoost treinado no
> Linux do container chega a números ligeiramente diferentes dos do Windows
> (F1 0,694 e PR-AUC 0,752, contra 0,687 e 0,754 do `metrics.json` versionado).
> Dentro do container o resultado é determinístico: toda execução repete os
> mesmos valores.

## Testes e qualidade de código

```bash
poetry run pytest              # 34 testes: instalação, configuração, pipeline, MLflow e Registry
poetry run flake8 src tests    # lint (PEP 8, linhas de até 79 caracteres, complexidade máxima 10)
```

| Arquivo | O que cobre |
|---|---|
| `tests/test_install.py` | O pacote `ecommerce` e as dependências estão instalados |
| `tests/test_config.py` | Leitura das variáveis do `.env` e valores padrão |
| `tests/test_pipeline.py` | Estágios `preprocess`, `train` e `evaluate` |
| `tests/test_tracking.py` | Registro de parâmetros, métricas e modelo no MLflow (em banco temporário) |
| `tests/test_register.py` | Model Registry: primeira versão vira campeã, versão pior não é promovida, melhor toma o alias, sem registro duplicado |

Convenções do código em `src/`: funções curtas e puras (recebem e devolvem
dados, sem estado global), type hints em todas as assinaturas, docstrings em
português e validação dos dados com contratos Pydantic (`schema.py`).

## Onde está cada requisito

| Critério do Tech Challenge | Onde ver |
|---|---|
| Clean Code e Estrutura | `src/ecommerce/`, `.flake8`, [Testes e qualidade de código](#testes-e-qualidade-de-código) |
| Reprodutibilidade | `pyproject.toml`, `poetry.lock`, `.env.example`, seeds em `config.py` |
| Docker | `Dockerfile`, `.dockerignore`, seção [Docker](#docker) |
| DVC + Pipeline | `dvc.yaml`, `dvc.lock`, `data/*.dvc`, seção [Pipeline (DVC)](#pipeline-dvc) |
| Modelagem Clássica | `src/ecommerce/train.py`, `notebooks/notebook.ipynb` |
| MLflow Tracking + Registry | `src/ecommerce/tracking.py`, `train.py`, `evaluate.py`, `register.py`, seções [Experimentos (MLflow)](#experimentos-mlflow) e [Model Registry](#model-registry) |

<!-- TODO (tarefa 4.5): seção "Vídeo (STAR)" com o link do vídeo de 5 minutos. -->

## Equipe

Grupo da turma 12MLET (Pós-Tech FIAP):

- Erick Henrique ([@EriickHenriique](https://github.com/EriickHenriique))
- Julianna Medeiros ([@jumrs](https://github.com/jumrs))
- Julio
- Kaio Henrique ([@Kaaaioh](https://github.com/Kaaaioh))
