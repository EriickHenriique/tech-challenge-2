# Tech Challenge — Fase 2 · Quadro de tarefas

> **Tema:** propensão de compra em e-commerce a partir do comportamento de navegação.
> **Foco da avaliação:** Engenharia de ML (Clean Code, Poetry, Docker, DVC, MLflow), não a complexidade do modelo.
> **Repositório:** https://github.com/EriickHenriique/tech-challenge-2
> **Grupo:** Kaio · Julio · Julianna · Erick
> **Entrega obrigatória:** repositório GitHub + vídeo STAR de 5 min · **Opcional:** deploy em nuvem
> **Cronograma interno do grupo:** Etapa 1 — 02/12 (qua) · Etapa 2 — 08/12 (ter) · Etapa 3 — 14/12 (seg) · Etapa 4 — 18/12 (sex)
> **Prazo final da FIAP:** _a confirmar_ (o enunciado não traz a data)
> **Última atualização:** 20/12/2026

**Legenda de status:** ✅ Pronto · 🟡 Em andamento · ⬜ A fazer

---

## Visão geral por etapa

| Etapa | Responsável pela entrega | Data-alvo | Status | Peso na nota |
|---|---|---|---|---|
| 1 — Clean Code e Estrutura | Erick | 02/12 (qua) | ✅ Pronto | 20% Clean Code e Estrutura |
| 2 — Ambiente e Dependências | Kaio | 08/12 (ter) | ✅ Pronto | 20% Reprodutibilidade |
| 3 — Containerização e Versionamento | Julianna | 14/12 (seg) | ✅ Pronto | 15% Docker + 15% DVC |
| 4 — Modelagem, Registry e Entrega | Julio | 18/12 (sex) | 🟡 Em andamento | 10% Modelagem + 20% MLflow |

---

## Etapa 1 — Clean Code e Estrutura (Disciplina 01)

**Entregável:** repositório base com estrutura limpa e código legível — **Erick · 02/12 (qua) · ✅ Pronto**

| # | Tarefa | Responsável | Status |
|---|---|---|---|
| 1.1 | Definir estrutura de pastas (`src/`, `tests/`, `data/`, `models/`, `configs/`) | Erick | ✅ Pronto |
| 1.2 | Aplicar naming conventions e princípios de Clean Code | Julianna | ✅ Pronto |
| 1.3 | Type hints nas funções principais + docstrings | Erick | ✅ Pronto |
| 1.4 | (Opcional recomendado) Configurar linting (feito com Flake8 em `.flake8`; o enunciado aceita Ruff ou Flake8) | Erick | ✅ Pronto |

**Entregas fora da divisão original** (já no `master`):

| # | Entrega | Responsável | Status |
|---|---|---|---|
| 1.5 | Notebook com EDA, feature engineering e modelagem (`notebooks/notebook.ipynb`) | Erick | ✅ Pronto |
| 1.6 | Módulo de logging em JSON com Loguru (`src/ecommerce/logger.py`) | Erick | ✅ Pronto |
| 1.7 | Download do dataset do Kaggle (`src/ecommerce/download_data.py`) | Erick | ✅ Pronto |
| 1.8 | Contratos de dados com Pydantic: entrada e pós-feature engineering (`src/ecommerce/schema.py`) | Erick | ✅ Pronto |
| 1.9 | Carga, validação e transformações do notebook em pandas (`load_data` em `src/ecommerce/transform.py`) | Erick | ✅ Pronto |
| 1.10 | Configurações centralizadas do projeto (`src/ecommerce/config.py`) | Erick | ✅ Pronto |

## Etapa 2 — Ambiente e Dependências (Disciplina 02)

**Entregável:** projeto instalável do zero com `poetry install` — **Kaio · 08/12 (ter) · ✅ Pronto**

| # | Tarefa | Responsável | Status |
|---|---|---|---|
| 2.1 | `pyproject.toml` com Poetry, dependências de produção e de dev separadas (migração do uv para o Poetry, `requirements*.txt` gerados a partir do lock) | Erick | ✅ Pronto |
| 2.2 | Gerar e commitar o `poetry.lock` | Erick | ✅ Pronto |
| 2.3 | Externalizar configurações em `.env` (commitar só o `.env.example`; `config.py` lê com `python-dotenv`) | Kaio | ✅ Pronto |
| 2.4 | `poetry install` instala também o pacote `ecommerce` (sai o `package-mode = false`; importa sem `PYTHONPATH`) | Kaio | ✅ Pronto |
| 2.5 | Testes de instalação e configuração (`tests/test_install.py`, `tests/test_config.py`) + validação do `poetry install` do zero em Python 3.13 | Kaio | ✅ Pronto |
| 2.6 | `download_data` salva no caminho que o `config.py` espera (`data/online_shoppers_intention.csv`) | Kaio | ✅ Pronto |

## Etapa 3 — Containerização e Versionamento (Disciplinas 03 e 04)

**Entregável:** pipeline de dados versionado pelo DVC e aplicação rodando via Docker — **Julianna · 14/12 (seg) · ✅ Pronto**

| # | Tarefa | Responsável | Status |
|---|---|---|---|
| 3.1 | Inicializar o DVC e versionar o dataset (`dvc add` do CSV, remote local `../dvc-storage`, DVC como dependência no Poetry) | Julianna | ✅ Pronto |
| 3.2 | Pipeline no `dvc.yaml` com estágios claros: `preprocess` → `train` → `evaluate` (módulos em `src/ecommerce/`, hiperparâmetros em `configs/params.yaml`, métricas em `docs/reports/metrics.json`) | Julianna | ✅ Pronto |
| 3.3 | `Dockerfile` (multi-stage) que instala dependências via Poetry e executa o pipeline (`dvc repro`) + `.dockerignore`. Validado em 14/12 com `docker build` e `docker run` (Docker 29.10): pipeline completo em ~50 s, F1 0,694 e PR-AUC 0,752 no container | Kaio | ✅ Pronto |

## Etapa 4 — Modelagem, Registry e Entrega (Disciplina 04 + Consolidação)

**Entregável:** repositório final validado, experimentos rastreados no MLflow e link do vídeo — **Julio · 18/12 (sex) · 🟡 Em andamento**

| # | Tarefa | Responsável | Status |
|---|---|---|---|
| 4.1 | Treinar modelo de classificação com Scikit-Learn | Julio | ✅ Pronto |
| 4.2 | MLflow Tracking: logar parâmetros, métricas e modelo de cada run. Feito em 16/12 dentro do pipeline (`tracking.py`, `train.py`, `evaluate.py`), seguindo o padrão do repositório da Fase 1 do grupo; validado com `dvc repro`, `mlflow ui`, testes e no container Docker | Julio (implementado pelo Kaio) | ✅ Pronto |
| 4.3 | Registrar o melhor modelo no MLflow Model Registry e promovê-lo (alias `champion`). Feito em 20/12 no 4º estágio do pipeline, `register` (`src/ecommerce/register.py`): registra o modelo do run como nova versão de `REGISTERED_MODEL_NAME` e move o alias `champion` só se ela superar o campeão atual (`test_f1`, desempate `test_pr_auc`); validado com `dvc repro`, `mlflow ui` e testes (`tests/test_register.py`) | Julianna | ✅ Pronto |
| 4.4 | Finalizar o `README.md` (como rodar o projeto e o DVC). Estrutura final pronta em 14/12: visão geral, início rápido com Docker, arquitetura, instalação, DVC, pipeline, testes e mapa dos requisitos. Seção de MLflow Tracking escrita em 16/12. Seção de Model Registry escrita em 20/12 (4.3). **Falta:** link do vídeo (4.5) | Kaio | 🟡 Em andamento |
| 4.5 | Gravar o vídeo STAR de 5 min com o pipeline rodando (+ edição) | Kaio e Julianna | ⬜ A fazer |

---

## Tarefas por pessoa

| Pessoa | Tarefas | Entregas de etapa | Pendentes |
|---|---|---|---|
| **Kaio** | 2.3 `.env` · 2.4–2.6 Instalação, testes e caminho do dataset · 3.3 Dockerfile · 4.4 README · 4.5 Vídeo | Etapa 2 (08/12) ✅ | 2 tarefas (4.4 e 4.5) |
| **Julio** | 4.1 Modelo · 4.2 MLflow Tracking | Etapa 4 (18/12) | Entrega da Etapa 4 |
| **Julianna** | 1.2 Clean Code · 3.1 DVC init · 3.2 `dvc.yaml` · 4.3 Model Registry · 4.5 Vídeo | Etapa 3 (14/12) ✅ | 4.5 Vídeo |
| **Erick** | 1.1 Estrutura · 1.3 Type hints · 1.4 Flake8 · 1.5–1.10 Notebook, logger, download, schema, transform e config · 2.1 Poetry · 2.2 Lock file | Etapa 1 (02/12) | Nenhuma |

---

## Pontos de atenção (itens do enunciado sem dono)

O enunciado exige estes itens, mas nenhum está na divisão acima:

- [x] **`.dockerignore`** configurado (requisito obrigatório de configuração). Feito junto com o Dockerfile (Kaio, 14/12).
- [ ] **Seeds fixadas** em split, modelo e CV (`random_state=42`). Conferir no código do Julio.
- [ ] **Funções curtas (≤ 20 linhas) e POO/Funcional** no pipeline. **Atualização 10/12:** versão mínima do treino (só o XGBoost vencedor, com os hiperparâmetros do notebook) em `src/ecommerce/train.py`, chamada pelo `dvc.yaml`. O treino com MLflow do Julio pode substituir ou estender esse módulo. A parte de dados já está em `src/` (`download_data.py` e `load_data` em `transform.py`); falta o treino sair do `notebook.ipynb` para módulos em `src/` chamados pelo `dvc.yaml`. O treino deve usar `load_data()` como entrada.
- [x] **Modelo "promovido" no Registry** (alias/stage, ex.: `champion`), não apenas registrado. Feito na 4.3: alias `champion` aplicado pelo estágio `register`.
- [ ] **Histórico de commits do grupo:** cada pessoa commita a própria parte com o próprio usuário do GitHub.
- [ ] **Link do vídeo** no README e no envio do portal.
- [ ] **Prazo final da FIAP:** confirmar no portal.
- [x] **Poetry ou uv:** decidido pelo **Poetry** (o `uv.lock` foi removido). O README, o Dockerfile e o vídeo devem usar Poetry.
- [ ] **Conferir o que já está no GitHub:** em 30/11 o `master` já tem `src/`, `tests/`, `configs/`, `models/` e `poetry.lock`. Falta subir as partes prontas que estão só na máquina de cada um (treino, MLflow e Registry).

## Critérios de avaliação (referência)

| Critério | Peso | O que avaliam |
|---|---|---|
| Clean Code e Estrutura | 20% | Naming, type hints, legibilidade, POO/Funcional |
| Reprodutibilidade | 20% | Poetry, lock file, variáveis no `.env`, instalação limpa |
| Docker | 15% | Dockerfile correto para o projeto |
| DVC + Pipeline | 15% | Dataset versionado e `dvc.yaml` operante |
| Modelagem Clássica | 10% | Modelo Scikit-Learn funcional resolvendo o problema |
| MLflow + Registry | 20% | Runs rastreados, métricas logadas, modelo promovido no Registry |
