# tech challenge 2 - fiap

## Ambiente de desenvolvimento

O projeto usa [Poetry](https://python-poetry.org/) para gerenciar dependências.

```bash
poetry install          # instala dependências (inclui o grupo dev)
poetry run pytest       # roda os testes
poetry run flake8       # roda o linter
poetry add <pacote>     # adiciona dependência
poetry add --group dev <pacote>  # adiciona dependência de desenvolvimento
```
