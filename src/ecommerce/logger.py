import json
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from loguru import logger

from ecommerce.config import LOG_LEVEL

# Tipos do Loguru existem só para checagem estática (não em runtime)
if TYPE_CHECKING:
    from loguru import Logger, Message

# Remove a configuração de log padrão do Loguru
logger.remove()


# Configura o logger para enviar logs para stdout em formato JSON
def configure_logger(message: "Message") -> None:
    """Configuração do logger para enviar logs em formato JSON."""
    record = message.record
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "level": record["level"].name.lower(),
        "logger": record["extra"].get("logger_name", record["name"]),
        "event": record["message"],
    }
    print(json.dumps(payload, ensure_ascii=False), file=sys.stdout)


# Adiciona a configuração personalizada do logger
logger.add(configure_logger, level=LOG_LEVEL)


# Função para obter um logger com o nome especificado
def get_logger(name: str) -> "Logger":
    """Retorna um logger configurado com o nome especificado."""
    return logger.bind(logger_name=name)
