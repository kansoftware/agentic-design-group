"""Настройка логирования приложения."""

import logging

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def configure_logging(level: int | str = logging.INFO) -> None:
    """Настраивает корневой логгер (идемпотентно).

    Повторный вызов ничего не меняет, если обработчики уже установлены.
    """
    logging.basicConfig(level=level, format=LOG_FORMAT, force=False)
