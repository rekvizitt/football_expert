"""Один прогон: скачать данные → подготовить → обучить модели.

Запуск из корня проекта:

    python scripts/bootstrap.py

Первый запуск открывает окно Chrome для SoFIFA (Cloudflare) и может занять
несколько минут. Повторные запуски используют кэш.
"""

import sys
from pathlib import Path

# Позволяем запускать как `python scripts/bootstrap.py` из корня проекта.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api import FootballExpertApi  # noqa: E402
from src.logger import logger  # noqa: E402


def main():
    api = FootballExpertApi()

    logger.info("Step 1/4: fetching raw data")
    api.fetch_data()

    logger.info("Step 2/4: preprocessing data")
    api.preprocess_data()

    logger.info("Step 3/4: preparing train data")
    api.prepare_train_data()

    logger.info("Step 4/4: training models")
    api.train_models()

    logger.info("Bootstrap finished")


if __name__ == "__main__":
    main()
