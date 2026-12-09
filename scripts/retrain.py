"""Пересобрать признаки и переобучить модели.

    .venv/bin/python scripts/retrain.py

Нужен после изменения данных или признаков. Занимает около минуты.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api import FootballExpertApi  # noqa: E402


def main() -> None:
    api = FootballExpertApi()
    print("1/2 Подготовка признаков...")
    api.prepare_train_data()
    print("2/2 Обучение и калибровка моделей...")
    api.train_models()
    print("Готово: модели и метрики обновлены.")


if __name__ == "__main__":
    main()
