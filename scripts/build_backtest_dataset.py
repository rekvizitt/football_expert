"""Собирает датасет бэктеста: вероятности моделей + коэффициенты рынка.

    .venv/bin/python scripts/build_backtest_dataset.py --season 2526

Считает один раз (~7 минут на сезон), результат — data/backtest/predictions_2526.csv.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest.dataset import (  # noqa: E402
    build_dataset,
    dataset_path,
    save_dataset,
)
from src.config import ConfigManager  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Собрать датасет бэктеста")
    parser.add_argument(
        "--season",
        action="append",
        help="сезон в формате 2526; можно указать несколько раз",
    )
    parser.add_argument("--limit", type=int, default=0, help="только N матчей")
    args = parser.parse_args()

    seasons = args.season or [
        "2425",
        ConfigManager().train_seasons[-1],
    ]

    for season in seasons:
        frame = build_dataset(season, limit=args.limit)
        if frame.empty:
            print(f"Сезон {season}: не удалось собрать датасет")
            continue
        path = save_dataset(frame, season)
        print(f"Сезон {season}: {len(frame)} матчей → {path}")

    # Подсказываем, что делать дальше.
    print("\nГотово. Проверить рынок: scripts/market_benchmark.py")
    for season in seasons:
        print(f"  датасет: {dataset_path(season)}")


if __name__ == "__main__":
    main()
