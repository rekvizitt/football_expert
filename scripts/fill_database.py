"""Заполнение SQLite реальными данными проекта.

    .venv/bin/python scripts/fill_database.py [--stats N]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.database.db_manager import DataBaseManager  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Заполнить базу данными проекта")
    parser.add_argument(
        "--stats",
        type=int,
        default=500,
        help="для скольких последних матчей посчитать статистику (по умолчанию 500)",
    )
    args = parser.parse_args()

    database = DataBaseManager()
    result = database.fill_from_project_data(max_stat_matches=args.stats)
    if not result.get("success"):
        print("Ошибка:", result.get("error"))
        raise SystemExit(1)

    print("Готово:")
    for key in ("leagues", "teams", "matches", "upcoming", "stats"):
        print(f"  {key}: {result[key]}")


if __name__ == "__main__":
    main()
