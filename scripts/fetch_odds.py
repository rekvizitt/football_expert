"""Скачивает коэффициенты букмекеров и кладёт их в кэш.

    .venv/bin/python scripts/fetch_odds.py --season 2627
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ConfigManager  # noqa: E402
from src.data.odds import build_odds_cache  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать коэффициенты")
    parser.add_argument(
        "--season",
        default=ConfigManager().predict_season,
        help="сезон в формате 2627",
    )
    parser.add_argument("--force", action="store_true", help="перекачать кэш")
    args = parser.parse_args()

    frame = build_odds_cache(args.season, force=args.force)
    if frame.empty:
        print("Коэффициенты не найдены.")
        raise SystemExit(1)

    print(f"Сезон {args.season}: {len(frame)} матчей с коэффициентами")
    print(frame.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
