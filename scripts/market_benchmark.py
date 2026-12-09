"""Сравнение модели с рынком на завершённом сезоне.

    .venv/bin/python scripts/market_benchmark.py --season 2526

Отвечает на главный вопрос: есть ли у модели информация сверх линии.
Нужен датасет из scripts/build_backtest_dataset.py.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest.analysis import (  # noqa: E402
    best_ev_by_threshold,
    compare_with_market,
    ev_buckets,
    league_table,
)
from src.backtest.dataset import load_dataset  # noqa: E402
from src.config import ConfigManager  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Модель против рынка")
    parser.add_argument("--season", default="2526")
    args = parser.parse_args()

    frame = load_dataset(args.season)
    if frame.empty:
        print(
            f"Нет датасета для {args.season}. Сначала: "
            f"scripts/build_backtest_dataset.py --season {args.season}"
        )
        raise SystemExit(1)

    # Последний сезон списка уходит в тест (см. DataPrepare.time_based_split),
    # поэтому в обучении реально участвуют все, кроме него.
    trained = ConfigManager().train_seasons[:-1]
    if args.season in trained:
        print(
            f"ВНИМАНИЕ: сезон {args.season} входит в обучающую выборку. "
            "Метрики завышены: модель видела эти матчи.\n"
        )

    report = compare_with_market(frame)

    print(
        f"Сезон {args.season} | матчей: {report['matches']} | "
        f"средняя маржа букмекера: {report['overround']:.2%}"
    )
    print("\nКачество вероятностей")
    for name in ("model", "market"):
        data = report[name]
        label = "Модель" if name == "model" else "Рынок"
        print(
            f"  {label:6s} accuracy {data['accuracy']:.3f}  "
            f"log-loss {data['log_loss']:.3f}  "
            f"Brier {data['brier']:.3f}  ECE {data['ece']:.3f}"
        )
    print(
        f"  разница log-loss: {report['log_loss_gap']:+.3f} "
        "(плюс — модель хуже рынка)"
    )

    print("\nИсходы с EV модели (ставка $1, без фильтров)")
    print(f"  {'бакет':8s} {'ставок':>7s} {'ROI':>8s} {'p рынок':>8s}")
    for bucket in ev_buckets(frame):
        print(
            f"  {bucket['label']:8s} {bucket['bets']:7d} "
            f"{bucket['roi']:+7.1%} {bucket['market_prob']:8.3f}"
        )

    print("\nЛучший по EV исход каждого матча")
    print(f"  {'порог':>6s} {'ставок':>7s} {'ROI':>8s} {'попаданий':>10s}")
    for row in best_ev_by_threshold(frame):
        print(
            f"  {row['threshold']:6.0%} {row['bets']:7d} "
            f"{row['roi']:+7.1%} {row['hit_rate']:10.1%}"
        )

    print("\nПо лигам (log-loss: модель / рынок)")
    for row in league_table(frame):
        gap = row["model_log_loss"] - row["market_log_loss"]
        print(
            f"  {row['league']:24s} {row['matches']:6d} "
            f"{row['model_log_loss']:7.3f} {row['market_log_loss']:7.3f} "
            f"{gap:+8.3f}"
        )


if __name__ == "__main__":
    main()
