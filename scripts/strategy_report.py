"""Сводный отчёт по стратегиям: JSON для сайта + таблицы в консоль.

    .venv/bin/python scripts/strategy_report.py --season 2526

Читает data/backtest/predictions_<season>.csv и пишет
data/backtest/report_<season>.json (его показывает страница /strategy).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest.analysis import (  # noqa: E402
    best_ev_by_threshold,
    compare_with_market,
    curve_points,
    ev_buckets,
    league_table,
)
from src.backtest.dataset import load_dataset  # noqa: E402
from src.backtest.strategy import (  # noqa: E402
    build_bets,
    simulate_flat,
    simulate_kelly,
    summarize,
)
from src.config import ConfigManager  # noqa: E402

STRATEGIES = (
    {
        "name": "Фаворит каждого матча",
        "pick": "prob",
        "min_ev": -1.0,
        "max_odds": 100.0,
        "mode": "flat",
        "note": "baseline: ставим на самый вероятный исход",
    },
    {
        "name": "Value ≥ 0%",
        "pick": "best",
        "min_ev": 0.0,
        "max_odds": 10.0,
        "mode": "flat",
        "note": "только ставки, где модель не ниже рынка",
    },
    {
        "name": "Value ≥ 2%",
        "pick": "best",
        "min_ev": 0.02,
        "max_odds": 10.0,
        "mode": "flat",
        "note": "запас на маржу букмекера",
    },
    {
        "name": "Value ≥ 5%",
        "pick": "best",
        "min_ev": 0.05,
        "max_odds": 10.0,
        "mode": "flat",
        "note": "консервативный фильтр",
    },
    {
        "name": "Value ≥ 10%",
        "pick": "best",
        "min_ev": 0.10,
        "max_odds": 10.0,
        "mode": "flat",
        "note": "только сильные расхождения с рынком",
    },
    {
        "name": "Value ≥ 5%, Келли 0.25",
        "pick": "best",
        "min_ev": 0.05,
        "max_odds": 10.0,
        "mode": "kelly",
        "note": "дробный Келли, потолок 5% банкролла",
    },
    {
        "name": "Только ничьи, EV ≥ 5%",
        "pick": "all",
        "outcomes": ("draw",),
        "min_ev": 0.05,
        "max_odds": 10.0,
        "mode": "flat",
        "note": "ничьи часто оценивают хуже всего",
    },
    {
        "name": "Коэффициент ≤ 2.5, EV ≥ 2%",
        "pick": "best",
        "min_ev": 0.02,
        "max_odds": 2.5,
        "mode": "flat",
        "note": "только фавориты, где модель увереннее",
    },
)


def evaluate(frame, strategy, bankroll):
    outcomes = strategy.get("outcomes", ("home", "draw", "away"))
    bets = build_bets(
        frame,
        min_ev=strategy["min_ev"],
        max_odds=strategy["max_odds"],
        outcomes=outcomes,
        pick=strategy["pick"],
    )
    if bets.empty:
        return None

    if strategy["mode"] == "kelly":
        result = simulate_kelly(bets, fraction=0.25, bankroll=bankroll)
    else:
        result = simulate_flat(bets, stake=1.0, bankroll=bankroll)

    placed = result.get("placed")
    if placed is not None:
        bets = bets.iloc[:placed]
    summary = summarize(bets, result)
    return {
        "name": strategy["name"],
        "note": strategy["note"],
        "mode": strategy["mode"],
        "min_ev": strategy["min_ev"],
        "max_odds": strategy["max_odds"],
        "bets": summary["bets"],
        "roi": summary["roi"],
        "roi_ci": [
            None if math.isnan(summary["roi_ci_low"]) else summary["roi_ci_low"],
            None if math.isnan(summary["roi_ci_high"]) else summary["roi_ci_high"],
        ],
        "hit_rate": summary["hit_rate"],
        "avg_odd": summary["avg_odd"],
        "avg_ev": summary["avg_ev"],
        "clv": None if np.isnan(summary["avg_clv"]) else summary["avg_clv"],
        "final": summary["final"],
        "profit": summary["profit"],
        "ruined": bool(result.get("ruined", False)),
        "max_drawdown": summary["max_drawdown"],
        "losing_streak": summary["losing_streak"],
        "curve": curve_points(result["curve"]),
    }


def verdict(report):
    """Честный вердикт: есть ли edge по заранее заданному критерию."""
    market_gap = report["benchmark"]["log_loss_gap"]
    candidates = [
        item
        for item in report["strategies"]
        if item["bets"] >= 150
        and item["roi_ci"][0] is not None
        and item["roi_ci"][0] > 0
    ]
    if market_gap > 0:
        return {
            "edge": False,
            "text": (
                "Модель хуже рынка по log-loss: у неё нет информации сверх "
                "линии. Ставки с положительным value отбирают её же ошибки, "
                "поэтому устойчивого плюса ждать не стоит."
            ),
        }
    if candidates:
        best = max(candidates, key=lambda item: item["roi"])
        return {
            "edge": True,
            "text": (
                f"Модель не хуже рынка, и стратегия «{best['name']}» дала "
                f"положительный ROI на {best['bets']} ставках "
                "(нижняя граница интервала выше нуля)."
            ),
        }
    return {
        "edge": False,
        "text": (
            "Модель сопоставима с рынком, но ни одна стратегия не дала "
            "положительного ROI с надёжным интервалом. Edge не обнаружен."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Отчёт по стратегиям")
    parser.add_argument("--season", default="2526")
    parser.add_argument("--bankroll", type=float, default=100.0)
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
            "Результаты завышены (утечка), для выводов нужен тестовый сезон."
        )

    benchmark = compare_with_market(frame)
    strategies = []
    for strategy in STRATEGIES:
        item = evaluate(frame, strategy, args.bankroll)
        if item is not None:
            strategies.append(item)

    report = {
        "season": args.season,
        "bankroll": args.bankroll,
        "benchmark": benchmark,
        "ev_buckets": ev_buckets(frame),
        "best_ev": best_ev_by_threshold(frame),
        "leagues": league_table(frame),
        "strategies": strategies,
    }
    report["verdict"] = verdict(report)

    out_dir = Path(ConfigManager().data_dir) / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"report_{args.season}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(
        f"Сезон {args.season} | матчей {benchmark['matches']} | "
        f"маржа {benchmark['overround']:.2%}"
    )
    print(
        f"log-loss: модель {benchmark['model']['log_loss']:.3f} | "
        f"рынок {benchmark['market']['log_loss']:.3f} "
        f"({benchmark['log_loss_gap']:+.3f})"
    )
    print(
        f"\n{'стратегия':26s} {'ставок':>7s} {'ROI':>8s} "
        f"{'95% CI':>16s} {'CLV':>7s} {'финиш':>8s}"
    )
    for item in strategies:
        clv = "—" if item["clv"] is None else f"{item['clv']:+.1%}"
        low, high = item["roi_ci"]
        interval = (
            "—"
            if low is None or high is None
            else f"{low:+7.1%}…{high:+6.1%}"
        )
        print(
            f"{item['name']:26s} {item['bets']:7d} {item['roi']:+8.1%} "
            f"{interval:>16s} {clv:>7s} {item['final']:8.2f}"
        )
    print(f"\nВердикт: {report['verdict']['text']}")
    print(f"Отчёт сохранён: {path}")


if __name__ == "__main__":
    main()
