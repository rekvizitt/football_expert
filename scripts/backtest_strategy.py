"""Value-бэктест: фильтры, ставки, банкролл.

    .venv/bin/python scripts/backtest_strategy.py --season 2526 --min-ev 0.05

Датасет должен быть собран заранее:
    scripts/build_backtest_dataset.py --season 2526
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.backtest.dataset import load_dataset  # noqa: E402
from src.backtest.strategy import (  # noqa: E402
    build_bets,
    print_summary,
    simulate_flat,
    simulate_kelly,
    summarize,
)
from src.config import ConfigManager  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Value-бэктест ставок")
    parser.add_argument("--season", default="2526")
    parser.add_argument("--min-ev", type=float, default=0.0)
    parser.add_argument("--max-odds", type=float, default=10.0)
    parser.add_argument(
        "--outcome",
        choices=["best", "home", "draw", "away", "all"],
        default="best",
    )
    parser.add_argument(
        "--only", choices=["home", "draw", "away"], help="только этот исход"
    )
    parser.add_argument("--league", help="фильтр по лиге (точное название)")
    parser.add_argument("--stake", type=float, default=1.0)
    parser.add_argument(
        "--mode", choices=["flat", "kelly"], default="flat"
    )
    parser.add_argument("--kelly-fraction", type=float, default=0.25)
    parser.add_argument("--bankroll", type=float, default=100.0)
    parser.add_argument("--max-bets-per-day", type=int, default=0)
    parser.add_argument("--save", action="store_true", help="сохранить ставки")
    args = parser.parse_args()

    frame = load_dataset(args.season)
    if frame.empty:
        print(
            f"Нет датасета для {args.season}. "
            f"Сначала: scripts/build_backtest_dataset.py --season {args.season}"
        )
        raise SystemExit(1)

    if args.league:
        frame = frame[frame["league"] == args.league]
    if args.only:
        outcomes = (args.only,)
        pick = "all"
    else:
        outcomes = ("home", "draw", "away")
        pick = "best" if args.outcome in ("best", "all") else args.outcome
        if args.outcome == "all":
            pick = "all"
        elif args.outcome in ("home", "draw", "away"):
            outcomes = (args.outcome,)
            pick = "all"

    bets = build_bets(
        frame,
        min_ev=args.min_ev,
        max_odds=args.max_odds,
        outcomes=outcomes,
        pick=pick,
        max_bets_per_day=args.max_bets_per_day,
    )
    if bets.empty:
        print("Ставок по таким фильтрам нет.")
        return

    if args.mode == "kelly":
        result = simulate_kelly(
            bets, fraction=args.kelly_fraction, bankroll=args.bankroll
        )
    else:
        result = simulate_flat(
            bets, stake=args.stake, bankroll=args.bankroll
        )

    summary = summarize(bets, result)
    print(f"Сезон {args.season} | матчей в датасете: {len(frame)}")
    print(
        f"Фильтры: EV ≥ {args.min_ev:.1%}, коэффициент ≤ {args.max_odds}, "
        f"исходы: {', '.join(outcomes)}"
    )
    print_summary(summary, args.bankroll)

    print("\nПо лигам")
    for league, part in bets.groupby("league"):
        profits = part["profit"].to_numpy()
        print(
            f"  {league:24s} ставок {len(part):4d} "
            f"ROI {profits.sum() / len(part):+7.1%}"
        )

    if args.save:
        out_dir = Path(ConfigManager().data_dir) / "backtest"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"bets_{args.season}_ev{args.min_ev:.2f}.csv"
        bets.to_csv(path, index=False)
        print(f"\nСтавки сохранены: {path}")

    curve = pd.Series(result["curve"])
    print(
        f"\nКривая банкролла: старт ${curve.iloc[0]:.2f}, "
        f"минимум ${curve.min():.2f}, финиш ${curve.iloc[-1]:.2f}"
    )


if __name__ == "__main__":
    main()
