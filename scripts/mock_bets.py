"""Ретро-прогон mock-ставок по реальным коэффициентам Football-Data.co.uk.

Пример:
    python scripts/mock_bets.py --season 2526 --stake 1 --bankroll 100

Скрипт ставит виртуальные $1 на самый вероятный исход каждого матча
(по средней вероятности четырёх моделей) и считает банкролл, ROI и CLV.
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api import FootballExpertApi  # noqa: E402
from src.config import ConfigManager  # noqa: E402
from src.data.preprocess import DataPreprocess  # noqa: E402
from src.data.utils import load_data  # noqa: E402

DIVISIONS = {
    "E0": "ENG-Premier League",
    "SP1": "ESP-La Liga",
    "I1": "ITA-Serie A",
    "D1": "GER-Bundesliga",
    "F1": "FRA-Ligue 1",
}
FOOTBALL_DATA_URL = "https://www.football-data.co.uk/mmz4281/{season}/{div}.csv"


def fetch_odds(season: str) -> pd.DataFrame:
    frames = []
    for div, league in DIVISIONS.items():
        url = FOOTBALL_DATA_URL.format(season=season, div=div)
        try:
            response = requests.get(
                url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}
            )
            response.raise_for_status()
            frame = pd.read_csv(io.StringIO(response.text))
            frame.columns = frame.columns.str.replace("\ufeff", "", regex=False)
            frame = frame.assign(league=league)
            frames.append(frame)
        except Exception as e:
            print(f"skip {div}: {e}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_name_mapper():
    config = ConfigManager()
    ratings = load_data(Path(config.raw_data_dir) / "team_ratings.json")
    preprocess = DataPreprocess()
    preprocess.team_names_list = sorted(
        ratings.get("team", pd.Series(dtype=str)).dropna().astype(str).unique()
    )
    return preprocess._map_name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", default="2526")
    parser.add_argument("--stake", type=float, default=1.0)
    parser.add_argument("--bankroll", type=float, default=100.0)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    odds = fetch_odds(args.season)
    if odds.empty:
        print("Не удалось получить коэффициенты")
        return

    mapper = build_name_mapper()
    api = FootballExpertApi(validation_models=True)

    bankroll = args.bankroll
    rows = []

    for _, match in odds.iterrows():
        if pd.isna(match.get("FTR")):
            continue

        try:
            date = pd.to_datetime(match["Date"], dayfirst=True)
        except Exception:
            continue

        home = mapper(str(match["HomeTeam"]))
        away = mapper(str(match["AwayTeam"]))
        if not home or not away:
            continue

        try:
            match_data, encoded = api.get_match_data(
                home, away, date, season=args.season
            )
        except Exception:
            continue
        if match_data is None:
            continue

        results = api.predictor.predict_and_determine_winner(encoded)
        probabilities = results["combined_probabilities"]
        probs = np.array(
            [
                probabilities["home_win"],
                probabilities["draw"],
                probabilities["away_win"],
            ]
        )
        bet_outcome = int(np.argmax(probs))

        odds_by_outcome = {
            0: (match.get("B365H"), match.get("B365CH")),
            1: (match.get("B365D"), match.get("B365CD")),
            2: (match.get("B365A"), match.get("B365CA")),
        }
        bet_odds, closing_odds = odds_by_outcome[bet_outcome]
        if pd.isna(bet_odds):
            continue

        actual = {"H": 0, "D": 1, "A": 2}.get(str(match["FTR"]).strip())
        if actual is None:
            continue

        profit = (
            args.stake * (float(bet_odds) - 1)
            if bet_outcome == actual
            else -args.stake
        )
        bankroll += profit

        clv = None
        if not pd.isna(closing_odds) and float(closing_odds) > 0:
            clv = float(bet_odds) / float(closing_odds) - 1

        rows.append(
            {
                "date": date.date(),
                "league": match["league"],
                "home": home,
                "away": away,
                "p_home": probs[0],
                "p_draw": probs[1],
                "p_away": probs[2],
                "bet_outcome": ["home", "draw", "away"][bet_outcome],
                "odds": float(bet_odds),
                "closing_odds": (
                    None if pd.isna(closing_odds) else float(closing_odds)
                ),
                "actual": ["home", "draw", "away"][actual],
                "profit": profit,
                "bankroll": bankroll,
                "clv": clv,
            }
        )

        if args.limit and len(rows) >= args.limit:
            break

    if not rows:
        print("Не удалось поставить ни одной ставки")
        return

    result = pd.DataFrame(rows)
    out_dir = Path(ConfigManager().data_dir) / "mock_bets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"backtest_{args.season}.csv"
    result.to_csv(out_path, index=False)

    total_profit = float(result["profit"].sum())
    roi = total_profit / (len(result) * args.stake)
    accuracy = float((result["bet_outcome"] == result["actual"]).mean())
    clv = result["clv"].dropna().mean()

    print(f"\nСезон: {args.season}")
    print(f"Ставок: {len(result)}")
    print(
        f"Банкролл: ${args.bankroll + total_profit:.2f} "
        f"(старт ${args.bankroll:.2f})"
    )
    print(f"Прибыль: ${total_profit:.2f}, ROI: {roi:.2%}")
    print(f"Точность выбора исхода: {accuracy:.2%}")
    if not pd.isna(clv):
        print(f"Средний CLV: {clv:.2%}")
    else:
        print("Средний CLV: n/a")
    print(f"Сохранено: {out_path}")


if __name__ == "__main__":
    main()
