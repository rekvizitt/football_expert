"""Прогноз ближайших матчей текущего сезона.

Запуск из корня проекта:

    python scripts/predict_upcoming.py

Требует, чтобы `scripts/bootstrap.py` уже отработал.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api import FootballExpertApi  # noqa: E402


def main(limit: int = 20):
    api = FootballExpertApi()
    upcoming = api.reload_upcoming_matches()

    if upcoming.empty:
        print(
            "Нет предстоящих матчей. Сначала запусти "
            "`python scripts/bootstrap.py`."
        )
        return

    print(f"Предстоящих матчей: {len(upcoming)}")
    print()

    for _, row in upcoming.head(limit).iterrows():
        home_team = row["home_team"]
        away_team = row["away_team"]
        date = pd.to_datetime(row["date"]).date()
        league = row.get("league", "")

        try:
            _, encoded = api.get_match_data(home_team, away_team, date)
            results = api.predictor.predict_and_determine_winner(encoded)
            probs = results["combined_probabilities"]
            print(
                f"{date} | {league} | {home_team} vs {away_team}\n"
                f"    home={probs['home_win']:.2%}  "
                f"draw={probs['draw']:.2%}  "
                f"away={probs['away_win']:.2%}  ->  {results['winner']}"
            )
        except Exception as e:
            print(f"{date} | {home_team} vs {away_team}: ERROR {e}")


if __name__ == "__main__":
    main()
