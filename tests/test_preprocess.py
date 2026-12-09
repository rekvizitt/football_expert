import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.preprocess import DataPreprocess


class TestEuropeanUpcomingMatches(unittest.TestCase):
    def test_unknown_european_teams_are_filtered(self):
        preprocess = DataPreprocess(predict_season="2627")
        preprocess.extra_leagues = ["UEFA-Champions League"]
        preprocess.match_results = pd.DataFrame(
            [
                {
                    "league": "ENG-Premier League",
                    "season": "2627",
                    "date": "2026-12-12",
                    "time": "20:00",
                    "home_team": "Arsenal FC",
                    "away_team": "Chelsea FC",
                    "score": None,
                },
                {
                    "league": "UEFA-Champions League",
                    "season": "2627",
                    "date": "2026-12-13",
                    "time": "21:00",
                    "home_team": "Arsenal FC",
                    "away_team": "Real Madrid",
                    "score": None,
                },
                {
                    "league": "UEFA-Champions League",
                    "season": "2627",
                    "date": "2026-12-14",
                    "time": "21:00",
                    "home_team": "Benfica",
                    "away_team": "Arsenal FC",
                    "score": None,
                },
            ]
        )
        preprocess.team_ratings = pd.DataFrame(
            [
                {"season": "2627", "team": "Arsenal FC", "league": "ENG-Premier League"},
                {"season": "2627", "team": "Chelsea FC", "league": "ENG-Premier League"},
                {"season": "2627", "team": "Real Madrid", "league": "ESP-La Liga"},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            preprocess.upcoming_matches_path = Path(tmp) / "upcoming.json"
            preprocess.create_upcoming_matches()
            result = pd.read_json(preprocess.upcoming_matches_path)

        self.assertEqual(len(result), 2)
        teams = set(result["home_team"]) | set(result["away_team"])
        self.assertNotIn("Benfica", teams)
        self.assertIn("UEFA-Champions League", set(result["league"]))


if __name__ == "__main__":
    unittest.main()
